// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! Helper functions for the table implementation

use std::borrow::Cow;
use std::mem::size_of;
use std::sync::Arc;

use crate::ListingFileFilter;
use datafusion_catalog::Session;
use datafusion_common::{
    DataFusionError, HashMap, Result, ScalarValue, TableReference, assert_or_internal_err,
};
use datafusion_datasource::PartitionedFile;
use datafusion_datasource::metadata::MetadataColumn;
use datafusion_datasource::{FileExtensions, ListingTableUrl};
use datafusion_execution::cache::TableScopedPath;
use datafusion_execution::cache::cache_manager::meta_heap_bytes;
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion_expr::{BinaryExpr, Operator, lit, utils};

use arrow::{
    array::{Array, AsArray},
    datatypes::{DataType, Field, SchemaRef},
    record_batch::RecordBatch,
};
use datafusion_expr::execution_props::ExecutionProps;
use datafusion_expr::physical_planning_context::PhysicalPlanningContext;
use futures::stream::FuturesUnordered;
use futures::{StreamExt, TryStreamExt, stream::BoxStream};
use log::{debug, trace};

use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_common::{Column, DFSchema};
use datafusion_expr::{Expr, Volatility};
use datafusion_physical_expr::create_physical_expr;
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use object_store::path::Path;
use object_store::{ObjectMeta, ObjectStore, ObjectStoreExt};
use percent_encoding::percent_decode_str;

const HIVE_DEFAULT_PARTITION_NAME: &str = "__HIVE_DEFAULT_PARTITION__";

fn reserve_listing_slot<T>(
    values: &mut Vec<T>,
    other_bytes: usize,
    reservation: &MemoryReservation,
) -> Result<()> {
    let bytes_for_capacity = |capacity: usize| {
        capacity
            .checked_mul(size_of::<T>())
            .and_then(|bytes| bytes.checked_add(other_bytes))
            .ok_or_else(|| {
                DataFusionError::ResourcesExhausted(
                    "Failed to reserve file listing memory: size overflow".to_string(),
                )
            })
    };
    if values.len() == values.capacity() {
        let minimum = values.capacity().checked_add(1).ok_or_else(|| {
            DataFusionError::ResourcesExhausted(
                "Failed to reserve file listing memory: capacity overflow".to_string(),
            )
        })?;
        let preferred = values
            .capacity()
            .checked_mul(2)
            .unwrap_or(minimum)
            .max(minimum);
        let mut target = preferred;
        loop {
            match bytes_for_capacity(target)
                .and_then(|bytes| reservation.try_resize(bytes))
            {
                Ok(()) => break,
                Err(error) if target == minimum => return Err(error),
                Err(_) => {
                    target = values.capacity() + (target - values.capacity()) / 2;
                }
            }
        }
        values
            .try_reserve_exact(target - values.len())
            .map_err(|error| {
                DataFusionError::ResourcesExhausted(format!(
                    "Failed to reserve file listing memory: {error}"
                ))
            })?;
    }
    reservation.try_resize(bytes_for_capacity(values.capacity())?)
}

/// Check whether the given expression can be resolved using only the columns `col_names`.
/// This means that if this function returns true:
/// - the table provider can filter the table partition values with this expression
/// - the expression can be marked as `TableProviderFilterPushDown::Exact` once this filtering
///   was performed
pub fn expr_applicable_for_cols(col_names: &[&str], expr: &Expr) -> bool {
    let mut is_applicable = true;
    expr.apply(|expr| match expr {
        Expr::Column(Column { name, .. }) => {
            is_applicable &= col_names.contains(&name.as_str());
            if is_applicable {
                Ok(TreeNodeRecursion::Jump)
            } else {
                Ok(TreeNodeRecursion::Stop)
            }
        }
        Expr::Literal(_, _)
        | Expr::Alias(_)
        | Expr::OuterReferenceColumn(_, _)
        | Expr::ScalarVariable(_, _)
        | Expr::Not(_)
        | Expr::IsNotNull(_)
        | Expr::IsNull(_)
        | Expr::IsTrue(_)
        | Expr::IsFalse(_)
        | Expr::IsUnknown(_)
        | Expr::IsNotTrue(_)
        | Expr::IsNotFalse(_)
        | Expr::IsNotUnknown(_)
        | Expr::Negative(_)
        | Expr::Cast(_)
        | Expr::TryCast(_)
        | Expr::BinaryExpr(_)
        | Expr::Between(_)
        | Expr::Like(_)
        | Expr::SimilarTo(_)
        | Expr::InList(_)
        | Expr::Exists(_)
        | Expr::InSubquery(_)
        | Expr::ScalarSubquery(_)
        | Expr::SetComparison(_)
        | Expr::GroupingSet(_)
        | Expr::Case(_)
        | Expr::Lambda(_)
        | Expr::LambdaVariable(_) => Ok(TreeNodeRecursion::Continue),

        Expr::ScalarFunction(scalar_function) => {
            match scalar_function.func.signature().volatility {
                Volatility::Immutable => Ok(TreeNodeRecursion::Continue),
                // TODO: Stable functions could be `applicable`, but that would require access to the context
                // https://github.com/apache/datafusion/issues/21690
                Volatility::Stable | Volatility::Volatile => {
                    is_applicable = false;
                    Ok(TreeNodeRecursion::Stop)
                }
            }
        }
        Expr::HigherOrderFunction(hof) => {
            match hof.func.signature().volatility {
                Volatility::Immutable => Ok(TreeNodeRecursion::Continue),
                // TODO: Stable functions could be `applicable`, but that would require access to the context
                // https://github.com/apache/datafusion/issues/21690
                Volatility::Stable | Volatility::Volatile => {
                    is_applicable = false;
                    Ok(TreeNodeRecursion::Stop)
                }
            }
        }

        // TODO other expressions are not handled yet:
        // - AGGREGATE and WINDOW should not end up in filter conditions, except maybe in some edge cases
        // - Can `Wildcard` be considered as a `Literal`?
        // - ScalarVariable could be `applicable`, but that would require access to the context
        //   https://github.com/apache/datafusion/issues/21690
        // TODO: remove the next line after `Expr::Wildcard` is removed
        #[expect(deprecated)]
        Expr::AggregateFunction { .. }
        | Expr::WindowFunction { .. }
        | Expr::Wildcard { .. }
        | Expr::Unnest { .. }
        | Expr::Placeholder(_) => {
            is_applicable = false;
            Ok(TreeNodeRecursion::Stop)
        }
    })
    .unwrap();
    is_applicable
}

/// The maximum number of concurrent listing requests
const CONCURRENCY_LIMIT: usize = 100;

#[derive(Debug)]
pub struct Partition {
    /// The path to the partition, including the table prefix
    path: Path,
    /// How many path segments below the table prefix `path` contains
    /// or equivalently the number of partition values in `path`
    depth: usize,
    /// The files contained as direct children of this `Partition` if known
    files: Option<Vec<ObjectMeta>>,
}

impl Partition {
    /// List the direct children of this partition updating `self.files` with
    /// any child files, and returning a list of child "directories"
    async fn list(mut self, store: &dyn ObjectStore) -> Result<(Self, Vec<Path>)> {
        trace!("Listing partition {}", self.path);
        let prefix = Some(&self.path).filter(|p| !p.as_ref().is_empty());
        let result = store.list_with_delimiter(prefix).await?;
        self.files = Some(
            result
                .objects
                .into_iter()
                .filter(|object_meta| object_meta.size > 0)
                .collect(),
        );
        Ok((self, result.common_prefixes))
    }
}

/// Returns a recursive list of the partitions in `table_path` up to `max_depth`
pub async fn list_partitions(
    store: &dyn ObjectStore,
    table_path: &ListingTableUrl,
    max_depth: usize,
    partition_prefix: Option<Path>,
) -> Result<Vec<Partition>> {
    let partition = Partition {
        path: match partition_prefix {
            Some(prefix) => Path::from_iter(
                Path::from(table_path.prefix().as_ref())
                    .parts()
                    .chain(Path::from(prefix.as_ref()).parts()),
            ),
            None => table_path.prefix().clone(),
        },
        depth: 0,
        files: None,
    };

    let mut out = Vec::with_capacity(64);

    let mut pending = vec![];
    let mut futures = FuturesUnordered::new();
    futures.push(partition.list(store));

    while let Some((partition, paths)) = futures.next().await.transpose()? {
        // If pending contains a future it implies prior to this iteration
        // `futures.len == CONCURRENCY_LIMIT`. We can therefore add a single
        // future from `pending` to the working set
        if let Some(next) = pending.pop() {
            futures.push(next)
        }

        let depth = partition.depth;
        out.push(partition);
        for path in paths {
            let child = Partition {
                path,
                depth: depth + 1,
                files: None,
            };
            match depth < max_depth {
                true => match futures.len() < CONCURRENCY_LIMIT {
                    true => futures.push(child.list(store)),
                    false => pending.push(child.list(store)),
                },
                false => out.push(child),
            }
        }
    }
    Ok(out)
}

#[derive(Debug)]
enum PartitionValue<'a> {
    Single(&'a ScalarValue),
    Multi,
}

fn populate_partition_values<'a>(
    partition_values: &mut HashMap<&'a str, PartitionValue<'a>>,
    filter: &'a Expr,
) {
    if let Expr::BinaryExpr(BinaryExpr { left, op, right }) = filter {
        match op {
            Operator::Eq => match (left.as_ref(), right.as_ref()) {
                (Expr::Column(Column { name, .. }), Expr::Literal(val, _))
                | (Expr::Literal(val, _), Expr::Column(Column { name, .. }))
                    if partition_values
                        .insert(name, PartitionValue::Single(val))
                        .is_some() =>
                {
                    partition_values.insert(name, PartitionValue::Multi);
                }
                (Expr::Column(Column { .. }), Expr::Literal(_, _))
                | (Expr::Literal(_, _), Expr::Column(Column { .. })) => {}
                _ => {}
            },
            Operator::And => {
                populate_partition_values(partition_values, left);
                populate_partition_values(partition_values, right);
            }
            _ => {}
        }
    }
}

fn is_equality_conjunction(filter: &Expr) -> bool {
    let Expr::BinaryExpr(BinaryExpr { left, op, right }) = filter else {
        return false;
    };
    match op {
        Operator::Eq => matches!(
            (left.as_ref(), right.as_ref()),
            (Expr::Column(_), Expr::Literal(_, _))
                | (Expr::Literal(_, _), Expr::Column(_))
        ),
        Operator::And => is_equality_conjunction(left) && is_equality_conjunction(right),
        _ => false,
    }
}

/// Only typed column/literal comparisons are safe to evaluate ahead of a
/// limited scan. Casts, functions and coercions can fail or depend on call
/// order, so those predicates stay on the lazy file stream.
fn can_prune_before_buffering(
    filter: &Expr,
    has_type: &impl Fn(&str, &DataType) -> bool,
) -> bool {
    let Expr::BinaryExpr(BinaryExpr { left, op, right }) = filter else {
        return false;
    };
    if *op == Operator::And {
        return can_prune_before_buffering(left, has_type)
            && can_prune_before_buffering(right, has_type);
    }
    if !matches!(
        op,
        Operator::Eq
            | Operator::NotEq
            | Operator::Lt
            | Operator::LtEq
            | Operator::Gt
            | Operator::GtEq
    ) {
        return false;
    }
    let (Expr::Column(column), Expr::Literal(value, _)) = (left.as_ref(), right.as_ref())
    else {
        return false;
    };
    has_type(&column.name, &value.data_type())
}

/// Returns a directory prefix only when its spelling is known without
/// listing the store. Percent-encoding can spell even an ASCII letter in
/// another way, so a value alone cannot establish a safe prefix.
#[deprecated(
    since = "55.3.0",
    note = "directory spelling requires listing the store; use pruned_partition_list instead"
)]
pub fn evaluate_partition_prefix(
    _partition_cols: &[(String, DataType)],
    _filters: &[Expr],
) -> Option<Path> {
    None
}

/// The selected directory paths and the direct objects beside them. Files
/// directly under a parent are not returned by listing its child directories.
struct PartitionDiscovery {
    prefixes: Vec<Path>,
    direct_objects: Vec<ObjectMeta>,
    direct_reservation: Option<MemoryReservation>,
    complete: bool,
    completed_levels: usize,
}

/// Returns the paths below which the files that `filters` select are, relative
/// to the table, along with direct objects at each explored level. An empty
/// path is the whole table.
///
/// A writer may percent-encode even letters and digits, so a value alone never
/// proves one spelling of its directory name. List the directories beside each
/// constrained partition, then list only the directories whose decoded value
/// matches the filter.
#[expect(
    clippy::too_many_arguments,
    reason = "directory discovery needs the scan's file selection and memory policy"
)]
async fn partition_prefixes(
    ctx: &dyn Session,
    store: &dyn ObjectStore,
    table_path: &ListingTableUrl,
    partition_cols: &[(String, DataType)],
    filters: &[Expr],
    file_extension: &str,
    cached_files: Option<&[ObjectMeta]>,
    rejected_partition: &(dyn Fn(&ObjectMeta) -> bool + Sync),
    early_prune: bool,
    metadata_predicate: Option<&MetadataPredicate<'_>>,
) -> Result<PartitionDiscovery> {
    let mut partition_values = HashMap::new();
    for filter in filters {
        populate_partition_values(&mut partition_values, filter);
    }

    let mut prefixes = vec![Path::default()];
    let mut direct_objects = vec![];
    let direct_reservation = cached_files.is_none().then(|| {
        MemoryConsumer::new("partition directory objects")
            .register(&ctx.runtime_env().memory_pool)
    });
    let mut direct_heap_bytes = 0usize;
    let mut remaining = partition_cols;
    let mut completed_levels = 0;
    while let Some(((col, data_type), rest)) = remaining.split_first() {
        if prefixes.is_empty() {
            break;
        }
        let Some(PartitionValue::Single(val)) = partition_values.get(col.as_str()) else {
            break;
        };
        remaining = rest;

        let filter = Expr::Column(Column::from_name(col)).eq(lit((*val).clone()));
        let mut matching = vec![];
        let mut level_objects = vec![];
        let mut level_heap_bytes = 0usize;
        for prefix in &prefixes {
            let parent =
                Path::from_iter(table_path.prefix().parts().chain(prefix.parts()));
            let parent = Some(&parent).filter(|p| !p.as_ref().is_empty());
            let listed = match store.list_with_delimiter(parent).await {
                Ok(listed) => listed,
                // A backend may reject directory listing or return an error for
                // a missing directory. The ordinary streaming list below still
                // reports real I/O errors and evaluates every partition value.
                Err(
                    object_store::Error::NotFound { .. }
                    | object_store::Error::NotImplemented { .. }
                    | object_store::Error::NotSupported { .. },
                ) => {
                    if let Some(reservation) = &direct_reservation {
                        reservation.try_resize(
                            direct_objects.capacity() * size_of::<ObjectMeta>()
                                + direct_heap_bytes,
                        )?;
                    }
                    return Ok(PartitionDiscovery {
                        prefixes,
                        direct_objects,
                        direct_reservation,
                        complete: false,
                        completed_levels,
                    });
                }
                Err(error) => return Err(error.into()),
            };
            if cached_files.is_some() {
                // The store tells us if this parent supports delimiter listings.
                // Its live children need not be those of the cached snapshot.
                continue;
            }
            if let Some(reservation) = &direct_reservation {
                let ignore_subdirectory = ctx
                    .config_options()
                    .execution
                    .listing_table_ignore_subdirectory;
                for meta in listed.objects.into_iter().filter(|meta| {
                    Some(&meta.location) != parent
                        && meta.location.as_ref().ends_with(file_extension)
                        && table_path.contains(&meta.location, ignore_subdirectory)
                }) {
                    if early_prune {
                        if meta.size == 0 || rejected_partition(&meta) {
                            continue;
                        }
                        if metadata_predicate.is_some_and(|predicate| {
                            matches!(predicate.matches(&meta), Ok(false))
                        }) {
                            continue;
                        }
                    }
                    let bytes = meta_heap_bytes(&meta);
                    let total_heap = direct_heap_bytes
                        .saturating_add(level_heap_bytes)
                        .saturating_add(bytes);
                    reserve_listing_slot(
                        &mut level_objects,
                        direct_objects.capacity() * size_of::<ObjectMeta>() + total_heap,
                        reservation,
                    )?;
                    level_objects.push(meta);
                    level_heap_bytes += bytes;
                }
            }
            for directory in
                matching_directories(&listed.common_prefixes, col, data_type, &filter)?
            {
                matching.push(Path::from_iter(
                    prefix.parts().chain(directory.parts().next_back()),
                ));
            }
        }
        if let Some(reservation) = &direct_reservation {
            let total_heap = direct_heap_bytes.saturating_add(level_heap_bytes);
            let level_capacity_bytes = level_objects.capacity() * size_of::<ObjectMeta>();
            for meta in level_objects.drain(..) {
                reserve_listing_slot(
                    &mut direct_objects,
                    level_capacity_bytes + total_heap,
                    reservation,
                )?;
                direct_objects.push(meta);
            }
            direct_heap_bytes = total_heap;
            reservation.try_resize(
                direct_objects.capacity() * size_of::<ObjectMeta>() + direct_heap_bytes,
            )?;
        }
        if let Some(files) = cached_files {
            // Probe the cached parents of the next constrained column, even
            // when a concurrent delete has removed them from the live tree.
            if rest.first().is_some_and(|(name, _)| {
                matches!(
                    partition_values.get(name.as_str()),
                    Some(PartitionValue::Single(_))
                )
            }) {
                let mut matcher =
                    PartitionDirectoryMatcher::new(col, data_type, &filter)?;
                let mut children = std::collections::BTreeSet::new();
                for meta in files {
                    let Some(mut parts) = meta.location.prefix_match(table_path.prefix())
                    else {
                        continue;
                    };
                    let parent = Path::from_iter(parts.by_ref().take(completed_levels));
                    let Some(child) = parts.next() else { continue };
                    if parts.next().is_some()
                        && prefixes
                            .binary_search_by(|path| path.parts().cmp(parent.parts()))
                            .is_ok()
                        && matcher.matches(child.as_ref())?
                    {
                        children.insert(parent.join(child));
                    }
                }
                matching.extend(children);
            }
        }
        matching.sort_by(|left, right| left.parts().cmp(right.parts()));
        prefixes = matching;
        completed_levels += 1;
    }
    Ok(PartitionDiscovery {
        prefixes,
        direct_objects,
        direct_reservation,
        complete: true,
        completed_levels,
    })
}

/// The `directories` that are partitions of `col` whose value `filter` accepts, or
/// whose value cannot be read as `data_type` or compared: that is an error only if
/// there is a file in them.
fn matching_directories<'a>(
    directories: &'a [Path],
    col: &str,
    data_type: &DataType,
    filter: &Expr,
) -> Result<Vec<&'a Path>> {
    let matcher = PartitionDirectoryMatcher::new(col, data_type, filter)?;
    directories
        .iter()
        .filter_map(|directory| {
            matcher
                .matches_uncached(directory.filename().unwrap_or_default())
                .map(|matched| matched.then_some(directory))
                .transpose()
        })
        .collect()
}

struct PartitionDirectoryMatcher<'a> {
    col: &'a str,
    data_type: &'a DataType,
    schema: SchemaRef,
    filter: Arc<dyn PhysicalExpr>,
    matched: HashMap<String, bool>,
}

impl<'a> PartitionDirectoryMatcher<'a> {
    fn new(col: &'a str, data_type: &'a DataType, filter: &Expr) -> Result<Self> {
        let df_schema = DFSchema::from_unqualified_fields(
            vec![Field::new(col, data_type.clone(), true)].into(),
            Default::default(),
        )?;
        let filter = create_physical_expr(
            filter,
            &df_schema,
            &ExecutionProps::new(),
            &PhysicalPlanningContext::default(),
        )?;
        Ok(Self {
            col,
            data_type,
            schema: Arc::clone(df_schema.inner()),
            filter,
            matched: HashMap::new(),
        })
    }

    fn matches(&mut self, directory: &str) -> Result<bool> {
        if let Some(matched) = self.matched.get(directory) {
            return Ok(*matched);
        }
        let matched = self.matches_uncached(directory)?;
        // Fallback scans can stream arbitrarily many distinct directories.
        // Keep repeated files in a directory cheap without retaining every
        // rejected directory until the scan ends.
        const MAX_CACHED_DIRECTORIES: usize = 4096;
        if self.matched.len() >= MAX_CACHED_DIRECTORIES {
            self.matched.clear();
        }
        self.matched.insert(directory.to_string(), matched);
        Ok(matched)
    }

    fn matches_uncached(&self, directory: &str) -> Result<bool> {
        let matched = if let Some(value) = partition_directory_value(directory, self.col)
        {
            match parse_partition_value(value, self.data_type) {
                Ok(value) => {
                    let batch = RecordBatch::try_new(
                        Arc::clone(&self.schema),
                        vec![value.to_array()?],
                    )?;
                    is_true(self.filter.as_ref(), &batch).unwrap_or(true)
                }
                // A file with an unreadable value must still report its error.
                Err(_) => true,
            }
        } else {
            false
        };
        Ok(matched)
    }
}

fn matches_leading_partitions(
    object_meta: &ObjectMeta,
    table_path: &ListingTableUrl,
    matchers: &mut [PartitionDirectoryMatcher<'_>],
) -> Result<bool> {
    let Some(parts) = table_path.strip_prefix(&object_meta.location) else {
        return Ok(false);
    };
    let mut parts = parts.peekable();
    for matcher in matchers {
        let Some(directory) = parts.next() else {
            return Ok(true);
        };
        // The last component is the file itself. Direct files under each
        // explored parent still reach the file filter, just as they do when
        // the directory listing comes from the store.
        if parts.peek().is_none() {
            return Ok(true);
        }
        if !matcher.matches(directory)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether `expr` is true for the only row of `batch`. NULL is not true.
fn is_true(expr: &dyn PhysicalExpr, batch: &RecordBatch) -> Result<bool> {
    let result = expr.evaluate(batch)?.into_array(1)?;
    let result = result.as_boolean();
    Ok(result.is_valid(0) && result.value(0))
}

pub fn filter_partitioned_file(
    pf: PartitionedFile,
    filters: &[Expr],
    df_schema: &DFSchema,
) -> Result<Option<PartitionedFile>> {
    if pf.partition_values.is_empty() && !filters.is_empty() {
        return Ok(None);
    } else if filters.is_empty() {
        return Ok(Some(pf));
    }

    let arrays = pf
        .partition_values
        .iter()
        .map(|v| v.to_array())
        .collect::<Result<_, _>>()?;

    let batch = RecordBatch::try_new(Arc::clone(df_schema.inner()), arrays)?;

    let filter = utils::conjunction(filters.iter().cloned()).unwrap_or_else(|| lit(true));
    let props = ExecutionProps::new();
    let expr = create_physical_expr(
        &filter,
        df_schema,
        &props,
        &PhysicalPlanningContext::default(),
    )?;

    // Since we're only operating on a single file, our batch and resulting "array" holds only one
    // value indicating if the input file matches the provided filters. A NULL is not a match:
    // a null partition value makes that reachable, as `part = 1` is NULL for a null partition.
    Ok(is_true(expr.as_ref(), &batch)?.then_some(pf))
}

/// Returns `Ok(None)` when the file is not inside a valid partition path
/// (e.g. a stale file in the table root directory), as there is no value to
/// assign for non-partitioned files.
fn try_into_partitioned_file(
    object_meta: ObjectMeta,
    partition_cols: &[(String, DataType)],
    table_path: &ListingTableUrl,
) -> Result<Option<PartitionedFile>> {
    let Some(partition_values) =
        values_for_path(table_path, &object_meta.location, partition_cols)?
    else {
        return Ok(None);
    };
    let mut pf: PartitionedFile = object_meta.into();
    pf.partition_values = partition_values;
    pf.table_reference.clone_from(table_path.get_table_ref());

    Ok(Some(pf))
}

fn values_for_path(
    table_path: &ListingTableUrl,
    location: &Path,
    partition_cols: &[(String, DataType)],
) -> Result<Option<Vec<ScalarValue>>> {
    let cols = partition_cols.iter().map(|(name, _)| name.as_str());
    let parsed = parse_partitions_for_path(table_path, location, cols);

    let Some(parsed) = parsed else {
        // parse_partitions_for_path already logs a debug message
        return Ok(None);
    };

    if parsed.len() != partition_cols.len() {
        return Ok(None);
    }

    let partition_values = parsed
        .into_iter()
        .zip(partition_cols)
        .map(|(parsed, (_, datatype))| parse_partition_value(parsed, datatype))
        .collect::<Result<Vec<_>>>()?;

    Ok(Some(partition_values))
}

/// Reads a decoded partition value as `data_type`.
///
/// A partition value named `__HIVE_DEFAULT_PARTITION__` is read as NULL.
fn parse_partition_value(
    value: Cow<'_, str>,
    data_type: &DataType,
) -> Result<ScalarValue> {
    if value == HIVE_DEFAULT_PARTITION_NAME {
        return ScalarValue::try_new_null(data_type);
    }
    ScalarValue::try_from_string(value.into_owned(), data_type)
}

/// Discover the partitions on the given path and prune out files
/// that belong to irrelevant partitions using `filters` expressions.
/// `filters` should only contain expressions that can be evaluated
/// using only the partition columns.
pub async fn pruned_partition_list<'a>(
    ctx: &'a dyn Session,
    store: &'a dyn ObjectStore,
    table_path: &'a ListingTableUrl,
    filters: &'a [Expr],
    file_extension: &'a str,
    partition_cols: &'a [(String, DataType)],
) -> Result<BoxStream<'a, Result<PartitionedFile>>> {
    pruned_partition_list_with_metadata(
        ctx,
        store,
        table_path,
        filters,
        file_extension,
        partition_cols,
        &[],
        &[],
        None,
    )
    .await
}

/// Like [`pruned_partition_list`], but additionally prunes the file listing by
/// metadata-column predicates (`_last_modified`, `_size`, `_location`) before any
/// file is opened.
///
/// Metadata columns are materialized from each object's [`ObjectMeta`] (mtime, size,
/// location) already returned by the listing, so a bound such as
/// `_last_modified > <watermark>` prunes the file list at listing time rather than
/// opening and row-filtering every file. `metadata_filters` must reference only
/// metadata columns (see `expr_applicable_for_cols`); the caller reports those
/// predicates as `Exact` so no redundant `FilterExec` is planted above the scan.
///
/// Metadata pruning is orthogonal to partition pruning and is applied to both
/// partitioned and unpartitioned tables.
///
/// `file_filter` drops the listed objects that are not the table's data files
/// (see [`ListingFileFilter`]). It runs before zero-byte objects are dropped and
/// before partition values are parsed, so an error it returns for an object is
/// hidden by neither.
#[expect(clippy::too_many_arguments)]
pub async fn pruned_partition_list_with_metadata<'a>(
    ctx: &'a dyn Session,
    store: &'a dyn ObjectStore,
    table_path: &'a ListingTableUrl,
    filters: &'a [Expr],
    file_extension: &'a str,
    partition_cols: &'a [(String, DataType)],
    metadata_filters: &'a [Expr],
    metadata_cols: &'a [MetadataColumn],
    file_filter: Option<&'a dyn ListingFileFilter>,
) -> Result<BoxStream<'a, Result<PartitionedFile>>> {
    pruned_partition_list_with_metadata_fresh(
        ctx,
        store,
        table_path,
        filters,
        file_extension,
        partition_cols,
        metadata_filters,
        metadata_cols,
        file_filter,
        false,
        // Public callers can issue GETs between polls of the file stream.
        // A cached miss must release the LIST permit before yielding.
        ctx.runtime_env()
            .cache_manager
            .get_list_files_cache()
            .is_some(),
    )
    .await
}

/// Like [`pruned_partition_list_with_metadata`], with a per-scan listing for a
/// source whose files may change between scans. A cached table uses one
/// consistent snapshot for both equality and unfiltered scans otherwise.
/// When `prefetch_listing` is true, finish the store listing before yielding
/// files for statistics reads. File filters and partition parsing remain lazy.
#[expect(clippy::too_many_arguments)]
pub async fn pruned_partition_list_with_metadata_fresh<'a>(
    ctx: &'a dyn Session,
    store: &'a dyn ObjectStore,
    table_path: &'a ListingTableUrl,
    filters: &'a [Expr],
    file_extension: &'a str,
    partition_cols: &'a [(String, DataType)],
    metadata_filters: &'a [Expr],
    metadata_cols: &'a [MetadataColumn],
    file_filter: Option<&'a dyn ListingFileFilter>,
    fresh_file_listing: bool,
    prefetch_listing: bool,
) -> Result<BoxStream<'a, Result<PartitionedFile>>> {
    let mut partition_values = HashMap::new();
    for filter in filters {
        populate_partition_values(&mut partition_values, filter);
    }
    let has_equality = partition_cols.first().is_some_and(|(name, _)| {
        matches!(
            partition_values.get(name.as_str()),
            Some(PartitionValue::Single(_))
        )
    });
    // A path without a trailing slash can still name a directory. HEAD is the
    // same file-versus-directory decision used by ListingTableUrl's listing
    // path, so a cached full listing and a filtered scan see one snapshot.
    let mut head_object = None;
    let is_collection = if !table_path.is_collection() {
        match store.head(table_path.prefix()).await {
            Ok(meta) => {
                head_object = Some(meta);
                false
            }
            Err(object_store::Error::NotFound { .. }) => true,
            Err(error) => return Err(error.into()),
        }
    } else {
        table_path.is_collection()
    };
    let has_equality = has_equality && is_collection;
    let cached_listing = (!fresh_file_listing && is_collection)
        .then(|| ctx.runtime_env().cache_manager.get_list_files_cache())
        .flatten()
        .and_then(|cache| {
            cache.get(&TableScopedPath {
                table: table_path.get_table_ref().clone(),
                path: table_path.prefix().clone(),
            })
        });
    let has_cached_listing = cached_listing.is_some();
    let leading_levels = partition_cols
        .iter()
        .take_while(|(name, _)| {
            matches!(
                partition_values.get(name.as_str()),
                Some(PartitionValue::Single(_))
            )
        })
        .count();
    let simple_filters = filters.iter().all(is_equality_conjunction);
    let check_cached_order = has_equality
        && has_cached_listing
        && file_filter.is_none()
        && metadata_filters.is_empty()
        && simple_filters;
    let mut leading_matchers = Vec::new();
    let cached_order_hazard = if let Some(listing) =
        cached_listing.as_ref().filter(|_| check_cached_order)
    {
        for (col, data_type) in partition_cols.iter().take(leading_levels) {
            if let Some(PartitionValue::Single(val)) = partition_values.get(col.as_str())
            {
                let filter = Expr::Column(Column::from_name(col)).eq(lit((*val).clone()));
                leading_matchers
                    .push(PartitionDirectoryMatcher::new(col, data_type, &filter)?);
            }
        }
        let ignore_subdirectory = ctx
            .config_options()
            .execution
            .listing_table_ignore_subdirectory;
        let mut hazard = false;
        let mut first_spellings = vec![None::<String>; leading_levels];
        for meta in listing.files.iter() {
            if meta.location == *table_path.prefix()
                || !meta.location.as_ref().ends_with(file_extension)
                || !table_path.contains(&meta.location, ignore_subdirectory)
            {
                continue;
            }
            if !matches_leading_partitions(meta, table_path, &mut leading_matchers)? {
                continue;
            }
            let direct = table_path
                .strip_prefix(&meta.location)
                .is_some_and(|segments| segments.count() <= leading_levels);
            if direct {
                hazard = true;
                break;
            }
            if let Some(segments) = table_path.strip_prefix(&meta.location) {
                for (level, part) in segments.take(leading_levels).enumerate() {
                    let spelling = part;
                    if let Some(first) = &first_spellings[level] {
                        if first != spelling {
                            hazard = true;
                            break;
                        }
                    } else {
                        first_spellings[level] = Some(spelling.to_string());
                    }
                }
            }
            if hazard {
                break;
            }
            let unreadable =
                table_path
                    .strip_prefix(&meta.location)
                    .is_some_and(|segments| {
                        partition_cols.iter().zip(segments).any(
                            |((name, data_type), part)| {
                                partition_directory_value(part, name).is_some_and(
                                    |value| {
                                        parse_partition_value(value, data_type).is_err()
                                    },
                                )
                            },
                        )
                    });
            if unreadable {
                hazard = true;
                break;
            }
        }
        hazard
    } else {
        false
    };
    let metadata_predicate = MetadataPredicate::try_new(
        metadata_filters,
        metadata_cols,
        ctx.execution_props(),
    )?;
    let should_prefetch = prefetch_listing && !has_cached_listing;
    let safe_metadata_pruning = metadata_filters.iter().all(|filter| {
        can_prune_before_buffering(filter, &|name, ty| {
            metadata_cols
                .iter()
                .any(|column| column.name() == name && &column.arrow_type() == ty)
        })
    });
    let early_prune = should_prefetch && file_filter.is_none() && safe_metadata_pruning;
    // A non-leading predicate can still discard nearly the entire listing.
    // Keep parse and expression errors for the lazy stream so LIMIT observes
    // them only if the scan reaches the file.
    let can_prune_partitions = file_filter.is_none()
        && safe_metadata_pruning
        && !filters.is_empty()
        && !partition_cols.is_empty()
        && filters.iter().all(|filter| {
            can_prune_before_buffering(filter, &|name, ty| {
                partition_cols
                    .iter()
                    .any(|(col, data_type)| col == name && data_type == ty)
            })
        });
    let early_partition_filter = if can_prune_partitions {
        let schema = DFSchema::from_unqualified_fields(
            partition_cols
                .iter()
                .map(|(name, ty)| Field::new(name, ty.clone(), true))
                .collect(),
            Default::default(),
        )?;
        utils::conjunction(filters.iter().cloned()).and_then(|filter| {
            // Planning can fail even for a comparison. In that case the lazy
            // stream reports it when the scan reaches a partition.
            create_physical_expr(
                &filter,
                &schema,
                &ExecutionProps::new(),
                &PhysicalPlanningContext::default(),
            )
            .ok()
            .map(|expr| (schema, expr))
        })
    } else {
        None
    };
    let rejected_partition = |meta: &ObjectMeta| {
        if !can_prune_partitions {
            return false;
        }
        let Some((schema, expr)) = &early_partition_filter else {
            return false;
        };
        // Directory matching covers the leading equalities unless the last
        // partition component is the file itself. In that case it has not
        // been compared, even if its name has the form "key=value".
        if simple_filters
            && leading_levels == partition_cols.len()
            && meta.location.parts_count()
                > table_path.prefix().parts_count() + leading_levels
        {
            return false;
        }
        match values_for_path(table_path, &meta.location, partition_cols) {
            Ok(Some(values)) => {
                let selected = values
                    .iter()
                    .map(ScalarValue::to_array)
                    .collect::<Result<Vec<_>>>()
                    .and_then(|arrays| {
                        Ok(RecordBatch::try_new(Arc::clone(schema.inner()), arrays)?)
                    })
                    .and_then(|batch| is_true(expr.as_ref(), &batch));
                matches!(selected, Ok(false))
            }
            Ok(None) => true,
            Err(_) => false,
        }
    };
    // A file filter may depend on call order, and direct objects may report an
    // error before a matching partition's files. Learn whether directory
    // discovery is supported for those cached snapshots; ordinary cached
    // partition files can be replayed without another store request.
    let discovery = if has_equality
        && (!has_cached_listing
            || file_filter.is_some()
            || !metadata_filters.is_empty()
            || !simple_filters
            || cached_order_hazard)
    {
        partition_prefixes(
            ctx,
            store,
            table_path,
            partition_cols,
            filters,
            file_extension,
            cached_listing
                .as_ref()
                .map(|snapshot| snapshot.files.as_slice()),
            &rejected_partition,
            early_prune,
            metadata_predicate.as_ref(),
        )
        .await?
    } else {
        PartitionDiscovery {
            prefixes: vec![Path::default()],
            direct_objects: vec![],
            direct_reservation: None,
            complete: true,
            completed_levels: 0,
        }
    };

    let full_listing =
        discovery.prefixes.len() == 1 && discovery.prefixes[0].as_ref().is_empty();
    if leading_matchers.is_empty()
        && has_equality
        && (cached_listing.is_some() || full_listing || !discovery.complete)
    {
        for (col, data_type) in partition_cols {
            let Some(PartitionValue::Single(val)) = partition_values.get(col.as_str())
            else {
                break;
            };
            let filter = Expr::Column(Column::from_name(col)).eq(lit((*val).clone()));
            leading_matchers
                .push(PartitionDirectoryMatcher::new(col, data_type, &filter)?);
        }
    }

    let prefetch_reservation = should_prefetch.then(|| {
        MemoryConsumer::new("listing file metadata")
            .register(&ctx.runtime_env().memory_pool)
    });
    let mut prefetched_metas = Vec::new();
    let mut prefetched_heap_bytes = 0usize;
    let mut listings = Vec::with_capacity(discovery.prefixes.len() + 1);
    if let Some(cached_listing) = cached_listing {
        let ignore_subdirectory = ctx
            .config_options()
            .execution
            .listing_table_ignore_subdirectory;
        let direct_levels = if discovery.complete {
            leading_matchers.len()
        } else {
            discovery.completed_levels
        };
        // Classify the cached snapshot by path, not by the current contents of
        // the store. Discovery tells us how many directory levels the cold
        // scan would examine before its prefix stream. A partial fallback
        // leaves later objects in the cached store order.
        let index_reservation = MemoryConsumer::new("cached listing selection")
            .register(&ctx.runtime_env().memory_pool);
        let mut direct = Vec::new();
        let mut selected = Vec::new();
        for (index, meta) in cached_listing.files.iter().enumerate() {
            if (is_collection && meta.location == *table_path.prefix())
                || !meta.location.as_ref().ends_with(file_extension)
                || !table_path.contains(&meta.location, ignore_subdirectory)
            {
                continue;
            }
            if !leading_matchers.is_empty()
                && !matches_leading_partitions(meta, table_path, &mut leading_matchers)?
            {
                continue;
            }
            if file_filter.is_none() && safe_metadata_pruning {
                if meta.size == 0 {
                    continue;
                }
                if metadata_predicate
                    .as_ref()
                    .is_some_and(|predicate| matches!(predicate.matches(meta), Ok(false)))
                {
                    continue;
                }
            }
            if rejected_partition(meta) {
                continue;
            }
            let depth = table_path
                .strip_prefix(&meta.location)
                .map(Iterator::count)
                .unwrap_or(usize::MAX);
            // Store only indices into the shared snapshot. The metadata and
            // its strings are cloned when the scan reaches an object.
            if has_equality && depth <= direct_levels {
                reserve_listing_slot(
                    &mut direct,
                    selected.capacity() * size_of::<usize>(),
                    &index_reservation,
                )?;
                direct.push((depth, index));
            } else {
                reserve_listing_slot(
                    &mut selected,
                    direct.capacity() * size_of::<(usize, usize)>(),
                    &index_reservation,
                )?;
                selected.push(index);
            }
        }
        leading_matchers.clear();
        direct.sort_unstable_by(|(left_depth, left), (right_depth, right)| {
            left_depth
                .cmp(right_depth)
                .then_with(|| {
                    cached_listing.files[*left]
                        .location
                        .as_ref()
                        .cmp(cached_listing.files[*right].location.as_ref())
                })
                .then_with(|| left.cmp(right))
        });
        let sort_levels = direct_levels;
        if sort_levels > 0 {
            // Sort partition directories like the cold discovery path, using
            // the cached snapshot itself. A directory deleted since caching
            // must retain its place so a limited scan sees its filter error.
            selected.sort_unstable_by(|left, right| {
                let order = match (
                    table_path.strip_prefix(&cached_listing.files[*left].location),
                    table_path.strip_prefix(&cached_listing.files[*right].location),
                ) {
                    (Some(left), Some(right)) => {
                        left.take(sort_levels).cmp(right.take(sort_levels))
                    }
                    _ => std::cmp::Ordering::Equal,
                };
                order.then_with(|| left.cmp(right))
            });
        }
        let files = Arc::clone(&cached_listing.files);
        listings.push(
            futures::stream::iter(
                direct
                    .into_iter()
                    .map(|(_, index)| index)
                    .chain(selected)
                    .map(move |index| {
                        let _reservation = &index_reservation;
                        Ok(files[index].clone())
                    }),
            )
            .boxed(),
        );
    } else if let Some(meta) = head_object {
        let ignore_subdirectory = ctx
            .config_options()
            .execution
            .listing_table_ignore_subdirectory;
        if meta.location.as_ref().ends_with(file_extension)
            && table_path.contains(&meta.location, ignore_subdirectory)
        {
            listings.push(futures::stream::iter([Ok(meta)]).boxed());
        }
    } else {
        let mut direct_objects = discovery.direct_objects;
        let direct_reservation = discovery.direct_reservation;
        let direct_capacity_bytes = direct_objects.capacity() * size_of::<ObjectMeta>();
        let mut remaining_heap_bytes = direct_objects
            .iter()
            .map(meta_heap_bytes)
            .fold(0usize, usize::saturating_add);
        direct_objects.sort_by(|left, right| {
            left.location
                .parts()
                .count()
                .cmp(&right.location.parts().count())
                .then_with(|| left.location.as_ref().cmp(right.location.as_ref()))
        });
        if let Some(target_reservation) = &prefetch_reservation {
            // These objects were already selected by directory discovery. Move
            // their heap charge to the prefetch buffer without making it free
            // to another query between the two reservations.
            for meta in direct_objects.drain(..) {
                let bytes = meta_heap_bytes(&meta);
                reserve_listing_slot(
                    &mut prefetched_metas,
                    prefetched_heap_bytes,
                    target_reservation,
                )?;
                if let Some(source_reservation) = &direct_reservation {
                    source_reservation.transfer_to(target_reservation, bytes)?;
                } else {
                    target_reservation.try_grow(bytes)?;
                }
                prefetched_heap_bytes = prefetched_heap_bytes.saturating_add(bytes);
                prefetched_metas.push(meta);
            }
        } else if !direct_objects.is_empty() {
            listings.push(
                futures::stream::iter(direct_objects.into_iter().map(move |meta| {
                    remaining_heap_bytes =
                        remaining_heap_bytes.saturating_sub(meta_heap_bytes(&meta));
                    if let Some(reservation) = &direct_reservation {
                        reservation
                            .try_resize(direct_capacity_bytes + remaining_heap_bytes)?;
                    }
                    Ok(meta)
                }))
                .boxed(),
            );
        }
        // Construct each prefix stream when its predecessor is exhausted. Some
        // stores materialize their whole listing as soon as list() is called.
        listings.push(
            futures::stream::iter(discovery.prefixes)
                .then(move |prefix| async move {
                    let selected_prefix = (!full_listing).then_some(prefix);
                    table_path
                        .list_prefixed_files_from_collection(
                            ctx,
                            store,
                            selected_prefix,
                            file_extension,
                            fresh_file_listing || !full_listing,
                        )
                        .await
                })
                .try_flatten()
                .boxed(),
        );
    }

    let mut prefetch_matchers = if should_prefetch {
        std::mem::take(&mut leading_matchers)
    } else {
        Vec::new()
    };
    let listed = futures::stream::iter(listings).flatten();
    let listed: BoxStream<'a, Result<ObjectMeta>> = if should_prefetch {
        listed
            .try_filter_map(move |meta| {
                futures::future::ready(if prefetch_matchers.is_empty() {
                    Ok(Some(meta))
                } else {
                    matches_leading_partitions(&meta, table_path, &mut prefetch_matchers)
                        .map(|matched| matched.then_some(meta))
                })
            })
            .boxed()
    } else {
        listed.boxed()
    };
    let listed: BoxStream<'a, Result<ObjectMeta>> =
        if let Some(reservation) = prefetch_reservation {
            let mut metas = prefetched_metas;
            let mut listed = listed;
            let mut heap_bytes = prefetched_heap_bytes;
            // Draining a prefix must release its permit before a caller
            // reads a file, but a later LIST error follows earlier files and
            // their filter errors. A failed full cache fill remains atomic.
            let mut terminal_error = None;
            while let Some(item) = listed.next().await {
                let meta = match item {
                    Ok(meta) => meta,
                    Err(error) if full_listing => return Err(error),
                    Err(error) => {
                        terminal_error = Some(Err(error));
                        break;
                    }
                };
                if early_prune {
                    if meta.size == 0 {
                        continue;
                    }
                    if metadata_predicate.as_ref().is_some_and(|predicate| {
                        matches!(predicate.matches(&meta), Ok(false))
                    }) {
                        continue;
                    }
                }
                if rejected_partition(&meta) {
                    continue;
                }
                heap_bytes = heap_bytes.saturating_add(meta_heap_bytes(&meta));
                reserve_listing_slot(&mut metas, heap_bytes, &reservation)?;
                metas.push(meta);
            }
            futures::stream::unfold(
                (metas.into_iter(), reservation),
                |(mut metas, reservation)| async move {
                    metas.next().map(|meta| (Ok(meta), (metas, reservation)))
                },
            )
            .chain(futures::stream::iter(terminal_error))
            .boxed()
        } else {
            listed.boxed()
        };
    let objects = listed
        .try_filter_map(move |object_meta| {
            futures::future::ready(if leading_matchers.is_empty() {
                Ok(Some(object_meta))
            } else {
                matches_leading_partitions(
                    &object_meta,
                    table_path,
                    &mut leading_matchers,
                )
                .map(|matched| matched.then_some(object_meta))
            })
        })
        .try_filter_map(move |object_meta| {
            futures::future::ready(match file_filter {
                Some(file_filter) => file_filter
                    .is_data_file(&object_meta)
                    .map(|keep| keep.then_some(object_meta)),
                None => Ok(Some(object_meta)),
            })
        })
        .try_filter(|object_meta| futures::future::ready(object_meta.size > 0))
        .try_filter_map(move |object_meta| {
            futures::future::ready(match &metadata_predicate {
                Some(predicate) => predicate
                    .matches(&object_meta)
                    .map(|keep| keep.then_some(object_meta)),
                None => Ok(Some(object_meta)),
            })
        });

    if partition_cols.is_empty() {
        assert_or_internal_err!(
            filters.is_empty(),
            "Got partition filters for unpartitioned table {}",
            table_path
        );

        // if no partition col => list all the files
        Ok(objects
            .try_filter_map(|object_meta| {
                futures::future::ready(object_meta_to_partitioned_file(
                    object_meta,
                    table_path.get_table_ref(),
                ))
            })
            .boxed())
    } else {
        let df_schema = DFSchema::from_unqualified_fields(
            partition_cols
                .iter()
                .map(|(n, d)| Field::new(n, d.clone(), true))
                .collect(),
            Default::default(),
        )?;

        Ok(objects
            .try_filter_map(move |object_meta| {
                futures::future::ready(try_into_partitioned_file(
                    object_meta,
                    partition_cols,
                    table_path,
                ))
            })
            .try_filter_map(move |pf| {
                futures::future::ready(filter_partitioned_file(pf, filters, &df_schema))
            })
            .boxed())
    }
}

/// A metadata-column predicate compiled once per listing and evaluated against every
/// [`ObjectMeta`] the listing returns, without opening any file.
///
/// The metadata columns (`_last_modified`, `_size`, `_location`) are materialized from
/// each `ObjectMeta` via [`MetadataColumn::to_scalar_value`], and the conjunction of the
/// filters is evaluated as a one-row batch. Reusing the same compiled expression across
/// every object (rather than recompiling per file) gives correct `>`, `>=`, `<`, `<=`,
/// `=`, `BETWEEN`, `IN`, `LIKE`, cast and NULL semantics identical to a row-level `WHERE`,
/// at the cost of one expression compilation per listing instead of one per file.
pub struct MetadataPredicate<'a> {
    cols: &'a [MetadataColumn],
    schema: SchemaRef,
    expr: Arc<dyn PhysicalExpr>,
}

impl<'a> MetadataPredicate<'a> {
    /// Compiles `filters` against `cols`, or returns `Ok(None)` when there is nothing to
    /// prune on (no metadata columns configured, or no filters to evaluate).
    ///
    /// `props` must be the caller's session-scoped [`ExecutionProps`] — a filter such as
    /// `_size > @threshold` uses a `ScalarVariable`, which only resolves through the
    /// session's variable providers, not a fresh, empty `ExecutionProps`.
    pub fn try_new(
        filters: &[Expr],
        cols: &'a [MetadataColumn],
        props: &ExecutionProps,
    ) -> Result<Option<Self>> {
        if cols.is_empty() {
            return Ok(None);
        }
        let Some(filter) = utils::conjunction(filters.iter().cloned()) else {
            return Ok(None);
        };

        let df_schema = DFSchema::from_unqualified_fields(
            cols.iter().map(MetadataColumn::field).collect(),
            Default::default(),
        )?;
        let expr = create_physical_expr(
            &filter,
            &df_schema,
            props,
            &PhysicalPlanningContext::default(),
        )?;

        Ok(Some(Self {
            cols,
            schema: Arc::clone(df_schema.inner()),
            expr,
        }))
    }

    /// Whether `object_meta` satisfies every predicate.
    ///
    /// A single object produces a single-row result. It is kept only on an explicit
    /// `TRUE`; a `NULL` (unknown) result prunes it, matching SQL `WHERE` semantics.
    pub fn matches(&self, object_meta: &ObjectMeta) -> Result<bool> {
        let arrays = self
            .cols
            .iter()
            .map(|col| col.to_scalar_value(object_meta).to_array())
            .collect::<Result<Vec<_>>>()?;
        let batch = RecordBatch::try_new(Arc::clone(&self.schema), arrays)?;

        let matches = self.expr.evaluate(&batch)?.into_array(1)?;
        let matches = matches.as_boolean();
        Ok(matches.is_valid(0) && matches.value(0))
    }
}

/// Evaluate metadata-column predicates against a single file's [`ObjectMeta`], without
/// opening the file. Returns `Some(object_meta)` when the object satisfies every
/// predicate, or `None` when it should be pruned.
///
/// A thin wrapper over [`MetadataPredicate`] for a caller that obtains an `ObjectMeta`
/// another way — e.g. a `HEAD` on a known object key instead of a listing — so it can
/// apply the identical prune before opening the file, and report the same predicates as
/// `Exact`. A listing that checks many objects should build a [`MetadataPredicate`]
/// directly instead, to compile the filter expression once rather than per object.
///
/// `props` must be the caller's session-scoped [`ExecutionProps`], for the reason given
/// on [`MetadataPredicate::try_new`]: a filter such as `_size > @threshold` resolves only
/// through the session's variable providers. Passing a fresh `ExecutionProps` makes such
/// a filter fail here while the equivalent row-level filter succeeds.
pub fn filter_by_metadata(
    object_meta: ObjectMeta,
    metadata_filters: &[Expr],
    metadata_cols: &[MetadataColumn],
    props: &ExecutionProps,
) -> Result<Option<ObjectMeta>> {
    match MetadataPredicate::try_new(metadata_filters, metadata_cols, props)? {
        Some(predicate) => Ok(predicate.matches(&object_meta)?.then_some(object_meta)),
        None => Ok(Some(object_meta)),
    }
}

fn object_meta_to_partitioned_file(
    object_meta: ObjectMeta,
    table_ref: &Option<TableReference>,
) -> Result<Option<PartitionedFile>> {
    Ok(Some(PartitionedFile {
        object_meta,
        arrow_schema: None,
        partition_values: vec![],
        range: None,
        statistics: None,
        ordering: None,
        extensions: FileExtensions::new(),
        metadata_size_hint: None,
        table_reference: table_ref.clone(),
    }))
}

/// Extract the partition values for the given `file_path` (in the given `table_path`)
/// associated to the partitions defined by `table_partition_cols`.
///
/// Partition values are percent-decoded to match Hive-style object-store paths
/// that encode special characters in path segments.
pub fn parse_partitions_for_path<'a, I>(
    table_path: &ListingTableUrl,
    file_path: &'a Path,
    table_partition_cols: I,
) -> Option<Vec<Cow<'a, str>>>
where
    I: IntoIterator<Item = &'a str>,
{
    let subpath = table_path.strip_prefix(file_path)?;

    let mut part_values = vec![];
    for (part, expected_partition) in subpath.zip(table_partition_cols) {
        match partition_directory_value(part, expected_partition) {
            Some(value) => part_values.push(value),
            None => {
                debug!(
                    "Ignoring file: file_path='{file_path}', table_path='{table_path}', part='{part}', partition_col='{expected_partition}'",
                );
                return None;
            }
        }
    }
    Some(part_values)
}

/// The percent-decoded value of `col` in the directory name `<col>=<value>`, or `None`
/// for another name.
fn partition_directory_value<'a>(name: &'a str, col: &str) -> Option<Cow<'a, str>> {
    let (name, value) = name.split_once('=')?;
    (name == col).then(|| {
        // Preserve the original value if percent-decoding produces invalid UTF-8.
        percent_decode_str(value)
            .decode_utf8()
            .unwrap_or(Cow::Borrowed(value))
    })
}

/// Describe a partition as a (path, depth, files) tuple for easier assertions
pub fn describe_partition(partition: &Partition) -> (&str, usize, Vec<&str>) {
    (
        partition.path.as_ref(),
        partition.depth,
        partition
            .files
            .as_ref()
            .map(|f| f.iter().map(|f| f.location.filename().unwrap()).collect())
            .unwrap_or_default(),
    )
}

#[cfg(test)]
mod tests {
    use datafusion_datasource::file_groups::FileGroup;
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};
    use std::ops::Not;

    use super::*;
    use chrono::TimeZone;
    use datafusion_expr::{case, col};

    #[test]
    fn listing_capacity_uses_the_available_pool_budget() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(800_000));
        let reservation = MemoryConsumer::new("listing growth test").register(&pool);
        let mut values = Vec::<usize>::new();
        for value in 0..65_536 {
            reserve_listing_slot(&mut values, 0, &reservation)
                .expect("the initial entries fit in the memory pool");
            values.push(value);
        }
        reserve_listing_slot(&mut values, 0, &reservation)
            .expect("another entry fits within the remaining pool budget");
        assert!(
            values.capacity() >= 90_000,
            "capacity: {}",
            values.capacity()
        );
    }

    fn meta_at(path: &str, size: u64, year: i32) -> ObjectMeta {
        ObjectMeta {
            location: Path::from(path),
            last_modified: chrono::Utc.with_ymd_and_hms(year, 1, 1, 0, 0, 0).unwrap(),
            size,
            e_tag: None,
            version: None,
        }
    }

    fn ts_lit(year: i32) -> Expr {
        let dt = chrono::Utc.with_ymd_and_hms(year, 1, 1, 0, 0, 0).unwrap();
        lit(ScalarValue::TimestampMicrosecond(
            Some(dt.timestamp_micros()),
            Some("UTC".into()),
        ))
    }

    /// Compiles `filters` against `cols` and evaluates them against `meta`, matching
    /// `pruned_partition_list_with_metadata`'s per-object check.
    fn keeps(meta: &ObjectMeta, filters: &[Expr], cols: &[MetadataColumn]) -> bool {
        match MetadataPredicate::try_new(filters, cols, &ExecutionProps::new())
            .expect("compile predicate")
        {
            Some(predicate) => predicate.matches(meta).expect("eval"),
            None => true,
        }
    }

    #[test]
    fn filter_by_metadata_prunes_stale_last_modified() {
        // Reproduces github.com/spiceai/spiceai#14264: a file whose mtime is below the
        // watermark must be pruned from the listing, never opened.
        let cols = [MetadataColumn::LastModified];
        let filters = [col("_last_modified").gt(ts_lit(2023))];

        assert!(
            !keeps(&meta_at("old.jsonl.gz", 10, 2020), &filters, &cols),
            "2020 file must be pruned by > 2023"
        );
        assert!(
            keeps(&meta_at("new.jsonl.gz", 10, 2024), &filters, &cols),
            "2024 file must survive > 2023"
        );
    }

    #[test]
    fn filter_by_metadata_prunes_by_size() {
        let cols = [MetadataColumn::Size];
        let filters = [col("_size").lt(lit(100u64))];
        assert!(!keeps(&meta_at("big", 500, 2024), &filters, &cols));
        assert!(keeps(&meta_at("small", 50, 2024), &filters, &cols));
    }

    #[test]
    fn filter_by_metadata_between_bounds() {
        let cols = [MetadataColumn::LastModified];
        let filters = [col("_last_modified").between(ts_lit(2022), ts_lit(2025))];
        assert!(keeps(&meta_at("in", 10, 2023), &filters, &cols));
        assert!(!keeps(&meta_at("out", 10, 2019), &filters, &cols));
    }

    #[test]
    fn filter_by_metadata_null_comparison_prunes() {
        // `_last_modified > NULL` is unknown → the file is pruned, matching `WHERE` semantics.
        let cols = [MetadataColumn::LastModified];
        let null_ts = lit(ScalarValue::TimestampMicrosecond(None, Some("UTC".into())));
        let filters = [col("_last_modified").gt(null_ts)];
        assert!(!keeps(&meta_at("f", 10, 2024), &filters, &cols));
    }

    #[test]
    fn filter_by_metadata_noop_without_filters_or_cols() {
        let cols = [MetadataColumn::LastModified];
        // No filters → file kept.
        assert!(keeps(&meta_at("f", 10, 2020), &[], &cols));
        // No metadata columns configured → nothing to prune on, file kept.
        assert!(keeps(
            &meta_at("f", 10, 2020),
            &[col("_last_modified").gt(ts_lit(2099))],
            &[]
        ));
    }

    #[test]
    fn test_split_files() {
        let new_partitioned_file = |path: &str| PartitionedFile::new(path.to_owned(), 10);
        let files = FileGroup::new(vec![
            new_partitioned_file("a"),
            new_partitioned_file("b"),
            new_partitioned_file("c"),
            new_partitioned_file("d"),
            new_partitioned_file("e"),
        ]);

        let chunks = files.clone().split_files(1);
        assert_eq!(1, chunks.len());
        assert_eq!(5, chunks[0].len());

        let chunks = files.clone().split_files(2);
        assert_eq!(2, chunks.len());
        assert_eq!(3, chunks[0].len());
        assert_eq!(2, chunks[1].len());

        let chunks = files.clone().split_files(5);
        assert_eq!(5, chunks.len());
        assert_eq!(1, chunks[0].len());
        assert_eq!(1, chunks[1].len());
        assert_eq!(1, chunks[2].len());
        assert_eq!(1, chunks[3].len());
        assert_eq!(1, chunks[4].len());

        let chunks = files.clone().split_files(123);
        assert_eq!(5, chunks.len());
        assert_eq!(1, chunks[0].len());
        assert_eq!(1, chunks[1].len());
        assert_eq!(1, chunks[2].len());
        assert_eq!(1, chunks[3].len());
        assert_eq!(1, chunks[4].len());

        let empty_group = FileGroup::default();
        let chunks = empty_group.split_files(2);
        assert_eq!(0, chunks.len());
    }

    #[test]
    fn test_parse_partitions_for_path() {
        assert_eq!(
            Some(vec![] as Vec<Cow<'_, str>>),
            parse_partitions_for_path(
                &ListingTableUrl::parse("file:///bucket/mytable").unwrap(),
                &Path::from("bucket/mytable/file.csv"),
                vec![]
            )
        );
        assert_eq!(
            None,
            parse_partitions_for_path(
                &ListingTableUrl::parse("file:///bucket/othertable").unwrap(),
                &Path::from("bucket/mytable/file.csv"),
                vec![]
            )
        );
        assert_eq!(
            None,
            parse_partitions_for_path(
                &ListingTableUrl::parse("file:///bucket/mytable").unwrap(),
                &Path::from("bucket/mytable/file.csv"),
                vec!["mypartition"]
            )
        );
        assert_eq!(
            Some(vec![Cow::Borrowed("v1")]),
            parse_partitions_for_path(
                &ListingTableUrl::parse("file:///bucket/mytable").unwrap(),
                &Path::from("bucket/mytable/mypartition=v1/file.csv"),
                vec!["mypartition"]
            )
        );
        for (path, column, expected) in [
            (
                "bucket/mytable/mypartition=v%2F1/file.csv",
                "mypartition",
                "v/1",
            ),
            (
                "bucket/mytable/name=John%20Doe/file.csv",
                "name",
                "John Doe",
            ),
            (
                "bucket/mytable/mypartition=test%20dir%2Ffile/file.csv",
                "mypartition",
                "test dir/file",
            ),
            (
                "bucket/mytable/mypartition=%C3%A9/file.csv",
                "mypartition",
                "é",
            ),
            (
                "bucket/mytable/mypartition=%FF/file.csv",
                "mypartition",
                "%FF",
            ),
        ] {
            assert_eq!(
                Some(vec![Cow::Borrowed(expected)]),
                parse_partitions_for_path(
                    &ListingTableUrl::parse("file:///bucket/mytable").unwrap(),
                    &Path::parse(path).unwrap(),
                    vec![column]
                )
            );
        }
        assert_eq!(
            Some(vec![Cow::Borrowed("v1")]),
            parse_partitions_for_path(
                &ListingTableUrl::parse("file:///bucket/mytable/").unwrap(),
                &Path::from("bucket/mytable/mypartition=v1/file.csv"),
                vec!["mypartition"]
            )
        );
        // Only hive style partitioning supported for now:
        assert_eq!(
            None,
            parse_partitions_for_path(
                &ListingTableUrl::parse("file:///bucket/mytable").unwrap(),
                &Path::from("bucket/mytable/v1/file.csv"),
                vec!["mypartition"]
            )
        );
        assert_eq!(
            Some(vec![Cow::Borrowed("v1"), Cow::Borrowed("v2")]),
            parse_partitions_for_path(
                &ListingTableUrl::parse("file:///bucket/mytable").unwrap(),
                &Path::from("bucket/mytable/mypartition=v1/otherpartition=v2/file.csv"),
                vec!["mypartition", "otherpartition"]
            )
        );
        assert_eq!(
            Some(vec![Cow::Borrowed("v1")]),
            parse_partitions_for_path(
                &ListingTableUrl::parse("file:///bucket/mytable").unwrap(),
                &Path::from("bucket/mytable/mypartition=v1/otherpartition=v2/file.csv"),
                vec!["mypartition"]
            )
        );
    }

    #[test]
    fn test_try_into_partitioned_file_valid_partition() {
        let table_path = ListingTableUrl::parse("file:///bucket/mytable").unwrap();
        let partition_cols = vec![("year_month".to_string(), DataType::Utf8)];
        let meta = ObjectMeta {
            location: Path::from("bucket/mytable/year_month=2024-01/data.parquet"),
            last_modified: chrono::Utc::now(),
            size: 100,
            e_tag: None,
            version: None,
        };

        let result =
            try_into_partitioned_file(meta, &partition_cols, &table_path).unwrap();
        assert!(result.is_some());
        let pf = result.unwrap();
        assert_eq!(pf.partition_values.len(), 1);
        assert_eq!(
            pf.partition_values[0],
            ScalarValue::Utf8(Some("2024-01".to_string()))
        );
    }

    #[test]
    fn test_try_into_partitioned_file_decodes_partition_value() {
        let table_path = ListingTableUrl::parse("file:///bucket/mytable").unwrap();
        let partition_cols = vec![("category".to_string(), DataType::Utf8)];
        let meta = ObjectMeta {
            location: Path::parse(
                "bucket/mytable/category=Electronics%2FComputers/data.parquet",
            )
            .unwrap(),
            last_modified: chrono::Utc::now(),
            size: 100,
            e_tag: None,
            version: None,
        };

        let result =
            try_into_partitioned_file(meta, &partition_cols, &table_path).unwrap();
        assert!(result.is_some());
        let pf = result.unwrap();
        assert_eq!(pf.partition_values.len(), 1);
        assert_eq!(
            pf.partition_values[0],
            ScalarValue::Utf8(Some("Electronics/Computers".to_string()))
        );
    }

    #[test]
    fn test_try_into_partitioned_file_null_partition() {
        let table_path = ListingTableUrl::parse("file:///bucket/mytable").unwrap();
        // A type the placeholder cannot be parsed as, which is how this used to fail.
        let partition_cols = vec![("day".to_string(), DataType::Date32)];
        let meta = ObjectMeta {
            location: Path::from(
                "bucket/mytable/day=__HIVE_DEFAULT_PARTITION__/data.parquet",
            ),
            last_modified: chrono::Utc::now(),
            size: 100,
            e_tag: None,
            version: None,
        };

        let pf = try_into_partitioned_file(meta, &partition_cols, &table_path)
            .unwrap()
            .expect("file should be listed");

        assert_eq!(pf.partition_values, vec![ScalarValue::Date32(None)]);
    }

    #[test]
    fn test_try_into_partitioned_file_other_partition_name_is_literal() {
        let table_path = ListingTableUrl::parse("file:///bucket/mytable").unwrap();
        let partition_cols = vec![("category".to_string(), DataType::Utf8)];
        let meta = ObjectMeta {
            location: Path::from("bucket/mytable/category=MY_NULL/data.parquet"),
            last_modified: chrono::Utc::now(),
            size: 100,
            e_tag: None,
            version: None,
        };

        let pf = try_into_partitioned_file(meta, &partition_cols, &table_path)
            .unwrap()
            .expect("file should be listed");

        assert_eq!(
            pf.partition_values,
            vec![ScalarValue::Utf8(Some("MY_NULL".to_string()))]
        );
    }

    #[test]
    fn test_try_into_partitioned_file_root_file_skipped() {
        // File in root directory (not inside any partition path) should be
        // skipped — this is the case where a stale file exists from before
        // hive partitioning was added.
        let table_path = ListingTableUrl::parse("file:///bucket/mytable").unwrap();
        let partition_cols = vec![("year_month".to_string(), DataType::Utf8)];
        let meta = ObjectMeta {
            location: Path::from("bucket/mytable/data.parquet"),
            last_modified: chrono::Utc::now(),
            size: 100,
            e_tag: None,
            version: None,
        };

        let result =
            try_into_partitioned_file(meta, &partition_cols, &table_path).unwrap();
        assert!(
            result.is_none(),
            "Files outside partition structure should be skipped"
        );
    }

    #[test]
    fn test_try_into_partitioned_file_wrong_partition_name() {
        // File in a directory that doesn't match the expected partition column
        let table_path = ListingTableUrl::parse("file:///bucket/mytable").unwrap();
        let partition_cols = vec![("year_month".to_string(), DataType::Utf8)];
        let meta = ObjectMeta {
            location: Path::from("bucket/mytable/wrong_col=2024-01/data.parquet"),
            last_modified: chrono::Utc::now(),
            size: 100,
            e_tag: None,
            version: None,
        };

        let result =
            try_into_partitioned_file(meta, &partition_cols, &table_path).unwrap();
        assert!(
            result.is_none(),
            "Files with wrong partition column name should be skipped"
        );
    }

    #[test]
    fn test_try_into_partitioned_file_multiple_partitions() {
        let table_path = ListingTableUrl::parse("file:///bucket/mytable").unwrap();
        let partition_cols = vec![
            ("year".to_string(), DataType::Utf8),
            ("month".to_string(), DataType::Utf8),
        ];
        let meta = ObjectMeta {
            location: Path::from("bucket/mytable/year=2024/month=01/data.parquet"),
            last_modified: chrono::Utc::now(),
            size: 100,
            e_tag: None,
            version: None,
        };

        let result =
            try_into_partitioned_file(meta, &partition_cols, &table_path).unwrap();
        assert!(result.is_some());
        let pf = result.unwrap();
        assert_eq!(pf.partition_values.len(), 2);
        assert_eq!(
            pf.partition_values[0],
            ScalarValue::Utf8(Some("2024".to_string()))
        );
        assert_eq!(
            pf.partition_values[1],
            ScalarValue::Utf8(Some("01".to_string()))
        );
    }

    #[test]
    fn test_try_into_partitioned_file_partial_partition_skipped() {
        // File has first partition but not second — should be skipped
        let table_path = ListingTableUrl::parse("file:///bucket/mytable").unwrap();
        let partition_cols = vec![
            ("year".to_string(), DataType::Utf8),
            ("month".to_string(), DataType::Utf8),
        ];
        let meta = ObjectMeta {
            location: Path::from("bucket/mytable/year=2024/data.parquet"),
            last_modified: chrono::Utc::now(),
            size: 100,
            e_tag: None,
            version: None,
        };

        let result =
            try_into_partitioned_file(meta, &partition_cols, &table_path).unwrap();
        // File has year=2024 but no month= directory — parse_partitions_for_path
        // returns None because the path component "data.parquet" doesn't match
        // the expected "month=..." pattern.
        assert!(
            result.is_none(),
            "Files with incomplete partition structure should be skipped"
        );
    }

    #[test]
    fn test_expr_applicable_for_cols() {
        assert!(expr_applicable_for_cols(
            &["c1"],
            &Expr::eq(col("c1"), lit("value"))
        ));
        assert!(!expr_applicable_for_cols(
            &["c1"],
            &Expr::eq(col("c2"), lit("value"))
        ));
        assert!(!expr_applicable_for_cols(
            &["c1"],
            &Expr::eq(col("c1"), col("c2"))
        ));
        assert!(expr_applicable_for_cols(
            &["c1", "c2"],
            &Expr::eq(col("c1"), col("c2"))
        ));
        assert!(expr_applicable_for_cols(
            &["c1", "c2"],
            &(Expr::eq(col("c1"), col("c2").alias("c2_alias"))).not()
        ));
        assert!(expr_applicable_for_cols(
            &["c1", "c2"],
            &(case(col("c1"))
                .when(lit("v1"), lit(true))
                .otherwise(lit(false))
                .expect("valid case expr"))
        ));
        // static expression not relevant in this context but we
        // test it as an edge case anyway in case we want to generalize
        // this helper function
        assert!(expr_applicable_for_cols(&[], &lit(true)));
    }

    #[test]
    fn a_plain_value_does_not_prove_one_directory_spelling() {
        let columns = [("part".to_string(), DataType::Utf8)];
        #[expect(
            deprecated,
            reason = "check the compatibility helper's conservative result"
        )]
        let prefix = evaluate_partition_prefix(&columns, &[col("part").eq(lit("plain"))]);
        assert_eq!(prefix, None);
    }

    #[test]
    fn directory_matching_does_not_retain_every_streamed_directory() {
        let data_type = DataType::Utf8;
        let mut matcher = PartitionDirectoryMatcher::new(
            "part",
            &data_type,
            &col("part").eq(lit("chosen")),
        )
        .expect("valid matcher");
        assert!(matcher.matches("part=chosen").expect("valid partition"));
        for index in 0..20_000 {
            assert!(
                !matcher
                    .matches(&format!("part={index}"))
                    .expect("valid partition")
            );
        }
        assert!(matcher.matched.len() <= 4096);
        assert!(matcher.matches("part=chosen").expect("valid partition"));
    }
}
