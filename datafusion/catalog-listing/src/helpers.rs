// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Helper functions for the table implementation

use std::borrow::Cow;
use std::sync::Arc;

use crate::ListingFileFilter;
use datafusion_catalog::Session;
use datafusion_common::{
    HashMap, Result, ScalarValue, TableReference, assert_or_internal_err,
};
use datafusion_datasource::PartitionedFile;
use datafusion_datasource::metadata::MetadataColumn;
use datafusion_datasource::{FileExtensions, ListingTableUrl};
use datafusion_expr::{BinaryExpr, Operator, lit, utils};

use arrow::{
    array::{Array, AsArray},
    datatypes::{DataType, Field, Metadata, SchemaRef},
    record_batch::RecordBatch,
    temporal_conversions::MILLISECONDS_IN_DAY,
};
use datafusion_execution::cache::TableScopedPath;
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
use object_store::{ObjectMeta, ObjectStore};
use percent_encoding::percent_decode_str;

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

/// Returns the path of the partition directories that `filters` select, relative to
/// the table, as far as it is known without listing the table.
///
/// The path ends before the first partition column that `filters` do not hold to one
/// value, or whose value does not have one directory name: `a=b` is `x=a=b` or
/// `x=a%3Db`, depending on the writer.
pub fn evaluate_partition_prefix<'a>(
    partition_cols: &'a [(String, DataType)],
    filters: &'a [Expr],
) -> Option<Path> {
    let mut partition_values = HashMap::new();
    for filter in filters {
        populate_partition_values(&mut partition_values, filter);
    }

    let mut parts = Vec::with_capacity(partition_cols.len());
    for (p, _) in partition_cols {
        let Some(PartitionValue::Single(val)) = partition_values.get(p.as_str()) else {
            break;
        };
        let Some(directory) = only_directory_name(p, val) else {
            break;
        };
        parts.push(directory);
    }

    if parts.is_empty() {
        None
    } else {
        Some(Path::from_iter(parts))
    }
}

/// The name of the directory that holds the rows of `col = val`, or `None` when
/// writers do not agree on it.
fn only_directory_name(col: &str, val: &ScalarValue) -> Option<String> {
    if let ScalarValue::Dictionary(_, val) = val {
        return only_directory_name(col, val);
    }
    // Every writer, and `object_store`, leaves these characters as they are. Which of
    // the others are percent-encoded differs between them.
    let is_plain = |text: &str| {
        text.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    };
    let data_type = val.data_type();
    // The text of another type is not what a writer names the directory: that of a
    // timestamp is a count of units, that of a `Date64` leaves out the time.
    let has_plain_text = match val {
        ScalarValue::Date64(Some(ms)) => ms % MILLISECONDS_IN_DAY == 0,
        _ => {
            data_type.is_string()
                || data_type.is_numeric()
                || matches!(data_type, DataType::Boolean | DataType::Date32)
        }
    };
    let text = val.to_string();
    (has_plain_text && is_plain(col) && is_plain(&text)).then(|| format!("{col}={text}"))
}

/// Returns the paths below which the files that `filters` select are, relative to the
/// table. An empty path is the whole table.
///
/// Where the name of a partition's directory is not known, this lists the directories
/// beside it, not the files in them, and keeps those whose value `filters` accept. A
/// table whose files are in the list-files cache needs neither.
async fn partition_prefixes(
    ctx: &dyn Session,
    store: &dyn ObjectStore,
    table_path: &ListingTableUrl,
    partition_cols: &[(String, DataType)],
    filters: &[Expr],
) -> Result<Vec<Path>> {
    let mut partition_values = HashMap::new();
    for filter in filters {
        populate_partition_values(&mut partition_values, filter);
    }

    let null_partition_name = ctx
        .config_options()
        .execution
        .listing_table_hive_default_partition_name
        .as_str();
    let is_cached = || {
        let cache = ctx.runtime_env().cache_manager.get_list_files_cache();
        cache.is_some_and(|cache| {
            cache.contains_key(&TableScopedPath {
                table: table_path.get_table_ref().clone(),
                path: table_path.prefix().clone(),
            })
        })
    };

    let mut prefixes = vec![Path::default()];
    let mut remaining = partition_cols;
    loop {
        if let Some(known) = evaluate_partition_prefix(remaining, filters) {
            remaining = &remaining[known.parts_count()..];
            for prefix in &mut prefixes {
                *prefix = Path::from_iter(prefix.parts().chain(known.parts()));
            }
        }

        let Some(((col, data_type), rest)) = remaining.split_first() else {
            break;
        };
        let Some(PartitionValue::Single(val)) = partition_values.get(col.as_str()) else {
            break;
        };
        if is_cached() {
            break;
        }
        remaining = rest;

        let filter = Expr::Column(Column::from_name(col)).eq(lit((*val).clone()));
        let mut matching = vec![];
        for prefix in &prefixes {
            let parent =
                Path::from_iter(table_path.prefix().parts().chain(prefix.parts()));
            let parent = Some(&parent).filter(|p| !p.as_ref().is_empty());
            let directories = match store.list_with_delimiter(parent).await {
                Ok(listed) => listed.common_prefixes,
                Err(
                    object_store::Error::NotImplemented { .. }
                    | object_store::Error::NotSupported { .. },
                ) => return Ok(prefixes),
                Err(e) => return Err(e.into()),
            };
            for directory in matching_directories(
                &directories,
                col,
                data_type,
                &filter,
                null_partition_name,
            )? {
                matching.push(Path::from_iter(
                    prefix.parts().chain(directory.parts().next_back()),
                ));
            }
        }
        prefixes = matching;
    }
    Ok(prefixes)
}

/// The `directories` that are partitions of `col` whose value `filter` accepts, or
/// whose value cannot be read as `data_type` or compared: that is an error only if
/// there is a file in them.
fn matching_directories<'a>(
    directories: &'a [Path],
    col: &str,
    data_type: &DataType,
    filter: &Expr,
    null_partition_name: &str,
) -> Result<Vec<&'a Path>> {
    let schema = DFSchema::from_unqualified_fields(
        vec![Field::new(col, data_type.clone(), true)].into(),
        Metadata::new(),
    )?;
    let filter = create_physical_expr(
        filter,
        &schema,
        &ExecutionProps::new(),
        &PhysicalPlanningContext::default(),
    )?;

    let mut matching = vec![];
    for directory in directories {
        let value = directory
            .filename()
            .and_then(|name| partition_directory_value(name, col));
        let Some(value) = value else {
            continue;
        };
        match parse_partition_value(value, data_type, null_partition_name) {
            Ok(value) => {
                let batch = RecordBatch::try_new(
                    Arc::clone(schema.inner()),
                    vec![value.to_array()?],
                )?;
                if is_true(filter.as_ref(), &batch).unwrap_or(true) {
                    matching.push(directory);
                }
            }
            Err(_) => matching.push(directory),
        }
    }
    Ok(matching)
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
///
/// A partition directory named `null_partition_name` is read as NULL; see
/// [`ExecutionOptions::listing_table_hive_default_partition_name`].
///
/// [`ExecutionOptions::listing_table_hive_default_partition_name`]: datafusion_common::config::ExecutionOptions::listing_table_hive_default_partition_name
fn try_into_partitioned_file(
    object_meta: ObjectMeta,
    partition_cols: &[(String, DataType)],
    table_path: &ListingTableUrl,
    null_partition_name: &str,
) -> Result<Option<PartitionedFile>> {
    let cols = partition_cols.iter().map(|(name, _)| name.as_str());
    let parsed = parse_partitions_for_path(table_path, &object_meta.location, cols);

    let Some(parsed) = parsed else {
        // parse_partitions_for_path already logs a debug message
        return Ok(None);
    };

    let partition_values = parsed
        .into_iter()
        .zip(partition_cols)
        .map(|(parsed, (_, datatype))| {
            parse_partition_value(parsed, datatype, null_partition_name)
        })
        .collect::<Result<Vec<_>>>()?;

    let mut pf: PartitionedFile = object_meta.into();
    pf.partition_values = partition_values;
    pf.table_reference.clone_from(table_path.get_table_ref());

    Ok(Some(pf))
}

/// Reads a decoded partition value as `data_type`.
///
/// A value named `null_partition_name` is read as NULL; an empty name matches none.
fn parse_partition_value(
    value: Cow<'_, str>,
    data_type: &DataType,
    null_partition_name: &str,
) -> Result<ScalarValue> {
    if !null_partition_name.is_empty() && value == null_partition_name {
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
    let prefixes =
        partition_prefixes(ctx, store, table_path, partition_cols, filters).await?;

    let metadata_predicate = MetadataPredicate::try_new(
        metadata_filters,
        metadata_cols,
        ctx.execution_props(),
    )?;

    let mut listings = Vec::with_capacity(prefixes.len());
    for prefix in prefixes {
        let prefix = Some(prefix).filter(|p| !p.as_ref().is_empty());
        listings.push(
            table_path
                .list_prefixed_files(ctx, store, prefix, file_extension)
                .await?,
        );
    }

    let objects = futures::stream::iter(listings)
        .flatten()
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
                    table_path.get_table_ref().as_ref(),
                ))
            })
            .boxed())
    } else {
        let df_schema = DFSchema::from_unqualified_fields(
            partition_cols
                .iter()
                .map(|(n, d)| Field::new(n, d.clone(), true))
                .collect(),
            Metadata::new(),
        )?;

        let null_partition_name = ctx
            .config_options()
            .execution
            .listing_table_hive_default_partition_name
            .as_str();

        Ok(objects
            .try_filter_map(move |object_meta| {
                futures::future::ready(try_into_partitioned_file(
                    object_meta,
                    partition_cols,
                    table_path,
                    null_partition_name,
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
            Metadata::default(),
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
    table_ref: Option<&TableReference>,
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
        table_reference: table_ref.cloned(),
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
    use datafusion_common::config::HIVE_DEFAULT_PARTITION_NAME;
    use datafusion_datasource::file_groups::FileGroup;
    use std::ops::Not;

    use super::*;
    use chrono::TimeZone;
    use datafusion_expr::{case, col};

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

        let result = try_into_partitioned_file(
            meta,
            &partition_cols,
            &table_path,
            HIVE_DEFAULT_PARTITION_NAME,
        )
        .unwrap();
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

        let result = try_into_partitioned_file(
            meta,
            &partition_cols,
            &table_path,
            HIVE_DEFAULT_PARTITION_NAME,
        )
        .unwrap();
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

        let pf = try_into_partitioned_file(
            meta,
            &partition_cols,
            &table_path,
            HIVE_DEFAULT_PARTITION_NAME,
        )
        .unwrap()
        .expect("file should be listed");

        assert_eq!(pf.partition_values, vec![ScalarValue::Date32(None)]);
    }

    #[test]
    fn test_try_into_partitioned_file_null_partition_name_not_matched() {
        let table_path = ListingTableUrl::parse("file:///bucket/mytable").unwrap();
        let partition_cols = vec![("category".to_string(), DataType::Utf8)];
        let meta = ObjectMeta {
            location: Path::from(
                "bucket/mytable/category=__HIVE_DEFAULT_PARTITION__/data.parquet",
            ),
            last_modified: chrono::Utc::now(),
            size: 100,
            e_tag: None,
            version: None,
        };

        // The empty name turns the mapping off, leaving the directory name as the value.
        let pf = try_into_partitioned_file(meta, &partition_cols, &table_path, "")
            .unwrap()
            .expect("file should be listed");

        assert_eq!(
            pf.partition_values,
            vec![ScalarValue::Utf8(Some(
                "__HIVE_DEFAULT_PARTITION__".to_string()
            ))]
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

        let result = try_into_partitioned_file(
            meta,
            &partition_cols,
            &table_path,
            HIVE_DEFAULT_PARTITION_NAME,
        )
        .unwrap();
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

        let result = try_into_partitioned_file(
            meta,
            &partition_cols,
            &table_path,
            HIVE_DEFAULT_PARTITION_NAME,
        )
        .unwrap();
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

        let result = try_into_partitioned_file(
            meta,
            &partition_cols,
            &table_path,
            HIVE_DEFAULT_PARTITION_NAME,
        )
        .unwrap();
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

        let result = try_into_partitioned_file(
            meta,
            &partition_cols,
            &table_path,
            HIVE_DEFAULT_PARTITION_NAME,
        )
        .unwrap();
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
    fn test_evaluate_partition_prefix() {
        let partitions = &[
            ("a".to_string(), DataType::Utf8),
            ("b".to_string(), DataType::Int16),
            ("c".to_string(), DataType::Boolean),
        ];

        assert_eq!(
            evaluate_partition_prefix(partitions, &[col("a").eq(lit("foo"))]),
            Some(Path::from("a=foo")),
        );

        assert_eq!(
            evaluate_partition_prefix(partitions, &[lit("foo").eq(col("a"))]),
            Some(Path::from("a=foo")),
        );

        assert_eq!(
            evaluate_partition_prefix(
                partitions,
                &[col("a").eq(lit("Electronics/Computers"))],
            ),
            None,
        );

        assert_eq!(
            evaluate_partition_prefix(partitions, &[col("a").eq(lit("John Doe"))]),
            None,
        );

        // the directory of these values is spelled differently by different writers
        for value in ["x=y", "a+b", "a~b", "it's", "é"] {
            let filters = [col("a").eq(lit(value))];
            assert_eq!(evaluate_partition_prefix(partitions, &filters), None);
        }

        // a timestamp's text is a number, its directory is named by a date and time
        let timestamp = lit(ScalarValue::TimestampSecond(Some(1), None));
        assert_eq!(
            evaluate_partition_prefix(partitions, &[col("a").eq(timestamp)]),
            None,
        );

        assert_eq!(
            evaluate_partition_prefix(
                partitions,
                &[col("a").eq(lit("foo")).and(col("b").eq(lit("John Doe")))],
            ),
            Some(Path::from("a=foo")),
        );

        assert_eq!(
            evaluate_partition_prefix(
                partitions,
                &[col("a").eq(lit("foo")).and(col("b").eq(lit("bar")))],
            ),
            Some(Path::from("a=foo/b=bar")),
        );

        assert_eq!(
            evaluate_partition_prefix(
                partitions,
                // list of filters should be evaluated as AND
                &[col("a").eq(lit("foo")), col("b").eq(lit("bar")),],
            ),
            Some(Path::from("a=foo/b=bar")),
        );

        assert_eq!(
            evaluate_partition_prefix(
                partitions,
                &[col("a")
                    .eq(lit("foo"))
                    .and(col("b").eq(lit("1")))
                    .and(col("c").eq(lit("true")))],
            ),
            Some(Path::from("a=foo/b=1/c=true")),
        );

        // no prefix when filter is empty
        assert_eq!(evaluate_partition_prefix(partitions, &[]), None);

        // b=foo results in no prefix because a is not restricted
        assert_eq!(
            evaluate_partition_prefix(partitions, &[Expr::eq(col("b"), lit("foo"))]),
            None,
        );

        // a=foo and c=baz only results in preifx a=foo because b is not restricted
        assert_eq!(
            evaluate_partition_prefix(
                partitions,
                &[col("a").eq(lit("foo")).and(col("c").eq(lit("baz")))],
            ),
            Some(Path::from("a=foo")),
        );

        // partition with multiple values results in no prefix
        assert_eq!(
            evaluate_partition_prefix(
                partitions,
                &[Expr::and(col("a").eq(lit("foo")), col("a").eq(lit("bar")))],
            ),
            None,
        );

        // no prefix because partition a is not restricted to a single literal
        assert_eq!(
            evaluate_partition_prefix(
                partitions,
                &[Expr::or(col("a").eq(lit("foo")), col("a").eq(lit("bar")))],
            ),
            None,
        );
        assert_eq!(
            evaluate_partition_prefix(partitions, &[col("b").lt(lit(5))],),
            None,
        );
    }

    #[test]
    fn test_evaluate_date_partition_prefix() {
        let partitions = &[("a".to_string(), DataType::Date32)];
        assert_eq!(
            evaluate_partition_prefix(
                partitions,
                &[col("a").eq(Expr::Literal(ScalarValue::Date32(Some(3)), None))],
            ),
            Some(Path::from("a=1970-01-04")),
        );

        let partitions = &[("a".to_string(), DataType::Date64)];
        assert_eq!(
            evaluate_partition_prefix(
                partitions,
                &[col("a").eq(Expr::Literal(
                    ScalarValue::Date64(Some(4 * 24 * 60 * 60 * 1000)),
                    None
                )),],
            ),
            Some(Path::from("a=1970-01-05")),
        );
        assert_eq!(
            evaluate_partition_prefix(
                partitions,
                &[col("a").eq(lit(ScalarValue::Date64(Some(1))))],
            ),
            None,
        );
    }
}
