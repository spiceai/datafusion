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

use arrow::datatypes::{DataType, SchemaRef};
use datafusion_catalog::Session;
use datafusion_common::plan_err;
use datafusion_datasource::ListingTableUrl;
use datafusion_datasource::file_format::FileFormat;
use datafusion_datasource::metadata::MetadataColumn;
use datafusion_expr::{Partitioning, SortExpr};
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt, future};
use itertools::AllEqualValueError;
use itertools::Itertools;
use object_store::ObjectMeta;
use parquet::arrow::async_reader::ObjectVersionType;
use std::collections::HashSet;
use std::fmt::Debug;
use std::sync::Arc;

/// Decides which listed objects are a [`crate::ListingTable`]'s data files,
/// beyond the [`ListingOptions::file_extension`] suffix (Spice extension).
///
/// A suffix cannot describe every layout. A Hive table often stores
/// extensionless data objects (`000000_0`) next to job markers (`_SUCCESS`,
/// `.crc`), and no suffix accepts the first without the second. Leaving the
/// extension empty and deciding here keeps such a table on the regular listing
/// path, so its scans keep per-file statistics, partition pruning and file
/// splitting.
///
/// The filter sees each listed object that matches the extension, zero-byte
/// objects included, before the object's partition values are parsed and
/// before any of its bytes are read. It applies wherever the table lists files:
/// scans, inserts, and schema and partition inference. An error fails the
/// listing, for an object that must not be silently left out. A zero-byte
/// object the filter accepts is still never read.
pub trait ListingFileFilter: Debug + Send + Sync {
    /// Returns whether `object` is one of the table's data files.
    fn is_data_file(&self, object: &ObjectMeta) -> datafusion_common::Result<bool>;

    /// Returns whether the files an insert writes are data files to this
    /// filter.
    ///
    /// An insert names each file it writes `<write id>_<n>.<file_extension>`,
    /// or `<partition directories>/<write id>.<file_extension>` in a
    /// partitioned table, where the write id is 16 random alphanumeric
    /// characters and `file_extension` is the format's
    /// [`FileFormat::get_ext`]. An insert into a table whose filter does not
    /// accept those files fails before it writes anything, because no later
    /// scan would read the inserted rows.
    fn accepts_inserted_files(&self, file_extension: &str) -> bool;
}

/// Options for creating a [`crate::ListingTable`]
#[derive(Clone, Debug)]
pub struct ListingOptions {
    /// A suffix on which files should be filtered (leave empty to
    /// keep all files on the path)
    pub file_extension: String,
    /// The file format
    pub format: Arc<dyn FileFormat>,
    /// The expected partition column names in the folder structure.
    /// See [Self::with_table_partition_cols] for details
    pub table_partition_cols: Vec<(String, DataType)>,
    /// Optional pre-known sort order(s). Must be `SortExpr`s.
    ///
    /// DataFusion may take advantage of this ordering to omit sorts
    /// or use more efficient algorithms. Currently sortedness must be
    /// provided if it is known by some external mechanism, but may in
    /// the future be automatically determined, for example using
    /// parquet metadata.
    ///
    /// See <https://github.com/apache/datafusion/issues/4177>
    ///
    /// NOTE: This attribute stores all equivalent orderings (the outer `Vec`)
    ///       where each ordering consists of an individual lexicographic
    ///       ordering (encapsulated by a `Vec<Expr>`). If there aren't
    ///       multiple equivalent orderings, the outer `Vec` will have a
    ///       single element.
    pub file_sort_order: Vec<Vec<SortExpr>>,
    /// Declared output partitioning for scans from this table.
    ///
    /// Expressions are logical expressions over the full table schema. When set,
    /// [`ListingTable`](crate::ListingTable) creates one file group per
    /// declared output partition. When unset, file grouping uses the scan-time
    /// [`SessionConfig::target_partitions`](datafusion_execution::config::SessionConfig::target_partitions).
    ///
    /// Files are listed in path order, split into whole-file groups across the
    /// declared partition count, and then padded with trailing empty groups when
    /// needed. DataFusion does not route files by partition values or validate
    /// row placement, so callers must ensure file group `i` contains rows for
    /// partition `i`. Layouts that require explicit file-to-partition assignment
    /// are not supported.
    ///
    /// For example, range partitioning on column `a` with split points
    /// `[10, 20, 30]` declares four output partitions. With three path-ordered
    /// files, the trailing partition is preserved as empty:
    ///
    /// ```text
    /// files in path order: f0, f1, f2
    ///
    /// file groups:
    ///   partition 0: [f0]
    ///   partition 1: [f1]
    ///   partition 2: [f2]
    ///   partition 3: []
    /// ```
    ///
    /// With five path-ordered files, a partition can contain multiple files:
    ///
    /// ```text
    /// files in path order: f0, f1, f2, f3, f4
    ///
    /// file groups:
    ///   partition 0: [f0, f1]
    ///   partition 1: [f2, f3]
    ///   partition 2: [f4]
    ///   partition 3: []
    /// ```
    pub output_partitioning: Option<Partitioning>,
    /// Metadata columns to include in the output schema (Spice extension).
    ///
    /// These columns provide per-file metadata like location, size, and last
    /// modified time as additional columns in the query output.
    pub metadata_cols: Vec<MetadataColumn>,
    /// Object versioning type for reading files (Spice extension).
    ///
    /// This is used to handle different versions of objects in object stores,
    /// ensuring that objects listed during planning are consistent with objects
    /// read during execution.
    pub object_versioning_type: Option<ObjectVersionType>,
    /// Selects the table's data files among the listed objects that match
    /// [`Self::file_extension`] (Spice extension). `None` accepts every one.
    ///
    /// See [`ListingFileFilter`].
    pub file_filter: Option<Arc<dyn ListingFileFilter>>,
    /// Read partitioned file listings directly from the store on every scan.
    /// Use for tables whose source is expected to change between scans.
    pub fresh_file_listing: bool,
}

impl ListingOptions {
    /// Creates an options instance with the given format
    /// Default values:
    /// - use default file extension filter
    /// - no input partition to discover
    pub fn new(format: Arc<dyn FileFormat>) -> Self {
        Self {
            file_extension: format.get_ext(),
            format,
            table_partition_cols: vec![],
            file_sort_order: vec![],
            output_partitioning: None,
            metadata_cols: vec![],
            object_versioning_type: None,
            file_filter: None,
            fresh_file_listing: false,
        }
    }

    /// Set metadata columns on [`ListingOptions`] and returns self.
    ///
    /// Metadata columns provide per-file metadata like location, size, and last
    /// modified time as additional columns in the query output.
    ///
    /// # Example
    /// ```
    /// # use std::sync::Arc;
    /// # use datafusion_catalog_listing::ListingOptions;
    /// # use datafusion_datasource_parquet::file_format::ParquetFormat;
    /// # use datafusion_datasource::metadata::MetadataColumn;
    ///
    /// let listing_options = ListingOptions::new(Arc::new(ParquetFormat::default()))
    ///   .with_metadata_cols(vec![MetadataColumn::LastModified]);
    ///
    /// assert_eq!(listing_options.metadata_cols, vec![MetadataColumn::LastModified]);
    /// ```
    pub fn with_metadata_cols(mut self, metadata_cols: Vec<MetadataColumn>) -> Self {
        self.metadata_cols = metadata_cols;
        self
    }

    /// Set object versioning type on [`ListingOptions`] and returns self.
    ///
    /// This is used to handle different versions of objects in object stores,
    /// ensuring that objects listed during planning are consistent with objects
    /// read during execution.
    ///
    /// # Example
    /// ```
    /// # use std::sync::Arc;
    /// # use datafusion_catalog_listing::ListingOptions;
    /// # use datafusion_datasource_parquet::file_format::ParquetFormat;
    /// # use parquet::arrow::async_reader::ObjectVersionType;
    ///
    /// let listing_options = ListingOptions::new(Arc::new(ParquetFormat::default()))
    ///   .with_object_versioning_type(Some(ObjectVersionType::Version));
    ///
    /// assert!(listing_options.object_versioning_type.is_some());
    /// ```
    pub fn with_object_versioning_type(
        mut self,
        object_versioning_type: Option<ObjectVersionType>,
    ) -> Self {
        self.object_versioning_type = object_versioning_type;
        self
    }

    /// Set the [`ListingFileFilter`] on [`ListingOptions`] and returns self.
    ///
    /// Pair it with an empty [`Self::file_extension`] when the filter, not a
    /// suffix, decides which objects are data files.
    pub fn with_file_filter(
        mut self,
        file_filter: Option<Arc<dyn ListingFileFilter>>,
    ) -> Self {
        self.file_filter = file_filter;
        self
    }

    /// Require each partitioned scan to list the store anew, including when
    /// another scan has populated the shared list-files cache.
    #[must_use]
    pub fn with_fresh_file_listing(mut self, fresh_file_listing: bool) -> Self {
        self.fresh_file_listing = fresh_file_listing;
        self
    }

    /// Drops the listed objects that [`Self::file_filter`] rejects, and fails
    /// the stream on the first object it errors on.
    fn data_files<'a>(
        &'a self,
        objects: BoxStream<'a, datafusion_common::Result<ObjectMeta>>,
    ) -> BoxStream<'a, datafusion_common::Result<ObjectMeta>> {
        let Some(file_filter) = self.file_filter.as_deref() else {
            return objects;
        };
        objects
            .try_filter_map(move |object| {
                future::ready(
                    file_filter
                        .is_data_file(&object)
                        .map(|keep| keep.then_some(object)),
                )
            })
            .boxed()
    }

    /// Validate that the metadata columns don't conflict with existing schema
    /// columns and are not duplicated.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - A metadata column name already exists in the provided schema
    /// - There are duplicate metadata columns
    pub fn validate_metadata_cols(
        &self,
        schema: &SchemaRef,
    ) -> datafusion_common::Result<()> {
        let mut seen = HashSet::with_capacity(self.metadata_cols.len());

        for col in self.metadata_cols.iter() {
            // Check if column already exists in the schema
            if schema.column_with_name(col.name()).is_some() {
                return plan_err!("Column {} already exists in schema", col);
            }

            // Check for duplicate metadata columns
            if !seen.insert(col.clone()) {
                return plan_err!("Duplicate metadata column: {}", col);
            }
        }

        Ok(())
    }

    /// Set file extension on [`ListingOptions`] and returns self.
    ///
    /// # Example
    /// ```
    /// # use std::sync::Arc;
    /// # use datafusion_catalog_listing::ListingOptions;
    /// # use datafusion_datasource_parquet::file_format::ParquetFormat;
    ///
    /// let listing_options = ListingOptions::new(Arc::new(ParquetFormat::default()))
    ///     .with_file_extension(".parquet");
    ///
    /// assert_eq!(listing_options.file_extension, ".parquet");
    /// ```
    pub fn with_file_extension(mut self, file_extension: impl Into<String>) -> Self {
        self.file_extension = file_extension.into();
        self
    }

    /// Optionally set file extension on [`ListingOptions`] and returns self.
    ///
    /// If `file_extension` is `None`, the file extension will not be changed
    ///
    /// # Example
    /// ```
    /// # use std::sync::Arc;
    /// # use datafusion_catalog_listing::ListingOptions;
    /// # use datafusion_datasource_parquet::file_format::ParquetFormat;
    ///
    /// let extension = Some(".parquet");
    /// let listing_options = ListingOptions::new(Arc::new(ParquetFormat::default()))
    ///     .with_file_extension_opt(extension);
    ///
    /// assert_eq!(listing_options.file_extension, ".parquet");
    /// ```
    pub fn with_file_extension_opt<S>(mut self, file_extension: Option<S>) -> Self
    where
        S: Into<String>,
    {
        if let Some(file_extension) = file_extension {
            self.file_extension = file_extension.into();
        }
        self
    }

    /// Set declared output partitioning.
    ///
    /// See [`Self::output_partitioning`] for the contract.
    pub fn with_output_partitioning(
        mut self,
        output_partitioning: Option<Partitioning>,
    ) -> Self {
        self.output_partitioning = output_partitioning;
        self
    }

    /// Set `table partition columns` on [`ListingOptions`] and returns self.
    ///
    /// "partition columns," used to support [Hive Partitioning], are
    /// columns added to the data that is read, based on the folder
    /// structure where the data resides.
    ///
    /// For example, give the following files in your filesystem:
    ///
    /// ```text
    /// /mnt/nyctaxi/year=2022/month=01/tripdata.parquet
    /// /mnt/nyctaxi/year=2021/month=12/tripdata.parquet
    /// /mnt/nyctaxi/year=2021/month=11/tripdata.parquet
    /// ```
    ///
    /// A [`crate::ListingTable`] created at `/mnt/nyctaxi/` with partition
    /// columns "year" and "month" will include new `year` and `month`
    /// columns while reading the files. The `year` column would have
    /// value `2022` and the `month` column would have value `01` for
    /// the rows read from
    /// `/mnt/nyctaxi/year=2022/month=01/tripdata.parquet`
    ///
    ///# Notes
    ///
    /// - If only one level (e.g. `year` in the example above) is
    ///   specified, the other levels are ignored but the files are
    ///   still read.
    ///
    /// - Files that don't follow this partitioning scheme will be
    ///   ignored.
    ///
    /// - Since the columns have the same value for all rows read from
    ///   each individual file (such as dates), they are typically
    ///   dictionary encoded for efficiency. You may use
    ///   [`wrap_partition_type_in_dict`] to request a
    ///   dictionary-encoded type.
    ///
    /// - The partition columns are solely extracted from the file path. Especially they are NOT part of the parquet files itself.
    ///
    /// # Example
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use arrow::datatypes::DataType;
    /// # use datafusion_expr::col;
    /// # use datafusion_catalog_listing::ListingOptions;
    /// # use datafusion_datasource_parquet::file_format::ParquetFormat;
    ///
    /// // listing options for files with paths such as  `/mnt/data/col_a=x/col_b=y/data.parquet`
    /// // `col_a` and `col_b` will be included in the data read from those files
    /// let listing_options = ListingOptions::new(Arc::new(
    ///     ParquetFormat::default()
    ///   ))
    ///   .with_table_partition_cols(vec![("col_a".to_string(), DataType::Utf8),
    ///       ("col_b".to_string(), DataType::Utf8)]);
    ///
    /// assert_eq!(listing_options.table_partition_cols, vec![("col_a".to_string(), DataType::Utf8),
    ///     ("col_b".to_string(), DataType::Utf8)]);
    /// ```
    ///
    /// [Hive Partitioning]: https://docs.cloudera.com/HDPDocuments/HDP2/HDP-2.1.3/bk_system-admin-guide/content/hive_partitioned_tables.html
    /// [`wrap_partition_type_in_dict`]: datafusion_datasource::file_scan_config::wrap_partition_type_in_dict
    pub fn with_table_partition_cols(
        mut self,
        table_partition_cols: Vec<(String, DataType)>,
    ) -> Self {
        self.table_partition_cols = table_partition_cols;
        self
    }

    /// Set file sort order on [`ListingOptions`] and returns self.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use datafusion_expr::col;
    /// # use datafusion_catalog_listing::ListingOptions;
    /// # use datafusion_datasource_parquet::file_format::ParquetFormat;
    ///
    /// // Tell datafusion that the files are sorted by column "a"
    /// let file_sort_order = vec![vec![col("a").sort(true, true)]];
    ///
    /// let listing_options = ListingOptions::new(Arc::new(ParquetFormat::default()))
    ///     .with_file_sort_order(file_sort_order.clone());
    ///
    /// assert_eq!(listing_options.file_sort_order, file_sort_order);
    /// ```
    pub fn with_file_sort_order(mut self, file_sort_order: Vec<Vec<SortExpr>>) -> Self {
        self.file_sort_order = file_sort_order;
        self
    }

    /// Infer the schema of the files at the given path on the provided object store.
    ///
    /// If the table_path contains one or more files (i.e. it is a directory /
    /// prefix of files) their schema is merged by calling [`FileFormat::infer_schema`].
    ///
    /// Returns a `Plan` error if `table_path` contains no files at all (e.g. an
    /// empty or non-existent directory), since an inferred schema with zero
    /// columns produces confusing "column not found" errors at query time.
    /// Callers that need to support empty locations must declare an explicit
    /// schema instead of relying on inference. Locations that contain files
    /// which all happen to be 0-byte are still accepted — the empty files are
    /// filtered out before format-specific inference runs.
    ///
    /// Note: The inferred schema does not include any partitioning columns.
    ///
    /// This method is called as part of creating a [`crate::ListingTable`].
    pub async fn infer_schema<'a>(
        &'a self,
        state: &dyn Session,
        table_path: &'a ListingTableUrl,
    ) -> datafusion_common::Result<SchemaRef> {
        let store = state.runtime_env().object_store(table_path)?;

        let listing = if self.fresh_file_listing {
            table_path
                .list_prefixed_files_uncached(
                    state,
                    store.as_ref(),
                    None,
                    &self.file_extension,
                )
                .await?
        } else {
            table_path
                .list_all_files(state, store.as_ref(), &self.file_extension)
                .await?
        };

        let all_files: Vec<_> = self.data_files(listing).try_collect().await?;

        if all_files.is_empty() {
            return plan_err!(
                "No files found at {}. \
                 Cannot infer schema from an empty location; either add data files \
                 or declare an explicit schema for the table.",
                table_path
            );
        }

        // Empty files cannot affect schema but may throw when trying to read for it
        let files: Vec<_> = all_files
            .into_iter()
            .filter(|object_meta| object_meta.size > 0)
            .collect();

        let schema = self.format.infer_schema(state, &store, &files).await?;

        Ok(schema)
    }

    /// Infers the partition columns stored in `LOCATION` and compares
    /// them with the columns provided in `PARTITIONED BY` to help prevent
    /// accidental corrupts of partitioned tables.
    ///
    /// Allows specifying partial partitions.
    pub async fn validate_partitions(
        &self,
        state: &dyn Session,
        table_path: &ListingTableUrl,
    ) -> datafusion_common::Result<()> {
        if self.table_partition_cols.is_empty() {
            return Ok(());
        }

        if !table_path.is_collection() {
            return plan_err!(
                "Can't create a partitioned table backed by a single file, \
                perhaps the URL is missing a trailing slash?"
            );
        }

        let inferred = self.infer_partitions(state, table_path).await?;

        // no partitioned files found on disk
        if inferred.is_empty() {
            return Ok(());
        }

        let table_partition_names = self
            .table_partition_cols
            .iter()
            .map(|(col_name, _)| col_name.clone())
            .collect_vec();

        if inferred.len() < table_partition_names.len() {
            return plan_err!(
                "Inferred partitions to be {:?}, but got {:?}",
                inferred,
                table_partition_names
            );
        }

        // match prefix to allow creating tables with partial partitions
        for (idx, col) in table_partition_names.iter().enumerate() {
            if &inferred[idx] != col {
                return plan_err!(
                    "Inferred partitions to be {:?}, but got {:?}",
                    inferred,
                    table_partition_names
                );
            }
        }

        Ok(())
    }

    /// Infer the partitioning at the given path on the provided object store.
    /// For performance reasons, it doesn't read all the files on disk
    /// and therefore may fail to detect invalid partitioning.
    pub async fn infer_partitions(
        &self,
        state: &dyn Session,
        table_path: &ListingTableUrl,
    ) -> datafusion_common::Result<Vec<String>> {
        let store = state.runtime_env().object_store(table_path)?;

        let listing = if self.fresh_file_listing {
            table_path
                .list_prefixed_files_uncached(
                    state,
                    store.as_ref(),
                    None,
                    &self.file_extension,
                )
                .await?
        } else {
            table_path
                .list_all_files(state, store.as_ref(), &self.file_extension)
                .await?
        };

        // Inspect only ten files for partition keys, but drain the listing so
        // a later store error cannot validate an incomplete set of paths.
        // Sampling can still miss inconsistent keys in other files.
        let mut files = Vec::with_capacity(10);
        self.data_files(listing)
            .try_for_each(|meta| {
                if files.len() < 10 {
                    files.push(meta);
                }
                future::ready(Ok(()))
            })
            .await?;

        let stripped_path_parts = files.iter().map(|file| {
            table_path
                .strip_prefix(&file.location)
                .unwrap()
                .collect_vec()
        });

        let partition_keys = stripped_path_parts
            .map(|path_parts| {
                path_parts
                    .into_iter()
                    .rev()
                    .skip(1) // get parents only; skip the file itself
                    .rev()
                    // Partitions are expected to follow the format "column_name=value", so we
                    // should ignore any path part that cannot be parsed into the expected format
                    .filter(|s| s.contains('='))
                    .map(|s| s.split('=').take(1).collect())
                    .collect_vec()
            })
            .collect_vec();

        match partition_keys.into_iter().all_equal_value() {
            Ok(v) => Ok(v),
            Err(AllEqualValueError(None)) => Ok(vec![]),
            Err(AllEqualValueError(Some(mut diff))) => {
                diff.sort();
                plan_err!("Found mixed partition values on disk {:?}", diff)
            }
        }
    }
}
