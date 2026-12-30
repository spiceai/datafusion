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

//! `ListingFileFilter` (Spice extension): a table whose data files no suffix
//! describes, such as extensionless Hive objects next to job markers, still
//! lists through `ListingTable`, so its scans carry per-file statistics.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use arrow::array::{Int32Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use async_trait::async_trait;
use datafusion::datasource::TableProvider;
use datafusion::datasource::file_format::parquet::ParquetFormat;
use datafusion::datasource::listing::{
    ListingFileFilter, ListingOptions, ListingTable, ListingTableConfig,
};
use datafusion::parquet::arrow::ArrowWriter;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_catalog_listing::helpers::{
    pruned_partition_list_with_metadata, pruned_partition_list_with_metadata_fresh,
};
use datafusion_common::stats::Precision;
use datafusion_common::{DataFusionError, Result};
use datafusion_datasource::ListingTableUrl;
use datafusion_execution::memory_pool::GreedyMemoryPool;
use datafusion_execution::object_store::ObjectStoreUrl;
use datafusion_execution::runtime_env::RuntimeEnvBuilder;
use datafusion_expr::{col, lit};
use datafusion_physical_plan::{StatisticsArgs, StatisticsContext, displayable};
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    limit::LimitStore, memory::InMemory, path::Path,
};

use super::pruned_partition_list::{NoDirectoryListing, make_test_store_and_state};

#[tokio::test]
async fn prefix_prefetch_reports_store_errors_after_the_files_that_preceded_them()
-> Result<()> {
    let inner = InMemory::new();
    let key = Path::from("table/p=one/data.parquet");
    inner.put(&key, vec![7; 3].into()).await?;
    let store =
        InjectedListingStore(inner.clone(), inner.head(&key).await?, Some(1), None);
    let state = datafusion::execution::SessionStateBuilder::new().build();
    let url = ListingTableUrl::parse("memory:///table/")?;
    let columns = [("p".to_string(), DataType::Utf8)];
    let filters = [col("p").eq(lit("one"))];
    let mut files = pruned_partition_list_with_metadata(
        &state,
        &store,
        &url,
        &filters,
        ".parquet",
        &columns,
        &[],
        &[],
        None,
    )
    .await?;
    assert_eq!(
        files
            .try_next()
            .await?
            .expect("first file")
            .object_meta
            .location,
        key
    );
    let error = files
        .try_next()
        .await
        .expect_err("report the following LIST error");
    assert!(
        error.to_string().contains("injected late LIST error"),
        "{error}"
    );
    Ok(())
}

#[tokio::test]
async fn partition_prefetch_discards_unmatched_direct_files() -> Result<()> {
    let store = NoDirectoryListing(
        InMemory::new(),
        AtomicUsize::new(0),
        None,
        None,
        AtomicUsize::new(0),
    );
    let selected = Path::from("table/p=one/data.parquet");
    store.0.put(&selected, vec![7; 3].into()).await?;
    for index in 0..100 {
        for key in [
            format!("table/stray-{index}.parquet"),
            format!("table/p=other-{index}.parquet"),
        ] {
            store.0.put(&Path::from(key), vec![3; 4].into()).await?;
        }
    }
    let url = ListingTableUrl::parse("memory:///table/")?;
    let columns = [("p".to_string(), DataType::Utf8)];
    let filters = [col("p").eq(lit("one"))];
    for backend in [&store.0 as &dyn ObjectStore, &store] {
        let runtime = RuntimeEnvBuilder::new()
            .with_object_list_cache_limit(1)
            .with_memory_pool(Arc::new(GreedyMemoryPool::new(4096)))
            .build_arc()?;
        let state = datafusion::execution::SessionStateBuilder::new()
            .with_runtime_env(runtime)
            .build();
        let paths = pruned_partition_list_with_metadata(
            &state,
            backend,
            &url,
            &filters,
            ".parquet",
            &columns,
            &[],
            &[],
            None,
        )
        .await?
        .map_ok(|file| file.object_meta.location)
        .try_collect::<Vec<_>>()
        .await?;
        assert_eq!(paths.as_slice(), std::slice::from_ref(&selected));
    }
    Ok(())
}

#[tokio::test]
async fn partition_helper_releases_the_list_permit_before_file_reads() -> Result<()> {
    let store = LimitStore::new(InMemory::new(), 1);
    for key in ["table/p=1/a.parquet", "table/p=2/b.parquet"] {
        store.put(&Path::from(key), vec![7; 3].into()).await?;
    }
    let state = datafusion::execution::SessionStateBuilder::new()
        .with_runtime_env(
            RuntimeEnvBuilder::new()
                .with_object_list_cache_limit(1)
                .build_arc()?,
        )
        .build();
    let url = ListingTableUrl::parse("memory:///table/")?;
    let columns = [("p".to_string(), DataType::Int32)];
    let mut files = pruned_partition_list_with_metadata(
        &state,
        &store,
        &url,
        &[],
        ".parquet",
        &columns,
        &[],
        &[],
        None,
    )
    .await?;
    let mut paths = vec![];
    while let Some(file) = files.try_next().await? {
        let key = file.object_meta.location;
        let object = tokio::time::timeout(Duration::from_secs(2), store.get(&key))
            .await
            .expect("a file read must not wait for the rest of the listing")?;
        assert_eq!(object.bytes().await?.as_ref(), &[7; 3]);
        paths.push(key);
    }
    assert_eq!(
        paths,
        [
            Path::from("table/p=1/a.parquet"),
            Path::from("table/p=2/b.parquet")
        ]
    );
    Ok(())
}

#[tokio::test]
async fn partition_helper_reports_directory_access_denied() -> Result<()> {
    let inner = InMemory::new();
    let key = Path::from("table/p=1/a.parquet");
    inner.put(&key, vec![7; 3].into()).await?;
    let store = InjectedListingStore(
        inner.clone(),
        inner.head(&key).await?,
        None,
        Some(Arc::new(AtomicUsize::new(3))),
    );
    let state = datafusion::execution::SessionStateBuilder::new().build();
    let url = ListingTableUrl::parse("memory:///table/")?;
    let columns = [("p".to_string(), DataType::Int32)];
    let filters = [col("p").eq(lit(1))];
    let result = pruned_partition_list_with_metadata(
        &state,
        &store,
        &url,
        &filters,
        ".parquet",
        &columns,
        &[],
        &[],
        None,
    )
    .await;
    match result {
        Err(DataFusionError::ObjectStore(error)) => assert!(matches!(
            error.as_ref(), object_store::Error::PermissionDenied { path, .. } if path == "table"
        )),
        Err(err) => panic!("unexpected discovery error: {err}"),
        Ok(_) => panic!("directory access denied must not trigger a recursive listing"),
    }
    Ok(())
}

#[tokio::test]
async fn oversized_multi_path_listing_releases_the_first_stream_before_listing_the_second()
-> Result<()> {
    let store = InMemory::new();
    let paths = ["one/data.parquet", "two/data.parquet"];
    for path in paths {
        store.put(&Path::from(path), vec![1; 100].into()).await?;
    }
    let runtime = RuntimeEnvBuilder::new()
        .with_object_list_cache_limit(1)
        .build_arc()?;
    runtime.register_object_store(
        ObjectStoreUrl::parse("memory://")?.as_ref(),
        Arc::new(LimitStore::new(store, 1)),
    );
    let state = datafusion::execution::SessionStateBuilder::new()
        .with_config(SessionConfig::new().with_collect_statistics(false))
        .with_runtime_env(runtime)
        .build();
    let table = ListingTable::try_new(
        ListingTableConfig::new_with_multi_paths(vec![
            ListingTableUrl::parse("memory:///one/")?,
            ListingTableUrl::parse("memory:///two/")?,
        ])
        .with_listing_options(
            ListingOptions::new(Arc::new(ParquetFormat::default()))
                .with_file_extension(".parquet"),
        )
        .with_schema(Arc::new(Schema::new(vec![Field::new(
            "v",
            DataType::Int32,
            false,
        )]))),
    )?;
    let listed = tokio::time::timeout(
        Duration::from_secs(10),
        table.list_files_for_scan(&state, &[], None),
    )
    .await
    .expect("a second table path must not wait for the first path's unconsumed stream")?;
    let mut actual = listed
        .file_groups
        .into_iter()
        .flat_map(|group| {
            group
                .into_inner()
                .into_iter()
                .map(|file| file.object_meta.location)
        })
        .collect::<Vec<_>>();
    actual.sort();
    assert_eq!(actual, paths.map(Path::from));
    Ok(())
}

#[tokio::test]
async fn oversized_listing_releases_its_store_permit_before_footer_reads() -> Result<()> {
    let store = InMemory::new();
    let bytes = parquet_bytes(&[1]);
    for index in 0..40 {
        store
            .put(
                &Path::from(format!("table/{index}.parquet")),
                bytes.clone().into(),
            )
            .await?;
    }
    let runtime = RuntimeEnvBuilder::new()
        .with_object_list_cache_limit(1)
        .build_arc()?;
    runtime.register_object_store(
        ObjectStoreUrl::parse("memory://")?.as_ref(),
        Arc::new(LimitStore::new(store, 1)),
    );
    let state = datafusion::execution::SessionStateBuilder::new()
        .with_config(SessionConfig::new().with_collect_statistics(true))
        .with_runtime_env(runtime)
        .build();
    let table = ListingTable::try_new(
        ListingTableConfig::new(ListingTableUrl::parse("memory:///table/")?)
            .with_listing_options(
                ListingOptions::new(Arc::new(ParquetFormat::default()))
                    .with_file_extension(".parquet"),
            )
            .with_schema(Arc::new(Schema::new(vec![Field::new(
                "id",
                DataType::Int32,
                false,
            )]))),
    )?;
    let listed = tokio::time::timeout(
        Duration::from_secs(5),
        table.list_files_for_scan(&state, &[], None),
    )
    .await
    .expect("listing must finish before footer reads wait for its store permit")?;
    assert_eq!(
        listed
            .file_groups
            .iter()
            .map(|group| group.len())
            .sum::<usize>(),
        40
    );
    Ok(())
}

#[derive(Debug)]
struct RejectLastFile;

impl ListingFileFilter for RejectLastFile {
    fn is_data_file(&self, object: &ObjectMeta) -> Result<bool> {
        if object.location.filename() == Some("099.parquet") {
            return Err(DataFusionError::Configuration(
                "late file rejected".to_string(),
            ));
        }
        Ok(true)
    }

    fn accepts_inserted_files(&self, _file_extension: &str) -> bool {
        true
    }
}

#[tokio::test]
async fn limited_statistics_scan_does_not_filter_unreached_files() -> Result<()> {
    let store = InMemory::new();
    let bytes = parquet_bytes(&[1, 2]);
    for index in 0..100 {
        store
            .put(
                &Path::from(format!("table/{index:03}.parquet")),
                bytes.clone().into(),
            )
            .await?;
    }
    let runtime = RuntimeEnvBuilder::new()
        .with_object_list_cache_limit(1)
        .build_arc()?;
    runtime.register_object_store(
        ObjectStoreUrl::parse("memory://")?.as_ref(),
        Arc::new(LimitStore::new(store, 1)),
    );
    let state = datafusion::execution::SessionStateBuilder::new()
        .with_config(
            SessionConfig::new()
                .with_collect_statistics(true)
                .set_usize("datafusion.execution.meta_fetch_concurrency", 1),
        )
        .with_runtime_env(runtime)
        .build();
    let table = ListingTable::try_new(
        ListingTableConfig::new(ListingTableUrl::parse("memory:///table/")?)
            .with_listing_options(
                ListingOptions::new(Arc::new(ParquetFormat::default()))
                    .with_file_extension(".parquet")
                    .with_file_filter(Some(Arc::new(RejectLastFile))),
            )
            .with_schema(Arc::new(Schema::new(vec![Field::new(
                "id",
                DataType::Int32,
                false,
            )]))),
    )?;
    let listed = tokio::time::timeout(
        Duration::from_secs(5),
        table.list_files_for_scan(&state, &[], Some(1)),
    )
    .await
    .expect("the one-permit store must release its listing before footer reads")?;
    let files = listed
        .file_groups
        .iter()
        .map(|group| group.len())
        .sum::<usize>();
    assert_eq!(files, 1);
    Ok(())
}

#[tokio::test]
async fn prefetched_listing_obeys_the_memory_pool_limit() -> Result<()> {
    let store = Arc::new(InMemory::new());
    store
        .put(
            &Path::from("table/data.parquet"),
            parquet_bytes(&[1]).into(),
        )
        .await?;
    let runtime = RuntimeEnvBuilder::new()
        .with_object_list_cache_limit(1)
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(1)))
        .build_arc()?;
    runtime.register_object_store(ObjectStoreUrl::parse("memory://")?.as_ref(), store);
    let state = datafusion::execution::SessionStateBuilder::new()
        .with_config(SessionConfig::new().with_collect_statistics(true))
        .with_runtime_env(runtime)
        .build();
    let table = ListingTable::try_new(
        ListingTableConfig::new(ListingTableUrl::parse("memory:///table/")?)
            .with_listing_options(
                ListingOptions::new(Arc::new(ParquetFormat::default()))
                    .with_file_extension(".parquet"),
            )
            .with_schema(Arc::new(Schema::new(vec![Field::new(
                "id",
                DataType::Int32,
                false,
            )]))),
    )?;
    let error = table
        .list_files_for_scan(&state, &[], None)
        .await
        .expect_err("metadata buffering must respect the configured memory pool");
    assert!(
        error.to_string().contains("listing file metadata"),
        "{error}"
    );
    Ok(())
}

#[tokio::test]
async fn statistics_prefetch_prunes_unrelated_fallback_files_before_reserving()
-> Result<()> {
    let store = NoDirectoryListing(
        InMemory::new(),
        AtomicUsize::new(0),
        None,
        None,
        AtomicUsize::new(0),
    );
    let bytes = parquet_bytes(&[1]);
    for index in 0..500 {
        store
            .0
            .put(
                &Path::from(format!("table/p=other/{index:03}.parquet")),
                bytes.clone().into(),
            )
            .await?;
    }
    for index in 0..100 {
        store
            .0
            .put(
                &Path::from(format!("table/stray-{index}.parquet")),
                bytes.clone().into(),
            )
            .await?;
    }
    let selected = Path::from("table/p=one/data.parquet");
    store.0.put(&selected, bytes.into()).await?;
    let runtime = RuntimeEnvBuilder::new()
        .with_object_list_cache_limit(1)
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(4096)))
        .build_arc()?;
    runtime.register_object_store(
        ObjectStoreUrl::parse("memory://")?.as_ref(),
        Arc::new(store),
    );
    let state = datafusion::execution::SessionStateBuilder::new()
        .with_config(SessionConfig::new().with_collect_statistics(true))
        .with_runtime_env(runtime)
        .build();
    let table = ListingTable::try_new(
        ListingTableConfig::new(ListingTableUrl::parse("memory:///table/")?)
            .with_listing_options(
                ListingOptions::new(Arc::new(ParquetFormat::default()))
                    .with_file_extension(".parquet")
                    .with_table_partition_cols(vec![("p".to_string(), DataType::Utf8)]),
            )
            .with_schema(Arc::new(Schema::new(vec![Field::new(
                "id",
                DataType::Int32,
                false,
            )]))),
    )?;
    let listed = table
        .list_files_for_scan(&state, &[col("p").eq(lit("one"))], None)
        .await?;
    let files = listed
        .file_groups
        .iter()
        .map(|group| group.len())
        .sum::<usize>();
    assert_eq!(files, 1);
    assert_eq!(listed.file_groups[0][0].object_meta.location, selected);
    let range = table
        .list_files_for_scan(&state, &[col("p").lt(lit("other"))], None)
        .await?;
    assert_eq!(range.file_groups.len(), 1);
    assert_eq!(range.file_groups[0].len(), 1);
    assert_eq!(range.file_groups[0][0].object_meta.location, selected);
    Ok(())
}

#[tokio::test]
async fn discovered_direct_objects_obey_the_memory_pool_limit() -> Result<()> {
    let store = Arc::new(InMemory::new());
    let bytes = parquet_bytes(&[1]);
    for index in 0..100 {
        store
            .put(
                &Path::from(format!("table/{index:03}.parquet")),
                bytes.clone().into(),
            )
            .await?;
    }
    store
        .put(&Path::from("table/p=one/data.parquet"), bytes.into())
        .await?;
    let runtime = RuntimeEnvBuilder::new()
        .with_object_list_cache_limit(1)
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(1)))
        .build_arc()?;
    runtime.register_object_store(ObjectStoreUrl::parse("memory://")?.as_ref(), store);
    let state = datafusion::execution::SessionStateBuilder::new()
        .with_config(SessionConfig::new().with_collect_statistics(false))
        .with_runtime_env(runtime)
        .build();
    let table = ListingTable::try_new(
        ListingTableConfig::new(ListingTableUrl::parse("memory:///table/")?)
            .with_listing_options(
                ListingOptions::new(Arc::new(ParquetFormat::default()))
                    .with_file_extension(".parquet")
                    .with_table_partition_cols(vec![("p".to_string(), DataType::Utf8)]),
            )
            .with_schema(Arc::new(Schema::new(vec![Field::new(
                "id",
                DataType::Int32,
                false,
            )]))),
    )?;
    let error = table
        .list_files_for_scan(&state, &[col("p").eq(lit("one"))], None)
        .await
        .expect_err("direct objects must be charged before the scan returns");
    assert!(
        error.to_string().contains("partition directory objects"),
        "{error}"
    );
    Ok(())
}

#[tokio::test]
async fn unrelated_direct_objects_do_not_use_the_scan_memory_budget() -> Result<()> {
    let store = Arc::new(InMemory::new());
    let bytes = parquet_bytes(&[1]);
    for index in 0..100 {
        store
            .put(&Path::from(format!("table/{index:03}.txt")), vec![1].into())
            .await?;
    }
    let selected = Path::from("table/p=one/data.parquet");
    store.put(&selected, bytes.into()).await?;
    let runtime = RuntimeEnvBuilder::new()
        .with_object_list_cache_limit(1)
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(1)))
        .build_arc()?;
    runtime.register_object_store(ObjectStoreUrl::parse("memory://")?.as_ref(), store);
    let state = datafusion::execution::SessionStateBuilder::new()
        .with_config(SessionConfig::new().with_collect_statistics(false))
        .with_runtime_env(runtime)
        .build();
    let table = ListingTable::try_new(
        ListingTableConfig::new(ListingTableUrl::parse("memory:///table/")?)
            .with_listing_options(
                ListingOptions::new(Arc::new(ParquetFormat::default()))
                    .with_file_extension(".parquet")
                    .with_table_partition_cols(vec![("p".to_string(), DataType::Utf8)]),
            )
            .with_schema(Arc::new(Schema::new(vec![Field::new(
                "id",
                DataType::Int32,
                false,
            )]))),
    )?;
    let listed = table
        .list_files_for_scan(&state, &[col("p").eq(lit("one"))], None)
        .await?;
    assert_eq!(listed.file_groups.len(), 1);
    assert_eq!(listed.file_groups[0].len(), 1);
    assert_eq!(listed.file_groups[0][0].object_meta.location, selected);
    Ok(())
}

#[tokio::test]
async fn slashless_cached_directory_does_not_buffer_the_listing_again() -> Result<()> {
    let store = Arc::new(InMemory::new());
    let bytes = parquet_bytes(&[1]);
    for index in 0..2 {
        store
            .put(
                &Path::from(format!("table/{index}{}.parquet", "x".repeat(512))),
                bytes.clone().into(),
            )
            .await?;
    }
    let runtime = RuntimeEnvBuilder::new()
        .with_object_list_cache_limit(1024 * 1024)
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(1024)))
        .build_arc()?;
    runtime.register_object_store(
        ObjectStoreUrl::parse("memory://")?.as_ref(),
        Arc::clone(&store) as Arc<dyn ObjectStore>,
    );
    let state = datafusion::execution::SessionStateBuilder::new()
        .with_config(SessionConfig::new().with_collect_statistics(true))
        .with_runtime_env(runtime)
        .build();
    let path = ListingTableUrl::parse("memory:///table")?;
    let cached = path
        .list_all_files(&state, store.as_ref(), ".parquet")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(cached.len(), 2);
    let table = ListingTable::try_new(
        ListingTableConfig::new(path)
            .with_listing_options(
                ListingOptions::new(Arc::new(ParquetFormat::default()))
                    .with_file_extension(".parquet"),
            )
            .with_schema(Arc::new(Schema::new(vec![Field::new(
                "id",
                DataType::Int32,
                false,
            )]))),
    )?;
    let listed = table.list_files_for_scan(&state, &[], None).await?;
    assert_eq!(
        listed
            .file_groups
            .iter()
            .map(|group| group.len())
            .sum::<usize>(),
        2
    );
    Ok(())
}

#[tokio::test]
async fn statistics_prefetch_discards_metadata_rejected_files_before_reserving()
-> Result<()> {
    let store = Arc::new(InMemory::new());
    let bytes = parquet_bytes(&[1]);
    for index in 0..100 {
        store
            .put(
                &Path::from(format!("table/{index:03}{}.parquet", "x".repeat(512))),
                bytes.clone().into(),
            )
            .await?;
    }
    let runtime = RuntimeEnvBuilder::new()
        .with_object_list_cache_limit(1)
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(1024)))
        .build_arc()?;
    runtime.register_object_store(ObjectStoreUrl::parse("memory://")?.as_ref(), store);
    let state = datafusion::execution::SessionStateBuilder::new()
        .with_config(SessionConfig::new().with_collect_statistics(true))
        .with_runtime_env(runtime)
        .build();
    let table = ListingTable::try_new(
        ListingTableConfig::new(ListingTableUrl::parse("memory:///table/")?)
            .with_listing_options(
                ListingOptions::new(Arc::new(ParquetFormat::default()))
                    .with_file_extension(".parquet")
                    .with_metadata_cols(vec![
                        datafusion_datasource::metadata::MetadataColumn::Size,
                    ]),
            )
            .with_schema(Arc::new(Schema::new(vec![Field::new(
                "id",
                DataType::Int32,
                false,
            )]))),
    )?;
    let listed = table
        .list_files_for_scan_with_metadata(
            &state,
            &[],
            &[col("_size").eq(lit(0u64))],
            None,
        )
        .await?;
    assert!(listed.file_groups.is_empty());
    Ok(())
}

#[tokio::test]
async fn statistics_prefetch_defers_a_later_metadata_error_until_the_file_is_reached()
-> Result<()> {
    let store = InMemory::new();
    let first = Path::from("table/0.parquet");
    let later = Path::from("table/1.parquet");
    for path in [&first, &later] {
        store.put(path, vec![1; 100].into()).await?;
    }
    let state = datafusion::execution::SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("memory:///table/")?;
    let predicate = datafusion_expr::case(col("_location"))
        .when(lit("table/0.parquet"), lit(true))
        .otherwise(datafusion_expr::cast(col("_location"), DataType::Int32).eq(lit(0)))?;
    let metadata_cols = [datafusion_datasource::metadata::MetadataColumn::Location(
        None,
    )];
    let filters = [predicate];
    let stream = pruned_partition_list_with_metadata_fresh(
        &state,
        &store,
        &table,
        &[],
        ".parquet",
        &[],
        &filters,
        &metadata_cols,
        None,
        false,
        true,
    )
    .await?;
    let files = stream.take(1).try_collect::<Vec<_>>().await?;
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].object_meta.location, first);
    Ok(())
}

#[tokio::test]
async fn cached_metadata_rejection_does_not_reserve_indices_for_discarded_files()
-> Result<()> {
    let store = Arc::new(InMemory::new());
    let bytes = parquet_bytes(&[1]);
    let long_name = "x".repeat(512);
    for index in 0..200 {
        store
            .put(
                &Path::from(format!("table/{index:03}{long_name}.parquet")),
                bytes.clone().into(),
            )
            .await?;
    }
    let runtime = RuntimeEnvBuilder::new()
        .with_object_list_cache_limit(1024 * 1024)
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(1024)))
        .build_arc()?;
    runtime.register_object_store(
        ObjectStoreUrl::parse("memory://")?.as_ref(),
        Arc::clone(&store) as Arc<dyn ObjectStore>,
    );
    let state = datafusion::execution::SessionStateBuilder::new()
        .with_config(SessionConfig::new().with_collect_statistics(true))
        .with_runtime_env(runtime)
        .build();
    let path = ListingTableUrl::parse("memory:///table/")?;
    let warmed = path
        .list_all_files(&state, store.as_ref(), ".parquet")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(warmed.len(), 200);
    let table = ListingTable::try_new(
        ListingTableConfig::new(path)
            .with_listing_options(
                ListingOptions::new(Arc::new(ParquetFormat::default()))
                    .with_file_extension(".parquet")
                    .with_metadata_cols(vec![
                        datafusion_datasource::metadata::MetadataColumn::Size,
                    ]),
            )
            .with_schema(Arc::new(Schema::new(vec![Field::new(
                "id",
                DataType::Int32,
                false,
            )]))),
    )?;
    let listed = table
        .list_files_for_scan_with_metadata(
            &state,
            &[],
            &[col("_size").eq(lit(0u64))],
            None,
        )
        .await?;
    assert!(listed.file_groups.is_empty());
    Ok(())
}

#[derive(Debug)]
struct PartitionFilesOnly;

impl ListingFileFilter for PartitionFilesOnly {
    fn is_data_file(&self, object: &ObjectMeta) -> Result<bool> {
        Ok(object.location.as_ref().contains("/p="))
    }

    fn accepts_inserted_files(&self, _file_extension: &str) -> bool {
        true
    }
}

#[tokio::test]
async fn statistics_prefetch_transfers_direct_object_memory_without_double_charge()
-> Result<()> {
    let store = Arc::new(InMemory::new());
    let bytes = parquet_bytes(&[1]);
    let long_name = "x".repeat(512);
    for index in 0..100 {
        store
            .put(
                &Path::from(format!("table/{index:03}{long_name}.parquet")),
                bytes.clone().into(),
            )
            .await?;
    }
    let selected = Path::from("table/p=one/data.parquet");
    store.put(&selected, bytes.into()).await?;
    let runtime = RuntimeEnvBuilder::new()
        .with_object_list_cache_limit(1)
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(96 * 1024)))
        .build_arc()?;
    runtime.register_object_store(ObjectStoreUrl::parse("memory://")?.as_ref(), store);
    let state = datafusion::execution::SessionStateBuilder::new()
        .with_config(SessionConfig::new().with_collect_statistics(true))
        .with_runtime_env(runtime)
        .build();
    let table = ListingTable::try_new(
        ListingTableConfig::new(ListingTableUrl::parse("memory:///table/")?)
            .with_listing_options(
                ListingOptions::new(Arc::new(ParquetFormat::default()))
                    .with_file_extension(".parquet")
                    .with_table_partition_cols(vec![("p".to_string(), DataType::Utf8)])
                    .with_file_filter(Some(Arc::new(PartitionFilesOnly))),
            )
            .with_schema(Arc::new(Schema::new(vec![Field::new(
                "id",
                DataType::Int32,
                false,
            )]))),
    )?;
    let listed = table
        .list_files_for_scan(&state, &[col("p").eq(lit("one"))], None)
        .await?;
    assert_eq!(listed.file_groups.len(), 1);
    assert_eq!(listed.file_groups[0].len(), 1);
    assert_eq!(listed.file_groups[0][0].object_meta.location, selected);
    Ok(())
}

#[tokio::test]
async fn cached_listing_selection_obeys_the_memory_pool_limit() -> Result<()> {
    let store = Arc::new(InMemory::new());
    for index in 0..2 {
        store
            .put(
                &Path::from(format!("table/{index}.parquet")),
                parquet_bytes(&[index]).into(),
            )
            .await?;
    }
    let runtime = RuntimeEnvBuilder::new()
        .with_object_list_cache_limit(1024 * 1024)
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(1)))
        .build_arc()?;
    runtime.register_object_store(
        ObjectStoreUrl::parse("memory://")?.as_ref(),
        Arc::clone(&store) as Arc<dyn ObjectStore>,
    );
    let state = datafusion::execution::SessionStateBuilder::new()
        .with_config(SessionConfig::new().with_collect_statistics(true))
        .with_runtime_env(runtime)
        .build();
    let path = ListingTableUrl::parse("memory:///table/")?;
    let warmed = path
        .list_all_files(&state, store.as_ref(), ".parquet")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(warmed.len(), 2);
    let table = ListingTable::try_new(
        ListingTableConfig::new(path)
            .with_listing_options(
                ListingOptions::new(Arc::new(ParquetFormat::default()))
                    .with_file_extension(".parquet"),
            )
            .with_schema(Arc::new(Schema::new(vec![Field::new(
                "id",
                DataType::Int32,
                false,
            )]))),
    )?;
    let error = table
        .list_files_for_scan(&state, &[], None)
        .await
        .expect_err("the cached selection must reserve memory before cloning metadata");
    assert!(
        error.to_string().contains("cached listing selection"),
        "{error}"
    );
    Ok(())
}

#[tokio::test]
async fn cached_listing_index_budget_tracks_allocated_capacity() -> Result<()> {
    let store = Arc::new(InMemory::new());
    for index in 0..100 {
        store
            .put(
                &Path::from(format!("table/{index:03}.parquet")),
                vec![1; 100].into(),
            )
            .await?;
    }
    let runtime = RuntimeEnvBuilder::new()
        .with_object_list_cache_limit(1024 * 1024)
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(2048)))
        .build_arc()?;
    runtime.register_object_store(
        ObjectStoreUrl::parse("memory://")?.as_ref(),
        Arc::clone(&store) as Arc<dyn ObjectStore>,
    );
    let state = datafusion::execution::SessionStateBuilder::new()
        .with_config(SessionConfig::new().with_collect_statistics(false))
        .with_runtime_env(runtime)
        .build();
    let path = ListingTableUrl::parse("memory:///table/")?;
    let warmed = path
        .list_all_files(&state, store.as_ref(), ".parquet")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(warmed.len(), 100);
    let table = ListingTable::try_new(
        ListingTableConfig::new(path)
            .with_listing_options(
                ListingOptions::new(Arc::new(ParquetFormat::default()))
                    .with_file_extension(".parquet"),
            )
            .with_schema(Arc::new(Schema::new(vec![Field::new(
                "id",
                DataType::Int32,
                false,
            )]))),
    )?;
    let listed = table.list_files_for_scan(&state, &[], None).await?;
    assert_eq!(
        listed
            .file_groups
            .iter()
            .map(|group| group.len())
            .sum::<usize>(),
        100
    );
    Ok(())
}

#[tokio::test]
async fn partition_inference_reports_a_list_error_after_its_ten_sampled_files()
-> Result<()> {
    let store = InMemory::new();
    for index in 0..11 {
        store
            .put(
                &Path::from(format!("table/p=1/{index}.parquet")),
                vec![1; 10].into(),
            )
            .await?;
    }
    let first = Path::from("table/p=1/0.parquet");
    let failing = Arc::new(InjectedListingStore(
        store.clone(),
        store.head(&first).await?,
        Some(10),
        None,
    ));
    let runtime = RuntimeEnvBuilder::new()
        .with_object_list_cache_limit(1)
        .build_arc()?;
    runtime.register_object_store(ObjectStoreUrl::parse("memory://")?.as_ref(), failing);
    let state = datafusion::execution::SessionStateBuilder::new()
        .with_runtime_env(runtime)
        .build();
    let table = ListingTableUrl::parse("memory:///table/")?;
    for fresh in [false, true] {
        let options = ListingOptions::new(Arc::new(ParquetFormat::default()))
            .with_file_extension(".parquet")
            .with_fresh_file_listing(fresh);
        let error = options
            .infer_partitions(&state, &table)
            .await
            .expect_err("partition inference must report a late LIST error");
        assert!(
            error.to_string().contains("injected late LIST error"),
            "unexpected inference error: {error}"
        );
    }
    Ok(())
}

/// Hive's convention: a name starting with `_` or `.` is a marker, and a data
/// object carries no extension.
#[derive(Debug)]
struct HiveDataFiles;

impl ListingFileFilter for HiveDataFiles {
    fn is_data_file(&self, object: &ObjectMeta) -> Result<bool> {
        let name = object.location.filename().unwrap_or_default();
        Ok(!name.starts_with(['_', '.']) && !name.contains('.'))
    }

    fn accepts_inserted_files(&self, file_extension: &str) -> bool {
        file_extension.is_empty()
    }
}

/// Refuses to list an object named `stray`.
#[derive(Debug)]
struct RejectStray;

impl ListingFileFilter for RejectStray {
    fn is_data_file(&self, object: &ObjectMeta) -> Result<bool> {
        if object.location.filename() == Some("stray") {
            return Err(DataFusionError::Configuration(format!(
                "'{}' is not under a partition directory",
                object.location
            )));
        }
        Ok(true)
    }

    fn accepts_inserted_files(&self, _file_extension: &str) -> bool {
        true
    }
}

#[derive(Debug)]
struct InjectedListingStore(
    InMemory,
    ObjectMeta,
    Option<usize>,
    Option<Arc<AtomicUsize>>,
);

impl std::fmt::Display for InjectedListingStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "InjectedListingStore")
    }
}

#[async_trait]
impl ObjectStore for InjectedListingStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.0.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.0.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.0.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.0.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let listing = self.0.list(prefix);
        let Some(limit) = self.2 else {
            return listing;
        };
        listing
            .take(limit)
            .chain(futures::stream::once(async {
                Err(object_store::Error::NotImplemented {
                    operation: "injected late LIST error".to_string(),
                    implementer: "InjectedListingStore".to_string(),
                })
            }))
            .boxed()
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&Path>,
    ) -> object_store::Result<ListResult> {
        match self.3.as_ref().map(|error| error.load(Ordering::Relaxed)) {
            Some(1) => {
                return Err(object_store::Error::NotFound {
                    path: prefix.map_or_else(String::new, ToString::to_string),
                    source: Box::new(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        "injected missing directory",
                    )),
                });
            }
            Some(2) => {
                return Err(object_store::Error::NotSupported {
                    source: Box::new(std::io::Error::other(
                        "injected unsupported delimiter",
                    )),
                });
            }
            Some(3) => {
                return Err(object_store::Error::PermissionDenied {
                    path: prefix.map_or_else(String::new, ToString::to_string),
                    source: Box::new(std::io::Error::other("injected access denial")),
                });
            }
            _ => {}
        }
        let mut listed = self.0.list_with_delimiter(prefix).await?;
        if prefix == Some(&self.1.location) {
            listed.objects.push(self.1.clone());
        }
        Ok(listed)
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.0.copy_opts(from, to, options).await
    }
}

#[derive(Debug)]
struct RejectCollectionMarker;

impl ListingFileFilter for RejectCollectionMarker {
    fn is_data_file(&self, object: &ObjectMeta) -> Result<bool> {
        if object.location == Path::from("tablepath") {
            return Err(DataFusionError::Configuration(
                "collection marker reached the file filter".to_string(),
            ));
        }
        Ok(true)
    }

    fn accepts_inserted_files(&self, _file_extension: &str) -> bool {
        true
    }
}

#[tokio::test]
async fn a_collection_marker_is_not_a_direct_partition_file() -> Result<()> {
    let store = InMemory::new();
    let marker = Path::from("tablepath");
    let data = Path::from("tablepath/p=1/data.parquet");
    store.put(&marker, vec![1; 10].into()).await?;
    store.put(&data, vec![2; 10].into()).await?;
    let marker_store =
        InjectedListingStore(store.clone(), store.head(&marker).await?, None, None);
    let state = datafusion::execution::SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath/")?;
    let columns = [("p".to_string(), DataType::Int32)];
    let filters = [col("p").eq(lit(1))];
    let files = pruned_partition_list_with_metadata(
        &state,
        &marker_store,
        &table,
        &filters,
        "",
        &columns,
        &[],
        &[],
        Some(&RejectCollectionMarker),
    )
    .await?
    .map_ok(|file| file.object_meta.location)
    .try_collect::<Vec<_>>()
    .await?;
    assert_eq!(files, [data]);
    Ok(())
}

#[derive(Debug)]
struct SingleUseFilter {
    calls: AtomicUsize,
    fail_first: bool,
}

impl ListingFileFilter for SingleUseFilter {
    fn is_data_file(&self, object: &ObjectMeta) -> Result<bool> {
        let call = self.calls.fetch_add(1, Ordering::Relaxed);
        if (self.fail_first && call == 0) || (!self.fail_first && call > 0) {
            return Err(DataFusionError::Configuration(format!(
                "filter rejected '{}' on call {}",
                object.location,
                call + 1
            )));
        }
        Ok(true)
    }

    fn accepts_inserted_files(&self, _file_extension: &str) -> bool {
        true
    }
}

#[tokio::test]
async fn cached_file_filter_uses_each_objects_first_outcome_once() -> Result<()> {
    let (store, state) =
        make_test_store_and_state(&[("tablepath/p=1/data.parquet", 100)]);
    let table = ListingTableUrl::parse("file:///tablepath/")?;
    let columns = [("p".to_string(), DataType::Int32)];
    let filters = [col("p").eq(lit(1))];
    let cold_filter = SingleUseFilter {
        calls: AtomicUsize::new(0),
        fail_first: false,
    };
    let cold = pruned_partition_list_with_metadata(
        state.as_ref(),
        store.as_ref(),
        &table,
        &filters,
        "",
        &columns,
        &[],
        &[],
        Some(&cold_filter),
    )
    .await?
    .try_collect::<Vec<_>>()
    .await?;
    assert_eq!(cold.len(), 1);
    assert_eq!(
        cold[0].object_meta.location.as_ref(),
        "tablepath/p=1/data.parquet"
    );
    assert_eq!(cold_filter.calls.load(Ordering::Relaxed), 1);

    let warmed = table
        .list_all_files(state.as_ref(), store.as_ref(), "")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(warmed.len(), 1);
    let warm_filter = SingleUseFilter {
        calls: AtomicUsize::new(0),
        fail_first: false,
    };
    let warm = pruned_partition_list_with_metadata(
        state.as_ref(),
        store.as_ref(),
        &table,
        &filters,
        "",
        &columns,
        &[],
        &[],
        Some(&warm_filter),
    )
    .await?
    .try_collect::<Vec<_>>()
    .await?;
    assert_eq!(warm.len(), 1);
    assert_eq!(warm[0].object_meta.location, cold[0].object_meta.location);
    assert_eq!(warm_filter.calls.load(Ordering::Relaxed), 1);

    let error_filter = SingleUseFilter {
        calls: AtomicUsize::new(0),
        fail_first: true,
    };
    let error = pruned_partition_list_with_metadata(
        state.as_ref(),
        store.as_ref(),
        &table,
        &filters,
        "",
        &columns,
        &[],
        &[],
        Some(&error_filter),
    )
    .await?
    .try_collect::<Vec<_>>()
    .await
    .expect_err("the first filter outcome remains an error");
    assert_eq!(
        error.strip_backtrace(),
        "Invalid or Unsupported Configuration: filter rejected 'tablepath/p=1/data.parquet' on call 1"
    );
    assert_eq!(error_filter.calls.load(Ordering::Relaxed), 1);
    Ok(())
}

#[tokio::test]
async fn a_limited_cached_scan_filters_only_the_file_it_reaches() -> Result<()> {
    let first = "tablepath/p=1/a.parquet";
    let second = "tablepath/p=1/b.parquet";
    let (store, state) = make_test_store_and_state(&[(first, 100), (second, 100)]);
    let table = ListingTableUrl::parse("file:///tablepath/")?;
    let columns = [("p".to_string(), DataType::Int32)];
    let filters = [col("p").eq(lit(1))];
    let cold_filter = SingleUseFilter {
        calls: AtomicUsize::new(0),
        fail_first: false,
    };
    let cold = pruned_partition_list_with_metadata(
        state.as_ref(),
        store.as_ref(),
        &table,
        &filters,
        "",
        &columns,
        &[],
        &[],
        Some(&cold_filter),
    )
    .await?
    .take(1)
    .try_collect::<Vec<_>>()
    .await?;
    assert_eq!(cold.len(), 1);
    assert_eq!(cold[0].object_meta.location.as_ref(), first);
    assert_eq!(cold_filter.calls.load(Ordering::Relaxed), 1);

    let cached = table
        .list_all_files(state.as_ref(), store.as_ref(), "")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(cached.len(), 2);
    let warm_filter = SingleUseFilter {
        calls: AtomicUsize::new(0),
        fail_first: false,
    };
    let warm = pruned_partition_list_with_metadata(
        state.as_ref(),
        store.as_ref(),
        &table,
        &filters,
        "",
        &columns,
        &[],
        &[],
        Some(&warm_filter),
    )
    .await?
    .take(1)
    .try_collect::<Vec<_>>()
    .await?;
    assert_eq!(warm.len(), 1);
    assert_eq!(warm[0].object_meta.location, cold[0].object_meta.location);
    assert_eq!(warm_filter.calls.load(Ordering::Relaxed), 1);
    Ok(())
}

async fn list(
    files: &[(&str, u64)],
    partition_cols: &[(String, DataType)],
    file_filter: Option<&dyn ListingFileFilter>,
) -> Result<Vec<String>> {
    let (store, state) = make_test_store_and_state(files);
    let mut listed: Vec<String> = pruned_partition_list_with_metadata(
        state.as_ref(),
        store.as_ref(),
        &ListingTableUrl::parse("file:///tablepath/").unwrap(),
        &[],
        "",
        partition_cols,
        &[],
        &[],
        file_filter,
    )
    .await?
    .map_ok(|file| file.object_meta.location.to_string())
    .try_collect()
    .await?;
    listed.sort();
    Ok(listed)
}

#[tokio::test]
async fn the_file_filter_drops_markers_an_empty_extension_lists() {
    let files = [
        ("tablepath/p=1/000000_0", 100),
        ("tablepath/p=1/_SUCCESS", 10),
        ("tablepath/p=1/.000000_0.crc", 10),
        ("tablepath/p=2/000001_0", 100),
    ];
    let partition_cols = [("p".to_string(), DataType::Utf8)];

    assert_eq!(
        list(&files, &partition_cols, None).await.unwrap().len(),
        4,
        "an empty extension lists every object, markers included"
    );
    assert_eq!(
        list(&files, &partition_cols, Some(&HiveDataFiles))
            .await
            .unwrap(),
        ["tablepath/p=1/000000_0", "tablepath/p=2/000001_0"]
    );
}

#[tokio::test]
async fn a_file_filter_error_is_not_hidden_by_partition_parsing() {
    let files = [("tablepath/p=1/000000_0", 100), ("tablepath/stray", 100)];
    let partition_cols = [("p".to_string(), DataType::Utf8)];

    assert_eq!(
        list(&files, &partition_cols, None).await.unwrap(),
        ["tablepath/p=1/000000_0"],
        "partition parsing skips an object outside the partition directories"
    );
    let err = list(&files, &partition_cols, Some(&RejectStray))
        .await
        .expect_err("the filter sees the object before partition parsing skips it");
    assert_eq!(
        err.strip_backtrace(),
        "Invalid or Unsupported Configuration: 'tablepath/stray' is not under a partition directory"
    );
}

#[tokio::test]
async fn a_warm_listing_reports_the_same_root_file_filter_error() {
    let (store, state) = make_test_store_and_state(&[
        ("tablepath/p=1/000000_0", 100),
        ("tablepath/stray", 100),
    ]);
    let table = ListingTableUrl::parse("file:///tablepath/").unwrap();
    let columns = [("p".to_string(), DataType::Utf8)];
    let filters = [col("p").eq(lit("1"))];
    let scan = || {
        pruned_partition_list_with_metadata(
            state.as_ref(),
            store.as_ref(),
            &table,
            &filters,
            "",
            &columns,
            &[],
            &[],
            Some(&RejectStray),
        )
    };
    let cold = scan().await.unwrap().try_collect::<Vec<_>>().await;
    let expected = "Invalid or Unsupported Configuration: 'tablepath/stray' is not under a partition directory";
    assert_eq!(cold.unwrap_err().strip_backtrace(), expected);

    let cached = table
        .list_prefixed_files(state.as_ref(), store.as_ref(), None, "")
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(cached.len(), 2);
    let warm = scan().await.unwrap().try_collect::<Vec<_>>().await;
    assert_eq!(warm.unwrap_err().strip_backtrace(), expected);
}

#[tokio::test]
async fn a_limited_scan_reports_the_same_root_filter_error_with_a_warm_cache()
-> Result<()> {
    let (store, state) = make_test_store_and_state(&[
        ("tablepath/p=1/data.parquet", 100),
        ("tablepath/stray", 100),
    ]);
    let table = ListingTableUrl::parse("file:///tablepath/").unwrap();
    let columns = [("p".to_string(), DataType::Utf8)];
    let filters = [col("p").eq(lit("1"))];
    let first = || {
        pruned_partition_list_with_metadata(
            state.as_ref(),
            store.as_ref(),
            &table,
            &filters,
            "",
            &columns,
            &[],
            &[],
            Some(&RejectStray),
        )
    };
    let expected = "Invalid or Unsupported Configuration: 'tablepath/stray' is not under a partition directory";
    assert_eq!(
        first()
            .await?
            .take(1)
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err()
            .strip_backtrace(),
        expected
    );
    table
        .list_all_files(state.as_ref(), store.as_ref(), "")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(
        first()
            .await?
            .take(1)
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err()
            .strip_backtrace(),
        expected
    );
    Ok(())
}

#[tokio::test]
async fn cached_scan_follows_fallback_order_after_directory_listing_disappears()
-> Result<()> {
    let data = Path::from("tablepath/p=1/data.parquet");
    let stray = Path::from("tablepath/stray");
    let inner = InMemory::new();
    for path in [&data, &stray] {
        inner.put(path, vec![0; 100].into()).await?;
    }
    let missing = Arc::new(AtomicUsize::new(0));
    let store = InjectedListingStore(
        inner.clone(),
        inner.head(&data).await?,
        None,
        Some(Arc::clone(&missing)),
    );
    let state = datafusion::execution::SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath/")?;
    let columns = [("p".to_string(), DataType::Utf8)];
    let filters = [col("p").eq(lit("1"))];
    let first = || {
        pruned_partition_list_with_metadata(
            &state,
            &store,
            &table,
            &filters,
            "",
            &columns,
            &[],
            &[],
            Some(&RejectStray),
        )
    };
    let expected = "Invalid or Unsupported Configuration: 'tablepath/stray' is not under a partition directory";
    assert_eq!(
        first()
            .await?
            .take(1)
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err()
            .strip_backtrace(),
        expected
    );
    let cached = table
        .list_all_files(&state, &store, "")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(cached[0].location, data);
    assert_eq!(cached[1].location, stray);
    missing.store(1, Ordering::Relaxed);
    let fresh_state = datafusion::execution::SessionStateBuilder::new().build();
    let cold = pruned_partition_list_with_metadata(
        &fresh_state,
        &store,
        &table,
        &filters,
        "",
        &columns,
        &[],
        &[],
        Some(&RejectStray),
    )
    .await?
    .take(1)
    .try_collect::<Vec<_>>()
    .await?;
    assert_eq!(cold.len(), 1);
    assert_eq!(cold[0].object_meta.location, data);
    let warm = first().await?.take(1).try_collect::<Vec<_>>().await?;
    assert_eq!(warm.len(), 1);
    assert_eq!(warm[0].object_meta.location, data);
    Ok(())
}

#[tokio::test]
async fn missing_directory_listing_keeps_cached_fallback_order_without_file_filter()
-> Result<()> {
    let data = Path::from("tablepath/p=1/data.parquet");
    let malformed = Path::from("tablepath/p=bad.parquet");
    let inner = InMemory::new();
    for path in [&data, &malformed] {
        inner.put(path, vec![0; 100].into()).await?;
    }
    let store = InjectedListingStore(
        inner.clone(),
        inner.head(&data).await?,
        None,
        Some(Arc::new(AtomicUsize::new(1))),
    );
    let state = datafusion::execution::SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath/")?;
    let columns = [("p".to_string(), DataType::Int32)];
    let filters = [col("p").eq(lit(1))];
    let first = || {
        pruned_partition_list_with_metadata(
            &state,
            &store,
            &table,
            &filters,
            ".parquet",
            &columns,
            &[],
            &[],
            None,
        )
    };
    let cold = first().await?.take(1).try_collect::<Vec<_>>().await?;
    assert_eq!(cold.len(), 1);
    assert_eq!(cold[0].object_meta.location, data);
    table
        .list_all_files(&state, &store, ".parquet")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    let warm = first().await?.take(1).try_collect::<Vec<_>>().await?;
    assert_eq!(warm.len(), 1);
    assert_eq!(warm[0].object_meta.location, data);
    Ok(())
}

#[tokio::test]
async fn stable_missing_directory_listing_keeps_file_filter_order_after_caching()
-> Result<()> {
    let data = Path::from("tablepath/p=1/data.parquet");
    let stray = Path::from("tablepath/stray");
    let inner = InMemory::new();
    for path in [&data, &stray] {
        inner.put(path, vec![1; 100].into()).await?;
    }
    let store = InjectedListingStore(
        inner.clone(),
        inner.head(&data).await?,
        None,
        Some(Arc::new(AtomicUsize::new(1))),
    );
    let state = datafusion::execution::SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath/")?;
    let columns = [("p".to_string(), DataType::Utf8)];
    let filters = [col("p").eq(lit("1"))];
    let first = || {
        pruned_partition_list_with_metadata(
            &state,
            &store,
            &table,
            &filters,
            "",
            &columns,
            &[],
            &[],
            Some(&RejectStray),
        )
    };
    let cold = first().await?.take(1).try_collect::<Vec<_>>().await?;
    assert_eq!(cold.len(), 1);
    assert_eq!(cold[0].object_meta.location, data);
    let cached = table
        .list_all_files(&state, &store, "")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(cached.len(), 2);
    let warm = first().await?.take(1).try_collect::<Vec<_>>().await?;
    assert_eq!(warm.len(), 1);
    assert_eq!(warm[0].object_meta.location, data);
    Ok(())
}

#[tokio::test]
async fn unsupported_directory_listing_keeps_cached_fallback_order() -> Result<()> {
    let data = Path::from("tablepath/p=1/data.parquet");
    let stray = Path::from("tablepath/stray");
    let inner = InMemory::new();
    for path in [&data, &stray] {
        inner.put(path, vec![0; 100].into()).await?;
    }
    let store = InjectedListingStore(
        inner.clone(),
        inner.head(&data).await?,
        None,
        Some(Arc::new(AtomicUsize::new(2))),
    );
    let state = datafusion::execution::SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath/")?;
    let columns = [("p".to_string(), DataType::Utf8)];
    let filters = [col("p").eq(lit("1"))];
    let first = || {
        pruned_partition_list_with_metadata(
            &state,
            &store,
            &table,
            &filters,
            "",
            &columns,
            &[],
            &[],
            Some(&RejectStray),
        )
    };
    let cold = first().await?.take(1).try_collect::<Vec<_>>().await?;
    assert_eq!(cold.len(), 1);
    assert_eq!(cold[0].object_meta.location, data);
    let cached = table
        .list_all_files(&state, &store, "")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(cached[0].location, data);
    let warm = first().await?.take(1).try_collect::<Vec<_>>().await?;
    assert_eq!(warm.len(), 1);
    assert_eq!(warm[0].object_meta.location, data);
    Ok(())
}

#[tokio::test]
async fn a_limited_scan_keeps_matching_partition_order_with_a_warm_cache() -> Result<()> {
    let data = "tablepath/p=1.0/data.parquet";
    let stray = "tablepath/p=1/stray";
    let store = NoDirectoryListing(
        InMemory::new(),
        AtomicUsize::new(0),
        Some(Path::from("never")),
        Some(Path::from(data)),
        AtomicUsize::new(0),
    );
    for name in [data, stray] {
        store.0.put(&Path::from(name), vec![0; 100].into()).await?;
    }
    let state = datafusion::execution::SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath/")?;
    let columns = [("p".to_string(), DataType::Float64)];
    let filters = [col("p").eq(lit(1.0_f64))];
    let first = || {
        pruned_partition_list_with_metadata(
            &state,
            &store,
            &table,
            &filters,
            "",
            &columns,
            &[],
            &[],
            Some(&RejectStray),
        )
    };
    let expected = format!(
        "Invalid or Unsupported Configuration: '{stray}' is not under a partition directory"
    );
    assert_eq!(
        first()
            .await?
            .take(1)
            .try_collect::<Vec<_>>()
            .await
            .expect_err("the first directory contains the rejected object")
            .strip_backtrace(),
        expected
    );
    let cached = table
        .list_all_files(&state, &store, "")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(cached.len(), 2);
    assert_eq!(cached[0].location.as_ref(), data);
    assert_eq!(
        first()
            .await?
            .take(1)
            .try_collect::<Vec<_>>()
            .await
            .expect_err("the warmed scan reports the same first error")
            .strip_backtrace(),
        expected
    );
    store.0.delete(&Path::from(stray)).await?;
    let still_cached = table
        .list_all_files(&state, &store, "")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(still_cached.len(), 2);
    assert_eq!(
        first()
            .await?
            .take(1)
            .try_collect::<Vec<_>>()
            .await
            .expect_err("a deleted directory remains in the cached snapshot")
            .strip_backtrace(),
        expected
    );
    Ok(())
}

#[tokio::test]
async fn a_limited_cached_scan_keeps_direct_errors_after_the_live_tree_disappears()
-> Result<()> {
    let data = "tablepath/a=1/b=2/data.parquet";
    let stray = "tablepath/a=1/stray";
    let store = NoDirectoryListing(
        InMemory::new(),
        AtomicUsize::new(0),
        Some(Path::from("never")),
        Some(Path::from(data)),
        AtomicUsize::new(0),
    );
    for name in [data, stray] {
        store.0.put(&Path::from(name), vec![0; 100].into()).await?;
    }
    let state = datafusion::execution::SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath/")?;
    let columns = [
        ("a".to_string(), DataType::Int32),
        ("b".to_string(), DataType::Int32),
    ];
    let filters = [col("a").eq(lit(1)).and(col("b").eq(lit(2)))];
    let first = || {
        pruned_partition_list_with_metadata(
            &state,
            &store,
            &table,
            &filters,
            "",
            &columns,
            &[],
            &[],
            Some(&RejectStray),
        )
    };
    let expected = format!(
        "Invalid or Unsupported Configuration: '{stray}' is not under a partition directory"
    );
    assert_eq!(
        first()
            .await?
            .take(1)
            .try_collect::<Vec<_>>()
            .await
            .expect_err("the cold scan sees the direct object")
            .strip_backtrace(),
        expected
    );
    let cached = table
        .list_all_files(&state, &store, "")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(cached.len(), 2);
    assert_eq!(cached[0].location.as_ref(), data);
    for name in [data, stray] {
        store.0.delete(&Path::from(name)).await?;
    }
    let still_cached = table
        .list_all_files(&state, &store, "")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(still_cached.len(), 2);
    assert_eq!(
        first()
            .await?
            .take(1)
            .try_collect::<Vec<_>>()
            .await
            .expect_err("the cached direct object remains first")
            .strip_backtrace(),
        expected
    );
    Ok(())
}

#[tokio::test]
async fn a_limited_cached_scan_keeps_nested_order_after_the_live_tree_disappears()
-> Result<()> {
    let data = "tablepath/a=1/b=1.0/data.parquet";
    let stray = "tablepath/a=1/b=1/stray";
    let store = NoDirectoryListing(
        InMemory::new(),
        AtomicUsize::new(0),
        Some(Path::from("never")),
        Some(Path::from(data)),
        AtomicUsize::new(0),
    );
    for name in [data, stray] {
        store.0.put(&Path::from(name), vec![0; 100].into()).await?;
    }
    let state = datafusion::execution::SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath/")?;
    let columns = [
        ("a".to_string(), DataType::Int32),
        ("b".to_string(), DataType::Float64),
    ];
    let filters = [col("a").eq(lit(1)).and(col("b").eq(lit(1.0_f64)))];
    let first = || {
        pruned_partition_list_with_metadata(
            &state,
            &store,
            &table,
            &filters,
            "",
            &columns,
            &[],
            &[],
            Some(&RejectStray),
        )
    };
    let expected = format!(
        "Invalid or Unsupported Configuration: '{stray}' is not under a partition directory"
    );
    assert_eq!(
        first()
            .await?
            .take(1)
            .try_collect::<Vec<_>>()
            .await
            .expect_err("the first nested directory contains the rejected object")
            .strip_backtrace(),
        expected
    );
    let cached = table
        .list_all_files(&state, &store, "")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(cached.len(), 2);
    assert_eq!(cached[0].location.as_ref(), data);
    for name in [data, stray] {
        store.0.delete(&Path::from(name)).await?;
    }
    let still_cached = table
        .list_all_files(&state, &store, "")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(still_cached.len(), 2);
    assert_eq!(
        first()
            .await?
            .take(1)
            .try_collect::<Vec<_>>()
            .await
            .expect_err("the cached nested directories keep their order")
            .strip_backtrace(),
        expected
    );
    Ok(())
}

#[tokio::test]
async fn a_limited_partial_fallback_keeps_prefix_order_with_a_warm_cache() -> Result<()> {
    let data = "tablepath/a=1.0/b=2/data.parquet";
    let stray = "tablepath/a=1/b=2/stray";
    let store = NoDirectoryListing(
        InMemory::new(),
        AtomicUsize::new(0),
        Some(Path::from("tablepath/a=1")),
        Some(Path::from(data)),
        AtomicUsize::new(0),
    );
    for name in [data, stray] {
        store.0.put(&Path::from(name), vec![0; 100].into()).await?;
    }
    let state = datafusion::execution::SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath/")?;
    let columns = [
        ("a".to_string(), DataType::Float64),
        ("b".to_string(), DataType::Int32),
    ];
    let filters = [col("a").eq(lit(1.0_f64)).and(col("b").eq(lit(2)))];
    let first = || {
        pruned_partition_list_with_metadata(
            &state,
            &store,
            &table,
            &filters,
            "",
            &columns,
            &[],
            &[],
            Some(&RejectStray),
        )
    };
    let expected = format!(
        "Invalid or Unsupported Configuration: '{stray}' is not under a partition directory"
    );
    assert_eq!(
        first()
            .await?
            .take(1)
            .try_collect::<Vec<_>>()
            .await
            .expect_err("the cold fallback visits the first matching prefix")
            .strip_backtrace(),
        expected
    );
    let cached = table
        .list_all_files(&state, &store, "")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(cached.len(), 2);
    assert_eq!(cached[0].location.as_ref(), data);
    assert_eq!(
        first()
            .await?
            .take(1)
            .try_collect::<Vec<_>>()
            .await
            .expect_err("the cached fallback visits the same prefix first")
            .strip_backtrace(),
        expected
    );
    Ok(())
}

#[tokio::test]
async fn a_limited_fallback_listing_keeps_file_filter_order_after_caching() -> Result<()>
{
    let store = NoDirectoryListing(
        InMemory::new(),
        AtomicUsize::new(0),
        None,
        Some(Path::from("tablepath/p=1/data.parquet")),
        AtomicUsize::new(0),
    );
    for name in ["tablepath/p=1/data.parquet", "tablepath/stray"] {
        store.0.put(&Path::from(name), vec![0; 100].into()).await?;
    }
    let state = datafusion::execution::SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath/")?;
    let columns = [("p".to_string(), DataType::Utf8)];
    let filters = [col("p").eq(lit("1"))];
    let first = || {
        pruned_partition_list_with_metadata(
            &state,
            &store,
            &table,
            &filters,
            "",
            &columns,
            &[],
            &[],
            Some(&RejectStray),
        )
    };
    let first_listed = store
        .list(Some(&Path::from("tablepath")))
        .next()
        .await
        .unwrap()?;
    assert_eq!(first_listed.location.as_ref(), "tablepath/p=1/data.parquet");
    let cold = first().await?.take(1).try_collect::<Vec<_>>().await?;
    assert_eq!(cold.len(), 1);
    assert_eq!(
        cold[0].object_meta.location.as_ref(),
        "tablepath/p=1/data.parquet"
    );
    let warm = first().await?.take(1).try_collect::<Vec<_>>().await?;
    assert_eq!(warm.len(), 1);
    assert_eq!(warm[0].object_meta.location, cold[0].object_meta.location);
    Ok(())
}

#[tokio::test]
async fn a_cached_fallback_without_file_filter_keeps_the_first_valid_file() -> Result<()>
{
    let data = "tablepath/p=1/data.parquet";
    let malformed = "tablepath/p=bad.parquet";
    let store = NoDirectoryListing(
        InMemory::new(),
        AtomicUsize::new(0),
        None,
        Some(Path::from(data)),
        AtomicUsize::new(0),
    );
    for name in [data, malformed] {
        store.0.put(&Path::from(name), vec![0; 100].into()).await?;
    }
    let state = datafusion::execution::SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath/")?;
    let columns = [("p".to_string(), DataType::Int32)];
    let filters = [col("p").eq(lit(1))];
    let first = || {
        pruned_partition_list_with_metadata(
            &state,
            &store,
            &table,
            &filters,
            ".parquet",
            &columns,
            &[],
            &[],
            None,
        )
    };
    let cold = first().await?.take(1).try_collect::<Vec<_>>().await?;
    assert_eq!(cold.len(), 1);
    assert_eq!(cold[0].object_meta.location.as_ref(), data);
    table
        .list_all_files(&state, &store, ".parquet")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    let warm = first().await?.take(1).try_collect::<Vec<_>>().await?;
    assert_eq!(warm.len(), 1);
    assert_eq!(warm[0].object_meta.location.as_ref(), data);
    Ok(())
}

#[tokio::test]
async fn a_cached_fallback_keeps_unreadable_partition_values_after_the_first_file()
-> Result<()> {
    let data = "tablepath/p=1/data.parquet";
    let unreadable = "tablepath/p=-/bad.parquet";
    let store = NoDirectoryListing(
        InMemory::new(),
        AtomicUsize::new(0),
        None,
        Some(Path::from(data)),
        AtomicUsize::new(0),
    );
    for name in [data, unreadable] {
        store.0.put(&Path::from(name), vec![0; 100].into()).await?;
    }
    let state = datafusion::execution::SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath/")?;
    let columns = [("p".to_string(), DataType::Int32)];
    let filters = [col("p").eq(lit(1))];
    let first = || {
        pruned_partition_list_with_metadata(
            &state,
            &store,
            &table,
            &filters,
            ".parquet",
            &columns,
            &[],
            &[],
            None,
        )
    };
    let cold = first().await?.take(1).try_collect::<Vec<_>>().await?;
    assert_eq!(cold.len(), 1);
    assert_eq!(cold[0].object_meta.location.as_ref(), data);
    table
        .list_all_files(&state, &store, ".parquet")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    let warm = first().await?.take(1).try_collect::<Vec<_>>().await?;
    assert_eq!(warm.len(), 1);
    assert_eq!(warm[0].object_meta.location.as_ref(), data);
    Ok(())
}

#[tokio::test]
async fn a_partial_fallback_keeps_file_filter_order_after_caching() -> Result<()> {
    let data = "tablepath/a=1/b=2/data.parquet";
    let store = NoDirectoryListing(
        InMemory::new(),
        AtomicUsize::new(0),
        Some(Path::from("tablepath/a=1")),
        Some(Path::from(data)),
        AtomicUsize::new(0),
    );
    for name in [data, "tablepath/a=1/stray"] {
        store.0.put(&Path::from(name), vec![0; 100].into()).await?;
    }
    let first_listed = store
        .list(Some(&Path::from("tablepath/a=1")))
        .next()
        .await
        .expect("the prefix has a first object")?;
    assert_eq!(first_listed.location.as_ref(), data);
    let state = datafusion::execution::SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath/")?;
    let columns = [
        ("a".to_string(), DataType::Utf8),
        ("b".to_string(), DataType::Utf8),
    ];
    let filters = [col("a").eq(lit("1")).and(col("b").eq(lit("2")))];
    let first = || {
        pruned_partition_list_with_metadata(
            &state,
            &store,
            &table,
            &filters,
            "",
            &columns,
            &[],
            &[],
            Some(&RejectStray),
        )
    };
    let cold = first()
        .await?
        .take(1)
        .try_collect::<Vec<_>>()
        .await
        .expect("the cold partial fallback selects the first file");
    assert_eq!(cold.len(), 1);
    assert_eq!(cold[0].object_meta.location.as_ref(), data);
    let warmed = table
        .list_all_files(&state, &store, "")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(warmed.len(), 2);
    let warm = first()
        .await?
        .take(1)
        .try_collect::<Vec<_>>()
        .await
        .expect("the cached partial fallback selects the same first file");
    assert_eq!(warm.len(), 1);
    assert_eq!(warm[0].object_meta.location.as_ref(), data);
    for key in [data, "tablepath/a=1/stray"] {
        store.0.delete(&Path::from(key)).await?;
    }
    let cached = first().await?.take(1).try_collect::<Vec<_>>().await?;
    assert_eq!(cached.len(), 1);
    assert_eq!(cached[0].object_meta.location.as_ref(), data);
    Ok(())
}

#[tokio::test]
async fn cached_direct_file_errors_survive_a_store_delete() -> Result<()> {
    let data = "tablepath/p=1/data.parquet";
    let stray = Path::from("tablepath/stray");
    let store = NoDirectoryListing(
        InMemory::new(),
        AtomicUsize::new(0),
        Some(Path::from("never")),
        Some(Path::from(data)),
        AtomicUsize::new(0),
    );
    for name in [data, stray.as_ref()] {
        store.0.put(&Path::from(name), vec![0; 100].into()).await?;
    }
    let state = datafusion::execution::SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath/")?;
    let warmed = table
        .list_all_files(&state, &store, "")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(warmed.len(), 2);
    assert_eq!(warmed[0].location.as_ref(), data);
    store.0.delete(&stray).await?;
    let still_cached = table
        .list_all_files(&state, &store, "")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(still_cached.len(), 2);

    let columns = [("p".to_string(), DataType::Utf8)];
    let filters = [col("p").eq(lit("1"))];
    let result = pruned_partition_list_with_metadata(
        &state,
        &store,
        &table,
        &filters,
        "",
        &columns,
        &[],
        &[],
        Some(&RejectStray),
    )
    .await?
    .take(1)
    .try_collect::<Vec<_>>()
    .await;
    assert_eq!(
        result.unwrap_err().strip_backtrace(),
        "Invalid or Unsupported Configuration: 'tablepath/stray' is not under a partition directory"
    );
    Ok(())
}

#[tokio::test]
async fn fresh_inference_ignores_a_stale_file_listing() -> Result<()> {
    let store = Arc::new(InMemory::new());
    let old = Path::from("tablepath/p=old/old.parquet");
    let new = Path::from("tablepath/q=new/new.parquet");
    store.put(&old, parquet_bytes(&[1]).into()).await?;
    let ctx = SessionContext::new();
    ctx.register_object_store(
        ObjectStoreUrl::parse("memory://")?.as_ref(),
        Arc::clone(&store) as _,
    );
    let table = ListingTableUrl::parse("memory:///tablepath/")?;
    let state = ctx.state();
    let warmed = table
        .list_all_files(&state, store.as_ref(), ".parquet")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(warmed.len(), 1);
    assert_eq!(warmed[0].location, old);
    store.delete(&old).await?;
    store.put(&new, parquet_bytes(&[2]).into()).await?;
    let stale = table
        .list_all_files(&state, store.as_ref(), ".parquet")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(stale[0].location, old);

    let options = ListingOptions::new(Arc::new(ParquetFormat::default()))
        .with_file_extension(".parquet")
        .with_fresh_file_listing(true);
    assert_eq!(options.infer_partitions(&state, &table).await?, ["q"]);
    assert_eq!(
        options.infer_schema(&state, &table).await?.field(0).name(),
        "id"
    );
    Ok(())
}

fn parquet_bytes(ids: &[i32]) -> Vec<u8> {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(ids.to_vec()))],
    )
    .unwrap();
    let mut out = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut out, schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    out
}

#[tokio::test]
async fn a_filtered_scan_keeps_per_file_statistics_and_skips_markers() -> Result<()> {
    let store = Arc::new(InMemory::new());
    for (name, bytes) in [
        ("tablepath/000000_0", parquet_bytes(&[1, 2, 3])),
        ("tablepath/000001_0", parquet_bytes(&[4, 5])),
        ("tablepath/_SUCCESS", b"not parquet".to_vec()),
    ] {
        store.put(&Path::from(name), bytes.into()).await?;
    }
    let ctx = SessionContext::new();
    ctx.register_object_store(ObjectStoreUrl::parse("memory://")?.as_ref(), store);

    let options = ListingOptions::new(Arc::new(ParquetFormat::default()))
        .with_file_extension("")
        .with_file_filter(Some(Arc::new(HiveDataFiles)));
    let table_path = ListingTableUrl::parse("memory:///tablepath/")?;
    let schema = options.infer_schema(&ctx.state(), &table_path).await?;
    let table = ListingTable::try_new(
        ListingTableConfig::new(table_path)
            .with_listing_options(options)
            .with_schema(schema),
    )?;

    let plan = table.scan(&ctx.state(), None, &[], None).await?;
    let rendered = displayable(plan.as_ref()).indent(true).to_string();
    assert!(
        rendered.contains("000000_0") && rendered.contains("000001_0"),
        "both data objects are scanned: {rendered}"
    );
    assert!(
        !rendered.contains("_SUCCESS"),
        "the marker is not scanned: {rendered}"
    );

    let statistics =
        StatisticsContext::new().compute(plan.as_ref(), &StatisticsArgs::new())?;
    assert_eq!(statistics.num_rows, Precision::Exact(5));

    ctx.register_table("hive", Arc::new(table))?;
    let sum = ctx
        .sql("SELECT sum(id) AS s FROM hive")
        .await?
        .collect()
        .await?;
    assert_eq!(
        sum[0]
            .column(0)
            .as_any()
            .downcast_ref::<arrow::array::Int64Array>()
            .expect("sum(Int32) is Int64")
            .value(0),
        15
    );
    Ok(())
}

/// A zero-byte object reaches the filter in every listing, so its answer for
/// the object does not depend on the operation that listed it, and an object
/// the filter accepts is still never read while it is empty.
#[tokio::test]
async fn every_listing_shows_the_file_filter_zero_byte_objects() -> Result<()> {
    let store = Arc::new(InMemory::new());
    for (name, bytes) in [
        ("tablepath/p=1/000000_0", parquet_bytes(&[1, 2, 3])),
        ("tablepath/stray", Vec::new()),
    ] {
        store.put(&Path::from(name), bytes.into()).await?;
    }
    let ctx = SessionContext::new();
    ctx.register_object_store(ObjectStoreUrl::parse("memory://")?.as_ref(), store);
    let table_path = ListingTableUrl::parse("memory:///tablepath/")?;
    let options = ListingOptions::new(Arc::new(ParquetFormat::default()))
        .with_file_extension("")
        .with_table_partition_cols(vec![("p".to_string(), DataType::Utf8)])
        .with_file_filter(Some(Arc::new(RejectStray)));
    let expected = "Invalid or Unsupported Configuration: 'tablepath/stray' is not under a partition directory";

    let err = options
        .infer_schema(&ctx.state(), &table_path)
        .await
        .expect_err("schema inference lists the zero-byte stray");
    assert_eq!(err.strip_backtrace(), expected);
    let err = options
        .infer_partitions(&ctx.state(), &table_path)
        .await
        .expect_err("partition inference lists the zero-byte stray");
    assert_eq!(err.strip_backtrace(), expected);

    let file_schema =
        Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let table = Arc::new(ListingTable::try_new(
        ListingTableConfig::new(table_path)
            .with_listing_options(options)
            .with_schema(file_schema),
    )?);
    let err = table
        .scan(&ctx.state(), None, &[], None)
        .await
        .expect_err("a scan lists the zero-byte stray");
    assert_eq!(err.strip_backtrace(), expected);
    ctx.register_table("t", table)?;
    let err = ctx
        .sql("INSERT INTO t VALUES (4, '1')")
        .await?
        .collect()
        .await
        .expect_err("an insert lists the zero-byte stray");
    assert_eq!(err.strip_backtrace(), expected);

    let files = [
        ("tablepath/p=1/000000_0", 100),
        ("tablepath/p=1/000001_0", 0),
    ];
    assert_eq!(
        list(
            &files,
            &[("p".to_string(), DataType::Utf8)],
            Some(&HiveDataFiles)
        )
        .await?,
        ["tablepath/p=1/000000_0"],
        "an accepted zero-byte object is not scanned"
    );
    Ok(())
}

async fn count_and_sum(ctx: &SessionContext) -> Result<String> {
    let batches = ctx
        .sql("SELECT count(*) AS n, sum(id) AS s FROM t")
        .await?
        .collect()
        .await?;
    Ok(arrow::util::pretty::pretty_format_batches(&batches)?.to_string())
}

/// Later scans read the files an insert writes, and an insert whose files the
/// filter would hide from them fails before it writes anything.
#[tokio::test]
async fn an_insert_writes_only_files_its_filter_accepts() -> Result<()> {
    for (file_filter, inserts) in [
        (Arc::new(RejectStray) as Arc<dyn ListingFileFilter>, true),
        (Arc::new(HiveDataFiles), false),
    ] {
        let store = Arc::new(InMemory::new());
        store
            .put(
                &Path::from("tablepath/000000_0"),
                parquet_bytes(&[1, 2, 3]).into(),
            )
            .await?;
        let ctx = SessionContext::new();
        ctx.register_object_store(
            ObjectStoreUrl::parse("memory://")?.as_ref(),
            Arc::clone(&store) as _,
        );
        let options = ListingOptions::new(Arc::new(ParquetFormat::default()))
            .with_file_extension("")
            .with_file_filter(Some(file_filter));
        let schema =
            Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let table = ListingTable::try_new(
            ListingTableConfig::new(ListingTableUrl::parse("memory:///tablepath/")?)
                .with_listing_options(options)
                .with_schema(schema),
        )?;
        ctx.register_table("t", Arc::new(table))?;

        let insert = ctx.sql("INSERT INTO t VALUES (4)").await?.collect().await;
        let objects: Vec<_> = store
            .list(None)
            .map_ok(|object| object.location.to_string())
            .try_collect()
            .await?;
        if inserts {
            insert?;
            assert_eq!(objects.len(), 2, "one written file: {objects:?}");
            assert_eq!(
                count_and_sum(&ctx).await?,
                [
                    "+---+----+",
                    "| n | s  |",
                    "+---+----+",
                    "| 4 | 10 |",
                    "+---+----+",
                ]
                .join("\n")
            );
        } else {
            assert_eq!(
                insert
                    .expect_err("the filter hides `.parquet` files")
                    .strip_backtrace(),
                "Error during planning: Inserting into a ListingTable whose file filter does not accept the `.parquet` files an insert writes is not supported, \
                because no later scan would read the inserted rows"
            );
            assert_eq!(objects, ["tablepath/000000_0"], "nothing is written");
            assert_eq!(
                count_and_sum(&ctx).await?,
                [
                    "+---+---+",
                    "| n | s |",
                    "+---+---+",
                    "| 3 | 6 |",
                    "+---+---+",
                ]
                .join("\n")
            );
        }
    }
    Ok(())
}
