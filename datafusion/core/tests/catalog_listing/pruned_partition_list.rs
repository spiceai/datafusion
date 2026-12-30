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

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_schema::{DataType, TimeUnit};
use async_trait::async_trait;
use futures::stream::BoxStream;
use futures::{FutureExt, StreamExt as _, TryStreamExt as _};
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    local::LocalFileSystem, memory::InMemory, path::Path,
};

use datafusion::execution::SessionStateBuilder;
use datafusion_catalog_listing::helpers::{
    describe_partition, list_partitions, pruned_partition_list,
    pruned_partition_list_with_metadata,
};
use datafusion_common::{Result, ScalarValue, assert_contains};
use datafusion_datasource::ListingTableUrl;
use datafusion_datasource::metadata::MetadataColumn;
use datafusion_execution::cache::cache_manager::{CachedFileList, TableScopedPath};
use datafusion_expr::{Expr, col, lit};
use datafusion_session::Session;

#[tokio::test]
async fn test_pruned_partition_list_empty() {
    let (store, state) = make_test_store_and_state(&[
        ("tablepath/mypartition=val1/notparquetfile", 100),
        ("tablepath/mypartition=val1/ignoresemptyfile.parquet", 0),
        ("tablepath/file.parquet", 100),
        ("tablepath/notapartition/file.parquet", 100),
        ("tablepath/notmypartition=val1/file.parquet", 100),
    ]);
    let filter = Expr::eq(col("mypartition"), lit("val1"));
    let pruned = pruned_partition_list(
        state.as_ref(),
        store.as_ref(),
        &ListingTableUrl::parse("file:///tablepath/").unwrap(),
        &[filter],
        ".parquet",
        &[(String::from("mypartition"), DataType::Utf8)],
    )
    .await
    .expect("partition pruning failed")
    .collect::<Vec<_>>()
    .await;

    assert_eq!(pruned.len(), 0);
}

#[tokio::test]
async fn direct_file_with_a_partition_name_is_preserved() {
    let path = "tablepath/part=foo.parquet".to_string();
    let ignored = "tablepath/part=foo.csv".to_string();
    let store = InMemory::new();
    put_files(&store, &[path.clone(), ignored]).await;
    let columns = [("part", DataType::Utf8)];
    let filter = col("part").eq(lit("foo.parquet"));
    let listed = list_by(&store, &columns, filter.clone()).await.unwrap();
    assert_eq!(listed.as_slice(), std::slice::from_ref(&path));
    assert_eq!(scan_by(&store, &columns, filter).await.unwrap(), [path]);
    assert!(
        list_by(&store, &columns, col("part").eq(lit("foo.csv")))
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn a_warm_cache_preserves_a_direct_partition_parse_error() -> Result<()> {
    let data = "tablepath/p=1/data.parquet";
    let malformed = "tablepath/p=bad.parquet";
    let store = InMemory::new();
    put_files(&store, &[data.to_string(), malformed.to_string()]).await;
    let state = SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath/")?;
    let columns = [("p".to_string(), DataType::Int32)];
    let filters = [col("p").eq(lit(1))];
    let cold =
        pruned_partition_list(&state, &store, &table, &filters, ".parquet", &columns)
            .await?
            .take(1)
            .try_collect::<Vec<_>>()
            .await
            .expect_err("the direct file has an invalid partition value");
    assert_contains!(cold.to_string(), "bad.parquet");

    let cached = table
        .list_all_files(&state, &store, ".parquet")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(cached.len(), 2);
    assert_eq!(cached[0].location.as_ref(), data);
    let warm =
        pruned_partition_list(&state, &store, &table, &filters, ".parquet", &columns)
            .await?
            .take(1)
            .try_collect::<Vec<_>>()
            .await
            .expect_err("a cached direct file must retain its parse error");
    assert_eq!(warm.strip_backtrace(), cold.strip_backtrace());
    Ok(())
}

#[tokio::test]
async fn incomplete_direct_partition_path_is_skipped() {
    let store = InMemory::new();
    put_files(&store, &["tablepath/a=good.parquet".to_string()]).await;
    let columns = [("a", DataType::Utf8), ("b", DataType::Int32)];
    let filter = col("a").eq(lit("good.parquet"));
    assert!(list_by(&store, &columns, filter).await.unwrap().is_empty());
}

#[tokio::test]
async fn test_pruned_partition_list() {
    let (store, state) = make_test_store_and_state(&[
        ("tablepath/mypartition=val1/file.parquet", 100),
        ("tablepath/mypartition=val2/file.parquet", 100),
        ("tablepath/mypartition=val1/ignoresemptyfile.parquet", 0),
        ("tablepath/mypartition=val1/other=val3/file.parquet", 100),
        ("tablepath/notapartition/file.parquet", 100),
        ("tablepath/notmypartition=val1/file.parquet", 100),
    ]);
    let filter = Expr::eq(col("mypartition"), lit("val1"));
    let pruned = pruned_partition_list(
        state.as_ref(),
        store.as_ref(),
        &ListingTableUrl::parse("file:///tablepath/").unwrap(),
        &[filter],
        ".parquet",
        &[(String::from("mypartition"), DataType::Utf8)],
    )
    .await
    .expect("partition pruning failed")
    .try_collect::<Vec<_>>()
    .await
    .unwrap();

    assert_eq!(pruned.len(), 2);
    let f1 = &pruned[0];
    assert_eq!(
        f1.object_meta.location.as_ref(),
        "tablepath/mypartition=val1/file.parquet"
    );
    assert_eq!(&f1.partition_values, &[ScalarValue::from("val1")]);
    let f2 = &pruned[1];
    assert_eq!(
        f2.object_meta.location.as_ref(),
        "tablepath/mypartition=val1/other=val3/file.parquet"
    );
    assert_eq!(f2.partition_values, &[ScalarValue::from("val1"),]);
}

/// The same partition value has another directory name under each writer: DuckDB
/// and PyArrow escape every character but letters, digits and `-_.~`, Hive and
/// Spark escape a short list, and `object_store` escapes a third set.
#[tokio::test]
async fn test_pruned_partition_list_finds_every_spelling_of_a_value() {
    let mut missed = vec![];
    for (value, directories) in [
        ("x=y", vec!["x%3Dy", "x=y"]),
        ("a+b", vec!["a%2Bb", "a+b"]),
        ("it's", vec!["it%27s", "it's"]),
        ("a~b", vec!["a~b", "a%7Eb"]),
        ("a:b", vec!["a%3Ab", "a:b"]),
        ("a&b", vec!["a%26b", "a&b"]),
        ("a,b", vec!["a%2Cb", "a,b"]),
        ("a;b", vec!["a%3Bb", "a;b"]),
        ("a@b", vec!["a%40b", "a@b"]),
        ("a$b", vec!["a%24b", "a$b"]),
        ("a(b)", vec!["a%28b%29", "a(b)"]),
        ("a!b", vec!["a%21b", "a!b"]),
        ("a b", vec!["a%20b", "a b"]),
        ("a/b", vec!["a%2Fb"]),
        ("100%", vec!["100%25", "100%"]),
        ("a%20b", vec!["a%2520b"]),
        ("é", vec!["%C3%A9", "é"]),
        ("", vec![""]),
        ("plain-1_2.3", vec!["plain-1_2.3", "%70lain-1_2.3"]),
        ("2024-01", vec!["2024-01", "2024%2D01"]),
    ] {
        let paths = directories
            .iter()
            .chain(&["other", "__HIVE_DEFAULT_PARTITION__"])
            .map(|directory| format!("tablepath/part={directory}/file.parquet"))
            .collect::<Vec<_>>();
        let mut expected = paths[..directories.len()].to_vec();
        expected.sort();

        let columns = [("part", DataType::Utf8)];
        let filter = col("part").eq(lit(value));
        let directory = tempfile::tempdir().unwrap();
        let local = LocalFileSystem::new_with_prefix(directory.path()).unwrap();
        let stores: [&dyn ObjectStore; 2] = [&InMemory::new(), &local];
        for store in stores {
            // Windows does not allow some of these names
            if cfg!(windows) && store.to_string().starts_with("LocalFileSystem") {
                continue;
            }
            put_files(store, &paths).await;
            let found = list_by(store, &columns, filter.clone()).await;
            if found.as_ref().ok() != Some(&expected) {
                missed.push(format!(
                    "{value:?} in {store}: found {found:?}, expected {expected:?}"
                ));
            }
        }
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

/// A backend without delimiter listing keeps its raw file order even when
/// several directory spellings parse to the same typed partition value.
#[tokio::test]
async fn cached_fallback_preserves_the_store_order_of_typed_equivalent_directories()
-> Result<()> {
    let store = NoDirectoryListing(
        InMemory::new(),
        AtomicUsize::new(0),
        None,
        None,
        AtomicUsize::new(0),
    );
    let first = Path::from("tablepath/p=1.0/data.parquet");
    let second = Path::from("tablepath/p=1/data.parquet");
    for path in [&first, &second] {
        store.0.put(path, vec![1; 100].into()).await?;
    }
    let state = SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath/")?;
    let columns = [("p".to_string(), DataType::Float64)];
    let filters = [col("p").eq(lit(1.0_f64))];
    let scan =
        || pruned_partition_list(&state, &store, &table, &filters, ".parquet", &columns);
    let cold = scan().await?.take(1).try_collect::<Vec<_>>().await?;
    assert_eq!(cold.len(), 1);
    assert_eq!(cold[0].object_meta.location, first);
    let cached = table
        .list_all_files(&state, &store, ".parquet")
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(
        cached.iter().map(|meta| &meta.location).collect::<Vec<_>>(),
        vec![&first, &second]
    );
    let warm = scan().await?.take(1).try_collect::<Vec<_>>().await?;
    assert_eq!(warm.len(), 1);
    assert_eq!(warm[0].object_meta.location, first);
    Ok(())
}

/// An equality on a typed partition column finds what a listing of the whole table
/// finds, and so every directory name of a time.
#[tokio::test]
async fn test_pruned_partition_list_compares_values_as_the_column_type() {
    let ts = DataType::Timestamp(TimeUnit::Microsecond, None);
    let at_ten = ScalarValue::try_from_string("2026-12-29 10:00:00".into(), &ts).unwrap();
    let dictionary =
        DataType::Dictionary(Box::new(DataType::UInt16), Box::new(DataType::Utf8));
    let decimal = |text: &str| {
        ScalarValue::try_from_string(text.into(), &DataType::Decimal128(10, 2)).unwrap()
    };
    for (data_type, value, directories, others) in [
        (
            ts,
            at_ten,
            vec![
                "2026-12-29 10:00:00",
                "2026-12-29T10:00:00",
                "2026-12-29T10%3A00%3A00",
                "2026-12-29%2010%3A00%3A00.000",
            ],
            vec!["2026-12-29 11:00:00", "__HIVE_DEFAULT_PARTITION__"],
        ),
        (
            DataType::Boolean,
            ScalarValue::from(true),
            vec!["true"],
            vec!["false", "__HIVE_DEFAULT_PARTITION__"],
        ),
        (
            DataType::Decimal128(10, 2),
            decimal("-1.50"),
            vec!["-1.50"],
            vec!["1.50", "__HIVE_DEFAULT_PARTITION__"],
        ),
        (
            DataType::Date32,
            ScalarValue::try_from_string("2026-12-29".into(), &DataType::Date32).unwrap(),
            vec!["2026-12-29"],
            vec!["2026-12-30", "__HIVE_DEFAULT_PARTITION__"],
        ),
        (
            DataType::Date64,
            ScalarValue::try_from_string("2026-12-29T10:00:00".into(), &DataType::Date64)
                .unwrap(),
            vec!["2026-12-29T10%3A00%3A00", "2026-12-29T10:00:00"],
            vec!["2026-12-29", "__HIVE_DEFAULT_PARTITION__"],
        ),
        (
            DataType::Utf8,
            ScalarValue::Utf8(None),
            vec![],
            vec!["NULL", "", "x=y", "__HIVE_DEFAULT_PARTITION__"],
        ),
        (
            DataType::Date64,
            ScalarValue::Date64(None),
            vec![],
            vec!["2026-12-29", "__HIVE_DEFAULT_PARTITION__"],
        ),
        (
            dictionary.clone(),
            ScalarValue::try_from_string("x=y".into(), &dictionary).unwrap(),
            vec!["x=y", "x%3Dy"],
            vec!["x", "__HIVE_DEFAULT_PARTITION__"],
        ),
    ] {
        let paths = directories
            .iter()
            .chain(&others)
            .map(|directory| format!("tablepath/part={directory}/file.parquet"))
            .collect::<Vec<_>>();
        let mut expected = paths[..directories.len()].to_vec();
        expected.sort();

        let columns = [("part", data_type)];
        let filter = col("part").eq(lit(value));
        let store = InMemory::new();
        put_files(&store, &paths).await;
        let listed = list_by(&store, &columns, filter.clone()).await.unwrap();
        assert_eq!(listed, expected, "{filter}");
        let scanned = scan_by(&store, &columns, filter.clone()).await.unwrap();
        assert_eq!(scanned, expected, "{filter}");
    }
}

/// A directory whose value the column's type cannot hold, or the filter cannot be
/// compared with, is an error with files in it and is skipped without, as in a listing
/// of the whole table.
#[tokio::test]
async fn test_pruned_partition_list_reports_an_unreadable_value() {
    let ts = DataType::Timestamp(TimeUnit::Microsecond, None);
    let at_ten = ScalarValue::try_from_string("2026-12-29 10:00:00".into(), &ts).unwrap();
    let columns = [("part", ts)];
    let filter = col("part").eq(lit(at_ten));
    let good = "tablepath/part=2026-12-29T10:00:00/file.parquet".to_string();
    let store = InMemory::new();
    let paths = [good.clone(), "tablepath/part=a:b/other.csv".to_string()];
    put_files(&store, &paths).await;
    let listed = list_by(&store, &columns, filter.clone()).await.unwrap();
    assert_eq!(listed, [good]);

    put_files(&store, &["tablepath/part=a:b/file.parquet".to_string()]).await;
    let listed = list_by(&store, &columns, filter.clone()).await;
    let scanned = scan_by(&store, &columns, filter).await;
    assert_contains!(listed.unwrap_err().to_string(), "'a:b'");
    assert_contains!(scanned.unwrap_err().to_string(), "'a:b'");

    let columns = [("part", DataType::Utf8)];
    let filter = col("part").eq(lit(ScalarValue::Utf8View(Some("a=b".into()))));
    let store = InMemory::new();
    put_files(&store, &["tablepath/part=x/other.csv".to_string()]).await;
    let listed = list_by(&store, &columns, filter.clone()).await.unwrap();
    assert!(listed.is_empty());

    put_files(&store, &["tablepath/part=x/file.parquet".to_string()]).await;
    let listed = list_by(&store, &columns, filter.clone()).await;
    let scanned = scan_by(&store, &columns, filter).await;
    assert_contains!(listed.unwrap_err().to_string(), "comparison");
    assert_contains!(scanned.unwrap_err().to_string(), "comparison");
}

/// A store that cannot list directories lists the files beside the partition.
#[tokio::test]
async fn test_pruned_partition_list_without_directory_listing() {
    let paths = ["x=y", "x%3Dy", "x"]
        .map(|directory| format!("tablepath/part={directory}/file.parquet"));
    let store = NoDirectoryListing(
        InMemory::new(),
        AtomicUsize::new(0),
        None,
        None,
        AtomicUsize::new(0),
    );
    put_files(&store.0, &paths).await;
    let filter = col("part").eq(lit("x=y"));
    let listed = list_by(&store, &[("part", DataType::Utf8)], filter)
        .await
        .unwrap();
    assert_eq!(listed, [paths[1].clone(), paths[0].clone()]);
}

#[tokio::test]
async fn full_table_fallback_reuses_the_file_list_cache() {
    let paths = [
        "tablepath/part=x%3Dy/file.parquet".to_string(),
        "tablepath/part=other/file.parquet".to_string(),
    ];
    let store = NoDirectoryListing(
        InMemory::new(),
        AtomicUsize::new(0),
        None,
        None,
        AtomicUsize::new(0),
    );
    put_files(&store.0, &paths).await;
    let state = SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath/").unwrap();
    let columns = [("part".to_string(), DataType::Utf8)];
    let filters = [col("part").eq(lit("x=y"))];
    for _ in 0..2 {
        let files =
            pruned_partition_list(&state, &store, &table, &filters, ".parquet", &columns)
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].object_meta.location.as_ref(), paths[0]);
    }
    assert_eq!(store.1.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn a_generic_cached_listing_preserves_the_stores_file_order() {
    let first = "tablepath/part=1/data.parquet";
    let second = "tablepath/schema.json";
    let store = NoDirectoryListing(
        InMemory::new(),
        AtomicUsize::new(0),
        None,
        Some(Path::from(first)),
        AtomicUsize::new(0),
    );
    put_files(&store.0, &[first.to_string(), second.to_string()]).await;
    let state = SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath/").unwrap();
    let listed = table
        .list_all_files(&state, &store, "")
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap()
        .into_iter()
        .map(|meta| meta.location.to_string())
        .collect::<Vec<_>>();
    assert_eq!(listed, [first, second]);
}

#[tokio::test]
async fn warm_cache_skips_an_invalid_value_under_an_unrelated_parent() {
    let (store, state) = make_test_store_and_state(&[
        ("tablepath/a=good/b=1/file.parquet", 100),
        ("tablepath/a=other/b=bad/file.parquet", 100),
    ]);
    let table = ListingTableUrl::parse("file:///tablepath/").unwrap();
    let columns = [
        ("a".to_string(), DataType::Utf8),
        ("b".to_string(), DataType::Int32),
    ];
    let filters = [col("a").eq(lit("good"))];
    let selected = || {
        pruned_partition_list(
            state.as_ref(),
            store.as_ref(),
            &table,
            &filters,
            ".parquet",
            &columns,
        )
    };
    let cold = selected()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(cold.len(), 1);
    assert_eq!(
        cold[0].object_meta.location.as_ref(),
        "tablepath/a=good/b=1/file.parquet"
    );
    let cached = table
        .list_prefixed_files(state.as_ref(), store.as_ref(), None, ".parquet")
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(cached.len(), 2);
    let warm = selected()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(warm.len(), 1);
    assert_eq!(
        warm[0].object_meta.location.as_ref(),
        "tablepath/a=good/b=1/file.parquet"
    );
}

#[tokio::test]
async fn a_path_without_a_trailing_slash_prunes_after_head_not_found() {
    let (store, state) = make_test_store_and_state(&[
        ("tablepath/a=good/b=1/file.parquet", 100),
        ("tablepath/a=other/b=bad/file.parquet", 100),
    ]);
    let table = ListingTableUrl::parse("file:///tablepath").unwrap();
    let columns = [
        ("a".to_string(), DataType::Utf8),
        ("b".to_string(), DataType::Int32),
    ];
    let files = pruned_partition_list(
        state.as_ref(),
        store.as_ref(),
        &table,
        &[col("a").eq(lit("good"))],
        ".parquet",
        &columns,
    )
    .await
    .unwrap()
    .try_collect::<Vec<_>>()
    .await
    .unwrap();
    assert_eq!(files.len(), 1);
    assert_eq!(
        files[0].object_meta.location.as_ref(),
        "tablepath/a=good/b=1/file.parquet"
    );
}

#[tokio::test]
async fn a_slashless_directory_fallback_checks_head_once() {
    let store = NoDirectoryListing(
        InMemory::new(),
        AtomicUsize::new(0),
        None,
        None,
        AtomicUsize::new(0),
    );
    let path = "tablepath/p=chosen/data.parquet".to_string();
    put_files(&store.0, std::slice::from_ref(&path)).await;
    let state = SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath").unwrap();
    let listed = pruned_partition_list(
        &state,
        &store,
        &table,
        &[col("p").eq(lit("chosen"))],
        ".parquet",
        &[("p".to_string(), DataType::Utf8)],
    )
    .await
    .unwrap()
    .try_collect::<Vec<_>>()
    .await
    .unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].object_meta.location.as_ref(), path);
    assert_eq!(store.4.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn a_path_without_a_trailing_slash_uses_one_cached_snapshot() {
    let (store, state) =
        make_test_store_and_state(&[("tablepath/p=chosen/old.parquet", 100)]);
    let table = ListingTableUrl::parse("file:///tablepath").unwrap();
    let warmed = table
        .list_all_files(state.as_ref(), store.as_ref(), ".parquet")
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(warmed.len(), 1);
    put_files(
        store.as_ref(),
        &["tablepath/p=chosen/new.parquet".to_string()],
    )
    .await;
    let cached = table
        .list_all_files(state.as_ref(), store.as_ref(), ".parquet")
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(cached.len(), 1);
    assert_eq!(
        cached[0].location.as_ref(),
        "tablepath/p=chosen/old.parquet"
    );

    let listed = pruned_partition_list(
        state.as_ref(),
        store.as_ref(),
        &table,
        &[col("p").eq(lit("chosen"))],
        ".parquet",
        &[("p".to_string(), DataType::Utf8)],
    )
    .await
    .unwrap()
    .try_collect::<Vec<_>>()
    .await
    .unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].object_meta.location, cached[0].location);
}

#[tokio::test]
async fn a_partition_directory_may_also_be_an_object_key() {
    let store = InMemory::new();
    let paths = [
        "tablepath/p=foo.parquet".to_string(),
        "tablepath/p=foo.parquet/data.parquet".to_string(),
    ];
    put_files(&store, &paths).await;
    let state = SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath").unwrap();
    let listed = pruned_partition_list(
        &state,
        &store,
        &table,
        &[col("p").eq(lit("foo.parquet"))],
        ".parquet",
        &[("p".to_string(), DataType::Utf8)],
    )
    .await
    .unwrap()
    .try_collect::<Vec<_>>()
    .await
    .unwrap();
    let locations = listed
        .into_iter()
        .map(|file| file.object_meta.location.to_string())
        .collect::<Vec<_>>();
    assert_eq!(locations, paths);
}

#[tokio::test]
async fn a_cached_collection_does_not_scan_its_namesake_object() -> Result<()> {
    let store = InMemory::new();
    let marker = Path::from("tablepath");
    let data = Path::from("tablepath/p=1/data.parquet");
    store.put(&marker, vec![1; 10].into()).await?;
    store.put(&data, vec![2; 10].into()).await?;
    let state = SessionStateBuilder::new().build();
    let table = ListingTableUrl::parse("file:///tablepath/")?;
    let cold = pruned_partition_list(&state, &store, &table, &[], "", &[])
        .await?
        .map_ok(|file| file.object_meta.location)
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(cold.as_slice(), std::slice::from_ref(&data));

    // Some stores list a directory-marker key with its descendants. Recreate
    // that cache snapshot using the exact metadata the store reports.
    let cache = state
        .runtime_env()
        .cache_manager
        .get_list_files_cache()
        .expect("list-files cache");
    let key = TableScopedPath {
        table: table.get_table_ref().clone(),
        path: table.prefix().clone(),
    };
    cache.put(
        &key,
        CachedFileList::new(vec![store.head(&marker).await?, store.head(&data).await?]),
    );
    assert_eq!(cache.get(&key).expect("stored snapshot").files.len(), 2);
    let warm = pruned_partition_list(&state, &store, &table, &[], "", &[])
        .await?
        .map_ok(|file| file.object_meta.location)
        .try_collect::<Vec<_>>()
        .await?;
    assert_eq!(warm, cold);
    Ok(())
}

#[tokio::test]
async fn partial_directory_fallback_keeps_the_remaining_equalities() {
    let paths = [
        "tablepath/a=1/b=2/c=5/file.parquet".to_string(),
        "tablepath/a=1/b=3/c=bad/file.parquet".to_string(),
        "tablepath/a=2/b=2/c=bad/file.parquet".to_string(),
    ];
    let store = NoDirectoryListing(
        InMemory::new(),
        AtomicUsize::new(0),
        Some(Path::from("tablepath/a=1")),
        None,
        AtomicUsize::new(0),
    );
    put_files(&store.0, &paths).await;
    let columns = [
        ("a", DataType::Utf8),
        ("b", DataType::Utf8),
        ("c", DataType::Int32),
    ];
    let filter = col("a").eq(lit("1")).and(col("b").eq(lit("2")));
    let found = list_by(&store, &columns, filter).await.unwrap();
    assert_eq!(found.as_slice(), std::slice::from_ref(&paths[0]));
}

/// Every combination of equalities on three partition columns finds the files that a
/// listing of the whole table finds with the same filter, each file once.
#[tokio::test]
async fn test_pruned_partition_list_with_special_values_at_several_levels() {
    let spellings = [
        "east", "x=y", "x%3Dy", "a+b", "a%2Bb", "100%", "100%25", "a%20b",
    ];
    let values = [
        "east", "x=y", "a+b", "100%", "a b", "a%20b", "absent", "ab=sent",
    ];
    let columns = [
        ("region", DataType::Utf8),
        ("yr", DataType::Utf8),
        ("city", DataType::Utf8),
    ];
    let mut paths = vec![];
    for region in spellings {
        for yr in ["2024", "20%3A24", "20:24"] {
            for city in spellings {
                paths.push(format!(
                    "tablepath/region={region}/yr={yr}/city={city}/file.parquet"
                ));
            }
        }
    }

    let store = InMemory::new();
    put_files(&store, &paths).await;

    let choices = |values: &[&str]| {
        let values = values.iter().map(|v| Some(v.to_string()));
        std::iter::once(None).chain(values).collect::<Vec<_>>()
    };
    let mut found_files = 0;
    for region in choices(&values) {
        for yr in choices(&["2024", "20:24"]) {
            for city in choices(&values) {
                let filter = [("region", &region), ("yr", &yr), ("city", &city)]
                    .into_iter()
                    .filter_map(|(name, value)| Some(col(name).eq(lit(value.clone()?))))
                    .reduce(Expr::and);
                let Some(filter) = filter else {
                    continue;
                };
                let found = list_by(&store, &columns, filter.clone()).await.unwrap();
                let expected = scan_by(&store, &columns, filter.clone()).await.unwrap();
                assert_eq!(found, expected, "{filter}");
                found_files += found.len();
            }
        }
    }
    // With a value or none, each level selects as many directories as it has, summed
    // over the choices. The combination without any filter is left out.
    assert_eq!(found_files, (8 + 8) * (3 + 3) * (8 + 8) - 8 * 3 * 8);
}

/// A raw parent directory cannot be used as the only prefix even when its
/// decoded value contains only letters. A nested date has the same ambiguity.
#[tokio::test]
async fn test_pruned_partition_list_finds_encoded_parent_and_child() {
    let paths = [
        "tablepath/region=plain/yr=2024-01/file.parquet".to_string(),
        "tablepath/region=%70lain/yr=2024%2D01/file.parquet".to_string(),
        "tablepath/region=other/yr=2024-01/file.parquet".to_string(),
    ];
    let store = InMemory::new();
    put_files(&store, &paths).await;
    let columns = [("region", DataType::Utf8), ("yr", DataType::Utf8)];
    let filter = col("region")
        .eq(lit("plain"))
        .and(col("yr").eq(lit("2024-01")));
    let listed = list_by(&store, &columns, filter).await.unwrap();
    assert_eq!(listed, [paths[1].clone(), paths[0].clone()]);
}

#[derive(Debug)]
pub(super) struct NoDirectoryListing(
    pub(super) InMemory,
    pub(super) AtomicUsize,
    pub(super) Option<Path>,
    pub(super) Option<Path>,
    pub(super) AtomicUsize,
);

impl std::fmt::Display for NoDirectoryListing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NoDirectoryListing")
    }
}

#[async_trait]
impl ObjectStore for NoDirectoryListing {
    async fn put_opts(
        &self,
        _location: &Path,
        _payload: PutPayload,
        _opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        unimplemented!()
    }

    async fn put_multipart_opts(
        &self,
        _location: &Path,
        _opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        unimplemented!()
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        if options.head {
            self.4.fetch_add(1, Ordering::Relaxed);
        }
        self.0.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        _locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        unimplemented!()
    }

    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.1.fetch_add(1, Ordering::Relaxed);
        let list = self.0.list(prefix);
        let Some(first) = self.3.clone() else {
            return list;
        };
        futures::stream::once(async move {
            let mut objects = list.collect::<Vec<_>>().await;
            objects.sort_by_key(|object| {
                object.as_ref().map_or(true, |meta| meta.location != first)
            });
            futures::stream::iter(objects)
        })
        .flatten()
        .boxed()
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&Path>,
    ) -> object_store::Result<ListResult> {
        if self.2.as_ref().is_some_and(|failed| Some(failed) != prefix) {
            return self.0.list_with_delimiter(prefix).await;
        }
        Err(object_store::Error::NotImplemented {
            operation: "list_with_delimiter".to_string(),
            implementer: self.to_string(),
        })
    }

    async fn copy_opts(
        &self,
        _from: &Path,
        _to: &Path,
        _options: CopyOptions,
    ) -> object_store::Result<()> {
        unimplemented!()
    }
}

async fn put_files(store: &dyn ObjectStore, paths: &[String]) {
    for path in paths {
        let path = Path::parse(path).unwrap();
        store.put(&path, vec![0; 100].into()).await.unwrap();
    }
}

/// The files that `filter` selects, sorted by path.
async fn list_by(
    store: &dyn ObjectStore,
    partition_cols: &[(&str, DataType)],
    filter: Expr,
) -> Result<Vec<String>> {
    let partition_cols = partition_cols
        .iter()
        .map(|(name, data_type)| (name.to_string(), data_type.clone()))
        .collect::<Vec<_>>();
    let state = SessionStateBuilder::new().build();
    let mut files = pruned_partition_list(
        &state,
        store,
        &ListingTableUrl::parse("file:///tablepath/").unwrap(),
        &[filter],
        ".parquet",
        &partition_cols,
    )
    .await?
    .map_ok(|file| file.object_meta.location.to_string())
    .try_collect::<Vec<_>>()
    .await?;
    files.sort();
    Ok(files)
}

/// [`list_by`] in a form of `filter` that does not choose directories: every file is
/// listed, then filtered.
async fn scan_by(
    store: &dyn ObjectStore,
    partition_cols: &[(&str, DataType)],
    filter: Expr,
) -> Result<Vec<String>> {
    list_by(store, partition_cols, filter.is_true()).await
}

#[tokio::test]
async fn test_pruned_partition_list_multi() {
    let (store, state) = make_test_store_and_state(&[
        ("tablepath/part1=p1v1/file.parquet", 100),
        ("tablepath/part1=p1v2/part2=p2v1/file1.parquet", 100),
        ("tablepath/part1=p1v2/part2=p2v1/file2.parquet", 100),
        ("tablepath/part1=p1v3/part2=p2v1/file2.parquet", 100),
        ("tablepath/part1=p1v2/part2=p2v2/file2.parquet", 100),
    ]);
    let filter1 = Expr::eq(col("part1"), lit("p1v2"));
    let filter2 = Expr::eq(col("part2"), lit("p2v1"));
    let pruned = pruned_partition_list(
        state.as_ref(),
        store.as_ref(),
        &ListingTableUrl::parse("file:///tablepath/").unwrap(),
        &[filter1, filter2],
        ".parquet",
        &[
            (String::from("part1"), DataType::Utf8),
            (String::from("part2"), DataType::Utf8),
        ],
    )
    .await
    .expect("partition pruning failed")
    .try_collect::<Vec<_>>()
    .await
    .unwrap();

    assert_eq!(pruned.len(), 2);
    let f1 = &pruned[0];
    assert_eq!(
        f1.object_meta.location.as_ref(),
        "tablepath/part1=p1v2/part2=p2v1/file1.parquet"
    );
    assert_eq!(
        &f1.partition_values,
        &[ScalarValue::from("p1v2"), ScalarValue::from("p2v1"),]
    );
    let f2 = &pruned[1];
    assert_eq!(
        f2.object_meta.location.as_ref(),
        "tablepath/part1=p1v2/part2=p2v1/file2.parquet"
    );
    assert_eq!(
        &f2.partition_values,
        &[ScalarValue::from("p1v2"), ScalarValue::from("p2v1")]
    );
}

#[tokio::test]
async fn test_list_partition() {
    let (store, _) = make_test_store_and_state(&[
        ("tablepath/part1=p1v1/file.parquet", 100),
        ("tablepath/part1=p1v2/part2=p2v1/file1.parquet", 100),
        ("tablepath/part1=p1v2/part2=p2v1/file2.parquet", 100),
        ("tablepath/part1=p1v3/part2=p2v1/file3.parquet", 100),
        ("tablepath/part1=p1v2/part2=p2v2/file4.parquet", 100),
        ("tablepath/part1=p1v2/part2=p2v2/empty.parquet", 0),
    ]);

    let partitions = list_partitions(
        store.as_ref(),
        &ListingTableUrl::parse("file:///tablepath/").unwrap(),
        0,
        None,
    )
    .await
    .expect("listing partitions failed");

    assert_eq!(
        &partitions
            .iter()
            .map(describe_partition)
            .collect::<Vec<_>>(),
        &vec![
            ("tablepath", 0, vec![]),
            ("tablepath/part1=p1v1", 1, vec![]),
            ("tablepath/part1=p1v2", 1, vec![]),
            ("tablepath/part1=p1v3", 1, vec![]),
        ]
    );

    let partitions = list_partitions(
        store.as_ref(),
        &ListingTableUrl::parse("file:///tablepath/").unwrap(),
        1,
        None,
    )
    .await
    .expect("listing partitions failed");

    assert_eq!(
        &partitions
            .iter()
            .map(describe_partition)
            .collect::<Vec<_>>(),
        &vec![
            ("tablepath", 0, vec![]),
            ("tablepath/part1=p1v1", 1, vec!["file.parquet"]),
            ("tablepath/part1=p1v2", 1, vec![]),
            ("tablepath/part1=p1v2/part2=p2v1", 2, vec![]),
            ("tablepath/part1=p1v2/part2=p2v2", 2, vec![]),
            ("tablepath/part1=p1v3", 1, vec![]),
            ("tablepath/part1=p1v3/part2=p2v1", 2, vec![]),
        ]
    );

    let partitions = list_partitions(
        store.as_ref(),
        &ListingTableUrl::parse("file:///tablepath/").unwrap(),
        2,
        None,
    )
    .await
    .expect("listing partitions failed");

    assert_eq!(
        &partitions
            .iter()
            .map(describe_partition)
            .collect::<Vec<_>>(),
        &vec![
            ("tablepath", 0, vec![]),
            ("tablepath/part1=p1v1", 1, vec!["file.parquet"]),
            ("tablepath/part1=p1v2", 1, vec![]),
            ("tablepath/part1=p1v3", 1, vec![]),
            (
                "tablepath/part1=p1v2/part2=p2v1",
                2,
                vec!["file1.parquet", "file2.parquet"]
            ),
            ("tablepath/part1=p1v2/part2=p2v2", 2, vec!["file4.parquet"]),
            ("tablepath/part1=p1v3/part2=p2v1", 2, vec!["file3.parquet"]),
        ]
    );
}

#[tokio::test]
async fn test_pruned_partition_list_metadata_size() {
    // Unpartitioned table pruned by a `_size` metadata predicate: only the large
    // object survives, and it is filtered from the listing without being opened.
    let pruned = list_with_metadata(
        &[("tablepath/small.jsonl", 10), ("tablepath/big.jsonl", 500)],
        col("_size").gt(lit(100u64)),
        MetadataColumn::Size,
    )
    .await;

    assert_eq!(pruned, ["tablepath/big.jsonl"]);
}

#[tokio::test]
async fn test_pruned_partition_list_metadata_location() {
    let pruned = list_with_metadata(
        &[
            ("tablepath/a.jsonl", 10),
            ("tablepath/b.jsonl", 10),
            ("tablepath/c.jsonl", 10),
        ],
        col("_location").eq(lit("tablepath/b.jsonl")),
        MetadataColumn::Location(None),
    )
    .await;

    assert_eq!(pruned, ["tablepath/b.jsonl"]);
}

/// Lists `files` from an in-memory store, pruning by a single metadata-column
/// predicate, and returns the surviving object locations.
async fn list_with_metadata(
    files: &[(&str, u64)],
    filter: Expr,
    metadata_col: MetadataColumn,
) -> Vec<String> {
    let (store, state) = make_test_store_and_state(files);
    pruned_partition_list_with_metadata(
        state.as_ref(),
        store.as_ref(),
        &ListingTableUrl::parse("file:///tablepath/").unwrap(),
        &[], // no partition filters
        ".jsonl",
        &[], // unpartitioned
        &[filter],
        &[metadata_col],
        None,
    )
    .await
    .expect("metadata pruning failed")
    .try_collect::<Vec<_>>()
    .await
    .unwrap()
    .into_iter()
    .map(|pf| pf.object_meta.location.to_string())
    .collect()
}

/// A partition directory named `__HIVE_DEFAULT_PARTITION__` holds the rows whose partition
/// value is null, so it is read as NULL rather than parsed as the column's type.
#[tokio::test]
async fn test_pruned_partition_list_null_partition() {
    let (store, state) = make_test_store_and_state(&[
        ("tablepath/mypartition=3/file.parquet", 100),
        (
            "tablepath/mypartition=__HIVE_DEFAULT_PARTITION__/file.parquet",
            100,
        ),
    ]);

    let pruned = pruned_partition_list(
        state.as_ref(),
        store.as_ref(),
        &ListingTableUrl::parse("file:///tablepath/").unwrap(),
        &[],
        ".parquet",
        &[(String::from("mypartition"), DataType::Int32)],
    )
    .await
    .expect("partition pruning failed")
    .try_collect::<Vec<_>>()
    .await
    .unwrap();

    assert_eq!(pruned.len(), 2);
    assert_eq!(&pruned[0].partition_values, &[ScalarValue::Int32(Some(3))]);
    assert_eq!(&pruned[1].partition_values, &[ScalarValue::Int32(None)]);
}

#[tokio::test]
async fn test_pruned_partition_list_prunes_null_partition() {
    let files: &[(&str, u64)] = &[
        ("tablepath/mypartition=3/file.parquet", 100),
        (
            "tablepath/mypartition=__HIVE_DEFAULT_PARTITION__/file.parquet",
            100,
        ),
    ];
    let partition_cols = &[(String::from("mypartition"), DataType::Int32)];

    let pruned_with = |filter: Expr| async move {
        let (store, state) = make_test_store_and_state(files);
        pruned_partition_list(
            state.as_ref(),
            store.as_ref(),
            &ListingTableUrl::parse("file:///tablepath/").unwrap(),
            &[filter],
            ".parquet",
            partition_cols,
        )
        .await
        .expect("partition pruning failed")
        .try_collect::<Vec<_>>()
        .await
        .unwrap()
    };

    // The null partition does not match an equality filter: `mypartition = 3` is NULL there.
    let pruned = pruned_with(Expr::eq(col("mypartition"), lit(3i32))).await;
    assert_eq!(pruned.len(), 1);
    assert_eq!(
        pruned[0].object_meta.location.as_ref(),
        "tablepath/mypartition=3/file.parquet"
    );

    // ... and only the null partition matches `IS NULL`.
    let pruned = pruned_with(col("mypartition").is_null()).await;
    assert_eq!(pruned.len(), 1);
    assert_eq!(
        pruned[0].object_meta.location.as_ref(),
        "tablepath/mypartition=__HIVE_DEFAULT_PARTITION__/file.parquet"
    );
}

#[tokio::test]
async fn test_pruned_partition_list_hive_null_partition_name() {
    let (store, state) = make_test_store_and_state(&[
        ("tablepath/mypartition=MY_NULL/file.parquet", 100),
        (
            "tablepath/mypartition=__HIVE_DEFAULT_PARTITION__/file.parquet",
            100,
        ),
    ]);
    let pruned = pruned_partition_list(
        state.as_ref(),
        store.as_ref(),
        &ListingTableUrl::parse("file:///tablepath/").unwrap(),
        &[],
        ".parquet",
        &[(String::from("mypartition"), DataType::Utf8)],
    )
    .await
    .expect("partition pruning failed")
    .try_collect::<Vec<_>>()
    .await
    .unwrap();

    // Only the fixed Hive marker is read as NULL; other names remain literal values.
    assert_eq!(pruned.len(), 2);
    assert_eq!(&pruned[0].partition_values, &[ScalarValue::from("MY_NULL")]);
    assert_eq!(&pruned[1].partition_values, &[ScalarValue::Utf8(None)]);
}

pub fn make_test_store_and_state(
    files: &[(&str, u64)],
) -> (Arc<InMemory>, Arc<dyn Session>) {
    let memory = InMemory::new();

    for (name, size) in files {
        memory
            .put(&Path::from(*name), vec![0; *size as usize].into())
            .now_or_never()
            .unwrap()
            .unwrap();
    }

    let state = SessionStateBuilder::new().build();
    (Arc::new(memory), Arc::new(state))
}
