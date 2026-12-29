// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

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
use datafusion::prelude::SessionConfig;
use datafusion_catalog_listing::helpers::{
    describe_partition, list_partitions, pruned_partition_list,
    pruned_partition_list_with_metadata,
};
use datafusion_common::{Result, ScalarValue, assert_contains};
use datafusion_datasource::ListingTableUrl;
use datafusion_datasource::metadata::MetadataColumn;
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
        ("plain-1_2.3", vec!["plain-1_2.3"]),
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
    let store = NoDirectoryListing(InMemory::new());
    put_files(&store.0, &paths).await;
    let filter = col("part").eq(lit("x=y"));
    let listed = list_by(&store, &[("part", DataType::Utf8)], filter)
        .await
        .unwrap();
    assert_eq!(listed, [paths[1].clone(), paths[0].clone()]);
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

#[derive(Debug)]
struct NoDirectoryListing(InMemory);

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
        _location: &Path,
        _options: GetOptions,
    ) -> object_store::Result<GetResult> {
        unimplemented!()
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
        self.0.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        _prefix: Option<&Path>,
    ) -> object_store::Result<ListResult> {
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
async fn test_pruned_partition_list_null_partition_name_is_configurable() {
    let files: &[(&str, u64)] = &[
        ("tablepath/mypartition=MY_NULL/file.parquet", 100),
        (
            "tablepath/mypartition=__HIVE_DEFAULT_PARTITION__/file.parquet",
            100,
        ),
    ];

    let pruned_with_name = |name: &str| {
        let config = SessionConfig::new().set_str(
            "datafusion.execution.listing_table_hive_default_partition_name",
            name,
        );
        let (store, state) = make_test_store_and_state_with_config(files, config);
        async move {
            pruned_partition_list(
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
            .unwrap()
        }
    };

    // A writer configured with a different placeholder, e.g. Hive's
    // `hive.exec.default.partition.name`: only that name is read as NULL.
    let pruned = pruned_with_name("MY_NULL").await;
    assert_eq!(
        &pruned[0].partition_values,
        &[ScalarValue::Utf8(None)],
        "MY_NULL should be read as NULL"
    );
    assert_eq!(
        &pruned[1].partition_values,
        &[ScalarValue::from("__HIVE_DEFAULT_PARTITION__")]
    );

    // The empty name turns the mapping off, leaving the directory name as the value.
    let pruned = pruned_with_name("").await;
    assert_eq!(&pruned[0].partition_values, &[ScalarValue::from("MY_NULL")]);
    assert_eq!(
        &pruned[1].partition_values,
        &[ScalarValue::from("__HIVE_DEFAULT_PARTITION__")]
    );
}

pub fn make_test_store_and_state(
    files: &[(&str, u64)],
) -> (Arc<InMemory>, Arc<dyn Session>) {
    make_test_store_and_state_with_config(files, SessionConfig::new())
}

pub fn make_test_store_and_state_with_config(
    files: &[(&str, u64)],
    config: SessionConfig,
) -> (Arc<InMemory>, Arc<dyn Session>) {
    let memory = InMemory::new();

    for (name, size) in files {
        memory
            .put(&Path::from(*name), vec![0; *size as usize].into())
            .now_or_never()
            .unwrap()
            .unwrap();
    }

    let state = SessionStateBuilder::new().with_config(config).build();
    (Arc::new(memory), Arc::new(state))
}
