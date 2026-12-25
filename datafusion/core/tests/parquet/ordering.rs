// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Tests for ordering in Parquet sorting_columns metadata

use std::fs::File;
use std::sync::Arc;

use arrow::array::{
    ArrayRef, AsArray, DictionaryArray, Float64Array, Int32Array, Int64Array,
    RecordBatch, StructArray, record_batch,
};
use arrow::compute::SortOptions;
use arrow::datatypes::{DataType, Field, Float64Type, Int32Type, Schema};
use arrow::util::display::array_value_to_string;
use bytes::Bytes;
use datafusion::physical_plan::displayable;
use datafusion::prelude::{ParquetReadOptions, SessionConfig, SessionContext};
use datafusion_common::Result;
use datafusion_common::test_util::batches_to_string;
use insta::assert_snapshot;
use parquet::arrow::ArrowWriter;
use parquet::file::metadata::{
    ParquetMetaDataReader, ParquetMetaDataWriter, SortingColumn,
};
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use parquet::file::statistics::Statistics;
use tempfile::tempdir;

/// Test that CREATE TABLE ... WITH ORDER writes sorting_columns to Parquet metadata
#[tokio::test]
async fn test_create_table_with_order_writes_sorting_columns() -> Result<()> {
    use parquet::file::reader::FileReader;
    use parquet::file::serialized_reader::SerializedFileReader;
    use std::fs::File;

    let ctx = SessionContext::new();
    let tmp_dir = tempdir()?;
    let table_path = tmp_dir.path().join("sorted_table");
    std::fs::create_dir_all(&table_path)?;

    // Create external table with ordering
    let create_table_sql = format!(
        "CREATE EXTERNAL TABLE sorted_data (a INT, b VARCHAR) \
         STORED AS PARQUET \
         LOCATION '{}' \
         WITH ORDER (a ASC NULLS FIRST, b DESC NULLS LAST)",
        table_path.display()
    );
    ctx.sql(&create_table_sql).await?;

    // Insert sorted data
    ctx.sql("INSERT INTO sorted_data VALUES (1, 'x'), (2, 'y'), (3, 'z')")
        .await?
        .collect()
        .await?;

    // Find the parquet file that was written
    let parquet_files: Vec<_> = std::fs::read_dir(&table_path)?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|ext| ext == "parquet"))
        .collect();

    assert!(
        !parquet_files.is_empty(),
        "Expected at least one parquet file in {}",
        table_path.display()
    );

    // Read the parquet file and verify sorting_columns metadata
    let file = File::open(parquet_files[0].path())?;
    let reader = SerializedFileReader::new(file)?;
    let metadata = reader.metadata();

    // Check that row group has sorting_columns
    let row_group = metadata.row_group(0);
    let sorting_columns = row_group.sorting_columns();

    assert!(
        sorting_columns.is_some(),
        "Expected sorting_columns in row group metadata"
    );
    let sorting = sorting_columns.unwrap();
    assert_eq!(sorting.len(), 2, "Expected 2 sorting columns");

    // First column: a ASC NULLS FIRST (column_idx = 0)
    assert_eq!(sorting[0].column_idx, 0, "First sort column should be 'a'");
    assert!(
        !sorting[0].descending,
        "First column should be ASC (descending=false)"
    );
    assert!(
        sorting[0].nulls_first,
        "First column should have NULLS FIRST"
    );

    // Second column: b DESC NULLS LAST (column_idx = 1)
    assert_eq!(sorting[1].column_idx, 1, "Second sort column should be 'b'");
    assert!(
        sorting[1].descending,
        "Second column should be DESC (descending=true)"
    );
    assert!(
        !sorting[1].nulls_first,
        "Second column should have NULLS LAST"
    );

    Ok(())
}

/// Test that partition columns are removed and remaining column indices are
/// remapped when writing sorting_columns to Parquet metadata.
#[tokio::test]
async fn test_partitioned_table_remaps_sorting_columns() -> Result<()> {
    use parquet::file::reader::FileReader;
    use parquet::file::serialized_reader::SerializedFileReader;
    use std::fs::File;

    let ctx = SessionContext::new();
    let tmp_dir = tempdir()?;
    let table_path = tmp_dir.path().join("sorted_partitioned_table");
    std::fs::create_dir_all(&table_path)?;

    let create_table_sql = format!(
        "CREATE EXTERNAL TABLE sorted_partitioned_data (a INT, b VARCHAR, part VARCHAR) \
         STORED AS PARQUET \
         LOCATION '{}' \
         PARTITIONED BY (part) \
         WITH ORDER (part ASC NULLS FIRST, a ASC NULLS FIRST, b DESC NULLS LAST)",
        table_path.display()
    );
    ctx.sql(&create_table_sql).await?;

    ctx.sql(
        "INSERT INTO sorted_partitioned_data VALUES \
         (2, 'c', 'x'), (1, 'a', 'x'), (1, 'b', 'x')",
    )
    .await?
    .collect()
    .await?;

    let parquet_file = find_parquet_file(&table_path)?
        .expect("expected a Parquet file in the partition directory");

    let file = File::open(parquet_file)?;
    let reader = SerializedFileReader::new(file)?;
    let metadata = reader.metadata();
    let parquet_schema = metadata.file_metadata().schema_descr();
    assert_eq!(parquet_schema.num_columns(), 2);
    assert_eq!(parquet_schema.column(0).name(), "a");
    assert_eq!(parquet_schema.column(1).name(), "b");

    let sorting = metadata
        .row_group(0)
        .sorting_columns()
        .expect("expected sorting_columns in row group metadata");
    assert_eq!(sorting.len(), 2);

    assert_eq!(sorting[0].column_idx, 0);
    assert!(!sorting[0].descending);
    assert!(sorting[0].nulls_first);

    assert_eq!(sorting[1].column_idx, 1);
    assert!(sorting[1].descending);
    assert!(!sorting[1].nulls_first);

    Ok(())
}

fn find_parquet_file(
    path: &std::path::Path,
) -> std::io::Result<Option<std::path::PathBuf>> {
    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            if let Some(path) = find_parquet_file(&path)? {
                return Ok(Some(path));
            }
        } else if path
            .extension()
            .is_some_and(|extension| extension == "parquet")
        {
            return Ok(Some(path));
        }
    }

    Ok(None)
}

const ASC_NULLS_LAST: SortOptions = SortOptions {
    descending: false,
    nulls_first: false,
};

/// Each row group is sorted by `a`, but the file is not.
#[tokio::test]
async fn test_unordered_row_groups_are_sorted() -> Result<()> {
    let row_groups = [
        record_batch!(("a", Int64, [1, 4]))?,
        record_batch!(("a", Int64, [2, 3]))?,
    ];

    let output = query_row_groups(
        &row_groups,
        ASC_NULLS_LAST,
        "SELECT a FROM t ORDER BY a LIMIT 2",
    )
    .await?;

    assert_snapshot!(output, @r"
    SortExec: TopK(fetch=2), expr=[a@0 ASC NULLS LAST], preserve_partitioning=[false]
      DataSourceExec: file_groups={1 group: [[data.parquet]]}, projection=[a], file_type=parquet, predicate=DynamicFilter [ empty ], sort_order_for_reorder=[a@0 ASC NULLS LAST], dynamic_rg_pruning=eligible
    +---+
    | a |
    +---+
    | 1 |
    | 2 |
    +---+
    ");
    Ok(())
}

/// The statistics converter returns null counts but no min or max for Duration.
#[tokio::test]
async fn test_duration_row_groups_without_bounds_are_sorted() -> Result<()> {
    let row_groups = [
        record_batch!(("a", DurationSecond, [3, 4]))?,
        record_batch!(("a", DurationSecond, [1, 2]))?,
    ];

    let output =
        query_row_groups(&row_groups, ASC_NULLS_LAST, "SELECT a FROM t ORDER BY a")
            .await?;

    assert_snapshot!(output, @r"
    SortExec: expr=[a@0 ASC NULLS LAST], preserve_partitioning=[false]
      DataSourceExec: file_groups={1 group: [[data.parquet]]}, projection=[a], file_type=parquet, sort_order_for_reorder=[a@0 ASC NULLS LAST]
    +------------------------------+
    | a                            |
    +------------------------------+
    | 0 days 0 hours 0 mins 1 secs |
    | 0 days 0 hours 0 mins 2 secs |
    | 0 days 0 hours 0 mins 3 secs |
    | 0 days 0 hours 0 mins 4 secs |
    +------------------------------+
    ");
    Ok(())
}

#[tokio::test]
async fn test_ordered_row_groups_are_not_sorted() -> Result<()> {
    let row_groups = [
        record_batch!(("a", Int64, [1, 2]))?,
        record_batch!(("a", Int64, [2, 3]))?,
    ];

    let output =
        query_row_groups(&row_groups, ASC_NULLS_LAST, "SELECT a FROM t ORDER BY a")
            .await?;

    assert_snapshot!(output, @r"
    DataSourceExec: file_groups={1 group: [[data.parquet]]}, projection=[a], output_ordering=[a@0 ASC NULLS LAST], file_type=parquet
    +---+
    | a |
    +---+
    | 1 |
    | 2 |
    | 2 |
    | 3 |
    +---+
    ");
    Ok(())
}

#[tokio::test]
async fn test_unordered_descending_row_groups_are_sorted() -> Result<()> {
    let row_groups = [
        record_batch!(("a", Int64, [4, 1]))?,
        record_batch!(("a", Int64, [3, 2]))?,
    ];
    let sort_options = SortOptions {
        descending: true,
        nulls_first: true,
    };

    let output =
        query_row_groups(&row_groups, sort_options, "SELECT a FROM t ORDER BY a DESC")
            .await?;

    assert_snapshot!(output, @r"
    SortExec: expr=[a@0 DESC], preserve_partitioning=[false]
      DataSourceExec: file_groups={1 group: [[data.parquet]]}, projection=[a], file_type=parquet, sort_order_for_reorder=[a@0 DESC], reverse_row_groups=true
    +---+
    | a |
    +---+
    | 4 |
    | 3 |
    | 2 |
    | 1 |
    +---+
    ");
    Ok(())
}

/// The NULL at the end of the first row group comes before the values of the
/// second row group.
#[tokio::test]
async fn test_row_groups_with_unordered_nulls_are_sorted() -> Result<()> {
    let row_groups = [
        record_batch!(("a", Int64, [Some(1), None]))?,
        record_batch!(("a", Int64, [Some(2), Some(3)]))?,
    ];

    let output =
        query_row_groups(&row_groups, ASC_NULLS_LAST, "SELECT a FROM t ORDER BY a")
            .await?;

    assert_snapshot!(output, @r"
    SortExec: expr=[a@0 ASC NULLS LAST], preserve_partitioning=[false]
      DataSourceExec: file_groups={1 group: [[data.parquet]]}, projection=[a], file_type=parquet, sort_order_for_reorder=[a@0 ASC NULLS LAST]
    +---+
    | a |
    +---+
    | 1 |
    | 2 |
    | 3 |
    |   |
    +---+
    ");
    Ok(())
}

#[tokio::test]
async fn test_row_groups_with_ordered_nulls_are_not_sorted() -> Result<()> {
    let row_groups = [
        record_batch!(("a", Int64, [None, None]))?,
        record_batch!(("a", Int64, [None, Some(1)]))?,
        record_batch!(("a", Int64, [Some(2), Some(3)]))?,
    ];
    let sort_options = SortOptions {
        descending: false,
        nulls_first: true,
    };

    let output = query_row_groups(
        &row_groups,
        sort_options,
        "SELECT a FROM t ORDER BY a NULLS FIRST",
    )
    .await?;

    assert_snapshot!(output, @r"
    DataSourceExec: file_groups={1 group: [[data.parquet]]}, projection=[a], output_ordering=[a@0 ASC], file_type=parquet
    +---+
    | a |
    +---+
    |   |
    |   |
    |   |
    | 1 |
    | 2 |
    | 3 |
    +---+
    ");
    Ok(())
}

/// `b` starts again in the second row group. This is ordered because `a`
/// increases between the row groups.
#[tokio::test]
async fn test_row_groups_ordered_by_two_columns_are_not_sorted() -> Result<()> {
    let row_groups = [
        record_batch!(("a", Int64, [1, 1]), ("b", Int64, [8, 9]))?,
        record_batch!(("a", Int64, [2, 2]), ("b", Int64, [0, 1]))?,
    ];

    let output = query_row_groups(
        &row_groups,
        ASC_NULLS_LAST,
        "SELECT a, b FROM t ORDER BY a, b",
    )
    .await?;

    assert_snapshot!(output, @r"
    DataSourceExec: file_groups={1 group: [[data.parquet]]}, projection=[a, b], output_ordering=[a@0 ASC NULLS LAST, b@1 ASC NULLS LAST], file_type=parquet
    +---+---+
    | a | b |
    +---+---+
    | 1 | 8 |
    | 1 | 9 |
    | 2 | 0 |
    | 2 | 1 |
    +---+---+
    ");
    Ok(())
}

/// `b` starts again in the second row group, but `a` does not increase. The
/// file is ordered by `a` only.
#[tokio::test]
async fn test_row_groups_ordered_by_first_column_only_are_sorted() -> Result<()> {
    let row_groups = [
        record_batch!(("a", Int64, [1, 1]), ("b", Int64, [8, 9]))?,
        record_batch!(("a", Int64, [1, 1]), ("b", Int64, [0, 1]))?,
    ];

    let output = query_row_groups(
        &row_groups,
        ASC_NULLS_LAST,
        "SELECT a, b FROM t ORDER BY a, b",
    )
    .await?;

    assert_snapshot!(output, @r"
    SortExec: expr=[a@0 ASC NULLS LAST, b@1 ASC NULLS LAST], preserve_partitioning=[false]
      DataSourceExec: file_groups={1 group: [[data.parquet]]}, projection=[a, b], output_ordering=[a@0 ASC NULLS LAST], file_type=parquet
    +---+---+
    | a | b |
    +---+---+
    | 1 | 0 |
    | 1 | 1 |
    | 1 | 8 |
    | 1 | 9 |
    +---+---+
    ");
    Ok(())
}

/// The file declares that it is sorted by `s.x`, whose leaf name is also the
/// name of the top-level column `x`. The statistics of `x` must not be used to
/// decide the order of `s.x`.
#[tokio::test]
async fn test_nested_sorting_column_does_not_use_top_level_statistics() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("x", DataType::Int64, true),
        Field::new_struct("s", vec![Field::new("x", DataType::Int64, true)], true),
    ]));
    let row_group = |x: [i64; 2], s_x: [i64; 2]| {
        let s = StructArray::from(vec![(
            Arc::new(Field::new("x", DataType::Int64, true)),
            Arc::new(Int64Array::from(s_x.to_vec())) as ArrayRef,
        )]);
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(x.to_vec())), Arc::new(s)],
        )
    };
    let tmp_dir = tempdir()?;
    let path = tmp_dir.path().join("data.parquet");
    let properties = WriterProperties::builder()
        .set_sorting_columns(Some(vec![SortingColumn {
            column_idx: 1,
            descending: false,
            nulls_first: false,
        }]))
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(&path)?,
        Arc::clone(&schema),
        Some(properties),
    )?;
    // `x` is not sorted within a row group, but its row-group bounds are ordered
    for batch in [row_group([3, 1], [1, 2])?, row_group([5, 4], [3, 4])?] {
        writer.write(&batch)?;
        writer.flush()?;
    }
    writer.close()?;

    let ctx = SessionContext::new();
    ctx.register_parquet("t", path.to_str().unwrap(), ParquetReadOptions::default())
        .await?;
    let results = ctx
        .sql("SELECT x FROM t ORDER BY x")
        .await?
        .collect()
        .await?;

    assert_snapshot!(batches_to_string(&results), @r"
    +---+
    | x |
    +---+
    | 1 |
    | 3 |
    | 4 |
    | 5 |
    +---+
    ");
    Ok(())
}

/// Writes one Parquet file with one row group per batch. Every row group
/// declares that it is sorted by all columns with `sort_options`. Returns the
/// plan and the results of `sql`, which reads the file as table `t`.
async fn query_row_groups(
    row_groups: &[RecordBatch],
    sort_options: SortOptions,
    sql: &str,
) -> Result<String> {
    let tmp_dir = tempdir()?;
    let path = tmp_dir.path().join("data.parquet");
    let schema = row_groups[0].schema();
    let sorting_columns = (0..schema.fields().len() as i32)
        .map(|column_idx| SortingColumn {
            column_idx,
            descending: sort_options.descending,
            nulls_first: sort_options.nulls_first,
        })
        .collect();
    let properties = WriterProperties::builder()
        .set_sorting_columns(Some(sorting_columns))
        .build();
    let mut writer =
        ArrowWriter::try_new(File::create(&path)?, schema, Some(properties))?;
    for row_group in row_groups {
        writer.write(row_group)?;
        writer.flush()?;
    }
    writer.close()?;

    let config = SessionConfig::new().with_target_partitions(1);
    let ctx = SessionContext::new_with_config(config);
    ctx.register_parquet("t", path.to_str().unwrap(), ParquetReadOptions::default())
        .await?;
    let df = ctx.sql(sql).await?;
    let plan = df.clone().create_physical_plan().await?;
    let plan = displayable(plan.as_ref()).indent(true).to_string();
    let directory = format!("{}/", tmp_dir.path().display());
    let plan = plan.replace(directory.trim_start_matches('/'), "");
    let results = df.collect().await?;
    Ok(format!("{plan}{}", batches_to_string(&results)))
}

/// The bounds of the first row group are 1 and 1, because they leave out the NaN.
#[tokio::test]
async fn test_float_row_groups_are_sorted() -> Result<()> {
    let row_groups = [
        record_batch!(("a", Float64, [1.0, f64::NAN]))?,
        record_batch!(("a", Float64, [2.0, 3.0]))?,
    ];

    let output =
        query_row_groups(&row_groups, ASC_NULLS_LAST, "SELECT a FROM t ORDER BY a")
            .await?;

    assert_snapshot!(output, @r"
    SortExec: expr=[a@0 ASC NULLS LAST], preserve_partitioning=[false]
      DataSourceExec: file_groups={1 group: [[data.parquet]]}, projection=[a], file_type=parquet, sort_order_for_reorder=[a@0 ASC NULLS LAST]
    +-----+
    | a   |
    +-----+
    | 1.0 |
    | 2.0 |
    | 3.0 |
    | NaN |
    +-----+
    ");
    Ok(())
}

/// A NaN comes first in `DESC NULLS LAST`, and the bounds of its row group are 3
/// and 3. The limit must not skip that row group once it has seen a 3, also when
/// the writer did not count the NaN values, and also when another file has the 3.
#[tokio::test]
async fn test_limit_keeps_nan_that_the_bounds_leave_out() -> Result<()> {
    let batches = |row_groups: &[&[f64]]| -> Vec<RecordBatch> {
        let batch = |values: &&[f64]| {
            let values = Arc::new(Float64Array::from(values.to_vec())) as ArrayRef;
            RecordBatch::try_from_iter([("a", values)]).unwrap()
        };
        row_groups.iter().map(batch).collect()
    };
    let one_file = [batches(&[&[f64::NAN, 3.0], &[3.0, 3.0], &[2.0, 1.0]])];
    let two_files = [
        batches(&[&[3.0, 3.0], &[2.0, 1.0]]),
        batches(&[&[f64::NAN, 3.0], &[2.0, 1.0]]),
    ];
    let sorting_columns = vec![SortingColumn {
        column_idx: 0,
        descending: true,
        nulls_first: false,
    }];

    for files in [&one_file[..], &two_files[..]] {
        for declares_order in [true, false] {
            for counts_nan in [true, false] {
                let tmp_dir = tempdir()?;
                for (i, row_groups) in files.iter().enumerate() {
                    let properties = WriterProperties::builder()
                        .set_sorting_columns(
                            declares_order.then(|| sorting_columns.clone()),
                        )
                        .set_offset_index_disabled(!counts_nan)
                        .set_statistics_enabled(if counts_nan {
                            EnabledStatistics::Page
                        } else {
                            EnabledStatistics::Chunk
                        })
                        .build();
                    let mut file = vec![];
                    let mut writer = ArrowWriter::try_new(
                        &mut file,
                        row_groups[0].schema(),
                        Some(properties),
                    )?;
                    for row_group in row_groups {
                        writer.write(row_group)?;
                        writer.flush()?;
                    }
                    writer.close()?;
                    if !counts_nan {
                        let bounds = row_groups.iter().map(|row_group| {
                            let values = row_group
                                .column(0)
                                .as_primitive::<Float64Type>()
                                .values();
                            let numbers = values.iter().copied().filter(|v| !v.is_nan());
                            let min = numbers.clone().reduce(f64::min);
                            let max = numbers.reduce(f64::max);
                            Statistics::double(min, max, None, Some(0), false)
                        });
                        file = with_statistics(file, bounds)?;
                    }
                    std::fs::write(tmp_dir.path().join(format!("{i}.parquet")), &file)?;
                }

                let config = SessionConfig::new()
                    .with_target_partitions(1)
                    .with_batch_size(1);
                let ctx = SessionContext::new_with_config(config);
                let path = tmp_dir.path().to_str().unwrap();
                ctx.register_parquet("t", path, ParquetReadOptions::default())
                    .await?;
                let sql = "SELECT a FROM t ORDER BY a DESC NULLS LAST LIMIT 2";
                let results = ctx.sql(sql).await?.collect().await?;
                let values = results
                    .iter()
                    .flat_map(|batch| {
                        batch.column(0).as_primitive::<Float64Type>().iter()
                    })
                    .map(|value| value.unwrap().to_string())
                    .collect::<Vec<_>>();
                assert_eq!(
                    values,
                    ["NaN", "3"],
                    "files={} declares_order={declares_order} counts_nan={counts_nan}",
                    files.len()
                );
            }
        }
    }
    Ok(())
}

/// The bounds of a dictionary are those of its values, and leave out the NaN.
#[tokio::test]
async fn test_float_dictionary_row_groups_are_sorted() -> Result<()> {
    let row_group = |values: Vec<f64>| -> Result<RecordBatch> {
        let keys = Int32Array::from_iter_values(0..values.len() as i32);
        let values = Arc::new(Float64Array::from(values));
        let dictionary = DictionaryArray::<Int32Type>::try_new(keys, values)?;
        Ok(RecordBatch::try_from_iter([(
            "a",
            Arc::new(dictionary) as ArrayRef,
        )])?)
    };
    let row_groups = [row_group(vec![1.0, f64::NAN])?, row_group(vec![2.0, 3.0])?];

    let output =
        query_row_groups(&row_groups, ASC_NULLS_LAST, "SELECT a FROM t ORDER BY a")
            .await?;

    assert!(output.starts_with("SortExec"), "{output}");
    Ok(())
}

/// The deprecated bounds compare the bytes of a string as signed, so "\u{e9}" is
/// the min of the first row group. They neither show the order of the row groups
/// nor allow to skip the first one.
#[tokio::test]
async fn test_deprecated_string_bounds_are_not_used() -> Result<()> {
    let row_groups = [
        record_batch!(("a", Utf8, ["a", "\u{e9}"]))?,
        record_batch!(("a", Utf8, ["b", "c"]))?,
    ];
    let bounds = |min: &str, max: &str| {
        Statistics::byte_array(Some(min.into()), Some(max.into()), None, Some(0), true)
    };

    let values =
        query_deprecated_bounds(&row_groups, [bounds("\u{e9}", "a"), bounds("b", "c")])
            .await?;

    assert_eq!(values, ["a", "a b c \u{e9}", "a"]);
    Ok(())
}

/// The deprecated bounds compare 4294967295 as -1.
#[tokio::test]
async fn test_deprecated_unsigned_integer_bounds_are_not_used() -> Result<()> {
    let row_groups = [
        record_batch!(("a", UInt32, [1, u32::MAX]))?,
        record_batch!(("a", UInt32, [2, 3]))?,
    ];
    let bounds = |min, max| Statistics::int32(Some(min), Some(max), None, Some(0), true);

    let values =
        query_deprecated_bounds(&row_groups, [bounds(-1, 1), bounds(2, 3)]).await?;

    assert_eq!(values, ["1", "1 2 3 4294967295", "1"]);
    Ok(())
}

/// Writes the footer of `file` again, with `statistics` for column 0 of each row
/// group.
fn with_statistics(
    mut file: Vec<u8>,
    statistics: impl IntoIterator<Item = Statistics>,
) -> Result<Vec<u8>> {
    let metadata =
        ParquetMetaDataReader::new().parse_and_finish(&Bytes::from(file.clone()))?;
    let new_row_groups = metadata
        .row_groups()
        .iter()
        .zip(statistics)
        .map(|(row_group, statistics)| {
            let column = row_group.column(0).clone().into_builder();
            let column = column.set_statistics(statistics).build()?;
            let row_group = row_group.clone().into_builder();
            row_group.set_column_metadata(vec![column]).build()
        })
        .collect::<parquet::errors::Result<Vec<_>>>()?;
    let metadata = metadata
        .into_builder()
        .set_row_groups(new_row_groups)
        .build();
    let footer = u32::from_le_bytes(file[file.len() - 8..][..4].try_into().unwrap());
    file.truncate(file.len() - 8 - footer as usize);
    ParquetMetaDataWriter::new(&mut file, &metadata).finish()?;
    Ok(file)
}

/// Writes one Parquet file whose row groups have `statistics` in the deprecated
/// fields. Returns the values of `ORDER BY a LIMIT 1`, of `ORDER BY a` and of a
/// filter on the first value.
async fn query_deprecated_bounds(
    row_groups: &[RecordBatch; 2],
    statistics: [Statistics; 2],
) -> Result<Vec<String>> {
    let schema = row_groups[0].schema();
    let properties = WriterProperties::builder()
        .set_sorting_columns(Some(vec![SortingColumn {
            column_idx: 0,
            descending: false,
            nulls_first: false,
        }]))
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .set_offset_index_disabled(true)
        .build();
    let mut file = vec![];
    let mut writer = ArrowWriter::try_new(&mut file, schema, Some(properties))?;
    for row_group in row_groups {
        writer.write(row_group)?;
        writer.flush()?;
    }
    writer.close()?;
    let file = with_statistics(file, statistics)?;

    let tmp_dir = tempdir()?;
    let path = tmp_dir.path().join("data.parquet");
    std::fs::write(&path, &file)?;
    let ctx = SessionContext::new_with_config(
        SessionConfig::new()
            .with_target_partitions(1)
            .with_batch_size(1),
    );
    ctx.register_parquet("t", path.to_str().unwrap(), ParquetReadOptions::default())
        .await?;
    let first = array_value_to_string(row_groups[0].column(0), 0)?;
    let mut results = vec![];
    for sql in [
        "SELECT a FROM t ORDER BY a NULLS LAST LIMIT 1".to_string(),
        "SELECT a FROM t ORDER BY a NULLS LAST".to_string(),
        format!("SELECT a FROM t WHERE a = '{first}'"),
    ] {
        let mut values = vec![];
        for batch in ctx.sql(&sql).await?.collect().await? {
            for row in 0..batch.num_rows() {
                values.push(array_value_to_string(batch.column(0), row)?);
            }
        }
        results.push(values.join(" "));
    }
    Ok(results)
}
