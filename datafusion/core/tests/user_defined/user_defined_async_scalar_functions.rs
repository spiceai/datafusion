// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow::array::{BooleanArray, Int32Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, FieldRef, Schema};
use async_trait::async_trait;
use datafusion::physical_plan::displayable;
use datafusion::prelude::*;
use datafusion_common::test_util::format_batches;
use datafusion_common::{Result, ScalarValue, assert_batches_eq, exec_err, plan_err};
use datafusion_expr::arguments::skipped_parameter;
use datafusion_expr::async_udf::{AsyncScalarUDF, AsyncScalarUDFImpl};
use datafusion_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature,
    Volatility,
};

fn register_table_and_udf() -> Result<SessionContext> {
    let num_rows = 3;
    let batch_size = 2;

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("prompt", DataType::Utf8, false),
    ]));

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from((0..num_rows).collect::<Vec<i32>>())),
            Arc::new(StringArray::from(
                (0..num_rows)
                    .map(|i| format!("prompt{i}"))
                    .collect::<Vec<_>>(),
            )),
        ],
    )?;

    let ctx = SessionContext::new();
    ctx.register_batch("test_table", batch)?;

    ctx.register_udf(
        AsyncScalarUDF::new(Arc::new(TestAsyncUDFImpl::new(batch_size)))
            .into_scalar_udf(),
    );

    Ok(ctx)
}

// This test checks the case where batch_size doesn't evenly divide
// the number of rows.
#[tokio::test]
async fn test_async_udf_with_non_modular_batch_size() -> Result<()> {
    let ctx = register_table_and_udf()?;

    let df = ctx
        .sql("SELECT id, test_async_udf(prompt) as result FROM test_table")
        .await?;

    let result = df.collect().await?;

    assert_batches_eq!(
        &[
            "+----+---------+",
            "| id | result  |",
            "+----+---------+",
            "| 0  | prompt0 |",
            "| 1  | prompt1 |",
            "| 2  | prompt2 |",
            "+----+---------+"
        ],
        &result
    );

    Ok(())
}

// An async UDF may return a scalar when all of its arguments are scalars. The
// scalar applies to every row, so it must be expanded to the number of rows in
// each chunk rather than to a single row.
#[tokio::test]
async fn test_async_udf_with_scalar_result() -> Result<()> {
    let ctx = register_table_and_udf()?;

    let df = ctx
        .sql("SELECT id, test_async_udf('constant') as result FROM test_table")
        .await?;

    let result = df.collect().await?;

    assert_batches_eq!(
        &[
            "+----+----------+",
            "| id | result   |",
            "+----+----------+",
            "| 0  | constant |",
            "| 1  | constant |",
            "| 2  | constant |",
            "+----+----------+"
        ],
        &result
    );

    Ok(())
}

// This test checks if metrics are printed for `AsyncFuncExec`
#[tokio::test]
async fn test_async_udf_metrics() -> Result<()> {
    let ctx = register_table_and_udf()?;

    let df = ctx
        .sql(
            "EXPLAIN ANALYZE SELECT id, test_async_udf(prompt) as result FROM test_table",
        )
        .await?;

    let result = df.collect().await?;

    let explain_analyze_str = format_batches(&result)?.to_string();
    let async_func_exec_without_metrics =
        explain_analyze_str.split('\n').any(|metric_line| {
            metric_line.contains("AsyncFuncExec")
                && !metric_line.contains("output_rows=3")
        });

    assert!(!async_func_exec_without_metrics);

    Ok(())
}

#[tokio::test]
async fn test_async_udf_preserves_result_field_metadata() -> Result<()> {
    #[derive(Debug, PartialEq, Eq, Hash, Clone)]
    struct AsyncExtensionUDF {
        signature: Signature,
    }

    impl Default for AsyncExtensionUDF {
        fn default() -> Self {
            Self {
                signature: Signature::exact(vec![DataType::Utf8], Volatility::Volatile),
            }
        }
    }

    impl ScalarUDFImpl for AsyncExtensionUDF {
        fn name(&self) -> &str {
            "async_extension"
        }

        fn signature(&self) -> &Signature {
            &self.signature
        }

        fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
            Ok(DataType::Utf8)
        }

        fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
            Ok(args.arg_fields[0]
                .as_ref()
                .clone()
                .with_name(self.name())
                .with_metadata(std::collections::HashMap::from([(
                    "ARROW:extension:name".to_string(),
                    "test.async.extension".to_string(),
                )]))
                .into())
        }

        fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> Result<ColumnarValue> {
            panic!("Call invoke_async_with_args instead")
        }
    }

    #[async_trait]
    impl AsyncScalarUDFImpl for AsyncExtensionUDF {
        async fn invoke_async_with_args(
            &self,
            args: ScalarFunctionArgs,
        ) -> Result<ColumnarValue> {
            Ok(args.args[0].clone())
        }
    }

    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", DataType::Utf8, false),
        ])),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec!["one", "two", "three"])),
        ],
    )?;

    let ctx = SessionContext::new();
    ctx.register_batch("test_table", batch)?;
    ctx.register_udf(
        AsyncScalarUDF::new(Arc::new(AsyncExtensionUDF::default())).into_scalar_udf(),
    );

    let result = ctx
        .sql("SELECT async_extension(value) AS result FROM test_table")
        .await?
        .collect()
        .await?;

    assert_eq!(result[0].schema().field(0).name(), "result");
    assert_eq!(
        result[0]
            .schema()
            .field(0)
            .metadata()
            .get("ARROW:extension:name"),
        Some(&"test.async.extension".to_string())
    );

    assert_batches_eq!(
        &[
            "+--------+",
            "| result |",
            "+--------+",
            "| one    |",
            "| two    |",
            "| three  |",
            "+--------+",
        ],
        &result
    );

    Ok(())
}

/// Rows passed to `CountingAsyncUDF`. Only `test_async_udf_limit_stops_early` uses it.
static COUNTING_UDF_ROWS: AtomicUsize = AtomicUsize::new(0);

/// An async UDF that returns `true` for each row and counts the rows it gets,
/// like a UDF that calls a remote service for each row.
#[derive(Debug, PartialEq, Eq, Hash, Clone)]
struct CountingAsyncUDF {
    signature: Signature,
}

impl ScalarUDFImpl for CountingAsyncUDF {
    fn name(&self) -> &str {
        "counting_async_udf"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Boolean)
    }

    fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        panic!("Call invoke_async_with_args instead")
    }
}

#[async_trait]
impl AsyncScalarUDFImpl for CountingAsyncUDF {
    fn ideal_batch_size(&self) -> Option<usize> {
        Some(10)
    }

    async fn invoke_async_with_args(
        &self,
        args: ScalarFunctionArgs,
    ) -> Result<ColumnarValue> {
        COUNTING_UDF_ROWS.fetch_add(args.number_rows, Ordering::SeqCst);
        Ok(ColumnarValue::Array(Arc::new(BooleanArray::from(vec![
            true;
            args.number_rows
        ]))))
    }
}

// A LIMIT above a filter on an async UDF must stop after the first
// `ideal_batch_size` rows, not evaluate the whole input batch.
#[tokio::test]
async fn test_async_udf_limit_stops_early() -> Result<()> {
    let num_rows = 1000;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("prompt", DataType::Utf8, false),
    ]));
    // One input batch that is larger than the UDF's ideal batch size
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from((0..num_rows).collect::<Vec<i32>>())),
            Arc::new(StringArray::from(
                (0..num_rows)
                    .map(|i| format!("prompt{i}"))
                    .collect::<Vec<_>>(),
            )),
        ],
    )?;

    let ctx =
        SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1));
    ctx.register_batch("test_table", batch)?;
    ctx.register_udf(
        AsyncScalarUDF::new(Arc::new(CountingAsyncUDF {
            signature: Signature::exact(vec![DataType::Utf8], Volatility::Volatile),
        }))
        .into_scalar_udf(),
    );

    let result = ctx
        .sql("SELECT id FROM test_table WHERE counting_async_udf(prompt) LIMIT 3")
        .await?
        .collect()
        .await?;

    let output_rows: usize = result.iter().map(|b| b.num_rows()).sum();
    assert_eq!(output_rows, 3);

    let evaluated = COUNTING_UDF_ROWS.load(Ordering::SeqCst);
    assert!(
        evaluated <= 10,
        "expected the async UDF to see at most 10 rows (its ideal batch size), \
         but it saw {evaluated} of {num_rows} rows"
    );

    Ok(())
}

#[derive(Debug, PartialEq, Eq, Hash, Clone)]
struct TestAsyncUDFImpl {
    batch_size: usize,
    signature: Signature,
}

impl TestAsyncUDFImpl {
    fn new(batch_size: usize) -> Self {
        Self {
            batch_size,
            signature: Signature::exact(vec![DataType::Utf8], Volatility::Volatile),
        }
    }
}

impl ScalarUDFImpl for TestAsyncUDFImpl {
    fn name(&self) -> &str {
        "test_async_udf"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Utf8)
    }

    fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        panic!("Call invoke_async_with_args instead")
    }
}

#[async_trait]
impl AsyncScalarUDFImpl for TestAsyncUDFImpl {
    fn ideal_batch_size(&self) -> Option<usize> {
        Some(self.batch_size)
    }
    async fn invoke_async_with_args(
        &self,
        args: ScalarFunctionArgs,
    ) -> Result<ColumnarValue> {
        let arg1 = &args.args[0];
        let results = call_external_service(arg1.clone()).await?;
        Ok(results)
    }
}

/// Simulates calling an async external service
#[expect(clippy::unused_async)]
async fn call_external_service(arg1: ColumnarValue) -> Result<ColumnarValue> {
    Ok(arg1)
}

/// A user-defined signature may skip an optional parameter in a call with named
/// arguments. The skipped one is NULL, so each argument keeps the place of its name.
#[tokio::test]
async fn test_async_udf_with_a_skipped_named_argument() -> Result<()> {
    #[derive(Debug, PartialEq, Eq, Hash)]
    struct Describe {
        signature: Signature,
    }

    impl ScalarUDFImpl for Describe {
        fn name(&self) -> &str {
            "describe_call"
        }

        fn signature(&self) -> &Signature {
            &self.signature
        }

        fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
            Ok(DataType::Utf8)
        }

        fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
            if arg_types.len() < 2 {
                return plan_err!("describe_call: `labels` is required");
            }
            // The first argument is read as text, whatever its type is.
            let mut types = arg_types.to_vec();
            types[0] = DataType::Utf8;
            Ok(types)
        }

        fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> Result<ColumnarValue> {
            panic!("Call invoke_async_with_args instead")
        }
    }

    #[async_trait]
    impl AsyncScalarUDFImpl for Describe {
        async fn invoke_async_with_args(
            &self,
            args: ScalarFunctionArgs,
        ) -> Result<ColumnarValue> {
            let mut text = args.args[0].data_type().to_string();
            for value in &args.args[1..] {
                let ColumnarValue::Scalar(value) = value else {
                    return exec_err!("describe_call: expected a constant");
                };
                text.push(',');
                text.push_str(&value.to_string());
            }
            Ok(ColumnarValue::Scalar(ScalarValue::from(text)))
        }
    }

    let ctx = register_table_and_udf()?;
    let signature = Signature::user_defined(Volatility::Volatile).with_parameter_names(
        ["input", "labels", "instructions", "model"]
            .map(str::to_string)
            .to_vec(),
    )?;
    ctx.register_udf(
        AsyncScalarUDF::new(Arc::new(Describe { signature })).into_scalar_udf(),
    );

    let result = ctx
        .sql(
            "SELECT describe_call(id, 1, model => 'm') AS skipped, \
             describe_call(id, 1, model => 'm', instructions => 'i') AS all_named, \
             describe_call(id, 1, instructions => 'i') AS last, \
             describe_call(id, model => 'm') AS two_skipped \
             FROM test_table LIMIT 1",
        )
        .await?
        .collect()
        .await?;
    assert_batches_eq!(
        &[
            "+---------------+------------+----------+------------------+",
            "| skipped       | all_named  | last     | two_skipped      |",
            "+---------------+------------+----------+------------------+",
            "| Utf8,1,NULL,m | Utf8,1,i,m | Utf8,1,i | Utf8,NULL,NULL,m |",
            "+---------------+------------+----------+------------------+",
        ],
        &result
    );

    let error = ctx
        .sql("SELECT describe_call(id) FROM test_table")
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("`labels` is required"),
        "the function's own error is reported: {error}"
    );
    Ok(())
}

/// The NULL that stands for a skipped parameter names the parameter, at planning and in the
/// call. A NULL that the call has does not, and no other argument is changed.
#[tokio::test]
async fn test_async_udf_tells_a_skipped_argument_from_null() -> Result<()> {
    #[derive(Debug, PartialEq, Eq, Hash)]
    struct Skipped {
        signature: Signature,
    }

    fn skipped(arg_fields: &[FieldRef]) -> String {
        arg_fields
            .iter()
            .map(|field| skipped_parameter(field).unwrap_or("-"))
            .collect::<Vec<_>>()
            .join(",")
    }

    impl ScalarUDFImpl for Skipped {
        fn name(&self) -> &str {
            "skipped"
        }

        fn signature(&self) -> &Signature {
            &self.signature
        }

        fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
            Ok(DataType::Utf8)
        }

        fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
            let planned = ("planned".to_string(), skipped(args.arg_fields));
            let field = Field::new(self.name(), DataType::Utf8, true);
            Ok(Arc::new(field.with_metadata([planned])))
        }

        fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
            // An untyped NULL becomes text, so the skipped argument gets a cast.
            Ok(arg_types
                .iter()
                .map(|t| if t.is_null() { &DataType::Utf8 } else { t }.clone())
                .collect())
        }

        fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> Result<ColumnarValue> {
            panic!("Call invoke_async_with_args instead")
        }
    }

    #[async_trait]
    impl AsyncScalarUDFImpl for Skipped {
        async fn invoke_async_with_args(
            &self,
            args: ScalarFunctionArgs,
        ) -> Result<ColumnarValue> {
            for (value, field) in args.args.iter().zip(&args.arg_fields) {
                if skipped_parameter(field).is_some() {
                    let null = ScalarValue::Utf8(None);
                    assert!(matches!(value, ColumnarValue::Scalar(v) if *v == null));
                }
            }
            Ok(ColumnarValue::Scalar(ScalarValue::from(skipped(
                &args.arg_fields,
            ))))
        }
    }

    let ctx = register_table_and_udf()?;
    let signature = Signature::user_defined(Volatility::Volatile).with_parameter_names(
        ["input", "labels", "model"].map(str::to_string).to_vec(),
    )?;
    ctx.register_udf(
        AsyncScalarUDF::new(Arc::new(Skipped { signature })).into_scalar_udf(),
    );

    for (call, expected) in [
        // The value of the later argument is a scalar, a list, a subquery and a NULL.
        ("skipped(id, model => 'm')", "-,labels,-"),
        ("skipped(id, model => ['a', 'b'])", "-,labels,-"),
        (
            "skipped(id, model => (SELECT max(id) FROM test_table))",
            "-,labels,-",
        ),
        ("skipped(id, model => NULL)", "-,labels,-"),
        ("skipped(model => 'm')", "input,labels,-"),
        ("skipped(id, labels => NULL, model => 'm')", "-,-,-"),
        ("skipped(id, NULL, 'm')", "-,-,-"),
        ("skipped(id, NULL)", "-,-"),
        ("skipped(id, ['a', 'b'])", "-,-"),
        ("skipped(id, (SELECT max(id) FROM test_table))", "-,-"),
    ] {
        let result = ctx
            .sql(&format!("SELECT {call} AS v FROM test_table LIMIT 1"))
            .await?
            .collect()
            .await?;
        let field = result[0].schema_ref().field(0);
        assert_eq!(field.metadata()["planned"], expected, "planning {call}");
        let value = ScalarValue::try_from_array(result[0].column(0), 0)?;
        assert_eq!(value, ScalarValue::from(expected), "calling {call}");
    }

    // Column names and plans show it like any other NULL.
    let mut shown = vec![];
    for call in ["skipped(id, model => 'm')", "skipped(id, NULL, 'm')"] {
        let df = ctx.sql(&format!("SELECT {call} FROM test_table")).await?;
        let name = df.schema().field(0).name().clone();
        let logical = df.logical_plan().display_indent().to_string();
        let physical = df.create_physical_plan().await?;
        let physical = displayable(physical.as_ref()).indent(true).to_string();
        shown.push((name, logical, physical));
    }
    assert_eq!(shown[0], shown[1]);
    Ok(())
}
