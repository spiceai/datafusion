// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::{
    Arc,
    atomic::{AtomicI64, Ordering},
};

use datafusion::arrow::array::{ArrayRef, AsArray, Int64Array, RecordBatch};
use datafusion::arrow::datatypes::{
    DataType, Field, FieldRef, Int64Type, Schema, SchemaRef,
};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::catalog::streaming::StreamingTable;
use datafusion::catalog::{TableFunctionArgs, TableFunctionImpl, TableProvider};
use datafusion::common::test_util::batches_to_string;
use datafusion::common::{Result, ScalarValue, assert_batches_eq};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::expr::{HigherOrderFunction, WindowFunction};
use datafusion::logical_expr::{
    ColumnarValue, Expr, HigherOrderFunctionArgs, HigherOrderReturnFieldArgs,
    HigherOrderSignature, HigherOrderUDF, HigherOrderUDFImpl, LambdaParametersProgress,
    PartitionEvaluator, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, ValueOrLambda, Volatility, col, create_udaf, create_udf, create_udwf, lit,
    scalar_subquery,
};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::streaming::PartitionStream;
use datafusion::prelude::SessionContext;
use datafusion_functions_aggregate::average::AvgAccumulator;
use datafusion_functions_aggregate::expr_fn::bool_and;
use futures::stream;

static NEXT_VALUE: AtomicI64 = AtomicI64::new(0);

#[derive(Debug, PartialEq, Eq, Hash)]
struct NextValue {
    signature: HigherOrderSignature,
}

impl HigherOrderUDFImpl for NextValue {
    fn name(&self) -> &str {
        "next_value"
    }

    fn signature(&self) -> &HigherOrderSignature {
        &self.signature
    }

    fn lambda_parameters(
        &self,
        _step: usize,
        _fields: &[ValueOrLambda<FieldRef, Option<FieldRef>>],
    ) -> Result<LambdaParametersProgress> {
        Ok(LambdaParametersProgress::Complete(vec![]))
    }

    fn return_field_from_args(
        &self,
        _args: HigherOrderReturnFieldArgs,
    ) -> Result<FieldRef> {
        Ok(Arc::new(Field::new("value", DataType::Int64, false)))
    }

    fn invoke_with_args(&self, _args: HigherOrderFunctionArgs) -> Result<ColumnarValue> {
        let value = if self.signature.volatility == Volatility::Volatile {
            NEXT_VALUE.fetch_add(1, Ordering::Relaxed)
        } else {
            0
        };
        Ok(ColumnarValue::Scalar(ScalarValue::Int64(Some(value))))
    }
}

#[test]
fn function_volatility() {
    #[derive(Debug)]
    struct IdentityEvaluator;

    impl PartitionEvaluator for IdentityEvaluator {
        fn evaluate_all(
            &mut self,
            values: &[ArrayRef],
            _num_rows: usize,
        ) -> Result<ArrayRef> {
            Ok(Arc::clone(&values[0]))
        }
    }

    for volatility in [
        Volatility::Immutable,
        Volatility::Stable,
        Volatility::Volatile,
    ] {
        let scalar = create_udf(
            "identity",
            vec![DataType::Float64],
            DataType::Float64,
            volatility,
            Arc::new(|args| Ok(args[0].clone())),
        );
        let aggregate = Arc::new(create_udaf(
            "average",
            vec![DataType::Float64],
            Arc::new(DataType::Float64),
            volatility,
            Arc::new(|_| Ok(Box::<AvgAccumulator>::default())),
            Arc::new(vec![DataType::UInt64, DataType::Float64]),
        ));
        let window = create_udwf(
            "identity_window",
            DataType::Float64,
            Arc::new(DataType::Float64),
            volatility,
            Arc::new(|| Ok(Box::new(IdentityEvaluator))),
        );
        let higher_order = Arc::new(HigherOrderUDF::new_from_impl(NextValue {
            signature: HigherOrderSignature::any(0, volatility),
        }));

        for expr in [
            scalar.call(vec![col("value")]),
            aggregate.call(vec![col("value")]),
            WindowFunction::new(Arc::clone(&aggregate), vec![col("value")]).into(),
            window.call(vec![col("value")]),
            Expr::HigherOrderFunction(HigherOrderFunction::new(higher_order, vec![])),
        ] {
            let expected = volatility == Volatility::Volatile;
            assert_eq!(expr.is_volatile_node(), expected, "{expr}");
            assert_eq!(expr.is_volatile(), expected, "{expr}");
            let aliased = expr.alias("result");
            assert!(!aliased.is_volatile_node());
            assert_eq!(aliased.is_volatile(), expected, "{aliased}");
        }
    }
}

#[tokio::test]
async fn volatile_higher_order_function_is_not_eliminated() -> Result<()> {
    let ctx = SessionContext::new();
    ctx.register_higher_order_function(Arc::new(HigherOrderUDF::new_from_impl(
        NextValue {
            signature: HigherOrderSignature::any(0, Volatility::Volatile),
        },
    )));
    let mut results = Vec::new();
    let mut calls = Vec::new();
    for sql in [
        "SELECT next_value() AS first, next_value() AS second",
        "SELECT next_value() = next_value() AS equal",
    ] {
        NEXT_VALUE.store(0, Ordering::Relaxed);
        let batches = ctx.sql(sql).await?.collect().await?;
        let count = NEXT_VALUE.load(Ordering::Relaxed);
        println!("{sql}\n{}\ncalls={count}", batches_to_string(&batches));
        results.push(batches);
        calls.push(count);
    }

    let batch = &results[0][0];
    assert_ne!(
        batch.column(0).as_primitive::<Int64Type>().value(0),
        batch.column(1).as_primitive::<Int64Type>().value(0)
    );
    assert_batches_eq!(
        [
            "+-------+",
            "| equal |",
            "+-------+",
            "| false |",
            "+-------+"
        ],
        &results[1]
    );
    assert_eq!(calls, vec![2, 2]);
    Ok(())
}

/// A comparison with a subquery evaluates each volatile function once, or is refused.
#[tokio::test]
async fn set_comparison_refuses_volatile_functions() -> Result<()> {
    #[derive(Debug, PartialEq, Eq, Hash)]
    struct Tick {
        signature: Signature,
        nullable: bool,
    }

    static CALLS: AtomicI64 = AtomicI64::new(0);

    impl ScalarUDFImpl for Tick {
        fn name(&self) -> &str {
            if self.nullable {
                "nullable_tick"
            } else {
                "tick"
            }
        }
        fn signature(&self) -> &Signature {
            &self.signature
        }
        fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
            Ok(DataType::Int64)
        }
        fn return_field_from_args(&self, _args: ReturnFieldArgs) -> Result<FieldRef> {
            Ok(Arc::new(Field::new(
                self.name(),
                DataType::Int64,
                self.nullable,
            )))
        }
        fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> Result<ColumnarValue> {
            let value = CALLS.fetch_add(1, Ordering::SeqCst) + 1;
            Ok(ColumnarValue::Scalar(ScalarValue::Int64(Some(value))))
        }
    }

    /// One row with the next value at each execution. Has no `volatility`.
    #[derive(Debug)]
    struct Ticks;

    impl TableFunctionImpl for Ticks {
        fn call_with_args(&self, _: TableFunctionArgs) -> Result<Arc<dyn TableProvider>> {
            let schema =
                Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
            let stream = Arc::new(TicksStream(Arc::clone(&schema)));
            Ok(Arc::new(StreamingTable::try_new(schema, vec![stream])?))
        }
    }

    #[derive(Debug)]
    struct TicksStream(SchemaRef);

    impl PartitionStream for TicksStream {
        fn schema(&self) -> &SchemaRef {
            &self.0
        }
        fn execute(&self, _: Arc<TaskContext>) -> SendableRecordBatchStream {
            let value = CALLS.fetch_add(1, Ordering::SeqCst) + 1;
            let batch = RecordBatch::try_new(
                Arc::clone(&self.0),
                vec![Arc::new(Int64Array::from(vec![value]))],
            )
            .expect("one column of the schema");
            Box::pin(RecordBatchStreamAdapter::new(
                Arc::clone(&self.0),
                stream::iter([Ok(batch)]),
            ))
        }
    }

    let ctx = SessionContext::new();
    for nullable in [false, true] {
        ctx.register_udf(ScalarUDF::from(Tick {
            signature: Signature::exact(vec![], Volatility::Volatile),
            nullable,
        }));
    }

    ctx.register_udtf("ticks", Arc::new(Ticks));

    // Any plan of these can call `tick` more than once, or share one call between two
    // comparisons. So no result is known to be the one SQL asks for.
    const SUBQUERY: &str =
        "ANY, ALL or IN over a subquery with a volatile function or table function";
    const GROUP_BY: &str =
        "GROUP BY an expression that reads the alias of a volatile function";
    const ARRAY: &str = "ANY or ALL over an array with a volatile function";
    let mut mismatches = Vec::new();
    for (query, expected) in [
        // On the left side, on the right side, and on both.
        ("SELECT tick() = ANY (SELECT 1) AS r", Err(SUBQUERY)),
        ("SELECT 1 + tick() >= ALL (SELECT 1) AS r", Err(SUBQUERY)),
        ("SELECT (SELECT tick()) = ANY (SELECT 1) AS r", Err(SUBQUERY)),
        ("SELECT 1 = ANY (SELECT tick()) AS r", Err(SUBQUERY)),
        ("SELECT 1 = ANY (SELECT nullable_tick()) AS r", Err(SUBQUERY)),
        ("SELECT (SELECT tick()) <> ALL (SELECT tick()) AS r", Err(SUBQUERY)),
        ("SELECT 1 = ANY (SELECT max(tick()) FROM (VALUES (1)) t(v)) AS r", Err(SUBQUERY)),
        // One call for both comparisons would give FALSE, and no row.
        (
            "SELECT count(*) AS r FROM (VALUES (1)) t(x)
             WHERE (1 = ANY (SELECT (SELECT tick()))) <> (11 = ALL (SELECT (SELECT tick()) + 10))",
            Err(SUBQUERY),
        ),
        // One call for TRUE and one for NULL.
        ("SELECT x, x = ANY (SELECT tick()) AS r FROM (VALUES (1), (NULL)) t(x)", Err(SUBQUERY)),
        ("SELECT x, x = ALL (SELECT tick()) AS r FROM (VALUES (1), (NULL)) t(x)", Err(SUBQUERY)),
        // In a filter, a HAVING, a limit, a join, and two subqueries deep.
        ("SELECT 1 = ANY (SELECT 1 WHERE tick() = 1) AS r", Err(SUBQUERY)),
        (
            "SELECT 0 = ANY (SELECT count(*) FROM (VALUES (1)) i(k) WHERE i.k = o.k AND tick() = 1 OFFSET 0) AS r
             FROM (VALUES (1)) o(k)",
            Err(SUBQUERY),
        ),
        (
            "SELECT tick() = ALL (SELECT count(*) FROM (VALUES (1)) t(x) HAVING count(*) = 0) AS r",
            Err(SUBQUERY),
        ),
        ("SELECT 1 = ANY (SELECT count(*) HAVING tick() = 1) AS r", Err(SUBQUERY)),
        ("SELECT 1 = ANY (SELECT v FROM (VALUES (1)) t(v) ORDER BY tick() LIMIT 1) AS r", Err(SUBQUERY)),
        (
            "SELECT 1 = ANY (SELECT a.v FROM (VALUES (1)) a(v) JOIN (VALUES (1)) b(v) ON a.v = b.v * tick()) AS r",
            Err(SUBQUERY),
        ),
        (
            "SELECT 1 = ANY (SELECT 1 WHERE EXISTS (SELECT 1 WHERE 1 = (SELECT tick()))) AS r",
            Err(SUBQUERY),
        ),
        ("SELECT (SELECT 1 = ANY (SELECT tick())) AS r", Err(SUBQUERY)),
        // In an aggregate, a window and a join predicate.
        ("SELECT count(1 = ANY (SELECT count(*) WHERE tick() < 9)) AS r", Err(SUBQUERY)),
        ("SELECT count(1 = ALL (SELECT count(*) WHERE tick() < 9)) OVER () AS r", Err(SUBQUERY)),
        (
            "SELECT count(*) AS r FROM (VALUES (1)) t(x) JOIN (VALUES (1)) u(y)
             ON x = ANY (SELECT count(*) WHERE tick() < 9)",
            Err(SUBQUERY),
        ),
        // IN is `= ANY`, and NOT IN is `<> ALL`.
        ("SELECT tick() IN (SELECT 1) AS r", Err(SUBQUERY)),
        ("SELECT tick() NOT IN (SELECT 1) AS r", Err(SUBQUERY)),
        ("SELECT (SELECT tick()) IN (SELECT 1) AS r", Err(SUBQUERY)),
        ("SELECT 1 IN (SELECT tick()) AS r", Err(SUBQUERY)),
        ("SELECT count(*) AS r FROM (VALUES (1)) t(x) WHERE x IN (SELECT tick())", Err(SUBQUERY)),
        ("SELECT count(*) AS r FROM (VALUES (1)) t(x) WHERE x NOT IN (SELECT tick())", Err(SUBQUERY)),
        // The extra parentheses change nothing.
        ("SELECT tick() IN ((SELECT 1)) AS r", Err(SUBQUERY)),
        // Also when an aggregate, a window or a grouping computes the left side.
        ("SELECT max(tick()) = ANY (SELECT 1) AS r", Err(SUBQUERY)),
        ("SELECT max(tick()) OVER () IN (SELECT 1) AS r", Err(SUBQUERY)),
        ("SELECT sum(max(tick())) OVER () IN (SELECT 1) AS r", Err(SUBQUERY)),
        ("SELECT (max((SELECT tick())) = min((SELECT tick()))) = ANY (SELECT true) AS r", Err(SUBQUERY)),
        (
            "SELECT (max((SELECT tick())) OVER () = min((SELECT tick())) OVER ()) IN (SELECT true) AS r",
            Err(SUBQUERY),
        ),
        ("SELECT count(*) AS r FROM (VALUES (1)) t(v) HAVING max(tick()) IN (SELECT 1)", Err(SUBQUERY)),
        ("SELECT tick() IN (SELECT 1) AS r FROM (VALUES (1)) t(v) GROUP BY tick()", Err(SUBQUERY)),
        (
            "SELECT tick() IN (SELECT 1) AS r FROM (VALUES (1)) t(v) GROUP BY GROUPING SETS ((tick()), (tick(), v))",
            Err(SUBQUERY),
        ),
        // In a table function: one that does not declare its volatility, and in its arguments.
        ("SELECT 1 = ANY (SELECT max(v) FROM ticks() LIMIT 1) AS r", Err(SUBQUERY)),
        ("SELECT 1 IN (SELECT v FROM ticks()) AS r", Err(SUBQUERY)),
        ("SELECT max(v) IN (SELECT 1) AS r FROM ticks()", Ok(("true", 1))),
        (
            "SELECT 1 IN (SELECT r.value FROM (VALUES (1)) t(v), LATERAL range(v, v + tick()) r) AS r",
            Err(SUBQUERY),
        ),
        ("SELECT 1 IN (SELECT value FROM range(3)) AS r", Ok(("true", 0))),
        ("SELECT 2 = ANY (SELECT max(value) FROM range(3) LIMIT 1) AS r", Ok(("true", 0))),
        (
            "SELECT 1 IN (SELECT r.value FROM (VALUES (1)) t(v), LATERAL range(v, v + 1) r) AS r",
            Ok(("true", 0)),
        ),
        // Over an array, whatever the operator.
        ("SELECT tick() = ANY (ARRAY[1]) AS r", Err(ARRAY)),
        ("SELECT (SELECT tick()) = ANY (ARRAY[(SELECT tick())]) AS r", Err(ARRAY)),
        ("SELECT 1 = ANY (ARRAY[max(tick())]) AS r", Err(ARRAY)),
        ("SELECT tick() = ALL (ARRAY[1]) AS r", Err(ARRAY)),
        // A grouping expression gets a copy of the alias it reads.
        ("SELECT tick() AS r FROM (VALUES (1)) t(v) GROUP BY r, r <> ANY (ARRAY[1, 2])", Err(GROUP_BY)),
        ("SELECT (SELECT tick()) AS r FROM (VALUES (1)) t(v) GROUP BY r, r + 1", Err(GROUP_BY)),
        ("SELECT tick() AS r FROM (VALUES (1)) t(v) GROUP BY r", Ok(("1", 1))),
        ("SELECT tick() AS r FROM (VALUES (1)) t(v) GROUP BY r HAVING r <> ANY (ARRAY[2, 3])", Ok(("1", 1))),
        (
            "SELECT r FROM (SELECT tick() AS r FROM (VALUES (1)) t(v)) GROUP BY r, r <> ANY (ARRAY[1, 2])",
            Ok(("1", 1)),
        ),
        ("SELECT tick() <> ANY (ARRAY[1]) AS r", Err(ARRAY)),
        ("SELECT 1 < ANY (ARRAY[tick()]) AS r", Err(ARRAY)),
        ("SELECT (SELECT tick()) <> ALL (ARRAY[1]) AS r", Err(ARRAY)),
        // Accepted: one call for each `tick`.
        ("SELECT tick() IN (1) AS r", Ok(("true", 1))),
        ("SELECT (SELECT tick()) IN (1) AS r", Ok(("true", 1))),
        // The left side is a column here, and the subquery that computes it runs once.
        (
            "SELECT x = ANY (SELECT 1 UNION ALL SELECT 2) AS r FROM (SELECT tick() AS x) t",
            Ok(("true", 1)),
        ),
        ("SELECT count(*) AS r FROM (SELECT tick() AS x) t WHERE x IN (SELECT 1)", Ok(("1", 1))),
        // `tick` is beside the comparison, not in it.
        ("SELECT tick() = 1 AND 1 = ANY (SELECT 1) AS r", Ok(("true", 1))),
    ] {
        CALLS.store(0, Ordering::SeqCst);
        let result = match ctx.sql(query).await {
            Ok(frame) => frame.collect().await,
            Err(error) => Err(error),
        };
        let actual = match &result {
            Ok(batches) => {
                let rows: Vec<_> = batches.iter().filter(|b| b.num_rows() > 0).collect();
                assert_eq!(rows.len(), 1, "{query}");
                let value = array_value_to_string(rows[0].column(0), 0)?;
                format!("{value}, {} calls", CALLS.load(Ordering::SeqCst))
            }
            Err(error) => error.to_string(),
        };
        let matches = match expected {
            Ok((value, calls)) => actual == format!("{value}, {calls} calls"),
            Err(reason) => result.is_err() && actual.contains(reason),
        };
        if !matches {
            mismatches.push(format!("{query}\n  expected {expected:?}\n  got {actual}"));
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));

    // `x IN (list of one scalar subquery)`, which only the expression API can build, is
    // a semi join, so each comparison has its own call. An aggregate cannot hold a join.
    let tick = Arc::new(ctx.sql("SELECT tick()").await?.into_unoptimized_plan());
    let in_list = || lit(1_i64).in_list(vec![scalar_subquery(Arc::clone(&tick))], false);
    CALLS.store(0, Ordering::SeqCst);
    let batches = ctx
        .read_empty()?
        .select(vec![in_list().alias("a"), in_list().alias("b")])?
        .collect()
        .await?;
    assert_batches_eq!(
        [
            "+------+-------+",
            "| a    | b     |",
            "+------+-------+",
            "| true | false |",
            "+------+-------+"
        ],
        &batches
    );
    assert_eq!(CALLS.load(Ordering::SeqCst), 2);
    let error = ctx
        .read_empty()?
        .aggregate(vec![], vec![bool_and(in_list()).alias("r")])?
        .collect()
        .await
        .expect_err("refused");
    assert!(error.to_string().contains(SUBQUERY), "{error}");
    Ok(())
}
