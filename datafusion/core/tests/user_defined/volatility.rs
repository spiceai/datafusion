// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::HashMap;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicI64, Ordering},
};

use datafusion::arrow::array::{
    ArrayRef, AsArray, BooleanArray, Int64Array, RecordBatch,
};
use datafusion::arrow::datatypes::{
    DataType, Field, FieldRef, Int64Type, Schema, SchemaRef,
};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::catalog::streaming::StreamingTable;
use datafusion::catalog::{TableFunctionArgs, TableFunctionImpl, TableProvider};
use datafusion::common::test_util::batches_to_string;
use datafusion::common::{Result, ScalarValue, assert_batches_eq};
use datafusion::datasource::MemTable;
use datafusion::execution::{FunctionRegistry, SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::expr::{HigherOrderFunction, WindowFunction};
use datafusion::logical_expr::{
    ColumnarValue, Expr, HigherOrderFunctionArgs, HigherOrderReturnFieldArgs,
    HigherOrderSignature, HigherOrderUDF, HigherOrderUDFImpl, LambdaParametersProgress,
    PartitionEvaluator, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, ValueOrLambda, Volatility, col, create_udaf, create_udf, create_udwf, lit,
    scalar_subquery,
};
use datafusion::physical_plan::displayable;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::streaming::PartitionStream;
use datafusion::prelude::{SessionConfig, SessionContext};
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

    /// One row with the value 1, whatever the argument is.
    #[derive(Debug)]
    struct One;

    impl TableFunctionImpl for One {
        fn volatility(&self) -> Volatility {
            Volatility::Immutable
        }
        fn call_with_args(&self, _: TableFunctionArgs) -> Result<Arc<dyn TableProvider>> {
            let batch = RecordBatch::try_from_iter([(
                "v",
                Arc::new(Int64Array::from(vec![1])) as ArrayRef,
            )])?;
            Ok(Arc::new(MemTable::try_new(
                batch.schema(),
                vec![vec![batch]],
            )?))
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
    ctx.register_udtf("one", Arc::new(One));

    // Any plan of these can call `tick` more than once, or share one call between two
    // comparisons. So no result is known to be the one SQL asks for.
    const SUBQUERY: &str =
        "ANY or ALL over a subquery with a volatile function or table function";
    const GROUP_BY: &str =
        "GROUP BY an expression that reads the alias of a volatile function";
    const ALIAS: &str = "that reads the alias of a subquery with a volatile function";
    const DISTINCT_ON: &str = "DISTINCT ON with the same volatile function in two";
    const DISTINCT_ON_SORT: &str = "DISTINCT ON with a volatile function in its ORDER BY";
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
        // The plan of IN and NOT IN does not copy a side.
        ("SELECT tick() IN (SELECT 1) AS r", Ok(("true", 1))),
        ("SELECT tick() NOT IN (SELECT 1) AS r", Ok(("false", 1))),
        ("SELECT (SELECT tick()) IN (SELECT 1) AS r", Ok(("true", 1))),
        ("SELECT 1 IN (SELECT tick()) AS r", Ok(("true", 1))),
        ("SELECT count(*) AS r FROM (VALUES (1)) t(x) WHERE x IN (SELECT tick())", Ok(("1", 1))),
        ("SELECT count(*) AS r FROM (VALUES (1)) t(x) WHERE x NOT IN (SELECT tick())", Ok(("0", 1))),
        // The extra parentheses change nothing.
        ("SELECT tick() IN ((SELECT 1)) AS r", Ok(("true", 1))),
        // Also when an aggregate, a window or a grouping computes the left side.
        ("SELECT max(tick()) = ANY (SELECT 1) AS r", Err(SUBQUERY)),
        ("SELECT max(tick()) OVER () IN (SELECT 1) AS r", Ok(("true", 1))),
        ("SELECT sum(max(tick())) OVER () IN (SELECT 1) AS r", Ok(("true", 1))),
        ("SELECT (max((SELECT tick())) = min((SELECT tick()))) = ANY (SELECT true) AS r", Err(SUBQUERY)),
        // The planner takes equal scalar subqueries for one value, with or without IN.
        (
            "SELECT (max((SELECT tick())) OVER () = min((SELECT tick())) OVER ()) IN (SELECT true) AS r",
            Ok(("true", 1)),
        ),
        ("SELECT count(*) AS r FROM (VALUES (1)) t(v) HAVING max(tick()) IN (SELECT 1)", Ok(("1", 1))),
        ("SELECT tick() IN (SELECT 1) AS r FROM (VALUES (1)) t(v) GROUP BY tick()", Ok(("true", 1))),
        (
            "SELECT tick() IN (SELECT 1) AS r FROM (VALUES (1)) t(v) GROUP BY GROUPING SETS ((tick()), (tick(), v))",
            Ok(("true", 1)),
        ),
        // In a table function: one that does not declare its volatility, and in its arguments.
        ("SELECT 1 = ANY (SELECT max(v) FROM ticks() LIMIT 1) AS r", Err(SUBQUERY)),
        ("SELECT 1 IN (SELECT v FROM ticks()) AS r", Ok(("true", 1))),
        ("SELECT max(v) IN (SELECT 1) AS r FROM ticks()", Ok(("true", 1))),
        (
            "SELECT 1 = ANY (SELECT r.value FROM (VALUES (1)) t(v), LATERAL range(v, v + tick()) r) AS r",
            Err(SUBQUERY),
        ),
        ("SELECT 1 = ANY (SELECT v FROM one(tick())) AS r", Err(SUBQUERY)),
        ("SELECT 1 = ANY (SELECT v FROM one((SELECT tick()))) AS r", Err(SUBQUERY)),
        ("SELECT 1 IN (SELECT v FROM one((SELECT 5))) AS r", Ok(("true", 0))),
        // Simplification makes the condition true without a call.
        (
            "SELECT 1 = ANY (SELECT value FROM range(
                 CASE WHEN coalesce((SELECT tick()), 0) = coalesce((SELECT tick()), 0) THEN 2 ELSE 1 END)) AS r",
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
        ("SELECT tick() AS r FROM (VALUES (1)) t(v) GROUP BY r, r + 1", Err(GROUP_BY)),
        ("SELECT (SELECT tick()) AS r FROM (VALUES (1)) t(v) GROUP BY r, r + 1", Err(ALIAS)),
        ("SELECT (SELECT tick()) AS r FROM (VALUES (1)) t(v) GROUP BY r", Ok(("1", 1))),
        ("SELECT tick() AS r FROM (VALUES (1)) t(v) GROUP BY r", Ok(("1", 1))),
        ("SELECT tick() AS r FROM (VALUES (1)) t(v) GROUP BY r, r <> ANY (ARRAY[1, 2])", Err(GROUP_BY)),
        // HAVING and QUALIFY read the alias of a volatile function as a computed column.
        ("SELECT tick() AS r FROM (VALUES (1)) t(v) GROUP BY r HAVING r <> ANY (ARRAY[2, 3])", Ok(("1", 1))),
        ("SELECT tick() AS r FROM (VALUES (1)) t(v) GROUP BY v HAVING r IN (SELECT 1)", Ok(("1", 1))),
        // They would get a copy of a subquery, and a correlated one runs again.
        (
            "SELECT (SELECT max(tick()) FROM (VALUES (1)) s(l) WHERE l = k) AS b FROM (VALUES (1)) t(k)
             GROUP BY k HAVING b = 1",
            Err(ALIAS),
        ),
        (
            "SELECT (SELECT max(tick()) FROM (VALUES (1)) s(l) WHERE l = k) AS b, count(*) OVER () AS n
             FROM (VALUES (1)) t(k) QUALIFY b = 1 AND n = 1",
            Err(ALIAS),
        ),
        (
            "SELECT EXISTS (SELECT 1 WHERE tick() = 1) AS b FROM (VALUES (1)) t(k) GROUP BY k HAVING b",
            Err(ALIAS),
        ),
        (
            "SELECT (SELECT max(l) FROM (VALUES (1)) s(l) WHERE l = k) AS b FROM (VALUES (1)) t(k)
             GROUP BY k HAVING b = 1",
            Ok(("1", 0)),
        ),
        // Through a struct field.
        (
            "SELECT named_struct('a', (SELECT tick())) AS x, named_struct('a', (SELECT tick())) AS y
             FROM (VALUES (1)) t(k) GROUP BY (x.a = y.a) = ANY (ARRAY[true])",
            Err(ALIAS),
        ),
        (
            "SELECT named_struct('a', (SELECT tick())) AS x, named_struct('a', (SELECT tick())) AS y
             FROM (VALUES (1)) t(k) GROUP BY k HAVING (x.a = y.a) = ANY (ARRAY[true])",
            Err(ALIAS),
        ),
        (
            "SELECT named_struct('a', (SELECT tick())) AS x, count(*) OVER () AS n
             FROM (VALUES (1)) t(k) QUALIFY n = 1 AND x.a = 1",
            Err(ALIAS),
        ),
        // Not the column of a table with the alias's name.
        ("SELECT (SELECT tick()) AS k, t.k AS j FROM (VALUES (1)) t(k) GROUP BY t.k HAVING t.k = 1", Ok(("1", 1))),
        (
            "SELECT (SELECT tick()) AS r, (SELECT tick()) AS s FROM (VALUES (1)) t(v) GROUP BY v
             HAVING (r = s) IN (SELECT true)",
            Err(ALIAS),
        ),
        (
            "SELECT (SELECT tick()) AS r, (SELECT tick()) AS s, row_number() OVER () AS n
             FROM (VALUES (1)) t(v) QUALIFY n = 1 AND (r = s) IN (SELECT true)",
            Err(ALIAS),
        ),
        (
            "SELECT tick() AS r, (SELECT tick()) AS s, (SELECT tick()) AS u FROM (VALUES (1)) t(v)
             GROUP BY v HAVING r > 9 OR NOT ((s = u) <> ALL (SELECT true))",
            Err(ALIAS),
        ),
        (
            "SELECT max((SELECT tick())) AS r, min((SELECT tick())) AS s FROM (VALUES (1)) t(v)
             HAVING (r = s) IN (SELECT true)",
            Err(ALIAS),
        ),
        (
            "SELECT (SELECT tick()) AS r, (SELECT tick()) AS s FROM (VALUES (1)) t(v) GROUP BY v
             HAVING r = ANY (ARRAY[s])",
            Err(ALIAS),
        ),
        (
            "SELECT v AS r, tick() AS s FROM (VALUES (1)) t(v) GROUP BY v
             HAVING r IN (SELECT s FROM (VALUES (1)) u(s)) AND s < 9",
            Ok(("1", 1)),
        ),
        // HAVING comes before the windows, so it cannot read this as a computed column.
        (
            "SELECT count(*) OVER () AS r, (SELECT tick() > 9) AS b FROM (VALUES (1), (2)) t(k)
             GROUP BY k HAVING k = 1 OR b",
            Err(ALIAS),
        ),
        ("SELECT k, row_number() OVER () AS n, (SELECT tick() > 0) AS b FROM (VALUES (1)) t(k) QUALIFY b", Err(ALIAS)),
        // A list of one scalar subquery becomes `IN (subquery)`.
        ("SELECT 5 IN (CASE WHEN true THEN (SELECT tick()) ELSE 3 END) AS r", Ok(("false", 1))),
        ("SELECT (SELECT tick()) IN (+(SELECT tick())) AS r", Ok(("false", 2))),
        ("SELECT (SELECT 10) + tick() IN (+(SELECT 1)) AS r", Ok(("false", 1))),
        // Each `tick` has a call of its own, also where two subqueries have the same text.
        ("SELECT (SELECT tick()) + CAST(9 IN (+(SELECT tick())) AS BIGINT) > 0 AS r", Ok(("true", 2))),
        (
            "SELECT CASE WHEN 9 IN (+(SELECT tick())) THEN 0 ELSE (SELECT tick()) END > 0 AS r",
            Ok(("true", 2)),
        ),
        ("SELECT (SELECT 10) IN (+(SELECT 10)) AS r", Ok(("true", 0))),
        (
            "SELECT r FROM (SELECT tick() AS r FROM (VALUES (1)) t(v)) GROUP BY r, r <> ANY (ARRAY[1, 2])",
            Ok(("1", 1)),
        ),
        // DISTINCT ON plans its keys, its sort and its selected values as separate expressions.
        (
            "SELECT DISTINCT ON (b) (tick() = 1 AND k = 1) AS b FROM (VALUES (1), (2)) t(k)",
            Err(DISTINCT_ON),
        ),
        ("SELECT DISTINCT ON (k) tick() AS r, k FROM (VALUES (1)) t(k) ORDER BY k, r", Err(DISTINCT_ON_SORT)),
        ("SELECT DISTINCT ON (tick() > 0) k AS r FROM (VALUES (1)) t(k) ORDER BY tick() > 0", Err(DISTINCT_ON_SORT)),
        ("SELECT DISTINCT ON (b) b FROM (SELECT tick() AS b FROM (VALUES (1)) t(k)) s ORDER BY b", Ok(("1", 1))),
        ("SELECT DISTINCT ON (k) tick() AS r, k FROM (VALUES (1)) t(k) ORDER BY k", Ok(("1", 1))),
        // Each key and selected value would sort with calls of its own.
        ("SELECT DISTINCT ON (k) k AS r FROM (VALUES (1)) t(k) ORDER BY k, tick()", Err(DISTINCT_ON_SORT)),
        ("SELECT DISTINCT ON (k) v AS r FROM (VALUES (1, 2)) t(k, v) ORDER BY k, tick()", Err(DISTINCT_ON_SORT)),
        ("SELECT DISTINCT ON (k) v AS r, (SELECT 42) FROM (VALUES (1, 2)) t(k, v) ORDER BY k, v", Ok(("2", 0))),
        ("SELECT DISTINCT ON (k) k AS r, v, v + 1 FROM (VALUES (1, 2)) t(k, v) ORDER BY k, tick()", Err(DISTINCT_ON_SORT)),
        ("SELECT DISTINCT ON (k) v AS r, k + v FROM (VALUES (1, 2)) t(k, v) ORDER BY k, 1 + abs(tick())", Err(DISTINCT_ON_SORT)),
        ("SELECT DISTINCT ON (k) v AS r, w FROM (VALUES (1, 2, 3)) t(k, v, w) ORDER BY k, (SELECT tick()), v", Err(DISTINCT_ON_SORT)),
        // These would be simplified to a constant.
        ("SELECT DISTINCT ON (k) v AS r FROM (VALUES (1, 2)) t(k, v) ORDER BY k, coalesce(tick() = 1, false) AND NOT coalesce(tick() = 1, false), v", Err(DISTINCT_ON_SORT)),
        ("SELECT DISTINCT ON (k) v AS r FROM (VALUES (1, 2)) t(k, v) ORDER BY k, coalesce(tick() = 1, false) OR NOT coalesce(tick() = 1, false), v", Err(DISTINCT_ON_SORT)),
        ("SELECT DISTINCT ON (k) v AS r FROM (VALUES (1, 1), (1, 2)) t(k, v) ORDER BY k, CASE WHEN (SELECT coalesce(tick() = 1, false) AND NOT coalesce(tick() = 1, false)) THEN -v ELSE v END", Err(DISTINCT_ON_SORT)),
        ("SELECT DISTINCT ON (k) v AS r FROM (VALUES (1, 1), (1, 2)) t(k, v) ORDER BY k, CASE WHEN (SELECT (SELECT coalesce(tick() = 1, false) AND NOT coalesce(tick() = 1, false))) THEN -v ELSE v END", Err(DISTINCT_ON_SORT)),
        ("SELECT (SELECT DISTINCT ON (k) v FROM (VALUES (1, 1), (1, 2)) t(k, v) ORDER BY k, (SELECT coalesce(tick() = 1, false) AND NOT coalesce(tick() = 1, false)), v) AS r", Err(DISTINCT_ON_SORT)),
        // The function is never called, and refused all the same.
        ("SELECT DISTINCT ON (k) v AS r FROM (VALUES (1, 2)) t(k, v) ORDER BY k, CASE WHEN false THEN tick() ELSE v END", Err(DISTINCT_ON_SORT)),
        ("SELECT DISTINCT ON (k) v AS r, w FROM (SELECT *, tick() AS s FROM (VALUES (1, 2, 3)) t(k, v, w)) u ORDER BY k, s", Ok(("2", 1))),
        ("SELECT DISTINCT ON (k) tick() AS r, tick() AS s FROM (VALUES (1)) t(k)", Ok(("1", 2))),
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
        ("SELECT tick() = 1 AND 1 = ANY (SELECT max(v) FROM (VALUES (1)) t(v)) AS r", Ok(("true", 1))),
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

    // Simplification folds `A OR NOT A` without a call.
    ctx.sql("PREPARE p(BIGINT) AS SELECT 0 IN (SELECT value FROM (VALUES (0)) t(x), LATERAL range(x, $1)) AS hit")
        .await?;
    for (parameter, expected) in [
        (
            "(coalesce(tick() = 2, false) OR NOT coalesce(tick() = 2, false))::bigint",
            None,
        ),
        ("(SELECT tick())", None),
        ("0", Some("false")),
        ("(1 = 1 OR NOT 1 = 1)::bigint", Some("true")),
    ] {
        CALLS.store(0, Ordering::SeqCst);
        match (ctx.sql(&format!("EXECUTE p({parameter})")).await, expected) {
            (Ok(frame), Some(expected)) => {
                let batches = frame.collect().await?;
                let rows = batches.iter().find(|b| b.num_rows() > 0).expect("a row");
                assert_eq!(array_value_to_string(rows.column(0), 0)?, expected);
            }
            (Err(error), None) => {
                let error = error.to_string();
                assert!(error.contains("calls a volatile function"), "{error}");
            }
            (result, _) => panic!("EXECUTE p({parameter}): {result:?}"),
        }
        assert_eq!(CALLS.load(Ordering::SeqCst), 0);
    }

    // A lambda parameter is not the alias of the same name.
    for clause in [
        "HAVING array_any_match([1, 2], x -> x = 1) IN (SELECT true)",
        "QUALIFY count(*) OVER () = 1 AND array_any_match([1, 2], x -> x = 1)",
    ] {
        ctx.sql("SET datafusion.sql_parser.dialect = 'duckdb'")
            .await?
            .collect()
            .await?;
        CALLS.store(0, Ordering::SeqCst);
        let batches = ctx
            .sql(&format!("SELECT (SELECT tick()) AS x, count(*) AS n FROM (VALUES (1)) t(k) {clause}"))
            .await?
            .collect()
            .await?;
        assert_batches_eq!(
            [
                "+---+---+",
                "| x | n |",
                "+---+---+",
                "| 1 | 1 |",
                "+---+---+"
            ],
            &batches
        );
        assert_eq!(CALLS.load(Ordering::SeqCst), 1);
    }

    // The expression API builds the same list.
    let tick = Arc::new(ctx.sql("SELECT tick()").await?.into_unoptimized_plan());
    let one = Arc::new(ctx.sql("SELECT 1").await?.into_unoptimized_plan());
    let in_list = lit(1_i64).in_list(vec![scalar_subquery(Arc::clone(&tick))], false);
    let error = ctx
        .read_empty()?
        .aggregate(vec![], vec![bool_and(in_list).alias("r")])?
        .collect()
        .await
        .expect_err("an aggregate has no plan for IN over a subquery");
    assert!(
        error
            .to_string()
            .contains("Physical plan does not support logical expression InSubquery"),
        "{error}"
    );
    let call = ctx.state().udf("tick")?.call(vec![]);
    CALLS.store(0, Ordering::SeqCst);
    let batches = ctx
        .read_empty()?
        .select(vec![
            lit(1_i64)
                .in_list(vec![scalar_subquery(tick)], false)
                .alias("r"),
        ])?
        .collect()
        .await?;
    assert_batches_eq!(
        ["+------+", "| r    |", "+------+", "| true |", "+------+"],
        &batches
    );
    assert_eq!(CALLS.load(Ordering::SeqCst), 1);
    CALLS.store(0, Ordering::SeqCst);
    let batches = ctx
        .read_empty()?
        .select(vec![
            call.in_list(vec![scalar_subquery(one)], false).alias("r"),
        ])?
        .collect()
        .await?;
    assert_batches_eq!(
        ["+------+", "| r    |", "+------+", "| true |", "+------+"],
        &batches
    );
    assert_eq!(CALLS.load(Ordering::SeqCst), 1);
    Ok(())
}

/// The plan of `IN` and `NOT IN` does not copy a side with a volatile function, and a plan
/// that would copy one is refused. So in these queries the function gets each input row of
/// its side one time. A left side without a column can get a call per subquery row instead.
#[tokio::test]
async fn in_reads_a_volatile_subquery_once() -> Result<()> {
    let ctx = SessionContext::new();
    let rows_seen = Arc::new(AtomicI64::new(0));
    let counter = Arc::clone(&rows_seen);
    // Returns its argument, so the rows of each query follow from the tables.
    ctx.register_udf(create_udf(
        "pass",
        vec![DataType::Boolean],
        DataType::Boolean,
        Volatility::Volatile,
        Arc::new(move |args| {
            let rows = match &args[0] {
                ColumnarValue::Array(array) => array.len(),
                ColumnarValue::Scalar(_) => 1,
            };
            counter.fetch_add(rows as i64, Ordering::SeqCst);
            Ok(args[0].clone())
        }),
    ));
    for table in [
        "CREATE TABLE o(id BIGINT, g BIGINT, k BIGINT) AS VALUES
         (1, 1, 10), (2, 1, 20), (3, 2, 10), (4, 2, NULL), (5, 3, 10)",
        // `pass` keeps 10, 30 for group 1 and NULL, 30 for group 2. Group 3 is empty.
        "CREATE TABLE s(h BIGINT, v BIGINT, keep BOOLEAN) AS VALUES
         (1, 10, true), (1, 20, false), (1, 30, true), (2, NULL, true), (2, 30, true)",
        "CREATE TABLE no_nulls(v BIGINT, keep BOOLEAN) AS VALUES (10, true), (20, false), (30, true)",
    ] {
        ctx.sql(table).await?.collect().await?;
    }

    const ALL: &str = "SELECT v FROM s WHERE pass(keep)";
    const GROUP: &str = "SELECT v FROM s WHERE h = g AND pass(keep)";
    const NO_NULLS: &str = "SELECT v FROM no_nulls WHERE pass(keep)";
    const NONE: &str = "SELECT v FROM s WHERE pass(keep AND v < 0)";
    const TRUE: &str = "SELECT keep FROM s WHERE v = 10";
    const PAIRS: &str = "SELECT v FROM s WHERE pass(h > g + 10)";
    let filter =
        |predicate: String| format!("SELECT id FROM o WHERE {predicate} ORDER BY id");
    let value = |predicate: String| format!("SELECT {predicate} AS r FROM o ORDER BY id");
    for (query, expected, input_rows) in [
        (filter(format!("k IN ({ALL})")), "1 3 5", 5),
        // The subquery has a NULL, so no row is known not to be in it.
        (filter(format!("k NOT IN ({ALL})")), "", 5),
        (filter(format!("k NOT IN ({NO_NULLS})")), "2", 3),
        // Nothing is in an empty subquery, a NULL included.
        (filter(format!("k NOT IN ({NONE})")), "1 2 3 4 5", 5),
        (filter(format!("k IN ({GROUP})")), "1", 5),
        (filter(format!("k NOT IN ({GROUP})")), "2 5", 5),
        (filter(format!("k IN ({ALL}) OR id = 2")), "1 2 3 5", 5),
        (
            value(format!("k IN ({ALL})")),
            "true NULL true NULL true",
            5,
        ),
        (
            value(format!("k NOT IN ({ALL})")),
            "false NULL false NULL false",
            5,
        ),
        (
            value(format!("k NOT IN ({NO_NULLS})")),
            "false true false NULL false",
            3,
        ),
        (
            value(format!("k IN ({GROUP})")),
            "true false NULL NULL false",
            5,
        ),
        (
            value(format!("k NOT IN ({GROUP})")),
            "false true NULL NULL true",
            5,
        ),
        (
            value(format!("CASE WHEN k IN ({GROUP}) THEN 1 ELSE 0 END")),
            "1 0 0 0 0",
            5,
        ),
        // Two subqueries are two reads.
        (
            value(format!("k IN ({ALL}) OR k IN ({NO_NULLS})")),
            "true NULL true NULL true",
            8,
        ),
        // The same text twice is two reads too.
        (
            value(format!("k IN ({ALL}) AS a, k IN ({ALL})")),
            "true NULL true NULL true",
            10,
        ),
        // On the left side the function gets each row of `o`. `v = 10` is one row, `true`.
        (filter(format!("pass(id < 3) IN ({TRUE})")), "1 2", 5),
        (filter(format!("pass(k > 10) NOT IN ({TRUE})")), "1 3 5", 5),
        (
            filter(format!("pass(id < 3) IN ({TRUE} AND h = g)")),
            "1 2",
            5,
        ),
        (
            filter(format!("pass(id < 3) IN ({TRUE}) OR id = 4")),
            "1 2 4",
            5,
        ),
        (
            filter(format!(
                "pass(id < 3) IN (CASE WHEN true THEN ({TRUE}) END)"
            )),
            "1 2",
            5,
        ),
        (
            value(format!("pass(k > 10) IN ({TRUE})")),
            "false true false NULL false",
            5,
        ),
        (
            value(format!("pass(k > 10) NOT IN ({TRUE})")),
            "true false true NULL true",
            5,
        ),
        // The function gets pairs of rows, and keeps none: 4 with equal keys and 9 with a
        // NULL key. The pair with two NULL keys counts once.
        (filter(format!("k NOT IN ({PAIRS})")), "1 2 3 4 5", 13),
        (
            value(format!("k NOT IN ({PAIRS})")),
            "true true true true true",
            13,
        ),
    ] {
        let copies = query.matches("pass(").count();
        let frame = ctx.sql(&query).await?;
        let plan = frame
            .clone()
            .into_optimized_plan()?
            .display_indent()
            .to_string();
        assert_eq!(plan.matches("pass(").count(), copies, "{query}\n{plan}");

        rows_seen.store(0, Ordering::SeqCst);
        let mut values = vec![];
        for batch in frame.collect().await? {
            for row in 0..batch.num_rows() {
                values.push(if batch.column(0).is_null(row) {
                    "NULL".to_string()
                } else {
                    array_value_to_string(batch.column(0), row)?
                });
            }
        }
        assert_eq!(values.join(" "), expected, "{query}");
        assert_eq!(rows_seen.load(Ordering::SeqCst), input_rows, "{query}");
    }

    // A hash join cannot use this type as its key, so the plan has three joins with the
    // subquery.
    let ree = |column: &str| {
        format!(
            "arrow_cast({column}, 'RunEndEncoded(\"run_ends\": non-null Int32, \"values\": Int64)')"
        )
    };
    let in_group = |from: &str| {
        format!(
            "{} NOT IN (SELECT {} FROM {from} WHERE h = g",
            ree("k"),
            ree("v")
        )
    };
    for query in [
        filter(format!("{} AND pass(keep))", in_group("s"))),
        value(format!("{} AND pass(keep))", in_group("s"))),
        // The left side.
        value(format!(
            "{} IN (SELECT {} FROM s WHERE h = g)",
            ree("CASE WHEN pass(id < 3) THEN k END"),
            ree("v")
        )),
    ] {
        let error = ctx.sql(&query).await?.collect().await.expect_err("refused");
        assert!(
            error.to_string().contains(
                "IN with a volatile function on either side, where the comparison cannot use a hash join, so a side would be evaluated more than once"
            ),
            "{query}: {error}"
        );
    }
    // What the errors say to write.
    ctx.sql("SET datafusion.sql_parser.dialect = 'postgres'")
        .await?
        .collect()
        .await?;
    for (query, expected, input_rows) in [
        (
            format!(
                "WITH m AS MATERIALIZED (SELECT * FROM s WHERE pass(keep)) {}",
                filter(format!("{})", in_group("m")))
            ),
            ["+----+", "| id |", "+----+", "| 2  |", "| 5  |", "+----+"],
            5,
        ),
        (
            "WITH m AS MATERIALIZED (SELECT id, pass(id < 3) AS x FROM o)
             SELECT id FROM m WHERE x IN (SELECT keep FROM s WHERE v = 10) ORDER BY id"
                .to_string(),
            ["+----+", "| id |", "+----+", "| 1  |", "| 2  |", "+----+"],
            5,
        ),
    ] {
        rows_seen.store(0, Ordering::SeqCst);
        let batches = ctx.sql(&query).await?.collect().await?;
        assert_batches_eq!(expected, &batches);
        assert_eq!(rows_seen.load(Ordering::SeqCst), input_rows, "{query}");
    }
    Ok(())
}

/// A volatile filter of a correlated `NOT IN` gets each pair of rows at most once, also when
/// one scope holds enough pairs for the join to look its rows up in groups.
#[tokio::test]
async fn not_in_gives_a_volatile_filter_each_pair_once() -> Result<()> {
    let config = SessionConfig::new()
        .with_target_partitions(1)
        .with_batch_size(25);
    let ctx = SessionContext::new_with_config(config);
    let calls = Arc::new(Mutex::new(HashMap::<(i64, i64), usize>::new()));
    let log = Arc::clone(&calls);
    // True for an outer id above 1000. For another one it is false, and true when the same
    // pair comes again.
    ctx.register_udf(create_udf(
        "again",
        vec![DataType::Int64, DataType::Int64],
        DataType::Boolean,
        Volatility::Volatile,
        Arc::new(move |args| {
            let args = ColumnarValue::values_to_arrays(args)?;
            let outer = args[0].as_primitive::<Int64Type>();
            let inner = args[1].as_primitive::<Int64Type>();
            let mut log = log.lock().unwrap();
            let passes: BooleanArray = outer
                .values()
                .iter()
                .zip(inner.values())
                .map(|(outer, inner)| {
                    let calls = log.entry((*outer, *inner)).or_default();
                    *calls += 1;
                    Some(*outer > 1000 || *calls > 1)
                })
                .collect();
            Ok(ColumnarValue::Array(Arc::new(passes)))
        }),
    ));
    for table in [
        // The rows without a scope make this table the larger one, so it is the probe side.
        "CREATE TABLE few(id BIGINT, k BIGINT, g BIGINT) AS
         SELECT * FROM (VALUES (1, 10, 1), (2, 20, 1), (3, 30, 1), (4, NULL, 1)) t(id, k, g)
         UNION ALL SELECT value AS id, value AS k, NULL AS g FROM range(101, 301)",
        "CREATE TABLE many(id BIGINT, k BIGINT, g BIGINT) AS
         SELECT CASE WHEN value % 4 = 0 THEN value ELSE value + 1000 END AS id, value AS k, 1 AS g
         FROM range(1, 41)",
        "CREATE TABLE s26(id BIGINT, v BIGINT, h BIGINT) AS
         SELECT value AS id, NULL AS v, 1 AS h FROM range(1, 27)",
        "CREATE TABLE s100(id BIGINT, v BIGINT, h BIGINT) AS
         SELECT value AS id, NULL AS v, 1 AS h FROM range(1, 101)",
    ] {
        ctx.sql(table).await?.collect().await?;
    }
    // No pair of these outer ids passes, so nothing is in their subquery. The ids from 101
    // have no scope.
    let few: Vec<i64> = (1..=4).chain(101..301).collect();
    let many: Vec<i64> = (4..=40).step_by(4).collect();
    for (outer, inner, join, expected) in [
        ("few", "s26", "join_type=RightAnti", few),
        ("many", "s100", "join_type=LeftAnti", many),
    ] {
        calls.lock().unwrap().clear();
        let frame = ctx
            .sql(&format!(
                "SELECT id FROM {outer} o WHERE k NOT IN
                 (SELECT v FROM {inner} s WHERE h = g AND again(o.id, s.id))"
            ))
            .await?;
        let plan = frame.clone().create_physical_plan().await?;
        let plan = displayable(plan.as_ref()).indent(false).to_string();
        assert!(plan.contains(join), "{plan}");
        let mut ids = vec![];
        for batch in frame.collect().await? {
            ids.extend_from_slice(batch.column(0).as_primitive::<Int64Type>().values());
        }
        ids.sort_unstable();
        assert_eq!(ids, expected, "{join}");
        let calls = calls.lock().unwrap();
        // Each of these ids with a scope needs all its pairs.
        for id in expected.iter().filter(|id| **id <= 100) {
            let pairs = calls.keys().filter(|(outer, _)| outer == id).count();
            assert_eq!(pairs, if outer == "few" { 26 } else { 100 }, "{join}");
        }
        assert!(calls.values().all(|calls| *calls == 1), "{join}");
    }
    Ok(())
}

/// Two calls of a volatile function are two values. So a condition on one call in the
/// subquery does not show that the value of another call, which `NOT IN` compares, is not NULL.
#[tokio::test]
async fn not_in_keeps_the_null_of_a_volatile_value() -> Result<()> {
    let ctx = SessionContext::new();
    let calls = Arc::new(AtomicI64::new(0));
    let counter = Arc::clone(&calls);
    // NULL for the first row it gets, and 1 after it.
    ctx.register_udf(create_udf(
        "null_first",
        vec![DataType::Int64],
        DataType::Int64,
        Volatility::Volatile,
        Arc::new(move |args| {
            let rows = ColumnarValue::values_to_arrays(args)?[0].len();
            let values: Int64Array = (0..rows)
                .map(|_| (counter.fetch_add(1, Ordering::SeqCst) > 0).then_some(1))
                .collect();
            Ok(ColumnarValue::Array(Arc::new(values)))
        }),
    ));
    for table in [
        "CREATE TABLE o(id BIGINT) AS VALUES (7)",
        "CREATE TABLE s(v BIGINT NOT NULL, y BIGINT) AS VALUES (1, 0), (1, -1)",
        "CREATE TABLE one(y BIGINT) AS VALUES (1)",
    ] {
        ctx.sql(table).await?.collect().await?;
    }
    // The join gets the compared value first, so that one is NULL, and the calls in the
    // condition give 1. Where the condition is true, the subquery has rows and the comparison
    // is NULL. Where it is false, the subquery is empty and `NOT IN` is true.
    for (query, kept, rows) in [
        (
            "SELECT id FROM o WHERE null_first(id) NOT IN
             (SELECT v FROM s WHERE null_first(o.id) > y)",
            0,
            3,
        ),
        (
            "SELECT id FROM o WHERE id NOT IN
             (SELECT null_first(y) FROM s WHERE y = 0 AND null_first(y) < o.id)",
            0,
            2,
        ),
        // The condition has the same text as the comparison.
        (
            "SELECT id FROM o WHERE null_first(id) NOT IN
             (SELECT y FROM one WHERE null_first(o.id) = y)",
            0,
            2,
        ),
        (
            "SELECT id FROM o WHERE null_first(id) NOT IN
             (SELECT y FROM s WHERE null_first(o.id) = y)",
            1,
            2,
        ),
        (
            "SELECT id FROM o WHERE id NOT IN
             (SELECT null_first(y) FROM s WHERE null_first(y) = o.id)",
            1,
            4,
        ),
    ] {
        calls.store(0, Ordering::SeqCst);
        let batches = ctx.sql(query).await?.collect().await?;
        let ids: usize = batches.iter().map(|batch| batch.num_rows()).sum();
        assert_eq!(ids, kept, "{query}");
        assert_eq!(calls.load(Ordering::SeqCst), rows, "{query}");
    }
    Ok(())
}
