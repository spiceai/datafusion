// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::{
    Arc,
    atomic::{AtomicI64, Ordering},
};

use datafusion::arrow::array::{ArrayRef, AsArray};
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, Int64Type};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::common::test_util::batches_to_string;
use datafusion::common::{Result, ScalarValue, assert_batches_eq};
use datafusion::execution::registry::FunctionRegistry;
use datafusion::logical_expr::expr::{HigherOrderFunction, WindowFunction};
use datafusion::logical_expr::{
    ColumnarValue, Expr, HigherOrderFunctionArgs, HigherOrderReturnFieldArgs,
    HigherOrderSignature, HigherOrderUDF, HigherOrderUDFImpl, LambdaParametersProgress,
    PartitionEvaluator, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, ValueOrLambda, Volatility, col, create_udaf, create_udf, create_udwf, lit,
    scalar_subquery,
};
use datafusion::prelude::SessionContext;
use datafusion_functions_aggregate::average::AvgAccumulator;
use datafusion_functions_aggregate::expr_fn::bool_and;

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

    let ctx = SessionContext::new();
    for nullable in [false, true] {
        ctx.register_udf(ScalarUDF::from(Tick {
            signature: Signature::exact(vec![], Volatility::Volatile),
            nullable,
        }));
    }

    // Any plan of these can call `tick` more than once, or share one call between two
    // comparisons. So no result is known to be the one SQL asks for.
    const SUBQUERY: &str = "ANY, ALL or IN over a subquery with a volatile function";
    const ARRAY: &str = "ANY or ALL over an array with a volatile function";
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
        // These forms over an array write one side more than once.
        ("SELECT tick() = ALL (ARRAY[1]) AS r", Err(ARRAY)),
        ("SELECT tick() <> ANY (ARRAY[1]) AS r", Err(ARRAY)),
        ("SELECT 1 < ANY (ARRAY[tick()]) AS r", Err(ARRAY)),
        ("SELECT (SELECT tick()) <> ALL (ARRAY[1]) AS r", Err(ARRAY)),
        // Accepted: one call for each `tick`.
        ("SELECT tick() = ANY (ARRAY[1]) AS r", Ok(("true", 1))),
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
        match (result, expected) {
            (Ok(batches), Ok((value, count))) => {
                let rows: Vec<_> = batches.iter().filter(|b| b.num_rows() > 0).collect();
                assert_eq!(rows.len(), 1, "{query}");
                let actual = array_value_to_string(rows[0].column(0), 0)?;
                assert_eq!(actual, value, "{query}");
                assert_eq!(CALLS.load(Ordering::SeqCst), count, "{query}");
            }
            (Err(error), Err(reason)) => {
                assert!(error.to_string().contains(reason), "{query}: {error}");
            }
            (actual, _) => panic!("{query}: {actual:?}"),
        }
    }

    // A list of one scalar subquery is one comparison. As an `IN (subquery)`, which the
    // simplifier makes of other such lists, it would be refused.
    let one = Arc::new(ctx.sql("SELECT 1").await?.into_unoptimized_plan());
    let tick = Arc::new(ctx.sql("SELECT tick()").await?.into_unoptimized_plan());
    let call = ctx.state().udf("tick")?.call(vec![]);
    for (needle, item) in [(call, one), (lit(1_i64), tick)] {
        CALLS.store(0, Ordering::SeqCst);
        let in_list = needle.in_list(vec![scalar_subquery(item)], false);
        let batches = ctx
            .read_empty()?
            .aggregate(vec![], vec![bool_and(in_list).alias("r")])?
            .collect()
            .await?;
        assert_batches_eq!(
            ["+------+", "| r    |", "+------+", "| true |", "+------+"],
            &batches
        );
        assert_eq!(CALLS.load(Ordering::SeqCst), 1);
    }
    Ok(())
}
