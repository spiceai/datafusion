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
use datafusion::logical_expr::expr::{HigherOrderFunction, WindowFunction};
use datafusion::logical_expr::{
    ColumnarValue, Expr, HigherOrderFunctionArgs, HigherOrderReturnFieldArgs,
    HigherOrderSignature, HigherOrderUDF, HigherOrderUDFImpl, LambdaParametersProgress,
    PartitionEvaluator, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, ValueOrLambda, Volatility, col, create_udaf, create_udf, create_udwf,
};
use datafusion::prelude::SessionContext;
use datafusion_functions_aggregate::average::AvgAccumulator;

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

/// Each occurrence of a volatile subquery is an evaluation of its own.
#[tokio::test]
async fn set_comparison_evaluates_each_volatile_subquery() -> Result<()> {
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

    const LEFT: &str = "ANY or ALL with a volatile function on the left side";
    const NULLABLE: &str =
        "ANY or ALL over a subquery with a volatile function and values that can be NULL";
    const CORRELATED: &str =
        "ANY or ALL over a correlated aggregate with a volatile function";
    let aggregate = "(SELECT max(tick()) FROM (VALUES (1)) t(v))";
    for (query, expected) in [
        ("SELECT (SELECT tick()) = ANY (SELECT tick()) AS r".to_string(), Err(LEFT)),
        ("SELECT (SELECT tick()) <> ALL (SELECT tick()) AS r".to_string(), Err(LEFT)),
        (format!("SELECT {aggregate} = ANY {aggregate} AS r"), Err(LEFT)),
        // The planner would take the two left sides for one value.
        (
            "SELECT (SELECT tick()) = ANY (SELECT 1) AS a, (SELECT tick()) = ANY (SELECT 1) AS b"
                .to_string(),
            Err(LEFT),
        ),
        (
            "SELECT (SELECT tick()) = ANY (SELECT count(*) FROM (VALUES (1)) t(v) HAVING count(*) > 0) AS r"
                .to_string(),
            Err(LEFT),
        ),
        ("SELECT 1 = ANY (SELECT nullable_tick()) AS r".to_string(), Err(NULLABLE)),
        (format!("SELECT 1 = ANY {aggregate} AS r"), Err(NULLABLE)),
        (
            "SELECT 1 = ANY (SELECT count(*) FROM (VALUES (1)) i(k) WHERE i.k = o.k AND tick() > 0) AS r
             FROM (VALUES (1), (2)) o(k)"
                .to_string(),
            Err(CORRELATED),
        ),
        // One call for each column, so one of them compares with 1.
        (
            "SELECT count(*) AS r FROM (VALUES (1)) o(k)
             WHERE (1 = ANY (SELECT tick())) <> (1 = ANY (SELECT tick()))"
                .to_string(),
            Ok(("1", 2)),
        ),
        (
            "SELECT count(*) AS r FROM (VALUES (1)) o(k)
             WHERE (1 <> ALL (SELECT tick())) <> (1 <> ALL (SELECT tick()))"
                .to_string(),
            Ok(("1", 2)),
        ),
        // A volatile left side is one comparison with the constant.
        (
            "SELECT CAST(tick() = ANY (SELECT 1) AS INT) + CAST(tick() = ANY (SELECT 1) AS INT) AS r"
                .to_string(),
            Ok(("1", 2)),
        ),
    ] {
        CALLS.store(0, Ordering::SeqCst);
        let result = match ctx.sql(&query).await {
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
    Ok(())
}
