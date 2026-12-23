// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::logical_plan::consumer::{
    SubstraitConsumer, from_substrait_func_args, from_substrait_type_without_names,
};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::Result;
use datafusion::common::{
    DFSchema, DataFusionError, ScalarValue, not_impl_err, plan_err, substrait_err,
};
use datafusion::execution::FunctionRegistry;
use datafusion::logical_expr::{
    Between, BinaryExpr, Cast, Expr, Like, Operator, expr, lit,
};
use std::vec::Drain;
use substrait::proto::expression::ScalarFunction;
use substrait::proto::function_argument::ArgType;

pub async fn from_scalar_function(
    consumer: &impl SubstraitConsumer,
    f: &ScalarFunction,
    input_schema: &DFSchema,
) -> Result<Expr> {
    let Some(fn_signature) = consumer
        .get_extensions()
        .functions
        .get(&f.function_reference)
    else {
        return plan_err!(
            "Scalar function not found: function reference = {:?}",
            f.function_reference
        );
    };

    let fn_name = substrait_fun_name(fn_signature);

    // Substrait `extract` takes its component (`YEAR`, `MONTH`, …) and an
    // optional `ONE`/`ZERO` indexing option as enum arguments and declares an
    // i64 result; DataFusion's `date_part` takes a field name, is 1-based for
    // the calendar fields and returns Int32, so it is translated field by
    // field rather than by name. A UDF registered under the exact name
    // `extract` wins, keeping the exact-name-first order every other function
    // gets.
    if fn_name == "extract" && consumer.get_function_registry().udf(fn_name).is_err() {
        return from_substrait_extract(consumer, f, input_schema).await;
    }

    let args = from_substrait_func_args(consumer, &f.arguments, input_schema).await?;

    let higher_order_func = consumer
        .get_function_registry()
        .higher_order_function(fn_name)
        .or_else(|e| {
            if let Some(alt_name) = substrait_to_df_name(fn_name) {
                consumer
                    .get_function_registry()
                    .higher_order_function(alt_name)
                    .or(Err(e))
            } else {
                Err(e)
            }
        });

    let udf_func = consumer.get_function_registry().udf(fn_name).or_else(|e| {
        if let Some(alt_name) = substrait_to_df_name(fn_name) {
            consumer.get_function_registry().udf(alt_name).or(Err(e))
        } else {
            Err(e)
        }
    });

    // try to first match the requested function into registered higher-order functions, then udfs, built-in ops
    // and finally built-in expressions
    if let Ok(func) = higher_order_func {
        Ok(Expr::HigherOrderFunction(expr::HigherOrderFunction::new(
            func.to_owned(),
            args,
        )))
    } else if let Ok(func) = udf_func {
        Ok(Expr::ScalarFunction(expr::ScalarFunction::new_udf(
            func.to_owned(),
            args,
        )))
    } else if let Some(op) = name_to_op(fn_name) {
        if args.len() < 2 {
            return not_impl_err!(
                "Expect at least two arguments for binary operator {op:?}, the provided number of operators is {:?}",
                f.arguments.len()
            );
        }
        // In those cases we build a balanced tree of BinaryExprs
        arg_list_to_binary_op_tree(op, args)
    } else if let Some(builder) = BuiltinExprBuilder::try_from_name(fn_name) {
        builder.build(consumer, f, args)
    } else {
        not_impl_err!("Unsupported function name: {fn_name:?}")
    }
}

pub fn substrait_fun_name(name: &str) -> &str {
    (match name.rsplit_once(':') {
        // Since 0.32.0, Substrait requires the function names to be in a compound format
        // https://substrait.io/extensions/#function-signature-compound-names
        // for example, `add:i8_i8`.
        // On the consumer side, we don't really care about the signature though, just the name.
        Some((name, _)) => name,
        None => name,
    }) as _
}

pub fn name_to_op(name: &str) -> Option<Operator> {
    match name {
        "equal" => Some(Operator::Eq),
        "not_equal" => Some(Operator::NotEq),
        "lt" => Some(Operator::Lt),
        "lte" => Some(Operator::LtEq),
        "gt" => Some(Operator::Gt),
        "gte" => Some(Operator::GtEq),
        "add" => Some(Operator::Plus),
        "subtract" => Some(Operator::Minus),
        "multiply" => Some(Operator::Multiply),
        "divide" => Some(Operator::Divide),
        "mod" => Some(Operator::Modulo),
        "modulus" => Some(Operator::Modulo),
        "and" => Some(Operator::And),
        "or" => Some(Operator::Or),
        "is_distinct_from" => Some(Operator::IsDistinctFrom),
        "is_not_distinct_from" => Some(Operator::IsNotDistinctFrom),
        "regex_match" => Some(Operator::RegexMatch),
        "regex_imatch" => Some(Operator::RegexIMatch),
        "regex_not_match" => Some(Operator::RegexNotMatch),
        "regex_not_imatch" => Some(Operator::RegexNotIMatch),
        "bitwise_and" => Some(Operator::BitwiseAnd),
        "bitwise_or" => Some(Operator::BitwiseOr),
        "str_concat" => Some(Operator::StringConcat),
        "at_arrow" => Some(Operator::AtArrow),
        "arrow_at" => Some(Operator::ArrowAt),
        "bitwise_xor" => Some(Operator::BitwiseXor),
        "bitwise_shift_right" => Some(Operator::BitwiseShiftRight),
        "bitwise_shift_left" => Some(Operator::BitwiseShiftLeft),
        _ => None,
    }
}

pub fn substrait_to_df_name(name: &str) -> Option<&str> {
    match name {
        "is_nan" => Some("isnan"),
        _ => None,
    }
}

/// Translate Substrait `extract` (`functions_datetime.yaml`) to DataFusion
/// `date_part`, cast to the plan's declared output type (i64 unless the plan
/// says otherwise).
///
/// Only components whose `date_part` field has the same definition are
/// mapped, with the `ONE`/`ZERO` indexing option applied as an offset from
/// `date_part`'s own base. Everything else is `NotImplemented` rather than a
/// differently defined number: the week-of-year variants DataFusion does not
/// compute, `US_YEAR`, `UNIX_TIME`, `TIMEZONE_OFFSET`, the sub-second
/// components (`date_part` counts those from the start of the minute,
/// Substrait from the previous whole unit) and the timezone-argument forms.
async fn from_substrait_extract(
    consumer: &impl SubstraitConsumer,
    f: &ScalarFunction,
    input_schema: &DFSchema,
) -> Result<Expr> {
    let mut options: Vec<&str> = Vec::new();
    let mut values: Vec<Expr> = Vec::new();
    for arg in &f.arguments {
        match &arg.arg_type {
            Some(ArgType::Enum(option)) => options.push(option.as_str()),
            Some(ArgType::Value(e)) => {
                values.push(consumer.consume_expression(e, input_schema).await?);
            }
            Some(ArgType::Type(_)) | None => {
                return substrait_err!("Unexpected extract argument {arg:?}");
            }
        }
    }
    let Some((component, indexing)) = options.split_first() else {
        return substrait_err!("extract requires a component enum argument");
    };
    // The `date_part` field, and the offset from its base to the requested
    // indexing.
    let (field, offset) = match (*component, indexing) {
        ("YEAR", []) => ("year", 0),
        ("ISO_YEAR", []) => ("isoyear", 0),
        ("HOUR", []) => ("hour", 0),
        ("MINUTE", []) => ("minute", 0),
        ("SECOND", []) => ("second", 0),
        // 1-based in `date_part`
        ("QUARTER", [indexing]) => ("quarter", indexing_offset(indexing, 1)?),
        ("MONTH", [indexing]) => ("month", indexing_offset(indexing, 1)?),
        ("DAY", [indexing]) => ("day", indexing_offset(indexing, 1)?),
        ("DAY_OF_YEAR", [indexing]) => ("doy", indexing_offset(indexing, 1)?),
        ("ISO_WEEK", [indexing]) => ("week", indexing_offset(indexing, 1)?),
        ("MONDAY_DAY_OF_WEEK", [indexing]) => ("isodow", indexing_offset(indexing, 1)?),
        // 0-based in `date_part` (Sunday = 0)
        ("SUNDAY_DAY_OF_WEEK", [indexing]) => ("dow", indexing_offset(indexing, 0)?),
        _ => {
            return not_impl_err!(
                "Substrait extract component {component} with indexing {indexing:?} is not supported"
            );
        }
    };
    if values.len() != 1 {
        return not_impl_err!(
            "Substrait extract with {} value arguments is not supported (timezone forms are not translated)",
            values.len()
        );
    }
    let value = values.swap_remove(0);

    let date_part = consumer.get_function_registry().udf("date_part")?;
    let expr = Expr::ScalarFunction(expr::ScalarFunction::new_udf(
        date_part,
        vec![lit(field), value],
    ));
    let expr = match offset {
        0 => expr,
        offset if offset > 0 => Expr::BinaryExpr(BinaryExpr::new(
            Box::new(expr),
            Operator::Plus,
            Box::new(lit(offset)),
        )),
        offset => Expr::BinaryExpr(BinaryExpr::new(
            Box::new(expr),
            Operator::Minus,
            Box::new(lit(-offset)),
        )),
    };

    // The plan's declared output type; the Substrait datetime `extract`
    // returns i64, and `date_part` already returns Int32.
    let target_type = match f.output_type.as_ref() {
        Some(output_type) => from_substrait_type_without_names(consumer, output_type)?,
        None => DataType::Int64,
    };
    if target_type == DataType::Int32 {
        Ok(expr)
    } else {
        Ok(Expr::Cast(Cast::new(Box::new(expr), target_type)))
    }
}

/// Offset added to a `date_part` result whose lowest value is `base` so that
/// it starts at the requested Substrait `indexing` option.
fn indexing_offset(indexing: &str, base: i32) -> Result<i32> {
    match indexing {
        "ONE" => Ok(1 - base),
        "ZERO" => Ok(-base),
        other => substrait_err!("Unsupported extract indexing option {other}"),
    }
}

/// Build a balanced tree of binary operations from a binary operator and a list of arguments.
///
/// For example, `OR` `(a, b, c, d, e)` will be converted to: `OR(OR(a, OR(b, c)), OR(d, e))`.
///
/// `args` must not be empty.
fn arg_list_to_binary_op_tree(op: Operator, mut args: Vec<Expr>) -> Result<Expr> {
    let n_args = args.len();
    let mut drained_args = args.drain(..);
    arg_list_to_binary_op_tree_inner(op, &mut drained_args, n_args)
}

/// Helper function for [`arg_list_to_binary_op_tree`] implementation
///
/// `take_len` represents the number of elements to take from `args` before returning.
/// We use `take_len` to avoid recursively building a `Take<Take<Take<...>>>` type.
fn arg_list_to_binary_op_tree_inner(
    op: Operator,
    args: &mut Drain<Expr>,
    take_len: usize,
) -> Result<Expr> {
    if take_len == 1 {
        return args.next().ok_or_else(|| {
            DataFusionError::Substrait(
                "Expected one more available element in iterator, found none".to_string(),
            )
        });
    } else if take_len == 0 {
        return substrait_err!("Cannot build binary operation tree with 0 arguments");
    }
    // Cut argument list in 2 balanced parts
    let left_take = take_len / 2;
    let right_take = take_len - left_take;
    let left = arg_list_to_binary_op_tree_inner(op, args, left_take)?;
    let right = arg_list_to_binary_op_tree_inner(op, args, right_take)?;
    Ok(Expr::BinaryExpr(BinaryExpr {
        left: Box::new(left),
        op,
        right: Box::new(right),
    }))
}

/// Reads the `case_sensitivity` option of a `like` call.
///
/// Substrait says a consumer must use the first value it supports, and must
/// reject the call when it supports none of them.
fn case_insensitive_option(f: &ScalarFunction) -> Result<bool> {
    let Some(option) = f
        .options
        .iter()
        .find(|option| option.name.eq_ignore_ascii_case("case_sensitivity"))
    else {
        return Ok(false);
    };
    for preference in &option.preference {
        if preference.eq_ignore_ascii_case("CASE_SENSITIVE") {
            return Ok(false);
        }
        if preference.eq_ignore_ascii_case("CASE_INSENSITIVE") {
            return Ok(true);
        }
    }
    not_impl_err!(
        "Unsupported case_sensitivity for `like`: {:?}",
        option.preference
    )
}

/// Build [`Expr`] from its name and required inputs.
struct BuiltinExprBuilder {
    expr_name: String,
}

impl BuiltinExprBuilder {
    pub fn try_from_name(name: &str) -> Option<Self> {
        match name {
            "not" | "like" | "ilike" | "like_match" | "like_imatch"
            | "like_not_match" | "like_not_imatch" | "is_null" | "is_not_null"
            | "is_true" | "is_false" | "is_not_true" | "is_not_false" | "is_unknown"
            | "is_not_unknown" | "negative" | "negate" | "and_not" | "xor"
            | "between" | "logb" => Some(Self {
                expr_name: name.to_string(),
            }),
            _ => None,
        }
    }

    pub fn build(
        self,
        consumer: &impl SubstraitConsumer,
        f: &ScalarFunction,
        args: Vec<Expr>,
    ) -> Result<Expr> {
        match self.expr_name.as_str() {
            // `like` carries case sensitivity as an option. `ilike` is not a
            // Substrait function, but DataFusion used to emit it, so plans
            // written by an older version are still read.
            "like" => Self::build_like_expr(case_insensitive_option(f)?, false, f, args),
            "ilike" => Self::build_like_expr(true, false, f, args),
            "like_match" => Self::build_like_expr(false, false, f, args),
            "like_imatch" => Self::build_like_expr(true, false, f, args),
            "like_not_match" => Self::build_like_expr(false, true, f, args),
            "like_not_imatch" => Self::build_like_expr(true, true, f, args),
            "not" | "negative" | "negate" | "is_null" | "is_not_null" | "is_true"
            | "is_false" | "is_not_true" | "is_not_false" | "is_unknown"
            | "is_not_unknown" => Self::build_unary_expr(&self.expr_name, args),
            "and_not" | "xor" => Self::build_binary_expr(&self.expr_name, args),
            "between" => Self::build_between_expr(&self.expr_name, args),
            "logb" => Self::build_custom_handling_expr(consumer, &self.expr_name, args),
            _ => {
                not_impl_err!("Unsupported builtin expression: {}", self.expr_name)
            }
        }
    }

    fn build_unary_expr(fn_name: &str, args: Vec<Expr>) -> Result<Expr> {
        let Ok([arg]) = <[Expr; 1]>::try_from(args) else {
            return substrait_err!("Expected one argument for {fn_name} expr");
        };
        let arg = Box::new(arg);

        let expr = match fn_name {
            "not" => Expr::Not(arg),
            "negative" | "negate" => Expr::Negative(arg),
            "is_null" => Expr::IsNull(arg),
            "is_not_null" => Expr::IsNotNull(arg),
            "is_true" => Expr::IsTrue(arg),
            "is_false" => Expr::IsFalse(arg),
            "is_not_true" => Expr::IsNotTrue(arg),
            "is_not_false" => Expr::IsNotFalse(arg),
            "is_unknown" => Expr::IsUnknown(arg),
            "is_not_unknown" => Expr::IsNotUnknown(arg),
            _ => return not_impl_err!("Unsupported builtin expression: {}", fn_name),
        };

        Ok(expr)
    }

    fn build_like_expr(
        case_insensitive: bool,
        negated: bool,
        f: &ScalarFunction,
        args: Vec<Expr>,
    ) -> Result<Expr> {
        let fn_name = if case_insensitive { "ILIKE" } else { "LIKE" };
        if args.len() != 2 && args.len() != 3 {
            return substrait_err!("Expect two or three arguments for `{fn_name}` expr");
        }

        let mut args_iter = args.into_iter();
        let Some(expr) = args_iter.next() else {
            return substrait_err!("Missing first argument for {fn_name} expression");
        };
        let Some(pattern) = args_iter.next() else {
            return substrait_err!("Missing second argument for {fn_name} expression");
        };

        // Default case: escape character is Literal(Utf8(None))
        let escape_char = if f.arguments.len() == 3 {
            let Some(escape_char_expr) = args_iter.next() else {
                return substrait_err!("Missing third argument for {fn_name} expression");
            };

            match escape_char_expr {
                Expr::Literal(ScalarValue::Utf8(escape_char_string), _) => {
                    // Convert Option<String> to Option<char>
                    escape_char_string.and_then(|s| s.chars().next())
                }
                _ => {
                    return substrait_err!(
                        "Expect Utf8 literal for escape char, but found {escape_char_expr:?}"
                    );
                }
            }
        } else {
            None
        };

        Ok(Expr::Like(Like {
            negated,
            expr: Box::new(expr),
            pattern: Box::new(pattern),
            escape_char,
            case_insensitive,
        }))
    }

    fn build_binary_expr(fn_name: &str, args: Vec<Expr>) -> Result<Expr> {
        let Ok([a, b]) = <[Expr; 2]>::try_from(args) else {
            return substrait_err!("Expected two arguments for `{fn_name}` expr");
        };
        match fn_name {
            "and_not" => Ok(Self::build_and_not_expr(a, b)),
            "xor" => Ok(Self::build_xor_expr(a, b)),
            _ => not_impl_err!("Unsupported builtin expression: {}", fn_name),
        }
    }

    fn build_and_not_expr(a: Expr, b: Expr) -> Expr {
        a.and(Expr::Not(Box::new(b)))
    }

    fn build_xor_expr(a: Expr, b: Expr) -> Expr {
        let or_expr = a.clone().or(b.clone());
        let and_expr = a.and(b);
        Self::build_and_not_expr(or_expr, and_expr)
    }

    fn build_between_expr(fn_name: &str, args: Vec<Expr>) -> Result<Expr> {
        let Ok([expression, low, high]) = <[Expr; 3]>::try_from(args) else {
            return substrait_err!("Expected three arguments for `{fn_name}` expr");
        };

        Ok(Expr::Between(Between {
            expr: Box::new(expression),
            negated: false,
            low: Box::new(low),
            high: Box::new(high),
        }))
    }

    //This handles any functions that require custom handling
    fn build_custom_handling_expr(
        consumer: &impl SubstraitConsumer,
        fn_name: &str,
        args: Vec<Expr>,
    ) -> Result<Expr> {
        match fn_name {
            "logb" => Self::build_logb_expr(consumer, args),
            _ => not_impl_err!("Unsupported custom handled expression: {}", fn_name),
        }
    }

    fn build_logb_expr(
        consumer: &impl SubstraitConsumer,
        args: Vec<Expr>,
    ) -> Result<Expr> {
        if args.len() != 2 {
            return substrait_err!("Expect two arguments for logb function");
        }

        let mut args = args;
        args.swap(0, 1);

        //The equivalent of logb in DataFusion is the log function (which has its arguments in reverse order)
        if let Ok(func) = consumer.get_function_registry().udf("log") {
            Ok(Expr::ScalarFunction(expr::ScalarFunction::new_udf(
                func.to_owned(),
                args,
            )))
        } else {
            not_impl_err!("Unsupported function name: logb")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{arg_list_to_binary_op_tree, case_insensitive_option};
    use crate::extensions::Extensions;
    use crate::logical_plan::consumer::tests::TEST_SESSION_STATE;
    use crate::logical_plan::consumer::{DefaultSubstraitConsumer, SubstraitConsumer};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::{DFSchema, DataFusionError, Result, ScalarValue};
    use datafusion::logical_expr::{Expr, Operator};
    use insta::assert_snapshot;
    use substrait::proto::expression::literal::LiteralType;
    use substrait::proto::expression::{Literal, RexType, ScalarFunction};
    use substrait::proto::function_argument::ArgType;
    use substrait::proto::{Expression, FunctionArgument};

    /// Test that large argument lists for binary operations do not crash the consumer
    #[tokio::test]
    async fn test_binary_op_large_argument_list() -> Result<()> {
        // Build substrait extensions (we are using only one function)
        let mut extensions = Extensions::default();
        extensions.functions.insert(0, String::from("or:bool_bool"));
        // Build substrait consumer
        let consumer = DefaultSubstraitConsumer::new(&extensions, &TEST_SESSION_STATE);

        // Build arguments for the function call, this is basically an OR(true, true, ..., true)
        let arg = FunctionArgument {
            arg_type: Some(ArgType::Value(Expression {
                rex_type: Some(RexType::Literal(Literal {
                    nullable: false,
                    type_variation_reference: 0,
                    literal_type: Some(LiteralType::Boolean(true)),
                })),
            })),
        };
        let arguments = vec![arg; 50000];
        let func = ScalarFunction {
            function_reference: 0,
            arguments,
            ..Default::default()
        };
        // Trivial input schema
        let schema = Schema::new(vec![Field::new("a", DataType::Boolean, false)]);
        let df_schema = DFSchema::try_from(schema).unwrap();

        // Consume the expression and ensure we don't crash
        let _ = consumer.consume_scalar_function(&func, &df_schema).await?;
        Ok(())
    }

    fn int64_literals(integers: &[i64]) -> Vec<Expr> {
        integers
            .iter()
            .map(|value| Expr::Literal(ScalarValue::Int64(Some(*value)), None))
            .collect()
    }

    #[test]
    fn arg_list_to_binary_op_tree_1_arg() -> Result<()> {
        let expr = arg_list_to_binary_op_tree(Operator::Or, int64_literals(&[1]))?;
        assert_snapshot!(expr.to_string(), @"Int64(1)");
        Ok(())
    }

    #[test]
    fn arg_list_to_binary_op_tree_2_args() -> Result<()> {
        let expr = arg_list_to_binary_op_tree(Operator::Or, int64_literals(&[1, 2]))?;
        assert_snapshot!(expr.to_string(), @"Int64(1) OR Int64(2)");
        Ok(())
    }

    #[test]
    fn arg_list_to_binary_op_tree_3_args() -> Result<()> {
        let expr = arg_list_to_binary_op_tree(Operator::Or, int64_literals(&[1, 2, 3]))?;
        assert_snapshot!(expr.to_string(), @"Int64(1) OR Int64(2) OR Int64(3)");
        Ok(())
    }

    #[test]
    fn arg_list_to_binary_op_tree_4_args() -> Result<()> {
        let expr =
            arg_list_to_binary_op_tree(Operator::Or, int64_literals(&[1, 2, 3, 4]))?;
        assert_snapshot!(expr.to_string(), @"Int64(1) OR Int64(2) OR Int64(3) OR Int64(4)");
        Ok(())
    }

    //Test that DataFusion can consume scalar functions that have a different name in Substrait
    #[tokio::test]
    async fn test_substrait_to_df_name_mapping() -> Result<()> {
        // Build substrait extensions (we are using only one function)
        let mut extensions = Extensions::default();
        //is_nan is one of the functions that has a different name in Substrait (mapping is in substrait_to_df_name())
        extensions.functions.insert(0, String::from("is_nan:fp32"));
        // Build substrait consumer
        let consumer = DefaultSubstraitConsumer::new(&extensions, &TEST_SESSION_STATE);

        // Build arguments for the function call
        let arg = FunctionArgument {
            arg_type: Some(ArgType::Value(Expression {
                rex_type: Some(RexType::Literal(Literal {
                    nullable: false,
                    type_variation_reference: 0,
                    literal_type: Some(LiteralType::Fp32(1.0)),
                })),
            })),
        };
        let arguments = vec![arg];
        let func = ScalarFunction {
            function_reference: 0,
            arguments,
            ..Default::default()
        };
        // Trivial input schema
        let schema = Schema::new(vec![Field::new("a", DataType::Float32, false)]);
        let df_schema = DFSchema::try_from(schema).unwrap();

        // Consume the expression and ensure we don't get an error
        let _ = consumer.consume_scalar_function(&func, &df_schema).await?;
        Ok(())
    }

    #[tokio::test]
    async fn test_like_match_conversion() -> Result<()> {
        // 1. Setup the consumer with the "like_match" function registered
        let mut extensions = Extensions::default();
        extensions
            .functions
            .insert(0, "like_match:str_str".to_string());
        extensions
            .functions
            .insert(1, "like_not_match:str_str".to_string());
        extensions
            .functions
            .insert(2, "like_imatch:str_str".to_string());

        let consumer = DefaultSubstraitConsumer::new(&extensions, &TEST_SESSION_STATE);

        // 2. Create the arguments (column "a" and pattern "%foo%")
        let schema = Schema::new(vec![Field::new("a", DataType::Utf8, false)]);
        let df_schema = DFSchema::try_from(schema).unwrap();

        let col_arg = FunctionArgument {
            arg_type: Some(ArgType::Value(Expression {
                rex_type: Some(RexType::Selection(Box::new(
                    substrait::proto::expression::FieldReference {
                        reference_type: Some(substrait::proto::expression::field_reference::ReferenceType::DirectReference(
                            substrait::proto::expression::ReferenceSegment {
                                reference_type: Some(substrait::proto::expression::reference_segment::ReferenceType::StructField(
                                    Box::new(substrait::proto::expression::reference_segment::StructField {
                                        field: 0,
                                        child: None,
                                    })
                                )),
                            }
                        )),
                        root_type: Some(substrait::proto::expression::field_reference::RootType::RootReference(
                            substrait::proto::expression::field_reference::RootReference {}
                        )),
                    }
                ))),
            })),
        };

        let pattern_arg = FunctionArgument {
            arg_type: Some(ArgType::Value(Expression {
                rex_type: Some(RexType::Literal(Literal {
                    nullable: false,
                    type_variation_reference: 0,
                    literal_type: Some(LiteralType::String("foo".to_string())),
                })),
            })),
        };

        // 3. Test "like_match" (Standard LIKE)
        let func_like = ScalarFunction {
            function_reference: 0,
            arguments: vec![col_arg.clone(), pattern_arg.clone()],
            ..Default::default()
        };

        let result = consumer
            .consume_scalar_function(&func_like, &df_schema)
            .await?;

        if let Expr::Like(like) = result {
            assert!(!like.negated);
            assert!(!like.case_insensitive);
            assert_eq!(format!("{}", like.pattern), "Utf8(\"foo\")");
        } else {
            panic!("Expected Expr::Like, got {result:?}");
        }

        // 4. Test "like_not_match" (NOT LIKE)
        let func_not_like = ScalarFunction {
            function_reference: 1,
            arguments: vec![col_arg.clone(), pattern_arg.clone()],
            ..Default::default()
        };

        let result = consumer
            .consume_scalar_function(&func_not_like, &df_schema)
            .await?;

        if let Expr::Like(like) = result {
            assert!(like.negated);
            assert!(!like.case_insensitive);
        } else {
            panic!("Expected Expr::Like (negated), got {result:?}");
        }

        Ok(())
    }

    /// An Isthmus-shaped `extract` call: enum `options` (component, then an
    /// optional indexing option) followed by the `d` column, declared `i64`.
    /// TPC-H q07/q08/q09 use `["YEAR"]`.
    fn isthmus_extract(options: &[&str]) -> ScalarFunction {
        use substrait::proto::expression::field_reference::{
            ReferenceType, RootReference, RootType,
        };
        use substrait::proto::expression::reference_segment::{self, StructField};
        use substrait::proto::expression::{FieldReference, ReferenceSegment};
        use substrait::proto::r#type::{I64, Kind, Nullability};

        let mut arguments: Vec<FunctionArgument> = options
            .iter()
            .map(|option| FunctionArgument {
                arg_type: Some(ArgType::Enum((*option).to_string())),
            })
            .collect();
        arguments.push(FunctionArgument {
            arg_type: Some(ArgType::Value(Expression {
                rex_type: Some(RexType::Selection(Box::new(FieldReference {
                    reference_type: Some(ReferenceType::DirectReference(
                        ReferenceSegment {
                            reference_type: Some(
                                reference_segment::ReferenceType::StructField(Box::new(
                                    StructField {
                                        field: 0,
                                        child: None,
                                    },
                                )),
                            ),
                        },
                    )),
                    root_type: Some(RootType::RootReference(RootReference {})),
                }))),
            })),
        });
        let i64_type = substrait::proto::Type {
            kind: Some(Kind::I64(I64 {
                type_variation_reference: 0,
                nullability: Nullability::Required as i32,
            })),
        };
        ScalarFunction {
            function_reference: 0,
            arguments,
            output_type: Some(i64_type),
            ..Default::default()
        }
    }

    fn isthmus_extract_year() -> ScalarFunction {
        isthmus_extract(&["YEAR"])
    }

    fn extract_extensions() -> Extensions {
        let mut extensions = Extensions::default();
        extensions
            .functions
            .insert(0, "extract:req_date".to_string());
        extensions
    }

    #[tokio::test]
    async fn test_extract_enum_arg() -> Result<()> {
        let extensions = extract_extensions();
        let consumer = DefaultSubstraitConsumer::new(&extensions, &TEST_SESSION_STATE);
        let schema = Schema::new(vec![Field::new("d", DataType::Date32, true)]);
        let df_schema = DFSchema::try_from(schema)?;

        let result = consumer
            .consume_scalar_function(&isthmus_extract_year(), &df_schema)
            .await?;
        assert_eq!(
            result.to_string(),
            r#"CAST(date_part(Utf8("year"), d) AS Int64)"#
        );
        Ok(())
    }

    /// The `ONE`/`ZERO` indexing option is an offset from `date_part`'s own
    /// base: 1 for the calendar fields, 0 for `dow` (Sunday = 0).
    #[tokio::test]
    async fn test_extract_indexing_offsets() -> Result<()> {
        let extensions = extract_extensions();
        let consumer = DefaultSubstraitConsumer::new(&extensions, &TEST_SESSION_STATE);
        let schema = Schema::new(vec![Field::new("d", DataType::Date32, true)]);
        let df_schema = DFSchema::try_from(schema)?;

        for (options, expected) in [
            (
                &["MONTH", "ONE"][..],
                r#"CAST(date_part(Utf8("month"), d) AS Int64)"#,
            ),
            (
                &["MONTH", "ZERO"][..],
                r#"CAST(date_part(Utf8("month"), d) - Int32(1) AS Int64)"#,
            ),
            (
                &["DAY_OF_YEAR", "ZERO"][..],
                r#"CAST(date_part(Utf8("doy"), d) - Int32(1) AS Int64)"#,
            ),
            (
                &["SUNDAY_DAY_OF_WEEK", "ZERO"][..],
                r#"CAST(date_part(Utf8("dow"), d) AS Int64)"#,
            ),
            (
                &["SUNDAY_DAY_OF_WEEK", "ONE"][..],
                r#"CAST(date_part(Utf8("dow"), d) + Int32(1) AS Int64)"#,
            ),
            (
                &["MONDAY_DAY_OF_WEEK", "ONE"][..],
                r#"CAST(date_part(Utf8("isodow"), d) AS Int64)"#,
            ),
            (
                &["ISO_YEAR"][..],
                r#"CAST(date_part(Utf8("isoyear"), d) AS Int64)"#,
            ),
        ] {
            let result = consumer
                .consume_scalar_function(&isthmus_extract(options), &df_schema)
                .await?;
            assert_eq!(result.to_string(), expected, "options {options:?}");
        }
        Ok(())
    }

    /// Components `date_part` defines differently (or not at all), a missing
    /// or misplaced indexing option, and the timezone-argument form must not
    /// be translated into a differently defined number.
    #[tokio::test]
    async fn test_extract_rejects_unmapped_shapes() -> Result<()> {
        let extensions = extract_extensions();
        let consumer = DefaultSubstraitConsumer::new(&extensions, &TEST_SESSION_STATE);
        let schema = Schema::new(vec![Field::new("d", DataType::Date32, true)]);
        let df_schema = DFSchema::try_from(schema)?;

        for options in [
            &["MILLISECOND"][..],
            &["UNIX_TIME"][..],
            &["US_WEEK", "ONE"][..],
            &["MONTH"][..],
            &["YEAR", "ONE"][..],
        ] {
            let err = consumer
                .consume_scalar_function(&isthmus_extract(options), &df_schema)
                .await
                .expect_err(&format!("options {options:?} must not translate"));
            assert!(
                matches!(err, DataFusionError::NotImplemented(_)),
                "options {options:?}: {err}"
            );
        }

        // `extract(component, x, timezone)`: a second value argument.
        let mut with_timezone = isthmus_extract(&["YEAR"]);
        with_timezone.arguments.push(FunctionArgument {
            arg_type: Some(ArgType::Value(Expression {
                rex_type: Some(RexType::Literal(Literal {
                    nullable: false,
                    type_variation_reference: 0,
                    literal_type: Some(LiteralType::String("Etc/GMT+1".to_string())),
                })),
            })),
        });
        let err = consumer
            .consume_scalar_function(&with_timezone, &df_schema)
            .await
            .expect_err("timezone form must not translate");
        assert!(matches!(err, DataFusionError::NotImplemented(_)), "{err}");
        Ok(())
    }

    /// A UDF registered under the exact name `extract` keeps precedence over
    /// the `date_part` mapping, as for every other function name.
    #[tokio::test]
    async fn test_extract_prefers_registered_udf() -> Result<()> {
        use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};
        use datafusion::prelude::SessionContext;
        use std::sync::Arc;

        let ctx = SessionContext::new();
        ctx.register_udf(create_udf(
            "extract",
            vec![DataType::Utf8, DataType::Date32],
            DataType::Int64,
            Volatility::Immutable,
            Arc::new(|_args: &[ColumnarValue]| {
                Ok(ColumnarValue::Scalar(ScalarValue::Int64(Some(0))))
            }),
        ));
        let state = ctx.state();
        let extensions = extract_extensions();
        let consumer = DefaultSubstraitConsumer::new(&extensions, &state);
        let schema = Schema::new(vec![Field::new("d", DataType::Date32, true)]);
        let df_schema = DFSchema::try_from(schema)?;

        let result = consumer
            .consume_scalar_function(&isthmus_extract_year(), &df_schema)
            .await?;
        assert_eq!(result.to_string(), r#"extract(Utf8("YEAR"), d)"#);
        Ok(())
    }

    fn scalar_function_with_case_sensitivity_preference(
        preference: &[&str],
    ) -> ScalarFunction {
        ScalarFunction {
            options: vec![substrait::proto::FunctionOption {
                name: "case_sensitivity".to_string(),
                preference: preference.iter().map(|s| s.to_string()).collect(),
            }],
            ..Default::default()
        }
    }

    /// Substrait says a consumer must use the first value it supports in the
    /// `case_sensitivity` option's preference list, and must reject the call
    /// when it supports none of them.
    #[test]
    fn case_insensitive_option_cases() -> Result<()> {
        // No `case_sensitivity` option at all defaults to case-sensitive.
        assert!(!case_insensitive_option(&ScalarFunction::default())?);

        // A single supported preference, in either sensitivity.
        assert!(!case_insensitive_option(
            &scalar_function_with_case_sensitivity_preference(&["CASE_SENSITIVE"])
        )?);
        assert!(case_insensitive_option(
            &scalar_function_with_case_sensitivity_preference(&["CASE_INSENSITIVE"])
        )?);

        // The option name and its preference values are matched
        // case-insensitively (ASCII).
        assert!(case_insensitive_option(&ScalarFunction {
            options: vec![substrait::proto::FunctionOption {
                name: "Case_Sensitivity".to_string(),
                preference: vec!["case_insensitive".to_string()],
            }],
            ..Default::default()
        })?);

        // Preference ordering: a consumer must use the first value it
        // supports, not necessarily the first value in the list.
        // `CASE_INSENSITIVE_ASCII` is not a value this consumer supports, so
        // it is skipped in favor of the next, supported preference.
        assert!(case_insensitive_option(
            &scalar_function_with_case_sensitivity_preference(&[
                "CASE_INSENSITIVE_ASCII",
                "CASE_INSENSITIVE"
            ])
        )?);
        assert!(!case_insensitive_option(
            &scalar_function_with_case_sensitivity_preference(&[
                "CASE_INSENSITIVE_ASCII",
                "CASE_SENSITIVE"
            ])
        )?);

        // Rejection: every preference is unsupported.
        let err =
            case_insensitive_option(&scalar_function_with_case_sensitivity_preference(
                &["CASE_INSENSITIVE_ASCII"],
            ))
            .unwrap_err();
        assert!(
            err.to_string().contains("Unsupported case_sensitivity"),
            "unexpected error: {err}"
        );

        // Rejection: an empty preference list supports nothing.
        let err = case_insensitive_option(
            &scalar_function_with_case_sensitivity_preference(&[]),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("Unsupported case_sensitivity"),
            "unexpected error: {err}"
        );

        Ok(())
    }
}
