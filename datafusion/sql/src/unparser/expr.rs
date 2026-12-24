// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use datafusion_common::datatype::DataTypeExt;
use datafusion_expr::expr::{
    AggregateFunctionParams, HigherOrderFunction, NullTreatment, WindowFunctionParams,
};
use datafusion_expr::expr::{Lambda, Unnest};
use sqlparser::ast::Value::SingleQuotedString;
use sqlparser::ast::{
    self, Array, BinaryOperator, Expr as AstExpr, Function, Ident, Interval, ObjectName,
    Subscript, TimezoneInfo, UnaryOperator,
};
use sqlparser::ast::{CaseWhen, DuplicateTreatment, OrderByOptions, ValueWithSpan};
use std::borrow::Cow;
use std::sync::Arc;
use std::vec;

use super::Unparser;
use super::dialect::{DistinctFromStyle, FloatLiteralStyle, IntervalStyle};
use super::precedence::{
    binary, is_redundant_nesting, negate, operand_of, postfix_operand, predicate_operand,
};
use arrow::array::{
    ArrayRef, Date32Array, Date64Array, PrimitiveArray,
    types::{
        ArrowTemporalType, Time32MillisecondType, Time32SecondType,
        Time64MicrosecondType, Time64NanosecondType, TimestampMicrosecondType,
        TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType,
    },
};
use arrow::datatypes::{
    DataType, Decimal32Type, Decimal64Type, Decimal128Type, Decimal256Type, DecimalType,
    FieldRef,
};
use arrow::util::display::array_value_to_string;
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_common::{
    Column, Result, ScalarValue, TableReference, assert_eq_or_internal_err,
    assert_or_internal_err, internal_datafusion_err, internal_err, not_impl_err,
    plan_err,
};
use datafusion_expr::type_coercion::binary::comparison_coercion;
use datafusion_expr::{
    AggregateUDF, Between, BinaryExpr, Case, Cast, Expr, GroupingSet, Like, Operator,
    TryCast, WindowFunctionDefinition,
    expr::{Alias, Exists, InList, ScalarFunction, SetQuantifier, Sort, WindowFunction},
};
use sqlparser::ast::helpers::attached_token::AttachedToken;
use sqlparser::tokenizer::Span;

/// Convert a DataFusion [`Expr`] to [`ast::Expr`]
///
/// This function is the opposite of [`SqlToRel::sql_to_expr`] and can be used
/// to, among other things, convert [`Expr`]s to SQL strings. Such strings could
/// be used to pass filters or other expressions to another SQL engine.
///
/// # Errors
///
/// Throws an error if [`Expr`] can not be represented by an [`ast::Expr`]
///
/// # See Also
///
/// * [`Unparser`] for more control over the conversion to SQL
/// * [`plan_to_sql`] for converting a [`LogicalPlan`] to SQL
///
/// # Example
/// ```
/// use datafusion_expr::{col, lit};
/// use datafusion_sql::unparser::expr_to_sql;
/// let expr = col("a").gt(lit(4)); // form an expression `a > 4`
/// let sql = expr_to_sql(&expr).unwrap(); // convert to ast::Expr, using
/// assert_eq!(sql.to_string(), "(a > 4)"); // use Display impl for SQL text
/// ```
///
/// [`SqlToRel::sql_to_expr`]: crate::planner::SqlToRel::sql_to_expr
/// [`plan_to_sql`]: crate::unparser::plan_to_sql
/// [`LogicalPlan`]: datafusion_expr::logical_plan::LogicalPlan
pub fn expr_to_sql(expr: &Expr) -> Result<ast::Expr> {
    let unparser = Unparser::default();
    unparser.expr_to_sql(expr)
}

const LOWEST: &BinaryOperator = &BinaryOperator::Or;
/// `IS` beside an operand asks for the same parentheses as a comparison.
const IS: &BinaryOperator = &BinaryOperator::Eq;

fn null_treatment_to_sql(null_treatment: NullTreatment) -> ast::NullTreatment {
    match null_treatment {
        NullTreatment::IgnoreNulls => ast::NullTreatment::IgnoreNulls,
        NullTreatment::RespectNulls => ast::NullTreatment::RespectNulls,
    }
}

/// Whether `expr` is `array_eq_any`, or `array_position` that looks for a NULL. `ANY` and
/// `ALL` over an array are planned with these, and depend on the NULLs of the array.
pub(super) fn reads_null_elements(expr: &Expr) -> bool {
    let Expr::ScalarFunction(ScalarFunction { func, args }) = expr else {
        return false;
    };
    func.name() == "array_eq_any"
        || func.name() == "array_position"
            && matches!(args.get(1), Some(Expr::Literal(value, _)) if value.is_null())
}

impl Unparser<'_> {
    pub fn expr_to_sql(&self, expr: &Expr) -> Result<ast::Expr> {
        // Unparsing recurses once per nesting level. The function-argument and
        // dialect scalar-function-override paths cost more per level than the
        // default `recursive` red zone, so without raising the minimum stack
        // size the stack-growing trampoline engages too late and the OS stack
        // overflows on deeply nested expressions (issue #23056). The size
        // mirrors the planner's stack-growth usage in `query.rs`.
        crate::stack::maybe_grow(|| {
            if self
                .statements_in_flight
                .load(std::sync::atomic::Ordering::Relaxed)
                == 0
            {
                return self.with_own_render_state().render_expr_to_sql(expr);
            }
            self.render_expr_to_sql(expr)
        })
    }

    fn render_expr_to_sql(&self, expr: &Expr) -> Result<ast::Expr> {
        let root_expr = self.expr_to_sql_with_nesting(expr)?;
        // A subquery below this expression may have met a recursive CTE and
        // queued it for a statement root to attach. Rendering an expression on
        // its own has no statement root, so nothing will: the expression that
        // comes back references a relation the caller has no definition for.
        //
        // Only when this call is the entry point. Reached from plan unparsing the
        // depth is above zero, and the statement that entered takes the queue.
        if self
            .statements_in_flight
            .load(std::sync::atomic::Ordering::Relaxed)
            == 0
            && !self
                .pending_recursive_ctes
                .lock()
                .map_err(|e| internal_datafusion_err!("{e}"))?
                .is_empty()
        {
            return not_impl_err!(
                "this expression contains a recursive CTE, which has to be \
                 attached to a statement; unparse the plan that encloses it \
                 rather than the expression alone"
            );
        }
        Ok(root_expr)
    }

    /// Recursive entry point shared by the public [`Self::expr_to_sql`] and the
    /// internal recursion sites (scalar-function arguments, arrays, maps, and
    /// dialect scalar-function overrides).
    ///
    /// This is a stack-growth checkpoint. Internal recursion must call this
    /// rather than the public [`Self::expr_to_sql`]: the public entry point
    /// would re-enter the public stack-growth boundary on every level.
    pub(crate) fn expr_to_sql_with_nesting(&self, expr: &Expr) -> Result<ast::Expr> {
        crate::stack::maybe_grow(|| {
            let mut root_expr = self.expr_to_sql_inner(expr)?;
            if self.pretty {
                root_expr = Self::remove_unnecessary_nesting(root_expr, LOWEST, LOWEST);
            }
            Ok(root_expr)
        })
    }

    fn distinct_from_to_sql(
        &self,
        left: ast::Expr,
        right: ast::Expr,
        is_distinct: bool,
    ) -> Result<ast::Expr> {
        match self.dialect.distinct_from_style() {
            DistinctFromStyle::FullText => {
                let expr = if is_distinct {
                    ast::Expr::IsDistinctFrom(Box::new(left), Box::new(right))
                } else {
                    ast::Expr::IsNotDistinctFrom(Box::new(left), Box::new(right))
                };
                Ok(ast::Expr::Nested(Box::new(expr)))
            }
            DistinctFromStyle::Spaceship => {
                let expr = ast::Expr::Nested(Box::new(ast::Expr::BinaryOp {
                    left: Box::new(left),
                    right: Box::new(right),
                    op: BinaryOperator::Spaceship,
                }));
                if is_distinct {
                    Ok(ast::Expr::Nested(Box::new(ast::Expr::UnaryOp {
                        op: UnaryOperator::Not,
                        expr: Box::new(expr),
                    })))
                } else {
                    Ok(expr)
                }
            }
        }
    }

    /// `expr` as an operand of a predicate such as `IN`, `BETWEEN`, `LIKE` or `IS`.
    fn predicate_operand_to_sql(&self, expr: &Expr) -> Result<ast::Expr> {
        Ok(predicate_operand(self.expr_to_sql_inner(expr)?))
    }

    fn expr_to_sql_inner(&self, expr: &Expr) -> Result<ast::Expr> {
        crate::stack::maybe_grow(|| match expr {
            Expr::InList(InList {
                expr,
                list,
                negated,
            }) => {
                let list_expr = list
                    .iter()
                    .map(|e| self.expr_to_sql_inner(e))
                    .collect::<Result<Vec<_>>>()?;
                Ok(ast::Expr::InList {
                    expr: Box::new(self.predicate_operand_to_sql(expr)?),
                    list: list_expr,
                    negated: *negated,
                })
            }
            Expr::ScalarFunction(ScalarFunction { func, args }) => {
                let func_name = func.name();
                if reads_null_elements(expr) {
                    self.refuse_array_functions_with_other_nulls(args)?;
                }

                if let Some(expr) = self
                    .dialect
                    .scalar_function_to_sql_overrides(self, func_name, args)?
                {
                    return Ok(expr);
                }

                match args.as_slice() {
                    // `= ANY((SELECT ..))` compares with the rows and not with an array.
                    [array, element]
                        if func_name == "array_eq_any"
                            && !matches!(array, Expr::ScalarSubquery(_)) =>
                    {
                        self.eq_any_to_sql(array, element)
                    }
                    _ => self.scalar_function_to_sql(func_name, args),
                }
            }
            Expr::Between(Between {
                expr,
                negated,
                low,
                high,
            }) => {
                // `BETWEEN` compares the same way `<=` does, so a dialect that
                // will not mix the operand types refuses it for the same reason.
                let agreed = self.agreed_operand_type(&[expr, low, high]);
                let sql_parser_expr =
                    predicate_operand(self.converged(expr, agreed.as_ref())?);
                let sql_low = predicate_operand(self.converged(low, agreed.as_ref())?);
                let sql_high = predicate_operand(self.converged(high, agreed.as_ref())?);
                Ok(ast::Expr::Nested(Box::new(self.between_op_to_sql(
                    sql_parser_expr,
                    *negated,
                    sql_low,
                    sql_high,
                ))))
            }
            Expr::Column(col) => self.col_to_sql(col),
            Expr::BinaryExpr(BinaryExpr {
                left,
                op: Operator::IsDistinctFrom,
                right,
            }) => {
                let l = self.predicate_operand_to_sql(left.as_ref())?;
                let r = self.predicate_operand_to_sql(right.as_ref())?;
                self.distinct_from_to_sql(l, r, true)
            }
            Expr::BinaryExpr(BinaryExpr {
                left,
                op: Operator::IsNotDistinctFrom,
                right,
            }) => {
                let l = self.predicate_operand_to_sql(left.as_ref())?;
                let r = self.predicate_operand_to_sql(right.as_ref())?;
                self.distinct_from_to_sql(l, r, false)
            }
            Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
                let sql_op = self.op_to_sql(op)?;
                let l = operand_of(self.expr_to_sql_inner(left.as_ref())?, &sql_op);
                let r = operand_of(self.expr_to_sql_inner(right.as_ref())?, &sql_op);

                if matches!(op, Operator::Divide)
                    && self
                        .resolved_data_type(expr)
                        .is_some_and(|t| t.is_integer())
                    && let Some(quotient) =
                        self.dialect.integer_division_to_sql(l.clone(), r.clone())
                {
                    return Ok(quotient);
                }

                // `date - date` is an integer count of days in the plan, which
                // some dialects spell as a function rather than an operator.
                if matches!(op, Operator::Minus)
                    && self.is_date(left.as_ref())
                    && self.is_date(right.as_ref())
                    && let Some(difference) =
                        self.dialect.date_difference_to_sql(l.clone(), r.clone())
                {
                    return Ok(difference);
                }

                if matches!(op, Operator::StringConcat)
                    && let Some(concatenated) =
                        self.dialect.string_concat_to_sql(l.clone(), r.clone())
                {
                    return Ok(concatenated);
                }

                if let Some(build) = self.dialect.binary_operator_to_sql(*op) {
                    return Ok(build(l, r));
                }

                // A comparison whose two sides the dialect will not coerce itself
                // has to be made to agree.
                if let Some(agreed) = self.agree_on_comparison(left, op, right)? {
                    return Ok(agreed);
                }

                Ok(ast::Expr::Nested(Box::new(
                    self.binary_op_to_sql(l, r, sql_op),
                )))
            }
            Expr::Case(Case {
                expr,
                when_then_expr,
                else_expr,
            }) => {
                let conditions = when_then_expr
                    .iter()
                    .map(|(cond, result)| {
                        Ok(CaseWhen {
                            condition: self.expr_to_sql_inner(cond)?,
                            result: self.expr_to_sql_inner(result)?,
                        })
                    })
                    .collect::<Result<Vec<CaseWhen>>>()?;

                let operand = expr
                    .as_deref()
                    .map(|expr| self.expr_to_sql_inner(expr).map(Box::new))
                    .transpose()?;
                let else_result = else_expr
                    .as_deref()
                    .map(|expr| self.expr_to_sql_inner(expr).map(Box::new))
                    .transpose()?;

                Ok(ast::Expr::Case {
                    operand,
                    conditions,
                    else_result,
                    case_token: AttachedToken::empty(),
                    end_token: AttachedToken::empty(),
                })
            }
            Expr::Cast(Cast { expr, field }) => Ok(self.cast_to_sql(expr, field)?),
            Expr::Literal(value, _) => Ok(self.scalar_to_sql(value)?),
            Expr::Alias(Alias { expr, .. }) => self.expr_to_sql_inner(expr),
            Expr::WindowFunction(window_fun) => {
                let WindowFunction {
                    fun,
                    params:
                        WindowFunctionParams {
                            args,
                            partition_by,
                            order_by,
                            window_frame,
                            filter,
                            distinct,
                            null_treatment,
                        },
                } = window_fun.as_ref();
                let func_name = fun.name();

                let args = self.function_args_to_sql(args)?;

                let units = match window_frame.units {
                    datafusion_expr::window_frame::WindowFrameUnits::Rows => {
                        ast::WindowFrameUnits::Rows
                    }
                    datafusion_expr::window_frame::WindowFrameUnits::Range => {
                        ast::WindowFrameUnits::Range
                    }
                    datafusion_expr::window_frame::WindowFrameUnits::Groups => {
                        ast::WindowFrameUnits::Groups
                    }
                };

                let start_bound = self.convert_bound(&window_frame.start_bound)?;
                let end_bound = self.convert_bound(&window_frame.end_bound)?;

                let frame_applies = self.dialect.window_func_support_window_frame(
                    func_name,
                    &start_bound,
                    &end_bound,
                );

                // A dialect that accepts only its own NULL placement inside a
                // `RANGE` frame needs the placement spelled as a leading key
                // instead. Three conditions narrow this to the statements such a
                // dialect would otherwise refuse:
                //
                // * `RANGE` only — any placement is accepted in a `ROWS` frame;
                // * the frame has to apply to this function — a numbering function
                //   takes no frame, so its `ORDER BY` carries no `RANGE` clause to
                //   be refused, whether or not one is emitted;
                // * neither bound may carry an offset — a `RANGE` frame with
                //   `OFFSET PRECEDING`/`FOLLOWING` accepts exactly one `ORDER BY`
                //   key, so a second one cannot be added.
                let nulls_via_leading_key = frame_applies
                    && matches!(units, ast::WindowFrameUnits::Range)
                    && !Self::bound_carries_offset(&start_bound)
                    && !Self::bound_carries_offset(&end_bound);

                let order_by = order_by
                    .iter()
                    .map(|sort_expr| {
                        self.window_sort_to_sql(sort_expr, nulls_via_leading_key)
                    })
                    .collect::<Result<Vec<_>>>()?
                    .into_iter()
                    .flatten()
                    .collect::<Vec<_>>();

                let window_frame = if frame_applies {
                    Some(ast::WindowFrame {
                        units,
                        start_bound,
                        end_bound: Some(end_bound),
                    })
                } else {
                    None
                };

                let over = Some(ast::WindowType::WindowSpec(ast::WindowSpec {
                    window_name: None,
                    partition_by: partition_by
                        .iter()
                        .map(|e| self.expr_to_sql_inner(e))
                        .collect::<Result<Vec<_>>>()?,
                    order_by,
                    window_frame,
                }));

                let sql_name = match fun {
                    WindowFunctionDefinition::AggregateUDF(func) => {
                        aggregate_sql_name(func)
                    }
                    WindowFunctionDefinition::WindowUDF(_) => func_name,
                };

                Ok(ast::Expr::Function(Function {
                    name: ObjectName::from(vec![Ident {
                        value: sql_name.to_string(),
                        quote_style: None,
                        span: Span::empty(),
                    }]),
                    args: ast::FunctionArguments::List(ast::FunctionArgumentList {
                        duplicate_treatment: distinct
                            .then_some(DuplicateTreatment::Distinct),
                        args,
                        clauses: vec![],
                    }),
                    filter: filter
                        .as_ref()
                        .map(|f| self.expr_to_sql_inner(f).map(Box::new))
                        .transpose()?,
                    null_treatment: null_treatment.map(null_treatment_to_sql),
                    over,
                    within_group: vec![],
                    parameters: ast::FunctionArguments::None,
                    uses_odbc_syntax: false,
                }))
            }
            Expr::SimilarTo(Like {
                negated,
                expr,
                pattern,
                escape_char,
                case_insensitive: _,
            }) => Ok(ast::Expr::Like {
                negated: *negated,
                expr: Box::new(self.predicate_operand_to_sql(expr)?),
                pattern: Box::new(self.predicate_operand_to_sql(pattern)?),
                escape_char: escape_char.map(|c| self.escape_char_to_sql(c)),
                any: false,
            }),
            Expr::Like(Like {
                negated,
                expr,
                pattern,
                escape_char,
                case_insensitive,
            }) => {
                let negated = *negated;
                let expr = Box::new(self.predicate_operand_to_sql(expr)?);
                let pattern = Box::new(self.predicate_operand_to_sql(pattern)?);
                let escape_char = escape_char.map(|c| self.escape_char_to_sql(c));

                if *case_insensitive {
                    Ok(ast::Expr::ILike {
                        negated,
                        expr,
                        pattern,
                        escape_char,
                        any: false,
                    })
                } else {
                    Ok(ast::Expr::Like {
                        negated,
                        expr,
                        pattern,
                        escape_char,
                        any: false,
                    })
                }
            }

            Expr::AggregateFunction(agg) => {
                let func_name = agg.func.name();
                let AggregateFunctionParams {
                    distinct,
                    args,
                    filter,
                    order_by,
                    null_treatment,
                } = &agg.params;

                if let Some(overridden) =
                    self.dialect.aggregate_function_to_sql_overrides(
                        self,
                        func_name,
                        args,
                        *distinct,
                        filter.as_deref(),
                        order_by,
                    )?
                {
                    return Ok(overridden);
                }

                // An aggregate's `order_by` is spelled one of two ways in SQL:
                // `WITHIN GROUP (ORDER BY ..)` for ordered-set aggregates, and an
                // `ORDER BY` clause inside the argument list for every other
                // aggregate. Both map onto `params.order_by`.
                let (args_to_use, within_group, clauses) = if order_by.is_empty() {
                    (self.function_args_to_sql(args)?, vec![], vec![])
                } else {
                    let order_by_sql = order_by
                        .iter()
                        .map(|sort_expr| self.sort_to_sql(sort_expr))
                        .collect::<Result<Vec<ast::OrderByExpr>>>()?;
                    if agg.func.supports_within_group_clause() {
                        // Ordered-set aggregates carry the ordered value as their
                        // first argument, so skip it.
                        (self.function_args_to_sql(&args[1..])?, order_by_sql, vec![])
                    } else {
                        (
                            self.function_args_to_sql(args)?,
                            vec![],
                            vec![ast::FunctionArgumentClause::OrderBy(order_by_sql)],
                        )
                    }
                };

                let filter = match filter {
                    Some(filter) => Some(Box::new(self.expr_to_sql_inner(filter)?)),
                    None => None,
                };
                Ok(ast::Expr::Function(Function {
                    name: ObjectName::from(vec![Ident {
                        value: aggregate_sql_name(&agg.func).to_string(),
                        quote_style: None,
                        span: Span::empty(),
                    }]),
                    args: ast::FunctionArguments::List(ast::FunctionArgumentList {
                        duplicate_treatment: distinct
                            .then_some(DuplicateTreatment::Distinct),
                        args: args_to_use,
                        clauses,
                    }),
                    filter,
                    null_treatment: null_treatment.map(null_treatment_to_sql),
                    over: None,
                    within_group,
                    parameters: ast::FunctionArguments::None,
                    uses_odbc_syntax: false,
                }))
            }
            Expr::ScalarSubquery(subq) => {
                let sub_statement = self.plan_to_sql_nested(subq.subquery.as_ref())?;
                let ast::Statement::Query(sub_query) = sub_statement else {
                    return plan_err!(
                        "Subquery must be a Query, but found {sub_statement:?}"
                    );
                };
                Ok(ast::Expr::Subquery(sub_query))
            }
            Expr::InSubquery(insubq) => {
                let inexpr = Box::new(self.predicate_operand_to_sql(&insubq.expr)?);
                let sub_statement =
                    self.plan_to_sql_nested(insubq.subquery.subquery.as_ref())?;
                let ast::Statement::Query(sub_query) = sub_statement else {
                    return plan_err!(
                        "Subquery must be a Query, but found {sub_statement:?}"
                    );
                };
                Ok(ast::Expr::InSubquery {
                    expr: inexpr,
                    subquery: sub_query,
                    negated: insubq.negated,
                })
            }
            Expr::SetComparison(set_cmp) => {
                let left = Box::new(self.predicate_operand_to_sql(&set_cmp.expr)?);
                let sub_statement =
                    self.plan_to_sql_nested(set_cmp.subquery.subquery.as_ref())?;
                let ast::Statement::Query(sub_query) = sub_statement else {
                    return plan_err!(
                        "Subquery must be a Query, but found {sub_statement:?}"
                    );
                };
                let compare_op = self.op_to_sql(&set_cmp.op)?;
                match set_cmp.quantifier {
                    SetQuantifier::Any => Ok(ast::Expr::AnyOp {
                        left,
                        compare_op,
                        right: Box::new(ast::Expr::Subquery(sub_query)),
                        is_some: false,
                    }),
                    SetQuantifier::All => Ok(ast::Expr::AllOp {
                        left,
                        compare_op,
                        right: Box::new(ast::Expr::Subquery(sub_query)),
                    }),
                }
            }
            Expr::Exists(Exists { subquery, negated }) => {
                let sub_statement =
                    self.exists_subquery_to_sql(subquery.subquery.as_ref())?;
                let ast::Statement::Query(sub_query) = sub_statement else {
                    return plan_err!(
                        "Subquery must be a Query, but found {sub_statement:?}"
                    );
                };
                Ok(ast::Expr::Exists {
                    subquery: sub_query,
                    negated: *negated,
                })
            }
            Expr::IsNull(expr) => Ok(ast::Expr::IsNull(Box::new(
                self.predicate_operand_to_sql(expr)?,
            ))),
            Expr::IsNotNull(expr) => Ok(ast::Expr::IsNotNull(Box::new(
                self.predicate_operand_to_sql(expr)?,
            ))),
            Expr::IsTrue(expr) => Ok(ast::Expr::IsTrue(Box::new(
                self.predicate_operand_to_sql(expr)?,
            ))),
            Expr::IsNotTrue(expr) => Ok(ast::Expr::IsNotTrue(Box::new(
                self.predicate_operand_to_sql(expr)?,
            ))),
            Expr::IsFalse(expr) => Ok(ast::Expr::IsFalse(Box::new(
                self.predicate_operand_to_sql(expr)?,
            ))),
            Expr::IsNotFalse(expr) => Ok(ast::Expr::IsNotFalse(Box::new(
                self.predicate_operand_to_sql(expr)?,
            ))),
            Expr::IsUnknown(expr) => Ok(ast::Expr::IsUnknown(Box::new(
                self.predicate_operand_to_sql(expr)?,
            ))),
            Expr::IsNotUnknown(expr) => Ok(ast::Expr::IsNotUnknown(Box::new(
                self.predicate_operand_to_sql(expr)?,
            ))),
            Expr::Not(expr) => {
                // NOT binds more tightly than predicates such as IN on some
                // engines. Keep the entire operand inside its own parentheses.
                let operand = self.expr_to_sql_inner(expr)?;
                let sql_parser_expr = match operand {
                    AstExpr::Nested(_) => operand,
                    _ => AstExpr::Nested(Box::new(operand)),
                };
                Ok(AstExpr::UnaryOp {
                    op: UnaryOperator::Not,
                    expr: Box::new(sql_parser_expr),
                })
            }
            Expr::Negative(expr) => Ok(negate(self.expr_to_sql_inner(expr)?)),
            Expr::ScalarVariable(_, ids) => {
                assert_or_internal_err!(!ids.is_empty(), "Not a valid ScalarVariable");

                Ok(if ids.len() == 1 {
                    ast::Expr::Identifier(
                        self.new_ident_without_quote_style(ids[0].to_string()),
                    )
                } else {
                    ast::Expr::CompoundIdentifier(
                        ids.iter()
                            .map(|i| self.new_ident_without_quote_style(i.to_string()))
                            .collect(),
                    )
                })
            }
            Expr::TryCast(TryCast { expr, field }) => {
                let inner_expr = self.expr_to_sql_inner(expr)?;
                // A date has no integer cast in some dialects, safe or not:
                // BigQuery refuses `SAFE_CAST(DATE AS INT64)` the same way it
                // refuses the plain cast.
                if field.data_type().is_integer()
                    && self.is_date(expr)
                    && let Some(day_number) =
                        self.dialect.date_to_integer_to_sql(inner_expr.clone())
                {
                    return Ok(day_number);
                }
                Ok(ast::Expr::Cast {
                    kind: ast::CastKind::TryCast,
                    expr: Box::new(inner_expr),
                    data_type: self.arrow_dtype_to_ast_dtype(field)?,
                    format: None,
                })
            }
            // TODO: unparsing wildcard addition options
            #[expect(deprecated)]
            Expr::Wildcard { qualifier, .. } => {
                let attached_token = AttachedToken::empty();
                if let Some(qualifier) = qualifier {
                    let idents: Vec<Ident> = qualifier
                        .to_vec()
                        .into_iter()
                        .map(|name| self.new_ident_quoted_if_needs(name))
                        .collect();
                    Ok(ast::Expr::QualifiedWildcard(
                        ObjectName::from(idents),
                        attached_token,
                    ))
                } else {
                    Ok(ast::Expr::Wildcard(attached_token))
                }
            }
            Expr::GroupingSet(grouping_set) => match grouping_set {
                GroupingSet::GroupingSets(grouping_sets) => {
                    let expr_ast_sets = grouping_sets
                        .iter()
                        .map(|set| {
                            set.iter()
                                .map(|e| self.expr_to_sql_inner(e))
                                .collect::<Result<Vec<_>>>()
                        })
                        .collect::<Result<Vec<_>>>()?;

                    Ok(ast::Expr::GroupingSets(expr_ast_sets))
                }
                GroupingSet::Cube(cube) => {
                    let expr_ast_sets = cube
                        .iter()
                        .map(|e| {
                            let sql = self.expr_to_sql_inner(e)?;
                            Ok(vec![sql])
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Ok(ast::Expr::Cube(expr_ast_sets))
                }
                GroupingSet::Rollup(rollup) => {
                    let expr_ast_sets: Vec<Vec<AstExpr>> = rollup
                        .iter()
                        .map(|e| {
                            let sql = self.expr_to_sql_inner(e)?;
                            Ok(vec![sql])
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Ok(ast::Expr::Rollup(expr_ast_sets))
                }
            },
            Expr::Placeholder(p) => {
                Ok(ast::Expr::value(ast::Value::Placeholder(p.id.to_string())))
            }
            Expr::OuterReferenceColumn(_, col) => self.col_to_sql(col),
            Expr::Unnest(unnest) => self.unnest_to_sql(unnest),
            Expr::HigherOrderFunction(HigherOrderFunction { func, args }) => {
                let func_name = func.name();

                if let Some(expr) = self
                    .dialect
                    .higher_order_function_to_sql_overrides(self, func_name, args)?
                {
                    return Ok(expr);
                }

                self.function_to_sql_internal(func_name, args)
            }
            Expr::Lambda(Lambda { params, body }) => {
                Ok(ast::Expr::Lambda(ast::LambdaFunction {
                    params: ast::OneOrManyWithParens::Many(
                        params
                            .iter()
                            .map(|param| ast::LambdaFunctionParameter {
                                name: self.new_ident_quoted_if_needs(param.clone()),
                                data_type: None,
                            })
                            .collect(),
                    ),
                    body: Box::new(self.expr_to_sql_inner(body)?),
                    syntax: ast::LambdaSyntax::Arrow,
                }))
            }
            Expr::LambdaVariable(l) => Ok(ast::Expr::Identifier(
                self.new_ident_quoted_if_needs(l.name.clone()),
            )),
        })
    }

    pub fn scalar_function_to_sql(
        &self,
        func_name: &str,
        args: &[Expr],
    ) -> Result<ast::Expr> {
        match func_name {
            "make_array" => self.make_array_to_sql(args),
            "array_element" => self.array_element_to_sql(args),
            "named_struct" => self.named_struct_to_sql(args),
            "get_field" => self.get_field_to_sql(args),
            "map" => self.map_to_sql(args),
            // TODO: support for the construct and access functions of the `map` type
            _ => self.function_to_sql_internal(func_name, args),
        }
    }

    fn function_to_sql_internal(
        &self,
        func_name: &str,
        args: &[Expr],
    ) -> Result<ast::Expr> {
        let args = self.function_args_to_sql(args)?;
        Ok(ast::Expr::Function(Function {
            name: ObjectName::from(vec![Ident {
                value: func_name.to_string(),
                quote_style: None,
                span: Span::empty(),
            }]),
            args: ast::FunctionArguments::List(ast::FunctionArgumentList {
                duplicate_treatment: None,
                args,
                clauses: vec![],
            }),
            filter: None,
            null_treatment: None,
            over: None,
            within_group: vec![],
            parameters: ast::FunctionArguments::None,
            uses_odbc_syntax: false,
        }))
    }

    fn make_array_to_sql(&self, args: &[Expr]) -> Result<ast::Expr> {
        let args = args
            .iter()
            .map(|e| self.expr_to_sql_with_nesting(e))
            .collect::<Result<Vec<_>>>()?;
        Ok(ast::Expr::Array(Array {
            elem: args,
            named: self.dialect.use_array_keyword_for_array_literals(),
        }))
    }

    /// Refuses an array function in `exprs` that the engine evaluates to an array with
    /// other NULLs than here.
    pub(super) fn refuse_array_functions_with_other_nulls<'e>(
        &self,
        exprs: impl IntoIterator<Item = &'e Expr>,
    ) -> Result<()> {
        for expr in exprs {
            expr.apply(|e| match e {
                Expr::ScalarFunction(f)
                    if !self.dialect.array_function_has_same_nulls(f.func.name()) =>
                {
                    not_impl_err!(
                        "ANY or ALL over an array in a query with {}, which can return an array with other NULLs in the engine that this SQL is for",
                        f.func.name()
                    )
                }
                _ => Ok(TreeNodeRecursion::Continue),
            })?;
        }
        Ok(())
    }

    /// Writes `element = ANY(array)`.
    pub(super) fn eq_any_to_sql(
        &self,
        array: &Expr,
        element: &Expr,
    ) -> Result<ast::Expr> {
        // Recurse through the annotated entry point so the stack-growth
        // protection engages on nested arguments; see issue #23056.
        Ok(ast::Expr::AnyOp {
            left: Box::new(predicate_operand(self.expr_to_sql_with_nesting(element)?)),
            compare_op: BinaryOperator::Eq,
            right: Box::new(self.expr_to_sql_with_nesting(array)?),
            is_some: false,
        })
    }

    /// Writes the array of an `UNNEST`. A NULL array has no rows, as `[]`, and `UNNEST`
    /// does not accept a NULL without a type.
    pub(super) fn unnest_array_to_sql(&self, array: &Expr) -> Result<ast::Expr> {
        match array {
            Expr::Literal(value, _) if value.is_null() && value.data_type().is_list() => {
                Ok(ast::Expr::Array(Array {
                    elem: vec![],
                    named: self.dialect.use_array_keyword_for_array_literals(),
                }))
            }
            Expr::Alias(alias) => self.unnest_array_to_sql(&alias.expr),
            _ => self.expr_to_sql(array),
        }
    }

    fn scalar_value_list_to_sql(&self, array: &ArrayRef) -> Result<ast::Expr> {
        let mut elem = Vec::with_capacity(array.len());
        for i in 0..array.len() {
            let value = ScalarValue::try_from_array(&array, i)?;
            elem.push(self.scalar_to_sql(&value)?);
        }

        Ok(ast::Expr::Array(Array {
            elem,
            named: self.dialect.use_array_keyword_for_array_literals(),
        }))
    }

    fn array_element_to_sql(&self, args: &[Expr]) -> Result<ast::Expr> {
        assert_eq_or_internal_err!(
            args.len(),
            2,
            "array_element must have exactly 2 arguments"
        );
        let array = self.expr_to_sql_with_nesting(&args[0])?;
        let index = self.expr_to_sql_with_nesting(&args[1])?;
        Ok(ast::Expr::CompoundFieldAccess {
            root: Box::new(postfix_operand(array)),
            access_chain: vec![ast::AccessExpr::Subscript(Subscript::Index { index })],
        })
    }

    fn named_struct_to_sql(&self, args: &[Expr]) -> Result<ast::Expr> {
        assert_or_internal_err!(
            args.len().is_multiple_of(2),
            "named_struct must have an even number of arguments"
        );

        let args = args
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[name, value]| {
                let key = match name {
                    Expr::Literal(ScalarValue::Utf8(Some(s)), _) => self.new_ident_quoted_if_needs(s.to_string()),
                    _ => return internal_err!("named_struct expects even arguments to be strings, but received: {name:?}")
                };

                Ok(ast::DictionaryField {
                    key,
                    value: Box::new(self.expr_to_sql_with_nesting(value)?),
                })
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(ast::Expr::Dictionary(args))
    }

    fn get_field_to_sql(&self, args: &[Expr]) -> Result<ast::Expr> {
        if args.len() < 2 {
            return internal_err!(
                "get_field must have at least 2 arguments, got {}",
                args.len()
            );
        }

        // Extract all field names (args[1..])
        let mut fields = Vec::with_capacity(args.len() - 1);
        for arg in &args[1..] {
            let field = match arg {
                Expr::Literal(lit, _) => self.new_ident_quoted_if_needs(lit.to_string()),
                _ => {
                    return internal_err!(
                        "get_field expects field arguments to be strings, but received: {:?}",
                        arg
                    );
                }
            };
            fields.push(field);
        }

        let root = match &args[0] {
            Expr::Column(col) => self.col_to_sql(col)?,
            Expr::ScalarFunction(struct_expr) => {
                self.scalar_function_to_sql(struct_expr.func.name(), &struct_expr.args)?
            }
            _ => {
                return internal_err!(
                    "get_field expects first argument to be column or scalar function, but received: {:?}",
                    &args[0]
                );
            }
        };
        // The column keeps its own node rather than being flattened into one compound
        // identifier with the field path, so a pass over the finished statement can
        // tell the column's relation qualifier from the fields after it. Both print
        // the same.
        let access_chain = fields
            .into_iter()
            .map(|field| ast::AccessExpr::Dot(ast::Expr::Identifier(field)))
            .collect();
        Ok(ast::Expr::CompoundFieldAccess {
            root: Box::new(root),
            access_chain,
        })
    }

    fn map_to_sql(&self, args: &[Expr]) -> Result<ast::Expr> {
        assert_eq_or_internal_err!(args.len(), 2, "map must have exactly 2 arguments");

        let ast::Expr::Array(Array { elem: keys, .. }) =
            self.expr_to_sql_with_nesting(&args[0])?
        else {
            return internal_err!(
                "map expects first argument to be an array, but received: {:?}",
                &args[0]
            );
        };

        let ast::Expr::Array(Array { elem: values, .. }) =
            self.expr_to_sql_with_nesting(&args[1])?
        else {
            return internal_err!(
                "map expects second argument to be an array, but received: {:?}",
                &args[1]
            );
        };

        let entries = keys
            .into_iter()
            .zip(values)
            .map(|(key, value)| ast::MapEntry {
                key: Box::new(key),
                value: Box::new(value),
            })
            .collect();

        Ok(ast::Expr::Map(ast::Map { entries }))
    }

    /// Whether this frame bound is an offset rather than `UNBOUNDED`/`CURRENT ROW`.
    fn bound_carries_offset(bound: &ast::WindowFrameBound) -> bool {
        matches!(
            bound,
            ast::WindowFrameBound::Preceding(Some(_))
                | ast::WindowFrameBound::Following(Some(_))
        )
    }

    /// One `ORDER BY` item for an analytic function, or two where the dialect
    /// cannot spell this NULL placement inside the frame it is being emitted in.
    ///
    /// `<expr> IS NULL` is false before true, so ordering it ascending puts NULLs
    /// last and descending puts them first — the key's own direction does not
    /// enter into it. The extra key cannot change which rows are peers, and so
    /// cannot change what a `RANGE` frame covers: it is derived from the same
    /// expression, so two rows agree on it whenever they agree on the key.
    fn window_sort_to_sql(
        &self,
        sort: &Sort,
        nulls_via_leading_key: bool,
    ) -> Result<Vec<ast::OrderByExpr>> {
        let item = self.sort_to_sql(sort)?;
        // The leading key evaluates the sort expression a second time, so a volatile
        // one could order by a different value than the key it is meant to place
        // NULLs within. Leave it as it renders today, which such a dialect refuses
        // loudly, rather than reorder the frame silently.
        if !nulls_via_leading_key || sort.expr.is_volatile() {
            return Ok(vec![item]);
        }
        let Some(dialect_default) =
            self.dialect.range_window_default_nulls_first(sort.asc)
        else {
            return Ok(vec![item]);
        };
        if sort.nulls_first == dialect_default {
            return Ok(vec![item]);
        }

        let nullness = ast::OrderByExpr {
            expr: ast::Expr::IsNull(Box::new(predicate_operand(
                self.expr_to_sql(&sort.expr)?,
            ))),
            options: OrderByOptions {
                sort: Some(if sort.nulls_first {
                    ast::OrderBySort::Desc
                } else {
                    ast::OrderBySort::Asc
                }),
                nulls_first: None,
            },
            with_fill: None,
        };
        let key = ast::OrderByExpr {
            expr: item.expr,
            options: OrderByOptions {
                sort: item.options.sort,
                nulls_first: None,
            },
            with_fill: item.with_fill,
        };
        Ok(vec![nullness, key])
    }

    pub fn sort_to_sql(&self, sort: &Sort) -> Result<ast::OrderByExpr> {
        let Sort {
            expr,
            asc,
            nulls_first,
        } = sort;
        let sql_parser_expr = self.expr_to_sql(expr)?;

        let nulls_first = if self.dialect.supports_nulls_first_in_sort() {
            Some(*nulls_first)
        } else {
            None
        };

        Ok(ast::OrderByExpr {
            expr: sql_parser_expr,
            options: OrderByOptions {
                sort: Some(if *asc {
                    ast::OrderBySort::Asc
                } else {
                    ast::OrderBySort::Desc
                }),
                nulls_first,
            },
            with_fill: None,
        })
    }

    fn ast_type_for_date64_in_cast(&self) -> ast::DataType {
        if self.dialect.use_timestamp_for_date64() {
            ast::DataType::Timestamp(None, TimezoneInfo::None)
        } else {
            ast::DataType::Datetime(None)
        }
    }

    /// The identifier components this dialect spells a column's qualifier with.
    ///
    /// A dialect that does not spell columns in full writes only the relation's
    /// last component, so two relations distinguished by schema or catalog are
    /// emitted — and therefore bound — identically. Anything reasoning about how a
    /// reference will resolve has to ask this rather than read the
    /// [`TableReference`], or it will disagree with what
    /// [`Self::col_to_sql`] actually writes.
    pub(crate) fn emitted_qualifier(&self, table_ref: &TableReference) -> Vec<String> {
        if self.dialect.full_qualified_col() {
            table_ref.to_vec()
        } else {
            vec![table_ref.table().to_string()]
        }
    }

    /// The column name this dialect writes for a reference to `name`.
    ///
    /// [`Self::col_to_sql`] passes every column name through
    /// [`super::dialect::Dialect::col_alias_overrides`] before emitting it — BigQuery rewrites
    /// `min(a)` to `min_40a_41`, since the original is not a legal identifier
    /// there. Anything reasoning about where an emitted reference binds has to
    /// ask for the rewritten form, or it compares a name the statement does not
    /// contain.
    pub(crate) fn emitted_column_name(&self, name: &str) -> Result<String> {
        Ok(self
            .dialect
            .col_alias_overrides(name)?
            .unwrap_or_else(|| name.to_string()))
    }

    /// The form of `ident` to compare two emitted identifiers by.
    ///
    /// Case is folded, so two identifiers differing only in case compare equal.
    /// Both sides are folded the same way, which makes this a case-*insensitive*
    /// comparison rather than a claim about which case any engine folds to —
    /// PostgreSQL and DuckDB fold to lower and Oracle to upper, and none of that
    /// changes the answer.
    ///
    /// Quoting is deliberately not consulted, though it looks like it should be:
    /// quoting preserves an identifier's case in *some* dialects and not others
    /// — DuckDB matches identifiers case-insensitively even when they are
    /// quoted, and BigQuery does the same for column names despite always
    /// emitting backticks — so the quote style the emitter chooses does not
    /// decide how the engine will bind what it wrote. Asking properly needs the
    /// dialect to say, which is spiceai/spiceai#13474.
    ///
    /// Until it can, folding unconditionally errs toward calling two identifiers
    /// the same. For a guard whose failure is letting an inner relation capture
    /// an outer reference, that is the direction that costs a pushdown — on a
    /// case-sensitive dialect, given two relations spelled alike — rather than
    /// rows.
    ///
    /// That holds only where treating two identifiers as one *refuses*, which is
    /// every comparison in the guard but one: deciding that a reference arrives
    /// at an enclosing body permits, and ends the enquiry, so folding there would
    /// drop unexamined a reference the emitted SQL binds elsewhere. That one
    /// comparison is exact and must stay so — see
    /// `Unparser::scope_names_relation`.
    pub(crate) fn identifier_comparison_key(&self, ident: &str) -> String {
        ident.to_lowercase()
    }

    /// [`Self::emitted_qualifier`] in the form two qualifiers are compared by.
    pub(crate) fn emitted_qualifier_key(
        &self,
        table_ref: &TableReference,
    ) -> Vec<String> {
        self.qualifier_key(&self.emitted_qualifier(table_ref))
    }

    /// [`Self::emitted_qualifier_key`] for a qualifier already emitted.
    ///
    /// Split out so a caller that has to look at the emitted spelling first —
    /// the invented-alias test does — keys that same value rather than building
    /// it a second time.
    pub(crate) fn qualifier_key(&self, emitted: &[String]) -> Vec<String> {
        emitted
            .iter()
            .map(|part| self.identifier_comparison_key(part))
            .collect()
    }

    /// The column name in the form two emitted references are compared by.
    ///
    /// The column counterpart of [`Self::emitted_qualifier_key`], composing the
    /// dialect's rewrite with the comparison fold once — so a third
    /// normalization added later has one place to go rather than every
    /// comparison site.
    pub(crate) fn emitted_column_key(&self, name: &str) -> Result<String> {
        Ok(self.identifier_comparison_key(&self.emitted_column_name(name)?))
    }

    /// [`Self::emitted_column_key`] of only the bytes of the emitted name the
    /// dialect's engine keeps ([`super::dialect::Dialect::identifier_max_length`]),
    /// cut on a character boundary as PostgreSQL cuts it. Two outputs of one derived
    /// table with the same key are one column to the query reading it by name.
    ///
    /// Only the check that a derived table's outputs can be told apart uses it.
    /// Matching a reference to an output keeps comparing whole names, so a reference
    /// is never bound to an output because the two share a prefix.
    pub(crate) fn emitted_output_name_key(&self, name: &str) -> Result<String> {
        let emitted = self.emitted_column_name(name)?;
        let kept = match self.dialect.identifier_max_length() {
            Some(max) if emitted.len() > max => {
                &emitted[..emitted.floor_char_boundary(max)]
            }
            _ => emitted.as_str(),
        };
        Ok(self.identifier_comparison_key(kept))
    }

    pub fn col_to_sql(&self, col: &Column) -> Result<ast::Expr> {
        let col_name = self.emitted_column_name(&col.name)?;

        if let Some(table_ref) = &col.relation {
            let mut id = self.emitted_qualifier(table_ref);
            id.push(col_name);
            return Ok(ast::Expr::CompoundIdentifier(
                id.iter()
                    .map(|i| self.new_ident_quoted_if_needs(i.to_string()))
                    .collect(),
            ));
        }
        Ok(ast::Expr::Identifier(
            self.new_ident_quoted_if_needs(col_name),
        ))
    }

    fn convert_bound(
        &self,
        bound: &datafusion_expr::window_frame::WindowFrameBound,
    ) -> Result<ast::WindowFrameBound> {
        match bound {
            datafusion_expr::window_frame::WindowFrameBound::Preceding(val) => {
                Ok(ast::WindowFrameBound::Preceding({
                    let val = self.scalar_to_sql(val)?;
                    if let ast::Expr::Value(ValueWithSpan {
                        value: ast::Value::Null,
                        span: _,
                    }) = &val
                    {
                        None
                    } else {
                        Some(Box::new(val))
                    }
                }))
            }
            datafusion_expr::window_frame::WindowFrameBound::Following(val) => {
                Ok(ast::WindowFrameBound::Following({
                    let val = self.scalar_to_sql(val)?;
                    if let ast::Expr::Value(ValueWithSpan {
                        value: ast::Value::Null,
                        span: _,
                    }) = &val
                    {
                        None
                    } else {
                        Some(Box::new(val))
                    }
                }))
            }
            datafusion_expr::window_frame::WindowFrameBound::CurrentRow => {
                Ok(ast::WindowFrameBound::CurrentRow)
            }
        }
    }

    pub(crate) fn function_args_to_sql(
        &self,
        args: &[Expr],
    ) -> Result<Vec<ast::FunctionArg>> {
        args.iter()
            .map(|e| {
                #[expect(deprecated)]
                if matches!(
                    e,
                    Expr::Wildcard {
                        qualifier: None,
                        ..
                    }
                ) {
                    Ok(ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Wildcard))
                } else {
                    self.expr_to_sql_with_nesting(e)
                        .map(|e| ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(e)))
                }
            })
            .collect::<Result<Vec<_>>>()
    }

    /// This function can create an identifier with or without quotes based on the dialect rules
    ///
    /// A quoted identifier holds `ident` written with the dialect's
    /// [`super::dialect::Dialect::quoted_identifier_escapes`]; compare it by
    /// [`Self::ident_name`], not by its value.
    pub(super) fn new_ident_quoted_if_needs(&self, ident: String) -> Ident {
        let quote_style = self.dialect.identifier_quote_style(&ident);
        let escapes = self.dialect.quoted_identifier_escapes();
        let escaped = |c: char| escapes.iter().find(|(from, _)| *from == c);
        let value =
            if quote_style.is_some() && ident.chars().any(|c| escaped(c).is_some()) {
                let mut written = String::with_capacity(ident.len());
                for c in ident.chars() {
                    match escaped(c) {
                        Some((_, text)) => written.push_str(text),
                        None => written.push(c),
                    }
                }
                written
            } else {
                ident
            };
        Ident {
            value,
            quote_style,
            span: Span::empty(),
        }
    }

    /// The name an identifier built by [`Self::new_ident_quoted_if_needs`]
    /// stands for: its value with the dialect's quoted-identifier escapes read
    /// back.
    pub(crate) fn ident_name<'a>(&self, ident: &'a Ident) -> Cow<'a, str> {
        let escapes = self.dialect.quoted_identifier_escapes();
        if ident.quote_style.is_none() || escapes.is_empty() {
            return Cow::Borrowed(&ident.value);
        }
        let mut name = String::with_capacity(ident.value.len());
        let mut rest = ident.value.as_str();
        while let Some(c) = rest.chars().next() {
            match escapes
                .iter()
                .find_map(|(from, text)| Some((*from, rest.strip_prefix(text)?)))
            {
                Some((from, after)) => {
                    name.push(from);
                    rest = after;
                }
                None => {
                    name.push(c);
                    rest = &rest[c.len_utf8()..];
                }
            }
        }
        Cow::Owned(name)
    }

    pub(super) fn new_ident_without_quote_style(&self, str: String) -> Ident {
        Ident {
            value: str,
            quote_style: None,
            span: Span::empty(),
        }
    }

    pub(super) fn binary_op_to_sql(
        &self,
        lhs: ast::Expr,
        rhs: ast::Expr,
        op: BinaryOperator,
    ) -> ast::Expr {
        binary(lhs, op, rhs)
    }

    /// Given an expression of the form `((a + b) * (c * d))`,
    /// the parenthesis is redundant if the precedence of the nested expression is already higher
    /// than the surrounding operators' precedence. The above expression would become
    /// `(a + b) * c * d`.
    ///
    /// Also note that when fetching the precedence of a nested expression, we ignore other nested
    /// expressions, so precedence of expr `(a * (b + c))` equals `*` and not `+`.
    fn remove_unnecessary_nesting(
        expr: ast::Expr,
        left_op: &BinaryOperator,
        right_op: &BinaryOperator,
    ) -> ast::Expr {
        crate::stack::maybe_grow(|| match expr {
            ast::Expr::Nested(nested) => {
                if is_redundant_nesting(&nested, left_op, right_op) {
                    Self::remove_unnecessary_nesting(*nested, left_op, right_op)
                } else {
                    ast::Expr::Nested(Box::new(Self::remove_unnecessary_nesting(
                        *nested, LOWEST, LOWEST,
                    )))
                }
            }
            ast::Expr::BinaryOp { left, op, right } => ast::Expr::BinaryOp {
                left: Box::new(Self::remove_unnecessary_nesting(*left, left_op, &op)),
                right: Box::new(Self::remove_unnecessary_nesting(*right, &op, right_op)),
                op,
            },
            ast::Expr::IsTrue(expr) => ast::Expr::IsTrue(Box::new(
                Self::remove_unnecessary_nesting(*expr, left_op, IS),
            )),
            ast::Expr::IsNotTrue(expr) => ast::Expr::IsNotTrue(Box::new(
                Self::remove_unnecessary_nesting(*expr, left_op, IS),
            )),
            ast::Expr::IsFalse(expr) => ast::Expr::IsFalse(Box::new(
                Self::remove_unnecessary_nesting(*expr, left_op, IS),
            )),
            ast::Expr::IsNotFalse(expr) => ast::Expr::IsNotFalse(Box::new(
                Self::remove_unnecessary_nesting(*expr, left_op, IS),
            )),
            ast::Expr::IsNull(expr) => ast::Expr::IsNull(Box::new(
                Self::remove_unnecessary_nesting(*expr, left_op, IS),
            )),
            ast::Expr::IsNotNull(expr) => ast::Expr::IsNotNull(Box::new(
                Self::remove_unnecessary_nesting(*expr, left_op, IS),
            )),
            ast::Expr::IsUnknown(expr) => ast::Expr::IsUnknown(Box::new(
                Self::remove_unnecessary_nesting(*expr, left_op, IS),
            )),
            ast::Expr::IsNotUnknown(expr) => ast::Expr::IsNotUnknown(Box::new(
                Self::remove_unnecessary_nesting(*expr, left_op, IS),
            )),
            _ => expr,
        })
    }

    pub(super) fn between_op_to_sql(
        &self,
        expr: ast::Expr,
        negated: bool,
        low: ast::Expr,
        high: ast::Expr,
    ) -> ast::Expr {
        ast::Expr::Between {
            expr: Box::new(expr),
            negated,
            low: Box::new(low),
            high: Box::new(high),
        }
    }

    fn op_to_sql(&self, op: &Operator) -> Result<BinaryOperator> {
        match op {
            Operator::Eq => Ok(BinaryOperator::Eq),
            Operator::NotEq => Ok(BinaryOperator::NotEq),
            Operator::Lt => Ok(BinaryOperator::Lt),
            Operator::LtEq => Ok(BinaryOperator::LtEq),
            Operator::Gt => Ok(BinaryOperator::Gt),
            Operator::GtEq => Ok(BinaryOperator::GtEq),
            Operator::Plus => Ok(BinaryOperator::Plus),
            Operator::Minus => Ok(BinaryOperator::Minus),
            Operator::Multiply => Ok(BinaryOperator::Multiply),
            Operator::Divide => Ok(self.dialect.division_operator()),
            Operator::Modulo => Ok(BinaryOperator::Modulo),
            Operator::And => Ok(BinaryOperator::And),
            Operator::Or => Ok(BinaryOperator::Or),
            Operator::IsDistinctFrom => not_impl_err!("unsupported operation: {op:?}"),
            Operator::IsNotDistinctFrom => not_impl_err!("unsupported operation: {op:?}"),
            Operator::RegexMatch => Ok(BinaryOperator::PGRegexMatch),
            Operator::RegexIMatch => Ok(BinaryOperator::PGRegexIMatch),
            Operator::RegexNotMatch => Ok(BinaryOperator::PGRegexNotMatch),
            Operator::RegexNotIMatch => Ok(BinaryOperator::PGRegexNotIMatch),
            Operator::ILikeMatch => Ok(BinaryOperator::PGILikeMatch),
            Operator::NotLikeMatch => Ok(BinaryOperator::PGNotLikeMatch),
            Operator::LikeMatch => Ok(BinaryOperator::PGLikeMatch),
            Operator::NotILikeMatch => Ok(BinaryOperator::PGNotILikeMatch),
            Operator::BitwiseAnd => Ok(BinaryOperator::BitwiseAnd),
            Operator::BitwiseOr => Ok(BinaryOperator::BitwiseOr),
            Operator::BitwiseXor => Ok(BinaryOperator::BitwiseXor),
            Operator::BitwiseShiftRight => Ok(BinaryOperator::PGBitwiseShiftRight),
            Operator::BitwiseShiftLeft => Ok(BinaryOperator::PGBitwiseShiftLeft),
            Operator::StringConcat => Ok(BinaryOperator::StringConcat),
            Operator::AtArrow => Ok(BinaryOperator::AtArrow),
            Operator::ArrowAt => Ok(BinaryOperator::ArrowAt),
            Operator::Arrow => Ok(BinaryOperator::Arrow),
            Operator::LongArrow => Ok(BinaryOperator::LongArrow),
            Operator::HashArrow => Ok(BinaryOperator::HashArrow),
            Operator::HashLongArrow => Ok(BinaryOperator::HashLongArrow),
            Operator::AtAt => Ok(BinaryOperator::AtAt),
            Operator::IntegerDivide => Ok(BinaryOperator::DuckIntegerDivide),
            Operator::HashMinus => Ok(BinaryOperator::HashMinus),
            Operator::AtQuestion => Ok(BinaryOperator::AtQuestion),
            Operator::Question => Ok(BinaryOperator::Question),
            Operator::QuestionAnd => Ok(BinaryOperator::QuestionAnd),
            Operator::QuestionPipe => Ok(BinaryOperator::QuestionPipe),
            Operator::Colon => Ok(BinaryOperator::Custom(":".to_owned())),
        }
    }

    /// The one type a set of operands compared together has to agree on, or
    /// `None` when they already agree or the dialect coerces the pair itself.
    fn agreed_operand_type(&self, operands: &[&Expr]) -> Option<DataType> {
        if !self.dialect.requires_explicit_comparison_coercion() {
            return None;
        }
        let types: Vec<DataType> = operands
            .iter()
            .map(|operand| self.resolved_data_type(operand))
            .collect::<Option<Vec<_>>>()?;
        let refused = types
            .iter()
            .any(|left| types.iter().any(|right| refuses_this_pair(left, right)));
        if !refused {
            return None;
        }
        types
            .iter()
            .skip(1)
            .try_fold(types.first()?.clone(), |common, next| {
                comparison_coercion(&common, next)
            })
    }

    /// `operand` unparsed, cast to `agreed` when it is not already that type.
    fn converged(&self, operand: &Expr, agreed: Option<&DataType>) -> Result<ast::Expr> {
        match agreed {
            Some(agreed) if self.resolved_data_type(operand).as_ref() != Some(agreed) => {
                self.expr_to_sql_inner(&Expr::Cast(Cast::new(
                    Box::new(operand.clone()),
                    agreed.clone(),
                )))
            }
            _ => self.expr_to_sql_inner(operand),
        }
    }

    /// Whether `expr` is a date, from the schema when one was supplied.
    fn is_date(&self, expr: &Expr) -> bool {
        matches!(self.resolved_data_type(expr), Some(DataType::Date32))
    }

    /// Renders a comparison whose operands the dialect will not coerce itself,
    /// with each side brought to the type DataFusion's own coercion picks.
    ///
    /// DataFusion leaves a mismatched comparison in the plan and coerces at
    /// execution: it reads a tz-naive timestamp against a tz-aware one as UTC,
    /// and text against a number by reading the text as that number. An engine
    /// with no common supertype for such a pair refuses the whole statement
    /// instead. `Ok(None)` leaves the comparison alone, which is every pair an
    /// engine handles on its own.
    fn agree_on_comparison(
        &self,
        left: &Expr,
        op: &Operator,
        right: &Expr,
    ) -> Result<Option<ast::Expr>> {
        if !self.dialect.requires_explicit_comparison_coercion()
            || !matches!(
                op,
                Operator::Eq
                    | Operator::NotEq
                    | Operator::Lt
                    | Operator::LtEq
                    | Operator::Gt
                    | Operator::GtEq
            )
        {
            return Ok(None);
        }

        let (Some(left_type), Some(right_type)) = (
            self.resolved_data_type(left),
            self.resolved_data_type(right),
        ) else {
            return Ok(None);
        };

        if !refuses_this_pair(&left_type, &right_type) {
            return Ok(None);
        }

        let Some(common) = comparison_coercion(&left_type, &right_type) else {
            return Ok(None);
        };

        let l = self.converged(left, Some(&common))?;
        let r = self.converged(right, Some(&common))?;
        let op = self.op_to_sql(op)?;
        Ok(Some(ast::Expr::Nested(Box::new(
            self.binary_op_to_sql(l, r, op),
        ))))
    }

    fn handle_timestamp<T: ArrowTemporalType>(
        &self,
        v: &ScalarValue,
        tz: Option<&Arc<str>>,
    ) -> Result<ast::Expr>
    where
        i64: From<T::Native>,
    {
        let DataType::Timestamp(time_unit, _) = T::DATA_TYPE else {
            return Err(internal_datafusion_err!(
                "Expected Timestamp, got {:?}",
                T::DATA_TYPE
            ));
        };

        let ts = if let Some(tz) = tz {
            let dt = v
                .to_array()?
                .as_any()
                .downcast_ref::<PrimitiveArray<T>>()
                .ok_or(internal_datafusion_err!(
                    "Failed to downcast type {v:?} to arrow array"
                ))?
                .value_as_datetime_with_tz(0, tz.parse()?)
                .ok_or(internal_datafusion_err!(
                    "Unable to convert {v:?} to DateTime"
                ))?;
            self.dialect.timestamp_with_tz_to_string(dt, time_unit)
        } else {
            v.to_array()?
                .as_any()
                .downcast_ref::<PrimitiveArray<T>>()
                .ok_or(internal_datafusion_err!(
                    "Failed to downcast type {v:?} to arrow array"
                ))?
                .value_as_datetime(0)
                .ok_or(internal_datafusion_err!(
                    "Unable to convert {v:?} to DateTime"
                ))?
                .to_string()
        };

        let ts = match self.dialect.timestamp_literal_max_subsecond_digits() {
            Some(max_digits) => truncate_subsecond_digits(&ts, max_digits),
            None => ts,
        };

        Ok(ast::Expr::Cast {
            kind: ast::CastKind::Cast,
            expr: Box::new(ast::Expr::value(SingleQuotedString(ts))),
            data_type: self.dialect.timestamp_cast_dtype(&time_unit, &tz.cloned()),
            format: None,
        })
    }

    fn handle_time<T: ArrowTemporalType>(&self, v: &ScalarValue) -> Result<ast::Expr>
    where
        i64: From<T::Native>,
    {
        let time = v
            .to_array()?
            .as_any()
            .downcast_ref::<PrimitiveArray<T>>()
            .ok_or(internal_datafusion_err!(
                "Failed to downcast type {v:?} to arrow array"
            ))?
            .value_as_time(0)
            .ok_or(internal_datafusion_err!("Unable to convert {v:?} to Time"))?
            .to_string();
        Ok(ast::Expr::Cast {
            kind: ast::CastKind::Cast,
            expr: Box::new(ast::Expr::value(SingleQuotedString(time))),
            data_type: ast::DataType::Time(None, TimezoneInfo::None),
            format: None,
        })
    }

    // Explicit type cast on ast::Expr::Value is not needed by underlying engine for certain types
    // For example: CAST(Utf8("binary_value") AS Binary) and  CAST(Utf8("dictionary_value") AS Dictionary)
    fn cast_to_sql(&self, expr: &Expr, field: &FieldRef) -> Result<ast::Expr> {
        let inner_expr = self.expr_to_sql_inner(expr)?;
        let data_type = field.data_type();
        // `expr AT TIME ZONE 'tz'` is planned as CAST(expr AS Timestamp(_, Some(tz))).
        // Render it faithfully (e.g. `AT TIME ZONE` or `CONVERT_TIMEZONE`) so the zone
        // name survives, instead of a bare `CAST(... AS TIMESTAMP WITH TIME ZONE)` that
        // silently drops it and changes the meaning on the remote engine.
        if let DataType::Timestamp(_, Some(tz)) = data_type {
            // Dialects write the zone as a plain string literal. No valid zone
            // name or offset holds a quote or a backslash.
            if tz.contains(['\'', '\\']) {
                return not_impl_err!(
                    "A time zone that holds a quote or a backslash cannot be written as SQL"
                );
            }
            if let Some(at_tz) =
                self.dialect.timestamp_at_time_zone_to_sql_with_input_type(
                    inner_expr.clone(),
                    self.resolved_data_type(expr).as_ref(),
                    tz.as_ref(),
                )
            {
                return Ok(at_tz);
            }
        }
        // Casting text to a timestamp *parses* it, and engines disagree about what
        // text they accept, so the dialect gets to spell the parse. BigQuery is the
        // reason: its `DATETIME` cast refuses every zone marker its `TIMESTAMP`
        // cast accepts, and neither takes more than six sub-second digits.
        //
        // `Date64` is served here rather than by the date hook below. It carries
        // a time of day and renders as `DATETIME`, so the *date* parse — which
        // yields a `DATE` — would drop that time; but leaving it with a plain
        // cast is not the answer either. Measured against BigQuery, the bare form
        // is refused outright:
        //
        //   CAST('2025-01-01T09:00:00.240314144Z' AS DATETIME)
        //     -> Invalid datetime string "2025-01-01T09:00:00.240314144Z"
        //   DATETIME(TIMESTAMP(REGEXP_REPLACE(…)))
        //     -> 2025-01-01 09:00:00.240314
        //
        // which is the same failure this hook exists to remove, so it takes the
        // zone-less timestamp parse — exactly what `DATETIME` is here.
        if matches!(data_type, DataType::Timestamp(_, _) | DataType::Date64)
            && let tz = match data_type {
                DataType::Timestamp(_, tz) => tz.as_ref(),
                _ => None,
            }
            && self
                .resolved_data_type(expr)
                .is_some_and(|resolved| resolved.is_string())
            && let Some(parsed) = self
                .dialect
                .string_to_timestamp_to_sql(inner_expr.clone(), tz)
        {
            return Ok(parsed);
        }
        // Casting text to a date *parses* it too, and by a different rule than
        // the timestamp cast above: an engine may accept a zone marker in one and
        // refuse it in the other, so the dialect spells this parse separately.
        //
        // `Date32` only. `Date64` carries a time of day and is rendered as
        // `DATETIME` (or `TIMESTAMP`) by `ast_type_for_date64_in_cast`, so
        // sending it through a parser that yields a `DATE` would drop the time
        // and change the column's SQL type — quietly. It keeps the cast path it
        // already had; the timestamp hook above is the one that serves it.
        if matches!(data_type, DataType::Date32)
            && self
                .resolved_data_type(expr)
                .is_some_and(|resolved| resolved.is_string())
            && let Some(parsed) = self.dialect.string_to_date_to_sql(inner_expr.clone())
        {
            return Ok(parsed);
        }
        // Casting a date to an integer yields its day number, which some dialects
        // spell as a function because they refuse the cast.
        if data_type.is_integer()
            && self.is_date(expr)
            && let Some(day_number) =
                self.dialect.date_to_integer_to_sql(inner_expr.clone())
        {
            return Ok(day_number);
        }
        match inner_expr {
            ast::Expr::Value(_) => match data_type {
                DataType::Dictionary(_, _) | DataType::Binary | DataType::BinaryView
                    if field.metadata().is_empty() =>
                {
                    Ok(inner_expr)
                }
                _ => Ok(ast::Expr::Cast {
                    kind: ast::CastKind::Cast,
                    expr: Box::new(inner_expr),
                    data_type: self.arrow_dtype_to_ast_dtype(field)?,
                    format: None,
                }),
            },
            _ => Ok(ast::Expr::Cast {
                kind: ast::CastKind::Cast,
                expr: Box::new(inner_expr),
                data_type: self.arrow_dtype_to_ast_dtype(field)?,
                format: None,
            }),
        }
    }

    /// The `ESCAPE` character of a `LIKE`, written the way the dialect writes a
    /// string literal, so that `ESCAPE '\'` stays one literal in an engine that
    /// reads `\` as an escape.
    fn escape_char_to_sql(&self, c: char) -> Box<ast::Expr> {
        let c = c.to_string();
        Box::new(
            self.dialect
                .string_literal_to_sql(&c)
                .unwrap_or_else(|| ast::Expr::value(SingleQuotedString(c))),
        )
    }

    /// DataFusion ScalarValues sometimes require a ast::Expr to construct.
    /// For example ScalarValue::Date32(d) corresponds to the ast::Expr CAST('datestr' as DATE)
    fn scalar_to_sql(&self, v: &ScalarValue) -> Result<ast::Expr> {
        match v {
            ScalarValue::Null => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::Boolean(Some(b)) => {
                Ok(ast::Expr::value(ast::Value::Boolean(b.to_owned())))
            }
            ScalarValue::Boolean(None) => Ok(ast::Expr::value(ast::Value::Null)),
            // `{:E}`, like `{}`, prints the fewest digits that read back as the
            // same value.
            ScalarValue::Float16(Some(f)) => {
                let f_val = match self.dialect.float_literal_style() {
                    FloatLiteralStyle::Scientific => format!("{f:E}"),
                    FloatLiteralStyle::Decimal => f.to_string(),
                };
                Ok(ast::Expr::value(ast::Value::Number(f_val, false)))
            }
            ScalarValue::Float16(None) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::Float32(Some(f)) => {
                let f_val = match (self.dialect.float_literal_style(), f.fract()) {
                    (FloatLiteralStyle::Scientific, _) => format!("{f:E}"),
                    (FloatLiteralStyle::Decimal, 0.0) => format!("{f:.1}"),
                    (FloatLiteralStyle::Decimal, _) => format!("{f}"),
                };
                Ok(ast::Expr::value(ast::Value::Number(f_val, false)))
            }
            ScalarValue::Float32(None) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::Float64(Some(f)) => {
                let f_val = match (self.dialect.float_literal_style(), f.fract()) {
                    (FloatLiteralStyle::Scientific, _) => format!("{f:E}"),
                    (FloatLiteralStyle::Decimal, 0.0) => format!("{f:.1}"),
                    (FloatLiteralStyle::Decimal, _) => format!("{f}"),
                };
                Ok(ast::Expr::value(ast::Value::Number(f_val, false)))
            }
            ScalarValue::Float64(None) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::Decimal32(Some(value), precision, scale) => {
                Ok(ast::Expr::value(ast::Value::Number(
                    Decimal32Type::format_decimal(*value, *precision, *scale),
                    false,
                )))
            }
            ScalarValue::Decimal32(None, ..) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::Decimal64(Some(value), precision, scale) => {
                Ok(ast::Expr::value(ast::Value::Number(
                    Decimal64Type::format_decimal(*value, *precision, *scale),
                    false,
                )))
            }
            ScalarValue::Decimal64(None, ..) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::Decimal128(Some(value), precision, scale) => {
                Ok(ast::Expr::value(ast::Value::Number(
                    Decimal128Type::format_decimal(*value, *precision, *scale),
                    false,
                )))
            }
            ScalarValue::Decimal128(None, ..) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::Decimal256(Some(value), precision, scale) => {
                Ok(ast::Expr::value(ast::Value::Number(
                    Decimal256Type::format_decimal(*value, *precision, *scale),
                    false,
                )))
            }
            ScalarValue::Decimal256(None, ..) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::Int8(Some(i)) => {
                Ok(ast::Expr::value(ast::Value::Number(i.to_string(), false)))
            }
            ScalarValue::Int8(None) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::Int16(Some(i)) => {
                Ok(ast::Expr::value(ast::Value::Number(i.to_string(), false)))
            }
            ScalarValue::Int16(None) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::Int32(Some(i)) => {
                Ok(ast::Expr::value(ast::Value::Number(i.to_string(), false)))
            }
            ScalarValue::Int32(None) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::Int64(Some(i)) => {
                Ok(ast::Expr::value(ast::Value::Number(i.to_string(), false)))
            }
            ScalarValue::Int64(None) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::UInt8(Some(ui)) => {
                Ok(ast::Expr::value(ast::Value::Number(ui.to_string(), false)))
            }
            ScalarValue::UInt8(None) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::UInt16(Some(ui)) => {
                Ok(ast::Expr::value(ast::Value::Number(ui.to_string(), false)))
            }
            ScalarValue::UInt16(None) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::UInt32(Some(ui)) => {
                Ok(ast::Expr::value(ast::Value::Number(ui.to_string(), false)))
            }
            ScalarValue::UInt32(None) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::UInt64(Some(ui)) => {
                Ok(ast::Expr::value(ast::Value::Number(ui.to_string(), false)))
            }
            ScalarValue::UInt64(None) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::Utf8(Some(str))
            | ScalarValue::Utf8View(Some(str))
            | ScalarValue::LargeUtf8(Some(str)) => {
                if let Some(expr) = self.dialect.string_literal_to_sql(str) {
                    return Ok(expr);
                }
                Ok(ast::Expr::value(SingleQuotedString(str.to_string())))
            }
            ScalarValue::Utf8(None)
            | ScalarValue::Utf8View(None)
            | ScalarValue::LargeUtf8(None) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::Binary(Some(bin))
            | ScalarValue::BinaryView(Some(bin))
            | ScalarValue::LargeBinary(Some(bin))
            | ScalarValue::FixedSizeBinary(_, Some(bin)) => {
                let hex = bin
                    .iter()
                    .flat_map(|x| {
                        const HEX: [char; 16] = [
                            '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b',
                            'c', 'd', 'e', 'f',
                        ];
                        let (hi, lo) = (((*x >> 4) & 0xfu8), (*x & 0xfu8));
                        [HEX[hi as usize], HEX[lo as usize]]
                    })
                    .collect::<String>();
                Ok(ast::Expr::value(ast::Value::HexStringLiteral(hex)))
            }
            ScalarValue::Binary(None)
            | ScalarValue::BinaryView(None)
            | ScalarValue::FixedSizeBinary(_, None)
            | ScalarValue::LargeBinary(None) => Ok(ast::Expr::value(ast::Value::Null)),
            // The values of a NULL list are empty, so it would be written as `[]`. That is
            // right only in an `UNNEST`, see `unnest_array_to_sql`.
            ScalarValue::FixedSizeList(_)
            | ScalarValue::List(_)
            | ScalarValue::LargeList(_)
            | ScalarValue::ListView(_)
            | ScalarValue::LargeListView(_)
            | ScalarValue::Struct(_)
            | ScalarValue::Map(_)
                if v.is_null() =>
            {
                Ok(ast::Expr::value(ast::Value::Null))
            }
            ScalarValue::FixedSizeList(a) => self.scalar_value_list_to_sql(a.values()),
            ScalarValue::List(a) => self.scalar_value_list_to_sql(a.values()),
            ScalarValue::LargeList(a) => self.scalar_value_list_to_sql(a.values()),
            ScalarValue::ListView(a) => self.scalar_value_list_to_sql(a.values()),
            ScalarValue::LargeListView(a) => self.scalar_value_list_to_sql(a.values()),
            ScalarValue::Date32(Some(_)) => {
                let date = v
                    .to_array()?
                    .as_any()
                    .downcast_ref::<Date32Array>()
                    .ok_or(internal_datafusion_err!(
                        "Unable to downcast to Date32 from Date32 scalar"
                    ))?
                    .value_as_date(0)
                    .ok_or(internal_datafusion_err!(
                        "Unable to convert Date32 to NaiveDate"
                    ))?;

                // The literal is spelled as a cast, so its target type has to be
                // the one the dialect gives an `Expr::Cast` to `Date32`: an engine
                // that reads `DATE` as a number (SQLite gives the type name
                // numeric affinity, so `CAST('1994-01-01' AS DATE)` is `1994`)
                // compares it against a text column wrongly, while the same
                // date written as a `Cast` expression renders `TEXT` and
                // compares right.
                Ok(ast::Expr::Cast {
                    kind: ast::CastKind::Cast,
                    expr: Box::new(ast::Expr::value(SingleQuotedString(
                        date.to_string(),
                    ))),
                    data_type: self.dialect.date32_cast_dtype(),
                    format: None,
                })
            }
            ScalarValue::Date32(None) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::Date64(Some(_)) => {
                let datetime = v
                    .to_array()?
                    .as_any()
                    .downcast_ref::<Date64Array>()
                    .ok_or(internal_datafusion_err!(
                        "Unable to downcast to Date64 from Date64 scalar"
                    ))?
                    .value_as_datetime(0)
                    .ok_or(internal_datafusion_err!(
                        "Unable to convert Date64 to NaiveDateTime"
                    ))?;

                Ok(ast::Expr::Cast {
                    kind: ast::CastKind::Cast,
                    expr: Box::new(ast::Expr::value(SingleQuotedString(
                        datetime.to_string(),
                    ))),
                    data_type: self.ast_type_for_date64_in_cast(),
                    format: None,
                })
            }
            ScalarValue::Date64(None) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::Time32Second(Some(_t)) => {
                self.handle_time::<Time32SecondType>(v)
            }
            ScalarValue::Time32Second(None) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::Time32Millisecond(Some(_t)) => {
                self.handle_time::<Time32MillisecondType>(v)
            }
            ScalarValue::Time32Millisecond(None) => {
                Ok(ast::Expr::value(ast::Value::Null))
            }
            ScalarValue::Time64Microsecond(Some(_t)) => {
                self.handle_time::<Time64MicrosecondType>(v)
            }
            ScalarValue::Time64Microsecond(None) => {
                Ok(ast::Expr::value(ast::Value::Null))
            }
            ScalarValue::Time64Nanosecond(Some(_t)) => {
                self.handle_time::<Time64NanosecondType>(v)
            }
            ScalarValue::Time64Nanosecond(None) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::TimestampSecond(Some(_ts), tz) => {
                self.handle_timestamp::<TimestampSecondType>(v, tz.as_ref())
            }
            ScalarValue::TimestampSecond(None, _) => {
                Ok(ast::Expr::value(ast::Value::Null))
            }
            ScalarValue::TimestampMillisecond(Some(_ts), tz) => {
                self.handle_timestamp::<TimestampMillisecondType>(v, tz.as_ref())
            }
            ScalarValue::TimestampMillisecond(None, _) => {
                Ok(ast::Expr::value(ast::Value::Null))
            }
            ScalarValue::TimestampMicrosecond(Some(_ts), tz) => {
                self.handle_timestamp::<TimestampMicrosecondType>(v, tz.as_ref())
            }
            ScalarValue::TimestampMicrosecond(None, _) => {
                Ok(ast::Expr::value(ast::Value::Null))
            }
            ScalarValue::TimestampNanosecond(Some(_ts), tz) => {
                self.handle_timestamp::<TimestampNanosecondType>(v, tz.as_ref())
            }
            ScalarValue::TimestampNanosecond(None, _) => {
                Ok(ast::Expr::value(ast::Value::Null))
            }
            ScalarValue::IntervalYearMonth(Some(_))
            | ScalarValue::IntervalDayTime(Some(_))
            | ScalarValue::IntervalMonthDayNano(Some(_)) => {
                self.interval_scalar_to_sql(v)
            }
            ScalarValue::IntervalYearMonth(None) => {
                Ok(ast::Expr::value(ast::Value::Null))
            }
            ScalarValue::IntervalDayTime(None) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::IntervalMonthDayNano(None) => {
                Ok(ast::Expr::value(ast::Value::Null))
            }
            ScalarValue::DurationSecond(Some(_d)) => {
                not_impl_err!("Unsupported scalar: {v:?}")
            }
            ScalarValue::DurationSecond(None) => Ok(ast::Expr::value(ast::Value::Null)),
            ScalarValue::DurationMillisecond(Some(_d)) => {
                not_impl_err!("Unsupported scalar: {v:?}")
            }
            ScalarValue::DurationMillisecond(None) => {
                Ok(ast::Expr::value(ast::Value::Null))
            }
            ScalarValue::DurationMicrosecond(Some(_d)) => {
                not_impl_err!("Unsupported scalar: {v:?}")
            }
            ScalarValue::DurationMicrosecond(None) => {
                Ok(ast::Expr::value(ast::Value::Null))
            }
            ScalarValue::DurationNanosecond(Some(_d)) => {
                not_impl_err!("Unsupported scalar: {v:?}")
            }
            ScalarValue::DurationNanosecond(None) => {
                Ok(ast::Expr::value(ast::Value::Null))
            }
            ScalarValue::Struct(_) => not_impl_err!("Unsupported scalar: {v:?}"),
            ScalarValue::Map(_) => not_impl_err!("Unsupported scalar: {v:?}"),
            ScalarValue::Union(..) => not_impl_err!("Unsupported scalar: {v:?}"),
            ScalarValue::Dictionary(_k, v) => self.scalar_to_sql(v),
            ScalarValue::RunEndEncoded(_, _, v) => self.scalar_to_sql(v),
        }
    }

    /// MySQL requires INTERVAL sql to be in the format: INTERVAL 1 YEAR + INTERVAL 1 MONTH + INTERVAL 1 DAY etc
    /// `<https://dev.mysql.com/doc/refman/8.4/en/expressions.html#temporal-intervals>`
    /// Interval sequence can't be wrapped in brackets - (INTERVAL 1 YEAR + INTERVAL 1 MONTH ...) so we need to generate
    /// a single INTERVAL expression so it works correct for interval subtraction cases
    /// MySQL supports the DAY_MICROSECOND unit type (format is DAYS HOURS:MINUTES:SECONDS.MICROSECONDS), but it is not supported by sqlparser
    /// so we calculate the best single interval to represent the provided duration
    fn interval_to_mysql_expr(
        &self,
        months: i32,
        days: i32,
        microseconds: i64,
    ) -> Result<ast::Expr> {
        // MONTH only
        if months != 0 && days == 0 && microseconds == 0 {
            let interval = Interval {
                value: Box::new(ast::Expr::value(ast::Value::Number(
                    months.to_string(),
                    false,
                ))),
                leading_field: Some(ast::DateTimeField::Month),
                leading_precision: None,
                last_field: None,
                fractional_seconds_precision: None,
            };
            return Ok(ast::Expr::Interval(interval));
        } else if months != 0 {
            return not_impl_err!(
                "Unsupported Interval scalar with both Month and DayTime for IntervalStyle::MySQL"
            );
        }

        // DAY only
        if microseconds == 0 {
            let interval = Interval {
                value: Box::new(ast::Expr::value(ast::Value::Number(
                    days.to_string(),
                    false,
                ))),
                leading_field: Some(ast::DateTimeField::Day),
                leading_precision: None,
                last_field: None,
                fractional_seconds_precision: None,
            };
            return Ok(ast::Expr::Interval(interval));
        }

        // Calculate the best single interval to represent the provided days and microseconds

        let microseconds = microseconds + (days as i64 * 24 * 60 * 60 * 1_000_000);

        if microseconds % 1_000_000 != 0 {
            let interval = Interval {
                value: Box::new(ast::Expr::value(ast::Value::Number(
                    microseconds.to_string(),
                    false,
                ))),
                leading_field: Some(ast::DateTimeField::Microsecond),
                leading_precision: None,
                last_field: None,
                fractional_seconds_precision: None,
            };
            return Ok(ast::Expr::Interval(interval));
        }

        let secs = microseconds / 1_000_000;

        if secs % 60 != 0 {
            let interval = Interval {
                value: Box::new(ast::Expr::value(ast::Value::Number(
                    secs.to_string(),
                    false,
                ))),
                leading_field: Some(ast::DateTimeField::Second),
                leading_precision: None,
                last_field: None,
                fractional_seconds_precision: None,
            };
            return Ok(ast::Expr::Interval(interval));
        }

        let mins = secs / 60;

        if mins % 60 != 0 {
            let interval = Interval {
                value: Box::new(ast::Expr::value(ast::Value::Number(
                    mins.to_string(),
                    false,
                ))),
                leading_field: Some(ast::DateTimeField::Minute),
                leading_precision: None,
                last_field: None,
                fractional_seconds_precision: None,
            };
            return Ok(ast::Expr::Interval(interval));
        }

        let hours = mins / 60;

        if hours % 24 != 0 {
            let interval = Interval {
                value: Box::new(ast::Expr::value(ast::Value::Number(
                    hours.to_string(),
                    false,
                ))),
                leading_field: Some(ast::DateTimeField::Hour),
                leading_precision: None,
                last_field: None,
                fractional_seconds_precision: None,
            };
            return Ok(ast::Expr::Interval(interval));
        }

        let days = hours / 24;

        let interval = Interval {
            value: Box::new(ast::Expr::value(ast::Value::Number(
                days.to_string(),
                false,
            ))),
            leading_field: Some(ast::DateTimeField::Day),
            leading_precision: None,
            last_field: None,
            fractional_seconds_precision: None,
        };
        Ok(ast::Expr::Interval(interval))
    }

    fn interval_scalar_to_sql(&self, v: &ScalarValue) -> Result<ast::Expr> {
        match self.dialect.interval_style() {
            IntervalStyle::PostgresVerbose => {
                let wrap_array = v.to_array()?;
                let Some(result) = array_value_to_string(&wrap_array, 0).ok() else {
                    return internal_err!(
                        "Unable to convert interval scalar value to string"
                    );
                };
                let interval = Interval {
                    value: Box::new(ast::Expr::value(SingleQuotedString(
                        result.to_uppercase(),
                    ))),
                    leading_field: None,
                    leading_precision: None,
                    last_field: None,
                    fractional_seconds_precision: None,
                };
                Ok(ast::Expr::Interval(interval))
            }
            // If the interval standard is SQLStandard, implement a simple unparse logic
            IntervalStyle::SQLStandard => match v {
                ScalarValue::IntervalYearMonth(Some(v)) => {
                    let interval = Interval {
                        value: Box::new(ast::Expr::value(SingleQuotedString(
                            v.to_string(),
                        ))),
                        leading_field: Some(ast::DateTimeField::Month),
                        leading_precision: None,
                        last_field: None,
                        fractional_seconds_precision: None,
                    };
                    Ok(ast::Expr::Interval(interval))
                }
                ScalarValue::IntervalDayTime(Some(v)) => {
                    let days = v.days;
                    let secs = v.milliseconds / 1_000;
                    let mins = secs / 60;
                    let hours = mins / 60;

                    let secs = secs - (mins * 60);
                    let mins = mins - (hours * 60);

                    let millis = v.milliseconds % 1_000;
                    let interval = Interval {
                        value: Box::new(ast::Expr::value(SingleQuotedString(format!(
                            "{days} {hours}:{mins}:{secs}.{millis:3}"
                        )))),
                        leading_field: Some(ast::DateTimeField::Day),
                        leading_precision: None,
                        last_field: Some(ast::DateTimeField::Second),
                        fractional_seconds_precision: None,
                    };
                    Ok(ast::Expr::Interval(interval))
                }
                ScalarValue::IntervalMonthDayNano(Some(v)) => {
                    if v.months >= 0 && v.days == 0 && v.nanoseconds == 0 {
                        let interval = Interval {
                            value: Box::new(ast::Expr::value(SingleQuotedString(
                                v.months.to_string(),
                            ))),
                            leading_field: Some(ast::DateTimeField::Month),
                            leading_precision: None,
                            last_field: None,
                            fractional_seconds_precision: None,
                        };
                        Ok(ast::Expr::Interval(interval))
                    } else if v.months == 0 && v.nanoseconds % 1_000_000 == 0 {
                        let days = v.days;
                        let secs = v.nanoseconds / 1_000_000_000;
                        let mins = secs / 60;
                        let hours = mins / 60;

                        let secs = secs - (mins * 60);
                        let mins = mins - (hours * 60);

                        let millis = (v.nanoseconds % 1_000_000_000) / 1_000_000;

                        let interval = Interval {
                            value: Box::new(ast::Expr::value(SingleQuotedString(
                                format!("{days} {hours}:{mins}:{secs}.{millis:03}"),
                            ))),
                            leading_field: Some(ast::DateTimeField::Day),
                            leading_precision: None,
                            last_field: Some(ast::DateTimeField::Second),
                            fractional_seconds_precision: None,
                        };
                        Ok(ast::Expr::Interval(interval))
                    } else {
                        not_impl_err!(
                            "Unsupported IntervalMonthDayNano scalar with both Month and DayTime for IntervalStyle::SQLStandard"
                        )
                    }
                }
                _ => not_impl_err!(
                    "Unsupported ScalarValue for Interval conversion: {v:?}"
                ),
            },
            IntervalStyle::MySQL => match v {
                ScalarValue::IntervalYearMonth(Some(v)) => {
                    self.interval_to_mysql_expr(*v, 0, 0)
                }
                ScalarValue::IntervalDayTime(Some(v)) => {
                    self.interval_to_mysql_expr(0, v.days, v.milliseconds as i64 * 1_000)
                }
                ScalarValue::IntervalMonthDayNano(Some(v)) => {
                    if v.nanoseconds % 1_000 != 0 {
                        return not_impl_err!(
                            "Unsupported IntervalMonthDayNano scalar with nanoseconds precision for IntervalStyle::MySQL"
                        );
                    }
                    self.interval_to_mysql_expr(v.months, v.days, v.nanoseconds / 1_000)
                }
                _ => not_impl_err!(
                    "Unsupported ScalarValue for Interval conversion: {v:?}"
                ),
            },
        }
    }

    /// Converts an UNNEST operation to an AST expression by wrapping it as a function call,
    /// since there is no direct representation for UNNEST in the AST.
    fn unnest_to_sql(&self, unnest: &Unnest) -> Result<ast::Expr> {
        let array = self.unnest_array_to_sql(&unnest.expr)?;
        let args = vec![ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(array))];

        Ok(ast::Expr::Function(Function {
            name: ObjectName::from(vec![Ident {
                value: "UNNEST".to_string(),
                quote_style: None,
                span: Span::empty(),
            }]),
            args: ast::FunctionArguments::List(ast::FunctionArgumentList {
                duplicate_treatment: None,
                args,
                clauses: vec![],
            }),
            filter: None,
            null_treatment: None,
            over: None,
            within_group: vec![],
            parameters: ast::FunctionArguments::None,
            uses_odbc_syntax: false,
        }))
    }

    fn arrow_dtype_to_ast_dtype(&self, field: &FieldRef) -> Result<ast::DataType> {
        let data_type = field.data_type();
        match data_type {
            DataType::Null => {
                not_impl_err!("Unsupported DataType: conversion: {data_type}")
            }
            DataType::Boolean => Ok(ast::DataType::Bool),
            DataType::Int8 => Ok(self.dialect.int8_cast_dtype()),
            DataType::Int16 => Ok(ast::DataType::SmallInt(None)),
            DataType::Int32 => Ok(self.dialect.int32_cast_dtype()),
            DataType::Int64 => Ok(self.dialect.int64_cast_dtype()),
            DataType::UInt8 => Ok(ast::DataType::TinyIntUnsigned(None)),
            DataType::UInt16 => Ok(ast::DataType::SmallIntUnsigned(None)),
            DataType::UInt32 => Ok(ast::DataType::IntegerUnsigned(None)),
            DataType::UInt64 => Ok(ast::DataType::BigIntUnsigned(None)),
            DataType::Float16 => {
                not_impl_err!("Unsupported DataType: conversion: {data_type}")
            }
            DataType::Float32 => Ok(ast::DataType::Float(ast::ExactNumberInfo::None)),
            DataType::Float64 => Ok(self.dialect.float64_ast_dtype()),
            DataType::Timestamp(time_unit, tz) => {
                Ok(self.dialect.timestamp_cast_dtype(time_unit, tz))
            }
            DataType::Date32 => Ok(self.dialect.date32_cast_dtype()),
            DataType::Date64 => Ok(self.ast_type_for_date64_in_cast()),
            DataType::Time32(_) => {
                not_impl_err!("Unsupported DataType: conversion: {data_type}")
            }
            DataType::Time64(_) => {
                not_impl_err!("Unsupported DataType: conversion: {data_type}")
            }
            DataType::Duration(_) => {
                not_impl_err!("Unsupported DataType: conversion: {data_type}")
            }
            DataType::Interval(_) => Ok(ast::DataType::Interval {
                fields: None,
                precision: None,
            }),
            DataType::Binary => {
                not_impl_err!("Unsupported DataType: conversion: {data_type}")
            }
            DataType::FixedSizeBinary(_) => {
                not_impl_err!("Unsupported DataType: conversion: {data_type}")
            }
            DataType::LargeBinary => {
                not_impl_err!("Unsupported DataType: conversion: {data_type}")
            }
            DataType::BinaryView => {
                not_impl_err!("Unsupported DataType: conversion: {data_type}")
            }
            DataType::Utf8 => Ok(self.dialect.utf8_cast_dtype()),
            DataType::LargeUtf8 => Ok(self.dialect.large_utf8_cast_dtype()),
            DataType::Utf8View => Ok(self.dialect.utf8_cast_dtype()),
            DataType::List(_) => {
                not_impl_err!("Unsupported DataType: conversion: {data_type}")
            }
            DataType::FixedSizeList(_, _) => {
                not_impl_err!("Unsupported DataType: conversion: {data_type}")
            }
            DataType::LargeList(_) => {
                not_impl_err!("Unsupported DataType: conversion: {data_type}")
            }
            DataType::ListView(_) => {
                not_impl_err!("Unsupported DataType: conversion: {data_type}")
            }
            DataType::LargeListView(_) => {
                not_impl_err!("Unsupported DataType: conversion: {data_type}")
            }
            DataType::Struct(_) => {
                not_impl_err!("Unsupported DataType: conversion: {data_type}")
            }
            DataType::Union(_, _) => {
                not_impl_err!("Unsupported DataType: conversion: {data_type}")
            }
            DataType::Dictionary(_, val) => {
                self.arrow_dtype_to_ast_dtype(&val.clone().into_nullable_field_ref())
            }
            DataType::RunEndEncoded(_, val) => self.arrow_dtype_to_ast_dtype(val),
            DataType::Decimal32(precision, scale)
            | DataType::Decimal64(precision, scale)
            | DataType::Decimal128(precision, scale)
            | DataType::Decimal256(precision, scale) => {
                let mut new_precision = *precision as u64;
                let mut new_scale = *scale as u64;
                if *scale < 0 {
                    new_precision = (*precision as i16 - *scale as i16) as u64;
                    new_scale = 0
                }

                Ok(self
                    .dialect
                    .decimal_type_to_sql(new_precision, new_scale as i64)
                    .unwrap_or(ast::DataType::Decimal(
                        ast::ExactNumberInfo::PrecisionAndScale(
                            new_precision,
                            new_scale as i64,
                        ),
                    )))
            }
            DataType::Map(_, _) => {
                not_impl_err!("Unsupported DataType: conversion: {data_type}")
            }
        }
    }
}

/// The name to write for an aggregate, which is its DataFusion name except
/// where another engine reads that name differently or not at all. DataFusion
/// names sample standard deviation `stddev` and sample variance `var`, but
/// MySQL's `STDDEV` is the population figure, and neither PostgreSQL nor MySQL
/// has a `var`. `stddev_samp` and `var_samp` are the SQL standard's names for
/// the sample figures, and the built-in aggregates carry them as aliases.
///
/// The standard name is written only when this aggregate carries it as an
/// alias. A user-registered `stddev` or `var` without it keeps its own name,
/// since the standard name would plan back to the built-in instead.
fn aggregate_sql_name(func: &AggregateUDF) -> &str {
    let name = func.name();
    let standard = match name {
        "stddev" => "stddev_samp",
        "var" => "var_samp",
        _ => return name,
    };
    if func.aliases().iter().any(|alias| alias == standard) {
        standard
    } else {
        name
    }
}

/// Whether an engine that splits these two types is known to refuse the pair
/// outright rather than coerce it.
///
/// Restricted to the two pairs that have been observed refused, so a mismatch an
/// engine handles happily — `INT64` against `FLOAT64`, say — is left alone rather
/// than dressed up in a cast it never needed.
fn refuses_this_pair(left: &DataType, right: &DataType) -> bool {
    let timestamp_zone_disagreement = matches!(
        (left, right),
        (
            DataType::Timestamp(_, None),
            DataType::Timestamp(_, Some(_))
        ) | (
            DataType::Timestamp(_, Some(_)),
            DataType::Timestamp(_, None)
        )
    );
    let is_text = |t: &DataType| {
        matches!(t, DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View)
    };
    let number_against_text =
        (left.is_numeric() && is_text(right)) || (is_text(left) && right.is_numeric());
    // An instant against a date has no common supertype either. A *civil*
    // timestamp against a date does, so only the zoned side is refused —
    // measured on BigQuery: `TIMESTAMP >= DATE` is rejected where
    // `DATETIME >= DATE` is accepted.
    let is_date = |t: &DataType| matches!(t, DataType::Date32 | DataType::Date64);
    let instant_against_date = (matches!(left, DataType::Timestamp(_, Some(_)))
        && is_date(right))
        || (is_date(left) && matches!(right, DataType::Timestamp(_, Some(_))));
    // Text against a temporal value. DataFusion reads the text *as* that
    // temporal type — `string_temporal_coercion` picks the temporal side — where
    // an engine with no implicit parse refuses the pair: measured on BigQuery,
    // `STRING < DATETIME` is "No matching signature for operator <". Bringing
    // them together casts the text side, which is where the dialect's own
    // text-to-temporal parse applies.
    // `Time32`/`Time64` are deliberately absent. `ast_data_type_to_sql` answers
    // `not_impl_err!("Unsupported DataType")` for both, so converging a text/time
    // comparison onto one produces a cast that cannot be rendered at all — the
    // whole statement then fails to unparse rather than federating or declining
    // cleanly. Measured: a `Time64(ns)` column compared to text answers
    // "Unsupported DataType: conversion: Time64(ns)", where the same shape over
    // `Date32` renders. They belong here once the unparser can render a time cast.
    let is_temporal = |t: &DataType| {
        matches!(
            t,
            DataType::Timestamp(_, _) | DataType::Date32 | DataType::Date64
        )
    };
    let text_against_temporal =
        (is_text(left) && is_temporal(right)) || (is_temporal(left) && is_text(right));

    timestamp_zone_disagreement
        || number_against_text
        || instant_against_date
        || text_against_temporal
}

/// Truncates the fractional second of an already-formatted timestamp literal to
/// at most `max_digits` digits, leaving the date, the time and any timezone
/// suffix untouched.
///
/// A timezone offset carries no `.`, so the first `.` always begins the
/// fractional second.
fn truncate_subsecond_digits(ts: &str, max_digits: usize) -> String {
    let Some(dot) = ts.find('.') else {
        return ts.to_string();
    };

    let digits_start = dot + 1;
    let digits_end = ts[digits_start..]
        .find(|c: char| !c.is_ascii_digit())
        .map_or(ts.len(), |offset| digits_start + offset);

    if digits_end - digits_start <= max_digits {
        return ts.to_string();
    }

    let kept = &ts[digits_start..digits_start + max_digits];
    let mut truncated = String::with_capacity(ts.len());
    truncated.push_str(&ts[..dot]);
    if !kept.is_empty() {
        truncated.push('.');
        truncated.push_str(kept);
    }
    truncated.push_str(&ts[digits_end..]);
    truncated
}

#[cfg(test)]
mod tests {
    use std::ops::{Add, Sub};
    use std::{sync::Arc, vec};

    use crate::unparser::dialect::{MySqlDialect, SnowflakeDialect, SqliteDialect};
    use arrow::array::{LargeListArray, LargeListViewArray, ListArray, ListViewArray};
    use arrow::datatypes::{DataType::Int8, Field, Int32Type, Schema, TimeUnit};
    use ast::ObjectName;
    use datafusion_common::datatype::DataTypeExt;
    use datafusion_common::{Spans, TableReference};
    use datafusion_expr::expr::WildcardOptions;
    use datafusion_expr::{
        ColumnarValue, HigherOrderUDF, HigherOrderUDFImpl, LambdaParametersProgress,
        ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, ValueOrLambda,
        Volatility, WindowFrame, WindowFunctionDefinition, case, cast, col, cube, exists,
        grouping_set, interval_datetime_lit, interval_year_month_lit, lambda, lambda_var,
        lit, not, not_exists, out_ref_col, placeholder, rollup, table_scan, try_cast,
        when,
    };
    use datafusion_expr::{ExprFunctionExt, interval_month_day_nano_lit};
    use datafusion_functions::datetime::from_unixtime::FromUnixtimeFunc;
    use datafusion_functions::expr_fn::{get_field, named_struct};
    use datafusion_functions_aggregate::count::count_udaf;
    use datafusion_functions_aggregate::expr_fn::sum;
    use datafusion_functions_nested::expr_fn::{
        array_element, array_eq_any, array_has, make_array,
    };
    use datafusion_functions_nested::map::map;
    use datafusion_functions_window::rank::rank_udwf;
    use datafusion_functions_window::row_number::row_number_udwf;
    use sqlparser::ast::ExactNumberInfo;

    use crate::unparser::dialect::{
        BigQueryDialect, CharacterLengthStyle, CustomDialect, CustomDialectBuilder,
        DateFieldExtractStyle, DefaultDialect, Dialect, DuckDBDialect, PostgreSqlDialect,
        ScalarFnToSqlHandler, TimezoneCastStyle,
    };

    use super::*;

    /// Mocked UDF
    #[derive(Debug, PartialEq, Eq, Hash)]
    struct DummyUDF {
        signature: Signature,
    }

    impl DummyUDF {
        fn new() -> Self {
            Self {
                signature: Signature::variadic_any(Volatility::Immutable),
            }
        }
    }

    impl ScalarUDFImpl for DummyUDF {
        fn name(&self) -> &str {
            "dummy_udf"
        }

        fn signature(&self) -> &Signature {
            &self.signature
        }

        fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
            Ok(DataType::Int32)
        }

        fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> Result<ColumnarValue> {
            panic!("dummy - not implemented")
        }
    }
    // See sql::tests for E2E tests.

    #[derive(Debug, Hash, Eq, PartialEq)]
    struct DummyHigherOrderUDF;

    impl HigherOrderUDFImpl for DummyHigherOrderUDF {
        fn name(&self) -> &str {
            "dummy_higher_order_function"
        }

        fn signature(&self) -> &datafusion_expr::HigherOrderSignature {
            unimplemented!()
        }

        fn lambda_parameters(
            &self,
            _step: usize,
            _fields: &[ValueOrLambda<FieldRef, Option<FieldRef>>],
        ) -> Result<LambdaParametersProgress> {
            unimplemented!()
        }

        fn return_field_from_args(
            &self,
            _args: datafusion_expr::HigherOrderReturnFieldArgs,
        ) -> Result<FieldRef> {
            unimplemented!()
        }

        fn invoke_with_args(
            &self,
            _args: datafusion_expr::HigherOrderFunctionArgs,
        ) -> Result<ColumnarValue> {
            unimplemented!()
        }
    }

    #[test]
    fn not_preserves_membership_predicate_scope() -> Result<()> {
        let predicate = col("a").in_list(vec![lit(1), lit(2)], false);
        let expr = Expr::Not(Box::new(predicate));
        for pretty in [false, true] {
            let sql = Unparser::default().with_pretty(pretty).expr_to_sql(&expr)?;
            assert_eq!(sql.to_string(), "NOT (a IN (1, 2))");
        }
        Ok(())
    }

    #[test]
    fn expr_to_sql_ok() -> Result<()> {
        let dummy_schema = Schema::new(vec![Field::new("a", DataType::Int32, false)]);
        #[expect(deprecated)]
        let dummy_logical_plan = table_scan(Some("t"), &dummy_schema, None)?
            .project(vec![Expr::Wildcard {
                qualifier: None,
                options: Box::new(WildcardOptions::default()),
            }])?
            .filter(col("a").eq(lit(1)))?
            .build()?;

        let tests: Vec<(Expr, &str)> = vec![
            ((col("a") + col("b")).gt(lit(4)), r#"((a + b) > 4)"#),
            (
                Expr::Column(Column {
                    relation: Some(TableReference::partial("a", "b")),
                    name: "c".to_string(),
                    spans: Spans::new(),
                })
                .gt(lit(4)),
                r#"(b.c > 4)"#,
            ),
            (
                case(col("a"))
                    .when(lit(1), lit(true))
                    .when(lit(0), lit(false))
                    .otherwise(lit(ScalarValue::Null))?,
                r#"CASE a WHEN 1 THEN true WHEN 0 THEN false ELSE NULL END"#,
            ),
            (
                when(col("a").is_null(), lit(true)).otherwise(lit(false))?,
                r#"CASE WHEN a IS NULL THEN true ELSE false END"#,
            ),
            (
                when(col("a").is_not_null(), lit(true)).otherwise(lit(false))?,
                r#"CASE WHEN a IS NOT NULL THEN true ELSE false END"#,
            ),
            (
                Expr::Cast(Cast::new(Box::new(col("a")), DataType::Date64)),
                r#"CAST(a AS DATETIME)"#,
            ),
            (
                Expr::Cast(Cast::new(
                    Box::new(col("a")),
                    DataType::Timestamp(TimeUnit::Nanosecond, Some("+08:00".into())),
                )),
                r#"a AT TIME ZONE '+08:00'"#,
            ),
            (
                Expr::Cast(Cast::new(
                    Box::new(col("a")),
                    DataType::Timestamp(TimeUnit::Millisecond, None),
                )),
                r#"CAST(a AS TIMESTAMP)"#,
            ),
            (
                Expr::Cast(Cast::new(Box::new(col("a")), DataType::UInt32)),
                r#"CAST(a AS INTEGER UNSIGNED)"#,
            ),
            (
                col("a").in_list(vec![lit(1), lit(2), lit(3)], false),
                r#"a IN (1, 2, 3)"#,
            ),
            (
                col("a").in_list(vec![lit(1), lit(2), lit(3)], true),
                r#"a NOT IN (1, 2, 3)"#,
            ),
            (
                ScalarUDF::new_from_impl(DummyUDF::new()).call(vec![col("a"), col("b")]),
                r#"dummy_udf(a, b)"#,
            ),
            (
                ScalarUDF::new_from_impl(DummyUDF::new())
                    .call(vec![col("a"), col("b")])
                    .is_null(),
                r#"dummy_udf(a, b) IS NULL"#,
            ),
            (
                ScalarUDF::new_from_impl(DummyUDF::new())
                    .call(vec![col("a"), col("b")])
                    .is_not_null(),
                r#"dummy_udf(a, b) IS NOT NULL"#,
            ),
            (
                Expr::HigherOrderFunction(HigherOrderFunction::new(
                    Arc::new(HigherOrderUDF::new_from_impl(DummyHigherOrderUDF)),
                    vec![col("a"), lambda(["v"], -lambda_var("v"))],
                )),
                r#"dummy_higher_order_function(a, (v) -> -v)"#,
            ),
            (
                Expr::Like(Like {
                    negated: true,
                    expr: Box::new(col("a")),
                    pattern: Box::new(lit("foo")),
                    escape_char: Some('o'),
                    case_insensitive: false,
                }),
                r#"a NOT LIKE 'foo' ESCAPE 'o'"#,
            ),
            (
                Expr::Like(Like {
                    negated: true,
                    expr: Box::new(col("a")),
                    pattern: Box::new(lit("foo")),
                    escape_char: Some('o'),
                    case_insensitive: true,
                }),
                r#"a NOT ILIKE 'foo' ESCAPE 'o'"#,
            ),
            (
                Expr::SimilarTo(Like {
                    negated: false,
                    expr: Box::new(col("a")),
                    pattern: Box::new(lit("foo")),
                    escape_char: Some('o'),
                    case_insensitive: true,
                }),
                r#"a LIKE 'foo' ESCAPE 'o'"#,
            ),
            (
                Expr::Literal(ScalarValue::Date64(Some(0)), None),
                r#"CAST('1970-01-01 00:00:00' AS DATETIME)"#,
            ),
            (
                Expr::Literal(ScalarValue::Date64(Some(10000)), None),
                r#"CAST('1970-01-01 00:00:10' AS DATETIME)"#,
            ),
            (
                Expr::Literal(ScalarValue::Date64(Some(-10000)), None),
                r#"CAST('1969-12-31 23:59:50' AS DATETIME)"#,
            ),
            (
                Expr::Literal(ScalarValue::Date32(Some(0)), None),
                r#"CAST('1970-01-01' AS DATE)"#,
            ),
            (
                Expr::Literal(ScalarValue::Date32(Some(10)), None),
                r#"CAST('1970-01-11' AS DATE)"#,
            ),
            (
                Expr::Literal(ScalarValue::Date32(Some(-1)), None),
                r#"CAST('1969-12-31' AS DATE)"#,
            ),
            (
                Expr::Literal(ScalarValue::TimestampSecond(Some(10001), None), None),
                r#"CAST('1970-01-01 02:46:41' AS TIMESTAMP)"#,
            ),
            (
                Expr::Literal(
                    ScalarValue::TimestampSecond(Some(10001), Some("+08:00".into())),
                    None,
                ),
                r#"CAST('1970-01-01T10:46:41+08:00' AS TIMESTAMP WITH TIME ZONE)"#,
            ),
            (
                Expr::Literal(ScalarValue::TimestampMillisecond(Some(10001), None), None),
                r#"CAST('1970-01-01 00:00:10.001' AS TIMESTAMP)"#,
            ),
            (
                Expr::Literal(
                    ScalarValue::TimestampMillisecond(Some(10001), Some("+08:00".into())),
                    None,
                ),
                r#"CAST('1970-01-01T08:00:10.001+08:00' AS TIMESTAMP WITH TIME ZONE)"#,
            ),
            (
                Expr::Literal(ScalarValue::TimestampMicrosecond(Some(10001), None), None),
                r#"CAST('1970-01-01 00:00:00.010001' AS TIMESTAMP)"#,
            ),
            (
                Expr::Literal(
                    ScalarValue::TimestampMicrosecond(Some(10001), Some("+08:00".into())),
                    None,
                ),
                r#"CAST('1970-01-01T08:00:00.010001+08:00' AS TIMESTAMP WITH TIME ZONE)"#,
            ),
            (
                Expr::Literal(ScalarValue::TimestampNanosecond(Some(10001), None), None),
                r#"CAST('1970-01-01 00:00:00.000010001' AS TIMESTAMP)"#,
            ),
            (
                Expr::Literal(
                    ScalarValue::TimestampNanosecond(Some(10001), Some("+08:00".into())),
                    None,
                ),
                r#"CAST('1970-01-01T08:00:00.000010001+08:00' AS TIMESTAMP WITH TIME ZONE)"#,
            ),
            (
                Expr::Literal(ScalarValue::Time32Second(Some(10001)), None),
                r#"CAST('02:46:41' AS TIME)"#,
            ),
            (
                Expr::Literal(ScalarValue::Time32Millisecond(Some(10001)), None),
                r#"CAST('00:00:10.001' AS TIME)"#,
            ),
            (
                Expr::Literal(ScalarValue::Time64Microsecond(Some(10001)), None),
                r#"CAST('00:00:00.010001' AS TIME)"#,
            ),
            (
                Expr::Literal(ScalarValue::Time64Nanosecond(Some(10001)), None),
                r#"CAST('00:00:00.000010001' AS TIME)"#,
            ),
            (sum(col("a")), r#"sum(a)"#),
            (
                #[expect(deprecated)]
                count_udaf()
                    .call(vec![Expr::Wildcard {
                        qualifier: None,
                        options: Box::new(WildcardOptions::default()),
                    }])
                    .distinct()
                    .build()
                    .unwrap(),
                "count(DISTINCT *)",
            ),
            (
                #[expect(deprecated)]
                count_udaf()
                    .call(vec![Expr::Wildcard {
                        qualifier: None,
                        options: Box::new(WildcardOptions::default()),
                    }])
                    .filter(lit(true))
                    .build()
                    .unwrap(),
                "count(*) FILTER (WHERE true)",
            ),
            (
                Expr::from(WindowFunction {
                    fun: WindowFunctionDefinition::WindowUDF(row_number_udwf()),
                    params: WindowFunctionParams {
                        args: vec![col("col")],
                        partition_by: vec![],
                        order_by: vec![],
                        window_frame: WindowFrame::new(None),
                        null_treatment: None,
                        distinct: false,
                        filter: None,
                    },
                }),
                r#"row_number(col) OVER (ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)"#,
            ),
            (
                #[expect(deprecated)]
                Expr::from(WindowFunction {
                    fun: WindowFunctionDefinition::AggregateUDF(count_udaf()),
                    params: WindowFunctionParams {
                        args: vec![Expr::Wildcard {
                            qualifier: None,
                            options: Box::new(WildcardOptions::default()),
                        }],
                        partition_by: vec![],
                        order_by: vec![Sort::new(col("a"), false, true)],
                        window_frame: WindowFrame::new_bounds(
                            datafusion_expr::WindowFrameUnits::Range,
                            datafusion_expr::WindowFrameBound::Preceding(
                                ScalarValue::UInt32(Some(6)),
                            ),
                            datafusion_expr::WindowFrameBound::Following(
                                ScalarValue::UInt32(Some(2)),
                            ),
                        ),
                        null_treatment: None,
                        distinct: false,
                        filter: Some(Box::new(col("a").gt(lit(100)))),
                    },
                }),
                r#"count(*) FILTER (WHERE (a > 100)) OVER (ORDER BY a DESC NULLS FIRST RANGE BETWEEN 6 PRECEDING AND 2 FOLLOWING)"#,
            ),
            (col("a").is_not_null(), r#"a IS NOT NULL"#),
            (col("a").is_null(), r#"a IS NULL"#),
            (
                (col("a") + col("b")).gt(lit(4)).is_true(),
                r#"((a + b) > 4) IS TRUE"#,
            ),
            (
                (col("a") + col("b")).gt(lit(4)).is_not_true(),
                r#"((a + b) > 4) IS NOT TRUE"#,
            ),
            (
                (col("a") + col("b")).gt(lit(4)).is_false(),
                r#"((a + b) > 4) IS FALSE"#,
            ),
            (
                (col("a") + col("b")).gt(lit(4)).is_not_false(),
                r#"((a + b) > 4) IS NOT FALSE"#,
            ),
            (
                (col("a") + col("b")).gt(lit(4)).is_unknown(),
                r#"((a + b) > 4) IS UNKNOWN"#,
            ),
            (
                (col("a") + col("b")).gt(lit(4)).is_not_unknown(),
                r#"((a + b) > 4) IS NOT UNKNOWN"#,
            ),
            (not(col("a")), r#"NOT (a)"#),
            (
                Expr::between(col("a"), lit(1), lit(7)),
                r#"(a BETWEEN 1 AND 7)"#,
            ),
            (Expr::Negative(Box::new(col("a"))), r#"-a"#),
            (
                exists(Arc::new(dummy_logical_plan.clone())),
                r#"EXISTS (SELECT * FROM t WHERE (t.a = 1))"#,
            ),
            (
                not_exists(Arc::new(dummy_logical_plan)),
                r#"NOT EXISTS (SELECT * FROM t WHERE (t.a = 1))"#,
            ),
            (
                try_cast(col("a"), DataType::Date64),
                r#"TRY_CAST(a AS DATETIME)"#,
            ),
            (
                try_cast(col("a"), DataType::UInt32),
                r#"TRY_CAST(a AS INTEGER UNSIGNED)"#,
            ),
            (
                Expr::ScalarVariable(
                    Int8.into_nullable_field_ref(),
                    vec![String::from("@a")],
                ),
                r#"@a"#,
            ),
            (
                Expr::ScalarVariable(
                    Int8.into_nullable_field_ref(),
                    vec![String::from("@root"), String::from("foo")],
                ),
                r#"@root.foo"#,
            ),
            (col("x").eq(placeholder("$1")), r#"(x = $1)"#),
            (
                out_ref_col(DataType::Int32, "t.a").gt(lit(1)),
                r#"(t.a > 1)"#,
            ),
            (
                grouping_set(vec![vec![col("a"), col("b")], vec![col("a")]]),
                r#"GROUPING SETS ((a, b), (a))"#,
            ),
            (cube(vec![col("a"), col("b")]), r#"CUBE (a, b)"#),
            (rollup(vec![col("a"), col("b")]), r#"ROLLUP (a, b)"#),
            (col("table").eq(lit(1)), r#"("table" = 1)"#),
            (
                col("123_need_quoted").eq(lit(1)),
                r#"("123_need_quoted" = 1)"#,
            ),
            (col("need-quoted").eq(lit(1)), r#"("need-quoted" = 1)"#),
            (col("need quoted").eq(lit(1)), r#"("need quoted" = 1)"#),
            // See test_interval_scalar_to_expr for interval literals
            (
                (col("a") + col("b")).gt(Expr::Literal(
                    ScalarValue::Decimal32(Some(1123), 4, 3),
                    None,
                )),
                r#"((a + b) > 1.123)"#,
            ),
            (
                (col("a") + col("b")).gt(Expr::Literal(
                    ScalarValue::Decimal64(Some(1123), 4, 3),
                    None,
                )),
                r#"((a + b) > 1.123)"#,
            ),
            (
                (col("a") + col("b")).gt(Expr::Literal(
                    ScalarValue::Decimal128(Some(100123), 28, 3),
                    None,
                )),
                r#"((a + b) > 100.123)"#,
            ),
            (
                (col("a") + col("b")).gt(Expr::Literal(
                    ScalarValue::Decimal256(Some(100123.into()), 28, 3),
                    None,
                )),
                r#"((a + b) > 100.123)"#,
            ),
            (
                Expr::Cast(Cast::new(Box::new(col("a")), DataType::Decimal128(10, -2))),
                r#"CAST(a AS DECIMAL(12,0))"#,
            ),
            (
                Expr::Unnest(Unnest {
                    expr: Box::new(Expr::Column(Column {
                        relation: Some(TableReference::partial("schema", "table")),
                        name: "array_col".to_string(),
                        spans: Spans::new(),
                    })),
                    outer: false,
                }),
                r#"UNNEST("table".array_col)"#,
            ),
            (make_array(vec![lit(1), lit(2), lit(3)]), "[1, 2, 3]"),
            (array_element(col("array_col"), lit(1)), "array_col[1]"),
            (
                array_element(make_array(vec![lit(1), lit(2), lit(3)]), lit(1)),
                "[1, 2, 3][1]",
            ),
            (
                named_struct(vec![lit("a"), lit("1"), lit("b"), lit(2)]),
                "{a: '1', b: 2}",
            ),
            (get_field(col("a.b"), "c"), "a.b.c"),
            (
                map(vec![lit("a"), lit("b")], vec![lit(1), lit(2)]),
                "MAP {'a': 1, 'b': 2}",
            ),
            (
                Expr::Literal(
                    ScalarValue::Dictionary(
                        Box::new(DataType::Int32),
                        Box::new(ScalarValue::Utf8(Some("foo".into()))),
                    ),
                    None,
                ),
                "'foo'",
            ),
            (
                Expr::Literal(
                    ScalarValue::RunEndEncoded(
                        Field::new("run_ends", DataType::Int32, false).into(),
                        Field::new("values", DataType::Utf8, true).into(),
                        Box::new(ScalarValue::Utf8(Some("foo".into()))),
                    ),
                    None,
                ),
                "'foo'",
            ),
            (
                Expr::Literal(
                    ScalarValue::List(Arc::new(ListArray::from_iter_primitive::<
                        Int32Type,
                        _,
                        _,
                    >(vec![Some(vec![
                        Some(1),
                        Some(2),
                        Some(3),
                    ])]))),
                    None,
                ),
                "[1, 2, 3]",
            ),
            (
                Expr::Literal(
                    ScalarValue::List(Arc::new(ListArray::new_null(
                        Arc::new(Field::new_list_field(DataType::Int32, true)),
                        1,
                    ))),
                    None,
                ),
                "NULL",
            ),
            (
                Expr::Literal(
                    ScalarValue::LargeList(Arc::new(
                        LargeListArray::from_iter_primitive::<Int32Type, _, _>(vec![
                            Some(vec![Some(1), Some(2), Some(3)]),
                        ]),
                    )),
                    None,
                ),
                "[1, 2, 3]",
            ),
            (
                Expr::Literal(
                    ScalarValue::ListView(Arc::new(
                        ListViewArray::from_iter_primitive::<Int32Type, _, _>(vec![
                            Some(vec![Some(1), Some(2), Some(3)]),
                        ]),
                    )),
                    None,
                ),
                "[1, 2, 3]",
            ),
            (
                Expr::Literal(
                    ScalarValue::LargeListView(Arc::new(
                        LargeListViewArray::from_iter_primitive::<Int32Type, _, _>(vec![
                            Some(vec![Some(1), Some(2), Some(3)]),
                        ]),
                    )),
                    None,
                ),
                "[1, 2, 3]",
            ),
            (
                Expr::BinaryExpr(BinaryExpr {
                    left: Box::new(col("a")),
                    op: Operator::ArrowAt,
                    right: Box::new(col("b")),
                }),
                "(a <@ b)",
            ),
            (
                Expr::BinaryExpr(BinaryExpr {
                    left: Box::new(col("a")),
                    op: Operator::AtArrow,
                    right: Box::new(col("b")),
                }),
                "(a @> b)",
            ),
        ];

        for (expr, expected) in tests {
            let ast = expr_to_sql(&expr)?;

            let actual = format!("{ast}");

            assert_eq!(actual, expected);
        }

        Ok(())
    }

    #[test]
    fn cast_to_timestamp_with_timezone_unparses_at_time_zone() -> Result<()> {
        // `expr AT TIME ZONE 'tz'` is planned as CAST(expr AS Timestamp(_, Some(tz))).
        // The unparser must round-trip it as `AT TIME ZONE`, preserving the zone name,
        // rather than collapsing it to a zone-dropping `CAST(... AS TIMESTAMP WITH TIME ZONE)`.
        let expr = Expr::Cast(Cast::new(
            Box::new(col("a")),
            DataType::Timestamp(TimeUnit::Nanosecond, Some("America/Los_Angeles".into())),
        ));
        let ast = expr_to_sql(&expr)?;
        assert_eq!(format!("{ast}"), "a AT TIME ZONE 'America/Los_Angeles'");
        Ok(())
    }

    #[test]
    fn nested_at_time_zone_casts_preserve_each_zone() -> Result<()> {
        // The exact shape produced by
        // `MQL_AT AT TIME ZONE 'UTC' AT TIME ZONE 'America/Los_Angeles'`.
        // Both zone names must survive unparsing; previously both were dropped.
        let inner = Expr::Cast(Cast::new(
            Box::new(col("mql_at")),
            DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
        ));
        let outer = Expr::Cast(Cast::new(
            Box::new(inner),
            DataType::Timestamp(TimeUnit::Nanosecond, Some("America/Los_Angeles".into())),
        ));
        let ast = expr_to_sql(&outer)?;
        assert_eq!(
            format!("{ast}"),
            "mql_at AT TIME ZONE 'UTC' AT TIME ZONE 'America/Los_Angeles'"
        );
        Ok(())
    }

    #[test]
    fn at_time_zone_hook_receives_the_cast_input_type() -> Result<()> {
        /// Records the input type of each call, and renders as the default does.
        #[derive(Default)]
        struct Recording(std::sync::Mutex<Vec<Option<DataType>>>);
        impl Dialect for Recording {
            fn identifier_quote_style(&self, _: &str) -> Option<char> {
                None
            }

            fn timestamp_at_time_zone_to_sql_with_input_type(
                &self,
                input: ast::Expr,
                input_type: Option<&DataType>,
                tz: &str,
            ) -> Option<ast::Expr> {
                self.0.lock().unwrap().push(input_type.cloned());
                self.timestamp_at_time_zone_to_sql(input, tz)
            }
        }

        /// Writes a timezone-aware input as the plain cast, which keeps its
        /// instant, and any other input with `AT TIME ZONE`.
        struct PlainCastForTimezoneAware;
        impl Dialect for PlainCastForTimezoneAware {
            fn identifier_quote_style(&self, _: &str) -> Option<char> {
                None
            }

            fn timestamp_at_time_zone_to_sql_with_input_type(
                &self,
                input: ast::Expr,
                input_type: Option<&DataType>,
                tz: &str,
            ) -> Option<ast::Expr> {
                match input_type {
                    Some(DataType::Timestamp(_, Some(_))) => None,
                    _ => self.timestamp_at_time_zone_to_sql(input, tz),
                }
            }
        }

        let to_utc = |column: &str| {
            Expr::Cast(Cast::new(
                Box::new(col(column)),
                DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
            ))
        };
        let schema = Arc::new(datafusion_common::DFSchema::try_from(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new(
                "nts",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            ),
        ]))?);

        // The hook receives each column's type from the schema, and `None` without one.
        let recording = Recording::default();
        let unparser = Unparser::new(&recording).with_schema(Arc::clone(&schema));
        for column in ["ts", "nts"] {
            assert_eq!(
                unparser.expr_to_sql(&to_utc(column))?.to_string(),
                format!("{column} AT TIME ZONE 'UTC'")
            );
        }
        Unparser::new(&recording).expr_to_sql(&to_utc("ts"))?;
        assert_eq!(
            *recording.0.lock().unwrap(),
            vec![
                Some(DataType::Timestamp(
                    TimeUnit::Microsecond,
                    Some("UTC".into())
                )),
                Some(DataType::Timestamp(TimeUnit::Microsecond, None)),
                None,
            ]
        );

        // A dialect that opts in can write the two columns differently.
        let opted_in = PlainCastForTimezoneAware;
        let unparser = Unparser::new(&opted_in).with_schema(Arc::clone(&schema));
        assert_eq!(
            unparser.expr_to_sql(&to_utc("ts"))?.to_string(),
            "CAST(ts AS TIMESTAMP WITH TIME ZONE)"
        );
        assert_eq!(
            unparser.expr_to_sql(&to_utc("nts"))?.to_string(),
            "nts AT TIME ZONE 'UTC'"
        );

        // A dialect that does not override the method writes both as before.
        let unparser = Unparser::new(&DefaultDialect {}).with_schema(schema);
        for column in ["ts", "nts"] {
            assert_eq!(
                unparser.expr_to_sql(&to_utc(column))?.to_string(),
                format!("{column} AT TIME ZONE 'UTC'")
            );
        }
        Ok(())
    }

    #[test]
    fn at_time_zone_hook_with_input_type_defaults_to_the_hook_without_it() {
        let dialects: Vec<Box<dyn Dialect>> = vec![
            Box::new(DefaultDialect {}),
            Box::new(PostgreSqlDialect {}),
            Box::new(MySqlDialect {}),
            Box::new(SqliteDialect {}),
            Box::new(DuckDBDialect::new()),
            Box::new(BigQueryDialect::new()),
            Box::new(SnowflakeDialect::new()),
            Box::new(CustomDialect::default()),
            Box::new(
                CustomDialectBuilder::new()
                    .with_timezone_cast_style(TimezoneCastStyle::ConvertTimezone)
                    .build(),
            ),
            Box::new(
                CustomDialectBuilder::new()
                    .with_timezone_cast_style(TimezoneCastStyle::Cast)
                    .build(),
            ),
        ];
        let input_types = [
            None,
            Some(DataType::Timestamp(TimeUnit::Nanosecond, None)),
            Some(DataType::Timestamp(
                TimeUnit::Microsecond,
                Some("UTC".into()),
            )),
            Some(DataType::Utf8),
        ];
        let input = || ast::Expr::Identifier(Ident::new("a"));
        for dialect in &dialects {
            for tz in ["UTC", "+00:00", "America/Los_Angeles", "+05:30"] {
                for input_type in &input_types {
                    assert_eq!(
                        dialect.timestamp_at_time_zone_to_sql_with_input_type(
                            input(),
                            input_type.as_ref(),
                            tz
                        ),
                        dialect.timestamp_at_time_zone_to_sql(input(), tz),
                        "{tz} {input_type:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn custom_dialect_at_time_zone_style_renders_at_time_zone() -> Result<()> {
        let dialect = CustomDialectBuilder::new()
            .with_timezone_cast_style(TimezoneCastStyle::AtTimeZone)
            .build();
        let unparser = Unparser::new(&dialect);
        let expr = Expr::Cast(Cast::new(
            Box::new(col("a")),
            DataType::Timestamp(TimeUnit::Nanosecond, Some("America/Los_Angeles".into())),
        ));
        let ast = unparser.expr_to_sql(&expr)?;
        assert_eq!(format!("{ast}"), "a AT TIME ZONE 'America/Los_Angeles'");
        Ok(())
    }

    #[test]
    fn custom_dialect_convert_timezone_style_renders_function() -> Result<()> {
        // Snowflake expresses the conversion as a function call rather than the
        // `AT TIME ZONE` operator (which it does not support). The result is cast
        // to naive TIMESTAMP_NTZ so comparisons against naive literals stay
        // wall-clock based (session-TIMEZONE independent).
        let dialect = CustomDialectBuilder::new()
            .with_timezone_cast_style(TimezoneCastStyle::ConvertTimezone)
            .build();
        let unparser = Unparser::new(&dialect);
        let expr = Expr::Cast(Cast::new(
            Box::new(col("a")),
            DataType::Timestamp(TimeUnit::Nanosecond, Some("America/Los_Angeles".into())),
        ));
        let ast = unparser.expr_to_sql(&expr)?;
        assert_eq!(
            format!("{ast}"),
            "CAST(CONVERT_TIMEZONE('America/Los_Angeles', a) AS TIMESTAMP_NTZ)"
        );
        Ok(())
    }

    #[test]
    fn cast_to_a_zone_with_a_quote_or_backslash_is_not_written() {
        let convert_timezone = CustomDialectBuilder::new()
            .with_timezone_cast_style(TimezoneCastStyle::ConvertTimezone)
            .build();
        let dialects: [&dyn Dialect; 2] = [&DefaultDialect {}, &convert_timezone];
        for dialect in dialects {
            for tz in [r"x\", "x'"] {
                let expr = Expr::Cast(Cast::new(
                    Box::new(col("a")),
                    DataType::Timestamp(TimeUnit::Nanosecond, Some(tz.into())),
                ));
                let written = Unparser::new(dialect).expr_to_sql(&expr);
                assert!(
                    matches!(
                        written,
                        Err(datafusion_common::DataFusionError::NotImplemented(_))
                    ),
                    "{tz:?} written as {written:?}"
                );
            }
        }
    }

    #[test]
    fn custom_dialect_convert_timezone_style_nested_chain() -> Result<()> {
        // The reported bug shape: `MQL_AT AT TIME ZONE 'UTC' AT TIME ZONE 'LA'`.
        // Composes to nested CONVERT_TIMEZONE calls; correct on Snowflake when the
        // session TIMEZONE is pinned to UTC (see convert_timezone_to_ast docs).
        let dialect = CustomDialectBuilder::new()
            .with_timezone_cast_style(TimezoneCastStyle::ConvertTimezone)
            .build();
        let unparser = Unparser::new(&dialect);
        let inner = Expr::Cast(Cast::new(
            Box::new(col("mql_at")),
            DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
        ));
        let outer = Expr::Cast(Cast::new(
            Box::new(inner),
            DataType::Timestamp(TimeUnit::Nanosecond, Some("America/Los_Angeles".into())),
        ));
        let ast = unparser.expr_to_sql(&outer)?;
        assert_eq!(
            format!("{ast}"),
            "CAST(CONVERT_TIMEZONE('America/Los_Angeles', \
             CAST(CONVERT_TIMEZONE('UTC', mql_at) AS TIMESTAMP_NTZ)) AS TIMESTAMP_NTZ)"
        );
        Ok(())
    }

    #[test]
    fn custom_dialect_default_timezone_cast_is_legacy() -> Result<()> {
        // The default style is `Cast`: it preserves the pre-fix (zone-dropping)
        // behavior so existing CustomDialect-based connectors are unaffected
        // until they explicitly opt in.
        let dialect = CustomDialectBuilder::new().build();
        let unparser = Unparser::new(&dialect);
        let expr = Expr::Cast(Cast::new(
            Box::new(col("a")),
            DataType::Timestamp(TimeUnit::Nanosecond, Some("+08:00".into())),
        ));
        let ast = unparser.expr_to_sql(&expr)?;
        assert_eq!(format!("{ast}"), "CAST(a AS TIMESTAMP WITH TIME ZONE)");
        Ok(())
    }

    #[test]
    fn custom_dialect_with_identifier_quote_style() -> Result<()> {
        let dialect = CustomDialectBuilder::new()
            .with_identifier_quote_style('\'')
            .build();
        let unparser = Unparser::new(&dialect);

        let expr = col("a").gt(lit(4));
        let ast = unparser.expr_to_sql(&expr)?;

        let actual = format!("{ast}");

        let expected = r#"('a' > 4)"#;
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn custom_dialect_without_identifier_quote_style() -> Result<()> {
        let dialect = CustomDialect::default();
        let unparser = Unparser::new(&dialect);

        let expr = col("a").gt(lit(4));
        let ast = unparser.expr_to_sql(&expr)?;

        let actual = format!("{ast}");

        let expected = r#"(a > 4)"#;
        assert_eq!(actual, expected);

        Ok(())
    }

    #[test]
    fn qualified_wildcard_quotes_its_qualifier() -> Result<()> {
        #[expect(deprecated)]
        let wildcard = |qualifier: TableReference| Expr::Wildcard {
            qualifier: Some(qualifier),
            options: Box::new(WildcardOptions::default()),
        };
        let unparser = Unparser::default();
        for (expr, expected) in [
            (wildcard(TableReference::bare("a b")), r#""a b".*"#),
            (wildcard(TableReference::bare("a\"b")), r#""a""b".*"#),
            (wildcard(TableReference::bare("q")), "q.*"),
            (
                sum(wildcard(TableReference::bare("a b"))),
                r#"sum("a b".*)"#,
            ),
            (
                wildcard(TableReference::partial("s t", "a b")),
                r#""s t"."a b".*"#,
            ),
        ] {
            assert_eq!(unparser.expr_to_sql(&expr)?.to_string(), expected);
        }
        Ok(())
    }

    #[test]
    fn custom_dialect_use_timestamp_for_date64() -> Result<()> {
        for (use_timestamp_for_date64, identifier) in
            [(false, "DATETIME"), (true, "TIMESTAMP")]
        {
            let dialect = CustomDialectBuilder::new()
                .with_use_timestamp_for_date64(use_timestamp_for_date64)
                .build();
            let unparser = Unparser::new(&dialect);

            let expr = Expr::Cast(Cast::new(Box::new(col("a")), DataType::Date64));
            let ast = unparser.expr_to_sql(&expr)?;

            let actual = format!("{ast}");

            let expected = format!(r#"CAST(a AS {identifier})"#);
            assert_eq!(actual, expected);
        }
        Ok(())
    }

    #[test]
    fn custom_dialect_float64_ast_dtype() -> Result<()> {
        for (float64_ast_dtype, identifier) in [
            (ast::DataType::Double(ExactNumberInfo::None), "DOUBLE"),
            (ast::DataType::DoublePrecision, "DOUBLE PRECISION"),
        ] {
            let dialect = CustomDialectBuilder::new()
                .with_float64_ast_dtype(float64_ast_dtype)
                .build();
            let unparser = Unparser::new(&dialect);

            let expr = Expr::Cast(Cast::new(Box::new(col("a")), DataType::Float64));
            let ast = unparser.expr_to_sql(&expr)?;

            let actual = format!("{ast}");

            let expected = format!(r#"CAST(a AS {identifier})"#);
            assert_eq!(actual, expected);
        }
        Ok(())
    }

    #[test]
    fn customer_dialect_support_nulls_first_in_ort() -> Result<()> {
        let tests: Vec<(Sort, &str, bool)> = vec![
            (col("a").sort(true, true), r#"a ASC NULLS FIRST"#, true),
            (col("a").sort(true, true), r#"a ASC"#, false),
        ];

        for (expr, expected, supports_nulls_first_in_sort) in tests {
            let dialect = CustomDialectBuilder::new()
                .with_supports_nulls_first_in_sort(supports_nulls_first_in_sort)
                .build();
            let unparser = Unparser::new(&dialect);
            let ast = unparser.sort_to_sql(&expr)?;

            let actual = format!("{ast}");

            assert_eq!(actual, expected);
        }

        Ok(())
    }

    #[test]
    fn test_character_length_scalar_to_expr() {
        let tests = [
            (CharacterLengthStyle::Length, "length(x)"),
            (CharacterLengthStyle::CharacterLength, "character_length(x)"),
        ];

        for (style, expected) in tests {
            let dialect = CustomDialectBuilder::new()
                .with_character_length_style(style)
                .build();
            let unparser = Unparser::new(&dialect);

            let expr = ScalarUDF::new_from_impl(
                datafusion_functions::unicode::character_length::CharacterLengthFunc::new(
                ),
            )
            .call(vec![col("x")]);

            let ast = unparser.expr_to_sql(&expr).expect("to be unparsed");

            let actual = format!("{ast}");

            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn test_interval_scalar_to_expr() {
        let tests = [
            (
                interval_month_day_nano_lit("1 MONTH"),
                IntervalStyle::SQLStandard,
                "INTERVAL '1' MONTH",
            ),
            (
                interval_month_day_nano_lit("1.5 DAY"),
                IntervalStyle::SQLStandard,
                "INTERVAL '1 12:0:0.000' DAY TO SECOND",
            ),
            (
                interval_month_day_nano_lit("-1.5 DAY"),
                IntervalStyle::SQLStandard,
                "INTERVAL '-1 -12:0:0.000' DAY TO SECOND",
            ),
            (
                interval_month_day_nano_lit("1.51234 DAY"),
                IntervalStyle::SQLStandard,
                "INTERVAL '1 12:17:46.176' DAY TO SECOND",
            ),
            (
                interval_datetime_lit("1.51234 DAY"),
                IntervalStyle::SQLStandard,
                "INTERVAL '1 12:17:46.176' DAY TO SECOND",
            ),
            (
                interval_year_month_lit("1 YEAR"),
                IntervalStyle::SQLStandard,
                "INTERVAL '12' MONTH",
            ),
            (
                interval_month_day_nano_lit(
                    "1 YEAR 1 MONTH 1 DAY 3 HOUR 10 MINUTE 20 SECOND",
                ),
                IntervalStyle::PostgresVerbose,
                r#"INTERVAL '13 MONS 1 DAYS 3 HOURS 10 MINS 20.000000000 SECS'"#,
            ),
            (
                interval_month_day_nano_lit("1.5 MONTH"),
                IntervalStyle::PostgresVerbose,
                r#"INTERVAL '1 MONS 15 DAYS'"#,
            ),
            (
                interval_month_day_nano_lit("-3 MONTH"),
                IntervalStyle::PostgresVerbose,
                r#"INTERVAL '-3 MONS'"#,
            ),
            (
                interval_month_day_nano_lit("1 MONTH")
                    .add(interval_month_day_nano_lit("1 DAY")),
                IntervalStyle::PostgresVerbose,
                r#"(INTERVAL '1 MONS' + INTERVAL '1 DAYS')"#,
            ),
            (
                interval_month_day_nano_lit("1 MONTH")
                    .sub(interval_month_day_nano_lit("1 DAY")),
                IntervalStyle::PostgresVerbose,
                r#"(INTERVAL '1 MONS' - INTERVAL '1 DAYS')"#,
            ),
            (
                interval_datetime_lit("10 DAY 1 HOUR 10 MINUTE 20 SECOND"),
                IntervalStyle::PostgresVerbose,
                r#"INTERVAL '10 DAYS 1 HOURS 10 MINS 20.000 SECS'"#,
            ),
            (
                interval_datetime_lit("10 DAY 1.5 HOUR 10 MINUTE 20 SECOND"),
                IntervalStyle::PostgresVerbose,
                r#"INTERVAL '10 DAYS 1 HOURS 40 MINS 20.000 SECS'"#,
            ),
            (
                interval_year_month_lit("1 YEAR 1 MONTH"),
                IntervalStyle::PostgresVerbose,
                r#"INTERVAL '1 YEARS 1 MONS'"#,
            ),
            (
                interval_year_month_lit("1.5 YEAR 1 MONTH"),
                IntervalStyle::PostgresVerbose,
                r#"INTERVAL '1 YEARS 7 MONS'"#,
            ),
            (
                interval_year_month_lit("1 YEAR 1 MONTH"),
                IntervalStyle::MySQL,
                r#"INTERVAL 13 MONTH"#,
            ),
            (
                interval_month_day_nano_lit("1 YEAR -1 MONTH"),
                IntervalStyle::MySQL,
                r#"INTERVAL 11 MONTH"#,
            ),
            (
                interval_month_day_nano_lit("15 DAY"),
                IntervalStyle::MySQL,
                r#"INTERVAL 15 DAY"#,
            ),
            (
                interval_month_day_nano_lit("-40 HOURS"),
                IntervalStyle::MySQL,
                r#"INTERVAL -40 HOUR"#,
            ),
            (
                interval_datetime_lit("-1.5 DAY 1 HOUR"),
                IntervalStyle::MySQL,
                "INTERVAL -35 HOUR",
            ),
            (
                interval_datetime_lit("1000000 DAY 1.5 HOUR 10 MINUTE 20 SECOND"),
                IntervalStyle::MySQL,
                r#"INTERVAL 86400006020 SECOND"#,
            ),
            (
                interval_year_month_lit("0 DAY 0 HOUR"),
                IntervalStyle::MySQL,
                r#"INTERVAL 0 DAY"#,
            ),
            (
                interval_month_day_nano_lit("-1296000000 SECOND"),
                IntervalStyle::MySQL,
                r#"INTERVAL -15000 DAY"#,
            ),
        ];

        for (value, style, expected) in tests {
            let dialect = CustomDialectBuilder::new()
                .with_interval_style(style)
                .build();
            let unparser = Unparser::new(&dialect);

            let ast = unparser.expr_to_sql(&value).expect("to be unparsed");

            let actual = format!("{ast}");

            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn test_float_scalar_to_expr() {
        let tests = [
            (Expr::Literal(ScalarValue::Float64(Some(3f64)), None), "3.0"),
            (
                Expr::Literal(ScalarValue::Float64(Some(3.1f64)), None),
                "3.1",
            ),
            (
                Expr::Literal(ScalarValue::Float32(Some(-2f32)), None),
                "-2.0",
            ),
            (
                Expr::Literal(ScalarValue::Float32(Some(-2.989f32)), None),
                "-2.989",
            ),
        ];
        for (value, expected) in tests {
            let dialect = CustomDialectBuilder::new().build();
            let unparser = Unparser::new(&dialect);

            let ast = unparser.expr_to_sql(&value).expect("to be unparsed");
            let actual = format!("{ast}");

            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn test_cast_value_to_binary_expr() {
        let tests = [
            (
                Expr::Cast(Cast::new(
                    Box::new(Expr::Literal(
                        ScalarValue::Utf8(Some("blah".to_string())),
                        None,
                    )),
                    DataType::Binary,
                )),
                "'blah'",
            ),
            (
                Expr::Cast(Cast::new(
                    Box::new(Expr::Literal(
                        ScalarValue::Utf8(Some("blah".to_string())),
                        None,
                    )),
                    DataType::BinaryView,
                )),
                "'blah'",
            ),
        ];
        for (value, expected) in tests {
            let dialect = CustomDialectBuilder::new().build();
            let unparser = Unparser::new(&dialect);

            let ast = unparser.expr_to_sql(&value).expect("to be unparsed");
            let actual = format!("{ast}");

            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn custom_dialect_use_char_for_utf8_cast() -> Result<()> {
        let default_dialect = CustomDialectBuilder::default().build();
        let mysql_custom_dialect = CustomDialectBuilder::new()
            .with_utf8_cast_dtype(ast::DataType::Char(None))
            .with_large_utf8_cast_dtype(ast::DataType::Char(None))
            .build();

        for (dialect, data_type, identifier) in [
            (&default_dialect, DataType::Utf8, "VARCHAR"),
            (&default_dialect, DataType::LargeUtf8, "TEXT"),
            (&mysql_custom_dialect, DataType::Utf8, "CHAR"),
            (&mysql_custom_dialect, DataType::LargeUtf8, "CHAR"),
        ] {
            let unparser = Unparser::new(dialect);

            let expr = Expr::Cast(Cast::new(Box::new(col("a")), data_type));
            let ast = unparser.expr_to_sql(&expr)?;

            let actual = format!("{ast}");
            let expected = format!(r#"CAST(a AS {identifier})"#);

            assert_eq!(actual, expected);
        }
        Ok(())
    }

    #[test]
    fn custom_dialect_with_date_field_extract_style() -> Result<()> {
        for (extract_style, unit, expected) in [
            (
                DateFieldExtractStyle::DatePart,
                "YEAR",
                "date_part('YEAR', x)",
            ),
            (
                DateFieldExtractStyle::Extract,
                "YEAR",
                "EXTRACT(YEAR FROM x)",
            ),
            (DateFieldExtractStyle::Strftime, "YEAR", "strftime('%Y', x)"),
            (
                DateFieldExtractStyle::DatePart,
                "MONTH",
                "date_part('MONTH', x)",
            ),
            (
                DateFieldExtractStyle::Extract,
                "MONTH",
                "EXTRACT(MONTH FROM x)",
            ),
            (
                DateFieldExtractStyle::Extract,
                "MONS",
                "EXTRACT(MONTH FROM x)",
            ),
            (
                DateFieldExtractStyle::Strftime,
                "MONTH",
                "strftime('%m', x)",
            ),
            (DateFieldExtractStyle::Strftime, "YRS", "strftime('%Y', x)"),
            (
                DateFieldExtractStyle::DatePart,
                "DAY",
                "date_part('DAY', x)",
            ),
            (DateFieldExtractStyle::Strftime, "DAY", "strftime('%d', x)"),
            (DateFieldExtractStyle::Extract, "DAY", "EXTRACT(DAY FROM x)"),
        ] {
            let dialect = CustomDialectBuilder::new()
                .with_date_field_extract_style(extract_style)
                .build();

            let unparser = Unparser::new(&dialect);
            let expr = ScalarUDF::new_from_impl(
                datafusion_functions::datetime::date_part::DatePartFunc::new(),
            )
            .call(vec![
                Expr::Literal(ScalarValue::new_utf8(unit), None),
                col("x"),
            ]);

            let ast = unparser.expr_to_sql(&expr)?;
            let actual = format!("{ast}");

            assert_eq!(actual, expected);
        }
        Ok(())
    }

    #[test]
    fn custom_dialect_with_int64_cast_dtype() -> Result<()> {
        let default_dialect = CustomDialectBuilder::new().build();
        let mysql_dialect = CustomDialectBuilder::new()
            .with_int64_cast_dtype(ast::DataType::Custom(
                ObjectName::from(vec![Ident::new("SIGNED")]),
                vec![],
            ))
            .build();

        for (dialect, identifier) in
            [(default_dialect, "BIGINT"), (mysql_dialect, "SIGNED")]
        {
            let unparser = Unparser::new(&dialect);
            let expr = Expr::Cast(Cast::new(Box::new(col("a")), DataType::Int64));
            let ast = unparser.expr_to_sql(&expr)?;

            let actual = format!("{ast}");
            let expected = format!(r#"CAST(a AS {identifier})"#);

            assert_eq!(actual, expected);
        }
        Ok(())
    }

    #[test]
    fn custom_dialect_with_int32_cast_dtype() -> Result<()> {
        let default_dialect = CustomDialectBuilder::new().build();
        let mysql_dialect = CustomDialectBuilder::new()
            .with_int32_cast_dtype(ast::DataType::Custom(
                ObjectName::from(vec![Ident::new("SIGNED")]),
                vec![],
            ))
            .build();

        for (dialect, identifier) in
            [(default_dialect, "INTEGER"), (mysql_dialect, "SIGNED")]
        {
            let unparser = Unparser::new(&dialect);
            let expr = Expr::Cast(Cast::new(Box::new(col("a")), DataType::Int32));
            let ast = unparser.expr_to_sql(&expr)?;

            let actual = format!("{ast}");
            let expected = format!(r#"CAST(a AS {identifier})"#);

            assert_eq!(actual, expected);
        }
        Ok(())
    }

    #[test]
    fn custom_dialect_with_timestamp_cast_dtype() -> Result<()> {
        let default_dialect = CustomDialectBuilder::new().build();
        let mysql_dialect = CustomDialectBuilder::new()
            .with_timestamp_cast_dtype(
                ast::DataType::Datetime(None),
                ast::DataType::Datetime(None),
            )
            .build();

        let timestamp = DataType::Timestamp(TimeUnit::Nanosecond, None);
        let timestamp_with_tz =
            DataType::Timestamp(TimeUnit::Nanosecond, Some("+08:00".into()));

        for (dialect, data_type, identifier) in [
            (&default_dialect, &timestamp, "TIMESTAMP"),
            (
                &default_dialect,
                &timestamp_with_tz,
                "TIMESTAMP WITH TIME ZONE",
            ),
            (&mysql_dialect, &timestamp, "DATETIME"),
            (&mysql_dialect, &timestamp_with_tz, "DATETIME"),
        ] {
            let unparser = Unparser::new(dialect);
            let expr = Expr::Cast(Cast::new(Box::new(col("a")), data_type.clone()));
            let ast = unparser.expr_to_sql(&expr)?;

            let actual = format!("{ast}");
            let expected = format!(r#"CAST(a AS {identifier})"#);

            assert_eq!(actual, expected);
        }
        Ok(())
    }

    #[test]
    fn custom_dialect_with_timestamp_cast_dtype_scalar_expr() -> Result<()> {
        let default_dialect = CustomDialectBuilder::new().build();
        let mysql_dialect = CustomDialectBuilder::new()
            .with_timestamp_cast_dtype(
                ast::DataType::Datetime(None),
                ast::DataType::Datetime(None),
            )
            .build();

        let timestamp = ScalarValue::TimestampMillisecond(Some(1738285549123), None);
        let timestamp_with_tz =
            ScalarValue::TimestampMillisecond(Some(1738285549123), Some("+08:00".into()));

        for (dialect, scalar, expected) in [
            (
                &default_dialect,
                &timestamp,
                "CAST('2025-01-31 01:05:49.123' AS TIMESTAMP)",
            ),
            (
                &default_dialect,
                &timestamp_with_tz,
                "CAST('2025-01-31T09:05:49.123+08:00' AS TIMESTAMP WITH TIME ZONE)",
            ),
            (
                &mysql_dialect,
                &timestamp,
                "CAST('2025-01-31 01:05:49.123' AS DATETIME)",
            ),
            (
                &mysql_dialect,
                &timestamp_with_tz,
                "CAST('2025-01-31T09:05:49.123+08:00' AS DATETIME)",
            ),
        ] {
            let unparser = Unparser::new(dialect);
            let expr = Expr::Literal(scalar.clone(), None);
            let ast = unparser.expr_to_sql(&expr)?;

            let actual = format!("{ast}");

            assert_eq!(actual, expected);
        }
        Ok(())
    }

    // MySQL `DATETIME` without precision is `DATETIME(0)` and rounds the
    // literal to whole seconds, which breaks equality and keyset seeks on
    // sub-second timestamps. The MySQL dialect must carry the unit's precision.
    #[test]
    fn mysql_timestamp_cast_keeps_fractional_precision() -> Result<()> {
        let unparser = Unparser::new(&MySqlDialect {});

        for (scalar, expected) in [
            (
                ScalarValue::TimestampSecond(Some(1789980940), None),
                "CAST('2026-09-21 08:55:40' AS DATETIME)",
            ),
            (
                ScalarValue::TimestampMillisecond(Some(1789980940006), None),
                "CAST('2026-09-21 08:55:40.006' AS DATETIME(3))",
            ),
            (
                ScalarValue::TimestampMicrosecond(Some(1789980940006000), None),
                "CAST('2026-09-21 08:55:40.006' AS DATETIME(6))",
            ),
            (
                ScalarValue::TimestampNanosecond(Some(1789980940006000000), None),
                "CAST('2026-09-21 08:55:40.006' AS DATETIME(6))",
            ),
        ] {
            let ast = unparser.expr_to_sql(&Expr::Literal(scalar, None))?;
            assert_eq!(format!("{ast}"), expected);
        }

        let expr = Expr::Cast(Cast::new(
            Box::new(col("a")),
            DataType::Timestamp(TimeUnit::Microsecond, None),
        ));
        let ast = unparser.expr_to_sql(&expr)?;
        assert_eq!(format!("{ast}"), "CAST(`a` AS DATETIME(6))");
        Ok(())
    }

    #[test]
    fn mysql_int8_cast_uses_signed() -> Result<()> {
        let unparser = Unparser::new(&MySqlDialect {});
        let expr = Expr::Cast(Cast::new(Box::new(col("a")), Int8));
        let ast = unparser.expr_to_sql(&expr)?;
        assert_eq!(format!("{ast}"), "CAST(`a` AS SIGNED)");
        Ok(())
    }

    #[test]
    fn custom_dialect_date32_ast_dtype() -> Result<()> {
        let default_dialect = CustomDialectBuilder::default().build();
        let sqlite_custom_dialect = CustomDialectBuilder::new()
            .with_date32_cast_dtype(ast::DataType::Text)
            .build();

        for (dialect, data_type, identifier) in [
            (&default_dialect, DataType::Date32, "DATE"),
            (&sqlite_custom_dialect, DataType::Date32, "TEXT"),
        ] {
            let unparser = Unparser::new(dialect);

            let expr = Expr::Cast(Cast::new(Box::new(col("a")), data_type));
            let ast = unparser.expr_to_sql(&expr)?;

            let actual = format!("{ast}");
            let expected = format!(r#"CAST(a AS {identifier})"#);

            assert_eq!(actual, expected);
        }
        Ok(())
    }

    /// A `Date32` literal is spelled as a cast, so it must take the same
    /// target type the dialect gives an `Expr::Cast` to `Date32`. SQLite gives
    /// the type name `DATE` numeric affinity: `CAST('1994-01-01' AS DATE)` is
    /// the integer `1994`, which a `YYYY-MM-DD` text column never matches, so a
    /// literal that ignores the dialect silently filters every row out.
    #[test]
    fn date32_literal_takes_the_dialects_cast_type() -> Result<()> {
        let default_dialect = CustomDialectBuilder::default().build();
        let text_custom_dialect = CustomDialectBuilder::new()
            .with_date32_cast_dtype(ast::DataType::Text)
            .build();
        let sqlite_dialect = SqliteDialect {};

        for (dialect, identifier) in [
            (&default_dialect as &dyn Dialect, "DATE"),
            (&text_custom_dialect, "TEXT"),
            (&sqlite_dialect, "TEXT"),
        ] {
            let unparser = Unparser::new(dialect);

            // 8766 days after the epoch is 1994-01-01.
            let literal = Expr::Literal(ScalarValue::Date32(Some(8766)), None);
            let ast = unparser.expr_to_sql(&literal)?;
            assert_eq!(
                format!("{ast}"),
                format!(r#"CAST('1994-01-01' AS {identifier})"#)
            );

            // The literal and an explicit cast to the same type must agree,
            // whichever of the two the planner leaves in the filter.
            let cast =
                Expr::Cast(Cast::new(Box::new(lit("1994-01-01")), DataType::Date32));
            let ast = unparser.expr_to_sql(&cast)?;
            assert_eq!(
                format!("{ast}"),
                format!(r#"CAST('1994-01-01' AS {identifier})"#)
            );
        }
        Ok(())
    }

    #[test]
    fn custom_dialect_division_operator() -> Result<()> {
        let default_dialect = CustomDialectBuilder::new().build();
        let duckdb_dialect = CustomDialectBuilder::new()
            .with_division_operator(BinaryOperator::DuckIntegerDivide)
            .build();

        for (dialect, expected) in
            [(default_dialect, "(a / b)"), (duckdb_dialect, "(a // b)")]
        {
            let unparser = Unparser::new(&dialect);
            let expr = Expr::BinaryExpr(BinaryExpr {
                left: Box::new(col("a")),
                op: Operator::Divide,
                right: Box::new(col("b")),
            });
            let ast = unparser.expr_to_sql(&expr)?;

            let actual = format!("{ast}");
            let expected = expected.to_string();

            assert_eq!(actual, expected);
        }
        Ok(())
    }

    #[test]
    fn bigquery_integer_division_preserves_cohort_hour_boundaries() -> Result<()> {
        let schema = Arc::new(datafusion_common::DFSchema::try_from(Schema::new(vec![
            Field::new("cutoff_seconds", DataType::Int64, false),
            Field::new("signup_seconds", DataType::Int64, false),
        ]))?);
        let dialect = BigQueryDialect::new();
        let unparser = Unparser::new(&dialect).with_schema(Arc::clone(&schema));
        let elapsed = col("cutoff_seconds") - col("signup_seconds");
        let hours = cast(elapsed.clone() / lit(3600_i64), DataType::Int64);
        assert_eq!(
            unparser.expr_to_sql(&hours)?.to_string(),
            "CAST(DIV((`cutoff_seconds` - `signup_seconds`), 3600) AS BIGINT)"
        );
        let fractional_hours = cast(elapsed, DataType::Float64) / lit(3600_f64);
        let fractional_sql = unparser.expr_to_sql(&fractional_hours)?.to_string();
        assert!(!fractional_sql.contains("DIV("), "{fractional_sql}");
        assert!(fractional_sql.contains(" / 3600.0"), "{fractional_sql}");
        let default = Unparser::new(&DefaultDialect {}).with_schema(schema);
        assert!(default.expr_to_sql(&hours)?.to_string().contains(" / 3600"));
        Ok(())
    }

    #[test]
    fn test_mssql_dialect_national_literal() -> Result<()> {
        struct MsSqlDialect;

        impl Dialect for MsSqlDialect {
            fn identifier_quote_style(&self, _identifier: &str) -> Option<char> {
                Some('[')
            }

            fn string_literal_to_sql(&self, s: &str) -> Option<ast::Expr> {
                if !s.is_ascii() {
                    Some(ast::Expr::value(ast::Value::NationalStringLiteral(
                        s.to_string(),
                    )))
                } else {
                    None
                }
            }
        }

        let dialect = MsSqlDialect;
        let unparser = Unparser::new(&dialect);

        // Get nation string literal for the custom mssql dialect
        for (s, expected) in [
            ("national string", "'national string'"),
            ("datafusion資料融合", "N'datafusion資料融合'"),
        ] {
            let expr = Expr::Literal(ScalarValue::Utf8(Some(s.to_string())), None);
            let ast = unparser.expr_to_sql(&expr)?;
            assert_eq!(ast.to_string(), expected);

            let expr = Expr::Literal(ScalarValue::Utf8View(Some(s.to_string())), None);
            let ast = unparser.expr_to_sql(&expr)?;
            assert_eq!(ast.to_string(), expected);

            let expr = Expr::Literal(ScalarValue::LargeUtf8(Some(s.to_string())), None);
            let ast = unparser.expr_to_sql(&expr)?;
            assert_eq!(ast.to_string(), expected);
        }

        let dialect = DefaultDialect {};
        let unparser = Unparser::new(&dialect);

        // Get normal string literal for default dialect
        for (s, expected) in [
            ("national string", "'national string'"),
            ("datafusion資料融合", "'datafusion資料融合'"),
        ] {
            let expr = Expr::Literal(ScalarValue::Utf8(Some(s.to_string())), None);
            let ast = unparser.expr_to_sql(&expr)?;
            assert_eq!(ast.to_string(), expected);

            let expr = Expr::Literal(ScalarValue::Utf8View(Some(s.to_string())), None);
            let ast = unparser.expr_to_sql(&expr)?;
            assert_eq!(ast.to_string(), expected);

            let expr = Expr::Literal(ScalarValue::LargeUtf8(Some(s.to_string())), None);
            let ast = unparser.expr_to_sql(&expr)?;
            assert_eq!(ast.to_string(), expected);
        }
        Ok(())
    }

    #[test]
    fn like_escape_char_is_written_as_a_dialect_string_literal() -> Result<()> {
        struct BackslashEscapeDialect;

        impl Dialect for BackslashEscapeDialect {
            fn identifier_quote_style(&self, _identifier: &str) -> Option<char> {
                None
            }

            fn string_literal_to_sql(&self, s: &str) -> Option<ast::Expr> {
                Some(ast::Expr::value(SingleQuotedString(s.replace('\\', r"\\"))))
            }
        }

        let like = |case_insensitive| {
            Expr::Like(Like {
                negated: false,
                expr: Box::new(col("a")),
                pattern: Box::new(lit("x")),
                escape_char: Some('\\'),
                case_insensitive,
            })
        };
        let similar_to = Expr::SimilarTo(Like {
            negated: false,
            expr: Box::new(col("a")),
            pattern: Box::new(lit("x")),
            escape_char: Some('\\'),
            case_insensitive: false,
        });

        let escaping = Unparser::new(&BackslashEscapeDialect);
        let default = Unparser::new(&DefaultDialect {});
        for (expr, escaped, unescaped) in [
            (
                like(false),
                r"a LIKE 'x' ESCAPE '\\'",
                r"a LIKE 'x' ESCAPE '\'",
            ),
            (
                like(true),
                r"a ILIKE 'x' ESCAPE '\\'",
                r"a ILIKE 'x' ESCAPE '\'",
            ),
            (
                similar_to,
                r"a LIKE 'x' ESCAPE '\\'",
                r"a LIKE 'x' ESCAPE '\'",
            ),
        ] {
            assert_eq!(escaping.expr_to_sql(&expr)?.to_string(), escaped);
            assert_eq!(default.expr_to_sql(&expr)?.to_string(), unescaped);
        }
        Ok(())
    }

    #[test]
    fn test_cast_value_to_dict_expr() {
        let tests = [(
            Expr::Cast(Cast::new(
                Box::new(Expr::Literal(
                    ScalarValue::Utf8(Some("variation".to_string())),
                    None,
                )),
                DataType::Dictionary(Box::new(Int8), Box::new(DataType::Utf8)),
            )),
            "'variation'",
        )];
        for (value, expected) in tests {
            let dialect = CustomDialectBuilder::new().build();
            let unparser = Unparser::new(&dialect);

            let ast = unparser.expr_to_sql(&value).expect("to be unparsed");
            let actual = format!("{ast}");

            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn test_array_literal_scalar_value_to_sql_postgres() -> Result<()> {
        let dialect: Arc<dyn Dialect> = Arc::new(PostgreSqlDialect {});
        let unparser = Unparser::new(dialect.as_ref());

        let expr = Expr::Literal(
            ScalarValue::List(ScalarValue::new_list_nullable(
                &[
                    ScalarValue::Int32(Some(1)),
                    ScalarValue::Int32(Some(2)),
                    ScalarValue::Int32(Some(3)),
                ],
                &DataType::Int32,
            )),
            None,
        );

        let ast = unparser.expr_to_sql(&expr)?;
        assert_eq!(ast.to_string(), "ARRAY[1, 2, 3]");

        Ok(())
    }

    #[test]
    fn test_nested_array_literal_scalar_value_to_sql_postgres() -> Result<()> {
        let dialect: Arc<dyn Dialect> = Arc::new(PostgreSqlDialect {});
        let unparser = Unparser::new(dialect.as_ref());

        let inner_type = DataType::Int32;
        let nested_type =
            DataType::List(Arc::new(Field::new_list_field(inner_type.clone(), true)));

        let expr = Expr::Literal(
            ScalarValue::List(ScalarValue::new_list_nullable(
                &[
                    ScalarValue::List(ScalarValue::new_list_nullable(
                        &[ScalarValue::Int32(Some(1)), ScalarValue::Int32(Some(2))],
                        &inner_type,
                    )),
                    ScalarValue::List(ScalarValue::new_list_nullable(
                        &[ScalarValue::Int32(Some(3)), ScalarValue::Int32(Some(4))],
                        &inner_type,
                    )),
                ],
                &nested_type,
            )),
            None,
        );

        let ast = unparser.expr_to_sql(&expr)?;
        assert_eq!(ast.to_string(), "ARRAY[ARRAY[1, 2], ARRAY[3, 4]]");

        Ok(())
    }

    #[test]
    fn test_round_scalar_fn_to_expr() -> Result<()> {
        let default_dialect: Arc<dyn Dialect> = Arc::new(
            CustomDialectBuilder::new()
                .with_identifier_quote_style('"')
                .build(),
        );
        let postgres_dialect: Arc<dyn Dialect> = Arc::new(PostgreSqlDialect {});

        for (dialect, expected) in [
            (default_dialect, r#"round(CAST("a" AS DOUBLE), 2)"#),
            (
                postgres_dialect,
                r#"round(CAST(CAST("a" AS DOUBLE PRECISION) AS NUMERIC), 2)"#,
            ),
        ] {
            let unparser = Unparser::new(dialect.as_ref());
            let expr = Expr::ScalarFunction(ScalarFunction {
                func: Arc::new(ScalarUDF::from(
                    datafusion_functions::math::round::RoundFunc::new(),
                )),
                args: vec![
                    Expr::Cast(Cast::new(Box::new(col("a")), DataType::Float64)),
                    Expr::Literal(ScalarValue::Int64(Some(2)), None),
                ],
            });
            let ast = unparser.expr_to_sql(&expr)?;

            assert_eq!(ast.to_string(), expected);
        }
        Ok(())
    }

    /// PostgreSQL rounds the first argument of `round` as a `numeric`, which
    /// breaks a tie away from zero as DataFusion does. A cast to a `numeric`
    /// stays: `round(CAST(x AS DECIMAL(10, 1)), 0)` of 1.45 is 2, as in
    /// DataFusion, and rounding 1.45 itself to no places gives 1. A cast to a
    /// float stays inside the cast to `numeric`. Any other cast, such as one to
    /// an unsigned type PostgreSQL has no name for, becomes the cast to
    /// `numeric`.
    #[test]
    fn test_postgres_round_keeps_the_cast_of_its_argument() -> Result<()> {
        let unparser = Unparser::new(&PostgreSqlDialect {});
        let round = |argument: Expr| {
            Expr::ScalarFunction(ScalarFunction {
                func: Arc::new(ScalarUDF::from(
                    datafusion_functions::math::round::RoundFunc::new(),
                )),
                args: vec![argument, Expr::Literal(ScalarValue::Int64(Some(0)), None)],
            })
        };
        let cast = |data_type| Expr::Cast(Cast::new(Box::new(col("a")), data_type));

        for (argument, expected) in [
            (
                cast(DataType::Decimal128(10, 1)),
                r#"round(CAST("a" AS DECIMAL(10,1)), 0)"#,
            ),
            (
                cast(DataType::Decimal128(38, 0)),
                r#"round(CAST("a" AS DECIMAL(38,0)), 0)"#,
            ),
            (
                cast(DataType::Float64),
                r#"round(CAST(CAST("a" AS DOUBLE PRECISION) AS NUMERIC), 0)"#,
            ),
            (cast(DataType::Int64), r#"round(CAST("a" AS NUMERIC), 0)"#),
            (cast(DataType::UInt8), r#"round(CAST("a" AS NUMERIC), 0)"#),
            (cast(DataType::UInt64), r#"round(CAST("a" AS NUMERIC), 0)"#),
            (cast(DataType::Utf8), r#"round(CAST("a" AS NUMERIC), 0)"#),
            (col("a"), r#"round(CAST("a" AS NUMERIC), 0)"#),
        ] {
            let actual = unparser.expr_to_sql(&round(argument.clone()))?.to_string();
            assert_eq!(actual, expected, "{argument}");
        }
        Ok(())
    }

    #[test]
    fn test_postgres_array_has() -> Result<()> {
        let default_dialect: Arc<dyn Dialect> = Arc::new(DefaultDialect {});
        let postgres_dialect: Arc<dyn Dialect> = Arc::new(PostgreSqlDialect {});
        let has = array_has(col("items"), lit(1));
        let any = array_eq_any(col("items"), lit(1));

        for (dialect, expr, expected) in [
            (&default_dialect, has.clone(), r#"array_has("items", 1)"#),
            (
                &postgres_dialect,
                has,
                r#"(cardinality(array_positions("items", 1)) > 0)"#,
            ),
            (
                &postgres_dialect,
                array_has(col("items"), col("a")),
                r#"CASE WHEN "a" IS NOT NULL THEN cardinality(array_positions("items", "a")) > 0 END"#,
            ),
            (&default_dialect, any.clone(), r#"1 = ANY("items")"#),
            (&postgres_dialect, any, r#"1 = ANY("items")"#),
        ] {
            let unparser = Unparser::new(dialect.as_ref());
            let actual = format!("{}", unparser.expr_to_sql(&expr)?);
            assert_eq!(actual, expected);
        }

        Ok(())
    }

    #[test]
    fn operands_keep_the_parentheses_that_some_engine_needs() -> Result<()> {
        let default: Arc<dyn Dialect> = Arc::new(DefaultDialect {});
        let postgres: Arc<dyn Dialect> = Arc::new(PostgreSqlDialect {});
        let mysql: Arc<dyn Dialect> = Arc::new(MySqlDialect {});
        let duckdb: Arc<dyn Dialect> = Arc::new(DuckDBDialect::new());
        let binary_op = |l: Expr, op: Operator, r: Expr| {
            Expr::BinaryExpr(BinaryExpr::new(Box::new(l), op, Box::new(r)))
        };
        let schema = Arc::new(datafusion_common::DFSchema::try_from(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int64, true),
        ]))?);
        for (dialect, expr, plain, pretty) in [
            (
                &postgres,
                array_eq_any(col("items"), !col("a")),
                r#"(NOT ("a")) = ANY("items")"#,
                r#"(NOT ("a")) = ANY("items")"#,
            ),
            (
                &postgres,
                array_eq_any(col("items"), col("a").eq(col("b"))),
                r#"("a" = "b") = ANY("items")"#,
                r#"("a" = "b") = ANY("items")"#,
            ),
            (
                &default,
                Expr::Negative(Box::new(lit(-5))),
                "-(-5)",
                "-(-5)",
            ),
            (
                &default,
                Expr::Negative(Box::new(Expr::Negative(Box::new(col("a"))))),
                "-(-a)",
                "-(-a)",
            ),
            // SQLite reads `a || b + c` as `(a || b) + c`.
            (
                &default,
                binary_op(col("a"), Operator::StringConcat, col("b") + col("c")),
                "(a || (b + c))",
                "(a || (b + c))",
            ),
            // DuckDB reads `a -> b = c` as `a -> (b = c)`.
            (
                &duckdb,
                binary_op(col("a"), Operator::Arrow, col("b")).eq(col("c")),
                r#"(("a" -> "b") = "c")"#,
                r#"("a" -> "b") = "c""#,
            ),
            (
                &duckdb,
                binary_op(col("a") + col("b"), Operator::IntegerDivide, lit(2)),
                r#"(("a" + "b") // 2)"#,
                r#"("a" + "b") // 2"#,
            ),
            // DuckDB reads `a OR b -> c` as `(a OR b) -> c`.
            (
                &duckdb,
                col("a").or(binary_op(col("b"), Operator::Arrow, col("c"))),
                r#"("a" OR ("b" -> "c"))"#,
                r#""a" OR ("b" -> "c")"#,
            ),
            (
                &duckdb,
                binary_op(col("b"), Operator::LongArrow, col("c")).and(col("a")),
                r#"(("b" ->> "c") AND "a")"#,
                r#"("b" ->> "c") AND "a""#,
            ),
            // Three-valued AND and OR are associative, arithmetic is not.
            (
                &default,
                col("a").and(col("b").and(col("c"))),
                "(a AND (b AND c))",
                "a AND b AND c",
            ),
            (
                &default,
                (col("a") + (col("b") + col("c"))) * (col("d") * col("e")),
                "((a + (b + c)) * (d * e))",
                "(a + (b + c)) * (d * e)",
            ),
            (
                &mysql,
                binary_op(col("a") + col("b"), Operator::Divide, lit(2_i64)),
                "((`a` + `b`) DIV 2)",
                "(`a` + `b`) DIV 2",
            ),
            (
                &default,
                (!col("a")).like(col("b").eq(col("c"))),
                "(NOT (a)) LIKE (b = c)",
                "(NOT (a)) LIKE (b = c)",
            ),
        ] {
            for (is_pretty, expected) in [(false, plain), (true, pretty)] {
                let unparser = Unparser::new(dialect.as_ref())
                    .with_pretty(is_pretty)
                    .with_schema(Arc::clone(&schema));
                assert_eq!(unparser.expr_to_sql(&expr)?.to_string(), expected);
            }
        }
        Ok(())
    }

    /// Regression test for https://github.com/apache/datafusion/issues/23056
    ///
    /// Deeply-nested expressions whose unparse path routes through scalar
    /// function arguments and dialect scalar-function overrides used to
    /// overflow the OS stack even with `recursive_protection` enabled,
    /// because the per-level stack cost of those paths exceeds the default
    /// `recursive` red zone and the unparser installed no [`StackGuard`].
    ///
    /// This test only asserts the protected behavior, so it is gated on the
    /// `recursive_protection` feature. Without that feature the unparser is
    /// not stack-safe by design and a deep enough expression will overflow.
    #[cfg(feature = "recursive_protection")]
    #[test]
    fn test_deeply_nested_expr_does_not_overflow_stack() {
        // Far deeper than the ~60 levels that overflow without protection, but
        // bounded so the trampoline's heap stacks stay reasonable in debug.
        const DEPTH: usize = 2_000;

        // Run on an explicit, realistically-sized thread stack. The work is
        // performed on a spawned thread so an overflow (in the unfixed code)
        // aborts the process and fails the test deterministically rather than
        // depending on the harness thread's stack size.
        let handle = std::thread::Builder::new()
            .stack_size(2 * 1024 * 1024)
            .spawn(|| {
                // 1. Linear chain through a dialect scalar-function override:
                //    array_has(array_has(... array_has(col, 'x') ...), 'x').
                //    PostgreSqlDialect unparses array_has via array_has_to_sql,
                //    which recurses back into the unparser for each argument.
                let mut nested_fn: Expr = col("c");
                for _ in 0..DEPTH {
                    nested_fn = array_has(nested_fn, lit("x"));
                }
                let pg = PostgreSqlDialect {};
                Unparser::new(&pg)
                    .expr_to_sql(&nested_fn)
                    .expect("deeply nested scalar function should unparse");

                // 2. Linear chain of plain binary operators, exercising the
                //    inner -> inner recursion on the default dialect.
                let mut nested_binary: Expr = col("c");
                for _ in 0..DEPTH {
                    nested_binary = nested_binary + lit(1);
                }
                Unparser::default()
                    .expr_to_sql(&nested_binary)
                    .expect("deeply nested binary expression should unparse");

                // 3. Same binary chain in pretty mode. Pretty mode runs
                //    `remove_unnecessary_nesting` at every level, which recurses
                //    alongside the unparse itself; this locks down that second
                //    recursion site fixed by this PR.
                Unparser::default()
                    .with_pretty(true)
                    .expr_to_sql(&nested_binary)
                    .expect(
                        "deeply nested binary expression should unparse in pretty mode",
                    );

                // 4. An operator the dialect writes as a function: in a chain on
                //    either side, and once over a chain it does not rewrite.
                let duckdb = DuckDBDialect::new();
                let binary = datafusion_expr::binary_expr;
                for op in [Operator::BitwiseXor, Operator::RegexNotIMatch] {
                    let mut on_the_left = col("c");
                    let mut on_the_right = col("c");
                    let mut below = col("c");
                    for _ in 0..DEPTH {
                        on_the_left = binary(on_the_left, op, lit(1));
                        on_the_right = binary(lit(1), op, on_the_right);
                        below = below + lit(1);
                    }
                    for expr in [on_the_left, on_the_right, binary(below, op, lit(1))] {
                        for pretty in [false, true] {
                            Unparser::new(&duckdb)
                                .with_pretty(pretty)
                                .expr_to_sql(&expr)
                                .expect("deeply nested operator should unparse");
                        }
                    }
                }
            })
            .unwrap();

        // If the unparser overflows, the process aborts and this join is never
        // reached; otherwise the spawned thread returns cleanly.
        handle.join().expect("unparsing thread should not panic");
    }

    #[cfg(feature = "recursive_protection")]
    #[test]
    fn test_expr_to_sql_does_not_mutate_recursive_minimum_stack_size() -> Result<()> {
        const DEFAULT_RECURSIVE_RED_ZONE: usize = 128 * 1024;

        let previous_minimum = recursive::get_minimum_stack_size();
        recursive::set_minimum_stack_size(DEFAULT_RECURSIVE_RED_ZONE);

        let observed_minimum = Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX));
        let dialect = DuckDBDialect::new().with_custom_scalar_overrides(vec![(
            "dummy_udf",
            Box::new({
                let observed_minimum = Arc::clone(&observed_minimum);
                move |unparser: &Unparser, args: &[Expr]| {
                    observed_minimum.store(
                        recursive::get_minimum_stack_size(),
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    unparser.scalar_function_to_sql("dummy_udf", args).map(Some)
                }
            }) as ScalarFnToSqlHandler,
        )]);
        let expr = ScalarUDF::new_from_impl(DummyUDF::new()).call(vec![col("a")]);

        let result = Unparser::new(&dialect).expr_to_sql(&expr);
        let final_minimum = recursive::get_minimum_stack_size();
        recursive::set_minimum_stack_size(previous_minimum);

        result?;
        assert_eq!(
            observed_minimum.load(std::sync::atomic::Ordering::Relaxed),
            DEFAULT_RECURSIVE_RED_ZONE
        );
        assert_eq!(final_minimum, DEFAULT_RECURSIVE_RED_ZONE);

        Ok(())
    }

    #[test]
    fn case_propagates_operand_and_else_errors() {
        let unsupported = Expr::Literal(ScalarValue::DurationSecond(Some(1)), None);
        let expressions = [
            Expr::Case(Case::new(
                Some(Box::new(unsupported.clone())),
                vec![(Box::new(lit(1)), Box::new(lit(2)))],
                None,
            )),
            Expr::Case(Case::new(
                None,
                vec![(Box::new(lit(true)), Box::new(lit(1)))],
                Some(Box::new(unsupported)),
            )),
        ];

        for expr in expressions {
            let error = expr_to_sql(&expr).expect_err("unsupported CASE child");
            assert!(error.to_string().contains("Unsupported scalar"));
        }
    }

    #[test]
    fn test_window_func_support_window_frame() -> Result<()> {
        let default_dialect: Arc<dyn Dialect> =
            Arc::new(CustomDialectBuilder::new().build());

        let test_dialect: Arc<dyn Dialect> = Arc::new(
            CustomDialectBuilder::new()
                .with_window_func_support_window_frame(false)
                .build(),
        );

        for (dialect, expected) in [
            (
                default_dialect,
                "rank() OVER (ORDER BY a ASC NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)",
            ),
            (test_dialect, "rank() OVER (ORDER BY a ASC NULLS FIRST)"),
        ] {
            let unparser = Unparser::new(dialect.as_ref());
            let func = WindowFunctionDefinition::WindowUDF(rank_udwf());
            let mut window_func = WindowFunction::new(func, vec![]);
            window_func.params.order_by = vec![Sort::new(col("a"), true, true)];
            let expr = Expr::from(window_func);
            let ast = unparser.expr_to_sql(&expr)?;

            let actual = ast.to_string();
            let expected = expected.to_string();

            assert_eq!(actual, expected);
        }
        Ok(())
    }

    #[test]
    fn test_from_unixtime() -> Result<()> {
        let default_dialect: Arc<dyn Dialect> = Arc::new(DefaultDialect {});
        let sqlite_dialect: Arc<dyn Dialect> = Arc::new(SqliteDialect {});

        for (dialect, expected) in [
            (default_dialect, "from_unixtime(date_col)"),
            (sqlite_dialect, "datetime(`date_col`, 'unixepoch')"),
        ] {
            let unparser = Unparser::new(dialect.as_ref());
            let expr = Expr::ScalarFunction(ScalarFunction {
                func: Arc::new(ScalarUDF::from(FromUnixtimeFunc::default())),
                args: vec![col("date_col")],
            });

            let ast = unparser.expr_to_sql(&expr)?;

            let actual = ast.to_string();
            let expected = expected.to_string();

            assert_eq!(actual, expected);
        }
        Ok(())
    }

    #[test]
    fn test_date_trunc() -> Result<()> {
        let default_dialect: Arc<dyn Dialect> = Arc::new(DefaultDialect {});
        let sqlite_dialect: Arc<dyn Dialect> = Arc::new(SqliteDialect {});
        let bigquery_dialect: Arc<dyn Dialect> = Arc::new(BigQueryDialect::new());

        for (dialect, precision, expected) in [
            (
                Arc::clone(&default_dialect),
                "YEAR",
                "date_trunc('YEAR', date_col)",
            ),
            (
                Arc::clone(&sqlite_dialect),
                "YEAR",
                "strftime('%Y', `date_col`)",
            ),
            // BigQuery reverses the argument order and emits the granularity as
            // a bare keyword (not a quoted string).
            (
                Arc::clone(&bigquery_dialect),
                "YEAR",
                "TIMESTAMP_TRUNC(`date_col`, YEAR)",
            ),
            (
                Arc::clone(&bigquery_dialect),
                "QUARTER",
                "TIMESTAMP_TRUNC(`date_col`, QUARTER)",
            ),
            // DataFusion truncates weeks to Monday → BigQuery ISOWEEK (also
            // Monday-based), not the Sunday-based bare WEEK.
            (
                Arc::clone(&bigquery_dialect),
                "WEEK",
                "TIMESTAMP_TRUNC(`date_col`, ISOWEEK)",
            ),
            (
                Arc::clone(&bigquery_dialect),
                "MONTH",
                "TIMESTAMP_TRUNC(`date_col`, MONTH)",
            ),
            (
                Arc::clone(&bigquery_dialect),
                "SECOND",
                "TIMESTAMP_TRUNC(`date_col`, SECOND)",
            ),
            (
                Arc::clone(&default_dialect),
                "MONTH",
                "date_trunc('MONTH', date_col)",
            ),
            (
                Arc::clone(&sqlite_dialect),
                "MONTH",
                "strftime('%Y-%m', `date_col`)",
            ),
            (
                Arc::clone(&default_dialect),
                "DAY",
                "date_trunc('DAY', date_col)",
            ),
            (
                Arc::clone(&sqlite_dialect),
                "DAY",
                "strftime('%Y-%m-%d', `date_col`)",
            ),
            (
                Arc::clone(&default_dialect),
                "HOUR",
                "date_trunc('HOUR', date_col)",
            ),
            (
                Arc::clone(&sqlite_dialect),
                "HOUR",
                "strftime('%Y-%m-%d %H', `date_col`)",
            ),
            (
                Arc::clone(&default_dialect),
                "MINUTE",
                "date_trunc('MINUTE', date_col)",
            ),
            (
                Arc::clone(&sqlite_dialect),
                "MINUTE",
                "strftime('%Y-%m-%d %H:%M', `date_col`)",
            ),
            (default_dialect, "SECOND", "date_trunc('SECOND', date_col)"),
            (
                sqlite_dialect,
                "SECOND",
                "strftime('%Y-%m-%d %H:%M:%S', `date_col`)",
            ),
        ] {
            let unparser = Unparser::new(dialect.as_ref());
            let expr = Expr::ScalarFunction(ScalarFunction {
                func: Arc::new(ScalarUDF::from(
                    datafusion_functions::datetime::date_trunc::DateTruncFunc::new(),
                )),
                args: vec![
                    Expr::Literal(ScalarValue::Utf8(Some(precision.to_string())), None),
                    col("date_col"),
                ],
            });

            let ast = unparser.expr_to_sql(&expr)?;

            let actual = ast.to_string();
            let expected = expected.to_string();

            assert_eq!(actual, expected);
        }
        Ok(())
    }

    #[test]
    fn test_dictionary_to_sql() -> Result<()> {
        let dialect = CustomDialectBuilder::new().build();

        let unparser = Unparser::new(&dialect);

        let arrow_field = Arc::new(Field::new(
            "",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            true,
        ));
        let ast_dtype = unparser.arrow_dtype_to_ast_dtype(&arrow_field)?;

        assert_eq!(ast_dtype, ast::DataType::Varchar(None));

        Ok(())
    }

    #[test]
    fn test_run_end_encoded_to_sql() -> Result<()> {
        let dialect = CustomDialectBuilder::new().build();

        let unparser = Unparser::new(&dialect);

        let ast_dtype = unparser.arrow_dtype_to_ast_dtype(
            &DataType::RunEndEncoded(
                Field::new("run_ends", DataType::Int32, false).into(),
                Field::new("values", DataType::Utf8, true).into(),
            )
            .into_nullable_field_ref(),
        )?;

        assert_eq!(ast_dtype, ast::DataType::Varchar(None));

        Ok(())
    }

    #[test]
    fn test_utf8_view_to_sql() -> Result<()> {
        let dialect = CustomDialectBuilder::new()
            .with_utf8_cast_dtype(ast::DataType::Char(None))
            .build();
        let unparser = Unparser::new(&dialect);

        let arrow_field = Arc::new(Field::new("", DataType::Utf8View, true));
        let ast_dtype = unparser.arrow_dtype_to_ast_dtype(&arrow_field)?;

        assert_eq!(ast_dtype, ast::DataType::Char(None));

        let expr = cast(col("a"), DataType::Utf8View);
        let ast = unparser.expr_to_sql(&expr)?;

        let actual = format!("{ast}");
        let expected = r#"CAST(a AS CHAR)"#.to_string();

        assert_eq!(actual, expected);

        let expr = col("a").eq(lit(ScalarValue::Utf8View(Some("hello".to_string()))));
        let ast = unparser.expr_to_sql(&expr)?;

        let actual = format!("{ast}");
        let expected = r#"(a = 'hello')"#.to_string();

        assert_eq!(actual, expected);

        let expr = col("a").is_not_null();

        let ast = unparser.expr_to_sql(&expr)?;
        let actual = format!("{ast}");
        let expected = r#"a IS NOT NULL"#.to_string();

        assert_eq!(actual, expected);

        let expr = col("a").is_null();

        let ast = unparser.expr_to_sql(&expr)?;
        let actual = format!("{ast}");
        let expected = r#"a IS NULL"#.to_string();

        assert_eq!(actual, expected);

        Ok(())
    }

    #[test]
    fn test_custom_scalar_overrides_duckdb() -> Result<()> {
        let duckdb_default = DuckDBDialect::new();
        let duckdb_extended = DuckDBDialect::new().with_custom_scalar_overrides(vec![(
            "dummy_udf",
            Box::new(|unparser: &Unparser, args: &[Expr]| {
                unparser.scalar_function_to_sql("smart_udf", args).map(Some)
            }) as ScalarFnToSqlHandler,
        )]);

        for (dialect, expected) in [
            (duckdb_default, r#"dummy_udf("a", "b")"#),
            (duckdb_extended, r#"smart_udf("a", "b")"#),
        ] {
            let unparser = Unparser::new(&dialect);
            let expr =
                ScalarUDF::new_from_impl(DummyUDF::new()).call(vec![col("a"), col("b")]);
            let actual = format!("{}", unparser.expr_to_sql(&expr)?);
            assert_eq!(actual, expected);
        }

        Ok(())
    }

    #[test]
    fn test_cast_timestamp_sqlite() -> Result<()> {
        let dialect: Arc<dyn Dialect> = Arc::new(SqliteDialect {});

        let unparser = Unparser::new(dialect.as_ref());
        let expr = Expr::Cast(Cast::new(
            Box::new(col("a")),
            DataType::Timestamp(TimeUnit::Nanosecond, None),
        ));

        let ast = unparser.expr_to_sql(&expr)?;

        let actual = ast.to_string();
        let expected = "CAST(`a` AS TEXT)".to_string();

        assert_eq!(actual, expected);

        Ok(())
    }

    #[test]
    fn test_timestamp_with_tz_format() -> Result<()> {
        let default_dialect: Arc<dyn Dialect> =
            Arc::new(CustomDialectBuilder::new().build());

        let duckdb_dialect: Arc<dyn Dialect> = Arc::new(DuckDBDialect::new());
        let bigquery_dialect: Arc<dyn Dialect> = Arc::new(BigQueryDialect::new());
        let snowflake_dialect: Arc<dyn Dialect> = Arc::new(SnowflakeDialect::new());

        for (dialect, scalar, expected) in [
            (
                Arc::clone(&default_dialect),
                ScalarValue::TimestampSecond(Some(1757934000), Some("+00:00".into())),
                "CAST('2025-09-15T11:00:00+00:00' AS TIMESTAMP WITH TIME ZONE)",
            ),
            (
                Arc::clone(&default_dialect),
                ScalarValue::TimestampMillisecond(
                    Some(1757934000123),
                    Some("+01:00".into()),
                ),
                "CAST('2025-09-15T12:00:00.123+01:00' AS TIMESTAMP WITH TIME ZONE)",
            ),
            (
                Arc::clone(&default_dialect),
                ScalarValue::TimestampMicrosecond(
                    Some(1757934000123456),
                    Some("-01:00".into()),
                ),
                "CAST('2025-09-15T10:00:00.123456-01:00' AS TIMESTAMP WITH TIME ZONE)",
            ),
            (
                Arc::clone(&default_dialect),
                ScalarValue::TimestampNanosecond(
                    Some(1757934000123456789),
                    Some("+00:00".into()),
                ),
                "CAST('2025-09-15T11:00:00.123456789+00:00' AS TIMESTAMP WITH TIME ZONE)",
            ),
            (
                Arc::clone(&duckdb_dialect),
                ScalarValue::TimestampSecond(Some(1757934000), Some("+00:00".into())),
                "CAST('2025-09-15T11:00:00+00:00' AS TIMESTAMP WITH TIME ZONE)",
            ),
            (
                Arc::clone(&duckdb_dialect),
                ScalarValue::TimestampMillisecond(
                    Some(1757934000123),
                    Some("+01:00".into()),
                ),
                "CAST('2025-09-15T12:00:00.123+01:00' AS TIMESTAMP WITH TIME ZONE)",
            ),
            (
                Arc::clone(&duckdb_dialect),
                ScalarValue::TimestampMicrosecond(
                    Some(1757934000123456),
                    Some("-01:00".into()),
                ),
                "CAST('2025-09-15T10:00:00.123456-01:00' AS TIMESTAMP WITH TIME ZONE)",
            ),
            (
                Arc::clone(&duckdb_dialect),
                ScalarValue::TimestampNanosecond(
                    Some(1757934000123456789),
                    Some("+00:00".into()),
                ),
                "CAST('2025-09-15T11:00:00.123456789+00:00' AS TIMESTAMP WITH TIME ZONE)",
            ),
            (
                Arc::clone(&bigquery_dialect),
                ScalarValue::TimestampSecond(Some(1757934000), Some("+00:00".into())),
                "CAST('2025-09-15T11:00:00+00:00' AS TIMESTAMP)",
            ),
            (
                Arc::clone(&bigquery_dialect),
                ScalarValue::TimestampMillisecond(
                    Some(1757934000123),
                    Some("+01:00".into()),
                ),
                "CAST('2025-09-15T12:00:00.123+01:00' AS TIMESTAMP)",
            ),
            (
                Arc::clone(&bigquery_dialect),
                ScalarValue::TimestampMicrosecond(
                    Some(1757934000123456),
                    Some("-01:00".into()),
                ),
                "CAST('2025-09-15T10:00:00.123456-01:00' AS TIMESTAMP)",
            ),
            // BigQuery holds microseconds and refuses a longer literal outright,
            // so the fractional second is truncated for it alone.
            (
                Arc::clone(&bigquery_dialect),
                ScalarValue::TimestampNanosecond(
                    Some(1757934000123456789),
                    Some("+00:00".into()),
                ),
                "CAST('2025-09-15T11:00:00.123456+00:00' AS TIMESTAMP)",
            ),
            (
                Arc::clone(&snowflake_dialect),
                ScalarValue::TimestampMillisecond(
                    Some(1757934000123),
                    Some("+01:00".into()),
                ),
                "CAST('2025-09-15T12:00:00.123+01:00' AS TIMESTAMP WITH TIME ZONE)",
            ),
        ] {
            let unparser = Unparser::new(dialect.as_ref());

            let expr = Expr::Literal(scalar, None);

            let actual = format!("{}", unparser.expr_to_sql(&expr)?);
            assert_eq!(actual, expected);
        }
        Ok(())
    }

    #[test]
    fn test_timestamp_literal_passes_tz_to_dialect() -> Result<()> {
        // Puts the time zone it receives into the cast type, so the generated
        // SQL shows which zone the unparser passed to the dialect.
        struct TzEchoDialect;

        impl Dialect for TzEchoDialect {
            fn identifier_quote_style(&self, _identifier: &str) -> Option<char> {
                None
            }

            fn timestamp_cast_dtype(
                &self,
                _time_unit: &TimeUnit,
                tz: &Option<Arc<str>>,
            ) -> ast::DataType {
                match tz {
                    Some(tz) => ast::DataType::Custom(
                        ObjectName::from(vec![Ident::new("TIMESTAMPTZ")]),
                        vec![tz.to_string()],
                    ),
                    None => ast::DataType::Timestamp(None, TimezoneInfo::None),
                }
            }
        }

        let unparser = Unparser::new(&TzEchoDialect);

        let literal = Expr::Literal(
            ScalarValue::TimestampSecond(Some(1704078000), Some("Asia/Tokyo".into())),
            None,
        );
        let cast_expr = cast(
            col("a"),
            DataType::Timestamp(TimeUnit::Second, Some("Asia/Tokyo".into())),
        );

        for (expr, expected) in [
            (
                literal,
                "CAST('2024-01-01T12:00:00+09:00' AS TIMESTAMPTZ(Asia/Tokyo))",
            ),
            (cast_expr, "a AT TIME ZONE 'Asia/Tokyo'"),
        ] {
            let actual = format!("{}", unparser.expr_to_sql(&expr)?);
            assert_eq!(actual, expected);
        }
        Ok(())
    }

    #[test]
    fn test_bigquery_dialect_overrides() -> Result<()> {
        let bigquery_dialect: Arc<dyn Dialect> = Arc::new(BigQueryDialect::new());
        let unparser = Unparser::new(bigquery_dialect.as_ref());

        // date_field_extract_style: EXTRACT instead of date_part
        let expr = Expr::ScalarFunction(ScalarFunction {
            func: Arc::new(ScalarUDF::new_from_impl(
                datafusion_functions::datetime::date_part::DatePartFunc::new(),
            )),
            args: vec![lit("YEAR"), col("date_col")],
        });
        let actual = format!("{}", unparser.expr_to_sql(&expr)?);
        assert_eq!(actual, "EXTRACT(YEAR FROM `date_col`)");

        // interval_style: SQL standard instead of PostgresVerbose
        let expr = interval_year_month_lit("3 months");
        let actual = format!("{}", unparser.expr_to_sql(&expr)?);
        assert_eq!(actual, "INTERVAL '3' MONTH");

        // float64_ast_dtype: FLOAT64 instead of DOUBLE
        let expr = cast(col("a"), DataType::Float64);
        let actual = format!("{}", unparser.expr_to_sql(&expr)?);
        assert_eq!(actual, "CAST(`a` AS FLOAT64)");

        // supports_column_alias_in_table_alias: false
        assert!(!bigquery_dialect.supports_column_alias_in_table_alias());

        // utf8_cast_dtype: STRING instead of VARCHAR
        let expr = cast(col("a"), DataType::Utf8);
        let actual = format!("{}", unparser.expr_to_sql(&expr)?);
        assert_eq!(actual, "CAST(`a` AS STRING)");

        // large_utf8_cast_dtype: STRING instead of TEXT
        let expr = cast(col("a"), DataType::LargeUtf8);
        let actual = format!("{}", unparser.expr_to_sql(&expr)?);
        assert_eq!(actual, "CAST(`a` AS STRING)");

        // timestamp_cast_dtype: TIMESTAMP (no WITH TIME ZONE)
        let expr = cast(
            col("a"),
            DataType::Timestamp(TimeUnit::Microsecond, Some("+00:00".into())),
        );
        let actual = format!("{}", unparser.expr_to_sql(&expr)?);
        assert_eq!(actual, "CAST(`a` AS TIMESTAMP)");

        Ok(())
    }

    #[test]
    fn test_is_distinct_from() {
        let mysql_unparser = Unparser::new(&MySqlDialect {});

        let expr = Expr::BinaryExpr(BinaryExpr::new(
            Box::new(col("c1")),
            Operator::IsDistinctFrom,
            Box::new(lit(true)),
        ));

        let sql = expr_to_sql(&expr).unwrap().to_string();
        assert_eq!(sql, "(c1 IS DISTINCT FROM true)");
        let sql = mysql_unparser.expr_to_sql(&expr).unwrap().to_string();
        assert_eq!(sql, "(NOT (`c1` <=> true))");

        let expr = Expr::BinaryExpr(BinaryExpr::new(
            Box::new(col("c1")),
            Operator::IsNotDistinctFrom,
            Box::new(lit(true)),
        ));

        let sql = expr_to_sql(&expr).unwrap().to_string();
        assert_eq!(sql, "(c1 IS NOT DISTINCT FROM true)");
        let sql = mysql_unparser.expr_to_sql(&expr).unwrap().to_string();
        assert_eq!(sql, "(`c1` <=> true)");
    }

    /// In DuckDB `2 ^ 3` is 8.0 and `'abc' ~ 'ab'` is false. DataFusion gives 1 and
    /// true, which are DuckDB's `xor(2, 3)` and `regexp_matches('abc', 'ab')`.
    #[test]
    fn test_duckdb_xor_and_regex_operators() -> Result<()> {
        let binary = |op| datafusion_expr::binary_expr(col("a"), op, col("b"));
        let duckdb = DuckDBDialect::new();
        for (op, in_duckdb, by_default) in [
            (Operator::BitwiseXor, r#"xor("a", "b")"#, "(a ^ b)"),
            (
                Operator::RegexMatch,
                r#"regexp_matches("a", "b")"#,
                "(a ~ b)",
            ),
            (
                Operator::RegexIMatch,
                r#"regexp_matches("a", "b", 'i')"#,
                "(a ~* b)",
            ),
            (
                Operator::RegexNotMatch,
                r#"(NOT regexp_matches("a", "b"))"#,
                "(a !~ b)",
            ),
            (
                Operator::RegexNotIMatch,
                r#"(NOT regexp_matches("a", "b", 'i'))"#,
                "(a !~* b)",
            ),
        ] {
            let sql = Unparser::new(&duckdb).expr_to_sql(&binary(op))?;
            assert_eq!(sql.to_string(), in_duckdb);
            assert_eq!(expr_to_sql(&binary(op))?.to_string(), by_default);
        }

        // Pretty SQL keeps the grouping of the operands and of the negation.
        let unparser = Unparser::new(&duckdb).with_pretty(true);
        let nested = datafusion_expr::binary_expr(
            datafusion_expr::binary_expr(
                col("a"),
                Operator::BitwiseXor,
                col("b") + col("c"),
            ),
            Operator::Multiply,
            col("d"),
        );
        assert_eq!(
            unparser.expr_to_sql(&nested)?.to_string(),
            r#"xor("a", ("b" + "c")) * "d""#
        );
        let negated = binary(Operator::RegexNotMatch).eq(col("c"));
        assert_eq!(
            unparser.expr_to_sql(&negated)?.to_string(),
            r#"(NOT regexp_matches("a", "b")) = "c""#
        );
        Ok(())
    }

    /// MySQL reads `||` as logical `OR` under its default `sql_mode`, so `||`
    /// reaches it as `CONCAT`; every other built-in dialect keeps `||`.
    #[test]
    fn test_string_concat() -> Result<()> {
        let concat = |l: Expr, r: Expr| {
            Expr::BinaryExpr(BinaryExpr::new(
                Box::new(l),
                Operator::StringConcat,
                Box::new(r),
            ))
        };
        let projected = concat(concat(col("last"), lit(", ")), col("first"));
        let compared = concat(col("last"), col("first")).eq(lit("ab"));

        let mysql = Unparser::new(&MySqlDialect {});
        assert_eq!(
            mysql.expr_to_sql(&projected)?.to_string(),
            "CONCAT(CONCAT(`last`, ', '), `first`)"
        );
        assert_eq!(
            mysql.expr_to_sql(&compared)?.to_string(),
            "(CONCAT(`last`, `first`) = 'ab')"
        );

        let dialects: [(&dyn Dialect, &str); 5] = [
            (&DefaultDialect {}, "((\"last\" || ', ') || \"first\")"),
            (&PostgreSqlDialect {}, "((\"last\" || ', ') || \"first\")"),
            (&SqliteDialect {}, "((`last` || ', ') || `first`)"),
            (&DuckDBDialect::new(), "((\"last\" || ', ') || \"first\")"),
            (&BigQueryDialect::new(), "((`last` || ', ') || `first`)"),
        ];
        for (dialect, expected) in dialects {
            assert_eq!(
                Unparser::new(dialect).expr_to_sql(&projected)?.to_string(),
                expected
            );
        }
        Ok(())
    }

    /// MySQL's `/` divides integers exactly, so an integer quotient reaches it
    /// as `DIV`, which truncates toward zero as the plan does. A quotient of
    /// another type, or one whose type cannot be resolved without a schema,
    /// keeps `/`.
    #[test]
    fn test_mysql_integer_division() -> Result<()> {
        let schema = Arc::new(datafusion_common::DFSchema::try_from(Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int64, true),
            Field::new("f", DataType::Float64, true),
        ]))?);
        let mysql = Unparser::new(&MySqlDialect {}).with_schema(Arc::clone(&schema));
        for (expr, expected) in [
            (col("a") / col("b"), "(`a` DIV `b`)"),
            (col("a") / lit(2_i32), "(`a` DIV 2)"),
            (
                (col("a") / col("b")) / lit(3_i64) * lit(100_i64),
                "(((`a` DIV `b`) DIV 3) * 100)",
            ),
            (col("f") / lit(2_f64), "(`f` / 2E0)"),
        ] {
            assert_eq!(mysql.expr_to_sql(&expr)?.to_string(), expected);
        }

        let unresolved = Unparser::new(&MySqlDialect {});
        assert_eq!(
            unresolved.expr_to_sql(&(col("a") / col("b")))?.to_string(),
            "(`a` / `b`)"
        );
        let default = Unparser::new(&DefaultDialect {}).with_schema(schema);
        assert_eq!(
            default.expr_to_sql(&(col("a") / col("b")))?.to_string(),
            "(a / b)"
        );
        Ok(())
    }

    /// MySQL reads `3.0` as an exact `DECIMAL`, so its float literals carry an
    /// exponent; every other built-in dialect keeps decimal notation.
    #[test]
    fn test_float_literal_style() -> Result<()> {
        let mysql = Unparser::new(&MySqlDialect {});
        for (value, expected) in [
            (ScalarValue::Float64(Some(3.0)), "3E0"),
            (ScalarValue::Float64(Some(30000.0)), "3E4"),
            (ScalarValue::Float64(Some(0.25)), "2.5E-1"),
            (ScalarValue::Float64(Some(-1e-7)), "-1E-7"),
            (
                ScalarValue::Float64(Some(0.1 + 0.2)),
                "3.0000000000000004E-1",
            ),
            (
                ScalarValue::Float64(Some(f64::MAX)),
                "1.7976931348623157E308",
            ),
            (ScalarValue::Float32(Some(-2.989)), "-2.989E0"),
            (
                ScalarValue::Float32(Some(1.5)).cast_to(&DataType::Float16)?,
                "1.5E0",
            ),
            (ScalarValue::Float64(None), "NULL"),
        ] {
            assert_eq!(
                mysql.expr_to_sql(&Expr::Literal(value, None))?.to_string(),
                expected
            );
        }
        assert_eq!(
            mysql.expr_to_sql(&(col("a") / lit(30000_f64)))?.to_string(),
            "(`a` / 3E4)"
        );

        let scientific = CustomDialectBuilder::new()
            .with_float_literal_style(FloatLiteralStyle::Scientific)
            .build();
        let decimal: [(&dyn Dialect, &str); 5] = [
            (&DefaultDialect {}, "3.0"),
            (&PostgreSqlDialect {}, "3.0"),
            (&SqliteDialect {}, "3.0"),
            (&DuckDBDialect::new(), "3.0"),
            (&CustomDialectBuilder::new().build(), "3.0"),
        ];
        for (dialect, expected) in decimal
            .into_iter()
            .chain([(&scientific as &dyn Dialect, "3E0")])
        {
            assert_eq!(
                Unparser::new(dialect).expr_to_sql(&lit(3_f64))?.to_string(),
                expected
            );
        }
        Ok(())
    }

    /// DataFusion names sample standard deviation `stddev` and sample variance
    /// `var`. MySQL's `STDDEV` is the population figure and neither MySQL nor
    /// PostgreSQL has a `var`, so every dialect writes the standard names, as an
    /// aggregate and as a window function.
    #[test]
    fn test_sample_stddev_variance_names() -> Result<()> {
        use datafusion_functions_aggregate::stddev::{stddev_pop_udaf, stddev_udaf};
        use datafusion_functions_aggregate::variance::{var_pop_udaf, var_samp_udaf};

        let cases = [
            (stddev_udaf(), "stddev_samp"),
            (var_samp_udaf(), "var_samp"),
            (stddev_pop_udaf(), "stddev_pop"),
            (var_pop_udaf(), "var_pop"),
        ];
        let dialects: [&dyn Dialect; 4] = [
            &DefaultDialect {},
            &MySqlDialect {},
            &PostgreSqlDialect {},
            &DuckDBDialect::new(),
        ];
        for dialect in dialects {
            let unparser = Unparser::new(dialect);
            let x = unparser.expr_to_sql(&col("x"))?.to_string();
            let g = unparser.expr_to_sql(&col("g"))?.to_string();
            for (udaf, name) in &cases {
                let aggregate = udaf.call(vec![col("x")]);
                assert_eq!(
                    unparser.expr_to_sql(&aggregate)?.to_string(),
                    format!("{name}({x})")
                );

                let distinct = udaf.call(vec![col("x")]).distinct().build()?;
                assert_eq!(
                    unparser.expr_to_sql(&distinct)?.to_string(),
                    format!("{name}(DISTINCT {x})")
                );

                let mut window = WindowFunction::new(
                    WindowFunctionDefinition::AggregateUDF(Arc::clone(udaf)),
                    vec![col("x")],
                );
                window.params.partition_by = vec![col("g")];
                let window = unparser.expr_to_sql(&Expr::from(window))?.to_string();
                assert!(
                    window.starts_with(&format!("{name}({x}) OVER (PARTITION BY {g}")),
                    "{window}"
                );
            }
        }
        Ok(())
    }

    /// A user-registered `stddev` or `var` that does not carry the standard
    /// name as an alias keeps its own name: `stddev_samp` would plan back to the
    /// built-in, a different function.
    #[test]
    fn test_user_stddev_variance_keep_their_names() -> Result<()> {
        for name in ["stddev", "var"] {
            let udaf = Arc::new(datafusion_expr::create_udaf(
                name,
                vec![DataType::Float64],
                Arc::new(DataType::Float64),
                Volatility::Immutable,
                Arc::new(|_| not_impl_err!("not evaluated")),
                Arc::new(vec![DataType::Float64]),
            ));
            let unparser = Unparser::new(&DefaultDialect {});
            assert_eq!(
                unparser
                    .expr_to_sql(&udaf.call(vec![col("x")]))?
                    .to_string(),
                format!("{name}(x)")
            );
            let window = WindowFunction::new(
                WindowFunctionDefinition::AggregateUDF(Arc::clone(&udaf)),
                vec![col("x")],
            );
            let window = unparser.expr_to_sql(&Expr::from(window))?.to_string();
            assert!(window.starts_with(&format!("{name}(x) OVER (")), "{window}");
        }
        Ok(())
    }

    #[test]
    fn test_binary_literal() {
        let value = vec![0xDEu8, 0xAD, 0xBE, 0xEF];
        let expected_hex = "X'deadbeef'";

        assert_eq!(
            expr_to_sql(&Expr::Literal(
                ScalarValue::Binary(Some(value.clone())),
                None
            ))
            .unwrap()
            .to_string(),
            expected_hex
        );
        assert_eq!(
            expr_to_sql(&Expr::Literal(
                ScalarValue::BinaryView(Some(value.clone())),
                None
            ))
            .unwrap()
            .to_string(),
            expected_hex
        );
        assert_eq!(
            expr_to_sql(&Expr::Literal(
                ScalarValue::FixedSizeBinary(4, Some(value.clone())),
                None
            ))
            .unwrap()
            .to_string(),
            expected_hex
        );
        assert_eq!(
            expr_to_sql(&Expr::Literal(
                ScalarValue::LargeBinary(Some(value.clone())),
                None
            ))
            .unwrap()
            .to_string(),
            expected_hex
        );

        assert_eq!(
            expr_to_sql(&Expr::Literal(ScalarValue::Binary(None), None))
                .unwrap()
                .to_string(),
            "NULL"
        );
        assert_eq!(
            expr_to_sql(&Expr::Literal(ScalarValue::BinaryView(None), None))
                .unwrap()
                .to_string(),
            "NULL"
        );
        assert_eq!(
            expr_to_sql(&Expr::Literal(ScalarValue::FixedSizeBinary(1, None), None))
                .unwrap()
                .to_string(),
            "NULL"
        );
        assert_eq!(
            expr_to_sql(&Expr::Literal(ScalarValue::LargeBinary(None), None))
                .unwrap()
                .to_string(),
            "NULL"
        );
    }

    #[test]
    fn duckdb_utc_equivalent_offset_unparses_to_plain_cast() -> Result<()> {
        // DuckDB resolves AT TIME ZONE through ICU, which only knows named IANA zones.
        // Arrow's zero-offset spellings (Iceberg emits `+00:00`) otherwise produce
        // `Not implemented Error: Unknown TimeZone '+00:00'!` and fail the query.
        // They denote UTC, so the instant-preserving cast is an exact substitute.
        let dialect = DuckDBDialect::new();
        let unparser = Unparser::new(&dialect);

        for tz in ["+00:00", "-00:00", "+0000", "-0000", "+00", "-00"] {
            let expr = Expr::Cast(Cast::new(
                Box::new(col("a")),
                DataType::Timestamp(TimeUnit::Nanosecond, Some(tz.into())),
            ));
            let sql = format!("{}", unparser.expr_to_sql(&expr)?);
            assert_eq!(
                sql, "CAST(\"a\" AS TIMESTAMP WITH TIME ZONE)",
                "zero offset {tz} must unparse to the instant-preserving cast"
            );
        }
        Ok(())
    }

    #[test]
    fn duckdb_non_zero_offset_is_left_for_the_engine_to_reject() -> Result<()> {
        // A non-zero fixed offset has no ICU-resolvable equivalent. Dropping it would
        // trade a clear engine error for a possibly wrong instant, so it is preserved
        // verbatim and DuckDB rejects it.
        let dialect = DuckDBDialect::new();
        let unparser = Unparser::new(&dialect);

        for tz in ["-05:00", "+05:30", "-0530", "+01"] {
            let expr = Expr::Cast(Cast::new(
                Box::new(col("a")),
                DataType::Timestamp(TimeUnit::Nanosecond, Some(tz.into())),
            ));
            let sql = format!("{}", unparser.expr_to_sql(&expr)?);
            assert_eq!(
                sql,
                format!("\"a\" AT TIME ZONE '{tz}'"),
                "non-zero offset {tz} must not be silently reinterpreted"
            );
        }
        Ok(())
    }

    #[test]
    fn duckdb_named_timezone_still_unparses_to_at_time_zone() -> Result<()> {
        // Named zones must keep the faithful rendering: dropping them would silently
        // change the meaning of a genuine zone conversion.
        let dialect = DuckDBDialect::new();
        let unparser = Unparser::new(&dialect);

        for tz in ["UTC", "Etc/UTC", "America/Los_Angeles"] {
            let expr = Expr::Cast(Cast::new(
                Box::new(col("a")),
                DataType::Timestamp(TimeUnit::Nanosecond, Some(tz.into())),
            ));
            let sql = format!("{}", unparser.expr_to_sql(&expr)?);
            assert_eq!(sql, format!("\"a\" AT TIME ZONE '{tz}'"));
        }
        Ok(())
    }

    #[test]
    fn test_random_function() -> Result<()> {
        let duckdb_dialect = DuckDBDialect::new();
        let dialects = vec![
            (Unparser::new(&DefaultDialect {}), "random()"),
            (Unparser::new(&PostgreSqlDialect {}), "random()"),
            (Unparser::new(&duckdb_dialect), "random()"),
            (Unparser::new(&MySqlDialect {}), "rand()"),
            (Unparser::new(&SqliteDialect {}), "random()"),
            (Unparser::new(&BigQueryDialect {}), "rand()"),
            (Unparser::new(&SnowflakeDialect {}), "random()"),
        ];

        let expr = Expr::ScalarFunction(ScalarFunction {
            func: Arc::new(ScalarUDF::from(
                datafusion_functions::math::random::RandomFunc::new(),
            )),
            args: vec![],
        });

        for (unparser, result) in dialects {
            assert_eq!(unparser.expr_to_sql(&expr)?.to_string(), result);
        }

        Ok(())
    }

    #[test]
    fn test_unparse_null_treatment_window_and_aggregate() -> Result<()> {
        use datafusion_expr::expr::NullTreatment;
        use datafusion_functions_aggregate::first_last::first_value_udaf;
        use datafusion_functions_window::nth_value::first_value_udwf;

        // Window function with IgnoreNulls
        let window_ignore = Expr::from(WindowFunction {
            fun: WindowFunctionDefinition::WindowUDF(first_value_udwf()),
            params: WindowFunctionParams {
                args: vec![col("a")],
                partition_by: vec![],
                order_by: vec![Sort::new(col("b"), true, true)],
                window_frame: WindowFrame::new(None),
                null_treatment: Some(NullTreatment::IgnoreNulls),
                distinct: false,
                filter: None,
            },
        });

        // Window function with RespectNulls
        let window_respect = Expr::from(WindowFunction {
            fun: WindowFunctionDefinition::WindowUDF(first_value_udwf()),
            params: WindowFunctionParams {
                args: vec![col("a")],
                partition_by: vec![],
                order_by: vec![Sort::new(col("b"), true, true)],
                window_frame: WindowFrame::new(None),
                null_treatment: Some(NullTreatment::RespectNulls),
                distinct: false,
                filter: None,
            },
        });

        // Window function with None (Control)
        let window_none = Expr::from(WindowFunction {
            fun: WindowFunctionDefinition::WindowUDF(first_value_udwf()),
            params: WindowFunctionParams {
                args: vec![col("a")],
                partition_by: vec![],
                order_by: vec![Sort::new(col("b"), true, true)],
                window_frame: WindowFrame::new(None),
                null_treatment: None,
                distinct: false,
                filter: None,
            },
        });

        // Aggregate function with IgnoreNulls
        let agg_ignore =
            Expr::AggregateFunction(datafusion_expr::expr::AggregateFunction::new_udf(
                first_value_udaf(),
                vec![col("a")],
                false,
                None,
                vec![],
                Some(NullTreatment::IgnoreNulls),
            ));

        // Aggregate function with RespectNulls
        let agg_respect =
            Expr::AggregateFunction(datafusion_expr::expr::AggregateFunction::new_udf(
                first_value_udaf(),
                vec![col("a")],
                false,
                None,
                vec![],
                Some(NullTreatment::RespectNulls),
            ));

        // Aggregate function with None (Control)
        let agg_none =
            Expr::AggregateFunction(datafusion_expr::expr::AggregateFunction::new_udf(
                first_value_udaf(),
                vec![col("a")],
                false,
                None,
                vec![],
                None,
            ));

        let actual_window_ignore = expr_to_sql(&window_ignore)?.to_string();
        let actual_window_respect = expr_to_sql(&window_respect)?.to_string();
        let actual_window_none = expr_to_sql(&window_none)?.to_string();
        let actual_agg_ignore = expr_to_sql(&agg_ignore)?.to_string();
        let actual_agg_respect = expr_to_sql(&agg_respect)?.to_string();
        let actual_agg_none = expr_to_sql(&agg_none)?.to_string();

        assert_eq!(
            actual_window_ignore,
            "first_value(a) IGNORE NULLS OVER (ORDER BY b ASC NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)"
        );
        assert_eq!(
            actual_window_respect,
            "first_value(a) RESPECT NULLS OVER (ORDER BY b ASC NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)"
        );
        assert_eq!(
            actual_window_none,
            "first_value(a) OVER (ORDER BY b ASC NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)"
        );
        assert_eq!(actual_agg_ignore, "first_value(a) IGNORE NULLS");
        assert_eq!(actual_agg_respect, "first_value(a) RESPECT NULLS");
        assert_eq!(actual_agg_none, "first_value(a)");

        Ok(())
    }
}
