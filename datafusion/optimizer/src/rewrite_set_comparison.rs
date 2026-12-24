// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Optimizer rule rewriting `SetComparison` subqueries (e.g. `= ANY`,
//! `> ALL`) into boolean expressions built from `EXISTS` subqueries
//! that capture SQL three-valued logic.

use crate::utils::{NamePreserver, merge_into_schema};
use crate::{OptimizerConfig, OptimizerRule};
use arrow::datatypes::DataType;
use datafusion_common::alias::AliasGenerator;
use datafusion_common::nested_struct::is_injective_cast;
use datafusion_common::tree_node::{
    Transformed, TransformedResult, TreeNode, TreeNodeRecursion,
};
use datafusion_common::{
    Column, DFSchema, DFSchemaRef, ExprSchema, Result, ScalarValue, not_impl_err,
    plan_err,
};
use datafusion_expr::expr::{
    self, Exists, InList, InSubquery, ScalarFunction, SetComparison, SetQuantifier,
};
use datafusion_expr::logical_plan::builder::LogicalPlanBuilder;
use datafusion_expr::logical_plan::{
    FetchType, Filter, Projection, SkipType, Subquery, SubqueryAlias,
};
use datafusion_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion_expr::{
    Cast, Expr, ExprSchemable, LogicalPlan, Operator, binary_expr, lit,
};
use std::sync::Arc;

use datafusion_expr::utils::{conjunction, merge_schema};

/// Rewrite `SetComparison` expressions to scalar subqueries that return the
/// correct boolean value (including SQL NULL semantics). After this rule
/// runs, later rules such as `ScalarSubqueryToJoin` can decorrelate and
/// remove the remaining subquery.
#[derive(Debug, Default)]
pub struct RewriteSetComparison;

impl RewriteSetComparison {
    /// Create a new `RewriteSetComparison` optimizer rule.
    pub fn new() -> Self {
        Self
    }

    fn rewrite_plan(
        &self,
        plan: LogicalPlan,
        alias_generator: &Arc<AliasGenerator>,
    ) -> Result<Transformed<LogicalPlan>> {
        let mut schema = merge_schema(&plan.inputs());
        if let Some(merge_schema) = merge_into_schema(&plan)? {
            schema = merge_schema;
        }
        // This rule replaces `x > ALL (…)` with a `CASE WHEN EXISTS …`, whose display
        // name is not the name of the field it produces. Rewriting an expression
        // without preserving its name therefore changes the output schema, and the
        // optimizer's "the schema is invariant under optimization" check fails with an
        // internal error rather than returning the answer. `simplify_exprs` and
        // `type_coercion` preserve names around `map_expressions` for the same reason;
        // doing it here also stops this rule leaving mismatched names in `Aggregate`
        // and `Window` nodes, which a projection-only fix could not reach.
        let name_preserver = NamePreserver::new(&plan);
        let correlated_scalar = match &plan {
            LogicalPlan::Projection(_) | LogicalPlan::Filter(_) => {
                CorrelatedScalarSubquery::Allowed
            }
            _ => CorrelatedScalarSubquery::NotAllowed,
        };
        plan.map_expressions(|expr| {
            let original_name = name_preserver.save(&expr);
            expr.transform_up(|expr| {
                rewrite_set_comparison(expr, &schema, alias_generator, correlated_scalar)
            })
            .map(|t| t.update_data(|expr| original_name.restore(expr)))
        })
    }
}

impl OptimizerRule for RewriteSetComparison {
    fn name(&self) -> &str {
        "rewrite_set_comparison"
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let alias_generator = config.alias_generator();
        plan.transform_up_with_subqueries(|plan| self.rewrite_plan(plan, alias_generator))
    }
}

/// Whether the plan node that holds a set comparison may hold a correlated
/// scalar subquery. Only projections and filters may: `ScalarSubqueryToJoin`
/// decorrelates only those, and the plan's subquery checks reject a correlated
/// scalar subquery in most other nodes.
#[derive(Clone, Copy)]
enum CorrelatedScalarSubquery {
    Allowed,
    NotAllowed,
}

fn rewrite_set_comparison(
    expr: Expr,
    outer_schema: &DFSchema,
    alias_generator: &Arc<AliasGenerator>,
    correlated_scalar: CorrelatedScalarSubquery,
) -> Result<Transformed<Expr>> {
    match expr {
        Expr::SetComparison(set_comparison) => {
            let rewritten = build_set_comparison_subquery(
                set_comparison,
                outer_schema,
                alias_generator,
                correlated_scalar,
            )?;
            Ok(Transformed::yes(rewritten))
        }
        _ => Ok(Transformed::no(expr)),
    }
}

fn build_set_comparison_subquery(
    set_comparison: SetComparison,
    outer_schema: &DFSchema,
    alias_generator: &Arc<AliasGenerator>,
    correlated_scalar: CorrelatedScalarSubquery,
) -> Result<Expr> {
    let SetComparison {
        expr,
        subquery,
        op,
        quantifier,
    } = set_comparison;

    let subquery_schema = subquery.subquery.schema();
    if subquery_schema.fields().is_empty() {
        return plan_err!("single expression required.");
    }
    // avoid `head_output_expr` for aggr/window plan, it will gives group-by expr if exists
    let first_column = Column::from(subquery_schema.qualified_field(0));

    // The planner and the simplifier take equal scalar subqueries for one value,
    // also volatile ones. So no form below may add a volatile scalar subquery, or
    // compare one of the left side.
    if has_volatile_subquery(&expr)? {
        return not_impl_err!("ANY or ALL with a volatile function on the left side");
    }
    let volatile_subquery = is_volatile_plan(&subquery.subquery)?;

    // ANY and ALL over exactly one value are the comparison with that value.
    // The scalar form keeps the aggregate's row for an outer row that matches
    // no subquery row (`max` NULL, `count` 0), which the EXISTS form below
    // loses once decorrelation turns the subquery into a join.
    let scalar_allowed = subquery.outer_ref_columns.is_empty()
        || matches!(correlated_scalar, CorrelatedScalarSubquery::Allowed);
    let one_row = scalar_allowed && returns_exactly_one_row(&subquery.subquery)
        || subquery.outer_ref_columns.is_empty() && is_one_row_plan(&subquery.subquery)?;
    if one_row && volatile_subquery && !subquery.outer_ref_columns.is_empty() {
        // The EXISTS form would lose the row the aggregate returns over no input.
        return not_impl_err!(
            "ANY or ALL over a correlated aggregate with a volatile function"
        );
    }
    if one_row && !volatile_subquery {
        let scalar = Subquery {
            subquery: Arc::new(
                LogicalPlanBuilder::from(subquery.subquery.as_ref().clone())
                    .project(vec![Expr::Column(first_column)])?
                    .build()?,
            ),
            ..subquery
        };
        return Ok(Expr::BinaryExpr(expr::BinaryExpr::new(
            expr,
            op,
            Box::new(Expr::ScalarSubquery(scalar)),
        )));
    }

    // A HAVING over that aggregate leaves zero rows or one, so ANY and ALL are
    // the comparison with the subquery's value when the HAVING holds, and false
    // (ANY) or true (ALL) when it does not. The HAVING is read as a scalar
    // subquery over the one-row aggregate. Decorrelation gives an outer row with
    // no inner row the aggregate's values over no input, which a constant does
    // not get and a subquery inside the HAVING cannot be evaluated for, so those
    // keep the EXISTS form. So do expressions that can fail above the aggregate,
    // which this form evaluates over no input and for groups the HAVING drops.
    if scalar_allowed
        && !volatile_subquery
        && let Some((having, one_row)) = split_having_over_one_row(&subquery.subquery)
        && !having.contains_outer()
        && expr_reads_input(&having, &one_row)
        && !having.exists(|e| Ok(is_subquery(e)))?
        && reads_input(&subquery.subquery, 0)
        && !may_fail_above_aggregate(&subquery.subquery)
    {
        let value = scalar_subquery(
            LogicalPlanBuilder::from(subquery.subquery.as_ref().clone())
                .project(vec![Expr::Column(first_column)])?
                .build()?,
            &subquery,
        );
        let having = scalar_subquery(
            LogicalPlanBuilder::from(one_row)
                .project(vec![having])?
                .build()?,
            &subquery,
        );
        let otherwise = match quantifier {
            SetQuantifier::Any => lit(false),
            SetQuantifier::All => lit(true),
        };
        return Ok(Expr::Case(expr::Case {
            expr: None,
            when_then_expr: vec![(
                Box::new(having),
                Box::new(Expr::BinaryExpr(expr::BinaryExpr::new(
                    expr,
                    op,
                    Box::new(value),
                ))),
            )],
            else_expr: Some(Box::new(otherwise)),
        }));
    }

    // The other HAVINGs and SELECT lists over a correlated aggregate are read in
    // the outer query, over a scalar subquery for each aggregate value they use.
    // The CASE evaluates the value only where the HAVING holds. The EXISTS form
    // would lose the row the aggregate returns over no input.
    if !subquery.outer_ref_columns.is_empty()
        && let Some(over_aggregate) = OverAggregate::try_new(&subquery.subquery)
        && let Some(having) = over_aggregate.having()
    {
        // The HAVING and the value would be read from different evaluations.
        if volatile_subquery {
            return not_impl_err!(
                "ANY or ALL over a correlated aggregate with a HAVING and a volatile function"
            );
        }
        // One HAVING would evaluate the outer filter for rows the inner one drops.
        if let Some((_, later)) = over_aggregate.filters.split_first()
            && later
                .iter()
                .any(|filter| may_fail(filter, over_aggregate.aggregate.schema()))
        {
            return not_impl_err!(
                "ANY or ALL over a correlated aggregate with a filter above its HAVING that can fail"
            );
        }
        let value = over_aggregate.outputs[0].clone();
        let (Some(having), Some(value)) = (
            over_aggregate.in_outer_query(having, outer_schema, &subquery)?,
            over_aggregate.in_outer_query(value, outer_schema, &subquery)?,
        ) else {
            return not_impl_err!(
                "ANY or ALL over a correlated aggregate whose HAVING or SELECT list holds a subquery or a volatile function"
            );
        };
        if !scalar_allowed {
            return not_impl_err!(
                "ANY or ALL over a correlated aggregate with a HAVING outside of a WHERE clause or a SELECT list"
            );
        }
        return Ok(Expr::Case(expr::Case {
            expr: None,
            when_then_expr: vec![(
                Box::new(having),
                Box::new(Expr::BinaryExpr(expr::BinaryExpr::new(
                    expr,
                    op,
                    Box::new(value),
                ))),
            )],
            else_expr: Some(Box::new(lit(matches!(quantifier, SetQuantifier::All)))),
        }));
    }

    // The EXISTS below evaluate the left side for each value of the subquery.
    if expr.is_volatile() {
        return not_impl_err!("ANY or ALL with a volatile function on the left side");
    }
    // They evaluate the subquery once each. With values that can be
    // NULL, different evaluations can add up to a result no single one has.
    if subquery_schema.field(0).is_nullable() && volatile_subquery {
        return not_impl_err!(
            "ANY or ALL over a subquery with a volatile function and values that can be NULL"
        );
    }

    let left_expr = to_outer_reference(*expr, outer_schema)?;
    // The subquery can read a relation with the outer query's name, as in
    // `x = ANY (SELECT x FROM t)` over `t`. Decorrelation drops the outer
    // reference from `outer.x = inner.x`, so the subquery column gets a name
    // of its own.
    let value_name = alias_generator.next("__set_comparison_value");
    let subquery = Subquery {
        subquery: Arc::new(
            LogicalPlanBuilder::from(subquery.subquery.as_ref().clone())
                .project(vec![Expr::Column(first_column).alias(&value_name)])?
                .build()?,
        ),
        ..subquery
    };
    let right_expr = Expr::Column(Column::new_unqualified(value_name));

    let comparison = Expr::BinaryExpr(expr::BinaryExpr::new(
        Box::new(left_expr),
        op,
        Box::new(right_expr),
    ));

    let true_exists =
        exists_subquery(&subquery, Expr::IsTrue(Box::new(comparison.clone())))?;
    let null_exists =
        exists_subquery(&subquery, Expr::IsNull(Box::new(comparison.clone())))?;

    let result_expr = match quantifier {
        SetQuantifier::Any => Expr::Case(expr::Case {
            expr: None,
            when_then_expr: vec![
                (Box::new(true_exists), Box::new(lit(true))),
                (
                    Box::new(null_exists),
                    Box::new(Expr::Literal(ScalarValue::Boolean(None), None)),
                ),
            ],
            else_expr: Some(Box::new(lit(false))),
        }),
        SetQuantifier::All => {
            let false_exists =
                exists_subquery(&subquery, Expr::IsFalse(Box::new(comparison.clone())))?;
            Expr::Case(expr::Case {
                expr: None,
                when_then_expr: vec![
                    (Box::new(false_exists), Box::new(lit(false))),
                    (
                        Box::new(null_exists),
                        Box::new(Expr::Literal(ScalarValue::Boolean(None), None)),
                    ),
                ],
                else_expr: Some(Box::new(lit(true))),
            })
        }
    };

    Ok(result_expr)
}

/// An aggregate without `GROUP BY` returns one row, also over no input.
/// Projections and aliases above it keep that row; a filter (`HAVING`) or a
/// limit can drop it.
fn returns_exactly_one_row(plan: &LogicalPlan) -> bool {
    match plan {
        LogicalPlan::Projection(projection) => returns_exactly_one_row(&projection.input),
        LogicalPlan::SubqueryAlias(alias) => returns_exactly_one_row(&alias.input),
        LogicalPlan::Aggregate(aggregate) => aggregate.group_expr.is_empty(),
        _ => false,
    }
}

/// Whether `plan` returns exactly one row, whatever the data is. Only for a
/// plan that runs on its own: decorrelation can lose the row of a correlated one.
fn is_one_row_plan(plan: &LogicalPlan) -> Result<bool> {
    Ok(match plan {
        LogicalPlan::EmptyRelation(empty) => empty.produce_one_row,
        LogicalPlan::Values(values) => values.values.len() == 1,
        LogicalPlan::Aggregate(aggregate) => aggregate.group_expr.is_empty(),
        LogicalPlan::Projection(projection) => is_one_row_plan(&projection.input)?,
        LogicalPlan::SubqueryAlias(alias) => is_one_row_plan(&alias.input)?,
        LogicalPlan::Window(window) => is_one_row_plan(&window.input)?,
        LogicalPlan::Distinct(distinct) => is_one_row_plan(distinct.input())?,
        LogicalPlan::Sort(sort) => sort.fetch != Some(0) && is_one_row_plan(&sort.input)?,
        LogicalPlan::Limit(limit) => {
            matches!(limit.get_skip_type()?, SkipType::Literal(0))
                && match limit.get_fetch_type()? {
                    FetchType::Literal(fetch) => fetch != Some(0),
                    FetchType::UnsupportedExpr => false,
                }
                && is_one_row_plan(&limit.input)?
        }
        _ => false,
    })
}

/// The HAVING of a subquery whose root is a filter over a plan that returns
/// exactly one row, under projections and aliases, and the plan under it.
fn split_having_over_one_row(plan: &LogicalPlan) -> Option<(Expr, LogicalPlan)> {
    match plan {
        LogicalPlan::Projection(Projection { input, .. })
        | LogicalPlan::SubqueryAlias(SubqueryAlias { input, .. }) => {
            split_having_over_one_row(input)
        }
        LogicalPlan::Filter(filter) if returns_exactly_one_row(&filter.input) => {
            Some((filter.predicate.clone(), filter.input.as_ref().clone()))
        }
        _ => None,
    }
}

/// The outputs and filters of a plan, as expressions over the output of the
/// aggregate without `GROUP BY` below it.
struct OverAggregate {
    outputs: Vec<Expr>,
    filters: Vec<Expr>,
    aggregate: LogicalPlan,
}

impl OverAggregate {
    fn try_new(plan: &LogicalPlan) -> Option<Self> {
        match plan {
            LogicalPlan::Projection(projection) => {
                let below = Self::try_new(&projection.input)?;
                let outputs = projection
                    .expr
                    .iter()
                    .map(|expr| below.over_aggregate(expr, &projection.input))
                    .collect::<Option<_>>()?;
                Some(Self { outputs, ..below })
            }
            LogicalPlan::SubqueryAlias(alias) => Self::try_new(&alias.input),
            LogicalPlan::Filter(filter) => {
                let mut below = Self::try_new(&filter.input)?;
                let predicate = below.over_aggregate(&filter.predicate, &filter.input)?;
                below.filters.push(predicate);
                Some(below)
            }
            LogicalPlan::Aggregate(aggregate) if aggregate.group_expr.is_empty() => {
                Some(Self {
                    outputs: plan
                        .schema()
                        .columns()
                        .into_iter()
                        .map(Expr::from)
                        .collect(),
                    filters: vec![],
                    aggregate: plan.clone(),
                })
            }
            _ => None,
        }
    }

    /// Replaces the columns of `input`, which this describes.
    fn over_aggregate(&self, expr: &Expr, input: &LogicalPlan) -> Option<Expr> {
        expr.clone()
            .transform_up(|expr| match &expr {
                Expr::Column(column) => {
                    let index = input.schema().index_of_column(column)?;
                    Ok(Transformed::yes(self.outputs[index].clone().unalias()))
                }
                _ => Ok(Transformed::no(expr)),
            })
            .data()
            .ok()
    }

    fn having(&self) -> Option<Expr> {
        conjunction(self.filters.iter().cloned())
    }

    /// `expr` for the outer query, or `None` if it cannot be moved there.
    fn in_outer_query(
        &self,
        expr: Expr,
        outer_schema: &DFSchema,
        subquery: &Subquery,
    ) -> Result<Option<Expr>> {
        let mut movable = !expr.is_volatile();
        let moved = expr.transform_up(|expr| match expr {
            Expr::Column(column) => {
                let value = LogicalPlanBuilder::from(self.aggregate.clone())
                    .project(vec![Expr::Column(column)])?
                    .build()?;
                Ok(Transformed::yes(scalar_subquery(value, subquery)))
            }
            Expr::OuterReferenceColumn(field, column) => {
                if outer_schema.has_column(&column) {
                    Ok(Transformed::yes(Expr::Column(column)))
                } else {
                    movable = false;
                    Ok(Transformed::no(Expr::OuterReferenceColumn(field, column)))
                }
            }
            Expr::ScalarSubquery(ref subquery) => {
                movable &= subquery.outer_ref_columns.is_empty();
                Ok(Transformed::no(expr))
            }
            Expr::Exists(_) | Expr::InSubquery(_) | Expr::SetComparison(_) => {
                movable = false;
                Ok(Transformed::no(expr))
            }
            // The simplifier turns a one-item list that holds a scalar subquery
            // into `IN (subquery)`, which has no plan inside a `CASE`.
            Expr::InList(InList {
                expr,
                mut list,
                negated,
            }) if list.len() == 1 => {
                let op = if negated {
                    Operator::NotEq
                } else {
                    Operator::Eq
                };
                Ok(Transformed::yes(binary_expr(*expr, op, list.remove(0))))
            }
            expr => Ok(Transformed::no(expr)),
        })?;
        Ok(movable.then_some(moved.data))
    }
}

/// Whether `expr`, over `plan`'s output, is computed from the aggregate below
/// it: it references a column, and every column it references resolves to the
/// aggregate's output rather than to a constant.
fn expr_reads_input(expr: &Expr, plan: &LogicalPlan) -> bool {
    let columns = expr.column_refs();
    !columns.is_empty()
        && columns.iter().all(|column| {
            plan.schema()
                .maybe_index_of_column(column)
                .is_some_and(|index| reads_input(plan, index))
        })
}

/// Whether output column `index` of `plan` is computed from the aggregate
/// below it, through projections, aliases and filters.
fn reads_input(plan: &LogicalPlan, index: usize) -> bool {
    match plan {
        LogicalPlan::Projection(projection) => projection
            .expr
            .get(index)
            .is_some_and(|expr| expr_reads_input(expr, &projection.input)),
        LogicalPlan::SubqueryAlias(SubqueryAlias { input, .. })
        | LogicalPlan::Filter(Filter { input, .. }) => reads_input(input, index),
        LogicalPlan::Aggregate(_) => true,
        _ => false,
    }
}

/// Whether evaluating `expr` for a row can be an error. Only what is known not to
/// fail is not. A function counts as what it simplifies to, as `coalesce` to `CASE`.
fn may_fail(expr: &Expr, schema: &DFSchemaRef) -> bool {
    let info = SimplifyContext::builder()
        .with_schema(Arc::clone(schema))
        .build();
    let expanded = expr.clone().transform_up(|expr| match expr {
        Expr::ScalarFunction(ScalarFunction { func, args }) => {
            Ok(match func.simplify(args, &info)? {
                ExprSimplifyResult::Simplified(expr) => Transformed::yes(expr),
                ExprSimplifyResult::Original(args) => {
                    Transformed::no(Expr::ScalarFunction(ScalarFunction { func, args }))
                }
            })
        }
        expr => Ok(Transformed::no(expr)),
    });
    let Ok(expr) = expanded.data() else {
        return true;
    };
    let cannot_fail = |expr: &Expr| match expr {
        Expr::Column(_)
        | Expr::OuterReferenceColumn(..)
        | Expr::Literal(..)
        | Expr::Alias(_)
        | Expr::Not(_)
        | Expr::IsNull(_)
        | Expr::IsNotNull(_)
        | Expr::IsTrue(_)
        | Expr::IsNotTrue(_)
        | Expr::IsFalse(_)
        | Expr::IsNotFalse(_)
        | Expr::IsUnknown(_)
        | Expr::IsNotUnknown(_)
        | Expr::Between(_)
        | Expr::InList(_)
        | Expr::Case(_)
        | Expr::TryCast(_) => true,
        // A bad pattern of its own fails for every row.
        Expr::Like(like) => {
            !like.pattern.any_column_refs() && !like.pattern.contains_outer()
        }
        // The engine runs an uncorrelated subquery before the query that holds it,
        // so its error does not depend on where it is used.
        Expr::ScalarSubquery(subquery) => subquery.outer_ref_columns.is_empty(),
        Expr::BinaryExpr(binary) => match binary.op {
            // Overflow wraps for integers and is an error for decimals.
            Operator::Plus | Operator::Minus | Operator::Multiply => {
                [&binary.left, &binary.right].into_iter().all(|side| {
                    side.get_type(schema)
                        .is_ok_and(|t| t.is_integer() || t.is_floating())
                })
            }
            Operator::And
            | Operator::Or
            | Operator::Eq
            | Operator::NotEq
            | Operator::Lt
            | Operator::LtEq
            | Operator::Gt
            | Operator::GtEq
            | Operator::IsDistinctFrom
            | Operator::IsNotDistinctFrom
            | Operator::StringConcat => true,
            _ => false,
        },
        Expr::Cast(Cast { expr, field }) => expr
            .get_type(schema)
            .is_ok_and(|from| cast_cannot_fail(&from, field.data_type())),
        _ => false,
    };
    expr.exists(|expr| Ok(!cannot_fail(expr))).unwrap_or(true)
}

fn cast_cannot_fail(from: &DataType, to: &DataType) -> bool {
    use DataType::*;
    from == to
        || is_injective_cast(from, to)
        || match to {
            Float32 => from.is_integer(),
            Float64 => from.is_integer() || *from == Float32,
            Utf8 | LargeUtf8 | Utf8View => from.is_integer() || *from == Boolean,
            _ => false,
        }
}

/// Whether the SELECT list or the HAVING above the aggregate holds an
/// expression that can fail.
fn may_fail_above_aggregate(plan: &LogicalPlan) -> bool {
    match plan {
        LogicalPlan::Projection(projection) => {
            projection
                .expr
                .iter()
                .any(|expr| may_fail(expr, projection.input.schema()))
                || may_fail_above_aggregate(&projection.input)
        }
        LogicalPlan::Filter(filter) => {
            may_fail(&filter.predicate, filter.input.schema())
                || may_fail_above_aggregate(&filter.input)
        }
        LogicalPlan::SubqueryAlias(SubqueryAlias { input, .. }) => {
            may_fail_above_aggregate(input)
        }
        _ => false,
    }
}

/// Whether `plan` or a subquery in it calls a volatile function.
fn is_volatile_plan(plan: &LogicalPlan) -> Result<bool> {
    let mut volatile = false;
    plan.apply_with_subqueries(|node| {
        node.apply_expressions(|expr| {
            volatile |= expr.is_volatile();
            Ok(TreeNodeRecursion::Continue)
        })
    })?;
    Ok(volatile)
}

/// Whether a subquery in `expr` calls a volatile function.
fn has_volatile_subquery(expr: &Expr) -> Result<bool> {
    let mut volatile = false;
    expr.apply(|expr| {
        if let Expr::ScalarSubquery(subquery)
        | Expr::Exists(Exists { subquery, .. })
        | Expr::InSubquery(InSubquery { subquery, .. })
        | Expr::SetComparison(SetComparison { subquery, .. }) = expr
        {
            volatile |= is_volatile_plan(&subquery.subquery)?;
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(volatile)
}

fn is_subquery(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Exists(_)
            | Expr::InSubquery(_)
            | Expr::ScalarSubquery(_)
            | Expr::SetComparison(_)
    )
}

fn scalar_subquery(plan: LogicalPlan, subquery: &Subquery) -> Expr {
    let outer_ref_columns = plan.all_out_ref_exprs();
    Expr::ScalarSubquery(Subquery {
        subquery: Arc::new(plan),
        outer_ref_columns,
        spans: subquery.spans.clone(),
    })
}

fn exists_subquery(subquery: &Subquery, filter: Expr) -> Result<Expr> {
    let plan = LogicalPlanBuilder::from(subquery.subquery.as_ref().clone())
        .filter(filter)?
        .build()?;
    let outer_ref_columns = plan.all_out_ref_exprs();
    Ok(Expr::Exists(Exists {
        subquery: Subquery {
            subquery: Arc::new(plan),
            outer_ref_columns,
            spans: subquery.spans.clone(),
        },
        negated: false,
    }))
}

fn to_outer_reference(expr: Expr, outer_schema: &DFSchema) -> Result<Expr> {
    expr.transform_up(|expr| match expr {
        Expr::Column(col) => {
            let field = outer_schema.field_from_column(&col)?;
            Ok(Transformed::yes(Expr::OuterReferenceColumn(
                Arc::clone(field),
                col,
            )))
        }
        Expr::OuterReferenceColumn(_, _) => Ok(Transformed::no(expr)),
        _ => Ok(Transformed::no(expr)),
    })
    .map(|t| t.data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::test_table_scan;
    use datafusion_expr::col;
    use datafusion_functions_aggregate::expr_fn::max;

    /// A constant projected above the aggregate stays a constant when a later
    /// projection reads it through an expression, alone or next to an
    /// aggregate output.
    #[test]
    fn a_constant_read_through_an_expression_does_not_read_input() -> Result<()> {
        let over_constant = |output: Expr| -> Result<LogicalPlan> {
            LogicalPlanBuilder::from(test_table_scan()?)
                .aggregate(Vec::<Expr>::new(), vec![max(col("a")).alias("m")])?
                .project(vec![lit(40).alias("c"), col("m")])?
                .project(vec![output.alias("v")])?
                .build()
        };
        assert!(!reads_input(&over_constant(col("c") + lit(0))?, 0));
        assert!(!reads_input(&over_constant(col("c") + col("m"))?, 0));
        assert!(reads_input(&over_constant(col("m") + lit(0))?, 0));
        Ok(())
    }
}
