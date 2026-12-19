// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use std::{cmp::Ordering, collections::HashSet, sync::Arc, vec};

use super::{
    Unparser,
    dialect::CharacterLengthStyle,
    dialect::DateFieldExtractStyle,
    rewrite::{TableAliasRewriter, unqualify_columns},
};
use arrow::datatypes::DataType;
use datafusion_common::{
    Column, DFSchema, DFSchemaRef, DataFusionError, HashMap, Result, ScalarValue,
    TableReference, assert_eq_or_internal_err, internal_err, not_impl_err,
    tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion},
};
use datafusion_expr::type_coercion::binary::BinaryTypeCoercer;
use datafusion_expr::type_coercion::functions::fields_with_udf;
use datafusion_expr::{
    Aggregate, Distinct, DistinctOn, Expr, Filter, LogicalPlan, LogicalPlanBuilder,
    Projection, ReturnFieldArgs, Sort, SortExpr, SubqueryAlias, Unnest, Window, expr,
    expr::{Cast, TryCast},
    utils::{conjunction, grouping_set_to_exprlist},
};

use indexmap::IndexSet;
use sqlparser::ast;
use sqlparser::ast::helpers::attached_token::AttachedToken;
use sqlparser::tokenizer::Span;

/// Recursively searches children of [LogicalPlan] to find an Aggregate node if exists
/// prior to encountering a Join, TableScan, or a nested subquery (derived table factor).
/// If an Aggregate or node is not found prior to this or at all before reaching the end
/// of the tree, None is returned.
pub(crate) fn find_agg_node_within_select(
    plan: &LogicalPlan,
    already_projected: bool,
) -> Option<&Aggregate> {
    // Note that none of the nodes that have a corresponding node can have more
    // than 1 input node. E.g. Projection / Filter always have 1 input node.
    let input = plan.inputs();
    let input = if input.len() > 1 {
        return None;
    } else {
        input.first()?
    };
    // Agg nodes explicitly return immediately with a single node
    if let LogicalPlan::Aggregate(agg) = input {
        Some(agg)
    } else if matches!(
        input,
        LogicalPlan::TableScan(_)
            | LogicalPlan::Subquery(_)
            | LogicalPlan::SubqueryAlias(_)
    ) {
        None
    } else if let LogicalPlan::Projection(_) = input {
        if already_projected {
            None
        } else {
            find_agg_node_within_select(input, true)
        }
    } else {
        find_agg_node_within_select(input, already_projected)
    }
}

/// Recursively searches children of [LogicalPlan] to find Unnest node if exist
pub(crate) fn find_unnest_node_within_select(plan: &LogicalPlan) -> Option<&Unnest> {
    // Note that none of the nodes that have a corresponding node can have more
    // than 1 input node. E.g. Projection / Filter always have 1 input node.
    let input = plan.inputs();
    let input = if input.len() > 1 {
        return None;
    } else {
        input.first()?
    };

    if let LogicalPlan::Unnest(unnest) = input {
        Some(unnest)
    } else if let LogicalPlan::TableScan(_) = input {
        None
    } else if let LogicalPlan::Projection(_) = input {
        None
    } else {
        find_unnest_node_within_select(input)
    }
}

/// Recursively searches children of [LogicalPlan] to find Unnest node if exist
/// until encountering a Relation node with single input
pub(crate) fn find_unnest_node_until_relation(plan: &LogicalPlan) -> Option<&Unnest> {
    // Note that none of the nodes that have a corresponding node can have more
    // than 1 input node. E.g. Projection / Filter always have 1 input node.
    let input = plan.inputs();
    let input = if input.len() > 1 {
        return None;
    } else {
        input.first()?
    };

    if let LogicalPlan::Unnest(unnest) = input {
        Some(unnest)
    } else if let LogicalPlan::TableScan(_) = input {
        None
    } else if let LogicalPlan::Subquery(_) = input {
        None
    } else if let LogicalPlan::SubqueryAlias(_) = input {
        None
    } else {
        find_unnest_node_within_select(input)
    }
}

/// Recursively searches children of [LogicalPlan] to find Window nodes if exist
/// prior to encountering a Join, TableScan, or a nested subquery (derived table factor).
/// If Window node is not found prior to this or at all before reaching the end
/// of the tree, None is returned.
pub(crate) fn find_window_nodes_within_select<'a>(
    plan: &'a LogicalPlan,
    mut prev_windows: Option<Vec<&'a Window>>,
    already_projected: bool,
) -> Option<Vec<&'a Window>> {
    // Note that none of the nodes that have a corresponding node can have more
    // than 1 input node. E.g. Projection / Filter always have 1 input node.
    let input = plan.inputs();
    let input = if input.len() > 1 {
        return prev_windows;
    } else {
        input.first()?
    };

    // Window nodes accumulate in a vec until encountering a TableScan or 2nd projection
    match input {
        LogicalPlan::Window(window) => {
            prev_windows = match &mut prev_windows {
                Some(windows) => {
                    windows.push(window);
                    prev_windows
                }
                _ => Some(vec![window]),
            };
            find_window_nodes_within_select(input, prev_windows, already_projected)
        }
        LogicalPlan::Projection(_) => {
            if already_projected {
                prev_windows
            } else {
                find_window_nodes_within_select(input, prev_windows, true)
            }
        }
        LogicalPlan::TableScan(_) => prev_windows,
        _ => find_window_nodes_within_select(input, prev_windows, already_projected),
    }
}

/// Recursively identify Column expressions and transform them into the appropriate unnest expression
///
/// For example, if expr contains the column expr "__unnest_placeholder(make_array(Int64(1),Int64(2),Int64(2),Int64(5),NULL),depth=1)"
/// it will be transformed into an actual unnest expression UNNEST([1, 2, 2, 5, NULL])
pub(crate) fn unproject_unnest_expr(expr: Expr, unnest: &Unnest) -> Result<Expr> {
    expr.transform(|sub_expr| {
            if let Expr::Column(col_ref) = &sub_expr {
                // Check if the column is among the columns to run unnest on.
                // Currently, only List/Array columns (defined in `list_type_columns`) are supported for unnesting.
                if unnest.list_type_columns.iter().any(|e| e.1.output_column.name == col_ref.name) {
                    if let Ok(idx) = unnest.schema.index_of_column(col_ref)
                        && let LogicalPlan::Projection(Projection { expr, .. }) = unnest.input.as_ref()
                            && let Some(unprojected_expr) = expr.get(idx) {
                                let unnest_expr = Expr::Unnest(expr::Unnest::new(unprojected_expr.clone()));
                                return Ok(Transformed::yes(unnest_expr));
                            }
                    return internal_err!(
                        "Tried to unproject unnest expr for column '{}' that was not found in the provided Unnest!", &col_ref.name
                    );
                }
            }

            Ok(Transformed::no(sub_expr))

        }).map(|e| e.data)
}

/// Like `unproject_unnest_expr`, but for Snowflake FLATTEN:
/// transforms `__unnest_placeholder(...)` column references into
/// `Expr::Column(Column { relation: Some(alias), name: "VALUE" })`.
pub(crate) fn unproject_unnest_expr_as_flatten_value(
    expr: Expr,
    unnest: &Unnest,
    flatten_alias: &str,
) -> Result<Expr> {
    expr.transform(|sub_expr| {
        if let Expr::Column(col_ref) = &sub_expr
            && unnest
                .list_type_columns
                .iter()
                .any(|e| e.1.output_column.name == col_ref.name)
        {
            let value_col = Expr::Column(Column::new(
                Some(TableReference::bare(flatten_alias)),
                "VALUE",
            ));
            return Ok(Transformed::yes(value_col));
        }
        Ok(Transformed::no(sub_expr))
    })
    .map(|e| e.data)
}

/// Recursively identify all Column expressions and transform them into the appropriate
/// aggregate expression contained in agg.
///
/// For example, if expr contains the column expr "COUNT(*)" it will be transformed
/// into an actual aggregate expression COUNT(*) as identified in the aggregate node.
pub(crate) fn unproject_agg_exprs(
    expr: Expr,
    agg: &Aggregate,
    windows: Option<&[&Window]>,
) -> Result<Expr> {
    expr.transform(|sub_expr| {
            if let Expr::Column(c) = sub_expr {
                if let Some(unprojected_expr) = find_agg_expr(agg, &c)? {
                    Ok(Transformed::yes(unprojected_expr.clone()))
                } else if let Some(unprojected_expr) =
                    windows.and_then(|w| find_window_expr(w, &c.name).cloned())
                {
                    // Window function can contain an aggregation columns, e.g., 'avg(sum(ss_sales_price)) over ...' that needs to be unprojected
                    Ok(Transformed::yes(unproject_agg_exprs(unprojected_expr, agg, None)?))
                } else {
                    internal_err!(
                        "Tried to unproject agg expr for column '{}' that was not found in the provided Aggregate!", &c.name
                    )
                }
            } else {
                Ok(Transformed::no(sub_expr))
            }
        })
        .map(|e| e.data)
}

/// The expression an `Alias`, however many layers of it, finally names.
fn strip_aliases(expr: &Expr) -> &Expr {
    let mut expr = expr;
    while let Expr::Alias(alias) = expr {
        expr = alias.expr.as_ref();
    }
    expr
}

/// Whether aggregate outputs can be named uniquely in a derived-table scope.
/// Outputs distinguished only by qualifier would collide after aliasing.
/// Grouping sets include an internal grouping-id field that cannot be paired
/// positionally with the grouping expressions.
pub(crate) fn aggregate_outputs_can_be_scoped(agg: &Aggregate) -> bool {
    if agg
        .group_expr
        .iter()
        .any(|expr| matches!(strip_aliases(expr), Expr::GroupingSet(_)))
    {
        return false;
    }
    let mut names = HashSet::new();
    agg.schema
        .fields()
        .iter()
        .all(|field| names.insert(field.name()))
}

/// Whether any select item *wraps* a computed grouping expression — reaches one
/// through a wrapper rather than being that reference itself.
///
/// This is the shape a dialect that resolves `GROUP BY` against whole select items
/// cannot bind (see
/// [`Dialect::group_by_matches_select_subexpressions`](super::dialect::Dialect::group_by_matches_select_subexpressions)).
/// Two shapes are deliberately not it:
///
/// * a grouping expression that is a bare column, because a column reference is
///   matched wherever it appears, nested or not;
/// * a wrapped *aggregate*, which every dialect accepts — `CAST(min(t) AS DATE)`
///   is not a grouped column reference.
///
/// A bare copy of the grouping expression elsewhere in the select list does not
/// rescue a wrapped one, so this asks whether *any* item wraps, not whether all of
/// them do.
pub(crate) fn select_list_wraps_a_grouping_expr(exprs: &[Expr], agg: &Aggregate) -> bool {
    if !aggregate_outputs_can_be_scoped(agg) {
        return false;
    }
    // An Aggregate's schema reports its grouping outputs first, so zipping pairs
    // each group expression with the field the projection refers to it by.
    let computed_group_outputs: HashSet<Column> = agg
        .group_expr
        .iter()
        .zip(agg.schema.iter())
        .filter(|(group_expr, _)| !matches!(strip_aliases(group_expr), Expr::Column(_)))
        .map(|(_, (qualifier, field))| Column::new(qualifier.cloned(), field.name()))
        .collect();
    if computed_group_outputs.is_empty() {
        return false;
    }

    exprs.iter().any(|expr| {
        let item = strip_aliases(expr);
        // The item *is* the reference, so nothing wraps it.
        if matches!(item, Expr::Column(_)) {
            return false;
        }
        item.exists(|sub| {
            Ok(matches!(sub, Expr::Column(column) if computed_group_outputs.contains(column)))
        })
        .unwrap_or(false)
    })
}

/// `plan` with a projection that names every one of its outputs, so an enclosing
/// scope can address them.
///
/// A derived table is referred to by the names its schema reports, and an
/// `Aggregate` leaves every computed output for the engine to name. The names go
/// into a projection *above* the plan rather than into the `Aggregate` itself,
/// because `aggr_expr` has to stay aggregate expressions.
///
/// Each alias is the name the schema already reports, so the enclosing scope's
/// references still resolve.
pub(crate) fn name_scope_outputs(plan: &LogicalPlan) -> Result<LogicalPlan> {
    let exprs = plan
        .schema()
        .iter()
        .map(|(qualifier, field)| {
            Expr::Column(Column::new(qualifier.cloned(), field.name()))
                .alias(field.name().clone())
        })
        .collect::<Vec<_>>();
    Projection::try_new(exprs, Arc::new(plan.clone())).map(LogicalPlan::Projection)
}

/// Recursively identify all Column expressions and transform them into the appropriate
/// window expression contained in window.
///
/// For example, if expr contains the column expr "COUNT(*) PARTITION BY id" it will be transformed
/// into an actual window expression as identified in the window node.
pub(crate) fn unproject_window_exprs(expr: Expr, windows: &[&Window]) -> Result<Expr> {
    expr.transform(|sub_expr| {
        if let Expr::Column(c) = sub_expr {
            if let Some(unproj) = find_window_expr(windows, &c.name) {
                Ok(Transformed::yes(unproj.clone()))
            } else {
                Ok(Transformed::no(Expr::Column(c)))
            }
        } else {
            Ok(Transformed::no(sub_expr))
        }
    })
    .map(|e| e.data)
}

/// Names the outputs a derived table exposes, where the [Projection] that supplies
/// them leaves them unnamed.
///
/// A derived table is addressed from the scope that encloses it, and the unparser
/// spells such a reference with the output's logical name — `t.a + t.b` for
/// `Projection: t.a + t.b`. That name describes the expression; it is not an
/// identifier the derived table carries, since an engine names an unaliased
/// expression itself (`?column?` on PostgreSQL). Aliasing each unnamed output to
/// the logical name the enclosing scope uses makes the reference bind, and — unlike
/// repeating the expression at the point of use — evaluates it exactly once.
///
/// Returns `None` when nothing needs naming, so the plan is unparsed as it stands.
pub(crate) fn name_derived_scope_outputs(
    plan: &LogicalPlan,
) -> Result<Option<LogicalPlan>> {
    let Some(named) = name_scope_projection_outputs(plan)? else {
        return Ok(None);
    };
    // Naming an output must not rename it: the alias is the name the schema
    // already reports, so the enclosing scope's references still resolve. That
    // holds by construction — the alias is taken from the schema itself — and a
    // node added to the walk below that renames its outputs would break it.
    debug_assert!(
        named
            .schema()
            .logically_equivalent_names_and_types(plan.schema()),
        "naming a derived table's outputs renamed them: {} became {}",
        plan.schema(),
        named.schema()
    );
    Ok(Some(named))
}

/// A projection over `plan`, an [Aggregate](LogicalPlan::Aggregate), naming each
/// output that would otherwise reach the `SELECT` list unnamed by the name the
/// schema reports; `None` when every output is already named, either as a
/// qualified grouping column or by an alias of its own.
fn name_aggregate_outputs(plan: &LogicalPlan) -> Result<Option<LogicalPlan>> {
    let LogicalPlan::Aggregate(agg) = plan else {
        return Ok(None);
    };
    // Grouping sets add an internal grouping id that no query can name: a
    // projection naming every output would have to name it too. The aggregate's
    // own SELECT list leaves it out.
    if matches!(agg.group_expr.as_slice(), [Expr::GroupingSet(_)]) {
        return Ok(None);
    }
    let schema = plan.schema();
    let output_exprs = (agg.group_expr.len() + agg.aggr_expr.len()
        == schema.fields().len())
    .then(|| {
        agg.group_expr
            .iter()
            .chain(agg.aggr_expr.iter())
            .collect::<Vec<_>>()
    });
    let needs_name = |index: usize, qualifier: Option<&TableReference>| {
        qualifier.is_none()
            && !output_exprs
                .as_ref()
                .is_some_and(|exprs| matches!(exprs[index], Expr::Alias(_)))
    };
    if !schema
        .iter()
        .enumerate()
        .any(|(index, (qualifier, _))| needs_name(index, qualifier))
    {
        return Ok(None);
    }
    let exprs = schema
        .iter()
        .enumerate()
        .map(|(index, (qualifier, field))| {
            let column = Expr::Column(Column::new(qualifier.cloned(), field.name()));
            if needs_name(index, qualifier) {
                column.alias(field.name().clone())
            } else {
                column
            }
        })
        .collect::<Vec<_>>();
    Projection::try_new(exprs, Arc::new(plan.clone()))
        .map(|projection| Some(LogicalPlan::Projection(projection)))
}

/// Aliases the unnamed outputs of the [Projection] that becomes this scope's `SELECT`
/// list, rebuilding the nodes walked through on the way down to it.
///
/// The nodes walked through are the ones that carry the projection's output names
/// out to the derived table unchanged. [`projection_below_filters`] walks the same
/// way for a different purpose and stops at a narrower set, because a predicate can
/// only reach a projection that stays in its own `SELECT`.
fn name_scope_projection_outputs(plan: &LogicalPlan) -> Result<Option<LogicalPlan>> {
    // Each node is rebuilt by replacing its input and leaving every other field as
    // it stands. `LogicalPlan::with_new_exprs` is the shorter spelling and the
    // wrong one: it reconstructs a node from the expressions a plan reports, and
    // that round trip does not carry a `DISTINCT ON`'s sort expressions — it
    // panics on a plan that has them.
    match plan {
        LogicalPlan::Projection(projection) => name_projection_outputs(projection),
        // The nodes below carry the projection's output names out to the derived
        // table unchanged, so the projection under them is still the one exposing
        // its columns.
        LogicalPlan::Filter(filter) => with_named_input(&filter.input, |input| {
            let mut filter = filter.clone();
            filter.input = input;
            LogicalPlan::Filter(filter)
        }),
        LogicalPlan::Sort(sort) => with_named_input(&sort.input, |input| {
            let mut sort = sort.clone();
            sort.input = input;
            LogicalPlan::Sort(sort)
        }),
        LogicalPlan::Limit(limit) => with_named_input(&limit.input, |input| {
            let mut limit = limit.clone();
            limit.input = input;
            LogicalPlan::Limit(limit)
        }),
        LogicalPlan::Distinct(Distinct::All(input)) => {
            with_named_input(input, |input| LogicalPlan::Distinct(Distinct::All(input)))
        }
        // A `DISTINCT ON` is the one node here that emits its own `SELECT` list:
        // `select_expr` becomes the projection, so those — not the projection
        // below — are the outputs the enclosing scope binds. Naming only the input
        // therefore misses a computed one: `DISTINCT ON (a) a + b` straight off a
        // scan emits `(t.a + t.b)` for the engine to name. Both are named, since
        // the input is emitted as its own derived table (the projection beneath
        // sees `already_projected()`) and an enclosing scope can reach either.
        LogicalPlan::Distinct(Distinct::On(distinct_on)) => {
            let named_input = name_scope_projection_outputs(&distinct_on.input)?;
            let named_select = name_distinct_on_outputs(distinct_on);
            if named_input.is_none() && named_select.is_none() {
                return Ok(None);
            }
            let mut distinct_on = distinct_on.clone();
            if let Some(input) = named_input {
                distinct_on.input = Arc::new(input);
            }
            if let Some(select_expr) = named_select {
                distinct_on.select_expr = select_expr;
            }
            Ok(Some(LogicalPlan::Distinct(Distinct::On(distinct_on))))
        }
        // An aggregate that becomes the scope's `SELECT` list emits its
        // aggregate expressions, and any grouping expression that is not a bare
        // column, for the engine to name. A projection over it names each by the
        // name the schema reports and leaves the qualified grouping columns as
        // they are.
        LogicalPlan::Aggregate(_) => name_aggregate_outputs(plan),
        LogicalPlan::SubqueryAlias(subquery_alias) => {
            with_named_input(&subquery_alias.input, |input| {
                let mut subquery_alias = subquery_alias.clone();
                subquery_alias.input = input;
                LogicalPlan::SubqueryAlias(subquery_alias)
            })
        }
        _ => Ok(None),
    }
}

/// Rebuilds a node around a named input, or `None` where the input needs no naming.
fn with_named_input(
    input: &Arc<LogicalPlan>,
    rebuild: impl FnOnce(Arc<LogicalPlan>) -> LogicalPlan,
) -> Result<Option<LogicalPlan>> {
    Ok(name_scope_projection_outputs(input)?.map(|named| rebuild(Arc::new(named))))
}

/// The projection with each unnamed output aliased to the name its schema reports,
/// and each window column it passes through aliased to its own name.
///
/// A window column is a bare reference in the plan, but its `SELECT` list emits the
/// window call itself, which the engine names by its own rules (`row_number` in
/// `PostgreSQL`), not by the plan's name for the column, which is the one the
/// enclosing scope refers to it by.
fn name_projection_outputs(projection: &Projection) -> Result<Option<LogicalPlan>> {
    let named = name_unnamed_outputs(&projection.expr, &projection.schema, |_| false);
    // A bare column reading a window's or an aggregate's output is unparsed as
    // the expression that computes it, which the engine names itself.
    let mut window_columns = window_columns_within_select(projection);
    window_columns.extend(aggregate_columns_within_select(projection));
    let mut renamed_windows = false;
    let expr = named
        .unwrap_or_else(|| projection.expr.clone())
        .into_iter()
        .map(|expr| match expr {
            Expr::Column(column)
                if column.relation.is_none()
                    && window_columns.contains(column.name.as_str()) =>
            {
                renamed_windows = true;
                let name = column.name.clone();
                Expr::Column(column).alias(name)
            }
            expr => expr,
        })
        .collect::<Vec<_>>();
    if !renamed_windows && expr == projection.expr {
        return Ok(None);
    }
    Projection::try_new(expr, Arc::clone(&projection.input))
        .map(|projection| Some(LogicalPlan::Projection(projection)))
}

/// The names of the unqualified columns the aggregate of `projection`'s own
/// `SELECT` computes: its aggregate expressions, and grouping expressions that
/// are not bare columns.
fn aggregate_columns_within_select(projection: &Projection) -> HashSet<String> {
    let plan = LogicalPlan::Projection(projection.clone());
    find_agg_node_within_select(&plan, true)
        .map(|agg| {
            agg.schema
                .iter()
                .filter(|(qualifier, _)| qualifier.is_none())
                .map(|(_, field)| field.name().clone())
                .collect()
        })
        .unwrap_or_default()
}

/// The names of the columns the window nodes of `projection`'s own `SELECT` compute.
fn window_columns_within_select(projection: &Projection) -> HashSet<String> {
    let plan = LogicalPlan::Projection(projection.clone());
    find_window_nodes_within_select(&plan, None, true)
        .into_iter()
        .flatten()
        .flat_map(|window| {
            let inputs = window.input.schema().fields().len();
            window
                .schema
                .fields()
                .iter()
                .skip(inputs)
                .map(|field| field.name().clone())
                .collect::<Vec<_>>()
        })
        .collect()
}

/// The `select_expr` of a `DISTINCT ON` with each unnamed output aliased, or `None`
/// where none needs it.
///
/// Skips any output whose name the node's own `ON` or `ORDER BY` already spells as a
/// bare column, because an output alias would silently capture that reference. In
/// PostgreSQL both clauses resolve a bare name against the output list *first*, so for
///
/// ```text
/// on_expr:     col("a + b")            // the input column of that name
/// select_expr: col("a") + col("b")     // logical name, also "a + b"
/// ```
///
/// aliasing the output rebinds `DISTINCT ON ("a + b")` from the input column to the sum
/// — the same rows grouped by a different key. Leaving that output unnamed keeps the
/// enclosing reference unbound, which is the pre-existing bug rather than a new wrong
/// answer, so it is the safe side to fail to. Emitting the key qualified (or naming the
/// derived table through a column-alias list) would fix both; see
/// spiceai/spiceai#13444.
///
/// Only a *bare* reference is at risk: a qualified `t."a + b"` resolves to the relation,
/// and a name inside a larger expression resolves to the input columns, in both clauses.
///
/// Names are compared case-folded, because quoting does not say how the engine compares
/// what was written: DuckDB matches identifiers case-insensitively even quoted. Comparing
/// byte-for-byte would leave a key spelled `a + b` unmatched against an output named
/// `A + B`, emit `AS "A + B"`, and capture the key on exactly those dialects — the
/// failure this guard exists to prevent. Folding instead over-refuses on a
/// case-sensitive dialect, which costs an unbound reference rather than rows, and is the
/// same trade and the same unconditional fold as
/// [`Unparser::identifier_comparison_key`]; asking the dialect properly is
/// spiceai/spiceai#13474.
fn name_distinct_on_outputs(distinct_on: &DistinctOn) -> Option<Vec<Expr>> {
    let key_names: Vec<String> = distinct_on
        .on_expr
        .iter()
        .chain(
            distinct_on
                .sort_expr
                .iter()
                .flatten()
                .map(|sort| &sort.expr),
        )
        .filter_map(|expr| match expr {
            // Both variants unparse through the same `col_to_sql`, so an unqualified
            // one of either emits a bare name that an output alias can capture.
            Expr::Column(column) | Expr::OuterReferenceColumn(_, column)
                if column.relation.is_none() =>
            {
                Some(column.name.to_lowercase())
            }
            _ => None,
        })
        .collect();

    name_unnamed_outputs(&distinct_on.select_expr, &distinct_on.schema, |name| {
        key_names.contains(&name.to_lowercase())
    })
}

/// `exprs` with each unnamed output aliased to the name `schema` reports for it, or
/// `None` where no output is both unnamed and nameable.
///
/// `schema` is the schema the expressions produce, so its fields are positionally
/// aligned with them — true of a [`Projection`] and of a `DISTINCT ON`, whose schema is
/// likewise built from its `select_expr` alone.
///
/// `is_reserved` names the outputs that must be left alone even when unnamed, for a
/// caller where introducing the alias would change what another clause resolves to.
fn name_unnamed_outputs(
    exprs: &[Expr],
    schema: &DFSchema,
    is_reserved: impl Fn(&str) -> bool,
) -> Option<Vec<Expr>> {
    let nameable =
        |expr: &Expr, name: &str| output_is_unnamed(expr) && !is_reserved(name);
    if !exprs
        .iter()
        .zip(schema.fields())
        .any(|(expr, field)| nameable(expr, field.name()))
    {
        return None;
    }
    Some(
        exprs
            .iter()
            .zip(schema.fields())
            .map(|(expr, field)| {
                if nameable(expr, field.name()) {
                    // The schema's name for the output, rather than a second derivation
                    // of it: this is the name the enclosing scope refers to it by.
                    expr.clone().alias(field.name().clone())
                } else {
                    expr.clone()
                }
            })
            .collect(),
    )
}

/// Whether the emitted `SELECT` leaves this output for the engine to name.
///
/// An alias names it explicitly and a bare column keeps the name it already had,
/// so in both cases the emitted name is the one the schema reports. A wildcard
/// stands for a list of columns that each keep their own name, and cannot take an
/// alias at all. Every other expression is emitted unnamed.
fn output_is_unnamed(expr: &Expr) -> bool {
    #[expect(deprecated)]
    !matches!(
        expr,
        Expr::Alias(_) | Expr::Column(_) | Expr::Wildcard { .. }
    )
}

/// Replaces a reference to a [Projection] output with the expression that produces
/// it, wherever the emitted `WHERE` could not read the output by name.
///
/// A `WHERE` beside the projection binds against the relations the `SELECT` reads,
/// not against its own `SELECT` list, so an output reaches it only as the
/// expression producing it. The reference the plan holds is either the output's
/// logical name — `t.a + t.b` for `Projection: t.a + t.b`, a description no engine
/// carries as an identifier — or its alias, which PostgreSQL and MySQL do not let a
/// `WHERE` see at all. Inlining the expression needs neither. A bare column is left
/// as it is: the relation carries that name already.
///
/// A volatile output is not inlined, because repeating it draws a second value —
/// see [`predicate_reads_unrepeatable_output`], which the caller asks first so that
/// such a predicate never reaches this function.
pub(crate) fn unproject_projection_exprs(
    expr: Expr,
    projection: &Projection,
) -> Result<Expr> {
    expr.transform(|sub_expr| {
        if let Expr::Column(c) = &sub_expr
            && let Some(unprojected) = find_repeatable_projection_expr(projection, c)
        {
            return Ok(Transformed::yes(unprojected.clone()));
        }
        Ok(Transformed::no(sub_expr))
    })
    .map(|e| e.data)
}

/// Whether repeating `expr` at a second point of use draws the same value.
///
/// A volatile expression does not. Neither, for this purpose, does one holding a
/// subquery: [`Expr::is_volatile`] walks expression children, and a subquery's plan
/// is not one of them, so `(SELECT random())` reads as repeatable while repeating
/// it draws a second value. A deterministic subquery could be repeated, but telling
/// the two apart means reading the plan, and re-running one is never free — so a
/// subquery is treated as the volatile case and evaluated once, in a scope of its
/// own.
pub(crate) fn output_is_repeatable(expr: &Expr) -> bool {
    !expr.is_volatile() && !holds_subquery(expr)
}

/// The expression behind `column`, when the projection computes it and repeating it
/// at the point of use draws the same value.
///
/// An alias is looked through rather than kept: the output's name is what the
/// enclosing `SELECT` list will carry, but a `WHERE` in the same `SELECT` cannot
/// read that name, so it is the expression that binds there. A bare column needs
/// no repair, and an expression that cannot be repeated must not be — that one is
/// [`predicate_reads_unrepeatable_output`]'s to report.
fn find_repeatable_projection_expr<'a>(
    projection: &'a Projection,
    column: &Column,
) -> Option<&'a Expr> {
    let output = FilteredProjection {
        projection,
        alias: None,
        through_distinct: false,
    }
    .output(column)?;
    // A bare column needs no repair: the relation carries its name. A renamed one
    // is an alias like any other, and the column it renames is what binds.
    if matches!(output, Expr::Column(_)) {
        return None;
    }
    let computed = strip_aliases(output);
    output_is_repeatable(computed).then_some(computed)
}

/// The `Filter`s stacked on `plan`, top first, and the node beneath them — the shape
/// one `SELECT` folds into a single `WHERE`.
///
/// Stacked filters collapse into one `WHERE`, which is why the walk looks through
/// them; a node that opens a scope of its own — a relation, a subquery, a derived
/// table — is addressable by name from outside, so the walk stops there.
pub(crate) fn filter_stack(plan: &LogicalPlan) -> (Vec<&Filter>, &LogicalPlan) {
    let mut filters = Vec::new();
    let mut node = plan;
    while let LogicalPlan::Filter(filter) = node {
        filters.push(filter);
        node = filter.input.as_ref();
    }
    (filters, node)
}

/// The [Projection] under a stack of `Filter`s, and the alias the filters read its
/// outputs through when a `SubqueryAlias` sits between them.
///
/// `Filter → SubqueryAlias → Projection` is the shape a filter above a named
/// subquery keeps while the optimizer has not pushed it below the alias, and the
/// one Spice's federation path presents for `SELECT * FROM (…) sq WHERE sq.r > …`.
/// The outputs are then named with the alias's qualifier, so a reference is looked
/// up in the alias's schema — same positions, different names.
pub(crate) struct FilteredProjection<'a> {
    pub(crate) projection: &'a Projection,
    pub(crate) alias: Option<&'a SubqueryAlias>,
    /// Whether a `DISTINCT` sits between the filters and the projection. The
    /// filters are then applied to the deduplicated rows, which a `WHERE` in the
    /// `SELECT` carrying the `DISTINCT` is not.
    pub(crate) through_distinct: bool,
}

impl<'a> FilteredProjection<'a> {
    /// The expression the projection computes for the output `column` names.
    fn output(&self, column: &Column) -> Option<&'a Expr> {
        let schema = self
            .alias
            .map_or(&self.projection.schema, |alias| &alias.schema);
        let index = schema.index_of_column(column).ok()?;
        self.projection.expr.get(index)
    }
}

/// The [Projection] under `plan`'s stack of `Filter`s, if that is what `plan` is —
/// directly, or through one `SubqueryAlias`.
///
/// A `DISTINCT` between the stack and the projection folds into the `SELECT` that
/// computes the projection and keeps its outputs and their names, so the filters
/// read those outputs through it unchanged; the walk looks through it, and the
/// repair below the filters applies to the same `SELECT` either way. A `DISTINCT
/// ON` computes a list of its own, so the walk stops there.
pub(crate) fn projection_below_filters(
    plan: &LogicalPlan,
) -> Option<FilteredProjection<'_>> {
    let mut node = filter_stack(plan).1;
    let mut through_distinct = false;
    while let LogicalPlan::Distinct(Distinct::All(input)) = node {
        through_distinct = true;
        node = input.as_ref();
    }
    match node {
        LogicalPlan::Projection(projection) => Some(FilteredProjection {
            projection,
            alias: None,
            through_distinct,
        }),
        LogicalPlan::SubqueryAlias(alias) => match alias.input.as_ref() {
            LogicalPlan::Projection(projection) => Some(FilteredProjection {
                projection,
                alias: Some(alias),
                through_distinct,
            }),
            _ => None,
        },
        _ => None,
    }
}

/// `plan`'s stack of `Filter`s moved beneath the sort at its foot, when that sort
/// carries no fetch and the stack reads an output the projection under it computes.
///
/// A sort without a fetch reorders nothing a `WHERE` can see — `ORDER BY` is
/// evaluated after `WHERE` either way — so the filters select the same rows, in the
/// same order, on either side of it. Above the sort, though, the stack is emitted
/// before the projection is reached, and a reference to a computed output is left
/// as the plan holds it: a name the `WHERE` cannot bind, or a volatile expression
/// it would have to repeat. Beneath the sort the stack meets the projection and is
/// repaired the way a stack over a bare projection is, and the sort, now above it,
/// emits its keys first, so a scope built for that repair re-points them together
/// with the other clauses above it.
///
/// A sort carrying a fetch bounds its rows before the filters, and is left where it
/// is for the `Sort` arm to refuse. A stack reading only bare columns is left alone
/// too: nothing in it needs the projection, and the emitted SQL is the same on
/// either side of the sort.
///
/// The sort node and the lowered stack are handed back separately rather than
/// assembled here, because the sort's keys are resolved against the projection — and
/// once the stack is lowered the sort's input is a `Filter`, so
/// [`unproject_sort_expr`] no longer finds it. The caller, which has the aggregate
/// and window context that resolution also needs, does it while the projection is
/// still the sort's input. The node is returned whole because those lookups count
/// the projections between it and what they are searching for.
pub(crate) fn hoist_unfetched_sort_above_filters(
    plan: &LogicalPlan,
) -> Result<Option<(&LogicalPlan, Arc<LogicalPlan>)>> {
    let (filters, foot) = filter_stack(plan);
    let LogicalPlan::Sort(sort) = foot else {
        return Ok(None);
    };
    if sort.fetch.is_some() {
        return Ok(None);
    }
    let mut lowered = Arc::clone(&sort.input);
    for filter in filters.iter().rev() {
        lowered = Arc::new(LogicalPlan::Filter(Filter::try_new(
            filter.predicate.clone(),
            lowered,
        )?));
    }
    let reads_computed = projection_below_filters(&lowered).is_some_and(|filtered| {
        stacked_filters_read_computed_output(&lowered, &filtered)
    });
    if !reads_computed {
        return Ok(None);
    }
    Ok(Some((foot, lowered)))
}

/// The refusal every shape that cannot scope such an output reports; `detail` says
/// which shape, so the message is worded once.
pub(crate) fn unrepeatable_output_refusal<T>(detail: &str) -> Result<T> {
    not_impl_err!(
        "Unparsing a filter on a projection output that cannot be repeated is not supported {detail}"
    )
}

/// Refuses an aggregate no projection claims, which becomes a derived table of
/// its own, when a correlated reference above would bind to that derived table.
pub(crate) fn unclaimed_aggregate_refusal<T>(detail: &str) -> Result<T> {
    not_impl_err!(
        "Unparsing an aggregate as a derived table of its own is not supported {detail}"
    )
}

/// [`unrepeatable_output_refusal`] for a sort key: the same shapes, refused in the
/// key's own words.
pub(crate) fn unrepeatable_sort_key_refusal<T>(detail: &str) -> Result<T> {
    not_impl_err!(
        "Unparsing a sort key reading a projection output that cannot be repeated is not supported {detail}"
    )
}

/// The relations a derived table hides from the `SELECT` reading it, each in both
/// the full and the bare-table spelling a reference may carry, with the columns it
/// provides and their types.
pub(crate) type EnclosedRelations = HashMap<String, HashMap<String, DataType>>;

/// The [`EnclosedRelations`] of a derived table built from a plan with `schema`.
///
/// Each column is keyed by `emitted_name`, the name the dialect writes for it, since
/// the references these relations are matched against are already emitted: BigQuery
/// writes the column `payload*` as `payload_42`, and a field path through it reads
/// `t.payload_42.x`.
pub(crate) fn enclosed_qualifiers(
    schema: &DFSchema,
    emitted_name: impl Fn(&str) -> Result<String>,
) -> Result<EnclosedRelations> {
    let mut relations = EnclosedRelations::new();
    for (qualifier, field) in schema.iter() {
        let Some(qualifier) = qualifier else {
            continue;
        };
        let name = emitted_name(field.name())?;
        for spelling in [qualifier.to_string(), qualifier.table().to_string()] {
            relations
                .entry(spelling)
                .or_default()
                .insert(name.clone(), field.data_type().clone());
        }
    }
    Ok(relations)
}

/// Whether `predicate` reads a [Projection] output that cannot be repeated at the
/// point of use — a volatile expression, or one holding a subquery
/// ([`output_is_repeatable`]).
///
/// Such an output has no faithful form in the `SELECT` that computes it: the
/// `WHERE` cannot read the `SELECT` list's name for it, and repeating the
/// expression evaluates it a second time, so the predicate filters on a value the
/// `SELECT` list never showed. Engines that do let a `WHERE` read a `SELECT`-list
/// alias — SQLite and DuckDB among them — resolve it by that same repetition, and
/// return rows the plan filtered out. The predicate has to be applied from a
/// `SELECT` that reads the projection's *result*, which is what
/// [`scope_filters_over_projection`] builds.
pub(crate) fn predicate_reads_unrepeatable_output(
    predicate: &Expr,
    projection: &FilteredProjection<'_>,
) -> bool {
    predicate
        .exists(|sub_expr| {
            Ok(match sub_expr {
                Expr::Column(column) => projection
                    .output(column)
                    .is_some_and(|expr| !output_is_repeatable(expr)),
                _ => false,
            })
        })
        .unwrap_or(false)
}

/// Whether any `Filter` stacked on `projection` from `plan` down reads an output of
/// it for which `output_needs` holds.
fn stacked_filters_read_output(
    plan: &LogicalPlan,
    projection: &FilteredProjection<'_>,
    output_needs: impl Fn(&Expr) -> bool,
) -> bool {
    filter_stack(plan).0.into_iter().any(|filter| {
        filter
            .predicate
            .exists(|sub_expr| {
                Ok(match sub_expr {
                    Expr::Column(column) => {
                        projection.output(column).is_some_and(&output_needs)
                    }
                    _ => false,
                })
            })
            .unwrap_or(false)
    })
}

/// [`predicate_reads_unrepeatable_output`] over every `Filter` stacked on
/// `projection` from `plan` down. The stack is emitted as one `WHERE`, so one
/// predicate reading such an output puts the whole stack above the projection's
/// scope.
pub(crate) fn stacked_filters_read_unrepeatable_output(
    plan: &LogicalPlan,
    projection: &FilteredProjection<'_>,
) -> bool {
    stacked_filters_read_output(plan, projection, |output| !output_is_repeatable(output))
}

/// Whether any `Filter` stacked on `projection` from `plan` down reads an output the
/// projection computes — anything but a bare column, whose name the relation
/// beneath the projection carries already. A renamed column counts: the relation
/// knows it by its old name only.
///
/// Such an output is readable by name only from a `SELECT` above the one computing
/// it. Where the projection folds into the `SELECT` emitting the stack, a repeatable
/// output is inlined instead ([`unproject_projection_exprs`]); where it is read
/// through a `SubqueryAlias` the enclosing `SELECT` has not yet made a derived table,
/// the alias folds onto the scan and the name binds to nothing — the stack then
/// needs the scope [`scope_filters_over_projection`] builds, repeatable or not.
pub(crate) fn stacked_filters_read_computed_output(
    plan: &LogicalPlan,
    projection: &FilteredProjection<'_>,
) -> bool {
    stacked_filters_read_output(plan, projection, |output| {
        !matches!(output, Expr::Column(_))
    })
}

/// Whether any `Filter` stacked from `plan` down holds a predicate that cannot be
/// repeated — a volatile expression, or a subquery.
///
/// This asks about the predicate itself, not the outputs it reads: a repeatable
/// output read by a volatile predicate still has to be emitted where the predicate
/// is evaluated as often as the plan evaluates it.
pub(crate) fn stacked_predicates_are_unrepeatable(plan: &LogicalPlan) -> bool {
    filter_stack(plan)
        .0
        .into_iter()
        .any(|filter| !output_is_repeatable(&filter.predicate))
}

/// Whether the stack of `Filter`s from `plan` down takes this `SELECT`'s list to put
/// the node under it in a derived table, rather than folding that node in and
/// repairing the predicates against it.
///
/// The two repairs place the predicates' references differently — a scope leaves
/// them naming the derived table's outputs, while folding inlines the expressions
/// those outputs stand for — so anything emitted above the stack has to know which
/// one is coming. `already_projected` is the enclosing `SELECT`'s: with the list
/// already taken there is none left to build a scope with.
///
/// The three shapes that need one:
///
/// - An output that cannot be repeated, which has no faithful form in the `SELECT`
///   computing it.
/// - A computed output read through a `SubqueryAlias`: the alias arm derives the
///   projection only under a taken list, so with the list free it folds the
///   projection in and pushes the alias onto the scan, leaving `alias.name` bound to
///   nothing, repeatable or not. Taking the list here makes the alias the derived
///   table the reference needs.
/// - A predicate that cannot be repeated, reading through a `DISTINCT`: the
///   `DISTINCT` folds into the same `SELECT`, where a `WHERE` is evaluated once per
///   *input* row, while the plan applies the filters above the dedup, once per
///   surviving row. The same rows for a repeatable predicate, a different answer for
///   one that is not.
pub(crate) fn filters_scope_their_projection(
    plan: &LogicalPlan,
    already_projected: bool,
) -> bool {
    !already_projected
        && projection_below_filters(plan).is_some_and(|filtered| {
            (filtered.through_distinct && stacked_predicates_are_unrepeatable(plan))
                || if filtered.alias.is_some() {
                    stacked_filters_read_computed_output(plan, &filtered)
                } else {
                    stacked_filters_read_unrepeatable_output(plan, &filtered)
                }
        })
}

/// A stack of `Filter`s over a [Projection], re-expressed so the projection is emitted
/// as a derived table and the predicates are applied to its outputs from the `SELECT`
/// that reads them — the form a predicate on an output that cannot be repeated
/// ([`output_is_repeatable`]) has to take.
///
/// The stack is folded into one `Filter` and given an identity projection above it,
/// one bare column per output under the name the schema reports. Unparsed, that
/// projection becomes this `SELECT`'s list, the folded filter its `WHERE`, and the
/// node below — the projection, or the `DISTINCT` or `SubqueryAlias` it is read
/// through, met with the list already taken — a derived table, whose outputs
/// [`name_derived_scope_outputs`] names on the way in. The predicates' references then
/// bind to those names. Every filter in the stack moves together: one left in place
/// would be emitted into the same `WHERE` with references the derived table has
/// hidden.
///
/// Every reference is unqualified, in the predicates as well as in the list: the
/// derived table is the only relation this `SELECT` reads, so its columns are
/// addressed by name alone, and a qualifier naming a relation *inside* the derived
/// table would bind to nothing. Outer references are left as they are — they name
/// an enclosing query, not this one. Two outputs of one name cannot be told apart
/// once the qualifiers are gone, so a projection carrying any is refused.
///
/// A predicate holding a subquery is refused too. Its body may correlate against the
/// relation the derived table is about to hide, and nothing here can tell such a
/// reference from one that reaches further out — the same reason the alias pushdown
/// declines a predicate holding one.
pub(crate) fn scope_filters_over_projection(plan: &LogicalPlan) -> Result<LogicalPlan> {
    let (filters, _) = filter_stack(plan);
    let Some(bottom) = filters.last() else {
        return internal_err!(
            "scope_filters_over_projection called on a plan that is not a Filter"
        );
    };
    if filters
        .iter()
        .any(|filter| holds_subquery(&filter.predicate))
    {
        return unrepeatable_output_refusal("when the predicate holds a subquery");
    }

    let Some(predicate) = conjunction(
        filters
            .iter()
            .map(|filter| unqualify_columns(filter.predicate.clone()))
            .collect::<Result<Vec<_>>>()?,
    ) else {
        return internal_err!("a filter stack has at least one predicate");
    };
    // The identity projection above reads each output by the name the projection's
    // schema reports. An output a declared schema names apart from its own name,
    // `random() AS z` declared as `x`, would show as `z` and leave `x` bound to
    // nothing, so the projection is rebuilt with its outputs named as declared.
    let input = match name_scoped_outputs_as_declared(&bottom.input)? {
        Some(named) => Arc::new(named),
        None => Arc::clone(&bottom.input),
    };
    // `Filter::try_new` rather than the builder, whose `filter` normalizes every
    // column back to its qualified form and would undo the rewrite above.
    let filtered = LogicalPlan::Filter(Filter::try_new(predicate, input)?);
    identity_projection_over(Arc::new(filtered), unrepeatable_output_refusal)
}

/// The node a filter scope's derived table is built from — a [Projection], reached
/// through any `DISTINCT` and a `SubqueryAlias` the way [`projection_below_filters`]
/// walks to it — with the projection rebuilt to show each output under the name its
/// schema declares ([`exprs_named_as_declared`]). `None` where every output already
/// shows it, or beside a wildcard, whose expressions do not line up with the fields
/// by position.
fn name_scoped_outputs_as_declared(plan: &LogicalPlan) -> Result<Option<LogicalPlan>> {
    match plan {
        LogicalPlan::Distinct(Distinct::All(input)) => {
            Ok(name_scoped_outputs_as_declared(input)?
                .map(|named| LogicalPlan::Distinct(Distinct::All(Arc::new(named)))))
        }
        LogicalPlan::SubqueryAlias(alias) => {
            let LogicalPlan::Projection(projection) = alias.input.as_ref() else {
                return Ok(None);
            };
            let Some(named) = projection_named_as_declared(projection)? else {
                return Ok(None);
            };
            SubqueryAlias::try_new(Arc::new(named), alias.alias.clone())
                .map(|alias| Some(LogicalPlan::SubqueryAlias(alias)))
        }
        LogicalPlan::Projection(projection) => projection_named_as_declared(projection),
        _ => Ok(None),
    }
}

/// `projection` rebuilt with each output shown under the name its schema declares,
/// or `None` where every output already shows it or the projection holds a wildcard.
fn projection_named_as_declared(projection: &Projection) -> Result<Option<LogicalPlan>> {
    if projection_holds_wildcard(projection)
        || projection
            .expr
            .iter()
            .zip(projection.schema.fields())
            .all(|(expr, field)| expr.qualified_name().1 == *field.name())
    {
        return Ok(None);
    }
    ensure_one_output_per_name(&projection.schema, unrepeatable_output_refusal)?;
    Projection::try_new(
        exprs_named_as_declared(projection),
        Arc::clone(&projection.input),
    )
    .map(|projection| Some(LogicalPlan::Projection(projection)))
}

/// `projection`'s expressions, each aliased to the name its schema declares for it
/// where the expression's own name differs: an unnamed expression, a column, or an
/// alias a declared schema names apart from. A derived table built from them shows
/// every output under the name the `SELECT` reading it binds.
fn exprs_named_as_declared(projection: &Projection) -> Vec<Expr> {
    projection
        .expr
        .iter()
        .zip(projection.schema.fields())
        .map(|(expr, field)| {
            if expr.qualified_name().1 == *field.name() {
                expr.clone()
            } else {
                expr.clone().alias(field.name())
            }
        })
        .collect()
}

/// Refuses, with `refuse`, a schema carrying two fields of one name, which a derived
/// table's unqualified references cannot tell apart. Checked before the outputs are
/// renamed, so the refusal is what the caller sees rather than the schema error
/// building the renamed projection would raise.
fn ensure_one_output_per_name(
    schema: &DFSchema,
    refuse: fn(&str) -> Result<LogicalPlan>,
) -> Result<()> {
    let mut names = HashSet::with_capacity(schema.fields().len());
    for field in schema.fields() {
        if !names.insert(field.name()) {
            refuse(&format!(
                "when the projection has two outputs named {}",
                field.name()
            ))?;
        }
    }
    Ok(())
}

/// Whether `projection` lists a wildcard, which stands for a run of its input's
/// columns, so its expressions do not line up with its schema's fields by position.
#[expect(deprecated)]
fn projection_holds_wildcard(projection: &Projection) -> bool {
    projection
        .expr
        .iter()
        .any(|expr| matches!(expr, Expr::Wildcard { .. }))
}

/// An identity projection over `input` — one bare column per output, under the name
/// the schema reports — which unparses as the `SELECT` list reading `input` as a
/// derived table. Two outputs of one name cannot be told apart once the qualifiers
/// are gone, so a schema carrying any is refused, with `refuse`.
fn identity_projection_over(
    input: Arc<LogicalPlan>,
    refuse: fn(&str) -> Result<LogicalPlan>,
) -> Result<LogicalPlan> {
    let outputs = input
        .schema()
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect::<Vec<_>>();
    projection_of_outputs(input, &outputs, refuse)
}

/// The projection listing `outputs` of `input` by bare name, which unparses as the
/// `SELECT` list reading `input` as a derived table. The table shows every column of
/// `input` to the clauses of that `SELECT`, so each name has to be unique across the
/// whole schema, not only among `outputs`: a schema carrying two of one name is
/// refused, with `refuse`.
fn projection_of_outputs(
    input: Arc<LogicalPlan>,
    outputs: &[String],
    refuse: fn(&str) -> Result<LogicalPlan>,
) -> Result<LogicalPlan> {
    ensure_one_output_per_name(input.schema(), refuse)?;
    let outputs = outputs
        .iter()
        .map(|name| Expr::Column(Column::new_unqualified(name)))
        .collect::<Vec<_>>();
    Projection::try_new(outputs, input).map(LogicalPlan::Projection)
}

/// Whether resolving `keys` against `projection` — the repair [`unproject_sort_expr`]
/// applies to a key that is not a bare output name — would inline an output that
/// cannot be repeated ([`output_is_repeatable`]).
///
/// A bare unqualified key reading an output under the name the `SELECT` list shows
/// it by ([`bare_sort_key_reads_a_listed_alias`]) is emitted as that name, which
/// every dialect accepts as a top-level sort key, so it is never inlined. Any other
/// key reading such an output would have the expression inlined — `ORDER BY (r + 1)`
/// as `ORDER BY (random() + 1)` — ordering the rows by a second draw the `SELECT`
/// list never showed. Such a key has to read the output by name from a `SELECT`
/// above the one computing it, which is what [`scope_sort_over_projection`] builds.
fn sort_keys_read_unrepeatable_output(
    keys: &[SortExpr],
    projection: &Projection,
) -> bool {
    let outputs = FilteredProjection {
        projection,
        alias: None,
        through_distinct: false,
    };
    keys.iter().any(|key| {
        if let Expr::Column(Column {
            relation: None,
            name,
            ..
        }) = &key.expr
            && bare_sort_key_reads_a_listed_alias(projection, name)
        {
            return false;
        }
        predicate_reads_unrepeatable_output(&key.expr, &outputs)
    })
}

/// Whether a bare unqualified sort key `name` reads an output under the name the
/// projection's `SELECT` list shows it by, so it is emitted as that name and never
/// inlined.
///
/// The output a key names is the expression at the key's position in the schema,
/// and the list shows it under that name only when its alias carries the name. A
/// declared schema can name an output apart from its alias, `random() AS z` declared
/// as `x`, and then `x` is not in the list and would bind a column of the input
/// instead. Beside a wildcard the positions do not line up, and the key reads the
/// output whose listed alias carries its name.
fn bare_sort_key_reads_a_listed_alias(projection: &Projection, name: &str) -> bool {
    let carries_name =
        |expr: &Expr| matches!(expr, Expr::Alias(alias) if alias.name == name);
    if projection_holds_wildcard(projection) {
        return projection.expr.iter().any(carries_name);
    }
    projection
        .schema
        .index_of_column_by_name(None, name)
        .and_then(|index| projection.expr.get(index))
        .is_some_and(carries_name)
}

/// The projection a `Sort` with `keys` over `input` puts in a scope: `input` is a
/// [Projection] and [`sort_keys_read_unrepeatable_output`] holds for it. `None`
/// when the sort leaves its input as it is.
///
/// The projection is read with the schema it carries, which is what
/// [`unproject_sort_expr`] resolves a key's columns through, so the scope is
/// decided on exactly the expressions that would be inlined. A schema declared
/// apart from the expressions (`Projection::try_new_with_schema`) keeps its names,
/// and the sort fold, which replaces a projection's expressions, rebuilds the
/// schema with them (`rewrite_plan_for_sort_on_non_projected_fields`).
///
/// A wildcard in the projection stands for any number of the input's columns, so
/// its expressions no longer line up with its schema's fields by position, and
/// neither this decision nor the inliner can tell which expression a key's column
/// names. Beside an output that cannot be repeated, with the keys reading the
/// projection's outputs, the shape is refused rather than guessed at. A bare key
/// naming an alias the projection lists is left to the normal path: it is
/// emitted as that name, which needs no position, and is never inlined.
pub(crate) fn sort_keys_scope_their_projection<'a>(
    keys: &[SortExpr],
    input: &'a LogicalPlan,
) -> Result<Option<&'a Projection>> {
    let LogicalPlan::Projection(projection) = input else {
        return Ok(None);
    };
    if projection_holds_wildcard(projection)
        && projection
            .expr
            .iter()
            .any(|expr| !output_is_repeatable(expr))
        && keys.iter().any(|key| {
            if let Expr::Column(Column {
                relation: None,
                name,
                ..
            }) = &key.expr
                && bare_sort_key_reads_a_listed_alias(projection, name)
            {
                return false;
            }
            key.expr
                .column_refs()
                .into_iter()
                .any(|column| projection.schema.has_column(column))
        })
    {
        return unrepeatable_sort_key_refusal(
            "when the projection also holds a wildcard",
        );
    }
    Ok(sort_keys_read_unrepeatable_output(keys, projection).then_some(projection))
}

/// `keys` as the `ORDER BY` above a scope reads them: every reference unqualified,
/// so it binds by name to the derived table's output, for the reason
/// [`scope_filters_over_projection`] gives for a predicate's references. A key
/// holding a subquery is refused for the reason given there too.
pub(crate) fn scope_sort_keys(keys: &[SortExpr]) -> Result<Vec<SortExpr>> {
    keys.iter()
        .map(|key| {
            if holds_subquery(&key.expr) {
                return unrepeatable_sort_key_refusal("when the key holds a subquery");
            }
            Ok(SortExpr {
                expr: unqualify_columns(key.expr.clone())?,
                asc: key.asc,
                nulls_first: key.nulls_first,
            })
        })
        .collect()
}

/// A `Sort` over `projection` — its input, as [`sort_keys_scope_their_projection`]
/// returns it — re-expressed so the projection is emitted as a derived table and
/// the keys name its outputs from the `SELECT` that reads them: the form a key
/// reading an output that cannot be repeated has to take.
///
/// The projection gets the identity projection above it that
/// [`scope_filters_over_projection`] gives a filter stack; unparsed, that becomes
/// this `SELECT`'s list and the projection a derived table, whose outputs the
/// `ORDER BY` emitted above then names. The fetch stays on the sort, above the
/// scope: it bounds the ordered rows, and a derived table's row order does not
/// reach the query reading it.
///
/// Returned beside the plan is the derived table's schema: the projection's outputs
/// and every column a key carries through it, each of which the `ORDER BY` above
/// can bind to.
pub(crate) fn scope_sort_over_projection(
    sort: &Sort,
    projection: &Projection,
) -> Result<(LogicalPlan, DFSchemaRef)> {
    let expr = scope_sort_keys(&sort.expr)?;
    let outputs = projection
        .schema
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect::<Vec<_>>();
    // Each output keeps the name the projection's schema gives it, the name the
    // identity projection above reads it by: an expression whose own name differs,
    // in a projection built with a declared schema, is aliased to it.
    ensure_one_output_per_name(&projection.schema, unrepeatable_sort_key_refusal)?;
    let mut exprs = exprs_named_as_declared(projection);
    // A key may read a column the projection does not output: folding an outer
    // list that drops an output inlines that output's expression into the key, and
    // its columns are the projection's input's. The derived table carries them as
    // further outputs, which the ORDER BY above reads without the SELECT list
    // showing them; one the input does not hold either is refused. The column is
    // looked up with its qualifier: a `t2.a` beside an output `t1.a` is not that
    // output, and carrying it gives the derived table two outputs named `a`, which
    // `projection_of_outputs` refuses rather than letting the key bind to either.
    let input_schema = projection.input.schema();
    for key in &sort.expr {
        key.expr.apply(|sub_expr| {
            if let Expr::Column(column) = sub_expr
                && projection.schema.index_of_column(column).is_err()
            {
                if input_schema.index_of_column(column).is_err() {
                    return unrepeatable_sort_key_refusal(&format!(
                        "when the key reads {column}, which neither the projection nor its input provides"
                    ));
                }
                let carried = Expr::Column(column.clone());
                if !exprs.contains(&carried) {
                    exprs.push(carried);
                }
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
    }
    let inner = Projection::try_new(exprs, Arc::clone(&projection.input))?;
    let derived = Arc::clone(&inner.schema);
    let input = projection_of_outputs(
        Arc::new(LogicalPlan::Projection(inner)),
        &outputs,
        unrepeatable_sort_key_refusal,
    )?;
    let scoped = LogicalPlan::Sort(Sort {
        expr,
        input: Arc::new(input),
        fetch: sort.fetch,
    });
    Ok((scoped, derived))
}

/// Whether a `Sort` with `keys` over `input` has to read `input`'s outputs from a
/// `SELECT` above it, and if so whether a key reads an output that cannot be
/// repeated: `input` is a `DISTINCT` over a [Projection] listing no wildcard,
/// every column the keys read is one of its outputs, and some key is one the list
/// does not show ([`sort_key_is_listed`]). `None` when the sort leaves its input
/// as it is.
///
/// The `DISTINCT` folds into the `SELECT` computing the projection, and the
/// `ORDER BY` of a `SELECT DISTINCT` may name only what its list shows.
/// `PostgreSQL` refuses any other expression ("for SELECT DISTINCT, ORDER BY
/// expressions must appear in select list"), so a key cannot be inlined there the
/// way [`unproject_sort_expr`] inlines one over a bare projection, and an output's
/// alias inside an expression binds to nothing (`column "r" does not exist`). An
/// engine that accepts the alias evaluates an output that cannot be repeated again
/// for it, ordering the rows by a value the list never showed. Read from a
/// `SELECT` above the `DISTINCT` one, every key names outputs, each computed once.
///
/// A key reading a column the projection does not output, or holding a subquery,
/// is left as it is: carrying the column through the `DISTINCT` would change which
/// rows are distinct.
///
/// `input` may reach the `DISTINCT` through a stack of `Filter`s, which fold into
/// the same `SELECT` as its `WHERE`, so the `ORDER BY` above them is that
/// `SELECT`'s all the same. A filter above a sort is lowered beneath it
/// ([`hoist_unfetched_sort_above_filters`]) and leaves this shape.
pub(crate) fn sort_keys_scope_their_distinct(
    keys: &[SortExpr],
    input: &LogicalPlan,
) -> Option<bool> {
    let LogicalPlan::Distinct(Distinct::All(distinct_input)) = filter_stack(input).1
    else {
        return None;
    };
    let LogicalPlan::Projection(projection) = distinct_input.as_ref() else {
        return None;
    };
    if projection_holds_wildcard(projection)
        || keys
            .iter()
            .all(|key| sort_key_is_listed(&key.expr, projection))
        || keys.iter().any(|key| {
            holds_subquery(&key.expr)
                || key
                    .expr
                    .column_refs()
                    .into_iter()
                    .any(|column| !projection.schema.has_column(column))
        })
    {
        return None;
    }
    Some(sort_keys_read_unrepeatable_output(keys, projection))
}

/// Whether the `SELECT` list of `projection` shows `key`: as an output's name, or
/// as the expression one of its outputs computes. An `ORDER BY` of a `SELECT
/// DISTINCT` may name either, and an engine reads the output it matches rather
/// than evaluating the key again.
///
/// The key reads the projection's outputs, and an output's expression reads its
/// input. The two are one expression only when every column the expression reads
/// is also an output passed through unchanged: one that reads the column and
/// keeps its name, with or without an alias. An output that reuses its input's
/// name breaks that: over an input `a`, the key `-a` reads the output `-a AS a`,
/// so it is `a` again, while the output computes `-a`.
fn sort_key_is_listed(key: &Expr, projection: &Projection) -> bool {
    fn computed(output: &Expr) -> &Expr {
        match output {
            Expr::Alias(alias) => alias.expr.as_ref(),
            output => output,
        }
    }
    let outputs = projection.schema.columns();
    let passes_through = |column: &Column| {
        projection.expr.iter().zip(&outputs).any(|(output, name)| {
            name == column
                && matches!(computed(output), Expr::Column(read) if read == column)
        })
    };
    matches!(key, Expr::Column(_))
        || projection.expr.iter().any(|output| {
            computed(output) == key
                && computed(output)
                    .column_refs()
                    .into_iter()
                    .all(passes_through)
        })
}

/// A `Sort` over a `DISTINCT`, as [`sort_keys_scope_their_distinct`] decides it,
/// re-expressed so the `DISTINCT` is emitted as a derived table and the keys name
/// its outputs from the `SELECT` that reads them. The fetch stays on the sort,
/// above the scope, for the reason [`scope_sort_over_projection`] gives.
///
/// A stack of filters between the sort and the `DISTINCT` stays between them, so
/// it is emitted in the `SELECT` above the `DISTINCT` one and reads its outputs by
/// name there. Its references are unqualified as the keys are, since a qualifier
/// naming a relation inside the derived table binds to nothing, and outer
/// references are left as they are. A predicate holding a subquery is refused,
/// for the reason [`scope_filters_over_projection`] gives. The caller checks the
/// predicates' outer references for capture along with the keys'.
pub(crate) fn scope_sort_over_distinct(sort: &Sort) -> Result<LogicalPlan> {
    let (filters, foot) = filter_stack(&sort.input);
    if filters
        .iter()
        .any(|filter| holds_subquery(&filter.predicate))
    {
        return distinct_sort_key_refusal(
            "when a filter between the sort and the DISTINCT holds a subquery",
        );
    }
    // Named as declared, for the reason `scope_filters_over_projection` gives.
    // Naming adds aliases and keeps every name, so the filters still bind.
    let distinct = match name_scoped_outputs_as_declared(foot)? {
        Some(named) => Arc::new(named),
        None => Arc::new(foot.clone()),
    };
    let mut scoped = match name_distinct_column_outputs(&distinct)? {
        Some(named) => Arc::new(named),
        None => distinct,
    };
    // `Filter::try_new` rather than the builder, whose `filter` normalizes every
    // column back to its qualified form.
    for filter in filters.iter().rev() {
        scoped = Arc::new(LogicalPlan::Filter(Filter::try_new(
            unqualify_columns(filter.predicate.clone())?,
            scoped,
        )?));
    }
    Ok(LogicalPlan::Sort(Sort {
        expr: scope_sort_keys(&sort.expr)?,
        input: Arc::new(identity_projection_over(scoped, distinct_sort_key_refusal)?),
        fetch: sort.fetch,
    }))
}

/// `distinct`, a `DISTINCT` over a [Projection], with each output that is an
/// unqualified column aliased to the name its schema reports, or `None` where it
/// has none.
///
/// Such a column names an aggregate's or a window's output, and the unparser
/// renders it as the call itself, which the derived table leaves for the engine to
/// name: `sum(t.b)` is `sum` on PostgreSQL, not the `sum(t.b)` the `SELECT` above
/// the `DISTINCT` reads. A qualified column keeps the name it already has.
fn name_distinct_column_outputs(distinct: &LogicalPlan) -> Result<Option<LogicalPlan>> {
    let LogicalPlan::Distinct(Distinct::All(input)) = distinct else {
        return Ok(None);
    };
    let LogicalPlan::Projection(projection) = input.as_ref() else {
        return Ok(None);
    };
    let unqualified_column =
        |expr: &Expr| matches!(expr, Expr::Column(Column { relation: None, .. }));
    if !projection.expr.iter().any(unqualified_column) {
        return Ok(None);
    }
    let exprs = projection
        .expr
        .iter()
        .zip(projection.schema.fields())
        .map(|(expr, field)| {
            if unqualified_column(expr) {
                expr.clone().alias(field.name().clone())
            } else {
                expr.clone()
            }
        })
        .collect();
    let named = Projection::try_new(exprs, Arc::clone(&projection.input))?;
    Ok(Some(LogicalPlan::Distinct(Distinct::All(Arc::new(
        LogicalPlan::Projection(named),
    )))))
}

/// The refusal for a sort over a `SELECT DISTINCT` whose keys
/// [`scope_sort_over_distinct`] cannot read from a `SELECT` above it.
pub(crate) fn distinct_sort_key_refusal<T>(detail: &str) -> Result<T> {
    not_impl_err!(
        "Unparsing a sort over a SELECT DISTINCT by a key that is not one of its outputs is not supported {detail}"
    )
}

fn find_agg_expr<'a>(agg: &'a Aggregate, column: &Column) -> Result<Option<&'a Expr>> {
    if let Ok(index) = agg.schema.index_of_column(column) {
        if matches!(agg.group_expr.as_slice(), [Expr::GroupingSet(_)]) {
            // For grouping set expr, we must operate by expression list from the grouping set
            let grouping_expr = grouping_set_to_exprlist(agg.group_expr.as_slice())?;
            match index.cmp(&grouping_expr.len()) {
                Ordering::Less => Ok(grouping_expr.into_iter().nth(index)),
                Ordering::Equal => {
                    internal_err!(
                        "Tried to unproject column referring to internal grouping id"
                    )
                }
                Ordering::Greater => {
                    Ok(agg.aggr_expr.get(index - grouping_expr.len() - 1))
                }
            }
        } else {
            Ok(agg.group_expr.iter().chain(agg.aggr_expr.iter()).nth(index))
        }
    } else {
        Ok(None)
    }
}

fn find_window_expr<'a>(
    windows: &'a [&'a Window],
    column_name: &'a str,
) -> Option<&'a Expr> {
    windows
        .iter()
        .flat_map(|w| w.window_expr.iter())
        .find(|expr| expr.schema_name().to_string() == column_name)
}

/// Transforms all Column expressions in a sort expression into the actual expression from aggregation or projection if found.
/// This is required because if an ORDER BY expression is present in an Aggregate or Select, it is replaced
/// with a Column expression (e.g., "sum(catalog_returns.cr_net_loss)"). We need to transform it back to
/// the actual expression, such as sum("catalog_returns"."cr_net_loss").
pub(crate) fn unproject_sort_expr(
    mut sort_expr: SortExpr,
    agg: Option<&Aggregate>,
    windows: Option<&[&Window]>,
    input: &LogicalPlan,
) -> Result<SortExpr> {
    // When the *entire* sort key is a bare unqualified column reference that
    // maps to an explicitly aliased projection expression, the column name IS
    // the output-column alias — a valid top-level ORDER BY key in all dialects.
    // Return it as-is; inlining the full aliased expression (which may be a
    // complex window or arithmetic formula) is both unnecessary and harmful:
    // remote engines that re-unparse the SQL can produce dangling quoted
    // identifiers for inner aggregate/window references.
    //
    // Inlining IS still needed when the same alias appears *nested* inside a
    // larger sort expression (e.g. `CASE WHEN alias = 0 THEN ...`), because
    // PostgreSQL and similar dialects reject output-column aliases inside
    // expressions. That path is handled by the recursive `transform` below,
    // which is only reached when `sort_expr.expr` is not a bare column.
    if let Expr::Column(Column {
        relation: None,
        name,
        ..
    }) = &sort_expr.expr
        && let LogicalPlan::Projection(Projection { expr, schema, .. }) = input
        && let Some(idx) = schema.index_of_column_by_name(None, name)
        && let Some(Expr::Alias(_)) = expr.get(idx)
    {
        return Ok(sort_expr);
    }

    sort_expr.expr = sort_expr
        .expr
        .transform(|sub_expr| {
            match sub_expr {
                // Remove alias if present, because ORDER BY cannot use aliases
                Expr::Alias(alias) => Ok(Transformed::yes(*alias.expr)),
                // Qualified columns reference FROM relations directly; only
                // unqualified columns can name aggregate/projection outputs
                // that need unprojecting below.
                Expr::Column(Column {
                    relation: Some(_), ..
                }) => Ok(Transformed::no(sub_expr)),
                Expr::Column(col) => {
                    // In case of aggregation there could be columns containing aggregation functions we need to unproject
                    if let Some(agg) = agg
                        && agg.schema.is_column_from_schema(&col)
                    {
                        return Ok(Transformed::yes(unproject_agg_exprs(
                            Expr::Column(col),
                            agg,
                            None,
                        )?));
                    }
                    // When an expression in the `ORDER BY` contains an alias from the `SELECT`
                    // we need to transform it back to the actual expression so that it is
                    // valid SQL in all positions inside ORDER BY (PostgreSQL only allows bare
                    // output-column aliases as top-level sort keys, not inside larger expressions
                    // such as CASE WHEN).
                    //
                    // We do NOT re-inline when the underlying expression (after stripping aliases)
                    // is a plain Expr::Column (simple rename), an AggregateFunction, or a
                    // WindowFunction — those cases either don't need inlining or are handled
                    // separately by the aggregate/window unproject branches.
                    //
                    // When the inlined expression contains aggregate or window function output
                    // column references (e.g., `sum(ws_ext_sales_price) * 100 / window_result`),
                    // we apply best-effort unprojection so those references resolve to their
                    // actual function-call representations rather than emitting as quoted identifiers.
                    if let LogicalPlan::Projection(Projection { expr, schema, .. }) =
                        input
                        && let Ok(idx) = schema.index_of_column(&col)
                        && let Some(proj_expr) = expr.get(idx)
                    {
                        let unaliased = proj_expr.clone().unalias_nested().data;
                        if !matches!(
                            unaliased,
                            Expr::Column(_)
                                | Expr::AggregateFunction(_)
                                | Expr::WindowFunction(_)
                        ) {
                            // Resolve aggregate and window function output column
                            // references inside the inlined expression. Delegate to the
                            // same helpers the SELECT projection uses so nested
                            // references are fully unprojected — in particular a window
                            // whose argument is itself an aggregate output, e.g.
                            // `sum(sum(x)) OVER (...)`, where `unproject_agg_exprs`
                            // recurses into the substituted window expression. The
                            // previous inline transform did not, leaving the inner
                            // `sum(x)` as a dangling quoted identifier.
                            let resolved = match (agg, windows) {
                                (Some(agg), windows) => {
                                    unproject_agg_exprs(unaliased, agg, windows)?
                                }
                                (None, Some(windows)) => {
                                    unproject_window_exprs(unaliased, windows)?
                                }
                                (None, None) => unaliased,
                            };
                            return Ok(Transformed::yes(resolved));
                        }
                    }

                    Ok(Transformed::no(Expr::Column(col)))
                }
                _ => Ok(Transformed::no(sub_expr)),
            }
        })
        .map(|e| e.data)?;
    Ok(sort_expr)
}

/// What [`try_transform_to_simple_table_scan_with_filters`] peeled off a join input.
pub(crate) struct SimpleTableScan {
    /// The `TableScan` (optionally under a `SubqueryAlias`) with the filters and the
    /// `fetch` removed.
    pub plan: LogicalPlan,
    /// Every filter collected, from the `Filter` nodes and from the scan itself, in the
    /// order they were found.
    pub filters: Vec<Expr>,
    /// The subset of `filters` that came from the scan itself. The scan applies these
    /// *before* its `fetch`, while a `Filter` node above it applies afterwards — a
    /// distinction that only matters when there is a `fetch` to sit between them.
    pub scan_filters: Vec<Expr>,
    /// The scan's row limit.
    pub fetch: Option<usize>,
}

/// Iterates through the children of a [LogicalPlan] to find a TableScan node before encountering
/// a Projection or any unexpected node that indicates the presence of a Projection (SELECT) in the plan.
/// If a TableScan node is found, returns the TableScan node without filters, along with the collected
/// filters and the scan's `fetch` separately.
/// If the plan contains a Projection, returns None.
///
/// The returned plan carries neither the filters nor the `fetch`: both are the caller's to re-emit,
/// and a caller that ignores either one silently widens the scan.
///
/// Note: If a table alias is present, TableScan filters are rewritten to reference the alias.
///
/// LogicalPlan example:
///   Filter: ta.j1_id < 5
///     Alias:  ta
///       TableScan: j1, j1_id > 10, fetch=5
///
/// Will return LogicalPlan below:
///     Alias:  ta
///       TableScan: j1
/// And filters: [ta.j1_id < 5, ta.j1_id > 10], fetch: Some(5)
pub(crate) fn try_transform_to_simple_table_scan_with_filters(
    plan: &LogicalPlan,
) -> Result<Option<SimpleTableScan>> {
    let mut filters: IndexSet<Expr> = IndexSet::new();
    let mut plan_stack = vec![plan];
    let mut table_alias = None;

    while let Some(current_plan) = plan_stack.pop() {
        match current_plan {
            LogicalPlan::SubqueryAlias(alias) => {
                table_alias = Some(alias.alias.clone());
                plan_stack.push(alias.input.as_ref());
            }
            LogicalPlan::Filter(filter) => {
                if !filters.contains(&filter.predicate) {
                    filters.insert(filter.predicate.clone());
                }
                plan_stack.push(filter.input.as_ref());
            }
            LogicalPlan::TableScan(table_scan) => {
                let table_schema = table_scan.source.schema();
                let filter_schema = DFSchema::try_from_qualified_schema(
                    table_scan.table_name.clone(),
                    table_schema.as_ref(),
                )?;
                // optional rewriter if table has an alias
                let mut filter_alias_rewriter =
                    table_alias.as_ref().map(|alias_name| TableAliasRewriter {
                        table_schema: &filter_schema,
                        alias_name: alias_name.clone(),
                        rewrite_unqualified: true,
                    });

                // Rewrite already-collected Filter node predicates to use the
                // table alias so they can be properly deduplicated against the
                // rewritten TableScan filters below.
                if let Some(ref mut rewriter) = filter_alias_rewriter {
                    filters = filters
                        .into_iter()
                        .map(|expr| expr.rewrite(rewriter).data())
                        .collect::<Result<IndexSet<_>, _>>()?;
                }

                // rewrite filters to use table alias if present
                let table_scan_filters = table_scan
                    .filters
                    .iter()
                    .cloned()
                    .map(|expr| {
                        if let Some(ref mut rewriter) = filter_alias_rewriter {
                            expr.rewrite(rewriter).data()
                        } else {
                            Ok(expr)
                        }
                    })
                    .collect::<Result<Vec<_>, DataFusionError>>()?;

                let scan_filters = table_scan_filters.clone();
                for table_scan_filter in table_scan_filters {
                    if !filters.contains(&table_scan_filter) {
                        filters.insert(table_scan_filter);
                    }
                }

                let mut builder = LogicalPlanBuilder::scan(
                    table_scan.table_name.clone(),
                    Arc::clone(&table_scan.source),
                    table_scan.projection.clone(),
                )?;

                if let Some(alias) = table_alias.take() {
                    builder = builder.alias(alias)?;
                }

                let plan = builder.build()?;
                let filters = filters.into_iter().collect();

                return Ok(Some(SimpleTableScan {
                    plan,
                    filters,
                    scan_filters,
                    fetch: table_scan.fetch,
                }));
            }
            _ => {
                return Ok(None);
            }
        }
    }

    Ok(None)
}

/// Returns `true` if the expression contains a subquery (scalar, IN, or EXISTS).
pub(crate) fn expr_contains_subquery(expr: &Expr) -> bool {
    expr.exists(|e| {
        Ok(matches!(
            e,
            Expr::ScalarSubquery(_) | Expr::InSubquery(_) | Expr::Exists(_)
        ))
    })
    .unwrap_or(false)
}

/// Whether `expr` holds a subquery a scope would hide a relation from: the kinds
/// [`expr_contains_subquery`] looks for, and a set comparison (`= ANY`, `> ALL`),
/// whose body may correlate against the hidden relation just the same.
fn holds_subquery(expr: &Expr) -> bool {
    expr_contains_subquery(expr)
        || expr
            .exists(|e| Ok(matches!(e, Expr::SetComparison(_))))
            .unwrap_or(false)
}

/// Partitions filters into `(non_subquery, subquery)` based on whether
/// each filter contains a subquery expression.
pub(crate) fn partition_subquery_filters(filters: Vec<Expr>) -> (Vec<Expr>, Vec<Expr>) {
    filters
        .into_iter()
        .partition(|f| !expr_contains_subquery(f))
}

/// Converts a date_part function to SQL, tailoring it to the supported date field extraction style.
pub(crate) fn date_part_to_sql(
    unparser: &Unparser,
    style: DateFieldExtractStyle,
    date_part_args: &[Expr],
) -> Result<Option<ast::Expr>> {
    match (style, date_part_args.len()) {
        (DateFieldExtractStyle::Extract, 2) => {
            let date_expr = unparser.expr_to_sql_with_nesting(&date_part_args[1])?;
            if let Expr::Literal(ScalarValue::Utf8(Some(field)), _) = &date_part_args[0] {
                let field = match field.to_lowercase().as_str() {
                    "year" => ast::DateTimeField::Year,
                    "month" => ast::DateTimeField::Month,
                    "day" => ast::DateTimeField::Day,
                    "hour" => ast::DateTimeField::Hour,
                    "minute" => ast::DateTimeField::Minute,
                    "second" => ast::DateTimeField::Second,
                    _ => return Ok(None),
                };

                return Ok(Some(ast::Expr::Extract {
                    field,
                    expr: Box::new(date_expr),
                    syntax: ast::ExtractSyntax::From,
                }));
            }
        }
        (DateFieldExtractStyle::Strftime, 2) => {
            let column = unparser.expr_to_sql_with_nesting(&date_part_args[1])?;

            if let Expr::Literal(ScalarValue::Utf8(Some(field)), _) = &date_part_args[0] {
                let field = match field.to_lowercase().as_str() {
                    "year" => "%Y",
                    "month" => "%m",
                    "day" => "%d",
                    "hour" => "%H",
                    "minute" => "%M",
                    "second" => "%S",
                    _ => return Ok(None),
                };

                return Ok(Some(ast::Expr::Function(ast::Function {
                    name: ast::ObjectName::from(vec![ast::Ident {
                        value: "strftime".to_string(),
                        quote_style: None,
                        span: Span::empty(),
                    }]),
                    args: ast::FunctionArguments::List(ast::FunctionArgumentList {
                        duplicate_treatment: None,
                        args: vec![
                            ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(
                                ast::Expr::value(ast::Value::SingleQuotedString(
                                    field.to_string(),
                                )),
                            )),
                            ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(column)),
                        ],
                        clauses: vec![],
                    }),
                    filter: None,
                    null_treatment: None,
                    over: None,
                    within_group: vec![],
                    parameters: ast::FunctionArguments::None,
                    uses_odbc_syntax: false,
                })));
            }
        }
        (DateFieldExtractStyle::DatePart, _) => {
            return Ok(Some(
                unparser.scalar_function_to_sql("date_part", date_part_args)?,
            ));
        }
        _ => {}
    };

    Ok(None)
}

pub(crate) fn character_length_to_sql(
    unparser: &Unparser,
    style: CharacterLengthStyle,
    character_length_args: &[Expr],
) -> Result<Option<ast::Expr>> {
    let func_name = match style {
        CharacterLengthStyle::CharacterLength => "character_length",
        CharacterLengthStyle::Length => "length",
    };

    Ok(Some(unparser.scalar_function_to_sql(
        func_name,
        character_length_args,
    )?))
}

/// SQLite does not support timestamp/date scalars like `to_timestamp`, `from_unixtime`, `date_trunc`, etc.
/// This remaps `from_unixtime` to `datetime(expr, 'unixepoch')`, expecting the input to be in seconds.
/// It supports no other arguments, so if any are supplied it will return an error.
///
/// # Errors
///
/// - If the number of arguments is not 1 - the column or expression to convert.
/// - If the scalar function cannot be converted to SQL.
pub(crate) fn sqlite_from_unixtime_to_sql(
    unparser: &Unparser,
    from_unixtime_args: &[Expr],
) -> Result<Option<ast::Expr>> {
    assert_eq_or_internal_err!(
        from_unixtime_args.len(),
        1,
        "from_unixtime for SQLite expects 1 argument, found {}",
        from_unixtime_args.len()
    );

    Ok(Some(unparser.scalar_function_to_sql(
        "datetime",
        &[
            from_unixtime_args[0].clone(),
            Expr::Literal(ScalarValue::Utf8(Some("unixepoch".to_string())), None),
        ],
    )?))
}

/// SQLite does not support timestamp/date scalars like `to_timestamp`, `from_unixtime`, `date_trunc`, etc.
/// This uses the `strftime` function to format the timestamp as a string depending on the truncation unit.
///
/// # Errors
///
/// - If the number of arguments is not 2 - truncation unit and the column or expression to convert.
/// - If the scalar function cannot be converted to SQL.
pub(crate) fn sqlite_date_trunc_to_sql(
    unparser: &Unparser,
    date_trunc_args: &[Expr],
) -> Result<Option<ast::Expr>> {
    assert_eq_or_internal_err!(
        date_trunc_args.len(),
        2,
        "date_trunc for SQLite expects 2 arguments, found {}",
        date_trunc_args.len()
    );

    if let Expr::Literal(ScalarValue::Utf8(Some(unit)), _) = &date_trunc_args[0] {
        let format = match unit.to_lowercase().as_str() {
            "year" => "%Y",
            "month" => "%Y-%m",
            "day" => "%Y-%m-%d",
            "hour" => "%Y-%m-%d %H",
            "minute" => "%Y-%m-%d %H:%M",
            "second" => "%Y-%m-%d %H:%M:%S",
            _ => return Ok(None),
        };

        return Ok(Some(unparser.scalar_function_to_sql(
            "strftime",
            &[
                Expr::Literal(ScalarValue::Utf8(Some(format.to_string())), None),
                date_trunc_args[1].clone(),
            ],
        )?));
    }

    Ok(None)
}

/// The type an expression states about itself, without a schema.
///
/// Only a cast and a literal carry their own type; everything else answers
/// `None`, including a column whose type is known only to the schema.
pub(crate) fn provable_data_type(expr: &Expr) -> Option<DataType> {
    match expr {
        Expr::Alias(alias) => provable_data_type(&alias.expr),
        Expr::Cast(Cast { field, .. }) | Expr::TryCast(TryCast { field, .. }) => {
            Some(field.data_type().clone())
        }
        Expr::Literal(value, _) => Some(value.data_type()),
        // A function's return type follows from its arguments, so it is provable
        // whenever they are. Without this a call is opaque, and a rendering that
        // needs the type declines — which is how `ts >= date_trunc(...)` kept its
        // zone disagreement: the column resolved, the call did not, and a
        // comparison needs both sides to agree on one.
        // An operator's result type follows from its operands, the same way a
        // call's follows from its arguments. Without this, `date_trunc(...) -
        // INTERVAL '11 months'` is opaque even though the call inside it is not,
        // and a comparison against it is left alone.
        Expr::BinaryExpr(binary) => {
            let left = provable_data_type(&binary.left)?;
            let right = provable_data_type(&binary.right)?;
            BinaryTypeCoercer::new(&left, &binary.op, &right)
                .get_result_type()
                .ok()
        }
        Expr::ScalarFunction(function) => {
            let argument_types = function
                .args
                .iter()
                .map(provable_data_type)
                .collect::<Option<Vec<_>>>()?;
            // The arguments have to be coerced through the signature first. The
            // plan holds them as written — `date_trunc('month', current_date())`
            // passes a date where the signature declares a timestamp — and
            // asking for the return type of the uncoerced pair fails, which
            // would leave the call unreadable and its comparison uncoerced.
            let declared = argument_types
                .iter()
                .map(|data_type| {
                    Arc::new(arrow::datatypes::Field::new("f", data_type.clone(), true))
                })
                .collect::<Vec<_>>();
            let coerced = fields_with_udf(&declared, function.func.as_ref()).ok()?;
            // A function that reads a literal argument — a `date_trunc`
            // granularity, say — answers only through `return_field_from_args`,
            // and its `return_type` reports an internal error instead. Passing
            // the literals through is what makes the call's type readable, and
            // without it a comparison against the call is left uncoerced.
            let scalar_arguments = function
                .args
                .iter()
                .map(|argument| match argument {
                    Expr::Literal(value, _) => Some(value),
                    _ => None,
                })
                .collect::<Vec<_>>();
            function
                .func
                .return_field_from_args(ReturnFieldArgs {
                    arg_fields: &coerced,
                    scalar_arguments: &scalar_arguments,
                })
                .ok()
                .map(|field| field.data_type().clone())
        }
        _ => None,
    }
}

/// Wraps `arg` in BigQuery's `TIMESTAMP(...)`, which reads a civil date or
/// date-and-time as an instant in UTC — the same reading DataFusion gives a
/// tz-naive value.
fn bigquery_as_instant(arg: ast::Expr) -> ast::Expr {
    bigquery_call("TIMESTAMP", vec![arg])
}

/// Builds a BigQuery function call from already-unparsed arguments.
fn bigquery_call(name: &str, args: Vec<ast::Expr>) -> ast::Expr {
    ast::Expr::Function(ast::Function {
        name: ast::ObjectName::from(vec![ast::Ident {
            value: name.to_string(),
            quote_style: None,
            span: Span::empty(),
        }]),
        args: ast::FunctionArguments::List(ast::FunctionArgumentList {
            duplicate_treatment: None,
            args: args
                .into_iter()
                .map(|arg| ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(arg)))
                .collect(),
            clauses: vec![],
        }),
        filter: None,
        null_treatment: None,
        over: None,
        within_group: vec![],
        parameters: ast::FunctionArguments::None,
        uses_odbc_syntax: false,
    })
}

/// Converts DataFusion's `to_unixtime(expr)` — seconds since the epoch — to
/// BigQuery's `UNIX_SECONDS`.
///
/// `UNIX_SECONDS` takes only a `TIMESTAMP`; it refuses a `DATETIME` ("No matching
/// signature for function UNIX_SECONDS"), so a civil operand is read as an
/// instant in UTC first, which is how DataFusion reads a tz-naive timestamp and a
/// date.
///
/// Returns `Ok(None)` when the operand's type is not evident from the expression,
/// leaving the default rendering, because the right form depends on that type.
pub(crate) fn bigquery_to_unixtime_to_sql(
    unparser: &Unparser,
    args: &[Expr],
) -> Result<Option<ast::Expr>> {
    let [arg] = args else {
        return Ok(None);
    };

    let Some(data_type) = unparser.resolved_data_type(arg) else {
        return Ok(None);
    };

    let operand = unparser.expr_to_sql(arg)?;
    let instant = match data_type {
        DataType::Timestamp(_, Some(_)) => operand,
        DataType::Timestamp(_, None) | DataType::Date32 => bigquery_as_instant(operand),
        // A number is already seconds and a string needs parsing rules BigQuery
        // does not share; neither is a rename.
        _ => return Ok(None),
    };

    Ok(Some(bigquery_call("UNIX_SECONDS", vec![instant])))
}

/// Converts DataFusion's `to_timestamp(expr)` to BigQuery.
///
/// DataFusion reads an integer as seconds since the epoch and returns a tz-naive
/// timestamp. BigQuery has no `TIMESTAMP(int)` ("No matching signature for
/// function TIMESTAMP"); `TIMESTAMP_SECONDS` is the integer form, and its result
/// is an instant, so it is brought back to the civil type the plan declares.
///
/// Returns `Ok(None)` for any other operand type, including one that is not
/// evident from the expression.
pub(crate) fn bigquery_to_timestamp_to_sql(
    unparser: &Unparser,
    args: &[Expr],
) -> Result<Option<ast::Expr>> {
    let [arg] = args else {
        return Ok(None);
    };

    let Some(data_type) = unparser.resolved_data_type(arg) else {
        return Ok(None);
    };

    if !data_type.is_integer() {
        return Ok(None);
    }

    let seconds = unparser.expr_to_sql(arg)?;
    Ok(Some(bigquery_call(
        "DATETIME",
        vec![bigquery_call("TIMESTAMP_SECONDS", vec![seconds])],
    )))
}

/// Renders a percentile over a group for BigQuery, which has no aggregate
/// percentile of its own.
///
/// The group is ordered into an array and the two values the percentile falls
/// between are read off it:
///
/// ```text
/// idx = p * (n - 1)
/// lo  = a[FLOOR(idx)]
/// hi  = a[CEIL(idx)]
/// ```
///
/// A median is `(lo + hi) / 2`, which is exact for any group size — at an integer
/// `idx` both offsets address the same element, so the average is that element —
/// and keeps the input's own type, so a `NUMERIC` column keeps its precision
/// rather than going through a float. That matches DataFusion, which averages the
/// two middle values and declares the same decimal type it was given, coercing
/// only integers to float, which BigQuery's `/` does too.
///
/// Any other percentile has to interpolate between the two, which brings in a
/// fractional weight and so a float result.
///
/// `IGNORE NULLS` matches DataFusion, where a null takes no position.
///
/// One cost worth stating: `ARRAY_AGG` materialises and sorts each group, where
/// DataFusion's `approx_percentile_cont` keeps bounded state. A group large
/// enough to exceed BigQuery's array limits will fail rather than degrade — a
/// visible error, not a wrong number, which is the better failure of the two, but
/// it does mean this is not a bounded-memory rendering.
///
/// `percentile_arg` is the index of the argument carrying the percentile, or
/// `None` for a median. Returns `Ok(None)` when the arguments are not the
/// expected shape, so the caller falls back rather than emitting something
/// malformed.
pub(crate) fn bigquery_percentile_to_sql(
    unparser: &Unparser,
    args: &[Expr],
    percentile_arg: Option<usize>,
    distinct: bool,
) -> Result<Option<ast::Expr>> {
    let Some(value) = args.first() else {
        return Ok(None);
    };

    let percentile = match percentile_arg {
        None => None,
        Some(i) => match args.get(i) {
            // Only a constant percentile can be folded into the offsets; a
            // per-row one would need a different shape entirely.
            Some(literal @ Expr::Literal(scalar, _)) if !scalar.is_null() => {
                Some(unparser.expr_to_sql(literal)?)
            }
            _ => return Ok(None),
        },
    };

    let value_sql = unparser.expr_to_sql(value)?;
    let sorted = ast::Expr::Function(ast::Function {
        name: ast::ObjectName::from(vec![ast::Ident {
            value: "ARRAY_AGG".to_string(),
            quote_style: None,
            span: Span::empty(),
        }]),
        args: ast::FunctionArguments::List(ast::FunctionArgumentList {
            duplicate_treatment: distinct.then_some(ast::DuplicateTreatment::Distinct),
            args: vec![ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(
                value_sql.clone(),
            ))],
            clauses: vec![
                // Inside the parentheses, and before the ordering: BigQuery
                // takes both as argument clauses of ARRAY_AGG. A null takes no
                // position, which is how DataFusion reads it too.
                ast::FunctionArgumentClause::IgnoreOrRespectNulls(
                    ast::NullTreatment::IgnoreNulls,
                ),
                ast::FunctionArgumentClause::OrderBy(vec![ast::OrderByExpr {
                    expr: value_sql,
                    options: ast::OrderByOptions {
                        asc: None,
                        nulls_first: None,
                    },
                    with_fill: None,
                }]),
            ],
        }),
        null_treatment: None,
        filter: None,
        over: None,
        within_group: vec![],
        parameters: ast::FunctionArguments::None,
        uses_odbc_syntax: false,
    });

    // idx = p * (ARRAY_LENGTH(sorted) - 1), the 0-based position the percentile
    // falls at.
    let index = binary(
        percentile.clone().unwrap_or_else(|| number("0.5")),
        ast::BinaryOperator::Multiply,
        nest(binary(
            bigquery_call("ARRAY_LENGTH", vec![sorted.clone()]),
            ast::BinaryOperator::Minus,
            number("1"),
        )),
    );

    // The two elements it falls between. At an integer index both address the
    // same element, so the interpolation below degenerates to that element.
    let at = |round: &str| ast::Expr::CompoundFieldAccess {
        root: Box::new(sorted.clone()),
        access_chain: vec![ast::AccessExpr::Subscript(ast::Subscript::Index {
            index: bigquery_call(
                "OFFSET",
                vec![cast_to(
                    bigquery_call(round, vec![index.clone()]),
                    ast::DataType::Int64,
                )],
            ),
        })],
    };
    let (low, high) = (at("FLOOR"), at("CEIL"));

    let rendered = if percentile.is_none() {
        // A median needs no weight, so the input's own type survives.
        let mean = binary(
            nest(binary(nest(low), ast::BinaryOperator::Plus, nest(high))),
            ast::BinaryOperator::Divide,
            number("2"),
        );
        // DataFusion's median over a decimal averages the two middle values as
        // scaled integers, so the result is truncated to the input's own scale:
        // the median of 1 and 2 at scale 0 is 1, not 1.5. BigQuery's `/` keeps
        // the extra digits, so they are truncated off to match.
        match unparser
            .resolved_data_type(value)
            .as_ref()
            .and_then(decimal_scale)
        {
            Some(scale) => bigquery_call("TRUNC", vec![mean, number(&scale.to_string())]),
            None => mean,
        }
    } else {
        // low + (high - low) * (idx - FLOOR(idx))
        let float = |expr| cast_to(expr, ast::DataType::Float64);
        binary(
            float(low.clone()),
            ast::BinaryOperator::Plus,
            nest(binary(
                nest(binary(float(high), ast::BinaryOperator::Minus, float(low))),
                ast::BinaryOperator::Multiply,
                nest(binary(
                    index.clone(),
                    ast::BinaryOperator::Minus,
                    bigquery_call("FLOOR", vec![index]),
                )),
            )),
        )
    };

    Ok(Some(nest(rendered)))
}

/// The scale of a decimal type, when it is one and the scale is not negative.
///
/// A negative scale stores a value coarser than one unit, which no BigQuery
/// numeric type has, so there is nothing to truncate to.
fn decimal_scale(data_type: &DataType) -> Option<i8> {
    match data_type {
        DataType::Decimal32(_, scale)
        | DataType::Decimal64(_, scale)
        | DataType::Decimal128(_, scale)
        | DataType::Decimal256(_, scale) => (*scale >= 0).then_some(*scale),
        _ => None,
    }
}

/// `lhs op rhs`.
fn binary(lhs: ast::Expr, op: ast::BinaryOperator, rhs: ast::Expr) -> ast::Expr {
    ast::Expr::BinaryOp {
        left: Box::new(lhs),
        op,
        right: Box::new(rhs),
    }
}

/// `(expr)`, so composed arithmetic keeps the grouping it was built with.
fn nest(expr: ast::Expr) -> ast::Expr {
    ast::Expr::Nested(Box::new(expr))
}

/// An unquoted numeric literal.
fn number(value: &str) -> ast::Expr {
    ast::Expr::Value(ast::Value::Number(value.to_string(), false).into())
}

/// `CAST(expr AS data_type)`.
fn cast_to(expr: ast::Expr, data_type: ast::DataType) -> ast::Expr {
    ast::Expr::Cast {
        kind: ast::CastKind::Cast,
        expr: Box::new(expr),
        data_type,
        format: None,
        array: false,
    }
}

/// Re-emits a scalar function under the name BigQuery spells it, with the
/// arguments unchanged.
///
/// Only for functions whose BigQuery counterpart takes the same arguments in the
/// same order and means the same thing, so the rename is the whole translation.
/// A function whose BigQuery form depends on its argument *types* cannot be
/// handled here, because those types are not available at unparse time.
pub(crate) fn bigquery_renamed_scalar_fn(
    unparser: &Unparser,
    bigquery_name: &str,
    args: &[Expr],
) -> Result<Option<ast::Expr>> {
    let args = args
        .iter()
        .map(|arg| {
            Ok(ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(
                unparser.expr_to_sql(arg)?,
            )))
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(Some(ast::Expr::Function(ast::Function {
        name: ast::ObjectName::from(vec![ast::Ident {
            value: bigquery_name.to_string(),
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
    })))
}

/// Converts DataFusion's `date_trunc(granularity, expr)` to BigQuery's
/// `TIMESTAMP_TRUNC(expr, GRANULARITY)`.
///
/// BigQuery's truncation function differs from DataFusion's in three ways, all
/// of which this rewrite handles:
/// 1. **Argument order is reversed** — the value comes first, the granularity
///    second (`TIMESTAMP_TRUNC(ts, MONTH)` vs `date_trunc('month', ts)`).
/// 2. **The granularity is a bare keyword**, not a quoted string literal
///    (`MONTH`, not `'month'`), so it is emitted as an unquoted identifier.
/// 3. The function name is type-specific. We always emit `TIMESTAMP_TRUNC`,
///    which is correct for the common case of a `Timestamp` (with timezone)
///    input. DataFusion's `date_trunc` also accepts `Timestamp` *without* a
///    timezone, `Date32`, and `Time32`/`Time64`, which in BigQuery have
///    `DATETIME_TRUNC`, `DATE_TRUNC` and `TIME_TRUNC` of their own. All of them
///    are still rendered as `TIMESTAMP_TRUNC`, which BigQuery accepts over a
///    `DATETIME` and returns a `DATETIME` for, so the common cases hold. The
///    operand's type is now reachable through [`Unparser::resolved_data_type`]
///    whenever plan unparsing supplied a schema, so dispatching properly here is
///    possible; it is left alone because no reported statement needs it.
///
/// Returns `Ok(None)` (falling back to default unparsing) when the arguments
/// don't match the expected shape or the granularity is not one BigQuery
/// supports, so the caller can decide how to proceed.
pub(crate) fn bigquery_date_trunc_to_sql(
    unparser: &Unparser,
    date_trunc_args: &[Expr],
) -> Result<Option<ast::Expr>> {
    // Fall back to default unparsing rather than erroring if the shape is
    // unexpected; date_trunc is documented as taking exactly 2 arguments.
    if date_trunc_args.len() != 2 {
        return Ok(None);
    }

    let Expr::Literal(ScalarValue::Utf8(Some(granularity)), _) = &date_trunc_args[0]
    else {
        return Ok(None);
    };

    // Map DataFusion granularities to BigQuery `TIMESTAMP_TRUNC` date parts.
    // https://cloud.google.com/bigquery/docs/reference/standard-sql/timestamp_functions#timestamp_trunc
    let part = match granularity.to_lowercase().as_str() {
        "year" => "YEAR",
        "quarter" => "QUARTER",
        "month" => "MONTH",
        // DataFusion truncates weeks to Monday; BigQuery's bare `WEEK` is
        // Sunday-based, so use `ISOWEEK`, which truncates to Monday.
        "week" => "ISOWEEK",
        "day" => "DAY",
        "hour" => "HOUR",
        "minute" => "MINUTE",
        "second" => "SECOND",
        "millisecond" => "MILLISECOND",
        "microsecond" => "MICROSECOND",
        _ => return Ok(None),
    };

    let value_expr = unparser.expr_to_sql(&date_trunc_args[1])?;

    Ok(Some(ast::Expr::Function(ast::Function {
        name: ast::ObjectName::from(vec![ast::Ident {
            value: "TIMESTAMP_TRUNC".to_string(),
            quote_style: None,
            span: Span::empty(),
        }]),
        args: ast::FunctionArguments::List(ast::FunctionArgumentList {
            duplicate_treatment: None,
            args: vec![
                ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(value_expr)),
                // The date part must be an unquoted keyword, not a string literal.
                ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(
                    ast::Expr::Identifier(ast::Ident {
                        value: part.to_string(),
                        quote_style: None,
                        span: Span::empty(),
                    }),
                )),
            ],
            clauses: vec![],
        }),
        filter: None,
        null_treatment: None,
        over: None,
        within_group: vec![],
        parameters: ast::FunctionArguments::None,
        uses_odbc_syntax: false,
    })))
}

/// Renders `array_element` for BigQuery.
///
/// DataFusion's `array_element` is 1-based, counts from the end for a negative
/// index, and yields NULL for an index outside the array. BigQuery's bare
/// subscript is 0-based, and its `ORDINAL` raises on a miss rather than yielding
/// NULL, so `SAFE_ORDINAL` is the form that agrees on every non-negative index.
///
/// BigQuery has no end-relative subscript, so an index that is not a
/// non-negative integer literal is refused: a bare subscript would read the
/// neighbouring element instead, and returning wrong rows is worse than
/// declining to render.
pub(crate) fn bigquery_array_element_to_sql(
    unparser: &Unparser,
    args: &[Expr],
) -> Result<Option<ast::Expr>> {
    let [array, index] = args else {
        return Ok(None);
    };

    let non_negative = match index {
        Expr::Literal(value, _) if value.data_type().is_integer() => matches!(
            value.cast_to(&DataType::Int64),
            Ok(ScalarValue::Int64(Some(index))) if index >= 0
        ),
        _ => false,
    };
    if !non_negative {
        return not_impl_err!(
            "BigQuery has no end-relative array subscript, so array_element needs a non-negative integer index"
        );
    }

    let array = unparser.expr_to_sql(array)?;
    let index = unparser.expr_to_sql(index)?;

    Ok(Some(ast::Expr::CompoundFieldAccess {
        root: Box::new(array),
        access_chain: vec![ast::AccessExpr::Subscript(ast::Subscript::Index {
            index: bigquery_call("SAFE_ORDINAL", vec![index]),
        })],
    }))
}

/// Parses text into a BigQuery timestamp, as a cast cannot.
///
/// `CAST(text AS DATETIME)` refuses any string carrying a `Z` or a UTC offset —
/// the very strings `CAST(text AS TIMESTAMP)` accepts — so a civil target has to
/// parse as an instant first and then take the civil value. Measured on
/// BigQuery: `'2026-09-02T04:53:18.789421+00:00'` casts to `TIMESTAMP` and not to
/// `DATETIME`, and `DATETIME(TIMESTAMP(x))` yields `2026-09-02 04:53:18.789421`.
///
/// Sub-second digits past six are dropped first, because neither cast takes them
/// and a BigQuery timestamp cannot hold them: `'…04.390436170Z'` fails both casts
/// outright. DataFusion reads nanoseconds here, so this narrows the value to what
/// the engine can represent rather than failing the statement.
pub(crate) fn bigquery_string_to_timestamp_to_sql(
    value: ast::Expr,
    instant: bool,
) -> ast::Expr {
    let microseconds = bigquery_call(
        "REGEXP_REPLACE",
        vec![value, raw_string(r"(\.\d{6})\d+"), raw_string(r"\1")],
    );
    let parsed = bigquery_call("TIMESTAMP", vec![microseconds]);
    if instant {
        parsed
    } else {
        bigquery_call("DATETIME", vec![parsed])
    }
}

/// Reads a string as a `DATE` for BigQuery, whose own `DATE` cast takes only a
/// bare `YYYY-MM-DD`.
///
/// Parses to an instant first and then narrows, because that is the cast which
/// accepts the zoned and space-separated forms. Measured, every form the plain
/// cast refuses is read correctly this way and agrees with DataFusion, including
/// an offset: `'2026-01-15T02:30:00+05:00'` is `2026-01-14` on both sides, since
/// the instant is resolved to UTC before the date is taken. A bare
/// `'2026-01-15'` is unchanged by the round trip.
pub(crate) fn bigquery_string_to_date_to_sql(value: ast::Expr) -> ast::Expr {
    ast::Expr::Cast {
        kind: ast::CastKind::Cast,
        expr: Box::new(bigquery_string_to_timestamp_to_sql(value, true)),
        data_type: ast::DataType::Date,
        array: false,
        format: None,
    }
}

/// A `R'...'` literal, so a regex's backslashes reach the engine unescaped.
fn raw_string(value: &str) -> ast::Expr {
    ast::Expr::Value(ast::Value::SingleQuotedRawStringLiteral(value.to_string()).into())
}

/// Whether an aggregate's `FILTER` can be moved inside it as
/// `CASE WHEN p THEN arg END` without changing the result.
///
/// The rewriting is exact only for an aggregate with **both** properties, and
/// this list encodes both:
///
/// * it **skips null inputs**, so the null the `CASE` yields for a rejected row
///   drops out instead of becoming part of the answer;
/// * it **ignores input order**, so the `ORDER BY` the rewriting cannot carry
///   can be dropped. Measured over `[3,1,2]`: `sum`, `avg`, `count`, `min` and
///   `max` return the same value with `ORDER BY` ascending, descending or
///   absent, where `array_agg` returns `[1,2,3]` against `[3,2,1]`. The bitwise
///   three were measured the same way over `[3, NULL, 1]` — they skip the null
///   and are order-independent by construction — and BigQuery spells them
///   `BIT_AND`/`BIT_OR`/`BIT_XOR`, so they federate under their own names.
///   `bool_and`/`bool_or` deliberately are *not* listed: BigQuery has no
///   function of either name (it spells them `LOGICAL_AND`/`LOGICAL_OR`), so
///   they never federate successfully whatever this returns.
///
/// An **allowlist**, not a blocklist, and deliberately: nothing on
/// `AggregateUDF` reports either property. `order_sensitivity` looks like the
/// oracle for the second and is not — it returns `HardRequirement` unless a UDF
/// overrides it, and `count` and `avg` do not override it despite ignoring order
/// entirely. So a blocklist would be wrong by default for every user-defined
/// aggregate, in the direction that changes results; an aggregate this does not
/// name declines instead.
///
/// Measured on BigQuery over `[1,2,3]` with `x > 1`: `COUNTIF` and
/// `COUNT(CASE …)` both give 2, and `SUM(CASE …)` gives 5.
///
/// `array_agg` is the instructive exclusion. It keeps nulls, so the `CASE`
/// yields an element for every *rejected* row — and BigQuery refuses to build an
/// array holding a null at all ("Array cannot have a null element"). The
/// rewriting therefore fails for any filter that actually filters, where
/// DataFusion answers `[2, 3]`. Declining leaves it for the local engine.
pub(crate) fn filter_rewrite_is_exact(func_name: &str) -> bool {
    [
        "count", "sum", "min", "max", "avg", "bit_and", "bit_or", "bit_xor",
    ]
    .iter()
    .any(|exact| func_name.eq_ignore_ascii_case(exact))
}

/// Renders an aggregate's `FILTER (WHERE ...)` for BigQuery, which has no such
/// clause and rejects the statement outright.
///
/// The predicate moves inside the aggregate, for the aggregates where doing so
/// is exact. `COUNT(*)` and `COUNT(<non-null literal>)` become `COUNTIF(p)`;
/// everything else takes `CASE WHEN p THEN arg END`, which reads the same
/// because the `CASE` yields a null for each rejected row and these aggregates
/// skip nulls. Measured on BigQuery over `[1,2,3]` with `x > 1`: `COUNTIF` and
/// `COUNT(CASE …)` both give 2, and `SUM(CASE …)` gives 5.
///
/// Declines:
///
/// * any aggregate [`filter_rewrite_is_exact`] does not name — an allowlist, so
///   an aggregate that keeps nulls is declined without having to be listed.
///   `array_agg` is the instructive one: the `CASE` gives it an element for
///   every *rejected* row, and BigQuery refuses to build an array holding a null
///   at all ("Array cannot have a null element", measured), so the rewrite fails
///   for any filter that actually filters — where DataFusion answers `[2, 3]`.
/// * a multi-argument aggregate, where which argument the predicate should guard
///   is not obvious and guessing would compute over the wrong rows.
///
/// Note what a decline costs and who pays it. A federated statement has no
/// local-execution fallback, so on its own a decline fails the query rather than
/// running it elsewhere — it converts a wrong answer into a loud one. What makes
/// these cases actually *work* is the federation layer refusing the same shapes,
/// so they evaluate locally; the two have to name the same set.
pub(crate) fn bigquery_filtered_aggregate_to_sql(
    unparser: &Unparser,
    func_name: &str,
    args: &[Expr],
    distinct: bool,
    predicate: &Expr,
) -> Result<Option<ast::Expr>> {
    if !filter_rewrite_is_exact(func_name) {
        return Ok(None);
    }

    let condition = unparser.expr_to_sql(predicate)?;

    // `COUNT(*)` counts rows, so the predicate is the whole of it. `COUNT(1)`
    // counts them too, but `COUNT(NULL)` counts nothing at all — measured on
    // BigQuery, it is 0 where `COUNTIF` over the same rows is 2 — so only a
    // non-null literal stands in for `*`.
    //
    // The wildcard arm is belt-and-braces: `AggregateFunctionPlanner` rewrites
    // `count(*)` and `count()` into `count(1)` before a SQL-planned statement
    // reaches here, so a plan built by the planner never carries it. A plan
    // assembled directly still can, and the generic path below would render it
    // `COUNT(CASE WHEN p THEN * END)`, which is not valid SQL anywhere.
    #[expect(deprecated, reason = "Expr::Wildcard is still constructible")]
    let counts_rows = func_name.eq_ignore_ascii_case("count")
        && (args.is_empty()
            || matches!(args, [Expr::Wildcard { .. }])
            || matches!(args, [Expr::Literal(value, _)] if !value.is_null()));
    if counts_rows && !distinct {
        return Ok(Some(bigquery_call("COUNTIF", vec![condition])));
    }

    let [value] = args else {
        return Ok(None);
    };
    let guarded = ast::Expr::Case {
        case_token: AttachedToken::empty(),
        end_token: AttachedToken::empty(),
        operand: None,
        conditions: vec![ast::CaseWhen {
            condition,
            result: unparser.expr_to_sql(value)?,
        }],
        else_result: None,
    };

    Ok(Some(ast::Expr::Function(ast::Function {
        name: ast::ObjectName::from(vec![ast::Ident {
            value: func_name.to_string(),
            quote_style: None,
            span: Span::empty(),
        }]),
        args: ast::FunctionArguments::List(ast::FunctionArgumentList {
            duplicate_treatment: distinct.then_some(ast::DuplicateTreatment::Distinct),
            args: vec![ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(
                guarded,
            ))],
            clauses: vec![],
        }),
        filter: None,
        null_treatment: None,
        over: None,
        within_group: vec![],
        parameters: ast::FunctionArguments::None,
        uses_odbc_syntax: false,
    })))
}
