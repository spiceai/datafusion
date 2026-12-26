// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use super::{
    StatementNames, Unparser, array_origin,
    ast::{
        BuilderError, DERIVED_DISTINCT_ALIAS, DERIVED_LIMIT_ALIAS,
        DERIVED_PROJECTION_ALIAS, DERIVED_SORT_ALIAS, DERIVED_TABLE_ALIASES,
        DERIVED_UNION_ALIAS, DERIVED_UNION_INPUT_ALIAS, DERIVED_UNNEST_ALIAS,
        DERIVED_UNNEST_ROWS_ALIAS, DERIVED_WINDOW_INPUT_ALIAS, DerivedRelationBuilder,
        FIRST_ALIAS_COUNTER, QueryBuilder, RelationBuilder, SelectBuilder,
        TableRelationBuilder, TableWithJoinsBuilder, is_numbered_alias,
        renumbered_derived_table_alias,
    },
    replan,
    rewrite::{
        TableAliasRewriter, inject_column_aliases_into_subquery, normalize_union_schema,
        remove_dangling_qualifier, requalify_column_onto_derived_table,
        rewrite_plan_for_sort_on_non_projected_fields,
        subquery_alias_inner_query_and_columns,
    },
    utils::{
        EnclosedRelations, aggregate_outputs_can_be_scoped, distinct_sort_key_refusal,
        enclosed_qualifiers, expr_contains_subquery, filter_stack,
        filters_scope_their_projection, find_agg_node_within_select,
        find_unnest_node_within_select, find_window_nodes_within_select,
        hoist_unfetched_sort_above_filters, name_derived_scope_outputs,
        name_scope_outputs, output_is_repeatable, partition_subquery_filters,
        predicate_reads_unrepeatable_output, projection_below_filters,
        scope_filters_over_projection, scope_sort_keys, scope_sort_over_distinct,
        scope_sort_over_projection, select_list_wraps_a_grouping_expr,
        sort_keys_scope_their_distinct, sort_keys_scope_their_projection,
        stacked_filters_read_unrepeatable_output,
        try_transform_to_simple_table_scan_with_filters, unclaimed_aggregate_refusal,
        unproject_projection_exprs, unproject_sort_expr, unproject_unnest_expr,
        unproject_unnest_expr_as_flatten_value, unproject_window_exprs,
        unrepeatable_output_refusal, unrepeatable_sort_key_refusal,
    },
};
use crate::unparser::extension_unparser::{
    UnparseToStatementResult, UnparseWithinStatementResult,
};
use crate::unparser::utils::{find_unnest_node_until_relation, unproject_agg_exprs};
use crate::unparser::{
    ast::FlattenRelationBuilder, ast::UnnestRelationBuilder, rewrite::rewrite_qualify,
};
use crate::utils::UNNEST_PLACEHOLDER;
use arrow::datatypes::SchemaRef;
use datafusion_common::{
    Column, DFSchema, DataFusionError, NullEquality, Result, ScalarValue, TableReference,
    assert_or_internal_err, internal_datafusion_err, internal_err, not_impl_err,
    tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion},
    utils::combine_limit,
};
use datafusion_expr::expr::{Cast, OUTER_REFERENCE_COLUMN_PREFIX, UNNEST_COLUMN_PREFIX};
use datafusion_expr::{
    Aggregate, AsOfJoin, BinaryExpr, Distinct, Expr, FetchType, Join, JoinConstraint,
    JoinType, LogicalPlan, LogicalPlanBuilder, Operator, Projection, SkipType, Sort,
    SortExpr, Subquery, SubqueryAlias, TableScan, Unnest, UserDefinedLogicalNode, Window,
    expr::Alias, utils::split_conjunction,
};
use sqlparser::ast::helpers::attached_token::AttachedToken;
use sqlparser::ast::{self, Ident, OrderByKind, SetExpr, TableAliasColumnDef};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    vec,
};

/// Convert a DataFusion [`LogicalPlan`] to [`ast::Statement`]
///
/// This function is the opposite of [`SqlToRel::sql_statement_to_plan`] and can
/// be used to, among other things, to convert `LogicalPlan`s to SQL strings.
///
/// # Errors
///
/// This function returns an error if the plan cannot be converted to SQL.
///
/// # See Also
///
/// * [`expr_to_sql`] for converting [`Expr`], a single expression to SQL
///
/// # Example
/// ```
/// use arrow::datatypes::{DataType, Field, Schema};
/// use datafusion_expr::{col, logical_plan::table_scan};
/// use datafusion_sql::unparser::plan_to_sql;
/// let schema = Schema::new(vec![
///     Field::new("id", DataType::Utf8, false),
///     Field::new("value", DataType::Utf8, false),
/// ]);
/// // Scan 'table' and select columns 'id' and 'value'
/// let plan = table_scan(Some("table"), &schema, None)
///     .unwrap()
///     .project(vec![col("id"), col("value")])
///     .unwrap()
///     .build()
///     .unwrap();
/// // convert to AST
/// let sql = plan_to_sql(&plan).unwrap();
/// // use the Display impl to convert to SQL text
/// assert_eq!(
///     sql.to_string(),
///     "SELECT \"table\".id, \"table\".\"value\" FROM \"table\""
/// )
/// ```
///
/// [`SqlToRel::sql_statement_to_plan`]: crate::planner::SqlToRel::sql_statement_to_plan
/// [`expr_to_sql`]: crate::unparser::expr_to_sql
pub fn plan_to_sql(plan: &LogicalPlan) -> Result<ast::Statement> {
    let unparser = Unparser::default();
    unparser.plan_to_sql(plan)
}

/// `have` extended with the fields of `add` it does not already carry.
///
/// `None` when the two disagree about a field's type under one name, which makes
/// a reference to it ambiguous.
fn merged_without_conflict(have: &DFSchema, add: &DFSchema) -> Option<DFSchema> {
    let mut merged = have.clone();
    for (qualifier, field) in add.iter() {
        match have.field_with_name(qualifier, field.name()) {
            Ok(existing) if existing.data_type() == field.data_type() => {}
            Ok(_) => return None,
            Err(_) => {
                let addition = DFSchema::new_with_metadata(
                    vec![(qualifier.cloned(), Arc::clone(field))],
                    HashMap::new(),
                )
                .ok()?;
                merged = merged.join(&addition).ok()?;
            }
        }
    }
    Some(merged)
}

/// The fields a node's own expressions resolve against: everything its inputs
/// expose, which for a join is both sides.
///
/// `None` when the inputs' fields will not combine, such as two branches that both
/// expose the same unqualified name. A leaf carries its expressions itself — a
/// scan's pushed-down filters — so its own schema is the right one.
fn expression_schema(plan: &LogicalPlan) -> Option<DFSchema> {
    let inputs = plan.inputs();
    if inputs.is_empty() {
        // A scan's pushed-down filters may name columns its projection leaves
        // out, so the source's own schema is the scope, not the projected one.
        if let LogicalPlan::TableScan(scan) = plan {
            return DFSchema::try_from_qualified_schema(
                scan.table_name.clone(),
                &scan.source.schema(),
            )
            .ok();
        }
        return Some(plan.schema().as_ref().clone());
    }

    let mut schema = DFSchema::empty();
    for input in &inputs {
        schema = schema.join(input.schema()).ok()?;
    }

    // An expression unparsed here may have been unprojected from a node below —
    // a select item is substituted back into the aggregate or window expression
    // that produced it — and then it references that node's input rather than
    // this one's. Those nodes flatten into the same `SELECT`, so their inputs are
    // in scope for the expressions that end up in it.
    // Start one level down: this node's inputs are already joined above, and
    // re-joining them would collide with themselves.
    let mut below: &LogicalPlan = *inputs.first()?;
    loop {
        if !matches!(
            below,
            LogicalPlan::Projection(_)
                | LogicalPlan::Aggregate(_)
                | LogicalPlan::Window(_)
                | LogicalPlan::Filter(_)
                | LogicalPlan::Sort(_)
                | LogicalPlan::Limit(_)
                | LogicalPlan::Distinct(_)
        ) {
            break;
        }
        let below_inputs = below.inputs();
        let Some(input) = below_inputs.first() else {
            break;
        };
        // A name repeats across levels for the ordinary reason — a grouping key
        // is in both an aggregate's output and its input — and that is the same
        // column, so it can be skipped. A repeat carrying a *different* type is
        // a real ambiguity, and guessing which one a reference means is worse
        // than declining, so the walk stops there.
        match merged_without_conflict(&schema, input.schema()) {
            Some(merged) => schema = merged,
            None => break,
        }
        below = input;
    }

    Some(schema)
}

/// Whether any expression in `plan` reads a column from an enclosing query.
///
/// `Expr::OuterReferenceColumn` is how a correlated reference reaches the plan,
/// and it is only meaningful in the scope that supplies the row.
fn plan_reads_an_outer_row(plan: &LogicalPlan) -> Result<bool> {
    let mut correlated = false;
    plan.apply_with_subqueries(|node| {
        node.apply_expressions(|expr| {
            expr.apply(|expr| {
                if matches!(expr, Expr::OuterReferenceColumn(..)) {
                    correlated = true;
                    return Ok(TreeNodeRecursion::Stop);
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })?;
        Ok(if correlated {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    })?;
    Ok(correlated)
}

/// Whether `plan` holds the definition of a recursive CTE called `name`.
fn subtree_defines_recursive_cte(plan: &LogicalPlan, name: &str) -> bool {
    let mut found = false;
    let _ = plan.apply_with_subqueries(|node| {
        if let LogicalPlan::RecursiveQuery(recursive) = node
            && recursive.name == name
        {
            found = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found
}

/// The relation names `plan` binds that a CTE called `hoisted` would capture.
///
/// The invariant, stated once because three earlier versions each lost half of
/// it: **every name the statement binds anywhere is capturable, except the
/// hoisted CTE's own.**
///
/// So the walk covers the whole statement — including relations held in an
/// *expression*, which is where a scalar, `IN`, `EXISTS` or set-comparison
/// subquery keeps its plan — and prunes exactly one thing: the subtree of the
/// `RecursiveQuery` called `hoisted`. That subtree holds the CTE's own work-table
/// scan, which carries its name and is not a competing relation.
///
/// Pruning is per-CTE rather than global, which is what makes both directions
/// work. Checking `g` prunes `g`'s own definition, so its work table does not
/// look like a collision with itself. Checking `h` does *not* prune `g`, so a
/// physical `h` read inside `g`'s terms is still seen — hoisting `h` over it
/// would rebind that table.
fn relations_capturable_by(plan: &LogicalPlan, hoisted: &str) -> Result<HashSet<String>> {
    let mut bound = HashSet::new();
    plan.apply_with_subqueries(|node| {
        match node {
            LogicalPlan::RecursiveQuery(recursive) if recursive.name == hoisted => {
                return Ok(TreeNodeRecursion::Jump);
            }
            LogicalPlan::TableScan(scan) => {
                bound.insert(scan.table_name.table().to_string());
            }
            // An alias through which the subtree references its own CTE does
            // not introduce a competing relation name.
            LogicalPlan::SubqueryAlias(alias)
                if !subtree_defines_recursive_cte(node, alias.alias.table()) =>
            {
                bound.insert(alias.alias.table().to_string());
            }
            _ => {}
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(bound)
}

/// Names a `SELECT` can qualify a column with through `relation`, one of its
/// joined relations.
///
/// An unaliased nested join (`a JOIN (b JOIN c ON …) ON …`) does not hide the
/// relations inside it, so their names stay in scope. An `UNNEST(…) AS u` or a
/// `LATERAL FLATTEN(…) AS u` is in scope by its alias like a derived table.
#[cfg_attr(feature = "recursive_protection", recursive::recursive)]
fn collect_relation_idents(relation: &ast::TableFactor, idents: &mut Vec<String>) {
    match relation {
        ast::TableFactor::Table { alias, name, .. } => {
            if let Some(alias) = alias {
                idents.push(alias.name.to_string());
            } else {
                collect_table_name_idents(name, idents);
            }
        }
        ast::TableFactor::Derived {
            alias: Some(alias), ..
        }
        | ast::TableFactor::NestedJoin {
            alias: Some(alias), ..
        }
        | ast::TableFactor::UNNEST {
            alias: Some(alias), ..
        }
        | ast::TableFactor::Function {
            alias: Some(alias), ..
        } => {
            idents.push(alias.name.to_string());
        }
        ast::TableFactor::NestedJoin {
            table_with_joins,
            alias: None,
        } => {
            collect_relation_idents(&table_with_joins.relation, idents);
            for join in &table_with_joins.joins {
                collect_relation_idents(&join.relation, idents);
            }
        }
        _ => {}
    }
}

/// The relations a stretch of a `SELECT`'s `FROM` introduces, in `FROM` order.
#[derive(Default)]
struct FromRelations {
    /// The qualifier each relation answers to in a `q.*`, or `None` for one
    /// with no name a qualifier can use (a derived table with no alias, say).
    qualifiers: Vec<Option<ast::ObjectName>>,
    /// Whether a join among them merges the columns it joins on (`USING`,
    /// `NATURAL`), which a bare `*` then reads once.
    merges_columns: bool,
}

/// Whether `item` is an unqualified `*`: the select-list wildcard, or the
/// expression item an `Expr::Wildcard` listed by a projection renders as.
fn is_unqualified_wildcard(item: &ast::SelectItem) -> bool {
    matches!(
        item,
        ast::SelectItem::Wildcard(_)
            | ast::SelectItem::UnnamedExpr(ast::Expr::Wildcard(_))
    )
}

/// The qualifier of a `q.*` item, in either of the forms
/// [`is_unqualified_wildcard`] names.
fn qualified_wildcard_name(item: &ast::SelectItem) -> Option<&ast::ObjectName> {
    match item {
        ast::SelectItem::QualifiedWildcard(
            ast::SelectItemQualifiedWildcardKind::ObjectName(name),
            _,
        )
        | ast::SelectItem::UnnamedExpr(ast::Expr::QualifiedWildcard(name, _)) => {
            Some(name)
        }
        _ => None,
    }
}

/// Whether a join merges the columns it joins on, which a bare `*` then reads
/// once where the plan keeps one per input.
fn join_merges_columns(operator: &ast::JoinOperator) -> bool {
    use ast::JoinOperator as Op;
    let constraint = match operator {
        Op::Join(c)
        | Op::Inner(c)
        | Op::Left(c)
        | Op::LeftOuter(c)
        | Op::Right(c)
        | Op::RightOuter(c)
        | Op::FullOuter(c)
        | Op::CrossJoin(c)
        | Op::Semi(c)
        | Op::LeftSemi(c)
        | Op::RightSemi(c)
        | Op::Anti(c)
        | Op::LeftAnti(c)
        | Op::RightAnti(c)
        | Op::StraightJoin(c)
        | Op::AsOf { constraint: c, .. } => c,
        Op::CrossApply
        | Op::OuterApply
        | Op::ArrayJoin
        | Op::LeftArrayJoin
        | Op::InnerArrayJoin => return false,
    };
    matches!(
        constraint,
        ast::JoinConstraint::Using(_) | ast::JoinConstraint::Natural
    )
}

/// Names a `SELECT` can qualify a column with through the bare table `name`: its
/// full name, and, for a multi-part name, its last part, which is how a column
/// over it is qualified unless the dialect writes every part.
fn collect_table_name_idents(name: &ast::ObjectName, idents: &mut Vec<String>) {
    idents.push(name.to_string());
    if name.0.len() > 1
        && let Some(last) = name.0.last()
    {
        idents.push(last.to_string());
    }
}

/// The refusal for a predicate below a FULL JOIN that no scan's own derived
/// table applies: `WHERE`, `HAVING` and `QUALIFY` all run after the join and
/// would discard the rows it preserves.
const FULL_JOIN_INPUT_PREDICATE_UNSUPPORTED: &str = "Unparsing a predicate on a FULL JOIN input that is not applied by one of its table scans is not supported";

/// The refusal for a FULL JOIN input that is an aliased scan filtering on a
/// subquery: the scan does apply the predicate, but the derived table the
/// input needs would rebase the filters onto the alias, and the rewriter
/// cannot descend into the subquery's plan — a reference it makes to the
/// scan's own table would be shadowed by `FROM a AS s` and bind to nothing.
const ALIASED_SCAN_SUBQUERY_FILTER_UNSUPPORTED: &str = "Unparsing a FULL JOIN input that is an aliased scan filtering on a subquery is not supported: the subquery's references cannot be rebased onto the alias";

/// Aggregate-expression scope for one rendered SELECT block.
///
/// When an aggregate's input is itself emitted as a derived subquery (a
/// projection sits between the aggregate and its relation), the input columns
/// are only reachable by that derived table's output names. Base-table
/// qualifiers like `t.col` name a relation that is out of scope above the
/// boundary, so emitting them produces SQL a strict engine rejects.
///
/// Every clause that renders an aggregate expression (SELECT / GROUP BY /
/// HAVING / QUALIFY / ORDER BY) has to apply the same rule. Detect the
/// boundary once here and reuse it, so the clauses can't drift apart (which is
/// how earlier fixes left some clauses correct and others not).
struct UnparserAggScope<'a> {
    agg: &'a Aggregate,
    /// `agg.input` renders as a derived projection, so out-of-scope qualifiers
    /// must be stripped from expressions in this scope.
    input_is_derived_projection: bool,
}

impl<'a> UnparserAggScope<'a> {
    fn new(agg: &'a Aggregate) -> Self {
        Self {
            agg,
            input_is_derived_projection: Unparser::contains_projection_before_relation(
                agg.input.as_ref(),
            ),
        }
    }

    /// Prepare a projected column or predicate that still references the
    /// aggregate by its output columns: unproject it back onto the aggregate
    /// (and `windows`) expressions, then normalize it for this scope.
    fn prepare(&self, expr: Expr, windows: Option<&[&Window]>) -> Result<Expr> {
        self.normalize(unproject_agg_exprs(expr, self.agg, windows)?)
    }

    /// Normalize an expression that is already in aggregate form (group / aggr
    /// exprs, or an unprojected sort expr): strip the qualifiers that fall out
    /// of scope once the input is a derived projection. No-op otherwise.
    fn normalize(&self, expr: Expr) -> Result<Expr> {
        if self.input_is_derived_projection {
            Unparser::strip_column_qualifiers_for_schema(
                expr,
                self.agg.input.schema().as_ref(),
            )
        } else {
            Ok(expr)
        }
    }

    /// Unproject a sort expression onto this aggregate, then normalize it so
    /// ORDER BY uses the same scope as the other clauses.
    fn prepare_sort_expr(
        &self,
        sort_expr: SortExpr,
        windows: Option<&[&Window]>,
        input: &LogicalPlan,
    ) -> Result<SortExpr> {
        let mut sort_expr =
            unproject_sort_expr(sort_expr, Some(self.agg), windows, input)?;
        sort_expr.expr = self.normalize(sort_expr.expr)?;
        Ok(sort_expr)
    }
}

impl Unparser<'_> {
    /// Queues a recursive CTE for the statement root, keeping one definition per
    /// name.
    ///
    /// Both routes that defer a CTE go through here. A repeated *reference* to
    /// one CTE reaches the deferring code more than once — SQL planning clones
    /// the stored plan per reference — and appending each time emits
    /// `WITH RECURSIVE g AS (…), g AS (…)`, which is invalid. Keep the first and
    /// drop the repeat.
    ///
    /// Two *different* definitions under one name are a different matter: they
    /// are legal as separate scoped sub-plans and cannot both be hoisted, because
    /// the references left behind could not say which they meant. Refuse rather
    /// than emit SQL that binds the wrong one.
    fn queue_recursive_cte(
        &self,
        cte: ast::Cte,
        recursive: &datafusion_expr::RecursiveQuery,
    ) -> Result<()> {
        // Hoisting moves the definition *above* the query that encloses it, which
        // is a change of scope, not just of position. A term that reads a column
        // from the enclosing row — a correlated reference — is defined by that
        // scope, and lifting it to the statement root leaves the reference
        // pointing at nothing. There is no rendering that repairs this: renaming
        // the CTE does not move the outer row into view, so this declines.
        for term in [&recursive.static_term, &recursive.recursive_term] {
            if plan_reads_an_outer_row(term)? {
                return not_impl_err!(
                    "a recursive CTE named `{}` reads a column from the query \
                     enclosing it, so it cannot be lifted to the top of the \
                     statement: the reference would no longer be in scope",
                    cte.alias.name
                );
            }
        }

        let mut pending = self
            .pending_recursive_ctes
            .lock()
            .map_err(|e| internal_datafusion_err!("{e}"))?;
        match pending
            .iter()
            .find(|held| held.alias.name == cte.alias.name)
        {
            Some(held) if *held == cte => Ok(()),
            Some(_) => not_impl_err!(
                "two different recursive CTEs are named `{}` in one statement; \
                 hoisting both to the top level would leave their references \
                 ambiguous",
                cte.alias.name
            ),
            None => {
                pending.push(cte);
                Ok(())
            }
        }
    }

    pub fn plan_to_sql(&self, plan: &LogicalPlan) -> Result<ast::Statement> {
        // A top-level rendering gets traversal state of its own.
        //
        // The queue and the depth belong to one render, not to the unparser.
        // `plan_to_sql` takes `&self` and an `Unparser` is shareable, so without
        // this two concurrent renders on one instance would drain each other's
        // queue; and because the queue is drained only when a statement
        // *finishes*, a render that failed part-way would hand its leftovers to
        // the next caller, hoisting a CTE from a query that never completed onto
        // an unrelated statement.
        //
        // Every *nested* render shares the state of the render that entered it,
        // which is what `plan_to_sql_nested` is for: it raises the depth, so the
        // branch below is not taken and the pending CTEs still reach the root.
        if self
            .derived_depth
            .load(std::sync::atomic::Ordering::Relaxed)
            == 0
        {
            let found = array_origin::check_plan(self, plan)?;
            let mut unparser = self.with_own_render_state();
            unparser.is_replanned = found.has_comparison && self.dialect.is_datafusion();
            let sql = unparser.statement_names_of(plan).and_then(|names| {
                let _ = unparser.statement_names.set(names);
                unparser.render_statement(plan)
            });
            let sql = match sql {
                Err(e) if found.can_be_refused && !self.is_part => {
                    return Err(array_origin::refusal_beside(self, plan, e));
                }
                sql => sql?,
            };
            if unparser.is_replanned && !found.is_correlated {
                replan::check(plan, &sql)?;
            }
            return Ok(sql);
        }
        self.render_statement(plan)
    }

    /// The name a derived table the unparser has to name can take so the
    /// enclosing scope's references keep binding: the relation that qualifies
    /// its outputs, when exactly one does.
    ///
    /// The enclosing scope reads `plan`'s outputs by the qualified names its
    /// schema reports — `t.g`, or a bare `sum(t.v)` — and the unparser spells
    /// those references as it found them, wherever it puts them: the `SELECT`
    /// list, `ON`, or an `EXISTS` body a semi join becomes. A derived table named
    /// after `t` answers all of them, and is what the relation was called before
    /// it was wrapped. An invented name (`derived_projection`) answers none, and
    /// the qualified ones are left naming a relation the derived table hides.
    ///
    /// `None` keeps the invented name: when no output is qualified (nothing reads
    /// the derived table by a relation's name), when outputs come from two
    /// relations (no one name answers both), or when a correlated reference in the
    /// statement could be spelled with that name, and would bind to the derived
    /// table instead of the enclosing query's relation.
    fn derived_table_relation_name(&self, plan: &LogicalPlan) -> Option<String> {
        let mut qualifiers = plan.schema().iter().filter_map(|(qualifier, _)| qualifier);
        let first = qualifiers.next()?;
        if qualifiers.any(|qualifier| qualifier != first) {
            return None;
        }
        // Only the last component survives as an alias, so a reference spelled
        // with the full path would point at a name that is gone.
        if self.dialect.full_qualified_col() && first.to_vec().len() > 1 {
            return None;
        }
        // A name the unparser invents for derived tables of its own could also be
        // invented for another derived table of this statement.
        if Self::is_unparser_derived_alias(&self.emitted_qualifier_key(first)) {
            return None;
        }
        let name = first.table().to_string();
        let names = self.statement_names.get()?;
        // A correlated reference that names no relation could bind to any.
        if !names.unqualified_outer_columns.is_empty() {
            return None;
        }
        let key = self.relation_name_key(&name);
        if names.outer_qualifiers.contains_key(&key)
            || self.field_column_meets_derived_table(&name, plan).ok()?
        {
            return None;
        }
        // Every relation of this name has to be inside the derived table, where
        // the name replaces them; one outside would share the name with it.
        let inside =
            relation_name_counts(plan, self.dialect.full_qualified_col(), |name| {
                self.relation_name_key(name)
            })
            .ok()?
            .remove(&key)
            .unwrap_or(0);
        (names.relations.get(&key).copied().unwrap_or(0) == inside).then_some(name)
    }

    /// `name` as the dialect's engine keeps it, for comparing relation names: only
    /// the bytes it retains ([`Dialect::identifier_max_length`]), with case folded
    /// ([`Self::identifier_comparison_key`]). Two names with the same key are one
    /// name to the engine.
    fn relation_name_key(&self, name: &str) -> String {
        let kept = match self.dialect.identifier_max_length() {
            Some(max) if name.len() > max => &name[..name.floor_char_boundary(max)],
            _ => name,
        };
        self.identifier_comparison_key(kept)
    }

    /// The [`StatementNames`] of the statement `plan` renders.
    fn statement_names_of(&self, plan: &LogicalPlan) -> Result<StatementNames> {
        let mut unqualified_outer_columns = HashSet::new();
        let outer_qualifiers = self.outer_qualifier_counts(plan, |column| {
            unqualified_outer_columns.insert(self.emitted_output_name_key(&column.name)?);
            Ok(())
        })?;
        let field_columns = self.field_column_counts(plan)?;
        Ok(StatementNames {
            outer_qualifiers,
            unqualified_outer_columns,
            relations: relation_name_counts(
                plan,
                self.dialect.full_qualified_col(),
                |name| self.relation_name_key(name),
            )?,
            field_columns,
        })
    }

    /// How many field accesses in `plan`, through every subquery, read a field
    /// of a column of each name ([`Self::relation_name_key`]): `get_field` on a
    /// column, which the unparser writes `column.field`.
    fn field_column_counts(&self, plan: &LogicalPlan) -> Result<HashMap<String, usize>> {
        let mut counts = HashMap::new();
        plan.apply_with_subqueries(|node| {
            node.apply_expressions(|expr| {
                expr.apply(|e| {
                    if let Expr::ScalarFunction(function) = e
                        && function.name() == "get_field"
                        && let Some(Expr::Column(column)) = function.args.first()
                    {
                        *counts
                            .entry(self.relation_name_key(&column.name))
                            .or_insert(0) += 1;
                    }
                    Ok(TreeNodeRecursion::Continue)
                })
            })
        })?;
        Ok(counts)
    }

    /// Whether a field access written `name.field` sits outside a derived table
    /// over `plan`, where a relation named `name` would answer it. One inside
    /// is written in the derived table's own `SELECT`, out of the name's reach.
    fn field_column_meets_derived_table(
        &self,
        name: &str,
        plan: &LogicalPlan,
    ) -> Result<bool> {
        let Some(names) = self.statement_names.get() else {
            return Ok(false);
        };
        let key = self.relation_name_key(name);
        let Some(&in_statement) = names.field_columns.get(&key) else {
            return Ok(false);
        };

        let inside = self.field_column_counts(plan)?.remove(&key).unwrap_or(0);
        Ok(in_statement > inside)
    }

    /// Whether a derived table over `plan` named `name` would share that name
    /// with a relation the statement introduces outside `plan`, or with a struct
    /// column whose fields a reference could reach as `name.field`. Inside
    /// `plan`, a relation of the name is hidden by the derived table's own.
    fn derived_table_name_is_taken(
        &self,
        name: &str,
        plan: &LogicalPlan,
    ) -> Result<bool> {
        let Some(names) = self.statement_names.get() else {
            return Ok(false);
        };
        if self.field_column_meets_derived_table(name, plan)? {
            return Ok(true);
        }
        let key = self.relation_name_key(name);
        let inside =
            relation_name_counts(plan, self.dialect.full_qualified_col(), |name| {
                self.relation_name_key(name)
            })?
            .remove(&key)
            .unwrap_or(0);
        Ok(names.relations.get(&key).copied().unwrap_or(0) > inside)
    }

    /// How many correlated references in `plan`, through every subquery, name
    /// each relation ([`Self::relation_name_key`]); `unqualified` sees each one
    /// that names none.
    fn outer_qualifier_counts(
        &self,
        plan: &LogicalPlan,
        mut unqualified: impl FnMut(&Column) -> Result<()>,
    ) -> Result<HashMap<String, usize>> {
        let mut counts = HashMap::new();
        plan.apply_with_subqueries(|node| {
            node.apply_expressions(|expr| {
                expr.apply(|e| {
                    if let Expr::OuterReferenceColumn(_, column) = e {
                        match &column.relation {
                            Some(relation) => {
                                for name in written_name_parts(
                                    relation,
                                    self.dialect.full_qualified_col(),
                                ) {
                                    *counts
                                        .entry(self.relation_name_key(name))
                                        .or_insert(0) += 1;
                                }
                            }
                            None => unqualified(column)?,
                        }
                    }
                    Ok(TreeNodeRecursion::Continue)
                })
            })
        })?;
        Ok(counts)
    }

    /// The next numbered alias for a LATERAL FLATTEN (see
    /// [`SelectBuilder::next_flatten_alias`]) that no relation and no correlated
    /// reference in the statement uses, so a correlated reference cannot read the
    /// FLATTEN's columns instead of the relation it names.
    fn next_free_flatten_alias(&self, select: &mut SelectBuilder) -> Result<String> {
        self.next_free_numbered_alias(|| select.next_flatten_alias())
    }

    /// The next numbered alias for a derived aggregate (see
    /// [`SelectBuilder::next_derived_aggregate_alias`]) that no relation and no
    /// correlated reference in the statement uses. Every derived aggregate takes
    /// its number here, so a number skipped for one cannot be handed to another.
    fn next_free_derived_aggregate_alias(
        &self,
        select: &mut SelectBuilder,
    ) -> Result<String> {
        self.next_free_numbered_alias(|| select.next_derived_aggregate_alias())
    }

    /// The first name `next` generates that no relation, no correlated
    /// reference and no struct or map column of the statement uses: a field
    /// of such a column is written `name.field`, which a relation of the name
    /// would answer instead.
    ///
    /// Each taken candidate is a distinct name the statement holds, so one of
    /// the first that many plus one is free, unless the dialect's identifier
    /// length limit cuts the counter off and two candidates read as one name:
    /// refused.
    fn next_free_numbered_alias(
        &self,
        mut next: impl FnMut() -> String,
    ) -> Result<String> {
        let Some(names) = self.statement_names.get() else {
            return Ok(next());
        };
        let taken = names.outer_qualifiers.len()
            + names.relations.len()
            + names.field_columns.len();
        let mut tried = HashSet::new();
        for _ in 0..=taken {
            let alias = next();
            let key = self.relation_name_key(&alias);
            if !tried.insert(key.clone()) {
                break;
            }
            if !names.outer_qualifiers.contains_key(&key)
                && !names.relations.contains_key(&key)
                && !names.field_columns.contains_key(&key)
            {
                return Ok(alias);
            }
        }
        not_impl_err!(
            "Unparsing a derived table is not supported when the dialect's identifier length leaves no room for a numbered name the statement does not already use"
        )
    }

    fn render_statement(&self, plan: &LogicalPlan) -> Result<ast::Statement> {
        self.render_statement_as(plan, false)
    }

    /// [`Self::render_statement`], with the statement's `SELECT` marked as the body
    /// of an `EXISTS` when `exists_body` — see [`Self::exists_subquery_to_sql`].
    fn render_statement_as(
        &self,
        plan: &LogicalPlan,
        exists_body: bool,
    ) -> Result<ast::Statement> {
        self.statements_in_flight
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let rendered = self.render_statement_inner(plan, exists_body);
        self.statements_in_flight
            .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        rendered
    }

    /// [`Self::plan_to_sql_nested`] for the subquery of an explicit `EXISTS`. Its
    /// `SELECT` is marked as an EXISTS body, as the body
    /// [`Self::build_exists_subquery`] builds for an EXISTS-style join is: the
    /// rows are only tested for existence, so a sort no row bound makes observable
    /// is left out there (`sort_order_is_observable`) rather than scoped, or
    /// refused on a dialect that cannot take the scope.
    pub(crate) fn exists_subquery_to_sql(
        &self,
        plan: &LogicalPlan,
    ) -> Result<ast::Statement> {
        self.derived_depth
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let rendered = self.render_statement_as(plan, true);
        self.derived_depth
            .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        rendered
    }

    fn render_statement_inner(
        &self,
        plan: &LogicalPlan,
        exists_body: bool,
    ) -> Result<ast::Statement> {
        let mut plan = normalize_union_schema(plan)?;
        if !self.dialect.supports_qualify() {
            plan = rewrite_qualify(plan)?;
        }

        match plan {
            LogicalPlan::Projection(_)
            | LogicalPlan::Filter(_)
            | LogicalPlan::Window(_)
            | LogicalPlan::Aggregate(_)
            | LogicalPlan::Sort(_)
            | LogicalPlan::Join(_)
            | LogicalPlan::AsOfJoin(_)
            | LogicalPlan::Repartition(_)
            | LogicalPlan::Union(_)
            | LogicalPlan::TableScan(_)
            | LogicalPlan::EmptyRelation(_)
            | LogicalPlan::Subquery(_)
            | LogicalPlan::SubqueryAlias(_)
            | LogicalPlan::Limit(_)
            | LogicalPlan::Statement(_)
            | LogicalPlan::Values(_)
            | LogicalPlan::Distinct(_) => {
                self.select_to_sql_statement(&plan, exists_body)
            }
            LogicalPlan::Dml(_) => self.dml_to_sql(&plan),
            LogicalPlan::Extension(extension) => {
                self.extension_to_statement(extension.node.as_ref())
            }
            LogicalPlan::RecursiveQuery(recursive)
                if self.dialect.supports_recursive_cte() =>
            {
                self.recursive_query_to_sql_statement(&recursive)
            }
            LogicalPlan::Explain(_)
            | LogicalPlan::Analyze(_)
            | LogicalPlan::Ddl(_)
            | LogicalPlan::Copy(_)
            | LogicalPlan::Show(_)
            | LogicalPlan::RecursiveQuery(_)
            | LogicalPlan::Unnest(_) => not_impl_err!("Unsupported plan: {plan:?}"),
            LogicalPlan::MaterializedCte(_) => {
                not_impl_err!("Unparsing a MATERIALIZED CTE is not supported: {plan:?}")
            }
        }
    }

    /// Try to unparse a [UserDefinedLogicalNode] to a SQL statement.
    /// If multiple unparsers are registered for the same [UserDefinedLogicalNode],
    /// the first unparsing result will be returned.
    fn extension_to_statement(
        &self,
        node: &dyn UserDefinedLogicalNode,
    ) -> Result<ast::Statement> {
        let mut statement = None;
        for unparser in &self.extension_unparsers {
            match unparser.unparse_to_statement(node, self)? {
                UnparseToStatementResult::Modified(stmt) => {
                    statement = Some(stmt);
                    break;
                }
                UnparseToStatementResult::Unmodified => {}
            }
        }
        if let Some(statement) = statement {
            Ok(statement)
        } else {
            not_impl_err!("Unsupported extension node: {node:?}")
        }
    }

    /// Try to unparse a [UserDefinedLogicalNode] to a SQL statement.
    /// If multiple unparsers are registered for the same [UserDefinedLogicalNode],
    /// the first unparser supporting the node will be used.
    fn extension_to_sql(
        &self,
        node: &dyn UserDefinedLogicalNode,
        query: &mut Option<&mut QueryBuilder>,
        select: &mut Option<&mut SelectBuilder>,
        relation: &mut Option<&mut RelationBuilder>,
    ) -> Result<()> {
        for unparser in &self.extension_unparsers {
            match unparser.unparse(node, self, query, select, relation)? {
                UnparseWithinStatementResult::Modified => return Ok(()),
                UnparseWithinStatementResult::Unmodified => {}
            }
        }
        not_impl_err!("Unsupported extension node: {node:?}")
    }

    fn select_to_sql_statement(
        &self,
        plan: &LogicalPlan,
        exists_body: bool,
    ) -> Result<ast::Statement> {
        let mut query_builder = Some(QueryBuilder::default());

        let mut select_builder = SelectBuilder::default();
        if exists_body {
            select_builder.mark_exists_body();
        }
        let body =
            self.select_to_sql_expr_with(plan, &mut query_builder, select_builder)?;

        // Recursive CTEs met anywhere below here belong on *this* query, not on
        // whichever derived table happened to enclose them — see
        // `pending_recursive_ctes`. Draining rather than reading also leaves the
        // unparser reusable for the next statement.
        let mut query_builder = query_builder.unwrap();
        if self
            .derived_depth
            .load(std::sync::atomic::Ordering::Relaxed)
            == 0
        {
            let pending: Vec<_> = self
                .pending_recursive_ctes
                .lock()
                .map_err(|e| internal_datafusion_err!("{e}"))?
                .drain(..)
                .collect();
            if !pending.is_empty() {
                for cte in &pending {
                    let name = self.ident_name(&cte.alias.name);
                    let bound = relations_capturable_by(plan, &name)?;
                    // A hoisted CTE keeps its own name, and here that name joins
                    // the statement's top-level namespace. If the statement
                    // already binds a relation of that name, hoisting rebinds it:
                    // the planner accepts
                    //
                    //   SELECT t.id FROM t JOIN (
                    //     WITH RECURSIVE t AS (…) SELECT id FROM t) x ON …
                    //
                    // where the outer `t` is the table and the inner one is the
                    // CTE, and hoisting the CTE to the top makes both read the
                    // CTE. Refuse the statement rather than emit SQL that binds
                    // the wrong relation and returns wrong rows.
                    if bound.contains(name.as_ref()) {
                        return not_impl_err!(
                            "a recursive CTE named `{}` cannot be hoisted to the \
                             top of this statement: the name already binds a \
                             relation there, and hoisting would rebind it",
                            cte.alias.name
                        );
                    }
                }
                for cte in pending {
                    query_builder.push_cte(cte, true);
                }
            }
        }

        let query = query_builder.body(Box::new(body)).build()?;

        Ok(ast::Statement::Query(Box::new(query)))
    }

    /// Builds the `<name> AS (<static> UNION [ALL] <recursive>)` a recursive CTE
    /// contributes to an enclosing query's `WITH`.
    ///
    /// The recursive term already refers to the working table as a scan of
    /// `name`, so it renders as that name without help — the self-reference the
    /// CTE needs is the ordinary table reference the plan carries.
    ///
    /// `is_distinct` picks the set quantifier, and it is the whole difference
    /// between `UNION` and `UNION ALL` here: DataFusion dedupes the working
    /// table for the distinct form, which is what `UNION` asks the remote to do.
    fn recursive_cte(
        &self,
        recursive: &datafusion_expr::RecursiveQuery,
    ) -> Result<(ast::Cte, Ident)> {
        // A term's `ORDER BY`, `LIMIT` and `OFFSET` land on its *builder*, not in
        // the `SetExpr` returned — so taking only the body drops them, and the
        // recursion then runs over different rows with no error. Keep whichever
        // term carries such a clause as a query of its own.
        let mut static_query = Some(QueryBuilder::default());
        let static_term =
            self.select_to_sql_expr(&recursive.static_term, &mut static_query)?;
        let static_term = Self::term_with_its_clauses(static_query, static_term)?;
        let mut recursive_query = Some(QueryBuilder::default());
        let recursive_term =
            self.select_to_sql_expr(&recursive.recursive_term, &mut recursive_query)?;
        let recursive_term =
            Self::term_with_its_clauses(recursive_query, recursive_term)?;

        let set_quantifier = if recursive.is_distinct {
            if !self.dialect.supports_distinct_recursive_cte() {
                return not_impl_err!(
                    "this dialect runs a recursive CTE only with `UNION ALL`, and \
                     this one combines its terms with `UNION DISTINCT`"
                );
            }
            self.dialect.union_distinct_set_quantifier()
        } else {
            ast::SetQuantifier::All
        };
        let body = SetExpr::SetOperation {
            op: ast::SetOperator::Union,
            set_quantifier,
            left: Box::new(static_term),
            right: Box::new(recursive_term),
        };

        let name = self.new_ident_quoted_if_needs(recursive.name.clone());
        let cte = ast::Cte {
            alias: ast::TableAlias {
                name: name.clone(),
                columns: vec![],
                at: None,
                explicit: false,
            },
            query: Box::new(
                QueryBuilder::default()
                    .body(Box::new(body))
                    .build()
                    .map_err(|e| internal_datafusion_err!("{e}"))?,
            ),
            from: None,
            materialized: None,
            closing_paren_token: AttachedToken::empty(),
        };
        Ok((cte, name))
    }

    /// One input of a `UNION`, rendered in a query of its own.
    ///
    /// An input can carry its own `ORDER BY` and row bound — `u UNION ALL` the
    /// top row of `v` — and those decide which of *that input's* rows reach the
    /// union. Written on the union's query they would follow the last operand
    /// and bound the whole union instead, so each input gets a builder of its
    /// own, and an input that leaves an `ORDER BY`, a row bound or another
    /// query-level clause (`WITH`, locks, `FOR`) on it becomes a derived table that keeps them:
    /// `SELECT * FROM (SELECT * FROM v ORDER BY … LIMIT 1)`. A derived table
    /// rather than a parenthesized operand, because `SQLite` accepts neither
    /// parentheses around a compound operand nor `ORDER BY`/`LIMIT` on any
    /// operand but the last, and every dialect accepts a derived table.
    ///
    /// An `ORDER BY` is kept even with no bound: under `DISTINCT ON` it decides
    /// which row of each group survives, so it can select rows, not only order
    /// them.
    ///
    /// The builder is fresh, quantifier included: a `UNION` nested in an input
    /// takes `DISTINCT` from its own `Distinct`, never from the union around it.
    /// Set operations print without parentheses and group left to right, so a
    /// nested one is scoped too when it is not the first operand and any set
    /// operation it exposes has a quantifier other than the enclosing union's —
    /// `a UNION ALL (b UNION c)` would otherwise read as `(a UNION ALL b) UNION
    /// c`, and so would `a UNION ALL ((b UNION c) UNION ALL d)`. Where every
    /// quantifier agrees, or the nested union comes first, the flat form already
    /// groups the same way and is kept.
    fn union_input_to_sql(
        &self,
        input: &LogicalPlan,
        first: bool,
        distinct_union: bool,
    ) -> Result<SetExpr> {
        let mut input_query = Some(QueryBuilder::default());
        let body = self.select_to_sql_expr(input, &mut input_query)?;
        let Some(mut input_query) = input_query else {
            return internal_err!("a UNION input lost its query builder");
        };
        let needs_own_scope = input_query.get_order_by().is_some()
            || input_query.bounds_rows()
            || input_query.carries_statement_clauses()
            || (!first
                && matches!(body, SetExpr::SetOperation { .. })
                && !Self::every_set_operation_is(&body, !distinct_union));
        if !needs_own_scope {
            return Ok(body);
        }

        let subquery = input_query
            .body(Box::new(body))
            .build()
            .map_err(|e| internal_datafusion_err!("{e}"))?;
        let alias = self
            .dialect
            .requires_derived_table_alias()
            .then(|| self.new_table_alias(DERIVED_UNION_INPUT_ALIAS.to_string(), vec![]));
        let mut select = Self::wrap_query_as_derived_select(subquery, alias)?;
        select.projection = vec![ast::SelectItem::Wildcard(
            ast::WildcardAdditionalOptions::default(),
        )];
        Ok(SetExpr::Select(Box::new(select)))
    }

    /// Whether every set operation `expr` exposes — those that print without
    /// parentheses, so not one inside a derived table or subquery — is a `UNION`
    /// with the quantifier `all` names.
    fn every_set_operation_is(expr: &SetExpr, all: bool) -> bool {
        match expr {
            SetExpr::SetOperation {
                op: ast::SetOperator::Union,
                set_quantifier,
                left,
                right,
            } => {
                (*set_quantifier == ast::SetQuantifier::All) == all
                    && Self::every_set_operation_is(left, all)
                    && Self::every_set_operation_is(right, all)
            }
            SetExpr::SetOperation { .. } => false,
            _ => true,
        }
    }

    /// One term of a recursive CTE, carrying any clause its builder collected.
    ///
    /// `select_to_sql_expr` returns the term's body and puts `ORDER BY`, `LIMIT`
    /// and `OFFSET` on the builder it was handed. Using the body alone drops
    /// them — a bounded seed or a limited recursive step then reads a different
    /// set of rows, quietly. The body is returned unwrapped when there is
    /// nothing else to carry, so the common case renders exactly as before.
    fn term_with_its_clauses(
        builder: Option<QueryBuilder>,
        body: SetExpr,
    ) -> Result<SetExpr> {
        let Some(mut builder) = builder else {
            return Ok(body);
        };
        let query = builder
            .body(Box::new(body))
            .build()
            .map_err(|e| internal_datafusion_err!("{e}"))?;
        let bare = query.order_by.is_none()
            && query.limit_clause.is_none()
            && query.fetch.is_none()
            && query.locks.is_empty()
            && query.for_clause.is_none()
            && query.with.is_none();
        if bare {
            return Ok(*query.body);
        }
        Ok(SetExpr::Query(Box::new(query)))
    }

    /// A recursive CTE as the whole statement: `WITH RECURSIVE … SELECT * FROM
    /// <name>`.
    fn recursive_query_to_sql_statement(
        &self,
        recursive: &datafusion_expr::RecursiveQuery,
    ) -> Result<ast::Statement> {
        let (cte, name) = self.recursive_cte(recursive)?;
        let select_all = ast::Select {
            select_token: AttachedToken::empty(),
            distinct: None,
            top: None,
            top_before_distinct: false,
            projection: vec![ast::SelectItem::Wildcard(
                ast::WildcardAdditionalOptions::default(),
            )],
            exclude: None,
            into: None,
            from: vec![ast::TableWithJoins {
                relation: ast::TableFactor::Table {
                    name: ast::ObjectName::from(vec![name]),
                    alias: None,
                    args: None,
                    with_hints: vec![],
                    version: None,
                    with_ordinality: false,
                    partitions: vec![],
                    json_path: None,
                    sample: None,
                    index_hints: vec![],
                },
                joins: vec![],
            }],
            lateral_views: vec![],
            prewhere: None,
            selection: None,
            group_by: ast::GroupByExpr::Expressions(vec![], vec![]),
            cluster_by: vec![],
            distribute_by: vec![],
            sort_by: vec![],
            having: None,
            named_window: vec![],
            qualify: None,
            window_before_qualify: false,
            value_table_mode: None,
            connect_by: vec![],
            flavor: ast::SelectFlavor::Standard,
            optimizer_hints: vec![],
            select_modifiers: None,
        };

        let mut query = QueryBuilder::default();
        // Inside a derived table this is *not* a statement, whatever the entry
        // point says: a join input is unparsed by building a whole statement and
        // embedding it in parentheses, and `WITH RECURSIVE` there is what
        // BigQuery refuses. Defer the CTE to the real statement root and leave
        // behind the same `SELECT * FROM <name>` that references it.
        if self
            .derived_depth
            .load(std::sync::atomic::Ordering::Relaxed)
            > 0
        {
            self.queue_recursive_cte(cte, recursive)?;
        } else {
            // Rendering this CTE's terms can itself have queued definitions —
            // an anchor that reads an *earlier* recursive CTE defers that one
            // here. This is the statement, so they are its to attach; leaving
            // them queued emits a statement referencing a CTE it never defines.
            // They go first: a later entry may read an earlier one.
            let queued: Vec<_> = self
                .pending_recursive_ctes
                .lock()
                .map_err(|e| internal_datafusion_err!("{e}"))?
                .drain(..)
                .collect();
            for queued_cte in queued {
                query.push_cte(queued_cte, true);
            }
            query.push_cte(cte, true);
        }
        query.body(Box::new(SetExpr::Select(Box::new(select_all))));

        Ok(ast::Statement::Query(Box::new(
            query.build().map_err(|e| internal_datafusion_err!("{e}"))?,
        )))
    }

    fn select_to_sql_expr(
        &self,
        plan: &LogicalPlan,
        query: &mut Option<QueryBuilder>,
    ) -> Result<SetExpr> {
        self.select_to_sql_expr_with(plan, query, SelectBuilder::default())
    }

    /// [`Self::select_to_sql_expr`] into a `SELECT` the caller has already set up,
    /// such as one marked as an EXISTS body.
    fn select_to_sql_expr_with(
        &self,
        plan: &LogicalPlan,
        query: &mut Option<QueryBuilder>,
        mut select_builder: SelectBuilder,
    ) -> Result<SetExpr> {
        select_builder.push_from(TableWithJoinsBuilder::default());
        let mut relation_builder = RelationBuilder::default();
        self.select_to_sql_recursively(
            plan,
            query,
            &mut select_builder,
            &mut relation_builder,
        )?;

        // If we were able to construct a full body (i.e. UNION ALL), return it
        if let Some(body) = query.as_mut().and_then(|q| q.take_body()) {
            return Ok(*body);
        }

        // If no projection is set, add a wildcard projection to the select
        // which will be translated to `SELECT *` in the SQL statement
        if !select_builder.already_projected() {
            select_builder.projection(vec![ast::SelectItem::Wildcard(
                ast::WildcardAdditionalOptions::default(),
            )]);
        }

        // Construct a list of all the identifiers present in query sources
        let mut all_idents = select_builder.preserved_outer_qualifiers().to_vec();
        if let Some(source_alias) = relation_builder.get_alias() {
            all_idents.push(source_alias);
        } else if let Some(source_name) = relation_builder.table_name() {
            collect_table_name_idents(source_name, &mut all_idents);
        }

        let mut twj = select_builder.pop_from().unwrap();
        twj.get_joins()
            .iter()
            .for_each(|join| collect_relation_idents(&join.relation, &mut all_idents));

        twj.relation(relation_builder);
        select_builder.push_from(twj);

        // Ensure that the projection contains references to sources that actually exist
        let mut projection = select_builder.get_projection();
        for select_item in &mut projection {
            if let ast::SelectItem::UnnamedExpr(expr) = select_item {
                remove_dangling_qualifier(expr, &all_idents);
            }
        }

        // Check the order by as well
        if let Some(query) = query.as_mut()
            && let Some(OrderByKind::Expressions(mut order_by)) = query.get_order_by()
        {
            for sort_item in order_by.iter_mut() {
                remove_dangling_qualifier(&mut sort_item.expr, &all_idents);
            }

            query.order_by(OrderByKind::Expressions(order_by));
        }

        // Order by could be a sort in the select builder
        let mut sort = select_builder.get_sort_by();
        for sort_item in sort.iter_mut() {
            remove_dangling_qualifier(&mut sort_item.expr, &all_idents);
        }

        select_builder.projection(projection);

        Ok(SetExpr::Select(Box::new(select_builder.build()?)))
    }

    /// Whether a join input is a joined table — a `Join`, possibly under the
    /// projections that only pick its columns and the filters over it — as
    /// opposed to one scan.
    #[cfg_attr(feature = "recursive_protection", recursive::recursive)]
    fn is_joined_relation(plan: &LogicalPlan) -> bool {
        match plan {
            LogicalPlan::Join(_) => true,
            LogicalPlan::Projection(projection) => {
                Self::is_joined_relation(projection.input.as_ref())
            }
            LogicalPlan::Filter(filter) => {
                Self::is_joined_relation(filter.input.as_ref())
            }
            LogicalPlan::SubqueryAlias(alias) => {
                Self::is_joined_relation(alias.input.as_ref())
            }
            _ => false,
        }
    }

    /// Reconstructs a SELECT SQL statement from a logical plan by
    /// unprojecting column expressions found in a [Projection] node. This
    /// requires scanning the plan tree for relevant Aggregate and Window
    /// nodes and matching column expressions to the appropriate agg or
    /// window expressions.
    ///
    /// `fully_absorbed` reports whether the Projection arm was able to
    /// absorb every `Sort`/`Limit` node between this Projection and the
    /// Aggregate/Window into the current SELECT. When `false`, the
    /// Aggregate/Window will end up in a derived subquery, so we fall
    /// back to passthrough column references that resolve against that
    /// subquery's output instead of unprojecting onto the original
    /// aggregate expressions.
    ///
    /// Returns `true` if an Aggregate node was found and claimed for this
    /// SELECT.
    fn reconstruct_select_statement(
        &self,
        plan: &LogicalPlan,
        p: &Projection,
        select: &mut SelectBuilder,
        fully_absorbed: bool,
    ) -> Result<bool> {
        let mut exprs = p.expr.clone();

        // A projection with no output expressions (e.g. `count(*)` over a view
        // that prunes every column, producing `Projection: <empty> -> TableScan`)
        // must not be unparsed as an empty `SELECT` list: dialects such as DuckDB
        // reject `SELECT FROM t` with a parser error. Mirror the bare `TableScan`
        // handling and fall back to a dummy `SELECT 1` for dialects that do not
        // support an empty select list.
        if exprs.is_empty() {
            let items = self
                .empty_projection_fallback()
                .iter()
                .map(|e| self.select_item_to_sql(e))
                .collect::<Result<Vec<_>>>()?;
            select.projection(items);
            if fully_absorbed && let Some(agg) = find_agg_node_within_select(plan, true) {
                select.group_by(ast::GroupByExpr::Expressions(
                    self.group_by_keys(agg, &UnparserAggScope::new(agg))?,
                    vec![],
                ));
                return Ok(true);
            }
            return Ok(false);
        }

        // If an Unnest node is found within the select, find and unproject the unnest column
        let flatten_alias = select.current_flatten_alias();
        if let Some(unnest) = find_unnest_node_within_select(plan) {
            if let Some(ref alias) = flatten_alias {
                exprs = exprs
                    .into_iter()
                    .map(|e| unproject_unnest_expr_as_flatten_value(e, unnest, alias))
                    .collect::<Result<Vec<_>>>()?;
            } else {
                exprs = exprs
                    .into_iter()
                    .map(|e| unproject_unnest_expr(e, unnest))
                    .collect::<Result<Vec<_>>>()?;
            }
        }

        // Rewrite column references that point to FLATTEN table aliases:
        // in Snowflake, FLATTEN output is accessed via .VALUE, not the
        // original column name.
        if !select.flatten_table_aliases_empty() {
            exprs = exprs
                .into_iter()
                .map(|e| {
                    e.transform(|expr| {
                        if let Expr::Column(ref col) = expr
                            && let Some(ref relation) = col.relation
                            && select.is_flatten_table_alias(relation.table())
                        {
                            return Ok(Transformed::yes(Expr::Column(Column::new(
                                Some(relation.clone()),
                                "VALUE",
                            ))));
                        }
                        Ok(Transformed::no(expr))
                    })
                    .map(|t| t.data)
                })
                .collect::<Result<Vec<_>>>()?;
        }

        // When some Sort/Limit nodes between this Projection and the
        // Aggregate/Window couldn't be absorbed into the current SELECT,
        // the Aggregate/Window will live inside a derived subquery. In
        // that case we use the passthrough projection path — column refs
        // resolve against the derived subquery's output columns instead
        // of being unprojected onto the original aggregate/window
        // expressions.
        let agg = if fully_absorbed {
            find_agg_node_within_select(plan, true)
        } else {
            None
        };
        let window = if fully_absorbed {
            find_window_nodes_within_select(plan, None, true)
        } else {
            None
        };
        match (agg, window) {
            (Some(agg), window) => {
                let window_option = window.as_deref();
                let unparser_agg_scope = UnparserAggScope::new(agg);
                let items = exprs
                    .into_iter()
                    .map(|proj_expr| {
                        let unproj =
                            unparser_agg_scope.prepare(proj_expr, window_option)?;
                        self.select_item_to_sql(&unproj)
                    })
                    .collect::<Result<Vec<_>>>()?;

                select.projection(items);
                select.group_by(ast::GroupByExpr::Expressions(
                    self.group_by_keys(agg, &unparser_agg_scope)?,
                    vec![],
                ));
                Ok(true)
            }
            (None, Some(window)) => {
                let items = exprs
                    .into_iter()
                    .map(|proj_expr| {
                        let unproj = unproject_window_exprs(proj_expr, &window)?;
                        self.select_item_to_sql(&unproj)
                    })
                    .collect::<Result<Vec<_>>>()?;

                select.projection(items);
                Ok(false)
            }
            _ => {
                let items = exprs
                    .iter()
                    .map(|e| {
                        // After unproject_unnest_expr_as_flatten_value, an
                        // internal UNNEST display-name alias may still wrap
                        // the rewritten _unnest.VALUE column. Replace it
                        // with the bare FLATTEN VALUE select item.
                        if let Some(ref alias) = flatten_alias
                            && Self::has_internal_unnest_alias(e)
                        {
                            return Ok(self.build_flatten_value_select_item(alias, None));
                        }
                        self.select_item_to_sql(e)
                    })
                    .collect::<Result<Vec<_>>>()?;
                select.projection(items);
                Ok(false)
            }
        }
    }

    fn contains_projection_before_relation(plan: &LogicalPlan) -> bool {
        match plan {
            LogicalPlan::Projection(_) => true,
            LogicalPlan::TableScan(_)
            | LogicalPlan::Subquery(_)
            | LogicalPlan::SubqueryAlias(_)
            | LogicalPlan::Join(_)
            | LogicalPlan::EmptyRelation(_)
            | LogicalPlan::Values(_) => false,
            _ => {
                let inputs = plan.inputs();
                matches!(
                    inputs.as_slice(),
                    [input] if Self::contains_projection_before_relation(input)
                )
            }
        }
    }

    fn contains_aggregate_before_relation(plan: &LogicalPlan) -> bool {
        match plan {
            LogicalPlan::Aggregate(_) => true,
            LogicalPlan::TableScan(_)
            | LogicalPlan::Subquery(_)
            | LogicalPlan::SubqueryAlias(_)
            | LogicalPlan::Join(_)
            | LogicalPlan::EmptyRelation(_)
            | LogicalPlan::Values(_) => false,
            _ => {
                let inputs = plan.inputs();
                matches!(
                    inputs.as_slice(),
                    [input] if Self::contains_aggregate_before_relation(input)
                )
            }
        }
    }

    /// Unproject a sort expression; normalize it when the sort is above an
    /// aggregate, otherwise just unproject (no scope to normalize against).
    fn unproject_sort_expr_in_scope(
        sort_expr: SortExpr,
        agg: Option<&Aggregate>,
        windows: Option<&[&Window]>,
        input: &LogicalPlan,
    ) -> Result<SortExpr> {
        match agg {
            Some(agg) => {
                UnparserAggScope::new(agg).prepare_sort_expr(sort_expr, windows, input)
            }
            None => unproject_sort_expr(sort_expr, None, windows, input),
        }
    }

    /// Unparses a `Projection` over an `Aggregate` as two scopes: this `SELECT`'s
    /// list reads the aggregate's outputs, and the aggregate becomes a derived
    /// table.
    ///
    /// The rendering a dialect needs when it will not resolve `GROUP BY` against a
    /// select item's sub-expressions. It is also the only rendering that keeps the
    /// plan's grouping for every projection: the cheaper `GROUP BY <output alias>`
    /// and `GROUP BY <ordinal>` group by the value the projection computes, so a
    /// projection that is not injective over the grouping expression returns one
    /// row where the plan has several, with their aggregates summed.
    fn projection_over_scoped_aggregate(
        &self,
        p: &Projection,
        select: &mut SelectBuilder,
        relation: &mut RelationBuilder,
    ) -> Result<()> {
        // The projection already reads the aggregate's output columns, so its
        // expressions go out as they stand: no unprojection, which is what would
        // substitute the grouping expression back into the select item, and no
        // GROUP BY on this SELECT, which now groups nothing.
        let fallback = p.expr.is_empty().then(|| self.empty_projection_fallback());
        let exprs = fallback.as_deref().unwrap_or(&p.expr);
        let items = exprs
            .iter()
            .map(|expr| self.select_item_to_sql(expr))
            .collect::<Result<Vec<_>>>()?;
        select.projection(items);

        // The derived table always carries an alias, even for a dialect that would
        // not require one, so this SELECT has a name to address its columns
        // through, and it carries a projection that names its outputs so there is
        // something to address.
        //
        // The alias is numbered per SELECT for the reason the stacked-aggregate
        // scope numbers its own: a join walks both of its sides with one builder,
        // and each side requalifies its own references onto its own alias.
        let named_input = name_scope_outputs(p.input.as_ref())?;
        // The derived alias must not shadow a correlated reference. Preserve
        // the emitted outer qualifiers through SQL cleanup as well.
        let mut outer_columns = Vec::new();
        for expr in p.expr.iter().chain(select.clause_outer_references()) {
            expr.apply(|node| {
                if let Expr::OuterReferenceColumn(_, column) = node {
                    outer_columns.push(column.clone());
                }
                let nested = match node {
                    Expr::ScalarSubquery(subquery) => Some(&subquery.outer_ref_columns),
                    Expr::Exists(exists) => Some(&exists.subquery.outer_ref_columns),
                    Expr::InSubquery(subquery) => {
                        Some(&subquery.subquery.outer_ref_columns)
                    }
                    Expr::SetComparison(comparison) => {
                        Some(&comparison.subquery.outer_ref_columns)
                    }
                    _ => None,
                };
                if let Some(references) = nested {
                    for reference in references {
                        if let Expr::OuterReferenceColumn(_, column) = reference {
                            outer_columns.push(column.clone());
                        }
                    }
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
        }
        let mut outer_qualifiers = HashSet::new();
        let outputs = self.scope_output_keys(p.input.schema(), |reason| {
            not_impl_err!("Cannot scope aggregate projection {reason}")
        })?;
        for column in &outer_columns {
            if let Some(relation) = &column.relation {
                let key = self.emitted_qualifier_key(relation);
                if p.input.schema().iter().any(|(qualifier, _)| {
                    qualifier.is_some_and(|qualifier| {
                        self.emitted_qualifier_key(qualifier) == key
                    })
                }) {
                    return not_impl_err!(
                        "Cannot scope aggregate projection when outer reference {} shares an input qualifier",
                        column.flat_name()
                    );
                }
                outer_qualifiers.insert(key);
                select.preserve_outer_qualifier(
                    self.emitted_qualifier(relation)
                        .iter()
                        .map(|part| {
                            self.new_ident_quoted_if_needs(part.clone()).to_string()
                        })
                        .collect::<Vec<_>>()
                        .join("."),
                );
            } else if outputs.contains(&self.emitted_column_key(&column.name)?) {
                return not_impl_err!(
                    "Cannot scope aggregate projection when unqualified outer reference {} matches a derived output",
                    column.name
                );
            }
        }
        let alias_name = loop {
            let candidate = self.next_free_derived_aggregate_alias(select)?;
            if !outer_qualifiers.contains(&vec![self.emitted_column_key(&candidate)?]) {
                break candidate;
            }
        };
        let alias = self.new_ident_quoted_if_needs(alias_name.clone());
        self.derive(
            &named_input,
            relation,
            Some(self.new_table_alias(alias_name, vec![])),
            false,
        )?;

        // This SELECT now reads those columns from the derived table, so a
        // reference still qualified by a relation the derived table encloses binds
        // to nothing. DataFusion re-plans such SQL, but a stricter remote binder
        // rejects it, which is what breaks a federated pushdown.
        let derived_qualifiers =
            enclosed_qualifiers(p.input.schema(), |name| self.emitted_column_name(name))?;
        select.visit_expressions_in_clauses_mut(|expr| {
            if let ast::Expr::CompoundIdentifier(idents) = expr {
                let qualifier = idents
                    .iter()
                    .take(idents.len().saturating_sub(1))
                    .map(|ident| self.ident_name(ident).into_owned())
                    .collect::<Vec<_>>();
                if !outer_qualifiers.contains(&self.qualifier_key(&qualifier)) {
                    requalify_column_onto_derived_table(
                        idents,
                        &derived_qualifiers,
                        Some(&alias),
                        &|ident| self.ident_name(ident).into_owned(),
                    );
                }
            }
        });

        Ok(())
    }

    /// Whether `plan`, a `Projection`, is going to move the aggregate below it
    /// into a scope of its own rather than folding it into this SELECT.
    ///
    /// Asked in two places, which have to agree: the projection acts on it, and a
    /// sort above the projection reads it to decide what its key may name. A sort
    /// key unprojected into a grouping expression names the relation that
    /// expression reads, and once the aggregate is a scope of its own that
    /// relation is enclosed by it and binds to nothing outside.
    fn projection_scopes_its_aggregate(
        &self,
        plan: &LogicalPlan,
        select: &SelectBuilder,
    ) -> bool {
        if select.has_grouped_predicate() {
            return false;
        }
        let LogicalPlan::Projection(projection) = plan else {
            return false;
        };
        // A subquery can correlate either to this input's outputs or to an
        // enclosing query. Only the former depends on keeping this input flat.
        let reads_input = |references: &[Expr]| {
            references.iter().any(|reference| match reference {
                Expr::OuterReferenceColumn(_, column) | Expr::Column(column) => {
                    projection.input.schema().has_column(column)
                }
                _ => true,
            })
        };
        let reads_no_columns = projection.expr.iter().all(|expr| {
            matches!(
                expr.exists(|expr| Ok(match expr {
                    Expr::Column(_) => true,
                    Expr::ScalarSubquery(subquery) =>
                        reads_input(&subquery.outer_ref_columns),
                    Expr::Exists(exists) =>
                        reads_input(&exists.subquery.outer_ref_columns),
                    Expr::InSubquery(in_subquery) =>
                        reads_input(&in_subquery.subquery.outer_ref_columns),
                    Expr::SetComparison(comparison) =>
                        reads_input(&comparison.subquery.outer_ref_columns),
                    _ => false,
                })),
                Ok(false)
            )
        });
        if self.dialect.group_by_matches_select_subexpressions() && !reads_no_columns {
            return false;
        }
        let Some(agg) = find_agg_node_within_select(plan, true) else {
            return false;
        };
        if !aggregate_outputs_can_be_scoped(agg) {
            return false;
        }
        // A projection that reads none of the aggregate's outputs still needs
        // its rows: one for a global aggregate, or one per group. Keep the
        // aggregate in its own scope so constants and an empty SELECT list
        // cannot turn it into a scan of its input.
        reads_no_columns || select_list_wraps_a_grouping_expr(&projection.expr, agg)
    }

    fn derive(
        &self,
        plan: &LogicalPlan,
        relation: &mut RelationBuilder,
        alias: Option<ast::TableAlias>,
        lateral: bool,
    ) -> Result<()> {
        // A derived table is referred to by the names its schema reports, so any
        // output the projection below leaves for the engine to name has to be
        // aliased before the enclosing scope can bind it. A table alias that
        // carries a column list already names every output, so it needs nothing.
        let columns_named_by_alias = relation.has_columns_named_by_alias()
            || alias
                .as_ref()
                .is_some_and(|alias| !alias.columns.is_empty());
        let named = if columns_named_by_alias {
            None
        } else {
            name_derived_scope_outputs(plan)?
        };
        let plan = named.as_ref().unwrap_or(plan);

        let mut derived_builder = DerivedRelationBuilder::default();
        derived_builder.lateral(lateral).alias(alias).subquery({
            // Unparsing a derived table builds a whole statement, so the drain in
            // `select_to_sql_statement` would fire here and put the CTE inside
            // these parentheses. Depth says this is not the top level.
            let inner_statement = self.plan_to_sql_nested(plan)?;
            if let ast::Statement::Query(inner_query) = inner_statement {
                inner_query
            } else {
                return internal_err!(
                    "Subquery must be a Query, but found {inner_statement:?}"
                );
            }
        });
        relation.derived(derived_builder);

        Ok(())
    }

    /// Refuses to read a projection output that cannot be repeated — a volatile
    /// expression, or a subquery — through a derived table on a dialect whose engine
    /// does not fix the value there.
    ///
    /// Emitting the scope anyway would answer with rows the `SELECT` list never
    /// showed — see [`Dialect::derived_table_evaluates_volatile_outputs_once`](crate::unparser::dialect::Dialect::derived_table_evaluates_volatile_outputs_once) —
    /// so the pushdown is refused instead, which costs the pushdown and never a row.
    fn ensure_derived_table_fixes_volatile_outputs(&self) -> Result<()> {
        if self.dialect.derived_table_evaluates_volatile_outputs_once() {
            return Ok(());
        }
        unrepeatable_output_refusal(
            "for this dialect: its engine evaluates the expression again for the predicate instead of reading the value the SELECT list produced, and would return rows the predicate should have excluded",
        )
    }

    /// [`Self::ensure_derived_table_fixes_volatile_outputs`] for a sort key reading
    /// such an output: the same guarantee, refused in the key's own words.
    fn ensure_derived_table_fixes_volatile_sort_keys(&self) -> Result<()> {
        if self.dialect.derived_table_evaluates_volatile_outputs_once() {
            return Ok(());
        }
        unrepeatable_sort_key_refusal(
            "for this dialect: its engine evaluates the expression again for the key instead of reading the value the SELECT list produced, and would order the rows by a value that list never showed",
        )
    }

    /// Whether the order a sort with `fetch` produces can be observed from where it
    /// is being unparsed, which is what makes a key ordering by a second draw of an
    /// output that cannot be repeated a wrong answer rather than one of the orders
    /// the plan allows.
    ///
    /// A sort without a fetch decides nothing a reader can see when a join reads
    /// its rows, since a join leaves its output order unspecified, or in an EXISTS
    /// body, whose rows are only tested for existence, unless a row bound on that
    /// body picks some of them. A row bound makes the order decide which rows
    /// survive: the sort's own fetch, or a `LIMIT` already on an EXISTS body, which
    /// [`Self::build_exists_subquery`] then moves into a scope of its own under the
    /// build side's name. An `ORDER BY` a sort above has already put on the query
    /// does not make a lower sort unobservable: a `LIMIT` between the two keeps the
    /// rows the lower sort ranks first.
    fn sort_order_is_observable(
        fetch: Option<usize>,
        query: Option<&QueryBuilder>,
        select: &SelectBuilder,
    ) -> bool {
        if fetch.is_some() {
            return true;
        }
        if select.within_join_input() {
            return false;
        }
        if select.within_exists_body() {
            return query.is_some_and(QueryBuilder::bounds_rows);
        }
        true
    }

    /// Refuses, with `refuse`, a scope whose `exprs`, or the clauses `select`
    /// already carries ([`SelectBuilder::clause_outer_references`]), which are
    /// re-pointed onto the derived table, hold an outer reference the derived
    /// table would capture, so that it read the scope instead of the enclosing
    /// query:
    ///
    /// - an unqualified one named like an output the derived table exposes, the
    ///   fields of `scope`, on any dialect;
    /// - on a dialect that names every derived table, one spelled with an alias the
    ///   unparser invents (`derived_projection`), which the scope's table takes.
    ///
    /// Refused first is a scope exposing two outputs the dialect emits under one
    /// name ([`Self::scope_output_keys`]).
    fn ensure_scope_captures_no_outer_reference<'a>(
        &self,
        exprs: impl IntoIterator<Item = &'a Expr>,
        select: &'a SelectBuilder,
        scope: &DFSchema,
        refuse: fn(&str) -> Result<()>,
    ) -> Result<()> {
        let names_derived_table = self.dialect.requires_derived_table_alias()
            || scope.iter().any(|(qualifier, _)| qualifier.is_some());
        let outputs = self.scope_output_keys(scope, refuse)?;
        for expr in exprs.into_iter().chain(select.clause_outer_references()) {
            let mut captured = None;
            expr.apply(|node| {
                if let Expr::OuterReferenceColumn(_, column) = node {
                    let carries = match &column.relation {
                        None if outputs
                            .contains(&self.emitted_column_key(&column.name)?) =>
                        {
                            Some("the name of an output the derived table exposes")
                        }
                        Some(relation)
                            if names_derived_table
                                && Self::is_unparser_derived_alias(
                                    &self.emitted_qualifier_key(relation),
                                ) =>
                        {
                            Some("a name the unparser gives a derived table")
                        }
                        _ => None,
                    };
                    if let Some(carries) = carries {
                        captured = Some((column.flat_name(), carries));
                        return Ok(TreeNodeRecursion::Stop);
                    }
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
            if let Some((reference, carries)) = captured {
                return refuse(&format!(
                    "when the outer reference {reference} carries {carries}"
                ));
            }
        }
        Ok(())
    }

    /// Emits the empty projection `p` over an `Unnest` as the placeholder select
    /// list over a derived table, [`DERIVED_UNNEST_ROWS_ALIAS`], that projects the
    /// `Unnest`'s columns and so keeps its rows.
    ///
    /// Kept out of [`Self::select_to_sql_recursively`], whose stack frame every
    /// level of a nested plan pays for.
    fn derive_unnest_rows(
        &self,
        p: &Projection,
        select: &mut SelectBuilder,
        relation: &mut RelationBuilder,
    ) -> Result<()> {
        self.ensure_unnest_rows_captures_no_outer_reference(select)?;
        let items = self
            .empty_projection_fallback()
            .iter()
            .map(|e| self.select_item_to_sql(e))
            .collect::<Result<Vec<_>>>()?;
        select.projection(items);
        let expr = p
            .input
            .schema()
            .columns()
            .into_iter()
            .map(Expr::Column)
            .collect();
        let rows =
            LogicalPlan::Projection(Projection::try_new(expr, Arc::clone(&p.input))?);
        self.ensure_no_correlation_names_invented_alias(
            DERIVED_UNNEST_ROWS_ALIAS,
            &rows,
        )?;
        self.derive(
            &rows,
            relation,
            Some(self.new_table_alias(DERIVED_UNNEST_ROWS_ALIAS.to_string(), vec![])),
            false,
        )
    }

    /// Refuses the derived table an empty projection over an `Unnest` is emitted as
    /// when an outer reference the clauses of this `SELECT` already carry, such as
    /// the `WHERE` of an `EXISTS` body, could bind to it instead of the enclosing
    /// query.
    ///
    /// - One qualified as [`DERIVED_UNNEST_ROWS_ALIAS`] is refused: that is the
    ///   only relation name this `FROM` answers to, and it is written on every
    ///   dialect, not only one that names every derived table as
    ///   [`Self::ensure_scope_captures_no_outer_reference`] assumes.
    /// - One with no qualifier is refused whatever its name, because the columns
    ///   the derived table exposes are the ones the dialect renders the `Unnest`
    ///   as, not the plan's: Snowflake's `FLATTEN` exposes `VALUE`, which no field
    ///   of the plan is called.
    /// - A subquery a clause holds is followed to every depth, since SQL resolves
    ///   its outer references from the inside out and one no body in between binds
    ///   reaches this `FROM` too. One a body in between would bind is refused as
    ///   well, which costs that plan its pushdown and never a row.
    ///
    /// Any other qualified reference names a relation this `FROM` does not have, so
    /// it reaches the enclosing query as the plan intends.
    fn ensure_unnest_rows_captures_no_outer_reference(
        &self,
        select: &SelectBuilder,
    ) -> Result<()> {
        let alias =
            self.emitted_qualifier_key(&TableReference::bare(DERIVED_UNNEST_ROWS_ALIAS));
        let mut references = select.clause_outer_references().to_vec();
        for held in select.clause_subqueries() {
            let Some(subquery) = Self::subquery_of(held) else {
                continue;
            };
            subquery.subquery.apply_with_subqueries(|plan| {
                plan.apply_expressions(|expr| {
                    expr.apply(|node| {
                        if matches!(node, Expr::OuterReferenceColumn(..)) {
                            references.push(node.clone());
                        }
                        Ok(TreeNodeRecursion::Continue)
                    })
                })
            })?;
        }
        for expr in &references {
            let Expr::OuterReferenceColumn(_, column) = expr else {
                continue;
            };
            let carries = match &column.relation {
                None => "no qualifier, so a column the derived table exposes can take it",
                Some(relation) if self.emitted_qualifier_key(relation) == alias => {
                    "the name the unparser gives the derived table"
                }
                Some(_) => continue,
            };
            return not_impl_err!(
                "Unparsing an empty projection over an UNNEST is not supported when the outer reference {} carries {carries}",
                column.flat_name()
            );
        }
        Ok(())
    }

    /// The outputs `scope` exposes, as the statement spells them
    /// ([`Self::emitted_column_key`]): BigQuery writes an output `x*` as `x_42`, which
    /// an outer reference already named `x_42` would bind to.
    ///
    /// Two outputs spelled alike are refused, with `refuse`. The `SELECT` reading the
    /// derived table names its outputs unqualified, so it could not tell them apart —
    /// `x*` and `x_42` both read as `x_42` — even though the plan's names differ and
    /// pass the check [`super::utils::scope_sort_over_projection`] makes on them. Two
    /// outputs the plan already names alike are refused as that check words it. So
    /// are two whose emitted names agree in every byte the dialect's engine keeps of
    /// a name ([`Self::emitted_output_name_key`]): PostgreSQL keeps 63, and reading
    /// either one fails as ambiguous.
    fn scope_output_keys(
        &self,
        scope: &DFSchema,
        refuse: fn(&str) -> Result<()>,
    ) -> Result<HashSet<String>> {
        let mut keys = HashMap::with_capacity(scope.fields().len());
        let mut kept_keys = HashMap::with_capacity(scope.fields().len());
        for field in scope.fields() {
            let key = self.emitted_column_key(field.name())?;
            if let Some(first) = keys.insert(key, field.name()) {
                if first == field.name() {
                    refuse(&format!(
                        "when the projection has two outputs named {first}"
                    ))?;
                }
                refuse(&format!(
                    "when two outputs the derived table exposes are both emitted as {}",
                    self.emitted_column_name(field.name())?
                ))?;
            }
            let kept_key = self.emitted_output_name_key(field.name())?;
            if let Some(first) = kept_keys.insert(kept_key, field.name())
                && let Some(max) = self.dialect.identifier_max_length()
            {
                refuse(&format!(
                    "when two outputs the derived table exposes, {} and {}, become one name once the dialect shortens each to at most {max} bytes",
                    self.emitted_column_name(first)?,
                    self.emitted_column_name(field.name())?
                ))?;
            }
        }
        Ok(keys.into_keys().collect())
    }

    /// Refuses the derived table a sort key reading an output that cannot be
    /// repeated needs where it cannot fix the key: on a dialect that evaluates the
    /// output again, and inside a join input, which a sort reaches only with a
    /// fetch — see [`Self::sort_order_is_observable`].
    fn ensure_sort_key_scope_is_possible(&self, select: &SelectBuilder) -> Result<()> {
        self.ensure_sort_scope_is_possible(select, true, unrepeatable_sort_key_refusal)
    }

    /// [`Self::ensure_sort_key_scope_is_possible`] for any scope a sort's keys
    /// build, refused with `refuse`: the dialect gate applies only where a key
    /// reads an output that cannot be repeated, and the join-input refusal always.
    fn ensure_sort_scope_is_possible(
        &self,
        select: &SelectBuilder,
        reads_unrepeatable_output: bool,
        refuse: fn(&str) -> Result<()>,
    ) -> Result<()> {
        if reads_unrepeatable_output {
            self.ensure_derived_table_fixes_volatile_sort_keys()?;
        }
        if select.within_join_input() {
            return refuse("when the sort's fetch bounds an input of a join");
        }
        Ok(())
    }

    /// Readies this `SELECT` for the derived table a sort key reading an output that
    /// cannot be repeated builds around the plan whose schema is `hidden`: the
    /// refusals of [`Self::ensure_sort_key_scope_is_possible`] and the re-pointing
    /// of the clauses already emitted against the relations that table hides.
    fn prepare_sort_key_scope(
        &self,
        hidden: &DFSchema,
        query: &mut Option<QueryBuilder>,
        select: &mut SelectBuilder,
    ) -> Result<()> {
        self.prepare_sort_scope(
            hidden,
            query,
            select,
            true,
            unrepeatable_sort_key_refusal,
        )
    }

    /// [`Self::prepare_sort_key_scope`] for any scope a sort's keys build, with
    /// the refusals of [`Self::ensure_sort_scope_is_possible`].
    fn prepare_sort_scope(
        &self,
        hidden: &DFSchema,
        query: &mut Option<QueryBuilder>,
        select: &mut SelectBuilder,
        reads_unrepeatable_output: bool,
        refuse: fn(&str) -> Result<()>,
    ) -> Result<()> {
        self.ensure_sort_scope_is_possible(select, reads_unrepeatable_output, refuse)?;
        self.repoint_clauses_onto_derived_table(
            &enclosed_qualifiers(hidden, |name| self.emitted_column_name(name))?,
            query,
            select,
            refuse,
        )
    }

    /// Re-points the clauses this `SELECT` already carries — an ORDER BY from a sort
    /// above the node being scoped, a WHERE from a filter above that — onto the
    /// derived table about to hide `hidden_qualifiers`, the relations they were
    /// emitted against, so they read its outputs by name like the references the
    /// scope rewrites itself. A clause holding a subquery is left alone by the
    /// visitors and would keep naming a hidden relation: refused, with `refuse`.
    ///
    /// A reference left qualified reads a relation of an enclosing query, and on a
    /// dialect that names every derived table one spelled with an alias the
    /// unparser invents (`derived_projection`) would bind to the scope's own table
    /// instead: refused the same way, as
    /// [`Self::ensure_scope_captures_no_outer_reference`] refuses one in the
    /// expressions the scope places.
    fn repoint_clauses_onto_derived_table(
        &self,
        hidden_qualifiers: &EnclosedRelations,
        query: &mut Option<QueryBuilder>,
        select: &mut SelectBuilder,
        refuse: fn(&str) -> Result<()>,
    ) -> Result<()> {
        // A HAVING or QUALIFY already on this SELECT was emitted by a filter above
        // against the aggregate or window the derived table is about to enclose,
        // and it cannot be lifted: the expression it reads is nameable only in
        // the SELECT that computes it. Re-pointing its references would leave it
        // outside, reading names the derived table does not expose.
        if select.has_grouped_predicate() {
            return refuse(
                "when a HAVING or QUALIFY above it reads an aggregate or window the derived table would hide",
            );
        }
        let names_derived_table =
            self.dialect.requires_derived_table_alias() || !hidden_qualifiers.is_empty();
        let mut captured = None;
        let mut repoint = |expr: &mut ast::Expr| {
            if let ast::Expr::CompoundIdentifier(idents) = expr {
                requalify_column_onto_derived_table(
                    idents,
                    hidden_qualifiers,
                    None,
                    &|ident| self.ident_name(ident).into_owned(),
                );
                if names_derived_table
                    && captured.is_none()
                    && let Some((_, qualifier)) = idents.split_last()
                    && Self::is_unparser_derived_alias(
                        &self.qualifier_key(
                            &qualifier
                                .iter()
                                .map(|ident| self.ident_name(ident).into_owned())
                                .collect::<Vec<_>>(),
                        ),
                    )
                {
                    captured = Some(
                        idents
                            .iter()
                            .map(|ident| ident.value.as_str())
                            .collect::<Vec<_>>()
                            .join("."),
                    );
                }
                // A reference reduced to its bare column is a plain identifier,
                // the node the planner reads a one-part name as.
                if idents.len() == 1 {
                    let ident = idents.remove(0);
                    *expr = ast::Expr::Identifier(ident);
                }
            }
        };
        let mut skipped = select.visit_expressions_in_clauses_mut(&mut repoint);
        if let Some(query) = query.as_mut() {
            skipped |= query.visit_order_by_mut(&mut repoint);
        }
        if skipped {
            return refuse("when a clause above it holds a subquery");
        }
        if let Some(reference) = captured {
            return refuse(&format!(
                "when the outer reference {reference} carries a name the unparser gives a derived table"
            ));
        }
        Ok(())
    }

    /// Unparses one input of a join into the shared `select`, marked as such for
    /// the duration — see [`SelectBuilder::within_join_input`].
    fn walk_join_input(
        &self,
        plan: &LogicalPlan,
        query: &mut Option<QueryBuilder>,
        select: &mut SelectBuilder,
        relation: &mut RelationBuilder,
    ) -> Result<()> {
        select.enter_join_input();
        let walked = self.select_to_sql_recursively(plan, query, select, relation);
        select.exit_join_input();
        walked
    }

    /// The `SELECT` items one input of a join contributes to the shared list,
    /// taken from what its walk set. That walk wrote the input's relations into
    /// `input_relation` and, for a left input, into the `FROM`'s joins from
    /// position `input_joins_from` on.
    ///
    /// An input whose walk set nothing (a scan with no projection, reached
    /// directly or through a filter) or only an unqualified `*` (an aliased
    /// scan) reads every column of the relations its walk wrote; beside another
    /// relation neither form stands for exactly those, so the list the join
    /// assembled would not line up with the plan's schema — a consumer reading
    /// by position gets the other input's columns under this one's names, and a
    /// dialect that rejects an empty list gets a parse error. Such an input
    /// contributes one `q.*` per relation its walk wrote, in `FROM` order, or a
    /// bare `*` when it is the only relation the `FROM` holds (the probe side of
    /// an EXISTS-style join). An unqualified `*` inside a longer list (a window
    /// input's) is narrowed the same way in place. The relations are read from
    /// the `FROM` rather than from the plan, so whatever the walk derived or
    /// renamed on the way — a window's derived input, an alias that renames only
    /// the first relation of a join — is read under the name the `*` read it by.
    ///
    /// The `q.*` form stays even when every input reads whole relations: a bare
    /// `*` would also read a column-less input's hidden columns, and under
    /// `USING` merge the key columns the plan keeps apart (see
    /// [`Self::join_select_list`] for where it stands in). An input that lists
    /// its own columns is returned as it was set, and one with no columns
    /// contributes nothing beside another relation (spiceai/spiceai#14738).
    fn join_input_select_items(
        &self,
        input: &LogicalPlan,
        alone_in_from: bool,
        input_relation: &RelationBuilder,
        input_joins_from: Option<usize>,
        select: &mut SelectBuilder,
    ) -> Result<Vec<ast::SelectItem>> {
        let items = select.pop_projections();
        if input.schema().fields().is_empty() {
            // The input has no columns, so its items are the placeholder a dialect
            // that rejects an empty list needs (`SELECT 1`). Beside another relation
            // the placeholder would be a column the plan does not have; alone, it is
            // the whole list.
            return Ok(if alone_in_from { items } else { vec![] });
        }
        // Nothing, or an unqualified `*`: the input names no column of its own.
        let names_no_column = match items.as_slice() {
            [] => true,
            [item] => is_unqualified_wildcard(item),
            _ => false,
        };
        if alone_in_from {
            return Ok(if names_no_column {
                vec![ast::SelectItem::Wildcard(
                    ast::WildcardAdditionalOptions::default(),
                )]
            } else {
                items
            });
        }
        if !names_no_column && !items.iter().any(is_unqualified_wildcard) {
            return Ok(items);
        }
        Self::refuse_wildcard_over_a_mark(input)?;
        let input_from = self.relations_in_from(
            input_relation,
            input_joins_from.map_or(&[][..], |from| select.last_from_joins_since(from)),
        );
        let relation_items = Self::qualified_wildcards(&input_from)?;
        if names_no_column {
            return Ok(relation_items);
        }
        Ok(items
            .into_iter()
            .flat_map(|item| {
                if is_unqualified_wildcard(&item) {
                    relation_items.clone()
                } else {
                    vec![item]
                }
            })
            .collect())
    }

    /// A mark join lists its probe's columns and not the mark it adds
    /// (spiceai/spiceai#15220), so an input whose output still carries the
    /// mark is not read by its relations' columns; it is refused rather than
    /// narrowed to them. The mark is told by its name, which an alias above
    /// keeps while requalifying it, and a name too many costs a pushdown, not
    /// a column.
    fn refuse_wildcard_over_a_mark(input: &LogicalPlan) -> Result<()> {
        if !input
            .schema()
            .fields()
            .iter()
            .any(|field| field.name() == "mark")
        {
            return Ok(());
        }
        let holds_a_mark_join = input.exists(|node| {
            Ok(matches!(
                node,
                LogicalPlan::Join(join)
                    if matches!(join.join_type, JoinType::LeftMark | JoinType::RightMark)
            ))
        })?;
        if holds_a_mark_join {
            return not_impl_err!(
                "Unparsing a join input that holds a mark join is only supported below a projection: read through `*`, its columns are its relations', and the mark it adds is not among them"
            );
        }
        Ok(())
    }

    /// The relations a stretch of the `FROM` introduces: `relation`, then
    /// each of `joins`, in `FROM` order.
    fn relations_in_from(
        &self,
        relation: &RelationBuilder,
        joins: &[ast::Join],
    ) -> FromRelations {
        let mut from = FromRelations::default();
        // A walk that wrote no relation (a bare `UNION` replaces the
        // statement's body; an empty relation builds to nothing) adds none. A
        // builder left incomplete fails where the `FROM` itself is built.
        if let Ok(Some(factor)) = relation.build() {
            self.collect_from_relations(&factor, &mut from);
        }
        self.collect_joined_relations(joins, &mut from);
        from
    }

    fn collect_joined_relations(&self, joins: &[ast::Join], from: &mut FromRelations) {
        for join in joins {
            from.merges_columns |= join_merges_columns(&join.join_operator);
            self.collect_from_relations(&join.relation, from);
        }
    }

    /// Adds the relations `factor` introduces to `from`, each with the
    /// qualifier it answers to: a parenthesised join with no alias of its own
    /// keeps the names of the relations inside it, a table with no alias
    /// answers to its own name as the dialect qualifies a column of it (see
    /// [`Self::emitted_qualifier`]), and anything else to its alias, if it has
    /// one.
    #[cfg_attr(feature = "recursive_protection", recursive::recursive)]
    fn collect_from_relations(
        &self,
        factor: &ast::TableFactor,
        from: &mut FromRelations,
    ) {
        let alias = match factor {
            ast::TableFactor::NestedJoin {
                table_with_joins,
                alias: None,
            } => {
                self.collect_from_relations(&table_with_joins.relation, from);
                self.collect_joined_relations(&table_with_joins.joins, from);
                return;
            }
            ast::TableFactor::Table {
                name, alias: None, ..
            } => {
                let name = if self.dialect.full_qualified_col() {
                    name.clone()
                } else {
                    ast::ObjectName(name.0.last().cloned().into_iter().collect())
                };
                from.qualifiers.push(Some(name));
                return;
            }
            ast::TableFactor::Table { alias, .. }
            | ast::TableFactor::Derived { alias, .. }
            | ast::TableFactor::NestedJoin { alias, .. }
            | ast::TableFactor::UNNEST { alias, .. }
            | ast::TableFactor::Function { alias, .. }
            | ast::TableFactor::TableFunction { alias, .. } => alias.as_ref(),
            _ => None,
        };
        from.qualifiers
            .push(alias.map(|alias| ast::ObjectName::from(vec![alias.name.clone()])));
    }

    /// One `q.*` per relation of `from`, in its order.
    fn qualified_wildcards(from: &FromRelations) -> Result<Vec<ast::SelectItem>> {
        if from.qualifiers.is_empty() {
            return not_impl_err!(
                "Unparsing a join input that reads every column with `*` is only supported when the input writes a relation into the FROM"
            );
        }
        from.qualifiers
            .iter()
            .map(|qualifier| {
                let Some(qualifier) = qualifier else {
                    return not_impl_err!(
                        "Unparsing a join input that reads every column with `*` is only supported when every relation it writes into the FROM has a name to qualify `*` by"
                    );
                };
                Ok(ast::SelectItem::QualifiedWildcard(
                    ast::SelectItemQualifiedWildcardKind::ObjectName(qualifier.clone()),
                    ast::WildcardAdditionalOptions::default(),
                ))
            })
            .collect()
    }

    /// The list a join with no projection above it emits: its inputs' items in
    /// the plan's order, read against the relations of its `FROM` — `relation`
    /// and the joins appended from position `joins_from` on.
    ///
    /// A `q.*` reads every relation of the `FROM` that answers to `q`, and two
    /// can answer to the same one: `main.l AS t` and `other.t` are both `t` to
    /// a dialect that qualifies by table name alone, so `t.*` reads both of
    /// them (SQLite) or is refused as ambiguous (DuckDB). Where the list is one
    /// `q.*` per relation, in `FROM` order, and no join merges the columns it
    /// joins on, it reads every column of every relation once, in order —
    /// which is what a bare `*` reads, so the list is that `*`. Anywhere else
    /// no list of wildcards reads the plan's columns, and telling the
    /// relations apart needs an alias the `FROM` does not give them, so the
    /// join is refused. Only wildcards are checked: a column reference
    /// qualified by a colliding name is as ambiguous, here and in `ON` or
    /// `WHERE`, and is left as it was.
    fn join_select_list(
        &self,
        left: Vec<ast::SelectItem>,
        right: Vec<ast::SelectItem>,
        relation: &RelationBuilder,
        joins_from: usize,
        select: &SelectBuilder,
    ) -> Result<Vec<ast::SelectItem>> {
        if left.is_empty() && right.is_empty() {
            // Neither input has a column, so neither contributed one: the join's
            // output has none either, and takes the same placeholder a projection
            // of nothing does.
            return self
                .empty_projection_fallback()
                .iter()
                .map(|e| self.select_item_to_sql(e))
                .collect();
        }
        let items: Vec<_> = left.into_iter().chain(right).collect();
        if !items
            .iter()
            .any(|item| qualified_wildcard_name(item).is_some())
        {
            return Ok(items);
        }
        let from =
            self.relations_in_from(relation, select.last_from_joins_since(joins_from));
        let keys: Vec<Option<Vec<String>>> = from
            .qualifiers
            .iter()
            .map(|qualifier| qualifier.as_ref().map(|q| self.object_name_key(q)))
            .collect();
        // A `q.*` answers to every relation whose name ends in `q`: `t.*` reads
        // `other.t` as readily as an alias `t`. Each suffix is counted once, so
        // an item is checked without scanning every relation again.
        let mut answering: HashMap<&[String], usize> = HashMap::new();
        for key in keys.iter().flatten() {
            for start in 0..key.len() {
                *answering.entry(&key[start..]).or_default() += 1;
            }
        }
        let item_keys: Vec<Option<Vec<String>>> = items
            .iter()
            .map(|item| qualified_wildcard_name(item).map(|q| self.object_name_key(q)))
            .collect();
        let Some(colliding) = items.iter().zip(&item_keys).find_map(|(item, key)| {
            let relations = answering.get(key.as_ref()?.as_slice())?;
            if *relations > 1 {
                qualified_wildcard_name(item)
            } else {
                None
            }
        }) else {
            return Ok(items);
        };
        let reads_each_relation_once =
            !from.merges_columns && item_keys == keys && keys.iter().all(Option::is_some);
        if reads_each_relation_once {
            return Ok(vec![ast::SelectItem::Wildcard(
                ast::WildcardAdditionalOptions::default(),
            )]);
        }
        not_impl_err!(
            "Unparsing a join whose select list reads {colliding}.* is not supported when more than one relation of its FROM answers to {colliding}"
        )
    }

    /// `name` in the form two qualifiers are compared by (see
    /// [`Self::identifier_comparison_key`]).
    fn object_name_key(&self, name: &ast::ObjectName) -> Vec<String> {
        name.0
            .iter()
            .map(|part| match part.as_ident() {
                Some(ident) => self.identifier_comparison_key(&self.ident_name(ident)),
                None => part.to_string(),
            })
            .collect()
    }

    // The helpers below keep the join arms' bookkeeping out of
    // `select_to_sql_recursively_inner`: every local there takes a slot in the
    // frame each level of the plan walk pays for, so its size bounds how deep a
    // plan an unoptimised build can unparse on a given stack.

    /// [`Self::walk_join_input`], counted as an input the join null-extends
    /// when `null_extended` — see [`SelectBuilder::in_null_extended_join_input`].
    fn walk_possibly_null_extended_join_input(
        &self,
        null_extended: bool,
        plan: &LogicalPlan,
        query: &mut Option<QueryBuilder>,
        select: &mut SelectBuilder,
        relation: &mut RelationBuilder,
    ) -> Result<()> {
        if null_extended {
            select.enter_null_extended_join_input();
        }
        let walked = self.walk_join_input(plan, query, select, relation);
        if null_extended {
            select.leave_null_extended_join_input();
        }
        walked
    }

    /// Walks a regular join's right input into `right_relation`, and returns
    /// what that walk contributed to the shared `WHERE` when it belongs in
    /// this join's `ON` instead.
    ///
    /// A LEFT JOIN null-extends its right input, so a predicate a nested join
    /// there contributes to the shared `WHERE` would discard the left rows this
    /// join preserves; it belongs in this join's `ON`. Below a FULL JOIN's
    /// input, as on the left, the marked walk keeps every predicate scoped, so
    /// there is nothing to relocate.
    ///
    /// The predicate already there stays in place for the walk: a mark join in
    /// this input rewrites the mark it produces wherever that predicate reads
    /// it, which it can only do where the predicate is. What the walk adds is
    /// `AND`ed on after it, so it is told apart by position.
    fn walk_right_join_input(
        &self,
        join_type: JoinType,
        enclosed_by_full_join: bool,
        right_plan: &LogicalPlan,
        query: &mut Option<QueryBuilder>,
        select: &mut SelectBuilder,
        right_relation: &mut RelationBuilder,
    ) -> Result<Option<ast::Expr>> {
        let contribution_is_hoisted =
            join_type == JoinType::Left && !enclosed_by_full_join;
        let outer_conjuncts_before = if contribution_is_hoisted {
            select.selection_conjunct_count()
        } else {
            0
        };
        select.enter_right_join_input();
        let walked = self.walk_possibly_null_extended_join_input(
            matches!(join_type, JoinType::Left | JoinType::Full),
            right_plan,
            query,
            select,
            right_relation,
        );
        select.leave_right_join_input();
        walked?;
        if !contribution_is_hoisted {
            return Ok(None);
        }
        Self::take_contribution_for_on(select, outer_conjuncts_before, "LEFT JOIN")
    }

    /// Splits off what the walk of an input `outer_join` null-extends `AND`ed
    /// onto the shared `WHERE` after its first `kept` conjuncts, to be folded
    /// into that join's `ON`.
    ///
    /// A subquery is refused in `ON` by some dialects, which is why an inner
    /// join moves such a conjunct to `WHERE` — the clause the outer join cannot
    /// use for its null-extended input. It is refused rather than folded into
    /// `ON`.
    fn take_contribution_for_on(
        select: &mut SelectBuilder,
        kept: usize,
        outer_join: &str,
    ) -> Result<Option<ast::Expr>> {
        let contributed = select.take_selection_added_after(kept);
        if contributed
            .as_ref()
            .is_some_and(super::ast::contains_subquery)
        {
            return not_impl_err!(
                "Unparsing a {outer_join} input that is a join with a subquery predicate on its own inputs is not supported"
            );
        }
        Ok(contributed)
    }

    /// A subquery conjunct an outer join's `ON` moves onto one input's own
    /// scope needs a derived table that keeps the input's names addressable; a
    /// joined input has no single name for that, so it is refused rather than
    /// wrapped anonymously.
    fn refuse_scoped_subquery_on_joined_input(
        scoped: &[Expr],
        input: &LogicalPlan,
    ) -> Result<()> {
        if !scoped.is_empty() && Self::is_joined_relation(input) {
            return not_impl_err!(
                "Unparsing an outer join's subquery predicate scoped onto a joined input is not supported"
            );
        }
        Ok(())
    }

    /// Attaches `join` to the left side its join walked: appended to the shared
    /// `FROM`, or — for a join that is another join's right input, whose left
    /// side was walked into the relation the enclosing join handed down — in
    /// place of that left side, as a parenthesised joined table.
    fn attach_join(
        select: &mut SelectBuilder,
        relation: &mut RelationBuilder,
        is_right_join_input: bool,
        join: ast::Join,
    ) -> Result<()> {
        if !is_right_join_input {
            let mut from = select.pop_from().unwrap();
            from.push_join(join);
            select.push_from(from);
            return Ok(());
        }
        let Ok(Some(left_side)) = relation.build() else {
            return internal_err!("Failed to build the left relation of a nested join");
        };
        relation.nested_join(
            ast::TableWithJoins {
                relation: left_side,
                joins: vec![join],
            },
            None,
        );
        Ok(())
    }

    /// [`Self::and_into_join_constraint`] for each input's hoisted predicate in
    /// turn, returning to the shared `WHERE` what cannot be appended.
    fn and_hoisted_into_join_constraint(
        mut constraint: ast::JoinConstraint,
        hoisted: [Option<ast::Expr>; 2],
        select: &mut SelectBuilder,
    ) -> ast::JoinConstraint {
        for predicate in hoisted {
            let (anded, unhoistable) =
                Self::and_into_join_constraint(constraint, predicate);
            select.selection(unhoistable);
            constraint = anded;
        }
        constraint
    }

    /// A mark join's mark is replaced by `EXISTS` wherever the enclosing query
    /// reads it, and `EXISTS` is never NULL. On an input an outer join
    /// null-extends the mark is NULL for the rows that join adds, so `NOT
    /// x.mark` or `x.mark IS NULL` above it would keep or drop those rows
    /// differently from the plan. Refused there; computing the mark inside a
    /// derived input the outer join null-extends is the lift.
    fn refuse_mark_join_on_null_extended_input(
        select: &SelectBuilder,
        join_type: JoinType,
    ) -> Result<()> {
        if select.in_null_extended_join_input()
            && matches!(join_type, JoinType::LeftMark | JoinType::RightMark)
        {
            return not_impl_err!(
                "Unparsing a mark join as an input an outer join null-extends is not supported"
            );
        }
        Ok(())
    }

    /// Derives `plan`, an aliased join that is another join's right input,
    /// under `plan_alias` as a scope of its own (see the `SubqueryAlias` arm),
    /// with its columns as that side's select items.
    fn derive_aliased_joined_right_input(
        &self,
        plan_alias: &SubqueryAlias,
        plan: &LogicalPlan,
        columns: Vec<Ident>,
        select: &mut SelectBuilder,
        relation: &mut RelationBuilder,
    ) -> Result<()> {
        if !select.already_projected() {
            let items = plan_alias
                .schema
                .columns()
                .into_iter()
                .map(|column| self.select_item_to_sql(&Expr::Column(column)))
                .collect::<Result<Vec<_>>>()?;
            select.projection(items);
        }
        // A dialect that refuses a column list on a table alias gets the names
        // inside the derived table instead, as the other derived paths do.
        if !columns.is_empty() && !self.dialect.supports_column_alias_in_table_alias() {
            let Ok(rewritten_plan) =
                inject_column_aliases_into_subquery(plan.clone(), columns)
            else {
                return internal_err!("Failed to transform SubqueryAlias plan");
            };
            return self.derive(
                &rewritten_plan,
                relation,
                Some(self.new_table_alias(plan_alias.alias.table().to_string(), vec![])),
                false,
            );
        }
        self.derive(
            plan,
            relation,
            Some(self.new_table_alias(plan_alias.alias.table().to_string(), columns)),
            false,
        )
    }

    /// Unparses `plan`, which ends in an aggregate stacked below the one this
    /// SELECT already carries, as a derived table, and rewrites this SELECT's
    /// references to the relations it encloses onto its name.
    fn derive_stacked_aggregate(
        &self,
        plan: &LogicalPlan,
        select: &mut SelectBuilder,
        relation: &mut RelationBuilder,
    ) -> Result<()> {
        // The derived table always carries an alias, even for a dialect that
        // would not require one, so this SELECT has a name to address its
        // columns through. A bare column name would do only where the derived
        // table is the SELECT's sole relation, which is not true under a join.
        //
        // The alias is numbered per SELECT because a join walks both of
        // its sides with this one builder, so both sides can derive an
        // aggregate into the same FROM clause. A fixed name would repeat
        // there, and since each side requalifies its own references onto
        // its own alias, the two sides' distinct columns would collapse
        // onto a single qualifier.
        let alias_name = self.next_free_derived_aggregate_alias(select)?;
        let alias = self.new_ident_quoted_if_needs(alias_name.clone());
        self.derive(
            plan,
            relation,
            Some(self.new_table_alias(alias_name, vec![])),
            false,
        )?;

        // This SELECT now reads those columns from the derived table, so a
        // reference still qualified by a relation the derived table encloses
        // binds to nothing. DataFusion re-plans such SQL, but a stricter remote
        // binder rejects it, which is what breaks a federated pushdown.
        let derived_qualifiers =
            enclosed_qualifiers(plan.schema(), |name| self.emitted_column_name(name))?;
        select.visit_expressions_in_clauses_mut(|expr| {
            if let ast::Expr::CompoundIdentifier(idents) = expr {
                requalify_column_onto_derived_table(
                    idents,
                    &derived_qualifiers,
                    Some(&alias),
                    &|ident| self.ident_name(ident).into_owned(),
                );
            }
        });

        Ok(())
    }

    /// Unparses `plan`, which ends in an aggregate this SELECT does not compute (a
    /// join input's), as a derived table of its own, so the grouping is kept.
    ///
    /// The derived table's name and outputs are in scope for every clause of this
    /// SELECT — including a join's `ON`, which is built after its inputs are
    /// walked — and for the subqueries inside them. A correlated reference reads
    /// them instead of the enclosing query if it is spelled like either, so the
    /// name is one no relation and no correlated reference in the statement uses:
    /// the relation the outputs come from, where [`Self::derived_table_relation_name`]
    /// finds it safe, otherwise the first free numbered name. A correlated
    /// reference that names no relation and is spelled like an output, as the
    /// dialect's engine keeps names, would bind to it: the derived table is
    /// refused then, and when the statement's correlated references are unknown.
    fn derive_unclaimed_aggregate(
        &self,
        plan: &LogicalPlan,
        select: &mut SelectBuilder,
        relation: &mut RelationBuilder,
    ) -> Result<()> {
        // Outputs the engine would read as one name are ambiguous to the SELECT
        // reading them.
        // A grouping set's derived table would have to list its grouping columns
        // without the internal grouping id, which its SELECT list cannot do.
        let mut node = plan;
        while !matches!(node, LogicalPlan::Aggregate(_)) {
            match node.inputs().as_slice() {
                [input] => node = input,
                _ => break,
            }
        }
        if let LogicalPlan::Aggregate(agg) = node
            && matches!(agg.group_expr.as_slice(), [Expr::GroupingSet(_)])
        {
            return unclaimed_aggregate_refusal("when it groups by grouping sets");
        }
        self.scope_output_keys(plan.schema(), unclaimed_aggregate_refusal)?;
        let Some(names) = self.statement_names.get() else {
            return unclaimed_aggregate_refusal(
                "outside a statement whose correlated references are known",
            );
        };
        for field in plan.schema().fields() {
            if names
                .unqualified_outer_columns
                .contains(&self.emitted_output_name_key(field.name())?)
            {
                return unclaimed_aggregate_refusal(&format!(
                    "when a correlated reference that names no relation is spelled like its output {}",
                    self.emitted_column_name(field.name())?
                ));
            }
        }
        // This SELECT reads a qualified output by its relation's name, which the
        // derived table keeps only when it takes that name; under another, the
        // reference would bind to nothing, or to another relation of the name.
        if let Some(name) = self.derived_table_relation_name(plan) {
            return self.derive(
                plan,
                relation,
                Some(self.new_table_alias(name, vec![])),
                false,
            );
        }
        if let Some(qualified) = plan.schema().iter().find_map(|(qualifier, field)| {
            qualifier.map(|q| format!("{q}.{}", field.name()))
        }) {
            return unclaimed_aggregate_refusal(&format!(
                "when its output {qualified} is read by a relation's name the derived table cannot take"
            ));
        }
        let alias = self.next_free_derived_aggregate_alias(select)?;
        self.derive_with_dialect_alias(&alias, plan, relation, false, vec![])
    }

    /// Refuses a derived table over `plan` the name `alias` the unparser invents
    /// for it when a correlated reference outside `plan` names a relation spelled
    /// the same, as the dialect's engine keeps names: in the derived table's
    /// scope, the reference would read the derived table instead. One inside
    /// `plan` cannot see the derived table's own name.
    fn ensure_no_correlation_names_invented_alias(
        &self,
        alias: &str,
        plan: &LogicalPlan,
    ) -> Result<()> {
        let Some(names) = self.statement_names.get() else {
            return Ok(());
        };
        let key = self.relation_name_key(alias);
        let Some(&in_statement) = names.outer_qualifiers.get(&key) else {
            return Ok(());
        };
        let inside = self
            .outer_qualifier_counts(plan, |_| Ok(()))?
            .remove(&key)
            .unwrap_or(0);
        if in_statement > inside {
            return not_impl_err!(
                "Unparsing a derived table is not supported when a correlated reference names a relation {alias}, the name the unparser gives the derived table"
            );
        }
        Ok(())
    }

    /// Refuses a derived table over `plan` whose outputs a relation `t`
    /// qualifies when a field access above it reads a field of a column `t`.
    ///
    /// References above read those outputs as `t.a`, and the field access is
    /// written `t.a` too. Named `t`, the derived table answers the field path
    /// with its column `a`; named anything else, it leaves the qualified
    /// references to bind to the field. Neither keeps both.
    fn ensure_no_output_relation_is_named_like_a_field_column(
        &self,
        plan: &LogicalPlan,
    ) -> Result<()> {
        for (qualifier, _) in plan.schema().iter() {
            if let Some(qualifier) = qualifier
                && self.field_column_meets_derived_table(qualifier.table(), plan)?
            {
                return not_impl_err!(
                    "Unparsing a derived table is not supported when its outputs come from a relation {qualifier} and a field access above it reads a column of that name"
                );
            }
        }
        Ok(())
    }

    /// `alias`, or where [`Self::derived_table_name_is_taken`] finds it taken,
    /// the first of `alias_1`, `alias_2`, … that is not. Two relations of one
    /// name in a `FROM` are an error, and a struct column of the name lets a
    /// field path above read the derived table's column instead.
    ///
    /// Each taken candidate is a distinct name the statement holds, so one of
    /// the first that many plus one is free unless the dialect's identifier
    /// length limit cuts the counter off and every candidate reads as `alias`:
    /// refused.
    fn free_derived_table_alias(
        &self,
        alias: &str,
        plan: &LogicalPlan,
    ) -> Result<String> {
        if !self.derived_table_name_is_taken(alias, plan)? {
            return Ok(alias.to_string());
        }
        let taken = self
            .statement_names
            .get()
            .map_or(0, |names| names.relations.len() + names.field_columns.len());
        let key = self.relation_name_key(alias);
        for counter in FIRST_ALIAS_COUNTER..=FIRST_ALIAS_COUNTER + taken {
            let candidate = renumbered_derived_table_alias(alias, counter);
            if self.relation_name_key(&candidate) == key {
                break;
            }
            if !self.derived_table_name_is_taken(&candidate, plan)? {
                return Ok(candidate);
            }
        }
        not_impl_err!(
            "Unparsing a derived table is not supported when the statement already uses the name {alias} and the dialect's identifier length leaves no room for a numbered one"
        )
    }

    /// Unparses `plan` as a derived table the unparser names itself: after the
    /// relation its outputs come from where [`Self::derived_table_relation_name`]
    /// finds that safe, otherwise `alias`.
    ///
    /// A derived table whose outputs carry a relation's name is named on every
    /// dialect, also one whose engine accepts a derived table without a name. A
    /// plan decoded from Substrait, which has no subquery alias, reaches here with
    /// references above the derived table that still name the relation inside it,
    /// in the `SELECT` list, a join's `ON`, and the `EXISTS` a semi join becomes.
    /// Only a name keeps all of them bound; stripping their qualifiers would let
    /// one inside an `EXISTS` bind to the subquery's own relation. A derived table
    /// whose outputs carry no relation's name cannot be read by one, and stays
    /// unnamed where the dialect allows it.
    fn derive_with_dialect_alias(
        &self,
        alias: &str,
        plan: &LogicalPlan,
        relation: &mut RelationBuilder,
        lateral: bool,
        columns: Vec<Ident>,
    ) -> Result<()> {
        self.derive_with_alias_when_named(
            || Ok(alias.to_string()),
            plan,
            relation,
            lateral,
            columns,
        )
    }

    /// [`Self::derive_with_dialect_alias`], taking the invented alias from
    /// `alias` only once the derived table is to carry one, so a generator
    /// whose names a statement can exhaust is not asked for a name the derived
    /// table never takes.
    fn derive_with_alias_when_named(
        &self,
        alias: impl FnOnce() -> Result<String>,
        plan: &LogicalPlan,
        relation: &mut RelationBuilder,
        lateral: bool,
        columns: Vec<Ident>,
    ) -> Result<()> {
        self.ensure_no_output_relation_is_named_like_a_field_column(plan)?;
        if !lateral
            && columns.is_empty()
            && let Some(name) = self.derived_table_relation_name(plan)
        {
            return self.derive(
                plan,
                relation,
                Some(self.new_table_alias(name, vec![])),
                false,
            );
        }
        let read_by_a_relation_name = plan
            .schema()
            .iter()
            .any(|(qualifier, _)| qualifier.is_some());
        if self.dialect.requires_derived_table_alias()
            || !columns.is_empty()
            || read_by_a_relation_name
        {
            let alias = self.free_derived_table_alias(&alias()?, plan)?;
            self.ensure_no_correlation_names_invented_alias(&alias, plan)?;
            self.derive(
                plan,
                relation,
                Some(self.new_table_alias(alias, columns)),
                lateral,
            )
        } else {
            self.derive(plan, relation, None, lateral)
        }
    }

    /// Whether the subtree carrying a row limit needs a `SELECT` of its own.
    ///
    /// The walk is top-down, so any predicate already on `select` came from a
    /// node visited earlier. `WHERE`, `HAVING` and `QUALIFY` are all evaluated
    /// before `LIMIT`/`OFFSET`, while a plan that puts a filter above a limit
    /// says the opposite: the limit runs first and the predicate filters what
    /// it produced. Keeping both in one `SELECT` therefore states the reverse
    /// of the plan, and can return rows the plan excludes.
    ///
    /// A `WHERE` can stay in the enclosing query while the limited subtree
    /// moves into a derived table. `HAVING` and `QUALIFY` cannot: they name an
    /// aggregate or window expression that only the `SELECT` computing it can
    /// name. Refuse those rather than emit the reversed form — but only when
    /// the grouping they filter is in fact below this limit. Join inputs are
    /// walked with one shared `SelectBuilder`, so a predicate on it may have
    /// come from a sibling input rather than from an ancestor of this node.
    fn row_limit_needs_own_scope(
        plan: &LogicalPlan,
        select: &SelectBuilder,
    ) -> Result<bool> {
        if select.has_grouped_predicate()
            && (find_agg_node_within_select(plan, select.already_projected()).is_some()
                || find_window_nodes_within_select(
                    plan,
                    None,
                    select.already_projected(),
                )
                .is_some())
        {
            return not_impl_err!(
                "Unparsing a HAVING or QUALIFY predicate that is applied after a row limit is not supported"
            );
        }
        Ok(select.has_selection())
    }

    /// Unparses a `Limit` as a derived table, so the `WHERE` already on the
    /// enclosing `SELECT` applies to the limited rows rather than to the rows
    /// feeding the limit.
    ///
    /// The derived table takes the name of the relation it reads, because the
    /// predicate staying outside is still qualified by that name, and its
    /// columns are listed explicitly: a wildcard would expand to every
    /// relation in the enclosing `FROM`, not to this one's contribution.
    ///
    /// Both of those need the derived table's output columns to be exactly the
    /// relation's own columns, under their own names — which is why only a
    /// scan, and the clauses that can wrap one without renaming anything, are
    /// accepted here. A projection may emit a column the derived query never
    /// names (an unaliased expression) or two columns that differ only by a
    /// qualifier SQL cannot carry across the boundary; a join, union or
    /// aggregate has no single name for the alias to take. Those are refused,
    /// which costs the pushdown but never the rows.
    ///
    /// `order_restated_above` says the enclosing query has an `ORDER BY` of its
    /// own, so a sort directly under the limit may move inside too.
    fn derive_row_limited_scope(
        &self,
        plan: &LogicalPlan,
        select: &mut SelectBuilder,
        relation: &mut RelationBuilder,
        order_restated_above: bool,
    ) -> Result<()> {
        let table_ref = if order_restated_above {
            Self::limited_relation_through_sort_of(plan)
        } else {
            Self::limited_relation_of(plan)
        };
        let Some(table_ref) = table_ref else {
            return not_impl_err!(
                "Unparsing a row limit in a scope of its own is only supported when the limited input is a single table scan"
            );
        };

        // Only the last component survives as an alias, so a predicate spelled
        // with the full path would be left pointing at a name that is gone.
        if self.dialect.full_qualified_col() && table_ref.to_vec().len() > 1 {
            return not_impl_err!(
                "Unparsing a row limit in a scope of its own is not supported for a qualified table name on a dialect that spells columns in full"
            );
        }

        // A scan can project no columns at all, which every other empty
        // projection in this unparser renders as `SELECT 1`. There is no
        // column list to name a derived table's output with here, so refuse.
        // (Two columns of one name cannot arrive: `DFSchema` rejects a scan
        // with a duplicate qualified field.)
        let fields = plan.schema().fields();
        if fields.is_empty() {
            return not_impl_err!(
                "Unparsing a row limit in a scope of its own is not supported for an input projecting no columns"
            );
        }

        // The subtree moves into a statement of its own, so this `SELECT` no
        // longer receives a projection from the nodes below it.
        if !select.already_projected() {
            let items = fields
                .iter()
                .map(|field| {
                    self.select_item_to_sql(&Expr::Column(Column::new(
                        Some(table_ref.clone()),
                        field.name(),
                    )))
                })
                .collect::<Result<Vec<_>>>()?;
            select.projection(items);
        }

        self.derive(
            plan,
            relation,
            Some(self.new_table_alias(table_ref.table().to_string(), vec![])),
            false,
        )
    }

    /// Whether a `Limit` bounds its rows: it skips rows, or fetches a count. A
    /// `Limit` that does neither (`OFFSET 0`, `LIMIT NULL`) passes its input
    /// through unchanged.
    fn limit_bounds_rows(limit: &datafusion_expr::Limit) -> Result<bool> {
        Ok(!matches!(limit.get_skip_type()?, SkipType::Literal(0))
            || !matches!(limit.get_fetch_type()?, FetchType::Literal(None)))
    }

    /// Combines a `Limit` with a row limit directly below it: another `Limit`,
    /// or a `Sort`'s fetch. Both bound the same rows in the same order, so one
    /// `LIMIT`/`OFFSET` states them both, merged by the optimizer's own rule.
    /// Returns the `Limit` to unparse in their place, over the inner node's
    /// input (or over the sort, without its fetch), or `None` when there is
    /// nothing to merge or a bound is not a literal.
    fn merge_stacked_row_limit(
        limit: &datafusion_expr::Limit,
    ) -> Result<Option<LogicalPlan>> {
        let (SkipType::Literal(skip), FetchType::Literal(fetch)) =
            (limit.get_skip_type()?, limit.get_fetch_type()?)
        else {
            return Ok(None);
        };
        let ((child_skip, child_fetch), input) = match limit.input.as_ref() {
            LogicalPlan::Limit(child) => {
                let (SkipType::Literal(s), FetchType::Literal(f)) =
                    (child.get_skip_type()?, child.get_fetch_type()?)
                else {
                    return Ok(None);
                };
                ((s, f), Arc::clone(&child.input))
            }
            LogicalPlan::Sort(sort) if sort.fetch.is_some() => (
                (0, sort.fetch),
                Arc::new(LogicalPlan::Sort(Sort {
                    expr: sort.expr.clone(),
                    input: Arc::clone(&sort.input),
                    fetch: None,
                })),
            ),
            _ => return Ok(None),
        };
        let (skip, fetch) = combine_limit(skip, fetch, child_skip, child_fetch);
        let bound = |n: usize| -> Result<Option<Box<Expr>>> {
            let n = i64::try_from(n).map_err(|_| {
                DataFusionError::NotImplemented(format!(
                    "Unparsing a row limit of {n} rows is not supported"
                ))
            })?;
            Ok(Some(Box::new(Expr::Literal(
                ScalarValue::Int64(Some(n)),
                None,
            ))))
        };
        Ok(Some(LogicalPlan::Limit(datafusion_expr::Limit {
            skip: if skip == 0 { None } else { bound(skip)? },
            fetch: match fetch {
                Some(fetch) => bound(fetch)?,
                None => None,
            },
            input,
        })))
    }

    /// The relation a subtree scans, when the subtree is one scan under
    /// clauses that neither rename nor add columns and neither reorder nor
    /// combine rows from elsewhere.
    ///
    /// A `Sort` is deliberately not walked through. It is the one such clause
    /// whose effect does not survive being wrapped: SQL does not carry a
    /// derived table's row order into the query selecting from it.
    fn scanned_relation_of(plan: &LogicalPlan) -> Option<TableReference> {
        match plan {
            LogicalPlan::TableScan(scan) => Some(scan.table_name.clone()),
            LogicalPlan::SubqueryAlias(alias) => {
                Self::scanned_relation_of(alias.input.as_ref())
                    .map(|_| alias.alias.clone())
            }
            LogicalPlan::Limit(limit) => Self::scanned_relation_of(limit.input.as_ref()),
            LogicalPlan::Filter(filter) => {
                Self::scanned_relation_of(filter.input.as_ref())
            }
            _ => None,
        }
    }

    /// The relation a row-limited subtree scans: [`Self::scanned_relation_of`],
    /// and also through a `Sort` that carries a fetch. Such a sort selects
    /// which rows the scope keeps, and that row set survives being wrapped
    /// even though its order does not.
    fn limited_relation_of(plan: &LogicalPlan) -> Option<TableReference> {
        match plan {
            LogicalPlan::Sort(sort) if sort.fetch.is_some() => {
                Self::scanned_relation_of(sort.input.as_ref())
            }
            _ => Self::scanned_relation_of(plan),
        }
    }

    /// [`Self::limited_relation_of`], and also through a `Sort` that a `Limit`
    /// directly above bounds: that limit is the sort's fetch, and both land in
    /// the derived table's one `SELECT`. Only for a scope whose enclosing query
    /// restates the order in an `ORDER BY` of its own, since the derived table
    /// does not carry its order out.
    fn limited_relation_through_sort_of(plan: &LogicalPlan) -> Option<TableReference> {
        if let LogicalPlan::Limit(limit) = plan
            && let LogicalPlan::Sort(sort) = limit.input.as_ref()
        {
            return Self::scanned_relation_of(sort.input.as_ref());
        }
        Self::limited_relation_of(plan)
    }

    /// Derives a `Limit` that is a join input.
    ///
    /// Over one scan it takes the scan's own name, so the enclosing join's
    /// `ON` and select list keep binding to it, with that scan's columns as
    /// this side's select items — exactly what a row limit under a filter
    /// needs, so the same scope is used. Over anything else there is no name
    /// for the derived table to take: with a projection already above the
    /// join it keeps the dialect's derived-limit alias, as before, while the
    /// input's columns are unqualified; without one, or over qualified
    /// columns the derived table would hide, it is refused rather than
    /// emitting SQL that bounds the join's output or names an unbound relation.
    fn derive_join_input_limit(
        &self,
        plan: &LogicalPlan,
        select: &mut SelectBuilder,
        relation: &mut RelationBuilder,
    ) -> Result<()> {
        // A limited scan that projects no columns feeds only a count: with the
        // projection already above the join, the dialect-alias derived table
        // (`SELECT 1 FROM b LIMIT n`) keeps its cardinality, as before.
        let projects_nothing = plan.schema().fields().is_empty();
        if Self::limited_relation_of(plan).is_some() && !projects_nothing {
            return self.derive_row_limited_scope(plan, select, relation, false);
        }
        if select.already_projected() {
            // The derived table hides every relation inside it, so an output
            // column still qualified by one of them (a grouping's key, a join's
            // columns) is one the enclosing `ON` and select list cannot reach.
            if plan
                .schema()
                .iter()
                .any(|(qualifier, _)| qualifier.is_some())
            {
                // Named after the one relation its outputs come from, the derived
                // table still answers the qualified references above it.
                let Some(name) = self.derived_table_relation_name(plan) else {
                    return not_impl_err!(
                        "Unparsing a row limit on a join input whose columns are qualified is not supported unless they all come from one relation"
                    );
                };
                return self.derive(
                    plan,
                    relation,
                    Some(self.new_table_alias(name, vec![])),
                    false,
                );
            }
            return self.derive_with_dialect_alias(
                DERIVED_LIMIT_ALIAS,
                plan,
                relation,
                false,
                vec![],
            );
        }
        not_impl_err!(
            "Unparsing a row limit on a join input that is not a single table scan is not supported without a projection above the join"
        )
    }

    /// Isolates what a join input's `TableScan` did in a derived table:
    /// `(SELECT ... FROM t WHERE ... LIMIT ...) AS t`.
    ///
    /// Two things a scan can carry have no faithful home in the enclosing
    /// query:
    ///
    /// * A `FULL JOIN` input's filters. A `FULL JOIN` preserves both sides, so
    ///   a filter on just one input cannot be expressed by folding it into `ON`
    ///   (filtered-out rows would reappear as unmatched) or by moving it to
    ///   `WHERE` (the other side's unmatched rows would be discarded).
    /// * A `fetch`, for any join type. The join's own `LIMIT` bounds its
    ///   output, not one input's contribution to it.
    ///
    /// Pre-filtering that side in its own subquery is the only clause that
    /// preserves the original meaning.
    ///
    /// The filters go on the side of the limit they came from. The scan's own
    /// filters run before its `fetch`; a `Filter` node above the scan runs
    /// after it, and needs a second scope of its own — the same `SELECT`
    /// cannot express it, because `WHERE` is evaluated before `LIMIT`.
    ///
    /// `clean_plan` is the `TableScan`/`SubqueryAlias` produced by
    /// `try_transform_to_simple_table_scan_with_filters`; `filters` is
    /// everything it extracted and `scan_filters` the subset belonging to the
    /// scan. `relation` already holds the plain table reference built for this
    /// side; it is overwritten with the derived subquery.
    /// Splits an outer join's `ON` filter into what stays and what belongs in the
    /// non-preserved input's own scope.
    ///
    /// A subquery inside a join predicate is refused outright by some dialects. On
    /// an inner join the conjunct carrying one moves to `WHERE`, which selects the
    /// same rows; on an outer join it cannot, because `WHERE` discards the rows the
    /// join preserves. Applied to the non-preserved input before the join it does
    /// select the same rows, so that input's own scope is where it goes.
    ///
    /// Only a conjunct whose every reference — its own columns and any outer
    /// reference its subquery emits past itself, at any depth — comes from that
    /// input is moved. Anything else would leave the scope that answers it
    /// behind: a non-lateral derived table has no view of the join's other side.
    ///
    /// Returns `(the filter that stays, the conjuncts the input's scope takes)`.
    fn scope_subquery_onto_non_preserved_input(join: &Join) -> (Option<Expr>, Vec<Expr>) {
        let Some(filter) = &join.filter else {
            return (None, vec![]);
        };
        let non_preserved = match join.join_type {
            JoinType::Left => &join.right,
            JoinType::Right => &join.left,
            _ => return (join.filter.clone(), vec![]),
        };
        let reachable: HashSet<Column> =
            non_preserved.schema().columns().into_iter().collect();
        let reads_only_that_input = |expr: &Expr| {
            expr.column_refs()
                .into_iter()
                .all(|column| reachable.contains(column))
                && expr
                    .apply(|sub| {
                        let Some(subquery) = Self::subquery_of(sub) else {
                            return Ok(TreeNodeRecursion::Continue);
                        };
                        let mut reaching = vec![];
                        Self::outward_references(subquery, &mut reaching)?;
                        Ok(
                            if reaching.iter().all(|column| reachable.contains(column)) {
                                TreeNodeRecursion::Continue
                            } else {
                                TreeNodeRecursion::Stop
                            },
                        )
                    })
                    // An error here is a list this cannot read, and keeping the
                    // conjunct in `ON` is the safe answer to that.
                    .is_ok_and(|recursion| recursion != TreeNodeRecursion::Stop)
        };
        let (scoped, kept): (Vec<Expr>, Vec<Expr>) = split_conjunction(filter)
            .into_iter()
            .cloned()
            .partition(|conjunct| {
                expr_contains_subquery(conjunct) && reads_only_that_input(conjunct)
            });
        (kept.into_iter().reduce(Expr::and), scoped)
    }

    /// The columns the outer references `subquery` emits past itself name, at
    /// any depth.
    ///
    /// Its own [`Subquery::outer_ref_columns`] are the references written into
    /// its body. A nested subquery's are relative to the body enclosing *it*:
    /// one naming a column the node holding that subquery can see binds there,
    /// as the planner bound it, and goes no further; the rest pass out through
    /// this level as well. `outer_ref_columns` leaves those out, for the reason
    /// [`Self::nested_subqueries_reach_captured_scope`] gives, so reaching them
    /// needs this descent.
    ///
    /// `outer_ref_columns` holds `Expr::OuterReferenceColumn`s, which
    /// [`Expr::column_refs`] passes over, so the column is read out of each one
    /// directly. Anything else on the list is an error rather than a reference
    /// silently taken as reaching nowhere.
    ///
    /// Recursion depth is the plan's subquery nesting depth, which nothing
    /// bounds, so it grows the stack the way
    /// [`Self::subquery_reaches_captured_scope`] does.
    #[cfg_attr(feature = "recursive_protection", recursive::recursive)]
    fn outward_references(subquery: &Subquery, reaching: &mut Vec<Column>) -> Result<()> {
        for outer in &subquery.outer_ref_columns {
            let Expr::OuterReferenceColumn(_, column) = outer else {
                return internal_err!(
                    "outer_ref_columns holds a {} rather than an outer reference",
                    outer.variant_name()
                );
            };
            reaching.push(column.clone());
        }
        subquery.subquery.apply(|node| {
            // What this node's expressions can see: the columns its inputs
            // present, or its own where it has none.
            let inputs = node.inputs();
            let visible: HashSet<Column> = if inputs.is_empty() {
                node.schema().columns().into_iter().collect()
            } else {
                inputs
                    .into_iter()
                    .flat_map(|input| input.schema().columns())
                    .collect()
            };
            node.apply_expressions(|expr| {
                expr.apply(|sub| {
                    let Some(nested) = Self::subquery_of(sub) else {
                        return Ok(TreeNodeRecursion::Continue);
                    };
                    let mut nested_reaching = vec![];
                    Self::outward_references(nested, &mut nested_reaching)?;
                    reaching.extend(
                        nested_reaching
                            .into_iter()
                            .filter(|column| !visible.contains(column)),
                    );
                    Ok(TreeNodeRecursion::Continue)
                })
            })
        })?;
        Ok(())
    }

    /// A join side peeled to a scan under an alias, whose filters hold a
    /// subquery, cannot be derived below a FULL JOIN: the alias rewriter does
    /// not descend into the subquery, so a reference it makes to the scan's
    /// own table is shadowed by `FROM a AS s` inside the derived table and
    /// binds to nothing. The `SubqueryAlias` arm raises the same refusal when
    /// a projection routes the side through it; this is it for a side the
    /// join arm reaches directly.
    fn refuse_aliased_scan_with_a_subquery_filter(
        side: &LogicalPlan,
        filters: &[Expr],
    ) -> Result<()> {
        if matches!(side, LogicalPlan::SubqueryAlias(_))
            && filters.iter().any(expr_contains_subquery)
        {
            return not_impl_err!("{ALIASED_SCAN_SUBQUERY_FILTER_UNSUPPORTED}");
        }
        Ok(())
    }

    fn derive_join_side(
        &self,
        clean_plan: &LogicalPlan,
        filters: Vec<Expr>,
        scan_filters: &[Expr],
        fetch: Option<usize>,
        relation: &mut RelationBuilder,
    ) -> Result<()> {
        if filters.is_empty() && fetch.is_none() {
            return Ok(());
        }
        let table_ref = match clean_plan {
            LogicalPlan::TableScan(scan) => Some(scan.table_name.clone()),
            LogicalPlan::SubqueryAlias(alias) => Some(alias.alias.clone()),
            _ => None,
        };

        // A derived table's alias is a single identifier, so only the last
        // component of a qualified name survives it. Where the dialect spells
        // columns in full, the enclosing query's `ON` and `WHERE` still name
        // every component, leaving them qualified by a relation that is no
        // longer in scope. Refuse rather than emit that, which costs the
        // pushdown but never the rows — the same trade
        // `derive_row_limited_scope` makes for the limit it scopes.
        if self.dialect.full_qualified_col()
            && table_ref
                .as_ref()
                .is_some_and(|table_ref| table_ref.to_vec().len() > 1)
        {
            return not_impl_err!(
                "Unparsing a join input's fetch or FULL JOIN filters is not supported for a qualified table name on a dialect that spells columns in full"
            );
        }

        let (below_fetch, above_fetch): (Vec<Expr>, Vec<Expr>) = if fetch.is_some() {
            filters
                .into_iter()
                .partition(|filter| scan_filters.contains(filter))
        } else {
            // Without a limit between them the two sets commute, so keep them
            // in one `WHERE` in the order they were collected.
            (filters, vec![])
        };

        let mut builder = LogicalPlanBuilder::from(clean_plan.clone());
        if let Some(combined) = below_fetch.into_iter().reduce(Expr::and) {
            builder = builder.filter(combined)?;
        }
        if let Some(fetch) = fetch {
            builder = builder.limit(0, Some(fetch))?;
        }
        if let Some(combined) = above_fetch.into_iter().reduce(Expr::and) {
            // The alias both scopes the limit in its own `SELECT` and keeps the
            // predicate's column references resolvable against it.
            if let Some(table_ref) = table_ref.clone() {
                builder = builder.alias(table_ref)?;
            }
            builder = builder.filter(combined)?;
        }
        let derived_plan = builder.build()?;
        let alias = table_ref
            .map(|table_ref| self.new_table_alias(table_ref.table().to_string(), vec![]));
        self.derive(&derived_plan, relation, alias, false)
    }

    /// Projection unparsing when [`super::dialect::Dialect::unnest_as_table_factor`]
    /// is enabled (BigQuery and others): a single bare-placeholder projection
    /// becomes an `UNNEST(...)` table factor.
    ///
    /// [`Self::peel_to_unnest_with_modifiers`] walks through any Limit/Sort nodes
    /// between the Projection and the Unnest, writing their clauses onto a copy of
    /// the query. The copy is kept only once the UNNEST it reaches is rendered
    /// here: otherwise the caller's fallback unparses those clauses again and they
    /// would apply twice. The copy lives in this frame, not in the recursive
    /// caller's.
    ///
    /// Returns `Ok(true)` when this path fully handled the projection.
    #[inline(never)]
    fn try_projection_unnest_as_table_factor(
        &self,
        p: &Projection,
        query: &mut Option<QueryBuilder>,
        select: &mut SelectBuilder,
        relation: &mut RelationBuilder,
    ) -> Result<bool> {
        if !(self.dialect.unnest_as_table_factor()
            && p.expr.len() == 1
            && Self::is_bare_unnest_placeholder(&p.expr[0]))
        {
            return Ok(false);
        }
        let mut peeled_query = query.clone();
        let Some((unnest, unnest_plan)) = self.peel_to_unnest_with_modifiers(
            p.input.as_ref(),
            &mut peeled_query,
            None,
        )?
        else {
            return Ok(false);
        };
        let Some(unnest_relation) = self.try_unnest_to_table_factor_sql(unnest)? else {
            return Ok(false);
        };
        *query = peeled_query;
        relation.unnest(unnest_relation);
        self.select_to_sql_recursively(unnest_plan, query, select, relation)?;
        Ok(true)
    }

    /// Projection unparsing when [`super::dialect::Dialect::unnest_as_lateral_flatten`] is enabled:
    /// Snowflake-style `LATERAL FLATTEN` for unnest (not other dialect spellings).
    ///
    /// [`Self::peel_to_unnest_with_modifiers`] walks through any intermediate
    /// Limit/Sort nodes (the optimizer can insert these between the Projection
    /// and the Unnest), applies their modifiers to the query, and returns the
    /// Unnest plus the [`LogicalPlan`] ref to recurse into. This bypasses the
    /// normal Limit/Sort handlers which would wrap the subtree in a derived
    /// subquery.
    ///
    /// SELECT rendering is delegated to [`Self::reconstruct_select_statement`],
    /// which rewrites placeholder columns to `alias."VALUE"` via
    /// [`unproject_unnest_expr_as_flatten_value`].
    ///
    /// Returns `Ok(true)` when this path fully handled the projection.
    fn try_projection_unnest_as_lateral_flatten(
        &self,
        plan: &LogicalPlan,
        p: &Projection,
        query: &mut Option<QueryBuilder>,
        select: &mut SelectBuilder,
        relation: &mut RelationBuilder,
        unnest_input_type: Option<&UnnestInputType>,
    ) -> Result<bool> {
        // unnest_as_lateral_flatten: Snowflake LATERAL FLATTEN
        //
        // Generate the alias up front so that peel_to_unnest_with_modifiers
        // can rewrite ORDER BY placeholder columns to alias.VALUE.
        if self.dialect.unnest_as_lateral_flatten() && unnest_input_type.is_some() {
            let flatten_alias_name = match select.current_flatten_alias() {
                Some(alias) if select.already_projected() => alias,
                _ => self.next_free_flatten_alias(select)?,
            };

            // As in the table-factor path, the peeled clauses are kept only
            // once the FLATTEN is rendered here.
            let mut peeled_query = query.clone();
            if let Some((unnest, unnest_plan)) = self.peel_to_unnest_with_modifiers(
                p.input.as_ref(),
                &mut peeled_query,
                Some(&flatten_alias_name),
            )? && let Some(mut flatten) =
                self.try_unnest_to_lateral_flatten_sql(unnest)?
            {
                *query = peeled_query;
                let inner_projection = Self::peel_to_inner_projection(
                    unnest.input.as_ref(),
                )
                .ok_or_else(|| {
                    internal_datafusion_err!(
                        "Unnest input is not a Projection: {:?}",
                        unnest.input
                    )
                })?;

                flatten.alias(Some(ast::TableAlias {
                    name: Ident::with_quote('"', &flatten_alias_name),
                    columns: vec![],
                    explicit: true,
                    at: None,
                }));

                if !select.already_projected() {
                    self.reconstruct_select_statement(plan, p, select, true)?;
                }

                if matches!(
                    inner_projection.input.as_ref(),
                    LogicalPlan::EmptyRelation(_)
                ) {
                    relation.flatten(flatten);
                    self.select_to_sql_recursively(unnest_plan, query, select, relation)?;
                    return Ok(true);
                }

                self.select_to_sql_recursively(unnest_plan, query, select, relation)?;

                let flatten_factor = flatten.build().map_err(|e| {
                    internal_datafusion_err!("Failed to build FLATTEN: {e}")
                })?;
                let cross_join = ast::Join {
                    relation: flatten_factor,
                    global: false,
                    join_operator: ast::JoinOperator::CrossJoin(
                        ast::JoinConstraint::None,
                    ),
                };
                if let Some(mut from) = select.pop_from() {
                    from.push_join(cross_join);
                    select.push_from(from);
                } else {
                    let mut twj = TableWithJoinsBuilder::default();
                    twj.push_join(cross_join);
                    select.push_from(twj);
                }

                return Ok(true);
            }
        }

        Ok(false)
    }

    fn project_window_output(
        &self,
        window_expr: &[Expr],
        select: &mut SelectBuilder,
        agg: Option<&Aggregate>,
    ) -> Result<()> {
        let mut items = if select.already_projected() {
            select.pop_projections()
        } else {
            vec![ast::SelectItem::Wildcard(
                ast::WildcardAdditionalOptions::default(),
            )]
        };

        items.extend(
            window_expr
                .iter()
                .map(|expr| {
                    // No normalization: this agg branch is only reachable from a
                    // hand-built plan. SQL wraps windows in a projection, which
                    // reconstruct_select_statement handles (and normalizes).
                    let expr = if let Some(agg) = agg {
                        unproject_agg_exprs(expr.clone(), agg, None)?
                    } else {
                        expr.clone()
                    };
                    self.select_item_to_sql(&expr)
                })
                .collect::<Result<Vec<_>>>()?,
        );
        select.projection(items);

        Ok(())
    }

    fn window_input_requires_derived_subquery(plan: &LogicalPlan) -> bool {
        // These operators either produce a SELECT list or apply SQL clauses
        // that are evaluated after window functions in a single SELECT block.
        // Keep them below the Window node by emitting a derived table.
        matches!(
            plan,
            LogicalPlan::Projection(_)
                | LogicalPlan::Distinct(_)
                | LogicalPlan::Limit(_)
                | LogicalPlan::Sort(_)
                | LogicalPlan::Union(_)
        )
    }

    fn window_to_sql_with_derived_input(
        &self,
        window: &Window,
        select: &mut SelectBuilder,
        relation: &mut RelationBuilder,
    ) -> Result<()> {
        let input_alias = DERIVED_WINDOW_INPUT_ALIAS;
        self.ensure_no_correlation_names_invented_alias(
            input_alias,
            window.input.as_ref(),
        )?;
        self.derive(
            window.input.as_ref(),
            relation,
            Some(self.new_table_alias(input_alias.to_string(), vec![])),
            false,
        )?;

        let input_schema = window.input.schema();
        let mut alias_rewriter = TableAliasRewriter {
            table_schema: input_schema.as_ref(),
            alias_name: TableReference::bare(input_alias),
            rewrite_unqualified: true,
        };
        let window_expr = window
            .window_expr
            .iter()
            .map(|expr| expr.clone().rewrite(&mut alias_rewriter).data())
            .collect::<Result<Vec<_>>>()?;

        self.project_window_output(&window_expr, select, None)
    }

    /// The `GROUP BY` keys to emit, with a constant key cast to its own type.
    ///
    /// A bare literal is not a portable grouping key. BigQuery refuses one
    /// outright ("Cannot GROUP BY literal values"), and an engine that reads a
    /// bare integer there as a select-list ordinal groups by something else
    /// entirely. Casting the literal to the type it already has is accepted
    /// everywhere and cannot be read as an ordinal.
    ///
    /// The key is kept rather than dropped, because dropping the last one turns
    /// a grouped aggregate into a global one: over an empty input the first
    /// yields no rows and the second yields a row of zeros.
    ///
    /// A literal under an alias (`1 AS c`) is the same constant key: the alias
    /// names the output, not the grouping, and is not written in `GROUP BY`.
    ///
    /// Each key is first normalized for `scope`, so a key whose input is a
    /// derived projection does not carry an out-of-scope qualifier.
    fn group_by_keys(
        &self,
        aggregate: &Aggregate,
        scope: &UnparserAggScope<'_>,
    ) -> Result<Vec<ast::Expr>> {
        aggregate
            .group_expr
            .iter()
            .cloned()
            .map(|expr| match Self::peel_aliases(&scope.normalize(expr)?) {
                Expr::Literal(value, metadata) => {
                    let data_type = value.data_type();
                    self.expr_to_sql(&Expr::Cast(Cast::new(
                        Box::new(Expr::Literal(value.clone(), metadata.clone())),
                        data_type,
                    )))
                }
                expr => self.expr_to_sql(expr),
            })
            .collect()
    }

    #[cfg_attr(feature = "recursive_protection", recursive::recursive)]
    fn select_to_sql_recursively(
        &self,
        plan: &LogicalPlan,
        query: &mut Option<QueryBuilder>,
        select: &mut SelectBuilder,
        relation: &mut RelationBuilder,
    ) -> Result<()> {
        // Bind this node's schema once, here, so everything the node's handling
        // reaches — helpers included — resolves expression types against it. The
        // recursion re-enters through this wrapper, so each node rebinds to its
        // own inputs rather than inheriting an ancestor's.
        //
        // A schema whose fields will not combine is not bound, and a rendering
        // that needs a type then applies only where an expression states its own.
        match expression_schema(plan) {
            Some(schema) => self
                .with_schema(Arc::new(schema))
                .select_to_sql_recursively_inner(plan, query, select, relation),
            None => self.select_to_sql_recursively_inner(plan, query, select, relation),
        }
    }

    fn select_to_sql_recursively_inner(
        &self,
        plan: &LogicalPlan,
        query: &mut Option<QueryBuilder>,
        select: &mut SelectBuilder,
        relation: &mut RelationBuilder,
    ) -> Result<()> {
        match plan {
            LogicalPlan::TableScan(scan) => {
                // Below a FULL JOIN's input, a scan reached with its filters
                // still on it — through a projection the join walk could not
                // see past, which is already folded into this SELECT — keeps
                // them in a derived table of its own, as the join derives a
                // bare filtered input. The pushdown rewrite would materialize
                // them as a `Filter` above, and there they have no clause.
                // The folded projection still names the scan, and the derived
                // table takes the scan's name, so nothing above it rebinds.
                // Only once the select list is taken: it is the folded
                // projection that lists this scan's columns, and without one
                // the pushdown rewrite below is what would list them — a scan
                // reached some other way keeps the rewrite, and the refusal.
                if select.already_projected()
                    && select.input_predicates_stay_scoped()
                    && (!scan.filters.is_empty() || scan.fetch.is_some())
                    && scan.skip.is_none()
                {
                    let clean = LogicalPlanBuilder::scan(
                        scan.table_name.clone(),
                        Arc::clone(&scan.source),
                        scan.projection.clone(),
                    )?
                    .build()?;
                    return self.derive_join_side(
                        &clean,
                        scan.filters.clone(),
                        &scan.filters,
                        scan.fetch,
                        relation,
                    );
                }
                if let Some(unparsed_table_scan) = self.unparse_table_scan_pushdown(
                    plan,
                    None,
                    select.already_projected(),
                )? {
                    return self.select_to_sql_recursively(
                        &unparsed_table_scan,
                        query,
                        select,
                        relation,
                    );
                }
                let mut builder = TableRelationBuilder::default();
                let mut table_parts = vec![];
                if let Some(catalog_name) = scan.table_name.catalog() {
                    table_parts
                        .push(self.new_ident_quoted_if_needs(catalog_name.to_string()));
                }
                if let Some(schema_name) = scan.table_name.schema() {
                    table_parts
                        .push(self.new_ident_quoted_if_needs(schema_name.to_string()));
                }
                table_parts.push(
                    self.new_ident_quoted_if_needs(scan.table_name.table().to_string()),
                );
                builder.name(ast::ObjectName::from(table_parts));
                relation.table(builder);

                Ok(())
            }
            LogicalPlan::Projection(p) => {
                if let Some(new_plan) = rewrite_plan_for_sort_on_non_projected_fields(p) {
                    return self
                        .select_to_sql_recursively(&new_plan, query, select, relation);
                }

                // Projection pushdown leaves an empty projection over an Unnest
                // nothing reads a column of. Its rows still count: a join with it
                // multiplies the other side by the number of elements. Without a
                // placeholder column to find, the Unnest below would be dropped and
                // the projection unparsed as `SELECT 1`, a single row. The Unnest's
                // columns, with any Limit or Sort between, are projected in a
                // derived table of their own, which keeps its rows and its scope
                // (Snowflake's FLATTEN joins inside it, not into this SELECT). The
                // empty projection's own select list is the same placeholder every
                // other empty projection gets, so e.g. a UNION's operands match.
                // A projection already started here derives this one below, and
                // the guard fires there. An Unnest with no output columns (a
                // zero-field struct) has nothing to project, and deriving it would
                // rebuild this same empty projection, so it is left alone.
                if p.expr.is_empty()
                    && !select.already_projected()
                    && !p.input.schema().fields().is_empty()
                    && Self::reaches_unnest_through_modifiers(p.input.as_ref())
                {
                    return self.derive_unnest_rows(p, select, relation);
                }

                // Projection can be top-level plan for unnest relation.
                // The projection generated by the `RecursiveUnnestRewriter`
                // will have at least one expression referencing an unnest
                // placeholder column.
                let unnest_input_type: Option<UnnestInputType> =
                    p.expr.iter().find_map(Self::find_unnest_placeholder);

                if self
                    .try_projection_unnest_as_table_factor(p, query, select, relation)?
                {
                    return Ok(());
                }

                if self.try_projection_unnest_as_lateral_flatten(
                    plan,
                    p,
                    query,
                    select,
                    relation,
                    unnest_input_type.as_ref(),
                )? {
                    return Ok(());
                }

                // Neither dialect-specific path rendered a limit or sort between
                // this projection and the UNNEST it reads. Unparsed below, that
                // clause would become a derived table over the UNNEST's input,
                // bounding the source rows rather than the unnested ones.
                if unnest_input_type.is_some()
                    && !matches!(p.input.as_ref(), LogicalPlan::Unnest(_))
                    && Self::reaches_unnest_through_modifiers(p.input.as_ref())
                {
                    return not_impl_err!(
                        "Unparsing a row limit or sort between a projection and the UNNEST it reads is not supported for this dialect"
                    );
                }

                // If it's a unnest projection, we should provide the table column alias
                // to provide a column name for the unnest relation.
                let columns = if unnest_input_type.is_some() {
                    p.expr
                        .iter()
                        .map(|e| {
                            self.new_ident_quoted_if_needs(e.schema_name().to_string())
                        })
                        .collect()
                } else {
                    vec![]
                };
                // Projection can be top-level plan for derived table
                if select.already_projected() {
                    return self.derive_with_dialect_alias(
                        DERIVED_PROJECTION_ALIAS,
                        plan,
                        relation,
                        unnest_input_type.is_some_and(|t| {
                            matches!(t, UnnestInputType::OuterReference)
                        }),
                        columns,
                    );
                }
                // A projection over a row limit or sort (a Substrait root's
                // renaming projection) reads what is below them as a named
                // derived table, with the sort and the limit on this `SELECT`.
                // Like the rescoped projection below, it replaces this one in
                // place rather than through another recursive call.
                let ordered = if unnest_input_type.is_none() {
                    self.order_rows_of_derived_input(p, query, select)?
                } else {
                    None
                };
                let (plan, p) = match &ordered {
                    Some(ordered @ LogicalPlan::Projection(ordered_projection)) => {
                        (ordered, ordered_projection)
                    }
                    _ => (plan, p),
                };
                // A projection directly over another projection reads it as a
                // derived table, so a reference qualified by a relation the
                // inner projection reads is out of scope in this SELECT.
                // The rescoped projection replaces this one in place rather than
                // being unparsed through another recursive call: the recursion's
                // frame is large and deep plans already come close to the stack
                // limit.
                let rescoped = if unnest_input_type.is_none() {
                    Self::rescope_projection_over_projection(
                        p,
                        relation.alias_in_scope(),
                    )?
                } else {
                    None
                };
                let (plan, p) = match &rescoped {
                    Some(rescoped @ LogicalPlan::Projection(rescoped_projection)) => {
                        (rescoped, rescoped_projection)
                    }
                    _ => (plan, p),
                };
                // Direct outer references belong to this SELECT even when it
                // has no aggregate. Keep their qualifiers through SQL cleanup;
                // nested SELECTs register their own references.
                for expr in &p.expr {
                    expr.apply(|node| {
                        if let Expr::OuterReferenceColumn(_, column) = node
                            && let Some(relation) = &column.relation
                        {
                            select.preserve_outer_qualifier(
                                self.emitted_qualifier(relation)
                                    .iter()
                                    .map(|part| {
                                        self.new_ident_quoted_if_needs(part.clone())
                                            .to_string()
                                    })
                                    .collect::<Vec<_>>()
                                    .join("."),
                            );
                        }
                        Ok(TreeNodeRecursion::Continue)
                    })?;
                }
                // For Snowflake FLATTEN: when the outer Projection has
                // UNNEST(...) display-name columns (from SELECT * / SELECT
                // UNNEST(...)), generate a flatten alias now so that
                // reconstruct_select_statement and the downstream Unnest
                // handler both use the same alias.
                if self.dialect.unnest_as_lateral_flatten()
                    && p.expr.iter().any(Self::has_internal_unnest_alias)
                {
                    self.next_free_flatten_alias(select)?;
                }
                // Pre-register FLATTEN table aliases from SubqueryAlias
                // nodes in the plan tree so that
                // reconstruct_select_statement can rewrite column
                // references (e.g. a.col → a.VALUE) before the
                // SubqueryAlias handler runs.
                if self.dialect.unnest_as_lateral_flatten() {
                    Self::collect_flatten_aliases(p.input.as_ref(), select);
                }
                // A dialect that resolves GROUP BY against whole select items and
                // column references only cannot be handed a select list that wraps a
                // computed grouping expression: it reports the columns inside the
                // wrapper as neither grouped nor aggregated and refuses the
                // statement. The aggregate needs a scope of its own — and only a
                // scope, since grouping by the output alias or the ordinal groups by
                // the *wrapped* value and merges groups a non-injective wrapper
                // collides.
                //
                // `find_agg_node_within_select` is asked the same question
                // `reconstruct_select_statement` asks below, so the aggregate scoped
                // here is exactly the one that would otherwise fold into this SELECT.
                // A `HAVING`/`QUALIFY` already on this SELECT was classified against
                // the aggregate below, and names an expression only the SELECT that
                // computes it can name. Moving the aggregate into a scope would
                // strand it on a SELECT that no longer aggregates.
                if self.projection_scopes_its_aggregate(plan, select) {
                    return self.projection_over_scoped_aggregate(p, select, relation);
                }
                // Walk down through consecutive Sort/Limit nodes, greedily
                // absorbing what can be folded into the SELECT we're
                // building around the Aggregate. A single SQL SELECT can
                // carry at most one `ORDER BY` (applied before `LIMIT`),
                // so the safe shape between us and the Aggregate is
                // `Limit* Sort?` (outer→inner). We stop at the first node
                // that would violate this; that node becomes the
                // subquery boundary, and recursion (seeing
                // `already_projected = true`) wraps it in a derived
                // relation. If we walk all the way to a non-Sort/non-Limit
                // terminator, the entire chain folds into one SELECT.
                //
                // Stacked Sorts with nothing between them collapse to the
                // outermost — the same simplification `EnforceSorting`
                // applies on the physical side — but only when no Limit
                // has been absorbed since the previous Sort, since the
                // inner Sort would otherwise be determining which rows
                // the Limit keeps.
                //
                // The fold is collected here without touching `query`.
                // Once we know whether every
                // Sort/Limit was absorbed we can pick the right
                // projection form and emit `ORDER BY` with or without
                // unprojection.
                let mut cur = p.input.as_ref();
                let mut absorbed_sort: Option<&Sort> = None;
                let mut combined_skip: usize = 0;
                let mut combined_fetch: Option<usize> = None;
                let mut have_combined_limit = false;
                let mut have_direct_limit = false;
                let mut direct_limit: Option<&datafusion_expr::Limit> = None;
                let mut have_order_by = false;
                loop {
                    match cur {
                        LogicalPlan::Limit(limit) => {
                            if have_order_by {
                                // Limit-below-Sort: `ORDER BY … LIMIT N`
                                // would apply the sort first, but the
                                // logical plan applies the Limit first.
                                break;
                            }
                            // A predicate already on this SELECT came from
                            // above the limit and must filter what the limit
                            // produced; folding the limit in here would run
                            // it after that predicate instead.
                            if Self::row_limit_needs_own_scope(cur, select)? {
                                break;
                            }
                            let skip_lit = limit.get_skip_type()?;
                            let fetch_lit = limit.get_fetch_type()?;
                            match (skip_lit, fetch_lit) {
                                (SkipType::Literal(s), FetchType::Literal(f)) => {
                                    if have_direct_limit {
                                        break;
                                    }
                                    if have_combined_limit {
                                        // outer = already-accumulated;
                                        // inner = this Limit. Same merge
                                        // rule as the optimizer.
                                        let (cs, cf) = combine_limit(
                                            combined_skip,
                                            combined_fetch,
                                            s,
                                            f,
                                        );
                                        combined_skip = cs;
                                        combined_fetch = cf;
                                    } else {
                                        combined_skip = s;
                                        combined_fetch = f;
                                        have_combined_limit = true;
                                    }
                                }
                                _ => {
                                    if have_combined_limit || have_direct_limit {
                                        // Cannot safely merge a
                                        // non-literal Limit with a prior
                                        // one; let recursion handle it.
                                        break;
                                    }
                                    // Emitted below, once this SELECT is
                                    // known to fold the chain: when it does
                                    // not, recursion renders this Limit
                                    // itself, and emitting it here as well
                                    // would apply its OFFSET twice.
                                    direct_limit = Some(limit);
                                    have_direct_limit = true;
                                }
                            }
                            cur = limit.input.as_ref();
                        }
                        LogicalPlan::Sort(sort) if sort.fetch.is_some() => {
                            // `Sort { fetch }` is logically
                            // `Limit(fetch) -> Sort`. Try to absorb the
                            // virtual Limit first; only if that succeeds
                            // do we absorb the Sort. Otherwise we'd
                            // silently drop the fetch.
                            let fetch = sort.fetch.expect("guarded above");
                            if Self::row_limit_needs_own_scope(cur, select)? {
                                break;
                            }
                            if have_order_by {
                                // The virtual Limit would sit below an
                                // already-absorbed outer Sort.
                                break;
                            }
                            if have_direct_limit {
                                // Cannot combine a literal fetch with a
                                // non-literal direct Limit; let the
                                // derived subquery preserve both.
                                break;
                            }
                            if have_combined_limit {
                                let (cs, cf) = combine_limit(
                                    combined_skip,
                                    combined_fetch,
                                    0,
                                    Some(fetch),
                                );
                                combined_skip = cs;
                                combined_fetch = cf;
                            } else {
                                combined_skip = 0;
                                combined_fetch = Some(fetch);
                                have_combined_limit = true;
                            }
                            // Now the Sort itself. We know
                            // `!have_order_by` from the check above.
                            absorbed_sort = Some(sort);
                            have_order_by = true;
                            cur = sort.input.as_ref();
                        }
                        LogicalPlan::Sort(sort) => {
                            // Sort without `fetch`.
                            if have_order_by {
                                // Outer Sort already absorbed; the inner
                                // Sort is reordered by it and is
                                // conventionally dropped, matching
                                // `EnforceSorting` on the physical side.
                                cur = sort.input.as_ref();
                                continue;
                            }
                            absorbed_sort = Some(sort);
                            have_order_by = true;
                            cur = sort.input.as_ref();
                        }
                        _ => break,
                    }
                }

                // `fully_absorbed` is the bottom-up algorithm's "walked
                // all the way to the terminator without stopping": the
                // Aggregate/Window will live in the same SELECT as this
                // Projection, so we can unproject sort exprs and let
                // `reconstruct_select_statement` claim it.
                let fully_absorbed =
                    !matches!(cur, LogicalPlan::Limit(_) | LogicalPlan::Sort(_));
                let found_agg =
                    self.reconstruct_select_statement(plan, p, select, fully_absorbed)?;

                // Whether to bother emitting the absorbed clauses: only
                // if there's an Aggregate either claimed in this SELECT
                // or about to live in a derived subquery below us. If
                // there's nothing aggregate-like to fold over, fall
                // through and let the normal recursion handle the
                // Projection's input.
                let agg_below =
                    !fully_absorbed && find_agg_node_within_select(plan, true).is_some();
                if !(found_agg || agg_below) {
                    return self.select_to_sql_recursively(
                        p.input.as_ref(),
                        query,
                        select,
                        relation,
                    );
                }

                // Clauses already on this query came from above this
                // projection. A row limit folded here runs before them, which
                // one `SELECT` cannot state: writing it would replace the
                // outer `LIMIT`/`OFFSET`, or put the outer `ORDER BY` before it.
                // Without such a limit, an outer `ORDER BY` decides the order,
                // so a sort folded here is not written over it.
                let folds_row_limit = direct_limit.is_some()
                    || (have_combined_limit
                        && (combined_skip > 0 || combined_fetch.is_some()));
                let (outer_row_limit, outer_order_by) = query
                    .as_ref()
                    .map_or((false, false), |q| (q.has_row_limit(), q.has_order_by()));
                if folds_row_limit && (outer_row_limit || outer_order_by) {
                    return not_impl_err!(
                        "Unparsing a row limit below another row limit or sort in the same query is not supported"
                    );
                }
                if let Some(sort) = absorbed_sort
                    && !outer_order_by
                {
                    let Some(query_ref) = query.as_mut() else {
                        return internal_err!(
                            "Sort operator only valid in a statement context."
                        );
                    };
                    let sort_exprs: Vec<SortExpr> = if fully_absorbed {
                        let agg =
                            find_agg_node_within_select(plan, select.already_projected());
                        let window_nodes = find_window_nodes_within_select(
                            plan,
                            None,
                            select.already_projected(),
                        );
                        let windows: Option<Vec<&Window>> =
                            window_nodes.as_deref().map(|ws| ws.to_vec());
                        sort.expr
                            .iter()
                            .map(|sort_expr| {
                                Self::unproject_sort_expr_in_scope(
                                    sort_expr.clone(),
                                    agg,
                                    windows.as_deref(),
                                    sort.input.as_ref(),
                                )
                            })
                            .collect::<Result<Vec<_>>>()?
                    } else {
                        sort.expr.clone()
                    };
                    query_ref.order_by(self.order_by_to_sql(&sort_exprs)?);
                    for sort_expr in &sort_exprs {
                        select.note_clause_outer_references(&sort_expr.expr);
                    }
                }
                if let Some(limit) = direct_limit {
                    let Some(query_ref) = query.as_mut() else {
                        return internal_err!(
                            "Limit operator only valid in a statement context."
                        );
                    };
                    if let Some(fetch) = &limit.fetch {
                        query_ref.limit(Some(self.expr_to_sql(fetch)?));
                    }
                    if let Some(skip) = &limit.skip {
                        query_ref.offset(Some(ast::Offset {
                            rows: ast::OffsetRows::None,
                            value: self.expr_to_sql(skip)?,
                        }));
                    }
                }
                if have_combined_limit {
                    let Some(query_ref) = query.as_mut() else {
                        return internal_err!(
                            "Limit operator only valid in a statement context."
                        );
                    };
                    if let Some(fetch) = combined_fetch {
                        query_ref.limit(Some(ast::Expr::value(ast::Value::Number(
                            fetch.to_string(),
                            false,
                        ))));
                    }
                    if combined_skip > 0 {
                        query_ref.offset(Some(ast::Offset {
                            rows: ast::OffsetRows::None,
                            value: ast::Expr::value(ast::Value::Number(
                                combined_skip.to_string(),
                                false,
                            )),
                        }));
                    }
                }

                self.select_to_sql_recursively(cur, query, select, relation)
            }
            LogicalPlan::Filter(filter) => {
                // A predicate over an aggregate this SELECT does not compute is
                // that aggregate's `HAVING`. Put here, it would filter this
                // SELECT's rows instead (after the join a join input's aggregate
                // feeds, or by this SELECT's own grouping): the derived table
                // that keeps the aggregate's grouping keeps it too.
                if find_agg_node_within_select(plan, select.already_projected()).is_some()
                {
                    // Below a FULL JOIN the derived table's name has to replace
                    // the hidden relation's in the join's own condition too,
                    // which is built after this input is walked: refused below.
                    if select.already_aggregated()
                        && !select.input_predicates_stay_scoped()
                    {
                        return self.derive_stacked_aggregate(plan, select, relation);
                    }
                    if select.already_projected() && !select.has_group_by() {
                        return self.derive_unclaimed_aggregate(plan, select, relation);
                    }
                }
                // Below a FULL JOIN, a predicate the join walk did not fold into
                // a scan's own derived table has no clause left: `WHERE`,
                // `HAVING` and `QUALIFY` are all evaluated after the join and
                // would discard the rows it preserves. Refuse rather than emit
                // that, which costs the pushdown but never the rows.
                if select.input_predicates_stay_scoped() {
                    return not_impl_err!("{FULL_JOIN_INPUT_PREDICATE_UNSUPPORTED}");
                }
                let window = find_window_nodes_within_select(
                    plan,
                    None,
                    select.already_projected(),
                );
                let agg = find_agg_node_within_select(plan, select.already_projected());

                if let (Some(window), true) =
                    (window.as_deref(), self.dialect.supports_qualify())
                {
                    let mut unprojected =
                        unproject_window_exprs(filter.predicate.clone(), window)?;
                    if let Some(agg) = agg {
                        unprojected =
                            UnparserAggScope::new(agg).prepare(unprojected, None)?;
                    }
                    let filter_expr = self.expr_to_sql(&unprojected)?;
                    select.qualify(Some(filter_expr));
                } else if let Some(agg) = agg {
                    let unprojected = UnparserAggScope::new(agg)
                        .prepare(filter.predicate.clone(), None)?;
                    let filter_expr = self.expr_to_sql(&unprojected)?;
                    select.having(Some(filter_expr));
                } else {
                    // A sort without a fetch beneath the stack folds into this
                    // SELECT as its ORDER BY, evaluated after the WHERE either way,
                    // so the filters select the same rows on either side of it —
                    // but only beneath it do they meet the projection whose
                    // outputs they read, where the repairs below apply.
                    if let Some((sort_plan, lowered)) =
                        hoist_unfetched_sort_above_filters(plan)?
                    {
                        let LogicalPlan::Sort(sort) = sort_plan else {
                            return internal_err!(
                                "hoist_unfetched_sort_above_filters returned a plan that is not a Sort"
                            );
                        };
                        // Where the lowered stack folds the projection into this
                        // SELECT, the keys are resolved here, before the lowering
                        // puts a `Filter` where the projection was: a key naming a
                        // projection output is looked up in the sort's input, so
                        // afterwards `b + 1` would keep a `b` that binds to the
                        // relation rather than to the output the SELECT list shows.
                        //
                        // Where the stack scopes the projection instead, the keys
                        // must stay as they are: the derived table shows the outputs
                        // under their own names, and the ORDER BY above it reads
                        // them there. Resolving them would inline the expression
                        // outside that scope — for a volatile output, a second draw
                        // ordering by a value the SELECT list never showed.
                        //
                        // The scope to read the keys against is the one the
                        // hoisted sort lands in, not the one it was hoisted from:
                        // with this SELECT's list already taken the `Sort` arm
                        // derives a table of its own, so either way the stack below
                        // it meets a SELECT whose list is free.
                        let sorted = sort.input.as_ref();
                        let filters_scope =
                            filters_scope_their_projection(&lowered, false);
                        // With the stack folding the projection in, a key reading
                        // an output that cannot be repeated would be resolved into
                        // a second draw — see the `Sort` arm. Where the sort's
                        // order can be observed, the key alone then puts the
                        // projection in a scope, built here around the
                        // lowered stack so the ORDER BY the sort emits above it
                        // reads the outputs by name, on the same guarantee and
                        // with the same refusals. Where it cannot, the lowered
                        // stack is unparsed without the sort, which the `Sort`
                        // arm leaves out in the same place.
                        let keys_scope = !filters_scope
                            && sort_keys_scope_their_projection(&sort.expr, sorted)?
                                .is_some();
                        if keys_scope
                            && !Self::sort_order_is_observable(
                                sort.fetch,
                                query.as_ref(),
                                select,
                            )
                        {
                            return self.select_to_sql_recursively(
                                &lowered, query, select, relation,
                            );
                        }
                        let expr = if keys_scope {
                            scope_sort_keys(&sort.expr)?
                        } else if filters_scope {
                            sort.expr.clone()
                        } else {
                            let agg =
                                if self.projection_scopes_its_aggregate(sorted, select) {
                                    None
                                } else {
                                    find_agg_node_within_select(sort_plan, false)
                                };
                            let window_nodes =
                                find_window_nodes_within_select(sort_plan, None, false);
                            let windows: Option<Vec<&Window>> =
                                window_nodes.as_deref().map(|ws| ws.to_vec());
                            sort.expr
                                .iter()
                                .map(|sort_expr| {
                                    unproject_sort_expr(
                                        sort_expr.clone(),
                                        agg,
                                        windows.as_deref(),
                                        sorted,
                                    )
                                })
                                .collect::<Result<Vec<_>>>()?
                        };
                        let lowered = if keys_scope {
                            self.ensure_scope_captures_no_outer_reference(
                                sort.expr.iter().map(|key| &key.expr).chain(
                                    filter_stack(&lowered)
                                        .0
                                        .into_iter()
                                        .map(|filter| &filter.predicate),
                                ),
                                select,
                                sorted.schema(),
                                unrepeatable_sort_key_refusal,
                            )?;
                            self.prepare_sort_key_scope(sorted.schema(), query, select)?;
                            Arc::new(scope_filters_over_projection(&lowered)?)
                        } else {
                            lowered
                        };
                        let hoisted = LogicalPlan::Sort(Sort {
                            expr,
                            input: lowered,
                            fetch: None,
                        });
                        return self.select_to_sql_recursively(
                            &hoisted, query, select, relation,
                        );
                    }
                    // A predicate can reference an output of the projection this
                    // SELECT folds in, which a `WHERE` cannot read by name: it
                    // binds against the relations read, not the SELECT list. The
                    // expression producing the output is inlined instead — unless
                    // it is volatile, when repeating it draws a second value. That
                    // output is only readable from a SELECT above the one
                    // computing it, so the projection becomes a derived table.
                    let below = projection_below_filters(plan);
                    if let Some(filtered) = &below {
                        let unrepeatable =
                            stacked_filters_read_unrepeatable_output(plan, filtered);
                        // Whether the scope is built here. Read from the same
                        // helper the sort hoist above consults, so the ORDER BY it
                        // emits cannot disagree with the repair chosen here.
                        let scoped_here = filters_scope_their_projection(
                            plan,
                            select.already_projected(),
                        );
                        if unrepeatable {
                            // Whether the scope is built here, the projection is
                            // already a derived table from an enclosing projection,
                            // or the filters read it through a `SubqueryAlias` the
                            // alias arm derives, the predicate reads the output
                            // through a derived table, on the same guarantee.
                            self.ensure_derived_table_fixes_volatile_outputs()?;
                        }
                        // The predicate ends up in this SELECT's `WHERE` addressing the
                        // derived table's output by bare name — whether the scope is
                        // built below or an enclosing projection has already made the
                        // projection a derived table — which is right only while that
                        // derived table is the SELECT's sole relation. A join input sits
                        // beside another relation: its `ON` still names the hidden one,
                        // and a bare name can be ambiguous. Through an alias under a
                        // taken list the reference binds to the alias instead, so that
                        // shape is kept; with the list free the alias folds onto the
                        // scan, and a join input has no list of its own to take.
                        if (unrepeatable || scoped_here)
                            && select.within_join_input()
                            && (filtered.alias.is_none() || !select.already_projected())
                        {
                            return if unrepeatable {
                                unrepeatable_output_refusal(
                                    "when the projection is an input of a join",
                                )
                            } else if filtered.alias.is_some() {
                                not_impl_err!(
                                    "Unparsing a filter on a computed output of an aliased projection is not supported when the projection is an input of a join"
                                )
                            } else {
                                not_impl_err!(
                                    "Unparsing a filter that cannot be repeated over a DISTINCT is not supported when the DISTINCT is an input of a join"
                                )
                            };
                        }
                        if scoped_here {
                            // The clauses this SELECT already carries — an ORDER BY from
                            // a sort above the stack, a WHERE from a filter above that
                            // sort — were emitted against the projection's relations,
                            // which the derived table is about to hide. They read its
                            // outputs by name now, like the predicates the scope rewrites
                            // itself. A clause holding a subquery is left alone by the
                            // visitors, and would keep naming the hidden relation: refused.
                            // The derived table is built around whatever the
                            // filters stand on. That is the `SubqueryAlias` itself
                            // when one is directly below them, and the derived table
                            // then carries its name, so `alias.output` still binds —
                            // to the derived table now. Read through a `DISTINCT`
                            // the alias is a level further down, enclosed by an
                            // unnamed derived table, and the name it gave those
                            // outputs is hidden like the relation's own.
                            let mut hidden_qualifiers = enclosed_qualifiers(
                                &filtered.projection.schema,
                                |name| self.emitted_column_name(name),
                            )?;
                            if let Some(alias) = filtered.alias
                                && filtered.through_distinct
                            {
                                for (spelling, columns) in
                                    enclosed_qualifiers(&alias.schema, |name| {
                                        self.emitted_column_name(name)
                                    })?
                                {
                                    hidden_qualifiers
                                        .entry(spelling)
                                        .or_default()
                                        .extend(columns);
                                }
                            }
                            self.ensure_scope_captures_no_outer_reference(
                                filter_stack(plan)
                                    .0
                                    .into_iter()
                                    .map(|filter| &filter.predicate),
                                select,
                                &filtered.projection.schema,
                                unrepeatable_output_refusal,
                            )?;
                            self.repoint_clauses_onto_derived_table(
                                &hidden_qualifiers,
                                query,
                                select,
                                unrepeatable_output_refusal,
                            )?;
                            let scoped = scope_filters_over_projection(plan)?;
                            return self.select_to_sql_recursively(
                                &scoped, query, select, relation,
                            );
                        }
                    }
                    // Inlined only where the projection folds into this SELECT: not
                    // under a taken list, and not through an alias, whose arm derives
                    // the projection and lets the reference bind to the alias.
                    let predicate = match below.as_ref().filter(|filtered| {
                        !select.already_projected() && filtered.alias.is_none()
                    }) {
                        Some(filtered) => unproject_projection_exprs(
                            filter.predicate.clone(),
                            filtered.projection,
                        )?,
                        None => filter.predicate.clone(),
                    };
                    let filter_expr = self.expr_to_sql(&predicate)?;
                    select.note_clause_outer_references(&predicate);
                    select.selection(Some(filter_expr));
                }

                self.select_to_sql_recursively(
                    filter.input.as_ref(),
                    query,
                    select,
                    relation,
                )
            }
            LogicalPlan::Limit(limit) => {
                // A limit that bounds nothing passes its input through. When the
                // query already has a row limit, writing this one would replace
                // it, so it is not written; otherwise it is kept as written
                // (`OFFSET 0` is a common optimization fence).
                let bounds_rows = Self::limit_bounds_rows(limit)?;
                if !bounds_rows && query.as_ref().is_some_and(QueryBuilder::has_row_limit)
                {
                    return self.select_to_sql_recursively(
                        limit.input.as_ref(),
                        query,
                        select,
                        relation,
                    );
                }
                // A join input's limit has no faithful home in the enclosing
                // query, whatever else that query carries: its `LIMIT` bounds
                // the join's output, not one input's contribution to it. The
                // derived table takes the scan's own name, which is what the
                // join's `ON` and the select list already call this input
                // (spiceai/spiceai#14375).
                if select.within_join_input()
                    && (limit.fetch.is_some() || limit.skip.is_some())
                {
                    return self.derive_join_input_limit(plan, select, relation);
                }
                // Limit can be top-level plan for derived table
                if select.already_projected() {
                    return self.derive_with_dialect_alias(
                        DERIVED_LIMIT_ALIAS,
                        plan,
                        relation,
                        false,
                        vec![],
                    );
                }
                if (limit.fetch.is_some() || limit.skip.is_some())
                    && Self::row_limit_needs_own_scope(plan, select)?
                {
                    return self.derive_row_limited_scope(plan, select, relation, false);
                }
                // A row limit directly over another one shares this query's
                // single `LIMIT`/`OFFSET`, so the two are combined into it.
                if let Some(merged) = Self::merge_stacked_row_limit(limit)? {
                    return self
                        .select_to_sql_recursively(&merged, query, select, relation);
                }
                // A row limit or `ORDER BY` already on this query came from a
                // node above this one, so this limit runs first. One `SELECT`
                // cannot state that: writing this limit would replace the
                // outer one, or put the outer sort before it. The limited rows
                // become a derived table under the name of the relation they
                // scan, which the clauses already written still read. That
                // table's order is lost, so it is taken only where the outer
                // `ORDER BY` restates the order or the rows carry none.
                if bounds_rows
                    && let Some(q) = query.as_ref()
                    && (q.has_row_limit() || q.has_order_by())
                {
                    let order_restated = q.has_order_by();
                    if order_restated || !Self::carries_order(plan) {
                        return self.derive_row_limited_scope(
                            plan,
                            select,
                            relation,
                            order_restated,
                        );
                    }
                    return not_impl_err!(
                        "Unparsing an ordered row limit below another row limit in the same query is not supported"
                    );
                }
                if let Some(fetch) = &limit.fetch {
                    let Some(query) = query.as_mut() else {
                        return internal_err!(
                            "Limit operator only valid in a statement context."
                        );
                    };
                    query.limit(Some(self.expr_to_sql(fetch)?));
                }

                if let Some(skip) = &limit.skip {
                    let Some(query) = query.as_mut() else {
                        return internal_err!(
                            "Offset operator only valid in a statement context."
                        );
                    };

                    query.offset(Some(ast::Offset {
                        rows: ast::OffsetRows::None,
                        value: self.expr_to_sql(skip)?,
                    }));
                }

                self.select_to_sql_recursively(
                    limit.input.as_ref(),
                    query,
                    select,
                    relation,
                )
            }
            LogicalPlan::Sort(sort) => {
                // A join input's order is not one the join keeps, so a sort
                // there with no fetch orders nothing and is not written. One
                // with a fetch selects that input's top rows, which the
                // enclosing query cannot state: its `ORDER BY` and `LIMIT`
                // would order and bound the join's output instead.
                if select.within_join_input() {
                    if sort.fetch.is_none() {
                        return self.select_to_sql_recursively(
                            sort.input.as_ref(),
                            query,
                            select,
                            relation,
                        );
                    }
                    return self.derive_join_input_limit(plan, select, relation);
                }
                // Sort can be top-level plan for derived table
                if select.already_projected() {
                    // The derived table is unparsed with a builder of its own,
                    // which no longer knows this SELECT is an EXISTS body or a
                    // join input, so it would take the sort's order as observable
                    // and scope a key reading an output that cannot be repeated,
                    // or refuse it on a dialect that cannot take the scope. Decide
                    // here, as the scoping below does: where the order reaches
                    // nothing, the sort is left out.
                    let scopes_its_input = sort_keys_scope_their_projection(
                        &sort.expr,
                        sort.input.as_ref(),
                    )?
                    .is_some()
                        || sort_keys_scope_their_distinct(
                            &sort.expr,
                            sort.input.as_ref(),
                        )
                        .is_some();
                    if scopes_its_input
                        && !Self::sort_order_is_observable(
                            sort.fetch,
                            query.as_ref(),
                            select,
                        )
                    {
                        return self.select_to_sql_recursively(
                            sort.input.as_ref(),
                            query,
                            select,
                            relation,
                        );
                    }
                    return self.derive_with_dialect_alias(
                        DERIVED_SORT_ALIAS,
                        plan,
                        relation,
                        false,
                        vec![],
                    );
                }
                // A `Sort` carrying a `fetch` renders that fetch as this
                // query's `LIMIT`, so it reorders against a predicate above it
                // exactly as a `Limit` node does — but it cannot be moved into
                // a derived table the way a `Limit` can, because SQL does not
                // carry a derived table's row order out to the query selecting
                // from it. (A sort without a fetch reorders nothing: `ORDER BY`
                // is evaluated after `WHERE` either way.)
                if sort.fetch.is_some() && Self::row_limit_needs_own_scope(plan, select)?
                {
                    return not_impl_err!(
                        "Unparsing a filter applied after a sort's fetch is not supported"
                    );
                }

                // A key that is not the bare output name has the output's expression
                // inlined below (`unproject_sort_expr`), and for an output that
                // cannot be repeated that is a second draw: `ORDER BY (r + 1)`
                // inlined as `ORDER BY (random() + 1)` would order the rows by a
                // value the SELECT list never showed. Where that order can be
                // observed (`sort_order_is_observable`), such a key reads the output
                // by name from a SELECT above the one computing it, so the projection
                // becomes a derived table — the repair a predicate on such an
                // output gets, on the same guarantee, gated and refused the same way.
                // Where it cannot, the sort is left out: its order reaches nothing,
                // a derived table there would hide the relation a join's `ON` or an
                // EXISTS correlation names, and its `ORDER BY` written onto this
                // query could replace the one a sort above already set.
                if let Some(projection) =
                    sort_keys_scope_their_projection(&sort.expr, sort.input.as_ref())?
                {
                    if !Self::sort_order_is_observable(sort.fetch, query.as_ref(), select)
                    {
                        return self.select_to_sql_recursively(
                            sort.input.as_ref(),
                            query,
                            select,
                            relation,
                        );
                    }
                    // Refused first, so a dialect or join input the scope cannot fix
                    // is what is reported rather than a failure building the scope.
                    self.ensure_sort_key_scope_is_possible(select)?;
                    // The derived table exposes every column a key carries through
                    // it beside the projection's outputs, and an outer reference
                    // binds to either alike.
                    let (scoped, derived) = scope_sort_over_projection(sort, projection)?;
                    self.ensure_scope_captures_no_outer_reference(
                        sort.expr.iter().map(|key| &key.expr),
                        select,
                        &derived,
                        unrepeatable_sort_key_refusal,
                    )?;
                    self.prepare_sort_key_scope(&projection.schema, query, select)?;
                    return self
                        .select_to_sql_recursively(&scoped, query, select, relation);
                }

                // Over a DISTINCT the key is not resolved at all, and the ORDER BY of
                // a SELECT DISTINCT may name only what its list shows, so a key that
                // is more than an output's name reads the outputs from a SELECT
                // above it (`sort_keys_scope_their_distinct`). A key reading an
                // output that cannot be repeated takes the dialect gate the
                // projection's scope above takes.
                if let Some(reads_unrepeatable_output) =
                    sort_keys_scope_their_distinct(&sort.expr, sort.input.as_ref())
                {
                    if !Self::sort_order_is_observable(sort.fetch, query.as_ref(), select)
                    {
                        return self.select_to_sql_recursively(
                            sort.input.as_ref(),
                            query,
                            select,
                            relation,
                        );
                    }
                    self.ensure_sort_scope_is_possible(
                        select,
                        reads_unrepeatable_output,
                        distinct_sort_key_refusal,
                    )?;
                    let derived = sort.input.schema();
                    // The filters between the sort and the `DISTINCT` are emitted
                    // beside the keys, above the derived table, so their outer
                    // references are exposed to it alike.
                    self.ensure_scope_captures_no_outer_reference(
                        sort.expr.iter().map(|key| &key.expr).chain(
                            filter_stack(sort.input.as_ref())
                                .0
                                .into_iter()
                                .map(|filter| &filter.predicate),
                        ),
                        select,
                        derived,
                        distinct_sort_key_refusal,
                    )?;
                    self.prepare_sort_scope(
                        derived,
                        query,
                        select,
                        reads_unrepeatable_output,
                        distinct_sort_key_refusal,
                    )?;
                    let scoped = scope_sort_over_distinct(sort)?;
                    return self
                        .select_to_sql_recursively(&scoped, query, select, relation);
                }

                let Some(query_ref) = query else {
                    return internal_err!(
                        "Sort operator only valid in a statement context."
                    );
                };

                if let Some(fetch) = sort.fetch {
                    // A row limit directly above this sort was merged with its
                    // fetch in the `Limit` arm, so a row limit or `ORDER BY`
                    // already on this query came from above another clause, and
                    // this fetch runs first. As in the `Limit` arm, the fetched
                    // rows become a derived table named for the relation they
                    // scan, where the outer `ORDER BY` restates their order.
                    if query_ref.has_order_by() {
                        return self
                            .derive_row_limited_scope(plan, select, relation, true);
                    }
                    if query_ref.has_row_limit() {
                        return not_impl_err!(
                            "Unparsing a sort's fetch below another row limit in the same query is not supported"
                        );
                    }
                    query_ref.limit(Some(ast::Expr::value(ast::Value::Number(
                        fetch.to_string(),
                        false,
                    ))));
                }

                // The projection below may be about to move the aggregate into a
                // scope of its own. The aggregate is then not this SELECT's, and the
                // sort key has to stay the reference the plan holds so it names that
                // scope's output rather than the grouping expression inside it.
                let agg = if self
                    .projection_scopes_its_aggregate(sort.input.as_ref(), select)
                {
                    None
                } else {
                    find_agg_node_within_select(plan, select.already_projected())
                };
                let window_nodes = find_window_nodes_within_select(
                    plan,
                    None,
                    select.already_projected(),
                );
                let windows: Option<Vec<&Window>> =
                    window_nodes.as_deref().map(|ws| ws.to_vec());
                // unproject sort expressions
                let sort_exprs: Vec<SortExpr> = sort
                    .expr
                    .iter()
                    .map(|sort_expr| {
                        Self::unproject_sort_expr_in_scope(
                            sort_expr.clone(),
                            agg,
                            windows.as_deref(),
                            sort.input.as_ref(),
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;

                // An `ORDER BY` already on this query came from a sort above
                // this one with no row limit between them (the `Limit` arm and
                // the fetch check above refuse one), so it decides the order and
                // this sort's is not written over it.
                if !query_ref.has_order_by() {
                    query_ref.order_by(self.order_by_to_sql(&sort_exprs)?);
                    for sort_expr in &sort_exprs {
                        select.note_clause_outer_references(&sort_expr.expr);
                    }
                }

                self.select_to_sql_recursively(
                    sort.input.as_ref(),
                    query,
                    select,
                    relation,
                )
            }
            LogicalPlan::Aggregate(agg) => {
                // A SELECT expresses a single grouping, so an aggregate stacked below the
                // one this SELECT already carries has to become a derived table. Stacked
                // aggregates are what `single_distinct_to_groupby` produces for
                // `count(DISTINCT c)`: an outer `count(alias1)` over an inner
                // `GROUP BY c AS alias1`. Folding both into one SELECT would emit
                // `count(alias1)` against the base table — `alias1` does not exist there,
                // and where it happens to, the DISTINCT is silently gone.
                if select.already_aggregated() {
                    return self.derive_stacked_aggregate(plan, select, relation);
                }
                // A projection claims the aggregate it reads by setting this
                // SELECT's `GROUP BY`, and the search for that aggregate stops at
                // a join. One reached here after the projection, with no
                // `GROUP BY` set, was never claimed: it is a join input's, or sits
                // below a projection that does not take it. Walking on into its
                // input would drop the grouping and return its input's rows, so it
                // becomes a derived table of its own.
                if select.already_projected() && !select.has_group_by() {
                    return self.derive_unclaimed_aggregate(plan, select, relation);
                }
                select.mark_aggregated();

                // Aggregation can be already handled in the projection case
                if !select.already_projected() {
                    let unparser_agg_scope = UnparserAggScope::new(agg);
                    // The query returns the group and aggregate expressions themselves
                    // (a projection above would have taken the list), in the order the
                    // plan's schema has them: group keys first, then aggregates. A
                    // consumer reading the result by position, and a `g.*` over this
                    // SELECT as a derived table, depend on that order.
                    let exprs: Vec<_> = agg
                        .group_expr
                        .iter()
                        .chain(agg.aggr_expr.iter())
                        .cloned()
                        .map(|expr| {
                            self.select_item_to_sql(&unparser_agg_scope.normalize(expr)?)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    select.projection(exprs);

                    select.group_by(ast::GroupByExpr::Expressions(
                        self.group_by_keys(agg, &unparser_agg_scope)?,
                        vec![],
                    ));
                } else if !matches!(
                    agg.input.as_ref(),
                    LogicalPlan::Aggregate(_) | LogicalPlan::Projection(_)
                ) && Self::contains_aggregate_before_relation(
                    agg.input.as_ref(),
                ) {
                    // An aggregate directly below is scoped by the stacked-aggregate
                    // branch above when the walk reaches it (a numbered alias, with
                    // this SELECT's references requalified onto it), and a projection
                    // directly below derives itself. Only a stack with another node
                    // between the two aggregates (a filter, sort, limit, ...) needs
                    // its input derived here, since that node would otherwise fold
                    // into this SELECT against the wrong aggregate.
                    return self.derive_with_alias_when_named(
                        || self.next_free_derived_aggregate_alias(select),
                        agg.input.as_ref(),
                        relation,
                        false,
                        vec![],
                    );
                }

                self.select_to_sql_recursively(
                    agg.input.as_ref(),
                    query,
                    select,
                    relation,
                )
            }
            LogicalPlan::Distinct(distinct) => {
                // Distinct can be top-level plan for derived table
                if select.already_projected() {
                    return self.derive_with_dialect_alias(
                        DERIVED_DISTINCT_ALIAS,
                        plan,
                        relation,
                        false,
                        vec![],
                    );
                }

                // If this distinct is the parent of a Union and we're in a query context,
                // then we need to unparse as a `UNION` rather than a `UNION ALL`.
                if let Distinct::All(input) = distinct
                    && matches!(input.as_ref(), LogicalPlan::Union(_))
                    && let Some(query_mut) = query.as_mut()
                {
                    query_mut.distinct_union();
                    return self.select_to_sql_recursively(
                        input.as_ref(),
                        query,
                        select,
                        relation,
                    );
                }

                let (select_distinct, input) = match distinct {
                    Distinct::All(input) => (ast::Distinct::Distinct, input.as_ref()),
                    Distinct::On(on) => {
                        let exprs = on
                            .on_expr
                            .iter()
                            .map(|e| self.expr_to_sql(e))
                            .collect::<Result<Vec<_>>>()?;
                        let items = on
                            .select_expr
                            .iter()
                            .map(|e| self.select_item_to_sql(e))
                            .collect::<Result<Vec<_>>>()?;
                        if let Some(sort_expr) = &on.sort_expr {
                            if let Some(query_ref) = query {
                                // An `ORDER BY` already on this query came from
                                // a sort above, which orders the distinct rows;
                                // this one picks a row per key, and must lead
                                // with the `DISTINCT ON` keys. One `ORDER BY`
                                // cannot state both.
                                if query_ref.has_order_by() {
                                    return not_impl_err!(
                                        "Unparsing a sort above a DISTINCT ON with its own sort in the same query is not supported"
                                    );
                                }
                                query_ref.order_by(self.sorts_to_sql(sort_expr)?);
                                for sort_expr in sort_expr {
                                    select.note_clause_outer_references(&sort_expr.expr);
                                }
                            } else {
                                return internal_err!(
                                    "Sort operator only valid in a statement context."
                                );
                            }
                        }
                        select.projection(items);
                        (ast::Distinct::On(exprs), on.input.as_ref())
                    }
                };
                select.distinct(Some(select_distinct));
                self.select_to_sql_recursively(input, query, select, relation)
            }
            LogicalPlan::Join(join) => {
                // Kept apart by input: where a filter may be re-emitted depends
                // on which side of the join it came from (see
                // `split_join_on_and_where_filters`).
                let mut left_scan_filters = vec![];
                let mut right_scan_filters = vec![];
                let (left_plan, right_plan) = if Self::swaps_join_inputs(join.join_type) {
                    (&join.right, &join.left)
                } else {
                    (&join.left, &join.right)
                };
                // A subquery in `ON` is refused by some dialects, and an outer join
                // cannot move it to `WHERE`. The non-preserved input's own scope is
                // the remaining clause that selects the same rows.
                let (scoped_join_filter, scoped_for_input) =
                    Self::scope_subquery_onto_non_preserved_input(join);
                let (mut left_scoped, mut right_scoped) = match join.join_type {
                    JoinType::Right => (scoped_for_input, vec![]),
                    _ => (vec![], scoped_for_input),
                };
                // A FULL JOIN preserves both inputs, so a predicate from either
                // one has no clause of the enclosing query: `ON` would let the
                // rows it rejects reappear as unmatched, and `WHERE` would
                // discard the other input's unmatched rows. Each input's
                // predicates stay in the scope that applies them — a derived
                // table around the scan they filter. That rule is inherited by
                // every join nested inside such an input, since its scans are
                // reached by this same walk and would otherwise route their
                // filters to the shared `WHERE`.
                let enclosed_by_full_join = select.input_predicates_stay_scoped();
                let inputs_keep_predicates =
                    enclosed_by_full_join || join.join_type == JoinType::Full;
                // A semi or anti join filters its probe side with a predicate
                // that goes to the shared `WHERE`, which below a FULL JOIN is
                // the clause that discards the rows the join preserves. A mark
                // join is refused too: its `EXISTS` replaces the mark column
                // where the enclosing query reads it, and `EXISTS` is never
                // NULL — but the mark is, on a row the FULL JOIN null-extends,
                // so `NOT x.mark` or `x.mark IS NULL` above the FULL JOIN would
                // keep or drop that row differently from the plan.
                if enclosed_by_full_join
                    && matches!(
                        join.join_type,
                        JoinType::LeftSemi
                            | JoinType::LeftAnti
                            | JoinType::RightSemi
                            | JoinType::RightAnti
                            | JoinType::LeftMark
                            | JoinType::RightMark
                    )
                {
                    return not_impl_err!(
                        "Unparsing a semi, anti or mark join as a FULL JOIN input is not supported"
                    );
                }
                let inputs_kept_predicates_before =
                    select.set_input_predicates_stay_scoped(inputs_keep_predicates);
                // What a FULL JOIN's inputs contribute to `WHERE` is checked
                // once both are walked; anything at all is a predicate the
                // rules above failed to keep scoped. The predicate already
                // there came from above this join and stays in place — a
                // row-limited input reads it to decide whether it needs a
                // scope of its own, and a mark join rewrites it in place.
                let predicates_added_before = select.predicates_added();
                // If there's an outer projection plan, it will already set up the projection.
                // In that case, we don't need to worry about setting up the projection here.
                // The outer projection plan will handle projecting the correct columns.
                let already_projected = select.already_projected();
                // A join that is another join's right input is a joined table
                // of its own on that join's right, not a further entry in
                // the shared `FROM` — whose last entry is the enclosing
                // join's left side, so appending there would put this join's
                // right side before the relation it joins to (#14373).
                let is_right_join_input = select.in_right_join_input();
                Self::refuse_mark_join_on_null_extended_input(select, join.join_type)?;

                let scoped_probe = if matches!(
                    join.join_type,
                    JoinType::LeftSemi
                        | JoinType::LeftAnti
                        | JoinType::LeftMark
                        | JoinType::RightSemi
                        | JoinType::RightAnti
                        | JoinType::RightMark
                ) {
                    self.projected_exists_input(left_plan)?
                } else {
                    None
                };
                let mut left_scan_fetch = None;
                let mut left_scan_only_filters = vec![];
                let left_plan = if already_projected
                    && scoped_probe.is_none()
                    && !select.projects_a_wildcard()
                {
                    Self::unwrap_qualified_passthrough_scan_projection(left_plan)?
                } else {
                    Arc::clone(left_plan)
                };
                let left_plan = match if scoped_probe.is_some() {
                    None
                } else {
                    try_transform_to_simple_table_scan_with_filters(&left_plan)?
                } {
                    Some(scan) => {
                        Self::refuse_volatile_join_input_filters(&scan.filters)?;
                        left_scan_filters.extend(scan.filters);
                        left_scan_only_filters = scan.scan_filters;
                        left_scan_fetch = scan.fetch;
                        Arc::new(scan.plan)
                    }
                    None => left_plan,
                };
                // A qualified pass-through projection over a join is flattened
                // into this already-projected SELECT rather than derived, so
                // the join condition above can still name the aliases inside it.
                let left_plan = if already_projected {
                    Self::unwrap_qualified_passthrough_join_projection(left_plan)
                } else {
                    left_plan
                };

                if join.join_type == JoinType::Right {
                    let (kept, scoped) = partition_subquery_filters(std::mem::take(
                        &mut left_scan_filters,
                    ));
                    left_scan_filters = kept;
                    left_scoped.extend(scoped);
                }

                // A join that null-extends its left input must not let a
                // predicate from that subtree reach the SELECT-global `WHERE`:
                // `WHERE` is evaluated after this join and would discard the
                // very rows this join preserves. Set the accumulated predicate
                // aside, see what the left subtree adds, and fold that into
                // this join's `ON` instead (where, for the non-preserved side,
                // it means the same thing).
                // This relocation is only valid when the left input is not
                // preserved. A FULL JOIN also null-extends its left input, but
                // preserves left rows, so moving the predicate into ON would
                // make filtered-out left rows reappear as unmatched rows.
                // The predicate already there stays in place for the walk — a
                // mark join in this input rewrites the mark it produces wherever
                // that predicate reads it — and what the walk adds is `AND`ed on
                // after it, so it is told apart by position.
                // Below a FULL JOIN's input there is nothing to relocate: the
                // marked walk keeps every predicate the left subtree carries in
                // that subtree's own scope.
                let left_is_null_extended =
                    matches!(join.join_type, JoinType::Right) && !enclosed_by_full_join;
                let outer_conjuncts_before_left = if left_is_null_extended {
                    select.selection_conjunct_count()
                } else {
                    0
                };

                // Where the left input's joins start in the shared `FROM`: what its
                // walk appends there from this position on is its own.
                let left_joins_from = select.last_from_join_count();
                // A RIGHT JOIN null-extends its left input, a FULL JOIN both of
                // its inputs: a mark join reached there is refused (see above).
                if let Some((alias, input)) = scoped_probe {
                    self.derive(
                        input.as_ref(),
                        relation,
                        Some(
                            self.new_table_alias(alias.alias.table().to_string(), vec![]),
                        ),
                        false,
                    )?;
                } else {
                    self.walk_possibly_null_extended_join_input(
                        matches!(join.join_type, JoinType::Right | JoinType::Full),
                        left_plan.as_ref(),
                        query,
                        select,
                        relation,
                    )?;
                }
                Self::refuse_scoped_subquery_on_joined_input(
                    &left_scoped,
                    left_plan.as_ref(),
                )?;

                // A FULL JOIN preserves both sides, so neither `ON` nor
                // `WHERE` can express a filter that came from just one
                // side's `TableScan` (see `split_join_on_and_where_filters`),
                // and no clause of the enclosing query can express one input's
                // `fetch`. Isolate that side in a derived table instead, and
                // drop the filters from `left_scan_filters` so they are not
                // also routed to `ON`/`WHERE` below. A join nested inside a
                // FULL JOIN's input does the same for its own scans, since the
                // `WHERE` it would otherwise reach is the FULL JOIN's.
                if left_scan_fetch.is_some()
                    || (inputs_keep_predicates && !left_scan_filters.is_empty())
                    || !left_scoped.is_empty()
                {
                    if inputs_keep_predicates {
                        Self::refuse_aliased_scan_with_a_subquery_filter(
                            left_plan.as_ref(),
                            &left_scan_filters,
                        )?;
                    }
                    let mut side_filters = std::mem::take(&mut left_scoped);
                    if left_scan_fetch.is_some() || inputs_keep_predicates {
                        side_filters.append(&mut left_scan_filters);
                    }
                    self.derive_join_side(
                        left_plan.as_ref(),
                        side_filters,
                        &left_scan_only_filters,
                        left_scan_fetch,
                        relation,
                    )?;
                }

                let hoisted_from_left = if left_is_null_extended {
                    Self::take_contribution_for_on(
                        select,
                        outer_conjuncts_before_left,
                        "RIGHT JOIN",
                    )?
                } else {
                    None
                };

                let is_exists_join = matches!(
                    join.join_type,
                    JoinType::LeftSemi
                        | JoinType::LeftAnti
                        | JoinType::LeftMark
                        | JoinType::RightSemi
                        | JoinType::RightAnti
                        | JoinType::RightMark
                );

                let left_projection: Option<Vec<ast::SelectItem>> = if !already_projected
                {
                    Some(self.join_input_select_items(
                        left_plan.as_ref(),
                        is_exists_join,
                        relation,
                        Some(left_joins_from),
                        select,
                    )?)
                } else {
                    None
                };

                // The build (right) side of an EXISTS-style join is emitted as
                // a self-contained subquery (see `build_exists_subquery`), so
                // it must not be unparsed into the shared `select` here. Doing
                // so would leak its projection, joins, DISTINCT and WHERE
                // clauses into the outer query. Regular joins unparse it into
                // the shared `select` as usual.
                let mut right_relation = RelationBuilder::default();
                // What a null-extended right input's *nested* joins add to the
                // shared `WHERE`, folded into this join's `ON` below — see
                // `left_is_null_extended` for the mirror image. A scan's own
                // filters never reach here: they are peeled above and routed by
                // `split_join_on_and_where_filters`.
                let mut hoisted_from_right: Option<ast::Expr> = None;
                let right_plan: Arc<LogicalPlan> = if is_exists_join {
                    Arc::clone(right_plan)
                } else {
                    let mut right_scan_fetch = None;
                    let mut right_scan_only_filters = vec![];
                    let right_plan = if already_projected && !select.projects_a_wildcard()
                    {
                        Self::unwrap_qualified_passthrough_scan_projection(right_plan)?
                    } else {
                        Arc::clone(right_plan)
                    };
                    let right_plan =
                        match try_transform_to_simple_table_scan_with_filters(
                            &right_plan,
                        )? {
                            Some(scan) => {
                                Self::refuse_volatile_join_input_filters(&scan.filters)?;
                                right_scan_filters.extend(scan.filters);
                                right_scan_only_filters = scan.scan_filters;
                                right_scan_fetch = scan.fetch;
                                Arc::new(scan.plan)
                            }
                            None => right_plan,
                        };
                    // A predicate lifted out of the non-preserved input carrying a
                    // subquery cannot go to `ON`, which some dialects refuse it in,
                    // nor to `WHERE`, which would discard the rows the join
                    // preserves. It selects the same rows applied to that input, so
                    // it stays in the input's own scope.
                    if join.join_type == JoinType::Left {
                        let (kept, scoped) = partition_subquery_filters(std::mem::take(
                            &mut right_scan_filters,
                        ));
                        right_scan_filters = kept;
                        right_scoped.extend(scoped);
                    }

                    // A qualified pass-through projection over a join becomes a
                    // nested join rather than a derived table, so the join
                    // condition can still name the aliases inside it. Not below
                    // a FULL JOIN, whose inputs keep their predicates in scopes
                    // this nested walk does not track. It is walked with a
                    // `SELECT` of its own and falls back to the walk below when
                    // that `SELECT` gains a predicate, so it contributes nothing
                    // to the shared `WHERE`.
                    if already_projected
                        && !select.input_predicates_stay_scoped()
                        && matches!(right_plan.as_ref(), LogicalPlan::Projection(_))
                        && let Some(nested_relation) = self
                            .join_input_to_nested_relation(right_plan.as_ref(), query)?
                    {
                        right_relation = nested_relation;
                    } else {
                        hoisted_from_right = self.walk_right_join_input(
                            join.join_type,
                            enclosed_by_full_join,
                            right_plan.as_ref(),
                            query,
                            select,
                            &mut right_relation,
                        )?;
                    }
                    Self::refuse_scoped_subquery_on_joined_input(
                        &right_scoped,
                        right_plan.as_ref(),
                    )?;
                    if right_scan_fetch.is_some()
                        || (inputs_keep_predicates && !right_scan_filters.is_empty())
                        || !right_scoped.is_empty()
                    {
                        if inputs_keep_predicates {
                            Self::refuse_aliased_scan_with_a_subquery_filter(
                                right_plan.as_ref(),
                                &right_scan_filters,
                            )?;
                        }
                        let mut side_filters = std::mem::take(&mut right_scoped);
                        if right_scan_fetch.is_some() || inputs_keep_predicates {
                            side_filters.append(&mut right_scan_filters);
                        }
                        self.derive_join_side(
                            right_plan.as_ref(),
                            side_filters,
                            &right_scan_only_filters,
                            right_scan_fetch,
                            &mut right_relation,
                        )?;
                    }
                    right_plan
                };

                // Table-scan filters extracted from the inputs must land in the
                // outer query. EXISTS-style joins have no outer `ON` clause, so
                // all such filters go to the outer `WHERE` (only the preserved
                // side is transformed above, so `right_scan_filters` is empty);
                // regular joins split them between `ON` and `WHERE`.
                let (join_filters, where_filters) = if is_exists_join {
                    (join.filter.clone(), left_scan_filters)
                } else {
                    Self::split_join_on_and_where_filters(
                        join.join_type,
                        scoped_join_filter.as_ref(),
                        left_scan_filters,
                        right_scan_filters,
                        inputs_keep_predicates,
                    )
                };
                // Every input walked above has now had its say; the flag was
                // this join's to set only for that walk.
                select.set_input_predicates_stay_scoped(inputs_kept_predicates_before);
                if join.join_type == JoinType::Full
                    && select.predicates_added() != predicates_added_before
                {
                    return internal_err!(
                        "A FULL JOIN input contributed a predicate to the enclosing WHERE, which would discard the rows the join preserves"
                    );
                }
                for filter in where_filters {
                    let filter_expr = self.expr_to_sql(&filter)?;
                    select.selection(Some(filter_expr));
                }

                let mut join_constraint = self.join_constraint_to_sql(
                    join.join_constraint,
                    &join.on,
                    join.null_equality,
                    join_filters.as_ref(),
                )?;
                // `USING`/`NATURAL` cannot carry an extra predicate. Normally
                // the predicate goes back where it was, since nothing is
                // gained by mangling the join — but a predicate hoisted from
                // the non-preserved side of a null-extending join has nowhere
                // else to go: returning it to the SELECT-global `WHERE` would
                // discard unmatched rows from the preserved side. Downgrade
                // to an equivalent `ON` constraint so it can be appended.
                if (hoisted_from_left.is_some() || hoisted_from_right.is_some())
                    && matches!(
                        join_constraint,
                        ast::JoinConstraint::Using(_) | ast::JoinConstraint::Natural
                    )
                {
                    join_constraint = self.join_conditions_to_sql_on(
                        &join.on,
                        join.null_equality,
                        join_filters.as_ref(),
                    )?;
                }
                let join_constraint = Self::and_hoisted_into_join_constraint(
                    join_constraint,
                    [hoisted_from_left, hoisted_from_right],
                    select,
                );

                let right_projection: Option<Vec<ast::SelectItem>> =
                    if !already_projected && !is_exists_join {
                        Some(self.join_input_select_items(
                            right_plan.as_ref(),
                            false,
                            &right_relation,
                            None,
                            select,
                        )?)
                    } else {
                        None
                    };

                match join.join_type {
                    JoinType::LeftSemi
                    | JoinType::LeftAnti
                    | JoinType::LeftMark
                    | JoinType::RightSemi
                    | JoinType::RightAnti
                    | JoinType::RightMark => {
                        let negated = match join.join_type {
                            JoinType::LeftSemi
                            | JoinType::RightSemi
                            | JoinType::LeftMark
                            | JoinType::RightMark => false,
                            JoinType::LeftAnti | JoinType::RightAnti => true,
                            _ => unreachable!(),
                        };
                        let exists_expr = self.exists_join_predicate(
                            right_plan.as_ref(),
                            join,
                            negated,
                        )?;

                        match join.join_type {
                            JoinType::LeftMark | JoinType::RightMark => {
                                // The mark is qualified by the build side, which
                                // is `right_plan` for both mark joins once the
                                // swap above has been applied — the same plan
                                // `build_exists_subquery` was just given. Reading
                                // `join.right`/`join.left` directly here instead
                                // is what lets the qualifier disagree with the
                                // body it marks.
                                let source_schema = right_plan.schema();
                                let (table_ref, _) = source_schema.qualified_field(0);
                                let column = self.col_to_sql(&Column::new(
                                    table_ref.cloned(),
                                    "mark",
                                ))?;
                                select.replace_mark(&column, &exists_expr);
                            }
                            _ => {
                                select.selection(Some(exists_expr));
                            }
                        }
                        if let Some(projection) = left_projection {
                            self.refuse_key_read_as_a_column(&projection, join)?;
                            select.projection(projection);
                        }
                    }
                    JoinType::Inner
                    | JoinType::Left
                    | JoinType::Right
                    | JoinType::Full => {
                        let Ok(Some(right_factor)) = right_relation.build() else {
                            return internal_err!("Failed to build right relation");
                        };
                        let ast_join = ast::Join {
                            relation: right_factor,
                            global: false,
                            join_operator: self
                                .join_operator_to_sql(join.join_type, join_constraint)?,
                        };
                        Self::attach_join(
                            select,
                            relation,
                            is_right_join_input,
                            ast_join,
                        )?;
                        if !already_projected {
                            let Some(left_projection) = left_projection else {
                                return internal_err!("Left projection is missing");
                            };

                            let Some(right_projection) = right_projection else {
                                return internal_err!("Right projection is missing");
                            };

                            let projection = self.join_select_list(
                                left_projection,
                                right_projection,
                                relation,
                                left_joins_from,
                                select,
                            )?;
                            select.projection(projection);
                        }
                    }
                }

                Ok(())
            }
            LogicalPlan::AsOfJoin(join) => {
                self.asof_join_to_sql(join, query, select, relation)
            }
            LogicalPlan::SubqueryAlias(plan_alias) => {
                let (plan, mut columns) =
                    subquery_alias_inner_query_and_columns(plan_alias);

                // An aliased join that is another join's right input is a
                // scope of its own: walked into the shared SELECT, its scans'
                // filters would be hoisted or placed under names the alias
                // then hides (`b.id = 'x'` beside `(b JOIN c) AS j`). Derived,
                // they stay inside and the alias is what the enclosing query
                // addresses.
                if select.in_right_join_input() && Self::is_joined_relation(plan) {
                    return self.derive_aliased_joined_right_input(
                        plan_alias, plan, columns, select, relation,
                    );
                }
                // The `TableScan` arm's reasoning, reached through a plain
                // alias: below a FULL JOIN's input, a scan that still carries
                // its filters keeps them in a derived table of its own, since
                // the enclosing query has no clause that would not discard the
                // rows the join preserves. The pushdown rewrite below would
                // materialize them as a `Filter` over the aliased scan, and the
                // `Filter` arm refuses one here — so without this the alias
                // turns a supported plan into `NotImplemented`.
                //
                // The derived table takes the alias's own name, which is what
                // the enclosing scope already calls this input, so nothing
                // above it rebinds. A column list means the alias renames the
                // scan's outputs, which the derived table cannot express here;
                // those keep the rewrite, and the refusal.
                //
                // A filter holding a subquery is refused outright: the rebase
                // below cannot descend into the subquery's plan, so a
                // reference it makes to the scan's own table would be
                // shadowed by the alias and bind to nothing (the join arm
                // raises the same refusal for a side it reaches directly).
                let scoped_alias_over_a_scan = columns.is_empty()
                    && select.already_projected()
                    && select.input_predicates_stay_scoped();
                if scoped_alias_over_a_scan
                    && let LogicalPlan::TableScan(scan) = plan
                    && scan.filters.iter().any(expr_contains_subquery)
                {
                    return not_impl_err!("{ALIASED_SCAN_SUBQUERY_FILTER_UNSUPPORTED}");
                }

                if scoped_alias_over_a_scan
                    && let LogicalPlan::TableScan(scan) = plan
                    && (!scan.filters.is_empty() || scan.fetch.is_some())
                    && scan.skip.is_none()
                {
                    let clean = LogicalPlanBuilder::scan(
                        scan.table_name.clone(),
                        Arc::clone(&scan.source),
                        scan.projection.clone(),
                    )?
                    .alias(plan_alias.alias.clone())?
                    .build()?;

                    // The filters still name the scan's own table, which the
                    // alias shadows inside the derived table — `FROM a AS s`
                    // leaves `a.id` unaddressable. Rebase them onto the alias,
                    // as the pushdown rewrite does for the same reason.
                    let table_schema = scan.source.schema();
                    let filter_schema = DFSchema::try_from_qualified_schema(
                        scan.table_name.clone(),
                        table_schema.as_ref(),
                    )?;
                    let mut filter_alias_rewriter = TableAliasRewriter {
                        table_schema: &filter_schema,
                        alias_name: plan_alias.alias.clone(),
                        rewrite_unqualified: true,
                    };
                    let filters = scan
                        .filters
                        .iter()
                        .cloned()
                        .map(|expr| expr.rewrite(&mut filter_alias_rewriter).data())
                        .collect::<Result<Vec<_>>>()?;

                    return self.derive_join_side(
                        &clean,
                        filters.clone(),
                        &filters,
                        scan.fetch,
                        relation,
                    );
                }

                let unparsed_table_scan = self.unparse_table_scan_pushdown(
                    plan,
                    Some(plan_alias.alias.clone()),
                    select.already_projected(),
                )?;

                // Pushing the alias down onto the scan requalifies the
                // projection's expressions onto it, so an output with no name
                // of its own is now named after the requalified expression —
                // `s.a + s.b` where the enclosing scope still refers to it as
                // `t.a + t.b`. Nothing the rewritten relation can report closes
                // that gap, because each name is the right one for its own
                // scope; the enclosing scope has to say what it calls the
                // columns, which is what a column list on the alias does.
                //
                // Keyed on the rewritten relation rather than on the input,
                // since the input's names still agree with the alias's — the
                // disagreement is created by the rewrite.
                //
                // Only once the `SELECT` list is taken. While it is free, the
                // rewritten projection is merged into *this* select and the
                // relation the alias lands on is the bare scan, whose columns
                // the emitted expressions still name — renaming those would
                // break a statement that binds. It is the taken list that
                // forces the projection out into a relation of its own, which
                // is the one whose single output goes unaddressable.
                if columns.is_empty()
                    && select.already_projected()
                    && let Some(rewritten) = &unparsed_table_scan
                {
                    columns =
                        Self::alias_columns_renamed_by_pushdown(plan_alias, rewritten);
                }

                // If the (possibly rewritten) inner plan builds its own
                // SELECT clauses (e.g. Aggregate adds GROUP BY, Window adds
                // OVER, etc.) and unparse_table_scan_pushdown couldn't reduce it,
                // we must emit a derived subquery: (SELECT ...) AS alias.
                // Without this, the recursive handler would merge those clauses
                // into the outer SELECT, losing the subquery structure entirely.
                if unparsed_table_scan.is_none() && Self::requires_derived_subquery(plan)
                {
                    // When the dialect does not support column aliases in
                    // table aliases (e.g. SQLite), inject the aliases into
                    // the inner projection before wrapping as a derived
                    // subquery.
                    if !columns.is_empty()
                        && !self.dialect.supports_column_alias_in_table_alias()
                    {
                        let Ok(rewritten_plan) =
                            inject_column_aliases_into_subquery(plan.clone(), columns)
                        else {
                            return internal_err!(
                                "Failed to transform SubqueryAlias plan"
                            );
                        };
                        return self.derive(
                            &rewritten_plan,
                            relation,
                            Some(self.new_table_alias(
                                plan_alias.alias.table().to_string(),
                                vec![],
                            )),
                            false,
                        );
                    }
                    return self.derive(
                        plan,
                        relation,
                        Some(self.new_table_alias(
                            plan_alias.alias.table().to_string(),
                            columns,
                        )),
                        false,
                    );
                }

                // if the child plan is a TableScan with pushdown operations, we don't need to
                // create an additional subquery for it
                if !select.already_projected() && unparsed_table_scan.is_none() {
                    select.projection(vec![ast::SelectItem::Wildcard(
                        ast::WildcardAdditionalOptions::default(),
                    )]);
                }
                let plan = unparsed_table_scan.unwrap_or_else(|| plan.clone());
                if !columns.is_empty()
                    && !self.dialect.supports_column_alias_in_table_alias()
                {
                    // Instead of specifying column aliases as part of the outer table, inject them directly into the inner projection
                    let rewritten_plan =
                        match inject_column_aliases_into_subquery(plan, columns) {
                            Ok(p) => p,
                            Err(e) => {
                                return internal_err!(
                                    "Failed to transform SubqueryAlias plan: {e}"
                                );
                            }
                        };

                    columns = vec![];

                    self.select_to_sql_recursively(
                        &rewritten_plan,
                        query,
                        select,
                        relation,
                    )?;
                } else {
                    // The alias attached below carries these names, so a derived
                    // table built during the walk does not have to name its own
                    // outputs to be addressable. Restored afterwards because this
                    // builder outlives the walk — a join derives its other side
                    // through the same one.
                    //
                    // The alias also keeps its own name in scope for the SELECT
                    // this walk builds, when it lands on a derived table read by
                    // that SELECT and does not rename the columns.
                    let outer = relation.has_columns_named_by_alias();
                    let outer_alias_in_scope =
                        relation.alias_in_scope().map(str::to_string);
                    relation.columns_named_by_alias(outer || !columns.is_empty());
                    relation.set_alias_in_scope(
                        columns
                            .is_empty()
                            .then(|| plan_alias.alias.table().to_string()),
                    );
                    self.select_to_sql_recursively(&plan, query, select, relation)?;
                    relation.columns_named_by_alias(outer);
                    relation.set_alias_in_scope(outer_alias_in_scope);
                }

                relation.alias(Some(
                    self.new_table_alias(plan_alias.alias.table().to_string(), columns),
                ));

                // If this SubqueryAlias wraps a FLATTEN (Snowflake unnest),
                // register the alias so the outer Projection can rewrite
                // column references to use VALUE.
                if self.dialect.unnest_as_lateral_flatten()
                    && find_unnest_node_until_relation(plan_alias.input.as_ref())
                        .is_some()
                {
                    select.add_flatten_table_alias(plan_alias.alias.table().to_string());
                }

                Ok(())
            }
            LogicalPlan::Union(union) => {
                // Covers cases where the UNION is a subquery and the projection is at the top level
                if select.already_projected() {
                    return self.derive_with_dialect_alias(
                        DERIVED_UNION_ALIAS,
                        plan,
                        relation,
                        false,
                        vec![],
                    );
                }

                let distinct_union =
                    query.as_ref().is_some_and(QueryBuilder::is_distinct_union);
                let input_exprs: Vec<SetExpr> = union
                    .inputs
                    .iter()
                    .enumerate()
                    .map(|(i, input)| {
                        self.union_input_to_sql(input, i == 0, distinct_union)
                    })
                    .collect::<Result<Vec<_>>>()?;

                assert_or_internal_err!(
                    input_exprs.len() >= 2,
                    "UNION operator requires at least 2 inputs"
                );

                let set_quantifier = if distinct_union {
                    self.dialect.union_distinct_set_quantifier()
                } else {
                    ast::SetQuantifier::All
                };

                // Build the union expression tree bottom-up by reversing the order
                // note that we are also swapping left and right inputs because of the rev
                let union_expr = input_exprs
                    .into_iter()
                    .rev()
                    .reduce(|a, b| SetExpr::SetOperation {
                        op: ast::SetOperator::Union,
                        set_quantifier,
                        left: Box::new(b),
                        right: Box::new(a),
                    })
                    .unwrap();

                let Some(query) = query.as_mut() else {
                    return internal_err!(
                        "UNION ALL operator only valid in a statement context"
                    );
                };
                query.body(Box::new(union_expr));

                Ok(())
            }
            LogicalPlan::Window(window) => {
                // Window nodes are usually handled simultaneously with Projection
                // nodes, where projected columns are unprojected back into their
                // corresponding window expressions. Manually built plans can have
                // Window nodes without an enclosing Projection, so in that case
                // the Window node itself must contribute its output expressions.
                let project_window_output = !select.already_projected();
                if project_window_output
                    && Self::window_input_requires_derived_subquery(window.input.as_ref())
                {
                    return self
                        .window_to_sql_with_derived_input(window, select, relation);
                }

                let agg = if project_window_output {
                    find_agg_node_within_select(plan, false)
                } else {
                    None
                };

                self.select_to_sql_recursively(
                    window.input.as_ref(),
                    query,
                    select,
                    relation,
                )?;

                if project_window_output {
                    self.project_window_output(&window.window_expr, select, agg)?;
                }

                Ok(())
            }
            LogicalPlan::EmptyRelation(_) => {
                // An EmptyRelation could be behind an UNNEST node. If the dialect supports UNNEST as a table factor,
                // a TableRelationBuilder will be created for the UNNEST node first.
                if !relation.has_relation() {
                    relation.empty();
                }
                Ok(())
            }
            LogicalPlan::Extension(extension) => {
                let mut query = query.as_mut();
                self.extension_to_sql(
                    extension.node.as_ref(),
                    &mut query,
                    &mut Some(select),
                    &mut Some(relation),
                )
            }
            LogicalPlan::Unnest(unnest) => {
                if !unnest.struct_type_columns.is_empty() {
                    if self.dialect.unnest_as_lateral_flatten() {
                        return not_impl_err!(
                            "Snowflake FLATTEN cannot unparse struct unnest: \
                             DataFusion expands struct fields into columns (horizontal), \
                             but Snowflake FLATTEN expands them into rows (vertical). \
                             Columns: {:?}",
                            unnest.struct_type_columns
                        );
                    }
                    return internal_err!(
                        "Struct type columns are not currently supported in UNNEST: {:?}",
                        unnest.struct_type_columns
                    );
                }

                // For Snowflake FLATTEN: if the relation hasn't been set yet
                // (UNNEST was in SELECT clause, not FROM clause), set the FLATTEN
                // relation here so the FROM clause is emitted.
                if self.dialect.unnest_as_lateral_flatten()
                    && !relation.has_relation()
                    && let Some(mut flatten_relation) =
                        self.try_unnest_to_lateral_flatten_sql(unnest)?
                {
                    // Use the alias already generated by the Projection
                    // handler so SELECT items and the FLATTEN relation
                    // reference the same name.
                    if let Some(alias) = select.current_flatten_alias() {
                        flatten_relation.alias(Some(ast::TableAlias {
                            name: Ident::with_quote('"', &alias),
                            columns: vec![],
                            explicit: true,
                            at: None,
                        }));
                    }
                    relation.flatten(flatten_relation);
                }

                // In the case of UNNEST, the Unnest node is followed by a duplicate Projection node that we should skip.
                // Otherwise, there will be a duplicate SELECT clause.
                // | Projection: table.col1, UNNEST(table.col2)
                // |   Unnest: UNNEST(table.col2)
                // |     Projection: table.col1, table.col2 AS UNNEST(table.col2)
                // |       Filter: table.col3 = Int64(3)
                // |         TableScan: table projection=None
                if let Some(p) = Self::peel_to_inner_projection(unnest.input.as_ref()) {
                    // Skip the inner Projection (synthetic rewriter node)
                    // and continue with its input.
                    self.select_to_sql_recursively(&p.input, query, select, relation)
                } else {
                    internal_err!("Unnest input is not a Projection: {unnest:?}")
                }
            }
            LogicalPlan::Subquery(subquery)
                if find_unnest_node_until_relation(subquery.subquery.as_ref())
                    .is_some() =>
            {
                if self.dialect.unnest_as_table_factor()
                    || self.dialect.unnest_as_lateral_flatten()
                {
                    self.select_to_sql_recursively(
                        subquery.subquery.as_ref(),
                        query,
                        select,
                        relation,
                    )
                } else {
                    self.derive_with_dialect_alias(
                        DERIVED_UNNEST_ALIAS,
                        subquery.subquery.as_ref(),
                        relation,
                        true,
                        vec![],
                    )
                }
            }
            LogicalPlan::RecursiveQuery(recursive)
                if self.dialect.supports_recursive_cte() =>
            {
                // A recursive CTE nested inside a larger statement becomes a CTE
                // on the *statement* and a plain table reference where it stood,
                // which is the shape the plan already describes: the recursive
                // term refers to the working table by this same name.
                //
                // Deliberately not attached to the nearest enclosing query. That
                // query is often itself a derived table — a join input, say — and
                // BigQuery refuses a `WITH RECURSIVE` there outright: "WITH
                // RECURSIVE is only allowed at the top level of the SELECT,
                // CREATE TABLE ...". The statement root drains this instead.
                let (cte, name) = self.recursive_cte(recursive)?;
                if query.is_none() {
                    return internal_err!(
                        "a recursive CTE is only valid in a statement context"
                    );
                }
                // A CTE referenced twice is planned twice — SQL planning clones
                // the stored plan per reference — so a self-join reaches here
                // once per reference with an identical definition. Emitting both
                // gives `WITH RECURSIVE g AS (…), g AS (…)`, which is invalid.
                // Keep the first and drop the repeat.
                //
                // Two *different* definitions under one name are a different
                // matter: they are legal as separate scoped sub-plans and cannot
                // both be hoisted, because the references left behind could not
                // say which they meant. Refuse rather than emit SQL that binds
                // the wrong one.
                self.queue_recursive_cte(cte, recursive)?;

                let mut builder = TableRelationBuilder::default();
                builder.name(ast::ObjectName::from(vec![name]));
                relation.table(builder);

                Ok(())
            }
            _ => {
                not_impl_err!("Unsupported operator: {plan:?}")
            }
        }
    }

    // Keep ASOF-specific locals out of the recursive plan unparser's stack frame.
    #[inline(never)]
    fn asof_join_to_sql(
        &self,
        join: &AsOfJoin,
        query: &mut Option<QueryBuilder>,
        select: &mut SelectBuilder,
        relation: &mut RelationBuilder,
    ) -> Result<()> {
        let already_projected = select.already_projected();
        let left_plan =
            Self::unwrap_qualified_passthrough_join_projection(Arc::clone(&join.left));
        let inline_left_join = matches!(
            left_plan.as_ref(),
            LogicalPlan::Join(_) | LogicalPlan::AsOfJoin(_)
        );
        let left_projection = if already_projected {
            None
        } else if inline_left_join {
            self.select_to_sql_recursively(left_plan.as_ref(), query, select, relation)?;
            select.pop_projections();
            Some(self.derived_input_projection(join.left.as_ref(), None)?)
        } else if Self::asof_input_requires_derived(join.left.as_ref()) {
            let qualifier = self.derive_asof_input(join.left.as_ref(), relation)?;
            Some(self.derived_input_projection(join.left.as_ref(), qualifier.as_ref())?)
        } else {
            self.select_to_sql_recursively(join.left.as_ref(), query, select, relation)?;
            Some(select.pop_projections())
        };
        if already_projected {
            if inline_left_join {
                self.select_to_sql_recursively(
                    left_plan.as_ref(),
                    query,
                    select,
                    relation,
                )?;
            } else if Self::asof_input_requires_derived(join.left.as_ref()) {
                self.derive_asof_input(join.left.as_ref(), relation)?;
            } else {
                self.select_to_sql_recursively(
                    join.left.as_ref(),
                    query,
                    select,
                    relation,
                )?;
            }
        }

        let mut right_relation = RelationBuilder::default();
        let nested_right =
            self.join_input_to_nested_relation(join.right.as_ref(), query)?;
        let right_projection = if already_projected {
            if let Some(nested_right) = nested_right {
                right_relation = nested_right;
            } else if Self::asof_input_requires_derived(join.right.as_ref()) {
                self.derive_asof_input(join.right.as_ref(), &mut right_relation)?;
            } else {
                self.select_to_sql_recursively(
                    join.right.as_ref(),
                    query,
                    select,
                    &mut right_relation,
                )?;
            }
            None
        } else if let Some(nested_right) = nested_right {
            right_relation = nested_right;
            Some(self.derived_input_projection(join.right.as_ref(), None)?)
        } else if Self::asof_input_requires_derived(join.right.as_ref()) {
            let qualifier =
                self.derive_asof_input(join.right.as_ref(), &mut right_relation)?;
            Some(self.derived_input_projection(join.right.as_ref(), qualifier.as_ref())?)
        } else {
            self.select_to_sql_recursively(
                join.right.as_ref(),
                query,
                select,
                &mut right_relation,
            )?;
            Some(select.pop_projections())
        };
        let Ok(Some(relation)) = right_relation.build() else {
            return internal_err!("Failed to build ASOF right relation");
        };
        let constraint = self.join_constraint_to_sql(
            join.join_constraint,
            &join.on,
            NullEquality::NullEqualsNothing,
            None,
        )?;
        let match_condition = self.expr_to_sql(&Expr::BinaryExpr(BinaryExpr::new(
            Box::new(join.match_condition.left.clone()),
            join.match_condition.op,
            Box::new(join.match_condition.right.clone()),
        )))?;
        let ast_join = ast::Join {
            relation,
            global: false,
            join_operator: ast::JoinOperator::AsOf {
                match_condition,
                constraint,
            },
        };
        let mut from = select
            .pop_from()
            .ok_or_else(|| internal_datafusion_err!("ASOF left relation is missing"))?;
        from.push_join(ast_join);
        select.push_from(from);

        if !already_projected {
            let left_projection = left_projection.ok_or_else(|| {
                internal_datafusion_err!("ASOF left projection is missing")
            })?;
            let right_projection = right_projection.ok_or_else(|| {
                internal_datafusion_err!("ASOF right projection is missing")
            })?;
            select.projection(
                left_projection
                    .into_iter()
                    .chain(right_projection)
                    .collect(),
            );
        }
        Ok(())
    }

    /// Walk through transparent nodes (SubqueryAlias) to find the inner
    /// Projection that feeds an Unnest node.
    ///
    /// The inner Projection is created atomically by the
    /// `RecursiveUnnestRewriter` and contains the array expression that the
    /// Unnest operates on. A `SubqueryAlias` (e.g. from a virtual/passthrough
    /// table) may wrap the Projection.
    fn peel_to_inner_projection(plan: &LogicalPlan) -> Option<&Projection> {
        match plan {
            LogicalPlan::Projection(p) => Some(p),
            LogicalPlan::SubqueryAlias(alias) => {
                Self::peel_to_inner_projection(alias.input.as_ref())
            }
            _ => None,
        }
    }

    /// Whether `plan` is an Unnest, or reaches one through the Limits and
    /// Sorts [`Self::peel_to_unnest_with_modifiers`] looks through.
    fn reaches_unnest_through_modifiers(plan: &LogicalPlan) -> bool {
        match plan {
            LogicalPlan::Unnest(_) => true,
            LogicalPlan::Limit(limit) => {
                Self::reaches_unnest_through_modifiers(limit.input.as_ref())
            }
            LogicalPlan::Sort(sort) => {
                Self::reaches_unnest_through_modifiers(sort.input.as_ref())
            }
            _ => false,
        }
    }

    /// Walk through transparent nodes (Limit, Sort) between the outer
    /// Projection and the Unnest, applying their SQL modifiers (LIMIT,
    /// OFFSET, ORDER BY) to the query builder. Returns the `Unnest` node
    /// and a reference to the enclosing `LogicalPlan` for recursion, or
    /// `Ok(None)` if no Unnest is found.
    ///
    /// By processing Limit/Sort inline and then recursing into the Unnest
    /// plan directly, we bypass the normal Limit/Sort handlers which would
    /// create unwanted derived subqueries (since `already_projected` is
    /// set at the point this is called).
    fn peel_to_unnest_with_modifiers<'a>(
        &self,
        plan: &'a LogicalPlan,
        query: &mut Option<QueryBuilder>,
        flatten_alias: Option<&str>,
    ) -> Result<Option<(&'a Unnest, &'a LogicalPlan)>> {
        match plan {
            LogicalPlan::Unnest(unnest) => Ok(Some((unnest, plan))),
            LogicalPlan::Limit(limit) => {
                // The walk is top-down, so a row limit or an `ORDER BY` already
                // on this query came from above this limit, which runs first.
                // One `SELECT` cannot state that order.
                let bounds_rows = Self::limit_bounds_rows(limit)?;
                if !bounds_rows && query.as_ref().is_some_and(QueryBuilder::has_row_limit)
                {
                    return self.peel_to_unnest_with_modifiers(
                        limit.input.as_ref(),
                        query,
                        flatten_alias,
                    );
                }
                if bounds_rows
                    && query
                        .as_ref()
                        .is_some_and(|q| q.has_row_limit() || q.has_order_by())
                {
                    return not_impl_err!(
                        "Unparsing a row limit below another row limit or sort between a projection and an UNNEST is not supported"
                    );
                }
                if let Some(fetch) = &limit.fetch
                    && let Some(q) = query.as_mut()
                {
                    q.limit(Some(self.expr_to_sql(fetch)?));
                }
                if let Some(skip) = &limit.skip
                    && let Some(q) = query.as_mut()
                {
                    q.offset(Some(ast::Offset {
                        rows: ast::OffsetRows::None,
                        value: self.expr_to_sql(skip)?,
                    }));
                }
                self.peel_to_unnest_with_modifiers(
                    limit.input.as_ref(),
                    query,
                    flatten_alias,
                )
            }
            LogicalPlan::Sort(sort) => {
                let Some(query_ref) = query.as_mut() else {
                    return internal_err!(
                        "Sort between Projection and Unnest requires a statement context."
                    );
                };
                if let Some(fetch) = sort.fetch {
                    if query_ref.has_row_limit() || query_ref.has_order_by() {
                        return not_impl_err!(
                            "Unparsing a sort's fetch below another row limit or sort between a projection and an UNNEST is not supported"
                        );
                    }
                    query_ref.limit(Some(ast::Expr::value(ast::Value::Number(
                        fetch.to_string(),
                        false,
                    ))));
                }
                // When a flatten_alias is provided, rewrite
                // __unnest_placeholder(...) columns in sort expressions to
                // alias.VALUE so ORDER BY references the FLATTEN output.
                let unnest_node = match sort.input.as_ref() {
                    LogicalPlan::Unnest(u) => Some(u),
                    _ => find_unnest_node_within_select(sort.input.as_ref()),
                };
                let sort_exprs = if let Some(alias) = flatten_alias
                    && let Some(unnest) = unnest_node
                {
                    sort.expr
                        .iter()
                        .map(|s| {
                            let rewritten = unproject_unnest_expr_as_flatten_value(
                                s.expr.clone(),
                                unnest,
                                alias,
                            )?;
                            Ok(SortExpr {
                                expr: rewritten,
                                ..s.clone()
                            })
                        })
                        .collect::<Result<Vec<_>>>()?
                } else {
                    sort.expr.clone()
                };
                // An `ORDER BY` already on this query came from a sort above
                // this one, with no row limit between them (see the fetch
                // check above and the `Limit` arm), so it decides the order and
                // this sort's is not written over it.
                if !query_ref.has_order_by() {
                    query_ref.order_by(self.order_by_to_sql(&sort_exprs)?);
                }
                self.peel_to_unnest_with_modifiers(
                    sort.input.as_ref(),
                    query,
                    flatten_alias,
                )
            }
            _ => Ok(None),
        }
    }

    /// Search an expression tree for an unnest placeholder column reference.
    ///
    /// Returns the [`UnnestInputType`] if any sub-expression is a column
    /// whose name starts with `__unnest_placeholder`. The placeholder may
    /// be at the top level (bare), inside a function call, or one of several
    /// expressions — this function finds it regardless.
    fn find_unnest_placeholder(expr: &Expr) -> Option<UnnestInputType> {
        let mut result = None;
        let _ = expr.apply(|e| {
            if let Some(t) = Self::classify_placeholder_column(e) {
                result = Some(t);
                return Ok(TreeNodeRecursion::Stop);
            }
            Ok(TreeNodeRecursion::Continue)
        });
        result
    }

    /// Returns true if `expr` is a placeholder column, optionally wrapped
    /// in a single alias (the rewriter's internal `UNNEST(...)` name).
    /// Does NOT match when a user alias wraps the internal alias
    /// (e.g. `Alias("c1", Alias("UNNEST(...)", Column(placeholder)))`),
    /// so the table-factor path correctly falls through to
    /// `reconstruct_select_statement` which preserves user aliases.
    fn is_bare_unnest_placeholder(expr: &Expr) -> bool {
        // Peel at most one alias layer (the rewriter's internal name).
        let inner = match expr {
            Expr::Alias(Alias { expr, .. }) => expr.as_ref(),
            other => other,
        };
        Self::classify_placeholder_column(inner).is_some()
    }

    /// If `expr` is a `Column` whose name starts with `__unnest_placeholder`,
    /// classify it as [`UnnestInputType::OuterReference`] or
    /// [`UnnestInputType::Scalar`].
    fn classify_placeholder_column(expr: &Expr) -> Option<UnnestInputType> {
        if let Expr::Column(Column { name, .. }) = expr
            && let Some(prefix) = name.strip_prefix(UNNEST_PLACEHOLDER)
        {
            if prefix.starts_with(&format!("({OUTER_REFERENCE_COLUMN_PREFIX}(")) {
                return Some(UnnestInputType::OuterReference);
            }
            return Some(UnnestInputType::Scalar);
        }
        None
    }

    /// Check whether an expression carries an internal `UNNEST(...)` display
    /// name as its column name or outermost alias. After
    /// [`unproject_unnest_expr_as_flatten_value`] rewrites the placeholder
    /// column to `_unnest.VALUE`, the internal alias may still linger
    /// (e.g. `Alias("UNNEST(make_array(...))", Column("_unnest.VALUE"))`).
    /// Callers use this to replace the expression with a clean
    /// `_unnest."VALUE"` select item.
    fn has_internal_unnest_alias(expr: &Expr) -> bool {
        match expr {
            Expr::Column(col) => {
                col.name.starts_with(&format!("{UNNEST_COLUMN_PREFIX}("))
            }
            Expr::Alias(Alias { name, .. }) => {
                name.starts_with(&format!("{UNNEST_COLUMN_PREFIX}("))
            }
            _ => false,
        }
    }

    /// Walk the plan tree and register any SubqueryAlias that wraps an
    /// unnest as a FLATTEN table alias on the SelectBuilder. This allows
    /// `reconstruct_select_statement` to rewrite column references (e.g.
    /// `a.col` → `a.VALUE`) before the SubqueryAlias handler runs.
    /// Returns true if a plan tree contains an Unnest node, searching
    /// through Projection, Subquery, and SubqueryAlias wrappers.
    fn contains_unnest(plan: &LogicalPlan) -> bool {
        match plan {
            LogicalPlan::Unnest(_) => true,
            LogicalPlan::Projection(p) => Self::contains_unnest(&p.input),
            LogicalPlan::Subquery(s) => Self::contains_unnest(&s.subquery),
            LogicalPlan::SubqueryAlias(a) => Self::contains_unnest(&a.input),
            _ => false,
        }
    }

    fn collect_flatten_aliases(plan: &LogicalPlan, select: &mut SelectBuilder) {
        match plan {
            LogicalPlan::SubqueryAlias(alias)
                if Self::contains_unnest(alias.input.as_ref()) =>
            {
                select.add_flatten_table_alias(alias.alias.table().to_string());
            }
            LogicalPlan::Join(join) => {
                Self::collect_flatten_aliases(&join.left, select);
                Self::collect_flatten_aliases(&join.right, select);
            }
            _ => {}
        }
    }

    fn try_unnest_to_table_factor_sql(
        &self,
        unnest: &Unnest,
    ) -> Result<Option<UnnestRelationBuilder>> {
        let mut unnest_relation = UnnestRelationBuilder::default();
        let LogicalPlan::Projection(projection) = unnest.input.as_ref() else {
            return Ok(None);
        };

        if !matches!(projection.input.as_ref(), LogicalPlan::EmptyRelation(_)) {
            // It may be possible that UNNEST is used as a source for the query.
            // However, at this point, we don't yet know if it is just a single expression
            // from another source or if it's from UNNEST.
            //
            // Unnest(Projection(EmptyRelation)) denotes a case with `UNNEST([...])`,
            // which is normally safe to unnest as a table factor.
            // However, in the future, more comprehensive checks can be added here.
            return Ok(None);
        }

        let exprs = projection
            .expr
            .iter()
            .map(|e| self.unnest_array_to_sql(e))
            .collect::<Result<Vec<_>>>()?;
        unnest_relation.array_exprs(exprs);

        Ok(Some(unnest_relation))
    }

    /// Build a `SELECT alias."VALUE"` item for Snowflake FLATTEN output.
    fn build_flatten_value_select_item(
        &self,
        flatten_alias: &str,
        user_alias: Option<&str>,
    ) -> ast::SelectItem {
        let compound = ast::Expr::CompoundIdentifier(vec![
            self.new_ident_quoted_if_needs(flatten_alias.to_string()),
            Ident::with_quote('"', "VALUE"),
        ]);
        match user_alias {
            Some(alias) => ast::SelectItem::ExprWithAlias {
                expr: compound,
                alias: self.new_ident_quoted_if_needs(alias.to_string()),
            },
            None => ast::SelectItem::UnnamedExpr(compound),
        }
    }

    /// Convert an `Unnest` logical plan node to a `LATERAL FLATTEN(INPUT => expr, ...)`
    /// table factor for Snowflake-style SQL output.
    fn try_unnest_to_lateral_flatten_sql(
        &self,
        unnest: &Unnest,
    ) -> Result<Option<FlattenRelationBuilder>> {
        let Some(projection) = Self::peel_to_inner_projection(unnest.input.as_ref())
        else {
            return Ok(None);
        };

        // For now, handle the simple case of a single expression to flatten.
        // Multi-expression would require multiple LATERAL FLATTEN calls chained together.
        let Some(first_expr) = projection.expr.first() else {
            return Ok(None);
        };

        let input_expr = self.unnest_array_to_sql(first_expr)?;

        let mut flatten = FlattenRelationBuilder::default();
        flatten.input_expr(input_expr);
        flatten.outer(unnest.options.preserve_nulls());

        Ok(Some(flatten))
    }

    fn is_scan_with_pushdown(scan: &TableScan) -> bool {
        scan.projection.is_some()
            || !scan.filters.is_empty()
            || scan.fetch.is_some()
            || scan.skip.is_some()
    }

    /// Returns true if a plan, when used as the direct child of a SubqueryAlias,
    /// must be emitted as a derived subquery `(SELECT ...) AS alias`.
    ///
    /// Plans like Aggregate or Window build their own SELECT clauses (GROUP BY,
    /// window functions).
    fn requires_derived_subquery(plan: &LogicalPlan) -> bool {
        match plan {
            LogicalPlan::Aggregate(_)
            | LogicalPlan::Window(_)
            | LogicalPlan::Sort(_)
            | LogicalPlan::Limit(_)
            | LogicalPlan::Union(_) => true,
            // Semi/anti joins generate correlated EXISTS subqueries whose WHERE conditions
            // reference the join's left-branch alias via `select.selection()`. When a
            // SubqueryAlias later calls `relation.alias(outer_name)` it overwrites that
            // alias, causing the EXISTS correlation to reference a table name that no
            // longer appears in FROM. Wrapping as a derived subquery isolates the EXISTS
            // conditions inside their own SELECT scope, so the alias overwrite only
            // affects the outer wrapper and the correlation remains valid.
            LogicalPlan::Join(join) => matches!(
                join.join_type,
                JoinType::LeftSemi
                    | JoinType::LeftAnti
                    | JoinType::RightSemi
                    | JoinType::RightAnti
                    | JoinType::LeftMark
                    | JoinType::RightMark
            ),
            // Peek through Distinct: INTERSECT produces Distinct(LeftSemiJoin(...))
            LogicalPlan::Distinct(distinct) => {
                Self::requires_derived_subquery(distinct.input())
            }
            _ => false,
        }
    }

    fn asof_input_requires_derived(plan: &LogicalPlan) -> bool {
        let simple_scan = |scan: &TableScan| {
            scan.filters.is_empty() && scan.fetch.is_none() && scan.skip.is_none()
        };
        match plan {
            LogicalPlan::TableScan(scan) => !simple_scan(scan),
            LogicalPlan::SubqueryAlias(alias) => {
                !matches!(alias.input.as_ref(), LogicalPlan::TableScan(scan) if simple_scan(scan))
            }
            _ => true,
        }
    }

    fn derive_asof_input(
        &self,
        plan: &LogicalPlan,
        relation: &mut RelationBuilder,
    ) -> Result<Option<TableReference>> {
        if let LogicalPlan::SubqueryAlias(alias) = plan {
            let (inner, columns) = subquery_alias_inner_query_and_columns(alias);
            let table_alias = alias.alias.clone();
            if !columns.is_empty() && !self.dialect.supports_column_alias_in_table_alias()
            {
                let rewritten =
                    inject_column_aliases_into_subquery(inner.clone(), columns)?;
                self.derive(
                    &rewritten,
                    relation,
                    Some(self.new_table_alias(table_alias.table().to_string(), vec![])),
                    false,
                )?;
            } else {
                self.derive(
                    inner,
                    relation,
                    Some(self.new_table_alias(table_alias.table().to_string(), columns)),
                    false,
                )?;
            }
            return Ok(Some(table_alias));
        }

        let qualifier = plan
            .schema()
            .iter()
            .find_map(|(qualifier, _)| qualifier.cloned());
        let alias = qualifier
            .as_ref()
            .map(|qualifier| self.new_table_alias(qualifier.table().to_string(), vec![]));
        self.derive(plan, relation, alias, false)?;
        Ok(qualifier)
    }

    fn derived_input_projection(
        &self,
        plan: &LogicalPlan,
        qualifier: Option<&TableReference>,
    ) -> Result<Vec<ast::SelectItem>> {
        plan.schema()
            .iter()
            .map(|(field_qualifier, field)| {
                self.select_item_to_sql(&Expr::Column(Column::new(
                    qualifier.cloned().or_else(|| field_qualifier.cloned()),
                    field.name(),
                )))
            })
            .collect()
    }

    /// Whether `projection` passes up the mark of a mark join in its input:
    /// the last column of a `LeftMark`/`RightMark` join's output.
    fn passes_a_mark_through(projection: &Projection) -> Result<bool> {
        let mut marks = vec![];
        projection.input.apply(|node| {
            if let LogicalPlan::Join(join) = node
                && matches!(join.join_type, JoinType::LeftMark | JoinType::RightMark)
                && let Some((qualifier, field)) = join.schema.iter().last()
            {
                marks.push(Column::new(qualifier.cloned(), field.name()));
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(projection
            .expr
            .iter()
            .any(|expr| matches!(expr, Expr::Column(column) if marks.contains(column))))
    }

    fn is_qualified_passthrough_projection(projection: &Projection) -> bool {
        projection
            .expr
            .iter()
            .all(|expr| matches!(expr, Expr::Column(column) if column.relation.is_some()))
    }

    /// A join input that is a qualified pass-through projection over one
    /// table scan (with filters, or a table alias) only drops columns the
    /// enclosing query never selects. When that query already has its own
    /// projection, and it lists its columns rather than a wildcard, the input
    /// is unparsed as the scan itself, so the join's `ON` and the select list
    /// keep naming its columns by the scan's name. As a derived table, those
    /// names would be out of scope above it. Under a wildcard the projection
    /// is what decides which columns the query returns, so it is kept.
    /// A join input's scan filters are written into the join's `ON` or `WHERE`,
    /// which evaluates them once per joined row. A volatile filter (`random() <
    /// 0.5`) is drawn once per row of the input in the plan, keeping or dropping
    /// that row for every row it joins with; drawn per joined row, it could keep
    /// some of those pairs and drop others. Such an input is refused.
    fn refuse_volatile_join_input_filters(filters: &[Expr]) -> Result<()> {
        if filters.iter().any(Expr::is_volatile) {
            return not_impl_err!(
                "Unparsing a volatile filter on a join input is not supported"
            );
        }
        Ok(())
    }

    fn unwrap_qualified_passthrough_scan_projection(
        plan: &Arc<LogicalPlan>,
    ) -> Result<Arc<LogicalPlan>> {
        if let LogicalPlan::Projection(projection) = plan.as_ref()
            && Self::is_qualified_passthrough_projection(projection)
            && try_transform_to_simple_table_scan_with_filters(&projection.input)?
                .is_some()
        {
            Ok(Arc::clone(&projection.input))
        } else {
            Ok(Arc::clone(plan))
        }
    }

    fn unwrap_qualified_passthrough_join_projection(
        plan: Arc<LogicalPlan>,
    ) -> Arc<LogicalPlan> {
        if let LogicalPlan::Projection(projection) = plan.as_ref()
            && matches!(
                projection.input.as_ref(),
                LogicalPlan::Join(_) | LogicalPlan::AsOfJoin(_)
            )
            && Self::is_qualified_passthrough_projection(projection)
        {
            Arc::clone(&projection.input)
        } else {
            plan
        }
    }

    fn join_input_to_nested_relation(
        &self,
        plan: &LogicalPlan,
        query: &mut Option<QueryBuilder>,
    ) -> Result<Option<RelationBuilder>> {
        let join_plan = match plan {
            LogicalPlan::Join(_) | LogicalPlan::AsOfJoin(_) => plan,
            LogicalPlan::Projection(projection)
                if matches!(
                    projection.input.as_ref(),
                    LogicalPlan::Join(_) | LogicalPlan::AsOfJoin(_)
                ) && Self::is_qualified_passthrough_projection(projection) =>
            {
                projection.input.as_ref()
            }
            _ => return Ok(None),
        };
        // A mark join replaces its mark with `EXISTS` where the enclosing query
        // reads it, which the nested `SELECT` below cannot reach: the mark join
        // would be dropped and the mark this projection passes up left unbound.
        // The caller's fallback walk loses it the same way.
        if let LogicalPlan::Projection(projection) = plan
            && Self::passes_a_mark_through(projection)?
        {
            return not_impl_err!(
                "Unparsing a mark join whose mark is read through a projection over a join is not supported"
            );
        }

        let original_query = query.clone();
        let mut nested_select = SelectBuilder::default();
        nested_select.push_from(TableWithJoinsBuilder::default());
        let mut nested_relation = RelationBuilder::default();
        self.select_to_sql_recursively(
            join_plan,
            query,
            &mut nested_select,
            &mut nested_relation,
        )?;
        if nested_select.has_selection() {
            *query = original_query;
            return Ok(None);
        }

        let Some(mut nested_from) = nested_select.pop_from() else {
            return internal_err!("Failed to build nested join input relation");
        };
        nested_from.relation(nested_relation);
        let Some(table_with_joins) = nested_from.build()? else {
            return internal_err!("Failed to build nested join input relation");
        };

        let mut relation = RelationBuilder::default();
        relation.nested_join(table_with_joins, None);
        Ok(Some(relation))
    }

    /// Strip the table qualifier from every column in an expression that must
    /// resolve against an unnamed derived table's output columns rather than a
    /// deeper table alias that is out of scope at this nesting level.
    fn strip_column_qualifiers(expr: Expr) -> Result<Expr> {
        expr.transform(|e| match e {
            Expr::Column(mut column) => {
                column.relation = None;
                Ok(Transformed::yes(Expr::Column(column)))
            }
            other => Ok(Transformed::no(other)),
        })
        .data()
    }

    /// Aliases each unqualified column `plan`, a projection, passes through to
    /// its own name. Returns `None` when there is nothing to alias.
    ///
    /// An unqualified column there names an output of a node below, such as an
    /// aggregate's `sum(t.b)`, which the unparser writes as that node's
    /// expression and leaves for the engine to name. A qualified one is written
    /// as a column, under its own name.
    fn alias_unqualified_columns(plan: &LogicalPlan) -> Result<Option<LogicalPlan>> {
        let LogicalPlan::Projection(projection) = plan else {
            return Ok(None);
        };
        let unqualified = |expr: &Expr| matches!(expr, Expr::Column(column) if column.relation.is_none());
        if !projection.expr.iter().any(unqualified) {
            return Ok(None);
        }
        let expr = projection
            .expr
            .iter()
            .map(|expr| match expr {
                Expr::Column(column) if column.relation.is_none() => {
                    expr.clone().alias(column.name.clone())
                }
                expr => expr.clone(),
            })
            .collect();
        Ok(Some(LogicalPlan::Projection(Projection::try_new(
            expr,
            Arc::clone(&projection.input),
        )?)))
    }

    /// `expr` with any aliases around it removed.
    fn peel_aliases(mut expr: &Expr) -> &Expr {
        while let Expr::Alias(alias) = expr {
            expr = alias.expr.as_ref();
        }
        expr
    }

    /// Whether a sort key is a constant, aliased or not: it orders nothing, and
    /// a bare integer in `ORDER BY` reads as a select-list ordinal.
    fn is_constant_key(expr: &Expr) -> bool {
        matches!(Self::peel_aliases(expr), Expr::Literal(..))
    }

    /// Whether `plan`'s rows come out in the order of a `Sort` below it: a sort
    /// reached through nodes that keep their input's order.
    fn carries_order(plan: &LogicalPlan) -> bool {
        match plan {
            LogicalPlan::Sort(_) => true,
            LogicalPlan::Projection(Projection { input, .. })
            | LogicalPlan::Filter(datafusion_expr::Filter { input, .. })
            | LogicalPlan::SubqueryAlias(SubqueryAlias { input, .. })
            | LogicalPlan::Limit(datafusion_expr::Limit { input, .. }) => {
                Self::carries_order(input)
            }
            _ => false,
        }
    }

    /// Whether a projection in `plan` computes an output that cannot be repeated
    /// (see [`output_is_repeatable`]) where an engine that flattens derived tables
    /// can reach it. An aggregate, a `DISTINCT` and a row limit each keep their
    /// input from being flattened into the query above them.
    fn projects_unrepeatable_output(plan: &LogicalPlan) -> Result<bool> {
        let mut found = false;
        plan.apply(|node| {
            Ok(match node {
                LogicalPlan::Projection(projection)
                    if !projection.expr.iter().all(output_is_repeatable) =>
                {
                    found = true;
                    TreeNodeRecursion::Stop
                }
                LogicalPlan::Aggregate(_) | LogicalPlan::Distinct(_) => {
                    TreeNodeRecursion::Jump
                }
                LogicalPlan::Sort(sort) if sort.fetch.is_some() => {
                    TreeNodeRecursion::Jump
                }
                LogicalPlan::Limit(limit) if Self::limit_bounds_rows(limit)? => {
                    TreeNodeRecursion::Jump
                }
                _ => TreeNodeRecursion::Continue,
            })
        })?;
        Ok(found)
    }

    /// Unparses a projection over a row limit, a sort, or a limit over a sort
    /// (`Projection → Limit → Sort → X`, the shape a Substrait plan's root
    /// projection takes over an `ORDER BY … LIMIT`) as one `SELECT` that reads
    /// `X` as a named derived table, with the sort's `ORDER BY` and the limit's
    /// `LIMIT`/`OFFSET` on that `SELECT`.
    ///
    /// Without this, the `Limit` and `Sort` arms derive the subtree under the
    /// projection as a table with no name. The projection's references, still
    /// qualified by a relation inside that table, then bind to nothing, and the
    /// sort's order is lost: SQL does not carry a derived table's row order into
    /// the query selecting from it.
    ///
    /// Every column the projection and the sort keys read is requalified onto
    /// the derived table's alias. A qualified `ORDER BY` key names that table's
    /// column, so no output alias of this `SELECT` can capture it, and every
    /// output of `X` is computed once inside the derived table, so a key reading
    /// a volatile output does not draw it again. A clause `X` carries (a
    /// `HAVING`, a correlated predicate) stays inside the derived table, out of
    /// reach of this `SELECT`'s aliases. A literal key orders nothing, and is
    /// dropped rather than written where it would read as an output ordinal.
    ///
    /// An engine that flattens the derived table evaluates an output again for each
    /// reference to it ([`Dialect::derived_table_evaluates_volatile_outputs_once`](crate::unparser::dialect::Dialect::derived_table_evaluates_volatile_outputs_once)).
    /// There, a row limit over an output that cannot be repeated also stays inside
    /// the derived table, with its sort: MySQL does not flatten a derived table
    /// that holds a `LIMIT`, and SQLite does not flatten one into a query that has
    /// a `LIMIT` too. The `ORDER BY` and `LIMIT` on this `SELECT` then restate the
    /// order and the row count, and the `OFFSET` is left out, as the derived table
    /// has already skipped those rows. A key with a volatile call of its own
    /// (`ORDER BY a + random()`) picks the rows with one draw and orders them with
    /// another. No output shows such a key, and each order is one the plan allows.
    ///
    /// Writes the clauses onto `query` and returns the projection to unparse in
    /// place of `p`. Returns `None`, with nothing written, when the shape does
    /// not apply or one of its parts is not addressable this way:
    /// - the projection does not open this `SELECT`: a list is already taken, a
    ///   node above put a clause on it that SQL evaluates before `LIMIT`, or
    ///   an `ORDER BY` or row limit this one would have to replace or run
    ///   under; or the `SELECT` is a join input, whose limit needs its own;
    /// - `X` is not a projection or a scan, or carries an order a limit
    ///   with no sort of its own keeps;
    /// - `X` has no output, or two outputs of one name, which no qualified
    ///   reference can tell apart;
    /// - an expression holds a subquery, whose own references to `X` the
    ///   requalification cannot reach;
    /// - an outer reference is unqualified, or qualified by the alias, where a
    ///   column of the derived table would capture it;
    /// - the limit's bounds cannot be combined with the sort's fetch.
    #[inline(never)]
    fn order_rows_of_derived_input(
        &self,
        p: &Projection,
        query: &mut Option<QueryBuilder>,
        select: &mut SelectBuilder,
    ) -> Result<Option<LogicalPlan>> {
        let Some(query_ref) = query.as_mut() else {
            return Ok(None);
        };
        if select.already_projected()
            || select.within_join_input()
            || !select.holds_no_clause_before_limit()
            || query_ref.has_order_by()
            || query_ref.has_row_limit()
        {
            return Ok(None);
        }

        let mut input = p.input.as_ref();
        let limit = match input {
            LogicalPlan::Limit(limit) => {
                input = limit.input.as_ref();
                Some(limit)
            }
            _ => None,
        };
        let sort = match input {
            LogicalPlan::Sort(sort) => {
                input = sort.input.as_ref();
                Some(sort)
            }
            _ => None,
        };
        if limit.is_none() && sort.is_none() {
            return Ok(None);
        }
        // Only a projection or a scan becomes the derived table: each is
        // unparsed as one `SELECT` (or table) that keeps every clause below it
        // inside the parentheses. A limit with no sort of its own keeps the
        // rows in the order `input` already carries, which the derived table
        // would lose.
        if !matches!(
            input,
            LogicalPlan::Projection(_) | LogicalPlan::TableScan(_)
        ) {
            return Ok(None);
        }
        if (sort.is_none() && Self::carries_order(input)) || Self::contains_unnest(input)
        {
            return Ok(None);
        }

        // The rows the `SELECT` keeps: the limit's bounds, combined with the
        // sort's fetch below them as the optimizer combines stacked limits.
        let number =
            |n: usize| ast::Expr::value(ast::Value::Number(n.to_string(), false));
        let sort_fetch = sort.and_then(|sort| sort.fetch);
        let (skip, fetch) = match limit {
            Some(limit) => match (limit.get_skip_type()?, limit.get_fetch_type()?) {
                (SkipType::Literal(skip), FetchType::Literal(fetch)) => {
                    let (skip, fetch) = match sort_fetch {
                        Some(sort_fetch) => {
                            combine_limit(skip, fetch, 0, Some(sort_fetch))
                        }
                        None => (skip, fetch),
                    };
                    ((skip > 0).then(|| number(skip)), fetch.map(number))
                }
                _ if sort_fetch.is_some() => return Ok(None),
                _ => (
                    limit
                        .skip
                        .as_deref()
                        .map(|skip| self.expr_to_sql(skip))
                        .transpose()?,
                    limit
                        .fetch
                        .as_deref()
                        .map(|fetch| self.expr_to_sql(fetch))
                        .transpose()?,
                ),
            },
            None => (None, sort_fetch.map(number)),
        };

        let alias = if skip.is_some() || fetch.is_some() {
            DERIVED_LIMIT_ALIAS
        } else {
            DERIVED_SORT_ALIAS
        };
        let keys: &[SortExpr] = sort.map_or(&[], |sort| sort.expr.as_slice());
        for expr in p.expr.iter().chain(keys.iter().map(|key| &key.expr)) {
            if expr_contains_subquery(expr) {
                return Ok(None);
            }
            let mut capturable = false;
            expr.apply(|e| {
                if let Expr::OuterReferenceColumn(_, column) = e {
                    capturable |= column
                        .relation
                        .as_ref()
                        .is_none_or(|relation| relation.table() == alias);
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
            if capturable {
                return Ok(None);
            }
        }

        let input_schema = input.schema();
        if input_schema.fields().is_empty() {
            return Ok(None);
        }
        // The derived table is read by the names `input`'s schema reports, so
        // its `SELECT` must give each column that name, not leave one for the
        // engine to name (`sum(t.b)` is `sum` in PostgreSQL).
        let named = name_derived_scope_outputs(input)?.unwrap_or_else(|| input.clone());
        let mut named = Self::alias_unqualified_columns(&named)?.unwrap_or(named);
        let bounds_stay_inside = (skip.is_some() || fetch.is_some())
            && !self.dialect.derived_table_evaluates_volatile_outputs_once()
            && Self::projects_unrepeatable_output(input)?;
        let (skip, fetch) = if bounds_stay_inside {
            // Only a literal is sure to be the same count again. Any other fetch
            // is bounded inside, and the row limit out here drops nothing more.
            let restated = fetch.map(|fetch| match fetch {
                ast::Expr::Value(_) => fetch,
                _ => number(i64::MAX as usize),
            });
            (None, restated)
        } else {
            (skip, fetch)
        };
        if bounds_stay_inside {
            if let Some(sort) = sort {
                named = LogicalPlan::Sort(Sort {
                    input: Arc::new(named),
                    ..sort.clone()
                });
            }
            if let Some(limit) = limit {
                named = LogicalPlan::Limit(datafusion_expr::Limit {
                    input: Arc::new(named),
                    ..limit.clone()
                });
            }
        }
        let Ok(derived) = SubqueryAlias::try_new(Arc::new(named), alias) else {
            return Ok(None);
        };
        let derived_schema = Arc::clone(&derived.schema);
        let requalify = |expr: Expr| {
            expr.transform(|e| match e {
                Expr::Column(column) => match input_schema.index_of_column(&column) {
                    Ok(index) => Ok(Transformed::yes(Expr::Column(Column::from(
                        derived_schema.qualified_field(index),
                    )))),
                    Err(_) => Ok(Transformed::no(Expr::Column(column))),
                },
                other => Ok(Transformed::no(other)),
            })
            .data()
        };

        let keys = keys
            .iter()
            .map(|key| {
                Ok(SortExpr {
                    expr: requalify(key.expr.clone())?,
                    ..key.clone()
                })
            })
            .collect::<Result<Vec<_>>>()?;
        // Keep each output under the name the enclosing scope refers to it by.
        let exprs = p
            .expr
            .iter()
            .zip(p.schema.fields())
            .map(|(expr, field)| {
                let expr = requalify(expr.clone())?;
                let emitted_name = match &expr {
                    Expr::Column(column) => column.name.clone(),
                    Expr::Alias(alias) => alias.name.clone(),
                    other => other.schema_name().to_string(),
                };
                Ok(if emitted_name == *field.name() {
                    expr
                } else {
                    expr.alias(field.name())
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let projection =
            Projection::try_new(exprs, Arc::new(LogicalPlan::SubqueryAlias(derived)))?;

        if !keys.is_empty() {
            query_ref.order_by(self.order_by_to_sql(&keys)?);
            for key in &keys {
                select.note_clause_outer_references(&key.expr);
            }
        }
        query_ref.limit(fetch);
        if let Some(skip) = skip {
            query_ref.offset(Some(ast::Offset {
                rows: ast::OffsetRows::None,
                value: skip,
            }));
        }
        Ok(Some(LogicalPlan::Projection(projection)))
    }

    /// Rewrites `outer`, a projection whose input is another projection, so its
    /// expressions bind in the `SELECT` that the unparser emits for it.
    ///
    /// The inner projection becomes a derived table (unaliased, or under a
    /// generated alias), so only its output *names* are in scope above it. A
    /// reference that still carries a qualifier from inside it — `p.name` for an
    /// inner `SELECT p.name, c.name FROM p JOIN c` — binds to nothing, and an
    /// engine rejects the statement.
    ///
    /// When every such reference names an output that is unique in the inner
    /// projection, the qualifier is dropped and the reference reads the derived
    /// table's column by name. When one names an output that is not unique —
    /// the inner projection passes two columns called `name` through — no name
    /// addresses it, so the inner projection is merged into the outer one
    /// instead, and the outer `SELECT` reads the inner projection's input
    /// directly, where the qualifiers are in scope. Merging repeats each inner
    /// expression at every point of use, so it is only done when every inner
    /// expression is repeatable and the inner input folds into the outer
    /// `SELECT` unchanged; otherwise the plan is refused rather than unparsed
    /// into a statement that binds a reference to the wrong column.
    ///
    /// `alias_in_scope` is the alias the enclosing scope attaches to that derived
    /// table (a `SubqueryAlias` whose alias the pushdown rewrite requalified the
    /// columns onto). A reference qualified by it reads the derived table's
    /// output by name, so it stays as it is while that name is unique.
    ///
    /// Returns `None` when no reference is out of scope, so the plan is unparsed
    /// as it stands.
    fn rescope_projection_over_projection(
        outer: &Projection,
        alias_in_scope: Option<&str>,
    ) -> Result<Option<LogicalPlan>> {
        let LogicalPlan::Projection(inner) = outer.input.as_ref() else {
            return Ok(None);
        };
        if inner
            .expr
            .iter()
            .any(|expr| Self::find_unnest_placeholder(expr).is_some())
        {
            return Ok(None);
        }
        let inner_schema = inner.schema.as_ref();
        let output_is_unique = |name: &str| {
            inner_schema
                .fields()
                .iter()
                .filter(|field| field.name() == name)
                .count()
                == 1
        };
        let names_alias_in_scope = |column: &Column| {
            alias_in_scope.is_some_and(|alias| {
                column.relation.as_ref() == Some(&TableReference::bare(alias))
            })
        };

        let mut out_of_scope = false;
        let mut ambiguous = false;
        for expr in &outer.expr {
            expr.apply(|e| {
                if let Expr::Column(column) = e
                    && column.relation.is_some()
                    && let Ok((Some(_), field)) =
                        inner_schema.qualified_field_from_column(column)
                {
                    let unique = output_is_unique(field.name());
                    out_of_scope |= !names_alias_in_scope(column) || !unique;
                    ambiguous |= !unique;
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
        }
        if !out_of_scope {
            return Ok(None);
        }

        let rewritten = if ambiguous {
            let repeatable = inner
                .expr
                .iter()
                .all(|expr| !expr.is_volatile() && !expr_contains_subquery(expr));
            let folds_unchanged = !Self::contains_aggregate_before_relation(&inner.input)
                && find_window_nodes_within_select(&inner.input, None, false).is_none()
                && !Self::contains_unnest(&inner.input);
            if !repeatable || !folds_unchanged {
                return not_impl_err!(
                    "Unparsing a projection that reads two same-named columns of the projection below it is not supported: no name in the derived table addresses them"
                );
            }
            outer
                .expr
                .iter()
                .map(|expr| {
                    expr.clone()
                        .transform(|e| match e {
                            Expr::Column(column) => {
                                match inner_schema.index_of_column(&column) {
                                    Ok(index) => Ok(Transformed::yes(
                                        inner.expr[index].clone().unalias(),
                                    )),
                                    Err(_) => Ok(Transformed::no(Expr::Column(column))),
                                }
                            }
                            other => Ok(Transformed::no(other)),
                        })
                        .data()
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            outer
                .expr
                .iter()
                .cloned()
                .map(|expr| {
                    expr.transform(|e| match e {
                        Expr::Column(mut column)
                            if column.relation.is_some()
                                && !names_alias_in_scope(&column)
                                && inner_schema.index_of_column(&column).is_ok() =>
                        {
                            column.relation = None;
                            Ok(Transformed::yes(Expr::Column(column)))
                        }
                        other => Ok(Transformed::no(other)),
                    })
                    .data()
                })
                .collect::<Result<Vec<_>>>()?
        };

        // Keep each output under the name the enclosing scope refers to it by.
        let exprs = rewritten
            .into_iter()
            .zip(outer.schema.fields())
            .map(|(expr, field)| {
                let emitted_name = match &expr {
                    Expr::Column(column) => column.name.clone(),
                    Expr::Alias(alias) => alias.name.clone(),
                    other => other.schema_name().to_string(),
                };
                if emitted_name == *field.name() {
                    expr
                } else {
                    expr.alias(field.name())
                }
            })
            .collect::<Vec<_>>();
        let input = if ambiguous {
            Arc::clone(&inner.input)
        } else {
            Arc::clone(&outer.input)
        };
        let rescoped = Projection::try_new(exprs, input)?;
        // A merge can leave the projection over yet another projection.
        match Self::rescope_projection_over_projection(&rescoped, alias_in_scope)? {
            Some(further) => Ok(Some(further)),
            None => Ok(Some(LogicalPlan::Projection(rescoped))),
        }
    }

    fn strip_column_qualifiers_for_schema(expr: Expr, schema: &DFSchema) -> Result<Expr> {
        expr.transform(|e| match e {
            Expr::Column(mut column)
                if column.relation.is_some()
                    && schema.index_of_column(&column).is_ok() =>
            {
                column.relation = None;
                Ok(Transformed::yes(Expr::Column(column)))
            }
            other => Ok(Transformed::no(other)),
        })
        .data()
    }

    /// Try to unparse a table scan with pushdown operations into a new subquery plan.
    /// If the table scan is without any pushdown operations, return None.
    fn unparse_table_scan_pushdown(
        &self,
        plan: &LogicalPlan,
        alias: Option<TableReference>,
        already_projected: bool,
    ) -> Result<Option<LogicalPlan>> {
        match plan {
            LogicalPlan::RecursiveQuery(recursive)
                if self.dialect.supports_recursive_cte() =>
            {
                if already_projected {
                    return Ok(Some(plan.clone()));
                }
                // A hoisted recursive input is a named relation. Explicit
                // columns let joins combine each input's projection and let
                // the surrounding alias rebase its filters.
                let qualifier =
                    alias.unwrap_or_else(|| TableReference::bare(recursive.name.clone()));
                let columns = plan
                    .schema()
                    .fields()
                    .iter()
                    .map(|field| Column::new(Some(qualifier.clone()), field.name()))
                    .collect::<Vec<_>>();
                Ok(Some(
                    LogicalPlanBuilder::from(plan.clone())
                        .alias(qualifier)?
                        .project(columns)?
                        .build()?,
                ))
            }
            LogicalPlan::TableScan(table_scan) => {
                if !Self::is_scan_with_pushdown(table_scan) {
                    return Ok(None);
                }
                let table_schema = table_scan.source.schema();
                let filter_schema = DFSchema::try_from_qualified_schema(
                    table_scan.table_name.clone(),
                    table_schema.as_ref(),
                )?;
                let mut filter_alias_rewriter =
                    alias.as_ref().map(|alias_name| TableAliasRewriter {
                        table_schema: &filter_schema,
                        alias_name: alias_name.clone(),
                        rewrite_unqualified: true,
                    });

                let mut builder = LogicalPlanBuilder::scan(
                    table_scan.table_name.clone(),
                    Arc::clone(&table_scan.source),
                    None,
                )?;
                // We will rebase the column references to the new alias if it exists.
                // If the projection or filters are empty, we will append alias to the table scan.
                //
                // Example:
                //   select t1.c1 from t1 where t1.c1 > 1 -> select a.c1 from t1 as a where a.c1 > 1
                if let Some(ref alias) = alias
                    && (table_scan.projection.is_some() || !table_scan.filters.is_empty())
                {
                    builder = builder.alias(alias.clone())?;
                }

                let filter_expr: Result<Option<Expr>> = table_scan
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
                    .reduce(|acc, expr_result| {
                        acc.and_then(|acc_expr| {
                            expr_result.map(|expr| acc_expr.and(expr))
                        })
                    })
                    .transpose();

                if let Some(filter) = filter_expr? {
                    builder = builder.filter(filter)?;
                }

                // Avoid creating a duplicate Projection node, which would result in an additional subquery if a projection already exists.
                // For example, if the `optimize_projection` rule is applied, there will be a Projection node, and duplicate projection
                // information included in the TableScan node.
                if !already_projected && let Some(project_vec) = &table_scan.projection {
                    if project_vec.is_empty() {
                        builder = builder.project(self.empty_projection_fallback())?;
                    } else {
                        let schema = table_scan.source.schema();
                        let project_columns = project_vec
                            .iter()
                            .copied()
                            .map(|i| {
                                let field = schema.field(i);
                                if alias.is_some() {
                                    Column::new(alias.clone(), field.name().clone())
                                } else {
                                    Column::new(
                                        Some(table_scan.table_name.clone()),
                                        field.name().clone(),
                                    )
                                }
                            })
                            .collect::<Vec<_>>();
                        builder = builder.project(project_columns)?;
                    }
                }

                match (table_scan.skip, table_scan.fetch) {
                    (Some(offset), Some(fetch)) => {
                        builder = builder.limit(offset, Some(fetch))?
                    }
                    (Some(offset), None) => builder = builder.limit(offset, None)?,
                    (None, Some(fetch)) => builder = builder.limit(0, Some(fetch))?,
                    (None, None) => (),
                }

                // If the table scan has an alias but no projection or filters, it means no column references are rebased.
                // So we will append the alias to this subquery.
                // Example:
                //   select * from t1 limit 10 -> (select * from t1 limit 10) as a
                if let Some(alias) = alias
                    && table_scan.projection.is_none()
                    && table_scan.filters.is_empty()
                {
                    builder = builder.alias(alias)?;
                }

                Ok(Some(builder.build()?))
            }
            LogicalPlan::SubqueryAlias(subquery_alias) => {
                let ret = self.unparse_table_scan_pushdown(
                    &subquery_alias.input,
                    Some(subquery_alias.alias.clone()),
                    already_projected,
                )?;
                if let Some(alias) = alias
                    && let Some(plan) = ret
                {
                    let plan = LogicalPlanBuilder::new(plan).alias(alias)?.build()?;
                    return Ok(Some(plan));
                }
                Ok(ret)
            }
            // Handle Filter between SubqueryAlias and TableScan (e.g. Inexact/Unsupported
            // filter pushdown). Rewrite predicate column references to use the alias.
            // Skip predicates with subquery expressions — TableAliasRewriter
            // cannot rewrite OuterReferenceColumn inside subquery LogicalPlans.
            // Returning None lets the caller wrap the plan as a derived table,
            // preserving the original table name for outer references and generate correct SQL.
            LogicalPlan::Filter(filter) => {
                if filter.predicate.exists(|e| {
                    Ok(matches!(
                        e,
                        Expr::Exists(_) | Expr::InSubquery(_) | Expr::ScalarSubquery(_)
                    ))
                })? {
                    return Ok(None);
                }

                if let Some(plan) = self.unparse_table_scan_pushdown(
                    &filter.input,
                    alias.clone(),
                    already_projected,
                )? {
                    // The rewritten plan folds into one SELECT, so a predicate
                    // reading a computed output of the projection below has to be
                    // repaired the way the Filter arm repairs it: the alias
                    // rewriter would otherwise requalify the output's name onto
                    // the alias as though the relation exposed such a column, and
                    // `sq."random()"` binds to nothing. The expression is inlined
                    // where repeating it is faithful; a volatile output cannot be,
                    // and declining the pushdown lets the caller wrap the plan as
                    // a derived table, where the predicate reads the output by
                    // name from the SELECT above it.
                    let predicate = match projection_below_filters(&plan) {
                        Some(filtered)
                            if predicate_reads_unrepeatable_output(
                                &filter.predicate,
                                &filtered,
                            ) =>
                        {
                            // Declined, and the derived path the caller takes re-enters
                            // the Filter arm, which applies the dialect gate.
                            return Ok(None);
                        }
                        // Inlined only where the projection folds into this SELECT.
                        // With the list already taken it becomes a derived table
                        // exposing the output under its own name, which the
                        // requalified reference binds to; the inlined expression's
                        // columns would be hidden inside it.
                        Some(filtered) if !already_projected => {
                            unproject_projection_exprs(
                                filter.predicate.clone(),
                                filtered.projection,
                            )?
                        }
                        _ => filter.predicate.clone(),
                    };
                    let predicate = if let Some(ref alias_name) = alias {
                        let mut rewriter = TableAliasRewriter {
                            table_schema: plan.schema().as_ref(),
                            alias_name: alias_name.clone(),
                            rewrite_unqualified: true,
                        };
                        predicate.rewrite(&mut rewriter).data()?
                    } else {
                        predicate
                    };
                    Ok(Some(
                        LogicalPlanBuilder::from(plan).filter(predicate)?.build()?,
                    ))
                } else {
                    Ok(None)
                }
            }
            // SubqueryAlias could be rewritten to a plan with a projection as the top node by [rewrite::subquery_alias_inner_query_and_columns].
            // The inner table scan could be a scan with pushdown operations.
            LogicalPlan::Projection(projection) => {
                // A recursive CTE column list projects its unqualified output.
                // Keep that projection in its own subquery when this SELECT
                // already projects, rather than rebasing it onto an outer alias.
                if already_projected
                    && matches!(projection.input.as_ref(), LogicalPlan::RecursiveQuery(_))
                {
                    return Ok(None);
                }
                if let Some(plan) = self.unparse_table_scan_pushdown(
                    &projection.input,
                    alias.clone(),
                    already_projected,
                )? {
                    // The pushed-down scan alias is only in scope for the
                    // projection directly above the aliased table scan. If the
                    // input is itself a `Projection` (e.g. common subexpression
                    // elimination stacked one), this projection sits over a
                    // derived table rather than directly over the aliased scan,
                    // and the alias is out of scope here. Its qualified
                    // pass-through columns must then reference the derived
                    // table's output unqualified instead of being rebased to the
                    // alias. Build it directly so the unqualified columns are
                    // not re-normalized back to the alias. (Otherwise we fall
                    // through to rebase to the alias, correct one level above
                    // the scan.)
                    //
                    // Keyed on the input rather than on the pushed-down `plan`:
                    // a scan that carries a projection is itself pushed down to
                    // a `Projection` over the aliased scan, which the alias
                    // still names.
                    if alias.is_some()
                        && matches!(projection.input.as_ref(), LogicalPlan::Projection(_))
                        && matches!(plan, LogicalPlan::Projection(_))
                    {
                        let exprs = projection
                            .expr
                            .iter()
                            .cloned()
                            .map(Self::strip_column_qualifiers)
                            .collect::<Result<Vec<_>>>()?;
                        return Ok(Some(LogicalPlan::Projection(Projection::try_new(
                            exprs,
                            Arc::new(plan),
                        )?)));
                    }

                    let exprs = if alias.is_some() {
                        let mut alias_rewriter =
                            alias.as_ref().map(|alias_name| TableAliasRewriter {
                                table_schema: plan.schema().as_ref(),
                                alias_name: alias_name.clone(),
                                rewrite_unqualified: false,
                            });
                        projection
                            .expr
                            .iter()
                            .cloned()
                            .map(|expr| {
                                if let Some(ref mut rewriter) = alias_rewriter {
                                    expr.rewrite(rewriter).data()
                                } else {
                                    Ok(expr)
                                }
                            })
                            .collect::<Result<Vec<_>>>()?
                    } else {
                        projection.expr.clone()
                    };
                    Ok(Some(
                        LogicalPlanBuilder::from(plan).project(exprs)?.build()?,
                    ))
                } else {
                    Ok(None)
                }
            }
            _ => Ok(None),
        }
    }

    fn select_item_to_sql(&self, expr: &Expr) -> Result<ast::SelectItem> {
        match expr {
            Expr::Alias(Alias { expr, name, .. }) => {
                let inner = self.expr_to_sql(expr)?;

                Ok(ast::SelectItem::ExprWithAlias {
                    expr: inner,
                    alias: self.column_alias_to_sql(name)?,
                })
            }
            _ => {
                let inner = self.expr_to_sql(expr)?;

                Ok(ast::SelectItem::UnnamedExpr(inner))
            }
        }
    }

    /// A query's `ORDER BY` keys, without the keys that resolve to a constant.
    ///
    /// A constant key orders nothing, and written as a bare integer it is a
    /// select-list ordinal: with a grouping output `1 AS c` projected away,
    /// `ORDER BY 1` sorts by whatever output comes first. Some engines also
    /// refuse a constant `ORDER BY` expression outright, so the key is dropped
    /// rather than cast. With every key dropped the list is empty, and
    /// [`QueryBuilder::order_by`] writes no `ORDER BY`.
    ///
    /// Not for `DISTINCT ON`, whose `ORDER BY` must lead with its keys as written.
    fn order_by_to_sql(&self, sort_exprs: &[SortExpr]) -> Result<OrderByKind> {
        let keys: Vec<SortExpr> = sort_exprs
            .iter()
            .filter(|sort_expr| !Self::is_constant_key(&sort_expr.expr))
            .cloned()
            .collect();
        self.sorts_to_sql(&keys)
    }

    fn column_alias_to_sql(&self, name: &str) -> Result<Ident> {
        Ok(self.new_ident_quoted_if_needs(self.emitted_column_name(name)?))
    }

    fn sorts_to_sql(&self, sort_exprs: &[SortExpr]) -> Result<OrderByKind> {
        Ok(OrderByKind::Expressions(
            sort_exprs
                .iter()
                .map(|sort_expr| self.sort_to_sql(sort_expr))
                .collect::<Result<Vec<_>>>()?,
        ))
    }

    fn join_operator_to_sql(
        &self,
        join_type: JoinType,
        constraint: ast::JoinConstraint,
    ) -> Result<ast::JoinOperator> {
        Ok(match join_type {
            JoinType::Inner => match &constraint {
                ast::JoinConstraint::On(_)
                | ast::JoinConstraint::Using(_)
                | ast::JoinConstraint::Natural => ast::JoinOperator::Inner(constraint),
                ast::JoinConstraint::None => {
                    // Inner joins with no conditions or filters are not valid SQL in most systems,
                    // return a CROSS JOIN instead
                    ast::JoinOperator::CrossJoin(constraint)
                }
            },
            JoinType::Left => ast::JoinOperator::LeftOuter(constraint),
            JoinType::Right => ast::JoinOperator::RightOuter(constraint),
            JoinType::Full => ast::JoinOperator::FullOuter(constraint),
            JoinType::LeftAnti => ast::JoinOperator::LeftAnti(constraint),
            JoinType::LeftSemi => ast::JoinOperator::LeftSemi(constraint),
            JoinType::RightAnti => ast::JoinOperator::RightAnti(constraint),
            JoinType::RightSemi => ast::JoinOperator::RightSemi(constraint),
            JoinType::LeftMark | JoinType::RightMark => {
                unimplemented!("Unparsing of Mark join type")
            }
        })
    }

    /// Convert the components of a USING clause to the USING AST. Returns
    /// 'None' if the conditions are not compatible with a USING expression,
    /// e.g. non-column expressions or non-matching names.
    fn join_using_to_sql(
        &self,
        join_conditions: &[(Expr, Expr)],
    ) -> Option<ast::JoinConstraint> {
        let mut object_names = Vec::with_capacity(join_conditions.len());
        for (left, right) in join_conditions {
            match (left, right) {
                (
                    Expr::Column(Column {
                        relation: _,
                        name: left_name,
                        spans: _,
                    }),
                    Expr::Column(Column {
                        relation: _,
                        name: right_name,
                        spans: _,
                    }),
                ) if left_name == right_name => {
                    // For example, if the join condition `t1.id = t2.id`
                    // this is represented as two columns like `[t1.id, t2.id]`
                    // This code forms `id` (without relation name)
                    let ident = self.new_ident_quoted_if_needs(left_name.to_string());
                    object_names.push(ast::ObjectName::from(vec![ident]));
                }
                // USING is only valid with matching column names; arbitrary expressions
                // are not allowed
                _ => return None,
            }
        }
        Some(ast::JoinConstraint::Using(object_names))
    }

    /// Convert a join constraint and associated conditions and filter to a SQL AST node
    fn join_constraint_to_sql(
        &self,
        constraint: JoinConstraint,
        conditions: &[(Expr, Expr)],
        null_equality: NullEquality,
        filter: Option<&Expr>,
    ) -> Result<ast::JoinConstraint> {
        match (constraint, conditions, filter) {
            // No constraints
            (JoinConstraint::On | JoinConstraint::Using, [], None) => {
                Ok(ast::JoinConstraint::None)
            }

            // `USING` compares with `=`, so it can only carry keys that never
            // match on NULL.
            (JoinConstraint::Using, conditions, None)
                if null_equality == NullEquality::NullEqualsNothing =>
            {
                match self.join_using_to_sql(conditions) {
                    Some(using) => Ok(using),
                    // As above, this should not be reachable from parsed SQL,
                    // but a user could create this; we "downgrade" to ON.
                    None => {
                        self.join_conditions_to_sql_on(conditions, null_equality, None)
                    }
                }
            }

            // Two cases here:
            // 1. Straightforward ON case, with possible equi-join conditions
            //    and additional filters
            // 2. USING with additional filters; we "downgrade" to ON, because
            //    you can't use USING with arbitrary filters. (This should not
            //    be accessible from parsed SQL, but may have been a
            //    custom-built JOIN by a user.)
            (JoinConstraint::On | JoinConstraint::Using, conditions, filter) => {
                self.join_conditions_to_sql_on(conditions, null_equality, filter)
            }
        }
    }

    // Convert a list of equi0join conditions and an optional filter to a SQL ON
    // AST node, with the equi-join conditions and the filter merged into a
    // single conditional expression
    fn join_conditions_to_sql_on(
        &self,
        join_conditions: &[(Expr, Expr)],
        null_equality: NullEquality,
        filter: Option<&Expr>,
    ) -> Result<ast::JoinConstraint> {
        let mut condition = None;
        // AND the join conditions together to create the overall condition
        for (left, right) in join_conditions {
            let e = match null_equality {
                NullEquality::NullEqualsNothing => {
                    let l = self.expr_to_sql(left)?;
                    let r = self.expr_to_sql(right)?;
                    self.binary_op_to_sql(l, r, ast::BinaryOperator::Eq)
                }
                // The dialect decides how a null-safe comparison is spelled
                // (`IS NOT DISTINCT FROM`, or `<=>` for MySQL).
                NullEquality::NullEqualsNull => {
                    self.expr_to_sql(&join_key_match(left, right, null_equality))?
                }
            };
            condition = match condition {
                Some(expr) => Some(self.and_op_to_sql(expr, e)),
                None => Some(e),
            };
        }

        // Then AND the non-equijoin filter condition as well
        condition = match (condition, filter) {
            (Some(expr), Some(filter)) => {
                Some(self.and_op_to_sql(expr, self.expr_to_sql(filter)?))
            }
            (Some(expr), None) => Some(expr),
            (None, Some(filter)) => Some(self.expr_to_sql(filter)?),
            (None, None) => None,
        };

        let constraint = match condition {
            Some(filter) => ast::JoinConstraint::On(filter),
            None => ast::JoinConstraint::None,
        };

        Ok(constraint)
    }

    fn and_op_to_sql(&self, lhs: ast::Expr, rhs: ast::Expr) -> ast::Expr {
        self.binary_op_to_sql(lhs, rhs, ast::BinaryOperator::And)
    }

    /// The names the enclosing scope holds for a [`SubqueryAlias`]'s outputs,
    /// when pushing the alias down onto the scan has left the rewritten relation
    /// reporting different ones — and an empty list when it has not.
    ///
    /// The rewrite requalifies the projection's expressions onto the alias, so
    /// an output that carries no name of its own is named after the requalified
    /// expression. That name is correct inside the relation and wrong outside
    /// it, and only the enclosing scope knows the name it will use, so it is the
    /// alias that has to carry the list.
    ///
    /// Returns nothing when the rewritten relation exposes a scan's own columns
    /// rather than a projection's outputs, since only a requalified projection
    /// renames an output (see [`Self::exposes_projection_outputs`]). Nothing
    /// when the names already agree, so the emitted SQL is unchanged for every
    /// alias the rewrite does not rename — and nothing when the widths disagree,
    /// since a column list must name every output or none.
    ///
    /// [`SubqueryAlias`]: datafusion_expr::SubqueryAlias
    fn alias_columns_renamed_by_pushdown(
        plan_alias: &SubqueryAlias,
        rewritten: &LogicalPlan,
    ) -> Vec<Ident> {
        if !Self::exposes_projection_outputs(rewritten) {
            return vec![];
        }
        let outer = plan_alias.schema.fields();
        let inner = rewritten.schema().fields();
        if outer.len() != inner.len()
            || outer
                .iter()
                .zip(inner.iter())
                .all(|(outer, inner)| outer.name() == inner.name())
        {
            return vec![];
        }
        outer
            .iter()
            .map(|field| Ident::new(field.name().clone()))
            .collect()
    }

    /// Whether the relation the pushdown rewrote exposes a projection's outputs,
    /// looking through the alias and filter wrappers the pushdown adds above it,
    /// rather than a scan's own columns.
    ///
    /// Only a requalified projection renames an output. A rewritten scan reports
    /// its columns in table order, which can differ from the alias's projection
    /// order while still binding by name, and a column list there would rename
    /// the table's columns positionally instead: `t AS s (b, a)` over a scan
    /// projected as `[b, a]` makes `s.b` read `t.a`. Wrong rows, not a failed
    /// statement, so the list must not be offered for a scan at all.
    fn exposes_projection_outputs(plan: &LogicalPlan) -> bool {
        match plan {
            LogicalPlan::Projection(_) => true,
            LogicalPlan::SubqueryAlias(alias) => {
                Self::exposes_projection_outputs(&alias.input)
            }
            LogicalPlan::Filter(filter) => {
                Self::exposes_projection_outputs(&filter.input)
            }
            _ => false,
        }
    }

    fn new_table_alias(&self, alias: String, columns: Vec<Ident>) -> ast::TableAlias {
        // Quoted on the same terms as the relation's own name: a column list
        // names outputs, and an output's name comes from the plan, so it can
        // carry whatever a column name or a literal can — a space, a dot, or
        // the quote that would otherwise close the identifier early. Callers
        // hand over bare names, so this is the one place that decides.
        let columns = columns
            .into_iter()
            .map(|ident| TableAliasColumnDef {
                name: self.new_ident_quoted_if_needs(ident.value),
                data_type: None,
            })
            .collect();
        ast::TableAlias {
            name: self.new_ident_quoted_if_needs(alias),
            columns,
            explicit: true,
            at: None,
        }
    }

    fn dml_to_sql(&self, plan: &LogicalPlan) -> Result<ast::Statement> {
        not_impl_err!("Unsupported plan: {plan:?}")
    }

    /// Generates appropriate projection expression for empty projection lists.
    /// Returns an empty vec for dialects supporting empty select lists,
    /// or a dummy literal `1` for other dialects.
    fn empty_projection_fallback(&self) -> Vec<Expr> {
        if self.dialect.supports_empty_select_list() {
            Vec::new()
        } else {
            vec![Expr::Literal(ScalarValue::Int64(Some(1)), None)]
        }
    }

    /// A renamed projection used as a join input must expose its output
    /// names in a derived scope before a correlation reads those names.
    fn projected_exists_input<'a>(
        &self,
        plan: &'a LogicalPlan,
    ) -> Result<Option<(&'a SubqueryAlias, Arc<LogicalPlan>)>> {
        if let LogicalPlan::Distinct(Distinct::All(input)) = plan {
            return Ok(self.projected_exists_input(input)?.map(|(alias, input)| {
                (alias, Arc::new(LogicalPlan::Distinct(Distinct::All(input))))
            }));
        }
        let LogicalPlan::SubqueryAlias(alias) = plan else {
            return Ok(None);
        };
        let mut node = alias.input.as_ref();
        let mut renamed = false;
        loop {
            match node {
                LogicalPlan::Projection(projection) => {
                    renamed |= projection
                        .expr
                        .iter()
                        .any(|expr| !matches!(expr, Expr::Column(_)));
                    node = projection.input.as_ref();
                }
                LogicalPlan::Filter(filter) => node = filter.input.as_ref(),
                _ => break,
            }
        }
        if !renamed {
            return Ok(None);
        }
        if !matches!(alias.alias, TableReference::Bare { .. }) {
            return not_impl_err!(
                "A projected EXISTS input requires an unqualified alias"
            );
        }
        // Compared by the bytes the dialect keeps of a name, since the correlation
        // reads these outputs by name.
        let mut names = HashSet::new();
        for field in alias.schema.fields() {
            if !names.insert(self.emitted_output_name_key(field.name())?) {
                return not_impl_err!(
                    "A projected EXISTS input requires unique output names"
                );
            }
        }
        alias.input.apply_with_subqueries(|node| {
            if let LogicalPlan::Projection(projection) = node
                && projection
                    .expr
                    .iter()
                    .any(|expr| !output_is_repeatable(expr))
            {
                self.ensure_derived_table_fixes_volatile_outputs()?;
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(Some((alias, Arc::clone(&alias.input))))
    }

    /// The predicate an EXISTS-style join stands for: `[NOT] EXISTS`, or
    /// `[NOT] IN` for a null-aware join, whose result is NULL when only a NULL
    /// keeps the value from matching.
    fn exists_join_predicate(
        &self,
        right_plan: &LogicalPlan,
        join: &Join,
        negated: bool,
    ) -> Result<ast::Expr> {
        let value_keys = join.null_aware_value_key_count()?;
        let is_mark = matches!(join.join_type, JoinType::LeftMark | JoinType::RightMark);
        // A filter drops NULL and FALSE alike, so `NOT EXISTS` can stand for a
        // tuple `NOT IN`. A mark can be read as NULL, which `EXISTS` never is.
        if value_keys > 1 && is_mark {
            return not_impl_err!(
                "Unparsing a multi-column IN or NOT IN whose NULL result can be observed is not supported"
            );
        }
        let subquery =
            Box::new(self.build_exists_subquery(right_plan, join, value_keys)?);
        if value_keys != 1 {
            return Ok(ast::Expr::Exists { subquery, negated });
        }
        let (value, _) = Self::probe_and_build_keys(join, &join.on[0]);
        let predicate = ast::Expr::InSubquery {
            expr: Box::new(super::precedence::predicate_operand(
                self.expr_to_sql(value)?,
            )),
            subquery,
            negated,
        };
        // The mark can be an operand, as in `mark IS NULL`.
        Ok(if is_mark {
            ast::Expr::Nested(Box::new(predicate))
        } else {
            predicate
        })
    }

    /// The probe and build sides of an equi-join pair of an EXISTS-style join.
    fn probe_and_build_keys<'b>(
        join: &Join,
        (left, right): &'b (Expr, Expr),
    ) -> (&'b Expr, &'b Expr) {
        if Self::swaps_join_inputs(join.join_type) {
            (right, left)
        } else {
            (left, right)
        }
    }

    /// Builds the body of an `EXISTS` subquery for a semi/anti/mark join.
    ///
    /// The build (right) side is unparsed as a complete, self-contained
    /// subquery so that any SELECT-level clauses it needs (projection, joins,
    /// DISTINCT, WHERE) stay inside the subquery instead of leaking into the
    /// outer SELECT. Its projection is replaced with `SELECT 1` and the join
    /// predicates (`ON` equalities plus any residual join filter) are
    /// AND-combined into its WHERE clause, becoming correlated references to
    /// the outer query.
    fn build_exists_subquery(
        &self,
        right_plan: &LogicalPlan,
        join: &Join,
        null_aware_value_keys: usize,
    ) -> Result<ast::Query> {
        // Checked before any of the body is built: this refusal is about the
        // correlation's qualifiers alone, and holds whether or not a bound is
        // found below.
        self.ensure_exists_correlation_not_shadowed(join)?;

        // The body is built with a builder of its own, so the join-input mark
        // the shared builder carries does not reach it, and the correlated
        // predicates are appended after the body is unparsed. A build side
        // whose filter reads an output that cannot be repeated would move its
        // projection into a derived table, and the predicates appended below
        // would then name the relation that table hides.
        if let Some(filtered) = projection_below_filters(right_plan)
            && stacked_filters_read_unrepeatable_output(right_plan, &filtered)
        {
            return unrepeatable_output_refusal(
                "when the projection is the build side of an EXISTS-style join",
            );
        }

        // A correlated EXISTS can execute its build once per probe row. A
        // derived table only fixes values within each invocation, so volatile
        // build expressions require independent materialization.
        let mut volatile_build = false;
        right_plan.apply_with_subqueries(|node| {
            node.apply_expressions(|expr| {
                if expr.is_volatile() {
                    volatile_build = true;
                    return Ok(TreeNodeRecursion::Stop);
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
            Ok(if volatile_build {
                TreeNodeRecursion::Stop
            } else {
                TreeNodeRecursion::Continue
            })
        })?;
        if volatile_build {
            return not_impl_err!(
                "Unparsing an EXISTS-style join with a volatile build input requires independent materialization"
            );
        }

        // A sort key reading such an output is scoped only where a row bound
        // makes the sort's order observable (`sort_order_is_observable`), which
        // the body's SELECT is marked as an EXISTS body to decide; a bounded body
        // is moved below into a scope of its own, under the build side's name,
        // before the correlation is added. Unbounded, the order reaches nothing,
        // and the sort is left out.
        // Name outputs before introducing the build alias, keeping scalar
        // subqueries bound to the original scan relations inside the projection.
        let projected_scope = self.projected_exists_input(right_plan)?;
        let body_plan = projected_scope
            .as_ref()
            .map_or(right_plan, |(_, input)| input.as_ref());
        let named = name_derived_scope_outputs(body_plan)?;
        let body_plan = named.as_ref().unwrap_or(body_plan);
        let mut query_builder = Some(QueryBuilder::default());
        let mut body_select = SelectBuilder::default();
        body_select.mark_exists_body();
        let body =
            self.select_to_sql_expr_with(body_plan, &mut query_builder, body_select)?;
        let mut query_builder = query_builder.unwrap();

        // Reduce the build side to a single SELECT to use as the EXISTS body.
        // A non-SELECT body (e.g. a set operation) is wrapped as a derived table.
        let mut select = match body {
            SetExpr::Select(select) => select,
            other => Box::new(Self::wrap_setexpr_as_derived_select(other)?),
        };

        // A row bound on the build side (`LIMIT`/`OFFSET`/`FETCH`/`LIMIT BY`)
        // is applied after that side's own `WHERE`, so a correlated predicate
        // added there would decide which rows the bound keeps: the subquery
        // would search the whole relation and report a match among rows the
        // plan never read. A semi or mark join then reports a match it does
        // not have and an anti join drops a row it should return — wrong rows
        // rather than too many. Give the bounded body a scope of its own and
        // correlate outside it.
        //
        // The rewrites below then belong to the outer select: inside the bound,
        // both the projection and `DISTINCT` still decide which rows survive
        // it, so neither is redundant there.
        //
        // Projected inputs retain their original alias. Other bounded inputs
        // obtain the scope name from the correlation before it is appended.
        if query_builder.bounds_rows() || projected_scope.is_some() {
            let scope_name = match projected_scope {
                Some((alias, _)) => alias.alias.table().to_string(),
                None => self.exists_scope_name(join)?,
            };
            query_builder.body(Box::new(SetExpr::Select(select)));
            let bounded = query_builder.build()?;
            let alias = self.new_table_alias(scope_name, vec![]);
            select = Box::new(Self::wrap_query_as_derived_select(bounded, Some(alias))?);
            // The bound now lives on the derived table; a second copy out here
            // would re-apply it to the correlated result.
            query_builder = QueryBuilder::default();
        }

        // `EXISTS` only needs `SELECT 1`, `IN` the compared value; DISTINCT would
        // be redundant.
        let output = if null_aware_value_keys == 1 {
            let (_, value) = Self::probe_and_build_keys(join, &join.on[0]);
            self.expr_to_sql(value)?
        } else {
            ast::Expr::value(ast::Value::Number("1".to_string(), false))
        };
        self.refuse_key_read_as_a_column(&select.projection, join)?;
        select.projection = vec![ast::SelectItem::UnnamedExpr(output)];
        select.distinct = None;

        // AND the correlated join predicates — the `ON` equalities plus any
        // residual (non-equi) join filter — into the WHERE clause.
        let predicates = join.filter.iter().cloned().chain(
            join.on
                .iter()
                .enumerate()
                // `IN` itself compares its single value.
                .filter(|(i, _)| null_aware_value_keys != 1 || *i > 0)
                .map(|(i, (l, r))| {
                    if i < null_aware_value_keys {
                        not_in_key_match(l, r)
                    } else {
                        join_key_match(l, r, join.null_equality)
                    }
                }),
        );
        for predicate in predicates {
            let predicate = self.expr_to_sql(&predicate)?;
            select.selection = Some(match select.selection.take() {
                Some(existing) => super::precedence::binary(
                    existing,
                    ast::BinaryOperator::And,
                    predicate,
                ),
                None => predicate,
            });
        }

        query_builder.body(Box::new(SetExpr::Select(select)));
        Ok(query_builder.build()?)
    }

    /// Refuses a key of `join` that names a computed output in `items`, the `SELECT` list
    /// beside the `WHERE` that reads the key. No output is in scope there, so the key is a
    /// column of the same name, or none.
    ///
    /// Other statements are written as they were (spiceai/spiceai#13469).
    fn refuse_key_read_as_a_column(
        &self,
        items: &[ast::SelectItem],
        join: &Join,
    ) -> Result<()> {
        if !self.is_replanned {
            return Ok(());
        }
        let on = join.on.iter().flat_map(|(left, right)| [left, right]);
        let keys: HashSet<&str> = on
            .chain(&join.filter)
            .flat_map(|key| key.column_refs())
            .map(|column| column.name.as_str())
            .collect();
        for item in items {
            let ast::SelectItem::ExprWithAlias { expr, alias } = item else {
                continue;
            };
            let column = match expr {
                ast::Expr::Identifier(column) => Some(column),
                ast::Expr::CompoundIdentifier(path) => path.last(),
                _ => None,
            };
            if column.is_none_or(|column| column.value != alias.value)
                && keys.contains(alias.value.as_str())
            {
                return Err(array_origin::array_refusal(format_args!(
                    " in a query with an EXISTS-style join on {}, which its SQL computes in the SELECT list and cannot read in the WHERE clause",
                    alias.value
                )));
            }
        }
        Ok(())
    }

    /// Wraps a non-SELECT set expression (e.g. a `UNION`) as an unaliased
    /// derived table inside a bare `SELECT`, so it can serve as an `EXISTS`
    /// body that [`build_exists_subquery`] then adds `SELECT 1` and correlated
    /// predicates to.
    ///
    /// [`build_exists_subquery`]: Self::build_exists_subquery
    fn wrap_setexpr_as_derived_select(body: SetExpr) -> Result<ast::Select> {
        let mut subquery = QueryBuilder::default();
        subquery.body(Box::new(body));
        let mut select = Self::wrap_query_as_derived_select(subquery.build()?, None)?;
        // An unset projection renders as `SELECT FROM`. A caller that goes on
        // to ask for `SELECT 1` overwrites this; one that wraps this select in
        // a further scope needs it to expose the body's columns to that scope.
        select.projection = vec![ast::SelectItem::Wildcard(
            ast::WildcardAdditionalOptions::default(),
        )];
        Ok(select)
    }

    /// Wraps a complete query as a derived table inside a bare `SELECT`, so
    /// clauses added to that `SELECT` are evaluated on the query's result
    /// rather than alongside its own.
    fn wrap_query_as_derived_select(
        query: ast::Query,
        alias: Option<ast::TableAlias>,
    ) -> Result<ast::Select> {
        let mut derived = DerivedRelationBuilder::default();
        derived
            .lateral(false)
            .alias(alias)
            .subquery(Box::new(query));

        let mut relation = RelationBuilder::default();
        relation.derived(derived);

        let mut from = TableWithJoinsBuilder::default();
        from.relation(relation);

        let mut select = SelectBuilder::default();
        select.push_from(from);
        Ok(select.build()?)
    }

    /// Whether a join presents its inputs to the unparser the other way round
    /// from the way the plan holds them: the `Right*` half of the `EXISTS`
    /// family correlates `join.right` and builds the `EXISTS` body from
    /// `join.left`.
    ///
    /// The membership is what `JoinType`'s own documentation says about which
    /// input the rows come from: `RightSemi`, `RightAnti` and `RightMark` each
    /// "return a record for each record from the right input", so `join.right`
    /// is the probe side for all three.
    ///
    /// Read from here rather than restated, so that everything deciding which
    /// side is which agrees — the join arm swaps the plans, and anything
    /// reading `join.on` has to take the key from the matching side of each
    /// pair or it will name the relation the correlation does not.
    const fn swaps_join_inputs(join_type: JoinType) -> bool {
        matches!(
            join_type,
            JoinType::RightSemi | JoinType::RightAnti | JoinType::RightMark
        )
    }

    /// Whether `qualifier`, as the emitted SQL spells it, is a name the unparser
    /// can invent for a derived table of its own.
    ///
    /// A derived table's alias is a single identifier, so a qualifier a dialect
    /// spells with a schema or catalog is not one of these however its last
    /// component reads — that reference names a relation the alias cannot answer
    /// to.
    fn is_unparser_derived_alias(qualifier: &[String]) -> bool {
        let [name] = qualifier else {
            return false;
        };
        DERIVED_TABLE_ALIASES.contains(&name.as_str()) || is_numbered_alias(name)
    }

    /// What the `EXISTS` body's `FROM` will answer to: its relation names, and the
    /// column names a reference inside it can collide with — including one the
    /// body renames, which no relation exposes.
    ///
    /// The qualifiers are read from the relations the `FROM` introduces rather
    /// than from `plan`'s output schema, which is a proxy that is wrong in both
    /// directions:
    ///
    /// * A projection pruning every column of a relation leaves it with no
    ///   qualified output field, while it is still named in the `FROM` and still
    ///   captures a reference using its name.
    /// * A `SubqueryAlias` puts its alias on the schema as the whole
    ///   [`TableReference`] it was built from, but a derived table's alias is a
    ///   single identifier, so only `table()` is emitted — and dialect-independently
    ///   so, unlike a scanned relation. Keying an alias `s.a` off the schema would
    ///   miss an outer `a.c` that `AS a` really does capture, and refuse an outer
    ///   `s.a.c` that it does not.
    ///
    /// The column names take both: the relations the walk finds expose every
    /// column they have rather than the projected ones, and the output schema
    /// carries names no relation in the plan has, because a rename names a
    /// column something. Neither alone is the set an unqualified reference can
    /// collide with. The seed below says where each of those lands in the
    /// emitted SQL.
    ///
    /// The walk stops at a `SubqueryAlias`: an alias replaces the name it is given
    /// to, so the relations it encloses are not addressable through it and
    /// collecting them would refuse references that bind correctly.
    ///
    /// Aliases the unparser invents for derived tables of its own are not here —
    /// they appear nowhere in the plan, so no walk can find them. They are
    /// recognised by [`Self::is_unparser_derived_alias`] instead.
    ///
    /// A node whose emitted relation the plan does not describe costs the walk
    /// either the whole scope or just its column names — see
    /// [`Self::unreadable_part`] for which those are and why, and
    /// [`Self::introduces_unreadable`] for why an enclosing alias shields
    /// neither.
    ///
    /// Only the plan's own inputs are walked, never the plans inside an
    /// `Expr::ScalarSubquery` or `Expr::Exists`. That is what makes the model
    /// hold: a relation in a nested subquery's `FROM` is not in scope for a
    /// predicate emitted at this body's level, so it cannot capture one.
    fn emitted_scope(&self, plan: &LogicalPlan) -> Result<EmittedScope> {
        // Collected during the walk and keyed after it: the walk's closure
        // reports a `DataFusionError`, while keying a name asks the dialect and
        // can fail with one of its own.
        let mut qualifiers: Vec<Vec<String>> = Vec::new();
        // Every schema whose column names the emitted `FROM` can answer to,
        // keyed after the walk rather than during it.
        let mut schemas: Vec<SchemaRef> = Vec::new();
        let mut unreadable = false;
        let mut columns_unreadable = false;

        plan.apply(|node| {
            // Asked of every node before it is classified, so there is one
            // definition of what this walk cannot read rather than one per arm.
            match self.unreadable_part(node) {
                // Nothing below can be worth collecting.
                Some(UnreadablePart::Relation) => {
                    unreadable = true;
                    return Ok(TreeNodeRecursion::Stop);
                }
                // The relation is still named where the walk can see it, so the
                // qualifiers below are still worth having — only the column
                // names are lost. Keep going.
                Some(UnreadablePart::ColumnNames) => columns_unreadable = true,
                None => {}
            }
            match node {
                LogicalPlan::TableScan(scan) => {
                    let emitted = self.emitted_qualifier_key(&scan.table_name);
                    // A qualified `FROM` introduces the bare table name as a
                    // correlation name too: `FROM s.t` is addressed as `t` as
                    // readily as `s.t`. Keeping only the full key misses a
                    // correlation qualified by the bare name, which is then read
                    // as reaching outward while the emitted SQL binds it here:
                    // `... FROM s.t WHERE t.c = s.t.c` compares the inner row
                    // with itself. The full key is kept alongside it, so `s1.t`
                    // and `s2.t` are still told apart.
                    //
                    // Matching two components or more only skips a duplicate —
                    // an unqualified name is already its own last component — so
                    // it decides nothing this list is read for.
                    if let [_, .., bare] = emitted.as_slice() {
                        qualifiers.push(vec![bare.clone()]);
                    }
                    qualifiers.push(emitted);
                    // A relation emitted bare answers to every column it has,
                    // not just the projected ones — the same reason the
                    // qualifier is read from the `FROM` rather than from the
                    // output schema.
                    //
                    // Not asked once the column names are already unknowable:
                    // `TableSource::schema` is a trait call some
                    // implementations build a `Schema` in, and the result would
                    // be dropped unread.
                    if !columns_unreadable {
                        schemas.push(scan.source.schema());
                    }
                    Ok(TreeNodeRecursion::Continue)
                }
                LogicalPlan::SubqueryAlias(alias) => {
                    match self.introduces_unreadable(&alias.input)? {
                        Some(UnreadablePart::Relation) => {
                            unreadable = true;
                            return Ok(TreeNodeRecursion::Stop);
                        }
                        Some(UnreadablePart::ColumnNames) => columns_unreadable = true,
                        None => {}
                    }
                    qualifiers
                        .push(vec![self.identifier_comparison_key(alias.alias.table())]);

                    // An alias replaces the *names* below it, which is why the
                    // walk stops here — but it does not replace the *columns*.
                    // The relation it introduces answers to whatever it
                    // exposes, and the emitter writes it either as an aliased
                    // scan (`FROM "t" AS "a"`, exposing every column `t` has)
                    // or as a derived table (exposing the ones it selects).
                    // Which of the two is not decided until the body is built,
                    // so both are taken, in the direction that refuses.
                    //
                    // Jumping without this lost the whole set: `exposed` is
                    // otherwise collected at the plan's root and at its leaf
                    // scans, and an alias is a relation boundary in between.
                    schemas.push(Arc::clone(alias.input.schema().inner()));

                    alias.input.apply(|inner| {
                        if let LogicalPlan::TableScan(scan) = inner {
                            schemas.push(scan.source.schema());
                        }
                        Ok(TreeNodeRecursion::Continue)
                    })?;
                    // The names below are hidden by the alias only while there
                    // is a single relation for it to replace. `FROM "t" AS "derived"`
                    // really does put `"t"` out of reach — the pushdown that
                    // depends on it is pinned by
                    // `test_unparse_left_semi_join_keeps_relation_enclosed_by_build_side_alias`.
                    //
                    // An alias over a *join* is the other shape. SQL has no way
                    // to name a join, so unless the emitter wraps it in a
                    // derived table — which `requires_derived_subquery` declines
                    // to do for inner, outer and cross joins — `relation.alias`
                    // renames the primary relation alone and every relation
                    // joined to it keeps the name it was scanned under, still
                    // addressable beside the alias: `FROM "safe" AS "a" CROSS
                    // JOIN "t"`. Recording only `"a"` there leaves a correlated
                    // `"t"."c"` matching no name in this scope, so the guard
                    // reads a capture as a reference that reaches outward and
                    // emits SQL binding it to the inner `"t"` — valid, silent,
                    // and answering from the wrong rows.
                    //
                    // Which relation the emitter renames is not decided here, so
                    // all of them are taken, including the one that will be
                    // replaced — and so is the join wrapped in a derived table
                    // after all, whose names really are hidden. These are read
                    // only to refuse, so a name too many costs a pushdown and
                    // never a row.
                    if Self::alias_input_holds_a_join(&alias.input) {
                        alias.input.apply(|inner| {
                            match inner {
                                LogicalPlan::TableScan(scan) => {
                                    qualifiers.push(
                                        self.emitted_qualifier_key(&scan.table_name),
                                    );
                                    Ok(TreeNodeRecursion::Continue)
                                }
                                LogicalPlan::SubqueryAlias(inner_alias) => {
                                    qualifiers.push(vec![
                                        self.identifier_comparison_key(
                                            inner_alias.alias.table(),
                                        ),
                                    ]);
                                    // Its own input is hidden behind it, on the
                                    // same terms this arm is deciding.
                                    Ok(TreeNodeRecursion::Jump)
                                }
                                _ => Ok(TreeNodeRecursion::Continue),
                            }
                        })?;
                    }
                    Ok(TreeNodeRecursion::Jump)
                }
                _ => Ok(TreeNodeRecursion::Continue),
            }
        })?;

        // Nothing collected above can be read once the scope is unreadable, so
        // it is not built: the naming below is the expensive half of this walk,
        // and a list that cannot be consulted is a list a later reader can
        // consult by mistake.
        if unreadable {
            return Ok(EmittedScope::Unreadable);
        }

        // The build side's own output names, which no walk above can find: a
        // rename names a column something the plan holds no relation for. Both
        // ways the body is emitted put these names where an unqualified
        // correlation collides with them — as the columns of a derived table
        // when the emitter wraps the body, and as bare names that escape
        // outward, to be compared with the outer query's own column, when it
        // folds the projection into the `SELECT 1` instead.
        //
        // Taken unconditionally, which over-approximates the case where the
        // body folds and the correlation's build half names a column of the
        // scan rather than the renamed one: there the outer reference does bind
        // outward and the refusal costs a pushdown it did not need to. That is
        // the same approximation, and the same fix, as spiceai/spiceai#13469.
        // Skipped entirely when the emitted `FROM` presents column names the
        // plan does not hold — see the field's own doc for why that is `None`
        // and not a partial list.
        let exposed = if columns_unreadable {
            None
        } else {
            let mut exposed = HashSet::new();
            self.expose_columns(&mut exposed, plan.schema().inner())?;
            for schema in &schemas {
                self.expose_columns(&mut exposed, schema)?;
            }
            Some(exposed)
        };
        Ok(EmittedScope::Readable {
            addressable: self.addressable_relations(plan),
            qualifiers,
            exposed,
        })
    }

    /// Whether an alias's input puts more than one relation in the emitted
    /// `FROM`, so the alias cannot replace all of them.
    ///
    /// Asked as "is there a join here" rather than by counting relations,
    /// because a join is the only thing that puts a second one there and the
    /// count is the fragile half: it would have to enumerate every node the
    /// emitter can write as a table factor — a scan, a nested alias, an `UNNEST`
    /// — and a factor left off that list reads as one relation, which is the
    /// answer that declines to collect. A join present is enough to know the
    /// alias renames one side and leaves the other named as it was.
    ///
    /// A nested `SubqueryAlias` ends the descent: whatever it holds is its own
    /// boundary, decided on these same terms when the walk reaches it.
    fn alias_input_holds_a_join(plan: &LogicalPlan) -> bool {
        let mut pending = vec![plan];
        while let Some(node) = pending.pop() {
            match node {
                LogicalPlan::Join(_) => return true,
                LogicalPlan::SubqueryAlias(_) => {}
                _ => pending.extend(node.inputs()),
            }
        }
        false
    }

    fn addressable_relations(&self, plan: &LogicalPlan) -> Vec<Vec<String>> {
        let mut addressable = Vec::new();
        let mut pending = vec![plan];
        // A worklist rather than recursion: this is reached for every scope
        // built, and plan depth is not bounded by anything the unparser owns.
        while let Some(node) = pending.pop() {
            match node {
                LogicalPlan::TableScan(scan) => {
                    addressable.push(scan.table_name.to_vec());
                }
                LogicalPlan::SubqueryAlias(alias) => {
                    addressable.push(vec![alias.alias.table().to_string()]);
                }
                LogicalPlan::Filter(_) | LogicalPlan::Join(_) => {
                    pending.extend(node.inputs());
                }
                _ => {}
            }
        }
        addressable
    }

    /// Whether this node's emitted relation is decided outside the plan, so no
    /// walk over the plan can say what the `FROM` will answer to.
    ///
    /// An extension node is one such shape. Its
    /// [`UserDefinedLogicalNodeUnparser`] is handed the `RelationBuilder` and
    /// decides the emitted `FROM` outright, so a walk is wrong in both
    /// directions at once: it collects the extension's inputs, which the
    /// emitted SQL does not name — `select_to_sql_recursively` returns without
    /// descending once the unparser writes the relation — and misses whatever
    /// the unparser wrote, which it does name.
    ///
    /// An `Unnest` on a dialect that emits Snowflake `LATERAL FLATTEN` keeps
    /// less from the walk, and that difference is the whole of
    /// [`UnreadablePart::ColumnNames`]. The FLATTEN relation presents the columns
    /// Snowflake defines for it — `VALUE` among them — which the plan holds
    /// none of, so no reading of the walk can put them in `exposed`, and an
    /// unqualified correlation on such a name binds to the FLATTEN. Its *name*
    /// is not a mystery at all: the emitter aliases it `_unnest_N`, which
    /// [`Self::is_unparser_derived_alias`] already answers for, and no other
    /// qualifier can reach it. So a qualified reference stays decidable and
    /// keeps its pushdown; only the unqualified ones are refused.
    ///
    /// Enumerating the FLATTEN columns instead would mean writing a vendor's
    /// output schema into this walk, which under-refuses — the wrong-rows
    /// direction — the moment that schema grows.
    ///
    /// BigQuery's `UNNEST(...)` table factor is the same shape and is
    /// deliberately not here: the unparser emits it unaliased and never calls
    /// `with_offset`, and BigQuery gives no way to reference an unaliased
    /// `UNNEST` column, so nothing it presents can be collided with. That is a
    /// judgement about a second dialect rather than a difference in kind, which
    /// is why it is written down instead of left as an asymmetry between two
    /// arms.
    ///
    /// This is the one place either judgement lives, so the refinement they are
    /// waiting for — reading the emitted `FROM` instead of predicting it,
    /// spiceai/spiceai#13469, or a trait method by which an unparser declares
    /// the scope it will emit — replaces one function rather than several match
    /// arms. That both shapes here are relations the emitter knows how to write
    /// and this walk has to be told about separately is the argument in
    /// spiceai/spiceai#13480.
    ///
    /// [`UserDefinedLogicalNodeUnparser`]: crate::unparser::extension_unparser::UserDefinedLogicalNodeUnparser
    fn unreadable_part(&self, node: &LogicalPlan) -> Option<UnreadablePart> {
        match node {
            LogicalPlan::Extension(_) => Some(UnreadablePart::Relation),
            // Wider than the emitter's own gates, which also require an
            // unnest input type and an unset relation: this asks only the
            // dialect, so it answers for every `Unnest` on one. Over-refusing
            // is the safe direction, and predicting those gates from here is
            // the mistake the rest of this walk keeps paying for.
            LogicalPlan::Unnest(_) if self.dialect.unnest_as_lateral_flatten() => {
                Some(UnreadablePart::ColumnNames)
            }
            _ => None,
        }
    }

    /// The strongest [`UnreadablePart`] any node below `plan` reports.
    ///
    /// Asked of a `SubqueryAlias`'s input, because an alias contains neither
    /// kind. The alias reaches the single relation the `RelationBuilder` holds,
    /// while the same unparser is handed the `SelectBuilder` and can join a
    /// second relation onto the same `FROM` — and that one keeps its own name
    /// and its own columns. So the walk looks past an alias for this and for
    /// nothing else: the relations an alias really does shield are why it stops
    /// there at all, and collecting them would refuse references that bind
    /// correctly.
    fn introduces_unreadable(
        &self,
        plan: &LogicalPlan,
    ) -> Result<Option<UnreadablePart>> {
        let mut found = None;
        plan.apply(|node| {
            match self.unreadable_part(node) {
                // Nothing outranks it, so there is no reason to keep looking.
                Some(UnreadablePart::Relation) => {
                    found = Some(UnreadablePart::Relation);
                    return Ok(TreeNodeRecursion::Stop);
                }
                Some(UnreadablePart::ColumnNames) => {
                    found = Some(UnreadablePart::ColumnNames)
                }
                None => {}
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(found)
    }

    /// Adds every name `schema`'s columns let the body answer to.
    ///
    /// Each column is exposed under two names: its own, which a relation emitted
    /// bare answers to, and the one this dialect would rewrite it to, which is
    /// what a derived table carries it under. Which of the two the body will be
    /// is not decided here — that is the approximation tracked by
    /// spiceai/spiceai#13469 — so both are taken, in the direction that refuses
    /// rather than emits.
    fn expose_columns(
        &self,
        exposed: &mut HashSet<String>,
        schema: &SchemaRef,
    ) -> Result<()> {
        for field in schema.fields() {
            exposed.insert(self.identifier_comparison_key(field.name()));
            exposed.insert(self.emitted_column_key(field.name())?);
        }
        Ok(())
    }

    /// Whether any column in `expr` emits a reference the `EXISTS` body captures.
    ///
    /// Both column variants are walked. [`Expr::column_refs`] collects only
    /// [`Expr::Column`], but [`Self::col_to_sql`] renders
    /// [`Expr::OuterReferenceColumn`] through that same path, so the two are
    /// emitted as the same qualified identifier and bind by the same rules. A
    /// guard that reasons about where an emitted reference resolves has to see
    /// both, or the variant it does not walk goes on being captured.
    ///
    /// What separates them is *attribution*, which is why `probe_scope` is
    /// asked for one and not the other:
    ///
    /// * An [`Expr::Column`] in a `join.filter` carries no split by side, but it
    ///   can only mean one of the join's own two inputs — so a name or qualifier
    ///   a single input owns is attributable after all and binds where it was
    ///   meant to. Only what *both* answer to is ambiguous, which is what asking
    ///   the probe scope as well says. For the `on` pairs the split is already
    ///   made by the caller, so there is no probe scope to ask.
    /// * An [`Expr::OuterReferenceColumn`] names neither input by construction:
    ///   it reaches past this join to an enclosing query. Nothing about the
    ///   probe can make it a local reference, so the two scopes stop excusing
    ///   each other and start adding up — the reference passes *through* the
    ///   probe's scope on its way out, so either scope answering to it is a
    ///   capture. Requiring both hides one; requiring only the build hides the
    ///   other.
    fn references_captured_scope(
        &self,
        expr: &Expr,
        kind: ReferenceKind,
        build_scope: &EmittedScope,
        probe_scope: Option<&EmittedScope>,
    ) -> Result<bool> {
        expr.exists(|node| {
            // A subquery is a leaf here, so the outer references it carries have
            // to be reached for explicitly — and at every depth, since the list
            // one subquery holds leaves out the references a subquery nested
            // inside it holds.
            if let Some(subquery) = Self::subquery_of(node) {
                return self.subquery_reaches_captured_scope(
                    subquery,
                    &[],
                    build_scope,
                    probe_scope,
                );
            }

            let (column, reaches_past_the_join) = match node {
                Expr::Column(column) => (column, false),
                Expr::OuterReferenceColumn(_, column) => (column, true),
                _ => return Ok(false),
            };

            // Asked before anything else, including the invented-alias answer
            // below: a caller that narrowed to the references reaching past the
            // join has already asked about the rest under the other rule, and
            // answering for them here would apply this one twice.
            if matches!(kind, ReferenceKind::ReachingPastTheJoin)
                && !reaches_past_the_join
            {
                return Ok(false);
            }

            // An alias the unparser invents is in the emitted `FROM` whatever
            // the plan holds, so no scope can claim it. Asked of the keyed
            // spelling, since a relation a user named `DERIVED_PROJECTION` is
            // the alias `derived_projection` once a dialect that folds case has
            // emitted them both.
            let names_invented_alias = match column.relation.as_ref() {
                Some(relation) => {
                    let emitted = self.emitted_qualifier(relation);
                    Self::is_unparser_derived_alias(&self.qualifier_key(&emitted))
                }
                None => false,
            };

            // Counted as the build side answering rather than answered on its
            // own, so the attribution below still applies. Returning early here
            // would refuse a *build-local* reference to a relation the user
            // happened to name `derived_limit`, which binds inside the body on
            // purpose — the same reference the side split exists to allow.
            let captured_by_build =
                names_invented_alias || self.scope_answers(build_scope, column)?;
            Ok(match probe_scope {
                // An outer reference passes *through* the probe's scope on its
                // way out, so the probe shadowing it is as much a capture as the
                // build shadowing it. Neither can be excused by the other.
                Some(probe) if reaches_past_the_join => {
                    captured_by_build || self.scope_answers(probe, column)?
                }
                // A plain column can only mean one of the join's own two inputs,
                // so a name or qualifier a single input owns is attributable
                // after all and binds where it was meant to. Only what both
                // answer to is ambiguous.
                Some(probe) => captured_by_build && self.scope_answers(probe, column)?,
                // The caller already split this reference by side, so there is
                // no other scope to attribute it to.
                None => captured_by_build,
            })
        })
    }

    /// The [`Subquery`] a subquery-bearing expression holds.
    ///
    /// A subquery's plan is out of reach of `Expr` traversal, in one of two
    /// ways: `Expr::apply_children` reports `Exists` and `ScalarSubquery` as
    /// leaves outright, and for `InSubquery` and `SetComparison` it descends
    /// into the compared expression only. Either way a walk over an expression
    /// never reaches the plan inside one, and so never sees the outer
    /// references that plan carries. Those are held separately, on
    /// [`Subquery::outer_ref_columns`], and have to be asked for by name.
    ///
    /// Every subquery-bearing variant is answered for. Leaving one out is the
    /// wrong-rows direction — the walk reports no capture for a reference it
    /// never looked at — and the compiler cannot point at the omission, since
    /// the catch-all arm this needs for the non-subquery variants absorbs it.
    const fn subquery_of(expr: &Expr) -> Option<&Subquery> {
        match expr {
            Expr::Exists(exists) => Some(&exists.subquery),
            Expr::ScalarSubquery(subquery) => Some(subquery),
            Expr::InSubquery(in_subquery) => Some(&in_subquery.subquery),
            Expr::SetComparison(set_comparison) => Some(&set_comparison.subquery),
            _ => None,
        }
    }

    /// Whether `expr` carries a reference that reaches past this join, counting
    /// the ones held by a nested subquery.
    ///
    /// [`Expr::contains_outer`] cannot see those, for the reason
    /// [`Self::subquery_of`] gives, so asking it alone would leave the probe
    /// scope unbuilt and the reference unexamined.
    fn carries_outer_reference(expr: &Expr) -> Result<bool> {
        Ok(expr.contains_outer()
            || expr.exists(|node| Ok(Self::subquery_of(node).is_some()))?)
    }

    /// Whether an outer reference `subquery` carries at any depth is captured by
    /// one of the scopes this join emits.
    ///
    /// `enclosing` holds the bodies between `subquery` and this join, innermost
    /// first; it is empty for a subquery written directly into the predicate,
    /// which is what makes that case identical to asking about its own list
    /// alone. A reference one of those bodies resolves — bound there or captured
    /// there — never reaches this join, and [`Self::outward_reference`] says
    /// which. Only what survives the whole chain reaches the join, and that
    /// follows the same rule as an `OuterReferenceColumn` written directly into
    /// the predicate: whichever scope the join emits shadows one captures it.
    /// Recursion depth here is the plan's subquery nesting depth, which no part of
    /// the unparser bounds, so it grows the stack the same way
    /// `select_to_sql_recursively` does.
    #[cfg_attr(feature = "recursive_protection", recursive::recursive)]
    fn subquery_reaches_captured_scope(
        &self,
        subquery: &Subquery,
        enclosing: &[&EmittedScope],
        build_scope: &EmittedScope,
        probe_scope: Option<&EmittedScope>,
    ) -> Result<bool> {
        for outer in &subquery.outer_ref_columns {
            match self.outward_reference(outer, enclosing)? {
                OutwardReference::BindsToAnEnclosingBody => continue,
                OutwardReference::CapturedByAnEnclosingBody => return Ok(true),
                OutwardReference::ReachesTheJoin => {}
            }
            if self.references_captured_scope(
                outer,
                ReferenceKind::ReachingPastTheJoin,
                build_scope,
                probe_scope,
            )? {
                return Ok(true);
            }
        }

        self.nested_subqueries_reach_captured_scope(
            &subquery.subquery,
            enclosing,
            build_scope,
            probe_scope,
        )
    }

    /// [`Self::subquery_reaches_captured_scope`] for the subqueries `plan`'s own
    /// expressions hold — the ones its [`Subquery::outer_ref_columns`] leaves out.
    ///
    /// Every site that builds that list uses [`LogicalPlan::all_out_ref_exprs`],
    /// which collects over `apply_expressions` and `inputs()`. `inputs()`
    /// documents itself as not including subqueries, and `Expr` traversal reports
    /// a subquery-bearing expression as a leaf (see [`Self::subquery_of`]), so a
    /// reference held two levels down appears on no list at all:
    /// `EXISTS (S1 WHERE EXISTS (S2 WHERE outer_ref(p.c)))` leaves S1's list
    /// empty and `p.c` unexamined, and an emitted `FROM` that shadows `p` then
    /// captures it. Reaching it needs this descent.
    ///
    /// Each level contributes one scope to the chain — the body's own, built once
    /// here rather than per node holding a subquery. A body whose emitted form is
    /// a single `SELECT` has one `FROM`, so every correlation inside it is emitted
    /// against the same relations; a set-operation body is emitted as one `SELECT`
    /// per branch, and [`Self::set_operation_branches`] scopes those separately.
    fn nested_subqueries_reach_captured_scope(
        &self,
        plan: &LogicalPlan,
        enclosing: &[&EmittedScope],
        build_scope: &EmittedScope,
        probe_scope: Option<&EmittedScope>,
    ) -> Result<bool> {
        // Asked before the scope below is built, which walks the plan again and
        // collects two sets of names: most subqueries hold no further subquery,
        // and for those there is nothing the scope would be asked about.
        if !Self::holds_subquery(plan)? {
            return Ok(false);
        }
        // Each branch is emitted as its own `SELECT` with its own `FROM`, so a
        // relation named in one branch never answers a correlation held in
        // another. Scoping the branches together would read such a pairing as a
        // capture and refuse a query the emitter renders correctly.
        if let Some(branches) = Self::set_operation_branches(plan) {
            for branch in branches {
                if self.nested_subqueries_reach_captured_scope(
                    branch,
                    enclosing,
                    build_scope,
                    probe_scope,
                )? {
                    return Ok(true);
                }
            }
            return Ok(false);
        }
        let scope = self.emitted_scope(plan)?;
        let mut chain = Vec::with_capacity(enclosing.len() + 1);
        chain.push(&scope);
        chain.extend_from_slice(enclosing);

        let mut captured = false;
        plan.apply(|node| {
            node.apply_expressions(|expr| {
                expr.apply(|node| {
                    let Some(nested) = Self::subquery_of(node) else {
                        return Ok(TreeNodeRecursion::Continue);
                    };
                    if self.subquery_reaches_captured_scope(
                        nested,
                        &chain,
                        build_scope,
                        probe_scope,
                    )? {
                        captured = true;
                        return Ok(TreeNodeRecursion::Stop);
                    }
                    Ok(TreeNodeRecursion::Continue)
                })
            })
        })?;
        Ok(captured)
    }

    /// The bodies a set-operation `plan` is emitted as, or `None` when `plan` is
    /// emitted as a single `SELECT`.
    ///
    /// Mirrors what `select_to_sql_recursively` writes: its [`LogicalPlan::Union`]
    /// arm emits every input as its own `SetExpr`, and its [`Distinct::All`] arm
    /// delegates a distinct union straight to that same arm, so both shapes reach
    /// the reader as one `SELECT` per branch.
    ///
    /// Only a set operation standing as the body itself is reported. Below a
    /// [`LogicalPlan::SubqueryAlias`] there is nothing to report:
    /// `requires_derived_subquery` sends a union there to a derived table, and the
    /// name a correlation can reach is that alias, which [`Self::emitted_scope`]
    /// records as it stops. A union buried under any other node is left to the
    /// single-scope path, which reads its branches together — an
    /// over-approximation that costs a refusal rather than a wrong emission, and
    /// which splitting here would not fix, since the derived table's own alias is
    /// the name that path is missing.
    fn set_operation_branches(plan: &LogicalPlan) -> Option<&[Arc<LogicalPlan>]> {
        match plan {
            LogicalPlan::Union(union) => Some(&union.inputs),
            LogicalPlan::Distinct(Distinct::All(input)) => match input.as_ref() {
                LogicalPlan::Union(union) => Some(&union.inputs),
                _ => None,
            },
            _ => None,
        }
    }

    /// Whether any expression anywhere in `plan` carries a subquery.
    fn holds_subquery(plan: &LogicalPlan) -> Result<bool> {
        let mut found = false;
        plan.apply(|node| {
            node.apply_expressions(|expr| {
                found =
                    found || expr.exists(|node| Ok(Self::subquery_of(node).is_some()))?;
                Ok(if found {
                    TreeNodeRecursion::Stop
                } else {
                    TreeNodeRecursion::Continue
                })
            })
        })?;
        Ok(found)
    }

    /// What becomes of the reference `outer` emits on its way out to this join,
    /// given the bodies `enclosing` between the two, innermost first.
    ///
    /// A nested subquery's outer references are relative to the scope enclosing
    /// *it*, which is usually the body one level out rather than anything past
    /// this join, so the scopes in between have to be asked before the join's own
    /// are. In
    /// `EXISTS (SELECT 1 FROM t1 WHERE EXISTS (SELECT 1 FROM t2 WHERE t2.a = t1.b))`
    /// the inner list holds `t1.b`, which binds against `FROM t1` and reaches
    /// nothing this join emits: taking every nested reference straight to the
    /// join's scopes would refuse it, and a refusal is a hard error rather than a
    /// different emission, so that trades wrong SQL for a wrong error.
    ///
    /// SQL resolves the reference at the first scope its emitted qualifier
    /// collides with, so a colliding body ends the journey either way; what the
    /// two answers separate is whether that body is the relation the plan named.
    /// Collapsing them into "a colliding body consumes it" is the wrong-rows
    /// direction, and not hypothetically: on a dialect that does not spell
    /// columns in full, a body selecting from `mid.t` collides with a reference
    /// to `public.t`, and reading that as arrival drops the reference unexamined
    /// and emits the capture.
    ///
    /// The two questions consult different halves of a scope, because the two
    /// errors they can make are not equally bad: arrival is asked of the
    /// relations the emitted `FROM` can address, collision of every relation the
    /// plan mentions. [`Self::addressable_relations`] is where that asymmetry is
    /// stated.
    fn outward_reference(
        &self,
        outer: &Expr,
        enclosing: &[&EmittedScope],
    ) -> Result<OutwardReference> {
        // Only a reference this can place is placed. Anything else is left to
        // `references_captured_scope`, which walks the expression itself.
        let Expr::OuterReferenceColumn(_, column) = outer else {
            return Ok(OutwardReference::ReachesTheJoin);
        };
        for scope in enclosing {
            if self.scope_names_relation(scope, column) {
                return Ok(OutwardReference::BindsToAnEnclosingBody);
            }
            if self.scope_answers(scope, column)? {
                return Ok(OutwardReference::CapturedByAnEnclosingBody);
            }
        }
        Ok(OutwardReference::ReachesTheJoin)
    }

    /// Whether `scope` names the very relation `column` names, *and* the emitted
    /// `FROM` can address it — so the reference resolves there, as the plan
    /// intends, rather than merely colliding with something spelled alike.
    ///
    /// Asked of [`Self::addressable_relations`] and not of the scope's full list,
    /// for the reason that function gives: this is the answer that ends the
    /// enquiry into a reference, so a relation it wrongly credits is a reference
    /// dropped unexamined.
    ///
    /// Compared exactly, and it is the one comparison in this guard that is —
    /// everywhere else identifiers are folded through
    /// [`Self::identifier_comparison_key`], which errs toward calling two of
    /// them the same. That direction refuses, and refusing is what the rest of
    /// the guard wants; here it *permits*, so the same fold would end the
    /// enquiry into a reference the emitted SQL never binds where this claims.
    /// On PostgreSQL a body scanning `"t"` does not resolve a reference to
    /// `"T"`, yet folded they are one relation, and the scopes past this one —
    /// which may genuinely capture it — would never be asked. An exact
    /// comparison declines to credit the arrival instead, and the reference goes
    /// on to [`Self::scope_answers`], whose folded reading refuses it. The cost
    /// runs the other way, on a dialect that really does bind them alike: a
    /// pushdown, not a row. Asking the dialect rather than guessing is
    /// spiceai/spiceai#13474.
    ///
    /// An unqualified reference names no relation, so nothing can be said to be
    /// it: such a reference binds to whichever relation in the colliding scope
    /// exposes the column, and which one the plan meant is not recoverable —
    /// least of all from `exposed`, which is deliberately over-collected in the
    /// refusing direction and so cannot be read as an arrival. That is answered
    /// `false`, the same stance [`Self::scope_answers`] takes on an unqualified
    /// reference against the join's own scopes.
    fn scope_names_relation(&self, scope: &EmittedScope, column: &Column) -> bool {
        let EmittedScope::Readable { addressable, .. } = scope else {
            return false;
        };
        let Some(relation) = column.relation.as_ref() else {
            return false;
        };
        addressable.contains(&relation.to_vec())
    }

    /// Whether `scope` answers to the reference `column` emits.
    ///
    /// Both halves are asked in the emitted, keyed form — the qualifier through
    /// [`Self::emitted_qualifier_key`] and the name through
    /// [`Self::emitted_column_key`] — against a scope that already holds only
    /// that form.
    ///
    /// A scope whose names are not knowable — an [`EmittedScope::Unreadable`]
    /// one, or a `Readable` one whose column list is `None` — answers to
    /// everything, so neither half is asked, and neither exists to ask: a
    /// reference cannot be cleared against a name nobody knows. Both callers need
    /// that reading, for opposite-looking reasons that come to the same thing —
    /// see [`OutwardReference::CapturedByAnEnclosingBody`].
    fn scope_answers(&self, scope: &EmittedScope, column: &Column) -> Result<bool> {
        let EmittedScope::Readable {
            qualifiers,
            exposed,
            ..
        } = scope
        else {
            return Ok(true);
        };
        Ok(match column.relation.as_ref() {
            Some(relation) => qualifiers.contains(&self.emitted_qualifier_key(relation)),
            // An unqualified reference names no relation to disagree with, so
            // it binds to whichever relation in the innermost scope exposes the
            // column — the `EXISTS` body's own, whenever that body exposes the
            // name at all. The names missing from a list that is not knowable
            // are exactly the ones the plan never held, so nothing about such a
            // reference can be settled by looking.
            None => match exposed {
                Some(exposed) => {
                    exposed.contains(&self.emitted_column_key(&column.name)?)
                }
                None => true,
            },
        })
    }

    /// Refuses a correlation that the `EXISTS` body's own `FROM` would capture.
    ///
    /// The correlated predicates are emitted inside the subquery, so every
    /// reference in them binds to the innermost scope answering to its qualifier.
    /// A reference meant for the outer query whose qualifier the build side also
    /// answers to therefore binds to the subquery's own relation instead: the
    /// correlation becomes a comparison of an inner row with itself, `EXISTS`
    /// degenerates to "this relation has a row", and a semi or mark join then
    /// keeps every probe row while an anti join drops every one. That is valid
    /// SQL, so a database runs it and returns those wrong rows.
    ///
    /// SQL's scoping rules decide it on their own, so the capture does not need a
    /// row bound to happen. Refusing costs the pushdown, which is the trade
    /// [`Self::exists_scope_name`] already makes for output that binds and runs
    /// rather than failing.
    ///
    /// Every part of this compares *what the statement will say*, not what the
    /// plan holds, and each one costs correctness one way and pushdown the other:
    ///
    /// * **Ask how the qualifier will be spelled**, via
    ///   [`Self::emitted_qualifier`], rather than comparing the
    ///   [`TableReference`]. A dialect that elides the prefix emits `s1.t` and
    ///   `s2.t` alike as `t`, so distinct references collide; a dialect that
    ///   spells columns in full keeps them apart, and refusing there would cost
    ///   the pushdown on SQL that binds correctly. Neither is inferable from the
    ///   reference alone.
    /// * **Ask how the column name will be spelled**, via
    ///   [`Self::emitted_column_name`]. A dialect may rewrite a name it cannot
    ///   spell — BigQuery writes `min(a)` as `min_40a_41` — and a build relation
    ///   with a column of the rewritten name then captures the reference while
    ///   the two plan names look nothing alike.
    /// * **Compare identifiers the way the engine will resolve them**, via
    ///   [`Self::identifier_comparison_key`], which folds case
    ///   *unconditionally*. An identifier emitted unquoted is case-folded
    ///   before it binds, so `T` and `t` written bare are one name. Keying that
    ///   on the quote style instead would be false in both directions — DuckDB
    ///   folds even a quoted identifier, and BigQuery folds a column name
    ///   despite the backticks — so the fold does not ask. The price is a
    ///   PostgreSQL build side whose `"T"` and `"t"` really are two relations:
    ///   that correlation binds correctly and is refused anyway, which
    ///   `refuses_case_distinct_quoted_relations` pins and spiceai/spiceai#13474
    ///   tracks. Do not reintroduce the quote-style heuristic to buy it back.
    /// * **Attribute an `Expr::Column` by side, and an
    ///   `Expr::OuterReferenceColumn` not at all.** The two follow opposite
    ///   rules, and collapsing either into the other is a defect in one
    ///   direction or the other:
    ///   * An `Expr::Column` belongs to one of the join's own inputs. In an
    ///     `on` pair the split says which: only the probe half is the
    ///     correlated reference, and a build half naming a build relation is an
    ///     ordinary local reference that binds inside on purpose — testing both
    ///     halves refuses every join whose build side shares a qualifier with
    ///     its probe, including the correct ones, which
    ///     `keeps_build_side_key_on_shared_relation` pins. `join.filter` has no
    ///     such split, so there a qualifier *both* sides answer to is what is
    ///     refused, which no reference to a distinct relation can be.
    ///   * An `Expr::OuterReferenceColumn` belongs to neither input — it is on
    ///     its way out of both. So the half it was written on says nothing, both
    ///     halves of every pair are asked, and *either* scope shadowing it is a
    ///     capture. Asking with the `Expr::Column` rule instead would let a
    ///     reference through whenever one side alone shadows it.
    ///
    ///   [`Self::references_captured_scope`] holds both rules; the caller
    ///   selects which references to ask about with [`ReferenceKind`].
    /// * **Ask what the body exposes, not only what it is called.** An
    ///   unqualified reference names no relation to collide with, so it is a
    ///   column name that decides where it binds. Comparing qualifiers alone
    ///   lets two sides that share no relation at all emit a correlation the
    ///   body captures.
    ///
    /// One gap is left to the qualifier rewrite tracked by spiceai/spiceai#12840:
    /// a relation reached through a `SubqueryAlias`, whose own name the emitted
    /// SQL replaces with the alias. The alias is what this compares, which is
    /// right for a reference written against it, but a correlated reference
    /// still qualified by the enclosed relation is a shape the rewrite has to
    /// requalify rather than refuse.
    ///
    /// It over-refuses in the other direction as well, tracked by
    /// spiceai/spiceai#13469: the walk collects relations the emitter will bury
    /// inside a derived table of its own, which the emitted SQL cannot address.
    /// That costs the pushdown on correct SQL, which is the safe way round for
    /// a guard whose other failure is wrong rows.
    ///
    /// A build or probe side whose emitted `FROM` the plan does not describe —
    /// [`Self::unreadable_part`] — is refused wholesale on the same
    /// trade. This runs before any of the body is built, so there is no emitted
    /// `FROM` to read instead; narrowing it is the trait change noted there.
    fn ensure_exists_correlation_not_shadowed(&self, join: &Join) -> Result<()> {
        let swapped = Self::swaps_join_inputs(join.join_type);
        let (probe_plan, build_plan) = if swapped {
            (&join.right, &join.left)
        } else {
            (&join.left, &join.right)
        };

        let build_scope = self.emitted_scope(build_plan)?;
        let mut captured = false;

        // The probe half of each pair, and every reference in it: that half is
        // the correlated one, so the build side answering to it is enough.
        for correlated in join
            .on
            .iter()
            .map(|(left, right)| if swapped { right } else { left })
        {
            if self.references_captured_scope(
                correlated,
                ReferenceKind::Every,
                &build_scope,
                None,
            )? {
                captured = true;
                break;
            }
        }

        // What the probe's own scope has to be asked about as well. Two sources,
        // for the same reason: a reference that cannot be attributed to one side
        // by where it was written.
        //
        // * `join.filter` is not split into halves at all, so an
        //   `Expr::Column` in it could have come from either input.
        // * Both halves of every `on` pair, for the references that reach past
        //   the join — the rule for those is on `ReferenceKind`. One gets into a
        //   pair at all whenever the expression also carries a local column,
        //   because `find_valid_equijoin_key_pair` decides ownership from
        //   `Expr::column_refs`, which collects only `Expr::Column`.
        //
        // Collected first so the probe scope is named only when something will
        // ask it. Most joins carry no filter and no outer reference in a key,
        // and naming a scope walks every column the side exposes.
        if !captured {
            let mut needs_probe_scope: Vec<(&Expr, ReferenceKind)> = Vec::new();
            if let Some(filter) = &join.filter {
                needs_probe_scope.push((filter, ReferenceKind::Every));
            }
            for half in join.on.iter().flat_map(|(left, right)| [left, right]) {
                if Self::carries_outer_reference(half)? {
                    needs_probe_scope.push((half, ReferenceKind::ReachingPastTheJoin));
                }
            }
            if !needs_probe_scope.is_empty() {
                let probe_scope = self.emitted_scope(probe_plan)?;
                for (expr, kind) in needs_probe_scope {
                    if self.references_captured_scope(
                        expr,
                        kind,
                        &build_scope,
                        Some(&probe_scope),
                    )? {
                        captured = true;
                        break;
                    }
                }
            }
        }

        if captured {
            return not_impl_err!(
                "Unparsing an EXISTS-style join is not supported when a FROM the emitted SQL introduces would capture the correlation: it answers to the correlated reference's relation qualifier, or exposes its column name when the reference carries none, or is a relation this unparser cannot read at all, so the reference binds there instead of in the query it was written against"
            );
        }

        // The mirror image, asked of the other half of each pair: a reference
        // meant for the inside of the body escaping outward.
        for build_half in join
            .on
            .iter()
            .map(|(left, right)| if swapped { left } else { right })
        {
            if !self.build_half_binds_inside(build_half, &build_scope, build_plan)? {
                return not_impl_err!(
                    "Unparsing an EXISTS-style join is not supported when a build-side join key names an output only the build side's projection binds: `SELECT 1` replaces that projection, so the key would bind outside the subquery instead of in the body it was written against"
                );
            }
        }
        Ok(())
    }

    /// Whether every column a build-half join key names still binds inside the
    /// emitted `EXISTS` body.
    ///
    /// [`Self::build_exists_subquery`] replaces the build side's projection with
    /// `SELECT 1`. A key that only that projection bound — an output qualified
    /// with a relation the build side does not scan, or named something the
    /// relation it is qualified with does not have — then has nothing left to
    /// bind to inside the body. It binds outward instead, to whatever answers
    /// to it: on the plan spiceai/spiceai#13493 reports, the outer query, so
    /// both halves of the pair name the outer row and the comparison is a
    /// tautology. A semi join then keeps every probe row and an anti join drops
    /// them all, in valid SQL the engine runs without complaint.
    ///
    /// [`Self::ensure_exists_correlation_not_shadowed`] deliberately tests only
    /// the correlated half of each pair — a build half naming a build relation
    /// binds inside on purpose — so this asks the opposite question of the other
    /// half, and only where the answer is provable from the plan:
    ///
    /// * a qualifier the emitted `FROM` does not introduce at all, by
    ///   [`Self::scope_answers`], which over-collects — so a doubtful qualifier
    ///   is kept, not refused;
    /// * a qualifier that names a scan or an alias in the build plan, none of
    ///   which has the column. A scan emitted bare answers to every column its
    ///   source has, and an alias to the columns of whichever relation the
    ///   emitter lands it on — see [`Self::schema_an_alias_answers_to`]. A name
    ///   in none of those was the projection's.
    ///
    /// An unqualified key is kept: the names the body answers to include the
    /// build side's own output names, which are exactly the ones `SELECT 1`
    /// erases, and telling those apart needs the emitted `FROM` rather than a
    /// reading of the plan (spiceai/spiceai#13469). So is a key under an
    /// unreadable scope, where nothing is provable.
    fn build_half_binds_inside(
        &self,
        build_half: &Expr,
        build_scope: &EmittedScope,
        build_plan: &LogicalPlan,
    ) -> Result<bool> {
        let EmittedScope::Readable { exposed, .. } = build_scope else {
            return Ok(true);
        };
        'columns: for column in build_half.column_refs() {
            let Some(relation) = column.relation.as_ref() else {
                continue;
            };
            if !self.scope_answers(build_scope, column)? {
                return Ok(false);
            }
            if let Some((alias, _)) = self.projected_exists_input(build_plan)?
                && self.emitted_qualifier_key(relation)
                    == vec![self.identifier_comparison_key(alias.alias.table())]
            {
                let name = self.emitted_column_key(&column.name)?;
                for field in alias.schema.fields() {
                    if self.emitted_column_key(field.name())? == name {
                        continue 'columns;
                    }
                }
                return Ok(false);
            }
            // The relation is introduced; whether it has the column is only
            // knowable where the emitted `FROM` presents the plan's own names.
            if exposed.is_none() {
                continue;
            }
            let qualifier = self.emitted_qualifier_key(relation);
            let mut found_relation = false;
            let mut has_column = false;
            let mut pending = vec![build_plan];
            while let Some(node) = pending.pop() {
                let schema = match node {
                    LogicalPlan::TableScan(scan) => {
                        let emitted = self.emitted_qualifier_key(&scan.table_name);
                        let bare = emitted.last().map(|bare| vec![bare.clone()]);
                        if emitted != qualifier && bare.as_ref() != Some(&qualifier) {
                            continue;
                        }
                        scan.source.schema()
                    }
                    // An alias replaces the names it encloses. What its
                    // derived table answers to depends on how the alias is
                    // emitted: pushed down onto a scan it wraps through
                    // projections and filters, the derived table exposes the
                    // scan's own columns and the projection's renames land in
                    // the select list above it — which `SELECT 1` replaces.
                    // Anything else keeps its projection inside the derived
                    // table, so the alias's schema is what it answers to.
                    LogicalPlan::SubqueryAlias(alias) => {
                        if qualifier
                            != vec![self.identifier_comparison_key(alias.alias.table())]
                        {
                            continue;
                        }
                        match Self::schema_an_alias_answers_to(alias) {
                            Some(schema) => schema,
                            None => continue,
                        }
                    }
                    _ => {
                        pending.extend(node.inputs());
                        continue;
                    }
                };
                found_relation = true;
                let mut columns = HashSet::new();
                self.expose_columns(&mut columns, &schema)?;
                has_column |= columns.contains(&self.emitted_column_key(&column.name)?);
            }
            if found_relation && !has_column {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The schema of the relation that answers to `alias` once emitted, or
    /// `None` where the emitter's choice cannot be read from the plan.
    ///
    /// An alias is emitted one of three ways, and each answers to different
    /// columns:
    ///
    /// * around a derived table, for an input that builds `SELECT` clauses of
    ///   its own — the derived table keeps the input's projection, so the
    ///   alias's schema is what it answers to;
    /// * pushed down onto a scan the input wraps through projections and
    ///   filters — the derived table exposes the scan's own columns, and the
    ///   projection's renames land in the select list above it, which
    ///   `SELECT 1` replaces;
    /// * in place, on the primary relation of an inline join — SQL has no
    ///   syntax for naming a join, so `relation.alias` renames the first
    ///   relation the walk puts in the `FROM` and leaves the rest named as
    ///   they were. The alias's schema, which [`SubqueryAlias`] requalifies
    ///   over every output of the join, over-promises: a column of a relation
    ///   beside the renamed one is not one the alias answers to.
    ///
    /// [`SubqueryAlias`]: datafusion_expr::SubqueryAlias
    fn schema_an_alias_answers_to(alias: &SubqueryAlias) -> Option<SchemaRef> {
        if Self::requires_derived_subquery(&alias.input) {
            return Some(Arc::clone(alias.schema.inner()));
        }
        if let Some(scan) = Self::scan_an_alias_is_pushed_onto(alias) {
            return Some(scan.source.schema());
        }
        if !Self::alias_input_holds_a_join(&alias.input) {
            return Some(Arc::clone(alias.schema.inner()));
        }
        // The primary relation: the join walk emits the probe side of an
        // EXISTS-style join first, and the left input of every other join.
        let mut node = alias.input.as_ref();
        loop {
            match node {
                LogicalPlan::Join(join) => {
                    node = if Self::swaps_join_inputs(join.join_type) {
                        join.right.as_ref()
                    } else {
                        join.left.as_ref()
                    };
                }
                LogicalPlan::Filter(filter) => node = filter.input.as_ref(),
                // The alias arm takes the select list before it walks the
                // join, so a projection met on the way is emitted as a derived
                // table of its own, and it is that table the alias renames.
                LogicalPlan::Projection(projection) => {
                    return Some(Arc::clone(projection.schema.inner()));
                }
                LogicalPlan::TableScan(scan) => return Some(scan.source.schema()),
                LogicalPlan::SubqueryAlias(inner) => {
                    return Self::schema_an_alias_answers_to(inner);
                }
                _ => return None,
            }
        }
    }

    /// The scan [`Self::unparse_table_scan_pushdown`] will push `alias` down
    /// onto, if it will push it down at all.
    ///
    /// The conditions are that arm's, read the same way: the alias wraps a
    /// scan through projections and filters only, the scan carries a pushdown
    /// of its own (a projection, filters or a fetch) — a bare scan is left as
    /// it is and the projection above it becomes the derived table's own — and
    /// no filter on the way carries a subquery, which the pushdown declines to
    /// rebase. Anything else leaves the alias emitted around its input as
    /// written.
    fn scan_an_alias_is_pushed_onto(alias: &SubqueryAlias) -> Option<&TableScan> {
        let mut wrapped = alias.input.as_ref();
        loop {
            match wrapped {
                LogicalPlan::Projection(projection) => {
                    wrapped = projection.input.as_ref();
                }
                LogicalPlan::Filter(filter) => {
                    if filter
                        .predicate
                        .exists(|expr| Ok(Self::subquery_of(expr).is_some()))
                        .unwrap_or(true)
                    {
                        return None;
                    }
                    wrapped = filter.input.as_ref();
                }
                LogicalPlan::TableScan(scan) => {
                    return Self::is_scan_with_pushdown(scan).then_some(scan);
                }
                _ => return None,
            }
        }
    }

    /// The name a scope around the `EXISTS` build side has to answer to, so the
    /// correlated predicates still resolve against it.
    ///
    /// The name has to come from the predicates rather than from the build
    /// side's schema: a set operation's output carries no qualifier while the
    /// join keys naming it still do, so the schema would have this scope
    /// answer to a name nothing references.
    ///
    /// * One relation — the scope takes its name and every reference resolves.
    /// * No qualifier at all — the correlation is by unqualified columns, which
    ///   resolve against the only relation in scope whatever it is called. It
    ///   still needs *a* name, since most dialects reject an unaliased derived
    ///   table.
    ///
    /// Every other shape is refused, because a scope this function cannot name
    /// is a bound this unparser cannot place — and leaving the bound beside the
    /// correlation emits SQL that *binds and runs* while answering from rows
    /// outside the bound. A wrong answer that executes is worse than one that
    /// does not, so these cost the pushdown instead — the trade
    /// `derive_row_limited_scope` makes for the limit it scopes.
    ///
    /// Refusing is not the same as repairing. Each shape below is emitted
    /// correctly only once the correlation's own qualifiers are rewritten to the
    /// scope the derived table introduces, which is a pass over the correlation
    /// expressions rather than a choice of name — tracked by spiceai/spiceai#12840.
    /// Whoever implements it should expect these refusals to become scopes.
    fn exists_scope_name(&self, join: &Join) -> Result<String> {
        // Which input is correlated against, and therefore which half of each
        // `on` pair names the side being scoped, follows the same swap the join
        // arm applies before it builds this subquery.
        let swapped = Self::swaps_join_inputs(join.join_type);
        let probe_plan = if swapped { &join.right } else { &join.left };

        // Match on the probe side's *qualifiers* rather than its columns: a
        // correlated reference can name a probe-side column the probe's own
        // projection dropped, and testing for the column would then read that
        // reference as a build-side name.
        let probe_relations: Vec<&TableReference> = probe_plan
            .schema()
            .iter()
            .filter_map(|(relation, _)| relation)
            .collect();
        let mut relations: Vec<TableReference> = Vec::new();
        let mut names_a_probe_relation = false;
        let mut collect = |expr: &Expr| {
            for column in expr.column_refs() {
                let Some(relation) = &column.relation else {
                    continue;
                };
                if probe_relations.contains(&relation) {
                    names_a_probe_relation = true;
                } else if !relations.contains(relation) {
                    relations.push(relation.clone());
                }
            }
        };
        for (left, right) in &join.on {
            collect(if swapped { left } else { right });
        }
        if let Some(filter) = &join.filter {
            collect(filter);
        }

        match relations.as_slice() {
            // Nothing to preserve, so any name will do — but only once the
            // correlation has been shown to name nothing.
            [] if !names_a_probe_relation => Ok(DERIVED_LIMIT_ALIAS.to_string()),
            // A qualifier the probe side also answers to can be a build-side
            // reference on a self-join, where naming the scope anything else
            // rebinds it to the probe.
            //
            // Where the build side answers to that qualifier too — the self-join
            // proper — `ensure_exists_correlation_not_shadowed` has already
            // refused the plan, bound or not. What reaches here is the residue:
            // a correlation qualified only by a probe relation the build side
            // does not share, so nothing is captured, but there is also no
            // build-side name for the scope to keep bound. Renaming it would
            // rebind the reference to the probe, so this refuses instead.
            [] => {
                not_impl_err!(
                    "Unparsing a row bound on an EXISTS-style join's build side is not supported when the correlation's only qualifier is one the probe side also answers to"
                )
            }
            // A derived table's alias is a single identifier, so only the last
            // component of a qualified name survives it, while a dialect that
            // spells columns in full still writes every component in the
            // correlated predicate — leaving it qualified by a relation that is
            // no longer in scope.
            [relation]
                if self.dialect.full_qualified_col() && relation.to_vec().len() > 1 =>
            {
                not_impl_err!(
                    "Unparsing a row bound on an EXISTS-style join's build side is not supported for a qualified table name on a dialect that spells columns in full"
                )
            }
            [relation] => Ok(relation.table().to_string()),
            // The build side is itself a join and the correlation names more
            // than one of its inputs. A single scope can expose only one of
            // those names, so there is no name that keeps every reference
            // bound to the relation it came from.
            _ => {
                not_impl_err!(
                    "Unparsing a row bound on an EXISTS-style join's build side is not supported when the correlation names more than one of the build side's inputs"
                )
            }
        }
    }

    /// AND-folds `predicate` into a join's `ON` clause.
    ///
    /// Returns the constraint together with the predicate it could not take:
    /// `USING` and `NATURAL` joins have nowhere to put one.
    fn and_into_join_constraint(
        constraint: ast::JoinConstraint,
        predicate: Option<ast::Expr>,
    ) -> (ast::JoinConstraint, Option<ast::Expr>) {
        let Some(predicate) = predicate else {
            return (constraint, None);
        };

        match constraint {
            ast::JoinConstraint::On(existing) => (
                ast::JoinConstraint::On(super::precedence::binary(
                    existing,
                    ast::BinaryOperator::And,
                    predicate,
                )),
                None,
            ),
            ast::JoinConstraint::None => (ast::JoinConstraint::On(predicate), None),
            constraint @ (ast::JoinConstraint::Using(_)
            | ast::JoinConstraint::Natural) => (constraint, Some(predicate)),
        }
    }

    /// Decides where the table-scan filters extracted from a join's two inputs
    /// belong in the unparsed SQL: in the `JOIN ON` clause or in `WHERE`.
    ///
    /// The answer depends on the join type *and* on which input the filter came
    /// from — a filter on a preserved side means something different in `ON`
    /// than in `WHERE`. Filters routed to `ON` are AND-folded onto the join's
    /// own filter.
    ///
    /// `enclosed_by_full_join` says the enclosing `WHERE` belongs to a
    /// `FULL JOIN` this join is an input of, so nothing may move there.
    ///
    /// Returns `(on_filter, where_filters)`.
    fn split_join_on_and_where_filters(
        join_type: JoinType,
        join_filter: Option<&Expr>,
        left_scan_filters: Vec<Expr>,
        right_scan_filters: Vec<Expr>,
        enclosed_by_full_join: bool,
    ) -> (Option<Expr>, Vec<Expr>) {
        // Which clause preserves a filter's meaning depends on the side it came
        // from:
        //
        // * Inner — ON and WHERE are equivalent, so both sides go to WHERE
        //   (some dialects reject subqueries inside JOIN ON).
        // * Left/Right — the preserved side keeps every row whatever ON says,
        //   so folding its filter into ON would filter nothing at all; it has
        //   to go to WHERE. The non-preserved side is the mirror image: WHERE
        //   would discard the null-extended rows and silently turn the outer
        //   join into an inner join, so its filter has to stay in ON.
        // * Full — both sides are preserved, so neither clause preserves either
        //   side's filter; only a derived table does. The caller isolates a
        //   `FULL JOIN`'s filtered side in one before reaching this function,
        //   so `left_scan_filters`/`right_scan_filters` are always empty here.
        //   The same holds for every join below a `FULL JOIN`'s input: its
        //   `WHERE` is the `FULL JOIN`'s, so the caller has already isolated
        //   its scans' filters too, and its own `ON` stays whole — an inner
        //   join's `ON` and `WHERE` are equivalent only within the scope that
        //   holds both.
        // A subquery inside `ON` is refused outright by some dialects. Where `ON`
        // and `WHERE` are equivalent the conjunct carrying it can move; where they
        // are not — an outer join preserves rows that `WHERE` would then discard —
        // it has to stay, and the dialect's own limit applies.
        let (join_filter, subquery_filters) = match join_type {
            JoinType::Inner if !enclosed_by_full_join => {
                let (kept, moved) = partition_subquery_filters(
                    join_filter
                        .into_iter()
                        .flat_map(split_conjunction)
                        .cloned()
                        .collect(),
                );
                let kept = kept.into_iter().reduce(|acc, filter| {
                    Expr::BinaryExpr(BinaryExpr {
                        left: Box::new(acc),
                        op: Operator::And,
                        right: Box::new(filter),
                    })
                });
                (kept, moved)
            }
            _ => (join_filter.cloned(), vec![]),
        };
        let join_filter = &join_filter;

        let (on_scan_filters, where_scan_filters) = match join_type {
            JoinType::Inner => (
                vec![],
                left_scan_filters
                    .into_iter()
                    .chain(right_scan_filters)
                    .collect(),
            ),
            JoinType::Left => (right_scan_filters, left_scan_filters),
            JoinType::Right => (left_scan_filters, right_scan_filters),
            // Semi/anti/mark joins do not reach this function: their filters
            // are routed by the EXISTS branch of `select_to_sql_recursively`.
            JoinType::Full
            | JoinType::LeftSemi
            | JoinType::RightSemi
            | JoinType::LeftAnti
            | JoinType::RightAnti
            | JoinType::LeftMark
            | JoinType::RightMark => (
                left_scan_filters
                    .into_iter()
                    .chain(right_scan_filters)
                    .collect(),
                vec![],
            ),
        };

        let where_scan_filters: Vec<Expr> = where_scan_filters
            .into_iter()
            .chain(subquery_filters)
            .collect();

        if on_scan_filters.is_empty() {
            return (join_filter.clone(), where_scan_filters);
        }

        let combined = on_scan_filters.into_iter().reduce(|acc, filter| {
            Expr::BinaryExpr(BinaryExpr {
                left: Box::new(acc),
                op: Operator::And,
                right: Box::new(filter),
            })
        });

        let on_filter = match (join_filter, combined) {
            (Some(jf), Some(c)) => Some(Expr::BinaryExpr(BinaryExpr {
                left: Box::new(jf.clone()),
                op: Operator::And,
                right: Box::new(c),
            })),
            (Some(jf), None) => Some(jf.clone()),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        };

        (on_filter, where_scan_filters)
    }
}

impl From<BuilderError> for DataFusionError {
    fn from(e: BuilderError) -> Self {
        DataFusionError::External(Box::new(e))
    }
}

/// What an `EXISTS` body's emitted `FROM` will answer to.
///
/// A reference inside the body binds to the innermost scope that answers to it,
/// and it can be addressed two ways, so both are collected:
///
/// * `qualifiers` — the relation names the `FROM` introduces, spelled the way
///   this dialect will spell a column's qualifier.
/// * `exposed` — the column names the body can answer to, which is more than
///   the emitted relations expose: a rename names a column something no relation
///   has. An unqualified reference carries no relation to compare, so a name
///   being found here is the only thing that decides whether the body captures
///   it.
///
/// Both of those answer *whether the body could capture a reference*, and are
/// over-collected on purpose, because there the doubtful case has to refuse. A
/// scope is also asked the opposite question — whether a reference has *arrived*
/// — which cannot be answered from an over-collected list at all, so
/// `addressable` is collected separately and under the opposite rule.
///
/// All three are held in the form [`Unparser::identifier_comparison_key`] gives,
/// put there once by [`Unparser::emitted_scope`] rather than derived again at
/// each comparison. That is what keeps the normalization from being forgotten:
/// the plan's own *spelling* is not in the variant, so a comparison site has
/// nothing to compare wrongly.
#[derive(Debug)]
enum EmittedScope {
    Readable {
        qualifiers: Vec<Vec<String>>,
        /// The relations the emitted `FROM` at this level can actually name, each
        /// as its own path rather than as the qualifier this dialect will spell
        /// for it — see [`Unparser::addressable_relations`] for why this is not
        /// the same list as `qualifiers`, and why only one of the two questions
        /// asked of a scope may consult it.
        addressable: Vec<Vec<String>>,
        /// The column names an unqualified reference can collide with, or
        /// `None` when the emitted `FROM` presents names the plan does not hold
        /// — see [`UnreadablePart::ColumnNames`]. `None` rather than an empty set,
        /// so that every read has to say what it does when the list is not
        /// knowable instead of treating it as knowably empty.
        exposed: Option<HashSet<String>>,
    },
    /// The emitted `FROM` holds a relation the plan does not describe, so
    /// nothing was learned by looking — see
    /// [`UnreadablePart::Relation`].
    ///
    /// This carries no lists rather than empty or unread ones. A scope that
    /// answers to every reference is only safe while nothing reads *past* that
    /// answer, and the one enforcement that cannot be forgotten is for the
    /// names not to be there: the next reader of a scope — the qualifier
    /// rewrite spiceai/spiceai#12840 is waiting for, or any narrowing of this
    /// guard — then cannot consult a name list without first saying what it
    /// does when there is none.
    Unreadable,
}

/// What becomes of a nested subquery's outer reference on its way out to a join
/// whose `EXISTS`-style body is being emitted.
///
/// The three are distinct because "which scope resolves this reference" and
/// "which scope was it sent to" are different questions, and a two-valued answer
/// has to fold one into the other — either refusing references that bind
/// correctly, or emitting captures unexamined.
#[derive(Clone, Copy, Debug)]
enum OutwardReference {
    /// A body between the reference and the join emits a `FROM` that can address
    /// the very relation the reference names, so the reference resolves there, as
    /// the plan intends, and this join never sees it.
    BindsToAnEnclosingBody,
    /// A body between the two answers to the reference without that being where
    /// the plan sent it, so the reference resolves there instead. Either the body
    /// names a different relation this dialect spells the same way, or it holds
    /// the right one behind a derived table of the emitter's own and so cannot
    /// address it. The capture is decided whatever the join goes on to emit.
    CapturedByAnEnclosingBody,
    /// Nothing between the two answers to the reference, so it reaches the join
    /// and the scopes the join emits decide it.
    ReachesTheJoin,
}

/// What a node's emitted relation keeps [`Unparser::emitted_scope`] from
/// knowing.
///
/// Ordered by how much is lost: `Relation` subsumes `ColumnNames`, which is why
/// [`Unparser::introduces_unreadable`] stops at the first `Relation` it finds.
///
/// Named for the *part* rather than the state, because the two do not line up:
/// `Relation` yields [`EmittedScope::Unreadable`], while `ColumnNames` yields a
/// `Readable` scope whose column list is simply not knowable.
#[derive(Clone, Copy, Debug)]
enum UnreadablePart {
    /// Its name and its columns both, so nothing collected about the side is
    /// worth having.
    Relation,
    /// Only its column names: the relation is named where the walk can see it,
    /// so a qualified reference stays decidable, but it presents columns the
    /// plan does not hold.
    ColumnNames,
}

/// Which of an expression's column references a capture check is being asked
/// about.
///
/// The two kinds follow opposite rules — see
/// [`Unparser::ensure_exists_correlation_not_shadowed`] — so an expression that
/// carries both is asked twice, once under each, rather than once under
/// whichever rule happens to be looser.
#[derive(Clone, Copy, Debug)]
enum ReferenceKind {
    /// Every reference the expression carries.
    Every,
    /// Only [`Expr::OuterReferenceColumn`], which belongs to neither of the
    /// join's inputs and so cannot be attributed by the side it was written on.
    ReachingPastTheJoin,
}

/// The type of the input to the UNNEST table factor.
#[derive(Debug)]
enum UnnestInputType {
    /// The input is a column reference. It will be presented like `outer_ref(column_name)`.
    OuterReference,
    /// The input is a scalar value. It will be presented like a scalar array or struct.
    Scalar,
}

/// The predicate one equi-join key pair stands for. A join that matches NULL
/// keys — such as the semi and anti joins `INTERSECT` and `EXCEPT` plan to —
/// needs `IS NOT DISTINCT FROM`, since `=` is never true on NULL.
fn join_key_match(left: &Expr, right: &Expr, null_equality: NullEquality) -> Expr {
    match null_equality {
        NullEquality::NullEqualsNothing => left.clone().eq(right.clone()),
        NullEquality::NullEqualsNull => Expr::BinaryExpr(BinaryExpr::new(
            Box::new(left.clone()),
            Operator::IsNotDistinctFrom,
            Box::new(right.clone()),
        )),
    }
}

/// True unless `left = right` is FALSE: a row that compares as NULL keeps `NOT IN`
/// from being true, as a match does.
fn not_in_key_match(left: &Expr, right: &Expr) -> Expr {
    left.clone()
        .eq(right.clone())
        .or(left.clone().is_null())
        .or(right.clone().is_null())
}

/// How many columns of the enclosing query [`Unparser::build_exists_subquery`] writes for
/// `join`.
pub(super) fn exists_outer_references(join: &Join) -> Result<usize> {
    let swapped = match join.join_type {
        JoinType::LeftSemi | JoinType::LeftAnti | JoinType::LeftMark => false,
        JoinType::RightSemi | JoinType::RightAnti | JoinType::RightMark => true,
        _ => return Ok(0),
    };
    let probe = if swapped { &join.right } else { &join.left };
    let columns = |expr: &Expr, is_probe: &dyn Fn(&Column) -> bool| {
        let mut count = 0;
        expr.apply(|e| {
            if let Expr::Column(column) = e
                && is_probe(column)
            {
                count += 1;
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok::<_, DataFusionError>(count)
    };
    let value_keys = join.null_aware_value_key_count()?;
    let mut count = 0;
    for (i, key) in join.on.iter().enumerate() {
        let (value, _) = Unparser::probe_and_build_keys(join, key);
        // `IN` compares its value outside the subquery, `not_in_key_match` reads it twice.
        let written = match value_keys {
            1 if i == 0 => 0,
            keys if i < keys => 2,
            _ => 1,
        };
        count += written * columns(value, &|_| true)?;
    }
    if let Some(filter) = &join.filter {
        count += columns(filter, &|column| probe.schema().has_column(column))?;
    }
    Ok(count)
}

/// How many relations of each name `plan` introduces, keyed by `key`: its scans
/// and subquery aliases, through every subquery.
fn relation_name_counts(
    plan: &LogicalPlan,
    full_paths: bool,
    key: impl Fn(&str) -> String,
) -> Result<HashMap<String, usize>> {
    let mut counts = HashMap::new();
    // Relations an alias hides are counted too: telling which of them a `FROM`
    // can see takes the scopes the emitted SQL ends up with, and counting them
    // costs only a name the derived table could have taken.
    plan.apply_with_subqueries(|node| {
        let reference = match node {
            LogicalPlan::TableScan(scan) => Some(&scan.table_name),
            LogicalPlan::SubqueryAlias(alias) => Some(&alias.alias),
            _ => None,
        };
        if let Some(reference) = reference {
            for name in written_name_parts(reference, full_paths) {
                *counts.entry(key(name)).or_insert(0) += 1;
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(counts)
}

/// The names a column qualified by `reference` is written with: its table, or,
/// where the dialect writes full paths, its catalog and schema too. A derived
/// table named like any of them could read such a column: `t.s.a`, column `a`
/// of relation `t.s`, is also field `a` of column `s` of a relation `t`.
fn written_name_parts(reference: &TableReference, full_paths: bool) -> Vec<&str> {
    if !full_paths {
        return vec![reference.table()];
    }
    match reference {
        TableReference::Bare { table } => vec![table],
        TableReference::Partial { schema, table } => vec![schema, table],
        TableReference::Full {
            catalog,
            schema,
            table,
        } => vec![catalog, schema, table],
    }
}
