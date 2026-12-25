// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Finds the functions that make the array of an `x = ANY (array)`.
//!
//! An engine can return another array for the same function, with a NULL more or less, and
//! `NOT (x = ANY (array))` then keeps other rows. The comparison is refused unless
//! [`Dialect::array_function_is_equivalent`] knows each function the array is made with,
//! and each one that decides which rows the array comes from.
//!
//! This sees a comparison only while the plan has one. The optimizer simplifies
//! `x = ANY (ARRAY[f(a)])` to `x = f(a)`, and then `f` is written as in any other query. An
//! engine that pushes queries down has to know itself which functions it can push down.
//!
//! [`Dialect::array_function_is_equivalent`]: super::dialect::Dialect::array_function_is_equivalent

use std::cell::OnceCell;
use std::collections::HashSet;
use std::fmt::Display;

use arrow::datatypes::DataType;
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_common::{Column, DFSchema, DataFusionError, Result, ScalarValue};
use datafusion_expr::expr::{
    AggregateFunction, Between, BinaryExpr, Cast, Exists, HigherOrderFunction,
    InSubquery, ScalarFunction, SetComparison, Sort, TryCast,
};
use datafusion_expr::utils::merge_schema;
use datafusion_expr::{
    Distinct, Expr, ExprSchemable, JoinType, LogicalPlan, Operator, Subquery,
};

use super::Unparser;

/// How each refusal of an `= ANY` or `<> ALL` over an array starts. Do not change it:
/// `datafusion-table-providers` looks for this text and then evaluates the plan in
/// DataFusion. With another text the query fails there. What follows it can change.
const REFUSAL: &str = "= ANY or <> ALL over an array";

/// The error for a comparison over an array, or a function of arrays, that the SQL for this
/// engine would evaluate differently or cannot have. `rest` continues the sentence. This is
/// the only way to make one.
///
/// A node that has no SQL on its own, like an `Unnest`, has another error: a caller that asks
/// about each node of a plan goes on to the node above, which can have SQL.
pub(super) fn array_refusal(rest: impl Display) -> DataFusionError {
    DataFusionError::NotImplemented(format!("{REFUSAL}{rest}"))
}

fn is_refusal(error: &DataFusionError) -> bool {
    matches!(error.find_root(), DataFusionError::NotImplemented(text) if text.starts_with(REFUSAL))
}

/// The error for a `plan` that has no SQL because of `error`: the refusal of another part of
/// it, if there is one. A caller that evaluates refused plans in DataFusion then does so for
/// this one, whichever part was written first.
pub(super) fn refusal_beside(
    unparser: &Unparser,
    plan: &LogicalPlan,
    error: DataFusionError,
) -> DataFusionError {
    if is_refusal(&error) {
        return error;
    }
    let unparser = unparser.with_own_render_state();
    crate::stack::maybe_grow(|| refusal_in_plan(&unparser, plan).unwrap_or(error))
}

/// [`refusal_beside`] for an expression without a plan.
pub(super) fn refusal_beside_expr(
    unparser: &Unparser,
    expr: &Expr,
    error: DataFusionError,
) -> DataFusionError {
    if is_refusal(&error) {
        return error;
    }
    refusal_in_expr(&unparser.with_own_render_state(), expr).unwrap_or(error)
}

/// The refusal of `plan`, or of a part of it when `plan` has no SQL for another reason.
fn refusal_of_plan(unparser: &Unparser, plan: &LogicalPlan) -> Option<DataFusionError> {
    let error = unparser.plan_to_sql(plan).err()?;
    if is_refusal(&error) {
        return Some(error);
    }
    crate::stack::maybe_grow(|| refusal_in_plan(unparser, plan))
}

fn refusal_in_plan(unparser: &Unparser, plan: &LogicalPlan) -> Option<DataFusionError> {
    let mut refusal = None;
    let walked = plan.apply_expressions(|expr| {
        refusal = refusal_in_expr(unparser, expr);
        Ok(stop_if(refusal.is_some()))
    });
    if let LogicalPlan::Unnest(unnest) = plan
        && let LogicalPlan::Projection(p) = unnest.input.as_ref()
    {
        let mut arrays = unnest.list_type_columns.iter().map(|(i, _)| &p.expr[*i]);
        if arrays.any(is_null_array) {
            refusal = refusal.or_else(|| refused(unparser.array_to_sql(vec![])));
        }
    }
    let mut inputs = plan.inputs().into_iter();
    refusal
        .or_else(|| refused(walked))
        .or_else(|| inputs.find_map(|input| refusal_of_plan(unparser, input)))
}

fn refusal_in_expr(unparser: &Unparser, expr: &Expr) -> Option<DataFusionError> {
    let mut refusal = None;
    let walked = expr.apply(|e| {
        refusal = match e {
            Expr::ScalarFunction(f) if is_array_function(f) => {
                refused(unparser.with_own_render_state().render_expr_to_sql(e))
            }
            _ if holds_empty_array(e)? => refused(unparser.array_to_sql(vec![])),
            _ => subquery_of(e)
                .and_then(|subquery| refusal_of_plan(unparser, &subquery.subquery)),
        };
        Ok(stop_if(refusal.is_some()))
    });
    refusal.or_else(|| refused(walked))
}

fn refused<T>(result: Result<T>) -> Option<DataFusionError> {
    result.err().filter(is_refusal)
}

fn stop_if(is_found: bool) -> TreeNodeRecursion {
    if is_found {
        TreeNodeRecursion::Stop
    } else {
        TreeNodeRecursion::Continue
    }
}

/// Whether writing `expr` can end in a refusal.
fn can_be_refused(expr: &Expr) -> bool {
    match expr {
        Expr::ScalarFunction(f) => is_array_function(f) || f.func.name() == "make_array",
        Expr::Literal(value, _) => value.data_type().is_list(),
        _ => false,
    }
}

/// The functions that a dialect refuses when it writes them, for some arguments.
fn is_array_function(function: &ScalarFunction) -> bool {
    matches!(
        function.func.name(),
        "array_eq_any" | "array_has" | "array_length" | "generate_series"
    )
}

/// Whether `expr` alone is written with a `[]`.
fn holds_empty_array(expr: &Expr) -> Result<bool> {
    match expr {
        Expr::ScalarFunction(f) => Ok(f.func.name() == "make_array" && f.args.is_empty()),
        Expr::Literal(value, _) => holds_empty_list(value),
        // See `Unparser::unnest_array_to_sql`.
        Expr::Unnest(unnest) => Ok(is_null_array(&unnest.expr)),
        _ => Ok(false),
    }
}

fn is_null_array(expr: &Expr) -> bool {
    match expr {
        Expr::Literal(value, _) => value.is_null() && value.data_type().is_list(),
        Expr::Alias(alias) => is_null_array(&alias.expr),
        _ => false,
    }
}

/// Whether `value` is an empty list, or a list that has one.
fn holds_empty_list(value: &ScalarValue) -> Result<bool> {
    let list = match value {
        ScalarValue::List(list) => list.values(),
        ScalarValue::LargeList(list) => list.values(),
        ScalarValue::FixedSizeList(list) => list.values(),
        ScalarValue::ListView(list) => list.values(),
        ScalarValue::LargeListView(list) => list.values(),
        _ => return Ok(false),
    };
    if value.is_null() || list.is_empty() {
        return Ok(!value.is_null());
    }
    if !list.data_type().is_list() {
        return Ok(false);
    }
    for i in 0..list.len() {
        if holds_empty_list(&ScalarValue::try_from_array(list, i)?)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The node that an expression belongs to, and the nodes around the subquery it is in.
struct Scope<'a> {
    node: &'a LogicalPlan,
    outer: Option<&'a Scope<'a>>,
    schema: OnceCell<DFSchema>,
}

impl<'a> Scope<'a> {
    fn new(node: &'a LogicalPlan, outer: Option<&'a Scope<'a>>) -> Self {
        Self {
            node,
            outer,
            schema: OnceCell::new(),
        }
    }

    /// The scope around an input of this node. The right input of a join can be `LATERAL`,
    /// and reads the columns of the left one.
    fn around_input(&'a self, input: usize) -> Option<&'a Scope<'a>> {
        if input > 0 && matches!(self.node, LogicalPlan::Join(_)) {
            Some(self)
        } else {
            self.outer
        }
    }

    /// Whether a column of a subquery that the first input of this node has can be a column
    /// of another relation: the right input of a join that is not marked as `LATERAL` can be
    /// a derived table, which does not see the left one.
    fn is_uncertain(&self) -> bool {
        let LogicalPlan::Join(join) = self.node else {
            return false;
        };
        let mut right = &join.right;
        while let LogicalPlan::SubqueryAlias(alias) = right.as_ref() {
            right = &alias.input;
        }
        !matches!(right.as_ref(), LogicalPlan::Subquery(_))
    }

    fn schema(&self) -> Result<&DFSchema> {
        if let Some(schema) = self.schema.get() {
            return Ok(schema);
        }
        let schema = match self.node {
            LogicalPlan::TableScan(scan) => DFSchema::try_from_qualified_schema(
                scan.table_name.clone(),
                &scan.source.schema(),
            )?,
            node => merge_schema(&node.inputs()),
        };
        Ok(self.schema.get_or_init(|| schema))
    }
}

/// What [`check_plan`] found in a plan that it does not refuse.
pub(super) struct Found {
    /// Whether there is an `x = ANY (array)`.
    pub(super) has_comparison: bool,
    /// Whether the plan is a part of a subquery, and reads a column of the query around it.
    /// Its SQL has a meaning only there. Known for SQL that DataFusion reads.
    pub(super) is_correlated: bool,
    /// Whether there is anything that can be refused when it is written.
    pub(super) can_be_refused: bool,
}

/// Refuses each `x = ANY (array)` of `plan` whose array the engine can make differently.
pub(super) fn check_plan(unparser: &Unparser, plan: &LogicalPlan) -> Result<Found> {
    let mut origins = Origins::new(unparser, Some(plan));
    origins.find_in_plan(plan, None)?;
    Ok(origins.found)
}

/// [`check_plan`] for an expression without a plan. Its columns count as columns of a table.
pub(super) fn check_expr(unparser: &Unparser, expr: &Expr) -> Result<()> {
    let mut origins = Origins::new(unparser, None);
    origins.find_in_expr(expr, None)
}

struct Origins<'u> {
    unparser: &'u Unparser<'u>,
    root: Option<&'u LogicalPlan>,
    /// Outputs that were followed, by the address of the node and the index. A column can be
    /// read many times.
    followed: HashSet<(usize, usize)>,
    /// Nodes whose rows were checked, by address.
    rows: HashSet<usize>,
    /// Nodes with every expression checked, by address. A column that is not found leads
    /// back to a node around it.
    all: HashSet<usize>,
    found: Found,
    /// How many scopes were searched for a column of a query around a subquery.
    #[cfg(test)]
    searched: usize,
}

impl<'u> Origins<'u> {
    fn new(unparser: &'u Unparser<'u>, root: Option<&'u LogicalPlan>) -> Self {
        Self {
            unparser,
            root,
            followed: HashSet::new(),
            rows: HashSet::new(),
            all: HashSet::new(),
            found: Found {
                has_comparison: false,
                is_correlated: false,
                can_be_refused: false,
            },
            #[cfg(test)]
            searched: 0,
        }
    }

    fn find_in_plan(
        &mut self,
        plan: &LogicalPlan,
        outer: Option<&Scope<'_>>,
    ) -> Result<()> {
        crate::stack::maybe_grow(|| {
            let scope = Scope::new(plan, outer);
            plan.apply_expressions(|expr| {
                self.find_in_expr(expr, Some(&scope))?;
                Ok(TreeNodeRecursion::Continue)
            })?;
            for (i, input) in plan.inputs().into_iter().enumerate() {
                self.find_in_plan(input, scope.around_input(i))?;
            }
            Ok(())
        })
    }

    fn find_in_expr(&mut self, expr: &Expr, scope: Option<&Scope<'_>>) -> Result<()> {
        expr.apply(|e| {
            self.found.can_be_refused |= can_be_refused(e);
            if let Expr::ScalarFunction(ScalarFunction { func, args }) = e
                && func.name() == "array_eq_any"
                && let Some(array) = args.first()
            {
                self.found.has_comparison = true;
                let dialect = self.unparser.dialect;
                if !dialect.array_function_is_equivalent(func.name(), args) {
                    return Err(array_refusal(
                        ", which this engine is not known to have",
                    ));
                }
                if !dialect.is_datafusion() {
                    self.check_nesting(array, scope)?;
                    self.check(array, scope)?;
                }
            }
            if let Expr::OuterReferenceColumn(_, column) = e
                && self.unparser.dialect.is_datafusion()
                && !is_in_scope(column, scope.and_then(|s| s.outer))?
            {
                self.found.is_correlated = true;
            }
            if let Some(subquery) = subquery_of(e) {
                self.find_in_plan(&subquery.subquery, scope)?;
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(())
    }

    /// Checks every function in `expr`, and in the expressions its columns come from.
    fn check(&mut self, expr: &Expr, scope: Option<&Scope<'_>>) -> Result<()> {
        crate::stack::maybe_grow(|| {
            expr.apply(|e| {
                match e {
                    Expr::Column(column) => self.follow(column, scope)?,
                    Expr::OuterReferenceColumn(_, column) => {
                        self.follow_outer(column, scope.and_then(|s| s.outer))?
                    }
                    Expr::ScalarSubquery(subquery) => {
                        self.check_output(&subquery.subquery, 0, scope)?
                    }
                    _ => {
                        if let Some(subquery) = subquery_of(e) {
                            self.check_all(&subquery.subquery, scope)?;
                        }
                        self.check_function(e, scope)?;
                    }
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
            Ok(())
        })
    }

    fn check_nesting(&self, array: &Expr, scope: Option<&Scope<'_>>) -> Result<()> {
        let is_nested = |t: DataType| match t {
            DataType::List(f)
            | DataType::LargeList(f)
            | DataType::FixedSizeList(f, _)
            | DataType::ListView(f)
            | DataType::LargeListView(f) => has_array(f.data_type()),
            _ => false,
        };
        if !self.unparser.dialect.supports_any_over_nested_arrays()
            && self.data_type(array, scope)?.is_some_and(is_nested)
        {
            return Err(array_refusal(" of arrays"));
        }
        Ok(())
    }

    /// The type of `expr`, if it is known.
    fn data_type(
        &self,
        expr: &Expr,
        scope: Option<&Scope<'_>>,
    ) -> Result<Option<DataType>> {
        Ok(match scope {
            Some(scope) => expr.get_type(scope.schema()?).ok(),
            None => self.unparser.resolved_data_type(expr),
        })
    }

    /// Refuses a function, a comparison or a sort of arrays that the engine is not known to
    /// evaluate the same.
    fn check_function(&self, expr: &Expr, scope: Option<&Scope<'_>>) -> Result<()> {
        // A type can be unknown only for an expression without a plan.
        let refuse_arrays = |name: &str, exprs: &[&Expr]| {
            for expr in exprs {
                if self.data_type(expr, scope)?.is_some_and(|t| has_array(&t)) {
                    return refuse(name);
                }
            }
            Ok(())
        };
        // Engines put `-0.0` and `0.0`, and texts of a collation, in another order.
        let check_keys = |order_by: &[Sort]| {
            for key in order_by {
                if self
                    .data_type(&key.expr, scope)?
                    .is_some_and(|t| !has_one_order(&t))
                {
                    return refuse("ORDER BY");
                }
            }
            Ok(())
        };
        let (name, args) = match expr {
            // Its array is checked on its own.
            Expr::ScalarFunction(f) if f.func.name() == "array_eq_any" => return Ok(()),
            Expr::ScalarFunction(ScalarFunction { func, args }) => (func.name(), args),
            Expr::HigherOrderFunction(HigherOrderFunction { func, args }) => {
                (func.name(), args)
            }
            Expr::AggregateFunction(AggregateFunction { func, params }) => {
                check_keys(&params.order_by)?;
                (func.name(), &params.args)
            }
            Expr::WindowFunction(window) => {
                check_keys(&window.params.order_by)?;
                (window.fun.name(), &window.params.args)
            }
            // Arrays are equal for the same elements everywhere, also with a NULL.
            Expr::BinaryExpr(BinaryExpr { op, .. })
                if op.is_logic_operator()
                    || matches!(
                        op,
                        Operator::Eq
                            | Operator::NotEq
                            | Operator::IsDistinctFrom
                            | Operator::IsNotDistinctFrom
                    ) =>
            {
                return Ok(());
            }
            Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
                return refuse_arrays(&op.to_string(), &[left, right]);
            }
            Expr::Between(Between { expr, .. }) => {
                return refuse_arrays("BETWEEN", &[expr]);
            }
            Expr::Cast(Cast { field, .. }) | Expr::TryCast(TryCast { field, .. })
                if has_array(field.data_type()) =>
            {
                return refuse("CAST");
            }
            Expr::SetComparison(SetComparison { expr, .. }) => {
                return refuse_arrays("ANY or ALL", &[expr]);
            }
            _ => return Ok(()),
        };
        if self
            .unparser
            .dialect
            .array_function_is_equivalent(name, args)
        {
            return Ok(());
        }
        for expr in args.iter().chain([expr]) {
            if self.data_type(expr, scope)?.is_none_or(|t| has_array(&t)) {
                return refuse(name);
            }
        }
        Ok(())
    }

    /// Checks the expressions that select or order the rows of `plan`. They decide which array
    /// a scalar subquery, an aggregate or a window has, and whether an outer join has one.
    fn check_rows(
        &mut self,
        plan: &LogicalPlan,
        outer: Option<&Scope<'_>>,
    ) -> Result<()> {
        if !self.rows.insert(std::ptr::from_ref(plan).addr()) {
            return Ok(());
        }
        let scope = Scope::new(plan, outer);
        crate::stack::maybe_grow(|| {
            match plan {
                // Only the outputs that are read count, and `check_output` has those.
                LogicalPlan::Projection(_)
                | LogicalPlan::Window(_)
                | LogicalPlan::Values(_) => {}
                LogicalPlan::Aggregate(a) => a
                    .group_expr
                    .iter()
                    .try_for_each(|e| self.check(e, Some(&scope)))?,
                LogicalPlan::Distinct(Distinct::On(on)) => {
                    let sort = on.sort_expr.iter().flatten().map(|s| &s.expr);
                    for expr in on.on_expr.iter().chain(sort) {
                        self.check(expr, Some(&scope))?;
                    }
                }
                LogicalPlan::Distinct(Distinct::All(input)) => {
                    for index in 0..input.schema().fields().len() {
                        self.check_output(input, index, scope.outer)?;
                    }
                }
                LogicalPlan::Unnest(u) => {
                    for (index, _) in &u.list_type_columns {
                        self.check_output(&u.input, *index, scope.outer)?;
                    }
                }
                _ => {
                    plan.apply_expressions(|expr| {
                        self.check(expr, Some(&scope))?;
                        Ok(TreeNodeRecursion::Continue)
                    })?;
                }
            }
            let keys: Vec<&Expr> = match plan {
                LogicalPlan::Sort(sort) => sort.expr.iter().map(|s| &s.expr).collect(),
                LogicalPlan::Distinct(Distinct::On(on)) => {
                    on.sort_expr.iter().flatten().map(|s| &s.expr).collect()
                }
                _ => vec![],
            };
            for key in keys {
                if self
                    .data_type(key, Some(&scope))?
                    .is_some_and(|t| has_array(&t))
                {
                    return refuse("ORDER BY");
                }
            }
            for (i, input) in plan.inputs().into_iter().enumerate() {
                self.check_rows(input, scope.around_input(i))?;
            }
            Ok(())
        })
    }

    /// Checks the expression that `column` comes from.
    fn follow(&mut self, column: &Column, scope: Option<&Scope<'_>>) -> Result<()> {
        let Some(scope) = scope else {
            return Ok(());
        };
        let inputs = scope.node.inputs();
        for (i, input) in inputs.iter().enumerate() {
            if let Some(index) = input.schema().maybe_index_of_column(column) {
                return self.check_output(input, index, scope.around_input(i));
            }
        }
        for (i, input) in inputs.into_iter().enumerate() {
            self.check_all(input, scope.around_input(i))?;
        }
        Ok(())
    }

    /// [`Self::follow`] for a column of a query around this one, at any depth. It is of the
    /// nearest scope with this name, and of the ones around that while this is uncertain.
    fn follow_outer(
        &mut self,
        column: &Column,
        nearest: Option<&Scope<'_>>,
    ) -> Result<()> {
        let mut found = false;
        let mut scope = nearest;
        while let Some(s) = scope {
            #[cfg(test)]
            {
                self.searched += 1;
            }
            let inputs = s.node.inputs();
            let input = inputs.iter().position(|i| i.schema().has_column(column));
            if let Some(input) = input {
                self.follow(column, Some(s))?;
                found = true;
                if input == 0 && !s.is_uncertain() {
                    break;
                }
            }
            scope = s.outer;
        }
        match self.root {
            Some(root) if !found => self.check_all(root, None),
            _ => Ok(()),
        }
    }

    /// Checks the expression that output `index` of `plan` comes from.
    fn check_output(
        &mut self,
        plan: &LogicalPlan,
        index: usize,
        outer: Option<&Scope<'_>>,
    ) -> Result<()> {
        if !self
            .followed
            .insert((std::ptr::from_ref(plan).addr(), index))
        {
            return Ok(());
        }
        self.check_rows(plan, outer)?;
        let scope = Scope::new(plan, outer);
        crate::stack::maybe_grow(|| match plan {
            LogicalPlan::Projection(p) if index < p.expr.len() => {
                self.check(&p.expr[index], Some(&scope))
            }
            LogicalPlan::Distinct(Distinct::On(on)) if index < on.select_expr.len() => {
                self.check(&on.select_expr[index], Some(&scope))
            }
            LogicalPlan::Aggregate(a)
                if !matches!(a.group_expr.as_slice(), [Expr::GroupingSet(_)]) =>
            {
                match a.group_expr.iter().chain(&a.aggr_expr).nth(index) {
                    Some(expr) => self.check(expr, Some(&scope)),
                    None => self.check_all(plan, outer),
                }
            }
            LogicalPlan::Window(w) => {
                match index.checked_sub(w.input.schema().fields().len()) {
                    Some(window) if window < w.window_expr.len() => {
                        self.check(&w.window_expr[window], Some(&scope))
                    }
                    Some(_) => self.check_all(plan, outer),
                    None => self.check_output(&w.input, index, outer),
                }
            }
            LogicalPlan::Values(v) => v
                .values
                .iter()
                .filter_map(|row| row.get(index))
                .try_for_each(|value| self.check(value, Some(&scope))),
            LogicalPlan::Join(join) => {
                let left = join.left.schema().fields().len();
                let (input, i, index) = match join.join_type {
                    JoinType::RightSemi | JoinType::RightAnti | JoinType::RightMark => {
                        (&join.right, 1, index)
                    }
                    _ if index < left => (&join.left, 0, index),
                    _ => (&join.right, 1, index - left),
                };
                // The mark of a mark join is in neither input.
                if index < input.schema().fields().len() {
                    self.check_output(input, index, scope.around_input(i))
                } else {
                    self.check_all(plan, outer)
                }
            }
            LogicalPlan::Unnest(u) if index < u.dependency_indices.len() => {
                self.check_output(&u.input, u.dependency_indices[index], outer)
            }
            LogicalPlan::Subquery(s) => self.check_output(&s.subquery, index, outer),
            // These have the columns of their inputs.
            LogicalPlan::SubqueryAlias(_)
            | LogicalPlan::Filter(_)
            | LogicalPlan::Sort(_)
            | LogicalPlan::Limit(_)
            | LogicalPlan::Repartition(_)
            | LogicalPlan::Distinct(Distinct::All(_))
            | LogicalPlan::Union(_)
            | LogicalPlan::RecursiveQuery(_) => plan
                .inputs()
                .into_iter()
                .try_for_each(|i| self.check_output(i, index, outer)),
            LogicalPlan::TableScan(_) | LogicalPlan::EmptyRelation(_) => Ok(()),
            _ => self.check_all(plan, outer),
        })
    }

    /// Checks every expression of `plan`, for a node whose outputs are not known.
    fn check_all(&mut self, plan: &LogicalPlan, outer: Option<&Scope<'_>>) -> Result<()> {
        if !self.all.insert(std::ptr::from_ref(plan).addr()) {
            return Ok(());
        }
        crate::stack::maybe_grow(|| {
            let scope = Scope::new(plan, outer);
            plan.apply_expressions(|expr| {
                self.check(expr, Some(&scope))?;
                Ok(TreeNodeRecursion::Continue)
            })?;
            for (i, input) in plan.inputs().into_iter().enumerate() {
                self.check_all(input, scope.around_input(i))?;
            }
            Ok(())
        })
    }
}

/// Whether `nearest`, or a scope around it, has `column`.
fn is_in_scope(column: &Column, nearest: Option<&Scope<'_>>) -> Result<bool> {
    let mut scope = nearest;
    while let Some(s) = scope {
        let inputs = s.node.inputs();
        // A filter in a scan reads the columns of the table.
        if inputs.iter().any(|i| i.schema().has_column(column))
            || inputs.is_empty() && s.schema()?.has_column(column)
        {
            return Ok(true);
        }
        scope = s.outer;
    }
    Ok(false)
}

fn refuse(name: &str) -> Result<()> {
    Err(array_refusal(format_args!(
        " that is made with {name}, which can have another result in the engine that this SQL is for"
    )))
}

fn subquery_of(expr: &Expr) -> Option<&Subquery> {
    match expr {
        Expr::ScalarSubquery(subquery)
        | Expr::Exists(Exists { subquery, .. })
        | Expr::InSubquery(InSubquery { subquery, .. })
        | Expr::SetComparison(SetComparison { subquery, .. }) => Some(subquery),
        _ => None,
    }
}

/// Whether every engine sorts the values of this type in the same order.
fn has_one_order(data_type: &DataType) -> bool {
    match data_type {
        DataType::Dictionary(_, values) => has_one_order(values),
        t => {
            t.is_integer()
                || t.is_decimal()
                || t.is_temporal()
                || matches!(t, DataType::Boolean | DataType::Null)
        }
    }
}

fn has_array(data_type: &DataType) -> bool {
    match data_type {
        DataType::Struct(fields) => fields.iter().any(|f| has_array(f.data_type())),
        DataType::Dictionary(_, values) => has_array(values),
        // A map is a list of its entries.
        data_type => data_type.is_nested(),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::datatypes::{Field, Schema};
    use datafusion_expr::{
        LogicalPlanBuilder, col, lit, logical_plan::table_scan, out_ref_col,
    };
    use datafusion_functions_nested::expr_fn::array_eq_any;

    use super::*;
    use crate::unparser::dialect::DuckDBDialect;

    /// `t{i}`, for the row of `t{i - 1}` in the query around it.
    fn table(i: usize) -> Result<LogicalPlanBuilder> {
        let item = Field::new_list_field(DataType::Int64, true);
        let schema = Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("a", DataType::List(Arc::new(item)), true),
        ]);
        let table = table_scan(Some(format!("t{i}")), &schema, None)?;
        let Some(outer) = i.checked_sub(1) else {
            return Ok(table);
        };
        let outer = out_ref_col(DataType::Int64, format!("t{outer}.id"));
        table.filter(col(format!("t{i}.id")).eq(outer))
    }

    fn lateral(plan: LogicalPlan) -> LogicalPlan {
        LogicalPlan::Subquery(Subquery {
            outer_ref_columns: plan.all_out_ref_exprs(),
            subquery: Arc::new(plan),
            spans: Default::default(),
        })
    }

    fn searched(plan: LogicalPlan, last: usize) -> Result<usize> {
        let array = col(format!("t{last}.a"));
        let plan = LogicalPlanBuilder::from(plan)
            .project([array_eq_any(array, lit(1i64))])?
            .build()?;
        let dialect = DuckDBDialect::new();
        let unparser = Unparser::new(&dialect);
        let mut origins = Origins::new(&unparser, Some(&plan));
        origins.find_in_plan(&plan, None)?;
        assert!(origins.found.has_comparison);
        Ok(origins.searched)
    }

    #[test]
    fn each_outer_column_of_lateral_joins_is_searched_in_one_scope() -> Result<()> {
        for joins in [16, 32, 64, 128] {
            // t0, LATERAL t1, LATERAL t2, ..
            let mut chain = table(0)?;
            for i in 1..=joins {
                chain = chain.cross_join(lateral(table(i)?.build()?))?;
            }
            assert_eq!(searched(chain.build()?, joins)?, joins, "chain");

            // t0, LATERAL (t1, LATERAL (t2, ..))
            let mut nested = table(joins)?.build()?;
            for i in (0..joins).rev() {
                nested = table(i)?.cross_join(lateral(nested))?.build()?;
            }
            assert_eq!(searched(nested, joins)?, joins, "nested");
        }
        Ok(())
    }

    /// The text is in one place, so [`array_refusal`] is the only way to make an error with it.
    /// `refusals_of_array_comparisons_have_the_text_that_callers_look_for` and
    /// `any_over_an_array_that_would_not_replan_is_refused_for_datafusion` in
    /// `core/tests/sql/unparser.rs` have a query for each call: add one with a new call.
    #[test]
    fn refusals_are_made_in_one_place() {
        let sources = [
            include_str!("array_origin.rs").split("mod tests").next(),
            Some(include_str!("dialect.rs")),
            Some(include_str!("expr.rs")),
            Some(include_str!("mod.rs")),
            Some(include_str!("plan.rs")),
            Some(include_str!("replan.rs")),
            Some(include_str!("utils.rs")),
        ]
        .map(Option::unwrap_or_default);
        let count = |text: &str| -> usize {
            sources.iter().map(|s| s.matches(text).count()).sum()
        };
        assert_eq!(count("\"= ANY or <> ALL over an array"), 1);
        // The function itself, and its calls.
        assert_eq!(count("array_refusal("), 1 + 12);
    }

    #[test]
    fn a_column_of_a_derived_table_is_followed_in_each_scope_that_can_have_it()
    -> Result<()> {
        // The derived table `d` does not see the `t0` beside it, and reads the one of the
        // query around the join. Which one is not known here.
        let derived = table(1)?.build()?;
        let inner = table(0)?.cross_join(derived)?.project([col("t1.a")])?;
        let plan = table(0)?.cross_join(lateral(inner.build()?))?.build()?;
        assert_eq!(searched(plan, 1)?, 2);
        Ok(())
    }
}
