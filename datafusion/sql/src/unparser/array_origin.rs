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

use arrow::array::Array;
use arrow::datatypes::DataType;
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_common::{Column, DFSchema, Result, ScalarValue, not_impl_err};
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
pub(super) const ARRAY_COMPARISON_REFUSAL: &str = "= ANY or <> ALL over an array";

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

    /// The scope around an input of this node. A `LATERAL` input of a join reads the columns
    /// of its siblings.
    fn around_input(&'a self) -> Option<&'a Scope<'a>> {
        if matches!(self.node, LogicalPlan::Join(_)) {
            Some(self)
        } else {
            self.outer
        }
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

/// Refuses each `x = ANY (array)` of `plan` whose array the engine can make differently.
pub(super) fn check_plan(unparser: &Unparser, plan: &LogicalPlan) -> Result<()> {
    if unparser.dialect.is_datafusion() {
        return Ok(());
    }
    let mut origins = Origins::new(unparser);
    origins.find_in_plan(plan, None)?;
    origins.finish()
}

/// [`check_plan`] for an expression without a plan. Its columns count as columns of a table.
pub(super) fn check_expr(unparser: &Unparser, expr: &Expr) -> Result<()> {
    if unparser.dialect.is_datafusion() {
        return Ok(());
    }
    let mut origins = Origins::new(unparser);
    origins.find_in_expr(expr, None)?;
    origins.finish()
}

struct Origins<'u> {
    unparser: &'u Unparser<'u>,
    /// Outputs that were followed, by the address of the node and the index. A column can be
    /// read many times.
    followed: HashSet<(usize, usize)>,
    /// Nodes whose rows were checked, by address.
    rows: HashSet<usize>,
    /// Nodes with every expression checked, by address. A column that is not found leads
    /// back to a node around it.
    all: HashSet<usize>,
    /// Whether there is an `x = ANY (array)`.
    has_comparison: bool,
    /// What has no SQL for the engine, anywhere in the plan.
    unwritable: Option<&'static str>,
}

impl<'u> Origins<'u> {
    fn new(unparser: &'u Unparser<'u>) -> Self {
        Self {
            unparser,
            followed: HashSet::new(),
            rows: HashSet::new(),
            all: HashSet::new(),
            has_comparison: false,
            unwritable: None,
        }
    }

    /// Refuses a comparison beside something that has no SQL. The error of that alone does
    /// not say that DataFusion can evaluate the plan.
    fn finish(self) -> Result<()> {
        match self.unwritable {
            Some(what) if self.has_comparison => not_impl_err!(
                "{ARRAY_COMPARISON_REFUSAL} in a query with {what}, which has no SQL for this engine"
            ),
            _ => Ok(()),
        }
    }

    fn unwritable(&self, expr: &Expr) -> Result<Option<&'static str>> {
        let writes = |name, args: &[Expr]| {
            self.unparser
                .dialect
                .array_function_is_equivalent(name, args)
        };
        Ok(match expr {
            Expr::Cast(Cast { field, .. }) | Expr::TryCast(TryCast { field, .. })
                if has_array(field.data_type()) =>
            {
                Some("a cast to an array")
            }
            Expr::Literal(value, _)
                if holds_empty_array(value)? && !writes("make_array", &[]) =>
            {
                Some("an empty array")
            }
            Expr::ScalarFunction(ScalarFunction { func, args })
                if func.name() == "make_array"
                    && args.is_empty()
                    && !writes("make_array", &[]) =>
            {
                Some("an empty array")
            }
            Expr::ScalarFunction(ScalarFunction { func, .. })
                if func.name() == "generate_series"
                    && !writes("generate_series", &[]) =>
            {
                Some("generate_series as an array")
            }
            _ => None,
        })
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
            for input in plan.inputs() {
                self.find_in_plan(input, scope.around_input())?;
            }
            Ok(())
        })
    }

    fn find_in_expr(&mut self, expr: &Expr, scope: Option<&Scope<'_>>) -> Result<()> {
        expr.apply(|e| {
            if let Expr::ScalarFunction(ScalarFunction { func, args }) = e
                && func.name() == "array_eq_any"
                && let Some(array) = args.first()
            {
                self.has_comparison = true;
                let dialect = self.unparser.dialect;
                if !dialect.array_function_is_equivalent(func.name(), args) {
                    return not_impl_err!(
                        "{ARRAY_COMPARISON_REFUSAL}, which this engine is not known to have"
                    );
                }
                self.check_nesting(array, scope)?;
                self.check(array, scope)?;
            }
            if self.unwritable.is_none() {
                self.unwritable = self.unwritable(e)?;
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
            return not_impl_err!("{ARRAY_COMPARISON_REFUSAL} of arrays");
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
                        self.check_output(input, index, scope.around_input())?;
                    }
                }
                LogicalPlan::Unnest(u) => {
                    for (index, _) in &u.list_type_columns {
                        self.check_output(&u.input, *index, scope.around_input())?;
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
            for input in plan.inputs() {
                self.check_rows(input, scope.around_input())?;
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
        for input in &inputs {
            if let Some(index) = input.schema().maybe_index_of_column(column) {
                return self.check_output(input, index, scope.around_input());
            }
        }
        for input in inputs {
            self.check_all(input, scope.around_input())?;
        }
        Ok(())
    }

    /// [`Self::follow`] for a column of a query around this one, at any depth. Not every
    /// `LATERAL` input is marked in the plan, so each scope with this name counts.
    fn follow_outer(
        &mut self,
        column: &Column,
        nearest: Option<&Scope<'_>>,
    ) -> Result<()> {
        let mut found = false;
        let mut scope = nearest;
        while let Some(s) = scope {
            let inputs = s.node.inputs();
            if inputs.iter().any(|i| i.schema().has_column(column)) {
                self.follow(column, Some(s))?;
                found = true;
            }
            scope = s.outer;
        }
        if found {
            return Ok(());
        }
        self.follow(column, nearest)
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
                    None => self.check_output(&w.input, index, scope.around_input()),
                }
            }
            LogicalPlan::Values(v) => v
                .values
                .iter()
                .filter_map(|row| row.get(index))
                .try_for_each(|value| self.check(value, Some(&scope))),
            LogicalPlan::Join(join) => {
                let left = join.left.schema().fields().len();
                let (input, index) = match join.join_type {
                    JoinType::RightSemi | JoinType::RightAnti | JoinType::RightMark => {
                        (&join.right, index)
                    }
                    _ if index < left => (&join.left, index),
                    _ => (&join.right, index - left),
                };
                // The mark of a mark join is in neither input.
                if index < input.schema().fields().len() {
                    self.check_output(input, index, scope.around_input())
                } else {
                    self.check_all(plan, outer)
                }
            }
            LogicalPlan::Unnest(u) if index < u.dependency_indices.len() => self
                .check_output(
                    &u.input,
                    u.dependency_indices[index],
                    scope.around_input(),
                ),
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
                .try_for_each(|i| self.check_output(i, index, scope.around_input())),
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
            for input in plan.inputs() {
                self.check_all(input, scope.around_input())?;
            }
            Ok(())
        })
    }
}

fn refuse(name: &str) -> Result<()> {
    not_impl_err!(
        "{ARRAY_COMPARISON_REFUSAL} that is made with {name}, which can have another result in the engine that this SQL is for"
    )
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

fn holds_empty_array(value: &ScalarValue) -> Result<bool> {
    let array: &dyn Array = match value {
        ScalarValue::List(a) => a.as_ref(),
        ScalarValue::LargeList(a) => a.as_ref(),
        ScalarValue::FixedSizeList(a) => a.as_ref(),
        ScalarValue::ListView(a) => a.as_ref(),
        ScalarValue::LargeListView(a) => a.as_ref(),
        _ => return Ok(false),
    };
    if array.is_null(0) {
        return Ok(false);
    }
    let elements = ScalarValue::convert_array_to_scalar_vec(array)?;
    for element in elements.into_iter().flatten() {
        if element.is_empty() {
            return Ok(true);
        }
        for value in &element {
            if holds_empty_array(value)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn has_array(data_type: &DataType) -> bool {
    match data_type {
        DataType::Struct(fields) => fields.iter().any(|f| has_array(f.data_type())),
        DataType::Dictionary(_, values) => has_array(values),
        // A map is a list of its entries.
        data_type => data_type.is_nested(),
    }
}
