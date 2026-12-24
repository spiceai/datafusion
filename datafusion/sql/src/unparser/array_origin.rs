// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Finds the functions that make the array of an `x = ANY (array)`.
//!
//! An engine can return another array for the same function, with a NULL more or less, and
//! `NOT (x = ANY (array))` then keeps other rows. The comparison is refused unless
//! [`Dialect::array_function_is_equivalent`] knows each function the array is made with.
//!
//! [`Dialect::array_function_is_equivalent`]: super::dialect::Dialect::array_function_is_equivalent

use std::collections::HashSet;

use arrow::datatypes::DataType;
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_common::{Column, DFSchema, Result, not_impl_err};
use datafusion_expr::expr::{
    AggregateFunction, Exists, HigherOrderFunction, InSubquery, ScalarFunction,
    SetComparison,
};
use datafusion_expr::utils::merge_schema;
use datafusion_expr::{Distinct, Expr, ExprSchemable, JoinType, LogicalPlan, Subquery};

use super::Unparser;

/// The node that an expression belongs to, and the nodes around the subquery it is in.
#[derive(Clone, Copy)]
struct Scope<'a> {
    node: &'a LogicalPlan,
    outer: Option<&'a Scope<'a>>,
}

impl<'a> Scope<'a> {
    /// The scope around `input`. A `LATERAL` input reads the columns of its siblings.
    fn around(&'a self, input: &LogicalPlan) -> Option<&'a Scope<'a>> {
        if matches!(input, LogicalPlan::Subquery(_)) {
            Some(self)
        } else {
            self.outer
        }
    }

    fn schema(&self) -> Result<DFSchema> {
        match self.node {
            LogicalPlan::TableScan(scan) => DFSchema::try_from_qualified_schema(
                scan.table_name.clone(),
                &scan.source.schema(),
            ),
            node => Ok(merge_schema(&node.inputs())),
        }
    }
}

/// Refuses each `x = ANY (array)` of `plan` whose array the engine can make differently.
pub(super) fn check_plan(unparser: &Unparser, plan: &LogicalPlan) -> Result<()> {
    Origins::new(unparser).find_in_plan(plan, None)
}

/// [`check_plan`] for an expression without a plan. Its columns count as columns of a table.
pub(super) fn check_expr(unparser: &Unparser, expr: &Expr) -> Result<()> {
    Origins::new(unparser).find_in_expr(expr, None)
}

struct Origins<'u> {
    unparser: &'u Unparser<'u>,
    /// Outputs that were followed, by the address of the node and the index. A column can be
    /// read many times.
    followed: HashSet<(usize, usize)>,
}

impl<'u> Origins<'u> {
    fn new(unparser: &'u Unparser<'u>) -> Self {
        Self {
            unparser,
            followed: HashSet::new(),
        }
    }

    fn find_in_plan(
        &mut self,
        plan: &LogicalPlan,
        outer: Option<&Scope<'_>>,
    ) -> Result<()> {
        crate::stack::maybe_grow(|| {
            let scope = Scope { node: plan, outer };
            plan.apply_expressions(|expr| {
                self.find_in_expr(expr, Some(&scope))?;
                Ok(TreeNodeRecursion::Continue)
            })?;
            for input in plan.inputs() {
                self.find_in_plan(input, scope.around(input))?;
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
                self.check(array, scope)?;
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
                        self.follow(column, scope.and_then(|s| s.outer))?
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

    fn check_function(&self, expr: &Expr, scope: Option<&Scope<'_>>) -> Result<()> {
        let (name, args) = match expr {
            // Its array is checked on its own.
            Expr::ScalarFunction(f) if f.func.name() == "array_eq_any" => return Ok(()),
            Expr::ScalarFunction(ScalarFunction { func, args }) => (func.name(), args),
            Expr::HigherOrderFunction(HigherOrderFunction { func, args }) => {
                (func.name(), args)
            }
            Expr::AggregateFunction(AggregateFunction { func, params }) => {
                (func.name(), &params.args)
            }
            Expr::WindowFunction(window) => (window.fun.name(), &window.params.args),
            _ => return Ok(()),
        };
        if self
            .unparser
            .dialect
            .array_function_is_equivalent(name, args)
        {
            return Ok(());
        }
        let schema = scope.map(Scope::schema).transpose()?;
        let is_scalar = |e: &Expr| {
            let data_type = match &schema {
                Some(schema) => e.get_type(schema).ok(),
                None => self.unparser.resolved_data_type(e),
            };
            data_type.is_some_and(|t| !has_array(&t))
        };
        if is_scalar(expr) && args.iter().all(is_scalar) {
            return Ok(());
        }
        not_impl_err!(
            "= ANY or <> ALL over an array that is made with {name}, which can return another array in the engine that this SQL is for"
        )
    }

    /// Checks the expression that `column` comes from.
    fn follow(&mut self, column: &Column, scope: Option<&Scope<'_>>) -> Result<()> {
        let Some(scope) = scope else {
            return Ok(());
        };
        let inputs = scope.node.inputs();
        for input in &inputs {
            if let Some(index) = input.schema().maybe_index_of_column(column) {
                return self.check_output(input, index, scope.around(input));
            }
        }
        for input in inputs {
            self.check_all(input, scope.around(input))?;
        }
        Ok(())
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
        let scope = Scope { node: plan, outer };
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
                    None => self.check_output(&w.input, index, scope.around(&w.input)),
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
                    self.check_output(input, index, scope.around(input))
                } else {
                    self.check_all(plan, outer)
                }
            }
            LogicalPlan::Unnest(u) if index < u.dependency_indices.len() => self
                .check_output(
                    &u.input,
                    u.dependency_indices[index],
                    scope.around(&u.input),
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
                .try_for_each(|i| self.check_output(i, index, scope.around(i))),
            LogicalPlan::TableScan(_) | LogicalPlan::EmptyRelation(_) => Ok(()),
            _ => self.check_all(plan, outer),
        })
    }

    /// Checks every expression of `plan`, for a node whose outputs are not known.
    fn check_all(&mut self, plan: &LogicalPlan, outer: Option<&Scope<'_>>) -> Result<()> {
        crate::stack::maybe_grow(|| {
            let scope = Scope { node: plan, outer };
            plan.apply_expressions(|expr| {
                self.check(expr, Some(&scope))?;
                Ok(TreeNodeRecursion::Continue)
            })?;
            for input in plan.inputs() {
                self.check_all(input, scope.around(input))?;
            }
            Ok(())
        })
    }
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

fn has_array(data_type: &DataType) -> bool {
    match data_type {
        DataType::Struct(fields) => fields.iter().any(|f| has_array(f.data_type())),
        DataType::Dictionary(_, values) => has_array(values),
        // A map is a list of its entries.
        data_type => data_type.is_nested(),
    }
}
