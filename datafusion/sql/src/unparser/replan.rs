// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Plans the SQL for DataFusion again, with the tables and the functions of the plan it was
//! written from.
//!
//! The optimizer makes names that no query can have, such as `__common_expr_1`, a name can
//! be ambiguous in the SQL but not in the plan, and a name that a derived table hides can be
//! found in the enclosing query.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow::datatypes::{DataType, SchemaRef};
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_common::{DFSchema, Result, TableReference, plan_err};
use datafusion_expr::expr::{AggregateFunction, ScalarFunction};
use datafusion_expr::logical_plan::builder::LogicalTableSource;
use datafusion_expr::planner::{
    ContextProvider, ExprPlanner, PlannerResult, RawDictionaryExpr,
};
use datafusion_expr::{
    AggregateUDF, Distinct, Expr, HigherOrderUDF, Join, JoinType, LogicalPlan, ScalarUDF,
    TableSource, WindowFunctionDefinition, WindowUDF,
};
use datafusion_functions_nested::planner::{FieldAccessPlanner, NestedFunctionPlanner};
use sqlparser::ast;

use super::{array_origin, plan::exists_outer_references};
use crate::parser::DFParser;
use crate::planner::SqlToRel;

/// Refuses `sql` when DataFusion cannot plan it, or takes a column from another query than
/// `plan` does.
pub(super) fn check(plan: &LogicalPlan, sql: &ast::Statement) -> Result<()> {
    let context = PlanContext::try_new(plan)?;
    let planner = SqlToRel::new(&context);
    let replanned = DFParser::parse_sql(&sql.to_string()).and_then(|statements| {
        let mut counts = Counts::default();
        for statement in statements {
            counts.add(&planner.statement_to_plan(statement)?)?;
        }
        Ok(counts)
    });
    let replanned = replanned.map_err(|e| {
        array_origin::array_refusal(format_args!(
            " in a query whose SQL DataFusion cannot plan again: {}",
            e.strip_backtrace()
        ))
    })?;
    let mut counts = Counts::default();
    counts.add(plan)?;
    if !counts.are_kept_by(&replanned) {
        return Err(array_origin::array_refusal(
            " in a query whose SQL would take a column from another subquery, or lose a DISTINCT ON",
        ));
    }
    Ok(())
}

/// What the SQL of a plan has to have as often as the plan.
#[derive(Default)]
struct Counts {
    outer_references: usize,
    distinct_on: usize,
    /// How many `DISTINCT ON` the query does not need, see [`has_redundant_distinct_on`].
    redundant_distinct_on: usize,
    /// How many nodes have a place in the SQL that an `EXISTS` in a `WHERE` can change, see
    /// [`is_unordered_set_query`].
    placed: usize,
}

impl Counts {
    fn add(&mut self, plan: &LogicalPlan) -> Result<()> {
        self.outer_references += outer_references(plan)?;
        plan.apply_with_subqueries(|node| {
            if !is_unordered_set_query(node) {
                self.placed += 1;
            }
            match node {
                LogicalPlan::Distinct(Distinct::On(_)) => self.distinct_on += 1,
                LogicalPlan::Join(join) if has_redundant_distinct_on(join) => {
                    self.redundant_distinct_on += 1;
                }
                _ => {}
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(())
    }

    /// Whether SQL with the counts `sql` lost nothing that matters. The counts do not say
    /// which `DISTINCT ON` is gone, so one may be only when the query needs none of them, and
    /// no node can be in another place than in the plan.
    fn are_kept_by(&self, sql: &Counts) -> bool {
        self.outer_references == sql.outer_references
            && (self.distinct_on == sql.distinct_on
                || (self.distinct_on == self.redundant_distinct_on && self.placed == 0))
    }
}

/// Whether `node` gives the same rows on either side of a filter. A window or a limit does not:
/// the SQL writes the join of an `INTERSECT` as an `EXISTS` in the `WHERE` of its input, which
/// is before the window of a `QUALIFY`. The `EXISTS` reads the outputs of that input by name, so
/// a computed one has no place there either: its name can be the one of another column.
fn is_unordered_set_query(node: &LogicalPlan) -> bool {
    match node {
        LogicalPlan::Projection(projection) => {
            (projection.expr.iter()).all(|e| matches!(e, Expr::Column(_)))
        }
        LogicalPlan::Filter(_) | LogicalPlan::SubqueryAlias(_) => true,
        LogicalPlan::TableScan(scan) => scan.fetch.is_none(),
        LogicalPlan::Distinct(Distinct::On(distinct)) => distinct.sort_expr.is_none(),
        LogicalPlan::Distinct(Distinct::All(_)) => true,
        LogicalPlan::Join(join) => matches!(
            join.join_type,
            JoinType::LeftSemi
                | JoinType::LeftAnti
                | JoinType::RightSemi
                | JoinType::RightAnti
        ),
        _ => false,
    }
}

/// Whether `join` only asks if a row is among those of a `DISTINCT ON`, as `INTERSECT` and
/// `EXCEPT` do, and each output of that `DISTINCT ON` is one of its keys. The rows are then
/// the same without it, except for how often each is there.
fn has_redundant_distinct_on(join: &Join) -> bool {
    let searched = match join.join_type {
        JoinType::LeftSemi | JoinType::LeftAnti => &join.right,
        JoinType::RightSemi | JoinType::RightAnti => &join.left,
        _ => return false,
    };
    let LogicalPlan::Distinct(Distinct::On(distinct)) = searched.as_ref() else {
        return false;
    };
    let outputs = distinct.select_expr.iter().map(|e| e.clone().unalias());
    let outputs = outputs.collect::<Vec<_>>();
    outputs
        .iter()
        .all(|output| !output.is_volatile() && distinct.on_expr.contains(output))
        // Another key is not in the SQL, so it has to be one that cannot fail.
        && (distinct.on_expr.iter())
            .all(|key| matches!(key, Expr::Column(_)) || outputs.contains(key))
}

/// How many columns the subqueries of `plan` take from the queries around them, with the
/// joins that are written as an `EXISTS`.
fn outer_references(plan: &LogicalPlan) -> Result<usize> {
    let mut count = 0;
    let mut marks = vec![];
    let mut read = HashSet::new();
    plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Join(join) = node {
            let references = exists_outer_references(join)?;
            match join.join_type {
                JoinType::LeftMark | JoinType::RightMark => {
                    marks.push((join.schema.columns().pop(), references));
                }
                _ => count += references,
            }
        }
        node.apply_expressions(|expr| {
            expr.apply(|e| {
                match e {
                    Expr::OuterReferenceColumn(..) => count += 1,
                    Expr::Column(column) => {
                        read.insert(column.clone());
                    }
                    _ => {}
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })
    })?;
    // A mark that nothing reads is not written.
    let read = marks
        .into_iter()
        .filter(|(mark, _)| mark.as_ref().is_some_and(|mark| read.contains(mark)));
    Ok(count + read.map(|(_, references)| references).sum::<usize>())
}

/// The tables and the functions of a plan.
struct PlanContext {
    tables: HashMap<TableReference, Arc<dyn TableSource>>,
    scalar: HashMap<String, Arc<ScalarUDF>>,
    higher_order: HashMap<String, Arc<HigherOrderUDF>>,
    aggregate: HashMap<String, Arc<AggregateUDF>>,
    window: HashMap<String, Arc<WindowUDF>>,
    planners: Vec<Arc<dyn ExprPlanner>>,
    options: ConfigOptions,
}

impl PlanContext {
    fn try_new(plan: &LogicalPlan) -> Result<Self> {
        let mut context = Self {
            tables: HashMap::new(),
            scalar: HashMap::new(),
            higher_order: HashMap::new(),
            aggregate: HashMap::new(),
            window: HashMap::new(),
            planners: vec![],
            options: ConfigOptions::default(),
        };
        plan.apply_with_subqueries(|node| {
            match node {
                LogicalPlan::TableScan(scan) => {
                    context
                        .tables
                        .insert(scan.table_name.clone(), Arc::clone(&scan.source));
                }
                LogicalPlan::Dml(dml) => {
                    context
                        .tables
                        .insert(dml.table_name.clone(), Arc::clone(&dml.target));
                }
                _ => {}
            }
            node.apply_expressions(|expr| {
                expr.apply(|e| {
                    context.add_function(e);
                    Ok(TreeNodeRecursion::Continue)
                })
            })
        })?;
        context.planners = vec![
            Arc::new(NestedFunctionPlanner),
            Arc::new(FieldAccessPlanner),
            Arc::new(SyntaxPlanner(context.scalar.clone())),
        ];
        Ok(context)
    }

    fn add_function(&mut self, expr: &Expr) {
        match expr {
            Expr::ScalarFunction(ScalarFunction { func, .. }) => {
                self.scalar
                    .insert(func.name().to_string(), Arc::clone(func));
            }
            Expr::HigherOrderFunction(f) => {
                self.higher_order
                    .insert(f.func.name().to_string(), Arc::clone(&f.func));
            }
            Expr::AggregateFunction(AggregateFunction { func, .. }) => {
                self.aggregate
                    .insert(func.name().to_string(), Arc::clone(func));
            }
            Expr::WindowFunction(window) => match &window.fun {
                WindowFunctionDefinition::AggregateUDF(func) => {
                    self.aggregate
                        .insert(func.name().to_string(), Arc::clone(func));
                }
                WindowFunctionDefinition::WindowUDF(func) => {
                    self.window
                        .insert(func.name().to_string(), Arc::clone(func));
                }
            },
            _ => {}
        }
    }
}

impl ContextProvider for PlanContext {
    fn get_table_source(&self, name: TableReference) -> Result<Arc<dyn TableSource>> {
        match self.tables.get(&name) {
            Some(table) => Ok(Arc::clone(table)),
            None => plan_err!("table '{name}' not found"),
        }
    }

    fn create_cte_work_table(
        &self,
        _name: &str,
        schema: SchemaRef,
    ) -> Result<Arc<dyn TableSource>> {
        Ok(Arc::new(LogicalTableSource::new(schema)))
    }

    fn get_expr_planners(&self) -> &[Arc<dyn ExprPlanner>] {
        &self.planners
    }

    fn get_function_meta(&self, name: &str) -> Option<Arc<ScalarUDF>> {
        self.scalar.get(name).cloned()
    }

    fn get_higher_order_meta(&self, name: &str) -> Option<Arc<HigherOrderUDF>> {
        self.higher_order.get(name).cloned()
    }

    fn get_aggregate_meta(&self, name: &str) -> Option<Arc<AggregateUDF>> {
        self.aggregate.get(name).cloned()
    }

    fn get_window_meta(&self, name: &str) -> Option<Arc<WindowUDF>> {
        self.window.get(name).cloned()
    }

    fn get_variable_type(&self, _variable_names: &[String]) -> Option<DataType> {
        None
    }

    fn options(&self) -> &ConfigOptions {
        &self.options
    }

    fn udf_names(&self) -> Vec<String> {
        self.scalar.keys().cloned().collect()
    }

    fn higher_order_function_names(&self) -> Vec<String> {
        self.higher_order.keys().cloned().collect()
    }

    fn udaf_names(&self) -> Vec<String> {
        self.aggregate.keys().cloned().collect()
    }

    fn udwf_names(&self) -> Vec<String> {
        self.window.keys().cloned().collect()
    }
}

/// Plans the functions that SQL has a syntax of its own for, with those of the plan it was
/// written from.
#[derive(Debug)]
struct SyntaxPlanner(HashMap<String, Arc<ScalarUDF>>);

impl SyntaxPlanner {
    fn call(&self, name: &str, args: Vec<Expr>) -> Result<PlannerResult<Vec<Expr>>> {
        Ok(match self.0.get(name) {
            Some(function) => PlannerResult::Planned(function.call(args)),
            None => PlannerResult::Original(args),
        })
    }
}

impl ExprPlanner for SyntaxPlanner {
    fn plan_dictionary_literal(
        &self,
        expr: RawDictionaryExpr,
        _schema: &DFSchema,
    ) -> Result<PlannerResult<RawDictionaryExpr>> {
        let Some(named_struct) = self.0.get("named_struct") else {
            return Ok(PlannerResult::Original(expr));
        };
        let args = expr.keys.into_iter().zip(expr.values);
        let args = args.flat_map(|(key, value)| [key, value]).collect();
        Ok(PlannerResult::Planned(named_struct.call(args)))
    }

    fn plan_struct_literal(
        &self,
        args: Vec<Expr>,
        is_named_struct: bool,
    ) -> Result<PlannerResult<Vec<Expr>>> {
        let name = if is_named_struct {
            "named_struct"
        } else {
            "struct"
        };
        self.call(name, args)
    }

    fn plan_substring(&self, args: Vec<Expr>) -> Result<PlannerResult<Vec<Expr>>> {
        self.call("substr", args)
    }
}
