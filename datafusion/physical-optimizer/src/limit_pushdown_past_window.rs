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

use crate::PhysicalOptimizerRule;
use datafusion_common::ScalarValue;
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion_expr::{LimitEffect, WindowFrameBound, WindowFrameUnits};
use datafusion_physical_expr::window::{
    PlainAggregateWindowExpr, SlidingAggregateWindowExpr, StandardWindowExpr,
    StandardWindowFunctionExpr, WindowExpr,
};
use datafusion_physical_expr::{AcrossPartitions, physical_exprs_contains};
use datafusion_physical_plan::execution_plan::CardinalityEffect;
use datafusion_physical_plan::limit::{GlobalLimitExec, LocalLimitExec};
use datafusion_physical_plan::repartition::RepartitionExec;
use datafusion_physical_plan::sorts::sort::SortExec;
use datafusion_physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion_physical_plan::windows::{BoundedWindowAggExec, WindowUDFExpr};
use datafusion_physical_plan::{ExecutionPlan, ExecutionPlanProperties, Partitioning};
use std::cmp;
use std::sync::Arc;

/// This rule inspects [`ExecutionPlan`]'s attempting to find fetch limits that were not pushed
/// down by `LimitPushdown` because [BoundedWindowAggExec]s were "in the way". If the window is
/// bounded by [WindowFrameUnits::Rows] then we calculate the adjustment needed to grow the limit
/// and continue pushdown.
#[derive(Default, Clone, Debug)]
pub struct LimitPushPastWindows;

impl LimitPushPastWindows {
    pub fn new() -> Self {
        Self
    }
}

#[derive(Eq, PartialEq)]
enum Phase {
    FindOrGrow,
    Apply,
}

#[derive(Default)]
struct TraverseState {
    pub limit: Option<usize>,
    pub lookahead: usize,
    /// Whether rows that tie on the ordering of the merge the limit came from
    /// share one of its input partitions.
    pub ties_in_one_partition: bool,
}

impl TraverseState {
    pub fn reset_limit(&mut self, limit: Option<usize>, ties_in_one_partition: bool) {
        self.limit = limit;
        self.lookahead = 0;
        self.ties_in_one_partition = ties_in_one_partition;
    }

    /// The rows that a window reads ahead come on top of those that the windows
    /// above it read ahead.
    pub fn add_lookahead(&mut self, rows: usize) {
        self.lookahead = self.lookahead.saturating_add(rows);
    }
}

impl PhysicalOptimizerRule for LimitPushPastWindows {
    fn optimize(
        &self,
        original: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> datafusion_common::Result<Arc<dyn ExecutionPlan>> {
        if !config.optimizer.enable_window_limits {
            return Ok(original);
        }
        let mut ctx = TraverseState::default();
        let mut phase = Phase::FindOrGrow;
        let result = original.transform_down(|node| {
            // helper closure to DRY out most the early return cases
            let reset = |node,
                         ctx: &mut TraverseState|
             -> datafusion_common::Result<
                Transformed<Arc<dyn ExecutionPlan>>,
            > {
                ctx.reset_limit(None, false);
                Ok(Transformed::no(node))
            };

            // traversing sides of joins will require more thought
            if node.children().len() > 1 {
                return reset(node, &mut ctx);
            }

            // grab the latest limit we see
            if phase == Phase::FindOrGrow && get_limit(&node, &mut ctx) {
                return Ok(Transformed::no(node));
            }

            // grow the limit if we hit a window function
            if let Some(window) = node.downcast_ref::<BoundedWindowAggExec>() {
                phase = Phase::Apply;
                if !grow_limit(window, &mut ctx) {
                    return reset(node, &mut ctx);
                }
                return Ok(Transformed::no(node));
            }

            // Apply the limit if we hit a sortpreservingmerge node
            if phase == Phase::Apply
                && let Some(out) = apply_limit(&node, &mut ctx)
            {
                return Ok(out);
            }

            // nodes along the way
            if !node.supports_limit_pushdown() {
                return reset(node, &mut ctx);
            }
            if let Some(part) = node.downcast_ref::<RepartitionExec>() {
                let output = part.partitioning().partition_count();
                let input = part.input().output_partitioning().partition_count();
                if output < input {
                    return reset(node, &mut ctx);
                }
            }
            match node.cardinality_effect() {
                CardinalityEffect::Unknown => return reset(node, &mut ctx),
                CardinalityEffect::LowerEqual => return reset(node, &mut ctx),
                CardinalityEffect::Equal => {}
                CardinalityEffect::GreaterEqual => {}
            }

            Ok(Transformed::no(node))
        })?;
        Ok(result.data)
    }

    fn name(&self) -> &str {
        "LimitPushPastWindows"
    }

    fn schema_check(&self) -> bool {
        false // we don't change the schema
    }
}

fn grow_limit(window: &BoundedWindowAggExec, ctx: &mut TraverseState) -> bool {
    let mut max_rel = 0;
    let mut max_end_bound = 0;
    for expr in window.window_expr().iter() {
        // grow based on function requirements
        match get_limit_effect(expr) {
            LimitEffect::None => {}
            LimitEffect::Unknown => return false,
            LimitEffect::Relative(rel) => max_rel = max_rel.max(rel),
            LimitEffect::Absolute(val) => {
                let cur = ctx.limit.unwrap_or(0);
                ctx.limit = Some(cur.max(val))
            }
        }

        // grow based on frames
        let frame = expr.get_window_frame();
        if frame.units != WindowFrameUnits::Rows {
            return false; // expression-based limits not statically evaluatable
        }
        let Some(end_bound) = bound_to_usize(&frame.end_bound) else {
            return false; // can't optimize unbounded window expressions
        };
        max_end_bound = max_end_bound.max(end_bound);
    }

    // finish grow
    ctx.add_lookahead(max_end_bound.saturating_add(max_rel));
    // A limit that overflows with the lookahead bounds nothing.
    let limit = ctx.limit.unwrap_or(0);
    limit.checked_add(ctx.lookahead).is_some()
}

fn apply_limit(
    node: &Arc<dyn ExecutionPlan>,
    ctx: &mut TraverseState,
) -> Option<Transformed<Arc<dyn ExecutionPlan>>> {
    if !node.is::<SortExec>() && !node.is::<SortPreservingMergeExec>() {
        return None;
    }
    let latest = ctx.limit.take();
    let Some(fetch) = latest else {
        ctx.reset_limit(None, false);
        return Some(Transformed::no(Arc::clone(node)));
    };
    // A node with more than one output partition keeps the globally first
    // `fetch` rows, not the first rows of each partition the window reads. An
    // ordered merge above the window makes it a bound again: a row the window
    // got wrong lost to `fetch` rows that all reach the merge before it.
    if node.output_partitioning().partition_count() > 1 && !ctx.ties_in_one_partition {
        return Some(Transformed::new(
            Arc::clone(node),
            false,
            TreeNodeRecursion::Stop,
        ));
    }
    let fetch = match node.fetch() {
        None => fetch + ctx.lookahead,
        Some(existing) => cmp::min(existing, fetch + ctx.lookahead),
    };
    Some(Transformed::complete(node.with_fetch(Some(fetch)).unwrap()))
}

fn get_limit(node: &Arc<dyn ExecutionPlan>, ctx: &mut TraverseState) -> bool {
    if let Some(limit) = node.downcast_ref::<GlobalLimitExec>() {
        ctx.reset_limit(limit.fetch().map(|fetch| fetch + limit.skip()), false);
        return true;
    }
    // In distributed execution, GlobalLimitExec becomes LocalLimitExec
    // per partition. Handle it the same way (LocalLimitExec has no skip).
    if let Some(limit) = node.downcast_ref::<LocalLimitExec>() {
        ctx.reset_limit(Some(limit.fetch()), false);
        return true;
    }
    if let Some(merge) = node.downcast_ref::<SortPreservingMergeExec>() {
        ctx.reset_limit(merge.fetch(), ties_stay_in_one_partition(merge));
        return true;
    }
    false
}

/// Whether rows that tie on `merge`'s ordering always share one of its input
/// partitions. A fetch on a sort below that keeps several partitions then drops
/// only rows behind at least `fetch` rows that reach the merge before them.
fn ties_stay_in_one_partition(merge: &SortPreservingMergeExec) -> bool {
    let input = merge.input();
    let Partitioning::Hash(keys, _) = input.output_partitioning() else {
        return false;
    };
    let eq_properties = input.equivalence_properties();
    let eq_group = eq_properties.eq_group();
    let ordering = merge
        .expr()
        .iter()
        .map(|sort_expr| eq_group.normalize_expr(Arc::clone(&sort_expr.expr)))
        .collect::<Vec<_>>();
    keys.iter().all(|key| {
        physical_exprs_contains(&ordering, &eq_group.normalize_expr(Arc::clone(key)))
            || matches!(
                eq_properties.is_expr_constant(key),
                Some(AcrossPartitions::Uniform(_))
            )
    })
}

/// Examines the `WindowExpr` and decides:
/// 1. The expression does not change the window size
/// 2. The expression grows it by X amount
/// 3. We don't know
///
/// # Arguments
///
/// * `expr` the expression to examine
///
/// # Returns
///
/// The effect on the limit
fn get_limit_effect(expr: &Arc<dyn WindowExpr>) -> LimitEffect {
    // White list aggregates
    if expr.as_any().is::<PlainAggregateWindowExpr>()
        || expr.as_any().is::<SlidingAggregateWindowExpr>()
    {
        return LimitEffect::None;
    }

    // Grab the window function
    let Some(swe) = expr.as_any().downcast_ref::<StandardWindowExpr>() else {
        return LimitEffect::Unknown; // should be only remaining type
    };
    let swfe = swe.get_standard_func_expr();
    let Some(udf) = swfe.as_any().downcast_ref::<WindowUDFExpr>() else {
        return LimitEffect::Unknown; // should be only remaining type
    };
    udf.limit_effect()
}

fn bound_to_usize(bound: &WindowFrameBound) -> Option<usize> {
    match bound {
        WindowFrameBound::Preceding(_) => Some(0),
        WindowFrameBound::CurrentRow => Some(0),
        WindowFrameBound::Following(ScalarValue::UInt64(Some(scalar))) => {
            Some(*scalar as usize)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion_common::ScalarValue;
    use datafusion_expr::Operator;
    use datafusion_expr::WindowFrame;
    use datafusion_expr::{WindowFrameBound, WindowFrameUnits, WindowUDF};
    use datafusion_functions_window::row_number::row_number_udwf;
    use datafusion_physical_expr::PhysicalExpr;
    use datafusion_physical_expr::expressions::{BinaryExpr, Column, col, lit};
    use datafusion_physical_expr::window::StandardWindowExpr;
    use datafusion_physical_expr_common::sort_expr::{LexOrdering, PhysicalSortExpr};
    use datafusion_physical_plan::InputOrderMode;
    use datafusion_physical_plan::Partitioning;
    use datafusion_physical_plan::coalesce_partitions::CoalescePartitionsExec;
    use datafusion_physical_plan::displayable;
    use datafusion_physical_plan::limit::{GlobalLimitExec, LocalLimitExec};
    use datafusion_physical_plan::placeholder_row::PlaceholderRowExec;
    use datafusion_physical_plan::projection::ProjectionExec;
    use datafusion_physical_plan::repartition::RepartitionExec;
    use datafusion_physical_plan::windows::{
        BoundedWindowAggExec, create_udwf_window_expr,
    };
    use insta::assert_snapshot;

    fn plan_str(plan: &dyn ExecutionPlan) -> String {
        displayable(plan).indent(true).to_string()
    }

    fn schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
        ]))
    }

    fn ordered_by_a(
        input: &Arc<dyn ExecutionPlan>,
    ) -> datafusion_common::Result<LexOrdering> {
        let s = input.schema();
        Ok(
            LexOrdering::new(vec![PhysicalSortExpr::new_default(col("a", &s)?).asc()])
                .unwrap(),
        )
    }

    /// Wrap `input` in `SortExec -> BoundedWindowAggExec(udwf)`, both ordered by `a`.
    fn sort_then_window(
        udwf: &Arc<WindowUDF>,
        name: &str,
        input: Arc<dyn ExecutionPlan>,
        input_order_mode: InputOrderMode,
    ) -> datafusion_common::Result<Arc<dyn ExecutionPlan>> {
        let ordering = ordered_by_a(&input)?;
        let sort: Arc<dyn ExecutionPlan> =
            Arc::new(SortExec::new(ordering, input).with_preserve_partitioning(true));
        window_over(udwf, name, sort, input_order_mode)
    }

    /// The frame ends at the current row, so the window adds no lookahead of its own
    /// and the fetch a test asserts on comes only from what the rule carried down.
    fn window_over(
        udwf: &Arc<WindowUDF>,
        name: &str,
        input: Arc<dyn ExecutionPlan>,
        input_order_mode: InputOrderMode,
    ) -> datafusion_common::Result<Arc<dyn ExecutionPlan>> {
        let s = input.schema();
        let ordering = ordered_by_a(&input)?;

        let window_expr = Arc::new(StandardWindowExpr::new(
            create_udwf_window_expr(udwf, &[], &s, name.to_string(), false)?,
            &[],
            ordering.as_ref(),
            Arc::new(WindowFrame::new_bounds(
                WindowFrameUnits::Rows,
                WindowFrameBound::Preceding(ScalarValue::UInt64(None)),
                WindowFrameBound::CurrentRow,
            )),
        ));

        Ok(Arc::new(BoundedWindowAggExec::try_new(
            vec![window_expr],
            input,
            input_order_mode,
            true,
        )?))
    }

    /// Build: LocalLimitExec or GlobalLimitExec → BoundedWindowAggExec(row_number) → SortExec
    fn build_window_plan(
        use_local_limit: bool,
    ) -> datafusion_common::Result<Arc<dyn ExecutionPlan>> {
        let input: Arc<dyn ExecutionPlan> = Arc::new(PlaceholderRowExec::new(schema()));
        let window = sort_then_window(
            &row_number_udwf(),
            "row_number",
            input,
            InputOrderMode::Sorted,
        )?;

        Ok(if use_local_limit {
            Arc::new(LocalLimitExec::new(window, 100))
        } else {
            Arc::new(GlobalLimitExec::new(window, 0, Some(100)))
        })
    }

    fn optimize(plan: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        let mut config = ConfigOptions::new();
        config.optimizer.enable_window_limits = true;
        LimitPushPastWindows::new().optimize(plan, &config).unwrap()
    }

    /// The plan on both sides of the rule, in the shape `OptimizationTest` in
    /// the core tests prints: a test that claims the rule left the plan alone
    /// then shows that as two identical halves.
    fn both_sides(plan: Arc<dyn ExecutionPlan>) -> String {
        let input = indented(plan.as_ref());
        let output = indented(optimize(plan).as_ref());
        format!("input:\n{input}output:\n{output}")
    }

    fn indented(plan: &dyn ExecutionPlan) -> String {
        plan_str(plan)
            .lines()
            .flat_map(|line| ["  ", line, "\n"])
            .collect()
    }

    /// GlobalLimitExec above a windowed sort should push fetch into the SortExec.
    #[test]
    fn global_limit_pushes_past_window() {
        let plan = build_window_plan(false).unwrap();
        let optimized = optimize(plan);
        assert_snapshot!(plan_str(optimized.as_ref()), @r#"
        GlobalLimitExec: skip=0, fetch=100
          BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
            SortExec: TopK(fetch=100), expr=[a@0 ASC], preserve_partitioning=[true]
              PlaceholderRowExec
        "#);
    }

    /// LocalLimitExec above a windowed sort should also push fetch into the SortExec.
    /// This is the case in distributed execution where GlobalLimitExec becomes LocalLimitExec.
    #[test]
    fn local_limit_pushes_past_window() {
        let plan = build_window_plan(true).unwrap();
        let optimized = optimize(plan);
        assert_snapshot!(plan_str(optimized.as_ref()), @r#"
        LocalLimitExec: fetch=100
          BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
            SortExec: TopK(fetch=100), expr=[a@0 ASC], preserve_partitioning=[true]
              PlaceholderRowExec
        "#);
    }

    fn hash_repartition(partitions: usize) -> Arc<dyn ExecutionPlan> {
        let input: Arc<dyn ExecutionPlan> = Arc::new(PlaceholderRowExec::new(schema()));
        let s = input.schema();
        let hash = Partitioning::Hash(vec![col("a", &s).unwrap()], partitions);
        Arc::new(RepartitionExec::try_new(input, hash).unwrap())
    }

    /// The window reads each partition of its input on its own, so a fetch on a
    /// sort that keeps more than one of them does not bound what it needs.
    #[test]
    fn a_partitioned_sort_does_not_take_the_fetch() {
        let window = sort_then_window(
            &row_number_udwf(),
            "row_number",
            hash_repartition(4),
            InputOrderMode::Sorted,
        )
        .unwrap();
        let plan: Arc<dyn ExecutionPlan> =
            Arc::new(GlobalLimitExec::new(window, 0, Some(100)));
        assert_snapshot!(both_sides(plan), @r#"
        input:
          GlobalLimitExec: skip=0, fetch=100
            BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
              SortExec: expr=[a@0 ASC], preserve_partitioning=[true]
                RepartitionExec: partitioning=Hash([a@0], 4), input_partitions=1
                  PlaceholderRowExec
        output:
          GlobalLimitExec: skip=0, fetch=100
            BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
              SortExec: expr=[a@0 ASC], preserve_partitioning=[true]
                RepartitionExec: partitioning=Hash([a@0], 4), input_partitions=1
                  PlaceholderRowExec
        "#);
    }

    /// It is the partition count that blocks the pushdown, not the repartition.
    #[test]
    fn a_sort_with_one_output_partition_still_takes_the_fetch() {
        let window = sort_then_window(
            &row_number_udwf(),
            "row_number",
            hash_repartition(1),
            InputOrderMode::Sorted,
        )
        .unwrap();
        let plan: Arc<dyn ExecutionPlan> =
            Arc::new(GlobalLimitExec::new(window, 0, Some(100)));
        assert_snapshot!(both_sides(plan), @r#"
        input:
          GlobalLimitExec: skip=0, fetch=100
            BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
              SortExec: expr=[a@0 ASC], preserve_partitioning=[true]
                RepartitionExec: partitioning=Hash([a@0], 1), input_partitions=1
                  PlaceholderRowExec
        output:
          GlobalLimitExec: skip=0, fetch=100
            BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
              SortExec: TopK(fetch=100), expr=[a@0 ASC], preserve_partitioning=[true]
                RepartitionExec: partitioning=Hash([a@0], 1), input_partitions=1
                  PlaceholderRowExec
        "#);
    }

    /// A merge emits its input's first rows in order from one partition, so it
    /// takes the fetch however many partitions it reads.
    #[test]
    fn a_merge_below_a_window_still_takes_the_fetch() {
        let input = hash_repartition(4);
        let ordering = ordered_by_a(&input).unwrap();
        let sort: Arc<dyn ExecutionPlan> = Arc::new(
            SortExec::new(ordering.clone(), input).with_preserve_partitioning(true),
        );
        let merge: Arc<dyn ExecutionPlan> =
            Arc::new(SortPreservingMergeExec::new(ordering, sort));
        let window = window_over(
            &row_number_udwf(),
            "row_number",
            merge,
            InputOrderMode::Sorted,
        )
        .unwrap();
        let plan: Arc<dyn ExecutionPlan> =
            Arc::new(GlobalLimitExec::new(window, 0, Some(100)));
        assert_snapshot!(both_sides(plan), @r#"
        input:
          GlobalLimitExec: skip=0, fetch=100
            BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
              SortPreservingMergeExec: [a@0 ASC]
                SortExec: expr=[a@0 ASC], preserve_partitioning=[true]
                  RepartitionExec: partitioning=Hash([a@0], 4), input_partitions=1
                    PlaceholderRowExec
        output:
          GlobalLimitExec: skip=0, fetch=100
            BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
              SortPreservingMergeExec: [a@0 ASC], fetch=100
                SortExec: expr=[a@0 ASC], preserve_partitioning=[true]
                  RepartitionExec: partitioning=Hash([a@0], 4), input_partitions=1
                    PlaceholderRowExec
        "#);
    }

    fn ordered_by(
        input: &Arc<dyn ExecutionPlan>,
        columns: &[&str],
    ) -> datafusion_common::Result<LexOrdering> {
        let s = input.schema();
        let exprs = columns
            .iter()
            .map(|c| Ok(PhysicalSortExpr::new_default(col(c, &s)?).asc()))
            .collect::<datafusion_common::Result<Vec<_>>>()?;
        Ok(LexOrdering::new(exprs).unwrap())
    }

    fn partitioned_window(
        input: Arc<dyn ExecutionPlan>,
        columns: &[&str],
        name: &str,
    ) -> datafusion_common::Result<Arc<dyn ExecutionPlan>> {
        let s = input.schema();
        let partition_by = columns
            .iter()
            .map(|c| col(c, &s))
            .collect::<datafusion_common::Result<Vec<_>>>()?;

        let window_expr = Arc::new(StandardWindowExpr::new(
            create_udwf_window_expr(
                &row_number_udwf(),
                &[],
                &s,
                name.to_string(),
                false,
            )?,
            &partition_by,
            &[],
            Arc::new(WindowFrame::new_bounds(
                WindowFrameUnits::Rows,
                WindowFrameBound::Preceding(ScalarValue::UInt64(None)),
                WindowFrameBound::CurrentRow,
            )),
        ));

        Ok(Arc::new(BoundedWindowAggExec::try_new(
            vec![window_expr],
            input,
            InputOrderMode::Sorted,
            true,
        )?))
    }

    /// The sort is ordered by the same columns the window partitions by, so the
    /// window can read it in order.
    fn sort_then_partitioned_window(
        input: Arc<dyn ExecutionPlan>,
        columns: &[&str],
    ) -> datafusion_common::Result<Arc<dyn ExecutionPlan>> {
        let ordering = ordered_by(&input, columns)?;
        let sort: Arc<dyn ExecutionPlan> =
            Arc::new(SortExec::new(ordering, input).with_preserve_partitioning(true));
        partitioned_window(sort, columns, "row_number")
    }

    /// A merge that orders the window's partitions apart makes the fetch a bound
    /// on what the window reads after all.
    #[test]
    fn a_merge_that_orders_the_partitions_apart_takes_the_fetch() {
        let window = sort_then_partitioned_window(hash_repartition(4), &["a"]).unwrap();
        let ordering = ordered_by(&window, &["a"]).unwrap();
        let plan: Arc<dyn ExecutionPlan> = Arc::new(
            SortPreservingMergeExec::new(ordering, window).with_fetch(Some(100)),
        );
        assert_snapshot!(both_sides(plan), @r#"
        input:
          SortPreservingMergeExec: [a@0 ASC], fetch=100
            BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
              SortExec: expr=[a@0 ASC], preserve_partitioning=[true]
                RepartitionExec: partitioning=Hash([a@0], 4), input_partitions=1
                  PlaceholderRowExec
        output:
          SortPreservingMergeExec: [a@0 ASC], fetch=100
            BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
              SortExec: TopK(fetch=100), expr=[a@0 ASC], preserve_partitioning=[true]
                RepartitionExec: partitioning=Hash([a@0], 4), input_partitions=1
                  PlaceholderRowExec
        "#);
    }

    /// The merge orders by `a` while the window partitions by `a, b`: within one
    /// value of `a` it may emit the partitions in any order.
    #[test]
    fn a_merge_that_leaves_partitions_tied_does_not() {
        let window =
            sort_then_partitioned_window(hash_on_a_and_b(), &["a", "b"]).unwrap();
        let ordering = ordered_by(&window, &["a"]).unwrap();
        let plan: Arc<dyn ExecutionPlan> = Arc::new(
            SortPreservingMergeExec::new(ordering, window).with_fetch(Some(100)),
        );
        assert_snapshot!(both_sides(plan), @r#"
        input:
          SortPreservingMergeExec: [a@0 ASC], fetch=100
            BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
              SortExec: expr=[a@0 ASC, b@1 ASC], preserve_partitioning=[true]
                RepartitionExec: partitioning=Hash([a@0, b@1], 4), input_partitions=1
                  PlaceholderRowExec
        output:
          SortPreservingMergeExec: [a@0 ASC], fetch=100
            BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
              SortExec: expr=[a@0 ASC, b@1 ASC], preserve_partitioning=[true]
                RepartitionExec: partitioning=Hash([a@0, b@1], 4), input_partitions=1
                  PlaceholderRowExec
        "#);
    }

    /// The check reads the merge's own input, so a second window below the
    /// first does not reach it.
    #[test]
    fn a_merge_over_stacked_windows_takes_the_fetch() {
        let lower = sort_then_partitioned_window(hash_repartition(4), &["a"]).unwrap();
        let upper = partitioned_window(lower, &["a"], "row_number_2").unwrap();
        let ordering = ordered_by(&upper, &["a"]).unwrap();
        let plan: Arc<dyn ExecutionPlan> =
            Arc::new(SortPreservingMergeExec::new(ordering, upper).with_fetch(Some(100)));
        assert_snapshot!(both_sides(plan), @r#"
        input:
          SortPreservingMergeExec: [a@0 ASC], fetch=100
            BoundedWindowAggExec: wdw=[row_number_2: Field { "row_number_2": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
              BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
                SortExec: expr=[a@0 ASC], preserve_partitioning=[true]
                  RepartitionExec: partitioning=Hash([a@0], 4), input_partitions=1
                    PlaceholderRowExec
        output:
          SortPreservingMergeExec: [a@0 ASC], fetch=100
            BoundedWindowAggExec: wdw=[row_number_2: Field { "row_number_2": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
              BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
                SortExec: TopK(fetch=100), expr=[a@0 ASC], preserve_partitioning=[true]
                  RepartitionExec: partitioning=Hash([a@0], 4), input_partitions=1
                    PlaceholderRowExec
        "#);
    }

    fn hash_on_a_and_b() -> Arc<dyn ExecutionPlan> {
        let s = schema();
        let input: Arc<dyn ExecutionPlan> = Arc::new(PlaceholderRowExec::new(schema()));
        let hash =
            Partitioning::Hash(vec![col("a", &s).unwrap(), col("b", &s).unwrap()], 4);
        Arc::new(RepartitionExec::try_new(input, hash).unwrap())
    }

    fn merge_with_fetch(input: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        let ordering = ordered_by(&input, &["a"]).unwrap();
        Arc::new(SortPreservingMergeExec::new(ordering, input).with_fetch(Some(100)))
    }

    /// A `CoalescePartitionsExec` between the merge and the window leaves the
    /// merge's input without a hash partitioning, so no ordering covers it.
    #[test]
    fn an_unordered_node_under_the_merge_blocks_the_pushdown() {
        let window = sort_then_partitioned_window(hash_repartition(4), &["a"]).unwrap();
        let coalesce: Arc<dyn ExecutionPlan> =
            Arc::new(CoalescePartitionsExec::new(window));
        assert_snapshot!(both_sides(merge_with_fetch(coalesce)), @r#"
        input:
          SortPreservingMergeExec: [a@0 ASC], fetch=100
            CoalescePartitionsExec
              BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
                SortExec: expr=[a@0 ASC], preserve_partitioning=[true]
                  RepartitionExec: partitioning=Hash([a@0], 4), input_partitions=1
                    PlaceholderRowExec
        output:
          SortPreservingMergeExec: [a@0 ASC], fetch=100
            CoalescePartitionsExec
              BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
                SortExec: expr=[a@0 ASC], preserve_partitioning=[true]
                  RepartitionExec: partitioning=Hash([a@0], 4), input_partitions=1
                    PlaceholderRowExec
        "#);
    }

    /// The shape `SELECT ..., <expr> AS <name>` plans to.
    fn projection_adding(
        input: Arc<dyn ExecutionPlan>,
        expr: Arc<dyn PhysicalExpr>,
        name: &str,
    ) -> Arc<dyn ExecutionPlan> {
        let s = input.schema();
        let mut exprs: Vec<(Arc<dyn PhysicalExpr>, String)> = s
            .fields()
            .iter()
            .enumerate()
            .map(|(index, field)| {
                (
                    Arc::new(Column::new(field.name(), index)) as Arc<dyn PhysicalExpr>,
                    field.name().to_string(),
                )
            })
            .collect();
        exprs.push((expr, name.to_string()));
        Arc::new(ProjectionExec::try_new(exprs, input).unwrap())
    }

    /// The projection puts `a` and its alias in one equivalence class, so the
    /// ordering is read as the hash key. The `topk_repartition` benchmark plans
    /// this.
    #[test]
    fn a_merge_ordered_by_an_alias_above_a_projection_takes_the_fetch() {
        let window = sort_then_partitioned_window(hash_repartition(4), &["a"]).unwrap();
        let s = window.schema();
        let projection = projection_adding(window, col("a", &s).unwrap(), "a2");
        let ordering = ordered_by(&projection, &["a2"]).unwrap();
        let plan: Arc<dyn ExecutionPlan> = Arc::new(
            SortPreservingMergeExec::new(ordering, projection).with_fetch(Some(100)),
        );
        assert_snapshot!(both_sides(plan), @r#"
        input:
          SortPreservingMergeExec: [a2@3 ASC], fetch=100
            ProjectionExec: expr=[a@0 as a, b@1 as b, row_number@2 as row_number, a@0 as a2]
              BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
                SortExec: expr=[a@0 ASC], preserve_partitioning=[true]
                  RepartitionExec: partitioning=Hash([a@0], 4), input_partitions=1
                    PlaceholderRowExec
        output:
          SortPreservingMergeExec: [a2@3 ASC], fetch=100
            ProjectionExec: expr=[a@0 as a, b@1 as b, row_number@2 as row_number, a@0 as a2]
              BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
                SortExec: TopK(fetch=100), expr=[a@0 ASC], preserve_partitioning=[true]
                  RepartitionExec: partitioning=Hash([a@0], 4), input_partitions=1
                    PlaceholderRowExec
        "#);
    }

    /// `a2` is `a`, so `[a, a2]` leaves the hash key `b` uncovered, two
    /// expressions or not.
    #[test]
    fn a_merge_ordered_by_an_alias_of_a_key_does_not_cover_the_other_key() {
        let window =
            sort_then_partitioned_window(hash_on_a_and_b(), &["a", "b"]).unwrap();
        let s = window.schema();
        let projection = projection_adding(window, col("a", &s).unwrap(), "a2");
        let ordering = ordered_by(&projection, &["a", "a2"]).unwrap();
        let plan: Arc<dyn ExecutionPlan> = Arc::new(
            SortPreservingMergeExec::new(ordering, projection).with_fetch(Some(100)),
        );
        assert_snapshot!(both_sides(plan), @r#"
        input:
          SortPreservingMergeExec: [a@0 ASC, a2@3 ASC], fetch=100
            ProjectionExec: expr=[a@0 as a, b@1 as b, row_number@2 as row_number, a@0 as a2]
              BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
                SortExec: expr=[a@0 ASC, b@1 ASC], preserve_partitioning=[true]
                  RepartitionExec: partitioning=Hash([a@0, b@1], 4), input_partitions=1
                    PlaceholderRowExec
        output:
          SortPreservingMergeExec: [a@0 ASC, a2@3 ASC], fetch=100
            ProjectionExec: expr=[a@0 as a, b@1 as b, row_number@2 as row_number, a@0 as a2]
              BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
                SortExec: expr=[a@0 ASC, b@1 ASC], preserve_partitioning=[true]
                  RepartitionExec: partitioning=Hash([a@0, b@1], 4), input_partitions=1
                    PlaceholderRowExec
        "#);
    }

    /// `b % 2` leaves rows whose `b` differs tied. The rule does not tell which
    /// expressions over a key preserve it, so only the key itself covers it.
    #[test]
    fn a_merge_ordered_by_an_expression_of_a_key_blocks_the_pushdown() {
        let window =
            sort_then_partitioned_window(hash_on_a_and_b(), &["a", "b"]).unwrap();
        let s = window.schema();
        let modulo = Arc::new(BinaryExpr::new(
            col("b", &s).unwrap(),
            Operator::Modulo,
            lit(2_i64),
        )) as Arc<dyn PhysicalExpr>;
        let projection = projection_adding(window, modulo, "b2");
        let ordering = ordered_by(&projection, &["a", "b2"]).unwrap();
        let plan: Arc<dyn ExecutionPlan> = Arc::new(
            SortPreservingMergeExec::new(ordering, projection).with_fetch(Some(100)),
        );
        assert_snapshot!(both_sides(plan), @r#"
        input:
          SortPreservingMergeExec: [a@0 ASC, b2@3 ASC], fetch=100
            ProjectionExec: expr=[a@0 as a, b@1 as b, row_number@2 as row_number, b@1 % 2 as b2]
              BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
                SortExec: expr=[a@0 ASC, b@1 ASC], preserve_partitioning=[true]
                  RepartitionExec: partitioning=Hash([a@0, b@1], 4), input_partitions=1
                    PlaceholderRowExec
        output:
          SortPreservingMergeExec: [a@0 ASC, b2@3 ASC], fetch=100
            ProjectionExec: expr=[a@0 as a, b@1 as b, row_number@2 as row_number, b@1 % 2 as b2]
              BoundedWindowAggExec: wdw=[row_number: Field { "row_number": UInt64 }, frame: ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW], mode=[Sorted]
                SortExec: expr=[a@0 ASC, b@1 ASC], preserve_partitioning=[true]
                  RepartitionExec: partitioning=Hash([a@0, b@1], 4), input_partitions=1
                    PlaceholderRowExec
        "#);
    }
}
