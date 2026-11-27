// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Sort Pushdown Optimization
//!
//! This optimizer attempts to push sort requirements down through the execution plan
//! tree to data sources that can natively handle them (e.g., by scanning files in
//! reverse order).
//!
//! ## How it works
//!
//! 1. Detects `SortExec` nodes in the plan
//! 2. Calls `try_pushdown_sort()` on the input to recursively push the sort requirement
//! 3. Each node type defines its own pushdown behavior:
//!    - **Transparent nodes** (CoalesceBatchesExec, RepartitionExec, etc.) delegate to
//!      their children and wrap the result
//!    - **Data sources** (DataSourceExec) check if they can optimize for the ordering
//!    - **Blocking nodes** return `Unsupported` to stop pushdown
//! 4. Based on the result:
//!    - `Exact`: Remove the Sort operator (data source guarantees perfect ordering)
//!    - `Inexact`: Keep Sort but use optimized input (enables early termination for TopK)
//!    - `Unsupported`: No change
//!
//! ## Capabilities
//!
//! - **Sort elimination**: when a data source's natural ordering satisfies the
//!   request, return `Exact` and remove the `SortExec` entirely. Preserves
//!   `fetch` (LIMIT) from the eliminated `SortExec` for early termination.
//! - **Statistics-based file sorting**: sort files within each partition by
//!   min/max statistics. When files are non-overlapping but listed in wrong
//!   order (e.g., alphabetical order ≠ sort key order), this fixes the ordering
//!   and enables sort elimination. Works for both single-partition and
//!   multi-partition plans with multi-file groups.
//! - **Reverse scan optimization**: when required sort is the reverse of the data source's
//!   natural ordering, enable reverse scanning (reading row groups in reverse order)
//! - **Prefix matching**: if data has ordering [A DESC, B ASC] and query needs
//!   [A DESC], the existing ordering satisfies the requirement (`Exact`).
//!   If the query needs [A ASC] (reverse of the prefix), a reverse scan is
//!   used (`Inexact`, `SortExec` retained)
//!
//! Related issue: <https://github.com/apache/datafusion/issues/17348>

use crate::PhysicalOptimizerRule;
use datafusion_common::Result;
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::{
    Transformed, TransformedResult, TreeNode, TreeNodeRecursion,
};
use datafusion_physical_plan::SortOrderPushdownResult;
use datafusion_physical_plan::buffer::BufferExec;
use datafusion_physical_plan::execution_plan::LimitBehavior;
use datafusion_physical_plan::limit::{GlobalLimitExec, LocalLimitExec};
use datafusion_physical_plan::repartition::RepartitionExec;
use datafusion_physical_plan::sorts::sort::SortExec;
use datafusion_physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion_physical_plan::{
    ChildrenPropertiesMode, ExecutionPlan, ExecutionPlanProperties,
    ReplaceChildrenOptions,
};
use std::sync::Arc;

/// `plan` limited to `fetch` rows, keeping a tighter limit it already has:
/// `with_fetch` replaces a node's limit rather than tightening it, so passing
/// `fetch` as is would loosen a source that already stops sooner.
fn with_fetch_at_most(
    plan: &Arc<dyn ExecutionPlan>,
    fetch: usize,
) -> Option<Arc<dyn ExecutionPlan>> {
    let fetch = plan.fetch().map_or(fetch, |existing| existing.min(fetch));
    plan.with_fetch(Some(fetch))
}

/// `plan` with `fetch` pushed down as a bound on its total output, or `None`
/// where nothing beneath it takes the fetch.
///
/// `with_fetch` on a plan with several output partitions limits each partition
/// separately. Where the caller already keeps at most `fetch` rows of the total,
/// as a `SortPreservingMergeExec` with that fetch does, the bound can also cross
/// a [`RepartitionExec`] whose input is a single partition: every output row
/// comes from that one stream, so its first `fetch` rows are enough. The descent
/// passes only through nodes that keep every row in their input's order.
fn with_total_fetch(
    plan: &Arc<dyn ExecutionPlan>,
    fetch: usize,
) -> Option<Arc<dyn ExecutionPlan>> {
    if let Some(fetched) = with_fetch_at_most(plan, fetch) {
        return Some(fetched);
    }
    let children = plan.children();
    let [child] = children.as_slice() else {
        return None;
    };
    let passes_rows_through = match plan.downcast_ref::<RepartitionExec>() {
        Some(repartition) => {
            repartition.input().output_partitioning().partition_count() == 1
        }
        None => {
            plan.limit_behavior() == LimitBehavior::MoveToInput
                && plan.maintains_input_order().first() == Some(&true)
        }
    };
    if !passes_rows_through {
        return None;
    }
    let child = with_total_fetch(child, fetch)?;
    Arc::clone(plan)
        .replace_children(
            vec![child],
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
        .ok()
}

/// A PhysicalOptimizerRule that attempts to push down sort requirements to data sources.
///
/// See module-level documentation for details.
#[derive(Debug, Clone, Default)]
pub struct PushdownSort;

impl PushdownSort {
    pub fn new() -> Self {
        Self {}
    }
}

impl PhysicalOptimizerRule for PushdownSort {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // Check if sort pushdown optimization is enabled
        if !config.optimizer.enable_sort_pushdown {
            return Ok(plan);
        }

        let buffer_capacity = config.execution.sort_pushdown_buffer_capacity;

        // Use transform_down to find and optimize all SortExec nodes (including nested ones)
        // Also handles SPM → SortExec pattern to insert BufferExec when sort is eliminated
        plan.transform_down(|plan: Arc<dyn ExecutionPlan>| {
            // Pattern 1: SPM → SortExec(preserve_partitioning)
            // When we eliminate the SortExec, SPM loses its memory buffer and reads
            // directly from I/O-bound sources. Insert a BufferExec to compensate.
            if let Some(spm) = plan.downcast_ref::<SortPreservingMergeExec>()
                && let Some(sort_child) = spm.input().downcast_ref::<SortExec>()
                && sort_child.preserve_partitioning()
            {
                let sort_input = Arc::clone(sort_child.input());
                if input_has_fetch(&sort_input)? {
                    return Ok(Transformed::no(plan));
                }
                let required_ordering = sort_child.expr();
                match sort_input.try_pushdown_sort(required_ordering)? {
                    SortOrderPushdownResult::Exact { inner } => {
                        // Preserve fetch (LIMIT) from the eliminated SortExec.
                        // Use LocalLimitExec (not Global) since input is multi-partition.
                        let inner = if let Some(fetch) = sort_child.fetch() {
                            // When the merge keeps at most `fetch` rows, the
                            // fetch bounds the total output of `inner`, not
                            // just each partition, and can be pushed further.
                            let fetched = if spm.fetch().is_some_and(|keep| keep <= fetch)
                            {
                                with_total_fetch(&inner, fetch)
                            } else {
                                with_fetch_at_most(&inner, fetch)
                            };
                            fetched.unwrap_or_else(|| {
                                Arc::new(LocalLimitExec::new(inner, fetch))
                            })
                        } else {
                            inner
                        };
                        // Insert BufferExec to replace SortExec's buffering role.
                        // SortExec buffered all data in memory; BufferExec provides
                        // bounded buffering so SPM doesn't stall on I/O.
                        let buffered: Arc<dyn ExecutionPlan> =
                            Arc::new(BufferExec::new(inner, buffer_capacity));
                        let new_spm =
                            SortPreservingMergeExec::new(spm.expr().clone(), buffered)
                                .with_fetch(spm.fetch());
                        return Ok(Transformed::yes(Arc::new(new_spm)));
                    }
                    SortOrderPushdownResult::Inexact { inner } => {
                        let new_sort = SortExec::new(required_ordering.clone(), inner)
                            .with_fetch(sort_child.fetch())
                            .with_preserve_partitioning(true);
                        let new_spm = SortPreservingMergeExec::new(
                            spm.expr().clone(),
                            Arc::new(new_sort),
                        )
                        .with_fetch(spm.fetch());
                        // The replacement already has the required
                        // `SortPreservingMergeExec` parent. Do not descend
                        // into its `SortExec` child and treat it as a
                        // standalone TopK.
                        return Ok(Transformed::new(
                            Arc::new(new_spm),
                            true,
                            TreeNodeRecursion::Jump,
                        ));
                    }
                    SortOrderPushdownResult::Unsupported => {
                        return Ok(Transformed::no(plan));
                    }
                }
            }

            // Pattern 2: Standalone SortExec (no SPM parent)
            let Some(sort_exec) = plan.downcast_ref::<SortExec>() else {
                return Ok(Transformed::no(plan));
            };

            let sort_input = Arc::clone(sort_exec.input());
            if input_has_fetch(&sort_input)? {
                return Ok(Transformed::no(plan));
            }
            let required_ordering = sort_exec.expr();

            // Try to push the sort requirement down through the plan tree
            // Each node type defines its own pushdown behavior via try_pushdown_sort()
            match sort_input.try_pushdown_sort(required_ordering)? {
                SortOrderPushdownResult::Exact { inner } => {
                    // Data source guarantees perfect ordering - remove the Sort operator.
                    //
                    // If the SortExec carried a fetch (LIMIT), we must preserve it.
                    // First try pushing the limit into the source via `with_fetch()`.
                    // If the source doesn't support `with_fetch`, preserve whether
                    // the limit applies to each partition or to the entire input.
                    if let Some(fetch) = sort_exec.fetch() {
                        let inner =
                            with_fetch_at_most(&inner, fetch).unwrap_or_else(|| {
                                if sort_exec.preserve_partitioning() {
                                    Arc::new(LocalLimitExec::new(inner, fetch))
                                } else {
                                    Arc::new(GlobalLimitExec::new(inner, 0, Some(fetch)))
                                }
                            });
                        Ok(Transformed::yes(inner))
                    } else {
                        Ok(Transformed::yes(inner))
                    }
                }
                SortOrderPushdownResult::Inexact { inner } => {
                    // Data source is optimized for the ordering but not perfectly sorted
                    // Keep the Sort operator but use the optimized input
                    // Benefits: TopK queries can terminate early, better cache locality
                    // A standalone multi-partition TopK still needs a global
                    // merge; otherwise a later coalesce can concatenate
                    // locally sorted partitions.
                    let preserve_partitioning = sort_exec.preserve_partitioning();
                    let needs_global_topk =
                        preserve_partitioning && sort_exec.fetch().is_some();
                    let input_partitions = inner.output_partitioning().partition_count();
                    let new_sort: Arc<dyn ExecutionPlan> = Arc::new(
                        SortExec::new(required_ordering.clone(), inner)
                            .with_fetch(sort_exec.fetch())
                            .with_preserve_partitioning(preserve_partitioning),
                    );
                    if needs_global_topk && input_partitions > 1 {
                        let new_spm = SortPreservingMergeExec::new(
                            required_ordering.clone(),
                            new_sort,
                        )
                        .with_fetch(sort_exec.fetch());
                        // Do not descend into the newly inserted
                        // `SortExec`, or this standalone branch will wrap it
                        // in another `SortPreservingMergeExec`.
                        Ok(Transformed::new(
                            Arc::new(new_spm),
                            true,
                            TreeNodeRecursion::Jump,
                        ))
                    } else {
                        Ok(Transformed::yes(new_sort))
                    }
                }
                SortOrderPushdownResult::Unsupported => {
                    // Cannot optimize for this ordering - no change
                    Ok(Transformed::no(plan))
                }
            }
        })
        .data()
    }

    fn name(&self) -> &str {
        "PushdownSort"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Whether a node below this sort has a fetch. A fetch keeps the first rows in the
/// input's current order, so changing that order would change which rows it keeps.
fn input_has_fetch(input: &Arc<dyn ExecutionPlan>) -> Result<bool> {
    input.exists(|node| Ok(node.fetch().is_some()))
}
