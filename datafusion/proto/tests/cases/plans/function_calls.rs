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

//! Every built-in aggregate and window function, as SQL: a plan that went through
//! protobuf returns the rows of the plan that did not.

use std::collections::BTreeSet;
use std::sync::Arc;

use datafusion::arrow::array::{
    ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray,
};
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::physical_plan::{ExecutionPlan, collect};
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_common::Result;
use datafusion_proto::bytes::{physical_plan_from_bytes, physical_plan_to_bytes};

/// Frames of each unit and with each kind of bound. The first one is the default.
const FRAMES: [&str; 8] = [
    "",
    "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW",
    "ROWS BETWEEN 2 PRECEDING AND 1 FOLLOWING",
    "ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING",
    "RANGE BETWEEN 1 PRECEDING AND 2 FOLLOWING",
    "RANGE BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING",
    "GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW",
    "GROUPS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING",
];

/// The aggregates whose value depends on the order of their input.
const ORDERED: [&str; 5] = [
    "array_agg",
    "first_value",
    "last_value",
    "nth_value",
    "string_agg",
];

/// Arguments for a function, over the columns of [`context`].
fn arguments(function: &str) -> &'static str {
    match function {
        "covar_samp" | "covar_pop" | "corr" => "a, b",
        name if name.starts_with("regr_") => "a, b",
        "approx_percentile_cont" | "percentile_cont" => "a, 0.3",
        "approx_percentile_cont_with_weight" => "a, w, 0.3",
        "string_agg" => "s, '-'",
        "bit_and" | "bit_or" | "bit_xor" | "approx_distinct" => "w",
        "bool_and" | "bool_or" => "f",
        "nth_value" => "a, 2",
        "ntile" => "3",
        "lead" | "lag" => "a, 2, -1",
        "row_number" | "rank" | "dense_rank" | "percent_rank" | "cume_dist" => "",
        _ => "a",
    }
}

/// A table `t` with NULLs in every argument, and ties in `k`.
fn context() -> Result<SessionContext> {
    let n = 12_i64;
    let batch = RecordBatch::try_from_iter(vec![
        (
            "id",
            Arc::new(Int64Array::from_iter_values((0..n).map(|i| i * 5 % n))) as ArrayRef,
        ),
        (
            "k",
            Arc::new(Int64Array::from_iter_values((0..n).map(|i| i * 5 % n / 2))),
        ),
        (
            "g",
            Arc::new(Int64Array::from_iter_values((0..n).map(|i| i % 2))),
        ),
        (
            "a",
            Arc::new(Float64Array::from_iter(
                (0..n).map(|i| (i % 4 != 1).then_some((i * 7 % 5) as f64)),
            )),
        ),
        (
            "b",
            Arc::new(Float64Array::from_iter(
                (0..n).map(|i| (i % 5 != 2).then_some((i * i % 7) as f64)),
            )),
        ),
        (
            "w",
            Arc::new(Int64Array::from_iter(
                (0..n).map(|i| (i % 6 != 3).then_some(i * 3 % 8 + 1)),
            )),
        ),
        (
            "s",
            Arc::new(StringArray::from_iter(
                (0..n).map(|i| (i % 4 != 2).then(|| format!("s{}", i * 7 % 5))),
            )),
        ),
        (
            "f",
            Arc::new(BooleanArray::from_iter(
                (0..n).map(|i| (i % 5 != 4).then_some(i % 3 != 0)),
            )),
        ),
    ])?;
    let ctx =
        SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1));
    ctx.register_batch("t", batch)?;
    Ok(ctx)
}

async fn rows(plan: Arc<dyn ExecutionPlan>, ctx: &SessionContext) -> Result<String> {
    let batches = collect(plan, ctx.task_ctx()).await?;
    Ok(pretty_format_batches(&batches)?.to_string())
}

/// Runs the query with its plan and with the plan after a round trip. Returns the text
/// of the plan, or `None` for a combination that is not supported without a round trip.
async fn check(sql: &str, ctx: &SessionContext) -> Result<Option<String>> {
    let Ok(query) = ctx.sql(sql).await else {
        return Ok(None);
    };
    let Ok(plan) = query.create_physical_plan().await else {
        return Ok(None);
    };
    // Serialized before it runs, because running a plan can fill its dynamic filters.
    let text = format!("{plan:?}");
    let bytes = physical_plan_to_bytes(Arc::clone(&plan))?;
    let Ok(expected) = rows(plan, ctx).await else {
        return Ok(None);
    };
    let returned = physical_plan_from_bytes(&bytes, ctx.task_ctx().as_ref())?;
    assert_eq!(expected, rows(returned, ctx).await?, "{sql}");
    Ok(Some(text))
}

#[tokio::test]
async fn roundtrip_every_aggregate_function() -> Result<()> {
    let ctx = context()?;
    let functions = ctx.state().aggregate_functions().clone();
    let mut missing = BTreeSet::new();
    for function in functions.values() {
        let name = function.name();
        let args = arguments(name);
        let mut calls = vec![
            format!("{name}({args})"),
            format!("{name}(DISTINCT {args})"),
            format!("{name}({args}) IGNORE NULLS"),
            format!("{name}({args}) RESPECT NULLS"),
            format!("{name}({args}) FILTER (WHERE id > 3)"),
            format!("{name}(0.3) WITHIN GROUP (ORDER BY a DESC)"),
        ];
        if ORDERED.contains(&name) {
            calls.push(format!("{name}({args} ORDER BY id DESC)"));
            calls.push(format!("{name}({args} ORDER BY k NULLS FIRST, b DESC)"));
            calls.push(format!("{name}({args} ORDER BY id DESC) IGNORE NULLS"));
        }
        let mut ran = false;
        for call in calls {
            for from in ["t", "(SELECT * FROM t ORDER BY id LIMIT 100)"] {
                let sql = format!("SELECT {call} FROM {from} GROUP BY g");
                ran |= check(&sql, &ctx).await?.is_some();
            }
        }
        if !ran {
            missing.insert(name.to_string());
        }
    }
    // It is planned as an expression over the group keys.
    assert_eq!(missing, BTreeSet::from(["grouping".to_string()]));
    Ok(())
}

#[tokio::test]
async fn roundtrip_every_window_function() -> Result<()> {
    let ctx = context()?;
    let state = ctx.state();
    let aggregates = state.aggregate_functions().values().map(|f| f.name());
    let windows = state.window_functions().values().map(|f| f.name());
    let names: BTreeSet<_> = aggregates.chain(windows).map(str::to_string).collect();
    let mut missing = BTreeSet::new();
    let mut reversed = BTreeSet::new();
    for name in names {
        let args = arguments(&name);
        let plain = format!("{name}({args})");
        let mut calls: Vec<_> = FRAMES.iter().map(|f| (plain.clone(), *f)).collect();
        for call in [
            format!("{name}(DISTINCT {args})"),
            format!("{plain} IGNORE NULLS"),
            format!("{plain} RESPECT NULLS"),
            format!("{plain} FILTER (WHERE id > 3)"),
            format!("{plain} FILTER (WHERE id > 3) IGNORE NULLS"),
        ] {
            calls.push((call.clone(), FRAMES[1]));
            calls.push((call, FRAMES[2]));
        }
        let mut ran = false;
        for (call, frame) in calls {
            let over = format!("OVER (PARTITION BY g ORDER BY k {frame})");
            let sql = format!("SELECT id, {call} {over} FROM t");
            ran |= check(&sql, &ctx).await?.is_some();

            // The second window makes the planner compute the first one in reverse.
            let over = format!("OVER (ORDER BY k DESC {frame})");
            let sql = format!(
                "SELECT id, {call} {over}, sum(id) OVER (ORDER BY k) \
                 FROM (SELECT * FROM t ORDER BY k LIMIT 100)"
            );
            if let Some(plan) = check(&sql, &ctx).await? {
                ran = true;
                if plan.contains("is_reversed: true") {
                    reversed.insert(name.clone());
                }
            }
        }
        if !ran {
            missing.insert(name);
        }
    }
    assert_eq!(missing, BTreeSet::from(["grouping".to_string()]));
    for name in ORDERED.iter().chain(&["lag", "lead"]) {
        assert!(reversed.contains(*name), "{name} in {reversed:?}");
    }
    Ok(())
}
