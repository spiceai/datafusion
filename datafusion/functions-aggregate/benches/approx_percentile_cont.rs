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

//! `approx_percentile_cont`'s update of one 8192-row batch: ungrouped, and per
//! group through `GroupsAccumulatorAdapter`, as `GROUP BY` runs it.

use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array};
use arrow::datatypes::DataType;
use criterion::{Criterion, criterion_group, criterion_main};
use datafusion_expr::{Accumulator, GroupsAccumulator};
use datafusion_functions_aggregate::approx_percentile_cont::ApproxPercentileAccumulator;
use datafusion_functions_aggregate_common::aggregate::groups_accumulator::GroupsAccumulatorAdapter;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const BATCH_ROWS: usize = 8192;

/// A batch by name: integer durations, as a cast integer column holds, and
/// fractional ones.
fn batches() -> Vec<(&'static str, ArrayRef)> {
    let mut rng = StdRng::seed_from_u64(42);
    let durations: Float64Array = (0..BATCH_ROWS)
        .map(|_| Some(rng.random_range(0..5_000) as f64))
        .collect();
    let fractions: Float64Array = (0..BATCH_ROWS)
        .map(|_| Some(rng.random::<f64>() * 5_000.0))
        .collect();
    vec![
        ("integer durations", Arc::new(durations)),
        ("fractional durations", Arc::new(fractions)),
    ]
}

fn criterion_benchmark(c: &mut Criterion) {
    for (name, batch) in batches() {
        let values = std::slice::from_ref(&batch);
        c.bench_function(&format!("approx_percentile_cont {name}"), |b| {
            let mut accumulator =
                ApproxPercentileAccumulator::new(0.99, DataType::Float64);
            b.iter(|| accumulator.update_batch(values).unwrap())
        });
        for groups in [8, 64] {
            let mut rng = StdRng::seed_from_u64(7);
            let group_indices = (0..BATCH_ROWS)
                .map(|_| rng.random_range(0..groups))
                .collect::<Vec<_>>();
            c.bench_function(
                &format!("approx_percentile_cont {name} in {groups} groups"),
                |b| {
                    let mut accumulator = GroupsAccumulatorAdapter::new(|| {
                        Ok(Box::new(ApproxPercentileAccumulator::new(
                            0.99,
                            DataType::Float64,
                        )))
                    });
                    b.iter(|| {
                        accumulator
                            .update_batch(values, &group_indices, None, groups)
                            .unwrap()
                    })
                },
            );
        }
    }
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
