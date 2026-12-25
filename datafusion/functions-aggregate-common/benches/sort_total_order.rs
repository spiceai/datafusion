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

//! `sort_total_order` against the comparison sort by `f64::total_cmp` that
//! it replaces, over the inputs a t-digest takes in a batch.

use std::hint::black_box;

use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use datafusion_functions_aggregate_common::tdigest::sort_total_order;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Inputs by name: integers cast to floats, whose keys differ in two to five
/// bytes, and fractional values, whose keys differ in all eight.
fn inputs(len: usize) -> Vec<(&'static str, Vec<f64>)> {
    let mut rng = StdRng::seed_from_u64(42);
    let mut ints = |range: std::ops::Range<i64>| -> Vec<f64> {
        (0..len)
            .map(|_| rng.random_range(range.clone()) as f64)
            .collect()
    };
    let durations = ints(0..5_000);
    let durations_above_one = ints(2..5_000);
    let large_integers = ints(0..10_000_000);
    let fractions = (0..len).map(|_| rng.random::<f64>() * 1_000.0).collect();
    vec![
        ("integers below 5000", durations),
        ("integers 2 to 5000", durations_above_one),
        ("integers below 10M", large_integers),
        ("fractions", fractions),
    ]
}

fn criterion_benchmark(c: &mut Criterion) {
    for len in [128, 256, 512, 1_024, 2_048, 8_192] {
        for (name, values) in inputs(len) {
            let mut group = c.benchmark_group(format!("sort {name}"));
            group.bench_with_input(
                BenchmarkId::new("sort_unstable_by(total_cmp)", len),
                &values,
                |b, values| {
                    b.iter_batched_ref(
                        || values.clone(),
                        |values| values.sort_unstable_by(f64::total_cmp),
                        BatchSize::SmallInput,
                    )
                },
            );
            group.bench_with_input(
                BenchmarkId::new("sort_total_order", len),
                &values,
                |b, values| {
                    b.iter_batched_ref(
                        || values.clone(),
                        |values| sort_total_order(black_box(values)),
                        BatchSize::SmallInput,
                    )
                },
            );
            group.finish();
        }
    }
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
