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

//! An implementation of the [TDigest sketch algorithm] providing approximate
//! quantile calculations.
//!
//! The TDigest code in this module is modified from
//! <https://github.com/MnO2/t-digest>, itself a rust reimplementation of
//! [Facebook's Folly TDigest] implementation.
//!
//! Alterations include reduction of runtime heap allocations, broader type
//! support, (de-)serialization support, reduced type conversions and null value
//! tolerance.
//!
//! [TDigest sketch algorithm]: https://arxiv.org/abs/1902.04023
//! [Facebook's Folly TDigest]: https://github.com/facebook/folly/blob/main/folly/stats/TDigest.h

use arrow::datatypes::DataType;
use arrow::datatypes::Float64Type;
use datafusion_common::cast::as_primitive_array;
use datafusion_common::{DataFusionError, ScalarValue, exec_err};
use std::cmp::Ordering;
use std::mem::{size_of, size_of_val};

pub const DEFAULT_MAX_SIZE: usize = 100;

// Cast a non-null [`ScalarValue::Float64`] to an [`f64`], or
// panic.
macro_rules! cast_scalar_f64 {
    ($value:expr ) => {
        match &$value {
            ScalarValue::Float64(Some(v)) => *v,
            v => panic!("invalid type {}", v),
        }
    };
}

/// Centroid implementation to the cluster mentioned in the paper.
#[derive(Debug, PartialEq, Clone)]
pub struct Centroid {
    mean: f64,
    weight: f64,
}

impl Centroid {
    pub fn new(mean: f64, weight: f64) -> Self {
        Centroid { mean, weight }
    }

    #[inline]
    pub fn mean(&self) -> f64 {
        self.mean
    }

    #[inline]
    pub fn weight(&self) -> f64 {
        self.weight
    }

    pub fn add(&mut self, sum: f64, weight: f64) -> f64 {
        let new_sum = sum + self.weight * self.mean;
        let new_weight = self.weight + weight;
        self.weight = new_weight;
        self.mean = new_sum / new_weight;
        new_sum
    }

    pub fn cmp_mean(&self, other: &Self) -> Ordering {
        self.mean.total_cmp(&other.mean)
    }
}

impl Default for Centroid {
    fn default() -> Self {
        Centroid {
            mean: 0_f64,
            weight: 1_f64,
        }
    }
}

/// T-Digest to be operated on.
#[derive(Debug, PartialEq, Clone)]
pub struct TDigest {
    centroids: Vec<Centroid>,
    max_size: usize,
    sum: f64,
    count: f64,
    max: f64,
    min: f64,
}

impl TDigest {
    pub fn new(max_size: usize) -> Self {
        TDigest {
            centroids: Vec::new(),
            max_size,
            sum: 0.0,
            count: 0.0,
            max: f64::NAN,
            min: f64::NAN,
        }
    }

    #[expect(clippy::needless_pass_by_value)]
    pub fn new_with_centroid(max_size: usize, centroid: Centroid) -> Self {
        TDigest {
            centroids: vec![centroid.clone()],
            max_size,
            sum: centroid.mean * centroid.weight,
            count: centroid.weight,
            max: centroid.mean,
            min: centroid.mean,
        }
    }

    #[inline]
    pub fn count(&self) -> f64 {
        self.count
    }

    #[inline]
    pub fn max(&self) -> f64 {
        self.max
    }

    #[inline]
    pub fn min(&self) -> f64 {
        self.min
    }

    #[inline]
    pub fn max_size(&self) -> usize {
        self.max_size
    }

    /// The sum of all values ingested into this digest.
    #[inline]
    pub fn sum(&self) -> f64 {
        self.sum
    }

    /// The centroids that make up this digest, ordered by mean.
    ///
    /// Together with the [`Self::sum()`], [`Self::max_size()`],
    /// [`Self::count()`], [`Self::max()`], and [`Self::min()`] accessors this
    /// exposes the full serialized state of the digest without packing it into
    /// a [`ScalarValue`] list. See [`Self::try_from_parts()`] for the inverse.
    #[inline]
    pub fn centroids(&self) -> &[Centroid] {
        &self.centroids
    }

    /// Size in bytes including `Self`.
    pub fn size(&self) -> usize {
        size_of_val(self) + (size_of::<Centroid>() * self.centroids.capacity())
    }
}

impl Default for TDigest {
    fn default() -> Self {
        TDigest {
            centroids: Vec::new(),
            max_size: 100,
            sum: 0.0,
            count: 0.0,
            max: f64::NAN,
            min: f64::NAN,
        }
    }
}

impl TDigest {
    fn k_to_q(k: u64, d: usize) -> f64 {
        let k_div_d = k as f64 / d as f64;
        if k_div_d >= 0.5 {
            let base = 1.0 - k_div_d;
            1.0 - 2.0 * base * base
        } else {
            2.0 * k_div_d * k_div_d
        }
    }

    fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
        if lo.is_nan() || hi.is_nan() {
            return v;
        }

        // Handle the case where floating point precision causes min > max.
        let (min, max) = if lo > hi { (hi, lo) } else { (lo, hi) };

        v.clamp(min, max)
    }

    // public for testing in other modules
    pub fn merge_unsorted_f64(&self, unsorted_values: Vec<f64>) -> TDigest {
        let mut values = unsorted_values;
        sort_total_order(&mut values);
        self.merge_sorted_f64(&values)
    }

    pub fn merge_sorted_f64(&self, sorted_values: &[f64]) -> TDigest {
        #[cfg(debug_assertions)]
        debug_assert!(is_sorted(sorted_values), "unsorted input to TDigest");

        if sorted_values.is_empty() {
            return self.clone();
        }

        let mut result = TDigest::new(self.max_size());
        result.count = self.count() + sorted_values.len() as f64;

        let maybe_min = *sorted_values.first().unwrap();
        let maybe_max = *sorted_values.last().unwrap();

        if self.count() > 0.0 {
            result.min = self.min.min(maybe_min);
            result.max = self.max.max(maybe_max);
        } else {
            result.min = maybe_min;
            result.max = maybe_max;
        }

        let mut compressed: Vec<Centroid> = Vec::with_capacity(self.max_size);

        let mut k_limit: u64 = 1;
        let mut q_limit_times_count =
            Self::k_to_q(k_limit, self.max_size) * result.count();
        k_limit += 1;

        let mut iter_centroids = self.centroids.iter().peekable();
        let mut iter_sorted_values = sorted_values.iter().peekable();

        let mut curr: Centroid = if let Some(c) = iter_centroids.peek() {
            let curr = **iter_sorted_values.peek().unwrap();
            if c.mean() < curr {
                iter_centroids.next().unwrap().clone()
            } else {
                Centroid::new(*iter_sorted_values.next().unwrap(), 1.0)
            }
        } else {
            Centroid::new(*iter_sorted_values.next().unwrap(), 1.0)
        };

        let mut weight_so_far = curr.weight();

        let mut sums_to_merge = 0_f64;
        let mut weights_to_merge = 0_f64;

        while iter_centroids.peek().is_some() || iter_sorted_values.peek().is_some() {
            let next: Centroid = if let Some(c) = iter_centroids.peek() {
                if iter_sorted_values.peek().is_none()
                    || c.mean() < **iter_sorted_values.peek().unwrap()
                {
                    iter_centroids.next().unwrap().clone()
                } else {
                    Centroid::new(*iter_sorted_values.next().unwrap(), 1.0)
                }
            } else {
                Centroid::new(*iter_sorted_values.next().unwrap(), 1.0)
            };

            let next_sum = next.mean() * next.weight();
            weight_so_far += next.weight();

            if weight_so_far <= q_limit_times_count {
                sums_to_merge += next_sum;
                weights_to_merge += next.weight();
            } else {
                result.sum += curr.add(sums_to_merge, weights_to_merge);
                sums_to_merge = 0_f64;
                weights_to_merge = 0_f64;

                compressed.push(curr.clone());
                q_limit_times_count =
                    Self::k_to_q(k_limit, self.max_size) * result.count();
                k_limit += 1;
                curr = next;
            }
        }

        result.sum += curr.add(sums_to_merge, weights_to_merge);
        compressed.push(curr);
        compressed.shrink_to_fit();
        compressed.sort_by(|a, b| a.cmp_mean(b));

        result.centroids = compressed;
        result
    }

    fn external_merge(
        centroids: &mut [Centroid],
        first: usize,
        middle: usize,
        last: usize,
    ) {
        let mut result: Vec<Centroid> = Vec::with_capacity(centroids.len());

        let mut i = first;
        let mut j = middle;

        while i < middle && j < last {
            match centroids[i].cmp_mean(&centroids[j]) {
                Ordering::Less => {
                    result.push(centroids[i].clone());
                    i += 1;
                }
                Ordering::Greater => {
                    result.push(centroids[j].clone());
                    j += 1;
                }
                Ordering::Equal => {
                    result.push(centroids[i].clone());
                    i += 1;
                }
            }
        }

        while i < middle {
            result.push(centroids[i].clone());
            i += 1;
        }

        while j < last {
            result.push(centroids[j].clone());
            j += 1;
        }

        i = first;
        for centroid in result.into_iter() {
            centroids[i] = centroid;
            i += 1;
        }
    }

    // Merge multiple T-Digests
    pub fn merge_digests<'a>(digests: impl IntoIterator<Item = &'a TDigest>) -> TDigest {
        let digests = digests.into_iter().collect::<Vec<_>>();
        let n_centroids: usize = digests.iter().map(|d| d.centroids.len()).sum();
        if n_centroids == 0 {
            return TDigest::default();
        }

        let max_size = digests.first().unwrap().max_size;
        let mut centroids: Vec<Centroid> = Vec::with_capacity(n_centroids);
        let mut starts: Vec<usize> = Vec::with_capacity(digests.len());

        let mut count = 0.0;
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;

        let mut start: usize = 0;
        for digest in digests.iter() {
            starts.push(start);

            let curr_count = digest.count();
            if curr_count > 0.0 {
                min = min.min(digest.min);
                max = max.max(digest.max);
                count += curr_count;
                for centroid in &digest.centroids {
                    centroids.push(centroid.clone());
                    start += 1;
                }
            }
        }

        // If no centroids were added (all digests had zero count), return default
        if centroids.is_empty() {
            return TDigest::default();
        }

        let mut digests_per_block: usize = 1;
        while digests_per_block < starts.len() {
            for i in (0..starts.len()).step_by(digests_per_block * 2) {
                if i + digests_per_block < starts.len() {
                    let first = starts[i];
                    let middle = starts[i + digests_per_block];
                    let last = if i + 2 * digests_per_block < starts.len() {
                        starts[i + 2 * digests_per_block]
                    } else {
                        centroids.len()
                    };

                    debug_assert!(first <= middle && middle <= last);
                    Self::external_merge(&mut centroids, first, middle, last);
                }
            }

            digests_per_block *= 2;
        }

        let mut result = TDigest::new(max_size);
        let mut compressed: Vec<Centroid> = Vec::with_capacity(max_size);

        let mut k_limit = 1;
        let mut q_limit_times_count = Self::k_to_q(k_limit, max_size) * count;

        let mut iter_centroids = centroids.iter_mut();
        let mut curr = iter_centroids.next().unwrap();
        let mut weight_so_far = curr.weight();
        let mut sums_to_merge = 0_f64;
        let mut weights_to_merge = 0_f64;

        for centroid in iter_centroids {
            weight_so_far += centroid.weight();

            if weight_so_far <= q_limit_times_count {
                sums_to_merge += centroid.mean() * centroid.weight();
                weights_to_merge += centroid.weight();
            } else {
                result.sum += curr.add(sums_to_merge, weights_to_merge);
                sums_to_merge = 0_f64;
                weights_to_merge = 0_f64;
                compressed.push(curr.clone());
                q_limit_times_count = Self::k_to_q(k_limit, max_size) * count;
                k_limit += 1;
                curr = centroid;
            }
        }

        result.sum += curr.add(sums_to_merge, weights_to_merge);
        compressed.push(curr.clone());
        compressed.shrink_to_fit();
        compressed.sort_by(|a, b| a.cmp_mean(b));

        result.count = count;
        result.min = min;
        result.max = max;
        result.centroids = compressed;
        result
    }

    /// To estimate the value located at `q` quantile
    pub fn estimate_quantile(&self, q: f64) -> f64 {
        if self.centroids.is_empty() {
            return 0.0;
        }

        let rank = q * self.count;

        let mut pos: usize;
        let mut t;
        if q > 0.5 {
            if q >= 1.0 {
                return self.max();
            }

            pos = 0;
            t = self.count;

            for (k, centroid) in self.centroids.iter().enumerate().rev() {
                t -= centroid.weight();

                if rank >= t {
                    pos = k;
                    break;
                }
            }
        } else {
            if q <= 0.0 {
                return self.min();
            }

            pos = self.centroids.len() - 1;
            t = 0_f64;

            for (k, centroid) in self.centroids.iter().enumerate() {
                if rank < t + centroid.weight() {
                    pos = k;
                    break;
                }

                t += centroid.weight();
            }
        }

        let mut delta = 0_f64;
        let mut min = self.min;
        let mut max = self.max;

        if self.centroids.len() > 1 {
            if pos == 0 {
                delta = self.centroids[pos + 1].mean() - self.centroids[pos].mean();
                max = self.centroids[pos + 1].mean();
            } else if pos == (self.centroids.len() - 1) {
                delta = self.centroids[pos].mean() - self.centroids[pos - 1].mean();
                min = self.centroids[pos - 1].mean();
            } else {
                delta = (self.centroids[pos + 1].mean() - self.centroids[pos - 1].mean())
                    / 2.0;
                min = self.centroids[pos - 1].mean();
                max = self.centroids[pos + 1].mean();
            }
        }

        let value = self.centroids[pos].mean()
            + ((rank - t) / self.centroids[pos].weight() - 0.5) * delta;

        // In `merge_digests()`: `min` is initialized to Inf, `max` is initialized to -Inf
        // and gets updated according to different `TDigest`s
        // However, `min`/`max` won't get updated if there is only one `NaN` within `TDigest`
        // The following two checks is for such edge case
        if !min.is_finite() && min.is_sign_positive() {
            min = f64::NEG_INFINITY;
        }

        if !max.is_finite() && max.is_sign_negative() {
            max = f64::INFINITY;
        }

        Self::clamp(value, min, max)
    }

    /// This method decomposes the [`TDigest`] and its [`Centroid`] instances
    /// into a series of primitive scalar values.
    ///
    /// First the values of the TDigest are packed, followed by the variable
    /// number of centroids packed into a [`ScalarValue::List`] of
    /// [`ScalarValue::Float64`]:
    ///
    /// ```text
    ///
    ///    ┌────────┬────────┬────────┬───────┬────────┬────────┐
    ///    │max_size│  sum   │ count  │  max  │  min   │centroid│
    ///    └────────┴────────┴────────┴───────┴────────┴────────┘
    ///                                                     │
    ///                               ┌─────────────────────┘
    ///                               ▼
    ///                          ┌ List ───┐
    ///                          │┌ ─ ─ ─ ┐│
    ///                          │  mean   │
    ///                          │├ ─ ─ ─ ┼│─ ─ Centroid 1
    ///                          │ weight  │
    ///                          │└ ─ ─ ─ ┘│
    ///                          │         │
    ///                          │┌ ─ ─ ─ ┐│
    ///                          │  mean   │
    ///                          │├ ─ ─ ─ ┼│─ ─ Centroid 2
    ///                          │ weight  │
    ///                          │└ ─ ─ ─ ┘│
    ///                          │         │
    ///                              ...
    /// ```
    ///
    /// The [`TDigest::from_scalar_state()`] method reverses this processes,
    /// consuming the output of this method and returning an unpacked
    /// [`TDigest`].
    pub fn to_scalar_state(&self) -> Vec<ScalarValue> {
        // Gather up all the centroids
        let centroids: Vec<ScalarValue> = self
            .centroids
            .iter()
            .flat_map(|c| [c.mean(), c.weight()])
            .map(|v| ScalarValue::Float64(Some(v)))
            .collect();

        let arr = ScalarValue::new_list_nullable(&centroids, &DataType::Float64);

        vec![
            ScalarValue::UInt64(Some(self.max_size as u64)),
            ScalarValue::Float64(Some(self.sum)),
            ScalarValue::Float64(Some(self.count)),
            ScalarValue::Float64(Some(self.max)),
            ScalarValue::Float64(Some(self.min)),
            ScalarValue::List(arr),
        ]
    }

    /// Unpack the serialized state of a [`TDigest`] produced by
    /// [`Self::to_scalar_state()`].
    ///
    /// # Correctness
    ///
    /// Providing input to this method that was not obtained from
    /// [`Self::to_scalar_state()`] results in undefined behaviour and may
    /// panic.
    pub fn from_scalar_state(state: &[ScalarValue]) -> Self {
        assert_eq!(state.len(), 6, "invalid TDigest state");

        let max_size = match &state[0] {
            ScalarValue::UInt64(Some(v)) => *v as usize,
            v => panic!("invalid max_size type {v:?}"),
        };

        let centroids: Vec<_> = match &state[5] {
            ScalarValue::List(arr) => {
                let array = arr.values();

                let f64arr =
                    as_primitive_array::<Float64Type>(array).expect("expected f64 array");
                f64arr
                    .values()
                    .chunks(2)
                    .map(|v| Centroid::new(v[0], v[1]))
                    .collect()
            }
            v => panic!("invalid centroids type {v:?}"),
        };

        let max = cast_scalar_f64!(&state[3]);
        let min = cast_scalar_f64!(&state[4]);

        if min.is_finite() && max.is_finite() {
            assert!(max.total_cmp(&min).is_ge());
        }

        Self {
            max_size,
            sum: cast_scalar_f64!(state[1]),
            count: cast_scalar_f64!(state[2]),
            max,
            min,
            centroids,
        }
    }

    /// Construct a [`TDigest`] directly from its constituent parts, validating
    /// the inputs.
    ///
    /// Together with the [`Self::centroids()`], [`Self::sum()`],
    /// [`Self::max_size()`], [`Self::count()`], [`Self::max()`], and
    /// [`Self::min()`] accessors, this allows a digest to be serialized into and
    /// restored from a caller's own format without round-tripping through a
    /// [`ScalarValue`] list (the non-Arrow counterpart to
    /// [`Self::from_scalar_state()`]).
    ///
    /// Unlike [`Self::from_scalar_state()`], this validates its inputs, returning
    /// an error rather than a silently wrong digest when handed corrupt state.
    /// Callers who trust their data can `unwrap()`.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - `min` and `max` are both finite but `max < min`;
    /// - the `centroids` are not sorted in non-decreasing order by mean (the
    ///   order produced by [`Self::centroids()`]); or
    /// - any centroid weight is not finite and strictly positive
    ///   ([`Self::estimate_quantile()`] divides by a centroid's weight, so a
    ///   zero, negative, or non-finite weight yields silently wrong results).
    pub fn try_from_parts(
        max_size: usize,
        sum: f64,
        count: f64,
        max: f64,
        min: f64,
        centroids: Vec<Centroid>,
    ) -> Result<Self, DataFusionError> {
        if min.is_finite() && max.is_finite() && max.total_cmp(&min).is_lt() {
            return exec_err!(
                "invalid TDigest state: max ({max}) is less than min ({min})"
            );
        }

        for pair in centroids.windows(2) {
            if pair[0].cmp_mean(&pair[1]).is_gt() {
                return exec_err!(
                    "invalid TDigest state: centroids must be sorted by mean, \
                     but {} precedes {}",
                    pair[0].mean(),
                    pair[1].mean()
                );
            }
        }

        for centroid in &centroids {
            if !(centroid.weight().is_finite() && centroid.weight() > 0.0) {
                return exec_err!(
                    "invalid TDigest state: centroid weight must be finite and \
                     positive, got {}",
                    centroid.weight()
                );
            }
        }

        Ok(Self {
            max_size,
            sum,
            count,
            max,
            min,
            centroids,
        })
    }
}

#[cfg(debug_assertions)]
fn is_sorted(values: &[f64]) -> bool {
    values.windows(2).all(|w| w[0].total_cmp(&w[1]).is_le())
}

/// A floating point type that [`sort_total_order`] sorts: `f64`, `f32` or
/// `f16`. Sealed, as the sort relies on the key and the comparison agreeing.
pub trait TotalOrderFloat: sealed::Sealed + Copy {
    /// Returns an integer whose unsigned order is this value's IEEE 754
    /// totalOrder among values of its type, the order of `total_cmp`.
    fn total_order_key(self) -> u64;

    /// Compares two values in IEEE 754 totalOrder.
    fn total_order_cmp(&self, other: &Self) -> Ordering;
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f64 {}
    impl Sealed for f32 {}
    impl Sealed for half::f16 {}
}

// totalOrder orders the bits as sign and magnitude, so a key flips every bit of
// a negative value, putting larger magnitudes first, and only the sign bit of a
// positive value, putting it after every negative one.
impl TotalOrderFloat for f64 {
    #[inline]
    fn total_order_key(self) -> u64 {
        let bits = self.to_bits();
        let negative = ((bits as i64) >> 63) as u64;
        bits ^ (negative | (1 << 63))
    }

    #[inline]
    fn total_order_cmp(&self, other: &Self) -> Ordering {
        self.total_cmp(other)
    }
}

impl TotalOrderFloat for f32 {
    #[inline]
    fn total_order_key(self) -> u64 {
        let bits = self.to_bits();
        let negative = ((bits as i32) >> 31) as u32;
        u64::from(bits ^ (negative | (1 << 31)))
    }

    #[inline]
    fn total_order_cmp(&self, other: &Self) -> Ordering {
        self.total_cmp(other)
    }
}

impl TotalOrderFloat for half::f16 {
    #[inline]
    fn total_order_key(self) -> u64 {
        let bits = self.to_bits();
        let negative = ((bits as i16) >> 15) as u16;
        u64::from(bits ^ (negative | (1 << 15)))
    }

    #[inline]
    fn total_order_cmp(&self, other: &Self) -> Ordering {
        self.total_cmp(other)
    }
}

/// Below this many values even two radix sort passes cost more than a
/// comparison sort (see [`radix_sort_pays`]), and keys that differ in a single
/// byte are rare, so shorter inputs skip the look at their keys and take the
/// comparison sort.
const RADIX_SORT_MIN_LEN: usize = 384;

/// Sorts `values` ascending in IEEE 754 totalOrder, the order of `total_cmp`:
/// negative NaNs, negative infinity, negative numbers, `-0.0`, `+0.0`, positive
/// numbers, positive infinity, positive NaNs, with NaNs ordered by payload.
///
/// Two values are equal in this order only when their bits are, so `values`
/// ends up bit for bit as `values.sort_unstable_by(T::total_cmp)` leaves it.
///
/// When the values' keys ([`TotalOrderFloat::total_order_key`]) differ in few
/// of their bytes, as those of integers stored as floats do, this is a least
/// significant digit radix sort over just those bytes, which takes a few linear
/// passes instead of `log2(len)` levels of comparisons. Values already in
/// order, or in reverse order, take one pass. Otherwise, as for short inputs
/// and inputs of few distinct values, it is a comparison sort.
pub fn sort_total_order<T: TotalOrderFloat>(values: &mut [T]) {
    let len = values.len();
    if len < RADIX_SORT_MIN_LEN || u32::try_from(len).is_err() {
        values.sort_unstable_by(T::total_order_cmp);
        return;
    }
    match sort_plan(values) {
        SortPlan::InOrder => {}
        // Equal values have the same bits, so reversing a descending sequence
        // leaves what sorting it would.
        SortPlan::Reversed => values.reverse(),
        SortPlan::Radix(varying) => radix_sort(values, varying),
        SortPlan::Compare => values.sort_unstable_by(T::total_order_cmp),
    }
}

/// How [`sort_total_order`] sorts values, from one look at their keys.
#[derive(Debug, PartialEq, Eq)]
enum SortPlan {
    /// They are already in ascending order.
    InOrder,
    /// They are in descending order.
    Reversed,
    /// A radix sort over the key bytes with a bit in this mask.
    Radix(u64),
    /// A comparison sort.
    Compare,
}

/// Chooses how to sort `values`, which number at least
/// [`RADIX_SORT_MIN_LEN`], from the bytes in which their keys differ, whether
/// they are already in order, and whether they hold few distinct values.
///
/// Looks at 64 values at a time. Once the values are out of order it checks
/// for few distinct values, once, and settles on the comparison sort as soon as
/// they differ in so many bytes that a radix sort cannot pay, so values that
/// differ in every byte, as fractions do, cost little more than their
/// comparison sort.
fn sort_plan<T: TotalOrderFloat>(values: &[T]) -> SortPlan {
    let fold_keys = |(all, any): (u64, u64), values: &[T]| {
        values.iter().fold((all, any), |(all, any), value| {
            let key = value.total_order_key();
            (all & key, any | key)
        })
    };
    let (mut all, mut any) = (u64::MAX, 0);
    let (mut ascending, mut descending) = (true, true);
    let mut previous = values[0].total_order_key();
    for (i, chunk) in values.chunks(64).enumerate() {
        if ascending || descending {
            for value in chunk {
                let key = value.total_order_key();
                ascending &= previous <= key;
                descending &= previous >= key;
                previous = key;
            }
            if ascending || descending {
                // Values in order need no varying bytes.
                continue;
            }
            // Out of order here: take in every key so far, and check once for
            // few distinct values.
            (all, any) = fold_keys((all, any), &values[..i * 64 + chunk.len()]);
            if !radix_sort_pays(values.len(), radix_sort_passes(all ^ any))
                || few_distinct_keys(values)
            {
                return SortPlan::Compare;
            }
        } else {
            (all, any) = fold_keys((all, any), chunk);
            if !radix_sort_pays(values.len(), radix_sort_passes(all ^ any)) {
                return SortPlan::Compare;
            }
        }
    }
    if ascending {
        SortPlan::InOrder
    } else if descending {
        SortPlan::Reversed
    } else {
        SortPlan::Radix(all ^ any)
    }
}

/// Whether `values` look to hold few distinct values: at most 12 among 16
/// spread across them, as about 25 or fewer distinct values give. A comparison
/// sort sets aside the values equal to a pivot, so it takes about as many
/// levels as the logarithm of their number, and beats the radix sort there.
fn few_distinct_keys<T: TotalOrderFloat>(values: &[T]) -> bool {
    const SAMPLE: usize = 16;
    let step = values.len() / SAMPLE;
    let mut sample: [u64; SAMPLE] =
        std::array::from_fn(|i| values[i * step].total_order_key());
    sample.sort_unstable();
    let distinct = 1 + sample.windows(2).filter(|pair| pair[0] != pair[1]).count();
    distinct <= 12
}

/// The shifts of the key bytes that [`radix_sort`] takes a pass over: those
/// with a bit in `varying`. A byte that is the same in every key would leave
/// the order as it is.
fn radix_sort_shifts(varying: u64) -> impl Iterator<Item = u32> + Clone {
    (0..u64::BITS)
        .step_by(8)
        .filter(move |shift| (varying >> shift) as u8 != 0)
}

fn radix_sort_passes(varying: u64) -> usize {
    radix_sort_shifts(varying).count()
}

/// Whether `passes` radix sort passes over `len` values are expected to take
/// less time than comparison sorting them. On the aarch64 machine this was
/// measured on, a pass costs about as much per value as 1.75 levels of a
/// comparison sort, plus about as much as 450 values for its histograms.
///
/// More than [`RADIX_SORT_MAX_PASSES`] never pay: past them the gain measured
/// was small enough that a machine with smaller caches could lose it.
fn radix_sort_pays(len: usize, passes: usize) -> bool {
    // In `u64`, which no `len` below `u32::MAX` overflows, even where `usize`
    // has 32 bits.
    let (len, passes) = (len as u64, passes as u64);
    passes <= RADIX_SORT_MAX_PASSES
        && passes * (len + 448) * 7 < len * u64::from(len.ilog2()) * 4
}

/// The most passes [`radix_sort_pays`] takes: enough for integers below 2^20,
/// whose keys differ in at most four bytes.
const RADIX_SORT_MAX_PASSES: u64 = 4;

/// Least significant digit radix sort of `values` by their keys, over the key
/// bytes with a bit in `varying`, which must hold every bit in which two of the
/// keys differ. `values` must number at most `u32::MAX`.
fn radix_sort<T: TotalOrderFloat>(values: &mut [T], varying: u64) {
    if radix_sort_passes(varying) == 0 {
        // Every value has the same bits.
        return;
    }
    let mut scratch = values.to_vec();
    let mut sorted_in_scratch = false;
    for shift in radix_sort_shifts(varying) {
        if sorted_in_scratch {
            radix_sort_pass(&scratch, values, shift);
        } else {
            radix_sort_pass(values, &mut scratch, shift);
        }
        sorted_in_scratch = !sorted_in_scratch;
    }
    if sorted_in_scratch {
        values.copy_from_slice(&scratch);
    }
}

/// Stably moves `src` into `dst` in order of the byte of each value's key at
/// `shift`.
///
/// Walks the four quarters of `src` side by side, each with its own counts and
/// next positions. With one position per byte value, values that share a byte,
/// as similar numbers share their exponent's, would each wait for the previous
/// one's increment of the same position.
fn radix_sort_pass<T: TotalOrderFloat>(src: &[T], dst: &mut [T], shift: u32) {
    let byte = |value: &T| (value.total_order_key() >> shift) as u8 as usize;
    let quarter = src.len() / 4;
    let (q0, rest) = src.split_at(quarter);
    let (q1, rest) = rest.split_at(quarter);
    let (q2, rest) = rest.split_at(quarter);
    // The last quarter also takes the remainder of the division.
    let (q3, remainder) = rest.split_at(quarter);

    let mut counts = [[0_u32; 256]; 4];
    for (((v0, v1), v2), v3) in q0.iter().zip(q1).zip(q2).zip(q3) {
        counts[0][byte(v0)] += 1;
        counts[1][byte(v1)] += 1;
        counts[2][byte(v2)] += 1;
        counts[3][byte(v3)] += 1;
    }
    for value in remainder {
        counts[3][byte(value)] += 1;
    }

    // Among the values with the same byte, the first quarter's go first, then
    // the second's, and so on, so they keep their order.
    let mut next = [[0_usize; 256]; 4];
    let mut position = 0;
    for b in 0..256 {
        for q in 0..4 {
            next[q][b] = position;
            position += counts[q][b] as usize;
        }
    }

    let mut place = |next: &mut [usize; 256], value: &T| {
        let position = &mut next[byte(value)];
        dst[*position] = *value;
        *position += 1;
    };
    for (((v0, v1), v2), v3) in q0.iter().zip(q1).zip(q2).zip(q3) {
        place(&mut next[0], v0);
        place(&mut next[1], v1);
        place(&mut next[2], v2);
        place(&mut next[3], v3);
    }
    for value in remainder {
        place(&mut next[3], value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    // A macro to assert the specified `quantile` estimated by `t` is within the
    // allowable relative error bound.
    macro_rules! assert_error_bounds {
        ($t:ident, quantile = $quantile:literal, want = $want:literal) => {
            assert_error_bounds!(
                $t,
                quantile = $quantile,
                want = $want,
                allowable_error = 0.01
            )
        };
        ($t:ident, quantile = $quantile:literal, want = $want:literal, allowable_error = $re:literal) => {
            let ans = $t.estimate_quantile($quantile);
            let expected: f64 = $want;
            let percentage: f64 = (expected - ans).abs() / expected;
            assert!(
                percentage < $re,
                "relative error {} is more than {}% (got quantile {}, want {})",
                percentage,
                $re,
                ans,
                expected
            );
        };
    }

    macro_rules! assert_state_roundtrip {
        ($t:ident) => {
            let state = $t.to_scalar_state();
            let other = TDigest::from_scalar_state(&state);
            assert_eq!($t, other);
        };
    }

    #[test]
    fn test_int64_uniform() {
        let values = (1i64..=1000).map(|v| v as f64).collect();

        let t = TDigest::new(100);
        let t = t.merge_unsorted_f64(values);

        assert_error_bounds!(t, quantile = 0.1, want = 100.0);
        assert_error_bounds!(t, quantile = 0.5, want = 500.0);
        assert_error_bounds!(t, quantile = 0.9, want = 900.0);
        assert_state_roundtrip!(t);
    }

    #[test]
    fn test_centroid_addition_regression() {
        // https://github.com/MnO2/t-digest/pull/1

        let vals = vec![1.0, 1.0, 1.0, 2.0, 1.0, 1.0];
        let mut t = TDigest::new(10);

        for v in vals {
            t = t.merge_unsorted_f64(vec![v]);
        }

        assert_error_bounds!(t, quantile = 0.5, want = 1.0);
        assert_error_bounds!(t, quantile = 0.95, want = 2.0);
        assert_state_roundtrip!(t);
    }

    #[test]
    fn test_merge_unsorted_against_uniform_distro() {
        let t = TDigest::new(100);
        let values: Vec<_> = (1..=1_000_000).map(f64::from).collect();

        let t = t.merge_unsorted_f64(values);

        assert_error_bounds!(t, quantile = 1.0, want = 1_000_000.0);
        assert_error_bounds!(t, quantile = 0.99, want = 990_000.0);
        assert_error_bounds!(t, quantile = 0.01, want = 10_000.0);
        assert_error_bounds!(t, quantile = 0.0, want = 1.0);
        assert_error_bounds!(t, quantile = 0.5, want = 500_000.0);
        assert_state_roundtrip!(t);
    }

    #[test]
    fn test_merge_unsorted_against_skewed_distro() {
        let t = TDigest::new(100);
        let mut values: Vec<_> = (1..=600_000).map(f64::from).collect();
        values.resize(1_000_000, 1_000_000_f64);

        let t = t.merge_unsorted_f64(values);

        assert_error_bounds!(t, quantile = 0.99, want = 1_000_000.0);
        assert_error_bounds!(t, quantile = 0.01, want = 10_000.0);
        assert_error_bounds!(t, quantile = 0.5, want = 500_000.0);
        assert_state_roundtrip!(t);
    }

    #[test]
    fn test_merge_digests() {
        let mut digests: Vec<TDigest> = Vec::new();

        for _ in 1..=100 {
            let t = TDigest::new(100);
            let values: Vec<_> = (1..=1_000).map(f64::from).collect();
            let t = t.merge_unsorted_f64(values);
            digests.push(t)
        }

        let t = TDigest::merge_digests(&digests);

        assert_error_bounds!(t, quantile = 1.0, want = 1000.0);
        assert_error_bounds!(t, quantile = 0.99, want = 990.0);
        assert_error_bounds!(t, quantile = 0.01, want = 10.0, allowable_error = 0.2);
        assert_error_bounds!(t, quantile = 0.0, want = 1.0);
        assert_error_bounds!(t, quantile = 0.5, want = 500.0);
        assert_state_roundtrip!(t);
    }

    #[test]
    fn test_size() {
        let t = TDigest::new(10);
        let t = t.merge_unsorted_f64(vec![0.0, 1.0]);

        assert_eq!(t.size(), 96);
    }

    #[test]
    fn test_identical_values_floating_point_precision() {
        // Regression test for https://github.com/apache/datafusion/issues/14855
        // When all values are the same, floating-point arithmetic during centroid
        // merging can cause slight precision differences between min and max,
        // which previously caused a panic in clamp().

        let t = TDigest::new(100);
        let values: Vec<_> = (0..215).map(|_| 15.699999988079073_f64).collect();

        let t = t.merge_unsorted_f64(values);

        // This should not panic
        let result = t.estimate_quantile(0.99);
        // The result should be approximately equal to the input value
        assert!((result - 15.699999988079073).abs() < 1e-10);
    }

    // A representative set of digests covering the empty, single-value and
    // heavily-compressed cases, used to exercise the `try_from_parts`/accessor
    // external-state contract.
    fn sample_digests() -> Vec<TDigest> {
        vec![
            // Empty: no values ingested, so max/min are NaN and centroids empty.
            TDigest::new(100),
            // A single value.
            TDigest::new(100).merge_unsorted_f64(vec![42.0]),
            // Many values, forcing compression down to `max_size` centroids.
            TDigest::new(100).merge_unsorted_f64((1..=10_000).map(f64::from).collect()),
            // A different shape and `max_size`.
            TDigest::new(50)
                .merge_unsorted_f64((1..=5_000).map(|v| f64::from(v).sqrt()).collect()),
        ]
    }

    const QUANTILE_GRID: [f64; 9] = [0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0];

    // Rebuild a digest purely from its public accessors via `try_from_parts`.
    fn rebuild_via_parts(t: &TDigest) -> TDigest {
        TDigest::try_from_parts(
            t.max_size(),
            t.sum(),
            t.count(),
            t.max(),
            t.min(),
            t.centroids().to_vec(),
        )
        .expect("digest built from real accessors is valid")
    }

    #[test]
    fn test_from_parts_roundtrip() {
        for t in sample_digests() {
            let rebuilt = rebuild_via_parts(&t);

            // The serialized state must be identical. `to_scalar_state()`
            // compares `Float64` by bit pattern, so this also holds for the
            // empty digest whose max/min are NaN.
            assert_eq!(rebuilt.to_scalar_state(), t.to_scalar_state());

            // Quantile estimates must be bitwise-equal across the grid.
            for q in QUANTILE_GRID {
                assert_eq!(
                    rebuilt.estimate_quantile(q).to_bits(),
                    t.estimate_quantile(q).to_bits(),
                    "quantile {q} diverged after try_from_parts roundtrip"
                );
            }
        }
    }

    #[test]
    fn test_from_parts_equals_original() {
        // For digests without NaN fields, use the strongest available equality:
        // the derived `PartialEq` on `TDigest`. (The empty digest is excluded
        // because NaN != NaN under the derived comparison; it is covered by
        // `test_from_parts_roundtrip` via `to_scalar_state`.)
        for t in sample_digests().into_iter().filter(|t| t.count() > 0.0) {
            let rebuilt = rebuild_via_parts(&t);
            assert_eq!(rebuilt, t);
        }
    }

    #[test]
    fn test_accessors_agree_with_scalar_state() {
        for t in sample_digests() {
            let state = t.to_scalar_state();

            // `sum()` matches the sum field packed into the scalar state.
            assert_eq!(ScalarValue::Float64(Some(t.sum())), state[1]);

            // `centroids()` matches the flat mean/weight pairs in the list.
            let flattened: Vec<ScalarValue> = t
                .centroids()
                .iter()
                .flat_map(|c| [c.mean(), c.weight()])
                .map(|v| ScalarValue::Float64(Some(v)))
                .collect();
            let expected = ScalarValue::new_list_nullable(&flattened, &DataType::Float64);
            assert_eq!(ScalarValue::List(expected), state[5]);
        }
    }

    #[test]
    fn test_from_parts_rejects_max_less_than_min() {
        let err = TDigest::try_from_parts(
            100,
            3.0,
            2.0,
            1.0, // max
            5.0, // min > max
            vec![Centroid::new(1.0, 1.0), Centroid::new(5.0, 1.0)],
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("max") && msg.contains("less than min"),
            "unexpected error message: {msg}"
        );
    }

    #[test]
    fn test_from_parts_rejects_unsorted_centroids() {
        let err = TDigest::try_from_parts(
            100,
            6.0,
            3.0,
            3.0,
            1.0,
            // Means out of order: 3.0 precedes 1.0.
            vec![Centroid::new(3.0, 1.0), Centroid::new(1.0, 1.0)],
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("sorted by mean"),
            "unexpected error message: {msg}"
        );
    }

    #[test]
    fn test_from_parts_rejects_non_positive_weight() {
        // A zero weight would divide-by-zero inside `estimate_quantile`.
        for bad_weight in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let err = TDigest::try_from_parts(
                100,
                1.0,
                bad_weight,
                1.0,
                1.0,
                vec![Centroid::new(1.0, bad_weight)],
            )
            .unwrap_err();
            let msg = err.to_string();
            assert!(
                msg.contains("weight must be finite and"),
                "weight {bad_weight}: unexpected error message: {msg}"
            );
        }
    }

    /// A float type for the `sort_total_order` tests, read from and written to
    /// its bits.
    trait TestFloat: TotalOrderFloat + std::fmt::Debug {
        /// How many bytes the type's bits take.
        const BYTES: u32;
        fn from_bits(bits: u64) -> Self;
        fn bits(self) -> u64;
        fn from_integer(value: i64) -> Self;
        /// Bit patterns whose totalOrder is easy to get wrong: NaNs of both
        /// signs, quiet and signaling, with payloads; both infinities and
        /// zeros; subnormals; the extremes.
        fn edge_bits() -> Vec<u64>;
    }

    impl TestFloat for f64 {
        const BYTES: u32 = 8;
        fn from_bits(bits: u64) -> Self {
            f64::from_bits(bits)
        }
        fn bits(self) -> u64 {
            self.to_bits()
        }
        fn from_integer(value: i64) -> Self {
            value as f64
        }
        fn edge_bits() -> Vec<u64> {
            vec![
                0x7FF8_0000_0000_0000,
                0x7FF8_0000_0000_0001,
                0x7FF0_0000_0000_0001,
                0x7FF4_0000_0000_0000,
                0x7FFF_FFFF_FFFF_FFFF,
                0xFFF8_0000_0000_0000,
                0xFFF8_0000_0000_0001,
                0xFFF0_0000_0000_0001,
                0xFFFF_FFFF_FFFF_FFFF,
                0x7FF0_0000_0000_0000,
                0xFFF0_0000_0000_0000,
                0x0000_0000_0000_0000,
                0x8000_0000_0000_0000,
                0x0000_0000_0000_0001,
                0x8000_0000_0000_0001,
                0x000F_FFFF_FFFF_FFFF,
                0x800F_FFFF_FFFF_FFFF,
                0x0010_0000_0000_0000,
                0x7FEF_FFFF_FFFF_FFFF,
                0xFFEF_FFFF_FFFF_FFFF,
                1.0_f64.to_bits(),
                (-1.0_f64).to_bits(),
                (9_007_199_254_740_993_i64 as f64).to_bits(),
                (i64::MIN as f64).to_bits(),
                (i64::MAX as f64).to_bits(),
            ]
        }
    }

    impl TestFloat for f32 {
        const BYTES: u32 = 4;
        fn from_bits(bits: u64) -> Self {
            f32::from_bits(bits as u32)
        }
        fn bits(self) -> u64 {
            u64::from(self.to_bits())
        }
        fn from_integer(value: i64) -> Self {
            value as f32
        }
        fn edge_bits() -> Vec<u64> {
            vec![
                0x7FC0_0000,
                0x7FC0_0001,
                0x7F80_0001,
                0x7FA0_0000,
                0x7FFF_FFFF,
                0xFFC0_0000,
                0xFFC0_0001,
                0xFF80_0001,
                0xFFFF_FFFF,
                0x7F80_0000,
                0xFF80_0000,
                0x0000_0000,
                0x8000_0000,
                0x0000_0001,
                0x8000_0001,
                0x007F_FFFF,
                0x807F_FFFF,
                0x0080_0000,
                0x7F7F_FFFF,
                0xFF7F_FFFF,
                u64::from(1.0_f32.to_bits()),
                u64::from((-1.0_f32).to_bits()),
            ]
        }
    }

    impl TestFloat for half::f16 {
        const BYTES: u32 = 2;
        fn from_bits(bits: u64) -> Self {
            half::f16::from_bits(bits as u16)
        }
        fn bits(self) -> u64 {
            u64::from(self.to_bits())
        }
        fn from_integer(value: i64) -> Self {
            half::f16::from_f64(value as f64)
        }
        fn edge_bits() -> Vec<u64> {
            vec![
                0x7E00, 0x7E01, 0x7C01, 0x7D00, 0x7FFF, 0xFE00, 0xFE01, 0xFC01, 0xFFFF,
                0x7C00, 0xFC00, 0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x83FF, 0x0400,
                0x7BFF, 0xFBFF, 0x3C00, 0xBC00,
            ]
        }
    }

    /// Inputs for `sort_total_order` of `len` values of one shape, `kind`.
    fn sort_input<T: TestFloat>(kind: usize, len: usize, rng: &mut StdRng) -> Vec<T> {
        let width_mask = u64::MAX >> (64 - 8 * T::BYTES);
        let edges = T::edge_bits();
        let byte = rng.random_range(0..T::BYTES);
        let other_byte = (byte + rng.random_range(1..T::BYTES)) % T::BYTES;
        let base = rng.random::<u64>() & width_mask;
        let ints = |rng: &mut StdRng, range: std::ops::Range<i64>| {
            T::from_integer(rng.random_range(range))
        };
        let mut values: Vec<T> = (0..len)
            .map(|_| match kind {
                // Any bits.
                0 => T::from_bits(rng.random::<u64>() & width_mask),
                // Edge cases, each many times.
                1 => T::from_bits(edges[rng.random_range(0..edges.len())]),
                // Durations: integers whose keys differ in two or three bytes.
                2 => ints(rng, 0..5_000),
                3 => ints(rng, 2..5_000),
                4 => ints(rng, -1_000..1_000),
                5 => ints(rng, 0..10_000_000),
                // Durations with a few edge cases among them.
                6 if rng.random_range(0..64) == 0 => {
                    T::from_bits(edges[rng.random_range(0..edges.len())])
                }
                6 => ints(rng, 0..5_000),
                // Keys that differ in one byte, or in two.
                7 => T::from_bits(base ^ (rng.random::<u64>() & (0xFF << (8 * byte)))),
                8 => T::from_bits(
                    base ^ (rng.random::<u64>()
                        & ((0xFF << (8 * byte)) | (0xFF << (8 * other_byte)))),
                ),
                // All the same.
                9 => T::from_bits(base),
                // Few distinct values.
                10 => ints(rng, 0..4),
                _ => unreachable!(),
            })
            .collect();
        match rng.random_range(0..5) {
            0 => values.sort_unstable_by(T::total_order_cmp),
            1 => values.sort_unstable_by(|a, b| b.total_order_cmp(a)),
            // In order but for a few values late on, so the order breaks after
            // keys whose bytes a radix sort still has to see.
            2 => {
                values.sort_unstable_by(T::total_order_cmp);
                let len = values.len();
                for _ in 0..3 {
                    if len > 1 {
                        let i = rng.random_range(len / 2..len);
                        let j = rng.random_range(len / 2..len);
                        values.swap(i, j);
                    }
                }
            }
            _ => {}
        }
        values
    }

    const SORT_INPUT_KINDS: usize = 11;

    /// The lengths to sort: short ones, ones about the radix sort's thresholds,
    /// ones about a quarter's boundary, and long ones.
    fn sort_lengths(rng: &mut StdRng) -> Vec<usize> {
        let mut lengths = vec![
            0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 127, 128, 129, 150, 151,
            152, 153, 160, 255, 256, 257, 258, 259, 300, 383, 384, 385, 511, 512, 513,
            1023, 1024, 1025, 8191, 8192, 8193, 20_000,
        ];
        lengths.extend((0..8).map(|_| rng.random_range(0..20_000)));
        lengths
    }

    /// Returns the bits in which the keys of `values` are not all the same.
    fn varying_key_bits<T: TotalOrderFloat>(values: &[T]) -> u64 {
        let (all, any) = values.iter().fold((u64::MAX, 0), |(all, any), value| {
            let key = value.total_order_key();
            (all & key, any | key)
        });
        all ^ any
    }

    /// `sort_total_order`, and its radix sort over whichever bytes vary, leave
    /// `values` bit for bit as a comparison sort by `total_cmp` does. Returns
    /// how `sort_total_order` sorted them, if it chose.
    fn assert_sorts_as_total_cmp<T: TestFloat>(
        values: &[T],
        context: &str,
    ) -> Option<SortPlan> {
        let bits = |values: &[T]| values.iter().map(|v| v.bits()).collect::<Vec<_>>();
        let mut expected = values.to_vec();
        expected.sort_unstable_by(T::total_order_cmp);
        let expected = bits(&expected);

        let mut sorted = values.to_vec();
        sort_total_order(&mut sorted);
        assert_eq!(bits(&sorted), expected, "sort_total_order: {context}");

        let varying = varying_key_bits(values);
        let mut radix_sorted = values.to_vec();
        radix_sort(&mut radix_sorted, varying);
        assert_eq!(bits(&radix_sorted), expected, "radix_sort: {context}");

        if values.len() < RADIX_SORT_MIN_LEN {
            return None;
        }
        let plan = sort_plan(values);
        let in_order = values
            .windows(2)
            .all(|pair| pair[0].total_order_key() <= pair[1].total_order_key());
        let reversed = values
            .windows(2)
            .all(|pair| pair[0].total_order_key() >= pair[1].total_order_key());
        let expected_plan = if in_order {
            SortPlan::InOrder
        } else if reversed {
            SortPlan::Reversed
        } else if radix_sort_pays(values.len(), radix_sort_passes(varying))
            && !few_distinct_keys(values)
        {
            SortPlan::Radix(varying)
        } else {
            SortPlan::Compare
        };
        assert_eq!(plan, expected_plan, "sort_plan: {context}");
        Some(plan)
    }

    fn check_sort_total_order<T: TestFloat>(type_name: &str) {
        let (mut radix_sorts, mut in_order, mut reversed, mut compared) = (0, 0, 0, 0);
        for seed in 0..4_u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            for len in sort_lengths(&mut rng) {
                for kind in 0..SORT_INPUT_KINDS {
                    let values = sort_input::<T>(kind, len, &mut rng);
                    let context = format!(
                        "{type_name}, seed {seed}, length {len}, input kind {kind}"
                    );
                    match assert_sorts_as_total_cmp(&values, &context) {
                        Some(SortPlan::Radix(_)) => radix_sorts += 1,
                        Some(SortPlan::InOrder) => in_order += 1,
                        Some(SortPlan::Reversed) => reversed += 1,
                        Some(SortPlan::Compare) => compared += 1,
                        None => {}
                    }
                }
            }
        }
        // The cases took every way to sort.
        let plans = [radix_sorts, in_order, reversed, compared];
        assert!(
            plans.iter().all(|&count| count > 50),
            "{type_name}: radix, in order, reversed, compared: {plans:?}"
        );
    }

    #[test]
    fn sort_total_order_sorts_f64_as_total_cmp_does() {
        check_sort_total_order::<f64>("f64");
    }

    #[test]
    fn sort_total_order_sorts_f32_as_total_cmp_does() {
        check_sort_total_order::<f32>("f32");
    }

    #[test]
    fn sort_total_order_sorts_f16_as_total_cmp_does() {
        check_sort_total_order::<half::f16>("f16");
    }

    /// The order of the edge cases themselves, spelled out.
    #[test]
    fn sort_total_order_orders_nans_zeros_and_infinities() {
        let mut values = vec![
            f64::INFINITY,
            f64::from_bits(0x7FF8_0000_0000_0001),
            -0.0,
            f64::from_bits(0xFFF8_0000_0000_0000),
            1.0,
            f64::NEG_INFINITY,
            0.0,
            f64::from_bits(0x7FF0_0000_0000_0001),
            -1.0,
            f64::from_bits(0x8000_0000_0000_0001),
            f64::from_bits(0x0000_0000_0000_0001),
        ];
        values = values.repeat(64);
        sort_total_order(&mut values);
        let expected = vec![
            0xFFF8_0000_0000_0000,
            0xFFF0_0000_0000_0000,
            (-1.0_f64).to_bits(),
            0x8000_0000_0000_0001,
            0x8000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0001,
            1.0_f64.to_bits(),
            0x7FF0_0000_0000_0000,
            0x7FF0_0000_0000_0001,
            0x7FF8_0000_0000_0001,
        ]
        .into_iter()
        .flat_map(|bits| std::iter::repeat_n(bits, 64))
        .collect::<Vec<_>>();
        let sorted = values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(sorted, expected);

        // And through the radix sort, whatever the cost estimate.
        values.reverse();
        let varying = varying_key_bits(&values);
        radix_sort(&mut values, varying);
        assert_eq!(
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected
        );
    }
}
