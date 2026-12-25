// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::fmt::Debug;
use std::mem::size_of_val;
use std::sync::Arc;

use arrow::array::{Array, Float16Array};
use arrow::compute::{filter, is_not_null};
use arrow::datatypes::FieldRef;
use arrow::{
    array::{ArrayRef, Float32Array, Float64Array},
    datatypes::{DataType, Field},
};
use datafusion_common::types::{NativeType, logical_float64};
use datafusion_common::{
    Result, ScalarValue, downcast_value, internal_err, not_impl_err, plan_datafusion_err,
    plan_err,
};
use datafusion_expr::DistinctHandling;
use datafusion_expr::expr::{AggregateFunction, Sort};
use datafusion_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion_expr::utils::format_state_name;
use datafusion_expr::{
    Accumulator, AggregateUDFImpl, Coercion, Documentation, Expr, Signature,
    TypeSignature, TypeSignatureClass, Volatility,
};
use datafusion_functions_aggregate_common::tdigest::{
    DEFAULT_MAX_SIZE, TDigest, sort_total_order,
};
use datafusion_macros::user_doc;
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;

use crate::utils::{PercentileParam, get_scalar_value};

create_func!(ApproxPercentileCont, approx_percentile_cont_udaf);

// state field index for the percentile argument
pub const STATE_PERCENTILE_IDX: usize = 6;

/// Computes the approximate percentile continuous of a set of numbers
pub fn approx_percentile_cont(
    order_by: Sort,
    percentile: Expr,
    centroids: Option<Expr>,
) -> Expr {
    let expr = order_by.expr.clone();

    let args = if let Some(centroids) = centroids {
        vec![expr, percentile, centroids]
    } else {
        vec![expr, percentile]
    };

    Expr::AggregateFunction(AggregateFunction::new_udf(
        approx_percentile_cont_udaf(),
        args,
        false,
        None,
        vec![order_by],
        None,
    ))
}

#[user_doc(
    doc_section(label = "Approximate Functions"),
    description = "Returns the approximate percentile of input values using the t-digest algorithm.",
    syntax_example = "approx_percentile_cont(percentile [, centroids]) WITHIN GROUP (ORDER BY expression)",
    sql_example = r#"```sql
> SELECT approx_percentile_cont(0.75) WITHIN GROUP (ORDER BY column_name) FROM table_name;
+------------------------------------------------------------------+
| approx_percentile_cont(0.75) WITHIN GROUP (ORDER BY column_name) |
+------------------------------------------------------------------+
| 65.0                                                             |
+------------------------------------------------------------------+
> SELECT approx_percentile_cont(0.75, 100) WITHIN GROUP (ORDER BY column_name) FROM table_name;
+-----------------------------------------------------------------------+
| approx_percentile_cont(0.75, 100) WITHIN GROUP (ORDER BY column_name) |
+-----------------------------------------------------------------------+
| 65.0                                                                  |
+-----------------------------------------------------------------------+
```
An alternate syntax is also supported:
```sql
> SELECT approx_percentile_cont(column_name, 0.75) FROM table_name;
+-----------------------------------------------+
| approx_percentile_cont(column_name, 0.75)     |
+-----------------------------------------------+
| 65.0                                          |
+-----------------------------------------------+

> SELECT approx_percentile_cont(column_name, 0.75, 100) FROM table_name;
+----------------------------------------------------------+
| approx_percentile_cont(column_name, 0.75, 100)           |
+----------------------------------------------------------+
| 65.0                                                     |
+----------------------------------------------------------+
```
"#,
    standard_argument(name = "expression",),
    argument(
        name = "percentile",
        description = "Percentile to compute. Must be a float value between 0 and 1 (inclusive)."
    ),
    argument(
        name = "centroids",
        description = "Number of centroids to use in the t-digest algorithm. _Default is 100_. A higher number results in more accurate approximation but requires more memory."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct ApproxPercentileCont {
    signature: Signature,
}

impl Default for ApproxPercentileCont {
    fn default() -> Self {
        Self::new()
    }
}

impl ApproxPercentileCont {
    /// Create a new [`ApproxPercentileCont`] aggregate function.
    pub fn new() -> Self {
        // Accept any numeric value paired with a float64 percentile
        let signature = Signature::one_of(
            vec![
                // 2 args - numeric, percentile (float)
                TypeSignature::Coercible(vec![
                    Coercion::new_implicit(
                        TypeSignatureClass::Float,
                        vec![TypeSignatureClass::Numeric],
                        NativeType::Float64,
                    ),
                    Coercion::new_implicit_native(
                        logical_float64(),
                        vec![TypeSignatureClass::Numeric],
                    ),
                ]),
                // 3 args - numeric, percentile (float), number of centroid for T-Digest (integer)
                TypeSignature::Coercible(vec![
                    Coercion::new_implicit(
                        TypeSignatureClass::Float,
                        vec![TypeSignatureClass::Numeric],
                        NativeType::Float64,
                    ),
                    Coercion::new_implicit_native(
                        logical_float64(),
                        vec![TypeSignatureClass::Numeric],
                    ),
                    Coercion::new_implicit(
                        TypeSignatureClass::Integer,
                        vec![TypeSignatureClass::Numeric],
                        NativeType::Int64,
                    ),
                ]),
            ],
            Volatility::Immutable,
        );
        Self { signature }
    }

    pub(crate) fn create_accumulator(
        &self,
        args: &AccumulatorArgs,
    ) -> Result<ApproxPercentileAccumulator> {
        let is_descending = args
            .order_bys
            .first()
            .map(|sort_expr| sort_expr.options.descending)
            .unwrap_or(false);

        let percentile = PercentileParam::try_new(
            &args.exprs[1],
            "APPROX_PERCENTILE_CONT",
            is_descending,
        )?;

        let tdigest_max_size = if args.exprs.len() == 3 {
            Some(validate_input_max_size_expr(&args.exprs[2])?)
        } else {
            None
        };

        let data_type = args.expr_fields[0].data_type();
        let accumulator: ApproxPercentileAccumulator = match data_type {
            DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                if let Some(max_size) = tdigest_max_size {
                    ApproxPercentileAccumulator::new_with_max_size(
                        percentile,
                        data_type.clone(),
                        max_size,
                    )
                } else {
                    ApproxPercentileAccumulator::new(percentile, data_type.clone())
                }
            }
            other => {
                return not_impl_err!(
                    "Support for 'APPROX_PERCENTILE_CONT' for data type {other} is not implemented"
                );
            }
        };

        Ok(accumulator)
    }
}

fn validate_input_max_size_expr(expr: &Arc<dyn PhysicalExpr>) -> Result<usize> {
    let scalar_value = get_scalar_value(expr).map_err(|_e| {
        plan_datafusion_err!(
            "Tdigest max_size value for 'APPROX_PERCENTILE_CONT' must be a literal"
        )
    })?;

    let max_size = match scalar_value {
        ScalarValue::UInt8(Some(q)) => q as usize,
        ScalarValue::UInt16(Some(q)) => q as usize,
        ScalarValue::UInt32(Some(q)) => q as usize,
        ScalarValue::UInt64(Some(q)) => q as usize,
        ScalarValue::Int32(Some(q)) if q > 0 => q as usize,
        ScalarValue::Int64(Some(q)) if q > 0 => q as usize,
        ScalarValue::Int16(Some(q)) if q > 0 => q as usize,
        ScalarValue::Int8(Some(q)) if q > 0 => q as usize,
        sv => {
            return plan_err!(
                "Tdigest max_size value for 'APPROX_PERCENTILE_CONT' must be UInt > 0 literal (got data type {}).",
                sv.data_type()
            );
        }
    };

    Ok(max_size)
}

impl AggregateUDFImpl for ApproxPercentileCont {
    /// See [`TDigest::to_scalar_state()`] for a description of the serialized
    /// state.
    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        Ok(vec![
            Field::new(
                format_state_name(args.name, "max_size"),
                DataType::UInt64,
                false,
            ),
            Field::new(
                format_state_name(args.name, "sum"),
                DataType::Float64,
                false,
            ),
            Field::new(
                format_state_name(args.name, "count"),
                DataType::Float64,
                false,
            ),
            Field::new(
                format_state_name(args.name, "max"),
                DataType::Float64,
                false,
            ),
            Field::new(
                format_state_name(args.name, "min"),
                DataType::Float64,
                false,
            ),
            Field::new_list(
                format_state_name(args.name, "centroids"),
                Field::new_list_field(DataType::Float64, true),
                false,
            ),
            Field::new(
                format_state_name(args.name, "percentile"),
                DataType::Float64,
                true,
            ),
        ]
        .into_iter()
        .map(Arc::new)
        .collect())
    }

    fn name(&self) -> &str {
        "approx_percentile_cont"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    #[inline]
    fn accumulator(&self, acc_args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        Ok(Box::new(self.create_accumulator(&acc_args)?))
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        // Defensive: the public signature already restricts callers to 2 or 3
        // arguments. This guards against aggregate planning accidentally
        // feeding state-field types (e.g. from `PartialReduce`) back into
        // `return_type`, which would otherwise silently choose the wrong type.
        if arg_types.len() > 3 {
            return plan_err!("approx_percentile_cont requires at most 3 arguments");
        }
        if !arg_types[0].is_numeric() {
            return plan_err!("approx_percentile_cont requires numeric input types");
        }
        if arg_types.len() == 3 && !arg_types[2].is_integer() {
            return plan_err!(
                "approx_percentile_cont requires integer centroids input types"
            );
        }
        Ok(arg_types[0].clone())
    }

    fn supports_within_group_clause(&self) -> bool {
        true
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn distinct_handling(&self) -> DistinctHandling {
        // Duplicate-sensitive, but the accumulator does not read
        // `is_distinct` and today silently returns the non-distinct answer.
        // The tag records the intent; enforcement is a follow-up change.
        DistinctHandling::Unsupported
    }
}

#[derive(Debug)]
pub struct ApproxPercentileAccumulator {
    digest: TDigest,
    percentile: PercentileParam,
    return_type: DataType,
}

impl ApproxPercentileAccumulator {
    pub fn new(percentile: PercentileParam, return_type: DataType) -> Self {
        Self {
            digest: TDigest::new(DEFAULT_MAX_SIZE),
            percentile,
            return_type,
        }
    }

    pub(crate) fn new_with_max_size(
        percentile: PercentileParam,
        return_type: DataType,
        max_size: usize,
    ) -> Self {
        Self {
            digest: TDigest::new(max_size),
            percentile,
            return_type,
        }
    }

    /// Callers must only invoke this when a percentile argument actually
    /// exists in the current batch.
    pub(crate) fn resolve_percentile(
        &mut self,
        percentile_array: &ArrayRef,
    ) -> Result<()> {
        self.percentile.resolve(percentile_array)
    }

    // pub(crate) for approx_percentile_cont_with_weight
    pub(crate) fn max_size(&self) -> usize {
        self.digest.max_size()
    }

    // pub(crate) for approx_percentile_cont_with_weight
    pub(crate) fn merge_digests(&mut self, digests: &[TDigest]) {
        let digests = digests.iter().chain(std::iter::once(&self.digest));
        self.digest = TDigest::merge_digests(digests)
    }

    // pub(crate) for approx_percentile_cont_with_weight
    pub(crate) fn convert_to_float(values: &ArrayRef) -> Result<Vec<f64>> {
        debug_assert!(
            values.null_count() == 0,
            "convert_to_float assumes nulls have already been filtered out"
        );
        match values.data_type() {
            DataType::Float64 => {
                let array = downcast_value!(values, Float64Array);
                Ok(array.values().iter().copied().collect::<Vec<_>>())
            }
            DataType::Float32 => {
                let array = downcast_value!(values, Float32Array);
                Ok(array.values().iter().map(|v| *v as f64).collect::<Vec<_>>())
            }
            DataType::Float16 => {
                let array = downcast_value!(values, Float16Array);
                Ok(array
                    .values()
                    .iter()
                    .map(|v| v.to_f64())
                    .collect::<Vec<_>>())
            }
            e => internal_err!(
                "APPROX_PERCENTILE_CONT is not expected to receive the type {e:?}"
            ),
        }
    }

    /// Returns `values`, which hold no nulls, sorted in IEEE 754 totalOrder
    /// and converted to `f64`.
    ///
    /// Sorts in the values' own type before converting, as converting a
    /// signaling NaN to `f64` may quiet it and so change its place among NaNs.
    fn sort_and_convert_to_float(values: &ArrayRef) -> Result<Vec<f64>> {
        debug_assert!(
            values.null_count() == 0,
            "sort_and_convert_to_float assumes nulls have already been filtered out"
        );
        match values.data_type() {
            DataType::Float64 => {
                let mut sorted = downcast_value!(values, Float64Array).values().to_vec();
                sort_total_order(&mut sorted);
                Ok(sorted)
            }
            DataType::Float32 => {
                let mut sorted = downcast_value!(values, Float32Array).values().to_vec();
                sort_total_order(&mut sorted);
                Ok(sorted.into_iter().map(|v| v as f64).collect())
            }
            DataType::Float16 => {
                let mut sorted = downcast_value!(values, Float16Array).values().to_vec();
                sort_total_order(&mut sorted);
                Ok(sorted.into_iter().map(|v| v.to_f64()).collect())
            }
            e => internal_err!(
                "APPROX_PERCENTILE_CONT is not expected to receive the type {e:?}"
            ),
        }
    }
}

impl Accumulator for ApproxPercentileAccumulator {
    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        let mut state: Vec<ScalarValue> =
            self.digest.to_scalar_state().into_iter().collect();
        state.push(ScalarValue::Float64(self.percentile.get().ok()));
        Ok(state)
    }

    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        if values.len() > 1 {
            self.resolve_percentile(&values[1])?;
        }

        // Remove any nulls before computing the percentile
        let mut values = Arc::clone(&values[0]);
        if values.null_count() > 0 {
            values = filter(&values, &is_not_null(&values)?)?;
        }
        let sorted_values =
            ApproxPercentileAccumulator::sort_and_convert_to_float(&values)?;
        self.digest = self.digest.merge_sorted_f64(&sorted_values);
        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        if self.digest.count() == 0.0 {
            return ScalarValue::try_from(self.return_type.clone());
        }
        let q = self
            .digest
            .estimate_quantile(self.percentile.effective_percentile()?);

        // These acceptable return types MUST match the validation in
        // ApproxPercentile::create_accumulator.
        Ok(match &self.return_type {
            DataType::Float16 => ScalarValue::Float16(Some(half::f16::from_f64(q))),
            DataType::Float32 => ScalarValue::Float32(Some(q as f32)),
            DataType::Float64 => ScalarValue::Float64(Some(q)),
            v => unreachable!("unexpected return type {}", v),
        })
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        if states.is_empty() {
            return Ok(());
        }

        if let Some(percentile_array) = states.get(STATE_PERCENTILE_IDX) {
            self.percentile.resolve(percentile_array)?;
        }

        let tdigest_states = &states[..STATE_PERCENTILE_IDX];
        let states = (0..tdigest_states[0].len())
            .map(|index| {
                tdigest_states
                    .iter()
                    .map(|array| ScalarValue::try_from_array(array, index))
                    .collect::<Result<Vec<_>>>()
                    .map(|state| TDigest::from_scalar_state(&state))
            })
            .collect::<Result<Vec<_>>>()?;

        self.merge_digests(&states);

        Ok(())
    }

    fn size(&self) -> usize {
        size_of_val(self) + self.digest.size() - size_of_val(&self.digest)
            + self.return_type.size()
            - size_of_val(&self.return_type)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{
        Array, ArrayRef, BooleanArray, Decimal128Array, Float16Array, Float32Array,
        Float64Array, Int8Array, Int16Array, Int32Array, Int64Array, UInt8Array,
        UInt16Array, UInt32Array, UInt64Array,
    };
    use arrow::compute::{SortOptions, cast, filter, is_not_null, sort_to_indices, take};
    use arrow::datatypes::DataType;
    use datafusion_common::{Result, ScalarValue};
    use datafusion_expr::{Accumulator, EmitTo, GroupsAccumulator};
    use datafusion_functions_aggregate_common::aggregate::groups_accumulator::GroupsAccumulatorAdapter;
    use datafusion_functions_aggregate_common::tdigest::TDigest;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use crate::approx_percentile_cont::{
        ApproxPercentileAccumulator, STATE_PERCENTILE_IDX,
    };
    use crate::utils::{PercentileParam, PercentileParamState};

    fn make_accumulator() -> ApproxPercentileAccumulator {
        ApproxPercentileAccumulator::new_with_max_size(
            PercentileParam {
                aggregate_fn_name: "APPROX_PERCENTILE_CONT".to_string(),
                state: PercentileParamState::Resolved(0.5),
                is_desc: false,
            },
            DataType::Float64,
            100,
        )
    }

    /// The reference that `sort_total_order` must match: an
    /// [`ApproxPercentileAccumulator`] whose update sorts each batch with
    /// arrow's comparison sort in the input's type, then converts it to `f64`.
    #[derive(Debug)]
    struct ComparisonSortAccumulator(ApproxPercentileAccumulator);

    impl Accumulator for ComparisonSortAccumulator {
        fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
            let mut values = Arc::clone(&values[0]);
            if values.null_count() > 0 {
                values = filter(&values, &is_not_null(&values)?)?;
            }
            let sorted = arrow::compute::sort(&values, None)?;
            let sorted = ApproxPercentileAccumulator::convert_to_float(&sorted)?;
            self.0.digest = self.0.digest.merge_sorted_f64(&sorted);
            Ok(())
        }

        fn evaluate(&mut self) -> Result<ScalarValue> {
            self.0.evaluate()
        }

        fn state(&mut self) -> Result<Vec<ScalarValue>> {
            self.0.state()
        }

        fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
            self.0.merge_batch(states)
        }

        fn size(&self) -> usize {
            self.0.size()
        }
    }

    /// Every field of `digest`, as bits.
    fn digest_bits(digest: &TDigest) -> Vec<u64> {
        let mut bits = vec![
            digest.max_size() as u64,
            digest.sum().to_bits(),
            digest.count().to_bits(),
            digest.max().to_bits(),
            digest.min().to_bits(),
        ];
        for centroid in digest.centroids() {
            bits.extend([centroid.mean().to_bits(), centroid.weight().to_bits()]);
        }
        bits
    }

    fn scalar_bits(value: &ScalarValue) -> Option<u64> {
        match value {
            ScalarValue::Float16(v) => v.map(|v| u64::from(v.to_bits())),
            ScalarValue::Float32(v) => v.map(|v| u64::from(v.to_bits())),
            ScalarValue::Float64(v) => v.map(f64::to_bits),
            other => panic!("unexpected percentile {other:?}"),
        }
    }

    fn array_bits(array: &ArrayRef) -> Result<Vec<Option<u64>>> {
        (0..array.len())
            .map(|row| Ok(scalar_bits(&ScalarValue::try_from_array(array, row)?)))
            .collect()
    }

    /// The bits of each group's digest in `state`.
    fn state_bits(state: &[ArrayRef]) -> Result<Vec<Vec<u64>>> {
        (0..state[0].len())
            .map(|row| {
                let row = state
                    .iter()
                    .map(|column| ScalarValue::try_from_array(column, row))
                    .collect::<Result<Vec<_>>>()?;
                let (digest, percentile) = row.split_at(STATE_PERCENTILE_IDX);
                let mut bits = digest_bits(&TDigest::from_scalar_state(digest));
                for value in percentile {
                    let ScalarValue::Float64(value) = value else {
                        return datafusion_common::internal_err!(
                            "percentile state is {value}"
                        );
                    };
                    bits.push(value.map_or(0, f64::to_bits));
                }
                Ok(bits)
            })
            .collect()
    }

    /// The numeric types `approx_percentile_cont` takes. A float reaches the
    /// accumulator in its own type; the signature casts any other to `Float64`.
    fn source_types() -> Vec<DataType> {
        vec![
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64,
            DataType::Decimal128(38, 3),
            DataType::Float16,
            DataType::Float32,
            DataType::Float64,
        ]
    }

    /// Sets the quiet bit of a signaling NaN, in a debug build only. There
    /// `merge_sorted_f64` asserts that its input is sorted as `f64`, which a
    /// `Float32` or `Float16` signaling NaN breaks: sorted in its own type and
    /// then quieted by the conversion to `f64`, it can land after a NaN it now
    /// orders before. A release build has no such assertion and keeps them.
    fn quiet_in_debug(bits: u64, nan_exponent: u64, quiet_bit: u64) -> u64 {
        let nan = bits & nan_exponent == nan_exponent && bits & (quiet_bit - 1) != 0;
        if cfg!(debug_assertions) && nan {
            bits | quiet_bit
        } else {
            bits
        }
    }

    /// `len` values of `data_type`, about `null_percent` of them null, of one
    /// shape, `kind`: 0, any values; 1, integers below 5,000, like durations;
    /// 2, those with edge cases among them.
    fn source_values(
        data_type: &DataType,
        kind: usize,
        len: usize,
        null_percent: u32,
        rng: &mut StdRng,
    ) -> Result<ArrayRef> {
        const INTEGER_EDGES: [i64; 8] = [
            i64::MIN,
            i64::MAX,
            (1 << 53) + 1,
            -(1 << 53) - 1,
            (1 << 53) + 3,
            0,
            -1,
            1,
        ];
        const F64_EDGES: [u64; 12] = [
            0x7FF8_0000_0000_0000,
            0x7FF8_0000_0000_0001,
            0x7FF0_0000_0000_0001,
            0xFFF8_0000_0000_0000,
            0xFFF0_0000_0000_0001,
            0x7FF0_0000_0000_0000,
            0xFFF0_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x8000_0000_0000_0000,
            0x0000_0000_0000_0001,
            0x800F_FFFF_FFFF_FFFF,
            0x7FEF_FFFF_FFFF_FFFF,
        ];
        // An integer, or the bits of a float with `edge` the bits of an edge case.
        let raw = |rng: &mut StdRng, any: fn(&mut StdRng) -> i64, edge: i64| match kind {
            0 => any(rng),
            1 => rng.random_range(0..5_000),
            _ if rng.random_range(0..64) == 0 => edge,
            _ => rng.random_range(0..5_000),
        };
        let mut valid = (0..len)
            .map(|_| rng.random_range(0..100) >= null_percent)
            .collect::<Vec<_>>()
            .into_iter();
        let mut column = |rng: &mut StdRng, value: &mut dyn FnMut(&mut StdRng) -> i64| {
            (0..len)
                .map(|_| {
                    let value = value(rng);
                    valid.next().unwrap_or(true).then_some(value)
                })
                .collect::<Vec<_>>()
        };
        let integer_edge =
            |rng: &mut StdRng| INTEGER_EDGES[rng.random_range(0..INTEGER_EDGES.len())];
        let float_edge = |rng: &mut StdRng| {
            f64::from_bits(F64_EDGES[rng.random_range(0..F64_EDGES.len())])
        };
        let array: ArrayRef = match data_type {
            DataType::Int8 => Arc::new(Int8Array::from_iter(
                column(rng, &mut |rng| {
                    let edge = integer_edge(rng);
                    raw(rng, |rng| rng.random(), edge)
                })
                .into_iter()
                .map(|v| v.map(|v| v as i8)),
            )),
            DataType::Int16 => Arc::new(Int16Array::from_iter(
                column(rng, &mut |rng| {
                    let edge = integer_edge(rng);
                    raw(rng, |rng| rng.random(), edge)
                })
                .into_iter()
                .map(|v| v.map(|v| v as i16)),
            )),
            DataType::Int32 => Arc::new(Int32Array::from_iter(
                column(rng, &mut |rng| {
                    let edge = integer_edge(rng);
                    raw(rng, |rng| rng.random(), edge)
                })
                .into_iter()
                .map(|v| v.map(|v| v as i32)),
            )),
            DataType::Int64 => Arc::new(Int64Array::from(column(rng, &mut |rng| {
                let edge = integer_edge(rng);
                raw(rng, |rng| rng.random(), edge)
            }))),
            DataType::UInt8 => Arc::new(UInt8Array::from_iter(
                column(rng, &mut |rng| {
                    let edge = integer_edge(rng);
                    raw(rng, |rng| rng.random(), edge)
                })
                .into_iter()
                .map(|v| v.map(|v| v as u8)),
            )),
            DataType::UInt16 => Arc::new(UInt16Array::from_iter(
                column(rng, &mut |rng| {
                    let edge = integer_edge(rng);
                    raw(rng, |rng| rng.random(), edge)
                })
                .into_iter()
                .map(|v| v.map(|v| v as u16)),
            )),
            DataType::UInt32 => Arc::new(UInt32Array::from_iter(
                column(rng, &mut |rng| {
                    let edge = integer_edge(rng);
                    raw(rng, |rng| rng.random(), edge)
                })
                .into_iter()
                .map(|v| v.map(|v| v as u32)),
            )),
            DataType::UInt64 => Arc::new(UInt64Array::from_iter(
                column(rng, &mut |rng| {
                    let edge = integer_edge(rng);
                    raw(rng, |rng| rng.random(), edge)
                })
                .into_iter()
                .map(|v| v.map(|v| v as u64)),
            )),
            DataType::Decimal128(precision, scale) => Arc::new(
                Decimal128Array::from_iter(
                    column(rng, &mut |rng| {
                        let edge = integer_edge(rng);
                        raw(rng, |rng| rng.random(), edge)
                    })
                    .into_iter()
                    .map(|v| v.map(|v| i128::from(v) * 1_000 + 7)),
                )
                .with_precision_and_scale(*precision, *scale)?,
            ),
            DataType::Float64 => Arc::new(Float64Array::from_iter(
                column(rng, &mut |rng| {
                    let edge = float_edge(rng).to_bits() as i64;
                    let raw = raw(rng, |rng| rng.random(), edge);
                    if kind == 0 || raw == edge {
                        raw
                    } else {
                        (raw as f64).to_bits() as i64
                    }
                })
                .into_iter()
                .map(|v| v.map(|v| f64::from_bits(v as u64))),
            )),
            DataType::Float32 => Arc::new(Float32Array::from_iter(
                column(rng, &mut |rng| {
                    let edge = (float_edge(rng) as f32).to_bits() as i64;
                    let raw = raw(rng, |rng| rng.random::<u32>() as i64, edge);
                    let bits = if kind == 0 || raw == edge {
                        raw as u64
                    } else {
                        u64::from((raw as f32).to_bits())
                    };
                    quiet_in_debug(bits, 0x7F80_0000, 0x0040_0000) as i64
                })
                .into_iter()
                .map(|v| v.map(|v| f32::from_bits(v as u32))),
            )),
            DataType::Float16 => Arc::new(Float16Array::from_iter(
                column(rng, &mut |rng| {
                    let edge = half::f16::from_f64(float_edge(rng)).to_bits() as i64;
                    let raw = raw(rng, |rng| rng.random::<u16>() as i64, edge);
                    let bits = if kind == 0 || raw == edge {
                        raw as u64
                    } else {
                        u64::from(half::f16::from_f64(raw as f64).to_bits())
                    };
                    quiet_in_debug(bits, 0x7C00, 0x0200) as i64
                })
                .into_iter()
                .map(|v| v.map(|v| half::f16::from_bits(v as u16))),
            )),
            other => unreachable!("not a source type: {other}"),
        };
        if matches!(
            data_type,
            DataType::Float16 | DataType::Float32 | DataType::Float64
        ) {
            Ok(array)
        } else {
            Ok(cast(&array, &DataType::Float64)?)
        }
    }

    /// `values` as they are, or sorted ascending or descending, or sorted but
    /// for a few values swapped late on: orders a sort may take shortcuts for.
    fn in_some_order(values: &ArrayRef, rng: &mut StdRng) -> Result<ArrayRef> {
        let order = rng.random_range(0..5);
        if order > 2 || values.is_empty() {
            return Ok(Arc::clone(values));
        }
        let options = SortOptions {
            descending: order == 1,
            nulls_first: rng.random(),
        };
        let mut indices = sort_to_indices(values, Some(options), None)?
            .values()
            .to_vec();
        if order == 2 {
            let len = indices.len();
            for _ in 0..3 {
                indices.swap(
                    rng.random_range(len / 2..len),
                    rng.random_range(len / 2..len),
                );
            }
        }
        Ok(take(values, &UInt32Array::from(indices), None)?)
    }

    fn percentile_param(percentile: f64) -> PercentileParam {
        PercentileParam {
            aggregate_fn_name: "APPROX_PERCENTILE_CONT".to_string(),
            state: PercentileParamState::Resolved(percentile),
            is_desc: false,
        }
    }

    /// Feeds `batches` to an accumulator that sorts with `sort_total_order`
    /// and to a [`ComparisonSortAccumulator`], and requires their digests
    /// after each batch and their percentiles to have the same bits.
    fn check_ungrouped(
        batches: &[ArrayRef],
        data_type: &DataType,
        percentile: f64,
        context: &str,
    ) -> Result<()> {
        let mut radix = ApproxPercentileAccumulator::new(
            percentile_param(percentile),
            data_type.clone(),
        );
        let mut comparison = ComparisonSortAccumulator(ApproxPercentileAccumulator::new(
            percentile_param(percentile),
            data_type.clone(),
        ));
        for (i, batch) in batches.iter().enumerate() {
            radix.update_batch(std::slice::from_ref(batch))?;
            comparison.update_batch(std::slice::from_ref(batch))?;
            assert_eq!(
                digest_bits(&radix.digest),
                digest_bits(&comparison.0.digest),
                "{context}: digest after batch {i}"
            );
        }
        assert_eq!(
            scalar_bits(&radix.evaluate()?),
            scalar_bits(&comparison.evaluate()?),
            "{context}: percentile"
        );
        Ok(())
    }

    /// One batch of values for each group, with the group of each row and an
    /// optional filter.
    type GroupedBatch = (ArrayRef, Vec<usize>, Option<BooleanArray>);

    /// As [`check_ungrouped`], per group through [`GroupsAccumulatorAdapter`],
    /// which hands each group's rows of a batch to its own accumulator: two
    /// partial aggregations of every other batch, and a final one merging
    /// their states, as a partitioned `GROUP BY` runs.
    fn check_grouped(
        batches: &[GroupedBatch],
        groups: usize,
        data_type: &DataType,
        percentile: f64,
        context: &str,
    ) -> Result<()> {
        let adapter = |radix: bool| {
            let data_type = data_type.clone();
            GroupsAccumulatorAdapter::new(move || -> Result<Box<dyn Accumulator>> {
                let accumulator = ApproxPercentileAccumulator::new(
                    percentile_param(percentile),
                    data_type.clone(),
                );
                Ok(if radix {
                    Box::new(accumulator)
                } else {
                    Box::new(ComparisonSortAccumulator(accumulator))
                })
            })
        };
        if batches.is_empty() {
            // No batch makes no group.
            return Ok(());
        }
        let mut answers = vec![];
        for radix in [true, false] {
            let mut partials = [adapter(radix), adapter(radix)];
            for (i, (values, group_indices, opt_filter)) in batches.iter().enumerate() {
                partials[i % 2].update_batch(
                    std::slice::from_ref(values),
                    group_indices,
                    opt_filter.as_ref(),
                    groups,
                )?;
            }
            let mut merged = adapter(radix);
            let mut states = vec![];
            for partial in &mut partials {
                let state = partial.state(EmitTo::All)?;
                if state.is_empty() {
                    // A partial aggregation that took no batch has no groups.
                    continue;
                }
                let group_indices = (0..state[0].len()).collect::<Vec<_>>();
                merged.merge_batch(&state, &group_indices, groups)?;
                states.push(state_bits(&state)?);
            }
            answers.push((states, array_bits(&merged.evaluate(EmitTo::All)?)?));
        }
        assert_eq!(answers[0], answers[1], "{context}");
        Ok(())
    }

    /// Sorting each batch with `sort_total_order` gives the same digests and
    /// percentiles, bit for bit, as sorting it with the comparison sort: for
    /// every type the function takes, ungrouped and per group, with and without
    /// nulls, and for empty inputs, inputs of only nulls and empty groups.
    #[test]
    fn sorting_by_sort_total_order_answers_as_the_comparison_sort_does() -> Result<()> {
        const BATCH_LENGTHS: [usize; 9] = [0, 1, 5, 127, 128, 200, 1_000, 2_048, 8_192];
        const PERCENTILES: [f64; 5] = [0.0, 0.01, 0.5, 0.99, 1.0];
        for seed in 0..2_u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            for source in source_types() {
                for kind in 0..3 {
                    for null_percent in [0, 10, 100] {
                        let batches = (0..rng.random_range(0..5))
                            .map(|_| {
                                let len = BATCH_LENGTHS[rng.random_range(0..9)];
                                let values = source_values(
                                    &source,
                                    kind,
                                    len,
                                    null_percent,
                                    &mut rng,
                                )?;
                                in_some_order(&values, &mut rng)
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let data_type = match source {
                            DataType::Float16 | DataType::Float32 => source.clone(),
                            _ => DataType::Float64,
                        };
                        let percentile = PERCENTILES[rng.random_range(0..5)];
                        let context = format!(
                            "seed {seed}, {source}, kind {kind}, {null_percent}% nulls, \
                             lengths {:?}, percentile {percentile}",
                            batches.iter().map(|b| b.len()).collect::<Vec<_>>()
                        );
                        check_ungrouped(&batches, &data_type, percentile, &context)?;
                        for groups in [1, 3, 8, 64] {
                            let grouped = batches
                                .iter()
                                .map(|values| {
                                    let group_indices = (0..values.len())
                                        .map(|_| rng.random_range(0..groups))
                                        .collect();
                                    let opt_filter =
                                        (rng.random_range(0..3) == 0).then(|| {
                                            (0..values.len())
                                                .map(|_| match rng.random_range(0..4) {
                                                    0 => None,
                                                    1 => Some(false),
                                                    _ => Some(true),
                                                })
                                                .collect::<BooleanArray>()
                                        });
                                    (Arc::clone(values), group_indices, opt_filter)
                                })
                                .collect::<Vec<_>>();
                            check_grouped(
                                &grouped,
                                groups,
                                &data_type,
                                percentile,
                                &format!("{context}, {groups} groups"),
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_combine_approx_percentile_accumulator() {
        let mut digests: Vec<TDigest> = Vec::new();

        // one TDigest with 50_000 values from 1 to 1_000
        for _ in 1..=50 {
            let t = TDigest::new(100);
            let values: Vec<_> = (1..=1_000).map(f64::from).collect();
            let t = t.merge_unsorted_f64(values);
            digests.push(t)
        }

        let t1 = TDigest::merge_digests(&digests);
        let t2 = TDigest::merge_digests(&digests);

        let mut accumulator = make_accumulator();

        accumulator.merge_digests(&[t1]);
        assert_eq!(accumulator.digest.count(), 50_000.0);
        accumulator.merge_digests(&[t2]);
        assert_eq!(accumulator.digest.count(), 100_000.0);
    }
}
