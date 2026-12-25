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

use std::marker::PhantomData;
use std::mem::size_of;
use std::sync::{Arc, Weak};

use arrow::array::{Array, ArrayRef, AsArray, Int64Array, new_null_array};
use arrow::buffer::NullBuffer;
use arrow::compute::take;
use arrow::datatypes::{
    ArrowDictionaryKeyType, ArrowNativeType, DataType, Field, Int8Type, Int16Type,
    Int32Type, Int64Type, Schema, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use datafusion_common::{Result, exec_err};
use datafusion_expr::EmitTo;
use hashbrown::HashMap;

use crate::aggregates::group_values::dictionary::{
    into_dictionary, is_cached, key_type_fits,
};
use crate::aggregates::group_values::{
    GroupValues, new_group_values as new_inner_group_values,
};
use crate::aggregates::order::GroupClustering;

const UNRESOLVED: usize = usize::MAX;
const PENDING: usize = usize::MAX - 1;
// Sparse entries store both the dictionary index and group id plus hash-table
// metadata, so prefer the faster dense cache until it would be over 4x larger.
const SPARSE_CACHE_RATIO: usize = 4;
// Arrow arrays are bounded by `isize::MAX`, leaving the high bit available to
// tag unresolved row entries without allocating another row-sized buffer.
const PENDING_VALUE_BIT: usize = 1 << (usize::BITS - 1);

enum ValueToGroup {
    Dense(Vec<usize>),
    Sparse(HashMap<usize, usize>),
}

impl ValueToGroup {
    fn new(num_values: usize, num_keys: usize) -> Self {
        // A dense cache has a much cheaper hot-path lookup and less overhead per
        // entry. Use a sparse cache only when initializing the dense cache would
        // touch substantially more entries than this batch can reference.
        if num_values <= num_keys.saturating_mul(SPARSE_CACHE_RATIO) {
            Self::Dense(vec![UNRESOLVED; num_values])
        } else {
            Self::Sparse(HashMap::new())
        }
    }

    fn maybe_promote(&mut self, num_values: usize) {
        let Self::Sparse(values) = self else {
            return;
        };
        if num_values > values.len().saturating_mul(SPARSE_CACHE_RATIO) {
            return;
        }

        let mut dense = vec![UNRESOLVED; num_values];
        for (&value_index, &group_index) in values.iter() {
            dense[value_index] = group_index;
        }
        *self = Self::Dense(dense);
    }
    #[inline(always)]
    fn get(&self, value_index: usize) -> usize {
        match self {
            Self::Dense(values) => values[value_index],
            Self::Sparse(values) => {
                values.get(&value_index).copied().unwrap_or(UNRESOLVED)
            }
        }
    }

    #[inline(always)]
    fn insert(&mut self, value_index: usize, group_index: usize) {
        match self {
            Self::Dense(values) => values[value_index] = group_index,
            Self::Sparse(values) => {
                values.insert(value_index, group_index);
            }
        }
    }

    fn reset(&mut self, value_index: usize) {
        match self {
            Self::Dense(values) => values[value_index] = UNRESOLVED,
            Self::Sparse(values) => {
                values.remove(&value_index);
            }
        }
    }

    fn allocation_size(&self) -> usize {
        match self {
            Self::Dense(values) => values.capacity() * size_of::<usize>(),
            Self::Sparse(values) => values.allocation_size(),
        }
    }

    fn remove_groups(&mut self, n: usize) {
        match self {
            Self::Dense(values) => {
                for group in values {
                    if *group == UNRESOLVED || *group == PENDING {
                        continue;
                    }
                    if *group < n {
                        *group = UNRESOLVED;
                    } else {
                        *group -= n;
                    }
                }
            }
            Self::Sparse(values) => {
                values.retain(|_, group| {
                    if *group < n {
                        false
                    } else {
                        *group -= n;
                        true
                    }
                });
            }
        }
    }
}

impl Default for ValueToGroup {
    fn default() -> Self {
        Self::Dense(vec![])
    }
}

/// A cache from a dictionary's value index to its group, read and written once
/// per row.
trait GroupCache {
    fn get(&self, value_index: usize) -> usize;

    fn set(&mut self, value_index: usize, group_index: usize);
}

impl GroupCache for Vec<usize> {
    #[inline(always)]
    fn get(&self, value_index: usize) -> usize {
        self[value_index]
    }

    #[inline(always)]
    fn set(&mut self, value_index: usize, group_index: usize) {
        self[value_index] = group_index;
    }
}

impl GroupCache for HashMap<usize, usize> {
    #[inline(always)]
    fn get(&self, value_index: usize) -> usize {
        HashMap::get(self, &value_index)
            .copied()
            .unwrap_or(UNRESOLVED)
    }

    #[inline(always)]
    fn set(&mut self, value_index: usize, group_index: usize) {
        self.insert(value_index, group_index);
    }
}

/// Sets each row's group from `cache`, or, for a value index the cache has not
/// resolved, marks the row with [`PENDING_VALUE_BIT`] and queues the index once.
/// A null key takes `null_group`, or stays [`PENDING`] with the null key queued
/// once.
#[inline(always)]
fn assign_groups<C: GroupCache, N: ArrowNativeType>(
    cache: &mut C,
    raw_keys: &[N],
    nulls: Option<&NullBuffer>,
    null_group: Option<usize>,
    groups: &mut [usize],
    pending: &mut Vec<PendingValue>,
    null_key_pending: &mut bool,
) {
    #[inline(always)]
    fn group_of<C: GroupCache>(
        cache: &mut C,
        pending: &mut Vec<PendingValue>,
        value_index: usize,
    ) -> usize {
        match cache.get(value_index) {
            UNRESOLVED => {
                cache.set(value_index, PENDING);
                pending.push(PendingValue::Value(value_index));
                PENDING_VALUE_BIT | value_index
            }
            PENDING => PENDING_VALUE_BIT | value_index,
            group_index => group_index,
        }
    }
    match nulls {
        None => {
            for (group, key) in groups.iter_mut().zip(raw_keys) {
                *group = group_of(cache, pending, key.as_usize());
            }
        }
        Some(nulls) => {
            for ((group, key), valid) in groups.iter_mut().zip(raw_keys).zip(nulls.iter())
            {
                if valid {
                    *group = group_of(cache, pending, key.as_usize());
                } else if let Some(null_group) = null_group {
                    *group = null_group;
                } else if !*null_key_pending {
                    // Queued where the first null key is, so new groups stay
                    // numbered in the order of their first rows.
                    *null_key_pending = true;
                    pending.push(PendingValue::NullKey);
                }
            }
        }
    }
}

enum PendingValue {
    Value(usize),
    NullKey,
}

/// [`GroupValues`] for a single dictionary-encoded group key.
struct GroupValuesDictionary<K: ArrowDictionaryKeyType + Send + Sync> {
    /// Group values stored using the specialized single-column implementation
    /// for the dictionary's value type.
    values: Box<dyn GroupValues>,
    /// Maps a value index in `cached_values` to its group id.
    value_to_group: ValueToGroup,
    /// Weak identity cache for the current dictionary values array.
    cached_values: Option<Weak<dyn Array>>,
    /// Group id for both null keys and keys that point to null values.
    null_group: Option<usize>,
    /// Whether new groups may be numbered in any order rather than by their
    /// first rows, which lets a batch whose keys use every value of its
    /// dictionary intern the values as they stand instead of a copy of them.
    any_group_order: bool,
    _phantom: PhantomData<K>,
}

impl<K: ArrowDictionaryKeyType + Send + Sync> GroupValuesDictionary<K> {
    fn try_new(
        value_field: Field,
        group_clustering: &GroupClustering,
        any_group_order: bool,
    ) -> Result<Self> {
        let schema = Arc::new(Schema::new(vec![value_field]));
        let values = new_inner_group_values(schema, group_clustering)?;
        Ok(Self {
            values,
            value_to_group: ValueToGroup::default(),
            cached_values: None,
            null_group: None,
            any_group_order,
            _phantom: PhantomData,
        })
    }

    fn sync_cache(&mut self, values: &ArrayRef, num_keys: usize) {
        if is_cached(self.cached_values.as_ref(), values) {
            return;
        }

        self.value_to_group = ValueToGroup::new(values.len(), num_keys);
        self.cached_values = Some(Arc::downgrade(values));
    }

    fn clear_cache(&mut self) {
        self.value_to_group = ValueToGroup::default();
        self.cached_values = None;
        self.null_group = None;
    }

    fn reset_pending(&mut self, pending: &[PendingValue]) {
        for value in pending {
            if let PendingValue::Value(value_index) = value {
                self.value_to_group.reset(*value_index);
            }
        }
    }

    /// Interns every value of `values` in the order they stand, and the null
    /// key when `null_key_pending`, recording each value's group.
    fn intern_every_value(
        &mut self,
        values: &ArrayRef,
        null_key_pending: bool,
        pending: &[PendingValue],
    ) -> Result<()> {
        let mut value_groups = Vec::with_capacity(values.len());
        if let Err(error) = self
            .values
            .intern(std::slice::from_ref(values), &mut value_groups)
        {
            self.reset_pending(pending);
            return Err(error);
        }
        debug_assert_eq!(value_groups.len(), values.len());
        for (value_index, group_index) in value_groups.into_iter().enumerate() {
            self.value_to_group.insert(value_index, group_index);
            if values.is_null(value_index) {
                self.null_group = Some(group_index);
            }
        }
        if null_key_pending && self.null_group.is_none() {
            let null = new_null_array(values.data_type(), 1);
            let mut null_groups = Vec::with_capacity(1);
            self.values.intern(&[null], &mut null_groups)?;
            self.null_group = null_groups.first().copied();
        }
        self.value_to_group.maybe_promote(values.len());
        Ok(())
    }

    fn check_key_overflow(&self) -> Result<()> {
        let non_null_count = self.values.len() - self.null_group.is_some() as usize;
        if !key_type_fits::<K>(non_null_count) {
            return exec_err!(
                "Dictionary key type {:?} cannot represent {} distinct values",
                K::DATA_TYPE,
                non_null_count
            );
        }
        Ok(())
    }

    fn remove_groups(&mut self, emit_to: EmitTo) {
        match emit_to {
            EmitTo::All => self.clear_cache(),
            EmitTo::First(n) => {
                self.value_to_group.remove_groups(n);
                self.null_group = self.null_group.and_then(|group| group.checked_sub(n));
            }
        }
    }
}

impl<K: ArrowDictionaryKeyType + Send + Sync> GroupValues for GroupValuesDictionary<K> {
    fn intern(&mut self, cols: &[ArrayRef], groups: &mut Vec<usize>) -> Result<()> {
        assert_eq!(cols.len(), 1);
        let dictionary = cols[0].as_dictionary::<K>();
        let values = dictionary.values();
        let keys = dictionary.keys();
        self.sync_cache(values, keys.len() - keys.null_count());

        groups.clear();
        groups.resize(dictionary.len(), PENDING);
        let mut pending = vec![];
        let mut null_key_pending = false;
        let raw_keys = keys.values();
        let nulls = keys.nulls().filter(|nulls| nulls.null_count() > 0);
        // One loop per kind of cache, so the cache's kind is not matched per row.
        match &mut self.value_to_group {
            ValueToGroup::Dense(cache) => assign_groups(
                cache,
                raw_keys,
                nulls,
                self.null_group,
                groups,
                &mut pending,
                &mut null_key_pending,
            ),
            ValueToGroup::Sparse(cache) => assign_groups(
                cache,
                raw_keys,
                nulls,
                self.null_group,
                groups,
                &mut pending,
                &mut null_key_pending,
            ),
        }

        let referenced_values = pending.len() - usize::from(null_key_pending);
        if self.any_group_order
            && referenced_values > 0
            && referenced_values == values.len()
        {
            // The keys use every value: intern the values as they stand.
            self.intern_every_value(values, null_key_pending, &pending)?;
            for group in groups.iter_mut() {
                if *group == PENDING {
                    *group = self.null_group.expect("null key was resolved");
                } else if *group & PENDING_VALUE_BIT != 0 {
                    let value_index = *group & !PENDING_VALUE_BIT;
                    *group = self.value_to_group.get(value_index);
                }
            }
        } else if !pending.is_empty() {
            let indices: Int64Array = pending
                .iter()
                .map(|pending| match pending {
                    PendingValue::Value(value_index) => Some(*value_index as i64),
                    PendingValue::NullKey => None,
                })
                .collect();
            let pending_values = match take(values.as_ref(), &indices, None) {
                Ok(values) => values,
                Err(error) => {
                    self.reset_pending(&pending);
                    return Err(error.into());
                }
            };
            let mut pending_groups = Vec::with_capacity(pending.len());
            if let Err(error) = self.values.intern(&[pending_values], &mut pending_groups)
            {
                self.reset_pending(&pending);
                return Err(error);
            }
            debug_assert_eq!(pending_groups.len(), pending.len());

            for (pending, group_index) in pending.into_iter().zip(pending_groups) {
                match pending {
                    PendingValue::Value(value_index) => {
                        self.value_to_group.insert(value_index, group_index);
                        if values.is_null(value_index) {
                            self.null_group = Some(group_index);
                        }
                    }
                    PendingValue::NullKey => self.null_group = Some(group_index),
                }
            }
            self.value_to_group.maybe_promote(values.len());

            for group in groups.iter_mut() {
                if *group == PENDING {
                    *group = self.null_group.expect("null key was resolved");
                } else if *group & PENDING_VALUE_BIT != 0 {
                    let value_index = *group & !PENDING_VALUE_BIT;
                    *group = self.value_to_group.get(value_index);
                }
            }
        }

        debug_assert!(
            groups
                .iter()
                .all(|&group| group != PENDING && group & PENDING_VALUE_BIT == 0)
        );
        self.check_key_overflow()
    }

    fn size(&self) -> usize {
        self.values.size() + self.value_to_group.allocation_size() + size_of::<Self>()
    }

    fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    fn len(&self) -> usize {
        self.values.len()
    }

    fn emit(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        let emitted_null = match emit_to {
            EmitTo::All => self.null_group,
            EmitTo::First(n) => self.null_group.filter(|&group| group < n),
        };
        let mut output = self.values.emit(emit_to)?;
        debug_assert_eq!(output.len(), 1);
        let values = output.pop().expect("one dictionary value column");
        self.remove_groups(emit_to);
        Ok(vec![into_dictionary::<K>(values, None, emitted_null)])
    }

    fn clear_shrink(&mut self, num_rows: usize) {
        self.values.clear_shrink(num_rows);
        self.value_to_group = ValueToGroup::default();
        self.cached_values = None;
        self.null_group = None;
    }
}

pub(in crate::aggregates::group_values) fn new_group_values(
    field: &Field,
    group_clustering: &GroupClustering,
) -> Result<Box<dyn GroupValues>> {
    new_dictionary_group_values(field, group_clustering, false)
}

/// Group values of the dictionary column `field` used only to give each value
/// an id: ids of new values need not follow the values' first rows, so a batch
/// whose keys use every value of its dictionary interns the values as they
/// stand rather than a copy of them in first-row order.
pub(in crate::aggregates::group_values) fn new_value_ids(
    field: &Field,
) -> Result<Box<dyn GroupValues>> {
    new_dictionary_group_values(field, &GroupClustering::None, true)
}

fn new_dictionary_group_values(
    field: &Field,
    group_clustering: &GroupClustering,
    any_group_order: bool,
) -> Result<Box<dyn GroupValues>> {
    let DataType::Dictionary(key_type, value_type) = field.data_type() else {
        unreachable!("single dictionary group values require a dictionary field")
    };
    let value_field = Field::new("", value_type.as_ref().clone(), true);

    macro_rules! single_dict {
        ($K:ty) => {
            Ok(Box::new(GroupValuesDictionary::<$K>::try_new(
                value_field,
                group_clustering,
                any_group_order,
            )?) as Box<dyn GroupValues>)
        };
    }

    match key_type.as_ref() {
        DataType::Int8 => single_dict!(Int8Type),
        DataType::Int16 => single_dict!(Int16Type),
        DataType::Int32 => single_dict!(Int32Type),
        DataType::Int64 => single_dict!(Int64Type),
        DataType::UInt8 => single_dict!(UInt8Type),
        DataType::UInt16 => single_dict!(UInt16Type),
        DataType::UInt32 => single_dict!(UInt32Type),
        DataType::UInt64 => single_dict!(UInt64Type),
        _ => datafusion_common::not_impl_err!(
            "Dictionary key type {key_type} not supported in single-column group values"
        ),
    }
}

#[cfg(test)]
mod tests {
    use arrow::array::{ArrayRef, DictionaryArray, Int8Array, Int32Array, StringArray};
    use arrow::compute::cast;
    use arrow::datatypes::{Int8Type, Int32Type};

    use super::*;

    fn i32_dict(keys: &[Option<i32>], values: &[Option<&str>]) -> ArrayRef {
        Arc::new(DictionaryArray::<Int32Type>::new(
            Int32Array::from(keys.to_vec()),
            Arc::new(StringArray::from(values.to_vec())),
        ))
    }

    fn str_values(arr: &ArrayRef) -> Vec<Option<String>> {
        let plain = cast(arr.as_ref(), &DataType::Utf8).unwrap();
        plain
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap()
            .iter()
            .map(|v| v.map(|s| s.to_owned()))
            .collect()
    }

    fn i8_dict(keys: Vec<Option<i8>>, values: Vec<String>) -> ArrayRef {
        Arc::new(DictionaryArray::<Int8Type>::new(
            Int8Array::from(keys),
            Arc::new(StringArray::from(values)),
        ))
    }

    #[test]
    fn handles_dictionary_changes_and_emit() {
        let field = Field::new(
            "group",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            true,
        );
        let mut group_values = new_group_values(&field, &GroupClustering::None).unwrap();

        let mut groups = vec![];
        let batch = i32_dict(
            &[Some(0), Some(1), Some(0), None, Some(2)],
            &[Some("a"), Some("b"), None, Some("unused")],
        );
        group_values.intern(&[batch], &mut groups).unwrap();
        assert_eq!(groups, vec![0, 1, 0, 2, 2]);
        assert_eq!(group_values.len(), 3);

        // A later batch can use a different dictionary and key ordering.
        let batch = i32_dict(
            &[Some(0), Some(1), Some(2), Some(3)],
            &[Some("b"), Some("c"), Some("a"), None],
        );
        group_values.intern(&[batch], &mut groups).unwrap();
        assert_eq!(groups, vec![1, 3, 0, 2]);

        let emitted = group_values.emit(EmitTo::First(2)).unwrap();
        assert_eq!(
            str_values(&emitted[0]),
            vec![Some("a".into()), Some("b".into())]
        );
        assert_eq!(group_values.len(), 2);

        // Group ids restart at zero for the retained groups after a partial emit.
        let batch = i32_dict(&[Some(0), Some(1), Some(2)], &[Some("c"), None, Some("d")]);
        group_values.intern(&[batch], &mut groups).unwrap();
        assert_eq!(groups, vec![1, 0, 2]);

        let emitted = group_values.emit(EmitTo::All).unwrap();
        assert_eq!(
            str_values(&emitted[0]),
            vec![None, Some("c".into()), Some("d".into())]
        );
        assert!(group_values.is_empty());
    }

    /// Value ids of a batch whose keys use every value of its dictionary are
    /// interned as the values stand, so they follow the dictionary's order
    /// rather than the rows'; one value under two keys is still one id, and a
    /// null key shares the null value's id. A batch using some values takes
    /// the values it uses, in the order of their first rows.
    #[test]
    fn value_ids_intern_a_fully_used_dictionary_as_it_stands() {
        let field = Field::new(
            "group",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            true,
        );
        let mut ids = new_value_ids(&field).unwrap();
        let mut groups = vec![];
        // Rows: NULL value, "b", "a", "b" under another key, NULL key.
        let batch = i32_dict(
            &[Some(3), Some(0), Some(1), Some(2), None],
            &[Some("b"), Some("a"), Some("b"), None],
        );
        ids.intern(&[batch], &mut groups).unwrap();
        assert_eq!(groups, vec![2, 0, 1, 0, 2]);

        // Another dictionary: a null key takes the null value's id.
        let batch = i32_dict(&[None, Some(0), Some(1)], &[Some("c"), Some("a")]);
        ids.intern(&[batch], &mut groups).unwrap();
        assert_eq!(groups, vec![2, 3, 1]);

        // Some values unused: the used ones are taken in first-row order.
        let batch = i32_dict(&[Some(2), Some(0)], &[Some("e"), Some("a"), Some("d")]);
        ids.intern(&[batch], &mut groups).unwrap();
        assert_eq!(groups, vec![4, 5]);

        let emitted = ids.emit(EmitTo::All).unwrap();
        assert_eq!(
            str_values(&emitted[0]),
            vec![
                Some("b".into()),
                Some("a".into()),
                None,
                Some("c".into()),
                Some("d".into()),
                Some("e".into())
            ]
        );

        // A null key and no null value: the null gets an id after the values.
        let mut ids = new_value_ids(&field).unwrap();
        let batch = i32_dict(&[None, Some(1), Some(0)], &[Some("c"), Some("a")]);
        ids.intern(&[batch], &mut groups).unwrap();
        assert_eq!(groups, vec![2, 1, 0]);
        let emitted = ids.emit(EmitTo::All).unwrap();
        assert_eq!(
            str_values(&emitted[0]),
            vec![Some("c".into()), Some("a".into()), None]
        );

        // The group values of a dictionary column number groups by first rows.
        let mut group_values = new_group_values(&field, &GroupClustering::None).unwrap();
        let batch = i32_dict(
            &[Some(3), Some(0), Some(1), Some(2), None],
            &[Some("b"), Some("a"), Some("b"), None],
        );
        group_values.intern(&[batch], &mut groups).unwrap();
        assert_eq!(groups, vec![0, 1, 2, 1, 0]);
    }

    #[test]
    fn null_does_not_consume_dictionary_key_capacity() {
        let field = Field::new(
            "group",
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
            true,
        );
        let mut group_values = new_group_values(&field, &GroupClustering::None).unwrap();
        let mut keys = (0..=i8::MAX).map(Some).collect::<Vec<_>>();
        keys.push(None);
        let values = (0..=i8::MAX).map(|value| format!("v{value}")).collect();
        let mut groups = vec![];

        group_values
            .intern(&[i8_dict(keys, values)], &mut groups)
            .unwrap();
        assert_eq!(group_values.len(), i8::MAX as usize + 2);

        group_values.emit(EmitTo::First(1)).unwrap();
        group_values
            .intern(
                &[i8_dict(vec![Some(0)], vec!["replacement".to_string()])],
                &mut groups,
            )
            .unwrap();
        assert_eq!(group_values.len(), i8::MAX as usize + 2);

        let error = group_values
            .intern(
                &[i8_dict(vec![Some(0)], vec!["overflow".to_string()])],
                &mut groups,
            )
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("cannot represent 129 distinct values")
        );
    }

    #[test]
    fn cache_does_not_retain_dictionary_values() {
        let field = Field::new(
            "group",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            true,
        );
        let mut group_values = new_group_values(&field, &GroupClustering::None).unwrap();
        let input = i32_dict(&[Some(0)], &[Some("value")]);
        let values = Arc::clone(input.as_dictionary::<Int32Type>().values());
        let weak_values = Arc::downgrade(&values);
        let mut groups = vec![];

        group_values.intern(&[input], &mut groups).unwrap();
        drop(values);
        assert!(weak_values.upgrade().is_none());
    }

    #[test]
    fn partial_emit_reuses_shifted_cache() {
        let value_field = Field::new("", DataType::Utf8, true);
        let mut group_values = GroupValuesDictionary::<Int32Type>::try_new(
            value_field,
            &GroupClustering::None,
            false,
        )
        .unwrap();
        let values: ArrayRef = Arc::new(StringArray::from(vec!["a", "b", "c"]));
        let dictionary: ArrayRef = Arc::new(DictionaryArray::<Int32Type>::new(
            Int32Array::from(vec![0, 1, 2]),
            Arc::clone(&values),
        ));
        let mut groups = vec![];
        group_values.intern(&[dictionary], &mut groups).unwrap();

        let emitted = group_values.emit(EmitTo::First(1)).unwrap();
        assert_eq!(str_values(&emitted[0]), vec![Some("a".into())]);
        let ValueToGroup::Dense(cache) = &group_values.value_to_group else {
            panic!("small dictionaries use the dense cache");
        };
        assert_eq!(cache, &[UNRESOLVED, 0, 1]);

        let dictionary: ArrayRef = Arc::new(DictionaryArray::<Int32Type>::new(
            Int32Array::from(vec![1, 2]),
            values,
        ));
        group_values.intern(&[dictionary], &mut groups).unwrap();
        assert_eq!(groups, vec![0, 1]);
    }

    #[test]
    fn oversized_dictionary_uses_sparse_cache() {
        let value_field = Field::new("", DataType::Utf8, true);
        let mut group_values = GroupValuesDictionary::<Int32Type>::try_new(
            value_field,
            &GroupClustering::None,
            false,
        )
        .unwrap();
        let values: ArrayRef = Arc::new(StringArray::from_iter_values(
            (0..1_000).map(|value| format!("value_{value}")),
        ));
        let dictionary: ArrayRef = Arc::new(DictionaryArray::<Int32Type>::new(
            Int32Array::from(vec![999, 999]),
            Arc::clone(&values),
        ));
        let mut groups = vec![];

        group_values.intern(&[dictionary], &mut groups).unwrap();

        assert_eq!(groups, vec![0, 0]);
        let ValueToGroup::Sparse(cache) = &group_values.value_to_group else {
            panic!("oversized dictionary should not allocate a dense cache");
        };
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.get(&999), Some(&0));

        // Reusing the same values array with enough referenced entries promotes
        // the cache, preserving the mappings learned while it was sparse.
        let dictionary: ArrayRef = Arc::new(DictionaryArray::<Int32Type>::new(
            Int32Array::from_iter_values(0..249),
            values,
        ));
        group_values.intern(&[dictionary], &mut groups).unwrap();
        assert!(matches!(
            group_values.value_to_group,
            ValueToGroup::Dense(_)
        ));
        assert_eq!(groups, (1..250).collect::<Vec<_>>());
    }
}
