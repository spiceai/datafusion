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

//! [`GroupValuesPacked`]: multi-column group values whose key packs into one
//! fixed-width integer.

#[cfg(not(feature = "force_hash_collisions"))]
use std::hash::BuildHasher;
use std::mem::{self, size_of};
use std::slice;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, ArrowPrimitiveType, AsArray, DictionaryArray, PrimitiveArray,
    UInt64Array,
};
use arrow::buffer::{BooleanBuffer, NullBuffer, ScalarBuffer};
use arrow::compute::take;
use arrow::datatypes::{
    ArrowDictionaryKeyType, ArrowNativeType, DataType, Date32Type, Date64Type,
    DurationMicrosecondType, DurationMillisecondType, DurationNanosecondType,
    DurationSecondType, Field, Int8Type, Int16Type, Int32Type, Int64Type, Schema,
    SchemaRef, Time32MillisecondType, Time32SecondType, Time64MicrosecondType,
    Time64NanosecondType, TimeUnit, TimestampMicrosecondType, TimestampMillisecondType,
    TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type, UInt32Type,
    UInt64Type,
};
use datafusion_common::hash_utils::RandomState;
use datafusion_common::{Result, exec_err, internal_err};
use datafusion_execution::memory_pool::proxy::{HashTableAllocExt, VecAllocExt};
use datafusion_expr::EmitTo;
use hashbrown::hash_table::HashTable;

use crate::aggregates::group_values::single_group_by::dictionary::new_value_ids;
use crate::aggregates::group_values::{GroupValues, HashValue};

/// The fewest bits a dictionary column's value ids get in the packed key. Ids
/// count the distinct values a column has among the current groups, so 32 bits
/// is far beyond what any aggregation holds in memory; going past the share a
/// column was given is an error, never a wrong group.
const MIN_DICTIONARY_ID_BITS: u32 = 32;

/// A group key packed into one integer: a bit field per group-by column.
pub(crate) trait PackedKey:
    Copy + Default + Eq + HashValue + Send + Sync + 'static
{
    const BITS: u32;

    /// `bits` placed at bit `shift`; `bits` must fit below `Self::BITS - shift`.
    fn field(bits: u64, shift: u32) -> Self;

    fn or(self, other: Self) -> Self;

    /// The `width` (at most 64) bits at bit `shift`.
    fn bits_at(self, shift: u32, width: u32) -> u64;
}

#[inline]
fn low_bits(width: u32) -> u64 {
    if width >= u64::BITS {
        u64::MAX
    } else {
        (1 << width) - 1
    }
}

impl PackedKey for u64 {
    const BITS: u32 = 64;

    #[inline]
    fn field(bits: u64, shift: u32) -> Self {
        bits << shift
    }

    #[inline]
    fn or(self, other: Self) -> Self {
        self | other
    }

    #[inline]
    fn bits_at(self, shift: u32, width: u32) -> u64 {
        (self >> shift) & low_bits(width)
    }
}

/// A 128-bit packed key, kept as two words so that a map entry needs only
/// 8-byte alignment.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Key128([u64; 2]);

impl Key128 {
    #[inline]
    fn get(self) -> u128 {
        (u128::from(self.0[1]) << 64) | u128::from(self.0[0])
    }

    #[inline]
    fn new(value: u128) -> Self {
        Self([value as u64, (value >> 64) as u64])
    }
}

impl HashValue for Key128 {
    #[cfg(not(feature = "force_hash_collisions"))]
    #[inline]
    fn hash(&self, state: &RandomState) -> u64 {
        state.hash_one(self.get())
    }

    #[cfg(feature = "force_hash_collisions")]
    fn hash(&self, _state: &RandomState) -> u64 {
        0
    }
}

impl PackedKey for Key128 {
    const BITS: u32 = 128;

    #[inline]
    fn field(bits: u64, shift: u32) -> Self {
        Self::new(u128::from(bits) << shift)
    }

    #[inline]
    fn or(self, other: Self) -> Self {
        Self([self.0[0] | other.0[0], self.0[1] | other.0[1]])
    }

    #[inline]
    fn bits_at(self, shift: u32, width: u32) -> u64 {
        ((self.get() >> shift) as u64) & low_bits(width)
    }
}

/// An integer native type's bits, zero-extended to 64, and back.
trait IntegerBits: Copy {
    fn to_bits(self) -> u64;

    fn from_bits(bits: u64) -> Self;
}

macro_rules! integer_bits {
    ($($native:ty => $unsigned:ty),+) => {
        $(impl IntegerBits for $native {
            #[inline]
            fn to_bits(self) -> u64 {
                self as $unsigned as u64
            }

            #[inline]
            fn from_bits(bits: u64) -> Self {
                bits as $unsigned as $native
            }
        })+
    };
}

integer_bits!(i8 => u8, i16 => u16, i32 => u32, i64 => u64);
integer_bits!(u8 => u8, u16 => u16, u32 => u32, u64 => u64);

/// The width in bits of an integer-like primitive type whose values compare
/// equal exactly when their bits do, or `None` for any other type.
fn primitive_width(data_type: &DataType) -> Option<u32> {
    match data_type {
        DataType::Int8 | DataType::UInt8 => Some(8),
        DataType::Int16 | DataType::UInt16 => Some(16),
        DataType::Int32
        | DataType::UInt32
        | DataType::Date32
        | DataType::Time32(TimeUnit::Second | TimeUnit::Millisecond) => Some(32),
        DataType::Int64
        | DataType::UInt64
        | DataType::Date64
        | DataType::Time64(TimeUnit::Microsecond | TimeUnit::Nanosecond)
        | DataType::Timestamp(_, _)
        | DataType::Duration(_) => Some(64),
        _ => None,
    }
}

/// Dictionary value types whose single-column group values compare values the
/// way the multi-column builders do: bytes, or integer-like primitives.
fn dictionary_values_supported(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
    ) || primitive_width(data_type).is_some()
}

fn dictionary_keys_supported(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
    )
}

/// Where one column's bit field sits in a packed key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FieldLayout {
    /// A dictionary column's value id, below `2^bits`.
    Dictionary { shift: u32, bits: u32 },
    /// A primitive column's `width` value bits, and a null bit above them when
    /// `nullable`.
    Primitive {
        shift: u32,
        width: u32,
        nullable: bool,
    },
}

/// The bit layout of a packed key of `key_bits` bits for `schema`, or `None`
/// when a column is not a supported dictionary or integer-like primitive, or
/// the columns do not fit. Each dictionary column gets an equal share of the
/// bits the primitive columns leave, and at least [`MIN_DICTIONARY_ID_BITS`].
fn key_layout(schema: &Schema, key_bits: u32) -> Option<Vec<FieldLayout>> {
    let mut primitive_bits = 0u32;
    let mut dictionaries = 0u32;
    for field in schema.fields() {
        match field.data_type() {
            DataType::Dictionary(key, value)
                if dictionary_keys_supported(key)
                    && dictionary_values_supported(value) =>
            {
                dictionaries += 1
            }
            data_type => {
                primitive_bits +=
                    primitive_width(data_type)? + u32::from(field.is_nullable())
            }
        }
    }
    let spare = key_bits.checked_sub(primitive_bits)?;
    let id_bits = match dictionaries {
        0 => 0,
        n => (spare / n).min(u64::BITS),
    };
    if dictionaries > 0 && id_bits < MIN_DICTIONARY_ID_BITS {
        return None;
    }

    let mut shift = 0u32;
    let layout = schema
        .fields()
        .iter()
        .map(|field| {
            let layout = match field.data_type() {
                DataType::Dictionary(_, _) => FieldLayout::Dictionary {
                    shift,
                    bits: id_bits,
                },
                data_type => FieldLayout::Primitive {
                    shift,
                    width: primitive_width(data_type).expect("checked above"),
                    nullable: field.is_nullable(),
                },
            };
            shift += match layout {
                FieldLayout::Dictionary { bits, .. } => bits,
                FieldLayout::Primitive {
                    width, nullable, ..
                } => width + u32::from(nullable),
            };
            layout
        })
        .collect();
    debug_assert!(shift <= key_bits);
    Some(layout)
}

/// The width of the integer [`GroupValuesPacked`] packs `schema`'s group keys
/// into, or `None` when it does not take `schema`: it takes two or more
/// columns, each a dictionary (of strings, binaries or integer-like
/// primitives) or an integer-like primitive, at least one a dictionary, whose
/// key fits in 128 bits.
pub(crate) fn packed_key_bits(schema: &Schema) -> Option<u32> {
    if schema.fields().len() < 2
        || !schema
            .fields()
            .iter()
            .any(|f| matches!(f.data_type(), DataType::Dictionary(_, _)))
    {
        return None;
    }
    [<u64 as PackedKey>::BITS, <Key128 as PackedKey>::BITS]
        .into_iter()
        .find(|&bits| key_layout(schema, bits).is_some())
}

/// [`GroupValuesPacked`] for `schema`, which [`packed_key_bits`] must take.
pub(crate) fn new_group_values(schema: &SchemaRef) -> Result<Box<dyn GroupValues>> {
    match packed_key_bits(schema) {
        Some(<u64 as PackedKey>::BITS) => {
            Ok(Box::new(GroupValuesPacked::<u64>::try_new(schema)?))
        }
        Some(<Key128 as PackedKey>::BITS) => {
            Ok(Box::new(GroupValuesPacked::<Key128>::try_new(schema)?))
        }
        _ => internal_err!("Group keys of {schema:?} cannot be packed into an integer"),
    }
}

/// How one group-by column becomes a bit field of the packed key.
enum KeyColumn {
    /// A dictionary column. Its rows become ids of their values, interned by
    /// the single-column dictionary group values: equal values under two keys
    /// or two dictionaries get one id, and a null key and a key that points at
    /// a null value both get the null value's id. The interned values are the
    /// only copy of the column's group values.
    Dictionary {
        /// The group-by field, to start `ids` afresh.
        field: Field,
        /// The values of the current groups, by id.
        ids: Box<dyn GroupValues>,
        shift: u32,
        /// Width of the id field; ids stay below `2^bits`.
        bits: u32,
    },
    /// An integer-like primitive column: the value's bits, zero-extended, and
    /// for a nullable column one more bit, set for a null (whose value bits are
    /// zero). The key is the only copy of the column's group values.
    Primitive {
        data_type: DataType,
        nullable: bool,
        shift: u32,
        width: u32,
    },
}

/// [`GroupValues`] for several dictionary and integer-like primitive columns.
///
/// Each row's group key packs into one integer `K`: a dictionary column
/// contributes the id of its value (the single-column dictionary group values
/// resolve each batch's keys to ids, looking at each referenced dictionary
/// value once per batch), and a primitive column its value bits and a null bit.
/// Two rows have the same packed key exactly when their group values are
/// equal, so `map` finds a row's group by comparing integers, without hashing
/// or comparing any column's values per row.
///
/// A group stores only its packed key; emitting decodes the columns from the
/// keys and the interned dictionary values, in the schema's types.
pub(crate) struct GroupValuesPacked<K: PackedKey> {
    schema: SchemaRef,
    columns: Vec<KeyColumn>,
    /// Packed key to group index.
    map: HashTable<(K, usize)>,
    /// Bytes allocated by `map`.
    map_size: usize,
    /// Each group's packed key, by group index.
    group_keys: Vec<K>,
    /// Each row's packed key, reused across batches.
    keys: Vec<K>,
    /// Each row's dictionary value id, reused across columns and batches.
    ids: Vec<usize>,
    random_state: RandomState,
}

impl<K: PackedKey> GroupValuesPacked<K> {
    fn try_new(schema: &SchemaRef) -> Result<Self> {
        let Some(layout) = key_layout(schema, K::BITS) else {
            return internal_err!(
                "Group keys of {schema:?} cannot be packed into {} bits",
                K::BITS
            );
        };
        let columns = schema
            .fields()
            .iter()
            .zip(layout)
            .map(|(field, layout)| {
                Ok(match layout {
                    FieldLayout::Dictionary { shift, bits } => KeyColumn::Dictionary {
                        field: field.as_ref().clone(),
                        ids: new_value_ids(field)?,
                        shift,
                        bits,
                    },
                    FieldLayout::Primitive {
                        shift,
                        width,
                        nullable,
                    } => KeyColumn::Primitive {
                        data_type: field.data_type().clone(),
                        nullable,
                        shift,
                        width,
                    },
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            schema: SchemaRef::clone(schema),
            columns,
            map: HashTable::new(),
            map_size: 0,
            group_keys: vec![],
            keys: vec![],
            ids: vec![],
            random_state: crate::aggregates::AGGREGATION_HASH_SEED,
        })
    }

    /// Fills `self.keys` with each row's packed key.
    fn pack_keys(&mut self, cols: &[ArrayRef]) -> Result<()> {
        let n_rows = cols[0].len();
        self.keys.clear();
        for (i, (column, array)) in self.columns.iter_mut().zip(cols).enumerate() {
            // The first column's fields start the keys; the others are ORed in.
            let first = i == 0;
            match column {
                KeyColumn::Dictionary {
                    field,
                    ids,
                    shift,
                    bits,
                } => {
                    ids.intern(slice::from_ref(array), &mut self.ids)?;
                    debug_assert_eq!(self.ids.len(), n_rows);
                    if *bits < u64::BITS && (ids.len() as u64) > (1u64 << *bits) {
                        return exec_err!(
                            "GROUP BY column {} has more than {} distinct values",
                            field.name(),
                            1u64 << *bits
                        );
                    }
                    let shift = *shift;
                    merge_fields(
                        &mut self.keys,
                        first,
                        self.ids.iter().map(|&id| K::field(id as u64, shift)),
                    );
                }
                KeyColumn::Primitive {
                    data_type,
                    nullable,
                    shift,
                    width,
                } => pack_primitive_column(
                    array,
                    data_type,
                    *nullable,
                    *shift,
                    *width,
                    &mut self.keys,
                    first,
                )?,
            }
        }
        debug_assert_eq!(self.keys.len(), n_rows);
        Ok(())
    }

    /// The group-by columns of the groups with packed keys `keys`, given each
    /// dictionary column's interned values as a dictionary indexed by id. With
    /// `compact`, a dictionary column keeps only the values its rows use.
    fn decode(
        &self,
        keys: &[K],
        values: &[Option<ArrayRef>],
        compact: bool,
    ) -> Result<Vec<ArrayRef>> {
        self.columns
            .iter()
            .zip(values)
            .zip(self.schema.fields())
            .map(|((column, values), field)| {
                let array = match column {
                    KeyColumn::Dictionary { shift, bits, .. } => {
                        let Some(values) = values else {
                            return internal_err!("missing values of {}", field.name());
                        };
                        let ids = UInt64Array::from_iter_values(
                            keys.iter().map(|key| key.bits_at(*shift, *bits)),
                        );
                        let array = take(values.as_ref(), &ids, None)?;
                        if compact {
                            compact_dictionary(&array)?
                        } else {
                            array
                        }
                    }
                    KeyColumn::Primitive {
                        data_type,
                        nullable,
                        shift,
                        width,
                    } => decode_primitive_column(
                        keys, data_type, *nullable, *shift, *width,
                    )?,
                };
                if array.data_type() != field.data_type() {
                    return internal_err!(
                        "Group values of {} decoded as {}, not {}",
                        field.name(),
                        array.data_type(),
                        field.data_type()
                    );
                }
                Ok(array)
            })
            .collect()
    }

    /// Forgets every group and value id.
    fn reset(&mut self) -> Result<()> {
        self.map.clear();
        self.group_keys.clear();
        for column in &mut self.columns {
            if let KeyColumn::Dictionary { field, ids, .. } = column {
                *ids = new_value_ids(field)?;
            }
        }
        Ok(())
    }
}

/// ORs `array`'s packed bit field into `keys`.
fn pack_primitive_column<K: PackedKey>(
    array: &ArrayRef,
    data_type: &DataType,
    nullable: bool,
    shift: u32,
    width: u32,
    keys: &mut Vec<K>,
    first: bool,
) -> Result<()> {
    macro_rules! pack {
        ($t:ty) => {
            pack_primitive::<$t, K>(array, nullable, shift, width, keys, first)
        };
    }
    match data_type {
        DataType::Int8 => pack!(Int8Type),
        DataType::Int16 => pack!(Int16Type),
        DataType::Int32 => pack!(Int32Type),
        DataType::Int64 => pack!(Int64Type),
        DataType::UInt8 => pack!(UInt8Type),
        DataType::UInt16 => pack!(UInt16Type),
        DataType::UInt32 => pack!(UInt32Type),
        DataType::UInt64 => pack!(UInt64Type),
        DataType::Date32 => pack!(Date32Type),
        DataType::Date64 => pack!(Date64Type),
        DataType::Time32(TimeUnit::Second) => pack!(Time32SecondType),
        DataType::Time32(TimeUnit::Millisecond) => pack!(Time32MillisecondType),
        DataType::Time64(TimeUnit::Microsecond) => pack!(Time64MicrosecondType),
        DataType::Time64(TimeUnit::Nanosecond) => pack!(Time64NanosecondType),
        DataType::Timestamp(TimeUnit::Second, _) => pack!(TimestampSecondType),
        DataType::Timestamp(TimeUnit::Millisecond, _) => pack!(TimestampMillisecondType),
        DataType::Timestamp(TimeUnit::Microsecond, _) => pack!(TimestampMicrosecondType),
        DataType::Timestamp(TimeUnit::Nanosecond, _) => pack!(TimestampNanosecondType),
        DataType::Duration(TimeUnit::Second) => pack!(DurationSecondType),
        DataType::Duration(TimeUnit::Millisecond) => pack!(DurationMillisecondType),
        DataType::Duration(TimeUnit::Microsecond) => pack!(DurationMicrosecondType),
        DataType::Duration(TimeUnit::Nanosecond) => pack!(DurationNanosecondType),
        _ => return internal_err!("{data_type} cannot be packed into a group key"),
    }
    Ok(())
}

/// Starts `keys` with `fields` when `first`, and ORs them into `keys` otherwise.
#[inline(always)]
fn merge_fields<K: PackedKey>(
    keys: &mut Vec<K>,
    first: bool,
    fields: impl Iterator<Item = K>,
) {
    if first {
        keys.extend(fields);
    } else {
        for (key, field) in keys.iter_mut().zip(fields) {
            *key = key.or(field);
        }
    }
}

#[inline]
fn pack_primitive<T: ArrowPrimitiveType, K: PackedKey>(
    array: &ArrayRef,
    nullable: bool,
    shift: u32,
    width: u32,
    keys: &mut Vec<K>,
    first: bool,
) where
    T::Native: IntegerBits,
{
    let array = array.as_primitive::<T>();
    let values = array.values();
    // A non-nullable column's builder in the column group values keeps the
    // values of null slots as they are, so its key does too.
    match array
        .nulls()
        .filter(|nulls| nullable && nulls.null_count() > 0)
    {
        None => merge_fields(
            keys,
            first,
            values.iter().map(|value| K::field(value.to_bits(), shift)),
        ),
        Some(nulls) => {
            let null = K::field(1, shift + width);
            merge_fields(
                keys,
                first,
                values.iter().zip(nulls.iter()).map(|(value, valid)| {
                    if valid {
                        K::field(value.to_bits(), shift)
                    } else {
                        null
                    }
                }),
            )
        }
    }
}

/// The primitive column of `data_type` whose packed bit fields are in `keys`.
fn decode_primitive_column<K: PackedKey>(
    keys: &[K],
    data_type: &DataType,
    nullable: bool,
    shift: u32,
    width: u32,
) -> Result<ArrayRef> {
    macro_rules! decode {
        ($t:ty) => {
            decode_primitive::<$t, K>(keys, data_type, nullable, shift, width)
        };
    }
    Ok(match data_type {
        DataType::Int8 => decode!(Int8Type),
        DataType::Int16 => decode!(Int16Type),
        DataType::Int32 => decode!(Int32Type),
        DataType::Int64 => decode!(Int64Type),
        DataType::UInt8 => decode!(UInt8Type),
        DataType::UInt16 => decode!(UInt16Type),
        DataType::UInt32 => decode!(UInt32Type),
        DataType::UInt64 => decode!(UInt64Type),
        DataType::Date32 => decode!(Date32Type),
        DataType::Date64 => decode!(Date64Type),
        DataType::Time32(TimeUnit::Second) => decode!(Time32SecondType),
        DataType::Time32(TimeUnit::Millisecond) => decode!(Time32MillisecondType),
        DataType::Time64(TimeUnit::Microsecond) => decode!(Time64MicrosecondType),
        DataType::Time64(TimeUnit::Nanosecond) => decode!(Time64NanosecondType),
        DataType::Timestamp(TimeUnit::Second, _) => decode!(TimestampSecondType),
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            decode!(TimestampMillisecondType)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            decode!(TimestampMicrosecondType)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => decode!(TimestampNanosecondType),
        DataType::Duration(TimeUnit::Second) => decode!(DurationSecondType),
        DataType::Duration(TimeUnit::Millisecond) => decode!(DurationMillisecondType),
        DataType::Duration(TimeUnit::Microsecond) => decode!(DurationMicrosecondType),
        DataType::Duration(TimeUnit::Nanosecond) => decode!(DurationNanosecondType),
        _ => return internal_err!("{data_type} cannot be decoded from a group key"),
    })
}

fn decode_primitive<T: ArrowPrimitiveType, K: PackedKey>(
    keys: &[K],
    data_type: &DataType,
    nullable: bool,
    shift: u32,
    width: u32,
) -> ArrayRef
where
    T::Native: IntegerBits,
{
    let values: ScalarBuffer<T::Native> = keys
        .iter()
        .map(|key| T::Native::from_bits(key.bits_at(shift, width)))
        .collect();
    let nulls = if nullable {
        Some(NullBuffer::new(BooleanBuffer::from_iter(
            keys.iter().map(|key| key.bits_at(shift + width, 1) == 0),
        )))
        .filter(|nulls| nulls.null_count() > 0)
    } else {
        None
    };
    Arc::new(PrimitiveArray::<T>::new(values, nulls).with_data_type(data_type.clone()))
}

/// `array`, a dictionary, with only the values its keys use, in the order
/// they are first used.
fn compact_dictionary(array: &ArrayRef) -> Result<ArrayRef> {
    let DataType::Dictionary(key_type, _) = array.data_type() else {
        return internal_err!("{} is not a dictionary", array.data_type());
    };
    match key_type.as_ref() {
        DataType::Int8 => compact_dictionary_keyed::<Int8Type>(array),
        DataType::Int16 => compact_dictionary_keyed::<Int16Type>(array),
        DataType::Int32 => compact_dictionary_keyed::<Int32Type>(array),
        DataType::Int64 => compact_dictionary_keyed::<Int64Type>(array),
        DataType::UInt8 => compact_dictionary_keyed::<UInt8Type>(array),
        DataType::UInt16 => compact_dictionary_keyed::<UInt16Type>(array),
        DataType::UInt32 => compact_dictionary_keyed::<UInt32Type>(array),
        DataType::UInt64 => compact_dictionary_keyed::<UInt64Type>(array),
        _ => internal_err!("Dictionary key type {key_type} is not supported"),
    }
}

fn compact_dictionary_keyed<T: ArrowDictionaryKeyType>(
    array: &ArrayRef,
) -> Result<ArrayRef> {
    let dictionary = array.as_dictionary::<T>();
    let values = dictionary.values();
    let mut remap = vec![usize::MAX; values.len()];
    let mut used: Vec<u64> = vec![];
    let keys: PrimitiveArray<T> = dictionary
        .keys()
        .iter()
        .map(|key| {
            key.map(|key| {
                let slot = &mut remap[key.as_usize()];
                if *slot == usize::MAX {
                    *slot = used.len();
                    used.push(key.as_usize() as u64);
                }
                T::Native::usize_as(*slot)
            })
        })
        .collect();
    let values = take(values.as_ref(), &UInt64Array::from(used), None)?;
    Ok(Arc::new(DictionaryArray::<T>::try_new(keys, values)?))
}

/// Adds `key` as a new group and returns the group's index.
///
/// `intern` looks up every row but reaches this only once per new group, so it
/// is kept out of line: inlined, the insert and its table growth make the
/// per-row lookup loop larger and slower for every aggregation whose rows
/// mostly find an existing group.
#[cold]
#[inline(never)]
fn insert_group<K: PackedKey>(
    map: &mut HashTable<(K, usize)>,
    map_size: &mut usize,
    group_keys: &mut Vec<K>,
    random_state: &RandomState,
    key: K,
) -> usize {
    let group = group_keys.len();
    map.insert_accounted((key, group), |(k, _)| k.hash(random_state), map_size);
    group_keys.push(key);
    group
}

impl<K: PackedKey> GroupValues for GroupValuesPacked<K> {
    fn intern(&mut self, cols: &[ArrayRef], groups: &mut Vec<usize>) -> Result<()> {
        self.pack_keys(cols)?;

        groups.clear();
        let random_state = &self.random_state;
        for &key in &self.keys {
            let hash = key.hash(random_state);
            let group = match self.map.find(hash, |&(k, _)| k == key) {
                Some(&(_, group)) => group,
                None => insert_group(
                    &mut self.map,
                    &mut self.map_size,
                    &mut self.group_keys,
                    random_state,
                    key,
                ),
            };
            groups.push(group);
        }
        Ok(())
    }

    fn size(&self) -> usize {
        let ids: usize = self
            .columns
            .iter()
            .map(|column| match column {
                KeyColumn::Dictionary { ids, .. } => ids.size(),
                KeyColumn::Primitive { .. } => 0,
            })
            .sum();
        ids + self.map_size
            + self.group_keys.allocated_size()
            + self.keys.allocated_size()
            + self.ids.allocated_size()
    }

    fn is_empty(&self) -> bool {
        self.group_keys.is_empty()
    }

    fn len(&self) -> usize {
        self.group_keys.len()
    }

    fn emit(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        let len = self.group_keys.len();
        let n = match emit_to {
            EmitTo::All => len,
            EmitTo::First(n) if n <= len => n,
            EmitTo::First(n) => {
                return internal_err!("Cannot emit the first {n} of {len} groups");
            }
        };
        let group_keys = mem::take(&mut self.group_keys);
        // Each dictionary column's interned values, as a dictionary whose key
        // `id` is the value with that id.
        let values = self
            .columns
            .iter_mut()
            .map(|column| match column {
                KeyColumn::Dictionary { ids, .. } => {
                    let mut values = ids.emit(EmitTo::All)?;
                    Ok(values.pop())
                }
                KeyColumn::Primitive { .. } => Ok(None),
            })
            .collect::<Result<Vec<_>>>()?;
        let output = self.decode(&group_keys[..n], &values, n < len)?;
        let rest = (n < len)
            .then(|| self.decode(&group_keys[n..], &values, false))
            .transpose()?;
        self.reset()?;
        // Rebuild from the groups that stay, so the values of emitted groups are
        // released. Each row of `rest` is a distinct group, so it gets its old
        // index minus `n`.
        if let Some(rest) = rest {
            let mut groups = Vec::with_capacity(len - n);
            self.intern(&rest, &mut groups)?;
            if groups.iter().enumerate().any(|(row, &group)| row != group) {
                return internal_err!(
                    "Re-interning the groups kept after an emit changed their order"
                );
            }
        }
        Ok(output)
    }

    fn clear_shrink(&mut self, num_rows: usize) {
        self.map.clear();
        self.map.shrink_to(num_rows, |_| 0); // the map is empty, so no hashes are needed
        self.map_size = self.map.capacity() * size_of::<(K, usize)>();
        self.group_keys.clear();
        self.group_keys.shrink_to(num_rows);
        self.keys.clear();
        self.keys.shrink_to(num_rows);
        self.ids.clear();
        self.ids.shrink_to(num_rows);
        for column in &mut self.columns {
            if let KeyColumn::Dictionary { field, ids, .. } = column {
                // Start afresh rather than through `clear_shrink`, so no state of
                // the old ids can outlive them.
                *ids =
                    new_value_ids(field).expect("field previously validated in try_new");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use arrow::array::{
        ArrayRef, DictionaryArray, Int8Array, Int16Array, Int64Array, PrimitiveArray,
        StringArray, StringViewArray, UInt8Array, UInt32Array,
    };
    use arrow::datatypes::{
        ArrowDictionaryKeyType, DataType, Field, Int8Type, Schema, SchemaRef, UInt8Type,
        UInt32Type,
    };
    use datafusion_common::ScalarValue;
    use datafusion_expr::EmitTo;

    use super::{FieldLayout, key_layout, packed_key_bits};
    use crate::aggregates::group_values::multi_group_by::GroupValuesColumn;
    use crate::aggregates::group_values::{
        GroupValues, new_group_values, packs_group_keys,
    };
    use crate::aggregates::order::GroupClustering;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        fn chance(&mut self, percent: usize) -> bool {
            self.below(100) < percent
        }
    }

    fn dictionary(key: DataType, value: DataType) -> DataType {
        DataType::Dictionary(Box::new(key), Box::new(value))
    }

    /// A row's group value as an oracle sees it: a dictionary's value is the
    /// value it points at, and a null key is a null value.
    fn decode(array: &ArrayRef, row: usize) -> ScalarValue {
        match ScalarValue::try_from_array(array.as_ref(), row).expect("scalar") {
            ScalarValue::Dictionary(_, value) => *value,
            value => value,
        }
    }

    fn decode_rows(cols: &[ArrayRef]) -> Vec<Vec<ScalarValue>> {
        (0..cols[0].len())
            .map(|row| cols.iter().map(|col| decode(col, row)).collect())
            .collect()
    }

    /// Group ids in order of each key's first row, with `EmitTo::First`
    /// renumbering the groups that stay: what the packed group values promise.
    #[derive(Default)]
    struct Oracle {
        groups: Vec<Vec<ScalarValue>>,
        index: HashMap<Vec<ScalarValue>, usize>,
    }

    impl Oracle {
        fn intern(&mut self, cols: &[ArrayRef]) -> Vec<usize> {
            decode_rows(cols)
                .into_iter()
                .map(|key| {
                    *self.index.entry(key.clone()).or_insert_with(|| {
                        self.groups.push(key);
                        self.groups.len() - 1
                    })
                })
                .collect()
        }

        /// Checks `got` as the group ids of `cols` from group values that may
        /// number a batch's new groups in any order: a key seen before keeps
        /// its id, each new key gets one of the next unused ids of its own, and
        /// those ids are all used. Records the new groups.
        fn check(&mut self, what: &str, cols: &[ArrayRef], got: &[usize]) {
            let keys = decode_rows(cols);
            assert_eq!(got.len(), keys.len(), "{what}: one id per row");
            let old = self.groups.len();
            let mut new_keys: HashMap<usize, Vec<ScalarValue>> = HashMap::new();
            #[allow(clippy::allow_attributes, clippy::mutable_key_type)]
            // ScalarValue has interior mutability but is intentionally used as hash key
            let mut new_ids: HashMap<Vec<ScalarValue>, usize> = HashMap::new();
            for (key, &id) in keys.into_iter().zip(got) {
                if let Some(&want) = self.index.get(&key) {
                    assert_eq!(id, want, "{what}: id of the existing group {key:?}");
                    continue;
                }
                assert!(
                    id >= old,
                    "{what}: new key {key:?} got the existing id {id}"
                );
                assert_eq!(
                    *new_ids.entry(key.clone()).or_insert(id),
                    id,
                    "{what}: new key {key:?} got two ids"
                );
                assert_eq!(
                    *new_keys.entry(id).or_insert_with(|| key.clone()),
                    key,
                    "{what}: id {id} given to two new keys"
                );
            }
            for id in old..old + new_keys.len() {
                let key = new_keys
                    .remove(&id)
                    .unwrap_or_else(|| panic!("{what}: new ids skip {id}"));
                self.index.insert(key.clone(), id);
                self.groups.push(key);
            }
        }

        fn emit(&mut self, emit_to: EmitTo) -> Vec<Vec<ScalarValue>> {
            let n = match emit_to {
                EmitTo::All => self.groups.len(),
                EmitTo::First(n) => n,
            };
            let emitted = self.groups.drain(..n).collect();
            self.index = self
                .groups
                .iter()
                .enumerate()
                .map(|(group, key)| (key.clone(), group))
                .collect();
            emitted
        }
    }

    /// One group-by column of a generated schema.
    #[derive(Clone, Copy, Debug)]
    enum Column {
        /// A dictionary with keys of the given type over strings (`Utf8` or
        /// `Utf8View`) or `Int64`, drawn from `pool` values.
        Dictionary {
            key: KeyType,
            value: ValueType,
            pool: usize,
        },
        Int64 {
            nullable: bool,
        },
        Int8 {
            nullable: bool,
        },
        UInt8 {
            nullable: bool,
        },
        Int16 {
            nullable: bool,
        },
    }

    #[derive(Clone, Copy, Debug)]
    enum KeyType {
        Int8,
        UInt8,
        UInt32,
    }

    #[derive(Clone, Copy, Debug)]
    enum ValueType {
        Utf8,
        Utf8View,
        Int64,
    }

    impl Column {
        fn field(&self, name: String) -> Field {
            match *self {
                Column::Dictionary { key, value, .. } => {
                    let key = match key {
                        KeyType::Int8 => DataType::Int8,
                        KeyType::UInt8 => DataType::UInt8,
                        KeyType::UInt32 => DataType::UInt32,
                    };
                    let value = match value {
                        ValueType::Utf8 => DataType::Utf8,
                        ValueType::Utf8View => DataType::Utf8View,
                        ValueType::Int64 => DataType::Int64,
                    };
                    Field::new(name, dictionary(key, value), true)
                }
                Column::Int64 { nullable } => Field::new(name, DataType::Int64, nullable),
                Column::Int8 { nullable } => Field::new(name, DataType::Int8, nullable),
                Column::UInt8 { nullable } => Field::new(name, DataType::UInt8, nullable),
                Column::Int16 { nullable } => Field::new(name, DataType::Int16, nullable),
            }
        }
    }

    fn schema_of(columns: &[Column]) -> SchemaRef {
        Arc::new(Schema::new(
            columns
                .iter()
                .enumerate()
                .map(|(i, column)| column.field(format!("c{i}")))
                .collect::<Vec<_>>(),
        ))
    }

    /// The values of a generated dictionary: drawn with repeats from the pool,
    /// so one value often sits under two keys, with a null now and then.
    fn dictionary_values(
        rng: &mut Rng,
        value: ValueType,
        pool: usize,
        len: usize,
    ) -> ArrayRef {
        let picks: Vec<Option<usize>> = (0..len)
            .map(|_| (!rng.chance(10)).then(|| rng.below(pool)))
            .collect();
        // Value 0 of a string pool is the empty string, which is not a null.
        let text = |i: usize| {
            if i == 0 {
                String::new()
            } else {
                format!("v{i}")
            }
        };
        match value {
            ValueType::Utf8 => {
                Arc::new(picks.iter().map(|p| p.map(text)).collect::<StringArray>())
            }
            ValueType::Utf8View => Arc::new(
                picks
                    .iter()
                    .map(|p| {
                        p.map(|i| format!("{}-a-view-value-longer-than-twelve", text(i)))
                    })
                    .collect::<StringViewArray>(),
            ),
            ValueType::Int64 => Arc::new(
                picks
                    .iter()
                    .map(|p| p.map(|i| i as i64 - 3))
                    .collect::<Int64Array>(),
            ),
        }
    }

    fn dictionary_array<K: ArrowDictionaryKeyType>(
        rng: &mut Rng,
        rows: usize,
        values: &ArrayRef,
    ) -> ArrayRef
    where
        K::Native: TryFrom<usize>,
    {
        let keys: PrimitiveArray<K> = (0..rows)
            .map(|_| {
                (!rng.chance(8)).then(|| {
                    K::Native::try_from(rng.below(values.len()))
                        .ok()
                        .expect("key fits")
                })
            })
            .collect();
        Arc::new(DictionaryArray::<K>::new(keys, Arc::clone(values)))
    }

    /// One batch of `columns`. A dictionary column gets a new dictionary, or
    /// keeps the one in `last` (the values array a scan reuses).
    fn batch(
        rng: &mut Rng,
        columns: &[Column],
        rows: usize,
        last: &mut [Option<ArrayRef>],
    ) -> Vec<ArrayRef> {
        const INTS: [i64; 7] = [i64::MIN, -1, 0, 1, 200, 404, i64::MAX];
        columns
            .iter()
            .zip(last.iter_mut())
            .map(|(column, last)| -> ArrayRef {
                match *column {
                    Column::Dictionary { key, value, pool } => {
                        let max_len = match key {
                            KeyType::Int8 => 127,
                            KeyType::UInt8 | KeyType::UInt32 => 255,
                        };
                        let values = match last.take() {
                            Some(values) if rng.chance(30) => values,
                            _ => {
                                let len = 1 + rng.below(pool.min(max_len));
                                dictionary_values(rng, value, pool, len)
                            }
                        };
                        *last = Some(Arc::clone(&values));
                        match key {
                            KeyType::Int8 => {
                                dictionary_array::<Int8Type>(rng, rows, &values)
                            }
                            KeyType::UInt8 => {
                                dictionary_array::<UInt8Type>(rng, rows, &values)
                            }
                            KeyType::UInt32 => {
                                dictionary_array::<UInt32Type>(rng, rows, &values)
                            }
                        }
                    }
                    Column::Int64 { nullable } => Arc::new(
                        (0..rows)
                            .map(|_| {
                                (!(nullable && rng.chance(10)))
                                    .then(|| INTS[rng.below(INTS.len())])
                            })
                            .collect::<Int64Array>(),
                    ),
                    Column::Int8 { nullable } => Arc::new(
                        (0..rows)
                            .map(|_| {
                                (!(nullable && rng.chance(10)))
                                    .then(|| [i8::MIN, -1, 0, 1, i8::MAX][rng.below(5)])
                            })
                            .collect::<Int8Array>(),
                    ),
                    Column::UInt8 { nullable } => Arc::new(
                        (0..rows)
                            .map(|_| {
                                (!(nullable && rng.chance(10)))
                                    .then(|| [0, 1, 128, u8::MAX][rng.below(4)])
                            })
                            .collect::<UInt8Array>(),
                    ),
                    Column::Int16 { nullable } => Arc::new(
                        (0..rows)
                            .map(|_| {
                                (!(nullable && rng.chance(10)))
                                    .then(|| [i16::MIN, -1, 0, i16::MAX][rng.below(4)])
                            })
                            .collect::<Int16Array>(),
                    ),
                }
            })
            .collect()
    }

    fn assert_emitted(
        what: &str,
        schema: &SchemaRef,
        emitted: &[ArrayRef],
        want: &[Vec<ScalarValue>],
    ) {
        assert_eq!(emitted.len(), schema.fields().len(), "{what}: column count");
        for (array, field) in emitted.iter().zip(schema.fields()) {
            assert_eq!(
                array.data_type(),
                field.data_type(),
                "{what}: emitted type of {}",
                field.name()
            );
        }
        assert_eq!(decode_rows(emitted), want, "{what}: emitted groups");
    }

    /// Generated batches through the packed group values, the column group
    /// values the packed ones replace, and a plain oracle: the packed group ids
    /// must be the oracle's, and every emit must return the oracle's groups in
    /// the schema's types.
    fn check_against_oracle(columns: &[Column], seed: u64) {
        let mut rng = Rng(seed);
        let schema = schema_of(columns);
        assert!(
            packs_group_keys(&schema, &GroupClustering::None),
            "{columns:?} must take the packed group values"
        );
        let mut packed = new_group_values(Arc::clone(&schema), &GroupClustering::None)
            .expect("packed group values");
        let mut column = GroupValuesColumn::<false>::try_new(Arc::clone(&schema))
            .expect("column group values");
        // The packed group values number new groups in the order of their
        // first rows; the column group values only promise each new group one
        // of the next ids, so they are checked against an oracle of their own.
        let mut oracle = Oracle::default();
        let mut column_oracle = Oracle::default();
        let mut last = vec![None; columns.len()];

        for step in 0..40 {
            let what = format!("seed {seed} step {step}");
            let rows = if rng.chance(5) { 0 } else { rng.below(300) };
            let cols = batch(&mut rng, columns, rows, &mut last);
            let want = oracle.intern(&cols);
            let (mut got, mut got_column) = (vec![], vec![]);
            packed.intern(&cols, &mut got).expect("packed intern");
            column
                .intern(&cols, &mut got_column)
                .expect("column intern");
            assert_eq!(got, want, "{what}: packed group ids");
            column_oracle.check(&format!("{what} column"), &cols, &got_column);
            assert_eq!(packed.len(), oracle.groups.len());
            assert_eq!(column.len(), column_oracle.groups.len());

            if !oracle.groups.is_empty() && rng.chance(20) {
                let n = 1 + rng.below(oracle.groups.len());
                let what = format!("{what} First({n})");
                let want = oracle.emit(EmitTo::First(n));
                let got = packed.emit(EmitTo::First(n)).expect("packed emit");
                assert_emitted(&format!("{what} packed"), &schema, &got, &want);
                let want = column_oracle.emit(EmitTo::First(n));
                let got = column.emit(EmitTo::First(n)).expect("column emit");
                assert_emitted(&format!("{what} column"), &schema, &got, &want);
                assert_eq!(packed.len(), oracle.groups.len());
            }
        }
        let want = oracle.emit(EmitTo::All);
        let got = packed.emit(EmitTo::All).expect("packed emit");
        assert_emitted(&format!("seed {seed} All packed"), &schema, &got, &want);
        assert!(packed.is_empty());
        let want = column_oracle.emit(EmitTo::All);
        let got = column.emit(EmitTo::All).expect("column emit");
        assert_emitted(&format!("seed {seed} All column"), &schema, &got, &want);

        // The group values are reusable after emitting everything, and after
        // clear_shrink without an emit.
        let cols = batch(&mut rng, columns, 50, &mut last);
        let want = oracle.intern(&cols);
        let mut got = vec![];
        packed.intern(&cols, &mut got).expect("packed intern");
        assert_eq!(got, want, "seed {seed}: group ids after EmitTo::All");
        packed.clear_shrink(0);
        assert!(packed.is_empty());
        packed.intern(&cols, &mut got).expect("packed intern");
        let mut fresh = Oracle::default();
        assert_eq!(
            got,
            fresh.intern(&cols),
            "seed {seed}: group ids after clear_shrink"
        );
        let got = packed.emit(EmitTo::All).expect("packed emit");
        assert_emitted(
            &format!("seed {seed} after clear_shrink"),
            &schema,
            &got,
            &fresh.groups,
        );
    }

    const STRINGS: Column = Column::Dictionary {
        key: KeyType::UInt32,
        value: ValueType::Utf8,
        pool: 12,
    };

    #[test]
    fn dictionary_and_int64_match_oracle_and_column_group_values() {
        for seed in 1..=40 {
            check_against_oracle(&[STRINGS, Column::Int64 { nullable: true }], seed);
            check_against_oracle(&[Column::Int64 { nullable: true }, STRINGS], seed);
        }
    }

    #[test]
    fn other_dictionaries_and_primitives_match_oracle_and_column_group_values() {
        let views = Column::Dictionary {
            key: KeyType::Int8,
            value: ValueType::Utf8View,
            pool: 120,
        };
        let ints = Column::Dictionary {
            key: KeyType::UInt8,
            value: ValueType::Int64,
            pool: 9,
        };
        let shapes: [&[Column]; 6] = [
            &[STRINGS, views],
            &[views, Column::Int64 { nullable: false }],
            &[ints, Column::Int8 { nullable: true }, STRINGS],
            &[
                Column::UInt8 { nullable: true },
                ints,
                Column::Int16 { nullable: false },
            ],
            &[
                STRINGS,
                Column::Int64 { nullable: true },
                Column::Int16 { nullable: true },
            ],
            &[views, ints, STRINGS],
        ];
        for (i, shape) in shapes.iter().enumerate() {
            for seed in 1..=15 {
                check_against_oracle(shape, 1000 * i as u64 + seed);
            }
        }
    }

    /// One value under two keys is one group; a null key and a key pointing at
    /// a null value are one group, emitted as a null.
    #[test]
    fn duplicate_values_and_both_kinds_of_null_share_groups() {
        let schema = schema_of(&[STRINGS, Column::Int64 { nullable: true }]);
        let mut packed = new_group_values(Arc::clone(&schema), &GroupClustering::None)
            .expect("packed group values");
        let values: ArrayRef = Arc::new(StringArray::from(vec![
            Some("a"),
            Some("a"),
            None,
            Some("b"),
        ]));
        let keys =
            UInt32Array::from(vec![Some(0), Some(1), Some(2), None, Some(3), Some(0)]);
        let cols: Vec<ArrayRef> = vec![
            Arc::new(DictionaryArray::<UInt32Type>::new(keys, values)),
            Arc::new(Int64Array::from(vec![1, 1, 1, 1, 1, 2])),
        ];
        let mut groups = vec![];
        packed.intern(&cols, &mut groups).expect("intern");
        assert_eq!(groups, vec![0, 0, 1, 1, 2, 3]);

        // A later batch's own dictionary, in another order, finds the same groups.
        let values: ArrayRef =
            Arc::new(StringArray::from(vec![Some("b"), None, Some("a")]));
        let keys = UInt32Array::from(vec![Some(2), Some(1), None, Some(0), Some(2)]);
        let cols: Vec<ArrayRef> = vec![
            Arc::new(DictionaryArray::<UInt32Type>::new(keys, values)),
            Arc::new(Int64Array::from(vec![
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                None,
            ])),
        ];
        packed.intern(&cols, &mut groups).expect("intern");
        assert_eq!(groups, vec![0, 1, 1, 2, 4]);

        let emitted = packed.emit(EmitTo::All).expect("emit");
        let utf8 = |s: Option<&str>| ScalarValue::Utf8(s.map(str::to_string));
        let int = ScalarValue::Int64;
        assert_emitted(
            "emit",
            &schema,
            &emitted,
            &[
                vec![utf8(Some("a")), int(Some(1))],
                vec![utf8(None), int(Some(1))],
                vec![utf8(Some("b")), int(Some(1))],
                vec![utf8(Some("a")), int(Some(2))],
                vec![utf8(Some("a")), int(None)],
            ],
        );
    }

    #[test]
    fn takes_dictionary_and_integer_keys_that_fit_in_128_bits() {
        let strings = dictionary(DataType::UInt32, DataType::Utf8);
        let schema = |fields: Vec<(DataType, bool)>| {
            Schema::new(
                fields
                    .into_iter()
                    .enumerate()
                    .map(|(i, (data_type, nullable))| {
                        Field::new(format!("c{i}"), data_type, nullable)
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let cases = [
            // A dictionary beside a nullable Int16: 17 bits leave 47 for ids.
            (
                vec![(strings.clone(), true), (DataType::Int16, true)],
                Some(64),
            ),
            (
                vec![(strings.clone(), true), (strings.clone(), true)],
                Some(64),
            ),
            // A dictionary beside a nullable Int64 needs 65 + 32 bits.
            (
                vec![(strings.clone(), true), (DataType::Int64, true)],
                Some(128),
            ),
            (
                vec![(DataType::Int64, false), (strings.clone(), true)],
                Some(128),
            ),
            (
                vec![
                    (strings.clone(), true),
                    (
                        DataType::Timestamp(arrow::datatypes::TimeUnit::Nanosecond, None),
                        true,
                    ),
                ],
                Some(128),
            ),
            // Two nullable Int64s leave less than 32 bits for the ids.
            (
                vec![
                    (strings.clone(), true),
                    (DataType::Int64, true),
                    (DataType::Int64, false),
                ],
                None,
            ),
            // No dictionary, a single column, or a column that is not packed.
            (vec![(DataType::Int64, true), (DataType::Int32, true)], None),
            (vec![(strings.clone(), true)], None),
            (vec![(strings.clone(), true), (DataType::Utf8, true)], None),
            (
                vec![(strings.clone(), true), (DataType::Float64, true)],
                None,
            ),
            (
                vec![
                    (dictionary(DataType::UInt32, DataType::Float64), true),
                    (DataType::Int64, true),
                ],
                None,
            ),
        ];
        for (fields, want) in cases {
            let schema = schema(fields);
            assert_eq!(packed_key_bits(&schema), want, "{schema:?}");
            assert_eq!(
                packs_group_keys(&schema, &GroupClustering::None),
                want.is_some(),
                "{schema:?}"
            );
        }
        // An input ordering keeps the order-preserving column group values.
        let ordered = schema(vec![(strings.clone(), true), (DataType::Int64, true)]);
        assert!(!packs_group_keys(
            &ordered,
            &GroupClustering::Full(crate::aggregates::order::GroupClusteringFull::new())
        ));
        // The id field takes the bits the primitives leave.
        assert_eq!(
            key_layout(&ordered, 128),
            Some(vec![
                FieldLayout::Dictionary { shift: 0, bits: 63 },
                FieldLayout::Primitive {
                    shift: 63,
                    width: 64,
                    nullable: true
                },
            ])
        );
    }

    /// Group ids stay those of the oracle across many partial emits of a
    /// dictionary whose values arrive under ever new dictionaries, and the
    /// value ids of emitted groups are released.
    #[test]
    fn partial_emits_release_emitted_values() {
        let schema = schema_of(&[STRINGS, Column::Int64 { nullable: true }]);
        let mut packed = new_group_values(Arc::clone(&schema), &GroupClustering::None)
            .expect("packed group values");
        let mut oracle = Oracle::default();
        let mut sizes = vec![];
        for round in 0..20i64 {
            let values: ArrayRef = Arc::new(StringArray::from_iter_values(
                (0..100).map(|i| format!("round-{round}-value-{i}")),
            ));
            let keys = UInt32Array::from_iter_values(0..100);
            let cols: Vec<ArrayRef> = vec![
                Arc::new(DictionaryArray::<UInt32Type>::new(keys, values)),
                Arc::new(Int64Array::from_iter_values((0..100).map(|i| i % 3))),
            ];
            let mut groups = vec![];
            packed.intern(&cols, &mut groups).expect("intern");
            assert_eq!(groups, oracle.intern(&cols), "round {round}");
            let n = packed.len() - 10;
            let want = oracle.emit(EmitTo::First(n));
            let got = packed.emit(EmitTo::First(n)).expect("emit");
            assert_emitted(&format!("round {round}"), &schema, &got, &want);
            sizes.push(packed.size());
        }
        // Ten groups stay after each emit, so the size stops growing.
        assert!(
            sizes[19] <= sizes[5],
            "size must not grow with the values of emitted groups: {sizes:?}"
        );
    }
}
