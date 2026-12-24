// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! [`ScalarUDFImpl`] definition for `array_eq_any`, the function of `element = ANY(array)`.

use crate::array_has::{ArrayHas, ArrayWrapper};
use arrow::array::{Array, AsArray, BooleanArray};
use arrow::datatypes::DataType;
use datafusion_common::float_semantics::normalize_floats;
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_common::{DFSchema, Result, ScalarValue, utils::take_function_args};
use datafusion_expr::expr::ScalarFunction;
use datafusion_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion_expr::utils::merge_schema;
use datafusion_expr::{
    ColumnarValue, Documentation, Expr, ExprSchemable, ScalarFunctionArgs, ScalarUDF,
    ScalarUDFImpl, Signature,
};
use datafusion_macros::user_doc;
use std::sync::Arc;

make_udf_expr_and_func!(ArrayEqAny,
    array_eq_any,
    array element, // arg names
    "returns the result of `element = ANY(array)`: that of `array_has`, but NULL if the element is not found and the array has a NULL.", // doc
    array_eq_any_udf // internal function name
);

/// `element = ANY(array)`. This is [`ArrayHas`] with the NULL semantics and the equality of
/// SQL.
#[user_doc(
    doc_section(label = "Array Functions"),
    description = "Returns the result of `element = ANY(array)`: true if the array contains the element. If it does not, returns NULL if the array has a NULL element and false otherwise. `array_has` returns false in both cases.",
    syntax_example = "array_eq_any(array, element)",
    sql_example = r#"```sql
> select 2 = any([1, 2, NULL]) as a, 3 = any([1, 2, NULL]) as b, 3 = any([1, 2]) as c;
+------+------+-------+
| a    | b    | c     |
+------+------+-------+
| true | NULL | false |
+------+------+-------+
```"#,
    argument(
        name = "array",
        description = "Array expression. Can be a constant, column, or function, and any combination of array operators."
    ),
    argument(
        name = "element",
        description = "Scalar or Array expression. Can be a constant, column, or function, and any combination of array operators."
    )
)]
#[derive(Debug, Default, PartialEq, Eq, Hash)]
pub struct ArrayEqAny {
    array_has: ArrayHas,
    /// Whether `simplify` keeps the function.
    is_kept: bool,
}

impl ArrayEqAny {
    pub fn new() -> Self {
        Self::default()
    }
}

impl ScalarUDFImpl for ArrayEqAny {
    fn name(&self) -> &str {
        "array_eq_any"
    }

    fn signature(&self) -> &Signature {
        self.array_has.signature()
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        self.array_has.return_type(arg_types)
    }

    /// `array_has` becomes `IN` only for an array without a NULL, where both functions
    /// have the same result.
    ///
    /// The function is kept when an element is computed from another array, as in
    /// `x = ANY (ARRAY[array_length(array_distinct(a))])`. SQL for another engine refuses
    /// that when the engine makes the other array differently, and finds it by this function.
    /// `is_kept` holds for the next passes of the optimizer, when the other array can be in
    /// another node.
    fn simplify(
        &self,
        args: Vec<Expr>,
        info: &SimplifyContext,
    ) -> Result<ExprSimplifyResult> {
        if self.is_kept {
            return Ok(ExprSimplifyResult::Original(args));
        }
        if let Some(Expr::ScalarFunction(array)) = args.first()
            && array.name() == "make_array"
        {
            for element in &array.args {
                if makes_array(element, info.schema())? {
                    let kept = ScalarUDF::from(Self {
                        is_kept: true,
                        ..Self::default()
                    });
                    return Ok(ExprSimplifyResult::Simplified(kept.call(args)));
                }
            }
        }
        self.array_has.simplify(args, info)
    }

    fn invoke_with_args(&self, mut args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        // `array_has` compares the bits of a float, and `-0.0 = 0.0` is true.
        for arg in &mut args.args {
            *arg = match arg {
                ColumnarValue::Array(a) => ColumnarValue::Array(normalize_floats(a)),
                ColumnarValue::Scalar(s) => ColumnarValue::Scalar(s.clone().normalize()),
            };
        }
        let [array, element] = take_function_args(self.name(), args.args.clone())?;
        let found = self.array_has.invoke_with_args(args)?;
        if array.data_type().is_null() {
            return Ok(found);
        }

        let (len, is_scalar) = match (&array, &element) {
            (ColumnarValue::Array(a), _) | (_, ColumnarValue::Array(a)) => {
                (a.len(), false)
            }
            _ => (1, true),
        };
        // A constant array is one row, which every row reads.
        let is_constant = matches!(array, ColumnarValue::Scalar(_));
        let array = array.to_array(1)?;
        let lists = ArrayWrapper::try_from(array.as_ref())?;
        let element_nulls = lists
            .values()
            .logical_nulls()
            .filter(|n| n.null_count() > 0);
        // A dictionary can have a NULL as a value, which `array_has` does not see.
        let (needle_nulls, needle_is_null) = match &element {
            ColumnarValue::Array(a) => {
                (a.logical_nulls().filter(|n| n.null_count() > 0), false)
            }
            ColumnarValue::Scalar(s) => (None, s.is_null()),
        };
        if element_nulls.is_none() && needle_nulls.is_none() && !needle_is_null {
            return Ok(found);
        }

        let found = found.into_array(len)?;
        let found = found.as_boolean();
        let offsets = lists.offsets().collect::<Vec<_>>();
        let result = (0..len)
            .map(|row| {
                let list = if is_constant { 0 } else { row };
                let (start, end) = (offsets[list], offsets[list + 1]);
                if lists.nulls().is_some_and(|n| n.is_null(list)) {
                    None
                } else if start == end {
                    // Nothing is compared, so a NULL element has no effect.
                    Some(false)
                } else if needle_is_null
                    || needle_nulls.as_ref().is_some_and(|n| n.is_null(row))
                {
                    None
                } else if found.value(row) {
                    Some(true)
                } else {
                    let has_null = element_nulls
                        .as_ref()
                        .is_some_and(|n| n.slice(start, end - start).null_count() > 0);
                    (!has_null).then_some(false)
                }
            })
            .collect::<BooleanArray>();
        if is_scalar {
            ScalarValue::try_from_array(&result, 0).map(ColumnarValue::Scalar)
        } else {
            Ok(ColumnarValue::Array(Arc::new(result)))
        }
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

/// Whether a function in `expr`, or in a subquery of it, returns an array that is not just
/// its arguments.
fn makes_array(expr: &Expr, schema: &DFSchema) -> Result<bool> {
    expr.exists(|e| match e {
        Expr::ScalarFunction(ScalarFunction { func, .. })
            if matches!(func.name(), "make_array" | "coalesce") =>
        {
            Ok(false)
        }
        Expr::ScalarFunction(_) | Expr::HigherOrderFunction(_) => {
            Ok(e.get_type(schema)?.is_list())
        }
        Expr::ScalarSubquery(subquery) => {
            let mut found = false;
            subquery.subquery.apply_with_subqueries(|node| {
                let schema = merge_schema(&node.inputs());
                node.apply_expressions(|e| {
                    found |= makes_array(e, &schema)?;
                    Ok(TreeNodeRecursion::Continue)
                })
            })?;
            Ok(found)
        }
        _ => Ok(false),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{
        ArrayRef, DictionaryArray, FixedSizeListArray, Float32Array, Float64Array,
        GenericListArray, Int32Array, Int64Array, ListArray, OffsetSizeTrait,
        StringArray, StringViewArray, StructArray,
    };
    use arrow::buffer::{NullBuffer, OffsetBuffer};
    use arrow::compute::take;
    use arrow::datatypes::{Field, Int32Type};
    use datafusion_common::config::ConfigOptions;

    /// A list of indices into [`Values`].
    type List = Option<Vec<usize>>;

    /// Four values, of which the first is NULL. Two of them are equal in SQL if they have
    /// the same number in `class`.
    struct Values {
        array: ArrayRef,
        class: [Option<u8>; 4],
    }

    fn all_values() -> Vec<Values> {
        let distinct = [None, Some(1), Some(2), Some(3)];
        let ints = Int64Array::from(vec![None, Some(1), Some(2), Some(3)]);
        let zeros = Float64Array::from(vec![None, Some(0.0), Some(-0.0), Some(1.5)]);
        let zero_class = [None, Some(1), Some(1), Some(2)];
        let keys = || Int32Array::from(vec![0, 1, 2, 3]);
        let field = |data_type: &DataType| Field::new("x", data_type.clone(), true);
        let valid = || Some(NullBuffer::from(vec![false, true, true, true]));
        let list = |values: ArrayRef| -> ArrayRef {
            Arc::new(ListArray::new(
                Arc::new(field(values.data_type())),
                OffsetBuffer::from_lengths([1; 4]),
                values,
                valid(),
            ))
        };
        let structs = |values: ArrayRef| -> ArrayRef {
            let fields = vec![field(values.data_type())].into();
            Arc::new(StructArray::new(fields, vec![values], valid()))
        };
        // The key of the NULL is not NULL.
        let dictionary = |values: ArrayRef| -> ArrayRef {
            Arc::new(DictionaryArray::<Int32Type>::new(keys(), values))
        };
        let text = vec![None, Some("a"), Some("b"), Some("longer than a view")];
        let mut values = vec![];
        for array in [
            Arc::new(ints.clone()) as ArrayRef,
            Arc::new(StringArray::from(text.clone())),
            Arc::new(StringViewArray::from(text.clone())),
            Arc::new(Float64Array::from(vec![
                None,
                Some(f64::NAN),
                Some(1.0),
                Some(f64::INFINITY),
            ])),
            dictionary(Arc::new(ints.clone())),
            dictionary(Arc::new(StringArray::from(text))),
            list(Arc::new(ints.clone())),
            structs(Arc::new(ints)),
        ] {
            values.push(Values {
                array,
                class: distinct,
            });
        }
        for array in [
            Arc::new(zeros.clone()) as ArrayRef,
            Arc::new(Float32Array::from(vec![
                None,
                Some(0.0),
                Some(-0.0),
                Some(1.5),
            ])),
            dictionary(Arc::new(zeros.clone())),
            list(Arc::new(zeros.clone())),
            structs(Arc::new(zeros)),
        ] {
            values.push(Values {
                array,
                class: zero_class,
            });
        }
        values
    }

    fn invoke(
        array: ColumnarValue,
        element: ColumnarValue,
        number_rows: usize,
    ) -> Result<Vec<Option<bool>>> {
        let result = ArrayEqAny::new().invoke_with_args(ScalarFunctionArgs {
            arg_fields: [&array, &element]
                .map(|arg| Arc::new(Field::new("a", arg.data_type(), true)))
                .to_vec(),
            args: vec![array, element],
            number_rows,
            return_field: Arc::new(Field::new("r", DataType::Boolean, true)),
            config_options: Arc::new(ConfigOptions::default()),
        })?;
        Ok(result
            .into_array(number_rows)?
            .as_boolean()
            .iter()
            .collect())
    }

    /// `element = array[1] OR element = array[2] OR ..`, starting from false.
    fn expected(class: &[Option<u8>; 4], list: &List, element: usize) -> Option<bool> {
        let mut found = Some(false);
        for item in list.as_ref()? {
            let equal = class[*item].zip(class[element]).map(|(a, b)| a == b);
            found = match (found, equal) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            };
        }
        found
    }

    fn items(values: &ArrayRef, lists: &[List]) -> Result<ArrayRef> {
        let items = lists.iter().flatten().flatten().map(|i| *i as i32);
        Ok(take(values, &Int32Array::from_iter_values(items), None)?)
    }

    fn lists<O: OffsetSizeTrait>(values: &ArrayRef, lists: &[List]) -> Result<ArrayRef> {
        Ok(Arc::new(GenericListArray::<O>::new(
            Arc::new(Field::new_list_field(values.data_type().clone(), true)),
            OffsetBuffer::from_lengths(
                lists.iter().map(|l| l.as_ref().map_or(0, Vec::len)),
            ),
            items(values, lists)?,
            Some(lists.iter().map(Option::is_some).collect()),
        )))
    }

    fn pairs(values: &ArrayRef, lists: &[List]) -> Result<ArrayRef> {
        Ok(Arc::new(FixedSizeListArray::new(
            Arc::new(Field::new_list_field(values.data_type().clone(), true)),
            2,
            items(values, lists)?,
            None,
        )))
    }

    /// Compares `rows` with the reference, with each side a constant or a column, and with
    /// the lists sliced.
    fn check(values: &Values, array: &ArrayRef, rows: &[(List, usize)]) -> Result<()> {
        let class = &values.class;
        let context = format!("{} {}", array.data_type(), values.array.data_type());
        let elements = Int32Array::from_iter_values(rows.iter().map(|r| r.1 as i32));
        let elements = take(&values.array, &elements, None)?;
        for start in [0, 7] {
            let len = rows.len() - start;
            let actual = invoke(
                ColumnarValue::Array(array.slice(start, len)),
                ColumnarValue::Array(elements.slice(start, len)),
                len,
            )?;
            let expected: Vec<_> = rows[start..]
                .iter()
                .map(|r| expected(class, &r.0, r.1))
                .collect();
            assert_eq!(actual, expected, "{context}, from row {start}");
        }
        for element in 0..4 {
            let actual = invoke(
                ColumnarValue::Array(Arc::clone(array)),
                ColumnarValue::Scalar(ScalarValue::try_from_array(
                    &values.array,
                    element,
                )?),
                rows.len(),
            )?;
            let expected: Vec<_> = rows
                .iter()
                .map(|r| expected(class, &r.0, element))
                .collect();
            assert_eq!(actual, expected, "{context}, element {element}");
        }
        for (row, (list, _)) in rows.iter().enumerate().step_by(4) {
            let constant =
                ColumnarValue::Scalar(ScalarValue::try_from_array(array, row)?);
            let actual = invoke(
                constant.clone(),
                ColumnarValue::Array(Arc::clone(&values.array)),
                4,
            )?;
            let expected = [0, 1, 2, 3].map(|e| expected(class, list, e));
            assert_eq!(actual, expected, "{context}, {list:?}");
            for (element, expected) in expected.into_iter().enumerate() {
                let element = ScalarValue::try_from_array(&values.array, element)?;
                let actual = invoke(constant.clone(), ColumnarValue::Scalar(element), 1);
                assert_eq!(actual?, [expected], "{context}, {list:?}");
            }
        }
        Ok(())
    }

    /// All lists of up to three of the first three values, for each of the four elements.
    #[test]
    fn eq_any_is_an_or_of_comparisons() -> Result<()> {
        let mut all: Vec<List> = vec![None, Some(vec![])];
        for a in 0..3 {
            all.push(Some(vec![a]));
            for b in 0..3 {
                all.push(Some(vec![a, b]));
                all.extend((0..3).map(|c| Some(vec![a, b, c])));
            }
        }
        let with_elements = |list: &List| [0, 1, 2, 3].map(|e| (list.clone(), e));
        let rows: Vec<_> = all.iter().flat_map(with_elements).collect();
        let (columns, _): (Vec<_>, Vec<_>) = rows.iter().cloned().unzip();
        let is_pair = |r: &&(List, usize)| r.0.as_ref().is_some_and(|l| l.len() == 2);
        let pair_rows: Vec<_> = rows.iter().filter(is_pair).cloned().collect();
        let (pair_columns, _): (Vec<_>, Vec<_>) = pair_rows.iter().cloned().unzip();
        for values in all_values() {
            check(&values, &lists::<i32>(&values.array, &columns)?, &rows)?;
            check(&values, &lists::<i64>(&values.array, &columns)?, &rows)?;
            check(&values, &pairs(&values.array, &pair_columns)?, &pair_rows)?;
        }
        Ok(())
    }
}
