// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! [`ScalarUDFImpl`] definition for `array_eq_any`, the function of `element = ANY(array)`.

use crate::array_has::{ArrayHas, ArrayWrapper};
use arrow::array::{Array, AsArray, BooleanArray};
use arrow::datatypes::DataType;
use datafusion_common::{Result, ScalarValue, utils::take_function_args};
use datafusion_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion_expr::{
    ColumnarValue, Documentation, Expr, ScalarFunctionArgs, ScalarUDFImpl, Signature,
};
use datafusion_macros::user_doc;
use std::sync::Arc;

make_udf_expr_and_func!(ArrayEqAny,
    array_eq_any,
    array element, // arg names
    "returns the result of `element = ANY(array)`: that of `array_has`, but NULL if the element is not found and the array has a NULL.", // doc
    array_eq_any_udf // internal function name
);

/// `element = ANY(array)`. This is [`ArrayHas`] with the NULL semantics of SQL.
///
/// It has a name of its own because a serialized plan finds its functions by name. Plans
/// and column names have `array_has`.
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

    fn schema_name(&self, args: &[Expr]) -> Result<String> {
        self.array_has.schema_name(args)
    }

    fn display_name(&self) -> &str {
        self.array_has.name()
    }

    fn signature(&self) -> &Signature {
        self.array_has.signature()
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        self.array_has.return_type(arg_types)
    }

    /// `array_has` becomes `IN` only for an array without a NULL, where both functions
    /// have the same result.
    fn simplify(
        &self,
        args: Vec<Expr>,
        info: &SimplifyContext,
    ) -> Result<ExprSimplifyResult> {
        self.array_has.simplify(args, info)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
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
        let element_may_be_null = match &element {
            ColumnarValue::Array(a) => a.logical_null_count() > 0,
            ColumnarValue::Scalar(s) => s.is_null(),
        };
        if element_nulls.is_none() && !element_may_be_null {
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
                } else if found.is_null(row) || found.value(row) {
                    found.is_valid(row).then_some(true)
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

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{ArrayRef, Int32Array, ListArray};
    use arrow::compute::cast;
    use arrow::datatypes::{Field, Int32Type};
    use datafusion_common::config::ConfigOptions;

    type List = Option<Vec<Option<i32>>>;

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
    fn expected(list: &List, element: Option<i32>) -> Option<bool> {
        let mut found = Some(false);
        for item in list.as_ref()? {
            found = match (found, item.zip(element).map(|(a, b)| a == b)) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            };
        }
        found
    }

    /// All lists of up to three of NULL, 1 and 2, for each element, with each side a
    /// constant or a column, and with the lists sliced.
    #[test]
    fn eq_any_is_an_or_of_comparisons() -> Result<()> {
        let items = [None, Some(1), Some(2)];
        let mut lists: Vec<List> = vec![None, Some(vec![])];
        for a in items {
            lists.push(Some(vec![a]));
            for b in items {
                lists.push(Some(vec![a, b]));
                lists.extend(items.map(|c| Some(vec![a, b, c])));
            }
        }
        let elements = [None, Some(1), Some(2), Some(3)];
        let (rows, needles): (Vec<List>, Vec<Option<i32>>) = lists
            .iter()
            .flat_map(|list| elements.map(|element| (list.clone(), element)))
            .unzip();
        let array: ArrayRef = Arc::new(
            ListArray::from_iter_primitive::<Int32Type, _, _>(rows.clone()),
        );
        let item = Arc::new(Field::new_list_field(DataType::Int32, true));
        let needles_array: ArrayRef = Arc::new(Int32Array::from(needles.clone()));

        for data_type in [DataType::List(Arc::clone(&item)), DataType::LargeList(item)] {
            let array = cast(&array, &data_type)?;
            for start in [0, 7] {
                let len = rows.len() - start;
                let actual = invoke(
                    ColumnarValue::Array(array.slice(start, len)),
                    ColumnarValue::Array(needles_array.slice(start, len)),
                    len,
                )?;
                let expected: Vec<_> = (start..rows.len())
                    .map(|row| expected(&rows[row], needles[row]))
                    .collect();
                assert_eq!(actual, expected, "{data_type}, from row {start}");
            }
            for element in elements {
                let actual = invoke(
                    ColumnarValue::Array(Arc::clone(&array)),
                    ColumnarValue::Scalar(ScalarValue::Int32(element)),
                    rows.len(),
                )?;
                let expected: Vec<_> =
                    rows.iter().map(|list| expected(list, element)).collect();
                assert_eq!(actual, expected, "{data_type}, element {element:?}");
            }
            for (row, list) in rows.iter().enumerate().step_by(elements.len()) {
                let list_value = ScalarValue::try_from_array(&array, row)?;
                let actual = invoke(
                    ColumnarValue::Scalar(list_value.clone()),
                    ColumnarValue::Array(Arc::new(Int32Array::from(elements.to_vec()))),
                    elements.len(),
                )?;
                assert_eq!(actual, elements.map(|e| expected(list, e)), "{list:?}");
                for element in elements {
                    let actual = invoke(
                        ColumnarValue::Scalar(list_value.clone()),
                        ColumnarValue::Scalar(ScalarValue::Int32(element)),
                        1,
                    )?;
                    assert_eq!(actual, [expected(list, element)], "{list:?} {element:?}");
                }
            }
        }
        Ok(())
    }
}
