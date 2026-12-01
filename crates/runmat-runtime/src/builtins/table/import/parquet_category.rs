//! Arrow UTF-8 dictionaries and full declared category order.
use super::*;
use arrow_array::{
    types::Int32Type, ArrayRef, DictionaryArray, Int32Array, StringArray as ArrowStrings,
};
#[cfg(not(target_arch = "wasm32"))]
use arrow_array::{
    types::{ArrowDictionaryKeyType, Int16Type, Int64Type, Int8Type},
    Array, LargeStringArray,
};
#[cfg(not(target_arch = "wasm32"))]
use arrow_schema::{DataType, Field};
use std::{collections::HashMap, sync::Arc};

// Parquet row groups may rebuild dictionaries from referenced values in
// encounter order. The Arrow ordered bit alone cannot preserve unused levels
// or the full ordering when independent physical row groups omit levels.
const LEVELS_METADATA: &str = "runmat.categorical.v1";

#[derive(serde::Deserialize, serde::Serialize)]
struct DeclaredCategories {
    levels: Vec<String>,
    protected: bool,
}

pub(in crate::builtins::table) struct EncodedCategories {
    pub array: ArrayRef,
    pub ordinal: bool,
    pub metadata: HashMap<String, String>,
}

pub(in crate::builtins::table) fn encode(
    object: &ObjectInstance,
    height: usize,
) -> BuiltinResult<EncodedCategories> {
    if object.selected_class().is_some() || object.has_native_payload() {
        return Err(invalid_variable("expected built-in categorical storage"));
    }
    let view = categorical_label_view(object)?;
    let shape = view.shape();
    if shape.first() != Some(&height) || shape.iter().skip(1).any(|&extent| extent != 1) {
        return Err(invalid_variable("expected a single categorical column"));
    }
    let levels = categorical_categories(object)?;
    let index = level_index(&levels)?;
    let bytes = levels
        .iter()
        .try_fold(0usize, |total, label| total.checked_add(label.len()));
    if bytes.is_none_or(|size| i32::try_from(size).is_err()) {
        return Err(invalid_variable(
            "category text exceeds Arrow UTF-8 capacity",
        ));
    }
    let ordinal = view.is_ordinal();
    if object
        .property("Ordinal")
        .is_some_and(|value| !matches!(value, Value::Bool(_)))
    {
        return Err(invalid_variable("invalid categorical ordinal flag"));
    }
    let protected = match object.property("Protected") {
        Some(Value::Bool(value)) if !ordinal || *value => *value,
        None => ordinal,
        _ => return Err(invalid_variable("invalid categorical protection flag")),
    };
    let keys = (0..height)
        .map(|row| {
            view.observation_label_at(row)?
                .map(|level| {
                    index
                        .get(level)
                        .and_then(|&rank| i32::try_from(rank).ok())
                        .ok_or_else(|| invalid_variable("invalid categorical dictionary index"))
                })
                .transpose()
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let labels = Arc::new(ArrowStrings::from_iter_values(
        levels.iter().map(String::as_str),
    ));
    let array = DictionaryArray::<Int32Type>::try_new(Int32Array::from(keys), labels)
        .map_err(|cause| invalid_variable(format!("invalid Arrow dictionary: {cause}")))?;
    let data = serde_json::to_string(&DeclaredCategories { levels, protected })
        .map_err(|cause| invalid_variable(format!("cannot encode categorical levels: {cause}")))?;
    Ok(EncodedCategories {
        array: Arc::new(array),
        ordinal,
        metadata: HashMap::from([(LEVELS_METADATA.to_owned(), data)]),
    })
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn supports(data_type: &DataType) -> bool {
    matches!(data_type, DataType::Dictionary(key, value)
        if matches!(key.as_ref(), DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64)
        && matches!(value.as_ref(), DataType::Utf8 | DataType::LargeUtf8))
}

fn level_index(levels: &[String]) -> BuiltinResult<HashMap<String, usize>> {
    let mut index = HashMap::with_capacity(levels.len());
    for (rank, level) in levels.iter().enumerate() {
        if level.is_empty() || index.insert(level.clone(), rank).is_some() {
            return Err(invalid_variable(
                "categorical levels must be nonempty and unique",
            ));
        }
    }
    Ok(index)
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct CategoryColumn {
    levels: Vec<String>,
    index: HashMap<String, usize>,
    codes: Vec<f64>,
    ordinal: bool,
    protected: bool,
    declared: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl CategoryColumn {
    pub(super) fn new(field: &Field) -> BuiltinResult<Self> {
        let ordinal = field.dict_is_ordered().unwrap_or(false);
        let declared = field
            .metadata()
            .get(LEVELS_METADATA)
            .map(|text| {
                serde_json::from_str::<DeclaredCategories>(text).map_err(|cause| {
                    invalid_variable(format!("invalid categorical levels metadata: {cause}"))
                })
            })
            .transpose()?;
        let has_metadata = declared.is_some();
        let (levels, protected) =
            declared.map_or((Vec::new(), ordinal), |data| (data.levels, data.protected));
        if ordinal && !protected {
            return Err(invalid_variable(
                "invalid protection for an ordinal category dictionary",
            ));
        }
        let index = level_index(&levels)?;
        Ok(Self {
            levels,
            index,
            codes: Vec::new(),
            ordinal,
            protected,
            declared: has_metadata,
        })
    }

    pub(super) fn append(&mut self, array: &dyn Array, key: &DataType) -> BuiltinResult<()> {
        match key {
            DataType::Int8 => self.append_typed::<Int8Type>(array),
            DataType::Int16 => self.append_typed::<Int16Type>(array),
            DataType::Int32 => self.append_typed::<Int32Type>(array),
            DataType::Int64 => self.append_typed::<Int64Type>(array),
            _ => Err(invalid_variable("unsupported Parquet categorical key type")),
        }
    }

    fn append_typed<K: ArrowDictionaryKeyType>(&mut self, array: &dyn Array) -> BuiltinResult<()>
    where
        K::Native: TryInto<usize>,
    {
        let array = array
            .as_any()
            .downcast_ref::<DictionaryArray<K>>()
            .ok_or_else(|| invalid_variable("invalid Parquet categorical dictionary"))?;
        let values = array.values();
        let labels = match values.data_type() {
            DataType::Utf8 => values
                .as_any()
                .downcast_ref::<ArrowStrings>()
                .ok_or_else(|| invalid_variable("invalid Parquet UTF-8 category data"))?
                .iter()
                .collect::<Vec<_>>(),
            DataType::LargeUtf8 => values
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .ok_or_else(|| invalid_variable("invalid Parquet UTF-8 category data"))?
                .iter()
                .collect::<Vec<_>>(),
            _ => {
                return Err(invalid_variable(
                    "unsupported Parquet categorical label type",
                ))
            }
        };
        let first = self.levels.is_empty();
        let order_from_storage = self.ordinal && !self.declared;
        let mut previous_rank = None;
        let mapping = labels
            .into_iter()
            .map(|label| {
                let Some(label) = label else {
                    return Ok(f64::NAN);
                };
                if label.is_empty() {
                    return Err(invalid_variable("a categorical level cannot be empty"));
                }
                let rank = if let Some(&rank) = self.index.get(label) {
                    rank
                } else if self.declared {
                    return Err(invalid_variable(
                        "Parquet observation uses an undeclared categorical level",
                    ));
                } else if order_from_storage && !first {
                    return Err(invalid_variable(
                        "cannot establish the declared categorical order across Parquet batches",
                    ));
                } else {
                    let rank = self.levels.len();
                    self.levels.push(label.to_owned());
                    self.index.insert(label.to_owned(), rank);
                    rank
                };
                if order_from_storage && previous_rank.is_some_and(|previous| previous >= rank) {
                    return Err(invalid_variable(
                        "inconsistent ordered Parquet dictionaries",
                    ));
                }
                previous_rank = Some(rank);
                if rank as u128 >= (1u128 << 53) {
                    return Err(invalid_variable(
                        "category code exceeds exact numeric storage",
                    ));
                }
                Ok((rank + 1) as f64)
            })
            .collect::<BuiltinResult<Vec<_>>>()?;
        for key in array.keys().iter() {
            let code = match key {
                Some(key) => key
                    .try_into()
                    .ok()
                    .and_then(|index| mapping.get(index))
                    .copied()
                    .ok_or_else(|| invalid_variable("Parquet categorical index is out of range"))?,
                None => f64::NAN,
            };
            self.codes.push(code);
        }
        Ok(())
    }

    pub(super) fn finish(
        self,
        runtime: Option<&crate::context::RuntimeContext>,
    ) -> BuiltinResult<Value> {
        ensure_table_class_registered();
        let rows = self.codes.len();
        let width = self.levels.len();
        let fields = [
            (
                "Codes",
                Value::Tensor(Tensor::new(self.codes, vec![rows, 1]).map_err(invalid_variable)?),
            ),
            (
                "Categories",
                Value::StringArray(
                    StringArray::new(self.levels, vec![1, width]).map_err(invalid_variable)?,
                ),
            ),
            ("Ordinal", Value::Bool(self.ordinal)),
            ("Protected", Value::Bool(self.protected)),
        ];
        crate::execution::object::construct_object_from_borrowed_fields(
            runtime,
            runmat_types::standard::CATEGORICAL.display_name(),
            fields.iter().map(|(key, value)| (*key, value)),
        )
        .map(|categorical| categorical.into_value_and_lease().0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Int8Array;

    #[test]
    fn external_ordered_categories_require_a_consistent_dictionary() {
        let dictionary = |labels: &[&str], key| {
            DictionaryArray::<Int8Type>::try_new(
                Int8Array::from(vec![key]),
                Arc::new(ArrowStrings::from_iter_values(labels.iter().copied())),
            )
            .unwrap()
        };
        let first = dictionary(&["early", "late"], Some(0));
        let field = Field::new("stage", first.data_type().clone(), true).with_dict_is_ordered(true);
        let mut column = CategoryColumn::new(&field).unwrap();
        column.append(&first, &DataType::Int8).unwrap();
        column
            .append(&dictionary(&["late"], Some(0)), &DataType::Int8)
            .unwrap();
        column
            .append(&dictionary(&[], None), &DataType::Int8)
            .unwrap();
        assert!(column
            .append(&dictionary(&["late", "early"], Some(0)), &DataType::Int8)
            .is_err());
        let decoded = column.finish(None).unwrap();
        let Value::Object(decoded) = decoded else {
            panic!("expected categorical");
        };
        let decoded = categorical_label_view(&decoded).unwrap();
        assert!(decoded.is_ordinal());
        assert_eq!(
            [0, 1, 2].map(|row| decoded.observation_label_at(row).unwrap()),
            [Some("early"), Some("late"), None],
        );
    }
}
