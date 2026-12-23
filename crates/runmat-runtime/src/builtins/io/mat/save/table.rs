//! Encode tables whose variables fit ordinary MAT matrices. Richer tables
//! stay on the existing object path to preserve their metadata.
use super::super::format::{MatArray, MatClass, MatData};
use super::*;
use crate::builtins::table::{
    default_mat_table_rows, table_height, table_variable_names_from_object, table_variables_ref,
};
use crate::execution::RootedValueLease;
use runmat_value::{NumericStorage, ObjectInstance};

fn number(n: usize) -> MatArray {
    MatArray {
        class: MatClass::Double,
        dims: vec![1, 1],
        data: MatData::Numeric {
            real: NumericStorage::F64(vec![n as f64]),
            imag: None,
        },
    }
}

fn cell(elements: Vec<MatArray>, dims: Vec<usize>) -> MatArray {
    MatArray {
        class: MatClass::Cell,
        dims,
        data: MatData::Cell { elements },
    }
}

fn label(s: &str) -> MatArray {
    let data: Vec<_> = s.encode_utf16().collect();
    MatArray {
        class: MatClass::Char,
        dims: vec![1, data.len()],
        data: MatData::Char { data },
    }
}

fn properties() -> MatArray {
    let empty = cell(vec![], vec![0, 0]);
    let off = MatArray {
        class: MatClass::Logical,
        dims: vec![1, 1],
        data: MatData::Logical { data: vec![0] },
    };
    let text = MatArray {
        class: MatClass::Char,
        dims: vec![0, 0],
        data: MatData::Char { data: Vec::new() },
    };
    let custom = MatArray {
        class: MatClass::Struct,
        dims: vec![1, 1],
        data: MatData::Struct {
            field_names: Vec::new(),
            field_values: Vec::new(),
        },
    };
    let (field_names, field_values) = [
        ("Description", text.clone()),
        (
            "DimensionNames",
            cell(vec![label("Row"), label("Variables")], vec![1, 2]),
        ),
        (
            "UserData",
            MatArray {
                class: MatClass::Double,
                dims: vec![0, 0],
                data: MatData::Numeric {
                    real: NumericStorage::F64(Vec::new()),
                    imag: None,
                },
            },
        ),
        ("VariableUnits", empty.clone()),
        ("VariableDescriptions", empty.clone()),
        ("VariableContinuity", empty.clone()),
        ("CustomProps", custom.clone()),
        ("VariableCustomProps", custom),
        ("VersionSavedFrom", number(4)),
        ("versionSavedFrom", number(4)),
        ("minCompatibleVersion", number(1)),
        ("incompatibilityMsg", text),
        ("useDimensionNamesOriginal", off.clone()),
        ("useVariableNamesOriginal", off),
        ("DimensionNamesOriginal", empty.clone()),
        ("VariableNamesOriginal", empty),
    ]
    .into_iter()
    .map(|(name, value)| (name.to_owned(), value))
    .unzip();
    MatArray {
        class: MatClass::Struct,
        dims: vec![1, 1],
        data: MatData::Struct {
            field_names,
            field_values,
        },
    }
}

pub(super) async fn encode_map(
    value: &Value,
    cooperation: &mut MatCodecCooperation<'_>,
    preflight: &MatDeferredPreflight,
    roots: &RootedValueLease,
) -> BuiltinResult<MatArray> {
    crate::context::host_allocation::require_unbounded_workspace(
        cooperation.runtime(),
        "save",
        "map MAT encoding requires an entry snapshot",
    )?;
    let map = crate::builtins::containers::map::snapshot_for_mat(value)?;
    let n = map.entries.len();
    let mut keys = Vec::with_capacity(n);
    let mut values = Vec::with_capacity(n);
    for (key, value) in map.entries {
        for (target, element) in [(&mut keys, key), (&mut values, value)] {
            if matches!(element, Value::HandleObject(_)) {
                return Err(save_error_with(
                    &SAVE_ERROR_IO,
                    "save: nested handles in map entries are unsupported",
                ));
            }
            target.push(
                convert_preflighted_value(
                    element,
                    MatEncodingOwner::Save,
                    Some(&mut *cooperation),
                    preflight,
                    roots,
                )
                .await?,
            );
        }
    }
    let uniform = MatArray {
        class: MatClass::Logical,
        dims: vec![1, 1],
        data: MatData::Logical {
            data: vec![u8::from(map.uniform)],
        },
    };
    let record = MatArray {
        class: MatClass::Struct,
        dims: vec![1, 1],
        data: MatData::Struct {
            field_names: ["keys", "values", "uniformity", "keyType", "valueType"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            field_values: vec![
                cell(keys, vec![1, n]),
                cell(values, vec![1, n]),
                uniform,
                label(map.key_type),
                label(map.value_type),
            ],
        },
    };
    Ok(MatArray {
        class: MatClass::Object,
        dims: vec![1, 1],
        data: MatData::McosProperties {
            name: "containers.Map",
            fields: vec![record],
        },
    })
}

pub(super) async fn encode(
    object: &ObjectInstance,
    cooperation: &mut MatCodecCooperation<'_>,
    preflight: &MatDeferredPreflight,
    roots: &RootedValueLease,
) -> BuiltinResult<Option<MatArray>> {
    crate::context::host_allocation::require_unbounded_workspace(
        cooperation.runtime(),
        "save",
        "table MAT encoding requires owned column metadata",
    )?;
    let names = table_variable_names_from_object(object)?;
    let width = names.len();
    let height = table_height(object)?;
    let Some(variables) = table_variables_ref(object)? else {
        return Ok(None);
    };
    if !variables.fields.values().all(|v| {
        matches!(
            v,
            Value::Num(_)
                | Value::Int(_)
                | Value::Bool(_)
                | Value::Tensor(_)
                | Value::LogicalArray(_)
                | Value::Complex(..)
                | Value::ComplexTensor(_)
                | Value::String(_)
                | Value::StringArray(_)
                | Value::CharArray(_)
        )
    }) {
        return Ok(None);
    }
    let Some(rows) = default_mat_table_rows(object, &names)? else {
        return Ok(None);
    };
    let mut nested = Vec::new();
    let mut data = Vec::with_capacity(width);
    for name in &names {
        let value = variables
            .fields
            .get(name)
            .ok_or_else(|| save_error_with(&SAVE_ERROR_IO, "save: missing table variable"))?;
        let array = match value {
            Value::String(t) if height == 1 => {
                nested_string(&mut nested, &[1, 1], std::slice::from_ref(t))
            }
            Value::StringArray(t) if t.shape().first() == Some(&height) => {
                nested_string(&mut nested, t.shape(), t.data())
            }
            _ => {
                let array = convert_preflighted_value(
                    value.clone(),
                    MatEncodingOwner::Save,
                    Some(&mut *cooperation),
                    preflight,
                    roots,
                )
                .await?;
                if array.dims.first() != Some(&height) {
                    return Ok(None);
                }
                if matches!(&array.data,MatData::Numeric{real:NumericStorage::U32(v),imag:None} if matches!(v.as_slice(),[0xdd000000,2,1,1,_,_]) && array.dims==[6,1])
                {
                    return Err(save_error_with(
                        &SAVE_ERROR_IO,
                        "save: ambiguous table column matches a MAT object reference",
                    ));
                }
                array
            }
        };
        data.push(array);
    }
    if object.is_class(crate::builtins::table::TIMETABLE_CLASS) {
        use crate::builtins::{datetime, duration};
        let Some(times) = crate::builtins::table::timetable_row_times(object)? else {
            return Ok(None);
        };
        let axis = if duration::is_duration_object(&times) {
            time_array(
                duration::duration_tensor_from_duration_value(&times)?,
                duration::duration_format_from_value(&times)?,
                false,
                cooperation,
            )
            .await?
        } else if let Value::Object(obj) = &times {
            if !datetime::is_datetime_object(&times) || datetime::is_zoned_datetime(&times)? {
                return Ok(None);
            }
            time_array(
                datetime::serial_tensor_for_object(obj)?,
                datetime::datetime_format_from_value(&times)?,
                true,
                cooperation,
            )
            .await?
        } else {
            return Ok(None);
        };
        return Ok(Some(timetable(axis, names, data, height, nested)));
    }
    nested.extend([
        cell(data, vec![1, width]),
        cell(names.iter().map(|n| label(n)).collect(), vec![1, width]),
        number(height),
        number(width),
        cell(rows.iter().map(|n| label(n)).collect(), vec![rows.len(), 1]),
        number(2),
        properties(),
    ]);
    Ok(Some(MatArray {
        class: MatClass::Object,
        dims: vec![1, 1],
        data: MatData::McosProperties {
            name: "table",
            fields: nested,
        },
    }))
}

fn timetable(
    axis: MatArray,
    names: Vec<String>,
    data: Vec<MatArray>,
    height: usize,
    mut nested: Vec<MatArray>,
) -> MatArray {
    fn record(fields: impl IntoIterator<Item = (&'static str, MatArray)>) -> MatArray {
        let (field_names, field_values) =
            fields.into_iter().map(|(n, v)| (n.to_owned(), v)).unzip();
        MatArray {
            class: MatClass::Struct,
            dims: vec![1, 1],
            data: MatData::Struct {
                field_names,
                field_values,
            },
        }
    }
    let width = names.len();
    let empty = || cell(vec![], vec![0, 0]);
    let text = || MatArray {
        class: MatClass::Char,
        dims: vec![0, 0],
        data: MatData::Char { data: vec![] },
    };
    let none = || MatArray {
        class: MatClass::Double,
        dims: vec![0, 0],
        data: MatData::Numeric {
            real: NumericStorage::F64(vec![]),
            imag: None,
        },
    };
    let off = || MatArray {
        class: MatClass::Logical,
        dims: vec![1, 1],
        data: MatData::Logical { data: vec![0] },
    };
    let props = record([
        ("Description", text()),
        ("UserData", none()),
        ("TableCustomProperties", record([])),
    ]);
    let saved = record([
        ("data", cell(data, vec![1, width])),
        (
            "dimNames",
            cell(vec![label("Time"), label("Variables")], vec![1, 2]),
        ),
        (
            "varNames",
            cell(names.iter().map(|n| label(n)).collect(), vec![1, width]),
        ),
        ("numRows", number(height)),
        ("numVars", number(width)),
        // Bound once every top-level object has its final position.
        ("rowTimes", none()),
        ("CustomProps", record([])),
        ("VariableCustomProps", record([])),
        ("versionSavedFrom", number(6)),
        ("minCompatibleVersion", number(2)),
        ("incompatibilityMsg", text()),
        ("arrayProps", props),
        ("numDims", number(2)),
        ("useVarNamesOrig", off()),
        ("useDimNamesOrig", off()),
        ("dimNamesOrig", empty()),
        ("varNamesOrig", empty()),
        ("varDescriptions", empty()),
        ("varUnits", empty()),
        ("timeEvents", none()),
        ("varContinuity", empty()),
    ]);
    MatArray {
        class: MatClass::Object,
        dims: vec![1, 1],
        data: MatData::McosProperties {
            name: "timetable",
            fields: {
                nested.extend([axis, saved]);
                nested
            },
        },
    }
}

// Keep nested strings as individual MCOS objects. Their reference IDs
// depend on all preceding workspace variables, including other classes.
fn nested_string(
    fields: &mut Vec<MatArray>,
    dims: &[usize],
    values: &[runmat_value::StringElement],
) -> MatArray {
    let data: Vec<_> = super::super::strings::payload(dims, values).collect();
    let payload = MatArray {
        class: MatClass::UInt64,
        dims: vec![1, data.len()],
        data: MatData::Numeric {
            real: NumericStorage::U64(data),
            imag: None,
        },
    };
    fields.push(MatArray {
        class: MatClass::Object,
        dims: vec![1, 1],
        data: MatData::McosProperties {
            name: "string",
            fields: vec![payload],
        },
    });
    MatArray {
        class: MatClass::UInt32,
        dims: vec![6, 1],
        data: MatData::McosReference {
            name: "string",
            object: 0,
            class: 0,
        },
    }
}

pub(super) async fn encode_dictionary(
    object: &ObjectInstance,
    cooperation: &mut MatCodecCooperation<'_>,
    preflight: &MatDeferredPreflight,
    roots: &RootedValueLease,
) -> BuiltinResult<Option<MatArray>> {
    crate::context::host_allocation::require_unbounded_workspace(
        cooperation.runtime(),
        "save",
        "dictionary MAT encoding requires owned columns",
    )?;
    let Some(Value::Cell(keys)) = object.property("Keys") else {
        return Ok(None);
    };
    let n = keys.data().len();
    let flag = || MatArray {
        class: MatClass::Logical,
        dims: vec![1, 1],
        data: MatData::Logical { data: vec![1] },
    };
    let mut fields = Vec::new();
    let mut field_names = vec!["Version".to_string()];
    let mut field_values = vec![MatArray {
        class: MatClass::UInt64,
        dims: vec![1, 1],
        data: MatData::Numeric {
            real: NumericStorage::U64(vec![1]),
            imag: None,
        },
    }];
    if n == 0 {
        if object.property("KeyPrototype").is_some() || object.property("ValuePrototype").is_some()
        {
            return Ok(None);
        }
        field_names.push("Unconfigured".into());
        field_values.push(flag());
    } else {
        field_names.extend([
            "IsKeyCombined".into(),
            "IsValueCombined".into(),
            "Key".into(),
            "Value".into(),
        ]);
        field_values.extend([flag(), flag()]);
        for key in ["Keys", "Values"] {
            let column = crate::builtins::table::dictionary_column_in_context(
                cooperation.runtime(),
                object,
                key,
                false,
            )?;
            let is_cell = matches!(column.value(), Value::Cell(_));
            let entries = match column.value() {
                Value::Cell(c) => c.data(),
                v => std::slice::from_ref(v),
            };
            let mut encoded = Vec::with_capacity(entries.len());
            for item in entries {
                cooperation.completed(1).await?;
                let array = match item {
                    Value::String(s) => {
                        nested_string(&mut fields, &[1, 1], std::slice::from_ref(s))
                    }
                    Value::StringArray(a) => nested_string(&mut fields, a.shape(), a.data()),
                    Value::Cell(_)
                    | Value::Object(_)
                    | Value::HandleObject(_)
                    | Value::Struct(_) => return Ok(None),
                    other => {
                        let a = convert_preflighted_value(
                            other.clone(),
                            MatEncodingOwner::Save,
                            Some(&mut *cooperation),
                            preflight,
                            roots,
                        )
                        .await?;
                        if !matches!(
                            a.data,
                            MatData::Numeric { .. }
                                | MatData::Logical { .. }
                                | MatData::Char { .. }
                        ) {
                            return Ok(None);
                        }
                        if matches!(&a.data,MatData::Numeric{real:NumericStorage::U32(v),imag:None} if matches!(v.as_slice(),[0xdd000000,2,1,1,_,_]) && a.dims==[6,1])
                        {
                            return Ok(None);
                        }
                        a
                    }
                };
                encoded.push(array);
            }
            if is_cell {
                if encoded.len() != n {
                    return Ok(None);
                }
                field_values.push(cell(encoded, vec![n, 1]));
            } else {
                let a = encoded.remove(0);
                if a.dims != [n, 1] && !matches!(a.data, MatData::McosReference { .. }) {
                    return Ok(None);
                }
                field_values.push(a);
            }
        }
    }
    fields.push(MatArray {
        class: MatClass::Struct,
        dims: vec![1, 1],
        data: MatData::Struct {
            field_names,
            field_values,
        },
    });
    Ok(Some(MatArray {
        class: MatClass::Object,
        dims: vec![1, 1],
        data: MatData::McosProperties {
            name: "dictionary",
            fields,
        },
    }))
}
