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
                | Value::CharArray(_)
        )
    }) {
        return Ok(None);
    }
    let Some(rows) = default_mat_table_rows(object, &names)? else {
        return Ok(None);
    };
    let mut data = Vec::with_capacity(width);
    for name in &names {
        let value = variables
            .fields
            .get(name)
            .ok_or_else(|| save_error_with(&SAVE_ERROR_IO, "save: missing table variable"))?;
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
        data.push(array);
    }
    let fields = vec![
        cell(data, vec![1, width]),
        cell(names.iter().map(|n| label(n)).collect(), vec![1, width]),
        number(height),
        number(width),
        cell(rows.iter().map(|n| label(n)).collect(), vec![rows.len(), 1]),
        number(2),
        properties(),
    ];
    Ok(Some(MatArray {
        class: MatClass::Object,
        dims: vec![1, 1],
        data: MatData::McosProperties {
            name: "table",
            fields,
        },
    }))
}
