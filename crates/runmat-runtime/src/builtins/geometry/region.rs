use std::collections::HashMap;
use std::sync::Once;

use runmat_builtins::{GEOMETRY_REGION_ERROR_INPUT, GEOMETRY_REGION_ERROR_INVALID as REGION_ERROR};
use runmat_geometry_core::{GeometryAsset, Region};
use runmat_macros::runtime_builtin;
use runmat_value::{IntValue, ObjectInstance, Value};

use crate::class_registry::declaration::{immutable_properties, register_value_class};
use crate::execution::value_codec::{register_immutable_value_class, ImmutableValueClassSchema};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

use super::geometry_asset_from_value_with_error;

/// Derived from the catalog class identity.
pub const GEOMETRY_REGION_CLASS: &str = runmat_builtins::GEOMETRY_REGION_CLASS.display_name();
pub const GEOMETRY_REGION_NAME: &str = "geometry.region";
const GEOMETRY_REGION_TYPE_IDENTITY: &str = "runmat.geometry.region";
const GEOMETRY_REGION_FIELDS: &[&str] = &[
    "geometry_id",
    "geometry_revision",
    "region_id",
    "name",
    "tag",
];
const GEOMETRY_REGION_REQUIRED_FIELDS: &[&str] =
    &["geometry_id", "geometry_revision", "region_id", "name"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GeometryRegionRef {
    pub geometry_id: String,
    pub geometry_revision: u32,
    pub region_id: String,
    pub name: String,
    pub tag: Option<String>,
}

#[runtime_builtin(
    name = "geometry.region",
    binding_variant = "default",
    builtin_path = "crate::builtins::geometry::region"
)]
pub async fn geometry_region_binding(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let args: Vec<Value> = args.into_iter().collect();
    let [asset, selector] = args.as_slice() else {
        return Err(input_error(format!(
            "expected an asset and a selector, got {} arguments",
            args.len()
        )));
    };
    let selector = match selector {
        Value::String(runmat_value::StringElement::Text(text)) => text.to_string(),
        Value::StringArray(array) if array.data().len() == 1 && !array.data()[0].is_missing() => {
            array.data()[0]
                .text_ref()
                .expect("checked nonmissing scalar string")
                .to_string()
        }
        Value::CharArray(chars) if chars.rows == 1 => {
            runmat_value::decode_utf16_code_units(chars.data())
                .map_err(|_| input_error("selector must be valid text"))?
        }
        _ => return Err(input_error("selector must be scalar text")),
    };
    geometry_region_builtin(asset.clone(), selector).await
}

/// Resolve one region of `asset`; shared by the binding and FEA unit tests.
pub async fn geometry_region_builtin(asset: Value, selector: String) -> BuiltinResult<Value> {
    let asset = geometry_asset_from_value_with_error(
        &asset,
        GEOMETRY_REGION_NAME,
        &GEOMETRY_REGION_ERROR_INPUT,
    )?;
    let region = resolve_region(&asset, &selector)?;
    region_to_value(&asset, region)
}

fn input_error(message: impl Into<String>) -> RuntimeError {
    build_runtime_error(format!(
        "{}: {}",
        GEOMETRY_REGION_ERROR_INPUT.message,
        message.into()
    ))
    .with_builtin(GEOMETRY_REGION_NAME)
    .with_identifier(
        GEOMETRY_REGION_ERROR_INPUT
            .identifier
            .unwrap_or("RunMat:geometry:region:InvalidInput"),
    )
    .build()
}

pub(crate) fn region_ref_from_value(
    builtin: &'static str,
    value: &Value,
) -> BuiltinResult<GeometryRegionRef> {
    let Value::Object(object) = value else {
        return Err(region_error(
            builtin,
            format!("expected {GEOMETRY_REGION_CLASS}"),
        ));
    };
    if !object
        .class_name()
        .is(runmat_builtins::GEOMETRY_REGION_CLASS)
    {
        return Err(region_error(
            builtin,
            format!(
                "expected {GEOMETRY_REGION_CLASS}, got {}",
                object.class_name()
            ),
        ));
    }
    validate_region_object(object).map_err(|message| region_error(builtin, message))?;
    let string = |name: &str| match object.properties().get(name) {
        Some(Value::String(runmat_value::StringElement::Text(value))) => Ok(value.clone()),
        _ => Err(region_error(
            builtin,
            format!("{GEOMETRY_REGION_CLASS}.{name} must be a string"),
        )),
    };
    let geometry_revision = match object.properties().get("geometry_revision") {
        Some(Value::Int(IntValue::U32(value))) => *value,
        _ => {
            return Err(region_error(
                builtin,
                format!("{GEOMETRY_REGION_CLASS}.geometry_revision must be uint32"),
            ))
        }
    };
    let tag = match object.properties().get("tag") {
        Some(Value::String(runmat_value::StringElement::Text(value))) => Some(value.clone()),
        None => None,
        _ => {
            return Err(region_error(
                builtin,
                format!("{GEOMETRY_REGION_CLASS}.tag must be a string when present"),
            ))
        }
    };
    Ok(GeometryRegionRef {
        geometry_id: string("geometry_id")?.to_string(),
        geometry_revision,
        region_id: string("region_id")?.to_string(),
        name: string("name")?.to_string(),
        tag: tag.map(|text| text.to_string()),
    })
}

fn resolve_region<'a>(asset: &'a GeometryAsset, selector: &str) -> BuiltinResult<&'a Region> {
    if selector.is_empty() {
        return Err(region_error(
            GEOMETRY_REGION_NAME,
            "selector must not be empty",
        ));
    }
    let exact_region_id_exists = asset
        .regions
        .iter()
        .any(|region| region.region_id == selector);
    let (mode, value) = if exact_region_id_exists {
        (Some("id"), selector)
    } else {
        match selector.split_once(':') {
            Some((prefix @ ("id" | "region" | "name" | "tag"), value)) => (Some(prefix), value),
            Some((prefix, _)) => {
                return Err(region_error(
                    GEOMETRY_REGION_NAME,
                    format!("unsupported selector prefix `{prefix}`"),
                ))
            }
            None => (None, selector),
        }
    };
    if value.is_empty() {
        return Err(region_error(
            GEOMETRY_REGION_NAME,
            "selector value must not be empty",
        ));
    }
    let matches = asset
        .regions
        .iter()
        .filter(|region| match mode {
            Some("id") | Some("region") => region.region_id == value,
            Some("name") => region.name == value,
            Some("tag") => region.tag.as_deref() == Some(value),
            Some(_) => unreachable!("selector modes are validated before matching"),
            None => {
                region.region_id == value
                    || region.name == value
                    || region.tag.as_deref() == Some(value)
            }
        })
        .collect::<Vec<_>>();
    match matches.as_slice() {
        [region] => Ok(*region),
        [] => Err(region_error(
            GEOMETRY_REGION_NAME,
            format!("selector `{selector}` did not match any region"),
        )),
        _ => Err(region_error(
            GEOMETRY_REGION_NAME,
            format!(
                "selector `{selector}` matched {} regions; use an exact id: selector",
                matches.len()
            ),
        )),
    }
}

fn region_to_value(asset: &GeometryAsset, region: &Region) -> BuiltinResult<Value> {
    ensure_region_class_registered();
    let mut object = runmat_value::UnboundedObjectBuilder::with_property_capacity(
        GEOMETRY_REGION_CLASS.to_string(),
        5,
    );
    object.insert(
        "geometry_id".into(),
        Value::String(asset.geometry_id.clone().into()),
    );
    object.insert(
        "geometry_revision".into(),
        Value::Int(IntValue::U32(asset.revision)),
    );
    object.insert(
        "region_id".into(),
        Value::String(region.region_id.clone().into()),
    );
    object.insert("name".into(), Value::String(region.name.clone().into()));
    if let Some(tag) = &region.tag {
        object.insert("tag".into(), Value::String(tag.clone().into()));
    }
    Ok(Value::Object(object.finish()))
}

pub(crate) fn ensure_region_class_registered() {
    static PORTABLE_SCHEMA: Once = Once::new();
    PORTABLE_SCHEMA.call_once(|| {
        register_immutable_value_class(ImmutableValueClassSchema {
            class_name: GEOMETRY_REGION_CLASS,
            type_identity: GEOMETRY_REGION_TYPE_IDENTITY,
            schema_version: 1,
            allowed_fields: GEOMETRY_REGION_FIELDS,
            required_fields: GEOMETRY_REGION_REQUIRED_FIELDS,
            validate: validate_region_object,
        })
        .unwrap_or_else(|error| panic!("failed to register {GEOMETRY_REGION_CLASS}: {error}"));
    });
    static RUNTIME_CLASS: crate::class_registry::ClassRegistration =
        crate::class_registry::ClassRegistration::new(runmat_builtins::GEOMETRY_REGION_CLASS);
    RUNTIME_CLASS.ensure(|| {
        register_value_class(
            GEOMETRY_REGION_CLASS,
            immutable_properties(GEOMETRY_REGION_FIELDS),
            HashMap::new(),
        );
    });
}

fn validate_region_object(object: &ObjectInstance) -> Result<(), String> {
    for name in ["geometry_id", "region_id", "name"] {
        match object.properties().get(name) {
            Some(Value::String(runmat_value::StringElement::Text(value))) if !value.is_empty() => {}
            Some(Value::String(runmat_value::StringElement::Text(_))) => {
                return Err(format!("{GEOMETRY_REGION_CLASS}.{name} must not be empty"))
            }
            _ => return Err(format!("{GEOMETRY_REGION_CLASS}.{name} must be a string")),
        }
    }
    if !matches!(
        object.properties().get("geometry_revision"),
        Some(Value::Int(IntValue::U32(_)))
    ) {
        return Err(format!(
            "{GEOMETRY_REGION_CLASS}.geometry_revision must be uint32"
        ));
    }
    if let Some(tag) = object.properties().get("tag") {
        if !matches!(tag, Value::String(runmat_value::StringElement::Text(value)) if !value.is_empty())
        {
            return Err(format!(
                "{GEOMETRY_REGION_CLASS}.tag must be a non-empty string when present"
            ));
        }
    }
    Ok(())
}

fn region_error(builtin: &'static str, message: impl Into<String>) -> RuntimeError {
    build_runtime_error(format!("{}: {}", REGION_ERROR.message, message.into()))
        .with_builtin(builtin)
        .with_identifier(
            REGION_ERROR
                .identifier
                .unwrap_or("RunMat:geometry:region:InvalidRegion"),
        )
        .build()
}

#[cfg(test)]
mod tests;
