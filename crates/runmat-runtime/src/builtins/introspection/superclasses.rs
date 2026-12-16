//! Class ancestry and public member queries backed by RunMat class metadata.
use crate::builtins::introspection::class_identity::class_identity_for_value;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use runmat_builtins::{BuiltinCatalogEntry, BuiltinErrorDescriptor};
use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, CharArray, Value};

#[runtime_builtin(
    name = "superclasses",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::superclasses"
)]
fn superclasses_builtin(value: Value) -> crate::BuiltinResult<Value> {
    let entry = &runmat_builtins::SUPERCLASSES_CATALOG_ENTRY;
    let class_name = requested_class_name(&value, entry)?;
    let supers =
        if let Some(facts) = crate::object::protocol::selected_graph_receiver_facts(&value)? {
            facts.ancestry().iter().skip(1).cloned().collect()
        } else if let Some(chain) = crate::class_registry::superclass_chain(&class_name) {
            chain
        } else if known_leaf_class_without_registered_metadata(&class_name) {
            Vec::new()
        } else {
            return Err(class_error(
                entry,
                &entry.descriptor.errors[2],
                Some(class_name.display_name().to_owned()),
            ));
        };

    let cols = supers.len();
    let cells = supers
        .into_iter()
        .map(|name| Value::CharArray(CharArray::new_row(name.display_name())))
        .collect::<Vec<_>>();
    Ok(Value::Cell(CellArray::new(cells, 1, cols).map_err(
        |message| {
            build_runtime_error(message)
                .with_builtin(entry.identity.name)
                .build()
        },
    )?))
}

#[runtime_builtin(
    name = "properties",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::superclasses"
)]
fn properties_builtin(value: Value) -> crate::BuiltinResult<Value> {
    member_names(&value, &runmat_builtins::PROPERTIES_CATALOG_ENTRY)
}

#[runtime_builtin(
    name = "methods",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::superclasses"
)]
fn methods_builtin(value: Value) -> crate::BuiltinResult<Value> {
    member_names(&value, &runmat_builtins::METHODS_CATALOG_ENTRY)
}

fn member_names(
    value: &Value,
    entry: &'static runmat_builtins::BuiltinCatalogEntry,
) -> BuiltinResult<Value> {
    use runmat_types::MemberAccess;
    let name = entry.identity.name;
    let class = requested_class_name(value, entry)?;
    let methods = name == "methods";
    // Walk from the most derived declaration so a restricted override
    // cannot reveal an inherited name. Retained objects own their metadata.
    let mut names = std::collections::BTreeMap::new();
    let mut record = |key: &str, access: &MemberAccess, hidden: bool| {
        names
            .entry(key.to_owned())
            .or_insert(access == &MemberAccess::Public && !hidden);
    };
    if let Some(facts) = crate::object::protocol::selected_graph_receiver_facts(value)? {
        let declarations = facts.declarations();
        if methods {
            for (key, method) in declarations.methods() {
                record(
                    key.display_name(),
                    &method.access,
                    method
                        .display
                        .as_ref()
                        .is_some_and(|d| d.is_hidden == Some(true)),
                );
            }
        } else {
            for owner in facts.ancestry() {
                if let Some(definition) = declarations.class_declarations().get(owner) {
                    for (key, property) in &definition.properties {
                        record(
                            key.display_name(),
                            &property.get_access,
                            property
                                .display
                                .as_ref()
                                .is_some_and(|d| d.is_hidden == Some(true)),
                        );
                    }
                }
            }
        }
    } else if let Some(parents) = crate::class_registry::superclass_chain(&class) {
        for owner in std::iter::once(&class).chain(&parents) {
            let Some(definition) = crate::class_registry::get_class(owner) else {
                continue;
            };
            if methods {
                for (key, method) in &definition.methods {
                    record(
                        key.display_name(),
                        &method.access,
                        method
                            .display
                            .as_ref()
                            .is_some_and(|d| d.is_hidden == Some(true)),
                    );
                }
            } else {
                for (key, property) in &definition.properties {
                    record(
                        key.display_name(),
                        &property.get_access,
                        property
                            .display
                            .as_ref()
                            .is_some_and(|d| d.is_hidden == Some(true)),
                    );
                }
            }
        }
    } else if !known_leaf_class_without_registered_metadata(&class) {
        return Err(class_error(
            entry,
            &entry.descriptor.errors[2],
            Some(class.display_name().to_owned()),
        ));
    }
    let cells = names
        .into_iter()
        .filter(|(_, public)| *public)
        .map(|(key, _)| Value::CharArray(CharArray::new_row(&key)))
        .collect::<Vec<_>>();
    let rows = cells.len();
    Ok(Value::Cell(CellArray::new(cells, rows, 1).map_err(
        |message| {
            build_runtime_error(message)
                .with_builtin(entry.identity.name)
                .build()
        },
    )?))
}

fn requested_class_name(
    value: &Value,
    entry: &'static BuiltinCatalogEntry,
) -> BuiltinResult<runmat_types::ClassIdentity> {
    crate::output_count::validate_fixed_outputs(
        entry.descriptor,
        &entry.descriptor.errors[0],
        entry.identity.name,
    )?;
    let invalid = || class_error(entry, &entry.descriptor.errors[1], None);
    let source = match value {
        Value::String(runmat_value::StringElement::Text(class_name)) => {
            class_name.as_str().to_owned()
        }
        Value::StringArray(sa) if sa.data().len() == 1 && !sa.data()[0].is_missing() => sa.data()
            [0]
        .text_ref()
        .expect("checked nonmissing scalar string")
        .as_str()
        .to_owned(),
        Value::CharArray(ca) if ca.rows <= 1 => {
            super::text::decode_utf16_with_error(ca.data(), invalid)?
        }
        Value::ClassRef(class_name) => return Ok(class_name.as_identity().clone()),
        Value::ObjectArray(_)
        | Value::Object(_)
        | Value::HandleObject(_)
        | Value::GpuTensor(_)
        | Value::Listener(_)
        | Value::MException(_)
        | Value::Future(_)
        | Value::Task(_)
        | Value::Pool(_)
        | Value::Job(_) => return Ok(class_identity_for_value(value)),
        _ => return Err(invalid()),
    };
    runmat_types::ClassIdentity::new(source)
        .map_err(|error| class_error(entry, &entry.descriptor.errors[2], Some(error.to_string())))
}

fn known_leaf_class_without_registered_metadata(class_name: &runmat_types::ClassIdentity) -> bool {
    use runmat_types::standard;
    [
        standard::DOUBLE,
        standard::SINGLE,
        standard::LOGICAL,
        standard::CHAR,
        standard::STRING,
        standard::CELL,
        standard::STRUCT,
        standard::FUNCTION_HANDLE,
        standard::HANDLE,
        standard::GPU_ARRAY,
        standard::META_CLASS,
        standard::MEXCEPTION,
        standard::EVENT_LISTENER,
        standard::SPARSE,
        standard::SYMBOLIC,
        standard::INT8,
        standard::UINT8,
        standard::INT16,
        standard::UINT16,
        standard::INT32,
        standard::UINT32,
        standard::INT64,
        standard::UINT64,
    ]
    .into_iter()
    .any(|identity| class_name.is(identity))
}

fn class_error(
    entry: &'static BuiltinCatalogEntry,
    error: &'static BuiltinErrorDescriptor,
    detail: Option<String>,
) -> RuntimeError {
    let message = match detail {
        Some(detail) => format!("{}: {detail}", error.message),
        None => error.message.to_owned(),
    };
    let mut builder = build_runtime_error(message).with_builtin(entry.identity.name);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[cfg(test)]
mod tests;
