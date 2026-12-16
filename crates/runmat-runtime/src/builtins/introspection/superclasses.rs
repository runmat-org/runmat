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

#[runtime_builtin(
    name = "enumeration",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::superclasses"
)]
fn enumeration_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> crate::BuiltinResult<Value> {
    let entry = &runmat_builtins::ENUMERATION_CATALOG_ENTRY;
    let count = crate::output_count::current_output_count().unwrap_or(2);
    if count > 2 {
        return Err(class_error(entry, &entry.descriptor.errors[0], None));
    }
    let class = requested_class_name(&value, entry)?;
    let runtime = runtime.as_ref();
    let _scope = runtime.map(|context| context.enter());
    let names = crate::class_registry::class_enumeration_members(&class)
        .ok_or_else(|| class_error(entry, &entry.descriptor.errors[2], Some(class.to_string())))?;
    if count == 0 {
        crate::console::record_console_output(
            crate::console::ConsoleStream::Stdout,
            format!("{}\n", names.join("\n")),
        )?;
        return Ok(Value::output_list(Vec::new()));
    }
    let rows = names.len();
    let members = names
        .iter()
        .map(|name| {
            crate::object::resolve::enumeration_value_in(runtime, &class, name)
                .map(|member| member.value().clone())
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let column =
        runmat_value::ObjectArray::new(class, members, vec![rows, 1]).map_err(|message| {
            build_runtime_error(message)
                .with_builtin("enumeration")
                .build()
        })?;
    let mut outputs = vec![Value::ObjectArray(column)];
    if count == 2 {
        let labels = names
            .iter()
            .map(|name| Value::CharArray(CharArray::new_row(name)))
            .collect();
        outputs.push(Value::Cell(CellArray::new(labels, rows, 1).map_err(
            |message| {
                build_runtime_error(message)
                    .with_builtin("enumeration")
                    .build()
            },
        )?));
    }
    Ok(crate::output_count::output_list_with_padding(
        count, outputs,
    ))
}

fn member_names(
    value: &Value,
    entry: &'static runmat_builtins::BuiltinCatalogEntry,
) -> BuiltinResult<Value> {
    let cells = visible_members(value, entry, false)?
        .into_iter()
        .map(|key| Value::CharArray(CharArray::new_row(&key)))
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

pub(crate) fn visible_members(
    value: &Value,
    entry: &'static runmat_builtins::BuiltinCatalogEntry,
    writing: bool,
) -> BuiltinResult<Vec<String>> {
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
            // Constructors are stored separately on retained objects. Only the
            // queried class owns its constructor, even when it inherits methods.
            if let Some(method) = declarations
                .class_declarations()
                .get(&class)
                .and_then(|definition| definition.constructor.declaration())
            {
                record(
                    method.owner.method.display_name(),
                    &method.access,
                    method
                        .display
                        .as_ref()
                        .is_some_and(|d| d.is_hidden == Some(true)),
                );
            }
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
                            if writing {
                                &property.set_access
                            } else {
                                &property.get_access
                            },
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
                    if method.role == runmat_types::ClassMethodRole::Constructor
                        && (owner != &class || method.is_static)
                    {
                        continue;
                    }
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
                        if writing {
                            &property.set_access
                        } else {
                            &property.get_access
                        },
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
    Ok(names
        .into_iter()
        .filter_map(|(name, public)| public.then_some(name))
        .collect())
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
