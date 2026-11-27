//! GC handle publication. Authority exists only in the original session table.
use super::*;
use crate::class_registry::{
    self, BuiltinClassIssuance, RuntimeClass, RuntimeMethod, RuntimeProperty,
};
use crate::{BuiltinResult, RuntimeError};
use runmat_gc::GcHandle;
use runmat_types::{MemberAccess, StaticClassIdentity};
use runmat_value::{HandleRef, Value};
use std::collections::HashMap;

const GROUP: StaticClassIdentity = StaticClassIdentity::new("matlab.settings.SettingsGroup");
const SETTING: StaticClassIdentity = StaticClassIdentity::new("matlab.settings.Setting");
const GROUP_METHODS: &[&str] = &[
    "addGroup",
    "addSetting",
    "removeGroup",
    "removeSetting",
    "hasGroup",
    "hasSetting",
];
const SETTING_METHODS: &[&str] = &[
    "clearTemporaryValue",
    "clearPersonalValue",
    "clearInstallationValue",
    "hasTemporaryValue",
    "hasPersonalValue",
    "hasInstallationValue",
    "hasFactoryValue",
    "hasActiveValue",
];
const PROPERTIES: &[&str] = &[
    "ActiveValue",
    "TemporaryValue",
    "PersonalValue",
    "InstallationValue",
    "FactoryValue",
];

pub(crate) struct IssuedSettingsReceiver {
    target: GcHandle,
    receiver: SettingsReceiver,
    issuance: BuiltinClassIssuance,
}

fn error(message: impl Into<String>) -> RuntimeError {
    let mut error = crate::build_runtime_error(message)
        .with_builtin("settings")
        .with_identifier("RunMat:settings:Receiver")
        .build();
    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
    error
}
pub(crate) fn service_error(source: PreferenceServiceError) -> RuntimeError {
    let mut error = match source {
        PreferenceServiceError::Validation(source) => source,
        PreferenceServiceError::Execution(source) => source.into_runtime_error(),
        source => crate::build_runtime_error(format!("settings: {source}"))
            .with_builtin("settings")
            .with_identifier("RunMat:settings:Host")
            .with_source(source)
            .build(),
    };
    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
    error
}
fn class(kind: SettingsReceiverKind) -> StaticClassIdentity {
    match kind {
        SettingsReceiverKind::Group => GROUP,
        SettingsReceiverKind::Setting => SETTING,
    }
}
fn ensure_classes(runtime: &RuntimeContext) {
    // Registry publication still has a scoped migration entry point. Keep its
    // guard synchronous; selected dispatch and issuer checks remain contextual.
    let _scope = crate::context::RuntimeContextGuard::enter(runtime.clone());
    for (identity, names) in [(GROUP, GROUP_METHODS), (SETTING, SETTING_METHODS)] {
        if class_registry::get_class(&identity.owned()).is_some() {
            continue;
        }
        let mut methods = HashMap::new();
        for &name in names {
            methods.insert(
                name.into(),
                RuntimeMethod {
                    display: None,
                    name: name.into(),
                    function_name: name.into(),
                    is_static: false,
                    is_abstract: false,
                    is_sealed: false,
                    access: MemberAccess::Public,
                    implicit_class_argument: None,
                    role: runmat_types::ClassMethodRole::Ordinary,
                },
            );
        }
        let mut properties = HashMap::new();
        if identity == SETTING {
            for &name in PROPERTIES {
                properties.insert(
                    name.into(),
                    RuntimeProperty {
                        display: None,
                        name: name.into(),
                        is_static: false,
                        is_constant: false,
                        is_dependent: true,
                        get_access: MemberAccess::Public,
                        set_access: if matches!(name, "ActiveValue" | "FactoryValue") {
                            MemberAccess::Private
                        } else {
                            MemberAccess::Public
                        },
                        default_value: None,
                    },
                );
            }
        }
        class_registry::register_builtin_class(
            identity,
            RuntimeClass {
                display: None,
                name: identity.into(),
                parent: Some(runmat_types::standard::HANDLE.into()),
                properties,
                methods,
                events: Default::default(),
            },
        );
    }
}

pub(crate) fn publish(
    runtime: &RuntimeContext,
    receiver: SettingsReceiver,
) -> BuiltinResult<RootedValue> {
    receiver.check(runtime).map_err(service_error)?;
    ensure_classes(runtime);
    let identity = class(receiver.kind());
    let issuance = class_registry::issue_builtin_class_in_context(runtime, &identity.owned())
        .ok_or_else(|| error("settings: the selected class cannot issue builtin receivers"))?;
    // No target pin: language roots own GC lifetime. Prune collected generations
    // on publication, and release all records on ordinary session retirement.
    let retired = {
        let mut state = runtime.state().settings.borrow_mut();
        let mut retired = Vec::new();
        let mut index = 0;
        while index < state.issued.len() {
            if runmat_gc::gc_with_value(&state.issued[index].target, |_| ()).is_err() {
                retired.push(state.issued.remove(index));
            } else {
                index += 1;
            }
        }
        retired
    };
    drop(retired);
    let existing = runtime
        .state()
        .settings
        .borrow()
        .issued
        .iter()
        .find(|entry| {
            entry.receiver.identity == receiver.identity
                && Rc::ptr_eq(&entry.receiver.host, &receiver.host)
                && entry.issuance.is_current_in_context(runtime)
        })
        .map(|entry| entry.target);
    if let Some(target) = existing {
        let handle = HandleRef {
            class_name: identity.into(),
            target,
            valid: true,
        };
        if crate::is_handle_valid(&handle) {
            return RootedValue::in_optional_context(Value::HandleObject(handle), Some(runtime));
        }
    }
    let mut object = runmat_value::UnboundedObjectBuilder::new(identity);
    object.insert(
        crate::HANDLE_VALID_FLAG_PROPERTY.to_owned(),
        Value::Bool(true),
    );
    let target_root = runmat_gc::gc_allocate_rooted(Value::Object(object.finish()))
        .map_err(|source| error(format!("settings: cannot allocate receiver: {source}")))?;
    let target = target_root.handle();
    let output = RootedValue::in_optional_context(
        Value::HandleObject(HandleRef {
            class_name: identity.into(),
            target,
            valid: true,
        }),
        Some(runtime),
    )?;
    // Root admission can call host code. Recheck before granting authority.
    receiver.check(runtime).map_err(service_error)?;
    if !issuance.is_current_in_context(runtime) {
        return Err(error("settings: class issuance was revoked"));
    }
    runtime
        .state()
        .settings
        .borrow_mut()
        .issued
        .push(IssuedSettingsReceiver {
            target,
            receiver,
            issuance,
        });
    target_root
        .unroot()
        .map_err(|source| error(format!("settings: cannot retire admission root: {source}")))?;
    Ok(output)
}

/// `None` leaves unrelated/user-shadowed classes with normal object dispatch.
pub(crate) fn recognize(
    runtime: &RuntimeContext,
    value: &Value,
) -> Option<BuiltinResult<SettingsReceiver>> {
    let nominal = match value {
        Value::HandleObject(handle) => handle.class_name.as_identity(),
        Value::Object(object) => object.class_name(),
        _ => return None,
    };
    let issued = if let Value::HandleObject(handle) = value {
        runtime
            .state()
            .settings
            .borrow()
            .issued
            .iter()
            .find(|entry| entry.target == handle.target)
            .map(|entry| (entry.receiver.clone(), entry.issuance.clone()))
    } else {
        None
    };
    if let Some((receiver, issuance)) = issued {
        if nominal != issuance.class()
            || !issuance.is_current_in_context(runtime)
            || !matches!(value, Value::HandleObject(handle) if crate::is_handle_valid(handle))
        {
            return Some(Err(error(
                "settings: receiver issuance was revoked or invalidated",
            )));
        }
        return Some(
            receiver
                .check(runtime)
                .map(|_| receiver)
                .map_err(service_error),
        );
    }
    if (nominal.is(GROUP) || nominal.is(SETTING))
        && class_registry::issue_builtin_class_in_context(runtime, nominal).is_some()
    {
        return Some(Err(error(
            "settings: receiver was not issued by this session",
        )));
    }
    None
}
pub(crate) fn required(
    runtime: &RuntimeContext,
    value: &Value,
    kind: SettingsReceiverKind,
) -> BuiltinResult<SettingsReceiver> {
    let receiver = recognize(runtime, value)
        .ok_or_else(|| error("settings: expected an issued settings receiver"))??;
    if receiver.kind() != kind {
        return Err(error(
            "settings: operation requires a different receiver kind",
        ));
    }
    Ok(receiver)
}
pub(crate) fn group_path(receiver: &SettingsReceiver) -> BuiltinResult<Vec<String>> {
    match &receiver.identity {
        SettingsReceiverIdentity::Root => Ok(vec![]),
        SettingsReceiverIdentity::Group { path, .. } => Ok(path.clone()),
        _ => Err(error("settings: operation requires a SettingsGroup")),
    }
}
pub(crate) fn setting_path(receiver: &SettingsReceiver) -> BuiltinResult<(Vec<String>, String)> {
    match &receiver.identity {
        SettingsReceiverIdentity::Setting { parent, name, .. } => {
            Ok((parent.clone(), name.clone()))
        }
        _ => Err(error("settings: operation requires a Setting")),
    }
}
pub(crate) async fn read(
    runtime: &RuntimeContext,
    value: &Value,
    field: &str,
) -> Option<BuiltinResult<RootedValue>> {
    let receiver = match recognize(runtime, value)? {
        Ok(receiver) => receiver,
        Err(error) => return Some(Err(error)),
    };
    // Resolve liveness even when normal dispatch will produce a bound method.
    if let Err(source) = receiver.snapshot(runtime).await {
        return Some(Err(service_error(source)));
    }
    let is_method = {
        let _scope = crate::context::RuntimeContextGuard::enter(runtime.clone());
        class_registry::lookup_method(&class(receiver.kind()).owned(), &field.into()).is_some()
    };
    if is_method {
        return None;
    }
    Some(match receiver.kind() {
        SettingsReceiverKind::Group => match receiver.child(runtime, field).await {
            Ok(child) => publish(runtime, child),
            Err(source) => Err(service_error(source)),
        },
        SettingsReceiverKind::Setting => {
            let result = match field {
                "ActiveValue" => receiver.active(runtime).await,
                "TemporaryValue" => receiver.temporary(runtime).await,
                "PersonalValue" => receiver.personal(runtime).await,
                "InstallationValue" => receiver.installation(runtime).await,
                "FactoryValue" => receiver.factory(runtime).await,
                _ => return Some(Err(error("settings: unknown Setting property"))),
            };
            result.map_err(service_error).and_then(|value| {
                value.ok_or_else(|| error(format!("settings: {field} has no value")))
            })
        }
    })
}
pub(crate) async fn store(
    runtime: &RuntimeContext,
    base: &Value,
    field: &str,
    rhs: &Value,
) -> Option<BuiltinResult<()>> {
    let receiver = match recognize(runtime, base)? {
        Ok(receiver) => receiver,
        Err(error) => return Some(Err(error)),
    };
    Some(
        async {
            if receiver.kind() != SettingsReceiverKind::Setting {
                // Chained assignment such as
                // `s.matlab.commandwindow.NumericFormat.TemporaryValue = 'long'`
                // writes the same live child back into its group: accept it.
                if let Some(Ok(assigned)) = recognize(runtime, rhs) {
                    let child = receiver
                        .child(runtime, field)
                        .await
                        .map_err(service_error)?;
                    if child.identity == assigned.identity
                        && std::rc::Rc::ptr_eq(&child.host, &assigned.host)
                    {
                        return Ok(());
                    }
                }
                return Err(error("settings: group children cannot be assigned"));
            }
            match field {
                "TemporaryValue" => receiver
                    .set_temporary(
                        runtime,
                        RootedValue::in_optional_context(rhs.clone(), Some(runtime))?,
                    )
                    .await
                    .map_err(service_error),
                "PersonalValue" => {
                    let (parent, name) = setting_path(&receiver)?;
                    receiver
                        .mutate(
                            runtime,
                            CustomSettingsMutation::SetPersonalValue {
                                parent,
                                name,
                                value: rhs.clone(),
                            },
                        )
                        .await
                        .map_err(service_error)
                }
                "InstallationValue" => receiver
                    .set_installation(
                        runtime,
                        RootedValue::in_optional_context(rhs.clone(), Some(runtime))?,
                    )
                    .await
                    .map_err(service_error),
                "ActiveValue" | "FactoryValue" => Err(error("settings: property is read-only")),
                _ => Err(error("settings: unknown Setting property")),
            }
        }
        .await,
    )
}

/// Object display for issued settings receivers, following the documented
/// `SettingsGroup '<path>' with properties:` and `Setting '<path>' with
/// properties:` layouts. `None` leaves other values to their own renderer.
pub(crate) async fn display_lines(
    runtime: &RuntimeContext,
    value: &Value,
) -> Option<BuiltinResult<Vec<String>>> {
    let receiver = match recognize(runtime, value)? {
        Ok(receiver) => receiver,
        Err(error) => return Some(Err(error)),
    };
    Some(receiver_display_lines(runtime, &receiver).await)
}

async fn receiver_display_lines(
    runtime: &RuntimeContext,
    receiver: &SettingsReceiver,
) -> BuiltinResult<Vec<String>> {
    match receiver.kind() {
        SettingsReceiverKind::Group => {
            let path = group_path(receiver)?;
            let children = receiver
                .visible_children(runtime)
                .await
                .map_err(service_error)?;
            let subject = if path.is_empty() {
                "SettingsGroup".to_owned()
            } else {
                format!("SettingsGroup '{}'", path.join("."))
            };
            if children.is_empty() {
                return Ok(vec![format!("  {subject} with no properties.")]);
            }
            let width = children.iter().map(|(name, _)| name.chars().count()).max();
            let width = width.unwrap_or(0);
            let mut lines = vec![format!("  {subject} with properties:"), String::new()];
            for (name, kind) in children {
                let class = match kind {
                    SettingsReceiverKind::Group => "SettingsGroup",
                    SettingsReceiverKind::Setting => "Setting",
                };
                lines.push(format!("    {name:>width$}: [1×1 {class}]"));
            }
            Ok(lines)
        }
        SettingsReceiverKind::Setting => {
            let (parent, name) = setting_path(receiver)?;
            let mut path = parent;
            path.push(name);
            let values = [
                ("ActiveValue", receiver.active(runtime).await),
                ("TemporaryValue", receiver.temporary(runtime).await),
                ("PersonalValue", receiver.personal(runtime).await),
                ("InstallationValue", receiver.installation(runtime).await),
                ("FactoryValue", receiver.factory(runtime).await),
            ];
            let width = PROPERTIES.iter().map(|name| name.len()).max().unwrap_or(0);
            let mut lines = vec![
                format!("  Setting '{}' with properties:", path.join(".")),
                String::new(),
            ];
            for (property, value) in values {
                let padded = format!("{property:>width$}");
                match value.map_err(service_error)? {
                    Some(value) => lines.extend(crate::builtins::io::disp::format_member_lines(
                        &padded,
                        value.value(),
                    )),
                    None => lines.push(format!("    {padded}: <no value>")),
                }
            }
            Ok(lines)
        }
    }
}

/// Public property names of an issued receiver: a group's visible children
/// in creation order, or a setting's five value layers.
pub(crate) async fn property_names(
    runtime: &RuntimeContext,
    value: &Value,
) -> Option<BuiltinResult<Vec<String>>> {
    let receiver = match recognize(runtime, value)? {
        Ok(receiver) => receiver,
        Err(error) => return Some(Err(error)),
    };
    Some(match receiver.kind() {
        SettingsReceiverKind::Group => receiver
            .visible_children(runtime)
            .await
            .map(|children| children.into_iter().map(|(name, _)| name).collect())
            .map_err(service_error),
        SettingsReceiverKind::Setting => Ok(PROPERTIES.iter().map(|&name| name.into()).collect()),
    })
}

pub(crate) fn name_is_method(runtime: &RuntimeContext, name: &str) -> bool {
    let _scope = crate::context::RuntimeContextGuard::enter(runtime.clone());
    class_registry::lookup_method(&GROUP.owned(), &name.into()).is_some()
}
