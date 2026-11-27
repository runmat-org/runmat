//! Live settings operations over the selected application's real authority.
use crate::call::BuiltinArguments;
use crate::context::settings::language;
use crate::context::{
    CustomSettingsMutation, RuntimeContext, SettingsReceiver, SettingsReceiverKind,
};
use crate::execution::RootedValue;
use crate::BuiltinResult;
use runmat_macros::runtime_builtin;
use runmat_value::Value;

#[cfg(test)]
mod tests;

fn error(message: &str) -> crate::RuntimeError {
    let mut error = crate::build_runtime_error(message)
        .with_builtin("settings")
        .build();
    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
    error
}
fn invocation(
    runtime: Option<RuntimeContext>,
    args: &BuiltinArguments,
    min: usize,
    max: usize,
    outputs: usize,
) -> BuiltinResult<RuntimeContext> {
    let runtime = runtime.ok_or_else(|| error("settings: runtime context is required"))?;
    crate::context::host_allocation::require_unbounded_workspace(
        Some(&runtime),
        "settings",
        "hierarchical settings require an unrestricted workspace",
    )?;
    if args.len() < min || args.len() > max {
        return Err(error("settings: incorrect number of arguments"));
    }
    if crate::output_count::current_output_count_in(Some(&runtime))
        .is_some_and(|count| count > outputs)
    {
        return Err(error("settings: too many output arguments"));
    }
    Ok(runtime)
}
fn text(value: &Value) -> BuiltinResult<String> {
    crate::builtins::common::validation::value_text_scalar_string(value).ok_or_else(|| {
        error("settings: a name must be a nonmissing string scalar or character row vector")
    })
}
fn logical(value: &Value) -> BuiltinResult<bool> {
    match value {
        Value::Bool(value) => Ok(*value),
        Value::LogicalArray(value) if value.data.len() == 1 => Ok(value.data[0] != 0),
        _ => Err(error(
            "settings: Hidden and ReadOnly must be logical scalars",
        )),
    }
}
fn empty(runtime: &RuntimeContext) -> BuiltinResult<RootedValue> {
    RootedValue::in_optional_context(Value::output_list(Vec::new()), Some(runtime))
}
fn boolean(runtime: &RuntimeContext, value: bool) -> BuiltinResult<RootedValue> {
    RootedValue::in_optional_context(Value::Bool(value), Some(runtime))
}

#[runtime_builtin(
    name = "settings",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::settings"
)]
pub(crate) async fn settings_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = invocation(runtime, &args, 0, 0, 1)?;
    let receiver = SettingsReceiver::root(&runtime)
        .await
        .map_err(language::service_error)?;
    language::publish(&runtime, receiver)
}

async fn add(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
    setting: bool,
) -> BuiltinResult<RootedValue> {
    let runtime = invocation(runtime, &args, 2, usize::MAX, 1)?;
    if !args.len().is_multiple_of(2) {
        return Err(error("settings: options require name-value pairs"));
    }
    let receiver = language::required(&runtime, &args[0], SettingsReceiverKind::Group)?;
    let name = text(&args[1])?;
    if language::name_is_method(&runtime, &name) {
        return Err(error("settings: a child name cannot shadow a group method"));
    }
    let mut hidden = false;
    let mut read_only = false;
    let mut personal_value = None;
    let mut validator = None;
    let mut seen = [false; 4];
    for index in (2..args.len()).step_by(2) {
        let keyword = &args[index];
        let value = &args[index + 1];
        let eq = |name| {
            crate::builtins::common::arg_tokens::scalar_keyword_eq(keyword, name, "settings")
        };
        let slot = if eq("Hidden")? {
            0
        } else if setting && eq("ReadOnly")? {
            1
        } else if setting && eq("PersonalValue")? {
            2
        } else if eq("ValidationFcn")? {
            3
        } else {
            return Err(error("settings: unknown option"));
        };
        if seen[slot] {
            return Err(error("settings: duplicate option"));
        }
        seen[slot] = true;
        match slot {
            0 => hidden = logical(value)?,
            1 => read_only = logical(value)?,
            2 => personal_value = Some(value.clone()),
            _ => {
                validator = Some(
                    crate::context::settings::validation::SettingsValidator::prepare(
                        &runtime,
                        value.clone(),
                    )?,
                )
            }
        }
    }
    let parent = language::group_path(&receiver)?;
    if setting && parent.is_empty() {
        // R2026a "Create Custom Settings": adding settings directly to the
        // root settings group is not supported.
        return Err(error(
            "settings: adding settings directly to the root settings group is not supported",
        ));
    }
    let mutation = if setting {
        CustomSettingsMutation::AddSetting {
            parent,
            name,
            hidden,
            read_only,
            personal_value,
            validation_function: validator
                .as_ref()
                .map(|validator| validator.name().to_owned()),
        }
    } else {
        CustomSettingsMutation::AddGroup {
            parent,
            name,
            hidden,
            validation_function: validator
                .as_ref()
                .map(|validator| validator.name().to_owned()),
        }
    };
    let receipt = receiver
        .mutate_with_selected_validator(&runtime, mutation, validator)
        .await
        .map_err(language::service_error)?;
    let child = receiver
        .created_receiver(receipt)
        .map_err(language::service_error)?;
    // The commit already succeeded. Publication failure never requests replay.
    language::publish(&runtime, child).map_err(|mut error| {
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        error
    })
}
#[runtime_builtin(
    name = "addGroup",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::settings"
)]
pub(crate) async fn add_group_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    add(runtime, args, false).await
}
#[runtime_builtin(
    name = "addSetting",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::settings"
)]
pub(crate) async fn add_setting_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    add(runtime, args, true).await
}

async fn group_operation(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
    setting: bool,
    remove: bool,
) -> BuiltinResult<RootedValue> {
    let runtime = invocation(runtime, &args, 2, 2, usize::from(!remove))?;
    let receiver = language::required(&runtime, &args[0], SettingsReceiverKind::Group)?;
    let name = text(&args[1])?;
    if !remove {
        let result = if setting {
            receiver.has_setting(&runtime, &name).await
        } else {
            receiver.has_group(&runtime, &name).await
        };
        return boolean(&runtime, result.map_err(language::service_error)?);
    }
    let parent = language::group_path(&receiver)?;
    let mutation = if setting {
        CustomSettingsMutation::RemoveSetting { parent, name }
    } else {
        CustomSettingsMutation::RemoveGroup { parent, name }
    };
    receiver
        .mutate(&runtime, mutation)
        .await
        .map_err(language::service_error)?;
    empty(&runtime)
}
#[runtime_builtin(
    name = "removeGroup",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::settings"
)]
pub(crate) async fn remove_group_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    group_operation(runtime, args, false, true).await
}
#[runtime_builtin(
    name = "removeSetting",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::settings"
)]
pub(crate) async fn remove_setting_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    group_operation(runtime, args, true, true).await
}
#[runtime_builtin(
    name = "hasGroup",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::settings"
)]
pub(crate) async fn has_group_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    group_operation(runtime, args, false, false).await
}
#[runtime_builtin(
    name = "hasSetting",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::settings"
)]
pub(crate) async fn has_setting_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    group_operation(runtime, args, true, false).await
}

async fn setting_operation(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
    layer: &str,
    clear: bool,
) -> BuiltinResult<RootedValue> {
    let runtime = invocation(runtime, &args, 1, 1, usize::from(!clear))?;
    let receiver = language::required(&runtime, &args[0], SettingsReceiverKind::Setting)?;
    if !clear {
        let present = match layer {
            "active" => receiver
                .has_active_value(&runtime)
                .await
                .map_err(language::service_error)?,
            "temporary" => receiver
                .temporary(&runtime)
                .await
                .map_err(language::service_error)?
                .is_some(),
            "personal" => receiver
                .personal(&runtime)
                .await
                .map_err(language::service_error)?
                .is_some(),
            "installation" => receiver
                .installation(&runtime)
                .await
                .map_err(language::service_error)?
                .is_some(),
            // Custom settings cannot specify a factory value, and RunMat
            // publishes no product factory settings.
            _ => {
                receiver
                    .personal(&runtime)
                    .await
                    .map_err(language::service_error)?;
                false
            }
        };
        return boolean(&runtime, present);
    }
    match layer {
        "temporary" => receiver
            .clear_temporary(&runtime)
            .await
            .map_err(language::service_error)?,
        "personal" => {
            let (parent, name) = language::setting_path(&receiver)?;
            receiver
                .mutate(
                    &runtime,
                    CustomSettingsMutation::ClearPersonalValue { parent, name },
                )
                .await
                .map_err(language::service_error)?;
        }
        _ => receiver
            .clear_installation(&runtime)
            .await
            .map_err(language::service_error)?,
    }
    empty(&runtime)
}
#[runtime_builtin(
    name = "clearTemporaryValue",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::settings"
)]
pub(crate) async fn clear_temporary_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    setting_operation(runtime, args, "temporary", true).await
}
#[runtime_builtin(
    name = "clearPersonalValue",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::settings"
)]
pub(crate) async fn clear_personal_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    setting_operation(runtime, args, "personal", true).await
}
#[runtime_builtin(
    name = "clearInstallationValue",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::settings"
)]
pub(crate) async fn clear_installation_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    setting_operation(runtime, args, "installation", true).await
}
#[runtime_builtin(
    name = "hasTemporaryValue",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::settings"
)]
pub(crate) async fn has_temporary_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    setting_operation(runtime, args, "temporary", false).await
}
#[runtime_builtin(
    name = "hasPersonalValue",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::settings"
)]
pub(crate) async fn has_personal_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    setting_operation(runtime, args, "personal", false).await
}
#[runtime_builtin(
    name = "hasInstallationValue",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::settings"
)]
pub(crate) async fn has_installation_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    setting_operation(runtime, args, "installation", false).await
}
#[runtime_builtin(
    name = "hasFactoryValue",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::settings"
)]
pub(crate) async fn has_factory_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    setting_operation(runtime, args, "factory", false).await
}
#[runtime_builtin(
    name = "hasActiveValue",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::settings"
)]
pub(crate) async fn has_active_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    setting_operation(runtime, args, "active", false).await
}
