//! Scalar on/off enumeration and conversion to logical conditions.
use crate::{context::RuntimeContext, execution::RootedValue, BuiltinResult};
use runmat_types::standard::{ON_OFF_MEMBERS, ON_OFF_SWITCH};
use runmat_value::Value;

pub(crate) fn ensure() {
    static REG: crate::class_registry::ClassRegistration =
        crate::class_registry::ClassRegistration::new(ON_OFF_SWITCH);
    REG.ensure(|| crate::class_registry::register_enumeration(ON_OFF_SWITCH, ON_OFF_MEMBERS));
}
pub(crate) fn state(value: &Value) -> Option<bool> {
    let Value::Object(obj) = value else {
        return None;
    };
    if !obj.class_name().is(ON_OFF_SWITCH) || obj.selected_class().is_some() {
        return None;
    }
    match crate::object::resolve::enumeration_member_name(obj)? {
        "on" => Some(true),
        "off" => Some(false),
        _ => None,
    }
}
pub(crate) fn logical(value: Value) -> Value {
    state(&value).map(Value::Bool).unwrap_or(value)
}
pub(crate) fn member(runtime: Option<&RuntimeContext>, flag: bool) -> BuiltinResult<RootedValue> {
    ensure();
    crate::object::resolve::enumeration_value_in(
        runtime,
        &ON_OFF_SWITCH.owned(),
        ON_OFF_MEMBERS[usize::from(flag)],
    )
}
#[runmat_macros::runtime_builtin(
    name = "matlab.lang.OnOffSwitchState",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::switch_state"
)]
pub(crate) async fn switch_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    let desc = runmat_builtins::ON_OFF_CATALOG_ENTRY.descriptor;
    crate::output_count::validate_fixed_outputs(
        desc,
        &desc.errors[1],
        "matlab.lang.OnOffSwitchState",
    )?;
    let flag = state(&value)
        .or_else(|| {
            if let Some(text) =
                crate::builtins::common::validation::value_text_scalar_string(&value)
            {
                return match text.as_str() {
                    "on" => Some(true),
                    "off" => Some(false),
                    _ => None,
                };
            }
            match crate::builtins::common::tensor::scalar_f64_from_host_value(&value).ok()?? {
                1.0 => Some(true),
                0.0 => Some(false),
                _ => None,
            }
        })
        .ok_or_else(|| {
            crate::build_runtime_error(desc.errors[0].message)
                .with_identifier("RunMat:OnOffSwitchState:InvalidInput")
                .build()
        })?;
    member(runtime.as_ref(), flag)
}
