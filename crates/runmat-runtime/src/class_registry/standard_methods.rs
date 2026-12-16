//! Executable projection of immutable standard-class method declarations.
//!
//! Fixed value classes carry their methods into each Runtime session.

use std::collections::HashMap;

use runmat_types::{standard, CallableIdentity, MemberAccess, MethodName, StaticClassIdentity};
use runmat_value::Value;

use super::{
    register_builtin_class, ClassRegistration, RegisteredRuntimeClass, RuntimeClass, RuntimeMethod,
    RuntimeProperty,
};

pub(super) const BOOTSTRAPPED_VALUE_CLASSES: [StaticClassIdentity; 4] = [
    standard::DATETIME,
    standard::MATLAB_RELEASE,
    standard::DURATION,
    standard::CALENDAR_DURATION,
];
static DATETIME_REGISTRATION: ClassRegistration = ClassRegistration::new(standard::DATETIME);
static RELEASE_REGISTRATION: ClassRegistration = ClassRegistration::new(standard::MATLAB_RELEASE);

pub(super) fn bootstrapped_value_definitions() -> [RuntimeClass; 4] {
    [
        datetime_definition(),
        matlab_release_definition(),
        elapsed_time_definition(
            standard::DURATION,
            [(
                "Format",
                Value::string(crate::builtins::duration::DEFAULT_DURATION_FORMAT),
            )],
        ),
        elapsed_time_definition(
            standard::CALENDAR_DURATION,
            [
                (runmat_builtins::CALENDAR_MONTHS_PROPERTY, Value::Num(0.0)),
                (runmat_builtins::CALENDAR_DAYS_PROPERTY, Value::Num(0.0)),
            ],
        ),
    ]
}

pub(crate) fn standard_release_object_revisions(
    runtime: &crate::context::RuntimeContext,
) -> Option<[u64; 2]> {
    Some([
        DATETIME_REGISTRATION.current_builtin_revision_in_context(runtime)?,
        RELEASE_REGISTRATION.current_builtin_revision_in_context(runtime)?,
    ])
}

/// Select a field from a fixed builtin layout without cloning a class name,
/// building a traversal set, or importing any same-named source declaration.
/// The caller only supplies a layout carried by the actual object generation.
pub(crate) fn with_bootstrapped_value_property<T>(
    context: Option<&crate::context::RuntimeContext>,
    layout: runmat_value::BootstrappedValueClass,
    field: &str,
    select: impl FnOnce(Option<&RuntimeProperty>) -> T,
) -> Result<T, crate::RuntimeError> {
    with_bootstrapped_value_class(context, layout, |class| select(class.properties.get(field)))
}

pub(crate) fn validate_bootstrapped_value_receiver(
    context: Option<&crate::context::RuntimeContext>,
    receiver: &Value,
) -> Result<Option<runmat_value::BootstrappedValueClass>, crate::RuntimeError> {
    let Value::Object(object) = receiver else {
        return Ok(None);
    };
    let Some(layout) = object.bootstrapped_value_class() else {
        return Ok(None);
    };
    with_bootstrapped_value_class(context, layout, |_| Some(layout))
}

fn with_bootstrapped_value_class<T>(
    context: Option<&crate::context::RuntimeContext>,
    layout: runmat_value::BootstrappedValueClass,
    select: impl FnOnce(&RegisteredRuntimeClass) -> T,
) -> Result<T, crate::RuntimeError> {
    let identity = layout.identity();
    let name = identity.display_name();
    let ambient = context
        .is_none()
        .then(crate::context::legacy::active)
        .flatten();
    let runtime = context.or(ambient.as_ref());
    let select_in = |state: &super::RuntimeClassState| {
        if !state.registrations.contains(&identity) || !state.builtin_issuances.contains_key(name) {
            return None;
        }
        state.classes.get(name).map(select)
    };
    let selected = match runtime {
        Some(runtime)
            if runtime
                .selected_class_projection()
                .is_some_and(|projection| projection.classes.contains_key(name)) =>
        {
            None
        }
        Some(runtime) => select_in(&runtime.state().classes.borrow()),
        None => super::FALLBACK_STATE.with(|state| select_in(&state.borrow())),
    };
    if let Some(selected) = selected {
        return Ok(selected);
    }
    use crate::context::host_allocation::{host_allocation_runtime_error, HostAllocationError};
    Err(host_allocation_runtime_error(
        context,
        "RunMat:Object:StaleBuiltinClass",
        "the builtin object class is no longer available in this session",
        HostAllocationError::StaleAuthority,
    ))
}

/// Both the constructor and MAT restoration issue the same datetime class in
/// the selected session. Restoration need not construct a throwaway value.
pub(crate) fn ensure_datetime_registered() {
    DATETIME_REGISTRATION
        .ensure(|| register_builtin_class(standard::DATETIME, datetime_definition()));
}

pub(crate) fn ensure_matlab_release_registered() {
    RELEASE_REGISTRATION.ensure(|| {
        register_builtin_class(standard::MATLAB_RELEASE, matlab_release_definition());
    });
}

fn elapsed_time_definition(
    class: StaticClassIdentity,
    defaults: impl IntoIterator<Item = (&'static str, Value)>,
) -> RuntimeClass {
    let properties = defaults
        .into_iter()
        .map(|(name, value)| {
            (
                name.into(),
                RuntimeProperty {
                    display: None,
                    name: name.into(),
                    is_static: false,
                    is_constant: false,
                    is_dependent: false,
                    get_access: MemberAccess::Public,
                    set_access: MemberAccess::Public,
                    default_value: Some(value),
                },
            )
        })
        .collect();
    RuntimeClass {
        display: None,
        events: Default::default(),
        name: class.into(),
        parent: None,
        properties,
        methods: standard_runtime_methods(class),
    }
}

fn datetime_definition() -> RuntimeClass {
    let properties = [
        (
            "Format",
            standard::DATETIME_DEFAULT_FORMAT,
            MemberAccess::Public,
        ),
        (
            standard::DATETIME_TIME_ZONE_PROPERTY,
            "",
            MemberAccess::Private,
        ),
    ]
    .into_iter()
    .map(|(name, default, set_access)| {
        (
            name.into(),
            RuntimeProperty {
                display: None,
                name: name.into(),
                is_static: false,
                is_constant: false,
                is_dependent: false,
                get_access: MemberAccess::Public,
                set_access,
                default_value: Some(Value::string(default)),
            },
        )
    })
    .collect();
    RuntimeClass {
        display: None,
        events: Default::default(),
        name: standard::DATETIME.into(),
        parent: None,
        properties,
        methods: standard_runtime_methods(standard::DATETIME),
    }
}

fn matlab_release_definition() -> RuntimeClass {
    let properties = standard::MATLAB_RELEASE_MEMBERS
        .into_iter()
        .map(|name| {
            (
                name.into(),
                RuntimeProperty {
                    display: None,
                    name: name.into(),
                    is_static: false,
                    is_constant: false,
                    is_dependent: false,
                    get_access: MemberAccess::Public,
                    set_access: MemberAccess::Private,
                    default_value: None,
                },
            )
        })
        .collect();
    RuntimeClass {
        display: None,
        name: standard::MATLAB_RELEASE.into(),
        parent: None,
        properties,
        methods: Default::default(),
        events: Default::default(),
    }
}

pub(crate) fn standard_runtime_methods(
    class: StaticClassIdentity,
) -> HashMap<MethodName, RuntimeMethod> {
    runmat_builtins::standard_class_declaration(&class.owned())
        .expect("registered standard class has an immutable declaration")
        .methods
        .into_iter()
        .map(|method| {
            let display = Some(method.display_attributes());
            let function_name = match method.callable {
                CallableIdentity::Builtin(id) => id.0,
                CallableIdentity::ExternalName(name) => name
                    .display_name()
                    .expect("standard class method has a qualified callable identity"),
                identity => panic!(
                    "standard class {class} method '{}' has unsupported callable identity {identity:?}",
                    method.name
                ),
            };
            let name = method.name;
            (
                name.clone(),
                RuntimeMethod {
                    display,
                    name,
                    is_static: method.is_static,
                    is_abstract: method.attributes.is_abstract,
                    is_sealed: method.attributes.is_sealed,
                    access: method.attributes.access.clone(),
                    function_name,
                    implicit_class_argument: method.implicit_class_argument,
                    role: runmat_types::ClassMethodRole::Ordinary,
                },
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_types::standard;

    #[test]
    fn standard_runtime_methods_preserve_canonical_members_and_callables() {
        for class in [
            standard::GPU_ARRAY,
            standard::PATTERN,
            standard::DURATION,
            standard::DATETIME,
            standard::CALENDAR_DURATION,
            standard::DL_ARRAY,
            standard::BUILD_FILE_COLLECTION,
        ] {
            let declaration = runmat_builtins::standard_class_declaration(&class.owned()).unwrap();
            let methods = standard_runtime_methods(class);
            assert_eq!(methods.len(), declaration.methods.len());
            for declared in declaration.methods {
                let actual = &methods[&declared.name];
                assert_eq!(actual.name, declared.name);
                assert_eq!(actual.is_static, declared.is_static);
                assert_eq!(actual.is_abstract, declared.attributes.is_abstract);
                assert_eq!(actual.is_sealed, declared.attributes.is_sealed);
                assert_eq!(actual.access, declared.attributes.access);
                assert_eq!(actual.display, Some(declared.display_attributes()));
                assert_eq!(
                    actual.implicit_class_argument,
                    declared.implicit_class_argument
                );
                assert_eq!(
                    actual.function_name,
                    declared.callable.display_name().unwrap()
                );
            }
        }
    }
}
