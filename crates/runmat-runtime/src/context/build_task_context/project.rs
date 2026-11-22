//! Project projections from the exact selected BuildFile or standalone root.

use super::{object_array, ClassRegistration, RuntimeClass, RuntimeContext, Value};
use crate::{class_registry::RuntimeMethod, execution::RootedValue, BuiltinResult};
use runmat_types::{standard, MemberAccess, MemberName, MethodName};
use std::collections::HashMap;

pub(super) use runmat_types::standard::MATLAB_PROJECT as PROJECT;
static REGISTRATION: ClassRegistration = ClassRegistration::new(PROJECT);

fn issue_class(runtime: &RuntimeContext) -> bool {
    use crate::class_registry::{
        get_class, issue_builtin_class_in_context, register_builtin_class,
    };
    let class = PROJECT.owned();
    if get_class(&class).is_some() && issue_builtin_class_in_context(runtime, &class).is_none() {
        return false;
    }
    REGISTRATION.ensure(|| {
        register_builtin_class(
            PROJECT,
            RuntimeClass {
                name: PROJECT.owned(),
                display: None,
                parent: Some(standard::HANDLE.owned()),
                properties: ["Name", "RootFolder", "ReadOnly"]
                    .into_iter()
                    .map(|name| {
                        let name = MemberName(name.to_owned());
                        (
                            name.clone(),
                            crate::class_registry::RuntimeProperty {
                                name,
                                display: None,
                                is_static: false,
                                is_constant: false,
                                is_dependent: false,
                                get_access: MemberAccess::Public,
                                set_access: MemberAccess::Private,
                                default_value: None,
                            },
                        )
                    })
                    .collect(),
                events: Default::default(),
                methods: project_methods(),
            },
        );
    });
    issue_builtin_class_in_context(runtime, &class).is_some()
}

fn project_methods() -> HashMap<MethodName, RuntimeMethod> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let name = MethodName::from("isLoaded");
        let method = RuntimeMethod {
            display: None,
            name: name.clone(),
            role: runmat_types::ClassMethodRole::Ordinary,
            is_static: false,
            is_abstract: false,
            is_sealed: true,
            access: MemberAccess::Public,
            function_name: "matlab.project.Project.isLoaded".into(),
            implicit_class_argument: None,
        };
        [(name, method)].into()
    }
    #[cfg(target_arch = "wasm32")]
    Default::default()
}

pub(super) fn empty(runtime: &RuntimeContext) -> BuiltinResult<Option<RootedValue>> {
    if !issue_class(runtime) {
        return Ok(None);
    }
    object_array::ObjectArrayConstruction::new(
        Some(runtime),
        object_array::Class::Name(PROJECT.display_name()),
        0,
        &[0, 0],
        std::iter::empty(),
        true,
    )?
    .finish()
    .map(Some)
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn inspected(
    runtime: &RuntimeContext,
    inspection: &crate::context::SelectedMatlabProject,
) -> BuiltinResult<RootedValue> {
    if !issue_class(runtime) {
        return Err(crate::context::matlab_project::unavailable(
            "the selected source class conflicts with the Project inspection",
        ));
    }
    RootedValue::in_context(inspection.issue_explicit_receiver(runtime)?, runtime)
}

/// Preserve exactly the original absent, unavailable or issued projection.
pub(super) fn same_projection(original: Option<&Value>, edited: Option<&Value>) -> bool {
    match (original, edited) {
        (None, None) => true,
        (Some(Value::ObjectArray(original)), Some(Value::ObjectArray(edited))) => {
            original.class_name().is(PROJECT)
                && edited.class_name().is(PROJECT)
                && original.is_empty()
                && edited.is_empty()
                && original.shape() == edited.shape()
        }
        (Some(Value::HandleObject(original)), Some(Value::HandleObject(edited))) => {
            original.class_name == PROJECT
                && edited.class_name == PROJECT
                && original.valid
                && edited.valid
                && original.target == edited.target
        }
        _ => false,
    }
}
