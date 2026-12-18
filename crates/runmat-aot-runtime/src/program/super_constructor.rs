//! Select the linked product's exact superclass body for one native frame.

use runmat_execution::FunctionBindingOrigin;
use runmat_runtime::context::{RetainedClassDeclaration, RetainedConstructorDeclaration};
use runmat_types::{ClassMethodRole, FunctionId};

use super::native_error;

pub(super) fn bind_selected(
    executor: &runmat_native_executor::NativeExecutor,
    function: FunctionId,
    runtime: runmat_runtime::context::RuntimeContext,
) -> Result<runmat_runtime::context::RuntimeContext, Box<runmat_runtime::RuntimeError>> {
    let metadata = executor
        .function_metadata(function)
        .ok_or_else(|| native_error("selected superclass caller is absent from Native IR"))?;
    if !metadata.super_constructor_calls().is_empty()
        && metadata
            .class_method_owner
            .as_ref()
            .is_none_or(|owner| owner.role != ClassMethodRole::Constructor || owner.is_static)
    {
        return Err(Box::new(native_error(
            "standalone superclass call lacks a typed constructor owner",
        )));
    }
    let runtime =
        runtime.with_constructor_receiver_for_method(metadata.class_method_owner.as_ref())?;
    let caller_origin =
        FunctionBindingOrigin::from_revision(executor.program_revision(), metadata.portable_id)
            .map_err(native_error)?;
    let Some(owner) = metadata
        .class_method_owner
        .as_ref()
        .filter(|owner| owner.role == ClassMethodRole::Constructor && !owner.is_static)
    else {
        return Ok(runtime.with_retained_super_caller_origin(caller_origin));
    };
    let declaration = executor
        .class_declarations()
        .iter()
        .find(|declaration| declaration.class == owner.declaring_class)
        .ok_or_else(|| native_error("native constructor has no immutable class declaration"))?;
    if declaration.direct_superclasses.is_empty() {
        return Ok(runtime.with_retained_super_caller_origin(caller_origin));
    }
    let caller = admitted_declaration(declaration)?;
    let bindings = declaration
        .direct_superclasses
        .iter()
        .map(|parent| bind_parent(executor, &runtime, &caller, parent, caller_origin))
        .collect::<Result<Vec<_>, _>>()?;
    runtime
        .with_retained_super_constructors(bindings, caller_origin)
        .map_err(Box::new)
}

fn bind_parent(
    executor: &runmat_native_executor::NativeExecutor,
    runtime: &runmat_runtime::context::RuntimeContext,
    caller: &RetainedClassDeclaration,
    parent: &runmat_types::ClassIdentity,
    caller_origin: FunctionBindingOrigin,
) -> Result<
    runmat_runtime::context::RetainedSuperConstructorBinding,
    Box<runmat_runtime::RuntimeError>,
> {
    use runmat_runtime::context::RetainedSuperConstructorBinding;

    let Some(linked) = executor
        .class_declarations()
        .iter()
        .find(|candidate| &candidate.class == parent)
    else {
        if !runmat_runtime::class_registry::has_intrinsic_implicit_constructor(parent) {
            return Err(Box::new(native_error(
                "custom superclass is absent from the linked product",
            )));
        }
        return RetainedSuperConstructorBinding::from_admitted_intrinsic(
            caller,
            parent,
            caller_origin,
        )
        .map_err(Box::new);
    };
    let declaration = admitted_declaration(linked)?;
    let Some(target) = &linked.constructor else {
        return RetainedSuperConstructorBinding::from_admitted_linked_implicit(
            caller,
            &declaration,
            caller_origin,
        )
        .map_err(Box::new);
    };
    let metadata = executor
        .function_metadata(target.function)
        .ok_or_else(|| native_error("linked superclass constructor is absent from Native IR"))?;
    let owner = metadata
        .class_method_owner
        .as_ref()
        .ok_or_else(|| native_error("linked superclass constructor lacks a typed owner"))?;
    let target_origin =
        FunctionBindingOrigin::from_revision(executor.program_revision(), metadata.portable_id)
            .map_err(native_error)?;
    let binding = runmat_runtime::user_functions::resolve_binding_origin_binding_from_runtime(
        runtime,
        target_origin,
    )
    .filter(|binding| binding.function == target.function.0)
    .ok_or_else(|| native_error("linked superclass constructor has no exact issued binding"))?;
    RetainedSuperConstructorBinding::from_admitted_definition(
        caller,
        &declaration,
        caller_origin,
        target_origin,
        owner.clone(),
        binding,
    )
    .map_err(Box::new)
}
fn admitted_declaration(
    class: &runmat_native_codegen::NativeClassDeclaration,
) -> Result<RetainedClassDeclaration, Box<runmat_runtime::RuntimeError>> {
    let constructor = class
        .constructor
        .as_ref()
        .map(
            |constructor| -> Result<_, Box<runmat_runtime::RuntimeError>> {
                let method = class
                    .methods
                    .iter()
                    .find(|method| method.function == constructor.function)
                    .ok_or_else(|| native_error("linked constructor has no declared method"))?;
                Ok(RetainedConstructorDeclaration {
                    name: method.name.clone(),
                    is_static: method.is_static,
                    is_abstract: method.attributes.is_abstract,
                    access: method.attributes.access.clone(),
                })
            },
        )
        .transpose()?;
    Ok(RetainedClassDeclaration {
        class: class.class.clone(),
        direct_superclasses: class.direct_superclasses.clone(),
        constructor,
    })
}
