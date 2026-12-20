use std::{rc::Rc, sync::Arc};

use runmat_execution::Digest;
use runmat_types::{MethodName, ProgramFunctionId};
use runmat_value::{FunctionDefinitionOwner, LocalExport};

use super::*;
use crate::execution::RuntimeExecutionService;

fn origin(function: u32) -> FunctionBindingOrigin {
    FunctionBindingOrigin {
        program: Digest::sha256("retained-super-product"),
        function: ProgramFunctionId(function),
    }
}

fn binding(
    runtime: &super::super::RuntimeContext,
    target_origin: FunctionBindingOrigin,
) -> RetainedSuperConstructorBinding {
    let definition = Arc::new(FunctionDefinitionOwner::default());
    let base = ClassIdentity::new("Base").expect("base");
    RetainedSuperConstructorBinding::from_admitted_definition(
        &RetainedClassDeclaration {
            class: ClassIdentity::new("Derived").expect("derived"),
            direct_superclasses: vec![base.clone()],
            constructor: None,
        },
        &RetainedClassDeclaration {
            class: base.clone(),
            direct_superclasses: Vec::new(),
            constructor: Some(RetainedConstructorDeclaration {
                name: MethodName::from("Base"),
                is_static: false,
                is_abstract: false,
                access: MemberAccess::Protected,
            }),
        },
        origin(1),
        target_origin,
        ClassMethodOwner {
            declaring_class: base,
            method: MethodName::from("Base"),
            is_static: false,
            role: ClassMethodRole::Constructor,
        },
        BoundFunctionBinding::local(
            2,
            runtime.session_lease(),
            FunctionDefinitionOwner::issue(&definition, 2),
            Vec::new(),
            LocalExport::Exact(origin(2)),
        ),
    )
    .expect("paired immutable declaration")
}

#[test]
fn exact_local_origin_and_caller_are_required() {
    let runtime = super::super::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    assert!(runtime
        .clone()
        .with_retained_super_constructors(vec![binding(&runtime, origin(3))], origin(1))
        .is_err());
    let target = binding(&runtime, origin(2));
    let selected = runtime
        .with_retained_super_constructors(vec![target], origin(1))
        .expect("exact local definition");
    let base = ClassIdentity::new("Base").expect("base");
    let derived = ClassIdentity::new("Derived").expect("derived");
    assert!(matches!(
        selected
            .retained_super_constructor(&derived, &base)
            .expect("selected caller")
            .expect("retained target")
            .target,
        RetainedSuperConstructorTarget::Bound {
            access: MemberAccess::Protected,
            ..
        }
    ));
    assert!(selected
        .with_retained_super_caller_origin(origin(9))
        .retained_super_constructor(&derived, &base)
        .is_err());
}

#[test]
fn separately_admitted_parent_uses_its_exact_local_definition() {
    let runtime = super::super::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let base = ClassIdentity::new("Base").expect("base");
    let derived = ClassIdentity::new("Derived").expect("derived");
    let target_origin = FunctionBindingOrigin {
        program: Digest::sha256("separately-admitted-base"),
        function: ProgramFunctionId(2),
    };
    let definition = Arc::new(FunctionDefinitionOwner::default());
    let binding = RetainedSuperConstructorBinding::from_admitted_definition(
        &RetainedClassDeclaration {
            class: derived.clone(),
            direct_superclasses: vec![base.clone()],
            constructor: None,
        },
        &RetainedClassDeclaration {
            class: base.clone(),
            direct_superclasses: Vec::new(),
            constructor: Some(RetainedConstructorDeclaration {
                name: MethodName::from("Base"),
                is_static: false,
                is_abstract: false,
                access: MemberAccess::Protected,
            }),
        },
        origin(1),
        target_origin,
        ClassMethodOwner {
            declaring_class: base.clone(),
            method: MethodName::from("Base"),
            is_static: false,
            role: ClassMethodRole::Constructor,
        },
        BoundFunctionBinding::local(
            2,
            runtime.session_lease(),
            FunctionDefinitionOwner::issue(&definition, 2),
            Vec::new(),
            LocalExport::Exact(target_origin),
        ),
    )
    .expect("paired declarations and exact external origin");
    let selected = runtime
        .with_retained_super_constructors(vec![binding], origin(1))
        .expect("exact selected dependency may cross product origins");
    let target = selected
        .retained_super_constructor(&derived, &base)
        .expect("caller selection")
        .expect("retained parent");
    assert!(matches!(
        &target.target,
        RetainedSuperConstructorTarget::Bound { origin, .. } if *origin == target_origin
    ));
}

#[test]
fn forged_parent_or_method_fails_before_binding_installation() {
    let base = ClassIdentity::new("Base").expect("base");
    let unrelated = ClassIdentity::new("Other").expect("other");
    let caller = RetainedClassDeclaration {
        class: ClassIdentity::new("Derived").expect("derived"),
        direct_superclasses: vec![unrelated],
        constructor: None,
    };
    let target = RetainedClassDeclaration {
        class: base.clone(),
        direct_superclasses: Vec::new(),
        constructor: Some(RetainedConstructorDeclaration {
            name: MethodName::from("Base"),
            is_static: false,
            is_abstract: false,
            access: MemberAccess::Protected,
        }),
    };
    let owner = ClassMethodOwner {
        declaring_class: base.clone(),
        method: MethodName::from("Base"),
        is_static: false,
        role: ClassMethodRole::Constructor,
    };
    let binding = BoundFunctionBinding::portable(2, origin(2));
    assert!(RetainedSuperConstructorBinding::from_admitted_definition(
        &caller,
        &target,
        origin(1),
        origin(2),
        owner.clone(),
        binding.clone(),
    )
    .is_err());
    let caller = RetainedClassDeclaration {
        direct_superclasses: vec![base],
        ..caller
    };
    let wrong_owner = ClassMethodOwner {
        method: MethodName::from("other"),
        ..owner
    };
    assert!(RetainedSuperConstructorBinding::from_admitted_definition(
        &caller,
        &target,
        origin(1),
        origin(2),
        wrong_owner,
        binding,
    )
    .is_err());
}

#[test]
fn linked_implicit_parent_keeps_original_receiver_without_name_lookup() {
    let base = ClassIdentity::new("ImplicitBase").expect("base");
    let another = ClassIdentity::new("OtherImplicitBase").expect("second parent");
    let derived = ClassIdentity::new("ImplicitDerived").expect("derived");
    let caller = RetainedClassDeclaration {
        class: derived.clone(),
        direct_superclasses: vec![base.clone(), another.clone()],
        constructor: None,
    };
    let parent = RetainedClassDeclaration {
        class: base.clone(),
        direct_superclasses: Vec::new(),
        constructor: None,
    };
    let other_parent = RetainedClassDeclaration {
        class: another.clone(),
        direct_superclasses: Vec::new(),
        constructor: None,
    };
    assert!(
        RetainedSuperConstructorBinding::from_admitted_intrinsic(
            &caller,
            &runmat_types::standard::HANDLE.owned(),
            origin(1),
        )
        .is_err(),
        "intrinsic classes cannot bypass the exact direct-parent edge"
    );
    let bindings = [&parent, &other_parent]
        .into_iter()
        .map(|target| {
            RetainedSuperConstructorBinding::from_admitted_linked_implicit(
                &caller,
                target,
                origin(1),
            )
            .expect("implicitly constructed direct parent")
        })
        .collect();
    let runtime = super::super::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
        .with_retained_super_constructors(bindings, origin(1))
        .expect("selected context");
    let original = runmat_value::Value::Object(runmat_value::ObjectInstance::new(derived.clone()));
    let _scope = runtime.enter();
    for superclass in [base, another] {
        let result = futures::executor::block_on(crate::with_constructor_receiver(
            original.clone(),
            crate::call_super_constructor(&runtime, derived.clone(), superclass, Vec::new()),
        ))
        .expect("implicit super call");
        assert_eq!(result.value(), &original);
    }
}

#[test]
fn superclass_body_intent_is_exact_and_consumed_before_child_dispatch() {
    let runtime = super::super::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let owner = ClassMethodOwner {
        declaring_class: ClassIdentity::new("Base").expect("class"),
        method: MethodName::from("Base"),
        is_static: false,
        role: ClassMethodRole::Constructor,
    };
    let binding = crate::user_functions::test_support::exact_local_binding(&runtime, 2);
    let selected = runtime.with_retained_super_body(owner.clone(), binding.clone());
    assert!(selected
        .clone()
        .take_retained_super_body_for(&runmat_value::BoundFunctionBinding::unavailable(2))
        .is_err());
    let (child, actual_owner) = selected
        .take_retained_super_body_for(&binding)
        .expect("exact selected definition");
    assert_eq!(actual_owner, Some(owner));
    assert_eq!(
        child
            .take_retained_super_body_for(&binding)
            .expect("intent consumed")
            .1,
        None
    );
}
