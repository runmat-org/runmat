use super::*;
use crate::class_registry::{RuntimeClass, RuntimeMethod};
use futures::executor::block_on;
use runmat_types::{ClassIdentity, ClassMethodRole, MemberAccess};
use runmat_value::{ObjectInstance, Value};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

#[test]
fn original_prototype_methods_preserve_arguments_and_do_not_replay_errors() {
    runmat_gc::gc_test_context(|| {
        let runtime = RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let setup = runtime.enter();
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = calls.clone();
        let original_scope = runtime.execution().scope_id();
        let _resolver =
            crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
                match name {
                    "PrototypeCreation.instance" => Some(1),
                    "PrototypeCreation.static" => Some(2),
                    "PrototypeCreation.error" => Some(3),
                    _ => None,
                }
            })))
            .unwrap();
        let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
            move |function, arguments, requested| {
                observed.fetch_add(1, Ordering::SeqCst);
                assert_eq!(
                    crate::context::legacy::active()
                        .unwrap()
                        .execution()
                        .scope_id(),
                    original_scope,
                );
                assert_eq!(requested, 1);
                assert_eq!(arguments.len(), if function == 2 { 2 } else { 3 });
                let offset = usize::from(function != 2);
                assert_eq!(arguments[offset], Value::Num(2.0));
                assert_eq!(arguments[offset + 1], Value::Num(3.0));
                if offset == 1 {
                    assert!(matches!(arguments[0], Value::Object(_)));
                }
                Box::pin(async move {
                    if function == 3 {
                        return Err(crate::runtime_error::semantic_error(
                            "PrototypeCreationOrigin",
                            "original creation error",
                        ));
                    }
                    crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(
                        function as f64,
                    ))
                })
            },
        )))
        .unwrap();
        let mut inputs = Vec::new();
        for (class, instance) in [
            ("PrototypeCreationBoth", Some("PrototypeCreation.instance")),
            ("PrototypeCreationStatic", None),
            ("PrototypeCreationError", Some("PrototypeCreation.error")),
        ] {
            let class = ClassIdentity::from(class);
            let mut methods = std::collections::HashMap::new();
            for (name, is_static, function) in
                std::iter::once((ZEROS, true, "PrototypeCreation.static"))
                    .chain(instance.map(|function| (ZEROS_LIKE, false, function)))
            {
                methods.insert(
                    name.owned(),
                    RuntimeMethod {
                        display: None,
                        name: name.owned(),
                        is_static,
                        is_abstract: false,
                        is_sealed: false,
                        access: MemberAccess::Public,
                        function_name: function.into(),
                        implicit_class_argument: None,
                        role: ClassMethodRole::Ordinary,
                    },
                );
            }
            crate::class_registry::register_class(RuntimeClass {
                display: None,
                name: class.clone(),
                parent: None,
                properties: Default::default(),
                events: Default::default(),
                methods,
            });
            inputs.push(
                BuiltinArguments::from_borrowed(
                    &[
                        Value::Num(2.0),
                        Value::Num(3.0),
                        Value::from("like"),
                        Value::Object(ObjectInstance::new(class)),
                    ],
                    Some(&runtime),
                )
                .unwrap(),
            );
        }
        drop(setup);
        let foreign = RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let _foreign = foreign.enter();
        for (index, arguments) in inputs.into_iter().enumerate() {
            let result = block_on(super::super::zeros_dispatch(
                Some(runtime.clone()),
                arguments,
            ));
            if index == 2 {
                assert_eq!(
                    result.unwrap_err().identifier(),
                    Some("RunMat:PrototypeCreationOrigin")
                );
            } else {
                assert_eq!(
                    result.unwrap().value().as_slice(),
                    &[Value::Num((index + 1) as f64)],
                );
            }
            assert_eq!(calls.load(Ordering::SeqCst), index + 1);
            assert_eq!(
                crate::context::legacy::active()
                    .unwrap()
                    .execution()
                    .scope_id(),
                foreign.execution().scope_id()
            );
        }
    });
}
