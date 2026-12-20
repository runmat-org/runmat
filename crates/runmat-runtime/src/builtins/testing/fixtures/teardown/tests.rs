use runmat_test::context::TestExecutionContext;
use runmat_test::descriptor::FixtureScope;
use runmat_test::identity::{RunId, TestId};
use runmat_test::lifecycle::{ExecutionPhase, FixtureScopeKey};
use runmat_test::protocol::ProtocolLimits;

use super::*;

#[test]
fn registers_portable_command_and_runtime_callback() {
    let guard = crate::testing::install_test_context(
        crate::testing::ActiveTestContext {
            execution: TestExecutionContext {
                run_id: RunId::derive("revision", "run"),
                test_id: TestId::derive(&runmat_test::identity::TestIdentityInput {
                    owner_identity: "owner",
                    relative_source_identity: "test.m",
                    semantic_scheme: "function",
                    semantic_item_path: "test",
                    parameter_identity: "",
                    fixture_identity: "",
                }),
                attempt: 1,
                random_seed: 7,
            },
            phase: ExecutionPhase::TestBody,
            scope: FixtureScopeKey {
                scope: FixtureScope::Test,
                identity: "test".into(),
            },
        },
        ProtocolLimits::default(),
    );
    add_teardown(
        None,
        crate::testing::test_case_object("test", false),
        Value::FunctionHandle("cleanup".into()),
        crate::execution::RootedValues::new(vec![Value::Num(1.0)])
            .unwrap()
            .into(),
    )
    .unwrap();
    assert_eq!(guard.handle().commands().len(), 1);
    let callbacks = guard.handle().runtime_teardowns();
    assert_eq!(callbacks.len(), 1);
    let crate::testing::RuntimeTeardownAction::Callable { arguments, .. } = &callbacks[0].action
    else {
        panic!("registered callable teardown");
    };
    assert_eq!(
        arguments.iter().cloned().collect::<Vec<_>>(),
        vec![Value::Num(1.0)]
    );
    // A retained carrier alias must keep managed argument identities alive
    // after the registering frame and lifecycle's original record retire.
    let child = runmat_gc::gc_allocate_rooted(Value::Object(runmat_value::ObjectInstance::new(
        "TeardownArgument",
    )))
    .unwrap();
    let handle = child.handle();
    let argument = Value::HandleObject(runmat_value::HandleRef {
        class_name: "TeardownArgument".into(),
        target: handle,
        valid: true,
    });
    add_teardown(
        None,
        crate::testing::test_case_object("test", false),
        Value::FunctionHandle("cleanup".into()),
        crate::call::BuiltinArguments::from_borrowed(&[argument], None).unwrap(),
    )
    .unwrap();
    let aliases = guard.handle().runtime_teardowns();
    drop(guard.handle().take_runtime_teardowns());
    drop(child);
    runmat_gc::gc_collect_major().unwrap();
    assert!(runmat_gc::gc_clone_value(&handle).is_ok());
    drop(aliases);
    runmat_gc::gc_collect_major().unwrap();
    assert!(runmat_gc::gc_clone_value(&handle).is_err());
}
