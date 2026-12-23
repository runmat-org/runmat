use super::*;
use crate::builtins::fea::generator_policies::{time_domain, uniform_sampling};
use futures::executor::block_on;
use runmat_value::{CellArray, Closure};

#[test]
fn generator_arguments_are_held_to_the_wire_bound_at_authoring() {
    let bound = runmat_types::wire_integer::MAX_WIRE_INTEGER;
    assert!(generator_argument("test", 0, &Value::Int(IntValue::U64(bound))).is_ok());
    for value in [
        Value::Int(IntValue::U64(bound + 1)),
        Value::Int(IntValue::U64(u64::MAX)),
        Value::Int(IntValue::I64(i64::MIN)),
    ] {
        assert_eq!(
            generator_argument("test", 0, &value)
                .unwrap_err()
                .identifier(),
            Some("RunMat:fea:InvalidInput")
        );
    }
}

#[test]
fn callable_constructor_freezes_captures_and_exact_argument_kinds() {
    let domain = block_on(time_domain()).unwrap();
    let sampling = block_on(uniform_sampling(
        Value::Num(0.0),
        Value::Num(1.0),
        Value::Int(IntValue::U64(3)),
    ))
    .unwrap();
    let (callable, _catalog) = crate::builtins::fea::test_support::portable_closure_fixture(
        "anonymous#7",
        7,
        vec![Value::Tensor(
            Tensor::new_2d(vec![1.0, 2.0, 3.0], 3, 1).unwrap(),
        )],
    );
    let arguments = Value::Cell(
        CellArray::new(
            vec![
                Value::Int(IntValue::U64(runmat_types::wire_integer::MAX_WIRE_INTEGER)),
                Value::String("pulse".into()),
            ],
            1,
            2,
        )
        .unwrap(),
    );
    let signal = block_on(acceleration(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String("base".into()),
            callable,
            domain,
            sampling,
            Value::String("Arguments".into()),
            arguments,
        ]),
    ))
    .unwrap();
    let runtime = runtime_signal_from_value("test", &signal).unwrap();
    let generator = runtime.signal.generator().unwrap();
    assert_eq!(
        generator.invocation.callable,
        GeneratorCallable::BoundFunction {
            function: runmat_types::ProgramFunctionId(7),
            display_name: "anonymous#7".into(),
        }
    );
    assert_eq!(
        generator.invocation.arguments,
        vec![
            GeneratorArgument::UnsignedInteger(runmat_types::wire_integer::MAX_WIRE_INTEGER),
            GeneratorArgument::Text("pulse".into())
        ]
    );
    let binding = runtime.frozen_generator.as_ref().unwrap();
    assert_eq!(binding.callable.captures.len(), 1);
    assert!(matches!(
        binding.callable.owner,
        CallableOwner::Bound(origin) if origin.function == runmat_types::ProgramFunctionId(7)
    ));

    let encoded = crate::execution::value_codec::encode_inline_value(&signal).unwrap();
    let decoded = crate::execution::value_codec::decode_inline_value(&encoded).unwrap();
    assert_eq!(
        runtime_signal_from_value("test", &decoded).unwrap(),
        runtime
    );
}

#[test]
fn callable_constructor_rejects_workspace_and_nonportable_captures() {
    let domain = block_on(time_domain()).unwrap();
    let sampling = block_on(uniform_sampling(
        Value::Num(0.0),
        Value::Num(1.0),
        Value::Int(IntValue::U64(3)),
    ))
    .unwrap();
    assert!(block_on(acceleration(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String("base".into()),
            Value::FunctionHandle("loads.pulse".into()),
            domain.clone(),
            sampling.clone(),
        ])
    ))
    .is_err());
    assert!(block_on(acceleration(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String("base".into()),
            Value::Closure(Closure::new(
                "loads.pulse".into(),
                Some(crate::user_functions::test_support::exact_portable_binding(
                    8,
                    "fea rejected mutable capture fixture"
                )),
                runmat_types::FunctionSourceRole::Anonymous,
                None,
                vec![Value::ClassRef("mutable.SessionObject".into())],
                None,
            )),
            domain,
            sampling,
        ])
    ))
    .is_err());
}
