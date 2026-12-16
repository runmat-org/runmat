use super::*;
use futures::executor::block_on;
use runmat_value::IntegerStorage;

#[test]
fn parse_ode_input_reads_typed_integer_storage_exactly() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let tspan = Tensor::new_integer(IntegerStorage::U16(vec![0, 2]), vec![1, 2]).unwrap();
    let y0 = Tensor::new_integer(IntegerStorage::I16(vec![3, -4]), vec![2, 1]).unwrap();

    let input = block_on(parse_ode_input(
        "ode_test",
        Value::Tensor(tspan),
        Value::Tensor(y0),
        super::super::ode45::ODE_COMPATIBILITY_EXTENSIONS,
        None,
    ))
    .unwrap();

    assert_eq!(input.tspan, vec![0.0, 2.0]);
    assert_eq!(input.y0, vec![3.0, -4.0]);
    assert_eq!(input.y_shape, vec![2, 1]);
    assert!(!input.scalar_state);
}

#[test]
fn ode_integer_metadata_covers_every_shared_role_for_each_solver() {
    let capability_sets = [
        &runmat_builtins::ODE15S_INTEGER_CAPABILITIES,
        &runmat_builtins::ODE23_INTEGER_CAPABILITIES,
        &runmat_builtins::ODE45_INTEGER_CAPABILITIES,
    ];
    for capabilities in capability_sets {
        assert_eq!(capabilities.len(), 4);
        for input in capabilities.iter().flat_map(|capability| capability.inputs) {
            assert_eq!(
                input.availability,
                runmat_builtins::BuiltinIntegerInputAvailability::RunMatOnly
            );
        }
        assert!(capabilities.iter().all(|capability| {
            capability.backend == runmat_builtins::BuiltinIntegerBackendRule::GatherFallback
        }));
    }
}
