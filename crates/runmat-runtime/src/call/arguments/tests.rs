use futures::executor::block_on;
use runmat_value::{CellArray, HandleRef, Value, ValueSequence};

use super::{
    expand_arguments, MaterializedArgument, MaterializedExpansionSource, OutputListStorage,
    RootedValueSequence,
};

fn runtime() -> crate::context::RuntimeContext {
    crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ))
}

#[test]
fn indexed_expansion_still_rejects_zero_selectors_and_noncell_values() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    for (base, indices) in [
        (Value::Cell(CellArray::new(vec![], 0, 0).unwrap()), vec![]),
        (Value::Num(1.0), vec![Value::Num(1.0); 3]),
    ] {
        let error = block_on(expand_arguments(
            &runtime(),
            vec![MaterializedArgument::Expansion(
                MaterializedExpansionSource::CellContents {
                    base,
                    indices: indices.into(),
                    expand_all: false,
                },
            )],
        ))
        .expect_err("invalid expansion remains rejected");
        assert_eq!(error.identifier(), Some("RunMat:InvalidExpandTarget"));
    }
}

#[test]
fn expansion_preserves_source_and_comma_list_order() {
    let cell = CellArray::new(vec![Value::Num(2.0), Value::Num(3.0)], 1, 2).unwrap();
    let values = block_on(expand_arguments(
        &runtime(),
        vec![
            MaterializedArgument::Single(Value::Num(1.0)),
            MaterializedArgument::Expansion(MaterializedExpansionSource::CellContents {
                base: Value::Cell(cell),
                indices: OutputListStorage::empty(),
                expand_all: true,
            }),
            MaterializedArgument::Single(Value::Num(4.0)),
        ],
    ))
    .expect("expand arguments");
    assert_eq!(
        values,
        vec![
            Value::Num(1.0),
            Value::Num(2.0),
            Value::Num(3.0),
            Value::Num(4.0),
        ]
    );
}

#[test]
fn returned_output_sequence_expands_without_becoming_a_value() {
    let values = block_on(expand_arguments(
        &runtime(),
        vec![MaterializedArgument::Expansion(
            MaterializedExpansionSource::ReturnedOutputs(
                RootedValueSequence::new(
                    ValueSequence::comma_separated(vec![Value::Num(9.0), Value::Num(2.0)]).unwrap(),
                )
                .unwrap(),
            ),
        )],
    ))
    .expect("expand output list");
    assert_eq!(values, vec![Value::Num(9.0), Value::Num(2.0)]);
}

#[test]
fn legacy_builtin_adapter_rejects_nested_output_lists() {
    let error =
        super::adapt_legacy_builtin_result(Value::output_list(vec![Value::output_list(vec![
            Value::Num(1.0),
        ])]))
        .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:NestedLegacyOutputList"));
}

#[test]
fn legacy_builtin_projector_preserves_an_empty_comma_separated_output_list() {
    let sequence = ValueSequence::comma_separated(Vec::new()).expect("empty output sequence");
    let projected = super::project_legacy_builtin_value_abi(sequence);
    assert!(matches!(projected, Value::OutputList(values) if values.is_empty()));
}

#[test]
fn rooted_legacy_projector_preserves_zero_single_and_multiple_managed_outputs() {
    runmat_gc::gc_test_context(|| {
        for count in 0..=2 {
            let mut initial_roots = Vec::new();
            let mut handles = Vec::new();
            let mut values = Vec::new();
            for index in 0..count {
                let initial = runmat_gc::gc_allocate_rooted(Value::String(
                    format!("projected output {index}").into(),
                ))
                .expect("allocate managed output");
                let handle = initial.handle();
                values.push(Value::HandleObject(HandleRef {
                    class_name: "ProjectedOutput".into(),
                    target: handle,
                    valid: true,
                }));
                handles.push(handle);
                initial_roots.push(initial);
            }
            let sequence = if count == 1 {
                ValueSequence::single(values.remove(0)).expect("single output")
            } else {
                ValueSequence::comma_separated(values).expect("comma-separated outputs")
            };
            let source =
                crate::execution::RootedValueSequence::new(sequence).expect("source roots");
            for initial in initial_roots {
                initial.unroot().expect("transfer source roots");
            }
            let projected = super::project_rooted_legacy_builtin_value_abi(source)
                .expect("project under the original roots");
            runmat_gc::gc_collect_major().expect("collect with projected owner");
            for handle in &handles {
                assert!(runmat_gc::gc_clone_value(handle).is_ok());
            }
            match count {
                1 => assert!(matches!(projected.value(), Value::HandleObject(_))),
                0 | 2 => assert!(matches!(
                    projected.value(),
                    Value::OutputList(outputs) if outputs.len() == count
                )),
                _ => unreachable!(),
            }
            drop(projected);
            runmat_gc::gc_collect_major().expect("collect after projected owner");
            for handle in &handles {
                assert!(runmat_gc::gc_clone_value(handle).is_err());
            }
        }
    });
}

#[test]
fn invalid_expansion_retains_stable_identifier() {
    let error = block_on(expand_arguments(
        &runtime(),
        vec![MaterializedArgument::Expansion(
            MaterializedExpansionSource::CellContents {
                base: Value::Num(1.0),
                indices: OutputListStorage::empty(),
                expand_all: true,
            },
        )],
    ))
    .expect_err("numeric expansion must fail");
    assert_eq!(error.identifier(), Some("RunMat:InvalidExpandAllTarget"));
}
