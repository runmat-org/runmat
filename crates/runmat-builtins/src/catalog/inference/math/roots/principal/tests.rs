use crate::{builtin_catalog_entry_by_name, infer_catalog_call};
use runmat_types::{
    standard, CallRequest, LiteralContext, NumericClass, NumericDomain, NumericFact, ObjectFact,
    OutputSelection, RequestedOutputCount, ResidencyFact, ShapeFact, StorageFact, ValueFact,
    ValueKindFact,
};

fn infer(input: ValueFact) -> runmat_types::CallInference {
    infer_catalog_call(
        builtin_catalog_entry_by_name("sqrt").expect("catalog entry"),
        &CallRequest {
            arguments: vec![input],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        },
    )
}

#[test]
fn preserves_floating_classes_and_promotes_extension_inputs() {
    for (kind, expected) in [
        (
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Single,
                domain: NumericDomain::Complex,
            }),
            NumericFact {
                class: NumericClass::Single,
                domain: NumericDomain::Complex,
            },
        ),
        (
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::UInt16,
                domain: NumericDomain::Real,
            }),
            NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            },
        ),
        (
            ValueKindFact::Logical,
            NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            },
        ),
    ] {
        let output = infer(ValueFact::proven(
            kind,
            ShapeFact::from(vec![Some(2), Some(3)]),
            StorageFact::Dense,
        ));
        assert!(output.diagnostics.is_empty());
        assert_eq!(output.outputs[0].kind, ValueKindFact::Numeric(expected));
        assert_eq!(
            output.outputs[0].shape,
            ShapeFact::from(vec![Some(2), Some(3)])
        );
    }
    let half = ValueKindFact::Object(ObjectFact {
        class: None,
        runtime_class: Some(standard::HALF.owned()),
        properties_complete: false,
        properties: Default::default(),
        handle_semantics: Some(false),
    });
    let shape = ShapeFact::from(vec![Some(1), Some(2), Some(2)]);
    let output = infer(ValueFact::proven(
        half.clone(),
        shape.clone(),
        StorageFact::Opaque,
    ));
    assert!(output.diagnostics.is_empty());
    assert_eq!(output.outputs[0].kind, half);
    assert_eq!(output.outputs[0].shape, shape);
    assert_eq!(output.outputs[0].storage, StorageFact::Opaque);
    assert_eq!(output.outputs[0].residency, ResidencyFact::Host);
}

#[test]
fn preserves_sparse_storage_and_rejects_complex_integer_inputs() {
    let sparse = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(vec![Some(2), Some(2)]),
        StorageFact::Sparse,
    );
    let result = infer(sparse);
    assert!(result.diagnostics.is_empty());
    assert_eq!(result.outputs[0].storage, StorageFact::Sparse);
    let complex_integer = ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Int32,
        domain: NumericDomain::Complex,
    }));
    assert!(!infer(complex_integer).diagnostics.is_empty());
}
