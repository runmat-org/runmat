use super::*;
use runmat_types::{CallRequest, NumericFact};
use runmat_value::{Tensor, Value};

#[test]
fn canonical_unknown_promotion_has_an_envelope_not_a_real_fact() {
    let single = crate::value_fact::value_fact(&Value::Tensor(
        Tensor::from_f32(vec![0.5, -0.5], vec![1, 2]).unwrap(),
    ));
    let double = crate::value_fact::value_fact(&Value::Tensor(
        Tensor::new(vec![0.5, 2.0], vec![1, 2]).unwrap(),
    ));
    for (entry, operation, inputs) in [
        (
            &runmat_builtins::LOG_CATALOG_ENTRY,
            BuiltinPreparationOperation::RealUnary(runmat_types::RealUnaryPredicate::Nonnegative),
            vec![single.clone()],
        ),
        (
            &runmat_builtins::POWER_CATALOG_ENTRY,
            BuiltinPreparationOperation::RealPower,
            vec![single.clone(), double],
        ),
    ] {
        let inference = runmat_builtins::infer_catalog_call(
            entry,
            &CallRequest {
                arguments: inputs.clone(),
                literals: Default::default(),
                outputs: Default::default(),
            },
        );
        assert!(inference.diagnostics.is_empty());
        let [output] = inference.outputs.as_slice() else {
            panic!("one canonical output");
        };
        assert!(matches!(output.kind, ValueKindFact::Unknown));
        let envelope = promoting_output(operation, &inputs, output).unwrap();
        assert_eq!(envelope.class, NumericClass::Single);
        assert_eq!(envelope.shape, [1, 2]);
        assert_eq!(envelope.domain, FusionHostOutputDomain::RealOrComplex);
        let mut contradicted = output.clone();
        contradicted.kind = ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        });
        assert!(promoting_output(operation, &inputs, &contradicted).is_none());
    }
}
