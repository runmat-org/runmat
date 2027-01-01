use super::{infer, SMOOTHDATA_CATALOG_ENTRY};
use runmat_types::*;
use LiteralValue::{Character as Text, Number as N, Unknown, Vector};

fn check(options: Vec<LiteralValue>, count: usize) -> CallInference {
    let mut literals = vec![Unknown];
    literals.extend(options);
    let mut arguments = vec![ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Single,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(vec![Some(2), Some(3)]),
        StorageFact::Dense,
    )];
    arguments.resize(
        literals.len(),
        ValueFact::unknown(DynamicReason::RuntimeValue),
    );
    for (fact, literal) in arguments.iter_mut().zip(&literals).skip(1) {
        let n = match literal {
            Vector(v) => v.len(),
            N(_) => 1,
            _ => continue,
        };
        *fact = ValueFact::proven(
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            }),
            ShapeFact::from(vec![Some(1), Some(n)]),
            StorageFact::Dense,
        );
    }
    infer(
        &CallRequest {
            arguments,
            literals: LiteralContext::new(literals),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(count)),
        },
        &SMOOTHDATA_CATALOG_ENTRY,
    )
}
#[test]
fn auto_width_and_explicit_controls() {
    for args in [
        vec![],
        vec![
            N(2.),
            Text("MovMedian".into()),
            Vector(vec![N(1.), N(2.)]),
            Text("omitnan".into()),
        ],
        vec![Text("movmean".into()), N(3.)],
        vec![
            N(2.),
            Text("movmean".into()),
            Text("includemissing".into()),
            Text("SamplePoints".into()),
            Vector(vec![N(1.), N(3.), N(4.)]),
            Text("SmoothingFactor".into()),
            N(0.5),
        ],
    ] {
        let width = if args.len() == 4 { 2 } else { 1 };
        let call = check(args, 2);
        assert!(call.diagnostics.is_empty(), "{:?}", call.diagnostics);
        assert_eq!(
            call.outputs[0].numeric().unwrap().class,
            NumericClass::Single
        );
        assert_eq!(call.outputs[0].shape.element_count(), Some(6));
        assert_eq!(
            call.outputs[1].numeric().unwrap().class,
            NumericClass::Double
        );
        assert_eq!(call.outputs[1].shape.element_count(), Some(width));
    }
}
#[test]
fn invalid_controls_and_excess_outputs() {
    let f = Text("SmoothingFactor".into());
    let mean = Text("movmean".into());
    for args in [
        vec![N(0.)],
        vec![mean.clone(), N(0.)],
        vec![mean.clone(), N(3.), f.clone(), N(0.)],
        vec![f.clone()],
        vec![f.clone(), N(-0.1)],
        vec![f.clone(), N(1.1)],
        vec![f.clone(), N(1.), f, N(0.)],
        vec![Text("omitnan".into()), Text("includenan".into())],
        vec![Text("other".into())],
        vec![
            mean,
            Text("SamplePoints".into()),
            Vector(vec![N(1.), N(1.)]),
        ],
    ] {
        assert!(!check(args.clone(), 1).diagnostics.is_empty(), "{args:?}");
    }
    assert!(!check(vec![], 3).diagnostics.is_empty());
}
#[test]
fn dynamic_controls_defer_without_losing_the_data_shape() {
    let call = check(vec![Unknown, N(3.)], 1);
    assert!(call.diagnostics.is_empty());
    assert_eq!(call.outputs[0].shape.element_count(), Some(6));
    assert!(check(vec![Text("SmoothingFactor".into()), Unknown], 1)
        .diagnostics
        .is_empty());
}
