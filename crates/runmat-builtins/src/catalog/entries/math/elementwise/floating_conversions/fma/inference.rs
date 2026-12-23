use super::*;

pub(super) fn class_of(fact: &ValueFact) -> Option<Option<NumericClass>> {
    if is_intrinsic_half(fact) {
        return Some(None);
    }
    match fact.kind {
        ValueKindFact::Numeric(NumericFact {
            class: class @ (NumericClass::Double | NumericClass::Single),
            domain: NumericDomain::Real,
        }) => Some(Some(class)),
        _ => None,
    }
}

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let unknown = ValueFact::unknown(DynamicReason::Unspecified);
    let output = match request.arguments.as_slice() {
        [a, b, c] => {
            let mut classes = Vec::new();
            for (index, fact) in [a, b, c].into_iter().enumerate() {
                match (&fact.kind, class_of(fact)) {
                    (_, Some(class)) => classes.push(class),
                    (
                        ValueKindFact::Logical
                        | ValueKindFact::Character
                        | ValueKindFact::String
                        | ValueKindFact::Cell(_),
                        None,
                    ) => diagnostics.push(argument_error(
                        "RM.FMA.INVALID_INPUT",
                        "operands must be real single, double or half arrays",
                        index,
                    )),
                    _ => {}
                }
            }
            let shape = broadcast_shape(&a.shape, &b.shape)
                .and_then(|shape| broadcast_shape(&shape, &c.shape));
            match (classes.len(), shape) {
                (3, Ok(shape)) if classes.contains(&None) => intrinsic_half_fact(shape),
                (3, Ok(shape)) => {
                    let class = if classes.contains(&Some(NumericClass::Single)) {
                        NumericClass::Single
                    } else {
                        NumericClass::Double
                    };
                    let mut output = ValueFact::proven(
                        ValueKindFact::Numeric(NumericFact {
                            class,
                            domain: NumericDomain::Real,
                        }),
                        shape,
                        StorageFact::Dense,
                    );
                    if matches!(output.shape, ShapeFact::Unknown | ShapeFact::Ranked { .. }) {
                        output.storage = StorageFact::Unknown;
                    } else {
                        materialize(&mut output);
                    }
                    if [a, b, c]
                        .iter()
                        .any(|fact| !matches!(fact.residency, runmat_types::ResidencyFact::Host))
                    {
                        output.residency = runmat_types::ResidencyFact::Unknown;
                    }
                    output
                }
                (_, Err(mut diagnostic)) => {
                    diagnostic.code = "RM.FMA.SIZE_MISMATCH".into();
                    diagnostics.push(diagnostic);
                    unknown
                }
                _ => unknown,
            }
        }
        _ => return crate::catalog::inference::finish_positional(entry, request, unknown),
    };
    finish_fixed(entry, request, output, diagnostics)
}
