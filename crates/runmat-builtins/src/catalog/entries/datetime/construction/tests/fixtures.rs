use runmat_types::{
    CallRequest, DimensionFact, LiteralContext, LiteralValue, NumericClass, NumericDomain,
    NumericFact, OutputSelection, RequestedOutputCount, ShapeFact, ValueFact, ValueKindFact,
};

pub(super) fn request(
    arguments: Vec<ValueFact>,
    literals: Vec<LiteralValue>,
    outputs: usize,
) -> CallRequest {
    CallRequest {
        arguments,
        literals: LiteralContext::new(literals),
        outputs: OutputSelection::new(RequestedOutputCount::Exactly(outputs)),
    }
}

pub(super) fn number(shape: ShapeFact) -> ValueFact {
    ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        shape,
        runmat_types::StorageFact::Dense,
    )
}

pub(super) fn text(shape: ShapeFact) -> ValueFact {
    ValueFact::proven(
        ValueKindFact::String,
        shape,
        runmat_types::StorageFact::Dense,
    )
}

pub(super) fn shape(rows: usize, cols: usize) -> ShapeFact {
    ShapeFact::Shaped {
        dims: vec![DimensionFact::Known(rows), DimensionFact::Known(cols)],
    }
}
