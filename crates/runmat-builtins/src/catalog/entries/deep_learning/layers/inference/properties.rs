use super::*;

pub(super) fn number() -> ValueFact {
    ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Double,
        domain: NumericDomain::Real,
    }))
}

pub(super) fn text() -> ValueFact {
    ValueFact::scalar(ValueKindFact::String)
}

pub(super) fn character_row() -> ValueFact {
    // The empty character vector may have shape 0x0.
    ValueFact::proven(
        ValueKindFact::Character,
        ShapeFact::from(vec![None, None]),
        StorageFact::Dense,
    )
}

pub(super) fn dropout_port_name(count: usize) -> ValueFact {
    let character = ValueFact::proven(
        ValueKindFact::Character,
        ShapeFact::from(vec![Some(1), Some(count)]),
        StorageFact::Dense,
    );
    ValueFact::scalar(ValueKindFact::Cell(CellFact {
        element: Box::new(character.clone()),
        elements: vec![character],
        elements_complete: true,
    }))
}
