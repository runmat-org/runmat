use runmat_types::{DimensionFact, ShapeFact, ValueFact, ValueKindFact};

pub(super) fn date_vector_shape(input: &ValueFact) -> Option<ShapeFact> {
    let dims = input.shape.known_dims()?;
    if dims.len() != 2 || !matches!(dims[1], Some(3 | 6)) {
        return None;
    }
    Some(ShapeFact::Shaped {
        dims: vec![
            dims[0].map_or(DimensionFact::Unknown, DimensionFact::Known),
            DimensionFact::Known(1),
        ],
    })
}

pub(super) fn single_input_shape(input: &ValueFact) -> ShapeFact {
    match &input.kind {
        ValueKindFact::Object(object)
            if object.runtime_class.as_ref() == Some(&runmat_types::standard::DATETIME.owned()) =>
        {
            input.shape.clone()
        }
        ValueKindFact::String => input.shape.clone(),
        ValueKindFact::Cell(_) => input.shape.clone(),
        ValueKindFact::Character => input
            .shape
            .known_dims()
            .and_then(|dims| dims.first().copied().flatten())
            .map(|rows| ShapeFact::Shaped {
                dims: vec![DimensionFact::Known(rows), DimensionFact::Known(1)],
            })
            .unwrap_or(ShapeFact::Unknown),
        ValueKindFact::Numeric(_) | ValueKindFact::Logical => {
            if let Some(vector) = date_vector_shape(input) {
                vector
            } else if input
                .shape
                .known_dims()
                .is_some_and(|dims| dims.len() == 2 && dims[1].is_none())
            {
                // A runtime second dimension of three or six changes the
                // result from a serial-shaped array into one date per row.
                ShapeFact::Unknown
            } else {
                input.shape.clone()
            }
        }
        _ => ShapeFact::Unknown,
    }
}

pub(super) fn possible_character_vector(value: &ValueFact) -> bool {
    if !matches!(
        value.kind,
        ValueKindFact::Unknown | ValueKindFact::Character
    ) {
        return false;
    }
    value.shape.known_dims().is_none_or(|dims| {
        dims.first().copied().flatten().is_none_or(|rows| rows == 1)
            && dims
                .iter()
                .skip(2)
                .all(|dim| dim.is_none_or(|size| size == 1))
    })
}

pub(super) fn possible_cellstr(value: &ValueFact) -> bool {
    let ValueKindFact::Cell(cell) = &value.kind else {
        return false;
    };
    possible_character_vector(&cell.element) && cell.elements.iter().all(possible_character_vector)
}

pub(super) fn component_shape(arguments: &[ValueFact]) -> (ShapeFact, bool) {
    let mut result: Option<&ShapeFact> = None;
    let mut mismatch = false;
    let mut uncertain = false;
    for argument in arguments {
        if argument.shape.element_count() == Some(1) {
            continue;
        }
        if argument.shape.element_count().is_none() {
            uncertain = true;
        }
        if let Some(current) = result {
            if argument
                .shape
                .known_dims()
                .is_some_and(|dims| dims.iter().all(Option::is_some))
                && current
                    .known_dims()
                    .is_some_and(|dims| dims.iter().all(Option::is_some))
                && !argument.shape.is_proven_equivalent(current)
            {
                mismatch = true;
            }
        } else {
            result = Some(&argument.shape);
        }
    }
    (
        if uncertain {
            ShapeFact::Unknown
        } else {
            result.cloned().unwrap_or(ShapeFact::Scalar)
        },
        mismatch,
    )
}

pub(super) fn possible_scalar_text(value: &ValueFact) -> bool {
    match &value.kind {
        ValueKindFact::Unknown => true,
        ValueKindFact::String => {
            value.shape.element_count() != Some(0)
                && value.shape.element_count().is_none_or(|count| count == 1)
        }
        ValueKindFact::Character => value
            .shape
            .known_dims()
            .is_none_or(|dims| dims.first().copied().flatten().is_none_or(|rows| rows == 1)),
        _ => false,
    }
}
