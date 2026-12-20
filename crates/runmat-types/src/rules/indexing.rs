use crate::{
    CellFact, CertaintyFact, DynamicReason, FactInference, IndexKind, IndexResultContext,
    IndexSelectorFact, OutputListFact, SequenceFactInference, ShapeFact, StorageFact, ValueFact,
    ValueKindFact, ValueSequenceFact,
};

// Tabular objects have one wrapper even when their data has many rows.
// Row and variable bounds require the payload shape, never the wrapper shape.
fn tabular(base: &ValueFact) -> bool {
    matches!(&base.kind,ValueKindFact::Object(o) if o.runtime_class.as_ref().is_some_and(crate::standard::is_tabular))
}

// A foreign handle is scalar even when it refers to an array. The
// adapter determines both the valid bounds and the selected value type.
fn foreign_selection(base: &ValueFact, kind: IndexKind) -> bool {
    matches!(&base.kind, ValueKindFact::Foreign(info)
        if kind==IndexKind::Paren || (kind==IndexKind::Brace && info.family=="python"))
}

pub fn infer_index_sequence(
    base: &ValueFact,
    kind: IndexKind,
    selectors: &[IndexSelectorFact],
    context: IndexResultContext,
) -> SequenceFactInference {
    if tabular(base) || foreign_selection(base, kind) {
        let result = infer_index(base, kind, selectors, context);
        return SequenceFactInference {
            sequence: ValueSequenceFact::single(result.fact),
            diagnostics: result.diagnostics,
        };
    }
    if let (ValueKindFact::Composite(composite), IndexKind::Brace) = (&base.kind, kind) {
        let result = composite_contents(composite, selectors);
        return SequenceFactInference {
            sequence: ValueSequenceFact::single(result.fact),
            diagnostics: result.diagnostics,
        };
    }
    if let Some(diagnostic) = selector_bounds_diagnostic(&base.shape, selectors, context) {
        return SequenceFactInference {
            sequence: ValueSequenceFact::dynamic(),
            diagnostics: vec![diagnostic],
        };
    }
    match (&base.kind, kind) {
        (ValueKindFact::Cell(cell), IndexKind::Brace) => {
            infer_cell_contents_sequence(cell, &base.shape, selectors)
        }
        (ValueKindFact::String, IndexKind::Brace) => {
            string_contents_sequence(&base.shape, selectors)
        }
        (ValueKindFact::Unknown, IndexKind::Brace) => {
            SequenceFactInference::exact(ValueSequenceFact::dynamic())
        }
        (_, IndexKind::Brace) => SequenceFactInference {
            sequence: ValueSequenceFact::dynamic(),
            diagnostics: vec![crate::InferenceDiagnostic::error(
                "RM-TYPE-BRACE-INDEX",
                "brace indexing requires a cell-like value or string array",
            )],
        },
        _ => {
            let inference = infer_index(base, kind, selectors, context);
            SequenceFactInference {
                sequence: ValueSequenceFact::single(inference.fact),
                diagnostics: inference.diagnostics,
            }
        }
    }
}

pub fn infer_index(
    base: &ValueFact,
    kind: IndexKind,
    selectors: &[IndexSelectorFact],
    context: IndexResultContext,
) -> FactInference {
    if foreign_selection(base, kind) {
        return FactInference::exact(ValueFact::unknown(DynamicReason::ForeignBoundary));
    }
    if let (ValueKindFact::Composite(composite), IndexKind::Brace) = (&base.kind, kind) {
        return composite_contents(composite, selectors);
    }
    let shape = if tabular(base) {
        &ShapeFact::Unknown
    } else {
        &base.shape
    };
    if let Some(diagnostic) = selector_bounds_diagnostic(shape, selectors, context) {
        return FactInference {
            fact: ValueFact::unknown(DynamicReason::ConflictingControlFlow),
            diagnostics: vec![diagnostic],
        };
    }
    if tabular(base) {
        if matches!(kind, IndexKind::Brace) {
            return FactInference::exact(ValueFact::unknown(DynamicReason::RuntimeValue));
        }
        let mut result = base.clone();
        if let ValueKindFact::Object(object) = &mut result.kind {
            object.properties.clear();
            object.properties_complete = false;
        }
        return FactInference::exact(result);
    }
    match (&base.kind, kind) {
        (ValueKindFact::Cell(cell), IndexKind::Brace) => {
            return infer_cell_contents(cell, &base.shape, selectors, context)
        }
        (ValueKindFact::Cell(cell), IndexKind::Paren) => {
            return FactInference::exact(cell_container_result(base, cell, selectors))
        }
        (ValueKindFact::Struct(structure), IndexKind::Paren) => {
            let mut result = container_result(base, selectors);
            result.kind = if let Some(index) =
                known_linear_index(&base.shape, selectors).filter(|_| structure.elements_complete)
            {
                structure.elements.get(index).map_or_else(
                    || ValueKindFact::Struct(structure.clone()),
                    |fields| ValueKindFact::Struct(crate::StructFact::scalar(fields.clone(), true)),
                )
            } else {
                ValueKindFact::Struct(structure.clone())
            };
            return FactInference::exact(result);
        }
        (ValueKindFact::Object(object), IndexKind::Paren) => {
            let mut result = container_result(base, selectors);
            result.kind = ValueKindFact::Object(object.clone());
            return FactInference::exact(result);
        }
        (ValueKindFact::String, IndexKind::Brace) => {
            return contents_result(
                string_contents_sequence(&base.shape, selectors),
                context,
                character_row,
            )
        }
        (ValueKindFact::Unknown, IndexKind::Brace) => {
            return FactInference::exact(ValueFact::unknown(dynamic_reason(base)))
        }
        (_, IndexKind::Brace) => {
            return FactInference {
                fact: ValueFact::unknown(DynamicReason::UnsupportedRepresentation),
                diagnostics: vec![crate::InferenceDiagnostic::error(
                    "RM-TYPE-BRACE-INDEX",
                    "brace indexing requires a cell-like value or string array",
                )],
            }
        }
        _ => {}
    }

    let scalar = !selectors.is_empty()
        && selectors.iter().all(|selector| {
            matches!(
                selector,
                IndexSelectorFact::Scalar
                    | IndexSelectorFact::KnownOneBasedIndex(_)
                    | IndexSelectorFact::BoundedScalar(_)
                    | IndexSelectorFact::End { .. }
            )
        });
    let shape = if scalar {
        ShapeFact::Scalar
    } else {
        index_shape(&base.shape, selectors)
    };
    let storage = if shape.element_count() == Some(1) {
        StorageFact::Scalar
    } else {
        base.storage
    };
    let mut result = base.clone();
    result.shape = shape;
    result.storage = storage;
    result.view = crate::ViewFact::ReadOnlyView;
    result.alias = crate::AliasFact::Shared;
    FactInference::exact(result)
}

fn composite_contents(
    composite: &crate::CompositeFact,
    selectors: &[IndexSelectorFact],
) -> FactInference {
    let valid = match selectors {
        [IndexSelectorFact::KnownOneBasedIndex(index)] => {
            *index > 0 && usize::try_from(composite.labs.0).is_ok_and(|labs| *index <= labs)
        }
        [IndexSelectorFact::BoundedScalar(bounds)] => {
            usize::try_from(composite.labs.0).is_ok_and(|labs| bounds.minimum() <= labs)
        }
        [IndexSelectorFact::Numeric(value) | IndexSelectorFact::Logical(value)] => {
            value.shape.element_count().is_none_or(|count| count == 1)
        }
        [IndexSelectorFact::Scalar | IndexSelectorFact::Unknown | IndexSelectorFact::End { .. }] => {
            true
        }
        _ => false,
    };
    if valid {
        return FactInference::exact((*composite.value).clone());
    }
    FactInference {
        fact: ValueFact::unknown(DynamicReason::UnsupportedRepresentation),
        diagnostics: vec![crate::InferenceDiagnostic::error(
            "RM-TYPE-COMPOSITE-INDEX",
            "Composite brace indexing requires one scalar lab index within the SPMD gang",
        )],
    }
}

fn dynamic_reason(fact: &ValueFact) -> DynamicReason {
    match &fact.certainty {
        CertaintyFact::Dynamic(reason) => reason.clone(),
        CertaintyFact::Proven | CertaintyFact::Symbolic => DynamicReason::RuntimeValue,
    }
}

fn infer_cell_contents(
    cell: &CellFact,
    shape: &ShapeFact,
    selectors: &[IndexSelectorFact],
    context: IndexResultContext,
) -> FactInference {
    contents_result(
        infer_cell_contents_sequence(cell, shape, selectors),
        context,
        || (*cell.element).clone(),
    )
}

fn character_row() -> ValueFact {
    let mut row = ValueFact::scalar(ValueKindFact::Character);
    row.shape = ShapeFact::from(vec![Some(1), None]);
    row
}

fn string_contents_sequence(
    shape: &ShapeFact,
    selectors: &[IndexSelectorFact],
) -> SequenceFactInference {
    // Avoid materializing an arbitrary user-supplied array size in the checker.
    let sequence = match index_shape(shape, selectors).element_count() {
        Some(count) if count <= 1024 => ValueSequenceFact {
            outputs: vec![character_row(); count],
            variadic: false,
        },
        _ => ValueSequenceFact::dynamic(),
    };
    SequenceFactInference::exact(sequence)
}

fn contents_result(
    inference: SequenceFactInference,
    context: IndexResultContext,
    fallback: impl FnOnce() -> ValueFact,
) -> FactInference {
    if matches!(
        context,
        IndexResultContext::ReadCommaList | IndexResultContext::FunctionArgumentExpansion
    ) {
        return FactInference {
            fact: ValueFact::scalar(ValueKindFact::OutputList(OutputListFact {
                outputs: inference.sequence.outputs,
                variadic: inference.sequence.variadic,
            })),
            diagnostics: inference.diagnostics,
        };
    }
    FactInference {
        fact: inference.sequence.first_or_else(fallback),
        diagnostics: inference.diagnostics,
    }
}

fn infer_cell_contents_sequence(
    cell: &CellFact,
    shape: &ShapeFact,
    selectors: &[IndexSelectorFact],
) -> SequenceFactInference {
    if let Some(index) = known_linear_index(shape, selectors) {
        if let Some(value) = cell.elements.get(index) {
            return SequenceFactInference::exact(ValueSequenceFact::single(value.clone()));
        }
    }
    if matches!(selectors, [IndexSelectorFact::BoundedScalar(_)]) {
        return SequenceFactInference::exact(ValueSequenceFact::single((*cell.element).clone()));
    }
    let (outputs, variadic) = if cell.elements_complete {
        match selectors {
            [IndexSelectorFact::Colon] => (cell.elements.clone(), false),
            [IndexSelectorFact::Numeric(selector)] => selector
                .shape
                .element_count()
                .map_or((Vec::new(), true), |count| {
                    (vec![(*cell.element).clone(); count], false)
                }),
            _ => (Vec::new(), true),
        }
    } else {
        (Vec::new(), true)
    };
    SequenceFactInference::exact(ValueSequenceFact { outputs, variadic })
}

fn cell_container_result(
    base: &ValueFact,
    cell: &CellFact,
    selectors: &[IndexSelectorFact],
) -> ValueFact {
    let mut result = container_result(base, selectors);
    let mut selected = cell.clone();
    if let Some(index) = known_linear_index(&base.shape, selectors) {
        if let Some(value) = cell.elements.get(index) {
            selected.elements = vec![value.clone()];
            selected.elements_complete = true;
        } else {
            selected.elements.clear();
            selected.elements_complete = false;
        }
    } else if !matches!(selectors, [IndexSelectorFact::Colon]) {
        selected.elements.clear();
        selected.elements_complete = false;
    }
    result.kind = ValueKindFact::Cell(selected);
    result
}

pub(crate) fn known_linear_index(
    shape: &ShapeFact,
    selectors: &[IndexSelectorFact],
) -> Option<usize> {
    if selectors.len() == 1 {
        return match selectors[0] {
            IndexSelectorFact::KnownOneBasedIndex(index) => index.checked_sub(1),
            _ => None,
        };
    }
    let dimensions = shape.known_dims()?;
    let mut stride = 1usize;
    let mut offset = 0usize;
    for (dimension, selector) in selectors.iter().enumerate() {
        let index = match selector {
            IndexSelectorFact::KnownOneBasedIndex(index) => index.checked_sub(1)?,
            IndexSelectorFact::End { offset } => {
                let bound = *dimensions.get(dimension)?.as_ref()?;
                let resolved = isize::try_from(bound).ok()?.checked_add(*offset)?;
                usize::try_from(resolved.checked_sub(1)?).ok()?
            }
            _ => return None,
        };
        offset = offset.checked_add(index.checked_mul(stride)?)?;
        stride = stride.checked_mul(*dimensions.get(dimension)?.as_ref()?)?;
    }
    Some(offset)
}

fn container_result(base: &ValueFact, selectors: &[IndexSelectorFact]) -> ValueFact {
    let mut result = base.clone();
    result.shape = index_shape(&base.shape, selectors);
    result.view = crate::ViewFact::ReadOnlyView;
    result.alias = crate::AliasFact::Shared;
    result
}

fn index_shape(base: &ShapeFact, selectors: &[IndexSelectorFact]) -> ShapeFact {
    if selectors.is_empty() {
        return base.clone();
    }
    if selectors.len() == 1 {
        return selector_shape(&selectors[0], base);
    }
    let base_dimensions = dimensions(base, selectors.len().max(2));
    let mut output = Vec::with_capacity(selectors.len().max(2));
    for (dimension, selector) in selectors.iter().enumerate() {
        match selector {
            IndexSelectorFact::Scalar
            | IndexSelectorFact::KnownOneBasedIndex(_)
            | IndexSelectorFact::BoundedScalar(_)
            | IndexSelectorFact::End { .. } => output.push(crate::DimensionFact::Known(1)),
            IndexSelectorFact::Colon => output.push(base_dimensions[dimension].clone()),
            IndexSelectorFact::Numeric(fact) => {
                output.push(
                    fact.shape
                        .element_count()
                        .map_or(crate::DimensionFact::Unknown, crate::DimensionFact::Known),
                );
            }
            IndexSelectorFact::Logical(_) => output.push(crate::DimensionFact::Unknown),
            IndexSelectorFact::Unknown => output.push(crate::DimensionFact::Unknown),
        }
    }
    if output.len() < 2 {
        output.resize(2, crate::DimensionFact::Known(1));
    }
    ShapeFact::Shaped { dims: output }
}

fn selector_shape(selector: &IndexSelectorFact, base: &ShapeFact) -> ShapeFact {
    match selector {
        IndexSelectorFact::Scalar
        | IndexSelectorFact::KnownOneBasedIndex(_)
        | IndexSelectorFact::BoundedScalar(_)
        | IndexSelectorFact::End { .. } => ShapeFact::Scalar,
        IndexSelectorFact::Colon => ShapeFact::from(vec![base.element_count(), Some(1)]),
        IndexSelectorFact::Numeric(fact) => numeric_selector_shape(base, &fact.shape),
        IndexSelectorFact::Logical(fact) => logical_selector_shape(base, &fact.shape),
        IndexSelectorFact::Unknown => ShapeFact::Unknown,
    }
}

fn numeric_selector_shape(base: &ShapeFact, selector: &ShapeFact) -> ShapeFact {
    if selector.element_count() == Some(1) {
        return ShapeFact::Scalar;
    }
    if let (Some(source), Some(indices)) = (base.known_dims(), selector.known_dims()) {
        // Equal vector orientations give the same result whether the source
        // turns out to be scalar or non-scalar. Its length need not be known.
        if source.len() == 2
            && indices.len() == 2
            && ((source[0] == Some(1) && indices[0] == Some(1))
                || (source[1] == Some(1) && indices[1] == Some(1)))
        {
            return selector.clone();
        }
    }
    let exact = |shape: &ShapeFact| shape.known_dims()?.into_iter().collect::<Option<Vec<_>>>();
    let (Some(source), Some(indices)) = (exact(base), exact(selector)) else {
        // An unknown source can still be a row or column vector. The
        // selector's orientation alone cannot establish the result's shape.
        return ShapeFact::Unknown;
    };
    let Some(count) = selector.element_count() else {
        return ShapeFact::Unknown;
    };
    ShapeFact::from(
        crate::geometry::numeric_linear_shape(&source, &indices, count)
            .as_slice()
            .iter()
            .copied()
            .map(Some)
            .collect::<Vec<_>>(),
    )
}

fn logical_selector_shape(base: &ShapeFact, selector: &ShapeFact) -> ShapeFact {
    let exact = |shape: &ShapeFact| shape.known_dims()?.into_iter().collect::<Option<Vec<_>>>();
    let (Some(source), Some(mask)) = (exact(base), exact(selector)) else {
        return ShapeFact::Unknown;
    };
    if source == [0, 0] && mask == [0, 0] {
        return base.clone();
    }
    if source.iter().all(|&n| n == 1) && mask.iter().all(|&n| n == 1) {
        // Scalar false and true select 0x0 and 1x1 respectively.
        return ShapeFact::Ranked { rank: 2 };
    }
    ShapeFact::from(
        if crate::geometry::logical_linear_source_is_row(&source, &mask) {
            vec![Some(1), None]
        } else {
            vec![None, Some(1)]
        },
    )
}

fn dimensions(shape: &ShapeFact, rank: usize) -> Vec<crate::DimensionFact> {
    let mut dimensions = match shape {
        ShapeFact::Unknown => vec![crate::DimensionFact::Unknown; rank],
        ShapeFact::Scalar => vec![crate::DimensionFact::Known(1); 2],
        ShapeFact::Ranked { rank } => vec![crate::DimensionFact::Unknown; *rank],
        ShapeFact::Shaped { dims } => dims.clone(),
    };
    if dimensions.len() > rank && rank > 0 {
        let collapsed = dimensions[rank - 1..]
            .iter()
            .try_fold(1usize, |product, dim| {
                let crate::DimensionFact::Known(extent) = dim else {
                    return None;
                };
                product.checked_mul(*extent)
            });
        dimensions.truncate(rank);
        dimensions[rank - 1] =
            collapsed.map_or(crate::DimensionFact::Unknown, crate::DimensionFact::Known);
    } else if dimensions.len() < rank {
        dimensions.resize(rank, crate::DimensionFact::Known(1));
    }
    dimensions
}

fn selector_bounds_diagnostic(
    base: &ShapeFact,
    selectors: &[IndexSelectorFact],
    context: IndexResultContext,
) -> Option<crate::InferenceDiagnostic> {
    let logical_mismatch =
        if selectors.len() == 1 {
            match &selectors[0] {
                IndexSelectorFact::Logical(selector) => base
                    .element_count()
                    .zip(selector.shape.element_count())
                    .filter(|(base, selector)| base != selector)
                    .map(|_| 0),
                _ => None,
            }
        } else {
            let dimensions = dimensions(base, selectors.len());
            selectors.iter().zip(dimensions).enumerate().find_map(
                |(dimension, (selector, bound))| match (selector, bound) {
                    (IndexSelectorFact::Logical(selector), crate::DimensionFact::Known(bound))
                        if selector
                            .shape
                            .element_count()
                            .is_some_and(|count| count != bound) =>
                    {
                        Some(dimension)
                    }
                    _ => None,
                },
            )
        };
    if let Some(dimension) = logical_mismatch {
        return Some(
            crate::InferenceDiagnostic::error(
                "RM-TYPE-LOGICAL-INDEX",
                "logical index shape does not match the indexed extent",
            )
            .at_dimension(dimension),
        );
    }
    if let Some(dimension) = selectors
        .iter()
        .position(|selector| matches!(selector, IndexSelectorFact::KnownOneBasedIndex(0)))
    {
        return Some(
            crate::InferenceDiagnostic::error(
                "RM-TYPE-INDEX-BOUNDS",
                "indices must be positive one-based positions",
            )
            .at_dimension(dimension),
        );
    }
    if matches!(
        context,
        IndexResultContext::AssignmentTarget | IndexResultContext::DeletionTarget
    ) {
        return None;
    }
    let bounds = if selectors.len() == 1 {
        vec![base.element_count()]
    } else {
        let dimensions = dimensions(base, selectors.len());
        dimensions
            .into_iter()
            .map(|dimension| match dimension {
                crate::DimensionFact::Known(value) => Some(value),
                crate::DimensionFact::Symbolic(_) | crate::DimensionFact::Unknown => None,
            })
            .collect()
    };
    for (dimension, (selector, bound)) in selectors.iter().zip(bounds).enumerate() {
        let Some(bound) = bound else { continue };
        let invalid = match selector {
            IndexSelectorFact::KnownOneBasedIndex(index) => *index == 0 || *index > bound,
            IndexSelectorFact::BoundedScalar(bounds) => bounds.minimum() > bound,
            IndexSelectorFact::End { offset } => {
                let resolved = isize::try_from(bound)
                    .ok()
                    .and_then(|bound| bound.checked_add(*offset));
                !resolved.is_some_and(|index| index >= 1 && index <= bound as isize)
            }
            _ => false,
        };
        if invalid {
            return Some(
                crate::InferenceDiagnostic::error(
                    "RM-TYPE-INDEX-BOUNDS",
                    format!(
                        "index for dimension {} is outside the proven bound {bound}",
                        dimension + 1
                    ),
                )
                .at_dimension(dimension),
            );
        }
    }
    None
}
