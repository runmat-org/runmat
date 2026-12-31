use super::*;
use crate::{TrapezoidCoordinates, TrapezoidForm};

#[derive(Clone, Copy)]
pub(crate) enum Mode {
    Final,
    Cumulative,
}

pub(crate) fn infer(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    mode: Mode,
) -> CallInference {
    let mut diagnostics = Vec::new();
    let roles = roles(request, entry);
    let output = if let Some(TrapezoidForm {
        samples: y_position,
        spacing: x_position,
        dimension: dim_position,
        ..
    }) = roles
    {
        let y = &request.arguments[y_position];
        if !dense_samples(y) && y.kind != ValueKindFact::Unknown {
            diagnostics.push(invalid(
                entry,
                "Y must be dense real or floating complex sampled data",
            ));
        }
        let axis = match dim_position {
            None => default_axis(&y.shape, true),
            Some(i) => {
                let dim = &request.arguments[i];
                let control = match literal(request, i) {
                    Some(LiteralValue::Vector(v)) if v.len() == 1 => Some(&v[0]),
                    Some(LiteralValue::Matrix(rows)) if rows.len() == 1 && rows[0].len() == 1 => {
                        Some(&rows[0][0])
                    }
                    value => value,
                };
                let empty = dim.shape.element_count() == Some(0)
                    || matches!(control, Some(LiteralValue::Empty));
                let decoded = control.and_then(positive_axis);
                if dimension_candidate(dim) == Some(false)
                    || (!empty
                        && decoded.is_none()
                        && !matches!(
                            control,
                            None | Some(LiteralValue::Unknown | LiteralValue::Symbolic(_))
                        ))
                {
                    diagnostics.push(invalid(entry,"dimension must be a positive integer scalar or an accepted empty placeholder"));
                }
                if empty {
                    default_axis(&y.shape, true)
                } else {
                    decoded
                }
            }
        };
        if let Some(position) = x_position {
            let x = &request.arguments[position];
            if !matches!(
                x.kind,
                ValueKindFact::Numeric(NumericFact {
                    domain: NumericDomain::Real,
                    ..
                }) | ValueKindFact::Logical
                    | ValueKindFact::Unknown
            ) || x.storage == StorageFact::Sparse
            {
                diagnostics.push(invalid(
                    entry,
                    "X must be dense real sample spacing or coordinates",
                ));
            }
            if let (Some(n), Some(dim)) = (x.shape.element_count(), axis) {
                if n > 1 {
                    if let (Some(xs), Some(ys)) = (exact(&x.shape), exact(&y.shape)) {
                        if matches!(
                            TrapezoidCoordinates::classify(&xs, &ys, n, dim),
                            TrapezoidCoordinates::WrongShape | TrapezoidCoordinates::WrongLength(_)
                        ) {
                            diagnostics.push(invalid(entry,"X must be scalar, match Y, or supply one coordinate per selected-axis sample"));
                        }
                    }
                }
            }
        }
        let shape = match mode {
            Mode::Final => reduced_shape(&y.shape, axis),
            Mode::Cumulative => y.shape.clone(),
        };
        let mut output = numeric_output(y, shape);
        if x_position
            .is_some_and(|position| request.arguments[position].residency != ResidencyFact::Host)
        {
            output.residency = ResidencyFact::Unknown;
            output.storage = StorageFact::Unknown;
        }
        output
    } else {
        if request.arguments.is_empty() || request.arguments.len() > 3 {
            diagnostics.push(invalid(entry, "expected Y, Y/dim, X/Y, or X/Y/dim"));
        }
        ValueFact::unknown(DynamicReason::RuntimeValue)
    };
    finish(request, entry, vec![output], diagnostics)
}

fn exact(shape: &ShapeFact) -> Option<Vec<usize>> {
    if matches!(shape, ShapeFact::Ranked { .. }) {
        return None;
    }
    shape.known_dims()?.into_iter().collect()
}

fn dimension_candidate(arg: &ValueFact) -> Option<bool> {
    if matches!(arg.residency, ResidencyFact::Device { .. }) || arg.storage == StorageFact::Sparse {
        return Some(false);
    }
    match arg.shape.element_count()? {
        0 | 1 if arg.kind == ValueKindFact::Unknown => None,
        0 => Some(matches!(
            arg.kind,
            ValueKindFact::Numeric(NumericFact {
                domain: NumericDomain::Real,
                ..
            }) | ValueKindFact::Logical
        )),
        1 => Some(matches!(
            arg.kind,
            ValueKindFact::Numeric(NumericFact {
                domain: NumericDomain::Real,
                ..
            })
        )),
        _ => Some(false),
    }
}

fn roles(request: &CallRequest, entry: &BuiltinCatalogEntry) -> Option<TrapezoidForm> {
    TrapezoidForm::select(
        entry.descriptor,
        request.arguments.len(),
        request
            .arguments
            .first()
            .and_then(|arg| arg.shape.element_count())
            .map(|n| n == 1),
        request.arguments.get(1).and_then(dimension_candidate),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defer_ambiguous_second_arg_and_accept_singleton_dimension_literals() {
        for kind in [
            crate::NumericalReductionKind::Trapezoid,
            crate::NumericalReductionKind::CumulativeTrapezoid,
        ] {
            let entry = kind.catalog_entry();
            let y = ValueFact::proven(
                ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                }),
                ShapeFact::from(vec![Some(2), Some(3)]),
                StorageFact::Dense,
            );
            let mut arg = ValueFact::unknown(DynamicReason::RuntimeValue);
            arg.shape = ShapeFact::Scalar;
            let mut request = CallRequest {
                arguments: vec![y, arg],
                literals: Default::default(),
                outputs: runmat_types::OutputSelection::new(
                    runmat_types::RequestedOutputCount::Exactly(1),
                ),
            };
            assert!(roles(&request, entry).is_none());
            let deferred = crate::infer_catalog_call(entry, &request);
            assert!(deferred.diagnostics.is_empty());
            assert_eq!(deferred.outputs[0].shape, ShapeFact::Unknown);
            request.arguments[1] = ValueFact::scalar(request.arguments[0].kind.clone());
            for d in [0., 2.] {
                request.literals.literal_args = vec![
                    LiteralValue::Unknown,
                    LiteralValue::Vector(vec![LiteralValue::Number(d)]),
                ];
                let checked = crate::infer_catalog_call(entry, &request);
                assert_eq!(checked.diagnostics.is_empty(), d == 2.);
            }
        }
    }
}
