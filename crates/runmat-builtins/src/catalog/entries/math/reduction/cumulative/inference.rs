use super::{CumulativeControl, CumulativeKind, ScanArgument};
use crate::BuiltinCatalogEntry;
use runmat_types::{
    infer_call, AliasFact, CallContract, CallInference, CallRequest, DynamicReason,
    InferenceDiagnostic, LiteralValue, NumericClass, NumericDomain, NumericFact, ResidencyFact,
    StorageFact, ValueFact, ValueKindFact,
};

pub(super) fn infer(
    kind: CumulativeKind,
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let mut diagnostics = Vec::new();
    if let Err(message) = controls(kind, request) {
        diagnostics.push(InferenceDiagnostic::error(
            entry.descriptor.errors[0].code,
            message,
        ));
    }
    let output = match request.arguments.first() {
        Some(input)
            if match kind {
                CumulativeKind::Sum => crate::catalog::inference::is_duration(input),
                CumulativeKind::Minimum | CumulativeKind::Maximum => {
                    crate::catalog::inference::is_temporal(input)
                }
                CumulativeKind::Product => false,
            } =>
        {
            input.clone()
        }
        Some(input)
            if input.storage != StorageFact::Sparse || matches!(kind, CumulativeKind::Sum) =>
        {
            let numeric = match input.kind {
                ValueKindFact::Numeric(value)
                    if !(value.class.integer_class().is_some()
                        && value.domain == NumericDomain::Complex) =>
                {
                    Some(value)
                }
                ValueKindFact::Logical => Some(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                }),
                ValueKindFact::Unknown => None,
                _ => {
                    diagnostics.push(InferenceDiagnostic::error(
                        entry.descriptor.errors[1].code,
                        "expected a numeric or logical array without complex integer storage",
                    ));
                    None
                }
            };
            match numeric {
                Some(numeric) => {
                    let mut result = input.clone();
                    result.kind = ValueKindFact::Numeric(numeric);
                    if input.storage != StorageFact::Sparse {
                        crate::catalog::inference::materialize(&mut result);
                    }
                    result.alias = AliasFact::Unknown;
                    if !matches!(input.residency, ResidencyFact::Host) {
                        result.residency = ResidencyFact::Unknown;
                    }
                    result
                }
                None => {
                    let mut result = ValueFact::unknown(DynamicReason::RuntimeValue);
                    result.shape = input.shape.clone();
                    result
                }
            }
        }
        Some(_) => {
            diagnostics.push(InferenceDiagnostic::error(
                entry.descriptor.errors[1].code,
                "sparse cumulative inputs are unsupported",
            ));
            ValueFact::unknown(DynamicReason::RuntimeValue)
        }
        None => ValueFact::unknown(DynamicReason::RuntimeValue),
    };
    let outputs = if kind.has_indices() {
        let mut indices = output.clone();
        indices.kind = ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        });
        vec![output, indices]
    } else {
        vec![output]
    };
    let mut contract = CallContract::fixed(outputs);
    contract.effects = entry.contract.effect_set();
    contract.capabilities = entry.contract.capability_set();
    let mut inferred = infer_call(&contract, request);
    inferred.diagnostics.extend(diagnostics);
    inferred
}

fn scan_argument(
    fact: &ValueFact,
    literal: Option<&LiteralValue>,
) -> Result<ScanArgument, &'static str> {
    use ScanArgument::*;
    let invalid = "invalid cumulative scan control";
    match literal {
        Some(LiteralValue::Empty) => return Ok(Empty),
        Some(LiteralValue::Vector(values)) if values.is_empty() => return Ok(Empty),
        Some(value @ LiteralValue::Integer { .. }) => {
            return value
                .integer_value_i128()
                .and_then(|n| usize::try_from(n).ok())
                .map(Dimension)
                .ok_or(invalid);
        }
        Some(value @ (LiteralValue::Number(_) | LiteralValue::Real { .. })) => {
            return crate::ResolveContext::numeric_from_literal(value)
                .and_then(|n| runmat_types::dimension::decode_scalar_dimension(n, false).ok())
                .map(Dimension)
                .ok_or(invalid);
        }
        None | Some(LiteralValue::Unknown | LiteralValue::Symbolic(_)) => {}
        Some(value) => {
            return CumulativeControl::from_literal(value)
                .map(ScanArgument::Option)
                .ok_or(invalid)
        }
    }
    let count = fact.shape.element_count();
    match fact.kind {
        ValueKindFact::Unknown => Ok(Unknown),
        ValueKindFact::Character => {
            if fact.shape.known_dims().is_some_and(|dims| {
                dims.len() > 2 || dims.first().is_some_and(|n| n.is_some_and(|n| n != 1))
            }) {
                Err(invalid)
            } else {
                Ok(UnknownText)
            }
        }
        ValueKindFact::String if count.is_none_or(|n| n == 1) => Ok(UnknownText),
        ValueKindFact::Numeric(NumericFact {
            domain: NumericDomain::Real,
            ..
        })
        | ValueKindFact::Logical
            if count == Some(0)
                && fact.storage != StorageFact::Sparse
                && !matches!(
                    fact.residency,
                    ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
                ) =>
        {
            Ok(Empty)
        }
        ValueKindFact::Numeric(n)
            if n.domain != NumericDomain::Complex
                && fact.storage != StorageFact::Sparse
                && !matches!(
                    fact.residency,
                    ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
                ) =>
        {
            match count {
                Some(1) => Ok(UnknownDimension),
                None => Ok(Unknown),
                _ => Err(invalid),
            }
        }
        ValueKindFact::Logical if count.is_none() => Ok(Empty),
        _ => Err(invalid),
    }
}

fn controls(kind: CumulativeKind, request: &CallRequest) -> Result<(), &'static str> {
    let mut controls = [ScanArgument::Unknown; 4];
    let Some((_, tail)) = request.arguments.split_first() else {
        return Err("cumulative scan requires an input");
    };
    if tail.len() > controls.len() {
        return Err("too many cumulative scan controls");
    }
    for (i, fact) in tail.iter().enumerate() {
        controls[i] = scan_argument(fact, request.literals.literal_args.get(i + 1))?;
    }
    kind.bind_scan(
        &controls[..tail.len()],
        request.outputs.requested.known_count().unwrap_or(1),
    )?;
    Ok(())
}
