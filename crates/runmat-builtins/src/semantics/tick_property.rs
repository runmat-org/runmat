//! Tick angle and format queries and assignments share their published signatures.
use crate::{BuiltinCatalogEntry, BuiltinParamType, BuiltinSignatureDescriptor};
use runmat_types::*;

fn scalar_possible(shape: &ShapeFact) -> bool {
    !matches!(shape, ShapeFact::Shaped {dims} if dims.iter().any(|d| matches!(d, DimensionFact::Known(n) if *n != 1)))
}

fn finite(literal: &LiteralValue) -> bool {
    let value = match literal {
        LiteralValue::Vector(v) if v.len() == 1 => &v[0],
        LiteralValue::Matrix(rows) if rows.len() == 1 && rows[0].len() == 1 => &rows[0][0],
        value => value,
    };
    LiteralContext::numeric_from_literal(value).is_none_or(f64::is_finite)
}

pub(crate) fn accepts(
    query: bool,
    ty: BuiltinParamType,
    arg: &ValueFact,
    literal: Option<&LiteralValue>,
) -> bool {
    if matches!(
        arg.residency,
        ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
    ) || arg.storage == StorageFact::Sparse
    {
        return false;
    }
    let valid_number = || literal.is_none_or(finite);
    match (ty, &arg.kind) {
        (_, ValueKindFact::Unknown) => true,
        (BuiltinParamType::AxesHandle, ValueKindFact::Object(_)) => {
            !crate::known_invalid_scalar_object_handle(arg, &[standard::AXES])
        }
        (BuiltinParamType::AxesHandle, ValueKindFact::Numeric(n)) => {
            n.domain == NumericDomain::Real
                && valid_number()
                && if query {
                    scalar_possible(&arg.shape)
                } else {
                    !matches!(&arg.shape, ShapeFact::Shaped {dims} if dims.contains(&DimensionFact::Known(0)))
                }
        }
        (BuiltinParamType::NumericArray, ValueKindFact::Numeric(n)) => {
            n.domain == NumericDomain::Real
        }
        (BuiltinParamType::NumericScalar, ValueKindFact::Numeric(n)) => {
            n.domain == NumericDomain::Real && scalar_possible(&arg.shape) && valid_number()
        }
        (BuiltinParamType::StringScalar, ValueKindFact::String | ValueKindFact::Character) => {
            !crate::known_invalid_text_scalar(arg)
        }
        _ => false,
    }
}

/// Leave numeric aliases and angles ambiguous until the axes registry resolves them.
pub fn candidates<'a>(
    entry: &'a BuiltinCatalogEntry,
    arguments: &'a [ValueFact],
    literals: &'a [LiteralValue],
) -> impl Iterator<Item = &'static BuiltinSignatureDescriptor> + 'a {
    entry.descriptor.signatures.iter().filter(move |form| {
        form.inputs.len() == arguments.len()
            && form
                .inputs
                .iter()
                .zip(arguments)
                .enumerate()
                .all(|(i, (param, arg))| {
                    accepts(form.inputs.len() == 1, param.ty, arg, literals.get(i))
                })
    })
}
