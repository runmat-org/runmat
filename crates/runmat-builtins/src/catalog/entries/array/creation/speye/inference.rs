use crate::catalog::inference::{argument_error, finish_fixed, literal_text, numeric_kind};
use crate::{BuiltinCatalogEntry, SparseIdentityArg as Arg, SparseIdentityPlan, SparseStorageType};
use runmat_types::{
    CallInference, CallRequest, DynamicReason, LiteralContext, LiteralValue as L, NumericClass,
    NumericDomain, ResidencyFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

fn extent(value: &L) -> Result<Option<usize>, &'static str> {
    match value {
        L::Unknown | L::Symbolic(_) => Ok(None),
        L::Integer { .. } => Arg::integer(
            value
                .integer_value_i128()
                .ok_or("invalid integer dimension")?,
        )
        .map(Some),
        L::Bool(v) => Ok(Some(usize::from(*v))),
        _ => Arg::number(
            LiteralContext::numeric_from_literal(value).ok_or("expected a real dimension")?,
        )
        .map(Some),
    }
}

fn argument(fact: &ValueFact, literal: Option<&L>) -> Result<Arg, &'static str> {
    if matches!(
        fact.residency,
        ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
    ) {
        return Err("sparse identity dimensions and storage types must be on the host");
    }
    if let Some(text) = literal.and_then(literal_text) {
        return SparseStorageType::parse(&text)
            .map(|s| Arg::Storage(Some(s)))
            .ok_or("expected double, single or logical");
    }
    match literal {
        Some(L::Vector(items)) => {
            return match items.as_slice() {
                [n] => Ok(Arg::Scalar(extent(n)?)),
                [m, n] => Ok(Arg::Pair([extent(m)?, extent(n)?])),
                _ => Err("size vectors require one or two elements"),
            }
        }
        Some(L::Matrix(rows)) => {
            return match rows.as_slice() {
                [row] => match row.as_slice() {
                    [n] => Ok(Arg::Scalar(extent(n)?)),
                    [m, n] => Ok(Arg::Pair([extent(m)?, extent(n)?])),
                    _ => Err("size vectors require one or two elements"),
                },
                [m, n] if m.len() == 1 && n.len() == 1 => {
                    Ok(Arg::Pair([extent(&m[0])?, extent(&n[0])?]))
                }
                _ => Err("expected a row or column size vector"),
            }
        }
        None | Some(L::Unknown | L::Symbolic(_)) => {}
        Some(x) => return Ok(Arg::Scalar(extent(x)?)),
    }
    match &fact.kind {
        ValueKindFact::Unknown => Ok(Arg::Unknown),
        ValueKindFact::Character => Ok(Arg::Storage(None)),
        ValueKindFact::String if !fact.shape.is_definitely_nonscalar() => Ok(Arg::Storage(None)),
        ValueKindFact::Numeric(n) if n.domain != NumericDomain::Real => {
            Err("expected real dimensions")
        }
        ValueKindFact::Numeric(_) | ValueKindFact::Logical => match fact.shape.element_count() {
            Some(1) => Ok(Arg::Scalar(None)),
            Some(2)
                if fact.shape.rank().is_none_or(|r| r <= 2)
                    && (!matches!(fact.kind, ValueKindFact::Logical)
                        || fact.storage != StorageFact::Dense) =>
            {
                Ok(Arg::Pair([None; 2]))
            }
            None => Ok(Arg::UnknownSize),
            _ => Err("expected a scalar dimension or a size pair"),
        },
        _ => Err("expected numeric dimensions or a storage name"),
    }
}

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut output = ValueFact::unknown(DynamicReason::RuntimeValue);
    let mut diagnostics = Vec::new();
    let args: Result<Vec<_>, _> = request
        .arguments
        .iter()
        .enumerate()
        .map(|(i, fact)| {
            argument(fact, request.literals.literal_args.get(i)).map_err(|message| (i, message))
        })
        .collect();
    match args.and_then(|args| {
        SparseIdentityPlan::select(&args).map_err(|message| (args.len().saturating_sub(1), message))
    }) {
        Err((i, message)) => diagnostics.push(argument_error("RM-SPEYE-ARGUMENT", message, i)),
        Ok(plan) => {
            output.kind = match plan.storage {
                Some(SparseStorageType::Double) => {
                    numeric_kind(NumericClass::Double, NumericDomain::Real)
                }
                Some(SparseStorageType::Single) => {
                    numeric_kind(NumericClass::Single, NumericDomain::Real)
                }
                Some(SparseStorageType::Logical) => ValueKindFact::Logical,
                None => ValueKindFact::Unknown,
            };
            output.shape = ShapeFact::from(plan.dimensions.to_vec());
            output.storage = StorageFact::Sparse;
            output.residency = ResidencyFact::Host;
        }
    }
    finish_fixed(entry, request, output, diagnostics)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sparse_identity_only_commits_to_common_facts() {
        use SparseStorageType::*;
        let dynamic = SparseIdentityPlan::select(&[Arg::Unknown]).unwrap();
        assert_eq!(dynamic.signature, None);
        assert_eq!(dynamic.dimensions, [None, None]);
        assert_eq!(dynamic.storage, None);
        let partial = SparseIdentityPlan::select(&[Arg::Scalar(Some(3)), Arg::Unknown]).unwrap();
        assert_eq!(partial.dimensions, [Some(3), None]);
        assert_eq!(partial.storage, None);
        let unknown_class = SparseIdentityPlan::select(&[Arg::Storage(None)]).unwrap();
        assert_eq!(unknown_class.dimensions, [Some(1), Some(1)]);
        assert_eq!(unknown_class.storage, None);
        let pair = SparseIdentityPlan::select(&[Arg::Pair([None, Some(5)])]).unwrap();
        assert_eq!(pair.dimensions, [None, Some(5)]);
        assert_eq!(pair.storage, Some(Double));
        assert!(SparseIdentityPlan::select(&[Arg::Pair([Some(usize::MAX), Some(2)])]).is_err());
        assert!(SparseIdentityPlan::select(&[Arg::Pair([None, Some(usize::MAX)])]).is_err());
        assert_eq!(Arg::integer(i128::MIN), Ok(0));
        if usize::BITS > 53 {
            assert_eq!(
                Arg::integer((1_i128 << 53) + 1).unwrap() as i128,
                (1_i128 << 53) + 1
            );
        }
    }
}
