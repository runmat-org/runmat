//! An optional array can still select a default when an extent is unknown.
//! The caller chooses the representations its runtime parser accepts.
use runmat_types::{
    CallRequest, LiteralValue, NumericDomain, StorageFact, ValueFact, ValueKindFact,
};

#[derive(Clone, Copy)]
pub(super) enum Placeholder {
    Real,
    Numeric,
    NumericOrLogical,
    Iterative,
    Statistics,
}

impl Placeholder {
    pub(super) fn possible(self, request: &CallRequest, index: usize, value: &ValueFact) -> bool {
        if !value.shape.may_be_empty() || matches!(value.storage, StorageFact::Scalar) {
            return false;
        }
        match request.literals.literal_args.get(index) {
            Some(LiteralValue::Vector(v)) if v.is_empty() => (),
            Some(LiteralValue::Matrix(rows)) if rows.iter().all(Vec::is_empty) => (),
            Some(LiteralValue::Empty | LiteralValue::Unknown | LiteralValue::Symbolic(_))
            | None => (),
            _ => return false,
        }
        if matches!(value.storage, StorageFact::Sparse) {
            return matches!(self, Self::Iterative)
                && matches!(
                    value.kind,
                    ValueKindFact::Numeric(_) | ValueKindFact::Unknown
                )
                && value.shape.known_dims().is_none_or(|dims| {
                    dims.len() == 2 && dims.iter().all(|n| n.is_none_or(|n| n == 0))
                });
        }
        if matches!(value.kind, ValueKindFact::Cell(_)) {
            return matches!(self, Self::Statistics);
        }
        if matches!(value.storage, StorageFact::Opaque) {
            return false;
        }
        match value.kind {
            ValueKindFact::Unknown => true,
            ValueKindFact::Numeric(fact) => {
                fact.domain == NumericDomain::Real || !matches!(self, Self::Real | Self::Statistics)
            }
            ValueKindFact::Logical => matches!(self, Self::NumericOrLogical | Self::Statistics),
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Placeholder;
    use crate::{builtin_catalog_entries, infer_catalog_call};
    use runmat_types::*;

    fn request(n: usize, index: usize, shape: ShapeFact) -> CallRequest {
        let mut arguments = vec![ValueFact::unknown(DynamicReason::RuntimeValue); n];
        arguments[index] = ValueFact::proven(
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            }),
            shape,
            StorageFact::Dense,
        );
        CallRequest {
            arguments,
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(1)),
        }
    }

    #[test]
    fn optional_arrays_defer_only_while_empty_is_possible() {
        for (name, n, index) in [
            ("gmres", 3, 2),
            ("hilbert", 2, 1),
            ("unwrap", 2, 1),
            ("unwrap", 3, 2),
            ("polyval", 3, 2),
            ("fmincon", 9, 8),
            ("fminimax", 9, 8),
            ("fgoalattain", 11, 10),
            ("fminsearch", 3, 2),
            ("coneprog", 2, 1),
            ("intlinprog", 10, 9),
            ("optimset", 3, 0),
        ] {
            let entry = builtin_catalog_entries()
                .iter()
                .find(|e| e.identity.name == name)
                .unwrap();
            for extent in [Some(0), None, Some(2)] {
                let r = request(n, index, ShapeFact::from(vec![Some(2), extent]));
                let out = infer_catalog_call(entry, &r);
                let error = out
                    .diagnostics
                    .iter()
                    .any(|d| matches!(d.severity, InferenceSeverity::Error));
                assert_eq!(
                    error,
                    extent == Some(2),
                    "{name} {index} {extent:?} {:?}",
                    out.diagnostics
                );
            }
        }
    }

    #[test]
    fn placeholder_grammar_respects_literals_storage_and_class() {
        let mut r = request(1, 0, ShapeFact::Unknown);
        r.literals = LiteralContext::new(vec![LiteralValue::Number(-1.)]);
        assert!(!Placeholder::Real.possible(&r, 0, &r.arguments[0]));
        r.literals = LiteralContext::default();
        r.arguments[0].storage = StorageFact::Sparse;
        assert!(!Placeholder::Real.possible(&r, 0, &r.arguments[0]));
        assert!(Placeholder::Iterative.possible(&r, 0, &r.arguments[0]));
        r.arguments[0].shape = ShapeFact::from(vec![None, Some(2)]);
        assert!(!Placeholder::Iterative.possible(&r, 0, &r.arguments[0]));
        r.arguments[0].storage = StorageFact::Dense;
        r.arguments[0].kind = ValueKindFact::Logical;
        assert!(!Placeholder::Numeric.possible(&r, 0, &r.arguments[0]));
        assert!(!Placeholder::Iterative.possible(&r, 0, &r.arguments[0]));
        assert!(Placeholder::NumericOrLogical.possible(&r, 0, &r.arguments[0]));
        assert!(Placeholder::Statistics.possible(&r, 0, &r.arguments[0]));
    }
}
