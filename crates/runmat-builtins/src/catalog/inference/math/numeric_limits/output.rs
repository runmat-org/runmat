use crate::NumericLimitRule;
use runmat_types::{
    standard, DynamicReason, InferenceDiagnostic, NumericClass, NumericDomain, NumericFact,
    ResidencyFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

use super::super::super::{argument_error, intrinsic_half_fact};

pub(super) fn default(rule: NumericLimitRule) -> ValueFact {
    let class = match rule {
        NumericLimitRule::Integer(_) => NumericClass::Int32,
        NumericLimitRule::Floating(_) => NumericClass::Double,
    };
    scalar(class, NumericDomain::Real)
}

pub(super) fn accepts(rule: NumericLimitRule, class: NumericClass) -> bool {
    match rule {
        NumericLimitRule::Integer(_) => class.integer_class().is_some(),
        NumericLimitRule::Floating(_) => {
            matches!(class, NumericClass::Double | NumericClass::Single)
        }
    }
}

pub(super) fn scalar(class: NumericClass, domain: NumericDomain) -> ValueFact {
    let mut output = ValueFact::scalar(ValueKindFact::Numeric(NumericFact { class, domain }));
    if class == NumericClass::Single
        || (class.integer_class().is_some() && domain == NumericDomain::Complex)
    {
        output.storage = StorageFact::Dense;
    }
    output
}

pub(super) fn is_half(value: &ValueFact) -> bool {
    matches!(
        &value.kind, ValueKindFact::Object(object)
            if object.runtime_class.as_ref().is_some_and(|class| class.is(standard::HALF))
    )
}

pub(super) fn supports_half(value: &ValueFact) -> bool {
    value.storage != StorageFact::Sparse
        && !matches!(
            value.residency,
            ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
        )
}

pub(super) fn half_scalar() -> ValueFact {
    intrinsic_half_fact(ShapeFact::from(vec![Some(1), Some(1)]))
}

pub(super) fn like(
    rule: NumericLimitRule,
    prototype: &ValueFact,
    builtin: &str,
    diagnostics: &mut Vec<InferenceDiagnostic>,
) -> ValueFact {
    if matches!(rule, NumericLimitRule::Floating(_)) && is_half(prototype) {
        if supports_half(prototype) {
            return half_scalar();
        }
        diagnostics.push(argument_error(
            "RM-CATALOG-NUMERIC-LIMIT-PROTOTYPE",
            format!("{builtin} requires a dense host half prototype"),
            1,
        ));
        return ValueFact::unknown(DynamicReason::UnsupportedRepresentation);
    }
    let ValueKindFact::Numeric(numeric) = prototype.kind else {
        if !matches!(prototype.kind, ValueKindFact::Unknown) {
            diagnostics.push(argument_error(
                "RM-CATALOG-NUMERIC-LIMIT-PROTOTYPE",
                format!("{builtin} requires a numeric prototype"),
                1,
            ));
        }
        return ValueFact::unknown(DynamicReason::RuntimeValue);
    };
    if !accepts(rule, numeric.class)
        || matches!(rule, NumericLimitRule::Integer(_))
            && matches!(prototype.storage, StorageFact::Sparse)
    {
        diagnostics.push(argument_error(
            "RM-CATALOG-NUMERIC-LIMIT-PROTOTYPE",
            format!("{builtin} does not support this prototype representation"),
            1,
        ));
        return ValueFact::unknown(DynamicReason::UnsupportedRepresentation);
    }

    let mut output = scalar(numeric.class, numeric.domain);
    output.storage = match (&prototype.residency, prototype.storage) {
        (runmat_types::ResidencyFact::Device { .. }, _) => StorageFact::Opaque,
        (runmat_types::ResidencyFact::Host, StorageFact::Sparse) => StorageFact::Sparse,
        (runmat_types::ResidencyFact::Host, StorageFact::Scalar | StorageFact::Dense) => {
            output.storage
        }
        _ => StorageFact::Unknown,
    };
    output.residency = prototype.residency.clone();
    output
}
