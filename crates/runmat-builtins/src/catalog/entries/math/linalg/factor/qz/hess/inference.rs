use crate::catalog::entries::math::linalg::factor::inference::{
    dimensions, extent, matrix_shape, schur_operand,
};
use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::BuiltinCatalogEntry;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, NumericClass, NumericDomain, NumericFact,
    ResidencyFact, StorageFact, ValueFact, ValueKindFact,
};

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.is_empty() || request.arguments.len() > 2 {
        diagnostics.push(argument_error(
            "RM.HESS.INVALID_INPUT",
            "hess expects A or A,B",
            0,
        ));
    }
    for (index, argument) in request.arguments.iter().take(2).enumerate() {
        // hess reduces sparse operands through their dense values.
        let mut operand = argument.clone();
        if operand.storage == StorageFact::Sparse {
            operand.storage = StorageFact::Dense;
        }
        diagnostics.extend(schur_operand(&operand, index, "RM.HESS.INVALID_INPUT"));
    }
    let a = request
        .arguments
        .first()
        .cloned()
        .unwrap_or_else(|| ValueFact::unknown(DynamicReason::RuntimeValue));
    if let Some(b) = request.arguments.get(1) {
        if let (Some((Some(ar), Some(ac))), Some((Some(br), Some(bc)))) =
            (dimensions(&a), dimensions(b))
        {
            if ar != br || ac != bc {
                diagnostics.push(argument_error(
                    "RM.HESS.INVALID_INPUT",
                    "hess matrix dimensions must agree",
                    1,
                ));
            }
        }
    }
    let mut output = ValueFact::unknown(DynamicReason::RuntimeValue);
    output.shape = matrix_shape(extent(&a), extent(&a));
    output.storage = StorageFact::Dense;
    output.residency = ResidencyFact::Host;
    // MATLAB combines single and double operands in single precision.
    let mut class = NumericClass::Double;
    let mut domain = NumericDomain::Real;
    let known = !request.arguments.is_empty()
        && request.arguments.iter().take(2).all(|a| {
            if let ValueKindFact::Numeric(n) = &a.kind {
                if n.class == NumericClass::Single {
                    class = NumericClass::Single;
                }
                if n.domain == NumericDomain::Complex {
                    domain = NumericDomain::Complex;
                }
                matches!(n.class, NumericClass::Single | NumericClass::Double)
            } else {
                false
            }
        });
    if known {
        output.kind = ValueKindFact::Numeric(NumericFact { class, domain });
    }
    let count = if request.arguments.len() == 2 { 4 } else { 2 };
    finish_fixed_outputs(entry, request, vec![output; count], diagnostics)
}
