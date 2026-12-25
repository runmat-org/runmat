//! Native output geometry/class envelopes of domain-promoting operation owners.
//! Unknown catalog kind stays unknown: this bounds both possible allocations.
use crate::builtins::common::spec::FusionHostOutputDomain;
use runmat_builtins::BuiltinPreparationOperation;
use runmat_types::{NumericClass, NumericDomain, ValueFact, ValueKindFact};

pub struct PromotingOutput {
    pub shape: Vec<usize>,
    pub class: NumericClass,
    pub domain: FusionHostOutputDomain,
}

pub fn promoting_output(
    operation: BuiltinPreparationOperation,
    inputs: &[ValueFact],
    inferred: &ValueFact,
) -> Option<PromotingOutput> {
    let native = |fact: &ValueFact| {
        let numeric = fact.numeric()?;
        (numeric.domain == NumericDomain::Real
            && matches!(numeric.class, NumericClass::Single | NumericClass::Double))
        .then_some(numeric.class)
    };
    let dims = |fact: &ValueFact| {
        fact.shape
            .known_dims()?
            .into_iter()
            .collect::<Option<Vec<_>>>()
    };
    let (shape, class) = match (operation, inputs) {
        (BuiltinPreparationOperation::RealUnary(_), [input]) => (dims(input)?, native(input)?),
        (BuiltinPreparationOperation::RealPower, [left, right]) => {
            let left_shape = dims(left)?;
            let right_shape = dims(right)?;
            let plan =
                crate::builtins::common::broadcast::BroadcastPlan::new(&left_shape, &right_shape)
                    .ok()?;
            let mode = runmat_accelerate_api::RealPowerArithmeticMode::for_classes(
                native(left)?,
                native(right)?,
            )?;
            (plan.output_shape().to_vec(), mode.output_class())
        }
        _ => return None,
    };
    if dims(inferred)? != shape {
        return None;
    }
    let domain = match &inferred.kind {
        ValueKindFact::Unknown => FusionHostOutputDomain::RealOrComplex,
        ValueKindFact::Numeric(numeric) if numeric.class == class => {
            FusionHostOutputDomain::Exact(numeric.domain)
        }
        _ => return None,
    };
    Some(PromotingOutput {
        shape,
        class,
        domain,
    })
}

#[cfg(test)]
mod tests;
