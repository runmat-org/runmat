//! A sign theorem for the existing, owner-resolved ordinary MEAN stages.
//! Parsing controls and determining stage order remain in fusion_contract.

use crate::builtins::common::spec::{
    FusionReductionContract, FusionReductionCount, FusionReductionEmpty, FusionReductionOperation,
};
use runmat_types::{NumericClass, NumericDomain, StorageFact, ValueFact};

pub(super) fn preserves_nonnegative_or_nan(
    input: &ValueFact,
    output: &ValueFact,
    stages: &[FusionReductionContract],
) -> bool {
    let Some(input_numeric) = input.numeric() else {
        return false;
    };
    if input_numeric.domain != NumericDomain::Real
        || !matches!(
            input_numeric.class,
            NumericClass::Single | NumericClass::Double
        )
    {
        return false;
    }
    let Some(mut shape) = input
        .shape
        .known_dims()
        .and_then(|dims| dims.into_iter().collect::<Option<Vec<_>>>())
    else {
        return false;
    };
    let mut class = input_numeric.class;
    if stages.is_empty() {
        return false;
    }
    for stage in stages {
        let mut reduced_shape = shape.clone();
        for &axis in &stage.axes {
            let Some(extent) = reduced_shape.get_mut(axis) else {
                return false;
            };
            *extent = 1;
        }
        let scalarized = reduced_shape
            .iter()
            .try_fold(1usize, |total, &extent| total.checked_mul(extent))
            == Some(1)
            && stage.output_shape == [1, 1];
        let counted = match stage.nan_mode {
            runmat_types::ReductionNaN::Include => stage.count == FusionReductionCount::SliceLength,
            runmat_types::ReductionNaN::Omit => stage.count == FusionReductionCount::NonNan,
        };
        if stage.operation != FusionReductionOperation::Mean
            || stage.input_class != class
            || stage.accumulator_class != NumericClass::Double
            || !matches!(
                stage.output_class,
                NumericClass::Single | NumericClass::Double
            )
            || stage.input_shape != shape
            || stage.empty != FusionReductionEmpty::NaN
            || !counted
            || stage.axes.is_empty()
            || stage
                .axes
                .iter()
                .any(|&axis| shape.get(axis).is_none_or(|&extent| extent == 0))
            || stage.output_shape.contains(&0)
            || !(stage.output_shape == reduced_shape || scalarized)
        {
            return false;
        }
        class = stage.output_class;
        shape.clone_from(&stage.output_shape);
    }
    if output
        .shape
        .known_dims()
        .and_then(|dims| dims.into_iter().collect::<Option<Vec<_>>>())
        != Some(shape)
    {
        return false;
    }
    output
        .numeric()
        .is_none_or(|numeric| numeric.domain == NumericDomain::Real && numeric.class == class)
}

/// The final public MEAN publication owns this carrier, independently of
/// the sign theorem. A one-element Double mean is a Num; Single publication
/// reconstructs a typed tensor even when its public shape is [1, 1].
pub(super) fn ordinary_output_storage(
    input: &ValueFact,
    output: &ValueFact,
    stages: &[FusionReductionContract],
) -> Option<StorageFact> {
    if !preserves_nonnegative_or_nan(input, output, stages) {
        return None;
    }
    let last = stages.last()?;
    let elements = last
        .output_shape
        .iter()
        .try_fold(1_usize, |total, extent| total.checked_mul(*extent))?;
    Some(
        if last.output_class == NumericClass::Double && elements == 1 {
            StorageFact::Scalar
        } else {
            StorageFact::Dense
        },
    )
}

#[cfg(test)]
#[path = "fusion_sign_tests.rs"]
mod tests;
