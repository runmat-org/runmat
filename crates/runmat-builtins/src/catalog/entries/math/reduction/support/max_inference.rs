use super::super::max::{MaxComparisonMethod, MaxControl};
use super::numeric_inference::{
    admitted_literal_controls_with_axis_policy, AxisSelectionPolicy, EmptyAxesPolicy,
    KnownControls, LiteralReductionControl,
};
use crate::ResolveContext;
use runmat_types::LiteralValue;

pub(crate) fn admitted_max_reduction_controls(
    argument_count: usize,
    context: &ResolveContext,
    option_start: usize,
) -> Option<KnownControls> {
    admitted_literal_controls_with_axis_policy(
        argument_count,
        context,
        max_literal_control,
        None,
        option_start,
        EmptyAxesPolicy::Default,
        AxisSelectionPolicy::Once,
    )
}

pub(crate) fn admitted_max_pairwise_options(
    argument_count: usize,
    context: &ResolveContext,
) -> bool {
    let mut index = 2;
    while index < argument_count {
        match context
            .literal_args
            .get(index)
            .and_then(MaxControl::from_literal)
        {
            Some(MaxControl::Missing(_)) => index += 1,
            Some(MaxControl::ComparisonMethod)
                if context
                    .literal_args
                    .get(index + 1)
                    .and_then(MaxComparisonMethod::from_literal)
                    .is_some() =>
            {
                index += 2;
            }
            _ => return false,
        }
    }
    true
}

fn max_literal_control(literal: &LiteralValue) -> Option<LiteralReductionControl> {
    Some(match MaxControl::from_literal(literal)? {
        MaxControl::All => LiteralReductionControl::All,
        MaxControl::Linear => LiteralReductionControl::LinearIndex,
        MaxControl::Missing(_) => LiteralReductionControl::Missing,
        MaxControl::ComparisonMethod => LiteralReductionControl::RequiresRuntimeValue,
    })
}
