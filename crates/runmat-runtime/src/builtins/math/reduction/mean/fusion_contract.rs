use super::*;
use crate::builtins::common::spec::{
    checked_reduction_elements, FusionReductionContext, FusionReductionContract,
    FusionReductionControls, FusionReductionCount, FusionReductionDeclaration,
    FusionReductionEmpty, FusionReductionOperation, FusionReductionPrepareFuture,
    FusionReductionTies, PreparedFusionReduction,
};
use crate::builtins::common::spec::{
    reduction_layout, reduction_sum_bytes, FusionReductionPreparationQuery,
    FusionReductionPreparationQuote, ReductionAxisPlan, ReductionDimensions,
};
use runmat_types::NumericClass;

pub(super) const DECLARATION: FusionReductionDeclaration = FusionReductionDeclaration {
    revision: 6,
    operation: FusionReductionOperation::Mean,
    prepare,
    resources,
};
fn prepare(controls: FusionReductionControls<'_>) -> FusionReductionPrepareFuture<'_> {
    Box::pin(prepare_impl(controls))
}
async fn prepare_impl(
    controls: FusionReductionControls<'_>,
) -> BuiltinResult<Option<Box<dyn PreparedFusionReduction>>> {
    if let Some(plan) = lexical_plan(&controls) {
        return Ok(Some(Box::new(Prepared(plan.materialize()?))));
    }
    if !controls.supported() {
        return Ok(None);
    }
    let parsed = parse_arguments(crate::call::FunctionArgumentView::from_slice(
        controls.values,
    ))
    .await?;
    if parsed.weights.is_some() {
        return Ok(None);
    }
    Ok(Some(
        Box::new(Prepared(parsed)) as Box<dyn PreparedFusionReduction>
    ))
}

struct Plan<'a> {
    axes: ReductionAxisPlan<'a>,
    nan_mode: ReductionNaN,
    output: OutputTemplate,
}
fn lexical_plan<'a>(controls: &FusionReductionControls<'a>) -> Option<Plan<'a>> {
    if !controls.supported() {
        return None;
    }
    let mut plan = Plan {
        axes: ReductionAxisPlan::Auto,
        nan_mode: ReductionNaN::Include,
        output: OutputTemplate::Default,
    };
    let mut axes_set = false;
    let mut output_set = false;
    for value in controls.values {
        let control = match value {
            Value::String(runmat_value::StringElement::Text(text)) => {
                MeanControl::from_public_option(text)
            }
            Value::StringArray(array)
                if array.data().len() == 1 && !array.data()[0].is_missing() =>
            {
                MeanControl::from_public_option(
                    array.data()[0]
                        .text_ref()
                        .expect("checked nonmissing scalar string"),
                )
            }
            Value::CharArray(array) if array.rows == 1 => {
                MeanControl::from_public_code_units(array.data().iter().map(|unit| unit.raw()))
            }
            _ => None,
        };
        if let Some(control) = control {
            match control {
                MeanControl::Weights => return None,
                MeanControl::Missing(mode) => plan.nan_mode = mode,
                MeanControl::All => {
                    if axes_set && !plan.axes.is_auto() {
                        return None;
                    }
                    plan.axes = ReductionAxisPlan::All;
                    axes_set = true;
                }
                MeanControl::Output(output) => {
                    if output_set {
                        return None;
                    }
                    plan.output = output;
                    output_set = true;
                }
            }
        } else {
            if axes_set && !plan.axes.is_auto() {
                return None;
            }
            plan.axes = ReductionAxisPlan::Dimensions(ReductionDimensions::parse(value, true)?);
            axes_set = true;
        }
    }
    Some(plan)
}
impl Plan<'_> {
    fn materialize(self) -> BuiltinResult<ParsedArguments> {
        let axes = match self.axes {
            ReductionAxisPlan::Auto => MeanAxes::Default,
            ReductionAxisPlan::Dim(dimension) => MeanAxes::Dim(dimension),
            ReductionAxisPlan::All => MeanAxes::All,
            ReductionAxisPlan::Dimensions(dimensions) => {
                let mut values = dimensions.materialize()?;
                match values.len() {
                    0 => MeanAxes::Default,
                    1 => MeanAxes::Dim(values.pop().expect("one axis")),
                    _ => MeanAxes::Vec(values),
                }
            }
        };
        Ok(ParsedArguments {
            axes,
            nan_mode: self.nan_mode,
            output: self.output,
            weights: None,
        })
    }
}
fn resources(
    query: FusionReductionPreparationQuery<'_>,
) -> Option<FusionReductionPreparationQuote> {
    let rank = query.input_rank_upper.max(2);
    let (dimensions, retained_axes, temporary_scalar_axis, all_axes) =
        match lexical_plan(&query.controls) {
            Some(plan) => (
                plan.axes.retained_len().max(1),
                if plan.axes.retained_len() > 1 {
                    plan.axes.retained_len()
                } else {
                    0
                },
                usize::from(plan.axes.retained_len() == 1),
                matches!(plan.axes, ReductionAxisPlan::All),
            ),
            // The ordinary scalar-axis parser may allocate its one-element
            // dimension worklist before returning the original typed diagnostic.
            None if query.controls.supported()
                && crate::builtins::common::spec::reduction_rejected_scalar_axis(
                    query.controls.values,
                ) =>
            {
                (1, 0, 1, false)
            }
            None => return None,
        };
    let stages = dimensions;
    let mut retained = reduction_layout::<FusionReductionContract>(stages)?;
    // Each actual stage owns input shape, output shape, and axes. All-axes
    // uses rank axes; other stages use one. Rank is the captured shape bound.
    let axis_count = if all_axes { rank } else { 1 };
    let stage_backing = reduction_sum_bytes(&[
        reduction_layout::<usize>(rank)?,
        reduction_layout::<usize>(rank)?,
        reduction_layout::<usize>(axis_count)?,
    ])?;
    retained = retained.checked_add(stage_backing.checked_mul(u64::try_from(stages).ok()?)?)?;
    Some(FusionReductionPreparationQuote {
        prepare_scratch_bytes: reduction_sum_bytes(&[
            u64::try_from(std::mem::size_of_val(&prepare_impl(query.controls))).ok()?,
            reduction_layout::<usize>(temporary_scalar_axis)?,
        ])?,
        prepared_retained_bytes: reduction_sum_bytes(&[
            reduction_layout::<Prepared>(1)?,
            reduction_layout::<usize>(retained_axes)?,
        ])?,
        // Vecdim sort copy and mapped Option worklist; current-shape carry
        // and pre-publication output overlap.
        resolve_scratch_bytes: reduction_sum_bytes(&[
            reduction_layout::<usize>(retained_axes)?,
            reduction_layout::<Option<usize>>(dimensions)?,
            reduction_layout::<usize>(rank)?,
            reduction_layout::<usize>(rank)?,
        ])?,
        contract_retained_bytes: retained,
    })
}

struct Prepared(ParsedArguments);
impl PreparedFusionReduction for Prepared {
    fn publication_storage(
        &self,
        input: &runmat_types::ValueFact,
        output: &runmat_types::ValueFact,
        stages: &[FusionReductionContract],
    ) -> Option<runmat_types::StorageFact> {
        // These checks use represented ordinary geometry/classes and the
        // public carrier only; they do not assume nonnegative input payloads.
        if !matches!(
            input.storage,
            runmat_types::StorageFact::Dense | runmat_types::StorageFact::Scalar
        ) {
            return None;
        }
        super::fusion_sign::ordinary_output_storage(input, output, stages)
    }

    fn nonnegative_output_storage(
        &self,
        input: &runmat_types::ValueFact,
        output: &runmat_types::ValueFact,
        stages: &[FusionReductionContract],
    ) -> Option<runmat_types::StorageFact> {
        super::fusion_sign::ordinary_output_storage(input, output, stages)
    }

    fn resolve(
        &self,
        input: &runmat_types::ValueFact,
    ) -> BuiltinResult<Option<FusionReductionContract>> {
        let Some(mut stages) = self.resolve_stages(input)? else {
            return Ok(None);
        };
        if stages.len() != 1 {
            return Ok(None);
        }
        Ok(stages.pop())
    }

    fn resolve_stages(
        &self,
        input: &runmat_types::ValueFact,
    ) -> BuiltinResult<Option<Vec<FusionReductionContract>>> {
        let Some((input_class, shape)) = (FusionReductionContext {
            input,
            controls: &[],
            requested_outputs: 1,
        })
        .real_floating_input()?
        else {
            return Ok(None);
        };
        let parsed = &self.0;
        let dimensions = match &parsed.axes {
            MeanAxes::Default => vec![Some(default_dimension_from_shape(&shape))],
            MeanAxes::Dim(dim) => vec![Some(*dim)],
            MeanAxes::Vec(dims) => {
                let mut dims = dims.clone();
                dims.sort_unstable();
                dims.dedup();
                dims.into_iter().map(Some).collect()
            }
            MeanAxes::All => vec![None],
        };
        let mut current_class = input_class;
        let mut current_shape = shape;
        let mut stages = Vec::with_capacity(dimensions.len());
        for (index, dimension) in dimensions.iter().enumerate() {
            // Vecdim is one public call: the host implementation keeps Double
            // scratch values between axes and applies the output template
            // only after its final stage. Nested calls publish separately.
            let final_output_class =
                (index + 1 == dimensions.len()).then_some(match parsed.output {
                    OutputTemplate::Double => NumericClass::Double,
                    OutputTemplate::Default | OutputTemplate::Native => input_class,
                });
            let Some(stage) = stage_contract(
                current_class,
                current_shape,
                *dimension,
                final_output_class,
                parsed.nan_mode,
            ) else {
                return Ok(None);
            };
            current_class = stage.output_class;
            current_shape = stage.output_shape.clone();
            stages.push(stage);
        }
        Ok(Some(stages))
    }
}

fn stage_contract(
    input_class: NumericClass,
    shape: Vec<usize>,
    dimension: Option<usize>,
    final_output_class: Option<NumericClass>,
    nan_mode: ReductionNaN,
) -> Option<FusionReductionContract> {
    let scalar = is_scalar_shape(&shape);
    let (axes, mut output_shape, identity) = if dimension.is_none() && !scalar {
        ((0..shape.len()).collect(), vec![1, 1], false)
    } else {
        let dim = dimension.unwrap_or(1);
        if scalar {
            (vec![0], vec![1, 1], true)
        } else if let Some(output) = reduction_shape(&shape, dim) {
            (vec![dim - 1], output, false)
        } else {
            (vec![], shape.clone(), true)
        }
    };
    let count = checked_reduction_elements(&output_shape)?;
    let raw_double = !identity || scalar || input_class == NumericClass::Double;
    // An out-of-rank axis returns the input tensor unchanged; it does not
    // allocate a Double scratch tensor. A scalar identity does materialize
    // Double in the host reduction owner. The public template is applied
    // once after the final axis, including an all-identity vecdim call.
    let output_class = final_output_class.unwrap_or(if raw_double {
        NumericClass::Double
    } else {
        input_class
    });
    // Only Double scratch/publication collapses a singleton into Num. An
    // out-of-rank Single identity returns its original full-rank tensor;
    // a native/default Single template preserves that carrier and shape.
    // Intermediate stages retain their geometry until final publication.
    if final_output_class.is_some() && (raw_double || output_class == NumericClass::Double) {
        output_shape = mean_public_shape(&output_shape, count);
    }
    Some(FusionReductionContract {
        operation: FusionReductionOperation::Mean,
        input_class,
        accumulator_class: NumericClass::Double,
        output_class,
        input_shape: shape,
        output_shape,
        axes,
        identity,
        nan_mode,
        count: if nan_mode == ReductionNaN::Omit {
            FusionReductionCount::NonNan
        } else {
            FusionReductionCount::SliceLength
        },
        empty: FusionReductionEmpty::NaN,
        ties: FusionReductionTies::NotApplicable,
    })
}

#[cfg(test)]
#[path = "fusion_contract_tests.rs"]
mod tests;
