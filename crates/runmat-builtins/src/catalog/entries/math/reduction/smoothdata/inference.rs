use super::super::moving_window_inference::{self as moving, MovingOperation};
use crate::{BuiltinCatalogEntry, SmoothingControls, SmoothingToken};
use runmat_types::*;

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut result = ValueFact::unknown(DynamicReason::RuntimeValue);
    let mut width = result.clone();
    let mut diagnostics = Vec::new();
    if let Some(data) = request.arguments.first() {
        result.shape = data.shape.clone();
    }
    match project(request) {
        Ok(Some((output, window, errors))) => {
            result = output;
            width = window;
            diagnostics = errors;
        }
        Ok(None) => {}
        Err(msg) => diagnostics.push(InferenceDiagnostic::error(
            "RM.SMOOTHDATA.INVALID_ARGUMENT",
            msg,
        )),
    }
    crate::catalog::inference::finish_fixed_outputs(
        entry,
        request,
        vec![result, width],
        diagnostics,
    )
}

type Projection = (ValueFact, ValueFact, Vec<InferenceDiagnostic>);
fn project(request: &CallRequest) -> Result<Option<Projection>, &'static str> {
    let data = request.arguments.first().ok_or("Expected data to smooth")?;
    let literal = |i: usize| {
        request
            .literals
            .literal_args
            .get(i)
            .unwrap_or(&LiteralValue::Unknown)
    };
    let tokens = (1..request.arguments.len())
        .take(SmoothingControls::MAX_CONTROLS + 1)
        .map(|i| match literal(i) {
            LiteralValue::String(s) | LiteralValue::Character(s) | LiteralValue::Keyword(s) => {
                SmoothingToken::keyword(s)
            }
            LiteralValue::Unknown | LiteralValue::Symbolic(_) => SmoothingToken::Unknown,
            _ => SmoothingToken::Value,
        })
        .collect::<Vec<_>>();
    let Some(plan) = SmoothingControls::bind(&tokens)? else {
        return Ok(None);
    };
    if let Some(i) = plan.factor {
        let factor = literal(i + 1);
        if request.arguments[i + 1]
            .shape
            .element_count()
            .is_some_and(|n| n != 1)
        {
            return Err("SmoothingFactor must be scalar");
        }
        if !moving::dynamic(factor) {
            SmoothingControls::factor_value(moving::number(factor))?;
        }
    }
    // Auto widths are positive scalar doubles. Shrinking the window at the
    // boundaries preserves shape for every width, so one is representative.
    let width = plan
        .window
        .map(|i| request.arguments[i + 1].clone())
        .unwrap_or_else(|| {
            ValueFact::proven(
                ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                }),
                ShapeFact::from(vec![Some(1), Some(1)]),
                StorageFact::Dense,
            )
        });
    let mut arguments = vec![data.clone(), width.clone()];
    let mut literals = vec![
        literal(0).clone(),
        plan.window
            .map(|i| literal(i + 1).clone())
            .unwrap_or(LiteralValue::Number(1.)),
    ];
    let mut positions = vec![Some(0), plan.window.map(|i| i + 1)];
    for i in [
        plan.dimension,
        plan.flag,
        plan.points.map(|i| i - 1),
        plan.points,
    ]
    .into_iter()
    .flatten()
    {
        positions.push(Some(i + 1));
        arguments.push(request.arguments[i + 1].clone());
        literals.push(literal(i + 1).clone());
    }
    let (entry, operation) = if plan.median {
        (
            &super::super::MOVMEDIAN_CATALOG_ENTRY,
            MovingOperation::Median,
        )
    } else {
        (&super::super::MOVMEAN_CATALOG_ENTRY, MovingOperation::Mean)
    };
    let mut call = moving::infer(
        &CallRequest {
            arguments,
            literals: LiteralContext::new(literals),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(1)),
        },
        entry,
        operation,
    );
    for d in &mut call.diagnostics {
        d.code = "RM.SMOOTHDATA.INVALID_ARGUMENT".into();
        d.argument = d.argument.and_then(|i| positions.get(i).copied().flatten());
    }
    let mut output = call.outputs.remove(0);
    output.shape = data.shape.clone();
    Ok(Some((output, width, call.diagnostics)))
}
