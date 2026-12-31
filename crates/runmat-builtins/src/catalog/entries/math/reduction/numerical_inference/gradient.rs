use super::*;
use crate::{GradientAxes, GradientForm, GradientSpacingForm};

pub(crate) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let Some(input) = request.arguments.first() else {
        diagnostics.push(invalid(entry, "sample data is required"));
        return finish(
            request,
            entry,
            vec![ValueFact::unknown(DynamicReason::RuntimeValue)],
            diagnostics,
        );
    };
    if !dense_samples(input) && input.kind != ValueKindFact::Unknown {
        diagnostics.push(invalid_input(
            crate::NumericalReductionKind::Gradient,
            "expected dense real or floating complex samples",
        ));
    }
    let dimensions = match &input.shape {
        ShapeFact::Ranked { rank } if *rank > 2 => None,
        shape => shape.known_dims(),
    }
    .map(|mut dimensions| {
        if dimensions.is_empty() {
            dimensions = vec![Some(0), Some(0)];
        } else if dimensions.len() == 1 {
            dimensions.insert(0, Some(1));
        }
        dimensions
    });
    let shape = dimensions
        .clone()
        .map_or_else(|| input.shape.clone(), ShapeFact::from);
    let axes = match &input.shape {
        ShapeFact::Ranked { rank } if *rank > 2 => Some(GradientAxes::Array(*rank)),
        _ => dimensions
            .as_ref()
            .and_then(|dims| GradientAxes::resolve(dims.len(), dims[0], dims[1])),
    };
    let output = numeric_output(input, shape);
    let form = axes.and_then(|axes| {
        GradientForm::select(
            axes,
            request.arguments.len() - 1,
            request.outputs.requested.known_count().unwrap_or(1),
        )
        .map_err(|message| diagnostics.push(invalid(entry, &message)))
        .ok()
    });
    for (offset, spacing) in request.arguments.iter().enumerate().skip(1) {
        let real = matches!(
            spacing.kind,
            ValueKindFact::Numeric(NumericFact {
                domain: NumericDomain::Real,
                ..
            }) | ValueKindFact::Logical
                | ValueKindFact::Unknown
        );
        if !real || spacing.storage == StorageFact::Sparse {
            diagnostics.push(invalid(
                entry,
                "spacing must be dense real numeric or logical data",
            ));
        }
        let non_singleton = match &spacing.shape {
            ShapeFact::Shaped { dims } => dims
                .iter()
                .filter(|d| matches!(d,runmat_types::DimensionFact::Known(n) if *n>1))
                .count(),
            _ => 0,
        };
        let expected = axes.and_then(|a| {
            dimensions
                .as_ref()?
                .get(a.axis(offset - 1) - 1)
                .copied()
                .flatten()
        });
        // With unknown sample rank a vector could be valid. Only
        // reject spacing errors independent of that unresolved rank.
        let role = form
            .as_ref()
            .map_or(GradientSpacingForm::PerAxis, |f| f.spacing);
        if let Err(detail) = role.validate(spacing.shape.element_count(), non_singleton, expected) {
            diagnostics.push(invalid(entry, detail));
        }
        if let Some(value) = literal(request, offset) {
            if let Err(detail) = check_literal(value) {
                diagnostics.push(invalid(entry, detail));
            }
        }
    }
    if let (Some(axes), Some(_)) = (axes, dimensions) {
        return finish(request, entry, vec![output; axes.count()], diagnostics);
    }
    // A ranked fact may describe a very large array. Materialize only the
    // requested components and retain the rank as an output bound.
    let mut contract = CallContract::dynamic(DynamicReason::RuntimeValue);
    contract.maximum_outputs = axes.map(GradientAxes::count);
    contract.variadic_output = Some(Box::new(output));
    contract.effects = entry.contract.effect_set();
    contract.capabilities = entry.contract.capability_set();
    let mut result = infer_call(&contract, request);
    result.diagnostics.extend(diagnostics);
    result
}

fn check_literal(value: &LiteralValue) -> Result<(), &'static str> {
    use crate::validate_gradient_spacing;
    fn number(value: &LiteralValue) -> Option<f64> {
        match value {
            LiteralValue::Bool(b) => Some(if *b { 1. } else { 0. }),
            LiteralValue::Integer { .. } => value.integer_value_i128().map(|v| v as f64),
            _ => crate::ResolveContext::numeric_from_literal(value),
        }
    }
    match value {
        LiteralValue::Empty => Err("gradient: spacing cannot be empty"),
        LiteralValue::Vector(items) => validate_gradient_spacing(items.iter().map(number)),
        LiteralValue::Matrix(rows) => {
            if rows.len() > 1 && rows.iter().any(|row| row.len() > 1) {
                return Err("gradient: spacing must be a scalar or a coordinate vector");
            }
            validate_gradient_spacing(rows.iter().flatten().map(number))
        }
        _ => validate_gradient_spacing([number(value)]),
    }
}
