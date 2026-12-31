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
    let dimensions = input.shape.known_dims().map(|mut dimensions| {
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
    let axes = dimensions
        .as_ref()
        .and_then(|dims| GradientAxes::resolve(dims.len(), dims[0], dims[1]));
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
        let non_singleton = spacing.shape.known_dims().map_or(0, |dims| {
            dims.into_iter().flatten().filter(|&n| n > 1).count()
        });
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
        if let Some(value) =
            literal(request, offset).and_then(crate::ResolveContext::numeric_from_literal)
        {
            if !value.is_finite() || value == 0.0 {
                diagnostics.push(invalid(entry, "scalar spacing must be finite and nonzero"));
            }
        }
    }
    if let Some(axes) = axes {
        finish(request, entry, vec![output; axes.count()], diagnostics)
    } else {
        // Shape-dependent nargout cannot be replaced by a fixed two-output
        // claim when the input rank/vector classification is unknown.
        let mut contract = CallContract::dynamic(DynamicReason::RuntimeValue);
        contract.variadic_output = Some(Box::new(output));
        contract.effects = entry.contract.effect_set();
        contract.capabilities = entry.contract.capability_set();
        let mut result = infer_call(&contract, request);
        result.diagnostics.extend(diagnostics);
        result
    }
}
