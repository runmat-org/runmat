mod callback;
mod invocation;
mod options;
mod output;

use crate::{catalog::inference::finish_fixed_outputs, BuiltinCatalogEntry};
use runmat_types::{CallInference, CallRequest, DynamicReason, ValueFact};

pub(in crate::catalog) fn infer(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let plan = invocation::Plan::from_request(request);
    let mut diagnostics = plan.diagnostics;
    let callback = callback::infer(request, &plan.array_indices);
    diagnostics.extend(callback.diagnostics);

    let requested = request.outputs.requested.known_count().unwrap_or(1);
    let mut elements = callback.outputs.into_iter();
    let outputs = (0..requested)
        .map(|_| {
            let element = elements
                .next()
                .unwrap_or_else(|| ValueFact::unknown(DynamicReason::UnresolvedCallable));
            let shape = plan.output_shape.clone();
            match plan.uniform_output {
                Some(false) => output::nonuniform(element, shape),
                Some(true) => output::uniform(element, shape, plan.has_device_input),
                None => {
                    let mut unknown = ValueFact::unknown(DynamicReason::RuntimeValue);
                    unknown.shape = shape;
                    unknown
                }
            }
        })
        .collect();
    let mut inference = finish_fixed_outputs(entry, request, outputs, diagnostics);
    inference.effects.0.extend(callback.effects.0);
    inference.capabilities.0.extend(callback.capabilities.0);
    inference
}
