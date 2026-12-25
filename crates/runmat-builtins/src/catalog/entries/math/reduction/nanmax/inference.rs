pub(super) fn infer(
    request: &runmat_types::CallRequest,
    entry: &crate::BuiltinCatalogEntry,
) -> runmat_types::CallInference {
    let mut result = super::super::max::infer_omit_nan(request, entry);
    let mut controls = request
        .literals
        .literal_args
        .iter()
        .skip(2)
        .filter_map(crate::MaxControl::from_literal);
    let validation = if entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        let mut seen = super::NanmaxControls::default();
        controls.try_for_each(|control| seen.admit(control))
    } else {
        Err("invalid nanmax input count")
    };
    if let Err(message) = validation {
        result
            .diagnostics
            .push(runmat_types::InferenceDiagnostic::error(
                crate::MAX_ERROR_INVALID_ARGUMENT.code,
                message,
            ));
    }
    for output in &mut result.outputs {
        output.residency = runmat_types::ResidencyFact::Host;
    }
    result
}
