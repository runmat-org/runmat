//! Script syntax uses the selected Core producer, never callable-name fallback.
use super::*;

pub(super) async fn submit(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    context: &ExecutionContext,
    values: Vec<Value>,
    explicit_cluster: bool,
    target: runmat_runtime::parallel::cluster::BatchJobTarget,
) -> Result<(), RuntimeError> {
    let script = &values[0];
    if !batch_profile_text(script) {
        return Err(crate::interpreter::errors::mex(
            "RunMat:batch:InvalidScript",
            "batch Script must be nonempty nonmissing scalar text",
        ));
    }
    let (profile, workspace) = script_options(&values[1..], explicit_cluster)?;
    if !matches!(
        target,
        runmat_runtime::parallel::cluster::BatchJobTarget::Local
    ) {
        return Err(crate::interpreter::errors::mex(
            "RunMat:batch:UnsupportedProfile",
            "selected Script jobs require an explicitly admitted local service",
        ));
    }
    if !context.runtime.execution().supports_script_jobs() {
        return Err(crate::interpreter::errors::mex(
            "RunMat:batch:UnsupportedSignature",
            "batch Script requires an execution service with selected Script admission",
        ));
    }
    runmat_runtime::context::host_allocation::require_unbounded_workspace(
        Some(&context.runtime),
        "batch",
        "Script capture and native transport require unrestricted workspace",
    )?;
    if let Some(profile) = profile {
        let text = String::try_from(profile).map_err(|_| {
            crate::interpreter::errors::mex(
                "RunMat:batch:InvalidProfile",
                "batch Profile must be scalar text",
            )
        })?;
        if !matches!(text.to_ascii_lowercase().as_str(), "local" | "processes") {
            return Err(crate::interpreter::errors::mex(
                "RunMat:batch:UnsupportedProfile",
                "Script submission does not select remote or saved profiles",
            ));
        }
    }
    let source = context
        .runtime
        .service_ports()
        .require_source_evaluation("batch Script capture")
        .map_err(runmat_runtime::context::RuntimeCapabilityError::into_runtime_error)?;
    let capture = source
        .capture_batch_script(&context.runtime, script, workspace)?
        .await?;
    let options = context
        .runtime
        .execution()
        .local_job_options()
        .map_err(execution_error)?;
    let job = context
        .runtime
        .execution()
        .submit_script_in_context(capture, options, &context.runtime)
        .map_err(execution_error)?
        .await
        .map_err(execution_error)?;
    stack.try_push(Value::Job(job.into()))?;
    Ok(())
}

fn script_options(
    values: &[Value],
    explicit_cluster: bool,
) -> Result<(Option<&Value>, Option<&Value>), RuntimeError> {
    if values.len() % 2 != 0 {
        return Err(crate::interpreter::errors::mex(
            "RunMat:batch:UnsupportedSignature",
            "batch Script options require name-value pairs",
        ));
    }
    let mut profile = None;
    let mut workspace = None;
    for pair in values.chunks_exact(2) {
        if batch_option_name(&pair[0], "Profile") && profile.is_none() {
            profile = batch_profile_option(pair, explicit_cluster)?;
        } else if batch_option_name(&pair[0], "Workspace") && workspace.is_none() {
            if !matches!(pair[1], Value::Struct(_)) {
                return Err(crate::interpreter::errors::mex(
                    "RunMat:batch:InvalidWorkspace",
                    "batch Workspace must be a scalar Struct",
                ));
            }
            workspace = Some(&pair[1]);
        } else {
            return Err(crate::interpreter::errors::mex("RunMat:batch:UnsupportedSignature",
                "batch Script accepts one Workspace and one Profile option; other or repeated options are unsupported"));
        }
    }
    Ok((profile, workspace))
}
