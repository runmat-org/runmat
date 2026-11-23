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
    let options = script_options(&values[1..], explicit_cluster)?;
    if !matches!(
        target,
        runmat_runtime::parallel::cluster::BatchJobTarget::Local
    ) {
        return Err(crate::interpreter::errors::mex(
            "RunMat:batch:UnsupportedProfile",
            "Script and expression jobs run on the local cluster; remote Script jobs are not available in this release",
        ));
    }
    if !context.runtime.execution().supports_script_jobs() {
        return Err(crate::interpreter::errors::mex(
            "RunMat:batch:UnsupportedSignature",
            "this host has no local job service that runs Script or expression jobs",
        ));
    }
    runmat_runtime::context::host_allocation::require_unbounded_workspace(
        Some(&context.runtime),
        "batch",
        "Script capture and native transport require unrestricted workspace",
    )?;
    if let Some(profile) = options.profile {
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
    let paths = options
        .attachments
        .map(|value| {
            runmat_runtime::execution::pinned_attachment_paths(
                value,
                &context.runtime,
                runmat_runtime::execution::AttachmentCaller::Batch,
            )
        })
        .transpose()?
        .unwrap_or_default();
    let source = context
        .runtime
        .service_ports()
        .require_source_evaluation("batch Script capture")
        .map_err(runmat_runtime::context::RuntimeCapabilityError::into_runtime_error)?;
    let capture = source
        .capture_batch_script(&context.runtime, script, options.workspace)?
        .await?;
    let options = context
        .runtime
        .execution()
        .local_job_options()
        .map_err(execution_error)?;
    let execution = context.runtime.execution();
    let pending = if paths.is_empty() {
        execution.submit_script_in_context(capture, options, &context.runtime)
    } else {
        execution.submit_script_with_attachment_inputs_in_context(
            capture,
            options,
            paths,
            &context.runtime,
        )
    };
    let job = pending
        .map_err(execution_error)?
        .await
        .map_err(execution_error)?;
    stack.try_push(Value::Job(job.into()))?;
    Ok(())
}

#[derive(Default)]
struct ScriptOptions<'a> {
    profile: Option<&'a Value>,
    workspace: Option<&'a Value>,
    attachments: Option<&'a Value>,
}

fn script_options(
    values: &[Value],
    explicit_cluster: bool,
) -> Result<ScriptOptions<'_>, RuntimeError> {
    if !values.len().is_multiple_of(2) {
        return Err(crate::interpreter::errors::mex(
            "RunMat:batch:UnsupportedSignature",
            "batch Script options require name-value pairs",
        ));
    }
    let mut options = ScriptOptions::default();
    for pair in values.chunks_exact(2) {
        if batch_option_name(&pair[0], "Profile") && options.profile.is_none() {
            options.profile = batch_profile_option(pair, explicit_cluster)?;
        } else if batch_option_name(&pair[0], "Workspace") && options.workspace.is_none() {
            if !matches!(pair[1], Value::Struct(_)) {
                return Err(crate::interpreter::errors::mex(
                    "RunMat:batch:InvalidWorkspace",
                    "batch Workspace must be a scalar Struct",
                ));
            }
            options.workspace = Some(&pair[1]);
        } else if batch_option_name(&pair[0], "AttachedFiles") && options.attachments.is_none() {
            options.attachments = Some(&pair[1]);
        } else {
            return Err(crate::interpreter::errors::mex("RunMat:batch:UnsupportedSignature",
                "batch Script accepts one Workspace, one Profile, and one AttachedFiles option; other or repeated options are unsupported"));
        }
    }
    Ok(options)
}
