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
    let settings = options.settings.resolve(&context.runtime)?;
    // The Script and the user functions it calls resolve on the job's path.
    let lookup = settings
        .as_ref()
        .map(|settings| settings.job_lookup_runtime(&context.runtime));
    let capture = source
        .capture_batch_script(
            lookup.as_ref().unwrap_or(&context.runtime),
            script,
            options.workspace,
        )?
        .await?;
    let capture = match settings {
        Some(settings) => settings.wrap_script(capture),
        None => capture,
    };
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

#[derive(Debug, Default)]
pub(super) struct ScriptOptions<'a> {
    pub(super) profile: Option<&'a Value>,
    pub(super) workspace: Option<&'a Value>,
    pub(super) attachments: Option<&'a Value>,
    pub(super) settings: runmat_runtime::execution::BatchJobSettings,
}

/// Name-value options a Script job accepts (MATLAB R2026a `batch`).
const SCRIPT_OPTION_NAMES: [&str; 11] = [
    "Profile",
    "Workspace",
    "AttachedFiles",
    "AutoAttachFiles",
    "CurrentFolder",
    "EnvironmentVariables",
    "AdditionalPaths",
    "AutoAddClientPath",
    "CaptureDiary",
    "Pool",
    "SpmdEnabled",
];

pub(super) fn script_options(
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
    let mut seen = std::collections::BTreeSet::new();
    for pair in values.chunks_exact(2) {
        let Some(name) = SCRIPT_OPTION_NAMES
            .iter()
            .find(|name| batch_option_name(&pair[0], name))
        else {
            return Err(crate::interpreter::errors::mex(
                "RunMat:batch:UnsupportedSignature",
                "batch accepts Profile, Workspace, AttachedFiles, AutoAttachFiles, CurrentFolder, EnvironmentVariables, AdditionalPaths, AutoAddClientPath, CaptureDiary, Pool and SpmdEnabled",
            ));
        };
        if !seen.insert(*name) {
            return Err(crate::interpreter::errors::mex(
                "RunMat:batch:UnsupportedSignature",
                &format!("batch option {name} is repeated"),
            ));
        }
        let value = &pair[1];
        match *name {
            "Profile" => options.profile = batch_profile_option(pair, explicit_cluster)?,
            "Workspace" => {
                if !matches!(value, Value::Struct(_)) {
                    return Err(crate::interpreter::errors::mex(
                        "RunMat:batch:InvalidWorkspace",
                        "batch Workspace must be a scalar Struct",
                    ));
                }
                options.workspace = Some(value);
            }
            "AttachedFiles" => options.attachments = Some(value),
            "CurrentFolder" => options.settings.set_current_folder(value)?,
            "EnvironmentVariables" => options.settings.set_environment_variables(value)?,
            "AdditionalPaths" => options.settings.set_additional_paths(value)?,
            "AutoAddClientPath" => options.settings.set_auto_add_client_path(value)?,
            // Local workers read the client's files directly.
            "AutoAttachFiles" => {
                runmat_runtime::execution::batch_logical_option(value, name)?;
            }
            "CaptureDiary" => options.settings.set_capture_diary(value)?,
            "SpmdEnabled" => {
                runmat_runtime::execution::batch_logical_option(value, name)?;
            }
            "Pool" => batch_pool_option(value)?,
            _ => unreachable!("option names are listed above"),
        }
    }
    Ok(options)
}

/// MATLAB `Pool`: a nonnegative integer number of extra workers, or a
/// [min max] range. A Script job's parfor and spmd run on the job's own
/// worker; an extra pool for a durable job is not available in this release.
fn batch_pool_option(value: &Value) -> Result<(), RuntimeError> {
    let sizes: Vec<f64> = match value {
        Value::Num(number) => vec![*number],
        Value::Int(int) => vec![int.to_f64()],
        Value::Tensor(tensor) if matches!(tensor.len(), 1 | 2) => tensor.materialize_f64(),
        _ => Vec::new(),
    };
    if sizes.is_empty()
        || sizes
            .iter()
            .any(|size| !size.is_finite() || *size < 0.0 || size.fract() != 0.0)
        || (sizes.len() == 2 && sizes[0] > sizes[1])
    {
        return Err(crate::interpreter::errors::mex(
            "RunMat:batch:InvalidPool",
            "batch Pool must be a nonnegative integer or a [min max] range",
        ));
    }
    if sizes.iter().any(|size| *size > 0.0) {
        return Err(crate::interpreter::errors::mex(
            "RunMat:batch:UnsupportedPool",
            "batch jobs with an extra parallel pool (Pool > 0) are not available in this release",
        ));
    }
    Ok(())
}
