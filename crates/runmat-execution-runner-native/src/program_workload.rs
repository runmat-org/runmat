//! Interpreter unit requests enter core's full session/program context.
use runmat_execution_artifact::{ProgramExecutionRequest, ProgramExecutionResponse};
use std::sync::{atomic::AtomicBool, Arc};

pub(crate) async fn execute_unit(
    request: &ProgramExecutionRequest,
    project: Option<&runmat_package::FrozenProjectHandoff>,
    environment: Option<&[(String, String)]>,
    cancellation: Option<Arc<AtomicBool>>,
) -> ProgramExecutionResponse {
    if request.console.is_some() {
        return ProgramExecutionResponse::Failure {
            message: "requested console capture requires an owning transport".into(),
        };
    }
    execute_unit_with_console(request, project, environment, cancellation, None)
        .await
        .0
}

pub(crate) async fn execute_unit_with_pool_attachments(
    request: &ProgramExecutionRequest,
    project: Option<&runmat_package::FrozenProjectHandoff>,
    environment: Option<&[(String, String)]>,
    cancellation: Option<Arc<AtomicBool>>,
    attachments: Option<std::rc::Rc<runmat_runtime::context::CapturedWorkerAttachments>>,
) -> ProgramExecutionResponse {
    let Some(attachments) = attachments else {
        return execute_unit(request, project, environment, cancellation).await;
    };
    match invoke_unit(
        request,
        project,
        environment,
        cancellation,
        None,
        Some(attachments),
    )
    .await
    {
        Ok(outputs) => ProgramExecutionResponse::from_success_outputs(outputs, vec![]),
        Err(message) => ProgramExecutionResponse::Failure { message },
    }
}

pub(crate) async fn execute_unit_with_console(
    request: &ProgramExecutionRequest,
    project: Option<&runmat_package::FrozenProjectHandoff>,
    environment: Option<&[(String, String)]>,
    cancellation: Option<Arc<AtomicBool>>,
    sink: Option<std::rc::Rc<dyn runmat_runtime::context::PortableConsoleSink>>,
) -> (
    ProgramExecutionResponse,
    Option<runmat_execution::console::ConsoleReceipt>,
) {
    let (response, console) =
        execute_unit_with_transcript(request, project, environment, cancellation, sink).await;
    let receipt = match console.map(|console| console.receipt()).transpose() {
        Ok(receipt) => receipt,
        Err(error) => {
            return (
                ProgramExecutionResponse::Failure {
                    message: error.to_string(),
                },
                None,
            )
        }
    };
    (response, receipt)
}

/// Terminal transports take the original bounded capture, rather than another
/// full-size receiver. Streaming process transports continue to use its receipt.
pub(crate) async fn execute_unit_with_transcript(
    request: &ProgramExecutionRequest,
    project: Option<&runmat_package::FrozenProjectHandoff>,
    environment: Option<&[(String, String)]>,
    cancellation: Option<Arc<AtomicBool>>,
    sink: Option<std::rc::Rc<dyn runmat_runtime::context::PortableConsoleSink>>,
) -> (
    ProgramExecutionResponse,
    Option<runmat_execution::console::ConsoleTranscript>,
) {
    let host = match request
        .console
        .map(|limits| runmat_runtime::context::PortableConsoleHost::with_sink(limits, sink))
        .transpose()
    {
        Ok(host) => host.map(std::rc::Rc::new),
        Err(error) => {
            return (
                ProgramExecutionResponse::Failure {
                    message: error.to_string(),
                },
                None,
            )
        }
    };
    let result = invoke_unit(
        request,
        project,
        environment,
        cancellation.clone(),
        host.as_ref(),
        None,
    )
    .await;
    let response = match result {
        Ok(outputs) => ProgramExecutionResponse::from_success_outputs(outputs, vec![]),
        Err(message) => ProgramExecutionResponse::Failure { message },
    };
    let completed = cancellation
        .as_ref()
        .is_none_or(|signal| !signal.load(std::sync::atomic::Ordering::Acquire));
    let console = match host.map(|host| host.finish(completed)).transpose() {
        Ok(transcript) => transcript,
        Err(error) => {
            return (
                ProgramExecutionResponse::Failure {
                    message: error.to_string(),
                },
                None,
            )
        }
    };
    (response, console)
}

/// Runs a program that only calculates and may run outside code, because the person allowed the
/// project in `grant`. It reads the files of that project, from its folder.
pub(crate) async fn execute_allowed_unit(
    request: &ProgramExecutionRequest,
    grant: &runmat_execution_artifact::OutsideCodeGrant,
) -> ProgramExecutionResponse {
    let result = async {
        let mut session = prepare_session(request, None, None, Some(grant)).await?;
        let outputs = invoke_in_session(&mut session, request, None, None, None).await;
        // The programs the function started end with its session.
        let ended = session.shutdown_foreign_runtime().await;
        let outputs = outputs?;
        ended.map_err(|error| error.to_string())?;
        Ok(outputs)
    };
    match result.await {
        Ok(outputs) => ProgramExecutionResponse::from_success_outputs(outputs, vec![]),
        Err(message) => ProgramExecutionResponse::Failure { message },
    }
}

async fn invoke_unit(
    request: &ProgramExecutionRequest,
    project: Option<&runmat_package::FrozenProjectHandoff>,
    environment: Option<&[(String, String)]>,
    cancellation: Option<Arc<AtomicBool>>,
    host: Option<&std::rc::Rc<runmat_runtime::context::PortableConsoleHost>>,
    attachments: Option<std::rc::Rc<runmat_runtime::context::CapturedWorkerAttachments>>,
) -> Result<Vec<runmat_execution::value::ValuePayload>, String> {
    let mut session = prepare_session(request, project, environment, None).await?;
    invoke_in_session(&mut session, request, cancellation, host, attachments).await
}

async fn invoke_in_session(
    session: &mut runmat_core::RunMatSession,
    request: &ProgramExecutionRequest,
    cancellation: Option<Arc<AtomicBool>>,
    host: Option<&std::rc::Rc<runmat_runtime::context::PortableConsoleHost>>,
    attachments: Option<std::rc::Rc<runmat_runtime::context::CapturedWorkerAttachments>>,
) -> Result<Vec<runmat_execution::value::ValuePayload>, String> {
    if let Some(host) = host {
        session.install_host_service(host.clone());
    } else {
        session.install_host_service(std::rc::Rc::new(
            runmat_runtime::context::NonCapturingPortableHost,
        ));
    }
    // Core derives invocation views from this same session state. Retain the
    // original scheduler assignment/job across execution and result encoding;
    // an initialized provider does not grant this CPU-only attempt a device.
    let runtime = session.execution_runtime_context(request.recipe.program_revision.clone());
    let _assignment = runtime.enter_execution_assignment(request.assignment.clone());
    let _job = runtime.enter_execution_job(request.job_id);
    let _attachments = attachments.map(|receipt| runtime.enter_worker_attachments(Some(receipt)));
    let mut control = runmat_core::InvocationControl::default();
    if let Some(cancellation) = cancellation {
        control = control.with_cancellation(
            runmat_execution::cancellation::CancellationToken::from_shared(cancellation),
        );
    }
    let envelope = request
        .artifact
        .executable_unit()
        .map_err(|error| error.to_string())?
        .ok_or("portable worker requires a complete executable unit")?;
    let arguments = request
        .arguments
        .iter()
        .map(runmat_runtime::execution::value_codec::decode_inline_value)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| error.to_string())?;
    let outputs = session
        .invoke_portable_unit(
            &envelope,
            arguments,
            usize::from(request.requested_outputs),
            &control,
        )
        .await?;
    runmat_runtime::execution::value_codec::encode_inline_sequence(
        outputs.value(),
        usize::from(request.requested_outputs),
    )
    .map_err(|error| error.to_string())
}

/// Opens the session a request states ([`runmat_execution::InvocationSession`]). A session that
/// only calculates has no environment, no compiled code and no files: a program that runs in one
/// gets everything it uses with its request.
pub(crate) fn open_session(
    stated: runmat_execution::InvocationSession,
    enable_jit: bool,
    environment: Vec<(String, String)>,
) -> Result<runmat_core::RunMatSession, String> {
    use runmat_execution::InvocationSession;
    let session = match stated.stated().map_err(|error| error.to_string())? {
        InvocationSession::Full => {
            runmat_core::RunMatSession::with_frozen_environment(enable_jit, false, environment)
        }
        InvocationSession::Computation if environment.is_empty() => {
            runmat_core::RunMatSession::for_computation(no_files()?)
        }
        InvocationSession::Computation => {
            return Err("a program that only calculates takes no environment".into())
        }
        InvocationSession::Unstated => unreachable!("`stated` refuses it"),
    };
    session.map_err(|error| format!("failed to initialize portable execution session: {error}"))
}

/// An empty project folder. A name is looked up among a session's files too, so a session that has
/// no file service at all couldn't tell that a method or a function it holds isn't a file.
fn no_files() -> Result<runmat_runtime::context::ComputationFiles, String> {
    use futures::FutureExt;
    use runmat_runtime::context::{ComputationFiles, ProjectAccess};
    let empty = Arc::new(runmat_filesystem::MemoryFsProvider::new());
    let access = ProjectAccess {
        root: std::path::Path::new("/"),
        functions: None,
        outside_code: false,
        on_disk: None,
        reads: None,
    };
    ComputationFiles::open(empty, access)
        .now_or_never()
        .ok_or("an empty folder opens at once")?
        .map_err(|error| format!("cannot open an empty folder: {error}"))
}

async fn open_allowed_session(
    request: &ProgramExecutionRequest,
    grant: &runmat_execution_artifact::OutsideCodeGrant,
) -> Result<runmat_core::RunMatSession, String> {
    use runmat_runtime::context::{ComputationFiles, ProjectAccess};
    if request.controls.session != runmat_execution::InvocationSession::Computation
        || !request.environment.entries().is_empty()
    {
        return Err("only a program that calculates takes a permission for outside code".into());
    }
    if let Some(stated) = &request.recipe.foreign_policy {
        let own = runmat_analysis_execution::named_callable::callable_foreign_policy()
            .map_err(|error| error.to_string())?;
        if *stated != own {
            return Err("the program asks for other interop settings than this session has".into());
        }
    }
    let project = std::path::Path::new(&grant.project);
    let files = ComputationFiles::open(
        Arc::new(runmat_filesystem::NativeFsProvider),
        ProjectAccess {
            root: project,
            functions: Some(std::path::Path::new(&grant.folder)),
            outside_code: true,
            on_disk: Some(project),
            reads: None,
        },
    )
    .await
    .map_err(|error| format!("cannot open the project {}: {error}", grant.project))?;
    runmat_core::RunMatSession::for_computation(files)
        .map_err(|error| format!("failed to initialize portable execution session: {error}"))
}

async fn prepare_session(
    request: &ProgramExecutionRequest,
    project: Option<&runmat_package::FrozenProjectHandoff>,
    environment: Option<&[(String, String)]>,
    outside_code: Option<&runmat_execution_artifact::OutsideCodeGrant>,
) -> Result<runmat_core::RunMatSession, String> {
    request
        .validate_for_portable_host()
        .map_err(|error| error.to_string())?;
    let mode: runmat_core::CompatMode = serde_json::from_value(serde_json::Value::String(
        request
            .recipe
            .program_revision
            .environment()
            .compatibility_mode
            .as_ref()
            .to_string(),
    ))
    .map_err(|error| format!("unsupported portable language mode: {error}"))?;
    if environment.is_some_and(|entries| entries != request.environment.entries()) {
        return Err("portable invocation environment differs from admitted bundle context".into());
    }
    let mut session = match outside_code {
        Some(grant) => open_allowed_session(request, grant).await?,
        None => open_session(
            request.controls.session,
            false,
            request.environment.entries().to_vec(),
        )?,
    };
    session.set_compat_mode(mode);
    if let Some(project) = project {
        session
            .install_project_handoff(project.clone())
            .await
            .map_err(|error| format!("failed to install exact portable project: {error}"))?;
    }
    Ok(session)
}

#[cfg(test)]
mod tests;
