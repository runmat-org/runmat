use std::num::NonZeroU64;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use runmat_execution_artifact::encryption::EncryptionPurpose;
use runmat_execution_artifact::{
    ProgramExecutionObject, ProgramExecutionOutputs, ProgramExecutionResponse,
};
use runmat_server_client::auth::{
    resolve_auth_token, resolve_public_project_id, resolve_server_url, RemoteConfig,
};
use runmat_server_client::execution::{public_error, ExecutionClient};

use super::secret;

pub async fn list(
    project: Option<uuid::Uuid>,
    limit: Option<u32>,
    cursor: Option<String>,
    json: bool,
) -> Result<()> {
    let (client, _, project_id) = super::client(project).await?;
    let limit = limit
        .map(|value| NonZeroU64::new(u64::from(value)).context("limit must be greater than zero"))
        .transpose()?;
    let response = client
        .api()
        .list_runs(project_id.as_str(), cursor.as_deref(), limit)
        .await
        .map_err(public_error)?
        .into_inner();
    if json {
        println!("{}", serde_json::to_string(&response)?);
    } else {
        for run in response.runs {
            print_run(&run);
        }
        if let Some(cursor) = response.next_cursor {
            println!("next_cursor\t{cursor}");
        }
    }
    Ok(())
}

pub async fn show(run_id: &str, json: bool) -> Result<()> {
    let (client, saved) = saved_client(run_id).await?;
    let run = client
        .api()
        .get_run(&saved.project_id, run_id)
        .await
        .map_err(public_error)?
        .into_inner();
    if json {
        println!("{}", serde_json::to_string(&run)?);
    } else {
        print_run(&run);
        if let Some(reason) = &run.reason_code {
            println!("  {}", crate::presentation::stdout().muted(reason));
        }
        if terminal(&run.state) && run.result_artifact_id.is_none() {
            println!("  {}", end_text(&run));
        }
    }
    Ok(())
}

pub async fn cancel(run_id: &str, json: bool) -> Result<()> {
    let (client, saved) = saved_client(run_id).await?;
    let run = client
        .api()
        .cancel_run(&saved.project_id, run_id)
        .await
        .map_err(public_error)?
        .into_inner();
    if json {
        println!("{}", serde_json::to_string(&run)?);
    } else {
        print_run(&run);
    }
    Ok(())
}

pub(crate) async fn await_result(run_id: &str) -> Result<ProgramExecutionResponse> {
    Ok(await_outputs(run_id).await?.response)
}

pub(crate) async fn await_outputs(run_id: &str) -> Result<ProgramExecutionOutputs> {
    await_outputs_of(run_id, false).await
}

async fn await_outputs_of(run_id: &str, time_option: bool) -> Result<ProgramExecutionOutputs> {
    let (client, saved) = saved_client(run_id).await?;
    loop {
        let run = client
            .api()
            .get_run(&saved.project_id, run_id)
            .await
            .map_err(public_error)?
            .into_inner();
        if !terminal(&run.state) {
            tokio::time::sleep(Duration::from_secs(1)).await;
            continue;
        }
        if let Some(artifact_id) = &run.result_artifact_id {
            let ciphertext = client
                .download_artifact(&saved.project_id, artifact_id, &saved.endpoint_fingerprint)
                .await?;
            let plaintext = super::crypto::open_run_object(
                &saved.key()?,
                &run.id,
                EncryptionPurpose::Result,
                &ciphertext,
            )?;
            let outputs = ProgramExecutionOutputs::decode_terminal(&plaintext)
                .context("remote result payload failed integrity validation")?;
            super::console::validate_requested_capture(
                &outputs,
                saved.console,
                saved.console_budget,
            )?;
            return Ok(outputs);
        }
        bail!("{}", error_of(&client, &saved, &run, time_option).await);
    }
}

pub(crate) async fn await_downloaded_outputs(
    run_id: &str,
) -> Result<(ProgramExecutionOutputs, Vec<ProgramExecutionObject>)> {
    let outputs = await_outputs_of(run_id, true).await?;
    let (client, saved) = saved_client(run_id).await?;
    let objects = download_output_objects(&client, &saved, &outputs).await?;
    Ok((outputs, objects))
}

async fn download_output_objects(
    client: &ExecutionClient,
    saved: &secret::SavedRemoteRun,
    outputs: &ProgramExecutionOutputs,
) -> Result<Vec<ProgramExecutionObject>> {
    let key = saved.key()?;
    let mut objects = Vec::with_capacity(outputs.objects.len());
    for location in &outputs.objects {
        let ciphertext = client
            .download_artifact(
                &saved.project_id,
                &location.artifact_id,
                &saved.endpoint_fingerprint,
            )
            .await?;
        let bytes = super::crypto::open_run_object(
            &key,
            &saved.run_id,
            EncryptionPurpose::Result,
            &ciphertext,
        )?;
        let object = ProgramExecutionObject {
            reference: location.reference.clone(),
            bytes,
        };
        object
            .validate()
            .context("remote result object failed integrity validation")?;
        objects.push(object);
    }
    Ok(objects)
}

pub async fn attach(run_id: &str, no_follow: bool, json: bool) -> Result<()> {
    let (client, saved) = saved_client(run_id).await?;
    loop {
        let run = client
            .api()
            .get_run(&saved.project_id, run_id)
            .await
            .map_err(public_error)?
            .into_inner();
        if terminal(&run.state) {
            return print_terminal(&client, &saved, run, json).await;
        }
        if no_follow {
            if json {
                println!("{}", serde_json::to_string(&run)?);
            } else {
                print_run(&run);
            }
            return Ok(());
        }
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_secs(1)) => {}
            _ = tokio::signal::ctrl_c() => {
                eprintln!("{}", crate::presentation::stderr().muted(
                    "Detached; the remote job is still running."
                ));
                return Ok(());
            }
        }
    }
}

async fn print_terminal(
    client: &ExecutionClient,
    saved: &secret::SavedRemoteRun,
    run: runmat_server_client::execution::RunResponse,
    json: bool,
) -> Result<()> {
    let key = saved.key()?;
    if let Some(artifact_id) = &run.result_artifact_id {
        let ciphertext = client
            .download_artifact(&saved.project_id, artifact_id, &saved.endpoint_fingerprint)
            .await?;
        let plaintext =
            super::crypto::open_run_object(&key, &run.id, EncryptionPurpose::Result, &ciphertext)?;
        let outputs = ProgramExecutionOutputs::decode_terminal(&plaintext)
            .context("remote result payload failed integrity validation")?;
        super::console::validate_requested_capture(&outputs, saved.console, saved.console_budget)?;
        if !json {
            super::console::print_outputs(&outputs)?;
        }
        if let secret::SavedOutputIntent::FeaStudy {
            study_id,
            expectation,
            assessment_functions,
        } = &saved.output_intent
        {
            let objects = download_output_objects(client, saved, &outputs).await?;
            let result = crate::commands::fea::remote::materialize_fea_study(
                &run.id,
                outputs.response,
                objects,
                (**expectation).clone(),
                assessment_functions,
            )
            .await?;
            return crate::commands::fea::result_presentation::print_fea_result(
                study_id,
                &result.result,
                &result.publication,
                json,
            );
        }
        if let secret::SavedOutputIntent::FeaSweep {
            sweep_id,
            case_ids,
            expectation,
            assessment_functions,
        } = &saved.output_intent
        {
            let objects = download_output_objects(client, saved, &outputs).await?;
            let result = crate::commands::fea::remote::materialize_fea_sweep(
                &run.id,
                outputs.response,
                objects,
                (**expectation).clone(),
                assessment_functions,
            )
            .await?;
            return crate::commands::fea::result_presentation::print_fea_sweep_result(
                sweep_id, case_ids, &result, json,
            );
        }
        if let secret::SavedOutputIntent::Mesh {
            solver_mesh_path,
            evidence_path,
            force,
            materialization,
        } = &saved.output_intent
        {
            let objects = download_output_objects(client, saved, &outputs).await?;
            let result = crate::commands::mesh::materialize_remote_outputs(
                outputs.response,
                objects,
                solver_mesh_path,
                evidence_path,
                *force,
            )?;
            if *materialization == secret::OutputMaterialization::Pending {
                secret::mark_output_materialized(&run.id)?;
            }
            return print_materialized_mesh(&run, solver_mesh_path, evidence_path, &result, json);
        }
        if let secret::SavedOutputIntent::StructuralStudy {
            continuation,
            input_materializations,
            revision,
            materialization,
            result,
        } = &saved.output_intent
        {
            if *materialization == secret::OutputMaterialization::Materialized {
                let result = result.as_ref().context(
                    "saved structural study materialization omitted its completed result",
                )?;
                if json {
                    crate::commands::fea::print_envelope(result, true)?;
                } else {
                    crate::commands::fea::print_study_run_summary(&result.data, false);
                }
                return Ok(());
            }
            let objects = download_output_objects(client, saved, &outputs).await?;
            let envelope = crate::commands::fea::remote::materialize_remote_outputs(
                &run.id,
                outputs.response,
                objects,
                continuation,
                input_materializations,
                revision.clone(),
            )?;
            secret::mark_structural_study_materialized(&run.id, envelope.clone())?;
            if json {
                crate::commands::fea::print_envelope(&envelope, true)?;
            } else {
                crate::commands::fea::print_study_run_summary(&envelope.data, false);
            }
            return Ok(());
        }
        if let secret::SavedOutputIntent::StructuralSweep {
            spec,
            continuations,
            input_materializations,
            revision,
            materialization,
            result,
        } = &saved.output_intent
        {
            if *materialization == secret::OutputMaterialization::Materialized {
                let result = result.as_ref().context(
                    "saved structural sweep materialization omitted its completed result",
                )?;
                if json {
                    crate::commands::fea::print_envelope(result, true)?;
                } else {
                    crate::commands::fea::print_sweep_run_summary(&result.data);
                }
                return Ok(());
            }
            let objects = download_output_objects(client, saved, &outputs).await?;
            let envelope = crate::commands::fea::remote::materialize_remote_sweep_outputs(
                &run.id,
                outputs.response,
                objects,
                spec,
                continuations,
                input_materializations,
                revision.clone(),
            )?;
            secret::mark_structural_sweep_materialized(&run.id, envelope.clone())?;
            if json {
                crate::commands::fea::print_envelope(&envelope, true)?;
            } else {
                crate::commands::fea::print_sweep_run_summary(&envelope.data);
            }
            return Ok(());
        }
        let result_object_count = outputs.objects.len();
        let response = outputs.response;
        if json {
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "run": run,
                    "result": response,
                    "resultObjectCount": result_object_count,
                    "console": outputs.console,
                    "consoleScopes": outputs.console_scopes,
                    "consoleBudget": outputs.console_budget,
                    "delegatedConsoleRoot": outputs.delegated_console_root,
                }))?
            );
            super::result::ensure_terminal_success(
                response,
                super::result::ResultOrigin::Attached,
            )?;
        } else {
            print_run(&run);
            println!(
                "{}",
                super::result::format_terminal_result(
                    response,
                    super::result::ResultOrigin::Attached,
                )?
            );
        }
        return Ok(());
    }
    let error = error_of(client, saved, &run, true).await;
    if json && run.diagnostic_artifact_id.is_some() {
        println!(
            "{}",
            serde_json::to_string(&serde_json::json!({ "run": run, "diagnostic": error }))?
        );
    } else if json {
        println!("{}", serde_json::to_string(&run)?);
    } else {
        print_run(&run);
    }
    bail!("{error}");
}

/// The error text of a run without a result. A text that cannot be read, for example because the
/// server refused the program's upload, leaves the reason that the server knows. `time_option` is
/// whether the command that sent the run has `--time-limit`.
async fn error_of(
    client: &ExecutionClient,
    saved: &secret::SavedRemoteRun,
    run: &runmat_server_client::execution::RunResponse,
    time_option: bool,
) -> String {
    let over = || cluster_time_reached(run.resources.maximum_wall_millis, time_option);
    if run.reason_code.as_deref() == Some("cluster-time-over") {
        return over();
    }
    let Some(artifact_id) = &run.diagnostic_artifact_id else {
        return end_text(run);
    };
    match diagnostic(client, saved, &run.id, artifact_id).await {
        Ok(text) if runmat_execution_runner_native::reached_cluster_time(&text) => over(),
        Ok(text) => text,
        Err(error) => {
            eprintln!("The error text of the run could not be read: {error:#}");
            end_text(run)
        }
    }
}

async fn diagnostic(
    client: &ExecutionClient,
    saved: &secret::SavedRemoteRun,
    run_id: &str,
    artifact_id: &str,
) -> Result<String> {
    let ciphertext = client
        .download_artifact(&saved.project_id, artifact_id, &saved.endpoint_fingerprint)
        .await?;
    let purpose = EncryptionPurpose::DetailedEvent;
    let text = super::crypto::open_run_object(&saved.key()?, run_id, purpose, &ciphertext)?;
    String::from_utf8(text).context("remote diagnostic is not valid UTF-8")
}

/// Why a run ended without a result. A server that knows a sentence for the reason sends it.
fn end_text(run: &runmat_server_client::execution::RunResponse) -> String {
    if run.reason_code.as_deref() == Some("cluster-time-over") {
        return cluster_time_reached(run.resources.maximum_wall_millis, false);
    }
    run.reason_message
        .clone()
        .or_else(|| {
            let code = run.reason_code.as_deref()?;
            reason_text(code)
                .map(Into::into)
                .or_else(|| ended_for_memory(code))
        })
        .unwrap_or_else(|| match run.state.as_str() {
            "cancelled" => "The run was cancelled.".into(),
            state => format!("remote run ended in state '{state}' without a terminal result"),
        })
}

fn cluster_time_reached(maximum_wall_millis: i64, time_option: bool) -> String {
    let time = if maximum_wall_millis % 60_000 == 0 {
        format!("{} min", maximum_wall_millis / 60_000)
    } else {
        format!("{} s", maximum_wall_millis / 1_000)
    };
    let hint = if time_option {
        " Run it again with a longer `--time-limit`."
    } else {
        ""
    };
    format!("The run reached the end of its cluster time of {time}.{hint}")
}

/// A reason that the server or the node agent gave because the run could not send a message of
/// its own.
fn reason_text(code: &str) -> Option<&'static str> {
    match code {
        "data-too-large" => Some(
            "The run had to store data that is larger than the server accepts, so it was ended. Save or return less data.",
        ),
        "start-failed" | "driver-start-failed" => Some(
            "The cluster machine couldn't start the run, so nothing was computed. The log of the node agent on that machine says why.",
        ),
        "machine-gone" => Some(
            "The cluster machine stopped answering before the run started, so nothing was computed. Send the run again.",
        ),
        "program-ended" | "driver-failed" => Some(
            "The run's program ended before it reported a result. The log of the node agent on that machine says more.",
        ),
        "driver-unresponsive" => Some(
            "The run's program stopped responding, so the cluster machine ended it. The log of the node agent on that machine says more.",
        ),
        "worker-lost" => Some(
            "A worker of the run stopped answering, so the run was ended. Send the run again.",
        ),
        _ => None,
    }
}

/// The node agent sends the numbers in the code, such as `memory-used-9346-of-1024-mib`.
fn ended_for_memory(code: &str) -> Option<String> {
    let numbers = code.strip_prefix("memory-used-")?.strip_suffix("-mib")?;
    let (used, requested) = numbers.split_once("-of-")?;
    let gigabytes = |mebibytes: &str| Some(mebibytes.parse::<u64>().ok()? as f64 * 1.048576e-3);
    Some(format!(
        "The run was ended because its machine ran short of memory. It used {:.2} GB and had requested {:.2} GB. Make the job smaller, for example with a coarser mesh, or use a machine with more memory.",
        gigabytes(used)?,
        gigabytes(requested)?
    ))
}

fn print_materialized_mesh(
    run: &runmat_server_client::execution::RunResponse,
    solver_mesh_path: &std::path::Path,
    evidence_path: &std::path::Path,
    result: &crate::commands::mesh::MeshOutputSummary,
    json: bool,
) -> Result<()> {
    if json {
        println!(
            "{}",
            serde_json::to_string(&serde_json::json!({
                "run": run,
                "solverMeshArtifactPath": solver_mesh_path,
                "meshingEvidenceArtifactPath": evidence_path,
                "canonicalDigest": crate::commands::mesh::hex_digest(
                    result.canonical_digest.bytes()
                ),
                "nodeCount": result.node_count,
                "elementCount": result.element_count,
                "boundaryFaceCount": result.boundary_face_count,
                "materialized": true,
            }))?
        );
    } else {
        print_run(run);
        println!("Verified solver mesh available");
        println!("  mesh: {}", solver_mesh_path.display());
        println!("  evidence: {}", evidence_path.display());
    }
    Ok(())
}

pub(super) async fn saved_client(
    run_id: &str,
) -> Result<(ExecutionClient, secret::SavedRemoteRun)> {
    let mut saved = secret::load(run_id)?;
    let mut config = RemoteConfig::load()?;
    let current_server = resolve_server_url(&config, None)?;
    if current_server.trim_end_matches('/') != saved.server_url.trim_end_matches('/') {
        bail!(
            "saved run belongs to {}, but the active Server is {}",
            saved.server_url,
            current_server
        );
    }
    let selected = resolve_public_project_id(&config, None)?;
    let saved_project = runmat_server_client::ids::ProjectId::from_uuid(
        runmat_server_client::auth::parse_project_id_input(&saved.project_id)
            .context("saved run contains an invalid project identity")?,
    );
    if selected != saved_project {
        bail!(
            "saved run belongs to project {}, but the active project is {}",
            saved.project_id,
            selected
        );
    }
    let token = resolve_auth_token(&mut config, &current_server).await?;
    // Legacy persisted UUID shorthand and current public IDs denote the same project.
    // Normalize only the transport representation after checking server/project ownership.
    saved.project_id = saved_project.to_string();
    Ok((ExecutionClient::new(&current_server, &token)?, saved))
}

fn terminal(state: &str) -> bool {
    matches!(
        state,
        "succeeded" | "failed" | "cancelled" | "expired" | "indeterminate"
    )
}

fn print_run(run: &runmat_server_client::execution::RunResponse) {
    println!(
        "{}\t{}\t{}\t{}",
        run.id, run.state, run.cluster_id, run.updated_at
    );
}

#[cfg(test)]
mod reason_tests {
    use super::ended_for_memory;

    #[test]
    fn a_run_ended_for_memory_names_both_numbers() {
        assert_eq!(
            ended_for_memory("memory-used-9346-of-1024-mib").unwrap(),
            "The run was ended because its machine ran short of memory. It used 9.80 GB and had requested 1.07 GB. Make the job smaller, for example with a coarser mesh, or use a machine with more memory."
        );
        assert_eq!(ended_for_memory("cancelled"), None);
    }
}

#[cfg(test)]
mod cluster_time_tests {
    use super::*;

    #[test]
    fn the_end_of_the_cluster_time_names_its_length_and_an_option_that_exists() {
        assert!(runmat_execution_runner_native::reached_cluster_time(
            "study `a`: the run reached the end of its cluster time"
        ));
        assert_eq!(
            cluster_time_reached(3_600_000, true),
            "The run reached the end of its cluster time of 60 min. Run it again with a longer `--time-limit`."
        );
        assert_eq!(
            cluster_time_reached(90_000, false),
            "The run reached the end of its cluster time of 90 s."
        );
    }
}
