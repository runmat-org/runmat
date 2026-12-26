//! Browser adapter for checked-source serial execution.
use super::fea_run_context::LocalFeaRunContext;
use super::session::RunMatWasm;
use crate::runtime::filesystem::captured::CapturedFilesystem;
use crate::wire::errors::{js_error, js_value_to_string};
use runmat_analysis_execution::{
    GeometryProviderProfile, PreparedFeaGeometry, PreparedGeometryMaterializationProgram,
    PreparedGeometrySource, SerialAnalysisHost,
};
use runmat_core::{FeaGeometryExecutionHost, PreparedSerialFeaStudy};
use runmat_execution::Digest;
use runmat_filesystem::workspace_access::SealedWorkspaceCommitKey;
use runmat_runtime::analysis::fea_run_admission::{FeaRunKind, FeaRunOutcome, FeaRunRequest};
use runmat_runtime::analysis::AnalysisExecutionReadiness;
use std::{future::Future, io, path::Path, pin::Pin};
use wasm_bindgen::{prelude::*, JsCast};

mod plan;
mod platform;
pub(super) use plan::browser_fea_plan;
use platform::admit;
pub(super) use platform::{free_heap_bytes, install_publication_memory, instance_budget_bytes};
use runmat_core::{BrowserResourceLimit, BrowserResourceTerm};

const PUBLICATION_HOST_REASON: &str = "Result storage is unavailable in this browser workspace.";

// Capability metadata does not open or materialize storage while showing choices.
pub(crate) struct BrowserFeaSelection {
    id: String,
    path: String,
    checked_revision: [u8; 32],
}
struct BrowserGeometryHost<'a> {
    context: &'a LocalFeaRunContext,
}

struct BrowserArtifactJournal<'a> {
    plan: &'a str,
    record: &'a js_sys::Function,
}

impl runmat_runtime::analysis::storage::AnalysisArtifactSealJournal for BrowserArtifactJournal<'_> {
    fn record_before_finish(
        &self,
        key: SealedWorkspaceCommitKey,
    ) -> Pin<Box<dyn Future<Output = io::Result<()>> + '_>> {
        Box::pin(async move {
            let key = crate::wire::json_contract_to_js(&key)
                .map_err(|error| io::Error::other(error.to_string()))?;
            let result = self
                .record
                .call2(&JsValue::UNDEFINED, &JsValue::from_str(self.plan), &key)
                .map_err(|_| io::Error::other("the selected simulation journal refused the key"))?;
            let promise: js_sys::Promise = result.dyn_into().map_err(|_| {
                io::Error::other(
                    "the selected simulation journal did not return a durable acknowledgement",
                )
            })?;
            let ack = wasm_bindgen_futures::JsFuture::from(promise)
                .await
                .map_err(|_| {
                    io::Error::other("the selected simulation journal could not retain the key")
                })?;
            if ack.as_bool() != Some(true) {
                return Err(io::Error::other(
                    "the selected simulation journal did not acknowledge the key",
                ));
            }
            Ok(())
        })
    }
}
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(catch,js_name=__runmatOcctExecute)]
    pub(super) async fn exact_execute(json: &str, delegation: JsValue) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(catch,js_name=__runmatExecutePreparedFeaStudy)]
    async fn execute_prepared(
        request: js_sys::Uint8Array,
        memory_bytes: f64,
        delegation: JsValue,
    ) -> Result<JsValue, JsValue>;
}
impl FeaGeometryExecutionHost for BrowserGeometryHost<'_> {
    async fn ensure_preparation_capacity(
        &self,
        additional: runmat_simulation_usage::OperationCount,
    ) -> Result<(), runmat_runtime::analysis::fea_run_admission::FeaRunDenied> {
        self.context
            .ensure_preparation_capacity(additional)
            .await
            .map_err(super::fea_lease::denial_from_js)
    }
    async fn provider_profile(&self) -> Result<GeometryProviderProfile, String> {
        serde_json::from_str(
            &exact_execute("{\"operation\":\"profile\"}", JsValue::UNDEFINED)
                .await
                .map_err(js_value_to_string)?
                .as_string()
                .ok_or("Invalid geometry profile response.")?,
        )
        .map_err(|e| e.to_string())
    }
    async fn materialize_and_mesh(
        &self,
        program: PreparedGeometryMaterializationProgram,
        source: PreparedGeometrySource,
        settings: runmat_meshing_core::MeshingRequestSettings,
    ) -> Result<PreparedFeaGeometry, runmat_core::FeaStudyPreparationError> {
        let mut objects = source.objects;
        objects.push(program.descriptor);
        let json=serde_json::to_string(&serde_json::json!({"operation":"materialize_and_mesh","program":program.program,"objects":objects,"settings":settings})).map_err(|e|e.to_string())?;
        let response = exact_execute(
            &json,
            self.context
                .worker_context(
                    &json,
                    super::fea_run_context::WorkerWorkClass::OcctPreparation,
                )
                .await
                .map_err(preparation_error_from_js)?,
        )
        .await
        .map_err(preparation_error_from_js)?;
        self.context
            .retire_finished()
            .await
            .map_err(preparation_error_from_js)?;
        serde_json::from_str(
            &response
                .as_string()
                .ok_or("Invalid geometry execution response.")?,
        )
        .map_err(|e| e.to_string().into())
    }
}
fn preparation_error_from_js(error: JsValue) -> runmat_core::FeaStudyPreparationError {
    if let Ok(value) = js_sys::Reflect::get(&error, &JsValue::from_str("meshingFailure")) {
        if let Ok(failure) =
            serde_wasm_bindgen::from_value::<runmat_meshing_core::MeshingFailure>(value)
        {
            if failure.validate().is_ok() {
                return runmat_core::FeaStudyPreparationError::Meshing(Box::new(failure));
            }
        }
    }
    js_value_to_string(error).into()
}
#[wasm_bindgen]
impl RunMatWasm {
    #[wasm_bindgen(js_name=setFeaRunAdmission)]
    pub fn set_fea_run_admission_js(&self, admission: JsValue) -> Result<(), JsValue> {
        if self.active_fea_lease.borrow().is_some() || self.pending_fea_admission.get() {
            return Err(js_error(
                "Finish the active FEA run before replacing its admission host.",
            ));
        }
        *self.fea_admission.borrow_mut() = if admission.is_null() || admission.is_undefined() {
            None
        } else {
            Some(admission)
        };
        Ok(())
    }

    #[wasm_bindgen(js_name=renewFeaRunLease)]
    pub fn renew_fea_run_lease_js(&self, run_id: String, lease: JsValue) -> Result<(), JsValue> {
        let lease: super::fea_lease::Lease =
            serde_wasm_bindgen::from_value(lease).map_err(|_| {
                super::fea_lease::denied_to_js(
                    runmat_runtime::analysis::fea_run_admission::FeaRunDenied::LicenseInvalid,
                )
            })?;
        let slot = self.active_fea_lease.borrow();
        let active = slot
            .as_ref()
            .filter(|active| active.run_id == run_id && active.lease_id == lease.lease_id)
            .ok_or_else(|| {
                super::fea_lease::denied_to_js(
                    runmat_runtime::analysis::fea_run_admission::FeaRunDenied::LicenseInvalid,
                )
            })?;
        active
            .control
            .renew(lease.budget()?)
            .map_err(super::fea_lease::denied_to_js)
    }
    #[wasm_bindgen(js_name=delegateFeaWorker)]
    pub fn delegate_fea_worker_js(&self, context: JsValue) -> Result<JsValue, JsValue> {
        let slot = self.active_fea_lease.borrow();
        slot.as_ref()
            .ok_or_else(|| {
                super::fea_lease::denied_to_js(
                    runmat_runtime::analysis::fea_run_admission::FeaRunDenied::SignInRequired,
                )
            })?
            .delegate_worker(context)
    }
    #[wasm_bindgen(js_name=reportFeaWorker)]
    pub fn report_fea_worker_js(
        &self,
        context: JsValue,
        usage: JsValue,
        final_report: bool,
    ) -> Result<JsValue, JsValue> {
        let slot = self.active_fea_lease.borrow();
        slot.as_ref()
            .ok_or_else(|| {
                super::fea_lease::denied_to_js(
                    runmat_runtime::analysis::fea_run_admission::FeaRunDenied::SignInRequired,
                )
            })?
            .report_worker(context, usage, final_report)
    }
    #[wasm_bindgen(js_name=startFeaWorker)]
    pub fn start_fea_worker_js(&self, context: JsValue) -> Result<(), JsValue> {
        let slot = self.active_fea_lease.borrow();
        slot.as_ref()
            .ok_or_else(|| {
                super::fea_lease::denied_to_js(
                    runmat_runtime::analysis::fea_run_admission::FeaRunDenied::SignInRequired,
                )
            })?
            .start_worker(context)
    }
    #[wasm_bindgen(js_name=discardUndispatchedFeaWorker)]
    pub fn discard_undispatched_fea_worker_js(
        &self,
        context: JsValue,
        receipt: JsValue,
    ) -> Result<(), JsValue> {
        let slot = self.active_fea_lease.borrow();
        slot.as_ref()
            .ok_or_else(|| {
                super::fea_lease::denied_to_js(
                    runmat_runtime::analysis::fea_run_admission::FeaRunDenied::SignInRequired,
                )
            })?
            .discard_undispatched_worker(context, receipt)
    }
    #[wasm_bindgen(js_name=acquireFeaWorkerGrant)]
    pub async fn acquire_fea_worker_grant_js(
        &self,
        context: JsValue,
        required_ops: JsValue,
    ) -> Result<JsValue, JsValue> {
        let active = self
            .active_fea_lease
            .borrow()
            .as_ref()
            .cloned()
            .ok_or_else(|| {
                super::fea_lease::denied_to_js(
                    runmat_runtime::analysis::fea_run_admission::FeaRunDenied::SignInRequired,
                )
            })?;
        let host = self
            .fea_admission
            .borrow()
            .as_ref()
            .cloned()
            .ok_or_else(|| {
                super::fea_lease::denied_to_js(
                    runmat_runtime::analysis::fea_run_admission::FeaRunDenied::SignInRequired,
                )
            })?;
        active.acquire_worker(context, required_ops, host).await
    }
    #[wasm_bindgen(js_name=retireFeaWorker)]
    pub fn retire_fea_worker_js(&self, context: JsValue, receipt: JsValue) -> Result<(), JsValue> {
        let slot = self.active_fea_lease.borrow();
        slot.as_ref()
            .ok_or_else(|| {
                super::fea_lease::denied_to_js(
                    runmat_runtime::analysis::fea_run_admission::FeaRunDenied::SignInRequired,
                )
            })?
            .retire_worker(context, receipt)
    }
    #[wasm_bindgen(js_name=planFeaSource)]
    pub async fn plan_fea_source_js(
        &self,
        path: String,
        inputs: JsValue,
    ) -> Result<JsValue, JsValue> {
        let (filesystem, path) = CapturedFilesystem::simulation(&path, inputs)?;
        self.plan_fea_source_in_scope(path, &filesystem).await
    }

    #[wasm_bindgen(js_name=runFeaSource)]
    pub async fn run_fea_source_js(
        &self,
        path: String,
        plan_id: String,
        inputs: JsValue,
    ) -> Result<JsValue, JsValue> {
        let (filesystem, path) = CapturedFilesystem::simulation(&path, inputs)?;
        self.run_fea_source_in_scope(path, plan_id, &filesystem)
            .await
    }

    /// Use only a host-selected durable recorder from the original run owner.
    /// The returned Promise must resolve true after the exact key is durable.
    #[wasm_bindgen(js_name=runFeaSourceWithRetainedReceipt)]
    pub async fn run_fea_source_with_retained_receipt_js(
        &self,
        path: String,
        plan_id: String,
        inputs: JsValue,
        record: js_sys::Function,
    ) -> Result<JsValue, JsValue> {
        let (filesystem, path) = CapturedFilesystem::simulation(&path, inputs)?;
        self.run_fea_source_with_journal(path, plan_id, &filesystem, Some(&record))
            .await
    }

    /// Recover only the exact publication recorded by a previous Worker.
    /// The currently selected filesystem still has to attest the writer.
    #[wasm_bindgen(js_name=recoverFeaWorkspacePublication)]
    pub async fn recover_fea_workspace_publication_js(
        &self,
        record: JsValue,
    ) -> Result<JsValue, JsValue> {
        let key: SealedWorkspaceCommitKey = serde_wasm_bindgen::from_value(record)
            .map_err(|_| js_error("Invalid simulation publication key."))?;
        let (filesystem, _) =
            CapturedFilesystem::simulation(&key.logical_selection().root, JsValue::UNDEFINED)?;
        let _session = self.take_session()?;
        let cancellation = runmat_execution::cancellation::CancellationSource::new();
        let _interrupt =
            super::session::install_wasm_interrupt(&self.active_interrupt, cancellation.clone());
        let outcome = super::session::await_wasm_preparation(&cancellation, async {
            filesystem
                .run_original(async {
                    let provider = runmat_filesystem::current_provider();
                    key.lookup_with_selected_provider(&provider, key.finish_request(), &mut || {
                        if cancellation.token().is_cancelled() {
                            Err(io::Error::new(
                                io::ErrorKind::Interrupted,
                                "simulation recovery was cancelled",
                            ))
                        } else {
                            Ok(())
                        }
                    })
                    .await
                    .map_err(|error| js_error(&error.to_string()))
                })
                .await?
        })
        .await?;
        crate::wire::json_contract_to_js(&outcome).map_err(|error| js_error(&error.to_string()))
    }
}

impl RunMatWasm {
    pub(super) async fn plan_fea_source_in_scope(
        &self,
        path: String,
        filesystem: &CapturedFilesystem,
    ) -> Result<JsValue, JsValue> {
        let mut session = self.take_session()?;
        let cancellation = runmat_execution::cancellation::CancellationSource::new();
        let _interrupt =
            super::session::install_wasm_interrupt(&self.active_interrupt, cancellation.clone());
        let publication_supported = super::session::await_wasm_preparation(
            &cancellation,
            filesystem.publication_supported(),
        )
        .await?;
        super::session::await_wasm_preparation(&cancellation, async {
            filesystem
                .read
                .run(async {
                    self.fea_selection.borrow_mut().take();
                    let source = session
                        .load_and_check_fea_source_path(Path::new(&path))
                        .await
                        .map_err(|e| js_error(&e))?;
                    ensure_not_cancelled(&cancellation)?;
                    let plan = browser_fea_plan(&session, &source, publication_supported)?;
                    let ready = plan
                        .candidates
                        .iter()
                        .any(|candidate| candidate.readiness == AnalysisExecutionReadiness::Ready);
                    // A choice is bound to checked inputs, not to a prematurely generated mesh.
                    *self.fea_selection.borrow_mut() = ready.then_some(BrowserFeaSelection {
                        id: plan.plan_id.clone(),
                        path,
                        checked_revision: plan.revision,
                    });
                    crate::wire::json_contract_to_js(&plan).map_err(|e| js_error(&e.to_string()))
                })
                .await
                .map_err(|error| js_error(&error.to_string()))?
        })
        .await
    }
    /// Runs a checked study as one `fea.study` trace span with a step span per phase (see
    /// `runmat_analysis_fea::progress::trace`).
    pub(super) async fn run_fea_source_in_scope(
        &self,
        path: String,
        plan_id: String,
        filesystem: &CapturedFilesystem,
    ) -> Result<JsValue, JsValue> {
        self.run_fea_source_with_journal(path, plan_id, filesystem, None)
            .await
    }

    async fn run_fea_source_with_journal(
        &self,
        path: String,
        plan_id: String,
        filesystem: &CapturedFilesystem,
        record: Option<&js_sys::Function>,
    ) -> Result<JsValue, JsValue> {
        use tracing::Instrument;
        let study = runmat_analysis_fea::progress::trace::study_span(&path);
        self.run_fea_source_in_study_span(path, plan_id, filesystem, &study, record)
            .instrument(study.clone())
            .await
    }

    async fn run_fea_source_in_study_span(
        &self,
        path: String,
        plan_id: String,
        filesystem: &CapturedFilesystem,
        study_span: &tracing::Span,
        record: Option<&js_sys::Function>,
    ) -> Result<JsValue, JsValue> {
        use runmat_analysis_fea::progress::trace::{self, StudyStep};
        use tracing::Instrument;
        let mut session = self.take_session()?;
        let cancellation = runmat_execution::cancellation::CancellationSource::new();
        let _interrupt =
            super::session::install_wasm_interrupt(&self.active_interrupt, cancellation.clone());
        if !super::session::await_wasm_preparation(
            &cancellation,
            filesystem.publication_supported(),
        )
        .await?
        {
            return Err(js_error(PUBLICATION_HOST_REASON));
        }
        let _progress = runmat_analysis_fea::replace_fea_progress_context(
            runmat_analysis_fea::FeaProgressContext {
                handler: Some(browser_progress_handler()),
                cancellation: runmat_analysis_fea::FeaCancellationToken::from_token(
                    cancellation.token(),
                ),
                ..Default::default()
            },
        );
        let check_step = StudyStep::Check.span();
        let fresh = super::session::await_wasm_preparation(&cancellation, async {
            filesystem
                .read
                .run(session.load_and_check_fea_source_path(Path::new(&path)))
                .await
                .map_err(|error| js_error(&error.to_string()))?
                .map_err(|e| js_error(&e))
        })
        .instrument(check_step.clone())
        .await?;
        let errors = fresh
            .diagnostics()
            .filter(|diagnostic| {
                diagnostic.severity == runmat_analysis_language::FeaDiagnosticSeverity::Error
            })
            .count();
        trace::finish(&check_step, &trace::check_result(errors));
        drop(check_step);
        ensure_not_cancelled(&cancellation)?;
        let checked = fresh.check_result();
        {
            let slot = self.fea_selection.borrow();
            let pending = slot
                .as_ref()
                .ok_or_else(|| js_error("Prepare this simulation before running."))?;
            if pending.id != plan_id
                || pending.path != path
                || pending.checked_revision != checked.revision.0
            {
                return Err(js_error(
                    "The simulation changed. Refresh its execution options before running.",
                ));
            }
        }
        self.fea_selection
            .borrow_mut()
            .take()
            .ok_or_else(|| js_error("The selected execution options are no longer available."))?;
        // Refuse before any mesh when the estimated solve cannot fit this instance, with the
        // budget statement and suggested mesh size the plan showed.
        if let runmat_core::FeaMemoryAssessment::Refused(refusal) = fresh
            .fea_memory_assessment(&runmat_core::FeaMemoryBudget::browser(&platform::measure()))
            .map_err(|e| js_error(&e))?
        {
            return Err(crate::wire::json_contract_to_js(&refusal.diagnostic())
                .unwrap_or_else(|_| js_error(&refusal.message())));
        }
        // Await the installed host before the first mesh/solve effect.
        // The check-time operations estimate travels with the lease request: the host records
        // it, and admission refuses before any work when it exceeds the allowance left.
        let estimate = fresh
            .fea_execution_preflight()
            .ok()
            .and_then(|preflight| preflight.estimate)
            .and_then(|estimate| estimate.operations(instance_budget_bytes()))
            .and_then(|operations| operations.total().ok());
        let request = FeaRunRequest::local(
            FeaRunKind::MeshAndSolve,
            1000,
            checked_study_identity(&fresh)?,
        )
        .map_err(super::fea_lease::denied_to_js)?
        .with_estimate(estimate);
        trace::record_run_id(study_span, &request.run_id);
        let context = super::fea_async_host::start(
            self.fea_admission.clone(),
            self.active_fea_lease.clone(),
            self.pending_fea_admission.clone(),
            request,
        )
        .await
        .map_err(super::fea_lease::denied_to_js)?;
        let observation = session
            .fea_execution_timing_profile()
            .for_source(&fresh, runmat_core::FeaTimingRoute::BrowserCheckedSource, 1)
            .ok()
            .map(|key| key.start());
        let outcome = context.scope().run_checked_result_future(async {
            ensure_not_cancelled(&cancellation)?;
            context.check().await?;
            let result = filesystem.run(async {
            // First mesh only after explicit Run. The planner chooses the solve path
            // within the budget of the owned numerical worker (a fresh instance of
            // this module) less the request text it reads; the gate below admits
            // exactly the plan it produced.
            let budget = instance_budget_bytes();
            let study = fresh.prepare_serial_fea_study(&BrowserGeometryHost { context: &context }, &format!("browser-fea:{plan_id}"), Some(budget))
                .await.map_err(|error| crate::wire::json_contract_to_js(&error.diagnostic()).unwrap_or_else(|_| js_error(&error.to_string())))?;
            ensure_not_cancelled(&cancellation)?;
            let request_bytes = study.request_bytes().map_err(|e| js_error(&e))?;
            admit(BrowserResourceLimit::check(
                BrowserResourceTerm::PreparedRequest,
                request_bytes,
                free_heap_bytes(),
            ))?;
            admit(runmat_core::admit_browser_solve(&study.resource_plan, request_bytes, budget))?;
            let request =
                serde_json::to_string(&study).map_err(|e| js_error(&e.to_string()))?;
            // The owned numerical worker solves; its own trace holds the solver detail.
            let solve_step = StudyStep::Solve.span();
            let steps = study.compiled.model.sequence.steps.len();
            let response = async {
                execute_prepared(
                    js_sys::Uint8Array::from(request.as_bytes()),
                    budget as f64,
                    context.worker_context(&request, super::fea_run_context::WorkerWorkClass::Numerical).await?,
                )
                .await
            }
            .instrument(solve_step.clone())
            .await?;
            trace::finish(&solve_step, &trace::steps_result(steps));
            drop(solve_step);
            drop(request);
            context.retire_finished().await?;
            let response = response
                .dyn_into::<js_sys::Uint8Array>()
                .map_err(|_| js_error("Invalid numerical execution response."))?;
            admit(BrowserResourceLimit::check(
                BrowserResourceTerm::NumericalResult,
                u64::from(response.length()),
                free_heap_bytes(),
            ))?;
            let json = response.to_vec();
            drop(response);
            context.check().await?;
            ensure_not_cancelled(&cancellation)?;
            let numerical: runmat_core::SerialFeaNumericalResult =
                serde_json::from_slice(&json).map_err(|e| js_error(&e.to_string()))?;
            drop(json);
            let recover_step = StudyStep::Recover.span();
            let outputs = study.compiled.outputs.len();
            let result = recover_step
                .in_scope(|| study.complete(numerical))
                .map_err(|e| js_error(&e))?;
            trace::finish(&recover_step, &trace::outputs_result(outputs));
            drop(recover_step);
            // Frozen source inputs have finished their job. Result I/O uses the
            // original provider and its canonical workspace transaction authority.
            Ok::<_, JsValue>(result)
            }).await??;
            context.check().await?;
            filesystem.run_original(async {
            let publication_identity = runmat_runtime::analysis::AnalysisStudyCompletionIdentity::new(format!("browser-fea:{plan_id}")).map_err(|e| js_error(&e))?;
            let publish = |_: &dyn runmat_runtime::analysis::storage::AnalysisArtifactStore| {
                let publication = runmat_runtime::analysis::publish_structural_study_result(
                    &result,
                    runmat_runtime::operations::OperationContext::new(None, None),
                    publication_identity,
                ).map_err(|error| js_error(&error.message))?;
                runmat_runtime::analysis::analysis_document_study_result(path, publication.data, Vec::new())
                    .map_err(|error| js_error(&error))
            };
            let payload = match record {
                Some(record) => {
                    let journal = BrowserArtifactJournal { plan: &plan_id, record };
                    runmat_runtime::analysis::storage::with_selected_artifact_publication(&journal, publish).await
                }
                None => runmat_runtime::analysis::storage::with_artifact_access(true, publish).await,
            }.map_err(|error| js_error(&error.to_string()))??;
            let payload =
                crate::wire::json_contract_to_js(&payload).map_err(|e| js_error(&e.to_string()))?;
            Ok(payload)
            }).await?
        })
        .await.map_err(super::fea_lease::execution_error_to_js).and_then(|result| result);
        if let Some(observation) = observation {
            if !cancellation.token().is_cancelled() {
                observation.complete(outcome.is_ok());
            }
        }
        let admitted = context.check().await;
        let settled = context
            .finish(if cancellation.token().is_cancelled() {
                FeaRunOutcome::Cancelled
            } else if outcome.is_ok() {
                FeaRunOutcome::Completed
            } else {
                FeaRunOutcome::Failed
            })
            .await;
        let outcome = super::fea_lease::merge_js_lease_error(outcome, admitted.err());
        super::fea_lease::merge_js_lease_error(outcome, settled.err())
    }
}

/// Reuse the authored study's canonical digest, before materializing geometry.
fn checked_study_identity(
    source: &runmat_core::CheckedFeaSessionSource,
) -> Result<Digest, JsValue> {
    let runmat_runtime::analysis::ResolvedFeaRoot::Study(resolved) = source
        .resolve_root(None)
        .map_err(|error| js_error(&error.to_string()))?
    else {
        return Err(js_error("Run this simulation group in the desktop app."));
    };
    let realized = resolved
        .study
        .realize_with_models(&resolved.models, &resolved.geometry, &[])
        .map_err(|error| js_error(&error.to_string()))?;
    runmat_analysis_fea::study::structural_study_source_digest(
        &realized,
        &resolved.material_catalog,
    )
    .map_err(|error| js_error(&error.to_string()))
}

/// Rate-limited forwarding to the page. A browser host draws heartbeats from its own timer.
fn browser_progress_handler() -> runmat_analysis_fea::progress::FeaProgressHandler {
    runmat_analysis_fea::progress::ProgressRelay::new(std::sync::Arc::new(forward_progress))
        .handler()
}

fn forward_progress(event: runmat_analysis_fea::FeaProgressEvent) {
    if let Ok(callback) =
        js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("__runmatFeaProgress"))
    {
        if let Some(callback) = callback.dyn_ref::<js_sys::Function>() {
            if let Ok(payload) = serde_json::to_string(&event) {
                let _ = callback.call1(&JsValue::UNDEFINED, &JsValue::from_str(&payload));
            }
        }
    }
}

/// Runs inside an owned worker. Its scheduler, receipts and result validation
/// are the same as the in-process serial host; termination belongs to the host.
/// The request and the result are JSON in UTF-8 bytes. A browser string holds less
/// than a large study needs, and Chrome decodes a longer text to an empty string.
#[wasm_bindgen(js_name=executePreparedFeaStudy)]
pub async fn execute_prepared_fea_study(
    request: Vec<u8>,
    memory_bytes: f64,
    worker_context: JsValue,
    worker_admission: JsValue,
) -> Result<js_sys::Uint8Array, JsValue> {
    let json = request_text(request)?;
    // Content JSON is not authority: the trusted parent revalidates its cached
    // admitted root and exact delegation before this worker can solve.
    validate_numerical_input(json.len(), memory_bytes)?;
    let study: PreparedSerialFeaStudy =
        serde_json::from_str(&json).map_err(|error| js_error(&error.to_string()))?;
    let context = std::rc::Rc::new(
        LocalFeaRunContext::for_worker(
            worker_context,
            worker_admission,
            &json,
            study.authored_study_digest,
        )
        .await?,
    );
    // The parsed study and its admission digest hold what the solve needs; release
    // the request text before the solve allocates its workspace.
    drop(json);
    let capacity = super::fea_async_host::BrowserNumericalCapacity::new(&context);
    let checked = context
        .scope()
        .run_checked_result_future(execute_prepared_fea_study_local(
            study,
            memory_bytes,
            &capacity,
        ))
        .await;
    let execution_cancelled = matches!(
        &checked,
        Err(runmat_runtime::analysis::fea_run_admission::FeaRunExecutionError::Cancelled)
    ) || (matches!(&checked, Ok(Err(_)))
        && context.scope().check().is_ok()
        && context.scope().cancellation_token().is_cancelled());
    let result = checked
        .map_err(|error| match error {
            runmat_runtime::analysis::fea_run_admission::FeaRunExecutionError::Denied(denied) => {
                super::fea_lease::denied_to_js(denied)
            }
            runmat_runtime::analysis::fea_run_admission::FeaRunExecutionError::Cancelled => {
                js_error("Simulation cancelled.")
            }
        })
        .and_then(|result| result);
    let result = super::fea_lease::merge_js_lease_error(
        result,
        context
            .scope()
            .check()
            .err()
            .map(super::fea_lease::denied_to_js),
    );
    let outcome = if execution_cancelled || runmat_runtime::interrupt::is_cancelled() {
        FeaRunOutcome::Cancelled
    } else if result.is_ok() {
        FeaRunOutcome::Completed
    } else {
        FeaRunOutcome::Failed
    };
    drop(capacity);
    let context = std::rc::Rc::try_unwrap(context)
        .map_err(|_| js_error("Owned worker admission remained active after execution."))?;
    let settled = context.settle(outcome).await;
    let result = super::fea_lease::merge_js_lease_error(result, settled.err());
    if let Err(error) = &result {
        super::fea_lease::log_worker_failure("executePreparedFeaStudy", error);
    }
    result.map(|json| js_sys::Uint8Array::from(json.as_slice()))
}

/// The JSON text of a worker's request.
pub(super) fn request_text(request: Vec<u8>) -> Result<String, JsValue> {
    String::from_utf8(request).map_err(|error| js_error(&error.to_string()))
}

/// A numerical worker accepts its parent's allowance only within its own budget,
/// and only a request that fits that allowance.
pub(super) fn validate_numerical_input(json_len: usize, memory_bytes: f64) -> Result<(), JsValue> {
    if !memory_bytes.is_finite()
        || !(1.0..=9_007_199_254_740_991.0).contains(&memory_bytes)
        || memory_bytes.fract() != 0.0
    {
        return Err(js_error("Invalid browser numerical execution allowance."));
    }
    admit(runmat_core::admit_worker_request(
        json_len as u64,
        memory_bytes as u64,
        instance_budget_bytes(),
    ))
}

async fn execute_prepared_fea_study_local(
    study: PreparedSerialFeaStudy,
    memory_bytes: f64,
    capacity: &dyn runmat_analysis_execution::AsyncCapacityOwner,
) -> Result<Vec<u8>, JsValue> {
    let progress = runmat_analysis_fea::FeaProgressContext {
        handler: Some(browser_progress_handler()),
        cancellation: runmat_runtime::interrupt::current_interrupt()
            .map(runmat_analysis_fea::FeaCancellationToken::from_token)
            .unwrap_or_default(),
        ..Default::default()
    };
    let future = async {
        let available_memory = memory_bytes as u64;
        runmat_runtime::builtins::wasm_registry::register_all();
        let mut resources = runmat_execution::resource::ResourceInventory {
            cpu_millicores: 1000,
            memory_bytes: available_memory,
            // Scratch shares the admitted budget, as native placement grants it.
            scratch_bytes: available_memory,
            accelerators: Vec::new(),
            capabilities: runmat_analysis_execution::analysis_worker_capabilities(
                std::iter::empty(),
                std::iter::empty(),
                false,
            ),
        };
        resources
            .capabilities
            .insert(runmat_execution::resource::Capability::BrowserWorker);
        let inventory = crate::runtime::execution::controlled::inventory()
            .map_err(|e| js_error(&e))?
            .host;
        let mut host =
            SerialAnalysisHost::new(inventory, resources, Digest::sha256(b"owned-browser-fea"))
                .map_err(|e| js_error(&e.to_string()))?;
        // Run outputs derive from the same admitted budget (native placement's law).
        let mut store = runmat_execution_artifact::cache::MemoryObjectStore::new(
            runmat_execution_artifact::object::ObjectInventoryLimits::admitted(available_memory),
        )
        .map_err(|e| js_error(&e.to_string()))?;
        let numerical = study
            .execute_numerical_with_capacity(
                &mut host,
                &mut store,
                &|| js_sys::Date::now() as u64,
                &runmat_runtime::interrupt::is_cancelled,
                Some(capacity),
            )
            .await
            .map_err(|error| {
                if let runmat_core::PreparedSerialFeaExecutionError::Bridge(bridge) = &error {
                    if let Some(cause) = bridge.accounting_cause() {
                        return super::fea_lease::denied_to_js(
                            runmat_runtime::analysis::fea_run_admission::FeaRunDenied::Accounting(
                                cause.clone(),
                            ),
                        );
                    }
                }
                js_error(&error.to_string())
            })?;
        serde_json::to_vec(&numerical).map_err(|e| js_error(&e.to_string()))
    };
    let mut future = std::pin::pin!(future);
    std::future::poll_fn(|cx| {
        let _progress = runmat_analysis_fea::replace_fea_progress_context(progress.clone());
        std::future::Future::poll(future.as_mut(), cx)
    })
    .await
}

fn ensure_not_cancelled(
    source: &runmat_execution::cancellation::CancellationSource,
) -> Result<(), JsValue> {
    if source.token().is_cancelled() {
        Err(js_error("Simulation cancelled."))
    } else {
        Ok(())
    }
}
