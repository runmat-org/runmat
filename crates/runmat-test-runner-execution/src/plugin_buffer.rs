//! The bounded data part of a selected local worker plugin's group receipt.
//!
//! The scheduler supplies the exact process assignment and frozen test
//! selection. The runtime owns the live plugin and CommunicationBuffer
//! receivers. Neither a payload nor its coordinates grant either authority.

use runmat_execution::value::{
    GraphNode, GraphSelectedObjectKind, PortableSelectedCode, ValueLimits, ValuePayload,
};
use runmat_execution::{
    Digest, FunctionBindingOrigin, PoolBackend, PoolHandle, ProgramExecutionAssignment, TaskId,
};
use runmat_execution_artifact::{ExecutableForm, ProgramExecutionRequest, ProgramTarget};
use runmat_execution_runner::{AttemptSuccess, TaskExecutionEvidence};
use runmat_test::identity::RunId;
use runmat_test::protocol::ProtocolLimits;
use runmat_test::result::{ObservedTestAssignment, ParallelTestAssignment, TestEvidenceOptions};
use runmat_test_runner::worker::RunSubmission;
use serde::{Deserialize, Serialize};

use super::class_group::{check_local_assignment, validate_receipt_size};
use super::workload::{decode_receipt, encode_receipt, test_program_request, TestArtifactContract};

const ARTIFACT: TestArtifactContract = TestArtifactContract {
    mode: "plugin_test_assignment",
    entrypoint: "plugin_test_assignment",
    profile: "selected-native-plugin-test-assignment-v1",
    form: ExecutableForm::PluginTestAssignmentV1,
};

/// Staged local-process program for a test group and its exact authored
/// receiver state. Ordinary observed assignments never select this form.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PluginTestWorkload {
    schema_version: u16,
    submission: RunSubmission,
    selection: ParallelPluginBufferSelection,
    options: TestEvidenceOptions,
    receivers: PortableSelectedCode,
}

impl PluginTestWorkload {
    pub fn submission(&self) -> &RunSubmission {
        &self.submission
    }

    pub fn new(
        submission: RunSubmission,
        selection: ParallelPluginBufferSelection,
        options: TestEvidenceOptions,
        receivers: PortableSelectedCode,
    ) -> Result<Self, String> {
        let workload = Self {
            schema_version: 1,
            submission,
            selection,
            options,
            receivers,
        };
        workload.validate()?;
        Ok(workload)
    }

    pub fn program_request(&self) -> Result<ProgramExecutionRequest, String> {
        self.validate()?;
        test_program_request(
            self,
            &self.submission.plan.program_revision,
            runmat_types::InteropManifest::empty(),
            None,
            ARTIFACT,
        )
    }

    pub fn from_assigned_program(request: &ProgramExecutionRequest) -> Result<Self, String> {
        request.validate().map_err(|error| error.to_string())?;
        if request.artifact.form != ARTIFACT.form
            || request.recipe.execution_mode != ARTIFACT.mode
            || request.recipe.target != ProgramTarget::portable(ARTIFACT.profile)
            || request.recipe.foreign_policy.is_some()
            || request.recipe.interop != runmat_types::InteropManifest::empty()
            || !request.recipe.accelerators.is_empty()
            || !request.environment.entries().is_empty()
            || request.console.is_some()
            || request.requested_outputs != 1
        {
            return Err("program request is not a selected native plugin test assignment".into());
        }
        let selected: Self = serde_json::from_slice(&request.artifact.executable_bytes)
            .map_err(|error| error.to_string())?;
        selected.validate()?;
        check_local_assignment(&selected.selection.pool, request)?;
        if request.assignment.as_ref().map(|worker| worker.task_id) != Some(selected.selection.task)
            || selected.submission.plan.program_revision != request.recipe.program_revision
        {
            return Err("test plugin workload has a different task or program revision".into());
        }
        Ok(selected)
    }

    /// The native worker owns this selection after the actual pool/task check.
    /// VM still needs to admit the archived bodies and restore the receivers.
    pub fn into_parts(
        self,
    ) -> (
        RunSubmission,
        ParallelPluginBufferSelection,
        TestEvidenceOptions,
        PortableSelectedCode,
    ) {
        (
            self.submission,
            self.selection,
            self.options,
            self.receivers,
        )
    }

    fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1
            || !self.receivers.selected_foreign_policies.is_empty()
            || self
                .receivers
                .selected_bundle_archives
                .iter()
                .any(Option::is_some)
        {
            return Err("test plugin workload has unsupported schema or foreign services".into());
        }
        self.options.validate()?;
        self.submission
            .snapshot
            .validate()
            .map_err(|error| error.to_string())?;
        runmat_test::plan::validate_plan(&self.submission.plan)
            .map_err(|error| error.to_string())?;
        self.selection.check_submission(&self.submission)?;
        let code = &self.receivers;
        if code.graph.roots.len() != self.selection.plugin_constructors.len()
            || !code
                .graph
                .roots
                .iter()
                .zip(&self.selection.plugin_constructors)
                .all(|(root, expected)| {
                    matches!(
                        code.graph.nodes.get(root.0 as usize),
                        Some(GraphNode::SelectedObject(object))
                            if object.kind == GraphSelectedObjectKind::Handle
                                && &object.constructor.origin == expected
                    )
                })
        {
            return Err("test plugin archive differs from the selected ordered receivers".into());
        }
        // Full selected-unit and class/source admission belongs to VM's
        // worker restore; do not clone or decode the archive here.
        Ok(())
    }
}

const BUFFER_LIMITS: ValueLimits = ValueLimits {
    max_depth: 32,
    max_nodes: 4_096,
    max_inline_bytes: 256 * 1024,
    max_elements: 256 * 1024,
    max_fields: 4_096,
    max_text_bytes: 256 * 1024,
};

/// The ordered enrolled plugin instances for a physical test group.
/// Distinct slots can have the same authored class and constructor.
#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ParallelPluginBufferSelection {
    run: RunId,
    program: Digest,
    assignment: ParallelTestAssignment,
    pool: PoolHandle,
    task: TaskId,
    group: u32,
    num_groups: u32,
    plugin_constructors: Vec<FunctionBindingOrigin>,
}

impl ParallelPluginBufferSelection {
    pub fn assignment(&self) -> &ParallelTestAssignment {
        &self.assignment
    }

    pub fn group(&self) -> (u32, u32) {
        (self.group, self.num_groups)
    }

    /// The existing scheduler is responsible for supplying the ordinal of this
    /// assignment in the whole suite (not its index in a particular wave).
    /// The caller supplies the enrolled instances' immutable constructor
    /// origins in runner order, independently of their mutable state.
    pub fn new(
        submission: &RunSubmission,
        assignment: ParallelTestAssignment,
        pool: PoolHandle,
        task: TaskId,
        group: u32,
        num_groups: u32,
        plugin_constructors: Vec<FunctionBindingOrigin>,
    ) -> Result<Self, String> {
        let selection = Self {
            run: submission.plan.run_id.clone(),
            program: submission
                .plan
                .program_revision
                .identity_digest()
                .map_err(|error| error.to_string())?,
            assignment,
            pool,
            task,
            group,
            num_groups,
            plugin_constructors,
        };
        selection.check_submission(submission)?;
        Ok(selection)
    }

    fn check_submission(&self, submission: &RunSubmission) -> Result<(), String> {
        if self.group == 0
            || self.group > self.num_groups
            || self.num_groups > ProtocolLimits::default().max_tests_per_plan
            || self.plugin_constructors.is_empty()
            || self.plugin_constructors.len() > BUFFER_LIMITS.max_fields as usize
        {
            return Err("plugin data requires an exact selected native test group".into());
        }
        let plan = &submission.plan;
        if self.run != plan.run_id
            || plan.program_revision != submission.snapshot.program_revision
            || self.program
                != plan
                    .program_revision
                    .identity_digest()
                    .map_err(|error| error.to_string())?
        {
            return Err("plugin data does not belong to the frozen test plan".into());
        }
        self.assignment.validate(plan).map_err(String::from)
    }

    /// The receiving scheduler retains this slot independently of the
    /// worker's serialized selection. Use one pending receipt for the
    /// physical assignment, containing all enrolled instances.
    pub fn await_retirement(self) -> PendingPluginBuffer {
        PendingPluginBuffer(self)
    }
}

/// Owned by the worker-side runTestSuite scope. No writes are possible after
/// the owner hands the buffer to the group's terminal result.
pub struct WorkerPluginBuffer {
    selection: ParallelPluginBufferSelection,
    process: ProgramExecutionAssignment,
    data: PluginBufferData,
}

impl WorkerPluginBuffer {
    pub fn new(
        selection: ParallelPluginBufferSelection,
        process: &ProgramExecutionAssignment,
        submission: &RunSubmission,
    ) -> Result<Self, String> {
        process.validate().map_err(|error| error.to_string())?;
        if process.backend != PoolBackend::LocalProcesses
            || process.scope_id != selection.pool.scope_id
            || process.pool_id != selection.pool.id
            || process.task_id != selection.task
        {
            return Err("plugin data does not belong to this executing process assignment".into());
        }
        selection.check_submission(submission)?;
        Ok(Self {
            selection,
            process: process.clone(),
            data: PluginBufferData::default(),
        })
    }

    /// Accept the runtime's canonical durable value, preserving the previous
    /// data if the replacement is not transferable.
    pub fn store(&mut self, slot: u32, data: ValuePayload) -> Result<(), String> {
        self.data
            .store(slot, data, self.selection.plugin_constructors.len())
    }

    /// Consume the writer only after the selected runTestSuite scope (including
    /// work after superclass delegation) and the group have settled.
    pub fn seal(
        self,
        submission: &RunSubmission,
        options: TestEvidenceOptions,
        result: ObservedTestAssignment,
    ) -> Result<SealedPluginBuffer, String> {
        self.selection.check_submission(submission)?;
        result.validate(
            &submission.snapshot,
            &submission.plan,
            &self.selection.assignment,
            options,
        )?;
        Ok(SealedPluginBuffer {
            selection: self.selection,
            process: self.process,
            result,
            data: self.data,
        })
    }
}

/// Staged extension of an observed group receipt. Activation needs a
/// distinct worker form; observed-assignment form 13 stays unchanged.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SealedPluginBuffer {
    selection: ParallelPluginBufferSelection,
    process: ProgramExecutionAssignment,
    result: ObservedTestAssignment,
    data: PluginBufferData,
}

impl SealedPluginBuffer {
    pub fn encode(self) -> Result<ValuePayload, String> {
        let payload = encode_receipt(&self)?;
        validate_receipt_size(&payload)?;
        Ok(payload)
    }
}

/// The receiving scheduler owns this pending slot. There is no read on an
/// in-flight group or receipt from a different physical invocation.
pub struct PendingPluginBuffer(ParallelPluginBufferSelection);

impl PendingPluginBuffer {
    /// The native process owner supplies its original committed task history
    /// after verifying retirement and durable delivery. Imported evidence
    /// alone does not prove actual worker authority or durable delivery.
    pub fn finalize(
        self,
        evidence: &TaskExecutionEvidence,
        submission: &RunSubmission,
        options: TestEvidenceOptions,
    ) -> Result<(ObservedTestAssignment, FinalizedPluginBuffer), String> {
        let expected = self.0;
        evidence.validate().map_err(|error| error.to_string())?;
        if evidence.task.id() != expected.task
            || evidence.task.submission.request.scope_id != expected.pool.scope_id
            || evidence.task.submission.request.pool_id != expected.pool.id
        {
            return Err("plugin buffer receipt does not belong to the selected task".into());
        }
        let [attempt] = evidence.attempts.as_slice() else {
            return Err("the selected plugin task must execute once".into());
        };
        let commit = evidence
            .task
            .committed
            .as_ref()
            .filter(|commit| {
                commit.attempt_id == attempt.request.id
                    && attempt.unverified_retirement.is_none()
                    && evidence.task.cancellation.is_none()
            })
            .ok_or("plugin buffer requires a successfully retired original group attempt")?;
        let AttemptSuccess::Values {
            outputs,
            result_objects,
            ..
        } = &commit.result
        else {
            return Err("the selected group did not return inline receipt data".into());
        };
        if !result_objects.is_empty() {
            return Err("the selected group returned unsupported result objects".into());
        }
        let [output] = outputs.as_slice() else {
            return Err("the selected group must return exactly one plugin buffer receipt".into());
        };
        validate_receipt_size(output)?;
        let SealedPluginBuffer {
            selection,
            process,
            result,
            data,
        } = decode_receipt(output)?;
        if selection != expected
            || process
                != (ProgramExecutionAssignment {
                    scope_id: attempt.request.scope_id,
                    pool_id: attempt.request.task.pool_id,
                    task_id: attempt.request.task_id,
                    attempt_id: attempt.request.id,
                    worker_id: attempt.request.worker_id,
                    backend: PoolBackend::LocalProcesses,
                    resources: attempt.request.resource_assignment.clone(),
                })
        {
            return Err("plugin buffer has a foreign group, instance or process attempt".into());
        }
        expected.check_submission(submission)?;
        result.validate(
            &submission.snapshot,
            &submission.plan,
            &expected.assignment,
            options,
        )?;
        let slot_count = expected.plugin_constructors.len();
        data.check(slot_count)?;
        Ok((result, FinalizedPluginBuffer { data, slot_count }))
    }
}

/// Read-only client data. The caller scopes access to its own live reporting
/// hook and applies the local DefaultData value only when retrieve is None.
pub struct FinalizedPluginBuffer {
    data: PluginBufferData,
    slot_count: usize,
}

impl FinalizedPluginBuffer {
    pub fn retrieve(&self, slot: u32) -> Result<Option<&ValuePayload>, &'static str> {
        if slot as usize >= self.slot_count {
            return Err("plugin buffer names an unselected instance");
        }
        Ok(self
            .data
            .slots
            .binary_search(&slot)
            .ok()
            .map(|index| &self.data.values[index]))
    }
}

/// Absent slots consume no payload or value budget. Keep the durable values
/// contiguous so the canonical validator charges one budget for the group.
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PluginBufferData {
    slots: Vec<u32>,
    values: Vec<ValuePayload>,
}

impl PluginBufferData {
    fn store(&mut self, slot: u32, value: ValuePayload, slot_count: usize) -> Result<(), String> {
        if slot as usize >= slot_count {
            return Err("plugin buffer names an unselected instance".into());
        }
        match self.slots.binary_search(&slot) {
            Ok(index) => {
                let previous = std::mem::replace(&mut self.values[index], value);
                if let Err(error) = self.check(slot_count) {
                    self.values[index] = previous;
                    return Err(error);
                }
            }
            Err(index) => {
                self.slots.insert(index, slot);
                self.values.insert(index, value);
                if let Err(error) = self.check(slot_count) {
                    self.slots.remove(index);
                    self.values.remove(index);
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    fn check(&self, slot_count: usize) -> Result<(), String> {
        if self.slots.len() != self.values.len()
            || self.slots.windows(2).any(|pair| pair[0] >= pair[1])
            || self
                .slots
                .last()
                .is_some_and(|slot| *slot as usize >= slot_count)
        {
            return Err("plugin data contains a foreign or duplicate instance slot".into());
        }
        ValuePayload::validate_all_for_durable_storage(&self.values, BUFFER_LIMITS)
            .map_err(|error| error.to_string())
    }
}
