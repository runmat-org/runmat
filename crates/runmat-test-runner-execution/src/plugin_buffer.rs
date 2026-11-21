//! The bounded data part of a selected local worker plugin's group receipt.
//!
//! The scheduler supplies the exact process assignment and frozen test
//! selection. The runtime owns the live plugin and CommunicationBuffer
//! receivers. Neither a payload nor its coordinates grant either authority.

use runmat_execution::value::{ValueLimits, ValuePayload};
use runmat_execution::{Digest, FunctionBindingOrigin, PoolBackend, ProgramExecutionAssignment};
use runmat_execution_artifact::{
    ProgramExecutionResponse, ProgramTaskRetirement, ProgramTaskTerminal,
};
use runmat_test::identity::RunId;
use runmat_test::protocol::ProtocolLimits;
use runmat_test::result::{ObservedTestAssignment, ParallelTestAssignment, TestEvidenceOptions};
use runmat_test_runner::worker::RunSubmission;
use serde::{Deserialize, Serialize};

use super::class_group::validate_receipt_size;
use super::workload::{decode_receipt, encode_receipt};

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
    process: ProgramExecutionAssignment,
    group: u32,
    num_groups: u32,
    plugin_constructors: Vec<FunctionBindingOrigin>,
}

impl ParallelPluginBufferSelection {
    /// The existing scheduler is responsible for supplying the ordinal of this
    /// assignment in the whole suite (not its index in a particular wave).
    /// The caller supplies the enrolled instances' immutable constructor
    /// origins in runner order, independently of their mutable state.
    pub fn new(
        submission: &RunSubmission,
        assignment: ParallelTestAssignment,
        process: ProgramExecutionAssignment,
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
            process,
            group,
            num_groups,
            plugin_constructors,
        };
        selection.check_submission(submission)?;
        Ok(selection)
    }

    fn check_submission(&self, submission: &RunSubmission) -> Result<(), String> {
        self.process.validate().map_err(|error| error.to_string())?;
        if self.process.backend != PoolBackend::LocalProcesses
            || self.group == 0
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
    data: PluginBufferData,
}

impl WorkerPluginBuffer {
    pub fn new(
        selection: ParallelPluginBufferSelection,
        process: &ProgramExecutionAssignment,
        submission: &RunSubmission,
    ) -> Result<Self, String> {
        if &selection.process != process {
            return Err("plugin data does not belong to this executing process assignment".into());
        }
        selection.check_submission(submission)?;
        Ok(Self {
            selection,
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
    /// The process owner supplies its actual terminal response, after
    /// verifying retirement. A deserialized terminal is not authority itself.
    pub fn finalize(
        self,
        terminal: &ProgramTaskTerminal,
        submission: &RunSubmission,
        options: TestEvidenceOptions,
    ) -> Result<(ObservedTestAssignment, FinalizedPluginBuffer), String> {
        let expected = self.0;
        terminal
            .validate_assignment(&expected.process)
            .map_err(|error| error.to_string())?;
        if !matches!(&terminal.retirement, ProgramTaskRetirement::Retired) {
            return Err("plugin buffer requires verified group retirement".into());
        }
        let Some(ProgramExecutionResponse::Success { outputs }) = terminal.response.as_ref() else {
            return Err("plugin buffer requires a successful group response".into());
        };
        let [output] = outputs.as_slice() else {
            return Err("the selected group must return exactly one plugin buffer receipt".into());
        };
        validate_receipt_size(output)?;
        let SealedPluginBuffer {
            selection,
            result,
            data,
        } = decode_receipt(output)?;
        if selection != expected {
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
