//! The pre-mesh memory assessment both run targets share.
//!
//! Before any mesh exists, the check-time estimate (elements and nodes from the mesh settings and
//! the imported preview's measure, then the solve's memory from those counts) is compared with
//! the run target's memory budget, in three tiers:
//!
//! 1. The estimate fits the memory free now: the study runs, with no message.
//! 2. It fits the budget but not the memory free now: the study runs with a heads-up warning
//!    that other programs are using memory and the run may slow down.
//! 3. It exceeds the budget: the study is refused before meshing, with what it needs against the
//!    budget, how the target derived the budget, and a coarser mesh estimated to fit.
//!
//! The desktop's budget is a share of this computer's installed memory; the browser's is one
//! WebAssembly instance's limit, and the browser reports no free memory, so it has no second
//! tier. The estimate is not an allocation certificate: execution plans the exact mesh and admits
//! it again.
use super::fea_browser_budget::{BrowserMemoryPlatform, BrowserResourceLimit};
use super::fea_preflight::{FeaCheckEstimate, RESOURCE_LIMIT_CODE};
use super::CheckedFeaSessionSource;
use runmat_meshing_core::MeshSizeDriver;
use runmat_runtime::analysis::AnalysisResourceLimit;
use runmat_runtime::operations::{
    OperationContext, OperationErrorEnvelope, OperationErrorSeverity, OperationErrorSpec,
    OperationErrorType,
};
use std::collections::BTreeMap;

/// The code of the heads-up a study gets when it fits the budget but not the free memory.
pub const MEMORY_HEADS_UP_CODE: &str = "RM.FEA.RUN_STUDY.MEMORY_HEADS_UP";

/// Each coarsening step multiplies the target size by this factor.
const COARSENING_STEP: f64 = 1.25;
/// Coarsening steps searched for a fitting mesh: up to about 35 times the target size.
const COARSENING_STEPS: i32 = 16;
const WASM32_GIB: f64 = 4.0;

/// Where a run executes, which sets its refusal code and what it suggests besides coarsening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeaMemoryTarget {
    ThisComputer,
    Browser,
}

/// The memory a run target admits a run, and how the target derived it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FeaMemoryBudget {
    pub target: FeaMemoryTarget,
    pub admitted_bytes: u64,
    /// How the budget was derived, e.g. "3/4 of the 7.60 GB of physical memory installed, less
    /// the 0.40 GB this app holds and the 0.20 GB an analysis worker process needs".
    pub basis: String,
    /// The memory free now, which other programs' use lowers. A study that fits the budget but
    /// not this runs with a heads-up. Absent where the target cannot read it (the browser).
    pub free_bytes: Option<u64>,
}

impl FeaMemoryBudget {
    /// This computer's budget, read by the host from the machine's installed memory, with the
    /// memory free now.
    pub fn this_computer(admitted_bytes: u64, basis: impl Into<String>, free_bytes: u64) -> Self {
        Self {
            target: FeaMemoryTarget::ThisComputer,
            admitted_bytes,
            basis: basis.into(),
            free_bytes: Some(free_bytes),
        }
    }

    /// One browser instance's budget: the WebAssembly (wasm32) address space less the module's
    /// static data, within the device memory the browser reports.
    pub fn browser(platform: &BrowserMemoryPlatform) -> Self {
        let device = platform
            .device_memory_bytes
            .map(|bytes| {
                format!(
                    ", within the {} of device memory the browser reports",
                    gb(bytes)
                )
            })
            .unwrap_or_default();
        Self {
            target: FeaMemoryTarget::Browser,
            admitted_bytes: platform.instance_budget_bytes(),
            basis: format!(
                "the browser's WebAssembly memory limit of {WASM32_GIB} GiB less the module's {} of static data{device}",
                gb(platform.module_baseline_bytes)
            ),
            free_bytes: None,
        }
    }
}

/// A coarser mesh the estimate says fits the budget.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeaSuggestedMesh {
    pub target_size_m: f64,
    pub maximum_deviation_m: f64,
    pub element_count: u64,
}

/// A study refused before meshing because its estimated solve does not fit the budget.
#[derive(Clone, Debug, PartialEq)]
pub struct FeaMemoryRefusal {
    pub budget: FeaMemoryBudget,
    pub estimate: FeaCheckEstimate,
    /// The coded limit the execution choices carry.
    pub limit: AnalysisResourceLimit,
    pub suggestion: Option<FeaSuggestedMesh>,
}

/// A study that fits the budget but not the memory free now. It runs; the heads-up says the run
/// may slow down while other programs hold memory.
#[derive(Clone, Debug, PartialEq)]
pub struct FeaMemoryHeadsUp {
    pub budget: FeaMemoryBudget,
    pub estimate: FeaCheckEstimate,
    /// The estimated solve memory and solve workspace together.
    pub required_bytes: u64,
    pub free_bytes: u64,
}

impl FeaMemoryHeadsUp {
    pub fn message(&self) -> String {
        format!(
            "This study needs about {} of memory and {} is free now. Other programs are using memory, so the run may slow down. Closing them will help. This computer's memory budget is {}: {}.",
            gb(self.required_bytes),
            gb(self.free_bytes),
            gb(self.budget.admitted_bytes),
            self.budget.basis
        )
    }

    /// The typed warning a host renders, in the shape of the refusal's diagnostic.
    pub fn diagnostic(&self) -> serde_json::Value {
        let message = self.message();
        serde_json::json!({
            "kind": "runtime",
            "severity": "warning",
            "identifier": MEMORY_HEADS_UP_CODE,
            "message": message,
            "diagnostic": message,
            "callstack": [],
            "memoryHeadsUp": {
                "requiredBytes": self.required_bytes,
                "freeBytes": self.free_bytes,
                "admittedBytes": self.budget.admitted_bytes,
                "budgetBasis": self.budget.basis,
                "estimatedElements": self.estimate.element_count,
                "estimatedNodes": self.estimate.node_count,
            },
        })
    }

    /// The heads-up as the execution choices carry it.
    pub fn notice(&self) -> runmat_runtime::analysis::AnalysisMemoryNotice {
        runmat_runtime::analysis::AnalysisMemoryNotice {
            code: MEMORY_HEADS_UP_CODE.to_owned(),
            message: self.message(),
            required_bytes: self.required_bytes,
            free_bytes: self.free_bytes,
            budget_bytes: self.budget.admitted_bytes,
        }
    }
}

/// Where a study's estimate falls against a run target's memory.
#[derive(Clone, Debug, PartialEq)]
pub enum FeaMemoryAssessment {
    /// It fits the memory free now, or no estimate exists: run with no message.
    Fits,
    /// It fits the budget but not the memory free now: run with this heads-up.
    HeadsUp(FeaMemoryHeadsUp),
    /// It exceeds the budget: refuse before meshing.
    Refused(FeaMemoryRefusal),
}

impl FeaMemoryAssessment {
    /// The three tiers for `estimate` against `budget`; see [`FeaMemoryRefusal::check`] for
    /// `settings_m` and `coarsen`.
    pub fn assess(
        estimate: FeaCheckEstimate,
        budget: &FeaMemoryBudget,
        settings_m: (f64, f64),
        coarsen: impl Fn(f64) -> Option<FeaCheckEstimate>,
    ) -> Self {
        if let Some(refusal) = FeaMemoryRefusal::check(estimate, budget, settings_m, coarsen) {
            return Self::Refused(refusal);
        }
        // The worker holds its resident memory and its workspace at once, so the memory free
        // now is compared with both together. (The budget admits each term on its own, as
        // execution does.)
        let required_bytes = match (estimate.memory_bytes, estimate.scratch_bytes) {
            (None, None) => None,
            (memory, scratch) => Some(memory.unwrap_or(0).saturating_add(scratch.unwrap_or(0))),
        };
        match (required_bytes, budget.free_bytes) {
            (Some(required_bytes), Some(free_bytes)) if required_bytes > free_bytes => {
                Self::HeadsUp(FeaMemoryHeadsUp {
                    budget: budget.clone(),
                    estimate,
                    required_bytes,
                    free_bytes,
                })
            }
            _ => Self::Fits,
        }
    }

    pub fn refusal(&self) -> Option<&FeaMemoryRefusal> {
        match self {
            Self::Refused(refusal) => Some(refusal),
            _ => None,
        }
    }

    pub fn heads_up(&self) -> Option<&FeaMemoryHeadsUp> {
        match self {
            Self::HeadsUp(heads_up) => Some(heads_up),
            _ => None,
        }
    }
}

impl FeaMemoryRefusal {
    /// The refusal of `estimate` against `budget`, if it does not fit. `coarsen(scale)` returns
    /// the estimate of the same study with its mesh coarsened by `scale`, and
    /// `settings_m` is the study's (target size, chordal deviation) in metres.
    pub fn check(
        estimate: FeaCheckEstimate,
        budget: &FeaMemoryBudget,
        settings_m: (f64, f64),
        coarsen: impl Fn(f64) -> Option<FeaCheckEstimate>,
    ) -> Option<Self> {
        let (term, required, maximum) = exceeded(&estimate, budget)?;
        let suggestion = (1..=COARSENING_STEPS).find_map(|step| {
            let scale = COARSENING_STEP.powi(step);
            let coarser = coarsen(scale)?;
            exceeded(&coarser, budget)
                .is_none()
                .then_some(FeaSuggestedMesh {
                    target_size_m: settings_m.0 * scale,
                    maximum_deviation_m: settings_m.1 * scale * scale,
                    element_count: coarser.element_count,
                })
        });
        let code = match budget.target {
            FeaMemoryTarget::ThisComputer => RESOURCE_LIMIT_CODE,
            FeaMemoryTarget::Browser => super::BROWSER_RESOURCE_LIMIT_CODE,
        };
        Some(Self {
            limit: AnalysisResourceLimit {
                code: code.to_owned(),
                term: term.to_owned(),
                required_bytes: Some(required),
                maximum_bytes: maximum,
                next_action: next_action(budget.target, suggestion.as_ref(), estimate.size_driver),
            },
            budget: budget.clone(),
            estimate,
            suggestion,
        })
    }

    /// The refusal in a few sentences: what the study needs, what it can use here and what to do.
    /// `details` holds the counts and how the budget was derived.
    pub fn message(&self) -> String {
        let required = self
            .limit
            .required_bytes
            .unwrap_or(self.limit.maximum_bytes);
        let what = if self.limit.term == "estimated_scratch" {
            "memory for its solve workspace"
        } else {
            "memory"
        };
        let available = if self.limit.maximum_bytes < self.budget.admitted_bytes {
            "its own memory limit is"
        } else {
            match self.budget.target {
                FeaMemoryTarget::ThisComputer => "this computer can use",
                FeaMemoryTarget::Browser => "this browser can use",
            }
        };
        format!(
            "This study needs about {} of {what}, and {available} {}. {} These are estimates made before meshing, so the real need can differ.",
            gb(required),
            gb(self.limit.maximum_bytes),
            self.limit.next_action
        )
    }

    /// The numbers behind the message, for a log or an error's details.
    pub fn details(&self) -> String {
        let target = match self.budget.target {
            FeaMemoryTarget::ThisComputer => "This computer's",
            FeaMemoryTarget::Browser => "This browser's",
        };
        let suggested = self.suggestion.map_or_else(String::new, |mesh| {
            format!(
                " The suggested mesh has about {} elements.",
                mesh.element_count
            )
        });
        format!(
            "Estimated mesh: about {} elements, {} nodes and {} degrees of freedom. The real mesh can have about half as many elements, or several times more. {}{suggested} {target} memory budget is {}: {}.",
            self.estimate.element_count,
            self.estimate.node_count,
            self.estimate.node_count.saturating_mul(3),
            size_driver(self.estimate.size_driver),
            gb(self.budget.admitted_bytes),
            self.budget.basis
        )
    }

    /// The runtime diagnostic a host renders (identifier, message) with the typed numbers, in
    /// the shape of the browser's other resource refusals.
    pub fn diagnostic(&self) -> serde_json::Value {
        let message = self.message();
        serde_json::json!({
            "kind": "runtime",
            "identifier": self.limit.code,
            "message": message,
            "diagnostic": message,
            "callstack": [],
            "resourceLimit": {
                "term": self.limit.term,
                "requiredBytes": self.limit.required_bytes,
                "maximumBytes": self.limit.maximum_bytes,
                "nextAction": self.limit.next_action,
                "admittedBytes": self.budget.admitted_bytes,
                "budgetBasis": self.budget.basis,
                "estimatedElements": self.estimate.element_count,
                "estimatedNodes": self.estimate.node_count,
                "details": self.details(),
                "suggestedTargetSizeM": self.suggestion.map(|mesh| mesh.target_size_m),
                "suggestedMaximumDeviationM": self.suggestion.map(|mesh| mesh.maximum_deviation_m),
            },
        })
    }

    /// The refusal as a typed RM operation error. The context carries every number the message
    /// states, so an agent can act on it.
    pub fn operation_error(
        &self,
        operation: &str,
        op_version: &str,
        context: &OperationContext,
    ) -> OperationErrorEnvelope {
        let mut details = BTreeMap::from([
            ("term".to_owned(), self.limit.term.clone()),
            (
                "maximum_bytes".to_owned(),
                self.limit.maximum_bytes.to_string(),
            ),
            (
                "admitted_bytes".to_owned(),
                self.budget.admitted_bytes.to_string(),
            ),
            ("budget_basis".to_owned(), self.budget.basis.clone()),
            (
                "estimated_elements".to_owned(),
                self.estimate.element_count.to_string(),
            ),
            (
                "estimated_nodes".to_owned(),
                self.estimate.node_count.to_string(),
            ),
            ("next_action".to_owned(), self.limit.next_action.clone()),
            ("details".to_owned(), self.details()),
        ]);
        if let Some(required) = self.limit.required_bytes {
            details.insert("required_bytes".to_owned(), required.to_string());
        }
        if let Some(suggestion) = &self.suggestion {
            details.insert(
                "suggested_target_size_m".to_owned(),
                suggestion.target_size_m.to_string(),
            );
            details.insert(
                "suggested_maximum_deviation_m".to_owned(),
                suggestion.maximum_deviation_m.to_string(),
            );
        }
        runmat_runtime::operations::operation_error(
            operation,
            op_version,
            context,
            OperationErrorSpec {
                error_code: &self.limit.code,
                error_type: OperationErrorType::Capacity,
                retryable: false,
                severity: OperationErrorSeverity::Error,
            },
            self.message(),
            details,
        )
    }
}

impl CheckedFeaSessionSource {
    /// The pre-mesh assessment of this study's default root against `budget`. A study without
    /// an estimate (no measured imported preview) fits: unknown demand refuses nothing.
    pub fn fea_memory_assessment(
        &self,
        budget: &FeaMemoryBudget,
    ) -> Result<FeaMemoryAssessment, String> {
        let Some(estimate) = self.fea_execution_preflight()?.estimate else {
            return Ok(FeaMemoryAssessment::Fits);
        };
        // The mesh settings are needed only to search for a coarser mesh that fits.
        let settings = if exceeded(&estimate, budget).is_some() {
            self.default_mesh_settings_m()?
        } else {
            (0.0, 0.0)
        };
        Ok(FeaMemoryAssessment::assess(
            estimate,
            budget,
            settings,
            |scale| self.fea_execution_preflight_coarsened(scale).ok()?.estimate,
        ))
    }

    fn default_mesh_settings_m(&self) -> Result<(f64, f64), String> {
        match self.resolve_root(None).map_err(|e| e.to_string())? {
            runmat_runtime::analysis::ResolvedFeaRoot::Study(resolved) => Ok((
                resolved
                    .mesh
                    .settings
                    .target_edge_length_m
                    .canonical_value(),
                resolved
                    .mesh
                    .settings
                    .maximum_chordal_deviation_m
                    .canonical_value(),
            )),
            _ => Err("a simulation group has no single mesh to coarsen".into()),
        }
    }
}

/// The first term of `estimate` that exceeds the budget: (term, required, maximum).
fn exceeded(
    estimate: &FeaCheckEstimate,
    budget: &FeaMemoryBudget,
) -> Option<(&'static str, u64, u64)> {
    match budget.target {
        FeaMemoryTarget::ThisComputer => {
            estimate.native_limit(budget.admitted_bytes).map(|limit| {
                let term = if limit.term == "estimated_scratch" {
                    "estimated_scratch"
                } else {
                    "estimated_memory"
                };
                (term, limit.required_bytes.unwrap_or(0), limit.maximum_bytes)
            })
        }
        FeaMemoryTarget::Browser => {
            estimate
                .browser_limit(budget.admitted_bytes)
                .map(|limit: BrowserResourceLimit| {
                    (
                        limit.term.name(),
                        limit.required_bytes.unwrap_or(0),
                        limit.maximum_bytes,
                    )
                })
        }
    }
}

/// What sets the size of most of the estimated mesh.
fn size_driver(driver: MeshSizeDriver) -> &'static str {
    match driver {
        MeshSizeDriver::TargetSize => "target_size sets the size of most of these elements.",
        MeshSizeDriver::MaximumDeviation => {
            "maximum_deviation sets the size of most of these elements, on curved faces."
        }
        MeshSizeDriver::WallThickness => {
            "The thickness of thin walls sets the size of most of these elements."
        }
    }
}

fn next_action(
    target: FeaMemoryTarget,
    suggestion: Option<&FeaSuggestedMesh>,
    driver: MeshSizeDriver,
) -> String {
    let here = match suggestion {
        Some(mesh) => format!(
            "To run it here, set target_size = {} and maximum_deviation = {}.",
            millimetres(mesh.target_size_m),
            millimetres(mesh.maximum_deviation_m)
        ),
        None => match driver {
            MeshSizeDriver::TargetSize => "To run it here, use a larger target_size.",
            MeshSizeDriver::MaximumDeviation => "To run it here, use a larger maximum_deviation.",
            MeshSizeDriver::WallThickness => {
                "To run it here, remove or thicken the thin walls. A larger target_size does not coarsen them."
            }
        }
        .to_owned(),
    };
    let elsewhere = match target {
        FeaMemoryTarget::ThisComputer => "Or run it in the cloud or across several computers.",
        FeaMemoryTarget::Browser => "Or run it in the desktop app.",
    };
    format!("{here} {elsewhere}")
}

fn gb(bytes: u64) -> String {
    format!("{:.2} GB", bytes as f64 / 1.0e9)
}

/// A length in millimetres with three significant figures.
fn millimetres(metres: f64) -> String {
    let mm = metres * 1.0e3;
    let decimals = if mm >= 100.0 {
        0
    } else if mm >= 10.0 {
        1
    } else if mm >= 1.0 {
        2
    } else {
        3
    };
    format!("{mm:.decimals$} mm")
}

#[cfg(test)]
#[path = "fea_memory_refusal_tests.rs"]
mod tests;
