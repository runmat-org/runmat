use runmat_analysis_language::{
    FeaDiagnostic, FeaDiagnosticSeverity, SourceAvailability, GEOMETRY_CLOSING_LINE_MISSING,
};
use serde::{Deserialize, Serialize};

use super::CheckedFeaSource;

use runmat_fea_source::FeaSemanticProgram;
pub use runmat_fea_source::{FeaCheckStatus, FeaSourceCheckResult};

/// Counts the releases that changed what an unchanged study solves to. A host takes a saved result
/// as the study's current one while the checked revision stays the same, so add 1 in every release
/// that corrects or changes a solved value.
pub(super) const SOLVED_VALUES_REVISION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum FeaRootSelector {
    Study { id: String },
    Sweep { id: String },
}

impl FeaRootSelector {
    pub fn id(&self) -> &str {
        match self {
            Self::Study { id } | Self::Sweep { id } => id,
        }
    }

    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Study { .. } => "study",
            Self::Sweep { .. } => "sweep",
        }
    }
}

impl CheckedFeaSource {
    pub fn check_result(&self) -> FeaSourceCheckResult {
        let diagnostics = self.diagnostics().cloned().collect::<Vec<_>>();
        let status = check_status(&diagnostics);
        let mut program = self.semantic_program();
        let revision = self.checked_revision(&mut program, &diagnostics);
        FeaSourceCheckResult {
            contract: runmat_fea_source::FeaSourceCheckContract::AssessmentsV1,
            revision,
            status,
            root_module: self.root_module.clone(),
            program,
            source_index: self.source_index(),
            geometry_previews: self
                .program
                .geometry_inspections
                .values()
                .map(|inspection| runmat_fea_source::FeaGeometryPreview {
                    module_path: inspection.module.clone(),
                    geometry_id: inspection.geometry.clone(),
                    source_path: inspection.source_path.clone(),
                })
                .collect(),
            diagnostics,
        }
    }

    /// The digest of every checked fact and of [`SOLVED_VALUES_REVISION`].
    /// `program.evaluated_signals` is derived from the program, so it is set aside while the digest
    /// is taken and never changes the revision.
    /// The measured preview of a geometry stays out as well: a release may measure it differently,
    /// and the digests of the file and its topology identify the geometry. Mesh sizes that a check
    /// takes from the measured extent are part of the program.
    /// The digest of every checked fact. `program.evaluated_signals` is derived from the program,
    /// so it is set aside while the digest is taken and never changes the revision. Neither does the
    /// notice about a geometry file's missing closing line, which is not about the study.
    pub(super) fn checked_revision(
        &self,
        program: &mut FeaSemanticProgram,
        diagnostics: &[FeaDiagnostic],
    ) -> runmat_fea_source::SourceDigest {
        self.checked_revision_for(program, diagnostics, SOLVED_VALUES_REVISION)
    }

    pub(super) fn checked_revision_for(
        &self,
        program: &mut FeaSemanticProgram,
        diagnostics: &[FeaDiagnostic],
        solved_values_revision: u32,
    ) -> runmat_fea_source::SourceDigest {
        let evaluated_signals = std::mem::take(&mut program.evaluated_signals);
        let functions = self.program.bound.functions.values().collect::<Vec<_>>();
        let geometry = self
            .program
            .geometry_inspections
            .values()
            .map(|inspection| {
                let mut facts = inspection.facts.clone();
                facts.preview_extent_m = None;
                facts.preview_measure = None;
                (
                    &inspection.module,
                    &inspection.geometry,
                    &inspection.source_path,
                    facts,
                )
            })
            .collect::<Vec<_>>();
        let diagnostics = diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.code != GEOMETRY_CLOSING_LINE_MISSING)
            .collect::<Vec<_>>();
        let revision = super::source_digest(
            &serde_json::to_vec(&(
                "runmat-fea-checked-v1",
                solved_values_revision,
                &self.root_module,
                self.program.bound.graph.catalog_fingerprint,
                self.program.bound.graph.source_digests(),
                functions,
                geometry,
                &self.execution_profile_facts,
                &*program,
                diagnostics,
            ))
            .expect("checked source facts are serializable"),
        );
        program.evaluated_signals = evaluated_signals;
        revision
    }

    pub fn diagnostics(&self) -> impl Iterator<Item = &FeaDiagnostic> {
        self.program
            .bound
            .graph
            .diagnostics
            .iter()
            .chain(&self.program.bound.diagnostics)
            .chain(&self.program.diagnostics)
    }

    pub fn root_selectors(&self) -> Vec<FeaRootSelector> {
        let module = self.root_module.as_str();
        // A sweep owns execution of its referenced study. Keep that study
        // available to explicit selectors, but do not offer it as a second
        // independent default root beside the sweep.
        let swept_studies: std::collections::BTreeSet<_> = self
            .program
            .sweeps
            .values()
            .filter(|sweep| sweep.module_path == module)
            .map(|sweep| (&sweep.study.module_path, &sweep.study.study_id))
            .collect();
        let studies = self
            .program
            .studies
            .values()
            .filter(|study| study.module_path == module)
            .filter(|study| !swept_studies.contains(&(&study.module_path, &study.study_id)))
            .map(|study| FeaRootSelector::Study {
                id: study.study_id.clone(),
            });
        let sweeps = self
            .program
            .sweeps
            .values()
            .filter(|sweep| sweep.module_path == module)
            .map(|sweep| FeaRootSelector::Sweep {
                id: sweep.sweep_id.clone(),
            });
        studies.chain(sweeps).collect()
    }
}

fn check_status(diagnostics: &[FeaDiagnostic]) -> FeaCheckStatus {
    let mut unavailable_error = false;
    for diagnostic in diagnostics {
        if diagnostic.severity != FeaDiagnosticSeverity::Error {
            continue;
        }
        match diagnostic.availability {
            SourceAvailability::Available => return FeaCheckStatus::Invalid,
            SourceAvailability::Unavailable => unavailable_error = true,
        }
    }
    if unavailable_error {
        FeaCheckStatus::Incomplete
    } else {
        FeaCheckStatus::Valid
    }
}
