//! Producer-owned initial-state, physical, assignment and successful-solver metadata projections.
//! Includes scheduled backend-evidence metadata; transport lifetimes remain separate bounds.
use runmat_analysis_core::{AnalysisModel, ProcedureStep};
use runmat_canonical_codec::{profile_serialized, CanonicalLimits, SerializedCanonicalProfile};

use super::{ByteCount, ResourcePlanningError, ThermalBackendEvidenceResourceFacts};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ThermalMetadataResourceFacts {
    pub initial_state: SerializedCanonicalProfile,
    pub physical_diagnostics: SerializedCanonicalProfile,
    pub assignment_diagnostics: SerializedCanonicalProfile,
    pub solver_diagnostics: SerializedCanonicalProfile,
    /// The statement of the side shown at a finite-conductance joint; absent without one.
    pub joint_diagnostic: Option<SerializedCanonicalProfile>,
    pub backend_evidence: ThermalBackendEvidenceResourceFacts,
}

impl ThermalMetadataResourceFacts {
    pub fn derive(
        model: &AnalysisModel,
        step: &ProcedureStep,
        schedule: &crate::execution::ThermalSolveSchedule,
    ) -> Result<Self, ResourcePlanningError> {
        Ok(Self {
            joint_diagnostic: None,
            backend_evidence: ThermalBackendEvidenceResourceFacts::derive(schedule)?,
            solver_diagnostics: crate::solve::linear::successful_diagnostics_profile()
                .map_err(|error| ResourcePlanningError::Invalid(error.to_string()))?,
            assignment_diagnostics: crate::diagnostics::material_assignment::profile(
                &model.material_assignments,
            )
            .map_err(|error| ResourcePlanningError::Invalid(error.to_string()))?,
            initial_state: crate::physics::thermal::initial_state::evidence_profile(model, step)
                .map_err(|error| ResourcePlanningError::Invalid(error.to_string()))?,
            physical_diagnostics: crate::diagnostics::thermal::thermal_diagnostic_profile(
                step.step_id.as_str(),
            )
            .map_err(|error| ResourcePlanningError::Invalid(error.to_string()))?,
        })
    }

    /// Adds the bound of the joint statement for the bodies of `mesh`.
    pub(crate) fn with_joint_diagnostic(
        mut self,
        model: &AnalysisModel,
        step: &ProcedureStep,
        mesh: &runmat_meshing_core::SolverMeshArtifact,
    ) -> Result<Self, ResourcePlanningError> {
        self.joint_diagnostic =
            crate::physics::thermal::joint_side::diagnostic_bound(model, step, mesh)
                .map(|diagnostic| profile(&[diagnostic]))
                .transpose()?;
        Ok(self)
    }

    pub fn reservation_bytes(&self) -> Result<ByteCount, ResourcePlanningError> {
        let backend = self.backend_evidence.reservation_bytes()?.0;
        self.initial_state
            .materialization_resident_bytes_estimate
            .checked_add(
                self.physical_diagnostics
                    .materialization_resident_bytes_estimate,
            )
            .and_then(|bytes| {
                bytes.checked_add(
                    self.assignment_diagnostics
                        .materialization_resident_bytes_estimate,
                )
            })
            // Previous/current solves overlap, and final reporting clones the last list.
            .and_then(|bytes| {
                self.solver_diagnostics
                    .materialization_resident_bytes_estimate
                    .checked_mul(2)
                    .and_then(|solver| bytes.checked_add(solver))
            })
            .and_then(|bytes| bytes.checked_add(backend))
            .and_then(|bytes| {
                bytes.checked_add(
                    self.joint_diagnostic
                        .map_or(0, |joint| joint.materialization_resident_bytes_estimate),
                )
            })
            .map(ByteCount)
            .ok_or(ResourcePlanningError::Overflow(
                "thermal metadata materialization",
            ))
    }

    pub(crate) fn verify_initial_state(
        &self,
        evidence: &crate::ThermalInitialStateEvidence,
    ) -> Result<(), ResourcePlanningError> {
        verify(evidence, self.initial_state)
    }

    pub(crate) fn verify_assignment_diagnostics(
        &self,
        diagnostics: &[crate::diagnostics::FeaDiagnostic],
    ) -> Result<(), ResourcePlanningError> {
        verify(diagnostics, self.assignment_diagnostics)
    }

    pub(crate) fn verify_joint_diagnostic(
        &self,
        diagnostics: &[crate::diagnostics::FeaDiagnostic],
    ) -> Result<(), ResourcePlanningError> {
        match self.joint_diagnostic {
            Some(expected) => verify(diagnostics, expected),
            None => Err(ResourcePlanningError::Invalid(
                "a thermal joint statement was not planned".into(),
            )),
        }
    }

    pub(crate) fn verify_solver_diagnostics(
        &self,
        diagnostics: &[crate::diagnostics::FeaDiagnostic],
    ) -> Result<(), ResourcePlanningError> {
        verify(diagnostics, self.solver_diagnostics)
    }

    pub(crate) fn verify_physical_diagnostics(
        &self,
        diagnostics: &[crate::diagnostics::FeaDiagnostic],
    ) -> Result<(), ResourcePlanningError> {
        verify(diagnostics, self.physical_diagnostics)
    }
}

fn profile(
    value: &(impl serde::Serialize + ?Sized),
) -> Result<SerializedCanonicalProfile, ResourcePlanningError> {
    profile_serialized(
        value,
        CanonicalLimits::new(usize::MAX, usize::MAX, usize::MAX, 64),
    )
    .map_err(|error| ResourcePlanningError::Invalid(error.to_string()))
}

fn verify(
    value: &(impl serde::Serialize + ?Sized),
    expected: SerializedCanonicalProfile,
) -> Result<(), ResourcePlanningError> {
    let actual = profile(value)?;
    if actual.encoded_bytes_upper_bound > expected.encoded_bytes_upper_bound
        || actual.materialization_resident_bytes_estimate
            > expected.materialization_resident_bytes_estimate
    {
        return Err(ResourcePlanningError::Invalid(
            "thermal evidence exceeds producer metadata projection".into(),
        ));
    }
    Ok(())
}
