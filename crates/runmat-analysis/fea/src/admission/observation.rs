//! Observation binding at static admission: every authored field, history, probe and
//! reduction must bind one field its family declares. The rule is
//! [`crate::results::observation::bind_request_field`], the same function plan resolution
//! calls after the solve, run here against each family's mesh-free native inventory so
//! `runmat check` and run preparation reject an unbound observation before meshing.

use runmat_analysis_core::{
    AnalysisProcedure, CoupledPhysicsFamily, ElectromagneticDomain, IndependentDomain,
    ObservationRequest, PhysicsFamily, ProcedureStep, RealizedStudy, SamplingPolicy,
};

use super::study::{AdmissionIssue, AdmittedFamily, OBSERVATION_CODE};
use crate::execution::FluidCoupling;
use crate::results::field::RecoveredFieldDefinition;

/// Whether a family gives the output a request names.
type OutputRule = fn(&ObservationRequest) -> bool;

/// The native fields a family declares for `step`, independent of the mesh. `None` leaves the
/// binding to the family's run-time plan (structural, thermal and harmonic acoustic catalogs depend
/// on the mesh, connectors or recovery request).
fn declared_fields(
    realized: &RealizedStudy,
    family: AdmittedFamily,
    step: &ProcedureStep,
) -> Option<Vec<RecoveredFieldDefinition>> {
    match family {
        AdmittedFamily::Electrical => match realized.model.electromagnetic.as_ref() {
            Some(ElectromagneticDomain::Static { equation }) => {
                crate::execution::electrical_native_field_definition_inventory(*equation).ok()
            }
            _ => None,
        },
        AdmittedFamily::Magnetic => {
            crate::execution::magnetic_native_field_definition_inventory().ok()
        }
        AdmittedFamily::Maxwell => {
            crate::execution::maxwell_native_field_definition_inventory().ok()
        }
        AdmittedFamily::Structural if crate::pipeline::transient::is_structural_transient(step) => {
            crate::pipeline::transient::transient_field_definition_inventory().ok()
        }
        AdmittedFamily::AcousticResponse
            if step.procedure == AnalysisProcedure::TransientResponse =>
        {
            crate::execution::acoustic_response_pressure_definition()
                .ok()
                .map(|pressure| vec![pressure])
        }
        AdmittedFamily::Impact => crate::pipeline::impact::field_definition_inventory().ok(),
        AdmittedFamily::Fluid => {
            let coupling = match step.family {
                PhysicsFamily::Coupled(CoupledPhysicsFamily::ConjugateHeatTransfer) => {
                    FluidCoupling::ConjugateHeat
                }
                PhysicsFamily::Coupled(CoupledPhysicsFamily::FluidStructureInteraction) => {
                    FluidCoupling::FluidStructure
                }
                _ => FluidCoupling::Standalone,
            };
            crate::execution::coupled_fluid_field_definition_inventory(coupling).ok()
        }
        _ => None,
    }
}

/// A transient study of coolant flow and heat keeps its temperatures at the end time only, so
/// an output that samples values over time has nothing to read there.
fn admit_conjugate_sampling(step: &ProcedureStep, issues: &mut Vec<AdmissionIssue>) {
    if step.family != PhysicsFamily::Coupled(CoupledPhysicsFamily::ConjugateHeatTransfer)
        || !matches!(
            step.independent_domain,
            IndependentDomain::TimeSeconds { .. }
        )
    {
        return;
    }
    for request in &step.observations {
        if request
            .spec()
            .is_some_and(|spec| spec.sampling != SamplingPolicy::Final)
        {
            issues.push(AdmissionIssue {
                code: OBSERVATION_CODE,
                pending: None,
                message: format!(
                    "Output `{}` samples values over time, which a transient study of coolant flow and heat can't do yet. Remove `over = time` to get the value at the end.",
                    request.observation_id().0
                ),
            });
        }
    }
}

pub(super) fn admit_observation_bindings(
    realized: &RealizedStudy,
    family: AdmittedFamily,
    issues: &mut Vec<AdmissionIssue>,
) {
    for step in &realized.sequence.steps {
        if step.observations.is_empty() {
            continue;
        }
        admit_conjugate_sampling(step, issues);
        let acoustic_response_outputs: Option<(OutputRule, &str)> = match (family, step.procedure) {
            // The mode shapes are run fields; an acoustic modal step has nothing else to
            // observe.
            (AdmittedFamily::AcousticResponse, AnalysisProcedure::ModalExtraction) => Some((
                runmat_analysis_core::is_cavity_mode_shape,
                crate::execution::CAVITY_MODE_OUTPUTS,
            )),
            (AdmittedFamily::AcousticResponse, AnalysisProcedure::TransientResponse) => Some((
                crate::execution::is_pressure_transient_output,
                crate::execution::PRESSURE_TRANSIENT_OUTPUTS,
            )),
            _ => None,
        };
        if let Some((admitted, outputs)) = acoustic_response_outputs {
            let before = issues.len();
            for request in &step.observations {
                if !admitted(request) {
                    issues.push(AdmissionIssue {
                        code: OBSERVATION_CODE,
                        pending: None,
                        message: format!(
                            "analysis `{}`: output `{}`: {}",
                            step.step_id.as_str(),
                            request.observation_id().0,
                            outputs
                        ),
                    });
                }
            }
            if step.procedure == AnalysisProcedure::ModalExtraction || issues.len() > before {
                continue;
            }
        }
        let Some(fields) = declared_fields(realized, family, step) else {
            continue;
        };
        // A multi-frequency Maxwell study runs one prepared case per frequency; bind against
        // the step each case prepares.
        let case;
        let step = match &step.independent_domain {
            IndependentDomain::FrequencyHertz(frequencies)
                if family == AdmittedFamily::Maxwell && frequencies.len() > 1 =>
            {
                let mut single = step.clone();
                single.independent_domain = IndependentDomain::FrequencyHertz(vec![frequencies[0]]);
                case = single;
                &case
            }
            _ => step,
        };
        for request in &step.observations {
            if let Err(error) =
                crate::results::observation::bind_request_field(step, request, fields.iter())
            {
                let issue = AdmissionIssue {
                    code: OBSERVATION_CODE,
                    pending: None,
                    message: format!("analysis `{}`: {error}", step.step_id.as_str()),
                };
                if !issues.contains(&issue) {
                    issues.push(issue);
                }
            }
        }
    }
}
