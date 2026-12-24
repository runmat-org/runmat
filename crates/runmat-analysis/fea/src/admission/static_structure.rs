//! What the structural operators without impact dynamics leave out: contact in linear steps and
//! strain rates in static ones. Authored input that would change nothing is reported.
use std::collections::BTreeMap;

use runmat_analysis_core::{
    AnalysisProcedure, AuthoredInterfaceKind as Kind, AuthoredMaterialRef, MaterialModel,
    PhysicsFamily, RealizedStudy,
};

use super::study::{assigned_materials, AdmissionIssue};

pub const STRUCTURAL_INTERFACE_CODE: &str = "fea.admission.structural_interface";
pub const MATERIAL_RATE_LAW_CODE: &str = "fea.admission.material_rate_law";

/// The linear structural operators hold no interface terms, so an authored interface would
/// change nothing in the solution. A thermal step that heats the structure does solve the
/// conjugate heat transfer kinds.
pub(super) fn admit_linear_interfaces(realized: &RealizedStudy, issues: &mut Vec<AdmissionIssue>) {
    let heated = realized
        .sequence
        .steps
        .iter()
        .any(|step| step.family == PhysicsFamily::Thermal);
    for interface in std::iter::once(&realized.model)
        .chain(&realized.included_models)
        .flat_map(|model| &model.interfaces)
    {
        let message = match interface.kind {
            Kind::ContactFrictionless | Kind::ContactCoulomb { .. } => format!(
                "interface `{}` declares contact, but this study's structural analyses are linear and cannot open, close or slide a contact. Use `structural impact` for a drop or collision, `structural nonlinear` for quasi-static contact, bond the faces with `structural.tie`, or remove the interface",
                interface.interface_id
            ),
            Kind::ConjugateHeatTransferPerfect
            | Kind::ConjugateHeatTransferConductance { .. }
            | Kind::ConjugateHeatTransferResistance { .. }
                if heated =>
            {
                continue
            }
            _ => format!(
                "interface `{}` couples heat or fluid transfer, which this structural study does not solve",
                interface.interface_id
            ),
        };
        issues.push(AdmissionIssue {
            code: STRUCTURAL_INTERFACE_CODE,
            pending: None,
            message,
        });
    }
}

/// A static equilibrium has no strain rate, so a rate-dependent law would act as its static curve.
pub(super) fn admit_static_rates(
    realized: &RealizedStudy,
    materials: &BTreeMap<AuthoredMaterialRef, MaterialModel>,
    issues: &mut Vec<AdmissionIssue>,
) {
    if let Some(step) = realized.sequence.steps.iter().find(|step| {
        step.family == PhysicsFamily::Structural && step.procedure == AnalysisProcedure::Nonlinear
    }) {
        for reference in assigned_materials(realized) {
            let rate_dependent = materials
                .get(reference)
                .and_then(|material| material.plastic.as_ref())
                .is_some_and(|law| law.is_rate_dependent());
            if rate_dependent {
                issues.push(AdmissionIssue {
                    code: MATERIAL_RATE_LAW_CODE,
                    pending: None,
                    message: format!(
                        "analysis `{}` solves static equilibrium, which has no strain rate, but material `{}` has a rate-dependent plastic law. Use `law = j2_isotropic_linear_hardening` here, or `structural impact`",
                        step.step_id.as_str(),
                        reference.material_id
                    ),
                });
            }
        }
    }
}
