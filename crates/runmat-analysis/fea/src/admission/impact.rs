//! Static rules and the run identity of a `structural impact` study.
use std::collections::BTreeMap;

use runmat_analysis_core::{
    AnalysisProcedure, AuthoredConstraintKind, AuthoredInitialConditionKind, AuthoredInterfaceKind,
    AuthoredMaterialRef, BoundaryTransferImplementation, ConstitutiveImplementation,
    CouplingImplementation, ExactFormulationComponent, ExactFormulationRealization,
    MaterialElasticityModel, MaterialModel, PhysicsFamily, RealizedStudy, RecoveryImplementation,
    SolutionSpace, SourceImplementation, SpatialOperatorImplementation, TemporalImplementation,
    TopologyImplementation,
};
use runmat_meshing_core::ElementOrder;

use super::study::AdmissionIssue;
use super::{admit_formulation, AnalysisRunIdentity, FormulationAdmissionRequest};
use crate::contracts::FeaRunError;

pub const IMPACT_MODEL_CODE: &str = "fea.admission.impact";

/// Every part of the model an impact step does not solve, so nothing authored is ignored.
pub(super) fn admit_impact(
    realized: &RealizedStudy,
    materials: &BTreeMap<AuthoredMaterialRef, MaterialModel>,
    issues: &mut Vec<AdmissionIssue>,
) {
    let mut push = |message: String| {
        issues.push(AdmissionIssue {
            code: IMPACT_MODEL_CODE,
            pending: None,
            message,
        })
    };
    let models = || std::iter::once(&realized.model).chain(&realized.included_models);
    for constraint in models().flat_map(|model| &model.constraints) {
        if !matches!(
            constraint.kind,
            AuthoredConstraintKind::StructuralFixed { .. }
                | AuthoredConstraintKind::StructuralSymmetry { .. }
                | AuthoredConstraintKind::StructuralTie(_)
        ) {
            push(format!(
                "constraint `{}`: `structural impact` holds faces with `structural.fixed` or `structural.symmetry` and bonds parts with `structural.tie`",
                constraint.constraint_id
            ));
        }
    }
    for interface in models().flat_map(|model| &model.interfaces) {
        if !matches!(
            interface.kind,
            AuthoredInterfaceKind::ContactFrictionless
                | AuthoredInterfaceKind::ContactCoulomb { .. }
        ) {
            push(format!(
                "interface `{}`: `structural impact` solves `contact.frictionless` and `contact.coulomb` interfaces",
                interface.interface_id
            ));
        }
    }
    for excitation in models().flat_map(|model| &model.excitations) {
        push(format!(
            "load `{}`: `structural impact` is driven by its `drop` and by initial velocities; remove the load",
            excitation.excitation_id
        ));
    }
    let mut moving = realized
        .sequence
        .steps
        .iter()
        .filter_map(|step| step.structural_impact_settings())
        .any(|settings| settings.drop.is_some());
    for condition in models().flat_map(|model| &model.initial_conditions) {
        if matches!(condition.kind, AuthoredInitialConditionKind::Velocity(_)) {
            moving = true;
        } else {
            push(format!(
                "initial condition `{}`: `structural impact` starts undeformed and takes initial velocities only",
                condition.initial_condition_id
            ));
        }
    }
    if !moving {
        push("`structural impact` needs a `drop` block or an initial velocity: nothing in this model moves".into());
    }
    for connector in models().flat_map(|model| &model.connectors) {
        push(format!(
            "connector `{}`: `structural impact` models parts as solids; bond them with `structural.tie` or let them touch with `part_contact`",
            connector.connector_id
        ));
    }
    for reference in super::study::assigned_materials(realized) {
        let Some(material) = materials.get(reference) else {
            continue;
        };
        if !matches!(
            material.elasticity,
            Some(MaterialElasticityModel::IsotropicLinear(_))
        ) {
            push(format!(
                "material `{}` needs isotropic elasticity (`elastic`) for `structural impact`",
                reference.material_id
            ));
        }
    }
}

fn realization(topology: TopologyImplementation) -> ExactFormulationRealization {
    ExactFormulationRealization {
        components: vec![ExactFormulationComponent {
            spatial_operator: SpatialOperatorImplementation::ExplicitFiniteStrainSolid,
            constitutive: ConstitutiveImplementation::MultiplicativeElasticityJ2RateDependent,
            recovery: RecoveryImplementation::ExplicitFiniteStrainElementMean,
            topologies: vec![topology],
            sources: vec![SourceImplementation::NotApplicable],
        }],
        temporals: vec![TemporalImplementation::StructuralExplicitCentralDifference],
        coupling: CouplingImplementation::Uncoupled,
        boundary_transfers: vec![BoundaryTransferImplementation::PenaltySurfaceContact],
    }
}

pub(super) fn registered_realizations() -> Vec<ExactFormulationRealization> {
    vec![
        realization(TopologyImplementation::CanonicalSolverMeshTet4),
        realization(TopologyImplementation::CanonicalSolverMeshTet10),
    ]
}

/// Admits the explicit impact solve on a mesh of the given element order.
pub fn admit_structural_impact(order: ElementOrder) -> Result<AnalysisRunIdentity, FeaRunError> {
    admit_formulation(FormulationAdmissionRequest {
        family: PhysicsFamily::Structural,
        procedure: AnalysisProcedure::Impact,
        solution_space: SolutionSpace::Direct,
        realization: realization(match order {
            ElementOrder::Tet4 => TopologyImplementation::CanonicalSolverMeshTet4,
            ElementOrder::Tet10 => TopologyImplementation::CanonicalSolverMeshTet10,
        }),
    })
    .map(|receipt| receipt.into_identity())
    .map_err(Into::into)
}
