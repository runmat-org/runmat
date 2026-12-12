//! Cold import of a thermal stress study's terminal preload.
//!
//! The containing importer first replays the thermal prefix and binds this preload's result and
//! geometric-stiffness state to the prefix's temperature (`thermal_prefix::import`). This module
//! decodes the same closure into the public result carrier.
use std::collections::BTreeMap;

use runmat_analysis_core::ProcedureStepId;
use runmat_analysis_fea::execution::{AnalysisNumericalObjectKind, StructuralStepWorkload};
use runmat_analysis_fea::planning::resource::StaticSolvePath;
use runmat_execution::value::ValueRef;
use runmat_execution_artifact::{
    cache::CacheImport, object::ObjectInventoryLimits, ArtifactAccess,
};

use super::result_import::{
    import_numerical_analysis_objects, validate_complete_numerical_inventory,
};
use super::{
    protocol, ExactStructuralStudyAnalysisResult, ExactStructuralThermalStressAnalysisResult,
};
use crate::NativeExecutionResult;

pub(super) struct ThermalStressResultImport<'a, Source> {
    pub source: &'a Source,
    pub workloads: BTreeMap<ProcedureStepId, StructuralStepWorkload>,
    pub preload_result_root: ValueRef,
    pub preload_receipt_root: ValueRef,
    pub prestress_state_root: ValueRef,
    pub static_solve_path: Option<StaticSolvePath>,
    pub objects: Vec<ValueRef>,
    pub access: &'a ArtifactAccess,
    pub limits: ObjectInventoryLimits,
}

pub(super) fn import_thermal_stress_result<Source: CacheImport>(
    input: ThermalStressResultImport<'_, Source>,
) -> NativeExecutionResult<ExactStructuralStudyAnalysisResult> {
    let authored = runmat_analysis_execution::StructuralStudyWorkloads::HeterogeneousSequence {
        workloads: input.workloads,
    };
    let prefix = authored.prestress_prefix().map_err(protocol)?;
    if prefix.thermal.is_none() || !prefix.consumer_step_ids.is_empty() {
        return Err(protocol(
            "thermal stress result requires a thermal prefix feeding a terminal preload",
        ));
    }
    let preload = prefix.preload.clone();
    let components = [
        (
            &input.preload_result_root,
            AnalysisNumericalObjectKind::SolverResult,
        ),
        (
            &input.preload_receipt_root,
            AnalysisNumericalObjectKind::NumericalReceipt,
        ),
        (
            &input.prestress_state_root,
            AnalysisNumericalObjectKind::SemanticState,
        ),
    ]
    .into_iter()
    .map(|(root, kind)| {
        import_numerical_analysis_objects(
            input.source,
            root,
            &input.objects,
            kind,
            input.access,
            input.limits,
        )
    })
    .collect::<NativeExecutionResult<Vec<_>>>()?;
    validate_complete_numerical_inventory(
        &components.iter().collect::<Vec<_>>(),
        &input.objects,
        input.access,
    )?;
    let preload_result =
        runmat_analysis_fea::execution::StructuralLinearWorkloadResult::from_canonical_bytes(
            &components[0].payload(),
        )
        .map_err(protocol)?;
    let preload_receipt =
        runmat_analysis_fea::execution::StructuralLinearNumericalReceiptArtifact::from_canonical_bytes(
            &components[1].payload(),
        )
        .map_err(protocol)?;
    let preload_result_identity = preload_receipt.source_result();
    if components[0].manifest.logical_identity != preload_result_identity.digest() {
        return Err(protocol(
            "thermal stress preload result manifest has another identity",
        ));
    }
    preload_receipt
        .validate_against(preload_result_identity, &preload_result)
        .map_err(protocol)?;
    let prestress_state = runmat_analysis_execution::decode_prepared_semantic_state(&components[2])
        .map_err(protocol)?;
    if prestress_state.source_result != preload_result_identity {
        return Err(protocol(
            "thermal stress state names another preload result",
        ));
    }
    Ok(ExactStructuralStudyAnalysisResult::StructuralThermalStress(
        Box::new(ExactStructuralThermalStressAnalysisResult {
            preload_workload: Box::new(preload),
            preload_result: Box::new(preload_result),
            preload_result_identity,
            preload_numerical_receipt: preload_receipt,
            static_solve_path: input.static_solve_path,
            prestress_state,
        }),
    ))
}
