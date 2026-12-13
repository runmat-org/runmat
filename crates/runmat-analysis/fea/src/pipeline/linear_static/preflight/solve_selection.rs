//! How a linear static solve chooses its path: the admitted plan's recorded path, the automatic
//! choice within the authored ceiling, or the proving direct factorization after the elastic
//! rigidity proof refuses element blocks on the automatic path.

use crate::{
    algebra::LinearPreparationReuse,
    assembly::solver_solid::SolidEnergyPreparation,
    contracts::{FeaRunError, LinearStaticSolveOptions},
    diagnostics::FeaDiagnostic,
    planning::resource::{
        recorded_static_solve_path, ResourcePlanningError, SolverAdmissionResourcePolicy,
        StaticSolvePath, StaticSolveSelection,
    },
    solve::preconditioner::SpdPreconditionerKind,
};

use super::{super::StaticResourceAdmission, StaticPreassembly};

/// How the static preassembly selects its solve path.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::pipeline::linear_static) enum StaticPathSource {
    /// The admitted plan's recorded path, or the automatic choice within the ceiling.
    Planned,
    /// The automatic path's fallback after the elastic rigidity proof refused element blocks:
    /// the proving factorization alone, planned within the same effective ceiling.
    RigidityFallback,
}

/// An admitted plan fixes the path; a direct run selects it within the authored ceiling and the
/// memory a single solve may use on this host. The rigidity fallback plans the factorization
/// within that same ceiling. Under an admitted plan it must also fit the memory that plan
/// reserved, since the worker pool admitted only that reservation.
pub(super) fn static_solve_selection(
    admitted: Option<&StaticResourceAdmission<'_>>,
    source: StaticPathSource,
) -> Result<StaticSolveSelection, FeaRunError> {
    let host = crate::solve::shared_sparse::default_memory_budget();
    Ok(match (source, admitted) {
        (StaticPathSource::RigidityFallback, admitted) => StaticSolveSelection::Forced {
            path: StaticSolvePath::ProvingFactorization,
            machine_memory_bytes: fallback_memory_bytes(
                host,
                admitted.map(|admission| admission.plan.request.memory_bytes),
            ),
        },
        (StaticPathSource::Planned, Some(admission)) => {
            match recorded_static_solve_path(admission.plan) {
                Some(path) => StaticSolveSelection::Recorded(path),
                None => {
                    return Err(ResourcePlanningError::Invalid(
                        "admitted static plan records no solve path".into(),
                    )
                    .into())
                }
            }
        }
        (StaticPathSource::Planned, None) => StaticSolveSelection::WithinCeiling {
            machine_memory_bytes: host,
        },
    })
}

/// The memory the rigidity fallback's factorization may plan within: this host's single-solve
/// budget, and under an admitted plan no more than that plan reserved.
fn fallback_memory_bytes(host: Option<u64>, reserved: Option<u64>) -> Option<u64> {
    match (host, reserved) {
        (Some(host), Some(reserved)) => Some(host.min(reserved)),
        (host, reserved) => host.or(reserved),
    }
}

/// The solve inputs after the elastic rigidity proof: its reuse when it passed, the solver
/// admission to solve under, and the warning naming the refused elements when the solve fell
/// back to the direct factorization.
pub(in crate::pipeline::linear_static) struct ElasticSolveInputs {
    pub reuse: Option<LinearPreparationReuse>,
    pub solver_admission: Option<SolverAdmissionResourcePolicy>,
    pub fallback: Option<FeaDiagnostic>,
}

/// On the automatic path, element blocks the elastic rigidity proof refuses send the solve to
/// the proving factorization, which `replan` plans within the same ceiling. An explicit
/// iterative request, and any refusal that is not element-level, still refuse.
pub(in crate::pipeline::linear_static) fn elastic_solve_inputs(
    capture: Option<SolidEnergyPreparation>,
    preassembly: &StaticPreassembly,
    options: &LinearStaticSolveOptions,
    replan: impl FnOnce(StaticPathSource) -> Result<StaticPreassembly, FeaRunError>,
) -> Result<ElasticSolveInputs, FeaRunError> {
    let planned = |reuse| ElasticSolveInputs {
        reuse,
        solver_admission: preassembly.solver_admission.clone(),
        fallback: None,
    };
    let refusal = match capture.map(SolidEnergyPreparation::into_elastic_reuse) {
        None => return Ok(planned(None)),
        Some(Ok(reuse)) => return Ok(planned(Some(reuse))),
        Some(Err(refusal)) => refusal,
    };
    let elements = match refusal.elements {
        Some(elements) if options.preconditioner_kind == SpdPreconditionerKind::Auto => elements,
        _ => {
            return Err(FeaRunError::Solve(format!(
                "FEA_ELASTIC_RIGIDITY_REFUSED: {}",
                refusal.error
            )))
        }
    };
    let fallback = replan(StaticPathSource::RigidityFallback).map_err(|error| match error {
        FeaRunError::Cancelled | FeaRunError::Usage(_) => error,
        other => FeaRunError::Solve(format!(
            "FEA_ELASTIC_RIGIDITY_REFUSED: {}; the direct factorization fallback was refused: {other}",
            refusal.error
        )),
    })?;
    Ok(ElasticSolveInputs {
        reuse: None,
        solver_admission: fallback.solver_admission,
        fallback: Some(super::super::static_diagnostics::rigidity_fallback_direct(
            &elements,
        )),
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn rigidity_fallback_fits_the_admitted_reservation() {
        assert_eq!(super::fallback_memory_bytes(Some(64), Some(16)), Some(16));
        assert_eq!(super::fallback_memory_bytes(Some(8), Some(16)), Some(8));
        assert_eq!(super::fallback_memory_bytes(None, Some(16)), Some(16));
        assert_eq!(super::fallback_memory_bytes(Some(64), None), Some(64));
        assert_eq!(super::fallback_memory_bytes(None, None), None);
    }
}
