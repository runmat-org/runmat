//! Static solve path selection within the effective memory ceiling.
use super::*;

/// Selects the static solve path within the effective ceiling.
///
/// A model the elastic rigidity proof does not admit plans the proving factorization, and so
/// do explicit direct, Jacobi and ILU requests. An explicit AMG request plans the elastic
/// rigidity multigrid. For the automatic (`Auto`) request on an admitted model, the elastic
/// rigidity multigrid is chosen when its plan fits the effective ceiling, and otherwise the
/// proving factorization when its plan fits. AMG-preconditioned CG with the rigid-body-mode
/// layout reaches the same answer as the factor, to the solve tolerance, in a fraction of the
/// time and memory on solid meshes, so it is preferred even when the factor would fit.
///
/// `forced` replaces the automatic choice with one path (the diagnostic override): that plan
/// alone is made, and refused with [`ResourcePlanningError::MemoryBudget`] when it does not fit.
///
/// The effective ceiling is min(authored, machine), where the machine figure is the resident
/// memory the placement grants one worker. A plan is admitted when both its resident memory and
/// its scratch fit that ceiling, the limits the worker pool enforces. When neither path fits,
/// the error names both paths' requirements and the ceiling.
pub(super) fn plan_static_solve_within_ceiling(
    input: StaticResourcePreflight<'_>,
    machine_memory_bytes: Option<u64>,
    forced: Option<StaticSolvePath>,
    compiler_peak: ByteCount,
    facts: &StructuralResourceFacts,
) -> Result<FeaResourcePlan, ResourcePlanningError> {
    let plan_path = |path: StaticSolvePath| {
        build_resource_plan(build_static_resource_input_with_facts(
            input,
            path,
            compiler_peak,
            facts,
        )?)
    };
    if !elastic_rigidity_admits(&input) {
        return plan_path(StaticSolvePath::ProvingFactorization);
    }
    match input.preconditioner {
        SpdPreconditionerKind::Amg => return plan_path(StaticSolvePath::ElasticRigidityMultigrid),
        SpdPreconditionerKind::Auto => {}
        SpdPreconditionerKind::Direct
        | SpdPreconditionerKind::Jacobi
        | SpdPreconditionerKind::Ilu0 => return plan_path(StaticSolvePath::ProvingFactorization),
    }
    let authored = input.step.accuracy.resources.resident_byte_budget();
    let ceiling = machine_memory_bytes.map_or(authored, |machine| machine.min(authored));
    if let Some(path) = forced {
        let plan = plan_path(path)?;
        if plan.request.memory_bytes <= ceiling && plan.request.scratch_bytes <= ceiling {
            return Ok(plan);
        }
        return Err(ResourcePlanningError::MemoryBudget {
            required_memory_bytes: plan.request.memory_bytes,
            available_memory_bytes: ceiling,
            required_scratch_bytes: plan.request.scratch_bytes,
            available_scratch_bytes: ceiling,
        });
    }
    select_automatic_static_plan(
        || plan_path(StaticSolvePath::ElasticRigidityMultigrid),
        || plan_path(StaticSolvePath::ProvingFactorization),
        ceiling,
    )
}

/// The resident memory and scratch a candidate plan asks the worker pool for.
pub(in crate::planning::resource) trait StaticPlanRequest {
    fn requested_bytes(&self) -> (u64, u64);
}

impl StaticPlanRequest for FeaResourcePlan {
    fn requested_bytes(&self) -> (u64, u64) {
        (self.request.memory_bytes, self.request.scratch_bytes)
    }
}

/// The automatic static choice for a model the elastic rigidity proof admits: the elastic
/// rigidity plan when its resident memory and scratch fit `ceiling`, otherwise the
/// factorization plan when it fits. The factorization is planned only when the elastic plan
/// does not fit.
///
/// When neither fits, the error names both requirements and the ceiling. When another
/// authored limit (samples, cycles) refuses the elastic plan and the factorization does not
/// fit either, that limit is reported.
pub(in crate::planning::resource) fn select_automatic_static_plan<P: StaticPlanRequest>(
    elastic: impl FnOnce() -> Result<P, ResourcePlanningError>,
    factorization: impl FnOnce() -> Result<P, ResourcePlanningError>,
    ceiling: u64,
) -> Result<P, ResourcePlanningError> {
    let fits = |plan: &P| {
        let (memory, scratch) = plan.requested_bytes();
        memory <= ceiling && scratch <= ceiling
    };
    let mut multigrid_limit = None;
    let (multigrid_resident_bytes, multigrid_scratch_bytes) = match elastic() {
        Ok(plan) if fits(&plan) => return Ok(plan),
        Ok(plan) => {
            let (memory, scratch) = plan.requested_bytes();
            (memory, Some(scratch))
        }
        Err(ResourcePlanningError::AccuracyCeiling {
            resource: RESIDENT_MEMORY_RESOURCE,
            required,
            ..
        }) => (required, None),
        Err(error @ ResourcePlanningError::AccuracyCeiling { .. }) => {
            multigrid_limit = Some(error);
            (0, None)
        }
        Err(error) => return Err(error),
    };
    let factorization_resident_bytes = match factorization() {
        Ok(plan) if fits(&plan) => return Ok(plan),
        Ok(plan) => Some(plan.requested_bytes().0),
        Err(ResourcePlanningError::AccuracyCeiling {
            resource: RESIDENT_MEMORY_RESOURCE,
            required,
            ..
        }) => Some(required),
        // Another authored limit binds the factor plan; its requirement is unknown.
        Err(ResourcePlanningError::AccuracyCeiling { .. }) => None,
        Err(error) => return Err(error),
    };
    if let Some(error) = multigrid_limit {
        return Err(error);
    }
    Err(ResourcePlanningError::StaticSolveCeiling {
        factorization_resident_bytes,
        multigrid_resident_bytes,
        multigrid_scratch_bytes,
        maximum: ceiling,
    })
}
