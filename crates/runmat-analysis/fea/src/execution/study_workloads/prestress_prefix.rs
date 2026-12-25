//! Shared producer-prefix selection.
use super::*;

/// Validated shared producer prefix and its ordered prestress consumers.
pub struct StructuralPrestressPrefix<'a> {
    pub thermal: Option<&'a ThermalWorkload>,
    pub preload: &'a StructuralLinearWorkload,
    pub consumer_step_ids: Vec<ProcedureStepId>,
}

impl StructuralStudyWorkloads {
    pub fn prestress_prefix(&self) -> AnalysisExecutionResult<StructuralPrestressPrefix<'_>> {
        self.validate()?;
        let Self::HeterogeneousSequence { workloads } = self else {
            return Err(invalid(
                "prestress prefix requires a heterogeneous sequence",
            ));
        };
        let order = self.step_ids()?;
        let (thermal, offset) = match &workloads[&order[0]] {
            StructuralStepWorkload::Thermal { workload } => (Some(workload.as_ref()), 1),
            _ => (None, 0),
        };
        let StructuralStepWorkload::Linear { workload } = &workloads[&order[offset]] else {
            return Err(invalid("prestress prefix requires a static preload"));
        };
        Ok(StructuralPrestressPrefix {
            thermal,
            preload: workload,
            consumer_step_ids: order[offset + 1..].to_vec(),
        })
    }
}
