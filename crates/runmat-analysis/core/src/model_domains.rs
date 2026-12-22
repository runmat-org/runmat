//! The model domain blocks that each analysis family reads.
//!
//! A domain block (`thermal { reference_temperature = … }`) holds model-wide constants and has
//! no default. The check and the solver both ask this module which block a step needs, so a
//! study that omits the block fails at check time with the block named.
use crate::{AnalysisModel, AnalysisValidationError, AuthoredModel, PhysicsFamily, ProcedureStep};

/// A model domain block that an analysis step reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelDomainBlock {
    /// `thermal { reference_temperature = … }`: the starting temperature of every node that no
    /// initial condition or prescribed temperature sets.
    Thermal,
}

impl ModelDomainBlock {
    /// The block as it is written in a model.
    pub fn authored_form(self) -> &'static str {
        match self {
            Self::Thermal => "thermal { reference_temperature = <temperature> }",
        }
    }

    /// Whether a realized model declares this block.
    pub fn is_declared_by(self, model: &AnalysisModel) -> bool {
        match self {
            Self::Thermal => model.thermal.is_some(),
        }
    }

    /// Whether one authored model declares this block. Included models contribute their
    /// blocks, so a caller checks every model in the include closure.
    pub fn is_declared_by_authored(self, model: &AuthoredModel) -> bool {
        match self {
            Self::Thermal => model.thermal.is_some(),
        }
    }
}

/// The domain block a step of this family reads, if any.
pub fn required_model_domain(family: PhysicsFamily) -> Option<ModelDomainBlock> {
    match family {
        PhysicsFamily::Thermal => Some(ModelDomainBlock::Thermal),
        _ => None,
    }
}

/// The detail reported when a model omits the block a step reads.
pub fn missing_model_domain_detail(block: ModelDomainBlock) -> String {
    format!(
        "the model declares no `{}` block, which this analysis reads",
        block.authored_form()
    )
}

pub(crate) fn validate_step_domains(
    model: &AnalysisModel,
    step: &ProcedureStep,
) -> Result<(), AnalysisValidationError> {
    match required_model_domain(step.family) {
        Some(block) if !block.is_declared_by(model) => {
            Err(AnalysisValidationError::InvalidProcedureStep {
                step_id: step.step_id.0.clone(),
                detail: missing_model_domain_detail(block),
            })
        }
        _ => Ok(()),
    }
}
