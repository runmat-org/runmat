//! Publication controls of an explicit impact solve.
use super::PrecisionMode;
use serde::{Deserialize, Serialize};

/// The solve is explicit: it has no equation residual. Its error measure is the energy balance,
/// and the publication accepts results whose balance closes within this share of the energy put
/// in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnalysisImpactRunOptions {
    pub precision_mode: PrecisionMode,
    pub energy_error_limit: f64,
}

impl Default for AnalysisImpactRunOptions {
    fn default() -> Self {
        Self {
            precision_mode: PrecisionMode::Fp64,
            energy_error_limit: 0.05,
        }
    }
}
