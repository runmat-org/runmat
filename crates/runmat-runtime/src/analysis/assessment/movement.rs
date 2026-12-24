//! The movement warnings a linear static run gives, as each of its assessments carries them.
use runmat_analysis_fea::{diagnostics::FeaDiagnostic, BLOCK_MOTION_CODE, LARGE_MOVEMENT_CODE};
use serde::{Deserialize, Serialize};

/// One movement warning of the assessed run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MovementWarning {
    /// `FEA_STRUCTURAL_BLOCK_MOTION`: a part moves as one block on soft supports.
    /// `FEA_STRUCTURAL_LARGE_MOVEMENT`: the movement is too large for a linear study.
    pub code: String,
    /// What moves, by how much and what to check, in plain words.
    pub message: String,
}

/// The movement warnings among a run's `diagnostics`.
pub(in crate::analysis) fn diagnostics(
    diagnostics: &[FeaDiagnostic],
) -> impl Iterator<Item = &FeaDiagnostic> {
    diagnostics.iter().filter(|diagnostic| {
        [BLOCK_MOTION_CODE, LARGE_MOVEMENT_CODE].contains(&diagnostic.code.as_str())
    })
}

pub(in crate::analysis) fn of(run: &[FeaDiagnostic]) -> Vec<MovementWarning> {
    diagnostics(run)
        .map(|diagnostic| MovementWarning {
            code: diagnostic.code.clone(),
            message: diagnostic.message.clone(),
        })
        .collect()
}
