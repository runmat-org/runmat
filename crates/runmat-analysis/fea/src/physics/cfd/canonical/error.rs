//! Failures of canonical fluid preparation, solve and recovery.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum CanonicalFluidError {
    #[error("canonical fluid numerical accounting failed: {0}")]
    Accounting(#[from] runmat_simulation_usage::LedgerError),
    #[error("invalid canonical fluid input: {0}")]
    Invalid(&'static str),
    /// A geometry-derived authority failed at one cell: the cell names the mesh element.
    #[error("invalid canonical fluid input: {reason} at element {element_id} (centroid {centroid_m:?} m, {samples} stencil samples)")]
    InvalidCell {
        reason: &'static str,
        element_id: u64,
        centroid_m: [f64; 3],
        samples: usize,
    },
    #[error("unsupported canonical fluid envelope: {0}")]
    Unsupported(&'static str),
    #[error("canonical fluid resource admission failed: {0}")]
    Resource(&'static str),
    #[error("canonical fluid input realization failed: {0}")]
    InputRealization(String),
    #[error("canonical fluid sparse operator failed: {0}")]
    Operator(String),
    #[error("canonical fluid execution cancelled")]
    Cancelled,
    #[error("canonical fluid linear correction did not converge: iterations={iterations}, relative_residual={relative_residual:?}, breakdown={breakdown}")]
    LinearNotConverged {
        iterations: u32,
        relative_residual: Option<f64>,
        breakdown: bool,
    },
    #[error("canonical fluid exhausted outer={outer_iterations}, linear={linear_iterations}, momentum={momentum_relative}, continuity={continuity_relative}, flux={flux_constitutive_relative}, global_momentum={global_momentum_relative}, maximum_cell_momentum={maximum_cell_momentum_relative}; worst {worst_cell}")]
    IterationExhausted {
        outer_iterations: usize,
        linear_iterations: u64,
        momentum_relative: f64,
        continuity_relative: f64,
        flux_constitutive_relative: f64,
        global_momentum_relative: f64,
        maximum_cell_momentum_relative: f64,
        /// Where the largest cell momentum residual sits at the last step and how it moved.
        worst_cell: String,
    },
    /// The iteration stopped making progress before its step limit: `reason` names the
    /// stagnating measure (or the stalled linear step) and its values.
    #[error("canonical fluid stagnated after outer={outer_iterations}, linear={linear_iterations}: {reason}; worst {worst_cell}")]
    Stagnated {
        outer_iterations: usize,
        linear_iterations: u64,
        reason: String,
        worst_cell: String,
    },
}
