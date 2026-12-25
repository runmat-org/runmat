mod compare;
mod extrema;
mod point_field;
#[cfg(feature = "plot-core")]
pub(in crate::analysis) use point_field::{is_complex, ShownComponent};
#[cfg(test)]
mod point_test_support;
mod probe;
pub use extrema::{analysis_results_extrema_by_run_id_op, analysis_results_extrema_op};
pub use probe::{analysis_results_probe_by_run_id_op, analysis_results_probe_op};
mod observation_history;
mod query;
pub use observation_history::analysis_observation_history_sample_by_run_id_op;
pub(crate) use query::{assessed_source_field_ids, move_fields_first, result_field_inventory};
mod trends;

use super::{diagnostic_metric, AnalysisRunResult};

pub use compare::analysis_results_compare_op;
pub(in crate::analysis) use query::analysis_field_values_by_run_id_op;
pub use query::{
    analysis_field_page_by_run_id_op, analysis_results_by_run_id_op, analysis_results_op,
    bounded_default_results_query, RESULTS_INLINE_FIELD_BYTES,
};
pub(crate) use query::{
    analysis_run_field_ids, collect_analysis_result_fields, visit_analysis_result_fields,
    visit_analysis_result_fields_mut,
};
pub use trends::analysis_trends_op;

fn run_solve_ms(run: &AnalysisRunResult) -> Option<f64> {
    for code in [
        "FEA_NONLINEAR_COST",
        "FEA_TRANSIENT_COST",
        "FEA_MODAL_COST",
        "FEA_ACOUSTIC_COST",
        "FEA_CFD_COST",
        "FEA_CHT_COST",
        "FEA_FSI_COST",
    ] {
        if let Some(value) = diagnostic_metric(&run.run.diagnostics, code, "solve_ms") {
            return Some(value);
        }
    }
    None
}
