//! Whether a study's load signals may run outside code: Python, Java, MEX files and native
//! libraries.
//!
//! The command's host decides ([`crate::commands::outside_code`]). The study is checked before
//! it prepares any geometry, so the person is asked at the start and at most once.

use runmat_design_tools::inspect::m_values::{
    ask_outside_code, outside_code_for, OutsideCode, OutsideCodeUse,
};
use runmat_execution_runner_native::{
    execute_checked_fea_locally, AllowedProject, FeaExecutionError, LocalFeaExecution,
    LocalFeaExecutionOptions, StudyOutsideCode,
};

/// Runs a study or sweep on this computer with the outside code its project may use.
pub(super) async fn solve(
    source: &runmat_core::CheckedFeaSessionSource,
    mut options: LocalFeaExecutionOptions,
) -> Result<LocalFeaExecution, FeaExecutionError> {
    let place = outside_code_for(source.physical_path());
    options.outside_code = match &place {
        Some((project, OutsideCode::Allowed)) => {
            StudyOutsideCode::Allowed(AllowedProject::on_disk(project.clone()))
        }
        Some((_, OutsideCode::Ask)) => StudyOutsideCode::Ask,
        Some((_, OutsideCode::Never)) | None => StudyOutsideCode::Never,
    };
    let asks = options.outside_code == StudyOutsideCode::Ask;
    let mut result = execute_checked_fea_locally(source, options.clone()).await;
    if let (true, Some((project, _)), Err(error)) = (asks, place, &result) {
        if let Some(refused) = error.outside_code() {
            let used = OutsideCodeUse {
                kind: refused.used.kind,
                function: refused.used.function.clone(),
                file: Some(refused.used.file.display().to_string()),
                line: refused.used.line,
            };
            let ask = || ask_outside_code(&project, &used);
            let allowed = match &options.time_limit {
                Some(limit) => limit.during(ask).await?,
                None => ask(),
            };
            if allowed {
                options.outside_code = StudyOutsideCode::Allowed(AllowedProject::on_disk(project));
                result = execute_checked_fea_locally(source, options).await;
            }
        }
    }
    result
}
