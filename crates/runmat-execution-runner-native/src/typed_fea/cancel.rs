//! Lets a cancelled run stop inside the work that the host process does itself: compiling and
//! planning the study, and recovering its fields.
use runmat_analysis_fea::progress::{
    capture_fea_progress_context, replace_fea_progress_context, FeaCancellationToken,
    FeaProgressContext,
};
use std::future::Future;

use super::{FeaExecutionError, LocalFeaExecution};

/// Runs `run` so that the solver library's own cancellation checks see the run's interrupt. The
/// context is installed only while the future is polled, like the interrupt itself.
pub(super) async fn observe_interrupt(
    run: impl Future<Output = Result<LocalFeaExecution, FeaExecutionError>>,
) -> Result<LocalFeaExecution, FeaExecutionError> {
    let mut run = Box::pin(run);
    let result = std::future::poll_fn(move |context| {
        let _progress = runmat_runtime::interrupt::current_interrupt().map(|token| {
            replace_fea_progress_context(FeaProgressContext {
                cancellation: FeaCancellationToken::from_token(token),
                ..capture_fea_progress_context()
            })
        });
        run.as_mut().poll(context)
    })
    .await;
    match result {
        // What a cancelled run saved, or failed to save, stays the storage outcome.
        Err(FeaExecutionError::Publication(error)) => Err(FeaExecutionError::Publication(error)),
        Err(_) if runmat_runtime::interrupt::is_cancelled() => Err(FeaExecutionError::Cancelled),
        result => result,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_execution::cancellation::CancellationSource;

    #[test]
    fn the_solver_library_sees_the_interrupt_of_the_run() {
        let stop = CancellationSource::new();
        let result = futures::executor::block_on(runmat_runtime::interrupt::with_interrupt(
            stop.token(),
            observe_interrupt(async {
                assert!(!runmat_analysis_fea::is_fea_cancelled());
                stop.cancel(runmat_execution::CancellationReason::User);
                assert!(runmat_analysis_fea::is_fea_cancelled());
                Err("a consequence of the cancellation".into())
            }),
        ));
        assert_eq!(result.err(), Some(FeaExecutionError::Cancelled));
        assert!(!runmat_analysis_fea::is_fea_cancelled());
    }
}
