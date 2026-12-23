use std::rc::Rc;

use crate::context::{RuntimeContext, RuntimeWorkspaceService};
use crate::RuntimeError;
#[cfg(test)]
use runmat_value::Value;
#[cfg(test)]
use runmat_value::ValueSequence;

/// Retains the exact workspace port selected for one contextual call and
/// reconciles reentrant effects before execution resumes in its caller.
pub(super) struct PostCallWorkspaceEffectFence<'a> {
    workspace: Option<Rc<dyn RuntimeWorkspaceService>>,
    context: Option<&'a RuntimeContext>,
}

/// Whether the entire outer boundary is attributable to its selected call.
/// A primary body error does not prove the checkpoint succeeded: the fence
/// deliberately preserves that error even when reconciliation also fails.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PostCallObservationOutcome {
    CompletedSuccess,
    CompletedFailure,
    Unattributable,
}

impl<'a> PostCallWorkspaceEffectFence<'a> {
    pub(super) fn capture(context: Option<&'a RuntimeContext>) -> Self {
        Self {
            workspace: context.and_then(|context| context.service_ports().workspace().cloned()),
            context,
        }
    }

    #[cfg(test)]
    pub(super) fn finish(self, result: Result<Value, RuntimeError>) -> Result<Value, RuntimeError> {
        self.finish_optional(result.map(Some))
            .map(|value| value.expect("scalar builtin result remains present"))
    }

    #[cfg(test)]
    pub(super) fn finish_optional(
        self,
        result: Result<Option<Value>, RuntimeError>,
    ) -> Result<Option<Value>, RuntimeError> {
        self.finish_optional_rooted(result)
    }

    #[cfg(test)]
    pub(super) fn finish_sequence(
        self,
        result: Result<ValueSequence, RuntimeError>,
    ) -> Result<ValueSequence, RuntimeError> {
        self.finish_sequence_observed(result).0
    }

    #[cfg(test)]
    pub(super) fn finish_sequence_observed(
        self,
        result: Result<ValueSequence, RuntimeError>,
    ) -> (
        Result<ValueSequence, RuntimeError>,
        PostCallObservationOutcome,
    ) {
        let (result, outcome) = self.finish_optional_sequence_observed(result.map(Some));
        (
            result.map(|sequence| sequence.expect("selected builtin result remains present")),
            outcome,
        )
    }

    #[cfg(test)]
    pub(super) fn finish_optional_sequence(
        self,
        result: Result<Option<ValueSequence>, RuntimeError>,
    ) -> Result<Option<ValueSequence>, RuntimeError> {
        self.finish_optional_sequence_observed(result).0
    }

    #[cfg(test)]
    pub(super) fn finish_optional_sequence_observed(
        self,
        result: Result<Option<ValueSequence>, RuntimeError>,
    ) -> (
        Result<Option<ValueSequence>, RuntimeError>,
        PostCallObservationOutcome,
    ) {
        self.finish_optional_rooted_observed(result)
    }

    pub(super) fn finish_owned_sequence_observed(
        self,
        result: Result<crate::execution::RootedValueSequence, RuntimeError>,
    ) -> (
        Result<crate::execution::RootedValueSequence, RuntimeError>,
        PostCallObservationOutcome,
    ) {
        let (result, outcome) = self.finish_optional_owned_sequence_observed(result.map(Some));
        (
            result.map(|sequence| sequence.expect("selected builtin result remains present")),
            outcome,
        )
    }

    pub(super) fn finish_optional_owned_sequence_observed(
        self,
        result: Result<Option<crate::execution::RootedValueSequence>, RuntimeError>,
    ) -> (
        Result<Option<crate::execution::RootedValueSequence>, RuntimeError>,
        PostCallObservationOutcome,
    ) {
        if self.workspace.is_none() {
            let outcome = match &result {
                Ok(Some(_)) => PostCallObservationOutcome::CompletedSuccess,
                Err(_) => PostCallObservationOutcome::CompletedFailure,
                Ok(None) => PostCallObservationOutcome::Unattributable,
            };
            return (result, outcome);
        }
        match result {
            Ok(None) => (Ok(None), PostCallObservationOutcome::Unattributable),
            Err(error) => {
                let outcome = if self.checkpoint().is_ok() {
                    PostCallObservationOutcome::CompletedFailure
                } else {
                    PostCallObservationOutcome::Unattributable
                };
                (Err(error), outcome)
            }
            Ok(Some(value)) => match self.checkpoint() {
                Ok(()) => (
                    Ok(Some(value)),
                    PostCallObservationOutcome::CompletedSuccess,
                ),
                Err(error) => (Err(error), PostCallObservationOutcome::Unattributable),
            },
        }
    }

    #[cfg(test)]
    fn finish_optional_rooted<T: runmat_gc::Trace>(
        self,
        result: Result<Option<T>, RuntimeError>,
    ) -> Result<Option<T>, RuntimeError> {
        self.finish_optional_rooted_observed(result).0
    }

    #[cfg(test)]
    fn finish_optional_rooted_observed<T: runmat_gc::Trace>(
        self,
        result: Result<Option<T>, RuntimeError>,
    ) -> (Result<Option<T>, RuntimeError>, PostCallObservationOutcome) {
        if self.workspace.is_none() {
            let outcome = match &result {
                Ok(Some(_)) => PostCallObservationOutcome::CompletedSuccess,
                Err(_) => PostCallObservationOutcome::CompletedFailure,
                Ok(None) => PostCallObservationOutcome::Unattributable,
            };
            return (result, outcome);
        }
        match result {
            // No implementation was selected, so no builtin call completed
            // and this probe must remain observationally inert.
            Ok(None) => (Ok(None), PostCallObservationOutcome::Unattributable),
            // A language or implementation failure remains the primary cause.
            // The checkpoint still runs so a catch handler observes effects
            // completed before that failure.
            Err(error) => {
                let outcome = if self.checkpoint().is_ok() {
                    PostCallObservationOutcome::CompletedFailure
                } else {
                    PostCallObservationOutcome::Unattributable
                };
                (Err(error), outcome)
            }
            Ok(value) => {
                // The builtin has already released its argument/result roots,
                // while its caller cannot root the returned value until this
                // boundary completes. Reconciliation can retire workspace
                // values and collect, so retain the result across that work.
                let roots = value
                    .as_ref()
                    .map(|value| {
                        crate::execution::RootedValueHandles::for_traced(value).map_err(|source| {
                            crate::build_runtime_error(
                                "could not retain a builtin result during workspace reconciliation",
                            )
                            .with_identifier("RunMat:Workspace:Rooting")
                            .with_source(source)
                            .build()
                        })
                    })
                    .transpose();
                let checkpoint = self.checkpoint();
                match (roots, checkpoint) {
                    (Ok(_roots), Ok(())) => {
                        (Ok(value), PostCallObservationOutcome::CompletedSuccess)
                    }
                    (Err(error), _) | (_, Err(error)) => {
                        (Err(error), PostCallObservationOutcome::Unattributable)
                    }
                }
            }
        }
    }

    fn checkpoint(&self) -> Result<(), RuntimeError> {
        self.workspace
            .as_ref()
            .map_or(Ok(()), |workspace| match self.context {
                Some(context) => workspace.ensure_effect_authority_with_context(context),
                None => workspace.ensure_effect_authority(),
            })
    }
}

#[cfg(test)]
#[path = "workspace_effect_tests.rs"]
mod tests;
