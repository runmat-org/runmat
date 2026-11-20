//! Prepare host presentation and language outputs before publishing either.

use super::receivers::PreparedViewerReceiver;
use super::{viewer_error, viewer_owner_mismatch, SelectedWebViewer, TabOwner, TabState};
use super::{WebViewerRequest, WebViewerTab};
use crate::context::{
    host_allocation::require_unbounded_workspace, RuntimeContext, RuntimeServiceFuture,
};
use crate::execution::{CpuCooperationBudget, RootedValueSequence};
use crate::RuntimeError;
use runmat_execution::CancellationToken;
use runmat_value::Value;
use std::{future::poll_fn, rc::Rc, task::Poll};

/// The exact tab and address the presenter will commit. A reused tab keeps
/// its current contents until commit. An unsubmitted proposal retires only
/// its own reservation on drop.
pub struct PreparedWebViewerPresentation {
    pub tab: WebViewerTab,
    pub current_address: String,
    pub publication: Box<dyn RuntimePreparedWebViewer>,
}

pub trait RuntimePreparedWebViewer {
    /// Consume the proposal once. Before changing UI, check the supplied
    /// cancellation token and fence the selected presenter and tab generation.
    /// Only an acknowledgement of this exact change can report `Committed`.
    /// A dropped commit future must never restore an old snapshot over a later
    /// change or close a reused tab; the presenter owns any in-flight cleanup.
    fn commit(
        self: Box<Self>,
        cancellation: CancellationToken,
    ) -> RuntimeServiceFuture<WebViewerCommitOutcome>;
}

pub enum WebViewerCommitOutcome {
    /// The requested tab change did not occur; report the original rejection.
    Unchanged(RuntimeError),
    /// The exact proposed tab change was acknowledged.
    Committed,
    /// Delivery or acknowledgement was lost. Never retry this proposal.
    Unknown(RuntimeError),
}

impl RuntimeContext {
    pub(crate) async fn present_to_selected_web_viewer(
        &self,
        presenter: &SelectedWebViewer,
        request: WebViewerRequest,
        wants_receiver: bool,
        admit_outputs: impl FnOnce(Option<Value>, String) -> Result<RootedValueSequence, RuntimeError>,
    ) -> Result<RootedValueSequence, RuntimeError> {
        let budget = self.cpu_cooperation();
        let prepared = budget
            .await_cancellable(async {
                check_workspace(self)?;
                check_presenter(self, presenter)?;
                presenter.prepare(request).await
            })
            .await
            .map_err(|error| error.into_runtime_error_in_context(Some(self)))??;
        let reservation = PresentationReservation::new(self, presenter, &prepared.tab)?;
        // Drop the presenter reservation before releasing the Runtime tab
        // reservation, including on a rejected admission or cancelled commit.
        let PreparedWebViewerPresentation {
            tab,
            current_address,
            publication,
        } = prepared;
        let receiver = wants_receiver
            .then(|| PreparedViewerReceiver::new(self, &tab))
            .transpose()?;
        let outputs = admit_outputs(
            receiver.as_ref().map(PreparedViewerReceiver::value),
            current_address,
        )?;
        reservation.check(self)?;
        commit(self, &budget, &reservation, publication).await?;
        if let Some(receiver) = receiver {
            receiver.acknowledge();
        }
        // Returning the already admitted outputs requires no fallible work.
        Ok(outputs)
    }
}

fn check_workspace(runtime: &RuntimeContext) -> Result<(), RuntimeError> {
    require_unbounded_workspace(
        Some(runtime),
        "web",
        "the viewer transport requires an unbounded workspace",
    )
}

fn check_presenter(
    runtime: &RuntimeContext,
    presenter: &SelectedWebViewer,
) -> Result<(), RuntimeError> {
    if runtime
        .selected_web_viewer()
        .is_some_and(|current| presenter.downgrade().matches(&current))
    {
        Ok(())
    } else {
        Err(retired_presenter())
    }
}

fn retired_presenter() -> RuntimeError {
    viewer_error(
        "The HTML Viewer returned a retired tab or presenter",
        "RunMat:web:ViewerRetired",
    )
}

struct PresentationReservation<'a> {
    presenter: &'a SelectedWebViewer,
    tab: WebViewerTab,
}

impl<'a> PresentationReservation<'a> {
    fn new(
        runtime: &RuntimeContext,
        presenter: &'a SelectedWebViewer,
        tab: &WebViewerTab,
    ) -> Result<Self, RuntimeError> {
        if tab.0.presenting.replace(true) {
            return Err(viewer_error(
                "HTML Viewer tab already has a pending presentation",
                "RunMat:web:ViewerPresentationPending",
            ));
        }
        let reservation = Self {
            presenter,
            tab: tab.clone(),
        };
        reservation.check(runtime)?;
        Ok(reservation)
    }

    fn check(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        check_presenter(runtime, self.presenter)?;
        if self.tab.0.state.get() != TabState::Open {
            return Err(retired_presenter());
        }
        if self
            .tab
            .0
            .owner
            .borrow()
            .as_ref()
            .is_some_and(|owner| !owner.matches(runtime))
        {
            return Err(viewer_owner_mismatch());
        }
        check_workspace(runtime)
    }

    fn claim(&self, runtime: &RuntimeContext) -> bool {
        let mut owner = self.tab.0.owner.borrow_mut();
        if owner.is_some() {
            return false;
        }
        *owner = Some(TabOwner {
            session: Rc::downgrade(runtime.state()),
            presenter: self.presenter.downgrade(),
        });
        true
    }
}

impl Drop for PresentationReservation<'_> {
    fn drop(&mut self) {
        self.tab.0.presenting.set(false);
    }
}

async fn commit(
    runtime: &RuntimeContext,
    budget: &CpuCooperationBudget,
    reservation: &PresentationReservation<'_>,
    publication: Box<dyn RuntimePreparedWebViewer>,
) -> Result<(), RuntimeError> {
    let mut new_owner = false;
    let outcome = observe_viewer_effect(runtime, budget, |cancellation| {
        new_owner = reservation.claim(runtime);
        publication.commit(cancellation)
    })
    .await;
    match outcome {
        ViewerEffectObservation::Committed => Ok(()),
        ViewerEffectObservation::NotSubmitted(error) => Err(error),
        ViewerEffectObservation::Unchanged(error) => {
            if new_owner {
                reservation.tab.0.owner.borrow_mut().take();
            }
            Err(error)
        }
        ViewerEffectObservation::Unknown(error) => Err(unknown(error)),
    }
}

pub(super) enum ViewerEffectObservation {
    NotSubmitted(RuntimeError),
    Unchanged(RuntimeError),
    Committed,
    Unknown(RuntimeError),
}

/// Preserve the exact acknowledgement when cancellation arrives in the same
/// poll. Once submitted, a missing acknowledgement proves neither success nor
/// failure. Callers decide how the exact tab remains addressable in that case.
pub(super) async fn observe_viewer_effect(
    runtime: &RuntimeContext,
    budget: &CpuCooperationBudget,
    submit: impl FnOnce(CancellationToken) -> RuntimeServiceFuture<WebViewerCommitOutcome>,
) -> ViewerEffectObservation {
    let mut submitted = false;
    let mut outcome = None;
    // As with staged file publication, polling can change the host before
    // the cancellation-biased await returns. Retain the acknowledgement.
    let result = budget
        .await_cancellable(async {
            submitted = true;
            let mut pending = submit(budget.cancellation_token());
            poll_fn(|cx| match pending.as_mut().poll(cx) {
                Poll::Ready(acknowledgement) => {
                    outcome = Some(acknowledgement);
                    Poll::Ready(())
                }
                Poll::Pending => Poll::Pending,
            })
            .await;
        })
        .await;
    match (outcome, result) {
        (Some(WebViewerCommitOutcome::Committed), _) => ViewerEffectObservation::Committed,
        (Some(WebViewerCommitOutcome::Unchanged(error)), _) => {
            ViewerEffectObservation::Unchanged(error)
        }
        (Some(WebViewerCommitOutcome::Unknown(error)), _) => {
            ViewerEffectObservation::Unknown(error)
        }
        (None, Err(error)) => {
            let error = error.into_runtime_error_in_context(Some(runtime));
            if submitted {
                ViewerEffectObservation::Unknown(error)
            } else {
                ViewerEffectObservation::NotSubmitted(error)
            }
        }
        (None, Ok(())) => unreachable!("viewer commit completed without an outcome"),
    }
}

fn unknown(source: RuntimeError) -> RuntimeError {
    crate::build_runtime_error("Could not confirm whether the HTML Viewer tab changed")
        .with_builtin("web")
        .with_identifier("RunMat:web:ViewerCommitUnknown")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .with_source(source)
        .build()
}
