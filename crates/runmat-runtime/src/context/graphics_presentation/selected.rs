//! Exact retained scene submitted by the property transaction owner.

use crate::builtins::plotting::state::{
    FigureError, FigureOwner, FigureSnapshotEntry, GraphicsPropertySelection,
};
use crate::context::RuntimeContext;
use crate::RuntimeError;
use runmat_value::{GraphicsReceiverKind, GraphicsReceiverRef, GraphicsSceneLease};

/// Runtime-only scene authority. Numeric routing coordinates are not issuers.
pub struct RuntimeGraphicsScene {
    pub(crate) receiver: GraphicsReceiverRef,
    pub(crate) snapshot: FigureSnapshotEntry,
}

/// Original scene plus the maximum retention of the actual prepared property
/// prefixes. Descriptive admission evidence, not a new scene or allocation lease.
pub struct RuntimeGraphicsSceneProposal {
    receiver: GraphicsReceiverRef,
    scene: GraphicsSceneLease,
    retained_bytes: usize,
}

impl RuntimeGraphicsSceneProposal {
    pub(crate) fn from_property(
        selection: &GraphicsPropertySelection,
        figure: &FigureOwner,
        payload_bytes: usize,
    ) -> Result<Self, RuntimeError> {
        let snapshot = selection.figure_snapshot_entry(figure).map_err(|source| {
            crate::build_runtime_error("original Figure changed during property preparation")
                .with_identifier("RunMat:graphics:PresentationSceneRetired")
                .with_source(source)
                .build()
        })?;
        let retained_bytes = std::mem::size_of::<GraphicsReceiverRef>()
            .checked_add(
                FigureSnapshotEntry::retained_byte_upper_bound_for_payload(payload_bytes)
                    .ok_or_else(proposal_unavailable)?,
            )
            .ok_or_else(proposal_unavailable)?;
        Ok(Self {
            receiver: selection.figure_receiver().clone(),
            scene: snapshot.scene_lease,
            retained_bytes,
        })
    }
    pub fn receiver(&self) -> &GraphicsReceiverRef {
        &self.receiver
    }
    pub fn scene(&self) -> &GraphicsSceneLease {
        &self.scene
    }
    pub fn retained_byte_upper_bound(&self) -> usize {
        self.retained_bytes
    }
    #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), test))]
    pub(crate) fn validate_retained_budget(
        &self,
        maximum: std::num::NonZeroUsize,
    ) -> Result<(), crate::builtins::plotting::state::FigurePersistenceSnapshotError> {
        if self.retained_bytes > maximum.get() {
            return Err(
                crate::builtins::plotting::state::FigurePersistenceSnapshotError::BudgetExceeded {
                    retained_bytes: self.retained_bytes,
                    maximum_bytes: maximum.get(),
                },
            );
        }
        Ok(())
    }
}

fn proposal_unavailable() -> RuntimeError {
    crate::build_runtime_error("proposed Figure snapshot retention cannot be bounded")
        .with_identifier("RunMat:graphics:ProposedSceneBudgetUnavailable")
        .build()
}

impl RuntimeGraphicsScene {
    pub(crate) fn from_property(
        selection: &GraphicsPropertySelection,
        figure: &FigureOwner,
    ) -> Result<Self, RuntimeError> {
        let snapshot = selection.figure_snapshot_entry(figure).map_err(|source| {
            crate::build_runtime_error("selected property scene changed before presentation")
                .with_identifier("RunMat:graphics:PresentationSceneRetired")
                .with_source(source)
                .build()
        })?;
        Ok(Self {
            receiver: selection.figure_receiver().clone(),
            snapshot,
        })
    }

    /// Borrow the current visible scene of the exact live Figure. An axes or
    /// plot child does not select a frame, even if it belongs to that figure.
    pub fn capture_visible_figure(receiver: &GraphicsReceiverRef) -> Result<Self, RuntimeError> {
        if !matches!(receiver.kind(), GraphicsReceiverKind::Figure { .. }) {
            return Err(scene_retired(FigureError::InvalidPlotObjectHandle));
        }
        let selection =
            GraphicsPropertySelection::capture(receiver.clone()).map_err(scene_retired)?;
        let snapshot = selection.scene_snapshot_entry().map_err(scene_retired)?;
        if !snapshot.figure.visible {
            return Err(crate::build_runtime_error("selected Figure is hidden")
                .with_identifier("RunMat:graphics:FigureHidden")
                .build());
        }
        Ok(Self {
            receiver: receiver.clone(),
            snapshot,
        })
    }

    /// Ask the selected host to validate this scene's identity and retention
    /// before starting work that depends on its ability to present a frame.
    pub fn admit_selected(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        let service = runtime
            .service_ports()
            .require_graphics_presentation("figure frame")
            .map_err(super::super::RuntimeCapabilityError::into_runtime_error)?;
        let _scope = runtime.enter();
        service.admit_scene_update(&self.proposal()?)
    }

    pub(crate) fn proposal(&self) -> Result<RuntimeGraphicsSceneProposal, RuntimeError> {
        Ok(RuntimeGraphicsSceneProposal {
            receiver: self.receiver.clone(),
            scene: self.scene().clone(),
            retained_bytes: self
                .retained_byte_upper_bound()
                .ok_or_else(proposal_unavailable)?,
        })
    }

    /// Wait for the selected host to commit this exact scene with callbacks
    /// deferred. The renderer checks the scene again at publication.
    pub async fn present_selected(self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        let service = runtime
            .service_ports()
            .require_graphics_presentation("figure frame")
            .map_err(super::super::RuntimeCapabilityError::into_runtime_error)?;
        runtime
            .scope(complete_selected(runtime, service.as_ref(), self))
            .await
    }

    pub fn receiver(&self) -> &GraphicsReceiverRef {
        &self.receiver
    }
    pub fn scene(&self) -> &GraphicsSceneLease {
        &self.snapshot.scene_lease
    }
    pub fn figure(&self) -> &runmat_plot::plots::Figure {
        self.snapshot.figure.as_ref()
    }

    /// Wire one live editor region into the acknowledgment of this exact
    /// scene. Neither serialized frames nor an unregistered slot can
    /// produce an editor lease.
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    #[doc(hidden)]
    pub fn record_app_editor_region(
        &self,
        geometry: &mut runmat_plot::plots::app_geometry::AppFrameGeometry,
        slot: u32,
        clipped: [f32; 4],
    ) -> Option<(GraphicsReceiverRef, crate::context::GraphicsCallbackIngress)> {
        let crate::builtins::plotting::state::app_control::AppEditorProjection {
            receiver: control,
            ingress,
            input_mode,
            ..
        } = crate::builtins::plotting::state::app_control::project_editor(self, slot)?;
        geometry
            .record_editor_with_mode(control.clone(), clipped, input_mode)
            .then_some((control, ingress))
    }

    pub(crate) fn retained_byte_upper_bound(&self) -> Option<usize> {
        std::mem::size_of::<GraphicsReceiverRef>()
            .checked_add(self.snapshot.retained_byte_upper_bound()?)
    }
}

fn scene_retired(source: FigureError) -> RuntimeError {
    crate::build_runtime_error("selected Figure scene is not current")
        .with_identifier("RunMat:graphics:PresentationSceneRetired")
        .with_source(source)
        .build()
}

pub(super) fn unavailable() -> RuntimeError {
    crate::build_runtime_error("selected graphics host does not support exact scene updates")
        .with_identifier("RunMat:graphics:ExactPresentationUnavailable")
        .build()
}

pub(crate) async fn complete_selected(
    runtime: &crate::context::RuntimeContext,
    service: &dyn super::RuntimeGraphicsPresentationService,
    scene: RuntimeGraphicsScene,
) -> Result<(), RuntimeError> {
    let visible = scene.figure().visible;
    let operation = service.present_scene_update(scene)?;
    complete_operation(runtime, visible, operation).await
}

pub(crate) async fn complete_fresh_selected(
    runtime: &RuntimeContext,
    service: &dyn super::RuntimeGraphicsPresentationService,
    scene: RuntimeGraphicsScene,
) -> Result<(), RuntimeError> {
    let visible = scene.figure().visible;
    let operation = service.present_fresh_app_figure(scene)?;
    complete_operation(runtime, visible, operation).await
}

async fn complete_operation(
    runtime: &RuntimeContext,
    visible: bool,
    operation: std::pin::Pin<Box<dyn super::RuntimeGraphicsFlushOperation>>,
) -> Result<(), RuntimeError> {
    let (receipt, disposition) = super::await_completion(
        runtime,
        operation,
        crate::execution::ExecutionServiceError::into_runtime_error,
        || {
            crate::build_runtime_error("graphics host completion returned no receipt")
                .with_identifier("RunMat:graphics:MissingCompletion")
                .build()
        },
    )
    .await?;
    let correct = receipt.callbacks == super::GraphicsCallbackReceipt::Deferred
        && if visible {
            receipt.presentation == super::GraphicsPresentation::Presented
                && disposition == super::GraphicsFlushDisposition::Published
        } else {
            receipt.presentation == super::GraphicsPresentation::NoFigure
        };
    if !correct {
        return Err(super::attach_disposition(
            crate::build_runtime_error("host did not complete the exact scene presentation")
                .with_identifier("RunMat:graphics:InvalidPresentationReceipt")
                .build(),
            disposition,
        ));
    }
    Ok(())
}
