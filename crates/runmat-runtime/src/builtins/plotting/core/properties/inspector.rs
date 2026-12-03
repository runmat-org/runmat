//! Runtime-side graphics access for a selected interactive property panel.

use std::future::Future;
use std::rc::{Rc, Weak as LocalWeak};
use std::sync::Weak as SessionWeak;

use runmat_execution::cancellation::CancellationToken;
use runmat_value::{GraphicsReceiverKind, GraphicsReceiverRef, Value};

use super::super::state::GraphicsPropertySelection;
use super::{figure_read, map_figure_error, receiver};
use crate::context::{RuntimeContext, RuntimeGraphicsPresentationService, RuntimeGraphicsScene};
use crate::{BuiltinResult, RuntimeError};

#[path = "inspector/selection.rs"]
mod selection;
pub use selection::{GraphicsInspectorValue, SelectedGraphicsInspection};

const INSPECT: &str = "inspect";

/// One edit belonging to the fields displayed by the selected Figure view.
pub enum FigureInspectorEdit {
    Name(String),
    NumberTitle(bool),
    Visible(bool),
}

#[derive(Clone, Debug)]
struct InspectorOwner {
    panel: LocalWeak<()>,
    session: SessionWeak<()>,
    host: LocalWeak<dyn RuntimeGraphicsPresentationService>,
}

/// Edit lifetime of an existing host panel. Retain it on the same Runtime
/// lane as its presentation service, and drop it when that panel closes.
/// This value cannot open or close the host's UI.
#[must_use = "dropping the inspector revokes its edit grants"]
pub struct SelectedGraphicsInspector {
    _panel: Rc<()>,
    owner: InspectorOwner,
    receivers: Box<[GraphicsReceiverRef]>,
    selection: Rc<()>,
}

/// Compatibility spelling for hosts using the single-Figure entry.
pub type SelectedFigureInspector = SelectedGraphicsInspector;

/// Read and edit authority for a single captured Figure scene. It keeps
/// neither the session, presenter, nor panel alive.
pub struct SelectedFigureInspection {
    owner: InspectorOwner,
    selected: LocalWeak<()>,
    data: InspectionData,
}

struct InspectionData {
    properties: GraphicsPropertySelection,
    snapshot: FigureInspectorSnapshot,
}

/// Display-only fields from a single admitted Figure; contains no edit receipt.
#[derive(Debug, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FigureInspectorSnapshot {
    name: String,
    number_title: bool,
    visible: bool,
}

impl RuntimeContext {
    /// Read an already attached Figure without opening or replacing a panel.
    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    pub fn read_web_figure_inspector(
        &self,
        surface: u32,
        attachment_epoch: u32,
    ) -> BuiltinResult<FigureInspectorSnapshot> {
        presentation(self)?.read_web_figure_inspector(self, surface, attachment_epoch)
    }

    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    pub(crate) fn read_attached_figure_inspector(
        &self,
        receiver: &GraphicsReceiverRef,
        admit_frame: impl FnOnce(&runmat_value::GraphicsSceneLease) -> BuiltinResult<()>,
    ) -> BuiltinResult<FigureInspectorSnapshot> {
        let _scope = self.enter();
        let cancellation = self.cancellation();
        check_operation(self, &cancellation)?;
        let host = presentation(self)?;
        let data = capture_figure(self, host.as_ref(), receiver, &cancellation)?;
        admit_frame(data.properties.scene_lease())?;
        Ok(data.snapshot)
    }

    /// Begin the edit lifetime of a host-owned Property Inspector on an exact
    /// attached Figure. Successful reopening revokes the previous panel.
    /// Failure leaves that panel unchanged. The caller owns opening the UI.
    pub fn open_figure_inspector(
        &self,
        receiver: &GraphicsReceiverRef,
    ) -> BuiltinResult<(SelectedFigureInspector, SelectedFigureInspection)> {
        let _scope = self.enter();
        let cancellation = self.cancellation();
        let previous = self.figure_inspector_panel();
        check_operation(self, &cancellation)?;
        let host = presentation(self)?;
        let data = capture_figure(self, host.as_ref(), receiver, &cancellation)?;
        let inspector = self.publish_inspector_panel(
            &previous,
            host,
            Box::from(std::slice::from_ref(receiver)),
        )?;
        let receipt = inspector.receipt(data);
        Ok((inspector, receipt))
    }

    /// Begin a panel with one or more exact Figure or Axes receivers.
    /// The host must already own every selected Figure; no window is opened
    /// by this method. A single-scene selection also receives a visibility edit.
    pub fn open_graphics_inspector(
        &self,
        receivers: &[GraphicsReceiverRef],
    ) -> BuiltinResult<(SelectedGraphicsInspector, SelectedGraphicsInspection)> {
        let _scope = self.enter();
        let cancellation = self.cancellation();
        let previous = self.figure_inspector_panel();
        check_operation(self, &cancellation)?;
        let host = presentation(self)?;
        let captured = selection::capture(self, host.as_ref(), receivers, &cancellation)?;
        captured.ensure_current()?;
        let inspector = self.publish_inspector_panel(&previous, host, captured.receivers())?;
        let snapshot = inspector.group_receipt(captured);
        Ok((inspector, snapshot))
    }

    fn publish_inspector_panel(
        &self,
        previous: &LocalWeak<()>,
        host: &Rc<dyn RuntimeGraphicsPresentationService>,
        receivers: Box<[GraphicsReceiverRef]>,
    ) -> BuiltinResult<SelectedGraphicsInspector> {
        let panel = Rc::new(());
        if !self.replace_figure_inspector_panel(previous, &panel) {
            return Err(inspector_error("a newer inspector already opened"));
        }
        Ok(SelectedGraphicsInspector {
            owner: InspectorOwner {
                panel: Rc::downgrade(&panel),
                session: self.session_lease(),
                host: Rc::downgrade(host),
            },
            _panel: panel,
            receivers,
            selection: Rc::new(()),
        })
    }
}

impl InspectorOwner {
    fn check<'a>(
        &self,
        runtime: &'a RuntimeContext,
        cancellation: &CancellationToken,
    ) -> BuiltinResult<&'a Rc<dyn RuntimeGraphicsPresentationService>> {
        check_operation(runtime, cancellation)?;
        let host = presentation(runtime)?;
        if self.panel.strong_count() == 0
            || !self.panel.ptr_eq(&runtime.figure_inspector_panel())
            || !self.session.ptr_eq(&runtime.session_lease())
            || !self.host.ptr_eq(&Rc::downgrade(host))
        {
            return Err(inspector_error(
                "the original inspector session, panel, or host has retired",
            ));
        }
        Ok(host)
    }

    fn check_selection<'a>(
        &self,
        runtime: &'a RuntimeContext,
        cancellation: &CancellationToken,
        selected: &LocalWeak<()>,
    ) -> BuiltinResult<&'a Rc<dyn RuntimeGraphicsPresentationService>> {
        let host = self.check(runtime, cancellation)?;
        if selected.strong_count() == 0 {
            return Err(inspector_error(
                "the original inspector selection has retired",
            ));
        }
        Ok(host)
    }
}

impl SelectedGraphicsInspector {
    /// Read the current scene of this panel's selected receiver.
    pub fn refresh(&self, runtime: &RuntimeContext) -> BuiltinResult<SelectedFigureInspection> {
        let _scope = runtime.enter();
        let cancellation = runtime.cancellation();
        let host = self.owner.check(runtime, &cancellation)?;
        let [receiver] = self.receivers.as_ref() else {
            return Err(inspector_error(
                "an edit receipt requires one selected Figure",
            ));
        };
        let data = capture_figure(runtime, host.as_ref(), receiver, &cancellation)?;
        self.owner.check(runtime, &cancellation)?;
        Ok(self.receipt(data))
    }

    /// Change this live panel to an exact Figure on its original attachment.
    /// The old edit grants retire only after the new selection is admitted.
    pub fn reselect(
        &mut self,
        runtime: &RuntimeContext,
        receiver: &GraphicsReceiverRef,
    ) -> BuiltinResult<SelectedFigureInspection> {
        let _scope = runtime.enter();
        let cancellation = runtime.cancellation();
        let host = self.owner.check(runtime, &cancellation)?;
        let data = capture_figure(runtime, host.as_ref(), receiver, &cancellation)?;
        self.owner.check(runtime, &cancellation)?;
        self.receivers = Box::from(std::slice::from_ref(receiver));
        self.selection = Rc::new(());
        Ok(self.receipt(data))
    }

    /// Refresh common display fields for every subject of this panel.
    pub fn refresh_objects(
        &self,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<SelectedGraphicsInspection> {
        let _scope = runtime.enter();
        let cancellation = runtime.cancellation();
        let host = self.owner.check(runtime, &cancellation)?;
        let captured = selection::capture(runtime, host.as_ref(), &self.receivers, &cancellation)?;
        self.owner.check(runtime, &cancellation)?;
        captured.ensure_current()?;
        Ok(self.group_receipt(captured))
    }

    /// Replace this panel's selection only when every object is admitted.
    /// Success revokes all old edit receipts, even if their Figure is
    /// still among the selected objects and its scene did not change.
    pub fn reselect_objects(
        &mut self,
        runtime: &RuntimeContext,
        receivers: &[GraphicsReceiverRef],
    ) -> BuiltinResult<SelectedGraphicsInspection> {
        let _scope = runtime.enter();
        let cancellation = runtime.cancellation();
        let host = self.owner.check(runtime, &cancellation)?;
        let captured = selection::capture(runtime, host.as_ref(), receivers, &cancellation)?;
        self.owner.check(runtime, &cancellation)?;
        captured.ensure_current()?;
        self.receivers = captured.receivers();
        self.selection = Rc::new(());
        Ok(self.group_receipt(captured))
    }

    /// Release this panel's edit authority. Dropping it does the same thing.
    /// The host performs the actual UI close; the Figure is unaffected.
    pub fn close(self) {
        drop(self);
    }

    fn receipt(&self, data: InspectionData) -> SelectedFigureInspection {
        SelectedFigureInspection {
            owner: self.owner.clone(),
            selected: Rc::downgrade(&self.selection),
            data,
        }
    }

    fn group_receipt(&self, captured: selection::CapturedSelection) -> SelectedGraphicsInspection {
        captured.into_receipt(self.owner.clone(), Rc::downgrade(&self.selection))
    }
}

fn capture_figure(
    runtime: &RuntimeContext,
    host: &dyn RuntimeGraphicsPresentationService,
    receiver: &GraphicsReceiverRef,
    cancellation: &CancellationToken,
) -> BuiltinResult<InspectionData> {
    if !matches!(receiver.kind(), GraphicsReceiverKind::Figure { .. }) {
        return Err(inspector_error(
            "selected inspection requires a Figure receiver",
        ));
    }
    let (properties, scene) = capture_scene(runtime, host, receiver, cancellation)?;
    let figure = scene.figure();
    Ok(InspectionData {
        properties,
        snapshot: FigureInspectorSnapshot {
            name: figure_read::name(figure).to_owned(),
            number_title: figure.number_title,
            visible: figure.visible,
        },
    })
}

fn capture_scene(
    runtime: &RuntimeContext,
    host: &dyn RuntimeGraphicsPresentationService,
    receiver: &GraphicsReceiverRef,
    cancellation: &CancellationToken,
) -> BuiltinResult<(GraphicsPropertySelection, RuntimeGraphicsScene)> {
    let properties = GraphicsPropertySelection::capture(receiver.clone())
        .map_err(|error| map_figure_error(INSPECT, error))?;
    let snapshot = properties
        .scene_snapshot_entry()
        .map_err(|error| map_figure_error(INSPECT, error))?;
    let scene = RuntimeGraphicsScene {
        receiver: properties.figure_receiver().clone(),
        snapshot,
    };
    host.admit_property_inspection(&scene.proposal()?)?;
    check_operation(runtime, cancellation)?;
    properties
        .ensure_current()
        .map_err(|error| map_figure_error(INSPECT, error))?;
    Ok((properties, scene))
}

impl SelectedFigureInspection {
    pub fn name(&self) -> &str {
        &self.data.snapshot.name
    }

    pub fn number_title(&self) -> bool {
        self.data.snapshot.number_title
    }

    pub fn visible(&self) -> bool {
        self.data.snapshot.visible
    }

    /// Apply one choice against the exact scene that supplied the displayed
    /// fields. Closing or reselecting the panel before the write revokes this
    /// edit. Once the model write commits, its presentation can finish even
    /// if the panel closes. Capture a new view after any presentation error.
    pub fn apply(
        self,
        runtime: &RuntimeContext,
        edit: FigureInspectorEdit,
    ) -> impl Future<Output = BuiltinResult<()>> + '_ {
        let cancellation = runtime.cancellation();
        runtime.scope(async move {
            let Self {
                owner,
                selected,
                data,
            } = self;
            let check = || owner.check_selection(runtime, &cancellation, &selected);
            let presenter = check()?;
            data.properties
                .ensure_current()
                .map_err(|error| map_figure_error(INSPECT, error))?;
            let (property, value) = match edit {
                FigureInspectorEdit::Name(name) => ("Name", Value::string(name)),
                FigureInspectorEdit::NumberTitle(value) => ("NumberTitle", Value::Bool(value)),
                FigureInspectorEdit::Visible(value) => ("Visible", Value::Bool(value)),
            };
            let args = [Value::string(property), value];
            receiver::set_selected_figure_properties(
                runtime,
                Some(presenter.as_ref()),
                data.properties,
                crate::call::FunctionArgumentView::from_slice(&args),
                INSPECT,
                |proposal| {
                    check()?;
                    presenter.admit_property_inspection(proposal)?;
                    check().map(|_| ())
                },
            )
            .await
        })
    }
}

fn presentation(
    runtime: &RuntimeContext,
) -> BuiltinResult<&Rc<dyn RuntimeGraphicsPresentationService>> {
    runtime
        .service_ports()
        .require_graphics_presentation(INSPECT)
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)
}

fn check_operation(
    runtime: &RuntimeContext,
    cancellation: &CancellationToken,
) -> BuiltinResult<()> {
    let check_cancellation = || {
        if cancellation.is_cancelled() || !cancellation.same_generation(&runtime.cancellation()) {
            return Err(crate::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(Some(runtime)));
        }
        Ok(())
    };
    check_cancellation()?;
    if let Some(host) = runtime.service_ports().host() {
        host.check_execution()?;
    }
    check_cancellation()?;
    crate::context::host_allocation::require_unbounded_workspace(
        Some(runtime),
        INSPECT,
        "Figure inspection metadata requires unrestricted workspace",
    )
}

fn inspector_error(message: &'static str) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin(INSPECT)
        .with_identifier("RunMat:inspect:SelectionUnavailable")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
