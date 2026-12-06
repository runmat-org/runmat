//! Focus and edit receipts issued only by an acknowledged canvas presentation.

use super::{AppFrameGeometry, AppGeometrySurface, Frame, InputIdentity};
use crate::plots::app_control::{AppEditorInputMode, MAX_APP_CONTROLS_PER_FIGURE};
use runmat_value::{
    GraphicsAppEditorChange, GraphicsAppEditorCommit, GraphicsReceiverKind, GraphicsReceiverRef,
    GraphicsSceneLease,
};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

const FOCUSED: u8 = 0;
const COMMIT_PROPOSED: u8 = 1;
const COMMIT_DISPATCHED: u8 = 2;
const RETIRED: u8 = 3;

#[derive(Debug)]
pub(super) struct EditorIdentity {
    control: GraphicsReceiverRef,
    input_mode: AppEditorInputMode,
    state: AtomicU8,
    bounds: [f32; 4],
    binding: Mutex<EditorBinding>,
}

#[derive(Debug)]
pub(super) struct EditorRegion {
    control: GraphicsReceiverRef,
    bounds: [f32; 4],
    input_mode: AppEditorInputMode,
}

#[derive(Debug)]
struct EditorBinding {
    scene: GraphicsSceneLease,
    input: Arc<InputIdentity>,
}

impl EditorIdentity {
    pub(super) fn control(&self) -> &GraphicsReceiverRef {
        &self.control
    }

    pub(super) fn retire(&self) {
        self.state.store(RETIRED, Ordering::Release);
    }

    pub(super) fn is_open(&self) -> bool {
        self.state.load(Ordering::Acquire) == FOCUSED
    }

    pub(super) fn bounds(&self) -> [f32; 4] {
        self.bounds
    }

    pub(super) fn acknowledge(&self, scene: &GraphicsSceneLease, input: &Arc<InputIdentity>) {
        let mut binding = self.binding.lock().expect("editor focus poisoned");
        binding.scene = scene.clone();
        binding.input = input.clone();
    }

    fn retire_open_focus(&self) {
        let _ = self
            .state
            .compare_exchange(FOCUSED, RETIRED, Ordering::AcqRel, Ordering::Acquire);
    }
}

impl AppFrameGeometry {
    /// Record a renderer's enabled, nonclipped exact editor receiver. This
    /// observation cannot issue focus until the canvas presents the frame.
    pub fn record_editor(&mut self, control: GraphicsReceiverRef, clipped: [f32; 4]) -> bool {
        self.record_editor_with_mode(control, clipped, AppEditorInputMode::SingleLine)
    }

    pub fn record_editor_with_mode(
        &mut self,
        control: GraphicsReceiverRef,
        clipped: [f32; 4],
        input_mode: AppEditorInputMode,
    ) -> bool {
        let GraphicsReceiverKind::AppControl { slot, .. } = control.kind() else {
            return false;
        };
        if (slot as usize) >= MAX_APP_CONTROLS_PER_FIGURE
            || !clipped.iter().all(|point| point.is_finite())
            || clipped[2] <= clipped[0]
            || clipped[3] <= clipped[1]
            || self
                .editors
                .iter()
                .any(|previous| match previous.control.kind() {
                    GraphicsReceiverKind::AppControl { slot: prior, .. } => prior == slot,
                    _ => unreachable!("only app controls can be recorded"),
                })
        {
            return false;
        }
        self.editors.push(EditorRegion {
            control,
            bounds: clipped,
            input_mode,
        });
        true
    }

    /// Only the actual selected editor painter can upgrade an occupied
    /// control region to a secondary target. The physical hit retains the
    /// exact recorded editor lease through subsequent frames.
    #[cfg(any(feature = "egui-overlay", test))]
    pub(crate) fn record_secondary_editor(&mut self, slot: u32, bounds: [f32; 4]) -> bool {
        let Some(region) = self.editors.iter().find(|region| {
            region.bounds == bounds
                && matches!(region.control.kind(), GraphicsReceiverKind::AppControl { slot: issued, .. } if issued == slot)
        }) else {
            return false;
        };
        self.secondary.push(
            bounds,
            Some(super::SecondaryTarget::AppEditor(region.control.clone())),
        );
        true
    }

    /// The native TextEdit supplies focus from the widget that actually
    /// handled input, on the CLI windows and on a selected surface.
    #[cfg(all(
        feature = "egui-overlay",
        any(all(feature = "gui", not(target_arch = "wasm32")), runmat_plot_surface)
    ))]
    pub(crate) fn record_secondary_editor_focus(
        &mut self,
        control: &GraphicsReceiverRef,
        bounds: [f32; 4],
    ) {
        if !self
            .editor_region(control)
            .is_some_and(|editor| editor.bounds == bounds)
        {
            return;
        }
        let [left, top, right, bottom] = bounds;
        self.secondary.record_focus(
            [(left + right) * 0.5, (top + bottom) * 0.5],
            super::SecondaryTarget::AppEditor(control.clone()),
        );
    }

    pub(super) fn matches_editor(&self, editor: &EditorIdentity) -> bool {
        self.editor_region(editor.control()).is_some_and(|region| {
            region.bounds == editor.bounds() && region.input_mode == editor.input_mode
        })
    }

    fn editor_region(&self, control: &GraphicsReceiverRef) -> Option<&EditorRegion> {
        self.editors
            .iter()
            .find(|region| region.control.shares_lease(control))
    }
}

impl AppGeometrySurface {
    pub fn owns_editor_focus(&self, focus: &AppEditorFocus) -> bool {
        let frame = self.0 .0.lock().expect("app geometry surface poisoned");
        frame.as_ref().is_some_and(|frame| {
            focus.is_bound_to(&frame.input, &frame.scene)
                && frame
                    .editor
                    .as_ref()
                    .is_some_and(|editor| Arc::ptr_eq(editor, &focus.editor))
                && frame
                    .presented
                    .as_ref()
                    .is_some_and(|geometry| geometry.matches_editor(&focus.editor))
        })
    }

    /// A host can target only an editable region of the exact acknowledged
    /// canvas. Regions are in paint order; the final matching field wins.
    pub fn focus_editor_at(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        point: [f32; 2],
    ) -> Option<(AppEditorFocus, [f32; 4])> {
        if !point.iter().all(|coordinate| coordinate.is_finite()) {
            return None;
        }
        let mut frame = self.0 .0.lock().expect("app geometry surface poisoned");
        let frame = frame.as_mut()?;
        if !frame.figure.shares_lease(figure) || !frame.scene.shares_lease(scene) {
            return None;
        }
        let geometry = frame.presented.as_ref()?;
        let contains = |rect: &[f32; 4]| {
            (rect[0]..rect[2]).contains(&point[0]) && (rect[1]..rect[3]).contains(&point[1])
        };
        let (slot, _) = geometry
            .input_regions
            .iter()
            .rev()
            .find(|(_, rect)| contains(rect))?;
        let region = geometry.editors.iter().find(|region| {
            contains(&region.bounds)
                && matches!(region.control.kind(), GraphicsReceiverKind::AppControl {
                figure: parent, slot: owner,
            } if parent == scene.figure() && owner == *slot)
        })?;
        let (control, bounds, mode) = (region.control.clone(), region.bounds, region.input_mode);
        Some((grant_focus(frame, &control, bounds, mode), bounds))
    }

    /// A real host starts focus only after its editor and selected scene
    /// were presented together. Numeric slots or reused receivers fail.
    pub fn focus_editor(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        control: &GraphicsReceiverRef,
    ) -> Option<AppEditorFocus> {
        let GraphicsReceiverKind::AppControl { figure: parent, .. } = control.kind() else {
            return None;
        };
        let mut frame = self.0 .0.lock().expect("app geometry surface poisoned");
        let current = frame.as_mut()?;
        if parent != scene.figure()
            || !current.figure.shares_lease(figure)
            || !current.scene.shares_lease(scene)
        {
            return None;
        }
        let region = current.presented.as_ref()?.editor_region(control)?;
        let (bounds, mode) = (region.bounds, region.input_mode);
        Some(grant_focus(current, control, bounds, mode))
    }
}

fn grant_focus(
    current: &mut Frame,
    control: &GraphicsReceiverRef,
    bounds: [f32; 4],
    input_mode: AppEditorInputMode,
) -> AppEditorFocus {
    let editor = Arc::new(EditorIdentity {
        control: control.clone(),
        input_mode,
        state: AtomicU8::new(FOCUSED),
        bounds,
        binding: Mutex::new(EditorBinding {
            scene: current.scene.clone(),
            input: current.input.clone(),
        }),
    });
    if let Some(previous) = current.editor.replace(editor.clone()) {
        // A Blur/Enter already handed to the queue may finish for the
        // same selected scene; a still-open draft cannot follow focus.
        previous.retire_open_focus();
    }
    AppEditorFocus {
        editor,
        figure: current.figure.clone(),
    }
}

/// One host-owned focus session. Drop/Escape retires open drafts; Enter or
/// blur consumes focus and issues exactly one commit request.
#[must_use]
pub struct AppEditorFocus {
    editor: Arc<EditorIdentity>,
    figure: GraphicsReceiverRef,
}

impl AppEditorFocus {
    pub fn figure(&self) -> &GraphicsReceiverRef {
        &self.figure
    }

    pub fn scene(&self) -> GraphicsSceneLease {
        self.editor
            .binding
            .lock()
            .expect("editor focus poisoned")
            .scene
            .clone()
    }

    pub fn control(&self) -> &GraphicsReceiverRef {
        self.editor.control()
    }

    pub fn input_mode(&self) -> AppEditorInputMode {
        self.editor.input_mode
    }

    pub fn draft(&self, text: &str) -> Option<AppEditorEvent> {
        let binding = self.editor.binding.lock().expect("editor focus poisoned");
        if !self.input_mode().accepts_text(text) || !self.is_live_in(&binding) {
            return None;
        }
        Some(self.event(
            &binding,
            GraphicsAppEditorChange::Draft(Arc::from(text)),
            false,
        ))
    }

    pub fn commit(self, text: &str, reason: GraphicsAppEditorCommit) -> Option<AppEditorEvent> {
        let binding = self.editor.binding.lock().expect("editor focus poisoned");
        if !self.input_mode().accepts_text(text) || !self.is_live_in(&binding) {
            return None;
        }
        self.editor
            .state
            .compare_exchange(
                FOCUSED,
                COMMIT_PROPOSED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .ok()?;
        Some(self.event(
            &binding,
            GraphicsAppEditorChange::Commit {
                text: Arc::from(text),
                reason,
            },
            true,
        ))
    }

    pub fn cancel(self) {
        self.editor.retire_open_focus();
    }

    pub fn live(&self) -> bool {
        self.is_live_in(&self.editor.binding.lock().expect("editor focus poisoned"))
    }

    /// Capture the open focus for a contextual action without authoring text.
    pub fn open_receipt(&self) -> Option<AppEditorReceipt> {
        let binding = self.editor.binding.lock().expect("editor focus poisoned");
        self.is_live_in(&binding)
            .then(|| self.receipt(&binding, false))
    }

    #[cfg(any(feature = "gui", runmat_plot_surface))]
    pub(crate) fn retains_draft_in(&self, bounds: [f32; 4]) -> bool {
        self.editor.is_open() && self.editor.bounds() == bounds
    }

    fn is_live_in(&self, binding: &EditorBinding) -> bool {
        binding.input.live.load(Ordering::Acquire) && self.editor.is_open()
    }

    fn is_bound_to(&self, input: &Arc<InputIdentity>, scene: &GraphicsSceneLease) -> bool {
        let binding = self.editor.binding.lock().expect("editor focus poisoned");
        self.is_live_in(&binding)
            && Arc::ptr_eq(&binding.input, input)
            && binding.scene.shares_lease(scene)
    }

    fn event(
        &self,
        binding: &EditorBinding,
        change: GraphicsAppEditorChange,
        commit: bool,
    ) -> AppEditorEvent {
        AppEditorEvent {
            receipt: self.receipt(binding, commit),
            change,
        }
    }

    fn receipt(&self, binding: &EditorBinding, commit: bool) -> AppEditorReceipt {
        AppEditorReceipt {
            editor: self.editor.clone(),
            figure: self.figure.clone(),
            scene: binding.scene.clone(),
            input: binding.input.clone(),
            commit,
        }
    }
}

impl Drop for AppEditorFocus {
    fn drop(&mut self) {
        self.editor.retire_open_focus();
    }
}

/// A bounded text event coupled to the exact canvas and focused receiver.
/// It is deliberately non-cloneable; a host cannot duplicate an Enter/Blur.
#[must_use]
#[derive(Debug)]
pub struct AppEditorEvent {
    receipt: AppEditorReceipt,
    change: GraphicsAppEditorChange,
}

impl AppEditorEvent {
    pub fn receipt(&self) -> &AppEditorReceipt {
        &self.receipt
    }

    pub fn change(&self) -> &GraphicsAppEditorChange {
        &self.change
    }
}

/// Opaque canvas/focus proof. Receiver and scene identities are compared
/// again by the selected queue; this object supplies no selection on its own.
#[derive(Clone, Debug)]
pub struct AppEditorReceipt {
    editor: Arc<EditorIdentity>,
    figure: GraphicsReceiverRef,
    scene: GraphicsSceneLease,
    input: Arc<InputIdentity>,
    commit: bool,
}

impl AppEditorReceipt {
    #[cfg(all(
        feature = "egui-overlay",
        any(test, runmat_plot_surface)
    ))]
    pub(super) fn open_focus_center(&self, frame: &Frame) -> Option<[f32; 2]> {
        let editor = frame.editor.as_ref()?;
        if !self.owns_open_focus(&frame.figure, &frame.scene, &frame.input, editor)
            || !self.editor_remained_in(frame)
        {
            return None;
        }
        let [left, top, right, bottom] = editor.bounds();
        Some([left * 0.5 + right * 0.5, top * 0.5 + bottom * 0.5])
    }

    /// At mounting time the scene/input may have succeeded the original.
    /// Only a presented frame that actually retained this editor can admit it.
    #[cfg(feature = "egui-overlay")]
    pub(super) fn editor_remained_in(&self, frame: &Frame) -> bool {
        !self.commit
            && self.figure.shares_lease(&frame.figure)
            && frame
                .editor
                .as_ref()
                .is_some_and(|editor| Arc::ptr_eq(editor, &self.editor) && editor.is_open())
            && frame
                .presented
                .as_ref()
                .is_some_and(|geometry| geometry.matches_editor(&self.editor))
    }

    pub(super) fn owns_open_focus(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        input: &Arc<InputIdentity>,
        editor: &Arc<EditorIdentity>,
    ) -> bool {
        !self.commit
            && self.is_admissible()
            && self.figure.shares_lease(figure)
            && self.scene.shares_lease(scene)
            && Arc::ptr_eq(&self.input, input)
            && Arc::ptr_eq(&self.editor, editor)
    }

    pub fn figure(&self) -> &GraphicsReceiverRef {
        &self.figure
    }

    pub fn scene(&self) -> &GraphicsSceneLease {
        &self.scene
    }

    pub fn control(&self) -> &GraphicsReceiverRef {
        self.editor.control()
    }

    pub fn is_admissible(&self) -> bool {
        let expected = if self.commit {
            COMMIT_PROPOSED
        } else {
            FOCUSED
        };
        self.input.live.load(Ordering::Acquire)
            && self.editor.state.load(Ordering::Acquire) == expected
    }

    /// A draft already in the ordered queue can finish ahead of a commit.
    pub fn is_live(&self) -> bool {
        self.input.live.load(Ordering::Acquire)
            && match self.editor.state.load(Ordering::Acquire) {
                FOCUSED => !self.commit,
                COMMIT_PROPOSED => true,
                _ => false,
            }
    }

    /// The sender's post-enqueue check must not reject its own commit if
    /// the selected lane already consumed the terminal focus receipt.
    pub fn is_queued_or_dispatching(&self) -> bool {
        self.input.live.load(Ordering::Acquire)
            && match self.editor.state.load(Ordering::Acquire) {
                FOCUSED => !self.commit,
                COMMIT_PROPOSED => true,
                COMMIT_DISPATCHED => self.commit,
                _ => false,
            }
    }

    /// Terminal dispatch excludes drafts that raced the commit onto the
    /// queue. This consumes transport authority, not application state.
    #[must_use]
    pub fn begin_dispatch(&self) -> bool {
        if !self.is_live() {
            return false;
        }
        !self.commit
            || self
                .editor
                .state
                .compare_exchange(
                    COMMIT_PROPOSED,
                    COMMIT_DISPATCHED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
    }
}
