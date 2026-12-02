//! Runtime-only layout samples from a presented app viewport.

#[cfg(any(feature = "egui-overlay", test))]
use super::app_control::MAX_APP_CONTROLS_PER_FIGURE;
#[cfg(feature = "egui-overlay")]
use super::app_grid::{GridScrollCommand, GridScrollProjection};
use runmat_value::GraphicsAppControlChoice;
#[cfg(feature = "egui-overlay")]
use runmat_value::GraphicsGridChild;
use runmat_value::{
    ContextInteractionCoordinates, GraphicsReceiverKind, GraphicsReceiverRef, GraphicsSceneLease,
};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex, Weak,
};

#[path = "app_geometry/secondary.rs"]
mod secondary;
use secondary::ContextPopupIdentity;
#[cfg(feature = "egui-overlay")]
pub(crate) use secondary::ContextTableLayout;
#[cfg(any(feature = "egui-overlay", test))]
use secondary::Hit as SecondaryHit;
use secondary::PopupVisibility;
#[cfg(any(feature = "egui-overlay", test))]
pub(crate) use secondary::SecondaryContact;
#[cfg(target_arch = "wasm32")]
pub use secondary::{ContextLinePickingHandle, ContextLinePickingResult};
pub use secondary::{
    ContextMenuPosition, ContextPopup, ContextPopupAnchor, ContextPopupAttachment,
    ContextPopupClosure, ContextPopupOpening, ContextPopupOpeningHandle, ContextPopupOpeningVeto,
    ContextPopupPresentation, ContextPopupProjection, ContextPopupReadback, ContextPopupRequest,
    ContextPopupResolver, ContextPopupSource, PresentedContextTrigger, ProgrammaticContextPopup,
    ProgrammaticPopupReceipt, ProgrammaticPopupResolution, ScopedContextPopupResolver,
    SecondaryTarget,
};
#[cfg(all(
    feature = "egui-overlay",
    any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "web", target_arch = "wasm32")
    )
))]
pub(crate) use secondary::{LineContactCamera, PendingLineContext};
#[cfg(any(feature = "egui-overlay", test))]
pub(crate) use secondary::{SecondaryContacts, SecondaryMap};
#[path = "app_geometry/editor.rs"]
mod editor;
use editor::EditorIdentity;
pub use editor::{AppEditorEvent, AppEditorFocus, AppEditorReceipt};

/// Parent-relative logical pixels: left, bottom, width, height.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AppControlGeometry {
    pub position: [f64; 4],
    pub inner_position: Option<[f64; 4]>,
}

/// The axes and the exact parent used by the same layout pass, in logical
/// pixels. The parent sizes, rather than the Figure size, normalize readback.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridAxesGeometry {
    pub position: [f64; 4],
    pub inner_position: [f64; 4],
    pub parent_size: [f64; 2],
}

/// A renderer's bounded observation, without presentation authority.
#[derive(Debug, Default)]
pub struct AppFrameGeometry {
    layout: LayoutReadback,
    #[cfg(feature = "egui-overlay")]
    axes_grid_cells: Vec<GridAxesCell>,
    input_regions: Vec<(u32, [f32; 4])>,
    /// An open pop-up menu's item list, outside its control's own region.
    #[cfg(any(feature = "egui-overlay", test))]
    input_extensions: Vec<(u32, [f32; 4])>,
    /// What each slider, list box or pop-up gesture chose in this frame.
    choices: Vec<(u32, GraphicsAppControlChoice)>,
    editors: Vec<editor::EditorRegion>,
    painted_menu_bar: Option<MenuBarObservation>,
    painted_context_popup: Option<ContextPopupObservation>,
    context_leaf: Option<u32>,
    #[cfg(any(feature = "egui-overlay", test))]
    pub(crate) secondary: SecondaryMap,
    #[cfg(any(feature = "egui-overlay", test))]
    pub(crate) secondary_contacts: SecondaryContacts,
    #[cfg(any(feature = "egui-overlay", test))]
    pub(crate) request_focused_context: bool,
    /// Where a primary button went down in this frame's input, if it did.
    #[cfg(feature = "egui-overlay")]
    pub(crate) primary_press: Option<[f32; 2]>,
    /// Each painted 2-D Axes' plot box and the data limits it shows, so a
    /// press maps to the data point under it.
    #[cfg(feature = "egui-overlay")]
    pub(crate) axes_data_frames: Vec<(usize, AxesDataFrame)>,
}

/// A painted 2-D plot box (logical pixels, top-left origin) and the data
/// limits drawn across it. Reversed limits read reversed; log axes map by
/// the logarithm, as the ticks do.
#[cfg(feature = "egui-overlay")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AxesDataFrame {
    pub(crate) plot: [f32; 4],
    pub(crate) x: [f64; 2],
    pub(crate) y: [f64; 2],
    pub(crate) log: [bool; 2],
}

#[cfg(feature = "egui-overlay")]
impl AxesDataFrame {
    /// The data point under `point`, or None when the box or limits are
    /// degenerate.
    pub(crate) fn data_point(&self, point: [f32; 2]) -> Option<[f64; 2]> {
        let [left, top, right, bottom] = self.plot.map(f64::from);
        if right - left <= 0.0 || bottom - top <= 0.0 {
            return None;
        }
        let u = (f64::from(point[0]) - left) / (right - left);
        let v = (bottom - f64::from(point[1])) / (bottom - top);
        let along = |fraction: f64, [lo, hi]: [f64; 2], log: bool| -> Option<f64> {
            let value = if log {
                if lo <= 0.0 || hi <= 0.0 {
                    return None;
                }
                10f64.powf(lo.log10() + fraction * (hi.log10() - lo.log10()))
            } else {
                lo + fraction * (hi - lo)
            };
            value.is_finite().then_some(value)
        };
        Some([
            along(u, self.x, self.log[0])?,
            along(v, self.y, self.log[1])?,
        ])
    }
}

/// Layout of the last acknowledged pixels, independent of input admission.
#[derive(Debug, Default)]
struct LayoutReadback {
    measured: Vec<(u32, AppControlGeometry)>,
    table_positions: Vec<(u32, [f64; 4])>,
    axes_positions: Vec<(usize, GridAxesGeometry)>,
    #[cfg(feature = "egui-overlay")]
    grid_scroll: Vec<GridScrollObservation>,
    #[cfg(feature = "egui-overlay")]
    visible_grid_axes: u128,
    /// The full Figure viewport in logical pixels. A routine redraw carries
    /// it, so a Position read after a window resize sees the new size.
    figure_viewport: Option<[f32; 4]>,
}

#[cfg(feature = "egui-overlay")]
const _: () = assert!(super::app_control::MAX_APP_GRID_CHILDREN <= u128::BITS as usize);

impl LayoutReadback {
    fn get(&self, slot: u32) -> Option<AppControlGeometry> {
        self.measured
            .iter()
            .find_map(|&(owner, geometry)| (owner == slot).then_some(geometry))
    }

    fn axes_geometry(&self, index: usize) -> Option<GridAxesGeometry> {
        self.axes_positions
            .iter()
            .find_map(|&(owner, geometry)| (owner == index).then_some(geometry))
    }

    fn table_position(&self, id: u32) -> Option<[f64; 4]> {
        self.table_positions
            .iter()
            .find_map(|&(owner, position)| (owner == id).then_some(position))
    }

    #[cfg(feature = "egui-overlay")]
    fn grid_scroll(&self, slot: u32) -> Option<&GridScrollObservation> {
        self.grid_scroll.iter().find(|painted| painted.slot == slot)
    }

    #[cfg(feature = "egui-overlay")]
    fn grid_axes_in_view(&self, index: usize) -> bool {
        index < super::app_control::MAX_APP_GRID_CHILDREN
            && self.visible_grid_axes & (1 << index) != 0
    }
}

#[cfg(feature = "egui-overlay")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GridAxesCell {
    pub(crate) index: usize,
    pub(crate) outer: egui::Rect,
    pub(crate) clip: egui::Rect,
    pub(crate) parent: egui::Rect,
    pub(crate) input: Option<usize>,
}

#[derive(Clone, Debug)]
struct MenuBarObservation {
    revision: GraphicsSceneLease,
    leaves: u64,
    branches: MenuBranches,
    accelerator: Option<(char, u32)>,
    mnemonic: Option<SelectedMenuMnemonic>,
}

#[derive(Clone, Debug)]
struct ContextPopupObservation {
    identity: ContextPopupIdentity,
    leaves: u64,
    branches: MenuBranches,
}

/// A key has already selected an exact previously painted row, but its
/// action is not issued until the corresponding frame has really presented.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct SelectedMenuMnemonic {
    pub(crate) key: char,
    pub(crate) slot: u32,
    pub(crate) branch: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MenuBranches {
    pub(crate) painted: u64,
    pub(crate) opened: u64,
    pub(crate) pointer_engaged: u64,
}

impl AppFrameGeometry {
    #[cfg(feature = "egui-overlay")]
    pub(crate) fn record_grid_scroll(
        &mut self,
        slot: u32,
        projection: GridScrollProjection,
        parent: Option<u32>,
    ) {
        if self.layout.grid_scroll.len() < MAX_APP_CONTROLS_PER_FIGURE {
            self.layout.grid_scroll.push(GridScrollObservation {
                slot,
                projection,
                parent,
            });
        }
    }

    #[cfg(feature = "egui-overlay")]
    fn grid_scroll(&self, slot: u32) -> Option<&GridScrollObservation> {
        self.layout.grid_scroll(slot)
    }

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn record_grid_axes_cell(&mut self, cell: GridAxesCell) {
        if cell.index < super::app_control::MAX_APP_GRID_CHILDREN {
            self.layout.visible_grid_axes |= 1 << cell.index;
        }
        self.axes_grid_cells.push(cell);
    }

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn grid_axes_cells(&self) -> &[GridAxesCell] {
        &self.axes_grid_cells
    }

    #[cfg(any(feature = "egui-overlay", test))]
    pub(crate) fn record_axes_geometry(&mut self, index: usize, geometry: GridAxesGeometry) {
        self.layout.axes_positions.push((index, geometry));
    }

    pub fn axes_geometry(&self, index: usize) -> Option<GridAxesGeometry> {
        self.layout.axes_geometry(index)
    }
    #[cfg(feature = "egui-overlay")]
    pub(crate) fn record_table_position(&mut self, id: u32, position: [f64; 4]) {
        if self.layout.table_positions.len() < super::figure::UiTablePresentation::MAX_COMPONENTS
            && position.into_iter().all(f64::is_finite)
            && position[2] > 0.0
            && position[3] > 0.0
        {
            self.layout.table_positions.push((id, position));
        }
    }

    /// A measured Table position, separate from the app-control slot map.
    pub fn table_position(&self, id: u32) -> Option<[f64; 4]> {
        self.layout.table_position(id)
    }

    /// A presenter records the full Figure viewport in logical pixels,
    /// independently of the plotting area beneath toolbars or menu bars.
    #[doc(hidden)]
    pub fn record_figure_viewport(&mut self, rect: [f32; 4]) {
        let [left, top, right, bottom] = rect;
        self.layout.figure_viewport =
            (rect.into_iter().all(f32::is_finite) && left < right && top < bottom).then_some(rect);
    }

    #[cfg(any(feature = "egui-overlay", test))]
    pub(crate) fn record_menu_bar(
        &mut self,
        revision: &GraphicsSceneLease,
        leaves: u64,
        branches: MenuBranches,
    ) {
        self.painted_menu_bar = Some(MenuBarObservation {
            revision: revision.clone(),
            leaves,
            branches,
            accelerator: None,
            mnemonic: None,
        });
    }

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn record_menu_mnemonic(&mut self, mnemonic: Option<SelectedMenuMnemonic>) {
        if let Some(painted) = self.painted_menu_bar.as_mut() {
            painted.mnemonic = mnemonic;
        }
    }

    #[cfg(any(feature = "egui-overlay", test))]
    pub(crate) fn record_menu_accelerator(
        &mut self,
        bar: &super::menu_bar::MenuBarFrame,
        key: char,
    ) {
        if let Some(painted) = self
            .painted_menu_bar
            .as_mut()
            .filter(|painted| painted.revision.shares_lease(bar.revision()))
        {
            painted.accelerator = bar.active_accelerator(key).map(|slot| (key, slot));
        }
    }

    #[cfg(any(feature = "egui-overlay", test))]
    pub(crate) fn record_context_popup(
        &mut self,
        popup: &ContextPopup,
        leaves: u64,
        selected: Option<u32>,
        branches: MenuBranches,
    ) {
        self.painted_context_popup = Some(ContextPopupObservation {
            identity: popup.identity().clone(),
            leaves,
            branches,
        });
        self.context_leaf = selected;
    }

    #[cfg(any(feature = "egui-overlay", test))]
    pub(crate) fn record(&mut self, slot: u32, geometry: AppControlGeometry) {
        let valid =
            |rect: [f64; 4]| rect.iter().all(|x| x.is_finite()) && rect[2] >= 0.0 && rect[3] >= 0.0;
        if (slot as usize) < MAX_APP_CONTROLS_PER_FIGURE
            && valid(geometry.position)
            && geometry.inner_position.is_none_or(valid)
            && self.get(slot).is_none()
        {
            self.layout.measured.push((slot, geometry));
        }
    }

    pub fn get(&self, slot: u32) -> Option<AppControlGeometry> {
        self.layout.get(slot)
    }

    #[cfg(any(feature = "egui-overlay", test))]
    pub(crate) fn record_input(&mut self, slot: u32, rect: [f32; 4]) {
        if (slot as usize) < MAX_APP_CONTROLS_PER_FIGURE
            && rect.iter().all(|v| v.is_finite())
            && rect[2] > rect[0]
            && rect[3] > rect[1]
            && !self.input_regions.iter().any(|&(owner, _)| owner == slot)
        {
            self.input_regions.push((slot, rect));
        }
    }

    /// Capture an open pop-up list painted outside its control's region.
    /// It never issues a gesture for a slot without an ordinary region.
    #[cfg(any(feature = "egui-overlay", test))]
    pub(crate) fn record_input_extension(&mut self, slot: u32, rect: [f32; 4]) {
        if rect.iter().all(|v| v.is_finite()) && rect[2] > rect[0] && rect[3] > rect[1] {
            self.input_extensions.push((slot, rect));
        }
    }

    /// The painter's reading of a choice gesture on this exact frame.
    #[cfg(any(feature = "egui-overlay", test))]
    pub(crate) fn record_choice(&mut self, slot: u32, choice: GraphicsAppControlChoice) {
        if !self.choices.iter().any(|&(owner, _)| owner == slot) {
            self.choices.push((slot, choice));
        }
    }

    fn choice(&self, slot: u32) -> Option<GraphicsAppControlChoice> {
        self.choices
            .iter()
            .find_map(|&(owner, choice)| (owner == slot).then_some(choice))
    }

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn input_regions(&self) -> impl Iterator<Item = [f32; 4]> + '_ {
        self.input_regions
            .iter()
            .chain(
                self.input_extensions.iter().filter(|&&(slot, _)| {
                    self.input_regions.iter().any(|&(owner, _)| owner == slot)
                }),
            )
            .map(|&(_, rect)| rect)
    }
}

/// One presentable surface. The host invalidates it on resize, scale change,
/// rebind, clear or retirement, before applying the viewport change.
#[derive(Clone, Debug, Default)]
pub struct AppGeometrySurface(Arc<SurfaceState>);

#[derive(Debug, Default)]
struct SurfaceState(Mutex<Option<Frame>>, AtomicU64);

impl Drop for SurfaceState {
    fn drop(&mut self) {
        if let Some(frame) = self.0.get_mut().expect("app geometry surface poisoned") {
            if let Some(waker) = frame.retire() {
                waker.wake();
            }
        }
    }
}

#[derive(Debug)]
struct Frame {
    attempt: Arc<()>,
    figure: GraphicsReceiverRef,
    scene: GraphicsSceneLease,
    presented: Option<AppFrameGeometry>,
    repaint_readback: Option<LayoutReadback>,
    /// The context popup the last presented frame painted. A routine redraw
    /// keeps showing it until the next frame presents, so a Visible read
    /// in between reports what is on screen.
    repaint_context_popup: Option<ContextPopupObservation>,
    #[cfg(feature = "egui-overlay")]
    grid_scroll_offsets: GridScrollOffsets,
    #[cfg(feature = "egui-overlay")]
    grid_viewports: Option<GridViewportScene>,
    #[cfg(feature = "egui-overlay")]
    queued_grid_wheel: GridWheelOffsets,
    #[cfg(feature = "egui-overlay")]
    programmatic_grid_scroll: Option<std::sync::Weak<GridScrollRequestIdentity>>,
    #[cfg(feature = "egui-overlay")]
    presented_grid_scroll: Option<std::sync::Weak<GridScrollRequestIdentity>>,
    input: Arc<InputIdentity>,
    visible_context_popup: Option<Arc<PopupVisibility>>,
    #[cfg(any(feature = "egui-overlay", test))]
    secondary_press: Option<SecondaryHit>,
    #[cfg(any(feature = "egui-overlay", test))]
    secondary_click: Option<SecondaryHit>,
    #[cfg(any(feature = "egui-overlay", test))]
    focused_context: Option<SecondaryHit>,
    editor: Option<Arc<EditorIdentity>>,
    editor_epoch: u64,
    editor_successor: Option<EditorSuccessor>,
}

/// Keeps one prepared successor live through its selected presentation.
/// Dropping the operation cannot authorize a future, unrelated paint.
#[must_use]
pub struct AppEditorSceneContinuation {
    owner: Arc<EditorSuccessorOwner>,
}

impl AppEditorSceneContinuation {
    pub fn retained_focus(&self) -> bool {
        self.owner.0.load(Ordering::Acquire)
    }
}

#[derive(Debug, Default)]
struct EditorSuccessorOwner(AtomicBool);

#[derive(Debug)]
struct EditorSuccessor {
    owner: Weak<EditorSuccessorOwner>,
    scene: GraphicsSceneLease,
    editor: Arc<EditorIdentity>,
}

impl Frame {
    fn acknowledged_layout(&self) -> Option<&LayoutReadback> {
        self.presented
            .as_ref()
            .map(|frame| &frame.layout)
            .or(self.repaint_readback.as_ref())
    }

    fn retire_context_popup(&self) -> Option<std::task::Waker> {
        self.visible_context_popup
            .as_ref()?
            .close(ContextPopupClosure::Retired)
    }

    fn retire(&self) -> Option<std::task::Waker> {
        self.input.live.store(false, Ordering::Release);
        if let Some(editor) = &self.editor {
            editor.retire();
        }
        self.retire_context_popup()
    }

    fn continues_editor_to(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
    ) -> bool {
        self.figure.shares_lease(figure)
            && self.editor_successor.as_ref().is_some_and(|successor| {
                successor.scene.shares_lease(scene)
                    && successor.owner.strong_count() != 0
                    && successor.editor.is_open()
                    && self
                        .editor
                        .as_ref()
                        .is_some_and(|editor| Arc::ptr_eq(editor, &successor.editor))
            })
    }
}

#[derive(Debug)]
struct InputIdentity {
    live: AtomicBool,
    epoch: u64,
}

impl InputIdentity {
    fn issue() -> Arc<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Arc::new(Self {
            live: AtomicBool::new(true),
            epoch: NEXT.fetch_add(1, Ordering::Relaxed),
        })
    }
}

/// A presenter can acknowledge only the frame this surface started.
#[must_use]
pub struct AppGeometryAttempt {
    id: Arc<()>,
    /// Whether the same selected scene had a presentation before this attempt.
    input_epoch: Option<u64>,
    previous_menu: Option<MenuBarObservation>,
    previous_context_popup: Option<ContextPopupObservation>,
    #[cfg(feature = "egui-overlay")]
    prior_grid_scroll: GridScrollOffsets,
    #[cfg(feature = "egui-overlay")]
    grid_viewports: Option<GridViewportScene>,
    #[cfg(feature = "egui-overlay")]
    queued_grid_wheel: GridWheelOffsets,
    #[cfg(feature = "egui-overlay")]
    requested_grid_scroll: Option<RequestedGridScroll>,
    #[cfg(feature = "egui-overlay")]
    programmatic_grid_scroll: Option<GridScrollRequest>,
    #[cfg(any(feature = "egui-overlay", test))]
    previous_secondary: Option<SecondaryMap>,
    #[cfg(any(feature = "egui-overlay", test))]
    secondary_press: Option<SecondaryHit>,
    #[cfg(feature = "gui")]
    editor_epoch: Option<u64>,
}

#[cfg(feature = "egui-overlay")]
#[derive(Clone, Copy)]
struct RequestedGridScroll {
    slot: u32,
    command: GridScrollCommand,
}

/// A selected host's live Grid and immediate parent. Neither lease is
/// inferred from a replayed Figure or from a reusable numeric slot.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct GridViewportBinding {
    grid: GraphicsReceiverRef,
    parent: GraphicsReceiverRef,
    scrollable: bool,
}

impl GridViewportBinding {
    pub fn new(grid: GraphicsReceiverRef, parent: GraphicsReceiverRef, scrollable: bool) -> Self {
        Self {
            grid,
            parent,
            scrollable,
        }
    }

    pub fn allows_scrolling(&self) -> bool {
        self.scrollable
    }
}

/// An exact Runtime has checked the component leases and their descent
/// from this Grid. Keys only route the measurement inside that same scene.
#[cfg(feature = "egui-overlay")]
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct GridViewportRead<'a> {
    pub figure: &'a GraphicsReceiverRef,
    pub scene: &'a GraphicsSceneLease,
    pub grid: &'a GraphicsReceiverRef,
    pub components: &'a [GraphicsGridChild],
}

/// Bounded, nonserializable Grid viewport bindings for one selected scene.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct GridViewportScene {
    figure: GraphicsReceiverRef,
    scene: GraphicsSceneLease,
    bindings: Arc<[GridViewportBinding]>,
}

impl GridViewportScene {
    pub fn new(
        figure: GraphicsReceiverRef,
        scene: GraphicsSceneLease,
        bindings: Vec<GridViewportBinding>,
    ) -> Option<Self> {
        let owner = scene.figure();
        if figure.kind() != (GraphicsReceiverKind::Figure { figure: owner })
            || bindings.len() > super::app_control::MAX_APP_CONTROLS_PER_FIGURE
        {
            return None;
        }
        let mut slots = [false; super::app_control::MAX_APP_CONTROLS_PER_FIGURE];
        for binding in &bindings {
            let GraphicsReceiverKind::AppControl {
                figure: grid_figure,
                slot,
            } = binding.grid.kind()
            else {
                return None;
            };
            let fresh = slots.get_mut(slot as usize)?;
            if grid_figure != owner || std::mem::replace(fresh, true) {
                return None;
            }
            match binding.parent.kind() {
                GraphicsReceiverKind::Figure { .. } if binding.parent.shares_lease(&figure) => {}
                GraphicsReceiverKind::AppControl {
                    figure,
                    slot: parent,
                } if figure == owner && parent != slot => {}
                _ => return None,
            }
        }
        Some(Self {
            figure,
            scene,
            bindings: bindings.into(),
        })
    }

    pub fn admits(&self, figure: &GraphicsReceiverRef, scene: &GraphicsSceneLease) -> bool {
        !self.bindings.is_empty()
            && self.figure.shares_lease(figure)
            && self.scene.shares_lease(scene)
    }

    #[cfg(feature = "egui-overlay")]
    fn binding(&self, slot: u32) -> Option<&GridViewportBinding> {
        self.bindings.iter().find(|binding| {
            matches!(binding.grid.kind(), GraphicsReceiverKind::AppControl { slot: painted, .. } if painted == slot)
        })
    }

    #[cfg(feature = "egui-overlay")]
    fn shares_binding(&self, old: &Self, slot: u32) -> bool {
        self.binding(slot)
            .zip(old.binding(slot))
            .is_some_and(|(new, old)| {
                new.allows_scrolling()
                    && old.allows_scrolling()
                    && new.grid.shares_lease(&old.grid)
                    && new.parent.shares_lease(&old.parent)
            })
    }
}

/// Authority for one draw on the existing measured Grid viewport.
#[cfg(feature = "egui-overlay")]
#[doc(hidden)]
#[derive(Clone)]
pub struct GridScrollRequest(Arc<GridScrollRequestIdentity>);

#[cfg(feature = "egui-overlay")]
struct GridScrollRequestIdentity {
    figure: GraphicsReceiverRef,
    scene: GraphicsSceneLease,
    grid: GraphicsReceiverRef,
    selected: RequestedGridScroll,
    queued: AtomicBool,
    still_owned: Box<dyn Fn() -> bool + Send + Sync>,
}

#[cfg(feature = "egui-overlay")]
impl std::fmt::Debug for GridScrollRequest {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GridScrollRequest")
            .field("grid", &self.0.grid)
            .field("scene", &self.0.scene)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "egui-overlay")]
impl GridScrollRequest {
    pub fn new(
        figure: GraphicsReceiverRef,
        scene: GraphicsSceneLease,
        grid: GraphicsReceiverRef,
        command: GridScrollCommand,
        still_owned: impl Fn() -> bool + Send + Sync + 'static,
    ) -> Option<Self> {
        let GraphicsReceiverKind::AppControl {
            figure: owner,
            slot,
        } = grid.kind()
        else {
            return None;
        };
        if figure.kind() != (GraphicsReceiverKind::Figure { figure: owner })
            || scene.figure() != owner
            || !command.is_valid()
        {
            return None;
        }
        Some(Self(Arc::new(GridScrollRequestIdentity {
            figure,
            scene,
            grid,
            selected: RequestedGridScroll { slot, command },
            queued: AtomicBool::new(false),
            still_owned: Box::new(still_owned),
        })))
    }

    pub fn figure(&self) -> &GraphicsReceiverRef {
        &self.0.figure
    }
    pub fn scene(&self) -> &GraphicsSceneLease {
        &self.0.scene
    }
    pub fn is_current(&self) -> bool {
        (self.0.still_owned)()
    }
}

#[cfg(feature = "egui-overlay")]
type GridScrollOffsets = [[f64; 2]; MAX_APP_CONTROLS_PER_FIGURE];

#[cfg(feature = "egui-overlay")]
type GridWheelOffsets = [Option<[f64; 2]>; MAX_APP_CONTROLS_PER_FIGURE];

#[cfg(feature = "egui-overlay")]
#[derive(Clone, Debug)]
struct GridScrollObservation {
    slot: u32,
    projection: GridScrollProjection,
    parent: Option<u32>,
}

#[cfg(not(feature = "egui-overlay"))]
type RequestedGridScroll = std::convert::Infallible;

impl AppGeometryAttempt {
    #[cfg(all(
        feature = "egui-overlay",
        any(test, feature = "gui", all(target_arch = "wasm32", feature = "web"))
    ))]
    pub(crate) fn grid_request_admits_paint(
        &self,
        viewport_current: impl FnOnce() -> bool,
    ) -> bool {
        self.programmatic_grid_scroll
            .as_ref()
            .is_none_or(|request| viewport_current() && request.is_current())
    }

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn grid_scroll(
        &self,
        slot: u32,
        parent: Option<u32>,
    ) -> Option<([f64; 2], Option<GridScrollCommand>)> {
        let binding = self.grid_viewports.as_ref()?.binding(slot)?;
        if !binding.allows_scrolling() {
            return None;
        }
        let matches_parent = match binding.parent.kind() {
            GraphicsReceiverKind::Figure { .. } => parent.is_none(),
            GraphicsReceiverKind::AppControl { slot, .. } => parent == Some(slot),
            _ => false,
        };
        if !matches_parent {
            return None;
        }
        let offset = self
            .queued_grid_wheel
            .get(slot as usize)
            .copied()
            .flatten()
            .or_else(|| self.prior_grid_scroll.get(slot as usize).copied())
            .unwrap_or([0.0; 2]);
        let request = self
            .requested_grid_scroll
            .filter(|request| request.slot == slot);
        Some((offset, request.map(|request| request.command)))
    }

    /// Preview the same contact settlement used by the eventual paint
    /// acknowledgement. This only selects a candidate pixel to observe.
    #[cfg(all(
        feature = "egui-overlay",
        any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "web", target_arch = "wasm32")
        )
    ))]
    pub(crate) fn line_pixel(&self, geometry: &AppFrameGeometry) -> Option<[u32; 2]> {
        let (_, click) = secondary::settle(
            self.previous_secondary.as_ref(),
            &geometry.secondary,
            geometry.secondary_contacts,
            self.secondary_press.clone(),
        );
        Some(click?.line?.physical)
    }

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn input_epoch(&self) -> Option<u64> {
        self.input_epoch
    }

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn select_menu_mnemonic(
        &self,
        bar: &super::menu_bar::MenuBarFrame,
        key: char,
    ) -> Option<SelectedMenuMnemonic> {
        let previous = self
            .previous_menu
            .as_ref()
            .filter(|previous| previous.revision.shares_lease(bar.revision()))?;
        // Descend only through the single branch that genuinely was open
        // at each level on the same exact surface and menu revision.
        let mut parent = None;
        for _ in 0..bar.items().len() {
            let mut opened = bar.items().iter().filter(|item| {
                item.parent_slot == parent && previous.branches.opened & (1_u64 << item.slot) != 0
            });
            let Some(next) = opened.next() else { break };
            if opened.next().is_some() {
                return None;
            }
            parent = Some(next.slot);
        }
        let admitted = previous.leaves | previous.branches.painted;
        let mut matches = bar.items().iter().filter(|item| {
            item.parent_slot == parent
                && admitted & (1_u64 << item.slot) != 0
                && bar.admits_mnemonic(item.slot, key)
        });
        let item = matches.next()?;
        matches.next().is_none().then_some(SelectedMenuMnemonic {
            key,
            slot: item.slot,
            branch: previous.branches.painted & (1_u64 << item.slot) != 0,
        })
    }

    #[cfg(feature = "gui")]
    pub(crate) fn editor_epoch(&self) -> Option<u64> {
        self.editor_epoch
    }
}

/// A user gesture produced by a presentable, exact Figure surface. The
/// selected runtime still verifies the scene, receiver and callback claim.
#[derive(Debug)]
pub struct AppSurfaceGesture {
    figure: GraphicsReceiverRef,
    scene: GraphicsSceneLease,
    slot: u32,
    origin: GestureOrigin,
    input: Arc<InputIdentity>,
}

pub type AppControlGesture = AppSurfaceGesture;

/// Evidence that an exact control has a region in this acknowledged frame.
pub struct PresentedAppControlInput {
    surface: Weak<SurfaceState>,
    input: Arc<InputIdentity>,
    slot: u32,
}

impl PresentedAppControlInput {
    pub fn matches(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        slot: u32,
    ) -> bool {
        let Some(surface) = self.surface.upgrade() else {
            return false;
        };
        let frame = surface.0.lock().expect("app geometry surface poisoned");
        self.slot == slot
            && frame.as_ref().is_some_and(|frame| {
                Arc::ptr_eq(&frame.input, &self.input)
                    && frame.input.live.load(Ordering::Acquire)
                    && frame.figure.shares_lease(figure)
                    && frame.scene.shares_lease(scene)
                    && frame.presented.as_ref().is_some_and(|geometry| {
                        geometry
                            .input_regions
                            .iter()
                            .any(|&(owner, _)| owner == slot)
                    })
            })
    }
}

#[derive(Debug)]
enum GestureOrigin {
    Control {
        choice: Option<GraphicsAppControlChoice>,
    },
    MenuBar {
        revision: GraphicsSceneLease,
        action: MenuBarAction,
    },
    ContextPopup {
        source: ContextPopupSource,
        interaction: Option<ContextInteractionCoordinates>,
        programmatic_tree: Option<Arc<AtomicBool>>,
        branch_opened: bool,
    },
    #[cfg(feature = "egui-overlay")]
    ContextOpening {
        attachment: ContextPopupAttachment,
        interaction: Option<ContextInteractionCoordinates>,
        live: Arc<AtomicBool>,
        veto: ContextPopupOpeningVeto,
        editor: Option<AppEditorReceipt>,
    },
    /// A primary press on the plot box of Axes `index`, frontmost in both
    /// the previously presented frame and this one, with the data point
    /// under the press when the Axes is a painted 2-D plot box.
    #[cfg(feature = "egui-overlay")]
    AxesPress {
        index: usize,
        point: Option<[f64; 2]>,
    },
}

#[derive(Debug)]
enum MenuBarAction {
    Leaf,
    Branch,
    Accelerator(char),
    Mnemonic(SelectedMenuMnemonic),
}

/// Evidence from one surface that actually painted this menu-bar revision.
/// It does not provide a callback or prove that any item was selected.
#[derive(Clone, Debug)]
pub struct MenuBarPresentation {
    surface: Weak<SurfaceState>,
    figure: GraphicsReceiverRef,
    scene: GraphicsSceneLease,
    revision: GraphicsSceneLease,
    input: Arc<InputIdentity>,
}

#[cfg(all(
    feature = "egui-overlay",
    any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "web", target_arch = "wasm32")
    )
))]
pub(crate) struct FocusedContextPresentation {
    surface: Weak<SurfaceState>,
    attempt: Arc<()>,
}

#[cfg(all(
    feature = "egui-overlay",
    any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "web", target_arch = "wasm32")
    )
))]
impl FocusedContextPresentation {
    pub(crate) fn admits(&self, figure: &GraphicsReceiverRef, scene: &GraphicsSceneLease) -> bool {
        self.surface.upgrade().is_some_and(|surface| {
            surface
                .0
                .lock()
                .expect("app geometry surface poisoned")
                .as_ref()
                .is_some_and(|frame| {
                    Arc::ptr_eq(&self.attempt, &frame.attempt)
                        && frame.figure.shares_lease(figure)
                        && frame.scene.shares_lease(scene)
                        && frame.input.live.load(Ordering::Acquire)
                })
        })
    }
}

impl MenuBarPresentation {
    pub fn admits(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        revision: &GraphicsSceneLease,
    ) -> bool {
        if !self.figure.shares_lease(figure)
            || !self.scene.shares_lease(scene)
            || !self.revision.shares_lease(revision)
        {
            return false;
        }
        let Some(surface) = self.surface.upgrade() else {
            return false;
        };
        let guard = surface.0.lock().expect("app geometry surface poisoned");
        guard.as_ref().is_some_and(|frame| {
            Arc::ptr_eq(&frame.input, &self.input)
                && self.input.live.load(Ordering::Acquire)
                && frame
                    .presented
                    .as_ref()
                    .and_then(|geometry| geometry.painted_menu_bar.as_ref())
                    .is_some_and(|painted| painted.revision.shares_lease(revision))
        })
    }
}

impl AppSurfaceGesture {
    pub fn figure(&self) -> &GraphicsReceiverRef {
        &self.figure
    }

    pub fn scene(&self) -> &GraphicsSceneLease {
        &self.scene
    }

    pub fn slot(&self) -> u32 {
        self.slot
    }

    /// The slider, list box or pop-up choice a control gesture carries.
    pub fn control_choice(&self) -> Option<GraphicsAppControlChoice> {
        match &self.origin {
            GestureOrigin::Control { choice } => *choice,
            _ => None,
        }
    }

    /// The Axes index of a primary press on a presented plot box.
    pub fn axes_press(&self) -> Option<usize> {
        match &self.origin {
            #[cfg(feature = "egui-overlay")]
            GestureOrigin::AxesPress { index, .. } => Some(*index),
            _ => None,
        }
    }

    /// The data point [x y] under a primary Axes press, when known.
    pub fn axes_press_point(&self) -> Option<[f64; 2]> {
        match &self.origin {
            #[cfg(feature = "egui-overlay")]
            GestureOrigin::AxesPress { point, .. } => *point,
            _ => None,
        }
    }

    pub fn menu_revision(&self) -> Option<&GraphicsSceneLease> {
        match &self.origin {
            GestureOrigin::MenuBar { revision, .. } => Some(revision),
            _ => None,
        }
    }

    pub fn menu_branch_opened(&self) -> bool {
        matches!(
            &self.origin,
            GestureOrigin::MenuBar {
                action: MenuBarAction::Branch
                    | MenuBarAction::Mnemonic(SelectedMenuMnemonic { branch: true, .. }),
                ..
            }
        )
    }

    pub fn context_branch_opened(&self) -> bool {
        matches!(
            &self.origin,
            GestureOrigin::ContextPopup {
                branch_opened: true,
                ..
            }
        )
    }

    pub fn menu_mnemonic(&self) -> Option<char> {
        match &self.origin {
            GestureOrigin::MenuBar {
                action: MenuBarAction::Mnemonic(mnemonic),
                ..
            } => Some(mnemonic.key),
            _ => None,
        }
    }

    pub fn menu_accelerator(&self) -> Option<char> {
        match &self.origin {
            GestureOrigin::MenuBar {
                action: MenuBarAction::Accelerator(key),
                ..
            } => Some(*key),
            _ => None,
        }
    }

    pub fn context_attachment(&self) -> Option<&ContextPopupAttachment> {
        match &self.origin {
            GestureOrigin::ContextPopup {
                source: ContextPopupSource::Attached(attachment),
                ..
            } => Some(attachment),
            _ => None,
        }
    }

    pub fn programmatic_context(&self) -> Option<&GraphicsReceiverRef> {
        match &self.origin {
            GestureOrigin::ContextPopup {
                source: ContextPopupSource::Programmatic { menu },
                ..
            } => Some(menu),
            _ => None,
        }
    }

    pub fn context_interaction(&self) -> Option<ContextInteractionCoordinates> {
        match &self.origin {
            GestureOrigin::ContextPopup { interaction, .. } => *interaction,
            #[cfg(feature = "egui-overlay")]
            GestureOrigin::ContextOpening { interaction, .. } => *interaction,
            _ => None,
        }
    }

    pub fn opening_attachment(&self) -> Option<&ContextPopupAttachment> {
        match &self.origin {
            #[cfg(feature = "egui-overlay")]
            GestureOrigin::ContextOpening { attachment, .. } => Some(attachment),
            _ => None,
        }
    }

    pub fn opening_editor(&self) -> Option<&AppEditorReceipt> {
        match &self.origin {
            #[cfg(feature = "egui-overlay")]
            GestureOrigin::ContextOpening { editor, .. } => editor.as_ref(),
            _ => None,
        }
    }

    pub fn opening_veto(&self) -> Option<&ContextPopupOpeningVeto> {
        match &self.origin {
            #[cfg(feature = "egui-overlay")]
            GestureOrigin::ContextOpening { veto, .. } => Some(veto),
            _ => None,
        }
    }

    pub fn is_live(&self) -> bool {
        if let GestureOrigin::ContextPopup {
            programmatic_tree: Some(tree),
            ..
        } = &self.origin
        {
            if !tree.load(Ordering::Acquire) {
                return false;
            }
        }
        #[cfg(feature = "egui-overlay")]
        if let GestureOrigin::ContextOpening { live, editor, .. } = &self.origin {
            if !live.load(Ordering::Acquire)
                || editor
                    .as_ref()
                    .is_some_and(|editor| !editor.is_admissible())
            {
                return false;
            }
        }
        self.input.live.load(Ordering::Acquire)
    }
}

impl AppGeometrySurface {
    pub fn context_popup_readback(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        menu: &GraphicsReceiverRef,
    ) -> Option<ContextPopupReadback> {
        let guard = self.0 .0.lock().expect("app geometry surface poisoned");
        let frame = guard.as_ref().filter(|frame| {
            frame.figure.shares_lease(figure)
                && frame.scene.shares_lease(scene)
                && frame.input.live.load(Ordering::Acquire)
        })?;
        let painted = match &frame.presented {
            Some(presented) => presented.painted_context_popup.as_ref(),
            None => {
                frame.repaint_readback.as_ref()?;
                frame.repaint_context_popup.as_ref()
            }
        };
        Some(
            match painted.filter(|paint| {
                paint.identity.source.menu().shares_lease(menu)
                    && Arc::ptr_eq(&paint.identity.input, &frame.input)
                    && paint.identity.visibility.is_visible()
            }) {
                Some(paint) => {
                    ContextPopupReadback::Posted(ContextPopupPresentation(paint.identity.clone()))
                }
                None => ContextPopupReadback::Hidden,
            },
        )
    }

    pub fn did_withdraw_popup(&self, receipt: &ContextPopupPresentation) -> bool {
        let guard = self.0 .0.lock().expect("app geometry surface poisoned");
        guard.as_ref().is_some_and(|frame| {
            receipt.0.visibility.is_hidden()
                && Arc::ptr_eq(&frame.input, &receipt.0.input)
                && frame.input.live.load(Ordering::Acquire)
        })
    }

    pub fn did_present_popup(&self, receipt: &ContextPopupPresentation) -> bool {
        let guard = self.0 .0.lock().expect("app geometry surface poisoned");
        guard.as_ref().is_some_and(|frame| {
            receipt.0.visibility.is_visible()
                && receipt.0.tree_is_current()
                && Arc::ptr_eq(&frame.input, &receipt.0.input)
                && frame.input.live.load(Ordering::Acquire)
                && frame
                    .presented
                    .as_ref()
                    .and_then(|frame| frame.painted_context_popup.as_ref())
                    .is_some_and(|paint| {
                        Arc::ptr_eq(&paint.identity.opening_frame, &receipt.0.opening_frame)
                    })
        })
    }
    pub fn invalidate(&self) {
        self.clear_frame(true, None);
    }

    /// Cancel contact authority on pointer leave. The same Figure/scene can
    /// repaint its last accepted scroll position, but not reuse the frame's
    /// hits, a pending wheel request, or an in-flight paint acknowledgement.
    #[cfg(all(
        feature = "egui-overlay",
        any(test, all(target_arch = "wasm32", feature = "web"))
    ))]
    pub(crate) fn invalidate_grid_pointer_frame(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
    ) {
        self.clear_frame(true, Some((figure, scene)));
    }

    /// Retire physical hits, keeping only that selected scene's last
    /// acknowledged offsets as candidates for exact binding continuation.
    #[cfg(all(
        feature = "egui-overlay",
        any(
            test,
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "web", target_arch = "wasm32")
        )
    ))]
    pub(crate) fn invalidate_grid_reflow(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        retire_viewport: bool,
    ) {
        self.clear_frame(retire_viewport, Some((figure, scene)));
    }

    fn clear_frame(
        &self,
        retire_viewport: bool,
        carry_from: Option<(&GraphicsReceiverRef, &GraphicsSceneLease)>,
    ) {
        let mut current = self.0 .0.lock().expect("app geometry surface poisoned");
        if retire_viewport {
            self.0 .1.fetch_add(1, Ordering::AcqRel);
        }
        let previous = current.take();
        let wake = previous.as_ref().and_then(Frame::retire);
        #[cfg(feature = "egui-overlay")]
        if let Some(frame) = previous.filter(|frame| {
            carry_from.is_some_and(|(figure, scene)| {
                frame.figure.shares_lease(figure)
                    && frame.scene.shares_lease(scene)
                    && frame
                        .grid_scroll_offsets
                        .iter()
                        .any(|offset| *offset != [0.0; 2])
            })
        }) {
            let frame = Frame {
                attempt: Arc::new(()),
                presented: None,
                repaint_readback: None,
                repaint_context_popup: None,
                queued_grid_wheel: [None; MAX_APP_CONTROLS_PER_FIGURE],
                programmatic_grid_scroll: None,
                presented_grid_scroll: None,
                secondary_press: None,
                secondary_click: None,
                focused_context: None,
                visible_context_popup: None,
                editor: None,
                editor_successor: None,
                ..frame
            };
            *current = Some(frame);
        }
        #[cfg(not(feature = "egui-overlay"))]
        let _ = carry_from;
        drop(current);
        if let Some(waker) = wake {
            waker.wake();
        }
    }

    /// Authorize one successor for the exact open focus that issued a draft.
    /// A numeric slot, replaced focus, terminal ticket or another surface
    /// cannot carry this right.
    pub fn prepare_editor_successor(
        &self,
        original: &AppEditorReceipt,
        successor: &GraphicsSceneLease,
    ) -> Option<AppEditorSceneContinuation> {
        let mut current = self.0 .0.lock().expect("app geometry surface poisoned");
        let frame = current.as_mut()?;
        let editor = frame.editor.as_ref()?;
        if original.scene().shares_lease(successor)
            || original.scene().figure() != successor.figure()
            || !frame.presented.as_ref()?.matches_editor(editor)
            || !original.owns_open_focus(&frame.figure, &frame.scene, &frame.input, editor)
            || frame
                .editor_successor
                .as_ref()
                .is_some_and(|prior| prior.owner.strong_count() != 0)
        {
            return None;
        }
        let owner = Arc::new(EditorSuccessorOwner::default());
        frame.editor_successor = Some(EditorSuccessor {
            owner: Arc::downgrade(&owner),
            scene: successor.clone(),
            editor: editor.clone(),
        });
        Some(AppEditorSceneContinuation { owner })
    }

    /// Changing the renderer's selected scene otherwise retires geometry.
    pub fn preserves_editor_on(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
    ) -> bool {
        self.0
             .0
            .lock()
            .expect("app geometry surface poisoned")
            .as_ref()
            .is_some_and(|frame| frame.continues_editor_to(figure, scene))
    }

    pub fn begin(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
    ) -> Option<AppGeometryAttempt> {
        self.begin_frame(figure, scene, None, None)
    }

    #[cfg(all(
        feature = "egui-overlay",
        any(
            test,
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "web", target_arch = "wasm32")
        )
    ))]
    pub(crate) fn begin_with_grid_viewports(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        viewports: Option<&GridViewportScene>,
    ) -> Option<AppGeometryAttempt> {
        self.begin_frame(figure, scene, None, viewports)
    }

    /// A selected presenter can request a same-scene Grid scroll only after
    /// it has painted that Grid. The caller checks that the exact Grid and
    /// any direct child target are live and scrollable in its Runtime.
    #[cfg(feature = "egui-overlay")]
    pub fn begin_grid_scroll(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        grid: &GraphicsReceiverRef,
        command: GridScrollCommand,
    ) -> Option<AppGeometryAttempt> {
        let GraphicsReceiverKind::AppControl {
            figure: owner,
            slot,
        } = grid.kind()
        else {
            return None;
        };
        if owner != scene.figure() || !command.is_valid() {
            return None;
        }
        let viewports = self
            .0
             .0
            .lock()
            .expect("app geometry surface poisoned")
            .as_ref()?
            .grid_viewports
            .clone()?;
        if !viewports.admits(figure, scene) || !viewports.binding(slot)?.grid.shares_lease(grid) {
            return None;
        }
        self.begin_frame(
            figure,
            scene,
            Some(RequestedGridScroll { slot, command }),
            Some(&viewports),
        )
    }

    /// Reserve one synchronous draw without changing the last painted offset.
    /// If surface acquisition fails before the draw begins, the weak request
    /// cannot run subsequently once the initiating host releases its guard.
    #[cfg(feature = "egui-overlay")]
    #[doc(hidden)]
    pub fn queue_programmatic_grid_scroll(&self, request: &GridScrollRequest) -> bool {
        if !request.is_current() {
            return false;
        }
        let mut current = self.0 .0.lock().expect("app geometry surface poisoned");
        let Some(frame) = current.as_mut().filter(|frame| {
            frame.figure.shares_lease(request.figure()) && frame.scene.shares_lease(request.scene())
        }) else {
            return false;
        };
        let Some(painted) = &frame.presented else {
            return false;
        };
        if !frame
            .grid_viewports
            .as_ref()
            .and_then(|viewports| viewports.binding(request.0.selected.slot))
            .is_some_and(|binding| binding.grid.shares_lease(&request.0.grid))
            || painted.grid_scroll(request.0.selected.slot).is_none()
            || frame
                .programmatic_grid_scroll
                .as_ref()
                .and_then(std::sync::Weak::upgrade)
                .is_some()
            || request.0.queued.swap(true, Ordering::AcqRel)
        {
            return false;
        }
        frame.programmatic_grid_scroll = Some(Arc::downgrade(&request.0));
        true
    }

    /// Prove this request reached an acknowledged frame and its measured
    /// command resolved. Another viewport, repaint or proposal cannot supply
    /// an acknowledgement for the same numeric Grid slot.
    #[cfg(feature = "egui-overlay")]
    #[doc(hidden)]
    pub fn did_present_programmatic_grid_scroll(&self, request: &GridScrollRequest) -> bool {
        let guard = self.0 .0.lock().expect("app geometry surface poisoned");
        guard.as_ref().is_some_and(|frame| {
            frame.figure.shares_lease(request.figure())
                && frame.scene.shares_lease(request.scene())
                && frame
                    .presented_grid_scroll
                    .as_ref()
                    .and_then(std::sync::Weak::upgrade)
                    .is_some_and(|painted| Arc::ptr_eq(&painted, &request.0))
                && frame
                    .presented
                    .as_ref()
                    .and_then(|geometry| geometry.grid_scroll(request.0.selected.slot))
                    .is_some_and(|painted| painted.projection.request_applied)
        })
    }

    /// Give the nearest Grid painted at this point first refusal. The next
    /// frame applies the accepted offset; readback stays on the current paint.
    #[cfg(feature = "egui-overlay")]
    pub fn queue_grid_wheel(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        point: [f32; 2],
        delta: [f64; 2],
    ) -> bool {
        if !delta.into_iter().all(f64::is_finite) || delta == [0.0; 2] {
            return false;
        }
        let mut current = self.0 .0.lock().expect("app geometry surface poisoned");
        let Some(frame) = current
            .as_mut()
            .filter(|frame| frame.figure.shares_lease(figure) && frame.scene.shares_lease(scene))
        else {
            return false;
        };
        let Some(painted) = &frame.presented else {
            return false;
        };
        let mut owner = painted.secondary.grid_scroll_at(point);
        for _ in 0..MAX_APP_CONTROLS_PER_FIGURE {
            let Some(observed) = owner.and_then(|slot| painted.grid_scroll(slot)) else {
                return false;
            };
            let Some(queued) = frame.queued_grid_wheel.get_mut(observed.slot as usize) else {
                return false;
            };
            let base = queued.unwrap_or(observed.projection.offset);
            let next = std::array::from_fn(|axis| {
                (base[axis] + delta[axis]).clamp(0.0, observed.projection.limits[axis])
            });
            if next != base {
                *queued = Some(next);
                return true;
            }
            owner = observed.parent;
        }
        false
    }

    fn begin_frame(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        requested_grid_scroll: Option<RequestedGridScroll>,
        grid_viewports: Option<&GridViewportScene>,
    ) -> Option<AppGeometryAttempt> {
        if figure.kind()
            != (GraphicsReceiverKind::Figure {
                figure: scene.figure(),
            })
        {
            return None;
        }
        let attempt = Arc::new(());
        let grid_viewports = grid_viewports.filter(|viewports| viewports.admits(figure, scene));
        #[cfg(not(feature = "egui-overlay"))]
        let _ = grid_viewports;
        let mut current = self.0 .0.lock().expect("app geometry surface poisoned");
        #[cfg(feature = "egui-overlay")]
        if let Some(request) = requested_grid_scroll {
            let frame = current.as_ref().filter(|frame| {
                frame.figure.shares_lease(figure) && frame.scene.shares_lease(scene)
            })?;
            frame.presented.as_ref()?.grid_scroll(request.slot)?;
        }
        #[cfg(feature = "egui-overlay")]
        let programmatic_grid_scroll = current
            .as_mut()
            .filter(|frame| frame.figure.shares_lease(figure) && frame.scene.shares_lease(scene))
            .and_then(|frame| {
                let request = frame.programmatic_grid_scroll.take()?.upgrade()?;
                let incoming = grid_viewports?;
                let old = frame.grid_viewports.as_ref()?;
                incoming
                    .shares_binding(old, request.selected.slot)
                    .then_some(GridScrollRequest(request))
            });
        #[cfg(feature = "egui-overlay")]
        let requested_grid_scroll = programmatic_grid_scroll
            .as_ref()
            .map(|request| request.0.selected)
            .or(requested_grid_scroll);
        #[cfg(feature = "egui-overlay")]
        let queued_grid_wheel = current
            .as_ref()
            .filter(|frame| frame.figure.shares_lease(figure) && frame.scene.shares_lease(scene))
            .and_then(|frame| Some((frame, frame.grid_viewports.as_ref()?, grid_viewports?)))
            .map_or(
                [None; MAX_APP_CONTROLS_PER_FIGURE],
                |(frame, old, incoming)| {
                    if Arc::ptr_eq(&old.bindings, &incoming.bindings) {
                        frame.queued_grid_wheel
                    } else {
                        std::array::from_fn(|slot| {
                            frame.queued_grid_wheel[slot]
                                .filter(|_| incoming.shares_binding(old, slot as u32))
                        })
                    }
                },
            );
        let scrolls = requested_grid_scroll.is_some();
        #[cfg(feature = "egui-overlay")]
        let scrolls = scrolls || queued_grid_wheel.iter().any(Option::is_some);
        let mut previous = current.take();
        let same_scene = !scrolls
            && previous.as_ref().is_some_and(|frame| {
                frame.figure.shares_lease(figure) && frame.scene.shares_lease(scene)
            });
        let same_frame = same_scene
            && previous
                .as_ref()
                .is_some_and(|frame| frame.presented.is_some());
        let previous_menu = previous.as_ref().filter(|_| same_frame).and_then(|frame| {
            let geometry = frame.presented.as_ref()?;
            geometry.painted_menu_bar.clone()
        });
        let previous_context_popup = previous
            .as_ref()
            .filter(|_| same_frame)
            .and_then(|frame| frame.presented.as_ref()?.painted_context_popup.clone());
        #[cfg(feature = "egui-overlay")]
        let prior_grid_scroll = match previous
            .as_ref()
            .filter(|frame| frame.figure.shares_lease(figure))
            .and_then(|frame| Some((frame, frame.grid_viewports.as_ref()?, grid_viewports?)))
        {
            Some((frame, old, incoming)) if Arc::ptr_eq(&old.bindings, &incoming.bindings) => {
                frame.grid_scroll_offsets
            }
            Some((frame, old, incoming)) => std::array::from_fn(|slot| {
                let same = incoming.shares_binding(old, slot as u32);
                if same {
                    frame.grid_scroll_offsets[slot]
                } else {
                    [0.0; 2]
                }
            }),
            None => [[0.0; 2]; MAX_APP_CONTROLS_PER_FIGURE],
        };
        #[cfg(any(feature = "egui-overlay", test))]
        let previous_secondary = previous.as_mut().filter(|_| same_frame).and_then(|frame| {
            frame
                .presented
                .as_mut()
                .map(|geometry| std::mem::take(&mut geometry.secondary))
        });
        #[cfg(any(feature = "egui-overlay", test))]
        let secondary_press = previous
            .as_mut()
            .filter(|_| same_frame)
            .and_then(|frame| frame.secondary_press.take());
        // A routine redraw does not unpaint the last acknowledged layout.
        // Carry only its measurements; hit maps, editor/menu receipts and
        // pending scroll commands still require their own presented frame.
        let repaint_readback = previous.as_mut().filter(|_| same_scene).and_then(|frame| {
            frame
                .presented
                .as_mut()
                .map(|presented| std::mem::take(&mut presented.layout))
                .or_else(|| frame.repaint_readback.take())
        });
        let mut input_epoch = None;
        let mut preserved_editor_epoch = None;
        let mut visible_context_popup = None;
        let mut wake_popup = None;
        let (input, editor, editor_successor) = match previous {
            Some(previous) if same_frame => {
                input_epoch = Some(previous.input.epoch);
                preserved_editor_epoch = Some(previous.editor_epoch);
                visible_context_popup = previous.visible_context_popup;
                (previous.input, previous.editor, previous.editor_successor)
            }
            Some(previous)
                if !scrolls
                    && previous.presented.is_some()
                    && previous.continues_editor_to(figure, scene) =>
            {
                // Retire every old event before a new exact scene can render.
                // The editor handle itself cannot issue events until ack.
                previous.input.live.store(false, Ordering::Release);
                wake_popup = previous.retire_context_popup();
                preserved_editor_epoch = Some(previous.editor_epoch);
                (
                    InputIdentity::issue(),
                    previous.editor,
                    previous.editor_successor,
                )
            }
            previous => {
                if let Some(previous) = previous {
                    wake_popup = previous.retire();
                }
                (InputIdentity::issue(), None, None)
            }
        };
        let editor_epoch = preserved_editor_epoch.unwrap_or(input.epoch);
        *current = Some(Frame {
            attempt: attempt.clone(),
            figure: figure.clone(),
            scene: scene.clone(),
            presented: None,
            repaint_readback,
            repaint_context_popup: previous_context_popup.clone(),
            #[cfg(feature = "egui-overlay")]
            grid_scroll_offsets: prior_grid_scroll,
            #[cfg(feature = "egui-overlay")]
            grid_viewports: grid_viewports.cloned(),
            #[cfg(feature = "egui-overlay")]
            queued_grid_wheel: [None; MAX_APP_CONTROLS_PER_FIGURE],
            #[cfg(feature = "egui-overlay")]
            programmatic_grid_scroll: None,
            #[cfg(feature = "egui-overlay")]
            presented_grid_scroll: None,
            input,
            visible_context_popup,
            editor,
            editor_epoch,
            editor_successor,
            #[cfg(any(feature = "egui-overlay", test))]
            secondary_press: None,
            #[cfg(any(feature = "egui-overlay", test))]
            secondary_click: None,
            #[cfg(any(feature = "egui-overlay", test))]
            focused_context: None,
        });
        drop(current);
        if let Some(waker) = wake_popup {
            waker.wake();
        }
        Some(AppGeometryAttempt {
            id: attempt,
            input_epoch,
            previous_menu,
            previous_context_popup,
            #[cfg(feature = "egui-overlay")]
            prior_grid_scroll,
            #[cfg(feature = "egui-overlay")]
            grid_viewports: grid_viewports.cloned(),
            #[cfg(feature = "egui-overlay")]
            queued_grid_wheel,
            #[cfg(feature = "egui-overlay")]
            requested_grid_scroll,
            #[cfg(feature = "egui-overlay")]
            programmatic_grid_scroll,
            #[cfg(any(feature = "egui-overlay", test))]
            previous_secondary,
            #[cfg(any(feature = "egui-overlay", test))]
            secondary_press,
            #[cfg(feature = "gui")]
            editor_epoch: preserved_editor_epoch,
        })
    }

    /// Acknowledge only after the selected pixels were presented.
    pub fn presented(&self, attempt: AppGeometryAttempt, geometry: AppFrameGeometry) -> bool {
        self.finish_attempt(attempt, geometry, None, None).is_some()
    }

    /// Issue the gesture only after the painter's own frame presented, and
    /// never from the first frame of a new selection, resize or rebind.
    #[cfg(any(
        test,
        all(target_arch = "wasm32", feature = "web", feature = "egui-overlay")
    ))]
    pub(crate) fn presented_with_gesture(
        &self,
        attempt: AppGeometryAttempt,
        geometry: AppFrameGeometry,
        slot: Option<u32>,
        menu_leaf: Option<u32>,
    ) -> Option<AppSurfaceGesture> {
        self.acknowledge_frame(attempt, geometry, slot, menu_leaf)
            .flatten()
    }

    /// A specific attempt must have presented even when there was no button
    /// gesture. Native editors apply their input only after this receipt.
    #[cfg(any(feature = "egui-overlay", test))]
    pub(crate) fn acknowledge_frame(
        &self,
        attempt: AppGeometryAttempt,
        geometry: AppFrameGeometry,
        slot: Option<u32>,
        menu_leaf: Option<u32>,
    ) -> Option<Option<AppSurfaceGesture>> {
        self.finish_attempt(attempt, geometry, slot, menu_leaf)
    }

    fn finish_attempt(
        &self,
        attempt: AppGeometryAttempt,
        geometry: AppFrameGeometry,
        slot: Option<u32>,
        menu_leaf: Option<u32>,
    ) -> Option<Option<AppSurfaceGesture>> {
        let mut frame = self.0 .0.lock().expect("app geometry surface poisoned");
        let current = frame
            .as_mut()
            .filter(|frame| Arc::ptr_eq(&frame.attempt, &attempt.id))?;
        #[cfg(any(feature = "egui-overlay", test))]
        let geometry = {
            let mut geometry = geometry;
            if geometry.request_focused_context {
                let prior = attempt
                    .previous_secondary
                    .as_ref()
                    .and_then(SecondaryMap::focused_hit);
                current.focused_context = geometry.secondary.focused_hit().filter(|hit| {
                    prior
                        .is_some_and(|prior| prior.point == hit.point && prior.target == hit.target)
                });
            }
            let (press, click) = secondary::settle(
                attempt.previous_secondary.as_ref(),
                &geometry.secondary,
                std::mem::take(&mut geometry.secondary_contacts),
                attempt.secondary_press,
            );
            current.secondary_press = press;
            current.secondary_click = click;
            geometry
        };
        // A presented size change (SizeChangedFcn/ResizeFcn) comes from the
        // paint, not a pointer, so its panel needs no input region.
        let issued = slot.filter(|&slot| {
            attempt.input_epoch.is_some()
                && (geometry
                    .input_regions
                    .iter()
                    .any(|&(owner, _)| owner == slot)
                    || matches!(
                        geometry.choice(slot),
                        Some(GraphicsAppControlChoice::SizeChanged { .. })
                    ))
        });
        let mut non_leaf_menu_intent = false;
        let menu = attempt.previous_menu.and_then(|previous| {
            let bar = geometry.painted_menu_bar.as_ref()?;
            if !bar.revision.shares_lease(&previous.revision)
                || bar.revision.figure() != current.scene.figure()
            {
                return None;
            }
            let mnemonic = bar.mnemonic.filter(|action| {
                1_u64
                    .checked_shl(action.slot)
                    .is_some_and(|bit| !action.branch || previous.branches.opened & bit == 0)
            });
            let (slot, action) = if let Some(mnemonic) = mnemonic {
                non_leaf_menu_intent = true;
                let bit = 1_u64.checked_shl(mnemonic.slot)?;
                let witnessed = if mnemonic.branch {
                    previous.branches.painted & bar.branches.painted & bar.branches.opened & bit
                        != 0
                        && previous.branches.opened & bit == 0
                } else {
                    previous.leaves & bar.leaves & bit != 0
                };
                if !witnessed {
                    return None;
                }
                (mnemonic.slot, MenuBarAction::Mnemonic(mnemonic))
            } else if let Some(slot) = menu_leaf {
                let bit = 1_u64.checked_shl(slot)?;
                if previous.leaves & bar.leaves & bit == 0 {
                    return None;
                }
                (slot, MenuBarAction::Leaf)
            } else {
                let opened = previous.branches.painted
                    & bar.branches.painted
                    & bar.branches.opened
                    & bar.branches.pointer_engaged
                    & !previous.branches.opened;
                non_leaf_menu_intent = opened != 0 || bar.accelerator.is_some();
                match opened.count_ones() {
                    1 => (opened.trailing_zeros(), MenuBarAction::Branch),
                    0 => {
                        let (key, slot) = bar.accelerator?;
                        (slot, MenuBarAction::Accelerator(key))
                    }
                    _ => return None,
                }
            };
            Some((
                slot,
                GestureOrigin::MenuBar {
                    revision: bar.revision.clone(),
                    action,
                },
            ))
        });
        let context_leaf = geometry.context_leaf;
        let mut context_branch_intent = false;
        let context = attempt
            .previous_context_popup
            .as_ref()
            .and_then(|previous| {
                let popup = geometry.painted_context_popup.as_ref()?;
                if !Arc::ptr_eq(
                    &popup.identity.opening_frame,
                    &previous.identity.opening_frame,
                ) || !Arc::ptr_eq(&previous.identity.input, &current.input)
                    || !Arc::ptr_eq(&popup.identity.input, &current.input)
                    || !popup.identity.tree_is_current()
                {
                    return None;
                }
                let (slot, branch_opened) = if let Some(slot) = context_leaf {
                    let bit = 1_u64.checked_shl(slot)?;
                    if previous.leaves & popup.leaves & bit == 0 {
                        return None;
                    }
                    (slot, false)
                } else {
                    let opened = previous.branches.painted
                        & popup.branches.painted
                        & popup.branches.opened
                        & popup.branches.pointer_engaged
                        & !previous.branches.opened;
                    context_branch_intent = opened != 0;
                    if opened.count_ones() != 1 {
                        return None;
                    }
                    (opened.trailing_zeros(), true)
                };
                Some((
                    slot,
                    GestureOrigin::ContextPopup {
                        source: popup.identity.source.clone(),
                        interaction: popup.identity.interaction,
                        programmatic_tree: popup.identity.programmatic_tree.clone(),
                        branch_opened,
                    },
                ))
            });
        // A menu hit never becomes a canvas control hit, even if its exact
        // prior leaf acknowledgement is missing.
        let selected = if context_leaf.is_some() || context_branch_intent {
            context
        } else if menu_leaf.is_some() || non_leaf_menu_intent {
            menu
        } else {
            issued.map(|slot| {
                (
                    slot,
                    GestureOrigin::Control {
                        choice: geometry.choice(slot),
                    },
                )
            })
        };
        // A primary press on an Axes plot box that both the presented frame
        // and this one show frontmost, with no control, menu or popup taking
        // it, is an Axes press (ButtonDownFcn).
        #[cfg(feature = "egui-overlay")]
        let selected = selected.or_else(|| {
            let point = geometry.primary_press?;
            if attempt.input_epoch.is_none()
                || attempt.previous_context_popup.is_some()
                || geometry.painted_context_popup.is_some()
            {
                return None;
            }
            let index = attempt.previous_secondary.as_ref()?.axes_at(point)?;
            let data = geometry
                .axes_data_frames
                .iter()
                .find(|(owner, _)| *owner == index)
                .and_then(|(_, frame)| frame.data_point(point));
            (geometry.secondary.axes_at(point) == Some(index))
                .then_some((0, GestureOrigin::AxesPress { index, point: data }))
        });
        if current
            .editor_successor
            .as_ref()
            .is_some_and(|successor| successor.scene.shares_lease(&current.scene))
        {
            let successor = current.editor_successor.take().expect("checked successor");
            if let Some(owner) = successor.owner.upgrade().filter(|_| {
                successor.editor.is_open() && geometry.matches_editor(&successor.editor)
            }) {
                successor.editor.acknowledge(&current.scene, &current.input);
                owner.0.store(true, Ordering::Release);
            } else {
                current.editor.take().expect("prepared focus").retire();
                current.editor_epoch = current.input.epoch;
            }
        } else if current
            .editor
            .as_ref()
            .is_some_and(|editor| !geometry.matches_editor(editor))
        {
            current.editor.take().expect("checked focus").retire();
        }
        let popup = geometry
            .painted_context_popup
            .as_ref()
            .filter(|popup| {
                Arc::ptr_eq(&popup.identity.input, &current.input)
                    && popup.identity.visibility.acknowledge_visible()
            })
            .map(|popup| popup.identity.visibility.clone());
        let prior = std::mem::replace(&mut current.visible_context_popup, popup);
        let wake_popup = prior
            .filter(|prior| {
                !current
                    .visible_context_popup
                    .as_ref()
                    .is_some_and(|next| Arc::ptr_eq(next, prior))
            })
            .and_then(|prior| prior.close(ContextPopupClosure::Hidden));

        #[cfg(feature = "egui-overlay")]
        {
            current.presented_grid_scroll = attempt
                .programmatic_grid_scroll
                .as_ref()
                .map(|request| Arc::downgrade(&request.0));
        }
        #[cfg(feature = "egui-overlay")]
        for painted in &geometry.layout.grid_scroll {
            if let Some(offset) = current.grid_scroll_offsets.get_mut(painted.slot as usize) {
                *offset = painted.projection.offset;
            }
        }
        current.presented = Some(geometry);
        current.repaint_readback = None;
        current.repaint_context_popup = None;
        let gesture = selected.map(|(slot, origin)| AppSurfaceGesture {
            figure: current.figure.clone(),
            scene: current.scene.clone(),
            slot,
            origin,
            input: current.input.clone(),
        });
        drop(frame);
        if let Some(waker) = wake_popup {
            waker.wake();
        }
        Some(gesture)
    }

    /// The caller separately verifies the exact Figure, scene and child in
    /// its selected registry; a slot number alone cannot grant access.
    pub fn read(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        slot: u32,
    ) -> Option<AppControlGeometry> {
        let frame = self.0 .0.lock().expect("app geometry surface poisoned");
        let frame = frame.as_ref()?;
        if !frame.figure.shares_lease(figure) || !frame.scene.shares_lease(scene) {
            return None;
        }
        frame.acknowledged_layout()?.get(slot)
    }

    /// The logical size of the Figure viewport in the last acknowledged
    /// paint of this exact scene: the window's inner size after a resize.
    pub fn read_figure_size(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
    ) -> Option<[f64; 2]> {
        let guard = self.0 .0.lock().expect("app geometry surface poisoned");
        let frame = guard.as_ref()?;
        if !frame.figure.shares_lease(figure) || !frame.scene.shares_lease(scene) {
            return None;
        }
        let [left, top, right, bottom] = frame.acknowledged_layout()?.figure_viewport?;
        Some([f64::from(right - left), f64::from(bottom - top)])
    }

    pub fn read_table_position(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        id: u32,
    ) -> Option<[f64; 4]> {
        let guard = self.0 .0.lock().expect("app geometry surface poisoned");
        let frame = guard.as_ref()?;
        if !frame.figure.shares_lease(figure) || !frame.scene.shares_lease(scene) {
            return None;
        }
        frame.acknowledged_layout()?.table_position(id)
    }

    /// Read the exact view that actually presented, not an enqueued request.
    #[cfg(feature = "egui-overlay")]
    pub fn read_grid_scroll(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        slot: u32,
    ) -> Option<GridScrollProjection> {
        let guard = self.0 .0.lock().expect("app geometry surface poisoned");
        let frame = guard
            .as_ref()
            .filter(|frame| frame.figure.shares_lease(figure) && frame.scene.shares_lease(scene))?;
        Some(frame.acknowledged_layout()?.grid_scroll(slot)?.projection)
    }

    /// Report all components from one acknowledged paint. Membership in the
    /// measured geometry means the component had a positive intersection
    /// with the clip through its ancestors. It does not depend on pickability
    /// or whether a different sibling happens to cover its painted region.
    #[cfg(feature = "egui-overlay")]
    #[doc(hidden)]
    pub fn read_grid_components_in_view(&self, request: GridViewportRead<'_>) -> Option<Vec<u8>> {
        let GraphicsReceiverKind::AppControl {
            figure: owner,
            slot,
        } = request.grid.kind()
        else {
            return None;
        };
        if owner != request.scene.figure()
            || request.components.len() > super::app_control::MAX_APP_GRID_CHILDREN
        {
            return None;
        }
        let guard = self.0 .0.lock().expect("app geometry surface poisoned");
        let frame = guard.as_ref().filter(|frame| {
            frame.figure.shares_lease(request.figure) && frame.scene.shares_lease(request.scene)
        })?;
        let binding = frame.grid_viewports.as_ref()?.binding(slot)?;
        if !binding.grid.shares_lease(request.grid) {
            return None;
        }
        let painted = frame.acknowledged_layout()?;
        Some(
            request
                .components
                .iter()
                .map(|component| {
                    u8::from(match *component {
                        GraphicsGridChild::AppControl(slot) => painted.get(slot).is_some(),
                        GraphicsGridChild::UiTable(id) => painted.table_position(id).is_some(),
                        GraphicsGridChild::UiAxes(index) => painted.grid_axes_in_view(index),
                    })
                })
                .collect(),
        )
    }

    pub fn read_axes_geometry(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        index: usize,
    ) -> Option<GridAxesGeometry> {
        let guard = self.0 .0.lock().expect("app geometry surface poisoned");
        let frame = guard.as_ref()?;
        if !frame.figure.shares_lease(figure) || !frame.scene.shares_lease(scene) {
            return None;
        }
        frame.acknowledged_layout()?.axes_geometry(index)
    }

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn grid_axes_at(&self, point: [f32; 2]) -> Option<usize> {
        let guard = self.0 .0.lock().expect("app geometry surface poisoned");
        guard
            .as_ref()?
            .presented
            .as_ref()?
            .secondary
            .grid_axes_at(point)
    }

    pub fn menu_bar_presentation(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        revision: &GraphicsSceneLease,
    ) -> Option<MenuBarPresentation> {
        let guard = self.0 .0.lock().expect("app geometry surface poisoned");
        let frame = guard.as_ref()?;
        let painted = &frame
            .presented
            .as_ref()?
            .painted_menu_bar
            .as_ref()?
            .revision;
        if !frame.figure.shares_lease(figure)
            || !frame.scene.shares_lease(scene)
            || !painted.shares_lease(revision)
            || painted.figure() != scene.figure()
        {
            return None;
        }
        Some(MenuBarPresentation {
            surface: Arc::downgrade(&self.0),
            figure: frame.figure.clone(),
            scene: frame.scene.clone(),
            revision: painted.clone(),
            input: frame.input.clone(),
        })
    }

    #[cfg(all(
        feature = "egui-overlay",
        any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "web", target_arch = "wasm32")
        )
    ))]
    pub(crate) fn focused_context_presentation(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
    ) -> Option<FocusedContextPresentation> {
        let guard = self.0 .0.lock().expect("app geometry surface poisoned");
        let frame = guard.as_ref().filter(|frame| {
            frame.figure.shares_lease(figure)
                && frame.scene.shares_lease(scene)
                && frame.input.live.load(Ordering::Acquire)
        })?;
        frame.presented.as_ref()?.secondary.focused_hit()?;
        Some(FocusedContextPresentation {
            surface: Arc::downgrade(&self.0),
            attempt: frame.attempt.clone(),
        })
    }

    /// Consume the last frame's genuine click through the same selected
    /// renderer owner. Raw coordinates cannot construct an input receipt.
    #[cfg(any(feature = "egui-overlay", test))]
    pub fn take_secondary_click(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
    ) -> Option<PresentedContextTrigger> {
        self.take_context_contact(figure, scene, false)
    }

    /// One matching Shift+F10 frame can produce one focus opening. A physical
    /// click on the same presented frame takes precedence over that key.
    #[cfg(any(feature = "egui-overlay", test))]
    pub fn take_context_trigger(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
    ) -> Option<PresentedContextTrigger> {
        self.take_context_contact(figure, scene, true)
    }

    #[cfg(any(feature = "egui-overlay", test))]
    fn take_context_contact(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        allow_focused: bool,
    ) -> Option<PresentedContextTrigger> {
        let mut guard = self.0 .0.lock().expect("app geometry surface poisoned");
        let frame = guard.as_mut()?;
        if !frame.figure.shares_lease(figure) || !frame.scene.shares_lease(scene) {
            return None;
        }
        let click = frame.secondary_click.take();
        let keyboard = allow_focused
            .then(|| frame.focused_context.take())
            .flatten();
        #[cfg(feature = "egui-overlay")]
        let focused = click.is_none();
        if click.as_ref().is_some_and(|click| click.line.is_some()) {
            return None; // Only the matched render receipt can consume it.
        }
        Some(PresentedContextTrigger {
            figure: frame.figure.clone(),
            scene: frame.scene.clone(),
            input: frame.input.clone(),
            surface: Arc::downgrade(&self.0),
            frame: frame.attempt.clone(),
            hit: click.or(keyboard)?,
            #[cfg(feature = "egui-overlay")]
            focused,
            painted_lines: None,
        })
    }

    #[cfg(all(
        feature = "egui-overlay",
        any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "web", target_arch = "wasm32")
        )
    ))]
    pub(crate) fn take_line_context_trigger(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        sampled_pixel: [u32; 2],
    ) -> Option<PresentedContextTrigger> {
        let mut guard = self.0 .0.lock().expect("app geometry surface poisoned");
        let frame = guard.as_mut().filter(|frame| {
            frame.figure.shares_lease(figure)
                && frame.scene.shares_lease(scene)
                && frame.presented.is_some()
                && frame.input.live.load(Ordering::Acquire)
        })?;
        let hit = frame
            .secondary_click
            .as_ref()
            .filter(|hit| {
                hit.line
                    .is_some_and(|point| point.physical == sampled_pixel)
            })?
            .clone();
        frame.secondary_click = None;
        frame.focused_context = None;
        Some(PresentedContextTrigger {
            figure: frame.figure.clone(),
            scene: frame.scene.clone(),
            input: frame.input.clone(),
            surface: Arc::downgrade(&self.0),
            frame: frame.attempt.clone(),
            hit,
            focused: false,
            painted_lines: None,
        })
    }

    /// Use the existing presented input region and surface epoch without
    /// entering the pointer callback path.
    pub fn presented_control_input(
        &self,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        slot: u32,
    ) -> Option<PresentedAppControlInput> {
        let current = self.0 .0.lock().expect("app geometry surface poisoned");
        let frame = current.as_ref()?;
        if !frame.figure.shares_lease(figure)
            || !frame.scene.shares_lease(scene)
            || !frame.input.live.load(Ordering::Acquire)
            || !frame
                .presented
                .as_ref()?
                .input_regions
                .iter()
                .any(|&(owner, _)| owner == slot)
        {
            return None;
        }
        Some(PresentedAppControlInput {
            surface: Arc::downgrade(&self.0),
            input: frame.input.clone(),
            slot,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "egui-overlay")]
    #[test]
    fn axes_press_maps_to_the_drawn_data_point() {
        let frame = AxesDataFrame {
            plot: [100.0, 50.0, 300.0, 250.0],
            x: [0.0, 10.0],
            y: [-1.0, 1.0],
            log: [false, false],
        };
        assert_eq!(frame.data_point([200.0, 150.0]), Some([5.0, 0.0]));
        assert_eq!(frame.data_point([100.0, 250.0]), Some([0.0, -1.0]));
        // A reversed x ruler holds its limits swapped.
        let reversed = AxesDataFrame {
            x: [10.0, 0.0],
            ..frame
        };
        assert_eq!(reversed.data_point([150.0, 50.0]), Some([7.5, 1.0]));
        let log = AxesDataFrame {
            x: [1.0, 100.0],
            log: [true, false],
            ..frame
        };
        let [x, _] = log.data_point([200.0, 150.0]).unwrap();
        assert!((x - 10.0).abs() < 1e-9);
        let degenerate = AxesDataFrame {
            plot: [0.0, 0.0, 0.0, 10.0],
            ..frame
        };
        assert_eq!(degenerate.data_point([0.0, 5.0]), None);
    }

    #[test]
    fn presentation_is_exact_to_surface_attempt_figure_and_scene() {
        let surface = AppGeometrySurface::default();
        let kind = GraphicsReceiverKind::Figure { figure: 4 };
        let figure = GraphicsReceiverRef::issued(kind, 1);
        let scene = GraphicsSceneLease::candidate(4);
        let menu = GraphicsSceneLease::candidate(4);
        let geometry = AppControlGeometry {
            position: [15.0, 20.0, 100.0, 50.0],
            inner_position: None,
        };
        let axes = GridAxesGeometry {
            position: [10.0, 20.0, 50.0, 30.0],
            inner_position: [15.0, 25.0, 40.0, 20.0],
            parent_size: [200.0, 100.0],
        };
        let sample = || {
            let mut sample = AppFrameGeometry::default();
            sample.record(3, geometry);
            sample.record_axes_geometry(0, axes);
            sample.record_input(3, [0.0, 0.0, 100.0, 50.0]);
            sample.record_menu_bar(&menu, 1 << 5, MenuBranches::default());
            sample
        };
        let before_resize = surface.begin(&figure, &scene).unwrap();
        assert!(surface.read(&figure, &scene, 3).is_none());
        assert!(surface.read_axes_geometry(&figure, &scene, 0).is_none());
        assert!(surface
            .menu_bar_presentation(&figure, &scene, &menu)
            .is_none());
        surface.invalidate();
        let after_resize = surface.begin(&figure, &scene).unwrap();
        assert!(!surface.presented(before_resize, sample()));
        let other = AppGeometrySurface::default();
        assert!(!surface.presented(other.begin(&figure, &scene).unwrap(), sample()));
        assert!(surface
            .presented_with_gesture(after_resize, sample(), Some(3), Some(5))
            .is_none());
        assert_eq!(surface.read(&figure, &scene, 3), Some(geometry));
        assert_eq!(surface.read_axes_geometry(&figure, &scene, 0), Some(axes));
        assert!(surface
            .read_axes_geometry(&figure, &GraphicsSceneLease::candidate(4), 0)
            .is_none());
        let menu_receipt = surface
            .menu_bar_presentation(&figure, &scene, &menu)
            .unwrap();
        assert!(other
            .menu_bar_presentation(&figure, &scene, &menu)
            .is_none());
        assert!(surface
            .menu_bar_presentation(&figure, &scene, &GraphicsSceneLease::candidate(4))
            .is_none());
        let input = surface.presented_control_input(&figure, &scene, 3).unwrap();
        assert!(input.matches(&figure, &scene, 3));
        assert!(!input.matches(&figure, &scene, 2));
        assert!(!input.matches(&figure, &GraphicsSceneLease::candidate(4), 3));
        assert!(other.presented_control_input(&figure, &scene, 3).is_none());
        assert!(surface
            .read(&GraphicsReceiverRef::issued(kind, 1), &scene, 3)
            .is_none());
        assert!(surface
            .read(&figure, &GraphicsSceneLease::candidate(4), 3)
            .is_none());
        assert!(surface.read(&figure, &scene, 2).is_none());
        let wrong_slot = surface.begin(&figure, &scene).unwrap();
        assert!(surface
            .presented_with_gesture(wrong_slot, sample(), Some(2), None)
            .is_none());
        let ready = surface.begin(&figure, &scene).unwrap();
        let gesture = surface
            .presented_with_gesture(ready, sample(), Some(3), None)
            .unwrap();
        assert!(gesture.is_live());
        assert_eq!(gesture.slot(), 3);
        assert!(gesture.figure().shares_lease(&figure));
        assert!(gesture.scene().shares_lease(&scene));
        let wrong_leaf = surface.begin(&figure, &scene).unwrap();
        assert!(surface
            .presented_with_gesture(wrong_leaf, sample(), Some(3), Some(6))
            .is_none());
        let menu_click = surface.begin(&figure, &scene).unwrap();
        let menu_gesture = surface
            .presented_with_gesture(menu_click, sample(), Some(3), Some(5))
            .unwrap();
        assert!(menu_gesture.menu_revision().unwrap().shares_lease(&menu));
        assert_eq!(menu_gesture.slot(), 5);
        let redraw = surface.begin(&figure, &scene).unwrap();
        assert!(surface.presented(redraw, sample()));
        assert!(
            gesture.is_live(),
            "same-scene redraw preserves pending input"
        );
        assert!(menu_receipt.admits(&figure, &scene, &menu));
        let without_menu = surface.begin(&figure, &scene).unwrap();
        assert!(!menu_receipt.admits(&figure, &scene, &menu));
        assert!(!input.matches(&figure, &scene, 3));
        assert_eq!(surface.read(&figure, &scene, 3), Some(geometry));
        assert_eq!(surface.read_axes_geometry(&figure, &scene, 0), Some(axes));
        assert!(surface.presented(without_menu, AppFrameGeometry::default()));
        assert!(!menu_receipt.admits(&figure, &scene, &menu));
        assert!(surface.read(&figure, &scene, 3).is_none());
        assert!(surface.read_axes_geometry(&figure, &scene, 0).is_none());

        let before_reparent = surface.begin(&figure, &scene).unwrap();
        assert!(surface.presented(before_reparent, sample()));
        let old_parent_repaint = surface.begin(&figure, &scene).unwrap();
        assert_eq!(surface.read(&figure, &scene, 3), Some(geometry));
        let reparented = GraphicsSceneLease::candidate(4);
        let new_parent = surface.begin(&figure, &reparented).unwrap();
        assert!(surface.read(&figure, &scene, 3).is_none());
        assert!(surface.read(&figure, &reparented, 3).is_none());
        assert!(!surface.presented(old_parent_repaint, sample()));
        assert!(surface.presented(new_parent, sample()));
        assert_eq!(surface.read(&figure, &reparented, 3), Some(geometry));
        surface.invalidate();
        assert!(!menu_receipt.admits(&figure, &scene, &menu));
        assert!(!menu_gesture.is_live());
        assert!(!gesture.is_live());
        assert!(!input.matches(&figure, &scene, 3));
        assert!(surface.read(&figure, &scene, 3).is_none());
        assert!(surface.read(&figure, &reparented, 3).is_none());
        let pressed = [10.0, 12.0];
        let parent = std::cell::Cell::new([4.0, 5.0, 30.0, 32.0]);
        let native = std::cell::Cell::new(None);
        let editor = std::cell::RefCell::new(None::<GraphicsReceiverRef>);
        #[cfg(feature = "egui-overlay")]
        let table_on_top = std::cell::Cell::new(false);
        #[cfg(feature = "egui-overlay")]
        let table_full = std::cell::Cell::new([2., -20., 22., 43.]);
        let advance = |contact, blocker| {
            let mut frame = sample();
            frame.secondary.set_viewport([0.0, 0.0, 100.0, 50.0]);
            frame
                .secondary
                .push_app_control([2.0, 2.0, 15.0, 20.0], 3, Some(parent.get()));
            if let Some(control) = editor.borrow().as_ref() {
                let region = [2.0, 2.0, 15.0, 20.0];
                assert!(frame.record_editor(control.clone(), region));
                assert!(frame.record_secondary_editor(3, region));
            }
            #[cfg(feature = "egui-overlay")]
            if table_on_top.get() {
                frame.secondary.push_ui_table(
                    [2.0, 2.0, 15.0, 20.0],
                    3,
                    parent.get(),
                    ContextTableLayout::direct_preview(table_full.get(), 2, 3),
                );
            }
            if blocker {
                frame.secondary.push([9.0, 11.0, 20.0, 21.0], None);
            }
            frame.secondary_contacts = SecondaryContacts::selected();
            if let Some(contact) = contact {
                frame.secondary_contacts.push(contact);
            }
            if let Some((point, screen)) = native.get() {
                frame
                    .secondary_contacts
                    .record_native_release(point, screen);
            }
            assert!(surface.presented(surface.begin(&figure, &scene).unwrap(), frame));
        };
        let down = Some(SecondaryContact::Press(pressed));
        let up = Some(SecondaryContact::Release {
            point: pressed,
            clicked: true,
        });
        advance(down, false);
        advance(up, false);
        assert!(
            surface.take_secondary_click(&figure, &scene).is_none(),
            "unpresented first press"
        );
        advance(down, false);
        advance(None, true);
        advance(up, false);
        assert!(
            surface.take_secondary_click(&figure, &scene).is_none(),
            "blocker cancels the old press"
        );
        advance(down, false);
        advance(up, false);
        assert!(other.take_secondary_click(&figure, &scene).is_none());
        assert!(surface
            .take_secondary_click(&figure, &GraphicsSceneLease::candidate(4))
            .is_none());
        let hit = surface.take_secondary_click(&figure, &scene).unwrap();
        assert_eq!(hit.target(), SecondaryTarget::AppControl(3));
        assert_eq!(hit.position(), pressed);
        assert_eq!(
            hit.interaction_coordinates(),
            None,
            "canvas-only input has no primary-display evidence"
        );
        assert!(hit.figure().shares_lease(&figure) && hit.scene().shares_lease(&scene));
        assert!(hit.is_live());
        assert!(
            surface.take_secondary_click(&figure, &scene).is_none(),
            "no replay"
        );
        advance(down, false);
        assert!(
            !hit.is_live(),
            "a later frame retires even an acknowledged click"
        );
        surface.invalidate();
        assert!(!hit.is_live());
        advance(up, false);
        assert!(
            surface.take_secondary_click(&figure, &scene).is_none(),
            "resize/rebind fences an old press"
        );

        let screen = [1200., 824.];
        native.set(Some(([pressed[0] + 1., pressed[1]], screen)));
        advance(down, false);
        advance(up, false);
        assert!(surface
            .take_secondary_click(&figure, &scene)
            .unwrap()
            .interaction_coordinates()
            .is_none());
        native.set(Some((pressed, screen)));
        advance(down, false);
        parent.set([6., 5., 30., 32.]);
        advance(up, false);
        assert!(
            surface
                .take_secondary_click(&figure, &scene)
                .unwrap()
                .interaction_coordinates()
                .is_none(),
            "the painted parent changed"
        );

        advance(down, false);
        advance(up, false);
        let hit = surface.take_secondary_click(&figure, &scene).unwrap();
        let expected = ContextInteractionCoordinates {
            location: [4., 20.],
            screen_location: screen,
            table: None,
        };
        assert_eq!(hit.interaction_coordinates(), Some(expected));
        let attachment = ContextPopupAttachment {
            figure: figure.clone(),
            target: GraphicsReceiverRef::issued(
                GraphicsReceiverKind::AppControl { figure: 4, slot: 3 },
                1,
            ),
            menu: GraphicsReceiverRef::issued(GraphicsReceiverKind::Menu, 1),
            menu_slot: 7,
        };
        #[cfg(feature = "egui-overlay")]
        let hit = {
            let (_anchor, opening) = hit.prepare_opening(attachment.clone()).unwrap();
            assert!(opening
                .opening_attachment()
                .unwrap()
                .target
                .shares_lease(&attachment.target));
            assert_eq!(opening.context_interaction(), Some(expected));
            advance(down, false);
            advance(up, false);
            surface.take_secondary_click(&figure, &scene).unwrap()
        };
        let popup = ContextPopup::from_presented_trigger(
            hit,
            attachment,
            vec![crate::plots::menu_bar::MenuBarItem {
                slot: 8,
                parent_slot: None,
                text: "Open".into(),
                tooltip: String::new(),
                foreground: None,
                accelerator: None,
                has_callback: false,
                visible: true,
                enabled: true,
                checked: false,
                separator: false,
            }],
            || true,
        )
        .unwrap();
        let leaf_geometry = |slot| {
            let mut frame = sample();
            frame.record_context_popup(&popup, 1 << 8, slot, MenuBranches::default());
            frame
        };
        assert!(surface.presented(surface.begin(&figure, &scene).unwrap(), leaf_geometry(None)));
        let leaf = surface
            .presented_with_gesture(
                surface.begin(&figure, &scene).unwrap(),
                leaf_geometry(Some(8)),
                None,
                None,
            )
            .unwrap();
        assert_eq!(
            leaf.context_interaction(),
            Some(expected),
            "leaf keeps the opening coordinates"
        );
        let branch_frame = |open| {
            let mut frame = sample();
            frame.record_context_popup(
                &popup,
                0,
                None,
                MenuBranches {
                    painted: 1 << 8,
                    opened: if open { 1 << 8 } else { 0 },
                    pointer_engaged: if open { 1 << 8 } else { 0 },
                },
            );
            surface.presented_with_gesture(
                surface.begin(&figure, &scene).unwrap(),
                frame,
                None,
                None,
            )
        };
        assert!(branch_frame(false).is_none());
        let branch = branch_frame(true).expect("newly painted selected branch");
        assert_eq!(branch.slot(), 8);
        assert!(branch.context_branch_opened());
        assert_eq!(branch.context_interaction(), Some(expected));
        assert!(
            branch_frame(true).is_none(),
            "repainting the open branch does not fire again"
        );
        let mut visible = std::pin::pin!(popup.presentation().observe_closed().unwrap());
        let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
        assert!(std::future::Future::poll(visible.as_mut(), &mut cx).is_pending());
        let removal = surface.begin(&figure, &scene).unwrap();
        assert!(
            std::future::Future::poll(visible.as_mut(), &mut cx).is_pending(),
            "preparing a frame is not a visible change"
        );
        assert!(surface.presented(removal, sample()));
        assert_eq!(
            std::future::Future::poll(visible.as_mut(), &mut cx),
            std::task::Poll::Ready(ContextPopupClosure::Hidden),
            "only an acknowledged frame without this popup restores the underlying input"
        );
        #[cfg(feature = "egui-overlay")]
        {
            advance(down, false);
            table_on_top.set(true);
            advance(up, false);
            assert!(
                surface.take_secondary_click(&figure, &scene).is_none(),
                "an overlay table never takes over a control's pending press at the same index"
            );
            advance(down, false);
            advance(up, false);
            let table_hit = surface.take_secondary_click(&figure, &scene).unwrap();
            assert_eq!(table_hit.target(), SecondaryTarget::UiTable(3));
            let cell = runmat_value::ContextTableInteraction {
                display_row: Some(1),
                display_column: Some(2),
                row: Some(1),
                column: Some(2),
                row_header: false,
                column_header: false,
            };
            assert_eq!(
                table_hit.interaction_coordinates(),
                Some(ContextInteractionCoordinates {
                    table: Some(cell),
                    ..expected
                })
            );
            advance(down, false);
            table_full.set([2., 2., 22., 65.]);
            advance(None, false);
            advance(up, false);
            assert!(
                surface
                    .take_secondary_click(&figure, &scene)
                    .unwrap()
                    .interaction_coordinates()
                    .is_none(),
                "the same table identity cannot supply typed data from a changed grid"
            );
            advance(down, false);
            advance(up, false);
            let read_table_hit = || {
                surface
                    .take_secondary_click(&figure, &scene)
                    .unwrap()
                    .interaction_coordinates()
                    .unwrap()
                    .table
                    .unwrap()
            };
            assert_eq!(
                read_table_hit(),
                runmat_value::ContextTableInteraction {
                    display_row: None,
                    row: None,
                    column_header: true,
                    ..cell
                }
            );
            table_full.set([2., 2., 22., 32.]);
            advance(down, false);
            advance(up, false);
            assert_eq!(
                read_table_hit(),
                runmat_value::ContextTableInteraction {
                    display_row: None,
                    display_column: None,
                    row: None,
                    column: None,
                    row_header: false,
                    column_header: false,
                },
                "preview footer is not a source data row or header"
            );
        }

        #[cfg(feature = "egui-overlay")]
        table_on_top.set(false);
        let kind = GraphicsReceiverKind::AppControl { figure: 4, slot: 3 };
        let original_editor = GraphicsReceiverRef::issued(kind, 1);
        // Even a replacement exposing the same coordinate and generation must
        // not finish the original secondary press.
        let replacement_editor = GraphicsReceiverRef::issued(kind, 1);
        *editor.borrow_mut() = Some(original_editor.clone());
        advance(None, false);
        advance(down, false);
        *editor.borrow_mut() = Some(replacement_editor.clone());
        advance(up, false);
        assert!(surface.take_secondary_click(&figure, &scene).is_none());
        advance(down, false);
        advance(up, false);
        let current_editor = surface.take_secondary_click(&figure, &scene).unwrap();
        assert_eq!(
            current_editor.target(),
            SecondaryTarget::AppEditor(replacement_editor)
        );
        assert!(current_editor.interaction_coordinates().is_none());
        *editor.borrow_mut() = None;

        // No keyboard opening without the same visible focused component
        // in two acknowledged frames of the exact selected surface.
        surface.invalidate();
        let focus = |slot, request| {
            let mut geometry = AppFrameGeometry::default();
            geometry.record_figure_viewport([6., 8., 86., 68.]);
            geometry.secondary.set_viewport([6., 12., 86., 68.]);
            geometry
                .secondary
                .push_app_control([10., 16., 22., 31.], slot, None);
            geometry
                .secondary
                .record_focus([16., 23.], SecondaryTarget::AppControl(slot));
            geometry.request_focused_context = request;
            assert!(surface.presented(surface.begin(&figure, &scene).unwrap(), geometry));
        };
        focus(3, true);
        assert!(surface.take_context_trigger(&figure, &scene).is_none());
        focus(2, true);
        assert!(surface.take_context_trigger(&figure, &scene).is_none());
        #[cfg(all(
            feature = "egui-overlay",
            any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "web", target_arch = "wasm32")
            )
        ))]
        let pressed_focus = {
            let receipt = surface
                .focused_context_presentation(&figure, &scene)
                .unwrap();
            assert!(receipt.admits(&figure, &scene));
            let foreign = GraphicsReceiverRef::issued(figure.kind(), 2);
            assert!(!receipt.admits(&foreign, &scene));
            receipt
        };
        focus(2, true);
        #[cfg(all(
            feature = "egui-overlay",
            any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "web", target_arch = "wasm32")
            )
        ))]
        assert!(
            !pressed_focus.admits(&figure, &scene),
            "an equivalent repaint retires a previously captured key"
        );
        let focused = surface.take_context_trigger(&figure, &scene).unwrap();
        assert_eq!(focused.target(), SecondaryTarget::AppControl(2));
        assert_eq!(focused.position(), [16., 23.]);
        assert_eq!(focused.interaction_coordinates(), None);
        assert!(surface.take_context_trigger(&figure, &scene).is_none());

        let context = GraphicsReceiverRef::issued(GraphicsReceiverKind::Menu, 1);
        let tree = Arc::new(AtomicBool::new(true));
        let explicit = |point| {
            ProgrammaticContextPopup::new(
                figure.clone(),
                scene.clone(),
                context.clone(),
                ContextMenuPosition::new(point).unwrap(),
                popup.rows().to_vec(),
                Arc::clone(&tree),
                || true,
            )
            .unwrap()
        };
        assert!(ContextMenuPosition::new([0.125, 20.]).is_none());
        assert!(matches!(
            explicit([5., 7.]).resolve(&other),
            ProgrammaticPopupResolution::Retired
        ));
        assert!(matches!(
            explicit([81., 7.]).resolve(&surface),
            ProgrammaticPopupResolution::OutsideFigure
        ));
        let ProgrammaticPopupResolution::Prepared(explicit) = explicit([5., 7.]).resolve(&surface)
        else {
            panic!("expected the exact Figure viewport to resolve explicit coordinates");
        };
        assert_eq!(explicit.position(), [11., 61.]);
        let receipt = explicit.presentation();
        assert!(
            !surface.did_present_popup(&receipt),
            "mount preparation is not painted evidence"
        );
        let mut geometry = AppFrameGeometry::default();
        geometry.record_context_popup(&explicit, 1 << 8, None, MenuBranches::default());
        assert!(surface.presented(surface.begin(&figure, &scene).unwrap(), geometry));
        assert!(surface.did_present_popup(&receipt));
        let mut geometry = AppFrameGeometry::default();
        geometry.record_context_popup(&explicit, 1 << 8, Some(8), MenuBranches::default());
        let leaf = surface
            .presented_with_gesture(
                surface.begin(&figure, &scene).unwrap(),
                geometry,
                None,
                None,
            )
            .unwrap();
        assert!(leaf.context_attachment().is_none());
        assert!(leaf.programmatic_context().unwrap().shares_lease(&context));
        assert!(leaf.context_interaction().is_none());
        assert!(leaf.is_live());
        // A model-only reorder can leave this exact Figure, surface and
        // acknowledged frame intact. The already-issued click must retire.
        tree.store(false, Ordering::Release);
        assert!(leaf.input.live.load(Ordering::Acquire));
        assert!(!leaf.is_live());
        assert!(!surface.did_present_popup(&receipt));
        surface.invalidate();
        assert!(!surface.did_present_popup(&receipt));
        let mut closed = std::pin::pin!(receipt.observe_closed().unwrap());
        assert_eq!(
            std::future::Future::poll(closed.as_mut(), &mut cx),
            std::task::Poll::Ready(ContextPopupClosure::Retired),
        );
        assert!(surface.presented(surface.begin(&figure, &scene).unwrap(), sample()));
        assert!(!input.matches(&figure, &scene, 3));
    }

    #[test]
    fn a_presented_size_change_issues_without_an_input_region() {
        let surface = AppGeometrySurface::default();
        let figure = GraphicsReceiverRef::issued(GraphicsReceiverKind::Figure { figure: 7 }, 1);
        let scene = GraphicsSceneLease::candidate(7);
        assert!(surface.presented(
            surface.begin(&figure, &scene).unwrap(),
            AppFrameGeometry::default()
        ));
        let size = || {
            let mut geometry = AppFrameGeometry::default();
            geometry.record_choice(
                4,
                GraphicsAppControlChoice::SizeChanged {
                    width: 350.0,
                    height: 370.0,
                },
            );
            geometry
        };
        // A pointer activation of a slot with no input region issues nothing.
        let attempt = surface.begin(&figure, &scene).unwrap();
        assert!(surface
            .presented_with_gesture(attempt, AppFrameGeometry::default(), Some(4), None)
            .is_none());
        let attempt = surface.begin(&figure, &scene).unwrap();
        let gesture = surface
            .presented_with_gesture(attempt, size(), Some(4), None)
            .expect("size change gesture");
        assert_eq!(gesture.slot(), 4);
    }

    #[test]
    fn figure_size_reads_through_routine_redraws_and_follows_a_resize() {
        let surface = AppGeometrySurface::default();
        let figure = GraphicsReceiverRef::issued(GraphicsReceiverKind::Figure { figure: 7 }, 1);
        let scene = GraphicsSceneLease::candidate(7);
        assert_eq!(surface.read_figure_size(&figure, &scene), None);
        let present = |rect| {
            let mut geometry = AppFrameGeometry::default();
            geometry.record_figure_viewport(rect);
            assert!(surface.presented(surface.begin(&figure, &scene).unwrap(), geometry));
        };
        present([0., 0., 700., 460.]);
        assert_eq!(
            surface.read_figure_size(&figure, &scene),
            Some([700., 460.])
        );
        // A redraw that has begun but not yet presented keeps the last size.
        let _attempt = surface.begin(&figure, &scene).unwrap();
        assert_eq!(
            surface.read_figure_size(&figure, &scene),
            Some([700., 460.])
        );
        present([0., 0., 900., 650.]);
        assert_eq!(
            surface.read_figure_size(&figure, &scene),
            Some([900., 650.])
        );
        let other = GraphicsSceneLease::candidate(8);
        assert_eq!(surface.read_figure_size(&figure, &other), None);
    }

    #[test]
    fn editor_focus_requires_an_exact_presented_receiver_and_fences_commit() {
        use runmat_value::GraphicsAppEditorCommit;

        let surface = AppGeometrySurface::default();
        let figure = GraphicsReceiverRef::issued(GraphicsReceiverKind::Figure { figure: 7 }, 1);
        let kind = GraphicsReceiverKind::AppControl { figure: 7, slot: 2 };
        let control = GraphicsReceiverRef::issued(kind, 2);
        let stale = GraphicsReceiverRef::issued(kind, 2);
        let scene = GraphicsSceneLease::candidate(7);
        let attempt = surface.begin(&figure, &scene).unwrap();
        assert!(surface.focus_editor(&figure, &scene, &control).is_none());
        let sample = || {
            let mut geometry = AppFrameGeometry::default();
            assert!(geometry.record_editor(control.clone(), [0.0, 0.0, 12.0, 24.0]));
            assert!(!geometry.record_editor(stale.clone(), [0.0, 0.0, 12.0, 24.0]));
            geometry
        };
        assert!(surface.presented(attempt, sample()));
        assert!(surface.focus_editor(&figure, &scene, &stale).is_none());

        let focus = surface.focus_editor(&figure, &scene, &control).unwrap();
        let draft = focus.draft("uncommitted").unwrap();
        let draft = draft.receipt();
        assert!(draft.is_admissible());
        let redraw = surface.begin(&figure, &scene).unwrap();
        assert!(surface.presented(redraw, sample()));
        assert!(draft.is_live());
        focus.cancel();
        assert!(!draft.is_live());

        let focus = surface.focus_editor(&figure, &scene, &control).unwrap();
        let draft = focus.draft("edited").unwrap();
        let draft = draft.receipt();
        let commit = focus
            .commit("edited", GraphicsAppEditorCommit::Blur)
            .unwrap();
        let commit = commit.receipt();
        assert!(!draft.is_admissible());
        assert!(draft.is_live(), "an earlier queued draft can drain first");
        let next_focus = surface.focus_editor(&figure, &scene, &control).unwrap();
        assert!(
            commit.begin_dispatch(),
            "a real blur can finish after focus moves"
        );
        assert!(!commit.begin_dispatch());
        assert!(commit.is_queued_or_dispatching());
        assert!(!draft.is_live());
        let pending_commit = next_focus
            .commit("another edit", GraphicsAppEditorCommit::Enter)
            .unwrap();
        let replacement = GraphicsSceneLease::candidate(7);
        let attempt = surface.begin(&figure, &replacement).unwrap();
        assert!(surface.presented(attempt, AppFrameGeometry::default()));
        assert!(!pending_commit.receipt().begin_dispatch());
        assert!(surface
            .focus_editor(&figure, &replacement, &control)
            .is_none());
    }

    #[test]
    fn browser_editor_hit_uses_clipped_topmost_acknowledged_region() {
        let surface = AppGeometrySurface::default();
        let figure = GraphicsReceiverRef::issued(GraphicsReceiverKind::Figure { figure: 7 }, 1);
        let control =
            GraphicsReceiverRef::issued(GraphicsReceiverKind::AppControl { figure: 7, slot: 2 }, 2);
        let scene = GraphicsSceneLease::candidate(7);
        let bounds = [2., 4., 44., 24.];
        let attempt = surface.begin(&figure, &scene).unwrap();
        assert!(surface
            .focus_editor_at(&figure, &scene, [10., 10.])
            .is_none());
        let mut geometry = AppFrameGeometry::default();
        assert!(geometry.record_editor(control.clone(), bounds));
        geometry.record_input(2, bounds);
        geometry.record_input(5, [12., 8., 20., 16.]);
        #[cfg(feature = "egui-overlay")]
        let secondary = |geometry: &mut AppFrameGeometry| {
            geometry.secondary.set_viewport([0., 0., 100., 45.]);
            assert!(geometry.record_secondary_editor(2, bounds));
        };
        #[cfg(feature = "egui-overlay")]
        secondary(&mut geometry);
        assert!(surface.presented(attempt, geometry));
        assert!(surface
            .focus_editor_at(&figure, &scene, [44., 15.])
            .is_none());
        assert!(surface
            .focus_editor_at(&figure, &scene, [15., 12.])
            .is_none());
        let (focus, rect) = surface
            .focus_editor_at(&figure, &scene, [30., 15.])
            .unwrap();
        assert_eq!(rect, bounds);
        assert!(focus.control().shares_lease(&control));
        assert!(surface.owns_editor_focus(&focus));
        assert!(!AppGeometrySurface::default().owns_editor_focus(&focus));
        let next = GraphicsSceneLease::candidate(7);
        let previous = focus.draft("before redraw").unwrap();
        let original_focus = focus.open_receipt().unwrap();
        #[cfg(feature = "egui-overlay")]
        let mut pending_popup = {
            let key = surface.editor_context_from_focus(&original_focus).unwrap();
            assert_eq!(key.target(), SecondaryTarget::AppEditor(control.clone()));
            assert_eq!(key.position(), [23., 14.]);
            assert!(key.interaction_coordinates().is_none());
            let mut geometry = AppFrameGeometry::default();
            assert!(geometry.record_editor(control.clone(), bounds));
            secondary(&mut geometry);
            let point = [30., 15.];
            geometry.secondary_contacts = SecondaryContacts::selected();
            geometry
                .secondary_contacts
                .push(SecondaryContact::Press(point));
            geometry.secondary_contacts.push(SecondaryContact::Release {
                point,
                clicked: true,
            });
            assert!(surface.presented(surface.begin(&figure, &scene).unwrap(), geometry));
            let trigger = surface.take_secondary_click(&figure, &scene).unwrap();
            let (anchor, opening) = trigger
                .prepare_opening_for(
                    ContextPopupAttachment {
                        figure: figure.clone(),
                        target: control.clone(),
                        menu: GraphicsReceiverRef::issued(GraphicsReceiverKind::Menu, 4),
                        menu_slot: 4,
                    },
                    Some(&original_focus),
                )
                .unwrap();
            assert!(opening.is_live());
            assert!(opening
                .opening_editor()
                .unwrap()
                .control()
                .shares_lease(&control));
            let successor = next.clone();
            ContextPopupOpening::new(
                anchor,
                async move {
                    Some(ContextPopupProjection {
                        scene: successor,
                        rows: vec![super::super::menu_bar::MenuBarItem {
                            slot: 5,
                            parent_slot: None,
                            text: "Changed row".into(),
                            tooltip: String::new(),
                            foreground: None,
                            accelerator: None,
                            has_callback: false,
                            visible: true,
                            enabled: true,
                            checked: false,
                            separator: false,
                        }],
                        attachment_matches: Box::new(|| true),
                    })
                },
                || {},
            )
        };
        let continuation = surface
            .prepare_editor_successor(&original_focus, &next)
            .unwrap();
        assert!(surface.preserves_editor_on(&figure, &next));
        let attempt = surface.begin(&figure, &next).unwrap();
        assert!(
            !previous.receipt().is_live(),
            "old work cannot cross scenes"
        );
        assert!(focus.draft("before acknowledgement").is_none());
        assert!(!continuation.retained_focus());
        let other =
            GraphicsReceiverRef::issued(GraphicsReceiverKind::AppControl { figure: 7, slot: 3 }, 3);
        let mut geometry = AppFrameGeometry::default();
        assert!(geometry.record_editor(control.clone(), bounds));
        assert!(geometry.record_editor(other.clone(), [50., 4., 96., 24.]));
        #[cfg(feature = "egui-overlay")]
        secondary(&mut geometry);
        assert!(surface.presented(attempt, geometry));
        assert!(continuation.retained_focus());
        assert!(surface.owns_editor_focus(&focus));
        assert!(focus.scene().shares_lease(&next));
        #[cfg(feature = "egui-overlay")]
        {
            use std::task::{Context, Poll, Waker};
            assert!(surface.editor_context_from_focus(&original_focus).is_none());
            assert!(surface
                .editor_context_from_focus(&focus.open_receipt().unwrap())
                .is_some());
            assert!(matches!(
                pending_popup.poll(&surface, &mut Context::from_waker(Waker::noop())),
                Poll::Ready(Some(_))
            ));
        }
        let later = focus.draft("after redraw").unwrap();
        assert!(later.receipt().scene().shares_lease(&next));
        let stolen = GraphicsSceneLease::candidate(7);
        let continuation = surface
            .prepare_editor_successor(later.receipt(), &stolen)
            .unwrap();
        let other_focus = surface.focus_editor(&figure, &next, &other).unwrap();
        assert!(surface.owns_editor_focus(&other_focus));
        assert!(!surface.preserves_editor_on(&figure, &stolen));
        let attempt = surface.begin(&figure, &stolen).unwrap();
        let mut geometry = AppFrameGeometry::default();
        assert!(geometry.record_editor(control.clone(), bounds));
        assert!(surface.presented(attempt, geometry));
        assert!(!continuation.retained_focus());
        assert!(focus.draft("cannot steal").is_none());
        let moved = GraphicsSceneLease::candidate(7);
        let moved_focus = surface.focus_editor(&figure, &stolen, &control).unwrap();
        let draft = moved_focus.draft("still on the old bounds").unwrap();
        let continuation = surface
            .prepare_editor_successor(draft.receipt(), &moved)
            .unwrap();
        let attempt = surface.begin(&figure, &moved).unwrap();
        let mut geometry = AppFrameGeometry::default();
        assert!(geometry.record_editor(control.clone(), [3., 4., 44., 24.]));
        assert!(surface.presented(attempt, geometry));
        assert!(!continuation.retained_focus());
        assert!(!surface.owns_editor_focus(&moved_focus));
        // Equal bounds and the same receiver are insufficient after input
        // mode changes. The original draft cannot inherit the new lease.
        use crate::plots::app_control::AppEditorInputMode;
        let same_bounds = [3., 4., 44., 24.];
        let prior = surface.focus_editor(&figure, &moved, &control).unwrap();
        assert!(prior.draft("one\ntwo").is_none());
        let draft = prior.draft("one").unwrap();
        let changed_mode = GraphicsSceneLease::candidate(7);
        let continuation = surface
            .prepare_editor_successor(draft.receipt(), &changed_mode)
            .unwrap();
        let attempt = surface.begin(&figure, &changed_mode).unwrap();
        let mut geometry = AppFrameGeometry::default();
        assert!(geometry.record_editor_with_mode(
            control.clone(),
            same_bounds,
            AppEditorInputMode::Multiline
        ));
        assert!(surface.presented(attempt, geometry));
        assert!(!continuation.retained_focus());
        assert!(prior.draft("old owner").is_none());
        let multiline = surface
            .focus_editor(&figure, &changed_mode, &control)
            .unwrap();
        assert!(multiline.draft("one\ntwo").is_some());
        assert!(multiline.draft("one\0two").is_none());
        assert!(multiline
            .draft(&"é".repeat(crate::plots::app_control::MAX_APP_CONTROL_TEXT_BYTES / 2 + 1))
            .is_none());
        surface.invalidate();
        assert!(!surface.owns_editor_focus(&multiline));
        assert!(!surface.owns_editor_focus(&focus));
    }
}
