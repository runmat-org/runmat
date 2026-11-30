//! Actual clipped secondary hit samples from the selected app painter.

#[cfg(feature = "egui-overlay")]
use super::AppEditorReceipt;
use super::{InputIdentity, SurfaceState};
use crate::plots::menu_bar::{MenuBarFrame, MenuBarItem};
#[cfg(any(feature = "egui-overlay", test))]
use runmat_value::ContextTableInteraction;
use runmat_value::{
    ContextInteractionCoordinates, GraphicsReceiverKind, GraphicsReceiverRef, GraphicsSceneLease,
};
use std::future::Future;
#[cfg(feature = "egui-overlay")]
use std::pin::Pin;
use std::sync::{
    atomic::{AtomicBool, AtomicU8, Ordering},
    Arc, Weak,
};
use std::task::{Context, Poll, Waker};

#[cfg(any(feature = "egui-overlay", test))]
const MAX_REGIONS: usize = 256;
type Point = [f32; 2];
type Rect = [f32; 4];

/// Coordinates inside one already acknowledged Figure scene. The Runtime
/// still resolves the current exact control receiver and menu attachment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SecondaryTarget {
    Figure,
    Axes(usize),
    /// A direct Line viewport needs the actual opaque renderer receipt.
    LineAxes(usize),
    AppControl(u32),
    /// The painted editor carries its exact receiver, not a reused slot.
    AppEditor(GraphicsReceiverRef),
    UiTable(u32),
}

/// One physical context gesture on the same selected frame. Pointer gestures
/// prove both contacts; keyboard gestures prove the actual focused widget.
#[derive(Debug)]
pub struct PresentedContextTrigger {
    pub(super) figure: GraphicsReceiverRef,
    pub(super) scene: GraphicsSceneLease,
    pub(super) input: Arc<InputIdentity>,
    pub(super) surface: Weak<SurfaceState>,
    pub(super) frame: Arc<()>,
    pub(super) hit: Hit,
    #[cfg(feature = "egui-overlay")]
    pub(super) focused: bool,
    pub(super) painted_lines: Option<Vec<crate::core::FigureSeriesPrimitive>>,
}

#[cfg(all(
    feature = "egui-overlay",
    any(test, all(feature = "web", target_arch = "wasm32"))
))]
impl super::AppGeometrySurface {
    /// The actual Browser DOM focus has no egui keyboard focus ID. Admit its
    /// own live editor and last painted, topmost region directly.
    pub(crate) fn editor_context_from_focus(
        &self,
        receipt: &AppEditorReceipt,
    ) -> Option<PresentedContextTrigger> {
        let current = self.0 .0.lock().expect("app geometry surface poisoned");
        let frame = current.as_ref()?;
        let point = receipt.open_focus_center(frame)?;
        let target = frame.presented.as_ref()?.secondary.target(point)?;
        if !matches!(&target, SecondaryTarget::AppEditor(control)
            if control.shares_lease(receipt.control()))
        {
            return None;
        }
        Some(PresentedContextTrigger {
            figure: frame.figure.clone(),
            scene: frame.scene.clone(),
            input: frame.input.clone(),
            surface: Arc::downgrade(&self.0),
            frame: frame.attempt.clone(),
            hit: Hit {
                target,
                point,
                interaction: None,
                table: None,
                line: None,
            },
            // Only native/egui focus has a focused widget record. The DOM
            // route revalidates the exact editor receipt instead.
            focused: false,
            painted_lines: None,
        })
    }
}

impl PresentedContextTrigger {
    pub fn figure(&self) -> &GraphicsReceiverRef {
        &self.figure
    }
    pub fn scene(&self) -> &GraphicsSceneLease {
        &self.scene
    }
    pub fn target(&self) -> SecondaryTarget {
        self.hit.target.clone()
    }
    pub fn painted_lines(&self) -> Option<&[crate::core::FigureSeriesPrimitive]> {
        self.painted_lines.as_deref()
    }
    /// Position in renderer logical points, top-left origin. Language event
    /// coordinates need their own qualified conversion at the presenter.
    pub fn position(&self) -> [f32; 2] {
        self.hit.point
    }
    pub fn interaction_coordinates(&self) -> Option<ContextInteractionCoordinates> {
        self.hit.interaction
    }
    pub fn is_live(&self) -> bool {
        let Some(surface) = self.surface.upgrade() else {
            return false;
        };
        let current = surface.0.lock().expect("app geometry surface poisoned");
        current.as_ref().is_some_and(|frame| {
            Arc::ptr_eq(&frame.attempt, &self.frame)
                && Arc::ptr_eq(&frame.input, &self.input)
                && self.input.live.load(Ordering::Acquire)
        })
    }

    /// A physical secondary receipt can be used for one command-before-paint
    /// opening, or mounted directly when no opening callback is installed.
    #[cfg(feature = "egui-overlay")]
    fn into_opening_gesture(
        self,
        attachment: ContextPopupAttachment,
        live: Arc<AtomicBool>,
        veto: ContextPopupOpeningVeto,
        editor: Option<AppEditorReceipt>,
    ) -> Option<super::AppSurfaceGesture> {
        if !self.accepts_attachment(&attachment) || !self.is_live() {
            return None;
        }
        Some(super::AppSurfaceGesture {
            figure: self.figure,
            scene: self.scene,
            slot: attachment.menu_slot,
            origin: super::GestureOrigin::ContextOpening {
                attachment,
                interaction: self.hit.interaction,
                live,
                veto,
                editor,
            },
            input: self.input,
        })
    }

    #[cfg(feature = "egui-overlay")]
    pub fn prepare_opening(
        self,
        attachment: ContextPopupAttachment,
    ) -> Option<(ContextPopupAnchor, super::AppSurfaceGesture)> {
        self.prepare_opening_for(attachment, None)
    }

    #[cfg(feature = "egui-overlay")]
    pub fn matches_open_editor(&self, receipt: &AppEditorReceipt) -> bool {
        if !matches!(&self.hit.target, SecondaryTarget::AppEditor(control)
            if control.shares_lease(receipt.control()))
        {
            return false;
        }
        self.surface.upgrade().is_some_and(|surface| {
            let current = surface.0.lock().expect("app geometry surface poisoned");
            current.as_ref().is_some_and(|frame| {
                Arc::ptr_eq(&frame.attempt, &self.frame)
                    && frame.editor.as_ref().is_some_and(|editor| {
                        receipt.owns_open_focus(&frame.figure, &frame.scene, &frame.input, editor)
                    })
                    && receipt.editor_remained_in(frame)
            })
        })
    }

    #[cfg(feature = "egui-overlay")]
    pub fn prepare_opening_for(
        self,
        attachment: ContextPopupAttachment,
        editor: Option<&AppEditorReceipt>,
    ) -> Option<(ContextPopupAnchor, super::AppSurfaceGesture)> {
        if editor.is_some_and(|receipt| !self.matches_open_editor(receipt)) {
            return None;
        }
        let surface = self.surface.upgrade()?;
        let live = Arc::new(AtomicBool::new(true));
        let veto = ContextPopupOpeningVeto {
            menu: attachment.menu.clone(),
            live: live.clone(),
            suppressed: Arc::new(AtomicBool::new(false)),
        };
        let anchor = {
            let current = surface.0.lock().expect("app geometry surface poisoned");
            let frame = current.as_ref().filter(|frame| {
                Arc::ptr_eq(&frame.attempt, &self.frame)
                    && Arc::ptr_eq(&frame.input, &self.input)
                    && self.input.live.load(Ordering::Acquire)
            })?;
            let viewport = frame.presented.as_ref()?.secondary.viewport?;
            ContextPopupAnchor {
                surface: self.surface.clone(),
                viewport,
                viewport_generation: surface.1.load(Ordering::Acquire),
                figure: self.figure.clone(),
                opening_frame: self.frame.clone(),
                hit: self.hit.clone(),
                focused: self.focused,
                attachment: attachment.clone(),
                live: live.clone(),
                veto: veto.clone(),
                editor: editor.cloned(),
            }
        };
        Some((
            anchor,
            self.into_opening_gesture(attachment, live, veto, editor.cloned())?,
        ))
    }

    #[cfg(not(feature = "egui-overlay"))]
    pub fn prepare_opening(
        self,
        _attachment: ContextPopupAttachment,
    ) -> Option<(ContextPopupAnchor, super::AppSurfaceGesture)> {
        None
    }

    fn accepts_attachment(&self, attachment: &ContextPopupAttachment) -> bool {
        let figure = self.scene.figure();
        let target_matches = match &self.hit.target {
            SecondaryTarget::Figure => attachment.target.shares_lease(&self.figure),
            SecondaryTarget::Axes(index) => {
                attachment.target.kind() == (GraphicsReceiverKind::Axes { figure, index: *index })
                    // Only the Runtime attachment owner can select the exact
                    // Figure when the physical Axes passes the event through.
                    || attachment.target.shares_lease(&self.figure)
            }
            SecondaryTarget::LineAxes(index) => {
                self.painted_lines.is_some()
                    && (attachment.target.kind()
                        == (GraphicsReceiverKind::Axes {
                            figure,
                            index: *index,
                        })
                        || matches!(
                            attachment.target.kind(),
                            GraphicsReceiverKind::PlotChild { .. }
                        )
                        || attachment.target.shares_lease(&self.figure))
            }
            SecondaryTarget::AppControl(slot) => {
                attachment.target.kind()
                    == (GraphicsReceiverKind::AppControl {
                        figure,
                        slot: *slot,
                    })
            }
            SecondaryTarget::AppEditor(control) => attachment.target.shares_lease(control),
            SecondaryTarget::UiTable(id) => {
                attachment.target.kind() == (GraphicsReceiverKind::UiTable { figure, id: *id })
            }
        };
        target_matches
            && attachment.figure.shares_lease(&self.figure)
            && attachment.menu.kind() == GraphicsReceiverKind::Menu
            && attachment.menu_slot < crate::plots::menu_bar::MAX_MENU_ITEMS
    }
}

/// Trusted adapter for exact selected renderer input. User code runs only on
/// the Runtime's callback queue; the renderer sees no callable.
pub type ContextPopupResolver =
    Arc<dyn Fn(PresentedContextTrigger) -> Option<ContextPopupRequest> + Send + Sync>;

/// The Browser may resolve one already presented frame with a same-lane
/// execution grant. No resolver or execution grant is stored in the renderer.
pub type ScopedContextPopupResolver<'a> =
    dyn Fn(PresentedContextTrigger) -> Option<ContextPopupRequest> + 'a;

#[allow(clippy::large_enum_variant)]
pub enum ContextPopupRequest {
    Ready(ContextPopup),
    Opening(ContextPopupOpening),
}

/// Same-surface continuation from a submitted release frame. A newer frame
/// or input, viewport retirement, or dropping the Browser handle abandons it
/// before any callback request can be admitted.
#[cfg(all(
    feature = "egui-overlay",
    any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "web", target_arch = "wasm32")
    )
))]
pub(crate) struct PendingLineContext {
    trigger: Option<PresentedContextTrigger>,
    future: Pin<
        Box<
            dyn Future<
                Output = Result<
                    Vec<crate::core::FigureSeriesPrimitive>,
                    crate::core::plot_renderer::LineFragmentSampleError,
                >,
            >,
        >,
    >,
    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    access: runmat_accelerate_api::WgpuDeviceAccess,
    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    deadline: runmat_time::Instant,
}

/// One Browser input owns this exact observation until it settles or drops.
#[cfg(target_arch = "wasm32")]
pub struct ContextLinePickingHandle {
    #[cfg(all(feature = "web", feature = "egui-overlay"))]
    identity: Arc<()>,
    #[cfg(all(feature = "web", feature = "egui-overlay"))]
    pending: std::cell::RefCell<Option<PendingLineContext>>,
}

#[cfg(target_arch = "wasm32")]
pub enum ContextLinePickingResult {
    Settled(bool),
    Opening(ContextPopupOpeningHandle),
}

#[cfg(all(target_arch = "wasm32", feature = "web", feature = "egui-overlay"))]
impl ContextLinePickingHandle {
    pub(crate) fn belongs_to(&self, identity: &Weak<()>) -> bool {
        Weak::ptr_eq(&Arc::downgrade(&self.identity), identity)
    }

    pub(crate) fn poll(&self, cx: &mut Context<'_>) -> Poll<Option<PresentedContextTrigger>> {
        let mut pending = self.pending.borrow_mut();
        let result = match pending.as_mut() {
            Some(pending) => pending.poll(cx),
            None => Poll::Ready(None),
        };
        if result.is_ready() {
            pending.take();
        }
        result
    }

    pub(crate) fn retire(&self) {
        self.pending.borrow_mut().take();
    }
}

#[cfg(all(
    feature = "egui-overlay",
    any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "web", target_arch = "wasm32")
    )
))]
impl PendingLineContext {
    pub(crate) fn new(
        trigger: PresentedContextTrigger,
        pending: crate::core::plot_renderer::PendingLineFragment,
    ) -> Option<Self> {
        if trigger.hit.line?.physical != pending.pixel() {
            return None;
        }
        Some(Self {
            trigger: Some(trigger),
            #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
            access: pending.access(),
            future: Box::pin(pending.read_for_input()),
            #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
            deadline: runmat_time::Instant::now() + std::time::Duration::from_secs(2),
        })
    }

    #[cfg(all(target_arch = "wasm32", feature = "web"))]
    pub(crate) fn into_browser_handle(self) -> (Weak<()>, ContextLinePickingHandle) {
        let identity = Arc::new(());
        (
            Arc::downgrade(&identity),
            ContextLinePickingHandle {
                identity,
                pending: std::cell::RefCell::new(Some(self)),
            },
        )
    }

    pub(crate) fn poll(&mut self, cx: &mut Context<'_>) -> Poll<Option<PresentedContextTrigger>> {
        if !self
            .trigger
            .as_ref()
            .is_some_and(PresentedContextTrigger::is_live)
        {
            return Poll::Ready(None);
        }
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        {
            if runmat_time::Instant::now() >= self.deadline {
                return Poll::Ready(None);
            }
            self.access.poll(wgpu::Maintain::Poll);
        }
        let Poll::Ready(drawn) = self.future.as_mut().poll(cx) else {
            return Poll::Pending;
        };
        let mut trigger = self
            .trigger
            .take()
            .expect("live unfinished sampling trigger");
        let Ok(drawn) = drawn else {
            return Poll::Ready(None);
        };
        if !trigger.is_live() {
            return Poll::Ready(None);
        }
        trigger.painted_lines = Some(drawn);
        Poll::Ready(Some(trigger))
    }
}

/// Bounded waiting state owned by the render surface, never by a numeric
/// figure coordinate. Dropping it retires the original callback ticket.
pub struct ContextPopupOpening {
    #[cfg(feature = "egui-overlay")]
    anchor: Option<ContextPopupAnchor>,
    #[cfg(feature = "egui-overlay")]
    projection: Pin<Box<dyn Future<Output = Option<ContextPopupProjection>> + Send>>,
    #[cfg(all(feature = "egui-overlay", any(test, target_arch = "wasm32")))]
    retire_queued: Option<Box<dyn FnOnce() + Send>>,
}

/// Life of the one selected browser request. Dropping the caller before
/// dispatch excludes the callback; dropping it later still prevents paint.
pub struct ContextPopupOpeningHandle {
    live: Arc<AtomicBool>,
    retire_queued: Option<Box<dyn FnOnce() + Send>>,
}

/// One admitted opening callback can veto its own popup without retiring
/// the callback's own gesture or cancelling a different opening request.
#[derive(Clone, Debug)]
pub struct ContextPopupOpeningVeto {
    menu: GraphicsReceiverRef,
    live: Arc<AtomicBool>,
    suppressed: Arc<AtomicBool>,
}

impl ContextPopupOpeningVeto {
    pub fn suppress(&self, menu: &GraphicsReceiverRef) -> bool {
        if !self.menu.shares_lease(menu) || !self.live.load(Ordering::Acquire) {
            return false;
        }
        self.suppressed.store(true, Ordering::Release);
        true
    }
}

impl Drop for ContextPopupOpeningHandle {
    fn drop(&mut self) {
        self.live.store(false, Ordering::Release);
        if let Some(retire) = self.retire_queued.take() {
            retire();
        }
    }
}

/// The actual viewport and hit retained across a selected scene successor.
#[cfg(feature = "egui-overlay")]
pub struct ContextPopupAnchor {
    surface: Weak<SurfaceState>,
    viewport: [f32; 4],
    viewport_generation: u64,
    figure: GraphicsReceiverRef,
    opening_frame: Arc<()>,
    hit: Hit,
    focused: bool,
    attachment: ContextPopupAttachment,
    live: Arc<AtomicBool>,
    veto: ContextPopupOpeningVeto,
    editor: Option<AppEditorReceipt>,
}

#[cfg(not(feature = "egui-overlay"))]
pub enum ContextPopupAnchor {}

/// Runtime-validated rows for the callback queue's exact final scene.
pub struct ContextPopupProjection {
    pub scene: GraphicsSceneLease,
    pub rows: Vec<MenuBarItem>,
    pub attachment_matches: Box<dyn Fn() -> bool + Send + Sync>,
}

impl ContextPopupOpening {
    pub fn new(
        anchor: ContextPopupAnchor,
        projection: impl Future<Output = Option<ContextPopupProjection>> + Send + 'static,
        retire_queued: impl FnOnce() + Send + 'static,
    ) -> Self {
        #[cfg(not(all(feature = "egui-overlay", any(test, target_arch = "wasm32"))))]
        let _ = retire_queued;
        #[cfg(feature = "egui-overlay")]
        return Self {
            anchor: Some(anchor),
            projection: Box::pin(projection),
            #[cfg(all(feature = "egui-overlay", any(test, target_arch = "wasm32")))]
            retire_queued: Some(Box::new(retire_queued)),
        };
        #[cfg(not(feature = "egui-overlay"))]
        {
            let _ = projection;
            match anchor {}
        }
    }

    #[cfg(all(feature = "egui-overlay", any(test, target_arch = "wasm32")))]
    pub(crate) fn take_browser_handle(&mut self) -> Option<ContextPopupOpeningHandle> {
        Some(ContextPopupOpeningHandle {
            live: self.anchor.as_ref()?.live.clone(),
            retire_queued: Some(self.retire_queued.take()?),
        })
    }

    #[cfg(all(feature = "egui-overlay", any(test, target_arch = "wasm32")))]
    pub(crate) fn owns_browser_handle(&self, handle: &ContextPopupOpeningHandle) -> bool {
        self.anchor
            .as_ref()
            .is_some_and(|anchor| Arc::ptr_eq(&anchor.live, &handle.live))
    }

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn poll(
        &mut self,
        renderer: &super::AppGeometrySurface,
        cx: &mut Context<'_>,
    ) -> Poll<Option<ContextPopup>> {
        let Some(anchor) = self.anchor.as_ref() else {
            return Poll::Ready(None);
        };
        let Some(surface) = anchor.surface.upgrade().filter(|surface| {
            Arc::ptr_eq(surface, &renderer.0)
                && surface.1.load(Ordering::Acquire) == anchor.viewport_generation
                && anchor.live.load(Ordering::Acquire)
        }) else {
            self.anchor = None;
            return Poll::Ready(None);
        };
        let Poll::Ready(projection) = self.projection.as_mut().poll(cx) else {
            return Poll::Pending;
        };
        let anchor = self
            .anchor
            .take()
            .expect("opening anchor retained while polling");
        if anchor.veto.suppressed.load(Ordering::Acquire) {
            return Poll::Ready(None);
        }
        let popup = projection.and_then(|projection| {
            if !(projection.attachment_matches)() || !has_visible_items(&projection.rows) {
                return None;
            }
            let (input, mounting_frame) = {
                let current = surface.0.lock().expect("app geometry surface poisoned");
                let frame = current.as_ref().filter(|frame| {
                    surface.1.load(Ordering::Acquire) == anchor.viewport_generation
                        && anchor.live.load(Ordering::Acquire)
                        && frame.figure.shares_lease(&anchor.figure)
                        && frame.scene.shares_lease(&projection.scene)
                        && frame.input.live.load(Ordering::Acquire)
                        && anchor
                            .editor
                            .as_ref()
                            .is_none_or(|editor| editor.editor_remained_in(frame))
                })?;
                let presented = &frame.presented.as_ref()?.secondary;
                if presented.viewport != Some(anchor.viewport)
                    || presented.target(anchor.hit.point).as_ref() != Some(&anchor.hit.target)
                    || anchor
                        .hit
                        .line
                        .is_some_and(|line| presented.line_camera != Some(line.camera))
                    || (anchor.focused
                        && !presented.focused_at(anchor.hit.point, &anchor.hit.target))
                {
                    return None;
                }
                (frame.input.clone(), frame.attempt.clone())
            };
            Some(ContextPopup {
                identity: ContextPopupIdentity {
                    opening_frame: anchor.opening_frame,
                    input,
                    source: ContextPopupSource::Attached(anchor.attachment),
                    interaction: anchor.hit.interaction,
                    programmatic_tree: None,
                    visibility: Default::default(),
                },
                mounting_frame,
                surface: anchor.surface,
                position: anchor.hit.point,
                frame: MenuBarFrame::new(projection.scene, projection.rows)?,
                attachment_matches: projection.attachment_matches,
            })
        });
        Poll::Ready(popup)
    }
}

/// The trusted Runtime's attachment to the exact opening hit. This is not
/// callback authority: only the selected surface can issue a leaf gesture.
#[derive(Clone, Debug)]
pub struct ContextPopupAttachment {
    pub figure: GraphicsReceiverRef,
    pub target: GraphicsReceiverRef,
    pub menu: GraphicsReceiverRef,
    pub menu_slot: u32,
}

/// The physical target of a context interaction or the explicit menu in a
/// programmatic request. An explicit request never creates an attached target.
#[derive(Clone, Debug)]
pub enum ContextPopupSource {
    Attached(ContextPopupAttachment),
    Programmatic { menu: GraphicsReceiverRef },
}

impl ContextPopupSource {
    pub(super) fn menu(&self) -> &GraphicsReceiverRef {
        match self {
            Self::Attached(attachment) => &attachment.menu,
            Self::Programmatic { menu } => menu,
        }
    }
}

/// A validated logical-pixel coordinate measured from the Figure's lower-left.
#[derive(Clone, Copy, Debug)]
pub struct ContextMenuPosition([f64; 2]);

impl ContextMenuPosition {
    pub fn new(position: [f64; 2]) -> Option<Self> {
        position
            .into_iter()
            .all(|value| value.is_finite() && value.fract() == 0.0)
            .then_some(Self(position))
    }
}

/// Runtime-authorized rows of an explicitly selected ContextMenu. No opening
/// callback or input ticket is accepted by the programmatic path.
pub struct ProgrammaticContextPopup {
    figure: GraphicsReceiverRef,
    scene: GraphicsSceneLease,
    menu: GraphicsReceiverRef,
    action: ProgrammaticPopupAction,
    still_owned: Box<dyn Fn() -> bool + Send + Sync>,
}

enum ProgrammaticPopupAction {
    Open(ContextMenuPosition, Vec<MenuBarItem>, Arc<AtomicBool>),
    Withdraw(ContextPopupPresentation),
}

pub enum ProgrammaticPopupResolution {
    Prepared(ContextPopup),
    Withdraw(ContextPopupPresentation),
    OutsideFigure,
    NoVisibleItems,
    Retired,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProgrammaticPopupReceipt {
    Presented,
    Withdrawn,
    OutsideFigure,
    NoVisibleItems,
    Unavailable,
}

impl ProgrammaticContextPopup {
    pub fn figure(&self) -> &GraphicsReceiverRef {
        &self.figure
    }

    pub fn scene(&self) -> &GraphicsSceneLease {
        &self.scene
    }

    pub fn is_current(&self) -> bool {
        if let ProgrammaticPopupAction::Open(_, _, tree) = &self.action {
            if !tree.load(Ordering::Acquire) {
                return false;
            }
        }
        (self.still_owned)()
    }

    pub fn new(
        figure: GraphicsReceiverRef,
        scene: GraphicsSceneLease,
        menu: GraphicsReceiverRef,
        position: ContextMenuPosition,
        rows: Vec<MenuBarItem>,
        tree: Arc<AtomicBool>,
        still_owned: impl Fn() -> bool + Send + Sync + 'static,
    ) -> Option<Self> {
        let number = scene.figure();
        (figure.kind() == (GraphicsReceiverKind::Figure { figure: number })
            && menu.kind() == GraphicsReceiverKind::Menu)
            .then_some(Self {
                figure,
                scene,
                menu,
                action: ProgrammaticPopupAction::Open(position, rows, tree),
                still_owned: Box::new(still_owned),
            })
    }

    pub fn withdraw(
        figure: GraphicsReceiverRef,
        scene: GraphicsSceneLease,
        menu: GraphicsReceiverRef,
        posted: ContextPopupPresentation,
        still_owned: impl Fn() -> bool + Send + Sync + 'static,
    ) -> Option<Self> {
        (figure.kind()
            == (GraphicsReceiverKind::Figure {
                figure: scene.figure(),
            })
            && posted.0.source.menu().shares_lease(&menu))
        .then_some(Self {
            figure,
            scene,
            menu,
            action: ProgrammaticPopupAction::Withdraw(posted),
            still_owned: Box::new(still_owned),
        })
    }

    /// Bind once to the already presented exact Figure. Only the shared
    /// presenter can mount the result and acknowledge its subsequent paint.
    pub fn resolve(self, renderer: &super::AppGeometrySurface) -> ProgrammaticPopupResolution {
        use ProgrammaticPopupResolution::*;
        if !self.is_current() {
            return Retired;
        }
        let (input, mounting_frame, viewport) = {
            let guard = renderer.0 .0.lock().expect("app geometry surface poisoned");
            let Some(frame) = guard.as_ref().filter(|frame| {
                frame.figure.shares_lease(&self.figure)
                    && frame.scene.shares_lease(&self.scene)
                    && frame.input.live.load(Ordering::Acquire)
            }) else {
                return Retired;
            };
            let Some(viewport) = frame
                .presented
                .as_ref()
                .and_then(|frame| frame.layout.figure_viewport)
                .filter(|viewport| valid_rect(*viewport))
            else {
                return Retired;
            };
            (frame.input.clone(), frame.attempt.clone(), viewport)
        };
        let (position, rows, tree) = match self.action {
            ProgrammaticPopupAction::Open(position, rows, tree) => (position, rows, tree),
            ProgrammaticPopupAction::Withdraw(posted) => {
                return if renderer.did_present_popup(&posted) {
                    Withdraw(posted)
                } else {
                    Retired
                };
            }
        };
        #[cfg(not(feature = "egui-overlay"))]
        let _ = mounting_frame;
        let [left, top, right, bottom] = viewport.map(f64::from);
        let [x, y] = position.0;
        if x < 0.0 || y < 0.0 || x > right - left || y > bottom - top {
            return OutsideFigure;
        }
        if !has_visible_items(&rows) {
            return NoVisibleItems;
        }
        let Some(frame) = MenuBarFrame::new(self.scene, rows) else {
            return Retired;
        };
        Prepared(ContextPopup {
            identity: ContextPopupIdentity {
                input,
                opening_frame: Arc::new(()),
                source: ContextPopupSource::Programmatic { menu: self.menu },
                interaction: None,
                programmatic_tree: Some(tree),
                visibility: Default::default(),
            },
            #[cfg(feature = "egui-overlay")]
            mounting_frame,
            surface: Arc::downgrade(&renderer.0),
            position: [(left + x) as f32, (bottom - y) as f32],
            frame,
            attachment_matches: self.still_owned,
        })
    }
}

#[derive(Clone, Debug)]
pub(super) struct ContextPopupIdentity {
    pub(super) opening_frame: Arc<()>,
    pub(super) input: Arc<InputIdentity>,
    pub(super) source: ContextPopupSource,
    pub(super) interaction: Option<ContextInteractionCoordinates>,
    // An unassigned popup can have an edited tree without a Figure scene
    // successor. Carry the painted order's retirement into queued input.
    pub(super) programmatic_tree: Option<Arc<AtomicBool>>,
    pub(super) visibility: Arc<PopupVisibility>,
}

impl ContextPopupIdentity {
    pub(super) fn tree_is_current(&self) -> bool {
        self.programmatic_tree
            .as_ref()
            .is_none_or(|tree| tree.load(Ordering::Acquire))
    }
}

/// Identity of one popup and the acknowledgements from its actual frames.
pub struct ContextPopupPresentation(pub(super) ContextPopupIdentity);

/// An exact Figure was painted; absence is different from no live frame.
pub enum ContextPopupReadback {
    Hidden,
    Posted(ContextPopupPresentation),
}

/// An acknowledged paint that no longer includes this exact popup is
/// different from losing the Figure, viewport or input authority.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ContextPopupClosure {
    Hidden,
    Retired,
}

#[derive(Debug, Default)]
pub(super) struct PopupVisibility {
    state: AtomicU8,
    closed: futures::task::AtomicWaker,
}

impl PopupVisibility {
    const UNPAINTED: u8 = 0;
    const VISIBLE: u8 = 1;
    const HIDDEN: u8 = 2;
    const RETIRED: u8 = 3;

    pub(super) fn acknowledge_visible(&self) -> bool {
        match self.state.compare_exchange(
            Self::UNPAINTED,
            Self::VISIBLE,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) | Err(Self::VISIBLE) => true,
            Err(_) => false,
        }
    }

    pub(super) fn is_visible(&self) -> bool {
        self.state.load(Ordering::Acquire) == Self::VISIBLE
    }

    pub(super) fn is_hidden(&self) -> bool {
        self.state.load(Ordering::Acquire) == Self::HIDDEN
    }

    pub(super) fn close(&self, outcome: ContextPopupClosure) -> Option<Waker> {
        let next = match outcome {
            ContextPopupClosure::Hidden => Self::HIDDEN,
            ContextPopupClosure::Retired => Self::RETIRED,
        };
        self.state
            .compare_exchange(Self::VISIBLE, next, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .and_then(|_| self.closed.take())
    }
}

impl ContextPopupPresentation {
    pub fn shares_opening(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0.opening_frame, &other.0.opening_frame)
            && Arc::ptr_eq(&self.0.visibility, &other.0.visibility)
    }

    /// This observer is only handed out after the selected surface has
    /// acknowledged the popup's pixels. It never drives another frame.
    pub fn observe_closed(self) -> Option<impl Future<Output = ContextPopupClosure>> {
        let visibility = self.0.visibility;
        (visibility.state.load(Ordering::Acquire) != PopupVisibility::UNPAINTED)
            .then_some(PopupClosureObserver(visibility))
    }
}

struct PopupClosureObserver(Arc<PopupVisibility>);

impl Future for PopupClosureObserver {
    type Output = ContextPopupClosure;

    fn poll(self: std::pin::Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let visibility = &self.0;
        let disposition = || match visibility.state.load(Ordering::Acquire) {
            PopupVisibility::HIDDEN => Poll::Ready(ContextPopupClosure::Hidden),
            PopupVisibility::RETIRED => Poll::Ready(ContextPopupClosure::Retired),
            _ => Poll::Pending,
        };
        if let ready @ Poll::Ready(_) = disposition() {
            return ready;
        }
        visibility.closed.register(cx.waker());
        let result = disposition();
        if result.is_ready() {
            drop(visibility.closed.take());
        }
        result
    }
}

impl Drop for PopupClosureObserver {
    fn drop(&mut self) {
        drop(self.0.closed.take());
    }
}

pub struct ContextPopup {
    identity: ContextPopupIdentity,
    #[cfg(feature = "egui-overlay")]
    mounting_frame: Arc<()>,
    surface: Weak<SurfaceState>,
    position: [f32; 2],
    frame: MenuBarFrame,
    attachment_matches: Box<dyn Fn() -> bool + Send + Sync>,
}

impl ContextPopup {
    pub fn presentation(&self) -> ContextPopupPresentation {
        ContextPopupPresentation(self.identity.clone())
    }

    pub fn from_presented_trigger(
        click: PresentedContextTrigger,
        attachment: ContextPopupAttachment,
        rows: Vec<MenuBarItem>,
        attachment_matches: impl Fn() -> bool + Send + Sync + 'static,
    ) -> Option<Self> {
        if !click.accepts_attachment(&attachment)
            || !click.is_live()
            || !attachment_matches()
            || !has_visible_items(&rows)
        {
            return None;
        }
        let frame = MenuBarFrame::new(click.scene.clone(), rows)?;
        Some(Self {
            identity: ContextPopupIdentity {
                input: click.input,
                opening_frame: click.frame.clone(),
                source: ContextPopupSource::Attached(attachment),
                interaction: click.hit.interaction,
                programmatic_tree: None,
                visibility: Default::default(),
            },
            #[cfg(feature = "egui-overlay")]
            mounting_frame: click.frame,
            surface: click.surface,
            position: click.hit.point,
            frame,
            attachment_matches: Box::new(attachment_matches),
        })
    }

    pub fn position(&self) -> [f32; 2] {
        self.position
    }
    pub fn rows(&self) -> &[MenuBarItem] {
        self.frame.items()
    }
    pub fn is_current(&self) -> bool {
        self.surface.strong_count() > 0
            && self.identity.input.live.load(Ordering::Acquire)
            && self.identity.tree_is_current()
            && (self.attachment_matches)()
    }

    #[cfg(any(feature = "egui-overlay", test))]
    pub(super) fn identity(&self) -> &ContextPopupIdentity {
        &self.identity
    }

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn belongs_to(&self, renderer: &super::AppGeometrySurface) -> bool {
        let Some(surface) = self
            .surface
            .upgrade()
            .filter(|owner| Arc::ptr_eq(owner, &renderer.0))
        else {
            return false;
        };
        let exact_frame = surface
            .0
            .lock()
            .expect("app geometry surface poisoned")
            .as_ref()
            .is_some_and(|frame| {
                Arc::ptr_eq(&frame.attempt, &self.mounting_frame)
                    && Arc::ptr_eq(&frame.input, &self.identity.input)
            });
        exact_frame && self.is_current()
    }
}

fn has_visible_items(rows: &[MenuBarItem]) -> bool {
    rows.iter()
        .any(|row| row.parent_slot.is_none() && row.visible)
}

#[cfg(any(feature = "egui-overlay", test))]
#[derive(Debug, Default)]
pub(crate) struct SecondaryMap {
    viewport: Option<Rect>,
    // Paint back to front. None is a blocker, not an absent target.
    regions: Vec<PaintedRegion>,
    #[cfg(feature = "egui-overlay")]
    grid_scroll_owner: Option<u32>,
    overflowed: bool,
    focused: Option<(Point, SecondaryTarget)>,
    ambiguous_focus: bool,
    pub(crate) line_camera: Option<LineContactCamera>,
}

#[cfg(any(feature = "egui-overlay", test))]
#[derive(Debug)]
struct PaintedRegion {
    rect: Rect,
    context: Option<SecondaryRegion>,
    grid_axes: Option<(usize, Option<Rect>)>,
    /// The plot box of the Axes painted here, outside an app grid.
    axes: Option<usize>,
    #[cfg(feature = "egui-overlay")]
    grid_scroll_owner: Option<u32>,
}

/// Direct rendering uses these exact device-pixel and orthographic facts.
/// Two contacts cannot borrow coverage from different presented cameras.
#[cfg(any(feature = "egui-overlay", test))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LineContactCamera {
    scissor: (u32, u32, u32, u32),
    ppp: f32,
    bounds: [f32; 4],
    view_projection: [f32; 16],
}

#[cfg(any(feature = "egui-overlay", test))]
impl LineContactCamera {
    #[cfg(all(
        feature = "egui-overlay",
        any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "web", target_arch = "wasm32")
        )
    ))]
    pub(crate) fn new(
        scissor: (u32, u32, u32, u32),
        ppp: f32,
        camera: &crate::core::Camera,
        depth: crate::core::DepthMode,
    ) -> Option<Self> {
        let crate::core::ProjectionType::Orthographic {
            left,
            right,
            bottom,
            top,
            ..
        } = camera.projection
        else {
            return None;
        };
        let bounds = [left, right, bottom, top];
        let mut camera = camera.clone();
        camera.update_aspect_ratio(scissor.2.max(1) as f32 / scissor.3.max(1) as f32);
        camera.depth_mode = depth;
        let view_projection = camera.view_proj_matrix().to_cols_array();
        (ppp.is_finite()
            && ppp > 0.0
            && bounds
                .into_iter()
                .chain(view_projection)
                .all(f32::is_finite))
        .then_some(Self {
            scissor,
            ppp,
            bounds,
            view_projection,
        })
    }

    fn physical(self, [x, y]: Point) -> Option<[u32; 2]> {
        let (left, top, width, height) = self.scissor;
        let [x, y] = [(x * self.ppp).floor(), (y * self.ppp).floor()];
        if !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 {
            return None;
        }
        let x = x as u32;
        let y = y as u32;
        (x >= left && x - left < width && y >= top && y - top < height).then_some([x, y])
    }
}

#[cfg(any(feature = "egui-overlay", test))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct LineContactPoint {
    camera: LineContactCamera,
    pub(super) physical: [u32; 2],
}

#[cfg(any(feature = "egui-overlay", test))]
#[derive(Clone, Debug)]
struct SecondaryRegion {
    target: SecondaryTarget,
    parent: Option<Rect>,
    table: Option<ContextTableLayout>,
}

/// Geometry shared by the actual preview painter and its selected context
/// hit region. The preview draws the first data rows/columns in source order
/// and doesn't paint row headers. A sorted/reordered view must supply an
/// explicit mapping instead of using this direct layout.
#[cfg(any(feature = "egui-overlay", test))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ContextTableLayout {
    full: Rect,
    rows: usize,
    columns: usize,
    /// Data row painted in the first body band (the scroll position).
    first_row: usize,
    /// Data rows the presentation carries.
    data_rows: usize,
}

#[cfg(any(feature = "egui-overlay", test))]
impl ContextTableLayout {
    const ROW_HEIGHT: f32 = 21.0;

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn preview_height(rows: usize) -> f32 {
        // The same header and footer bands that direct_preview reserves.
        Self::ROW_HEIGHT * (rows + 2) as f32
    }

    #[cfg(all(feature = "egui-overlay", test))]
    pub(crate) fn direct_preview(full: Rect, preview_rows: usize, columns: usize) -> Self {
        Self::scrolled_preview(full, preview_rows, columns, 0)
    }

    /// Body bands that fit the table height, at most
    /// `UiTablePresentation::MAX_PAINTED_ROWS`, independent of the data row count.
    #[cfg(feature = "egui-overlay")]
    pub(crate) fn visible_bands(full: Rect) -> usize {
        use crate::plots::figure::UiTablePresentation;

        let [_, top, _, bottom] = full;
        (0..UiTablePresentation::MAX_PAINTED_ROWS)
            .take_while(|&row| {
                Self::row_top(top, row + 1) + Self::ROW_HEIGHT <= bottom - Self::ROW_HEIGHT
            })
            .count()
    }

    /// The painted window of data rows starting at `first_row`. The first row
    /// is clamped so the window ends at the last data row.
    #[cfg(feature = "egui-overlay")]
    pub(crate) fn scrolled_preview(
        full: Rect,
        data_rows: usize,
        columns: usize,
        first_row: usize,
    ) -> Self {
        use crate::plots::figure::UiTablePresentation;

        let bands = Self::visible_bands(full);
        let first_row = first_row.min(data_rows.saturating_sub(bands));
        Self {
            full,
            rows: bands.min(data_rows - first_row.min(data_rows)),
            columns: columns.min(UiTablePresentation::MAX_COLUMNS),
            first_row,
            data_rows,
        }
    }

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn first_row(&self) -> usize {
        self.first_row
    }

    /// True when some data rows lie outside the painted window.
    #[cfg(feature = "egui-overlay")]
    pub(crate) fn scrolls(&self) -> bool {
        self.data_rows > self.rows
    }

    /// The largest first row: the window then ends at the last data row.
    #[cfg(feature = "egui-overlay")]
    pub(crate) fn last_first_row(&self) -> usize {
        self.data_rows
            .saturating_sub(Self::visible_bands(self.full))
    }

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn data_rows(&self) -> usize {
        self.data_rows
    }

    fn row_top(top: f32, index: usize) -> f32 {
        top + Self::ROW_HEIGHT * index as f32
    }

    pub(crate) fn cell_rect(&self, band: usize, column: usize) -> Rect {
        let [left, top, right, _] = self.full;
        let width = (right - left) / self.columns as f32;
        let x = left + column as f32 * width;
        let y = Self::row_top(top, band);
        [x, y, x + width, y + Self::ROW_HEIGHT]
    }

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn shown_rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn footer_top(&self) -> f32 {
        (self.full[3] - Self::ROW_HEIGHT).max(self.full[1])
    }

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn header_rect(&self) -> Rect {
        let [left, top, right, _] = self.full;
        [left, top, right, top + Self::ROW_HEIGHT]
    }

    pub(crate) fn interaction_at(&self, [x, y]: Point) -> ContextTableInteraction {
        let column = (0..self.columns).rev().find_map(|column| {
            let [left, _, right, _] = self.cell_rect(0, column);
            (x >= left && x < right).then_some(column + 1)
        });
        let band = (y < self.footer_top())
            .then(|| {
                (0..=self.rows).rev().find(|&band| {
                    let top = Self::row_top(self.full[1], band);
                    y >= top && y < top + Self::ROW_HEIGHT
                })
            })
            .flatten();
        let display_row = band.filter(|&index| index > 0 && column.is_some());
        let column_header = band == Some(0) && column.is_some();
        // Blank/footer areas are still part of the table, but they have no
        // column associated with them. There is no row header in this view.
        let column = column.filter(|_| band.is_some());
        // Display rows count painted bands; data rows add the scroll position.
        let row = display_row.map(|band| band + self.first_row);
        ContextTableInteraction {
            display_row,
            display_column: column,
            row,
            column,
            row_header: false,
            column_header,
        }
    }
}

#[cfg(any(feature = "egui-overlay", test))]
impl SecondaryMap {
    pub(crate) fn set_viewport(&mut self, viewport: Rect) {
        self.viewport = valid_rect(viewport).then_some(viewport);
    }

    pub(crate) fn push(&mut self, rect: Rect, target: Option<SecondaryTarget>) {
        self.push_region(
            rect,
            target.map(|target| SecondaryRegion {
                target,
                parent: None,
                table: None,
            }),
        );
    }

    #[cfg(any(feature = "egui-overlay", test))]
    pub(crate) fn push_app_control(&mut self, rect: Rect, slot: u32, parent: Option<Rect>) {
        self.push_component(rect, SecondaryTarget::AppControl(slot), parent, None);
    }

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn push_ui_table(
        &mut self,
        rect: Rect,
        id: u32,
        parent: Rect,
        layout: ContextTableLayout,
    ) {
        self.push_component(
            rect,
            SecondaryTarget::UiTable(id),
            Some(parent),
            Some(layout),
        );
    }

    fn push_component(
        &mut self,
        rect: Rect,
        target: SecondaryTarget,
        parent: Option<Rect>,
        table: Option<ContextTableLayout>,
    ) {
        self.push_region(
            rect,
            Some(SecondaryRegion {
                target,
                parent: parent.filter(|rect| valid_rect(*rect)),
                table,
            }),
        );
    }

    fn push_region(&mut self, rect: Rect, target: Option<SecondaryRegion>) {
        self.push_painted_region(PaintedRegion {
            rect,
            context: target,
            grid_axes: None,
            axes: None,
            #[cfg(feature = "egui-overlay")]
            grid_scroll_owner: self.grid_scroll_owner,
        });
    }

    /// The plot box of Axes `index` outside an app grid. `target` is its
    /// context-menu target, if a right-click there has an exact one.
    #[cfg(feature = "egui-overlay")]
    pub(crate) fn push_axes(&mut self, rect: Rect, index: usize, target: Option<SecondaryTarget>) {
        self.push_painted_region(PaintedRegion {
            rect,
            context: target.map(|target| SecondaryRegion {
                target,
                parent: None,
                table: None,
            }),
            grid_axes: None,
            axes: Some(index),
            grid_scroll_owner: self.grid_scroll_owner,
        });
    }

    fn push_painted_region(&mut self, region: PaintedRegion) -> Option<usize> {
        if !valid_rect(region.rect) {
            return None;
        }
        if self.regions.len() == MAX_REGIONS {
            // An unrecorded foreground item could hide any underlying target.
            self.overflowed = true;
            return None;
        }
        let slot = self.regions.len();
        self.regions.push(region);
        Some(slot)
    }

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn reserve_grid_axes(&mut self, rect: Rect, index: usize) -> Option<usize> {
        self.push_painted_region(PaintedRegion {
            rect,
            context: None,
            grid_axes: Some((index, None)),
            axes: None,
            grid_scroll_owner: self.grid_scroll_owner,
        })
    }

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn measure_grid_axes(
        &mut self,
        slot: usize,
        index: usize,
        plot: Rect,
        context: Option<SecondaryTarget>,
    ) {
        let Some(region) = self
            .regions
            .get_mut(slot)
            .filter(|region| region.grid_axes == Some((index, None)))
        else {
            return;
        };
        let [left, top, right, bottom] = region.rect;
        let visible = [
            plot[0].max(left),
            plot[1].max(top),
            plot[2].min(right),
            plot[3].min(bottom),
        ];
        if valid_rect(visible) {
            region.grid_axes = Some((index, Some(visible)));
            // Ruler/title space initially remains a blocker. A context
            // target needs the existing exact empty-axes evidence.
            if let Some(target) = context {
                region.context = Some(SecondaryRegion {
                    target,
                    parent: Some(region.rect),
                    table: None,
                });
            }
        }
    }

    pub(crate) fn grid_axes_at(&self, point: Point) -> Option<usize> {
        let viewport = self.viewport?;
        if self.overflowed || !contains(viewport, point) {
            return None;
        }
        let region = self
            .regions
            .iter()
            .rev()
            .find(|region| contains(region.rect, point))?;
        let (index, plot) = region.grid_axes?;
        contains(plot?, point).then_some(index)
    }

    /// The Axes whose presented plot box is frontmost at `point`, in or
    /// outside an app grid. Anything painted over the plot box hides it.
    #[cfg(feature = "egui-overlay")]
    pub(crate) fn axes_at(&self, point: Point) -> Option<usize> {
        let viewport = self.viewport?;
        if self.overflowed || !contains(viewport, point) {
            return None;
        }
        let region = self
            .regions
            .iter()
            .rev()
            .find(|region| contains(region.rect, point))?;
        if let Some(index) = region.axes {
            return Some(index);
        }
        let (index, plot) = region.grid_axes?;
        contains(plot?, point).then_some(index)
    }

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn replace_grid_scroll_owner(&mut self, next: Option<u32>) -> Option<u32> {
        std::mem::replace(&mut self.grid_scroll_owner, next)
    }

    #[cfg(feature = "egui-overlay")]
    pub(crate) fn grid_scroll_at(&self, point: Point) -> Option<u32> {
        let viewport = self.viewport?;
        if self.overflowed || !contains(viewport, point) {
            return None;
        }
        let region = self
            .regions
            .iter()
            .rev()
            .find(|region| contains(region.rect, point))?;
        // A table with rows outside its painted window takes the wheel itself.
        let table_scrolls = region
            .context
            .as_ref()
            .and_then(|context| context.table)
            .is_some_and(|table| table.scrolls());
        (!table_scrolls)
            .then_some(region.grid_scroll_owner)
            .flatten()
    }

    pub(crate) fn paint_above(&mut self, above: Self) {
        self.overflowed |= above.overflowed;
        self.ambiguous_focus |= above.ambiguous_focus;
        if let Some((point, target)) = above.focused {
            self.record_focus(point, target);
        }
        for region in above.regions {
            self.push_painted_region(region);
        }
    }

    pub(crate) fn target(&self, point: Point) -> Option<SecondaryTarget> {
        Some(self.region(point)?.target)
    }

    pub(crate) fn record_focus(&mut self, point: Point, target: SecondaryTarget) {
        if self.focused.replace((point, target)).is_some() {
            self.ambiguous_focus = true;
        }
    }

    pub(super) fn focused_hit(&self) -> Option<Hit> {
        let (point, target) = self.focused.as_ref()?;
        self.focused_at(*point, target).then_some(Hit {
            point: *point,
            target: target.clone(),
            // Focus establishes a component and a placement anchor, not a
            // pointer position on the desktop or typed pointer event data.
            interaction: None,
            table: None,
            line: None,
        })
    }

    fn focused_at(&self, point: Point, target: &SecondaryTarget) -> bool {
        !self.ambiguous_focus
            && self
                .focused
                .as_ref()
                .is_some_and(|(at, owner)| *at == point && owner == target)
            && self.target(point).as_ref() == Some(target)
    }

    fn region(&self, point: Point) -> Option<SecondaryRegion> {
        let viewport = self.viewport?;
        if self.overflowed || !contains(viewport, point) {
            return None;
        }
        self.regions
            .iter()
            .rev()
            .find(|region| contains(region.rect, point))
            .map_or(
                Some(SecondaryRegion {
                    target: SecondaryTarget::Figure,
                    parent: None,
                    table: None,
                }),
                |region| {
                    if let Some((_, plot)) = region.grid_axes {
                        if !plot.is_some_and(|plot| contains(plot, point)) {
                            return None;
                        }
                    }
                    region.context.clone()
                },
            )
    }
}

fn valid_rect([left, top, right, bottom]: Rect) -> bool {
    [left, top, right, bottom].into_iter().all(f32::is_finite) && left < right && top < bottom
}

#[cfg(any(feature = "egui-overlay", test))]
fn contains([left, top, right, bottom]: Rect, [x, y]: Point) -> bool {
    x >= left && x < right && y >= top && y < bottom
}

#[cfg(any(feature = "egui-overlay", test))]
#[derive(Clone, Copy, Debug)]
pub(crate) enum SecondaryContact {
    Press(Point),
    Release { point: Point, clicked: bool },
}

#[cfg(any(feature = "egui-overlay", test))]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SecondaryContacts {
    // Default means no selected input, which cancels any old press.
    sequence: Option<[Option<SecondaryContact>; 2]>,
    native_release: Option<(Point, [f64; 2])>,
}

#[cfg(any(feature = "egui-overlay", test))]
impl SecondaryContacts {
    pub(crate) fn selected() -> Self {
        Self {
            sequence: Some([None; 2]),
            native_release: None,
        }
    }

    pub(crate) fn push(&mut self, event: SecondaryContact) {
        let Some(sequence) = &mut self.sequence else {
            return;
        };
        if let Some(next) = sequence.iter_mut().find(|entry| entry.is_none()) {
            *next = Some(event);
        } else {
            self.sequence = None;
        }
    }

    /// Match the owning Window event to the one selected release in this
    /// frame. Ambiguous/coalesced releases cannot supply language coordinates.
    #[cfg(any(feature = "gui", test))]
    pub(crate) fn record_native_release(&mut self, point: Point, screen: [f64; 2]) {
        let Some(sequence) = self.sequence else {
            return;
        };
        let mut releases = sequence
            .into_iter()
            .flatten()
            .filter_map(|event| match event {
                SecondaryContact::Release { point, .. } => Some(point),
                _ => None,
            });
        if releases.next() == Some(point)
            && releases.next().is_none()
            && screen.iter().all(|value| value.is_finite())
        {
            self.native_release = Some((point, screen));
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Hit {
    pub(super) target: SecondaryTarget,
    pub(super) point: Point,
    interaction: Option<ContextInteractionCoordinates>,
    #[cfg(any(feature = "egui-overlay", test))]
    table: Option<ContextTableLayout>,
    #[cfg(any(feature = "egui-overlay", test))]
    pub(super) line: Option<LineContactPoint>,
}

#[cfg(any(feature = "egui-overlay", test))]
pub(super) fn settle(
    previous: Option<&SecondaryMap>,
    current: &SecondaryMap,
    contacts: SecondaryContacts,
    mut press: Option<Hit>,
) -> (Option<Hit>, Option<Hit>) {
    let (Some(previous), Some(sequence)) = (previous, contacts.sequence) else {
        return (None, None);
    };
    let hit = |point, native: Option<(Point, [f64; 2])>| {
        let selected = current.region(point)?;
        let prior = previous.region(point)?;
        if prior.target != selected.target {
            return None;
        }
        let interaction = native.and_then(|(native_point, screen_location)| {
            let parent = selected
                .parent
                .filter(|parent| Some(*parent) == prior.parent)?;
            if native_point != point || !contains(parent, point) || selected.table != prior.table {
                return None;
            }
            Some(ContextInteractionCoordinates {
                location: [
                    f64::from(point[0]) - f64::from(parent[0]),
                    f64::from(parent[3]) - f64::from(point[1]),
                ],
                screen_location,
                table: selected.table.map(|table| table.interaction_at(point)),
            })
        });
        let line = if matches!(selected.target, SecondaryTarget::LineAxes(_)) {
            let camera = current
                .line_camera
                .filter(|camera| Some(*camera) == previous.line_camera)?;
            Some(LineContactPoint {
                camera,
                physical: camera.physical(point)?,
            })
        } else {
            None
        };
        Some(Hit {
            target: selected.target,
            point,
            interaction,
            table: selected.table,
            line,
        })
    };
    // A new foreground blocker or clipped-away owner retires an older press
    // even in a frame without a pointer event.
    press = press.filter(|down| {
        hit(down.point, None)
            .is_some_and(|current| current.target == down.target && current.line == down.line)
    });
    let mut click = None;
    for event in sequence.into_iter().flatten() {
        match event {
            SecondaryContact::Press(point) => press = hit(point, None),
            SecondaryContact::Release { point, clicked } => {
                let down = press.take();
                if clicked {
                    click =
                        down.zip(hit(point, contacts.native_release))
                            .and_then(|(down, mut up)| {
                                if down.table != up.table {
                                    up.interaction = None;
                                }
                                (down.target == up.target && down.line == up.line).then_some(up)
                            });
                }
            }
        }
    }
    (press, click)
}
