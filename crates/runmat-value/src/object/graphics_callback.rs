//! Semantic graphics callback operation and result types shared by the host
//! presentation and the originating session's callable adapter.
//!
//! These values carry no callable, GC root, runtime context, or session
//! authority. The live Figure/Axes lease and selected session are checked at
//! the respective plotting and runtime owners before any callback executes.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GraphicsCallbackKind {
    DataCursorUpdate,
    PanButtonDownFilter,
    PanActionPre,
    PanActionPost,
    ZoomButtonDownFilter,
    ZoomActionPre,
    ZoomActionPost,
    AppButtonPushed,
    AppButtonValueChanged,
    AppTabSelectionChanged,
    MenuSelected,
    ContextMenuOpening,
    NativeFigureClose,
    AppEditorInput,
    AppEditorDraft,
    /// A classic uicontrol ButtonDownFcn: a right-button press, or a
    /// left-button press while the control is disabled or inactive.
    AppControlButtonDown,
    /// A classic uicontrol KeyPressFcn on the control with keyboard focus.
    AppControlKeyPress,
    /// A classic uicontrol KeyReleaseFcn on the control with keyboard focus.
    AppControlKeyRelease,
    /// A panel or button group's presented size changed (SizeChangedFcn).
    AppPanelSizeChanged,
    /// The legacy ResizeFcn of a panel or button group, run on the same
    /// size change when SizeChangedFcn is empty.
    AppPanelResize,
    /// An Axes ButtonDownFcn: a primary press on the presented plot box of
    /// an Axes while no pan, zoom or data cursor mode is on.
    AxesButtonDown,
    /// The host palette changed while a Figure with ThemeMode 'auto' and a
    /// ThemeChangedFcn shows it (ThemeChangedFcn).
    FigureThemeChanged,
}

impl GraphicsCallbackKind {
    pub fn is_app_button(self) -> bool {
        matches!(self, Self::AppButtonPushed | Self::AppButtonValueChanged)
    }

    pub fn is_app_control(self) -> bool {
        self.is_app_button()
            || self.is_app_editor()
            || self.is_app_control_input()
            || self == Self::AppTabSelectionChanged
    }

    /// Pointer and key callbacks of a classic uicontrol. They run beside the
    /// control's Callback and never change its Value.
    pub fn is_app_control_input(self) -> bool {
        matches!(
            self,
            Self::AppControlButtonDown
                | Self::AppControlKeyPress
                | Self::AppControlKeyRelease
                | Self::AppPanelSizeChanged
                | Self::AppPanelResize
        )
    }

    pub fn is_app_editor(self) -> bool {
        matches!(self, Self::AppEditorInput | Self::AppEditorDraft)
    }

    pub fn requires_bound_scene(self) -> bool {
        self.is_app_control()
            || self.requires_presented_menu()
            || matches!(self, Self::NativeFigureClose | Self::AxesButtonDown)
    }

    pub fn requires_presented_menu(self) -> bool {
        matches!(self, Self::MenuSelected | Self::ContextMenuOpening)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GraphicsAppEditorCommit {
    Enter,
    Blur,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GraphicsAppEditorOutcome {
    /// No changing callback is installed and committed Value is untouched.
    DraftUnobserved,
    /// The selected changing callback observed a draft without an editor commit.
    DraftObserved,
    Unchanged,
    Rejected,
    Committed,
}

impl GraphicsAppEditorOutcome {
    pub fn is_draft(self) -> bool {
        matches!(self, Self::DraftUnobserved | Self::DraftObserved)
    }
}

/// Host text is kept out of diagnostic formatting. The selected ingress
/// accepts these only with the canvas's matching focus receipt.
#[derive(Clone)]
pub enum GraphicsAppEditorChange {
    Draft(std::sync::Arc<str>),
    /// Queue-owned notification inside a terminal edit, never a host input.
    FinalDraft(std::sync::Arc<str>),
    Commit {
        text: std::sync::Arc<str>,
        reason: GraphicsAppEditorCommit,
    },
}

impl std::fmt::Debug for GraphicsAppEditorChange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Draft(_) => f.write_str("Draft"),
            Self::FinalDraft(_) => f.write_str("FinalDraft"),
            Self::Commit { reason, .. } => f.debug_tuple("Commit").field(reason).finish(),
        }
    }
}

#[derive(Clone, Debug)]
pub enum GraphicsCallbackResult {
    Completed,
    Suppress(bool),
    DataTipText(Vec<String>),
    AppEditor(GraphicsAppEditorOutcome),
    /// The selected opening command settled. Only the queue issues this
    /// receipt, carrying the final scene it admitted, before popup painting.
    ContextMenuOpened(super::GraphicsSceneLease),
}

impl PartialEq for GraphicsCallbackResult {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Completed, Self::Completed) => true,
            (Self::Suppress(left), Self::Suppress(right)) => left == right,
            (Self::DataTipText(left), Self::DataTipText(right)) => left == right,
            (Self::ContextMenuOpened(left), Self::ContextMenuOpened(right)) => {
                left.shares_lease(right)
            }
            (Self::AppEditor(left), Self::AppEditor(right)) => left == right,
            _ => false,
        }
    }
}

/// Distances in pixels from two different bottom-left origins on the
/// selected opening hit. The renderer, not a language caller, proves them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContextInteractionCoordinates {
    pub location: [f64; 2],
    pub screen_location: [f64; 2],
    /// Present only when the selected table painter proved the original hit.
    pub table: Option<ContextTableInteraction>,
}

/// Exact row/column hit in the original painted table, with one-based indices.
/// `None` is an empty array in the event data, not an index of zero.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ContextTableInteraction {
    pub display_row: Option<usize>,
    pub display_column: Option<usize>,
    pub row: Option<usize>,
    pub column: Option<usize>,
    pub row_header: bool,
    pub column_header: bool,
}

/// A key event on a classic uicontrol with keyboard focus, in the terms of
/// the MATLAB KeyData event data: `key` is the key name (`'a'`, `'return'`,
/// `'uparrow'`, `'f5'`), `character` the typed character, if any.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphicsAppControlKey {
    pub key: &'static str,
    pub character: Option<char>,
    pub shift: bool,
    pub control: bool,
    pub alt: bool,
    pub command: bool,
}

/// What a pointer or key gesture did on a classic uicontrol. The painter
/// derives it from its own painted layout; the Runtime owner applies a
/// slider, list box or pop-up choice to the control's current Value, and
/// routes `ButtonDown` and `Key` to the control's ButtonDownFcn,
/// KeyPressFcn or KeyReleaseFcn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GraphicsAppControlChoice {
    /// The slider thumb was released at this fraction of the track (0 to 1).
    SliderFraction(f64),
    /// A click on the slider trough or an arrow: one step toward the pointer.
    SliderStep { increase: bool, major: bool },
    /// A zero-based list item. `toggle` (Ctrl/Cmd) and `extend` (Shift)
    /// apply only to a list box that admits several selected items.
    Item {
        index: u32,
        toggle: bool,
        extend: bool,
    },
    /// The wheel scrolled a list box so this zero-based item is the first
    /// visible row. It updates ListboxTop and does not run the Callback.
    ListTop(u32),
    /// A press that runs ButtonDownFcn (see
    /// [`GraphicsCallbackKind::AppControlButtonDown`]).
    ButtonDown,
    /// The host presented a panel or button group at this size (pixels) in a
    /// new scene. The Runtime owner runs SizeChangedFcn, else ResizeFcn, when
    /// the size differs from the last one it ran them for.
    SizeChanged { width: f64, height: f64 },
    /// A key press (`released: false`) or release on the focused control.
    Key {
        released: bool,
        key: GraphicsAppControlKey,
    },
}

impl GraphicsAppControlChoice {
    /// The control callback this gesture runs instead of the Callback, if any.
    pub fn input_role(&self) -> Option<GraphicsCallbackKind> {
        match self {
            Self::ButtonDown => Some(GraphicsCallbackKind::AppControlButtonDown),
            Self::Key {
                released: false, ..
            } => Some(GraphicsCallbackKind::AppControlKeyPress),
            Self::Key { released: true, .. } => Some(GraphicsCallbackKind::AppControlKeyRelease),
            Self::SizeChanged { .. } => Some(GraphicsCallbackKind::AppPanelSizeChanged),
            _ => None,
        }
    }
}

/// Descriptive host selection, not authority minted by numeric coordinates.
/// The Runtime owner must validate every exact lease before and after a call.
#[derive(Clone, Debug)]
pub enum GraphicsCallbackRolePayload {
    Action {
        figure: super::GraphicsReceiverRef,
        scene: super::GraphicsSceneLease,
        axes: super::GraphicsReceiverRef,
    },
    Filter {
        figure: super::GraphicsReceiverRef,
        scene: super::GraphicsSceneLease,
        axes: super::GraphicsReceiverRef,
        target: super::GraphicsReceiverRef,
    },
    AppButton {
        figure: super::GraphicsReceiverRef,
        scene: super::GraphicsSceneLease,
        control: super::GraphicsReceiverRef,
        /// Present for a classic slider, list box or pop-up menu gesture.
        choice: Option<GraphicsAppControlChoice>,
    },
    AppTabSelection {
        figure: super::GraphicsReceiverRef,
        scene: super::GraphicsSceneLease,
        group: super::GraphicsReceiverRef,
        tab: super::GraphicsReceiverRef,
    },
    /// A menu-bar selection.
    MenuBarSelection {
        figure: super::GraphicsReceiverRef,
        scene: super::GraphicsSceneLease,
        menu_tree: super::GraphicsSceneLease,
        menu: super::GraphicsReceiverRef,
    },
    /// A selected popup leaf or newly presented branch. Explicit `open` has
    /// no attached hit target.
    ContextMenuSelection {
        figure: super::GraphicsReceiverRef,
        scene: super::GraphicsSceneLease,
        target: Option<super::GraphicsReceiverRef>,
        context: super::GraphicsReceiverRef,
        menu: super::GraphicsReceiverRef,
        interaction: Option<ContextInteractionCoordinates>,
        branch_opened: bool,
    },
    /// An opening request owns the ContextMenu, not any of its leaf items.
    ContextMenuOpening {
        figure: super::GraphicsReceiverRef,
        scene: super::GraphicsSceneLease,
        target: super::GraphicsReceiverRef,
        context: super::GraphicsReceiverRef,
        interaction: Option<ContextInteractionCoordinates>,
    },
    /// The native host provides an independent exact physical frame proof.
    NativeFigureClose {
        figure: super::GraphicsReceiverRef,
        scene: super::GraphicsSceneLease,
    },
    AppEditor {
        figure: super::GraphicsReceiverRef,
        scene: super::GraphicsSceneLease,
        control: super::GraphicsReceiverRef,
        change: GraphicsAppEditorChange,
    },
    /// The Figure whose host palette changed; the Figure is the source.
    FigureTheme {
        figure: super::GraphicsReceiverRef,
        scene: super::GraphicsSceneLease,
    },
}

impl GraphicsCallbackRolePayload {
    pub fn figure_and_scene(&self) -> (&super::GraphicsReceiverRef, &super::GraphicsSceneLease) {
        match self {
            Self::Action { figure, scene, .. }
            | Self::Filter { figure, scene, .. }
            | Self::AppButton { figure, scene, .. }
            | Self::AppTabSelection { figure, scene, .. }
            | Self::MenuBarSelection { figure, scene, .. }
            | Self::ContextMenuSelection { figure, scene, .. }
            | Self::ContextMenuOpening { figure, scene, .. }
            | Self::NativeFigureClose { figure, scene }
            | Self::FigureTheme { figure, scene }
            | Self::AppEditor { figure, scene, .. } => (figure, scene),
        }
    }

    pub fn matches_role(&self, kind: GraphicsCallbackKind) -> bool {
        matches!(
            (self, kind),
            (
                Self::Action { .. },
                GraphicsCallbackKind::PanActionPre
                    | GraphicsCallbackKind::PanActionPost
                    | GraphicsCallbackKind::ZoomActionPre
                    | GraphicsCallbackKind::ZoomActionPost
                    | GraphicsCallbackKind::AxesButtonDown
            ) | (
                Self::Filter { .. },
                GraphicsCallbackKind::PanButtonDownFilter
                    | GraphicsCallbackKind::ZoomButtonDownFilter
            ) | (
                Self::AppButton { .. },
                GraphicsCallbackKind::AppButtonPushed
                    | GraphicsCallbackKind::AppButtonValueChanged
                    | GraphicsCallbackKind::AppControlButtonDown
                    | GraphicsCallbackKind::AppControlKeyPress
                    | GraphicsCallbackKind::AppControlKeyRelease
                    | GraphicsCallbackKind::AppPanelSizeChanged
                    | GraphicsCallbackKind::AppPanelResize
            ) | (
                Self::AppTabSelection { .. },
                GraphicsCallbackKind::AppTabSelectionChanged
            ) | (
                Self::MenuBarSelection { .. } | Self::ContextMenuSelection { .. },
                GraphicsCallbackKind::MenuSelected
            ) | (
                Self::ContextMenuOpening { .. },
                GraphicsCallbackKind::ContextMenuOpening
            ) | (
                Self::NativeFigureClose { .. },
                GraphicsCallbackKind::NativeFigureClose
            ) | (
                Self::FigureTheme { .. },
                GraphicsCallbackKind::FigureThemeChanged
            ) | (
                Self::AppEditor {
                    change: GraphicsAppEditorChange::Draft(_)
                        | GraphicsAppEditorChange::Commit { .. },
                    ..
                },
                GraphicsCallbackKind::AppEditorInput
            ) | (
                Self::AppEditor {
                    change: GraphicsAppEditorChange::Draft(_)
                        | GraphicsAppEditorChange::FinalDraft(_),
                    ..
                },
                GraphicsCallbackKind::AppEditorDraft
            )
        )
    }
}

/// Host-visible result of an admitted request. Detailed RuntimeError and
/// callable roots remain on the originating session lane.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GraphicsCallbackHostFailure {
    CallbackFailed,
    InvalidResult,
    Retired,
    /// The pending gesture was intentionally discarded before invocation
    /// because its BusyAction is cancel and the active callback blocked it.
    BusyActionCancelled,
    /// The selected callback may already have produced effects when its
    /// session retired. The host must not replay the gesture.
    Indeterminate,
}

/// Whether a host gesture may have started its callback. The native event
/// lane may drop a queued ticket only when retirement wins NotPublished.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GraphicsCallbackDisposition {
    NotPublished,
    Indeterminate,
    Published,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GraphicsCallbackIngressFailure {
    MismatchedScope,
    Retired,
    Full,
    Closed,
}
