use glam::Vec4;
use once_cell::sync::OnceCell;
use runmat_plot::plots::figure::{AxesNextPlot, AxesPresentation, AxisLimitAxis, FigureKind};
use runmat_plot::plots::{
    surface::ColorMap, surface::ShadingMode, AxesKind, Figure, LegendStyle, LineStyle, PlotElement,
    TextStyle,
};
use runmat_thread_local::runmat_thread_local;
use runmat_value::{
    GraphicsReceiverKind, GraphicsReceiverRef, GraphicsSceneLease, StringArray, Tensor,
};
use std::cell::RefCell;
use std::collections::{hash_map::Entry, HashMap, HashSet};
use std::ops::{Deref, DerefMut};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::MutexGuard;
use std::sync::{Arc, Mutex};
use thiserror::Error;

#[cfg(test)]
use super::common::default_figure;
use super::common::ERR_PLOTTING_UNAVAILABLE;
#[cfg(not(runmat_surface_host))]
use super::engine::render_figure;
pub(crate) use super::error::{
    presentation_failure_kind, presentation_unavailable, with_render_cause,
};
use super::plotting_error_with_source;
use super::web::current_plot_theme_config;

use crate::builtins::common::map_control_flow_with_builtin;
use crate::{BuiltinResult, RuntimeError};

#[cfg(target_arch = "wasm32")]
#[path = "state/invocation_retirement.rs"]
mod invocation_retirement;

#[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
#[path = "state/axes_wait_property.rs"]
mod axes_wait_property;
#[path = "state/callbacks.rs"]
pub(crate) mod callbacks;
#[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
#[path = "state/child_wait.rs"]
mod child_wait;
#[path = "state/mode_properties.rs"]
pub(crate) mod mode_properties;
#[path = "state/property_mutation.rs"]
mod property_mutation;
#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    runmat_surface_host
))]
#[path = "state/receiver_wait.rs"]
mod receiver_wait;
#[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
#[doc(hidden)]
pub use child_wait::ChildWaitRequest;
#[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
#[path = "state/axis_label_preparation.rs"]
mod axis_label_preparation;
pub(crate) use axes_modes::{
    set_axis_limit_method_for_axes_for_property, set_hidden_line_removal_for_axes_for_property,
    set_ruler_style_for_axes_for_property, set_y_direction_for_axes_for_property,
};
#[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
pub use axis_label_preparation::PreparedAxesTickLabelProjection;
pub(crate) use colorbar::{
    set_colorbar_enabled_for_axes_for_property, set_colorbar_visible_for_property,
};
pub(crate) use colormap::set_colormap_for_axes_for_property;
pub use mode_properties::FigureTarget;
#[cfg(test)]
pub(crate) use property_mutation::current_axes_handle_for_figure_for_property;
pub(crate) use property_mutation::current_axes_state_for_property;
use property_mutation::PropertyLocation;
pub(crate) use property_mutation::{
    axes_metadata_snapshot_for_property, axis_display_bounds_snapshot_for_axes_for_property,
    data_aspect_ratio_snapshot_for_axes_for_property, plot_child_handle_snapshot_for_property,
    screen_size_pixels, select_axes_for_figure_for_property, select_axes_receiver_for_property,
    select_current_figure_if_exists_for_property,
    set_animated_line_maximum_num_points_for_property, set_axes_next_plot_for_property,
    set_axes_position_for_axes_for_property, set_axes_style_for_axes_for_property,
    set_axes_units_for_axes_for_property, set_axis_color_limits_preserving_selection_for_property,
    set_axis_equal_for_axes_for_property, set_axis_manual_limits_for_axes_for_property,
    set_axis_tick_angles_for_axes_for_property, set_axis_tick_formats_for_axes_for_property,
    set_axis_tick_labels_for_axes_for_property, set_axis_ticks_for_axes_for_property,
    set_axis_z_limits_preserving_selection_for_property, set_box_enabled_for_axes_for_property,
    set_box_face_color, set_color_limits_for_axes_for_property, set_confusion_normalization,
    set_data_aspect_ratio_for_axes_for_property, set_figure_background_color_for_property,
    set_figure_handle_visibility_for_property, set_figure_name_for_property,
    set_figure_number_title_for_property, set_figure_position_for_property,
    set_figure_tag_for_property, set_figure_theme_for_property, set_figure_units_for_property,
    set_figure_user_data_for_property, set_figure_visible_for_property,
    set_grid_enabled_for_axes_for_property, set_heatmap_color_limits_for_property,
    set_heatmap_display_labels_for_property, set_histogram_handle_display_name_for_property,
    set_legend_for_axes_for_property, set_log_modes_for_axes_for_property,
    set_minor_grid_enabled_for_axes_for_property, set_sg_title_properties_for_figure_for_property,
    set_text_annotation_properties_for_axes_for_property,
    set_text_properties_for_axes_for_property, set_tick_label_interpreter_for_axes_for_property,
    set_view_for_axes_for_property, set_y_axis_location_for_axes_for_property,
    try_update_plot_element_for_property, update_area_plot_for_property,
    update_binscatter_handle_for_plot_for_property, update_errorbar_plot_for_property,
    update_histogram2_handle_for_plot_for_property, update_histogram_handle_for_plot_for_property,
    update_histogram_handle_metadata_for_plot_for_property,
    update_histogram_plot_data_for_property, update_image_handle_for_plot_for_property,
    update_image_plot_for_property, update_plot_element_for_property,
    update_quiver_plot_for_property, update_stackedplot_figure_for_property,
    update_stackedplot_handle_state_for_property, update_stem_plot_for_property,
    update_text_annotation_position_source_for_property, update_textscatter_figure_for_property,
    update_textscatter_handle_state_for_property, update_wordcloud_figure_for_property,
    update_wordcloud_handle_state_for_property,
};
pub(crate) use property_mutation::{
    axes_state_snapshot_for_property, select_subplot_region_for_property,
};
pub(crate) use property_mutation::{
    axis_color_limits_snapshot_for_axes_for_property,
    axis_displayed_color_limits_for_axes_for_property,
    axis_displayed_limits_snapshot_for_axes_for_property, axis_limit_method_for_axes_for_property,
    axis_tick_angles_snapshot_for_axes_for_property,
    axis_tick_formats_snapshot_for_axes_for_property,
    axis_tick_labels_snapshot_for_axes_for_property, axis_ticks_snapshot_for_axes_for_property,
    axis_z_limits_snapshot_for_axes_for_property, tight_axis_bounds_for_property,
};
pub(crate) use property_mutation::{
    color_order_for_axes_for_property, color_order_for_figure_for_property,
};
pub(crate) use property_mutation::{
    configure_subplot_for_property, set_color_order_for_axes_for_property,
    set_color_order_for_figure_for_property,
};
#[cfg(test)]
pub(crate) use property_mutation::{
    set_current_x_limits_for_property, set_current_y_limits_for_property,
};
use property_mutation::{
    with_annotation_target_mut_for_property, with_axes_target_mut_for_property,
    with_figure_mut_for_property,
};
pub(crate) use property_mutation::{AppFigureLanguage, FigureUnits};
pub(crate) use property_mutation::{PropertyMutationError, PropertyMutationTarget};
#[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
pub(crate) use receiver_wait::invalid_axes;
#[cfg(runmat_surface_host)]
pub(crate) use receiver_wait::prepare_browser_figure_wait;
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub(crate) use receiver_wait::wait_for_captured_figure;
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub use receiver_wait::AxesWaitRequest as NativeAxesWaitRequest;
#[cfg(runmat_surface_host)]
pub use receiver_wait::AxesWaitRequest;
#[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
pub use receiver_wait::{FigureWaitCondition, FigureWaitOutcome};
#[path = "state/callback_payload.rs"]
mod callback_payload;
pub(crate) use callback_payload::{callback_payload_valid, callback_payload_valid_at_scene};
#[path = "state/recent_figures.rs"]
mod recent_figures;
#[path = "state/scene_mutation.rs"]
mod scene_mutation;
#[path = "state/shared_figure.rs"]
mod shared_figure;
pub(crate) use recent_figures::FigureReceiptOwner;
use scene_mutation::{
    existing_axes_state_mut, existing_state_mut, get_state_for_future_plot_style,
    get_state_for_query, get_state_mut,
};
#[cfg(test)]
#[path = "state/scene_lease_tests.rs"]
mod scene_lease_tests;
pub(crate) use shared_figure::FigureOwner;
use shared_figure::SharedFigure;
#[path = "state/persistence_snapshot.rs"]
pub(crate) mod persistence_snapshot;
pub use persistence_snapshot::{
    capture_figure_persistence_snapshot, FigurePersistenceSnapshot, FigurePersistenceSnapshotError,
    FigureSnapshotEntry, FigureSnapshotScope,
};

#[path = "state/colorbar.rs"]
mod colorbar;
#[path = "state/colormap.rs"]
mod colormap;
#[cfg(test)]
pub use colormap::set_colormap_with_length;
pub use colormap::{
    colormap_length_for_axes, current_colormap_length, figure_colormap_snapshot,
    set_colormap_for_axes_with_length, set_colormap_for_figure_with_length,
};
#[path = "state/axes_target.rs"]
mod axes_target;
#[path = "state/clear_axes.rs"]
mod clear_axes;
#[path = "state/plot_transaction.rs"]
mod plot_transaction;
pub(crate) use axes_target::{
    resolve_axes_target, resolve_current_axes_for_figure, ResolvedAxesTarget,
};
pub(crate) use plot_transaction::PreparedPlotTarget;
#[path = "state/app_data.rs"]
pub(crate) mod app_data;
#[path = "state/graphics_receiver.rs"]
mod graphics_receiver;
use app_data::{AppData, AxesReceiverEntry};
#[path = "state/plot_child_registry.rs"]
mod plot_child_registry;
use plot_child_registry::{PlotChildEntry, PlotChildRegistry};
#[path = "state/optimization_progress.rs"]
mod optimization_progress;
pub(crate) use optimization_progress::{
    update_constrained_metric, update_constrained_optimization_plot, update_genetic_plot,
    update_milp_plot, update_optimization_plot, update_surrogate_plot, ConstrainedPlotSample,
    GeneticPlotData, OptimizationPlotLayout, SurrogatePlotSample, SurrogatePlotStep,
};
#[path = "state/interaction_exclusivity.rs"]
mod interaction_exclusivity;
#[cfg(test)]
pub use clear_axes::clear_axes_target;
pub(crate) use clear_axes::clear_axes_target_for_property;
#[cfg(test)]
pub use clear_axes::clear_current_axes;
pub(crate) use clear_axes::{delete_numeric_object_for_property, NumericDeleteTarget};
#[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
pub(crate) use graphics_receiver::axes_receiver_retired;
#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    runmat_surface_host
))]
pub(crate) use graphics_receiver::figure_receiver_retired;
#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    runmat_surface_host
))]
pub(crate) use graphics_receiver::figure_scene_is_current;
pub use graphics_receiver::{
    axes_graphics_receiver, axes_graphics_receiver_for_scene, figure_graphics_receiver,
    graphics_receiver_object, graphics_receiver_valid, plot_child_graphics_receiver,
    GraphicsReceiverIssueError,
};
pub(crate) use graphics_receiver::{
    axes_receiver_for_alias, existing_plot_child_graphics_receiver,
};
pub(crate) use graphics_receiver::{chart_objects, graphics_receiver_class, retain_figure_object};
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub(crate) use graphics_receiver::{
    claim_native_window_placement, observe_presented_figure_size, record_native_window_position,
};
use graphics_receiver::{issue_figure_receiver, issue_graphics_receiver};
#[path = "state/axes_modes.rs"]
mod axes_modes;
pub use axes_modes::{
    axis_color_limits_snapshot_for_axes, axis_z_limits_snapshot_for_axes, lock_axes_limits,
    set_hidden_line_removal_for_axes, set_y_direction_for_axes,
};
#[cfg(test)]
pub use colorbar::colorbar_handle_for_axes;
pub use colorbar::{ensure_colorbar_for_axes, set_colorbar_enabled_for_axes, ColorBarHandleState};

type AxisLimitSnapshot = (Option<(f64, f64)>, Option<(f64, f64)>);
type AxisTickSnapshot = (
    Option<runmat_plot::plots::figure::AxisTickValues>,
    Option<runmat_plot::plots::figure::AxisTickValues>,
);
type AxisTickLabelSnapshot = (
    Option<runmat_plot::plots::figure::AxisTickLabels>,
    Option<runmat_plot::plots::figure::AxisTickLabels>,
);
type AxisTickFormatSnapshot = (Option<String>, Option<String>);
type AxisTickAngleSnapshot = (Option<f64>, Option<f64>);
type AxisDisplayBoundsSnapshot = Option<(f64, f64, f64, f64)>;
const DEFAULT_COLORMAP_LENGTH: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkAxesMode {
    X,
    Y,
    XY,
}

impl LinkAxesMode {
    fn links_x(self) -> bool {
        matches!(self, Self::X | Self::XY)
    }

    fn links_y(self) -> bool {
        matches!(self, Self::Y | Self::XY)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LinkAxesAxis {
    X,
    Y,
}

#[derive(Clone, Debug)]
struct LinkAxesGroup {
    axis: LinkAxesAxis,
    targets: Vec<(FigureHandle, usize)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FigureHandle(u32);

impl FigureHandle {
    pub fn as_u32(self) -> u32 {
        self.0
    }

    fn next(self) -> FigureHandle {
        FigureHandle(self.0 + 1)
    }
}

impl From<u32> for FigureHandle {
    fn from(value: u32) -> Self {
        FigureHandle(value.max(1))
    }
}

impl Default for FigureHandle {
    fn default() -> Self {
        FigureHandle(1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZoomMotion {
    Both,
    Horizontal,
    Vertical,
}

impl ZoomMotion {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Both => "both",
            Self::Horizontal => "horizontal",
            Self::Vertical => "vertical",
        }
    }
}

impl Default for ZoomMotion {
    fn default() -> Self {
        Self::Both
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZoomDirection {
    In,
    Out,
}

impl ZoomDirection {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::In => "in",
            Self::Out => "out",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZoomRightClickAction {
    PostContextMenu,
    InverseZoom,
}

impl ZoomRightClickAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PostContextMenu => "PostContextMenu",
            Self::InverseZoom => "InverseZoom",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZoomModeState {
    pub enabled: bool,
    pub motion: ZoomMotion,
    pub direction: ZoomDirection,
    pub right_click_action: ZoomRightClickAction,
    pub use_legacy_exploration_modes: bool,
}

impl Default for ZoomModeState {
    fn default() -> Self {
        Self {
            enabled: false,
            motion: ZoomMotion::Both,
            direction: ZoomDirection::In,
            right_click_action: ZoomRightClickAction::PostContextMenu,
            use_legacy_exploration_modes: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZoomModeCommand {
    On,
    Off,
    Toggle,
    XOn,
    YOn,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZoomStateSnapshot {
    pub figure: FigureHandle,
    pub axes_index: Option<usize>,
    pub mode: ZoomModeState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PanModeState {
    pub enabled: bool,
    pub motion: ZoomMotion,
}

impl Default for PanModeState {
    fn default() -> Self {
        Self {
            enabled: false,
            motion: ZoomMotion::Both,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PanStateSnapshot {
    pub figure: FigureHandle,
    pub axes_index: Option<usize>,
    pub mode: PanModeState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PanModeCommand {
    On,
    Off,
    Toggle,
    XOn,
    YOn,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataCursorModeState {
    pub enabled: bool,
    pub snap_to_data_vertex: bool,
    pub display_style: String,
}

impl Default for DataCursorModeState {
    fn default() -> Self {
        Self {
            enabled: false,
            snap_to_data_vertex: true,
            display_style: "datatip".into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataCursorStateSnapshot {
    pub figure: FigureHandle,
    pub mode: DataCursorModeState,
}

#[derive(Clone, Debug, PartialEq)]
pub struct WaitbarState {
    pub progress: f64,
    pub message: String,
}

const DEFAULT_LINE_STYLE_ORDER: [LineStyle; 1] = [LineStyle::Solid];

#[derive(Clone)]
struct LineStyleCycle {
    order: Vec<LineStyle>,
    cursor: usize,
}

impl Default for LineStyleCycle {
    fn default() -> Self {
        Self {
            order: DEFAULT_LINE_STYLE_ORDER.to_vec(),
            cursor: 0,
        }
    }
}

impl LineStyleCycle {
    fn next(&mut self) -> LineStyle {
        if self.order.is_empty() {
            self.order = DEFAULT_LINE_STYLE_ORDER.to_vec();
        }
        let style = self.order[self.cursor % self.order.len()];
        self.cursor = (self.cursor + 1) % self.order.len();
        style
    }

    fn set_order(&mut self, order: &[LineStyle]) {
        if order.is_empty() {
            self.order = DEFAULT_LINE_STYLE_ORDER.to_vec();
        } else {
            self.order = order.to_vec();
        }
        self.cursor = 0;
    }

    fn reset_cursor(&mut self) {
        self.cursor = 0;
    }
}

#[derive(Clone, Default)]
struct LineColorCycle {
    order: Option<Vec<Vec4>>,
    cursor: usize,
}

impl LineColorCycle {
    fn next(&mut self) -> Vec4 {
        let color = match self.order.as_deref() {
            Some(order) if !order.is_empty() => order[self.cursor % order.len()],
            _ => line_color_for_series_index(self.cursor),
        };
        self.cursor = self.cursor.saturating_add(1);
        color
    }

    fn color_at(&self, index: usize) -> Vec4 {
        match self.order.as_deref() {
            Some(order) if !order.is_empty() => order[index % order.len()],
            _ => line_color_for_series_index(index),
        }
    }

    fn set_order(&mut self, order: &[Vec4]) {
        self.order = if order.is_empty() {
            None
        } else {
            Some(order.to_vec())
        };
        self.cursor = 0;
    }

    fn reset_cursor(&mut self) {
        self.cursor = 0;
    }
}

#[path = "state/tiles.rs"]
mod tiles;
pub(crate) use tiles::{
    export_scene, select_tile, start_tile_layout, tile_axes_object, tile_figure, ExportScene,
};
struct FigureState {
    tiles: Option<tiles::TileLayout>,
    figure: SharedFigure,
    // Only the Runtime that issued a live ordinary Figure may attach
    // app-control children through its legacy numeric Figure handle.
    control_owner: Option<crate::context::RuntimeContextLocalId>,
    // Figure lifetime is session-scoped even when an execution assignment
    // disallows attaching app controls. Host-created figures have no session.
    session_owner: Option<crate::context::RuntimeContextLocalId>,
    app_menus: app_menu::MenuTree,
    #[cfg(target_arch = "wasm32")]
    invocation_owner: Option<std::rc::Rc<()>>,
    /// Runtime-only exact scene identity. Numeric `revision` is a cache hint,
    /// never host-event authority. Direct mutation sites still need migration
    /// before this lease can be exposed to a host consumer.
    scene_lease: GraphicsSceneLease,
    figure_receiver: Option<GraphicsReceiverRef>,
    figure_receiver_owner: Option<runmat_value::GraphicsReceiverOwner>,
    figure_value: Option<callbacks::GraphicsValueToken>,
    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    observed_native_position: Option<[f64; 4]>,
    figure_app_data: AppData,
    axes_receivers: HashMap<usize, AxesReceiverEntry>,
    ui_table_receivers: HashMap<u32, app_table::AppTableEntry>,
    app_controls: HashMap<u32, app_control::Entry>,
    active_axes: usize,
    tag: String,
    /// Figure UserData, rooted in the Runtime that set it.
    user_data: Option<callbacks::GraphicsValueToken>,
    /// Figure ThemeChangedFcn, prepared in the Runtime that set it.
    theme_changed: Option<axes_language::LifecycleAction>,
    /// The callback-queue claim that lets a host palette change run
    /// ThemeChangedFcn on a Figure with ThemeMode 'auto'.
    #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
    theme_host: Option<figure_theme_callback::host::ThemeHostClaim>,
    /// Figure Units; Position is stored in pixels.
    units: FigureUnits,
    line_style_cycles: HashMap<usize, LineStyleCycle>,
    line_color_cycles: HashMap<usize, LineColorCycle>,
    figure_color_order: Option<Vec<Vec4>>,
    zoom_mode: ZoomModeState,
    last_enabled_zoom_motion: ZoomMotion,
    zoom_axes_modes: HashMap<usize, ZoomModeState>,
    zoom_baselines: HashMap<usize, AxisLimitSnapshot>,
    pan_mode: PanModeState,
    last_enabled_pan_motion: ZoomMotion,
    pan_axes_modes: HashMap<usize, PanModeState>,
    data_cursor_mode: DataCursorModeState,
    mode_properties: Vec<(
        mode_properties::ModeProperty,
        mode_properties::ModePropertyValue,
    )>,
    waitbar: Option<WaitbarState>,
    optimization_plots:
        HashMap<(usize, optimization_progress::OptimizationSeries), GraphicsReceiverRef>,
    // Figure properties alone do not claim the initial plotting viewport.
    unclaimed_axes_revision: u64,
    revision: u64,
}

impl FigureState {
    fn discoverable_axes_count(&self) -> usize {
        if self.has_unclaimed_viewport() {
            0
        } else {
            axes_count(self)
        }
    }

    // The renderer reserves a viewport for implicit plotting. Merely
    // querying a window must not turn it into a live axes receiver.
    fn has_unclaimed_viewport(&self) -> bool {
        self.figure.kind() == FigureKind::Plot
            && axes_count(self) == 1
            && self.revision == self.unclaimed_axes_revision
            && self.tiles.is_none()
            && self.axes_receivers.is_empty()
            && self.figure.plots().next().is_none()
            && !self.figure.axes_use_independent_layout()
    }

    /// App Figures, Figures that host callback-bearing app objects and
    /// Figures with a ThemeChangedFcn outlive the request that created them.
    /// A ThemeChangedFcn waits for a later host palette change, so closing
    /// its Figure after the request would drop the callback before it runs.
    fn keeps_running(&self) -> bool {
        #[cfg(any(test, feature = "app-ui"))]
        let has_menus = self.app_menus.has_entries();
        #[cfg(not(any(test, feature = "app-ui")))]
        let has_menus = false;
        self.figure.kind() == FigureKind::Ui
            || has_menus
            || !self.app_controls.is_empty()
            || !self.ui_table_receivers.is_empty()
            || self
                .theme_changed
                .as_ref()
                .is_some_and(axes_language::LifecycleAction::is_callable)
    }

    fn has_menu_discovery(&self) -> bool {
        #[cfg(any(test, feature = "app-ui"))]
        return self.app_menus.has_entries();
        #[cfg(not(any(test, feature = "app-ui")))]
        false
    }

    fn retire_app_control_receivers(&mut self) {
        for control in self.app_controls.values_mut() {
            control.retire_receiver();
        }
    }

    fn position_for_property(&self) -> [f64; 4] {
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        if let Some(position) = self.observed_native_position {
            return position;
        }
        self.figure.position
    }

    fn new(handle: FigureHandle) -> Self {
        let mut state = Self::with_figure(handle, Self::blank(FigureKind::Plot));
        state.control_owner = Self::active_control_owner();
        state
    }

    fn active_control_owner() -> Option<crate::context::RuntimeContextLocalId> {
        crate::context::legacy::read_active(|runtime| runtime.and_then(Self::control_owner_for))
    }

    fn control_owner_for(
        runtime: &crate::context::RuntimeContext,
    ) -> Option<crate::context::RuntimeContextLocalId> {
        runtime
            .execution_assignment()
            .is_none()
            .then(|| runtime.local_identity())
    }

    fn blank(kind: FigureKind) -> Figure {
        match kind {
            // A new Figure has no authored title or labels. Empty strings
            // here would count as axes settings and draw default axes
            // before anything is plotted.
            FigureKind::Plot => Figure::new().with_grid(true),
            FigureKind::Ui => Figure::new_with_kind(kind),
        }
    }

    fn with_figure(handle: FigureHandle, figure: Figure) -> Self {
        let receiver = issue_figure_receiver(handle).ok();
        let state = Self::new_unowned(handle, receiver, figure);
        #[cfg(target_arch = "wasm32")]
        let state = {
            let mut state = state;
            invocation_retirement::claim(&mut state, handle);
            state
        };
        state
    }

    fn new_unowned(
        handle: FigureHandle,
        receiver: Option<(GraphicsReceiverRef, runmat_value::GraphicsReceiverOwner)>,
        mut figure: Figure,
    ) -> Self {
        // This Figure starts with no live menus. A retained paint snapshot
        // from another receiver cannot supply its menu-bar projection.
        figure.replace_app_menu_bar(None);
        Self::new_with_prepared_scene(handle, receiver, figure)
    }

    fn new_with_prepared_scene(
        handle: FigureHandle,
        receiver: Option<(GraphicsReceiverRef, runmat_value::GraphicsReceiverOwner)>,
        figure: Figure,
    ) -> Self {
        let (figure_receiver, figure_receiver_owner) = receiver.unzip();
        Self {
            figure: figure.into(),
            control_owner: None,
            session_owner: crate::context::legacy::active_local_identity(),
            app_menus: app_menu::MenuTree::default(),
            #[cfg(target_arch = "wasm32")]
            invocation_owner: None,
            scene_lease: GraphicsSceneLease::candidate(handle.as_u32()),
            figure_receiver,
            figure_receiver_owner,
            figure_value: None,
            #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
            observed_native_position: None,
            figure_app_data: AppData::default(),
            axes_receivers: HashMap::new(),
            ui_table_receivers: HashMap::new(),
            app_controls: HashMap::new(),
            active_axes: 0,
            tiles: None,
            tag: String::new(),
            user_data: None,
            theme_changed: None,
            #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
            theme_host: None,
            units: FigureUnits::Pixels,
            line_style_cycles: HashMap::new(),
            line_color_cycles: HashMap::new(),
            figure_color_order: None,
            zoom_mode: ZoomModeState::default(),
            last_enabled_zoom_motion: ZoomMotion::Both,
            zoom_axes_modes: HashMap::new(),
            zoom_baselines: HashMap::new(),
            pan_mode: PanModeState::default(),
            last_enabled_pan_motion: ZoomMotion::Both,
            pan_axes_modes: HashMap::new(),
            data_cursor_mode: DataCursorModeState::default(),
            mode_properties: Vec::new(),
            optimization_plots: HashMap::new(),
            waitbar: None,
            unclaimed_axes_revision: 0,
            revision: 0,
        }
    }

    fn take_figure_receiver(
        &mut self,
    ) -> Option<(GraphicsReceiverRef, runmat_value::GraphicsReceiverOwner)> {
        self.figure_receiver
            .take()
            .zip(self.figure_receiver_owner.take())
    }

    #[cfg(any(test, feature = "app-ui"))]
    fn retain_app_figure_value(
        &mut self,
        runtime: &crate::context::RuntimeContext,
        original: Option<&runmat_value::Value>,
        name: &'static str,
    ) -> BuiltinResult<()> {
        if self.figure.kind() != FigureKind::Ui
            || self.control_owner != Some(runtime.local_identity())
        {
            return Ok(());
        }
        let created;
        let value = if let Some(original) = original {
            original
        } else {
            let receiver = self
                .figure_receiver
                .as_ref()
                .ok_or_else(|| super::plotting_error(name, "Figure has no issued receiver"))?;
            let value = graphics_receiver::materialize_receiver_object(
                runmat_types::standard::FIGURE,
                receiver.clone(),
            )
            .map_err(|cause| plotting_error_with_source(name, cause.to_string(), cause))?;
            created = crate::execution::RootedValue::in_context(value, runtime)?;
            created.value()
        };
        self.figure_value = Some(callbacks::retain_value_in_context(
            Some(runtime),
            value.clone(),
            name,
        )?);
        Ok(())
    }

    fn hold(&self) -> bool {
        self.axes_next_plot(self.active_axes) == Some(AxesNextPlot::Add)
    }

    fn set_hold(&mut self, hold: bool) {
        self.set_hold_for_axes(self.active_axes, hold);
    }

    fn axes_next_plot(&self, index: usize) -> Option<AxesNextPlot> {
        self.figure
            .axes_metadata(index)
            .and_then(|meta| meta.next_plot)
    }

    fn set_hold_for_axes(&mut self, index: usize, hold: bool) {
        let next = if hold {
            Some(AxesNextPlot::Add)
        } else {
            self.figure
                .axes_metadata(index)
                .filter(|meta| meta.presentation == AxesPresentation::Ui)
                .map(|_| AxesNextPlot::Replace)
        };
        self.figure.set_axes_next_plot(index, next);
    }

    fn cycle_for_axes_mut(&mut self, axes_index: usize) -> &mut LineStyleCycle {
        self.line_style_cycles.entry(axes_index).or_default()
    }

    fn color_cycle_for_axes_mut(&mut self, axes_index: usize) -> &mut LineColorCycle {
        match self.line_color_cycles.entry(axes_index) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let mut cycle = LineColorCycle::default();
                if let Some(order) = self.figure_color_order.as_deref() {
                    cycle.set_order(order);
                }
                entry.insert(cycle)
            }
        }
    }

    fn reset_cycle(&mut self, axes_index: usize) {
        if let Some(cycle) = self.line_style_cycles.get_mut(&axes_index) {
            cycle.reset_cursor();
        }
        if let Some(cycle) = self.line_color_cycles.get_mut(&axes_index) {
            cycle.reset_cursor();
        }
    }
}

struct ActiveAxesContext {
    axes_index: usize,
    style_cycle_ptr: *mut LineStyleCycle,
    color_cycle_ptr: *mut LineColorCycle,
}

struct AxesContextGuard {
    _private: (),
}

impl AxesContextGuard {
    fn install(state: &mut FigureState, axes_index: usize) -> Self {
        let style_cycle_ptr = state.cycle_for_axes_mut(axes_index) as *mut LineStyleCycle;
        let color_cycle_ptr = state.color_cycle_for_axes_mut(axes_index) as *mut LineColorCycle;
        ACTIVE_AXES_CONTEXT.with(|ctx| {
            debug_assert!(
                ctx.borrow().is_none(),
                "plot axes context already installed"
            );
            ctx.borrow_mut().replace(ActiveAxesContext {
                axes_index,
                style_cycle_ptr,
                color_cycle_ptr,
            });
        });
        Self { _private: () }
    }
}

impl Drop for AxesContextGuard {
    fn drop(&mut self) {
        ACTIVE_AXES_CONTEXT.with(|ctx| {
            ctx.borrow_mut().take();
        });
    }
}

fn with_active_style_cycle<R>(
    axes_index: usize,
    f: impl FnOnce(&mut LineStyleCycle) -> R,
) -> Option<R> {
    ACTIVE_AXES_CONTEXT.with(|ctx| {
        let guard = ctx.borrow();
        let active = guard.as_ref()?;
        if active.axes_index != axes_index {
            return None;
        }
        let cycle = unsafe { &mut *active.style_cycle_ptr };
        Some(f(cycle))
    })
}

fn with_active_color_cycle<R>(
    axes_index: usize,
    f: impl FnOnce(&mut LineColorCycle) -> R,
) -> Option<R> {
    ACTIVE_AXES_CONTEXT.with(|ctx| {
        let guard = ctx.borrow();
        let active = guard.as_ref()?;
        if active.axes_index != axes_index {
            return None;
        }
        let cycle = unsafe { &mut *active.color_cycle_ptr };
        Some(f(cycle))
    })
}

struct PlotRegistry {
    current: FigureHandle,
    next_handle: FigureHandle,
    figures: HashMap<FigureHandle, FigureState>,
    // The host can switch the displayed figure between commands.
    session_current: HashMap<crate::context::RuntimeContextLocalId, FigureHandle>,
    scene_transaction_lease: Option<GraphicsSceneLease>,
    extra_scene_transaction_leases: Vec<GraphicsSceneLease>,
    root_defaults: HashMap<String, RootPropertyEntry>,
    root_app_data: AppData,
    root_units: String,
    root_show_hidden_handles: bool,
    plot_children: PlotChildRegistry,
    // A non-owning reverse index of emitted numeric Axes handles. The
    // corresponding FigureState entry owns the exact receiver and app data.
    axes_aliases: HashMap<u64, (FigureHandle, usize)>,
    retired_axes_receivers: Vec<AxesReceiverEntry>,
    link_axes_groups: Vec<LinkAxesGroup>,
    #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
    child_waiters: child_wait::Waiters,
}

#[derive(Clone, Debug)]
pub struct RootPropertyEntry {
    pub display_name: String,
    pub value: RootPropertyValue,
}

#[derive(Clone, Debug)]
pub enum RootPropertyValue {
    Bool(bool),
    Num(f64),
    String(String),
    Tensor(Tensor),
    StringArray(StringArray),
}

#[derive(Clone, Debug)]
pub struct HistogramHandleState {
    pub figure: FigureHandle,
    pub axes_index: usize,
    pub plot_index: usize,
    pub bin_edges: Vec<f64>,
    pub raw_counts: Vec<f64>,
    pub normalization: String,
    pub normalization_denominator: f64,
    pub display_name: Option<String>,
    pub metadata: HistogramHandleMetadata,
}

#[derive(Clone, Debug)]
pub struct HistogramHandleMetadata {
    pub data: Option<Tensor>,
    pub display_style: String,
    pub face_color: String,
    pub face_alpha: f64,
    pub edge_color: String,
    pub bin_width: f64,
    pub bin_limits: (f64, f64),
    pub is_polar: bool,
}

impl HistogramHandleMetadata {
    pub fn new(bin_edges: &[f64]) -> Self {
        let bin_width = bin_edges
            .windows(2)
            .next()
            .map(|pair| pair[1] - pair[0])
            .unwrap_or(0.0);
        let bin_limits = (
            bin_edges.first().copied().unwrap_or(0.0),
            bin_edges.last().copied().unwrap_or(0.0),
        );
        Self {
            data: None,
            display_style: "bar".into(),
            face_color: "auto".into(),
            face_alpha: 1.0,
            edge_color: "auto".into(),
            bin_width,
            bin_limits,
            is_polar: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Histogram2HandleState {
    pub figure: FigureHandle,
    pub axes_index: usize,
    pub plot_index: usize,
    pub values: Tensor,
    pub raw_counts: Tensor,
    pub x_bin_edges: Vec<f64>,
    pub y_bin_edges: Vec<f64>,
    pub normalization: String,
    pub normalization_denominator: f64,
    pub display_style: crate::builtins::plotting::histogram2::Histogram2DisplayStyle,
    pub show_empty_bins: bool,
    pub face_alpha: f64,
    pub display_name: Option<String>,
    pub data: Option<Tensor>,
}

#[derive(Clone, Debug)]
pub struct StemHandleState {
    pub figure: FigureHandle,
    pub axes_index: usize,
    pub plot_index: usize,
}

#[derive(Clone, Debug)]
pub struct SimplePlotHandleState {
    pub figure: FigureHandle,
    pub axes_index: usize,
    pub plot_index: usize,
}

#[derive(Clone, Debug)]
pub struct AnimatedLineHandleState {
    pub figure: FigureHandle,
    pub axes_index: usize,
    pub plot_index: usize,
    pub is_3d: bool,
    pub maximum_num_points: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct ErrorBarHandleState {
    pub figure: FigureHandle,
    pub axes_index: usize,
    pub plot_index: usize,
}

#[derive(Clone, Debug)]
pub struct QuiverHandleState {
    pub figure: FigureHandle,
    pub axes_index: usize,
    pub plot_index: usize,
    pub is_3d: bool,
}

#[derive(Clone, Debug)]
pub struct ImageHandleState {
    pub figure: FigureHandle,
    pub axes_index: usize,
    pub plot_index: usize,
    pub c_data: Option<Tensor>,
    pub c_data_mapping: String,
}

#[derive(Clone, Debug)]
pub struct ConfusionData {
    pub counts: Tensor,
    pub row_summary: &'static str,
    pub column_summary: &'static str,
    pub normalization: &'static str,
}

#[derive(Clone, Debug)]
pub struct HeatmapHandleState {
    pub confusion: Option<ConfusionData>,
    pub figure: FigureHandle,
    pub axes_index: usize,
    pub plot_index: usize,
    pub x_labels: Vec<String>,
    pub y_labels: Vec<String>,
    pub color_data: Tensor,
    pub color_limits: Option<Tensor>,
}

#[derive(Clone, Debug)]
pub struct BinscatterHandleState {
    pub figure: FigureHandle,
    pub axes_index: usize,
    pub plot_index: usize,
    pub values: Tensor,
    pub x_bin_edges: Vec<f64>,
    pub y_bin_edges: Vec<f64>,
    pub x_data: Tensor,
    pub y_data: Tensor,
    pub num_bins: [usize; 2],
    pub auto_bins: bool,
    pub x_limits_option: Option<Tensor>,
    pub y_limits_option: Option<Tensor>,
    pub x_limits: (f64, f64),
    pub y_limits: (f64, f64),
    pub show_empty_bins: bool,
    pub face_alpha: f64,
    pub display_name: Option<String>,
}

#[derive(Clone, Debug)]
pub struct FunctionSurfaceHandleState {
    pub figure: FigureHandle,
    pub axes_index: usize,
    pub plot_index: usize,
    pub mesh_density: usize,
    pub x_range: (f64, f64),
    pub y_range: (f64, f64),
    pub function: FunctionSurfaceFunctionState,
}

#[derive(Clone, Debug)]
pub enum FunctionSurfaceFunctionState {
    Explicit(FunctionSurfaceFunctionRef),
    Parametric {
        x: FunctionSurfaceFunctionRef,
        y: FunctionSurfaceFunctionRef,
        z: FunctionSurfaceFunctionRef,
    },
}

#[derive(Clone, Debug)]
pub enum FunctionSurfaceFunctionRef {
    FunctionHandle(String),
    ExternalFunctionHandle(String),
    MethodFunctionHandle(String),
    /// Retain the actual callable, including its exact definition owner and
    /// captured environment, rather than reconstructing it from display data.
    OwnedCallable(callbacks::PlotCallableToken),
}

#[derive(Clone, Debug)]
pub struct FunctionContourHandleState {
    pub figure: FigureHandle,
    pub axes_index: usize,
    pub plot_index: usize,
    pub mesh_density: usize,
    pub x_range: (f64, f64),
    pub y_range: (f64, f64),
    pub function: FunctionSurfaceFunctionRef,
    pub fill: bool,
}

#[derive(Clone, Debug)]
pub struct AreaHandleState {
    pub figure: FigureHandle,
    pub axes_index: usize,
    pub plot_index: usize,
}

#[derive(Clone, Debug)]
pub struct TextAnnotationHandleState {
    pub figure: FigureHandle,
    pub axes_index: usize,
    pub annotation_index: usize,
    pub position_source: Option<runmat_plot::plots::NumericPlotData>,
}

#[derive(Clone, Debug)]
pub struct TextScatterHandleState {
    pub figure: FigureHandle,
    pub axes_index: usize,
    pub annotation_indices: Vec<usize>,
    pub marker_plot_index: Option<usize>,
    pub is_3d: bool,
    pub x_data: runmat_plot::plots::NumericPlotData,
    pub y_data: runmat_plot::plots::NumericPlotData,
    pub z_data: Option<runmat_plot::plots::NumericPlotData>,
    pub text_data: Vec<String>,
    pub text_density_percentage: f64,
    pub max_text_length: usize,
    pub marker_color: TextScatterMarkerColor,
    pub marker_size: f64,
    pub color_data: Option<Vec<glam::Vec4>>,
    pub colors: Vec<glam::Vec4>,
    pub visible: bool,
    pub base_style: runmat_plot::plots::TextStyle,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TextScatterMarkerColor {
    Auto,
    None,
    Color(glam::Vec4),
}

#[derive(Clone, Debug)]
pub struct WordCloudHandleState {
    pub figure: FigureHandle,
    pub axes_index: usize,
    pub annotation_indices: Vec<usize>,
    pub word_data: Vec<String>,
    pub size_data: Vec<f64>,
    pub word_variable: String,
    pub size_variable: String,
    pub max_display_words: usize,
    pub color: Vec<glam::Vec4>,
    pub highlight_color: glam::Vec4,
    pub shape: String,
    pub layout_num: usize,
    pub size_power: f64,
    pub title: String,
    pub title_font_name: String,
    pub visible: bool,
    pub font_name: String,
    pub box_visible: bool,
    pub units: String,
    pub position: [f64; 4],
    pub handle_visibility: String,
    pub display_name: String,
    pub tag: String,
}

#[derive(Clone, Debug)]
pub struct StackedSourceTableSnapshot {
    pub classes: Vec<String>,
    pub variable_names: Vec<Vec<String>>,
}

#[derive(Clone, Debug)]
pub struct StackedPlotHandleState {
    pub figure: FigureHandle,
    pub axes_indices: Vec<usize>,
    pub line_plot_indices: Vec<usize>,
    pub line_group_counts: Vec<usize>,
    pub line_labels: Vec<String>,
    pub x_data: Vec<f64>,
    pub y_data: Vec<Vec<f64>>,
    pub x_source: Option<Tensor>,
    pub y_sources: Vec<Tensor>,
    pub display_variables: Vec<String>,
    pub source_table: Option<StackedSourceTableSnapshot>,
    pub x_variable: Vec<String>,
    pub combine_matching_names: bool,
    pub x_label: String,
    pub title: String,
    pub appearance: crate::builtins::plotting::style::LineAppearance,
    pub visible: bool,
    pub grid_visible: bool,
    pub x_limits: Option<(f64, f64)>,
}

#[derive(Clone, Debug)]
pub struct BoxChartHandleState {
    pub figure: FigureHandle,
    pub axes_index: usize,
    pub indices: Vec<usize>,
    pub data: BoxChartData,
}

#[derive(Clone, Debug)]
pub enum BoxChartGroups {
    Numeric(Tensor),
    Categories(crate::builtins::table::CategoricalSnapshot),
}

#[derive(Clone, Debug)]
pub struct BoxChartData {
    pub samples: Tensor,
    pub groups: Option<BoxChartGroups>,
    pub width: f64,
    pub horizontal: bool,
    pub face: glam::Vec4,
}

#[derive(Clone, Debug)]
pub enum PlotChildHandleState {
    Decoration(PlotDecoration),
    ColorBar(ColorBarHandleState),
    Histogram(HistogramHandleState),
    Histogram2(Histogram2HandleState),
    Line(SimplePlotHandleState),
    AnimatedLine(AnimatedLineHandleState),
    Scatter(SimplePlotHandleState),
    Bubble(SimplePlotHandleState),
    Bar(SimplePlotHandleState),
    BarBaseline(SimplePlotHandleState),
    Stem(StemHandleState),
    ErrorBar(ErrorBarHandleState),
    Stairs(SimplePlotHandleState),
    Quiver(QuiverHandleState),
    Image(ImageHandleState),
    Heatmap(HeatmapHandleState),
    Binscatter(BinscatterHandleState),
    FunctionSurface(FunctionSurfaceHandleState),
    FunctionContour(FunctionContourHandleState),
    Area(AreaHandleState),
    Surface(SimplePlotHandleState),
    Rectangle(SimplePlotHandleState),
    Patch(SimplePlotHandleState),
    Line3(SimplePlotHandleState),
    Scatter3(SimplePlotHandleState),
    Contour(SimplePlotHandleState),
    ContourFill(SimplePlotHandleState),
    ReferenceLine(SimplePlotHandleState),
    ConstantRegion(SimplePlotHandleState),
    PolarCompassPlot(SimplePlotHandleState),
    Pie(SimplePlotHandleState),
    Canvas {
        figure: FigureHandle,
        id: u64,
        kind: &'static str,
    },
    Text(TextAnnotationHandleState),
    TextScatter(TextScatterHandleState),
    WordCloud(WordCloudHandleState),
    BoxChart(BoxChartHandleState),
    StackedPlot(StackedPlotHandleState),
}

#[path = "state/chart_identity.rs"]
mod chart_identity;
#[path = "state/decoration.rs"]
mod decoration;
#[cfg(test)]
pub use decoration::decode_plot_object_handle;
pub(crate) use decoration::discover_axes_decorations;
pub use decoration::PlotDecoration;
pub(crate) use decoration::{decoration_handle, is_decoration_alias, live_decoration_receiver};

#[path = "state/property_selection.rs"]
mod property_selection;
pub(crate) use property_selection::{GraphicsPropertySelection, GraphicsPropertySnapshot};
#[path = "state/app_figure.rs"]
mod app_figure;
pub(crate) use app_figure::SelectedAppFigure;
#[path = "state/app_axes.rs"]
pub(crate) mod app_axes;
#[path = "state/axes_language.rs"]
pub(crate) mod axes_language;
#[path = "state/figure_theme_callback.rs"]
mod figure_theme_callback;
pub(crate) use app_axes::{create_app_axes, create_grid_app_axes};
#[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
pub(crate) use figure_theme_callback::host::{
    request_host_palette_changed, sync_all_theme_host_requests, sync_theme_host_request,
};
pub(crate) use figure_theme_callback::{
    figure_palette, run_theme_changed, set_figure_theme_changed_for_property, ThemeChangedCallback,
};
#[path = "state/app_control.rs"]
pub mod app_control;
#[path = "state/app_menu.rs"]
pub(crate) mod app_menu;
#[path = "state/app_table.rs"]
pub(crate) mod app_table;
#[path = "state/property_snapshot.rs"]
mod property_snapshot;
#[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
pub(crate) use property_snapshot::committed_axes_limit;
pub(crate) use property_snapshot::{
    axes_property_snapshot_alias, figure_property_snapshot_alias, AxesDerivedQuery,
    AxesLimitProperty, AxesPropertySnapshot, FigurePropertySnapshot,
};

impl PlotChildHandleState {
    pub fn figure_axes(&self) -> (FigureHandle, usize) {
        match self {
            Self::Decoration(decoration) => (decoration.figure, decoration.axes),
            Self::ColorBar(state) => (state.figure, state.axes_index),
            Self::Histogram(state) => (state.figure, state.axes_index),
            Self::Histogram2(state) => (state.figure, state.axes_index),
            Self::Line(state)
            | Self::Scatter(state)
            | Self::Bubble(state)
            | Self::BarBaseline(state)
            | Self::Bar(state)
            | Self::Stairs(state)
            | Self::Surface(state)
            | Self::Rectangle(state)
            | Self::Patch(state)
            | Self::Line3(state)
            | Self::Scatter3(state)
            | Self::Contour(state)
            | Self::ContourFill(state)
            | Self::ReferenceLine(state)
            | Self::ConstantRegion(state)
            | Self::PolarCompassPlot(state)
            | Self::Pie(state) => (state.figure, state.axes_index),
            Self::AnimatedLine(state) => (state.figure, state.axes_index),
            Self::Stem(state) => (state.figure, state.axes_index),
            Self::ErrorBar(state) => (state.figure, state.axes_index),
            Self::Quiver(state) => (state.figure, state.axes_index),
            Self::Image(state) => (state.figure, state.axes_index),
            Self::Heatmap(state) => (state.figure, state.axes_index),
            Self::Binscatter(state) => (state.figure, state.axes_index),
            Self::FunctionSurface(state) => (state.figure, state.axes_index),
            Self::FunctionContour(state) => (state.figure, state.axes_index),
            Self::Area(state) => (state.figure, state.axes_index),
            // Canvas children belong to the figure and never match a live axes.
            Self::Canvas { figure, .. } => (*figure, usize::MAX),
            Self::Text(state) => (state.figure, state.axes_index),
            Self::TextScatter(state) => (state.figure, state.axes_index),
            Self::WordCloud(state) => (state.figure, state.axes_index),
            Self::BoxChart(state) => (state.figure, state.axes_index),
            Self::StackedPlot(state) => (
                state.figure,
                state.axes_indices.first().copied().unwrap_or(0),
            ),
        }
    }

    pub fn plot_index(&self) -> Option<usize> {
        Some(match self {
            Self::Decoration(_) => return None,
            Self::ColorBar(_) => return None,
            Self::Histogram(state) => state.plot_index,
            Self::Histogram2(state) => state.plot_index,
            Self::Line(state)
            | Self::Scatter(state)
            | Self::Bubble(state)
            | Self::BarBaseline(state)
            | Self::Bar(state)
            | Self::Stairs(state)
            | Self::Surface(state)
            | Self::Rectangle(state)
            | Self::Patch(state)
            | Self::Line3(state)
            | Self::Scatter3(state)
            | Self::Contour(state)
            | Self::ContourFill(state)
            | Self::ReferenceLine(state)
            | Self::ConstantRegion(state)
            | Self::PolarCompassPlot(state)
            | Self::Pie(state) => state.plot_index,
            Self::AnimatedLine(state) => state.plot_index,
            Self::Stem(state) => state.plot_index,
            Self::ErrorBar(state) => state.plot_index,
            Self::Quiver(state) => state.plot_index,
            Self::Image(state) => state.plot_index,
            Self::Heatmap(state) => state.plot_index,
            Self::Binscatter(state) => state.plot_index,
            Self::FunctionSurface(state) => state.plot_index,
            Self::FunctionContour(state) => state.plot_index,
            Self::Area(state) => state.plot_index,
            Self::Canvas { .. } | Self::Text(_) => return None,
            Self::TextScatter(state) => return state.marker_plot_index,
            Self::WordCloud(_) => return None,
            Self::BoxChart(state) => return state.indices.first().copied(),
            Self::StackedPlot(state) => return state.line_plot_indices.first().copied(),
        })
    }

    pub fn with_plot_location(
        &self,
        figure: FigureHandle,
        axes_index: usize,
        plot_index: usize,
    ) -> Option<Self> {
        Some(match self {
            Self::Histogram(state) => Self::Histogram(HistogramHandleState {
                figure,
                axes_index,
                plot_index,
                bin_edges: state.bin_edges.clone(),
                raw_counts: state.raw_counts.clone(),
                normalization: state.normalization.clone(),
                normalization_denominator: state.normalization_denominator,
                display_name: state.display_name.clone(),
                metadata: state.metadata.clone(),
            }),
            Self::Histogram2(state) => Self::Histogram2(Histogram2HandleState {
                figure,
                axes_index,
                plot_index,
                values: state.values.clone(),
                raw_counts: state.raw_counts.clone(),
                x_bin_edges: state.x_bin_edges.clone(),
                y_bin_edges: state.y_bin_edges.clone(),
                normalization: state.normalization.clone(),
                normalization_denominator: state.normalization_denominator,
                display_style: state.display_style,
                show_empty_bins: state.show_empty_bins,
                face_alpha: state.face_alpha,
                display_name: state.display_name.clone(),
                data: state.data.clone(),
            }),
            Self::Line(_) => Self::Line(SimplePlotHandleState {
                figure,
                axes_index,
                plot_index,
            }),
            Self::Scatter(_) => Self::Scatter(SimplePlotHandleState {
                figure,
                axes_index,
                plot_index,
            }),
            Self::Bubble(_) => Self::Bubble(SimplePlotHandleState {
                figure,
                axes_index,
                plot_index,
            }),
            Self::BarBaseline(_) => Self::BarBaseline(SimplePlotHandleState {
                figure,
                axes_index,
                plot_index,
            }),
            Self::Bar(_) => Self::Bar(SimplePlotHandleState {
                figure,
                axes_index,
                plot_index,
            }),
            Self::Stairs(_) => Self::Stairs(SimplePlotHandleState {
                figure,
                axes_index,
                plot_index,
            }),
            Self::Surface(_) => Self::Surface(SimplePlotHandleState {
                figure,
                axes_index,
                plot_index,
            }),
            Self::Patch(_) => Self::Patch(SimplePlotHandleState {
                figure,
                axes_index,
                plot_index,
            }),
            Self::Rectangle(_) => Self::Rectangle(SimplePlotHandleState {
                figure,
                axes_index,
                plot_index,
            }),
            Self::Line3(_) => Self::Line3(SimplePlotHandleState {
                figure,
                axes_index,
                plot_index,
            }),
            Self::Scatter3(_) => Self::Scatter3(SimplePlotHandleState {
                figure,
                axes_index,
                plot_index,
            }),
            Self::Contour(_) => Self::Contour(SimplePlotHandleState {
                figure,
                axes_index,
                plot_index,
            }),
            Self::ContourFill(_) => Self::ContourFill(SimplePlotHandleState {
                figure,
                axes_index,
                plot_index,
            }),
            Self::ReferenceLine(_) => Self::ReferenceLine(SimplePlotHandleState {
                figure,
                axes_index,
                plot_index,
            }),
            Self::ConstantRegion(_) => Self::ConstantRegion(SimplePlotHandleState {
                figure,
                axes_index,
                plot_index,
            }),
            Self::PolarCompassPlot(_) => Self::PolarCompassPlot(SimplePlotHandleState {
                figure,
                axes_index,
                plot_index,
            }),
            Self::Pie(_) => Self::Pie(SimplePlotHandleState {
                figure,
                axes_index,
                plot_index,
            }),
            Self::AnimatedLine(state) => Self::AnimatedLine(AnimatedLineHandleState {
                figure,
                axes_index,
                plot_index,
                is_3d: state.is_3d,
                maximum_num_points: state.maximum_num_points,
            }),
            Self::Stem(_) => Self::Stem(StemHandleState {
                figure,
                axes_index,
                plot_index,
            }),
            Self::ErrorBar(_) => Self::ErrorBar(ErrorBarHandleState {
                figure,
                axes_index,
                plot_index,
            }),
            Self::Quiver(state) => Self::Quiver(QuiverHandleState {
                figure,
                axes_index,
                plot_index,
                is_3d: state.is_3d,
            }),
            Self::Image(state) => Self::Image(ImageHandleState {
                figure,
                axes_index,
                plot_index,
                c_data: state.c_data.clone(),
                c_data_mapping: state.c_data_mapping.clone(),
            }),
            Self::Heatmap(state) => Self::Heatmap(HeatmapHandleState {
                confusion: state.confusion.clone(),
                figure,
                axes_index,
                plot_index,
                x_labels: state.x_labels.clone(),
                y_labels: state.y_labels.clone(),
                color_data: state.color_data.clone(),
                color_limits: state.color_limits.clone(),
            }),
            Self::Binscatter(state) => Self::Binscatter(BinscatterHandleState {
                figure,
                axes_index,
                plot_index,
                values: state.values.clone(),
                x_bin_edges: state.x_bin_edges.clone(),
                y_bin_edges: state.y_bin_edges.clone(),
                x_data: state.x_data.clone(),
                y_data: state.y_data.clone(),
                num_bins: state.num_bins,
                auto_bins: state.auto_bins,
                x_limits_option: state.x_limits_option.clone(),
                y_limits_option: state.y_limits_option.clone(),
                x_limits: state.x_limits,
                y_limits: state.y_limits,
                show_empty_bins: state.show_empty_bins,
                face_alpha: state.face_alpha,
                display_name: state.display_name.clone(),
            }),
            Self::FunctionSurface(state) => Self::FunctionSurface(FunctionSurfaceHandleState {
                figure,
                axes_index,
                plot_index,
                mesh_density: state.mesh_density,
                x_range: state.x_range,
                y_range: state.y_range,
                function: state.function.clone(),
            }),
            Self::FunctionContour(state) => Self::FunctionContour(FunctionContourHandleState {
                figure,
                axes_index,
                plot_index,
                mesh_density: state.mesh_density,
                x_range: state.x_range,
                y_range: state.y_range,
                function: state.function.clone(),
                fill: state.fill,
            }),
            Self::Area(_) => Self::Area(AreaHandleState {
                figure,
                axes_index,
                plot_index,
            }),
            Self::ColorBar(_)
            | Self::Decoration(_)
            | Self::Canvas { .. }
            | Self::Text(_)
            | Self::TextScatter(_) => return None,
            Self::WordCloud(_) => return None,
            Self::BoxChart(_) | Self::StackedPlot(_) => return None,
        })
    }

    pub fn type_name(&self) -> &'static str {
        self.chart_identity().1
    }
}

impl PlotRegistry {
    fn foreign_figure(&self, handle: FigureHandle) -> bool {
        crate::context::legacy::active_local_identity().is_some_and(|owner| {
            self.figures
                .get(&handle)
                .and_then(|state| state.session_owner)
                .is_some_and(|id| id != owner)
        })
    }

    // Native hosts also access the registry between commands. Preserve
    // host selections, but never inherit a different session's target.
    fn restore_session_current(&mut self) {
        let Some(owner) = crate::context::legacy::active_local_identity() else {
            return;
        };
        if let Some(state) = self.figures.get(&self.current) {
            if state.session_owner.is_none() || state.session_owner == Some(owner) {
                return;
            }
        }
        self.current = self
            .session_current
            .get(&owner)
            .copied()
            .filter(|handle| {
                self.figures
                    .get(handle)
                    .is_some_and(|state| state.session_owner == Some(owner))
            })
            .unwrap_or_else(|| self.unused_handle(FigureHandle::default()));
    }

    fn unused_handle(&self, mut candidate: FigureHandle) -> FigureHandle {
        while self.figures.contains_key(&candidate) {
            candidate = FigureHandle::from(candidate.as_u32().wrapping_add(1));
        }
        candidate
    }
}

impl Default for PlotRegistry {
    fn default() -> Self {
        Self {
            current: FigureHandle::default(),
            next_handle: FigureHandle::default().next(),
            figures: HashMap::new(),
            session_current: HashMap::new(),
            scene_transaction_lease: None,
            extra_scene_transaction_leases: Vec::new(),
            root_defaults: HashMap::new(),
            root_app_data: AppData::default(),
            root_units: "pixels".to_string(),
            root_show_hidden_handles: false,
            plot_children: PlotChildRegistry::default(),
            axes_aliases: HashMap::new(),
            retired_axes_receivers: Vec::new(),
            link_axes_groups: Vec::new(),
            #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
            child_waiters: child_wait::Waiters::default(),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
static REGISTRY: OnceCell<Mutex<PlotRegistry>> = OnceCell::new();

static TEST_PLOT_REGISTRY_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    static TEST_PLOT_OUTER_LOCK_HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[doc(hidden)]
pub struct PlotTestLockGuard {
    _guard: std::sync::MutexGuard<'static, ()>,
    #[cfg(test)]
    _global_state: crate::builtins::common::test_support::GlobalStateTestGuard,
    #[cfg(not(target_arch = "wasm32"))]
    disable_previous: Option<std::ffi::OsString>,
    #[cfg(not(target_arch = "wasm32"))]
    host_previous: Option<std::ffi::OsString>,
}

impl Drop for PlotTestLockGuard {
    fn drop(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            restore_env_var(
                "RUNMAT_DISABLE_INTERACTIVE_PLOTS",
                self.disable_previous.take(),
            );
            restore_env_var("RUNMAT_HOST_MANAGED_PLOTS", self.host_previous.take());
        }
        TEST_PLOT_OUTER_LOCK_HELD.with(|flag| flag.set(false));
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl PlotTestLockGuard {
    #[doc(hidden)]
    pub fn disable_host_managed_plot_env(&self) -> HostManagedPlotEnvGuard<'_> {
        // The returned guard borrows `self`, so TEST_PLOT_REGISTRY_LOCK stays held
        // for the full duration of this process-env override.
        let previous = std::env::var_os("RUNMAT_HOST_MANAGED_PLOTS");
        unsafe {
            std::env::remove_var("RUNMAT_HOST_MANAGED_PLOTS");
        }
        HostManagedPlotEnvGuard {
            _plot_guard: self,
            previous,
        }
    }
}

#[doc(hidden)]
pub fn lock_plot_test_registry() -> PlotTestLockGuard {
    // The registry lock is not reentrant: a second request from the thread
    // that holds it would wait for itself and hang the whole suite.
    assert!(
        !TEST_PLOT_OUTER_LOCK_HELD.with(|flag| flag.get()),
        "this thread already holds the plot test lock; take it once per test and pass the guard to helpers"
    );
    // Plot fixtures may also use RNG or acceleration fixtures. Acquire their
    // shared outer guard first so both nesting orders have one lock order.
    #[cfg(test)]
    let global_state = crate::builtins::common::test_support::global_state_test_guard();
    let guard = TEST_PLOT_REGISTRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    TEST_PLOT_OUTER_LOCK_HELD.with(|flag| flag.set(true));
    #[cfg(not(target_arch = "wasm32"))]
    let disable_previous = std::env::var_os("RUNMAT_DISABLE_INTERACTIVE_PLOTS");
    #[cfg(not(target_arch = "wasm32"))]
    let host_previous = std::env::var_os("RUNMAT_HOST_MANAGED_PLOTS");
    #[cfg(not(target_arch = "wasm32"))]
    set_plot_test_env_vars();
    PlotTestLockGuard {
        _guard: guard,
        #[cfg(test)]
        _global_state: global_state,
        #[cfg(not(target_arch = "wasm32"))]
        disable_previous,
        #[cfg(not(target_arch = "wasm32"))]
        host_previous,
    }
}

#[doc(hidden)]
#[cfg(not(target_arch = "wasm32"))]
pub struct HostManagedPlotEnvGuard<'a> {
    _plot_guard: &'a PlotTestLockGuard,
    previous: Option<std::ffi::OsString>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for HostManagedPlotEnvGuard<'_> {
    fn drop(&mut self) {
        restore_env_var("RUNMAT_HOST_MANAGED_PLOTS", self.previous.take());
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn set_plot_test_env_vars() {
    unsafe {
        std::env::set_var("RUNMAT_DISABLE_INTERACTIVE_PLOTS", "1");
        std::env::set_var("RUNMAT_HOST_MANAGED_PLOTS", "1");
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn restore_env_var(key: &'static str, previous: Option<std::ffi::OsString>) {
    unsafe {
        if let Some(previous) = previous {
            std::env::set_var(key, previous);
        } else {
            std::env::remove_var(key);
        }
    }
}

#[cfg(target_arch = "wasm32")]
runmat_thread_local! {
    static REGISTRY: RefCell<PlotRegistry> = RefCell::new(PlotRegistry::default());
}

#[cfg(not(target_arch = "wasm32"))]
type RegistryBackendGuard<'a> = MutexGuard<'a, PlotRegistry>;
#[cfg(target_arch = "wasm32")]
type RegistryBackendGuard<'a> = std::cell::RefMut<'a, PlotRegistry>;

struct PlotRegistryGuard<'a> {
    inner: RegistryBackendGuard<'a>,
    #[cfg(test)]
    _test_lock: Option<std::sync::MutexGuard<'static, ()>>,
    // Rust drops fields in declaration order. The registry and optional test
    // lock retire before the exact scene identities and removed child owners
    // held here. Graphics values may finalize or reenter plotting on drop.
    _scene_transaction_lease: Option<GraphicsSceneLease>,
    _extra_scene_transaction_leases: Vec<GraphicsSceneLease>,
    _retired_plot_children: Vec<PlotChildEntry>,
    _retired_axes_receivers: Vec<AxesReceiverEntry>,
    #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
    axes_property_wakeups: axes_wait_property::Wakeups,
    #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
    child_wakeups: child_wait::Wakeups,
}

impl<'a> PlotRegistryGuard<'a> {
    #[cfg(test)]
    fn new(
        mut inner: RegistryBackendGuard<'a>,
        _test_lock: Option<std::sync::MutexGuard<'static, ()>>,
    ) -> Self {
        inner.restore_session_current();
        Self {
            inner,
            _test_lock,
            _scene_transaction_lease: None,
            _extra_scene_transaction_leases: Vec::new(),
            _retired_plot_children: Vec::new(),
            _retired_axes_receivers: Vec::new(),
            #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
            axes_property_wakeups: axes_wait_property::Wakeups::default(),
            #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
            child_wakeups: child_wait::Wakeups::default(),
        }
    }

    #[cfg(not(test))]
    fn new(mut inner: RegistryBackendGuard<'a>) -> Self {
        inner.restore_session_current();
        Self {
            inner,
            _scene_transaction_lease: None,
            _extra_scene_transaction_leases: Vec::new(),
            _retired_plot_children: Vec::new(),
            _retired_axes_receivers: Vec::new(),
            #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
            axes_property_wakeups: axes_wait_property::Wakeups::default(),
            #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
            child_wakeups: child_wait::Wakeups::default(),
        }
    }
}

impl PlotRegistryGuard<'_> {
    /// A callback's own plotting (`surf`, `title`, `colormap` into an axes of
    /// its Figure) mints the Figure's next scene in this transaction. The
    /// running callback's mutation scope follows that successor, so the
    /// callback still holds its Figure when it returns and its later control
    /// updates (`label.Text = ...`) admit. A scope that no longer holds the
    /// predecessor (suspended, retired, or already advanced by an app-control
    /// write that recorded its own successor) is left unchanged.
    fn hand_successors_to_running_callback(&self) {
        let Some(predecessor) = self._scene_transaction_lease.as_ref() else {
            return;
        };
        let Some(scope) = crate::context::legacy::read_active(|runtime| {
            runtime.and_then(crate::context::RuntimeContext::graphics_callback_mutation)
        }) else {
            return;
        };
        for predecessor in std::iter::once(predecessor).chain(&self._extra_scene_transaction_leases)
        {
            if predecessor.figure() != scope.figure() {
                continue;
            }
            let Some(state) = self
                .inner
                .figures
                .get(&FigureHandle::from(predecessor.figure()))
            else {
                continue;
            };
            let Some(receiver) = state.figure_receiver.as_ref() else {
                continue;
            };
            if scope.admits(receiver, predecessor) {
                scope.record_successor(receiver, predecessor, &state.scene_lease);
            }
        }
    }
}

impl Drop for PlotRegistryGuard<'_> {
    fn drop(&mut self) {
        let current = self.inner.current;
        if let Some(owner) = self
            .inner
            .figures
            .get(&current)
            .and_then(|s| s.session_owner)
        {
            if self.inner.session_current.get(&owner) != Some(&current) {
                self.inner.session_current.insert(owner, current);
            }
        }
        self._scene_transaction_lease = self.inner.scene_transaction_lease.take();
        self._extra_scene_transaction_leases =
            std::mem::take(&mut self.inner.extra_scene_transaction_leases);
        self.hand_successors_to_running_callback();
        #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
        for predecessor in self
            ._scene_transaction_lease
            .iter()
            .chain(&self._extra_scene_transaction_leases)
        {
            if let Some(state) = self
                .inner
                .figures
                .get_mut(&FigureHandle::from(predecessor.figure()))
            {
                self.axes_property_wakeups.latch_scene(state);
            }
        }
        #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
        if !self.inner.child_waiters.is_empty() {
            // Plot child and uitable waits latch in the same pass. A deleted
            // object or closed Figure retires its waits on any guard release.
            self.child_wakeups.latch(&mut self.inner);
        }
        self._retired_plot_children = std::mem::take(&mut self.inner.plot_children.retired);
        self._retired_axes_receivers = std::mem::take(&mut self.inner.retired_axes_receivers);
    }
}

impl<'a> Deref for PlotRegistryGuard<'a> {
    type Target = PlotRegistry;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<'a> DerefMut for PlotRegistryGuard<'a> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

const AXES_INDEX_BITS: u32 = 20;
const AXES_INDEX_MASK: u64 = (1 << AXES_INDEX_BITS) - 1;
#[path = "state/receiver_alias.rs"]
mod receiver_alias;
use receiver_alias::next_chart_alias;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlotObjectKind {
    Title = 1,
    XLabel = 2,
    YLabel = 3,
    ZLabel = 4,
    Legend = 5,
    SuperTitle = 6,
    Subtitle = 7,
    XAxis = 8,
    YAxis = 9,
}

#[derive(Debug, Error)]
pub enum FigureError {
    #[error(transparent)]
    ReceiverIdentity(#[from] GraphicsReceiverIssueError),
    #[error("figure handle {0} does not exist")]
    InvalidHandle(u32),
    #[error("subplot grid dimensions must be positive (rows={rows}, cols={cols})")]
    InvalidSubplotGrid { rows: usize, cols: usize },
    #[error("subplot index {index} is out of range for a {rows}x{cols} grid")]
    InvalidSubplotIndex {
        rows: usize,
        cols: usize,
        index: usize,
    },
    #[error("invalid axes handle")]
    InvalidAxesHandle,
    #[error("UIAxes character units require host control-font metrics")]
    AxesCharacterUnitsUnavailable,
    #[error("axes position cannot be represented in the requested units")]
    UnconvertibleAxesPosition,
    #[error("invalid plot object handle")]
    InvalidPlotObjectHandle,
    #[error("plot changed while reading its GPU data")]
    StalePlotSnapshot,
    #[error("failed to render figure snapshot: {source}")]
    RenderFailure {
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
}

fn map_figure_error(builtin: &'static str, err: FigureError) -> RuntimeError {
    let message = format!("{builtin}: {err}");
    plotting_error_with_source(builtin, message, err)
}

pub(crate) fn clear_figure_with_builtin(
    builtin: &'static str,
    target: Option<FigureHandle>,
) -> BuiltinResult<FigureHandle> {
    #[cfg(any(test, feature = "app-ui"))]
    {
        let guard = registry();
        if guard
            .figures
            .get(&target.unwrap_or(guard.current))
            .is_some_and(|state| {
                state.app_menus.is_closing() || app_control::lifecycle::figure_needs_deletion(state)
            })
        {
            return Err(super::plotting_error(
                builtin,
                "selected Figure clear requires Label deletion callbacks",
            ));
        }
    }
    clear_figure(target).map_err(|err| map_figure_error(builtin, err))
}

pub(crate) fn close_figure_with_builtin(
    builtin: &'static str,
    target: Option<FigureHandle>,
) -> BuiltinResult<FigureHandle> {
    close_figure(target).map_err(|err| map_figure_error(builtin, err))
}

pub fn set_grid_enabled(enabled: bool) {
    let (handle, figure_clone) = {
        let mut reg = registry();
        let handle = reg.current;
        let state = get_state_mut(&mut reg, handle);
        let axes = state.active_axes;
        state.figure.set_axes_grid_enabled(axes, enabled);
        state.revision = state.revision.wrapping_add(1);
        (handle, state.figure.clone())
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
}

pub fn set_grid_and_minor_grid_enabled(grid_enabled: bool, minor_grid_enabled: Option<bool>) {
    let (handle, figure_clone) = {
        let mut reg = registry();
        let handle = reg.current;
        let state = get_state_mut(&mut reg, handle);
        let axes = state.active_axes;
        state.figure.set_axes_grid_enabled(axes, grid_enabled);
        if let Some(minor_enabled) = minor_grid_enabled {
            state
                .figure
                .set_axes_minor_grid_enabled(axes, minor_enabled);
        }
        state.revision = state.revision.wrapping_add(1);
        (handle, state.figure.clone())
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
}

pub fn toggle_grid() -> bool {
    let (handle, figure_clone, enabled) = {
        let mut reg = registry();
        let handle = reg.current;
        let state = get_state_mut(&mut reg, handle);
        let axes = state.active_axes;
        let next = !state
            .figure
            .axes_metadata(axes)
            .map(|m| m.grid_enabled)
            .unwrap_or(true);
        state.figure.set_axes_grid_enabled(axes, next);
        state.revision = state.revision.wrapping_add(1);
        (handle, state.figure.clone(), next)
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    enabled
}

pub fn toggle_minor_grid() -> bool {
    let (handle, figure_clone, enabled) = {
        let mut reg = registry();
        let handle = reg.current;
        let state = get_state_mut(&mut reg, handle);
        let axes = state.active_axes;
        let next = !state.figure.minor_grid_enabled_for_axes(axes);
        state.figure.set_axes_minor_grid_enabled(axes, next);
        state.revision = state.revision.wrapping_add(1);
        (handle, state.figure.clone(), next)
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    enabled
}

pub fn set_box_enabled(enabled: bool) {
    let (handle, figure_clone) = {
        let mut reg = registry();
        let handle = reg.current;
        let state = get_state_mut(&mut reg, handle);
        let axes = state.active_axes;
        state.figure.set_axes_box_enabled(axes, enabled);
        state.revision = state.revision.wrapping_add(1);
        (handle, state.figure.clone())
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
}

pub fn set_axes_style_for_axes(
    handle: FigureHandle,
    axes_index: usize,
    style: TextStyle,
) -> Result<(), FigureError> {
    set_axes_style_for_axes_for_property(
        &PropertyMutationTarget::alias(),
        handle,
        axes_index,
        style,
    )
}

pub fn default_color_order() -> Vec<Vec4> {
    let theme = current_plot_theme_config().build_theme();
    (0..8).map(|idx| theme.get_data_color(idx)).collect()
}

#[cfg(test)]
pub fn set_color_order_for_axes(
    handle: FigureHandle,
    axes_index: usize,
    colors: &[Vec4],
) -> Result<(), FigureError> {
    set_color_order_for_axes_for_property(
        &PropertyMutationTarget::alias(),
        handle,
        axes_index,
        colors,
    )
}

pub fn set_figure_title_for_axes(
    handle: FigureHandle,
    axes_index: usize,
    title: &str,
    style: TextStyle,
) -> Result<f64, FigureError> {
    set_axes_decoration_text(handle, axes_index, PlotObjectKind::Title, title, style)
}

pub fn set_figure_subtitle_for_axes(
    handle: FigureHandle,
    axes_index: usize,
    subtitle: &str,
    style: TextStyle,
) -> Result<f64, FigureError> {
    set_axes_decoration_text(
        handle,
        axes_index,
        PlotObjectKind::Subtitle,
        subtitle,
        style,
    )
}

pub fn set_sg_title_for_figure(
    handle: FigureHandle,
    title: &str,
    style: TextStyle,
) -> Result<f64, FigureError> {
    set_sg_title_properties_for_figure_for_property(
        &PropertyMutationTarget::alias(),
        handle,
        Some(title.to_owned()),
        Some(style),
    )
}

pub fn set_figure_name(handle: FigureHandle, name: String) -> Result<(), FigureError> {
    set_figure_name_for_property(&PropertyMutationTarget::alias(), handle, name)
}

pub fn set_figure_number_title(handle: FigureHandle, enabled: bool) -> Result<(), FigureError> {
    set_figure_number_title_for_property(&PropertyMutationTarget::alias(), handle, enabled)
}

pub fn set_figure_visible(
    handle: FigureHandle,
    visible: bool,
) -> Result<(bool, Figure), FigureError> {
    set_figure_visible_for_property(&PropertyMutationTarget::alias(), handle, visible)
}

pub fn set_xlabel_for_axes(
    handle: FigureHandle,
    axes_index: usize,
    label: &str,
    style: TextStyle,
) -> Result<f64, FigureError> {
    set_axes_decoration_text(handle, axes_index, PlotObjectKind::XLabel, label, style)
}

pub fn set_ylabel_for_axes(
    handle: FigureHandle,
    axes_index: usize,
    label: &str,
    style: TextStyle,
) -> Result<f64, FigureError> {
    set_axes_decoration_text(handle, axes_index, PlotObjectKind::YLabel, label, style)
}

pub fn set_zlabel_for_axes(
    handle: FigureHandle,
    axes_index: usize,
    label: &str,
    style: TextStyle,
) -> Result<f64, FigureError> {
    set_axes_decoration_text(handle, axes_index, PlotObjectKind::ZLabel, label, style)
}

fn set_axes_decoration_text(
    handle: FigureHandle,
    axes_index: usize,
    kind: PlotObjectKind,
    text: &str,
    style: TextStyle,
) -> Result<f64, FigureError> {
    set_text_properties_for_axes_for_property(
        &PropertyMutationTarget::alias(),
        handle,
        axes_index,
        kind,
        Some(text.to_owned()),
        Some(style),
    )
}

pub(crate) fn add_text_annotations(
    handle: FigureHandle,
    axes_index: usize,
    annotations: Vec<(glam::Vec3, String, runmat_plot::plots::NumericPlotData)>,
    style: TextStyle,
) -> Result<Vec<f64>, FigureError> {
    let (indices, figure_clone) = with_axes_target_mut(handle, axes_index, |state| {
        annotations
            .into_iter()
            .map(|(position, text, source)| {
                let index = state.figure.add_axes_text_annotation(
                    axes_index,
                    position,
                    text,
                    style.clone(),
                );
                (index, source)
            })
            .collect::<Vec<_>>()
    })?;
    let handles = indices
        .into_iter()
        .map(|(index, source)| {
            register_text_annotation_handle_with_source(handle, axes_index, index, Some(source))
        })
        .collect();
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    Ok(handles)
}

pub fn toggle_box() -> bool {
    let (handle, figure_clone, enabled) = {
        let mut reg = registry();
        let handle = reg.current;
        let state = get_state_mut(&mut reg, handle);
        let axes = state.active_axes;
        let next = !state
            .figure
            .axes_metadata(axes)
            .map(|m| m.box_enabled)
            .unwrap_or(true);
        state.figure.set_axes_box_enabled(axes, next);
        state.revision = state.revision.wrapping_add(1);
        (handle, state.figure.clone(), next)
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    enabled
}

pub fn set_axis_equal(enabled: bool) {
    set_axis_geometry(|figure, axes| figure.set_axes_axis_equal(axes, enabled));
}

pub fn set_axis_square() {
    set_axis_geometry(|figure, axes| figure.set_square_plot_box(axes));
}
pub fn freeze_axis_aspect() {
    set_axis_geometry(|figure, axes| figure.freeze_axes_aspect(axes));
}

fn set_axis_geometry(apply: impl FnOnce(&mut runmat_plot::plots::Figure, usize)) {
    let (handle, figure_clone) = {
        let mut reg = registry();
        let handle = reg.current;
        let state = get_state_mut(&mut reg, handle);
        let axes = state.active_axes;
        apply(&mut state.figure, axes);
        state.revision = state.revision.wrapping_add(1);
        (handle, state.figure.clone())
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
}

pub fn set_axis_equal_and_limits(enabled: bool, x: Option<(f64, f64)>, y: Option<(f64, f64)>) {
    let updates = {
        let mut reg = registry();
        let handle = reg.current;
        let state = get_state_mut(&mut reg, handle);
        let axes = state.active_axes;
        state.figure.set_axes_axis_equal(axes, enabled);
        set_axes_limits_with_links(&mut reg, handle, axes, x, y)
            .expect("active axes target should be valid")
    };
    notify_figure_updates(updates);
}

pub fn data_aspect_ratio_snapshot() -> ([f64; 3], String) {
    let mut reg = registry();
    let handle = reg.current;
    let state = get_state_for_query(&mut reg, handle);
    let axes = state.active_axes;
    state
        .figure
        .axes_metadata(axes)
        .map(|meta| (meta.data_aspect_ratio, meta.data_aspect_ratio_mode.clone()))
        .unwrap_or(([1.0, 1.0, 1.0], "auto".into()))
}

pub fn data_aspect_ratio_snapshot_for_axes(
    handle: FigureHandle,
    axes_index: usize,
) -> Result<([f64; 3], String), FigureError> {
    data_aspect_ratio_snapshot_for_axes_for_property(
        &PropertyMutationTarget::alias(),
        handle,
        axes_index,
    )
}

pub fn set_data_aspect_ratio(ratio: [f64; 3], mode: &str) {
    let (handle, figure_clone) = {
        let mut reg = registry();
        let handle = reg.current;
        let state = get_state_mut(&mut reg, handle);
        let axes = state.active_axes;
        state
            .figure
            .set_axes_data_aspect_ratio(axes, ratio, mode.to_string());
        state.revision = state.revision.wrapping_add(1);
        (handle, state.figure.clone())
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
}

pub fn set_data_aspect_ratio_for_axes(
    handle: FigureHandle,
    axes_index: usize,
    ratio: [f64; 3],
    mode: &str,
) -> Result<(), FigureError> {
    set_data_aspect_ratio_for_axes_for_property(
        &PropertyMutationTarget::alias(),
        handle,
        axes_index,
        ratio,
        mode,
    )
}

fn clone_touched_figures(
    registry: &mut PlotRegistry,
    touched: HashSet<FigureHandle>,
) -> Vec<(FigureHandle, Figure)> {
    touched
        .into_iter()
        .filter_map(|handle| {
            let state = registry.figures.get_mut(&handle)?;
            state.revision = state.revision.wrapping_add(1);
            Some((handle, state.figure.owned_clone()))
        })
        .collect()
}

fn set_axes_limits_with_links(
    registry: &mut PlotRegistry,
    source_handle: FigureHandle,
    source_axes: usize,
    x: Option<(f64, f64)>,
    y: Option<(f64, f64)>,
) -> Result<Vec<(FigureHandle, Figure)>, FigureError> {
    let source_state = registry
        .figures
        .get(&source_handle)
        .ok_or_else(|| FigureError::InvalidHandle(source_handle.as_u32()))?;
    if source_axes >= axes_count(source_state) {
        return Err(FigureError::InvalidSubplotIndex {
            rows: source_state.figure.axes_rows.max(1),
            cols: source_state.figure.axes_cols.max(1),
            index: source_axes,
        });
    }

    let x_group = registry
        .link_axes_groups
        .iter()
        .find(|group| {
            group.axis == LinkAxesAxis::X && group.targets.contains(&(source_handle, source_axes))
        })
        .cloned();
    let y_group = registry
        .link_axes_groups
        .iter()
        .find(|group| {
            group.axis == LinkAxesAxis::Y && group.targets.contains(&(source_handle, source_axes))
        })
        .cloned();
    if x_group.is_none() && y_group.is_none() {
        let state = get_state_mut(registry, source_handle);
        state.figure.set_axes_limits(source_axes, x, y);
        state.revision = state.revision.wrapping_add(1);
        return Ok(vec![(source_handle, state.figure.owned_clone())]);
    };

    let mut updates = HashMap::new();
    updates.insert((source_handle, source_axes), (x, y));
    if let Some(group) = x_group {
        for &(handle, axes_index) in &group.targets {
            let Some(state) = registry.figures.get(&handle) else {
                continue;
            };
            if axes_index >= axes_count(state) {
                continue;
            }
            let Some(meta) = state.figure.axes_metadata(axes_index) else {
                continue;
            };
            updates
                .entry((handle, axes_index))
                .or_insert((meta.x_limits, meta.y_limits))
                .0 = x;
        }
    }
    if let Some(group) = y_group {
        for &(handle, axes_index) in &group.targets {
            let Some(state) = registry.figures.get(&handle) else {
                continue;
            };
            if axes_index >= axes_count(state) {
                continue;
            }
            let Some(meta) = state.figure.axes_metadata(axes_index) else {
                continue;
            };
            updates
                .entry((handle, axes_index))
                .or_insert((meta.x_limits, meta.y_limits))
                .1 = y;
        }
    }

    let mut touched = HashSet::new();
    for ((handle, axes_index), (x_limits, y_limits)) in updates {
        let Some(state) = registry.figures.get(&handle) else {
            continue;
        };
        if axes_index >= axes_count(state) {
            continue;
        }
        let state = get_state_mut(registry, handle);
        state.figure.set_axes_limits(axes_index, x_limits, y_limits);
        touched.insert(handle);
    }
    Ok(clone_touched_figures(registry, touched))
}

fn notify_figure_updates(updates: Vec<(FigureHandle, Figure)>) {
    for (handle, figure) in updates {
        notify_with_figure(handle, &figure, FigureEventKind::Updated);
    }
}

pub fn set_axis_limits(x: Option<(f64, f64)>, y: Option<(f64, f64)>) {
    let updates = {
        let mut reg = registry();
        let handle = reg.current;
        let state = get_state_mut(&mut reg, handle);
        let axes = state.active_axes;
        set_axes_limits_with_links(&mut reg, handle, axes, x, y)
            .expect("active axes target should be valid")
    };
    notify_figure_updates(updates);
}

/// Preserve the other axis while selecting and changing the current axis in
/// one registry transaction. A vacant Figure starts with both axes in auto mode.
#[cfg(test)]
pub(crate) fn set_current_x_limits(limits: Option<(f64, f64)>) {
    set_current_x_limits_for_property(&PropertyMutationTarget::alias(), limits)
        .expect("active axes target should be valid");
}

#[cfg(test)]
pub(crate) fn set_current_y_limits(limits: Option<(f64, f64)>) {
    set_current_y_limits_for_property(&PropertyMutationTarget::alias(), limits)
        .expect("active axes target should be valid");
}

/// Update an admitted axes target without making it the current axes.
#[cfg(test)]
pub fn set_axis_manual_limits_for_axes(
    handle: FigureHandle,
    axes_index: usize,
    x: Option<(f64, f64)>,
    y: Option<(f64, f64)>,
) -> Result<(), FigureError> {
    set_axis_manual_limits_for_axes_for_property(
        &PropertyMutationTarget::alias(),
        handle,
        axes_index,
        x,
        y,
    )
}

fn axis_limits_for_link_axis(
    state: &mut FigureState,
    axes_index: usize,
    axis: LinkAxesAxis,
) -> Option<(f64, f64)> {
    if let Some(meta) = state.figure.axes_metadata(axes_index) {
        let explicit = match axis {
            LinkAxesAxis::X => meta.x_limits,
            LinkAxesAxis::Y => meta.y_limits,
        };
        if let Some((lo, hi)) = explicit {
            return Some((lo.min(hi), lo.max(hi)));
        }
    }
    let display = display_bounds_for_state_axes(state, axes_index)?;
    let limits = match axis {
        LinkAxesAxis::X => (display.0, display.1),
        LinkAxesAxis::Y => (display.2, display.3),
    };
    if limits.0.is_finite() && limits.1.is_finite() {
        Some((limits.0.min(limits.1), limits.0.max(limits.1)))
    } else {
        None
    }
}

fn union_link_axis_limits(
    registry: &mut PlotRegistry,
    targets: &[(FigureHandle, usize)],
    axis: LinkAxesAxis,
) -> Option<(f64, f64)> {
    let mut union = None;
    for &(handle, axes_index) in targets {
        let Some(state) = registry.figures.get_mut(&handle) else {
            continue;
        };
        if axes_index >= axes_count(state) {
            continue;
        }
        let Some((lo, hi)) = axis_limits_for_link_axis(state, axes_index, axis) else {
            continue;
        };
        union = Some(match union {
            Some((current_lo, current_hi)) => (f64::min(current_lo, lo), f64::max(current_hi, hi)),
            None => (lo, hi),
        });
    }
    union
}

fn remove_link_axes_targets(
    registry: &mut PlotRegistry,
    target_set: &HashSet<(FigureHandle, usize)>,
    axis: Option<LinkAxesAxis>,
) {
    for group in &mut registry.link_axes_groups {
        if axis.is_none_or(|axis| group.axis == axis) {
            group.targets.retain(|target| !target_set.contains(target));
        }
    }
    registry
        .link_axes_groups
        .retain(|group| group.targets.len() >= 2);
}

fn purge_link_axes_for_figure(registry: &mut PlotRegistry, handle: FigureHandle) {
    retain_figure_link_axes(registry, handle, |_| false);
}

fn retain_figure_link_axes(
    registry: &mut PlotRegistry,
    handle: FigureHandle,
    retain: impl Fn(usize) -> bool,
) {
    for group in &mut registry.link_axes_groups {
        group
            .targets
            .retain(|(target_handle, axes)| *target_handle != handle || retain(*axes));
    }
    registry
        .link_axes_groups
        .retain(|group| group.targets.len() >= 2);
}

pub fn link_axes(
    targets: Vec<(FigureHandle, usize)>,
    mode: Option<LinkAxesMode>,
) -> Result<(), FigureError> {
    let updates = {
        let mut reg = registry();
        let mut seen = HashSet::new();
        let targets = targets
            .into_iter()
            .filter(|target| seen.insert(*target))
            .collect::<Vec<_>>();

        for &(handle, axes_index) in &targets {
            let state = reg
                .figures
                .get(&handle)
                .ok_or(FigureError::InvalidHandle(handle.as_u32()))?;
            if axes_index >= axes_count(state) {
                return Err(FigureError::InvalidSubplotIndex {
                    rows: state.figure.axes_rows.max(1),
                    cols: state.figure.axes_cols.max(1),
                    index: axes_index,
                });
            }
        }

        let target_set = targets.iter().copied().collect::<HashSet<_>>();
        let Some(mode) = mode else {
            remove_link_axes_targets(&mut reg, &target_set, None);
            return Ok(());
        };
        if mode.links_x() {
            remove_link_axes_targets(&mut reg, &target_set, Some(LinkAxesAxis::X));
        }
        if mode.links_y() {
            remove_link_axes_targets(&mut reg, &target_set, Some(LinkAxesAxis::Y));
        }
        if targets.len() < 2 {
            return Ok(());
        }

        let (source_handle, source_axes) = targets[0];
        let x_sync = if mode.links_x() {
            union_link_axis_limits(&mut reg, &targets, LinkAxesAxis::X)
        } else {
            None
        };
        let y_sync = if mode.links_y() {
            union_link_axis_limits(&mut reg, &targets, LinkAxesAxis::Y)
        } else {
            None
        };
        let source_meta = reg
            .figures
            .get(&source_handle)
            .and_then(|state| state.figure.axes_metadata(source_axes))
            .cloned()
            .ok_or(FigureError::InvalidAxesHandle)?;
        if mode.links_x() {
            reg.link_axes_groups.push(LinkAxesGroup {
                axis: LinkAxesAxis::X,
                targets: targets.clone(),
            });
        }
        if mode.links_y() {
            reg.link_axes_groups.push(LinkAxesGroup {
                axis: LinkAxesAxis::Y,
                targets,
            });
        }
        set_axes_limits_with_links(
            &mut reg,
            source_handle,
            source_axes,
            if mode.links_x() {
                x_sync
            } else {
                source_meta.x_limits
            },
            if mode.links_y() {
                y_sync
            } else {
                source_meta.y_limits
            },
        )?
    };
    notify_figure_updates(updates);
    Ok(())
}

pub fn axis_display_bounds_snapshot_for_axes(
    handle: FigureHandle,
    axes_index: usize,
) -> Result<AxisDisplayBoundsSnapshot, FigureError> {
    axis_display_bounds_snapshot_for_axes_for_property(
        &PropertyMutationTarget::alias(),
        handle,
        axes_index,
    )
}

fn displayed_xy_limit(bounds: AxisDisplayBoundsSnapshot, axis: LinkAxesAxis) -> Option<(f64, f64)> {
    bounds.map(|bounds| match axis {
        LinkAxesAxis::X => (bounds.0, bounds.1),
        LinkAxesAxis::Y => (bounds.2, bounds.3),
    })
}

fn display_bounds_for_state_axes(
    state: &mut FigureState,
    axes_index: usize,
) -> AxisDisplayBoundsSnapshot {
    let bounds = state.figure.data_bounds_for_axes(axes_index);
    runmat_plot::plots::figure::display_bounds_2d(bounds, state.figure.axes_metadata(axes_index))
}

fn axes_count(state: &FigureState) -> usize {
    state.figure.axes_count()
}

fn validate_axes_index(state: &FigureState, axes_index: usize) -> Result<(), FigureError> {
    let total_axes = axes_count(state);
    if axes_index >= total_axes {
        return Err(FigureError::InvalidSubplotIndex {
            rows: state.figure.axes_rows.max(1),
            cols: state.figure.axes_cols.max(1),
            index: axes_index,
        });
    }
    if !state.figure.axes_is_live(axes_index) {
        return Err(FigureError::InvalidAxesHandle);
    }
    Ok(())
}

fn zoom_mode_for_target(state: &FigureState, axes_index: Option<usize>) -> ZoomModeState {
    axes_index
        .and_then(|index| state.zoom_axes_modes.get(&index).copied())
        .unwrap_or(state.zoom_mode)
}

fn apply_zoom_mode_command(
    mode: &mut ZoomModeState,
    last_enabled_motion: &mut ZoomMotion,
    command: ZoomModeCommand,
) {
    match command {
        ZoomModeCommand::On => {
            mode.enabled = true;
            mode.motion = ZoomMotion::Both;
            *last_enabled_motion = ZoomMotion::Both;
        }
        ZoomModeCommand::Off => {
            mode.enabled = false;
        }
        ZoomModeCommand::Toggle => {
            mode.enabled = !mode.enabled;
            if mode.enabled {
                mode.motion = *last_enabled_motion;
            }
        }
        ZoomModeCommand::XOn => {
            mode.enabled = true;
            mode.motion = ZoomMotion::Horizontal;
            *last_enabled_motion = ZoomMotion::Horizontal;
        }
        ZoomModeCommand::YOn => {
            mode.enabled = true;
            mode.motion = ZoomMotion::Vertical;
            *last_enabled_motion = ZoomMotion::Vertical;
        }
    }
}

fn axis_limit_basis_for_zoom(state: &mut FigureState, axes_index: usize) -> AxisLimitSnapshot {
    let meta = state
        .figure
        .axes_metadata(axes_index)
        .cloned()
        .unwrap_or_default();
    let bounds = display_bounds_for_state_axes(state, axes_index);
    let x = meta
        .x_limits
        .or_else(|| bounds.map(|(x_min, x_max, _, _)| (x_min, x_max)))
        .or(Some((0.0, 1.0)));
    let y = meta
        .y_limits
        .or_else(|| bounds.map(|(_, _, y_min, y_max)| (y_min, y_max)))
        .or(Some((0.0, 1.0)));
    (x, y)
}

fn zoom_interval(limits: (f64, f64), factor: f64) -> (f64, f64) {
    let (lo, hi) = limits;
    let center = (lo + hi) * 0.5;
    let span = (hi - lo).abs().max(f64::EPSILON) / factor;
    (center - span * 0.5, center + span * 0.5)
}

fn zoom_factor_limits_for_state(
    state: &mut FigureState,
    axes_index: usize,
    factor: f64,
) -> AxisLimitSnapshot {
    let mode = zoom_mode_for_target(state, Some(axes_index));
    let meta = state
        .figure
        .axes_metadata(axes_index)
        .cloned()
        .unwrap_or_default();
    let (basis_x, basis_y) = axis_limit_basis_for_zoom(state, axes_index);
    let x_limits = match (mode.motion, basis_x) {
        (ZoomMotion::Vertical, _) => meta.x_limits,
        (_, Some(limits)) => Some(zoom_interval(limits, factor)),
        (_, None) => meta.x_limits,
    };
    let y_limits = match (mode.motion, basis_y) {
        (ZoomMotion::Horizontal, _) => meta.y_limits,
        (_, Some(limits)) => Some(zoom_interval(limits, factor)),
        (_, None) => meta.y_limits,
    };
    (x_limits, y_limits)
}

fn zoom_baseline_limits_for_state(state: &FigureState, axes_index: usize) -> AxisLimitSnapshot {
    state
        .zoom_baselines
        .get(&axes_index)
        .copied()
        .unwrap_or((None, None))
}

pub fn zoom_state_snapshot(
    handle: impl Into<FigureTarget>,
    axes_index: Option<usize>,
) -> Result<ZoomStateSnapshot, FigureError> {
    let target = handle.into();
    let handle = target.coordinate();
    let reg = registry();
    target.validate(&reg)?;
    let state = reg
        .figures
        .get(&handle)
        .ok_or(FigureError::InvalidHandle(handle.as_u32()))?;
    if let Some(index) = axes_index {
        validate_axes_index(state, index)?;
    }
    Ok(ZoomStateSnapshot {
        figure: handle,
        axes_index,
        mode: zoom_mode_for_target(state, axes_index),
    })
}

pub fn set_zoom_mode_for_figure(
    handle: FigureHandle,
    command: ZoomModeCommand,
) -> Result<(), FigureError> {
    let figure_clone = {
        let mut reg = registry();
        let state = existing_state_mut(&mut reg, handle)?;
        apply_zoom_mode_command(
            &mut state.zoom_mode,
            &mut state.last_enabled_zoom_motion,
            command,
        );
        interaction_exclusivity::zoom_selected_for_figure(state, true);
        state.revision = state.revision.wrapping_add(1);
        state.figure.clone()
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    Ok(())
}

pub fn set_zoom_mode_for_axes(
    handle: FigureHandle,
    axes_index: usize,
    command: ZoomModeCommand,
) -> Result<(), FigureError> {
    let figure_clone = {
        let mut reg = registry();
        let state = existing_axes_state_mut(&mut reg, handle, axes_index)?;
        let mut mode = zoom_mode_for_target(state, Some(axes_index));
        apply_zoom_mode_command(&mut mode, &mut state.last_enabled_zoom_motion, command);
        if mode.enabled {
            interaction_exclusivity::zoom_activated_for_axes(state, axes_index);
        }
        state.zoom_axes_modes.insert(axes_index, mode);
        state.revision = state.revision.wrapping_add(1);
        state.figure.clone()
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    Ok(())
}

pub fn set_zoom_motion_for_figure(
    handle: impl Into<FigureTarget>,
    motion: ZoomMotion,
) -> Result<(), FigureError> {
    let target = handle.into();
    let handle = target.coordinate();
    let figure_clone = {
        let mut reg = registry();
        target.validate(&reg)?;
        let state = existing_state_mut(&mut reg, handle)?;
        state.zoom_mode.motion = motion;
        if state.zoom_mode.enabled {
            state.last_enabled_zoom_motion = motion;
        }
        state.revision = state.revision.wrapping_add(1);
        state.figure.clone()
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    Ok(())
}

pub fn set_zoom_enabled_for_figure(
    handle: impl Into<FigureTarget>,
    enabled: bool,
) -> Result<(), FigureError> {
    let target = handle.into();
    let handle = target.coordinate();
    let figure_clone = {
        let mut reg = registry();
        target.validate(&reg)?;
        let state = existing_state_mut(&mut reg, handle)?;
        state.zoom_mode.enabled = enabled;
        interaction_exclusivity::zoom_selected_for_figure(state, false);
        state.revision = state.revision.wrapping_add(1);
        state.figure.clone()
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    Ok(())
}

pub fn set_zoom_direction_for_figure(
    handle: impl Into<FigureTarget>,
    direction: ZoomDirection,
) -> Result<(), FigureError> {
    let target = handle.into();
    let handle = target.coordinate();
    let figure_clone = {
        let mut reg = registry();
        target.validate(&reg)?;
        let state = existing_state_mut(&mut reg, handle)?;
        state.zoom_mode.direction = direction;
        state.revision = state.revision.wrapping_add(1);
        state.figure.clone()
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    Ok(())
}

pub fn set_zoom_right_click_action_for_figure(
    handle: impl Into<FigureTarget>,
    action: ZoomRightClickAction,
) -> Result<(), FigureError> {
    let target = handle.into();
    let handle = target.coordinate();
    let figure_clone = {
        let mut reg = registry();
        target.validate(&reg)?;
        let state = existing_state_mut(&mut reg, handle)?;
        state.zoom_mode.right_click_action = action;
        state.revision = state.revision.wrapping_add(1);
        state.figure.clone()
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    Ok(())
}

pub fn set_zoom_legacy_for_figure(
    handle: impl Into<FigureTarget>,
    enabled: bool,
) -> Result<(), FigureError> {
    let target = handle.into();
    let handle = target.coordinate();
    let figure_clone = {
        let mut reg = registry();
        target.validate(&reg)?;
        let state = existing_state_mut(&mut reg, handle)?;
        state.zoom_mode.use_legacy_exploration_modes = enabled;
        state.revision = state.revision.wrapping_add(1);
        state.figure.clone()
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    Ok(())
}

pub fn reset_zoom_baseline_for_figure(handle: FigureHandle) -> Result<(), FigureError> {
    let figure_clone = {
        let mut reg = registry();
        let state = existing_state_mut(&mut reg, handle)?;
        for axes_index in 0..axes_count(state) {
            if !state.figure.axes_is_live(axes_index) {
                continue;
            }
            let snapshot = axis_limit_basis_for_zoom(state, axes_index);
            state.zoom_baselines.insert(axes_index, snapshot);
        }
        state.revision = state.revision.wrapping_add(1);
        state.figure.clone()
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    Ok(())
}

pub fn reset_zoom_baseline_for_axes(
    handle: FigureHandle,
    axes_index: usize,
) -> Result<(), FigureError> {
    let figure_clone = {
        let mut reg = registry();
        let state = existing_axes_state_mut(&mut reg, handle, axes_index)?;
        let snapshot = axis_limit_basis_for_zoom(state, axes_index);
        state.zoom_baselines.insert(axes_index, snapshot);
        state.revision = state.revision.wrapping_add(1);
        state.figure.clone()
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    Ok(())
}

pub fn restore_zoom_baseline_for_figure(handle: FigureHandle) -> Result<(), FigureError> {
    let updates = {
        let mut reg = registry();
        let limits = {
            let state = reg
                .figures
                .get(&handle)
                .ok_or(FigureError::InvalidHandle(handle.as_u32()))?;
            (0..axes_count(state))
                .filter(|axes_index| state.figure.axes_is_live(*axes_index))
                .map(|axes_index| {
                    (
                        axes_index,
                        zoom_baseline_limits_for_state(state, axes_index),
                    )
                })
                .collect::<Vec<_>>()
        };
        let mut updates = Vec::new();
        for (axes_index, (x_limits, y_limits)) in limits {
            updates.extend(set_axes_limits_with_links(
                &mut reg, handle, axes_index, x_limits, y_limits,
            )?);
        }
        updates
    };
    notify_figure_updates(updates);
    Ok(())
}

pub fn restore_zoom_baseline_for_axes(
    handle: FigureHandle,
    axes_index: usize,
) -> Result<(), FigureError> {
    let updates = {
        let mut reg = registry();
        let (x_limits, y_limits) = {
            let state = reg
                .figures
                .get(&handle)
                .ok_or(FigureError::InvalidHandle(handle.as_u32()))?;
            validate_axes_index(state, axes_index)?;
            zoom_baseline_limits_for_state(state, axes_index)
        };
        set_axes_limits_with_links(&mut reg, handle, axes_index, x_limits, y_limits)?
    };
    notify_figure_updates(updates);
    Ok(())
}

pub fn apply_zoom_factor_for_figure(handle: FigureHandle, factor: f64) -> Result<(), FigureError> {
    let updates = {
        let mut reg = registry();
        let (axes_index, x_limits, y_limits) = {
            let state = reg
                .figures
                .get_mut(&handle)
                .ok_or(FigureError::InvalidHandle(handle.as_u32()))?;
            let axes_index = state.active_axes;
            let (x_limits, y_limits) = zoom_factor_limits_for_state(state, axes_index, factor);
            (axes_index, x_limits, y_limits)
        };
        set_axes_limits_with_links(&mut reg, handle, axes_index, x_limits, y_limits)?
    };
    notify_figure_updates(updates);
    Ok(())
}

pub fn apply_zoom_factor_for_axes(
    handle: FigureHandle,
    axes_index: usize,
    factor: f64,
) -> Result<(), FigureError> {
    let updates = {
        let mut reg = registry();
        let (x_limits, y_limits) = {
            let state = reg
                .figures
                .get_mut(&handle)
                .ok_or(FigureError::InvalidHandle(handle.as_u32()))?;
            validate_axes_index(state, axes_index)?;
            zoom_factor_limits_for_state(state, axes_index, factor)
        };
        set_axes_limits_with_links(&mut reg, handle, axes_index, x_limits, y_limits)?
    };
    notify_figure_updates(updates);
    Ok(())
}

fn pan_mode_for_target(state: &FigureState, axes_index: Option<usize>) -> PanModeState {
    axes_index
        .and_then(|index| state.pan_axes_modes.get(&index).copied())
        .unwrap_or(state.pan_mode)
}

fn apply_pan_mode_command(
    mode: &mut PanModeState,
    last_enabled_motion: &mut ZoomMotion,
    command: PanModeCommand,
) {
    match command {
        PanModeCommand::On => {
            mode.enabled = true;
            mode.motion = *last_enabled_motion;
        }
        PanModeCommand::Off => mode.enabled = false,
        PanModeCommand::Toggle => {
            mode.enabled = !mode.enabled;
            if mode.enabled {
                mode.motion = *last_enabled_motion;
            }
        }
        PanModeCommand::XOn => {
            mode.enabled = true;
            mode.motion = ZoomMotion::Horizontal;
            *last_enabled_motion = ZoomMotion::Horizontal;
        }
        PanModeCommand::YOn => {
            mode.enabled = true;
            mode.motion = ZoomMotion::Vertical;
            *last_enabled_motion = ZoomMotion::Vertical;
        }
    }
}

pub fn pan_state_snapshot(
    handle: impl Into<FigureTarget>,
    axes_index: Option<usize>,
) -> Result<PanStateSnapshot, FigureError> {
    let target = handle.into();
    let handle = target.coordinate();
    let mut reg = registry();
    target.validate(&reg)?;
    let state = get_state_for_query(&mut reg, handle);
    if let Some(index) = axes_index {
        validate_axes_index(state, index)?;
    }
    Ok(PanStateSnapshot {
        figure: handle,
        axes_index,
        mode: pan_mode_for_target(state, axes_index),
    })
}

pub fn set_pan_mode_for_figure(
    handle: FigureHandle,
    command: PanModeCommand,
) -> Result<(), FigureError> {
    let ((), figure_clone) = with_figure_mut(handle, |state| {
        apply_pan_mode_command(
            &mut state.pan_mode,
            &mut state.last_enabled_pan_motion,
            command,
        );
        interaction_exclusivity::pan_selected_for_figure(state, true);
    })?;
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    Ok(())
}

pub fn set_pan_mode_for_axes(
    handle: FigureHandle,
    axes_index: usize,
    command: PanModeCommand,
) -> Result<(), FigureError> {
    let ((), figure_clone) = with_axes_target_mut(handle, axes_index, |state| {
        let mut mode = pan_mode_for_target(state, Some(axes_index));
        apply_pan_mode_command(&mut mode, &mut state.last_enabled_pan_motion, command);
        if mode.enabled {
            interaction_exclusivity::pan_activated_for_axes(state, axes_index);
        }
        state.pan_axes_modes.insert(axes_index, mode);
    })?;
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    Ok(())
}

pub fn set_pan_enabled_for_figure(
    handle: impl Into<FigureTarget>,
    enabled: bool,
) -> Result<(), FigureError> {
    let target = handle.into();
    let handle = target.coordinate();
    let ((), figure_clone) = with_figure_mut(target, |state| {
        state.pan_mode.enabled = enabled;
        interaction_exclusivity::pan_selected_for_figure(state, false);
    })?;
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    Ok(())
}

pub fn set_pan_motion_for_figure(
    handle: impl Into<FigureTarget>,
    motion: ZoomMotion,
) -> Result<(), FigureError> {
    let target = handle.into();
    let handle = target.coordinate();
    let ((), figure_clone) = with_figure_mut(target, |state| {
        state.pan_mode.motion = motion;
        state.last_enabled_pan_motion = motion;
    })?;
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    Ok(())
}

pub fn data_cursor_state_snapshot(
    handle: impl Into<FigureTarget>,
) -> Result<DataCursorStateSnapshot, FigureError> {
    let target = handle.into();
    let handle = target.coordinate();
    let mut reg = registry();
    target.validate(&reg)?;
    let state = get_state_for_query(&mut reg, handle);
    Ok(DataCursorStateSnapshot {
        figure: handle,
        mode: state.data_cursor_mode.clone(),
    })
}

pub fn set_data_cursor_enabled_for_figure(
    handle: impl Into<FigureTarget>,
    enabled: bool,
) -> Result<(), FigureError> {
    let target = handle.into();
    let handle = target.coordinate();
    let ((), figure_clone) = with_figure_mut(target, |state| {
        state.data_cursor_mode.enabled = enabled;
    })?;
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    Ok(())
}

pub fn set_data_cursor_snap_to_data_vertex_for_figure(
    handle: impl Into<FigureTarget>,
    enabled: bool,
) -> Result<(), FigureError> {
    let target = handle.into();
    let handle = target.coordinate();
    let ((), figure_clone) = with_figure_mut(target, |state| {
        state.data_cursor_mode.snap_to_data_vertex = enabled;
    })?;
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    Ok(())
}

pub fn set_data_cursor_display_style_for_figure(
    handle: impl Into<FigureTarget>,
    style: String,
) -> Result<(), FigureError> {
    let target = handle.into();
    let handle = target.coordinate();
    let ((), figure_clone) = with_figure_mut(target, |state| {
        state.data_cursor_mode.display_style = style;
    })?;
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    Ok(())
}

pub fn set_waitbar_state(
    handle: FigureHandle,
    progress: f64,
    message: String,
) -> Result<(), FigureError> {
    let ((), figure_clone) = with_figure_mut(handle, |state| {
        if state.tag.is_empty() {
            state.tag = "TMWWaitbar".into();
        }
        state.waitbar = Some(WaitbarState { progress, message });
    })?;
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    Ok(())
}

pub fn waitbar_state_snapshot(handle: FigureHandle) -> Result<Option<WaitbarState>, FigureError> {
    let mut reg = registry();
    let state = get_state_for_query(&mut reg, handle);
    Ok(state.waitbar.clone())
}

pub fn current_or_any_waitbar_handle() -> Option<FigureHandle> {
    let reg = registry();
    if let Some(state) = reg.figures.get(&reg.current) {
        if state.waitbar.is_some() {
            return Some(reg.current);
        }
    }
    reg.figures
        .iter()
        .find_map(|(handle, state)| state.waitbar.as_ref().map(|_| *handle))
}

pub fn color_limits_snapshot() -> Option<(f64, f64)> {
    let mut reg = registry();
    let handle = reg.current;
    let state = get_state_for_query(&mut reg, handle);
    let axes = state.active_axes;
    state
        .figure
        .axes_metadata(axes)
        .and_then(|m| m.color_limits)
}

pub fn set_z_limits(limits: Option<(f64, f64)>) {
    let (handle, figure_clone) = {
        let mut reg = registry();
        let handle = reg.current;
        let state = get_state_mut(&mut reg, handle);
        let axes = state.active_axes;
        state.figure.set_axes_z_limits(axes, limits);
        state.revision = state.revision.wrapping_add(1);
        (handle, state.figure.clone())
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
}

pub fn set_color_limits_runtime(limits: Option<(f64, f64)>) {
    let (handle, figure_clone) = {
        let mut reg = registry();
        let handle = reg.current;
        let state = get_state_mut(&mut reg, handle);
        let axes = state.active_axes;
        state.figure.set_axes_color_limits(axes, limits);
        state.revision = state.revision.wrapping_add(1);
        (handle, state.figure.clone())
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
}

pub fn set_color_limits_for_axes(
    handle: FigureHandle,
    axes_index: usize,
    limits: Option<(f64, f64)>,
) -> Result<(), FigureError> {
    set_color_limits_for_axes_for_property(
        &PropertyMutationTarget::alias(),
        handle,
        axes_index,
        limits,
    )
}

/// Separate a legend's existence from whether the renderer displays it.
#[derive(Clone, Copy, Debug)]
pub enum LegendEdit {
    Upsert,
    Update,
    Show,
    Hide,
    Remove,
}

pub fn set_legend_for_axes(
    handle: FigureHandle,
    axes_index: usize,
    edit: LegendEdit,
    labels: Option<&[String]>,
    style: Option<LegendStyle>,
) -> Result<f64, FigureError> {
    set_legend_for_axes_for_property(
        &PropertyMutationTarget::alias(),
        handle,
        axes_index,
        edit,
        labels,
        style,
    )
}

pub fn set_legend_subset_for_axes(
    handle: FigureHandle,
    axes_index: usize,
    subset: &[usize],
    labels: &[String],
    style: Option<LegendStyle>,
) -> Result<f64, FigureError> {
    property_mutation::set_legend_subset_for_axes_for_property(
        &PropertyMutationTarget::alias(),
        handle,
        axes_index,
        LegendEdit::Upsert,
        Some(subset),
        Some(labels),
        style,
    )
}

pub fn set_log_modes_for_axes(
    handle: FigureHandle,
    axes_index: usize,
    x_log: bool,
    y_log: bool,
) -> Result<(), FigureError> {
    set_log_modes_for_axes_for_property(
        &PropertyMutationTarget::alias(),
        handle,
        axes_index,
        x_log,
        y_log,
    )
}

pub fn set_view_for_axes(
    handle: FigureHandle,
    axes_index: usize,
    azimuth_deg: f32,
    elevation_deg: f32,
) -> Result<(), FigureError> {
    set_view_for_axes_for_property(
        &PropertyMutationTarget::alias(),
        handle,
        axes_index,
        azimuth_deg,
        elevation_deg,
    )
}

pub fn legend_entries_snapshot(
    handle: FigureHandle,
    axes_index: usize,
) -> Result<Vec<runmat_plot::plots::LegendEntry>, FigureError> {
    let mut reg = registry();
    let state = get_state_for_query(&mut reg, handle);
    let total_axes = axes_count(state);
    if axes_index >= total_axes {
        return Err(FigureError::InvalidSubplotIndex {
            rows: state.figure.axes_rows.max(1),
            cols: state.figure.axes_cols.max(1),
            index: axes_index,
        });
    }
    Ok(state.figure.legend_entries_for_axes(axes_index))
}

pub fn set_surface_shading(mode: ShadingMode) {
    let (handle, figure_clone) = {
        let mut reg = registry();
        let handle = reg.current;
        let state = get_state_mut(&mut reg, handle);
        let plot_count = state.figure.len();
        for idx in 0..plot_count {
            if state.figure.plot_axes_indices().get(idx).copied() != Some(state.active_axes) {
                continue;
            }
            if let Some(PlotElement::Surface(surface)) = state.figure.get_plot_mut(idx) {
                *surface = surface.clone().with_shading(mode);
            }
        }
        state.revision = state.revision.wrapping_add(1);
        (handle, state.figure.clone())
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FigureEventKind {
    Created,
    Updated,
    Cleared,
    Closed,
}

#[derive(Clone, Copy)]
pub struct FigureEventView<'a> {
    pub handle: FigureHandle,
    pub kind: FigureEventKind,
    pub revision: Option<u64>,
    pub figure: Option<&'a Figure>,
    /// Exact sources are supplied only by an admitted lease-bearing operation.
    pub receiver: Option<&'a GraphicsReceiverRef>,
    pub scene: Option<&'a GraphicsSceneLease>,
}

type FigureObserver = dyn for<'a> Fn(FigureEventView<'a>) + Send + Sync + 'static;

struct FigureObserverRegistry {
    observers: Mutex<FigureObservers>,
}

#[derive(Default)]
struct FigureObservers {
    persistent: Vec<Arc<FigureObserver>>,
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        runmat_surface_host
    ))]
    waiters: Vec<(
        FigureHandle,
        std::sync::Weak<receiver_wait::FigureWaitState>,
    )>,
}

impl FigureObserverRegistry {
    fn new() -> Self {
        Self {
            observers: Mutex::new(FigureObservers::default()),
        }
    }

    fn install(&self, observer: Arc<FigureObserver>) {
        let mut guard = self.observers.lock().expect("figure observers poisoned");
        guard.persistent.push(observer);
    }

    fn notify(&self, view: FigureEventView<'_>) {
        let snapshot = self
            .observers
            .lock()
            .expect("figure observers poisoned")
            .persistent
            .clone();
        #[cfg(any(
            test,
            all(feature = "gui", not(target_arch = "wasm32")),
            runmat_surface_host
        ))]
        if view.kind == FigureEventKind::Closed {
            self.wake_waiters(Some(view.handle));
        }
        for observer in snapshot {
            observer(view);
        }
    }

    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        runmat_surface_host
    ))]
    fn wake_waiters(&self, handle: Option<FigureHandle>) {
        let waiters = self
            .observers
            .lock()
            .expect("figure observers poisoned")
            .wakers(handle);
        for waiter in waiters {
            waiter.waker.wake();
        }
    }
}

#[cfg(any(
    test,
    all(feature = "gui", not(target_arch = "wasm32")),
    runmat_surface_host
))]
impl FigureObservers {
    fn wakers(&self, handle: Option<FigureHandle>) -> Vec<Arc<receiver_wait::FigureWaitState>> {
        self.waiters
            .iter()
            .filter(|(selected, _)| handle.is_none_or(|handle| *selected == handle))
            .filter_map(|(_, waiter)| waiter.upgrade())
            .collect()
    }
}

static FIGURE_OBSERVERS: OnceCell<FigureObserverRegistry> = OnceCell::new();

runmat_thread_local! {
    static RECENT_FIGURES: RefCell<HashSet<FigureHandle>> = RefCell::new(HashSet::new());
    static ACTIVE_AXES_CONTEXT: RefCell<Option<ActiveAxesContext>> = const { RefCell::new(None) };
}

#[derive(Clone, Copy, Debug)]
pub struct FigureAxesState {
    pub handle: FigureHandle,
    pub rows: usize,
    pub cols: usize,
    pub active_index: usize,
}

pub fn encode_axes_handle(handle: FigureHandle, axes_index: usize) -> f64 {
    publish_axes_handle(handle, axes_index).unwrap_or(f64::NAN)
}

pub(crate) fn publish_axes_handle(
    handle: FigureHandle,
    axes_index: usize,
) -> Result<f64, FigureError> {
    graphics_receiver::publish_axes_alias_in_registry(&mut registry(), handle, axes_index)
}

pub(crate) fn publish_axes_handle_for_property(
    property: &PropertyMutationTarget,
    handle: FigureHandle,
    index: usize,
) -> Result<f64, FigureError> {
    let mut reg = property.registry(PropertyLocation::Axes(handle, index))?;
    graphics_receiver::publish_axes_alias_in_registry(&mut reg, handle, index)
}

pub fn register_histogram_handle(
    figure: FigureHandle,
    axes_index: usize,
    plot_index: usize,
    bin_edges: Vec<f64>,
    raw_counts: Vec<f64>,
    normalization: String,
    normalization_denominator: f64,
    metadata: HistogramHandleMetadata,
) -> f64 {
    let mut reg = registry();
    let id = next_chart_alias();
    reg.plot_children.insert(
        id,
        PlotChildHandleState::Histogram(HistogramHandleState {
            figure,
            axes_index,
            plot_index,
            bin_edges,
            raw_counts,
            normalization,
            normalization_denominator,
            display_name: None,
            metadata,
        }),
    );
    id as f64
}

#[allow(clippy::too_many_arguments)]
pub fn register_histogram2_handle(
    figure: FigureHandle,
    axes_index: usize,
    plot_index: usize,
    values: Tensor,
    raw_counts: Tensor,
    x_bin_edges: Vec<f64>,
    y_bin_edges: Vec<f64>,
    normalization: String,
    normalization_denominator: f64,
    display_style: crate::builtins::plotting::histogram2::Histogram2DisplayStyle,
    show_empty_bins: bool,
    face_alpha: f64,
    display_name: Option<String>,
    data: Option<Tensor>,
) -> f64 {
    let mut reg = registry();
    let id = next_chart_alias();
    reg.plot_children.insert(
        id,
        PlotChildHandleState::Histogram2(Histogram2HandleState {
            figure,
            axes_index,
            plot_index,
            values,
            raw_counts,
            x_bin_edges,
            y_bin_edges,
            normalization,
            normalization_denominator,
            display_style,
            show_empty_bins,
            face_alpha,
            display_name,
            data,
        }),
    );
    id as f64
}

fn register_simple_plot_handle(
    figure: FigureHandle,
    axes_index: usize,
    plot_index: usize,
    constructor: fn(SimplePlotHandleState) -> PlotChildHandleState,
) -> f64 {
    let mut reg = registry();
    register_simple_plot_handle_in_registry(&mut reg, figure, axes_index, plot_index, constructor)
}

fn register_simple_plot_handle_in_registry(
    reg: &mut PlotRegistry,
    figure: FigureHandle,
    axes_index: usize,
    plot_index: usize,
    constructor: fn(SimplePlotHandleState) -> PlotChildHandleState,
) -> f64 {
    let id = next_chart_alias();
    reg.plot_children.insert(
        id,
        constructor(SimplePlotHandleState {
            figure,
            axes_index,
            plot_index,
        }),
    );
    id as f64
}

pub fn register_line_handle(figure: FigureHandle, axes_index: usize, plot_index: usize) -> f64 {
    register_simple_plot_handle(figure, axes_index, plot_index, PlotChildHandleState::Line)
}

pub fn register_animated_line_handle(
    figure: FigureHandle,
    axes_index: usize,
    plot_index: usize,
    is_3d: bool,
    maximum_num_points: Option<usize>,
) -> f64 {
    let mut reg = registry();
    let id = next_chart_alias();
    reg.plot_children.insert(
        id,
        PlotChildHandleState::AnimatedLine(AnimatedLineHandleState {
            figure,
            axes_index,
            plot_index,
            is_3d,
            maximum_num_points,
        }),
    );
    id as f64
}

pub fn register_reference_line_handle(
    figure: FigureHandle,
    axes_index: usize,
    plot_index: usize,
) -> f64 {
    register_simple_plot_handle(
        figure,
        axes_index,
        plot_index,
        PlotChildHandleState::ReferenceLine,
    )
}
pub fn register_constant_region_handle(
    figure: FigureHandle,
    axes_index: usize,
    plot_index: usize,
) -> f64 {
    register_simple_plot_handle(
        figure,
        axes_index,
        plot_index,
        PlotChildHandleState::ConstantRegion,
    )
}
pub fn register_polar_compass_handle(
    figure: FigureHandle,
    axes_index: usize,
    plot_index: usize,
) -> f64 {
    register_simple_plot_handle(
        figure,
        axes_index,
        plot_index,
        PlotChildHandleState::PolarCompassPlot,
    )
}

pub fn register_scatter_handle(figure: FigureHandle, axes_index: usize, plot_index: usize) -> f64 {
    register_simple_plot_handle(
        figure,
        axes_index,
        plot_index,
        PlotChildHandleState::Scatter,
    )
}

pub fn register_bubble_handle(figure: FigureHandle, axes_index: usize, plot_index: usize) -> f64 {
    register_simple_plot_handle(figure, axes_index, plot_index, PlotChildHandleState::Bubble)
}

pub(super) fn bar_baseline_handle(bar: &SimplePlotHandleState, offset: usize) -> Option<f64> {
    let index = bar.plot_index.checked_sub(offset)?;
    let mut reg = registry();
    let existing = reg
        .plot_children
        .iter()
        .find_map(|(id, child)| match child {
            PlotChildHandleState::BarBaseline(line)
                if line.figure == bar.figure
                    && line.axes_index == bar.axes_index
                    && line.plot_index == index =>
            {
                Some(*id as f64)
            }
            _ => None,
        });
    Some(existing.unwrap_or_else(|| {
        register_simple_plot_handle_in_registry(
            &mut reg,
            bar.figure,
            bar.axes_index,
            index,
            PlotChildHandleState::BarBaseline,
        )
    }))
}

pub fn register_bar_handle(figure: FigureHandle, axes_index: usize, plot_index: usize) -> f64 {
    register_simple_plot_handle(figure, axes_index, plot_index, PlotChildHandleState::Bar)
}

pub fn register_errorbar_handle(figure: FigureHandle, axes_index: usize, plot_index: usize) -> f64 {
    register_simple_plot_handle(figure, axes_index, plot_index, |state| {
        PlotChildHandleState::ErrorBar(ErrorBarHandleState {
            figure: state.figure,
            axes_index: state.axes_index,
            plot_index: state.plot_index,
        })
    })
}

pub fn register_stairs_handle(figure: FigureHandle, axes_index: usize, plot_index: usize) -> f64 {
    register_simple_plot_handle(figure, axes_index, plot_index, PlotChildHandleState::Stairs)
}

pub fn register_quiver_handle(figure: FigureHandle, axes_index: usize, plot_index: usize) -> f64 {
    register_simple_plot_handle(figure, axes_index, plot_index, |state| {
        PlotChildHandleState::Quiver(QuiverHandleState {
            figure: state.figure,
            axes_index: state.axes_index,
            plot_index: state.plot_index,
            is_3d: false,
        })
    })
}

pub fn register_quiver3_handle(figure: FigureHandle, axes_index: usize, plot_index: usize) -> f64 {
    register_simple_plot_handle(figure, axes_index, plot_index, |state| {
        PlotChildHandleState::Quiver(QuiverHandleState {
            figure: state.figure,
            axes_index: state.axes_index,
            plot_index: state.plot_index,
            is_3d: true,
        })
    })
}

pub fn register_image_handle(
    figure: FigureHandle,
    axes_index: usize,
    plot_index: usize,
    c_data: Option<Tensor>,
    c_data_mapping: impl Into<String>,
) -> f64 {
    let mut reg = registry();
    let id = next_chart_alias();
    reg.plot_children.insert(
        id,
        PlotChildHandleState::Image(ImageHandleState {
            figure,
            axes_index,
            plot_index,
            c_data,
            c_data_mapping: c_data_mapping.into(),
        }),
    );
    id as f64
}

pub fn register_heatmap_handle(
    figure: FigureHandle,
    axes_index: usize,
    plot_index: usize,
    x_labels: Vec<String>,
    y_labels: Vec<String>,
    color_data: Tensor,
    color_limits: Option<Tensor>,
    confusion: Option<ConfusionData>,
) -> f64 {
    let mut reg = registry();
    let id = next_chart_alias();
    reg.plot_children.insert(
        id,
        PlotChildHandleState::Heatmap(HeatmapHandleState {
            confusion,
            figure,
            axes_index,
            plot_index,
            x_labels,
            y_labels,
            color_data,
            color_limits,
        }),
    );
    id as f64
}

pub fn register_binscatter_handle(
    figure: FigureHandle,
    axes_index: usize,
    plot_index: usize,
    values: Tensor,
    x_bin_edges: Vec<f64>,
    y_bin_edges: Vec<f64>,
    x_data: Tensor,
    y_data: Tensor,
    num_bins: [usize; 2],
    auto_bins: bool,
    x_limits_option: Option<Tensor>,
    y_limits_option: Option<Tensor>,
    show_empty_bins: bool,
    face_alpha: f64,
    display_name: Option<String>,
) -> f64 {
    let x_limits = (
        *x_bin_edges.first().unwrap_or(&0.0),
        *x_bin_edges.last().unwrap_or(&1.0),
    );
    let y_limits = (
        *y_bin_edges.first().unwrap_or(&0.0),
        *y_bin_edges.last().unwrap_or(&1.0),
    );
    let mut reg = registry();
    let id = next_chart_alias();
    reg.plot_children.insert(
        id,
        PlotChildHandleState::Binscatter(BinscatterHandleState {
            figure,
            axes_index,
            plot_index,
            values,
            x_bin_edges,
            y_bin_edges,
            x_data,
            y_data,
            num_bins,
            auto_bins,
            x_limits_option,
            y_limits_option,
            x_limits,
            y_limits,
            show_empty_bins,
            face_alpha,
            display_name,
        }),
    );
    id as f64
}

pub fn register_function_surface_handle(
    figure: FigureHandle,
    axes_index: usize,
    plot_index: usize,
    mesh_density: usize,
    x_range: (f64, f64),
    y_range: (f64, f64),
    function: FunctionSurfaceFunctionState,
) -> f64 {
    let mut reg = registry();
    let id = next_chart_alias();
    reg.plot_children.insert(
        id,
        PlotChildHandleState::FunctionSurface(FunctionSurfaceHandleState {
            figure,
            axes_index,
            plot_index,
            mesh_density,
            x_range,
            y_range,
            function,
        }),
    );
    id as f64
}

pub fn register_function_contour_handle(
    figure: FigureHandle,
    axes_index: usize,
    plot_index: usize,
    mesh_density: usize,
    x_range: (f64, f64),
    y_range: (f64, f64),
    function: FunctionSurfaceFunctionRef,
    fill: bool,
) -> f64 {
    let mut reg = registry();
    let id = next_chart_alias();
    reg.plot_children.insert(
        id,
        PlotChildHandleState::FunctionContour(FunctionContourHandleState {
            figure,
            axes_index,
            plot_index,
            mesh_density,
            x_range,
            y_range,
            function,
            fill,
        }),
    );
    id as f64
}

pub fn register_area_handle(figure: FigureHandle, axes_index: usize, plot_index: usize) -> f64 {
    register_simple_plot_handle(figure, axes_index, plot_index, |state| {
        PlotChildHandleState::Area(AreaHandleState {
            figure: state.figure,
            axes_index: state.axes_index,
            plot_index: state.plot_index,
        })
    })
}

pub fn register_surface_handle(figure: FigureHandle, axes_index: usize, plot_index: usize) -> f64 {
    register_simple_plot_handle(
        figure,
        axes_index,
        plot_index,
        PlotChildHandleState::Surface,
    )
}

pub fn register_patch_handle(figure: FigureHandle, axes_index: usize, plot_index: usize) -> f64 {
    register_simple_plot_handle(figure, axes_index, plot_index, PlotChildHandleState::Patch)
}

pub fn register_rectangle_handle(
    figure: FigureHandle,
    axes_index: usize,
    plot_index: usize,
) -> f64 {
    register_simple_plot_handle(
        figure,
        axes_index,
        plot_index,
        PlotChildHandleState::Rectangle,
    )
}

pub fn register_line3_handle(figure: FigureHandle, axes_index: usize, plot_index: usize) -> f64 {
    register_simple_plot_handle(figure, axes_index, plot_index, PlotChildHandleState::Line3)
}

pub fn register_scatter3_handle(figure: FigureHandle, axes_index: usize, plot_index: usize) -> f64 {
    register_simple_plot_handle(
        figure,
        axes_index,
        plot_index,
        PlotChildHandleState::Scatter3,
    )
}

pub fn register_contour_handle(figure: FigureHandle, axes_index: usize, plot_index: usize) -> f64 {
    register_simple_plot_handle(
        figure,
        axes_index,
        plot_index,
        PlotChildHandleState::Contour,
    )
}

pub fn register_contour_fill_handle(
    figure: FigureHandle,
    axes_index: usize,
    plot_index: usize,
) -> f64 {
    register_simple_plot_handle(
        figure,
        axes_index,
        plot_index,
        PlotChildHandleState::ContourFill,
    )
}

pub fn register_pie_handle(figure: FigureHandle, axes_index: usize, plot_index: usize) -> f64 {
    register_simple_plot_handle(figure, axes_index, plot_index, PlotChildHandleState::Pie)
}

pub(crate) fn add_canvas_shape(
    authority: &PropertyMutationTarget,
    figure: FigureHandle,
    mut shape: runmat_plot::plots::figure::FigureAnnotation,
) -> Result<(f64, runmat_types::StaticClassIdentity), FigureError> {
    let id = next_chart_alias();
    shape.id = id;
    let child = PlotChildHandleState::Canvas {
        figure,
        id,
        kind: shape.kind,
    };
    let class = child.class_identity();
    let (_, snapshot) = with_figure_mut_for_property(authority, figure, |state| {
        state.figure.annotations.push(shape)
    })?;
    registry().plot_children.insert(id, child);
    authority.notify(figure, &snapshot, FigureEventKind::Updated)?;
    Ok((id as f64, class))
}

pub(crate) fn update_canvas_shape(
    authority: &PropertyMutationTarget,
    figure: FigureHandle,
    shape: runmat_plot::plots::figure::FigureAnnotation,
) -> Result<(), FigureError> {
    let (result, snapshot) = with_figure_mut_for_property(authority, figure, |state| {
        let slot = state
            .figure
            .annotations
            .iter_mut()
            .find(|a| a.id == shape.id)
            .ok_or(FigureError::InvalidPlotObjectHandle)?;
        *slot = shape;
        Ok::<_, FigureError>(())
    })?;
    result?;
    authority.notify(figure, &snapshot, FigureEventKind::Updated)
}

pub(crate) fn canvas_handles(figure: FigureHandle) -> Vec<f64> {
    registry()
        .figures
        .get(&figure)
        .map(|s| {
            s.figure
                .annotations
                .iter()
                .rev()
                .map(|a| a.id as f64)
                .collect()
        })
        .unwrap_or_default()
}

pub fn register_text_annotation_handle_with_source(
    figure: FigureHandle,
    axes_index: usize,
    annotation_index: usize,
    position_source: Option<runmat_plot::plots::NumericPlotData>,
) -> f64 {
    let mut reg = registry();
    let id = next_chart_alias();
    reg.plot_children.insert(
        id,
        PlotChildHandleState::Text(TextAnnotationHandleState {
            figure,
            axes_index,
            annotation_index,
            position_source,
        }),
    );
    id as f64
}

pub fn register_textscatter_handle(state: TextScatterHandleState) -> f64 {
    let mut reg = registry();
    let id = next_chart_alias();
    reg.plot_children
        .insert(id, PlotChildHandleState::TextScatter(state));
    id as f64
}

pub fn register_wordcloud_handle(state: WordCloudHandleState) -> f64 {
    let mut reg = registry();
    let id = next_chart_alias();
    reg.plot_children
        .insert(id, PlotChildHandleState::WordCloud(state));
    id as f64
}

pub(crate) fn register_box_chart(state: BoxChartHandleState) -> f64 {
    let mut reg = registry();
    let id = next_chart_alias();
    reg.plot_children
        .insert(id, PlotChildHandleState::BoxChart(state));
    id as f64
}

pub fn register_stackedplot_handle(state: StackedPlotHandleState) -> f64 {
    let mut reg = registry();
    let id = next_chart_alias();
    reg.plot_children
        .insert(id, PlotChildHandleState::StackedPlot(state));
    id as f64
}

pub fn render_stackedplot_chart<F>(
    builtin: &'static str,
    target: Option<FigureHandle>,
    axes_count: usize,
    mut apply: F,
) -> BuiltinResult<(FigureHandle, Vec<usize>, String)>
where
    F: FnMut(&mut Figure, &[usize]) -> BuiltinResult<()>,
{
    if axes_count == 0 {
        return Err(crate::builtins::plotting::plotting_error(
            builtin,
            format!("{builtin}: expected at least one plotted variable"),
        ));
    }
    let rendering_disabled = interactive_rendering_disabled();
    let host_managed_rendering = host_managed_rendering_enabled();
    let runtime = crate::context::legacy::active();
    let mut retirement = callbacks::retire_revoked_values_on_exit(runtime.as_ref());
    let (handle, axes_indices, figure_clone) = {
        let mut reg = registry();
        let handle = target.unwrap_or(reg.current);
        let axes_indices = (0..axes_count).collect::<Vec<_>>();
        retirement.arm();
        clear_axes::configure_grid(&mut reg, handle, axes_count, 1);
        clear_axes::clear_registered_axes(&mut reg, handle, &axes_indices);
        for &axes in &axes_indices {
            decoration::retire_decoration(&mut reg, handle, axes, PlotObjectKind::Legend);
        }
        {
            let state = get_state_mut(&mut reg, handle);
            for axes_index in &axes_indices {
                state.figure.set_axes_kind(*axes_index, AxesKind::Cartesian);
                state.figure.set_axes_limits(*axes_index, None, None);
                state.figure.set_axes_z_limits(*axes_index, None);
                state.figure.set_axes_grid_enabled(*axes_index, true);
                state.figure.set_axes_minor_grid_enabled(*axes_index, false);
                state.figure.set_axes_legend_enabled(*axes_index, false);
                state.reset_cycle(*axes_index);
            }
            state.active_axes = *axes_indices.last().unwrap_or(&0);
            state.figure.set_active_axes_index(state.active_axes);
        }
        {
            let state = get_state_mut(&mut reg, handle);
            apply(&mut state.figure, &axes_indices)
                .map_err(|flow| map_control_flow_with_builtin(flow, builtin))?;
            state.revision = state.revision.wrapping_add(1);
        }
        reg.current = handle;
        let figure_clone = reg
            .figures
            .get(&handle)
            .expect("figure exists")
            .figure
            .owned_clone();
        (handle, axes_indices, figure_clone)
    };
    notify_with_figure(handle, &figure_clone, FigureEventKind::Updated);
    let presentation = present_figure_update_with_options(
        builtin,
        handle,
        figure_clone,
        rendering_disabled,
        host_managed_rendering,
    )?;
    Ok((handle, axes_indices, presentation))
}

#[derive(Clone, Copy, Debug)]
pub enum CopyParentTarget {
    Axes(FigureHandle, usize),
}

pub fn plot_child_handle_snapshot(handle: f64) -> Result<PlotChildHandleState, FigureError> {
    plot_child_handle_snapshot_for_property(&PropertyMutationTarget::alias(), handle)
}

/// A plot and its mutation revision captured under one registry guard.
/// The cloned plot owns its GPU source leases while a caller awaits readback.
pub fn plot_child_element_snapshot(
    handle: f64,
) -> Result<(PlotChildHandleState, PlotElement, u64), FigureError> {
    if !handle.is_finite() || handle <= 0.0 {
        return Err(FigureError::InvalidPlotObjectHandle);
    }
    let reg = registry();
    let child = reg
        .plot_children
        .get(&(handle.round() as u64))
        .ok_or(FigureError::InvalidPlotObjectHandle)?
        .clone();
    let (figure_handle, _) = child.figure_axes();
    let index = child
        .plot_index()
        .ok_or(FigureError::InvalidPlotObjectHandle)?;
    let state = reg
        .figures
        .get(&figure_handle)
        .ok_or(FigureError::InvalidHandle(figure_handle.as_u32()))?;
    let plot = state
        .figure
        .plots()
        .nth(index)
        .cloned()
        .ok_or(FigureError::InvalidPlotObjectHandle)?;
    Ok((child, plot, state.revision))
}

pub fn validate_plot_child_copy_source(source_handle: f64) -> Result<(), FigureError> {
    if !source_handle.is_finite() || source_handle <= 0.0 {
        return Err(FigureError::InvalidPlotObjectHandle);
    }
    let reg = registry();
    let source_state = reg
        .plot_children
        .get(&(source_handle.round() as u64))
        .ok_or(FigureError::InvalidPlotObjectHandle)?;
    let source_plot_index = source_state
        .plot_index()
        .ok_or(FigureError::InvalidPlotObjectHandle)?;
    let (source_figure, _) = source_state.figure_axes();
    reg.figures
        .get(&source_figure)
        .and_then(|state| state.figure.plots().nth(source_plot_index))
        .ok_or(FigureError::InvalidPlotObjectHandle)?;
    Ok(())
}

#[cfg(test)]
pub fn copy_plot_child_to_parent(
    source_handle: f64,
    target: CopyParentTarget,
) -> Result<f64, FigureError> {
    copy_selected_plot_child_to_parent(source_handle, target, None)
}

pub(crate) fn copy_selected_plot_child_to_parent(
    source_handle: f64,
    target: CopyParentTarget,
    source: Option<&GraphicsReceiverRef>,
) -> Result<f64, FigureError> {
    if !source_handle.is_finite() || source_handle <= 0.0 {
        return Err(FigureError::InvalidPlotObjectHandle);
    }

    let (new_handle, target_figure, figure_clone) = {
        let mut reg = registry();
        let source_key = source_handle.round() as u64;
        // A prior copy can notify the host before the next pair is copied.
        // Never redirect an object to a replacement at the same numeric key.
        if let Some(receiver) = source {
            if !matches!(receiver.kind(), GraphicsReceiverKind::PlotChild { id } if id == source_key)
                || graphics_receiver::graphics_receiver_class_in_registry(&reg, receiver).is_none()
            {
                return Err(FigureError::InvalidPlotObjectHandle);
            }
        }
        let source_state = reg
            .plot_children
            .get(&source_key)
            .cloned()
            .ok_or(FigureError::InvalidPlotObjectHandle)?;
        let source_plot_index = source_state
            .plot_index()
            .ok_or(FigureError::InvalidPlotObjectHandle)?;
        let (source_figure, _) = source_state.figure_axes();
        let plot = reg
            .figures
            .get(&source_figure)
            .and_then(|state| state.figure.plots().nth(source_plot_index))
            .cloned()
            .ok_or(FigureError::InvalidPlotObjectHandle)?;

        let CopyParentTarget::Axes(target_figure, target_axes) = target;

        let (new_plot_index, figure_clone) = {
            let target_state = get_state_mut(&mut reg, target_figure);
            target_state.figure.ensure_axes(target_axes);
            target_state.figure.set_active_axes_index(target_axes);
            target_state.active_axes = target_axes;
            let new_plot_index = target_state
                .figure
                .add_plot_element_on_axes(plot, target_axes);
            target_state.revision = target_state.revision.wrapping_add(1);
            (new_plot_index, target_state.figure.clone())
        };

        let remapped_state = source_state
            .with_plot_location(target_figure, target_axes, new_plot_index)
            .ok_or(FigureError::InvalidPlotObjectHandle)?;
        let new_key = next_chart_alias();
        reg.plot_children.insert(new_key, remapped_state);

        (new_key as f64, target_figure, figure_clone)
    };

    notify_with_figure(target_figure, &figure_clone, FigureEventKind::Updated);
    Ok(new_handle)
}

pub fn set_histogram_handle_display_name(
    figure: FigureHandle,
    axes_index: usize,
    plot_index: usize,
    display_name: Option<String>,
) -> Result<(), FigureError> {
    set_histogram_handle_display_name_for_property(
        &PropertyMutationTarget::alias(),
        figure,
        axes_index,
        plot_index,
        display_name,
    )
}

pub fn update_plot_element(
    figure_handle: FigureHandle,
    plot_index: usize,
    updater: impl FnOnce(&mut runmat_plot::plots::figure::PlotElement),
) -> Result<(), FigureError> {
    update_plot_element_for_property(
        &PropertyMutationTarget::alias(),
        figure_handle,
        plot_index,
        updater,
    )
}

/// Commit a property update only against the figure snapshot that supplied its
/// readback data. The child identity and revision are checked under the same
/// registry lock as the update; no registry guard crosses an async readback.
/// The update goes through the caller's property authority, so a running
/// graphics callback records the scene successor it commits.
pub fn update_plot_element_if_current(
    property: &PropertyMutationTarget,
    child_handle: f64,
    figure_handle: FigureHandle,
    plot_index: usize,
    revision: u64,
    updater: impl FnOnce(&mut runmat_plot::plots::figure::PlotElement),
) -> Result<(), FigureError> {
    if !child_handle.is_finite() || child_handle <= 0.0 {
        return Err(FigureError::InvalidPlotObjectHandle);
    }
    let mut reg = property.registry(PropertyLocation::Plot(figure_handle, plot_index))?;
    let child = reg
        .plot_children
        .get(&(child_handle.round() as u64))
        .ok_or(FigureError::InvalidPlotObjectHandle)?;
    if child.figure_axes().0 != figure_handle || child.plot_index() != Some(plot_index) {
        return Err(FigureError::InvalidPlotObjectHandle);
    }
    let state = reg
        .figures
        .get(&figure_handle)
        .ok_or(FigureError::InvalidHandle(figure_handle.as_u32()))?;
    if state.revision != revision {
        return Err(FigureError::StalePlotSnapshot);
    }
    state
        .figure
        .plots()
        .nth(plot_index)
        .ok_or(FigureError::InvalidPlotObjectHandle)?;
    let state = get_state_mut(&mut reg, figure_handle);
    state
        .figure
        .edit_plot(plot_index, updater)
        .ok_or(FigureError::InvalidPlotObjectHandle)?;
    state.revision = state.revision.wrapping_add(1);
    Ok(())
}

pub fn append_points_to_animated_line(
    handle: &AnimatedLineHandleState,
    x: Vec<f64>,
    y: Vec<f64>,
    z: Option<Vec<f64>>,
) -> Result<(), String> {
    if x.len() != y.len() || z.as_ref().is_some_and(|z| z.len() != x.len()) {
        return Err("coordinate vectors must have the same length".to_string());
    }
    if x.is_empty() {
        return Ok(());
    }

    let (figure_clone, became_3d) = {
        let mut reg = registry();
        let mut became_3d = false;
        let figure_clone = {
            let state = get_state_mut(&mut reg, handle.figure);
            let plot = state
                .figure
                .get_plot_mut(handle.plot_index)
                .ok_or_else(|| "invalid animated line handle".to_string())?;

            match z {
                None => match plot {
                    PlotElement::Line(line) => {
                        let (mut next_x, mut next_y) = line
                            .host_xy_f64()
                            .map_err(|err| format!("failed to read animated line: {err}"))?
                            .ok_or_else(|| "animated line data is unavailable".to_string())?;
                        next_x.extend(x);
                        next_y.extend(y);
                        trim_oldest_xy(handle.maximum_num_points, &mut next_x, &mut next_y);
                        line.update_data(next_x, next_y)
                            .map_err(|err| format!("failed to update animated line: {err}"))?;
                    }
                    PlotElement::Line3(_) => {
                        return Err(
                            "3-D animated lines require X, Y, and Z coordinates".to_string()
                        );
                    }
                    _ => return Err("invalid animated line handle".to_string()),
                },
                Some(z) => match plot {
                    PlotElement::Line(line) => {
                        if line.marker.is_some() {
                            return Err("3-D animated lines do not support marker properties yet"
                                .to_string());
                        }
                        let (mut next_x, mut next_y) = line
                            .host_xy_f64()
                            .map_err(|err| format!("failed to read animated line: {err}"))?
                            .ok_or_else(|| "animated line data is unavailable".to_string())?;
                        let mut next_z = vec![0.0; next_x.len()];
                        next_x.extend(x);
                        next_y.extend(y);
                        next_z.extend(z);
                        trim_oldest_xyz(
                            handle.maximum_num_points,
                            &mut next_x,
                            &mut next_y,
                            &mut next_z,
                        );
                        let mut line3 = runmat_plot::plots::Line3Plot::new(next_x, next_y, next_z)
                            .map_err(|err| format!("failed to update animated line: {err}"))?;
                        line3.color = line.color;
                        line3.line_width = line.line_width;
                        line3.line_style = line.line_style;
                        line3.label = line.label.clone();
                        line3.visible = line.visible;
                        *plot = PlotElement::Line3(line3);
                        became_3d = true;
                    }
                    PlotElement::Line3(line) => {
                        let (mut next_x, mut next_y, mut next_z) = line
                            .host_xyz_f64()
                            .map_err(|err| format!("failed to read animated line: {err}"))?
                            .ok_or_else(|| "animated line data is unavailable".to_string())?;
                        next_x.extend(x);
                        next_y.extend(y);
                        next_z.extend(z);
                        trim_oldest_xyz(
                            handle.maximum_num_points,
                            &mut next_x,
                            &mut next_y,
                            &mut next_z,
                        );
                        line.update_data(next_x, next_y, next_z)
                            .map_err(|err| format!("failed to update animated line: {err}"))?;
                    }
                    _ => return Err("invalid animated line handle".to_string()),
                },
            }

            state.revision = state.revision.wrapping_add(1);
            state.figure.clone()
        };

        if became_3d {
            reg.plot_children.for_each_mut_where(
                |state| {
                    matches!(state, PlotChildHandleState::AnimatedLine(chart)
                    if chart.figure == handle.figure && chart.plot_index == handle.plot_index)
                },
                |state| {
                    if let PlotChildHandleState::AnimatedLine(chart) = state {
                        chart.is_3d = true;
                    }
                },
            );
        }
        (figure_clone, became_3d)
    };
    let _ = became_3d;
    notify_with_figure(handle.figure, &figure_clone, FigureEventKind::Updated);
    Ok(())
}

fn trim_oldest_xy(maximum: Option<usize>, x: &mut Vec<f64>, y: &mut Vec<f64>) {
    let Some(maximum) = maximum else {
        return;
    };
    if x.len() <= maximum {
        return;
    }
    let drop = x.len() - maximum;
    x.drain(0..drop);
    y.drain(0..drop);
}

fn trim_oldest_xyz(maximum: Option<usize>, x: &mut Vec<f64>, y: &mut Vec<f64>, z: &mut Vec<f64>) {
    let Some(maximum) = maximum else {
        return;
    };
    if x.len() <= maximum {
        return;
    }
    let drop = x.len() - maximum;
    x.drain(0..drop);
    y.drain(0..drop);
    z.drain(0..drop);
}

fn purge_plot_children_for_figure(reg: &mut PlotRegistry, handle: FigureHandle) {
    reg.plot_children.retain(|_, state| match state {
        PlotChildHandleState::Decoration(decoration) => decoration.figure != handle,
        PlotChildHandleState::ColorBar(bar) => bar.figure != handle,
        PlotChildHandleState::Histogram(hist) => hist.figure != handle,
        PlotChildHandleState::Histogram2(hist) => hist.figure != handle,
        PlotChildHandleState::Line(plot)
        | PlotChildHandleState::Scatter(plot)
        | PlotChildHandleState::Bubble(plot)
        | PlotChildHandleState::BarBaseline(plot)
        | PlotChildHandleState::Bar(plot)
        | PlotChildHandleState::Stairs(plot)
        | PlotChildHandleState::Surface(plot)
        | PlotChildHandleState::Rectangle(plot)
        | PlotChildHandleState::Patch(plot)
        | PlotChildHandleState::Line3(plot)
        | PlotChildHandleState::Scatter3(plot)
        | PlotChildHandleState::Contour(plot)
        | PlotChildHandleState::ContourFill(plot)
        | PlotChildHandleState::ReferenceLine(plot)
        | PlotChildHandleState::ConstantRegion(plot)
        | PlotChildHandleState::PolarCompassPlot(plot)
        | PlotChildHandleState::Pie(plot) => plot.figure != handle,
        PlotChildHandleState::AnimatedLine(animated) => animated.figure != handle,
        PlotChildHandleState::Stem(stem) => stem.figure != handle,
        PlotChildHandleState::ErrorBar(err) => err.figure != handle,
        PlotChildHandleState::Quiver(quiver) => quiver.figure != handle,
        PlotChildHandleState::Image(image) => image.figure != handle,
        PlotChildHandleState::Heatmap(heatmap) => heatmap.figure != handle,
        PlotChildHandleState::Binscatter(binscatter) => binscatter.figure != handle,
        PlotChildHandleState::FunctionSurface(function_surface) => {
            function_surface.figure != handle
        }
        PlotChildHandleState::FunctionContour(function_contour) => {
            function_contour.figure != handle
        }
        PlotChildHandleState::Area(area) => area.figure != handle,
        PlotChildHandleState::Canvas { figure, .. } => *figure != handle,
        PlotChildHandleState::Text(text) => text.figure != handle,
        PlotChildHandleState::TextScatter(textscatter) => textscatter.figure != handle,
        PlotChildHandleState::WordCloud(wordcloud) => wordcloud.figure != handle,
        PlotChildHandleState::BoxChart(chart) => chart.figure != handle,
        PlotChildHandleState::StackedPlot(stacked) => stacked.figure != handle,
    });
}

/// The exact native axes alias number space, independent of receiver liveness.
pub(crate) fn is_axes_handle_alias_number(value: f64) -> bool {
    value.is_finite() && value.fract() == 0.0 && receiver_alias::is_axes_alias(value as u64)
}

pub fn decode_axes_handle(value: f64) -> Result<(FigureHandle, usize), FigureError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(FigureError::InvalidAxesHandle);
    }
    let encoded = value.round() as u64;
    if receiver_alias::is_axes_alias(encoded) {
        return graphics_receiver::resolve_axes_alias(&registry(), encoded)
            .map(|(location, _)| location)
            .ok_or(FigureError::InvalidAxesHandle);
    }
    let figure_id = encoded >> AXES_INDEX_BITS;
    if figure_id == 0 || figure_id > u64::from(u32::MAX) {
        return Err(FigureError::InvalidAxesHandle);
    }
    let axes_index = (encoded & AXES_INDEX_MASK) as usize;
    Ok((FigureHandle::from(figure_id as u32), axes_index))
}

#[cfg(not(target_arch = "wasm32"))]
fn registry() -> PlotRegistryGuard<'static> {
    #[cfg(test)]
    let test_lock = TEST_PLOT_OUTER_LOCK_HELD.with(|flag| {
        if flag.get() {
            None
        } else {
            Some(
                TEST_PLOT_REGISTRY_LOCK
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()),
            )
        }
    });
    let guard = REGISTRY
        .get_or_init(|| Mutex::new(PlotRegistry::default()))
        .lock();
    // A test that fails while it holds the registry must not make every
    // later test fail on the poisoned lock, so tests recover the data.
    #[cfg(test)]
    let guard = guard.unwrap_or_else(|poisoned| poisoned.into_inner());
    #[cfg(not(test))]
    let guard = guard.expect("plot registry poisoned");
    #[cfg(test)]
    {
        PlotRegistryGuard::new(guard, test_lock)
    }
    #[cfg(not(test))]
    {
        PlotRegistryGuard::new(guard)
    }
}

#[cfg(target_arch = "wasm32")]
fn registry() -> PlotRegistryGuard<'static> {
    REGISTRY.with(|cell| {
        let guard = cell.borrow_mut();
        // SAFETY: the thread-local RefCell lives for the program lifetime and the borrow
        // guard is dropped when PlotRegistryGuard is dropped, so extending the lifetime
        // to 'static is sound.
        let guard_static: std::cell::RefMut<'static, PlotRegistry> =
            unsafe { std::mem::transmute::<std::cell::RefMut<'_, PlotRegistry>, _>(guard) };
        #[cfg(test)]
        {
            let test_lock = TEST_PLOT_OUTER_LOCK_HELD.with(|flag| {
                if flag.get() {
                    None
                } else {
                    Some(
                        TEST_PLOT_REGISTRY_LOCK
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()),
                    )
                }
            });
            PlotRegistryGuard::new(guard_static, test_lock)
        }
        #[cfg(not(test))]
        {
            PlotRegistryGuard::new(guard_static)
        }
    })
}

fn observer_registry() -> &'static FigureObserverRegistry {
    FIGURE_OBSERVERS.get_or_init(FigureObserverRegistry::new)
}

pub fn install_figure_observer(observer: Arc<FigureObserver>) -> BuiltinResult<()> {
    observer_registry().install(observer);
    Ok(())
}

fn notify_event<'a>(view: FigureEventView<'a>) {
    note_recent_figure(view.handle);
    if let Some(registry) = FIGURE_OBSERVERS.get() {
        registry.notify(view);
    }
}

fn notify_with_figure(handle: FigureHandle, figure: &Figure, kind: FigureEventKind) {
    colorbar::reconcile_publication(handle, figure);
    notify_event(FigureEventView {
        handle,
        kind,
        revision: current_figure_revision(handle),
        figure: Some(figure),
        receiver: None,
        scene: None,
    });
}

fn notify_without_figure(handle: FigureHandle, kind: FigureEventKind) {
    notify_event(FigureEventView {
        handle,
        kind,
        revision: current_figure_revision(handle),
        figure: None,
        receiver: None,
        scene: None,
    });
}

fn notify_figure_retired(handle: FigureHandle, notify_closed: bool) {
    if notify_closed {
        notify_without_figure(handle, FigureEventKind::Closed);
    } else {
        #[cfg(any(
            test,
            all(feature = "gui", not(target_arch = "wasm32")),
            runmat_surface_host
        ))]
        if let Some(observers) = FIGURE_OBSERVERS.get() {
            observers.wake_waiters(Some(handle));
        }
    }
}

fn note_recent_figure(handle: FigureHandle) {
    if let Some(runtime) = crate::context::legacy::active() {
        runtime.plot_receipts().record(handle);
    } else {
        RECENT_FIGURES.with(|set| {
            set.borrow_mut().insert(handle);
        });
    }
}

pub fn record_recent_figure(handle: FigureHandle) {
    note_recent_figure(handle);
}

pub fn reset_recent_figures() {
    if let Some(runtime) = crate::context::legacy::active() {
        runtime.plot_receipts().reset();
    } else {
        RECENT_FIGURES.with(|set| set.borrow_mut().clear());
    }
}

/// Empties the plot registry when a test ends, including on panic. Tests
/// that leave app figures behind use it so the next test that takes the plot
/// lock does not find a uifigure as its current figure.
#[cfg(test)]
pub(crate) struct ResetPlotStateOnDrop;

#[cfg(test)]
impl Drop for ResetPlotStateOnDrop {
    fn drop(&mut self) {
        reset_plot_state();
    }
}

pub fn reset_plot_state() {
    let runtime = crate::context::legacy::active();
    let mut retirement = callbacks::retire_revoked_values_on_exit(runtime.as_ref());
    let mut reg = registry();
    let retired = std::mem::take(&mut *reg);
    retirement.arm();
    drop(reg);
    drop(retired);
    reset_recent_figures();
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        runmat_surface_host
    ))]
    if let Some(observers) = FIGURE_OBSERVERS.get() {
        observers.wake_waiters(None);
    }
}

pub fn take_recent_figures() -> Vec<FigureHandle> {
    if let Some(runtime) = crate::context::legacy::active() {
        runtime.plot_receipts().take()
    } else {
        RECENT_FIGURES.with(|set| set.borrow_mut().drain().collect())
    }
}

pub fn select_figure(handle: FigureHandle) {
    let _ = select_figure_identity(handle);
}

pub(crate) fn select_figure_identity(handle: FigureHandle) -> Option<GraphicsReceiverRef> {
    let mut reg = registry();
    if reg.foreign_figure(handle) {
        return None;
    }
    reg.current = handle;
    let maybe_new = match reg.figures.entry(handle) {
        Entry::Occupied(entry) => {
            let _ = entry.into_mut();
            None
        }
        Entry::Vacant(vacant) => {
            let state = vacant.insert(FigureState::new(handle));
            Some(state.figure.clone())
        }
    };
    let receiver = reg.figures.get(&handle)?.figure_receiver.clone();
    drop(reg);
    if let Some(figure_clone) = maybe_new {
        notify_with_figure(handle, &figure_clone, FigureEventKind::Created);
    }
    receiver
}

pub fn new_figure_handle() -> FigureHandle {
    new_figure_identity().0
}
pub(crate) fn new_figure_identity() -> (FigureHandle, Option<GraphicsReceiverRef>) {
    let mut reg = registry();
    let handle = reg.unused_handle(reg.next_handle);
    reg.next_handle = FigureHandle::from(handle.as_u32().wrapping_add(1));
    reg.current = handle;
    let figure_clone = {
        let state = get_state_for_query(&mut reg, handle);
        state.figure.clone()
    };
    let receiver = reg
        .figures
        .get(&handle)
        .and_then(|f| f.figure_receiver.clone());
    drop(reg);
    notify_with_figure(handle, &figure_clone, FigureEventKind::Created);
    (handle, receiver)
}

/// Publish a prepared app figure once, retaining its exact receiver across
/// host callbacks. Numeric aliases can never replace the prepared owner.
pub(crate) fn create_app_figure(
    initial: Figure,
    tag: String,
    language: AppFigureLanguage,
    check: impl FnOnce() -> BuiltinResult<()>,
) -> BuiltinResult<crate::execution::RootedValue> {
    #[cfg(any(test, feature = "app-ui"))]
    let runtime = crate::context::legacy::active();
    #[cfg(any(test, feature = "app-ui"))]
    let runtime = runtime.as_ref();
    #[cfg(not(any(test, feature = "app-ui")))]
    let runtime = None;
    publish_app_figure(initial, tag, language, None, runtime, "uifigure", check)
}

/// Publish a complete prepared Figure and return the requested live object.
fn publish_app_figure(
    initial: Figure,
    tag: String,
    language: AppFigureLanguage,
    axes_output: Option<usize>,
    runtime: Option<&crate::context::RuntimeContext>,
    builtin: &'static str,
    check: impl FnOnce() -> BuiltinResult<()>,
) -> BuiltinResult<crate::execution::RootedValue> {
    let (handle, (receiver, owner)) = reserve_figure(builtin)?;
    let mut retirement = callbacks::retire_revoked_values_on_exit(runtime);
    let axes = axes_output
        .map(|index| app_axes::issue_axes(handle, index, builtin).map(|issued| (index, issued)))
        .transpose()?;
    let (class, output_receiver) = match &axes {
        Some((_, (receiver, _))) => (runmat_types::standard::UI_AXES, receiver),
        None => (runmat_types::standard::FIGURE, &receiver),
    };
    // Do not allocate managed memory while holding the registry lock.
    let value = graphics_receiver::materialize_receiver_object(class, output_receiver.clone())
        .map_err(|error| plotting_error_with_source(builtin, error.to_string(), error))?;
    let rooted =
        crate::execution::RootedValue::new(value).map_err(|error| error.into_runtime_error())?;
    let mut state = FigureState::new_unowned(handle, Some((receiver.clone(), owner)), initial);
    state.control_owner = FigureState::active_control_owner();
    state.tag = tag;
    state.units = language.units;
    state.user_data = language
        .user_data
        .map(|value| callbacks::retain_value_in_context(runtime, value, builtin))
        .transpose()?;
    if let Some(callback) = language.theme_changed {
        callback.install(&mut state);
    }
    #[cfg(any(test, feature = "app-ui"))]
    if let Some(runtime) = runtime {
        retirement.arm();
        state.retain_app_figure_value(runtime, axes.is_none().then(|| rooted.value()), builtin)?;
    }
    if let Some((index, (output_receiver, axes_owner))) = axes {
        let retained =
            callbacks::retain_value_in_context(runtime, rooted.value().clone(), builtin)?;
        retirement.arm();
        state.active_axes = index;
        state.axes_receivers.insert(
            index,
            AxesReceiverEntry::with_value(output_receiver, axes_owner, retained),
        );
    }
    let figure = state.figure.clone();
    let scene = state.scene_lease.clone();
    {
        let mut reg = registry();
        check()?;
        insert_reserved_figure(&mut reg, handle, state, builtin)?;
        reg.current = handle;
    }
    notify_event(FigureEventView {
        handle,
        kind: FigureEventKind::Created,
        revision: Some(0),
        figure: Some(&figure),
        receiver: Some(&receiver),
        scene: Some(&scene),
    });
    #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
    if let Some(runtime) = runtime {
        figure_theme_callback::host::sync_theme_host_request(runtime, handle, builtin)?;
    }
    Ok(rooted)
}

fn reserve_figure(
    builtin: &'static str,
) -> BuiltinResult<(
    FigureHandle,
    (GraphicsReceiverRef, runmat_value::GraphicsReceiverOwner),
)> {
    let handle = {
        let mut reg = registry();
        let mut candidate = reg.next_handle;
        loop {
            let next = candidate.as_u32().checked_add(1).ok_or_else(|| {
                super::plotting_error(builtin, "figure identifier space exhausted")
            })?;
            if !reg.figures.contains_key(&candidate) {
                // Reserve this ID for fresh allocation without changing
                // current figure or placing incomplete state in the registry.
                reg.next_handle = FigureHandle(next);
                break candidate;
            }
            candidate = FigureHandle(next);
        }
    };
    let receiver =
        issue_figure_receiver(handle).map_err(|error| map_figure_error(builtin, error.into()))?;
    Ok((handle, receiver))
}

fn insert_reserved_figure(
    registry: &mut PlotRegistry,
    handle: FigureHandle,
    state: FigureState,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let Entry::Vacant(slot) = registry.figures.entry(handle) else {
        return Err(super::plotting_error(
            builtin,
            "figure route was selected before publication",
        ));
    };
    #[cfg(target_arch = "wasm32")]
    let state = {
        let mut state = state;
        invocation_retirement::claim(&mut state, handle);
        state
    };
    slot.insert(state);
    Ok(())
}

#[path = "state/provisional_figure.rs"]
mod provisional_figure;
pub(crate) use provisional_figure::create_selected_app_figure;
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub(crate) use provisional_figure::stage_fresh_native_plot;

pub fn current_figure_handle() -> FigureHandle {
    registry().current
}

pub fn current_figure_handle_if_exists() -> Option<FigureHandle> {
    let reg = registry();
    if reg.figures.contains_key(&reg.current) {
        Some(reg.current)
    } else {
        None
    }
}

/// Pin the ordinary Figure selected by an implicit native placement call.
/// A callback scene is exact authority; never fall back to the current
/// Figure if it has retired or belongs to an app Figure.
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub(crate) fn implicit_native_figure_receiver(
    callback: Option<&GraphicsSceneLease>,
) -> Option<GraphicsReceiverRef> {
    let reg = registry();
    let handle = callback.map_or(reg.current, |scene| FigureHandle::from(scene.figure()));
    let selected = reg.figures.get(&handle)?;
    if callback.is_some_and(|scene| !selected.scene_lease.shares_lease(scene)) {
        return None;
    }
    ordinary_figure_receiver(selected)
}

/// Resolve a RunMat figure coordinate once to the current ordinary Figure
/// issuance. The selected native host must independently own its open window.
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub(crate) fn native_figure_coordinate_receiver(
    handle: FigureHandle,
) -> Option<GraphicsReceiverRef> {
    let reg = registry();
    ordinary_figure_receiver(reg.figures.get(&handle)?)
}

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
fn ordinary_figure_receiver(state: &FigureState) -> Option<GraphicsReceiverRef> {
    if state.figure.kind() == FigureKind::Plot {
        state.figure_receiver.clone()
    } else {
        None
    }
}

pub fn select_current_figure_if_exists(handle: FigureHandle) -> Result<(), FigureError> {
    select_current_figure_if_exists_for_property(&PropertyMutationTarget::alias(), handle)
}

pub fn current_axes_state() -> FigureAxesState {
    current_axes_state_for_property(&PropertyMutationTarget::alias())
        .expect("compatibility alias can select its current axes")
}

/// Read the current synchronous mutation target without manufacturing the
/// default Figure before the setter runs.
pub(crate) fn current_axes_target_before_mutation() -> (FigureHandle, usize) {
    let reg = registry();
    let handle = reg.current;
    let axes_index = reg
        .figures
        .get(&handle)
        .map_or(0, |state| state.active_axes);
    (handle, axes_index)
}

pub fn axes_handle_exists(handle: FigureHandle, axes_index: usize) -> bool {
    let reg = registry();
    reg.figures
        .get(&handle)
        .map(|state| state.figure.axes_is_live(axes_index))
        .unwrap_or(false)
}

pub fn figure_handle_exists(handle: FigureHandle) -> bool {
    let reg = registry();
    reg.figures.contains_key(&handle) && !reg.foreign_figure(handle)
}

pub fn axes_metadata_snapshot(
    handle: FigureHandle,
    axes_index: usize,
) -> Result<runmat_plot::plots::AxesMetadata, FigureError> {
    axes_metadata_snapshot_for_property(&PropertyMutationTarget::alias(), handle, axes_index)
}

/// Read inherited layout from its current owner while keeping the axes' own
/// limits, styling and object identity. Serialized metadata retains the parent
/// link instead of copying a second layout authority.
pub(super) fn axes_metadata_for_read(
    figure: &Figure,
    index: usize,
) -> Option<runmat_plot::plots::AxesMetadata> {
    let (metadata, layout) = axes_read_metadata(figure, index)?;
    let inherited = !std::ptr::eq(metadata, layout);
    let mut metadata = metadata.clone();
    if inherited {
        metadata.position = layout.position;
        metadata.units.clone_from(&layout.units);
    }
    Some(metadata)
}

fn axes_read_metadata(
    figure: &Figure,
    index: usize,
) -> Option<(
    &runmat_plot::plots::AxesMetadata,
    &runmat_plot::plots::AxesMetadata,
)> {
    let meta = figure.axes_metadata(index)?;
    let layout = figure.axes_metadata(figure.axes_layout_owner(index)?)?;
    Some((meta, layout))
}

#[cfg(test)]
pub fn current_axes_handle_for_figure(handle: FigureHandle) -> Result<f64, FigureError> {
    current_axes_handle_for_figure_for_property(&PropertyMutationTarget::alias(), handle)
}

pub fn axes_handles_for_figure(handle: FigureHandle) -> Result<Vec<f64>, FigureError> {
    let mut reg = registry();
    get_state_for_query(&mut reg, handle);
    axes_handles_from_registry(&mut reg, handle)
}

fn axes_handles_from_registry(
    reg: &mut PlotRegistry,
    handle: FigureHandle,
) -> Result<Vec<f64>, FigureError> {
    let count = reg
        .figures
        .get(&handle)
        .map(FigureState::discoverable_axes_count)
        .ok_or(FigureError::InvalidHandle(handle.as_u32()))?;
    let mut handles = Vec::new();
    for index in 0..count {
        if reg
            .figures
            .get(&handle)
            .is_some_and(|state| state.figure.axes_is_live(index))
        {
            handles.push(graphics_receiver::publish_axes_alias_in_registry(
                reg, handle, index,
            )?);
        }
    }
    Ok(handles)
}

pub fn plot_child_handles_for_axes(handle: FigureHandle, axes_index: usize) -> Vec<f64> {
    axes_chart_children_in_registry(&registry(), handle, axes_index)
}

/// The chart objects an ordinary axes reports as `Children`: every registered
/// chart handle drawn in that axes, newest first, as MATLAB orders them.
/// Title, label and ruler text, legends and colorbars are axes properties or
/// figure children, not axes children. Chart identities are issued in
/// increasing order, so a descending id is reverse creation order. A handle
/// whose plot no longer lives in this axes is left out.
fn axes_chart_children_in_registry(
    reg: &PlotRegistry,
    handle: FigureHandle,
    axes_index: usize,
) -> Vec<f64> {
    let Some(state) = reg.figures.get(&handle) else {
        return Vec::new();
    };
    let plot_axes = state.figure.plot_axes_indices();
    let mut ids = reg
        .plot_children
        .iter()
        .filter_map(|(id, child)| {
            if matches!(
                child,
                PlotChildHandleState::ColorBar(_)
                    | PlotChildHandleState::BarBaseline(_)
                    | PlotChildHandleState::Decoration(_)
            ) || child.figure_axes() != (handle, axes_index)
            {
                return None;
            }
            if let Some(plot) = child.plot_index() {
                if plot_axes.get(plot) != Some(&axes_index)
                    || state
                        .figure
                        .axes_metadata(axes_index)
                        .is_some_and(|meta| !meta.plot_on_active_side(plot))
                {
                    return None;
                }
            }
            Some(*id)
        })
        .collect::<Vec<_>>();
    ids.sort_unstable_by(|left, right| right.cmp(left));
    ids.into_iter().map(|id| id as f64).collect()
}

pub fn select_axes_for_figure(handle: FigureHandle, axes_index: usize) -> Result<(), FigureError> {
    select_axes_for_figure_for_property(&PropertyMutationTarget::alias(), handle, axes_index)
}

pub fn create_axes_for_figure(
    target: Option<FigureHandle>,
) -> Result<(FigureHandle, usize), FigureError> {
    create_axes_for_figure_for_property(&PropertyMutationTarget::alias(), target)
        .map(|(figure, index, _)| (figure, index))
}

pub(crate) fn create_axes_for_figure_for_property(
    property: &PropertyMutationTarget,
    target: Option<FigureHandle>,
) -> Result<(FigureHandle, usize, f64), FigureError> {
    let mut reg = property
        .registry(target.map_or(PropertyLocation::CurrentFigure, PropertyLocation::Figure))?;
    let handle = target.unwrap_or(reg.current);
    let existed = reg.figures.contains_key(&handle);
    let (axes_index, figure_clone) = {
        let state = get_state_mut(&mut reg, handle);
        let count = axes_count(state);
        let axes_index = if state.figure.kind() == FigureKind::Ui {
            // Preserve existing indices and their leases. The first child
            // takes the empty app layout slot instead of creating a second.
            (0..count)
                .find(|index| !state.figure.axes_is_live(*index))
                .unwrap_or(count)
        } else if state.has_unclaimed_viewport() {
            // A new scene reserves one viewport for implicit plotting. The
            // first explicit axes can claim it until a receiver is issued.
            0
        } else {
            count
        };
        state.figure.ensure_axes(axes_index);
        state.figure.set_active_axes_index(axes_index);
        state.active_axes = axes_index;
        state.reset_cycle(axes_index);
        state.revision = state.revision.wrapping_add(1);
        (axes_index, state.figure.clone())
    };
    let alias = graphics_receiver::publish_axes_alias_in_registry(&mut reg, handle, axes_index)?;
    reg.current = handle;
    drop(reg);
    property.notify(
        handle,
        &figure_clone,
        if existed {
            FigureEventKind::Updated
        } else {
            FigureEventKind::Created
        },
    )?;
    Ok((handle, axes_index, alias))
}

fn with_axes_target_mut<R>(
    handle: FigureHandle,
    axes_index: usize,
    f: impl FnOnce(&mut FigureState) -> R,
) -> Result<(R, Figure), FigureError> {
    with_axes_target_mut_for_property(&PropertyMutationTarget::alias(), handle, axes_index, f)
}

fn with_figure_mut<R>(
    handle: impl Into<FigureTarget>,
    f: impl FnOnce(&mut FigureState) -> R,
) -> Result<(R, Figure), FigureError> {
    with_figure_mut_for_property(&PropertyMutationTarget::alias(), handle, f)
}

pub fn current_hold_enabled() -> bool {
    let mut reg = registry();
    let handle = reg.current;
    // Ensure a default figure exists even if nothing has rendered yet (common on wasm/web).
    let state = get_state_for_query(&mut reg, handle);
    state.hold()
}

/// Reset hold state for all figures/axes.
///
/// In the IDE, we want re-running code to behave like a fresh plotting run unless the code
/// explicitly enables `hold on` again. Without this, a prior `hold on` will cause subsequent
/// runs to keep appending to the same axes (surprising for typical "Run" workflows).
pub fn reset_hold_state_for_run() {
    let mut reg = registry();
    let held: Vec<_> = reg
        .figures
        .iter()
        .filter(|(handle, _)| !reg.foreign_figure(**handle))
        .flat_map(|(&handle, state)| {
            (0..state.figure.axes_count()).filter_map(move |index| {
                (state.axes_next_plot(index) == Some(AxesNextPlot::Add)).then_some((handle, index))
            })
        })
        .collect();
    for (handle, index) in held {
        get_state_mut(&mut reg, handle).set_hold_for_axes(index, false);
    }
}

/// Resolve every target before invoking any deletion callback. A callback
/// can retire a later target and reuse its number, so keep the exact leases.
pub(crate) fn session_close_targets(
    runtime: Option<&crate::context::RuntimeContext>,
    action: super::op_common::figure_actions::CloseAction,
) -> BuiltinResult<Vec<GraphicsReceiverRef>> {
    use super::op_common::figure_actions::{CloseAction, CloseTarget};
    // A host can call the dispatcher outside a session and supply a
    // runtime solely for callback retirement. In that case its unscoped
    // figures remain accessible. Never grant access to another session.
    let active = crate::context::legacy::active_local_identity();
    let owner = runtime.map(|r| r.local_identity()).or(active);
    let reg = registry();
    let resolve = |handle: FigureHandle| {
        reg.figures
            .get(&handle)
            .filter(|state| {
                state.session_owner == owner || (active.is_none() && state.session_owner.is_none())
            })
            .and_then(|state| state.figure_receiver.clone())
    };
    match action {
        CloseAction::Current => {
            let handle = owner
                .and_then(|id| reg.session_current.get(&id).copied())
                .unwrap_or(reg.current);
            Ok(resolve(handle).into_iter().collect())
        }
        CloseAction::All => Ok(reg.figures.keys().copied().filter_map(resolve).collect()),
        CloseAction::Handles(handles) => {
            let mut targets = std::collections::BTreeMap::new();
            for target in handles {
                let handle = target.handle();
                let invalid =
                    || map_figure_error("close", FigureError::InvalidHandle(handle.as_u32()));
                let receiver = resolve(handle).ok_or_else(invalid)?;
                if let CloseTarget::Receiver(selection) = target {
                    if !receiver.shares_lease(selection.receiver()) {
                        return Err(invalid());
                    }
                }
                targets.insert(handle.as_u32(), receiver);
            }
            Ok(targets.into_values().collect())
        }
    }
}

pub fn figure_handles() -> Vec<FigureHandle> {
    let reg = registry();
    reg.figures
        .keys()
        .copied()
        .filter(|h| !reg.foreign_figure(*h))
        .collect()
}

/// Capture leases under the registry lock. Reusing a figure number after
/// this read must never redirect the result to a different figure.
pub(crate) fn root_figure_receivers(
    current_only: bool,
    builtin: &'static str,
) -> BuiltinResult<Vec<GraphicsReceiverRef>> {
    let in_callback =
        crate::context::legacy::active().is_some_and(|r| r.graphics_callback_mutation().is_some());
    let reg = registry();
    let mut entries: Vec<_> = reg
        .figures
        .iter()
        .filter(|(handle, _)| {
            !reg.foreign_figure(**handle) && (!current_only || **handle == reg.current)
        })
        .filter(|(_, state)| {
            super::style::GraphicsHandleVisibility::parse(state.figure.handle_visibility)
                .is_some_and(|v| v.discoverable(in_callback, reg.root_show_hidden_handles))
        })
        .collect();
    entries.sort_by_key(|(handle, _)| handle.as_u32());
    entries
        .into_iter()
        .map(|(_, state)| {
            state
                .figure_receiver
                .clone()
                .ok_or_else(|| super::plotting_error(builtin, "missing figure identity"))
        })
        .collect()
}

pub(crate) fn figure_objects(
    receivers: Vec<GraphicsReceiverRef>,
    column: bool,
    runtime: Option<&crate::context::RuntimeContext>,
    builtin: &'static str,
) -> BuiltinResult<runmat_value::Value> {
    use runmat_value::{ObjectArray, Value};
    let len = receivers.len();
    let mut values = Vec::with_capacity(len);
    for receiver in receivers {
        values.push(retain_figure_object(receiver, runtime, builtin)?);
    }
    if len == 1 {
        return Ok(values.pop().expect("one figure"));
    }
    let shape = if column { vec![len, 1] } else { vec![1, len] };
    ObjectArray::new(runmat_types::standard::FIGURE.display_name(), values, shape)
        .map(Value::ObjectArray)
        .map_err(|msg| super::plotting_error(builtin, msg))
}

pub fn root_figure_handles() -> Vec<FigureHandle> {
    let mut handles = figure_handles();
    handles.sort_by_key(|handle| handle.as_u32());
    handles
}

pub fn root_default_properties() -> Vec<(String, RootPropertyValue)> {
    let reg = registry();
    let mut properties: Vec<_> = reg
        .root_defaults
        .iter()
        .map(|(key, entry)| (key.clone(), entry.display_name.clone(), entry.value.clone()))
        .collect();
    properties.sort_by(|(left, _, _), (right, _, _)| left.cmp(right));
    properties
        .into_iter()
        .map(|(_, display_name, value)| (display_name, value))
        .collect()
}

pub fn root_default_property(name: &str) -> Option<RootPropertyValue> {
    registry()
        .root_defaults
        .get(name)
        .map(|entry| entry.value.clone())
}

pub fn set_root_default_property(name: String, display_name: String, value: RootPropertyValue) {
    registry().root_defaults.insert(
        name,
        RootPropertyEntry {
            display_name,
            value,
        },
    );
}

pub fn root_units() -> String {
    registry().root_units.clone()
}

pub fn set_root_units(units: String) {
    registry().root_units = units;
}

pub fn root_show_hidden_handles() -> bool {
    registry().root_show_hidden_handles
}

pub fn set_root_show_hidden_handles(enabled: bool) {
    registry().root_show_hidden_handles = enabled;
}

pub fn clone_figure(handle: FigureHandle) -> Option<Figure> {
    let reg = registry();
    reg.figures
        .get(&handle)
        .map(|state| state.figure.owned_clone())
}

pub fn figure_has_sg_title(handle: FigureHandle) -> bool {
    let reg = registry();
    reg.figures
        .get(&handle)
        .map(|state| state.figure.sg_title.is_some())
        .unwrap_or(false)
}

pub fn import_figure(figure: Figure) -> FigureHandle {
    let runtime = crate::context::legacy::active();
    let mut retirement = callbacks::retire_revoked_values_on_exit(runtime.as_ref());
    let mut reg = registry();
    let handle = reg.unused_handle(reg.next_handle);
    reg.next_handle = FigureHandle::from(handle.as_u32().wrapping_add(1));
    reg.current = handle;
    let state = FigureState::with_figure(handle, figure);
    let figure_clone = state.figure.clone();
    let displaced = reg.figures.insert(handle, state);
    if let Some(previous) = &displaced {
        retirement.arm();
        graphics_receiver::forget_axes_aliases(&mut reg, previous);
        purge_plot_children_for_figure(&mut reg, handle);
    }
    drop(reg);
    drop(displaced);
    notify_with_figure(handle, &figure_clone, FigureEventKind::Created);
    handle
}

pub fn clear_figure(target: Option<FigureHandle>) -> Result<FigureHandle, FigureError> {
    let runtime = crate::context::legacy::active();
    let mut retirement = callbacks::retire_revoked_values_on_exit(runtime.as_ref());
    let mut reg = registry();
    let handle = target.unwrap_or(reg.current);
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        runmat_surface_host
    ))]
    let before = reg
        .figures
        .get(&handle)
        .and_then(|state| receiver_wait::FigurePropertyWaitSnapshot::capture(handle, state));
    let retired = {
        let state = reg
            .figures
            .get_mut(&handle)
            .ok_or(FigureError::InvalidHandle(handle.as_u32()))?;
        // Clearing replaces the contents and their scene lease. The figure
        // object stays live while child receivers and old scene pins retire.
        // clf removes the figure's children; figure properties (Name,
        // NumberTitle, Visible, Position, Color, Tag) are kept, as in MATLAB,
        // where only clf('reset') restores them.
        // https://www.mathworks.com/help/releases/R2026a/matlab/ref/clf.html
        let mut blank = FigureState::blank(state.figure.kind());
        blank.name = state.figure.name.clone();
        blank.number_title = state.figure.number_title;
        blank.visible = state.figure.visible;
        blank.position = state.figure.position;
        blank.background_color = state.figure.background_color;
        let mut successor = FigureState::new_unowned(handle, state.take_figure_receiver(), blank);
        successor.tag = std::mem::take(&mut state.tag);
        successor.figure_value = state.figure_value.take();
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        {
            successor.observed_native_position = state.observed_native_position;
        }
        successor.figure_app_data = std::mem::take(&mut state.figure_app_data);
        successor.user_data = state.user_data.take();
        successor.units = state.units;
        successor.control_owner = state.control_owner;
        successor.session_owner = state.session_owner;
        #[cfg(target_arch = "wasm32")]
        {
            // Clearing a figure preserves its existing lifecycle owner. It
            // must not claim another session's figure for the active worker.
            successor.invocation_owner = state.invocation_owner.take();
        }
        state.retire_app_control_receivers();
        std::mem::replace(state, successor)
    };
    graphics_receiver::forget_axes_aliases(&mut reg, &retired);
    purge_link_axes_for_figure(&mut reg, handle);
    purge_plot_children_for_figure(&mut reg, handle);
    let current = reg.figures.get(&handle).expect("figure exists");
    let figure_clone = current.figure.clone();
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        runmat_surface_host
    ))]
    let waiters = receiver_wait::latch_figure_property_commit(handle, current, before);
    drop(reg);
    retirement.arm();
    drop(retired);
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        runmat_surface_host
    ))]
    receiver_wait::wake_figure_property_waiters(waiters);
    notify_with_figure(handle, &figure_clone, FigureEventKind::Cleared);
    Ok(handle)
}

pub fn close_figure(target: Option<FigureHandle>) -> Result<FigureHandle, FigureError> {
    close_figure_selected(target, |_| true)
}

/// The exact receiver of every open Figure, by number.
pub fn figure_receivers() -> Vec<(FigureHandle, GraphicsReceiverRef)> {
    let reg = registry();
    reg.figures
        .iter()
        .filter_map(|(handle, state)| {
            state
                .figure_receiver
                .clone()
                .map(|receiver| (*handle, receiver))
        })
        .collect()
}

/// Close a Figure that a finished request left behind, by its exact
/// receiver. A Figure that keeps running stays open: an app (uifigure)
/// Figure, a Figure that hosts app controls, menus or tables (the objects
/// that carry callbacks), and a Figure that a web surface presents.
/// Returns true when the Figure closed.
pub fn close_unretained_figure(receiver: &GraphicsReceiverRef) -> bool {
    let GraphicsReceiverKind::Figure { figure } = receiver.kind() else {
        return false;
    };
    if super::web::figure_bound_to_surface(figure, receiver) {
        return false;
    }
    close_figure_selected(Some(FigureHandle::from(figure)), |state| {
        state
            .figure_receiver
            .as_ref()
            .is_some_and(|current| current.shares_lease(receiver))
            && !state.keeps_running()
    })
    .is_ok()
}

pub(crate) fn close_figure_receiver(
    builtin: &'static str,
    receiver: &GraphicsReceiverRef,
) -> BuiltinResult<FigureHandle> {
    close_figure_receiver_with_notice(builtin, receiver, true)
}

fn close_figure_receiver_with_notice(
    builtin: &'static str,
    receiver: &GraphicsReceiverRef,
    notify_closed: bool,
) -> BuiltinResult<FigureHandle> {
    let GraphicsReceiverKind::Figure { figure } = receiver.kind() else {
        return Err(map_figure_error(
            builtin,
            FigureError::InvalidPlotObjectHandle,
        ));
    };
    close_figure_selected_with_notice(
        Some(FigureHandle::from(figure)),
        |state| {
            state
                .figure_receiver
                .as_ref()
                .is_some_and(|current| current.shares_lease(receiver))
        },
        notify_closed,
    )
    .map_err(|error| map_figure_error(builtin, error))
}

fn close_figure_selected(
    target: Option<FigureHandle>,
    accepts: impl FnOnce(&FigureState) -> bool,
) -> Result<FigureHandle, FigureError> {
    close_figure_selected_with_notice(target, accepts, true)
}

fn close_figure_selected_with_notice(
    target: Option<FigureHandle>,
    accepts: impl FnOnce(&FigureState) -> bool,
    notify_closed: bool,
) -> Result<FigureHandle, FigureError> {
    let runtime = crate::context::legacy::active();
    let mut retirement = callbacks::retire_revoked_values_on_exit(runtime.as_ref());
    let mut reg = registry();
    let handle = target.unwrap_or(reg.current);
    if !reg.figures.get(&handle).is_some_and(accepts) {
        return Err(FigureError::InvalidHandle(handle.as_u32()));
    }
    let mut existed = reg
        .figures
        .remove(&handle)
        .ok_or(FigureError::InvalidHandle(handle.as_u32()))?;
    // Establish retirement inside the same registry mutation that removes
    // the live route, before any host callbacks or replacement can observe it.
    drop(existed.figure_receiver_owner.take());
    graphics_receiver::forget_axes_aliases(&mut reg, &existed);
    existed.retire_app_control_receivers();
    let retired_receiver = existed.figure_receiver.as_ref().filter(|_| notify_closed);
    if let Some((scope, receiver)) = runtime
        .as_ref()
        .and_then(|runtime| runtime.graphics_callback_mutation())
        .zip(retired_receiver)
    {
        scope.record_figure_retirement(receiver, &existed.scene_lease);
    }
    purge_link_axes_for_figure(&mut reg, handle);
    purge_plot_children_for_figure(&mut reg, handle);
    retirement.arm();

    let was_selected = existed
        .session_owner
        .is_some_and(|id| reg.session_current.get(&id) == Some(&handle));
    if reg.current == handle || was_selected {
        let next = reg
            .figures
            .iter()
            .find(|(_, state)| state.session_owner == existed.session_owner)
            .map(|(&h, _)| h);
        if let Some(id) = existed.session_owner.filter(|_| was_selected) {
            if let Some(h) = next {
                reg.session_current.insert(id, h);
            } else {
                reg.session_current.remove(&id);
            }
        }
        if reg.current == handle {
            if let Some(next_handle) = next {
                reg.current = next_handle;
            } else {
                // Never redirect subsequent implicit plots to a different session.
                let default = reg.unused_handle(FigureHandle::default());
                reg.current = default;
                if reg.figures.is_empty() {
                    reg.next_handle = default.next();
                }
            }
        }
    }

    drop(reg);
    // A provisional creation retires its captured host explicitly.
    #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
    if let Some(receiver) = retired_receiver {
        crate::context::retire_selected_scene(receiver);
    }
    drop(existed);
    notify_figure_retired(handle, notify_closed);
    Ok(handle)
}

/// Axes state a plotting builtin sets as it draws. Plotting builtins leave the title and labels
/// empty, as in MATLAB: a replacing plot clears them and a held plot keeps the user's.
#[derive(Clone, Default)]
pub struct PlotRenderOptions<'a> {
    pub title: &'a str,
    pub x_label: &'a str,
    pub y_label: &'a str,
    pub grid: Option<bool>,
    pub axis_equal: Option<bool>,
}

pub enum HoldMode {
    On,
    Off,
    Toggle,
}

impl HoldMode {
    fn apply(self, current: bool) -> bool {
        match self {
            Self::On => true,
            Self::Off => false,
            Self::Toggle => !current,
        }
    }
}

pub fn set_hold(mode: HoldMode) -> bool {
    let mut reg = registry();
    let handle = reg.current;
    let state = get_state_mut(&mut reg, handle);
    let new_value = mode.apply(state.hold());
    state.set_hold(new_value);
    new_value
}

pub(crate) fn hold_for_axes_target(target: &ResolvedAxesTarget) -> Result<bool, FigureError> {
    let (handle, index) = target.coordinates();
    let mut registry = target
        .authority()
        .registry(PropertyLocation::Axes(handle, index))?;
    let state = existing_axes_state_mut(&mut registry, handle, index)?;
    Ok(state.axes_next_plot(index) == Some(AxesNextPlot::Add))
}

pub(crate) fn select_y_side_for_target(
    target: &ResolvedAxesTarget,
    right: bool,
) -> Result<(), FigureError> {
    let (handle, index) = target.coordinates();
    let authority = target.authority();
    let figure = {
        let mut reg = authority.registry(PropertyLocation::Axes(handle, index))?;
        let state = existing_axes_state_mut(&mut reg, handle, index)?;
        if !state.figure.select_y_side(index, right) {
            return Err(FigureError::InvalidAxesHandle);
        }
        state.revision = state.revision.wrapping_add(1);
        state.figure.owned_clone()
    };
    authority.notify(handle, &figure, FigureEventKind::Updated)
}

pub(crate) fn set_hold_for_axes_target(
    target: &ResolvedAxesTarget,
    mode: HoldMode,
) -> Result<(), FigureError> {
    let (handle, index) = target.coordinates();
    let authority = target.authority();
    let figure = {
        let mut registry = authority.registry(PropertyLocation::Axes(handle, index))?;
        let state = existing_axes_state_mut(&mut registry, handle, index)?;
        let enabled = mode.apply(state.axes_next_plot(index) == Some(AxesNextPlot::Add));
        state.set_hold_for_axes(index, enabled);
        state.revision = state.revision.wrapping_add(1);
        state.figure.owned_clone()
    };
    authority.notify(handle, &figure, FigureEventKind::Updated)
}

pub fn configure_subplot(rows: usize, cols: usize, index: usize) -> Result<(), FigureError> {
    configure_subplot_for_property(&PropertyMutationTarget::alias(), rows, cols, index)
}

pub fn prepare_plotyy_axes() -> Result<(FigureHandle, usize, usize, f64, f64), FigureError> {
    let runtime = crate::context::legacy::active();
    let mut retirement = callbacks::retire_revoked_values_on_exit(runtime.as_ref());
    let mut reg = registry();
    let handle = reg.current;
    let (left_axes, right_axes) = {
        let state = get_state_mut(&mut reg, handle);
        let left_axes = state.active_axes;
        let right_axes = state.figure.ensure_overlay_axes(left_axes);
        (left_axes, right_axes)
    };
    retirement.arm();
    clear_axes::clear_registered_axes(&mut reg, handle, &[left_axes, right_axes]);
    decoration::retire_decoration(&mut reg, handle, right_axes, PlotObjectKind::Legend);
    {
        let state = get_state_mut(&mut reg, handle);
        state.figure.set_axes_kind(left_axes, AxesKind::Cartesian);
        state.figure.set_axes_kind(right_axes, AxesKind::Cartesian);
        state.figure.set_axes_limits(left_axes, None, None);
        state.figure.set_axes_limits(right_axes, None, None);
        state.figure.set_axes_z_limits(left_axes, None);
        state.figure.set_axes_z_limits(right_axes, None);
        state.figure.set_axes_y_axis_location(left_axes, "left");
        state.figure.set_axes_y_axis_location(right_axes, "right");
        state.figure.set_axes_grid_enabled(right_axes, false);
        state.figure.set_axes_minor_grid_enabled(right_axes, false);
        state.figure.set_axes_legend_enabled(right_axes, false);
        state.reset_cycle(left_axes);
        state.reset_cycle(right_axes);
        state.active_axes = left_axes;
        state.figure.set_active_axes_index(left_axes);
    }
    Ok((
        handle,
        left_axes,
        right_axes,
        graphics_receiver::publish_axes_alias_in_registry(&mut reg, handle, left_axes)?,
        graphics_receiver::publish_axes_alias_in_registry(&mut reg, handle, right_axes)?,
    ))
}

pub fn render_active_plot<F>(
    builtin: &'static str,
    opts: PlotRenderOptions<'_>,
    apply: F,
) -> BuiltinResult<String>
where
    F: FnOnce(&mut Figure, usize) -> BuiltinResult<()>,
{
    plot_transaction::render_for_property(
        &PropertyMutationTarget::alias(),
        None,
        None,
        false,
        builtin,
        opts,
        apply,
    )
}

pub fn append_active_plot<F>(
    builtin: &'static str,
    opts: PlotRenderOptions<'_>,
    apply: F,
) -> BuiltinResult<String>
where
    F: FnOnce(&mut Figure, usize) -> BuiltinResult<()>,
{
    plot_transaction::render_for_property(
        &PropertyMutationTarget::alias(),
        None,
        None,
        true,
        builtin,
        opts,
        apply,
    )
}

pub fn present_figure_update(
    builtin: &'static str,
    handle: FigureHandle,
    figure_clone: Figure,
) -> BuiltinResult<String> {
    present_figure_update_with_options(
        builtin,
        handle,
        figure_clone,
        interactive_rendering_disabled(),
        host_managed_rendering_enabled(),
    )
}

fn present_figure_update_with_options(
    builtin: &'static str,
    handle: FigureHandle,
    figure_clone: Figure,
    rendering_disabled: bool,
    host_managed_rendering: bool,
) -> BuiltinResult<String> {
    present_figure_update_with_staging(
        builtin,
        handle,
        figure_clone,
        rendering_disabled,
        host_managed_rendering,
        true,
    )
}

fn present_figure_update_with_staging(
    builtin: &'static str,
    handle: FigureHandle,
    figure_clone: Figure,
    rendering_disabled: bool,
    host_managed_rendering: bool,
    _allow_legacy_stage: bool,
) -> BuiltinResult<String> {
    let updated = || format!("Figure {} updated", handle.as_u32());
    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    if _allow_legacy_stage && !rendering_disabled {
        if let Some(receiver) = figure_graphics_receiver(handle).map_err(|source| {
            super::plotting_error_with_source(builtin, "figure receiver unavailable", source)
        })? {
            if crate::context::stage_selected_scene(receiver)?
                == crate::context::GraphicsSceneStaging::DeferredToFlush
            {
                return Ok(updated());
            }
        }
    }
    if !figure_clone.visible {
        #[cfg(all(feature = "gui", not(runmat_surface_host)))]
        {
            if !rendering_disabled && !host_managed_rendering {
                let rendered = render_figure(handle, figure_clone)
                    .map_err(|flow| map_control_flow_with_builtin(flow, builtin))?;
                return Ok(format!("{}: {rendered}", updated()));
            }
        }
        return Ok(updated());
    }

    if rendering_disabled {
        if host_managed_rendering {
            return Ok(updated());
        }
        return Err(super::plotting_error_with_source(
            builtin,
            ERR_PLOTTING_UNAVAILABLE,
            runmat_plot::PlotPresentationError::Unavailable(ERR_PLOTTING_UNAVAILABLE),
        ));
    }

    if host_managed_rendering {
        return Ok(updated());
    }

    // On Web/WASM we deliberately decouple "mutate figure state" from "present pixels".
    // The host coalesces figure events and presents on a frame cadence, and `drawnow()` /
    // `pause()` provide explicit "flush" boundaries for scripts.
    #[cfg(runmat_surface_host)]
    {
        let _ = figure_clone;
        Ok(updated())
    }

    #[cfg(not(runmat_surface_host))]
    {
        let rendered = render_figure(handle, figure_clone)
            .map_err(|flow| map_control_flow_with_builtin(flow, builtin))?;
        Ok(format!("{}: {rendered}", updated()))
    }
}

/// Monotonic revision counter that increments on each successful mutation of the figure.
/// Used by web surface presentation logic to avoid redundant `render_figure` calls when
/// a surface is already up-to-date for a handle.
pub fn current_figure_revision(handle: FigureHandle) -> Option<u64> {
    let reg = registry();
    reg.figures.get(&handle).map(|state| state.revision)
}

fn interactive_rendering_disabled() -> bool {
    std::env::var_os("RUNMAT_DISABLE_INTERACTIVE_PLOTS").is_some()
}

fn host_managed_rendering_enabled() -> bool {
    std::env::var_os("RUNMAT_HOST_MANAGED_PLOTS").is_some()
}

#[cfg(test)]
pub(crate) fn disable_rendering_for_tests() {
    // Web figures are presented by their host, without a process environment.
    #[cfg(not(target_arch = "wasm32"))]
    set_plot_test_env_vars();
}

pub fn set_line_style_order_for_axes(axes_index: usize, order: &[LineStyle]) {
    if with_active_style_cycle(axes_index, |cycle| cycle.set_order(order)).is_some() {
        return;
    }
    let mut reg = registry();
    let handle = reg.current;
    let state = get_state_for_future_plot_style(&mut reg, handle);
    state.cycle_for_axes_mut(axes_index).set_order(order);
}

pub fn next_line_style_for_axes(axes_index: usize) -> LineStyle {
    if let Some(style) = with_active_style_cycle(axes_index, |cycle| cycle.next()) {
        return style;
    }
    let mut reg = registry();
    let handle = reg.current;
    let state = get_state_for_future_plot_style(&mut reg, handle);
    state.cycle_for_axes_mut(axes_index).next()
}

pub fn line_color_for_series_index(series_index: usize) -> Vec4 {
    let theme = current_plot_theme_config().build_theme();
    theme.get_data_color(series_index)
}

pub fn line_color_for_axes_series_index(axes_index: usize, series_index: usize) -> Vec4 {
    if let Some(color) = with_active_color_cycle(axes_index, |cycle| cycle.color_at(series_index)) {
        return color;
    }
    let mut reg = registry();
    let handle = reg.current;
    let state = get_state_for_future_plot_style(&mut reg, handle);
    state
        .color_cycle_for_axes_mut(axes_index)
        .color_at(series_index)
}

pub fn line_color_for_target_axes_series_index(
    handle: FigureHandle,
    axes_index: usize,
    series_index: usize,
) -> Vec4 {
    let mut reg = registry();
    let state = get_state_for_future_plot_style(&mut reg, handle);
    state
        .color_cycle_for_axes_mut(axes_index)
        .color_at(series_index)
}

pub fn next_line_color_for_axes(axes_index: usize) -> Vec4 {
    if let Some(color) = with_active_color_cycle(axes_index, |cycle| cycle.next()) {
        return color;
    }
    let mut reg = registry();
    let handle = reg.current;
    let state = get_state_for_future_plot_style(&mut reg, handle);
    state.color_cycle_for_axes_mut(axes_index).next()
}

/// After a plot that replaced the axes' contents, continue the color order
/// past the `series_count` series it drew, so a later `hold on` plot takes the
/// next color instead of repeating the first one.
pub fn continue_line_color_cycle_after(axes_index: usize, series_count: usize) {
    if with_active_color_cycle(axes_index, |cycle| cycle.cursor = series_count).is_some() {
        return;
    }
    let mut reg = registry();
    let handle = reg.current;
    let state = get_state_mut(&mut reg, handle);
    state.color_cycle_for_axes_mut(axes_index).cursor = series_count;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::plotting::tests::ensure_plot_test_env;

    #[test]
    fn axes_property_metadata_reads_current_layout_without_replacing_local_limits() {
        let mut figure = Figure::new();
        let overlay = figure.ensure_overlay_axes(0);
        figure.set_axes_limits(overlay, Some((2., 5.)), None);
        figure
            .set_axes_grid_cell(0, runmat_plot::plots::AxesGridCell::single(1, 2, 1))
            .unwrap();
        let inherited = axes_metadata_for_read(&figure, overlay).unwrap();
        assert_eq!(inherited.position, [0.5, 0.0, 0.5, 1.0]);
        assert_eq!(inherited.units, "normalized");
        assert_eq!(inherited.x_limits, Some((2., 5.)));
        figure.set_axes_position(overlay, [10., 20., 100., 200.]);
        figure.set_axes_units(overlay, "pixels");
        figure.set_axes_position(0, [0.1, 0.2, 0.3, 0.4]);
        let explicit = axes_metadata_for_read(&figure, overlay).unwrap();
        assert_eq!(explicit.position, [10., 20., 100., 200.]);
        assert_eq!(explicit.units, "pixels");
        figure.retire_axes(overlay);
        assert!(axes_metadata_for_read(&figure, overlay).is_none());
    }

    #[cfg(test)]
    pub(crate) fn reset_for_tests() {
        let mut reg = registry();
        reg.plot_children.clear();
        reg.session_current.clear();
        let retired = std::mem::take(&mut reg.figures);
        reg.current = FigureHandle::default();
        reg.next_handle = FigureHandle::default().next();
        drop(reg);
        drop(retired);
    }

    #[test]
    fn closing_last_figure_leaves_no_visible_figures() {
        let _guard = lock_plot_test_registry();
        ensure_plot_test_env();
        reset_for_tests();

        let handle = new_figure_handle();
        assert_eq!(figure_handles(), vec![handle]);

        close_figure(Some(handle)).expect("close figure");

        assert!(
            figure_handles().is_empty(),
            "closing the last figure should not recreate a default visible figure"
        );
    }

    #[test]
    fn hidden_figure_update_does_not_require_interactive_renderer() {
        let _guard = lock_plot_test_registry();
        ensure_plot_test_env();
        reset_for_tests();

        let handle = new_figure_handle();
        let mut figure = clone_figure(handle).expect("figure exists");
        figure.set_visible(false);

        let result = present_figure_update_with_options("plot", handle, figure, true, false)
            .expect("hidden figure should not try to present");
        assert_eq!(result, format!("Figure {} updated", handle.as_u32()));
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn unavailable_presentation_is_typed_after_one_successful_plot_mutation() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let guard = lock_plot_test_registry();
        let _unmanaged = guard.disable_host_managed_plot_env();
        reset_for_tests();
        let handle = new_figure_handle();
        let before = current_figure_revision(handle).unwrap();
        let applied = AtomicUsize::new(0);
        let error = render_active_plot("plot", PlotRenderOptions::default(), |figure, axes| {
            applied.fetch_add(1, Ordering::SeqCst);
            figure.set_axes_title(axes, "retained after unavailable presentation");
            Ok(())
        })
        .expect_err("disabled interactive presentation must report its cause");
        assert_eq!(applied.load(Ordering::SeqCst), 1);
        assert_eq!(
            current_figure_revision(handle),
            Some(before.wrapping_add(1))
        );
        assert_eq!(
            presentation_failure_kind(&error),
            Some(runmat_plot::PresentationFailureKind::Unavailable)
        );
        assert_eq!(error.message(), ERR_PLOTTING_UNAVAILABLE);

        let spoofed = render_active_plot("plot", PlotRenderOptions::default(), |_figure, _axes| {
            Err(crate::build_runtime_error(
                "data conversion failed: plotting is unavailable on non-main thread",
            )
            .build())
        })
        .expect_err("operational data error must not be classified as presentation");
        assert_eq!(presentation_failure_kind(&spoofed), None);
        assert_eq!(applied.load(Ordering::SeqCst), 1);
        assert_eq!(
            current_figure_revision(handle),
            Some(before.wrapping_add(1))
        );
    }

    #[cfg(all(feature = "gui", not(runmat_surface_host)))]
    #[test]
    fn hidden_figure_update_uses_native_close_path_when_rendering_available() {
        let _guard = lock_plot_test_registry();
        ensure_plot_test_env();
        reset_for_tests();

        let handle = new_figure_handle();
        let mut figure = clone_figure(handle).expect("figure exists");
        figure.set_visible(false);

        let result = present_figure_update_with_options("plot", handle, figure, false, false)
            .expect("hidden figure should request native close");
        assert_eq!(
            result,
            format!(
                "Figure {} updated: Figure {} is hidden",
                handle.as_u32(),
                handle.as_u32()
            )
        );
    }

    #[test]
    fn hidden_figure_update_does_not_render_when_host_managed() {
        let _guard = lock_plot_test_registry();
        ensure_plot_test_env();
        reset_for_tests();

        let handle = new_figure_handle();
        let mut figure = clone_figure(handle).expect("figure exists");
        figure.set_visible(false);

        let result = present_figure_update_with_options("plot", handle, figure, false, true)
            .expect("hidden host-managed figure should not render directly");
        assert_eq!(result, format!("Figure {} updated", handle.as_u32()));
    }

    #[test]
    fn toggle_minor_grid_uses_effective_inherited_state() {
        let _guard = lock_plot_test_registry();
        ensure_plot_test_env();
        reset_for_tests();

        let handle = new_figure_handle();
        {
            let mut reg = registry();
            let state = get_state_mut(&mut reg, handle);
            state.figure.minor_grid_enabled = true;
            assert!(state.figure.minor_grid_enabled_for_axes(state.active_axes));
            assert!(
                !state
                    .figure
                    .axes_metadata(state.active_axes)
                    .expect("active axes metadata")
                    .minor_grid_explicit
            );
        }

        assert!(!toggle_minor_grid());

        let figure = clone_figure(handle).expect("figure exists");
        assert!(!figure.minor_grid_enabled_for_axes(0));
        let meta = figure.axes_metadata(0).expect("active axes metadata");
        assert!(meta.minor_grid_explicit);
        assert!(!meta.minor_grid_enabled);
    }
}
