//! RunMat-styled controls in the common native/browser overlay.

use crate::plots::app_control::{
    direct_tabs, grid_children_in_paint_order, AppControlFrame, AppControlKind, AppFontWeight,
    AppTextAlignment, AppVerticalAlignment, TabLocation, MAX_APP_CONTROLS_PER_FIGURE,
};
#[cfg(test)]
use crate::plots::app_geometry::SecondaryTarget;
use crate::plots::app_geometry::{AppControlGeometry, AppFrameGeometry, AppGeometryAttempt};
use crate::plots::app_grid::{AppGridPlacement, GridCell, GridMeasure, GridScrollCommand};
use crate::plots::figure::UiTablePresentation;
use crate::styling::{FigureThemeMode, PlotThemeConfig};
use egui::{
    pos2, vec2, Align, Align2, Color32, FontId, Id, LayerId, Order, Pos2, Rect, Sense, Vec2,
};
use runmat_value::GraphicsGridChild;

#[path = "app_button_icon.rs"]
mod app_button_icon;
#[path = "app_choice.rs"]
mod app_choice;
#[path = "app_classic_input.rs"]
mod app_classic_input;

/// A panel or button group with SizeChangedFcn or ResizeFcn reports its size
/// the first time it is presented and whenever the presented size changes
/// (R2026a Panel SizeChangedFcn).
///
/// The host reports once per presented scene (`id` carries the scene),
/// so a report refused for a superseded scene is sent again with the next
/// one; the Runtime owner runs the callback only when the size differs from
/// the last one it ran for.
fn presented_size_change(
    ui: &egui::Ui,
    frame: &AppControlFrame,
    bounds: Rect,
    id: egui::Id,
) -> Option<runmat_value::GraphicsAppControlChoice> {
    if !frame.kind.has_container_callbacks() || !frame.classic_input.size_changed {
        return None;
    }
    let size = [bounds.width().round(), bounds.height().round()];
    let id = id.with(("presented-size", size[0].to_bits(), size[1].to_bits()));
    // The first paint of a new scene can still carry the previous scene's
    // input binding, which the Runtime refuses as retired. Report on the
    // second paint of the same scene and size (and ask for that paint).
    match ui.data(|data| data.get_temp::<bool>(id)) {
        None => {
            ui.data_mut(|data| data.insert_temp(id, false));
            ui.ctx().request_repaint();
            return None;
        }
        Some(true) => return None,
        Some(false) => ui.data_mut(|data| data.insert_temp(id, true)),
    }
    Some(runmat_value::GraphicsAppControlChoice::SizeChanged {
        width: f64::from(size[0]),
        height: f64::from(size[1]),
    })
}

/// Describes a click in the painted frame. The host must resolve this slot
/// under its original surface/scene/child selection before invoking anything.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AppControlActivation {
    pub slot: u32,
    /// What a slider, list box or pop-up menu gesture chose.
    pub choice: Option<runmat_value::GraphicsAppControlChoice>,
}

/// Compose child coordinates against their owning panel's content rectangle,
/// and clip drawing and hit testing to all ancestor content rectangles.
/// Read-only scene playback supplies no activation binding. Tooltip text is
/// passive presentation and does not require a callable receiver.
/// Looks up the texture the host prepared for a button's icon pixels.
pub(crate) type IconTexture<'a> =
    &'a dyn Fn(&std::sync::Arc<crate::plots::figure::UiTableRasterIcon>) -> Option<egui::TextureId>;

pub fn paint_tree(
    ui: &mut egui::Ui,
    viewport: Rect,
    layer: Id,
    frames: &[AppControlFrame],
    interactive: bool,
    activation: impl FnMut(AppControlActivation),
) -> AppFrameGeometry {
    let palette = PlotThemeConfig::default().for_figure(if ui.visuals().dark_mode {
        FigureThemeMode::Dark
    } else {
        FigureThemeMode::Light
    });
    paint_tree_with_editors(
        ui,
        viewport,
        layer,
        frames,
        &[],
        &[],
        &palette,
        &|_| None,
        None,
        interactive,
        activation,
        |_, _, _, _, _, _| false,
        |_, _, _, _, _, _, _| {},
    )
}

/// Paint an edit field's box and committed text with no input. Every host
/// paints a field this way unless its selected editor binding painted the
/// live editor, so native and browser fields share one look.
/// Lays out edit-field text with the control's font (FontName and
/// FontWeight through [`control_font`]), its FontAngle and the field color.
/// Live and passive edit fields both use it, so they measure alike.
pub(crate) fn edit_field_layouter(
    frame: &AppControlFrame,
    color: Color32,
    multiline: bool,
) -> impl FnMut(&egui::Ui, &str, f32) -> std::sync::Arc<egui::Galley> + '_ {
    move |ui: &egui::Ui, text: &str, wrap_width: f32| {
        let font = control_font(ui.ctx(), frame, false);
        let mut job = if multiline {
            egui::text::LayoutJob::simple(text.to_owned(), font, color, wrap_width)
        } else {
            egui::text::LayoutJob::simple_singleline(text.to_owned(), font, color)
        };
        if let Some(section) = job.sections.first_mut() {
            section.format.italics = frame.label_text_style.italic;
        }
        ui.fonts(|fonts| fonts.layout_job(job))
    }
}

pub(crate) fn paint_passive_edit_field(
    ui: &mut egui::Ui,
    frame: &AppControlFrame,
    bounds: Rect,
    clip: Rect,
    layer: Id,
) {
    let align = match frame.alignment {
        crate::plots::app_control::AppTextAlignment::Left => egui::Align::Min,
        crate::plots::app_control::AppTextAlignment::Center => egui::Align::Center,
        crate::plots::app_control::AppTextAlignment::Right => egui::Align::Max,
    };
    let colors = ControlColors::for_visuals(ui.visuals());
    let (background, text_color) = colors.edit_field_colors(frame);
    ui.scope_builder(egui::UiBuilder::new().max_rect(bounds), |ui| {
        ui.set_clip_rect(clip);
        // A disabled field fades as the Desktop's disabled inputs do.
        if !frame.enabled {
            ui.multiply_opacity(0.5);
        }
        colors.apply_field_visuals(ui.visuals_mut());
        let mut text = frame.text.as_str();
        let multiline =
            frame.editor_input == crate::plots::app_control::AppEditorInputMode::Multiline;
        let mut layouter = edit_field_layouter(frame, text_color, multiline);
        let edit = if multiline {
            egui::TextEdit::multiline(&mut text).desired_rows(1)
        } else {
            egui::TextEdit::singleline(&mut text)
        };
        let edit = edit
            .id(layer.with(("passive-edit-field", frame.slot)))
            .hint_text(frame.placeholder.as_str())
            .font(control_font(ui.ctx(), frame, false))
            .layouter(&mut layouter)
            // Center single-line text in the field box with the Desktop's inset.
            .min_size(bounds.size())
            .vertical_align(
                if frame.editor_input == crate::plots::app_control::AppEditorInputMode::Multiline {
                    egui::Align::Min
                } else {
                    egui::Align::Center
                },
            )
            .margin(egui::Margin::symmetric(8, 2))
            .desired_width(bounds.width())
            .horizontal_align(align)
            .background_color(background)
            .text_color(text_color)
            .interactive(false);
        let output = edit.show(ui);
        paint_edit_text_fills(ui, frame, &output, text_color);
    });
}

/// Bold edit text in a font without a bold face (a FontName other than the
/// UI font) gets the overlay's glyph fills over the laid-out text, as bold
/// labels do. The UI font paints bold with its semibold face and needs none.
pub(crate) fn paint_edit_text_fills(
    ui: &egui::Ui,
    frame: &AppControlFrame,
    output: &egui::text_edit::TextEditOutput,
    color: Color32,
) {
    if !is_bold(frame)
        || output.galley.is_empty()
        || galley_font(&output.galley).is_some_and(crate::overlay::ui_font::is_ui_face)
    {
        return;
    }
    let painter = ui
        .painter()
        .with_clip_rect(output.text_clip_rect.intersect(ui.clip_rect()));
    for &offset in crate::overlay::text_fill_offsets(true).iter().skip(1) {
        painter.galley(output.galley_pos + offset, output.galley.clone(), color);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_tree_with_editors(
    ui: &mut egui::Ui,
    viewport: Rect,
    layer: Id,
    frames: &[AppControlFrame],
    tables: &[UiTablePresentation],
    axes: &[(usize, AppGridPlacement)],
    figure_palette: &PlotThemeConfig,
    icon_texture: IconTexture<'_>,
    scroll: Option<&AppGeometryAttempt>,
    interactive: bool,
    activation: impl FnMut(AppControlActivation),
    editor: impl FnMut(&mut egui::Ui, &AppControlFrame, Rect, Rect, Id, &mut AppFrameGeometry) -> bool,
    table_projection: impl FnMut(
        &egui::Ui,
        &UiTablePresentation,
        Rect,
        Rect,
        Rect,
        bool,
        &mut AppFrameGeometry,
    ),
) -> AppFrameGeometry {
    paint_tree_onto(
        AppFrameGeometry::default(),
        ui,
        viewport,
        layer,
        frames,
        tables,
        axes,
        figure_palette,
        None,
        icon_texture,
        scroll,
        interactive,
        activation,
        editor,
        table_projection,
    )
}

/// Paint the app-control tree onto a frame's geometry that already holds
/// the measurements of what was painted beneath it (the plot area's UIAxes
/// boxes), so one presented frame reports both.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_tree_onto(
    base: AppFrameGeometry,
    ui: &mut egui::Ui,
    viewport: Rect,
    layer: Id,
    frames: &[AppControlFrame],
    tables: &[UiTablePresentation],
    axes: &[(usize, AppGridPlacement)],
    figure_palette: &PlotThemeConfig,
    figure_color: Option<[f64; 3]>,
    icon_texture: IconTexture<'_>,
    scroll: Option<&AppGeometryAttempt>,
    interactive: bool,
    mut activation: impl FnMut(AppControlActivation),
    mut editor: impl FnMut(
        &mut egui::Ui,
        &AppControlFrame,
        Rect,
        Rect,
        Id,
        &mut AppFrameGeometry,
    ) -> bool,
    mut table_projection: impl FnMut(
        &egui::Ui,
        &UiTablePresentation,
        Rect,
        Rect,
        Rect,
        bool,
        &mut AppFrameGeometry,
    ),
) -> AppFrameGeometry {
    struct Layout<'a, F, E, T> {
        frames: &'a [AppControlFrame],
        tables: &'a [UiTablePresentation],
        axes: &'a [(usize, AppGridPlacement)],
        figure_palette: &'a PlotThemeConfig,
        /// The Figure `Color` when the author set one; `None` paints the
        /// theme's Figure fill.
        figure_color: Option<[f64; 3]>,
        icon_texture: IconTexture<'a>,
        grid_theme_background: std::cell::OnceCell<[u8; 3]>,
        control_colors: std::cell::OnceCell<ControlColors>,
        scroll: Option<&'a AppGeometryAttempt>,
        layer: Id,
        interactive: bool,
        activation: &'a mut F,
        editor: &'a mut E,
        table_projection: &'a mut T,
        intrinsic: IntrinsicMeasurements<'a>,
        geometry: AppFrameGeometry,
        track_tooltip: bool,
        tooltip: Option<(Rect, &'a str)>,
        /// A frame carries one activation to the host. Once a container has
        /// reported, the others wait for the next paint instead of marking a
        /// dropped report as sent.
        container_reported: bool,
    }

    impl<'a, F, E, T> Layout<'a, F, E, T>
    where
        F: FnMut(AppControlActivation),
        E: FnMut(&mut egui::Ui, &AppControlFrame, Rect, Rect, Id, &mut AppFrameGeometry) -> bool,
        T: FnMut(&egui::Ui, &UiTablePresentation, Rect, Rect, Rect, bool, &mut AppFrameGeometry),
    {
        fn secondary_enabled(&self, frame: &AppControlFrame) -> bool {
            let mut owner = frame;
            for _ in 0..MAX_APP_CONTROLS_PER_FIGURE {
                if !owner.enabled || !owner.visible {
                    return false;
                }
                let Some(parent) = owner.parent_slot else {
                    return true;
                };
                let Some(parent) = self.frames.iter().find(|frame| frame.slot == parent) else {
                    return false;
                };
                owner = parent;
            }
            false
        }

        /// The fill behind a label's text: its own BackgroundColor, the
        /// nearest ancestor with an authored color, or the Figure Color.
        /// `None` when the text sits on a theme fill, where the theme's
        /// text color already reads.
        fn label_backdrop(&self, frame: &AppControlFrame) -> Option<[f64; 3]> {
            if frame.background_color.is_some() {
                return frame.background_color;
            }
            let mut parent = frame.parent_slot;
            for _ in 0..MAX_APP_CONTROLS_PER_FIGURE {
                let Some(owner) =
                    parent.and_then(|slot| self.frames.iter().find(|frame| frame.slot == slot))
                else {
                    return self.figure_color;
                };
                if owner.background_color.is_some() {
                    return owner.background_color;
                }
                // A tab without a color shows its group's color.
                if owner.kind != AppControlKind::Tab
                    && (owner.kind.has_panel_body()
                        || matches!(owner.kind, AppControlKind::TabGroup { .. })
                        || owner.grid_background_from_theme)
                {
                    return None;
                }
                parent = owner.parent_slot;
            }
            None
        }

        fn record_secondary(
            &mut self,
            frame: &AppControlFrame,
            clipped: Rect,
            parent_viewport: Rect,
        ) -> bool {
            let enabled = self.secondary_enabled(frame);
            let rect = [clipped.min.x, clipped.min.y, clipped.max.x, clipped.max.y];
            if enabled {
                // A grid receives the actual parent viewport used by the
                // layout pass, even when it fills only a clipped nested cell.
                // Other nested controls still need their own origin witness.
                let measure_parent = frame.kind == AppControlKind::GridLayout
                    || (frame.parent_slot.is_none()
                        && matches!(
                            frame.kind,
                            AppControlKind::Label
                                | AppControlKind::PushButton
                                | AppControlKind::StateButton { .. }
                                | AppControlKind::CheckBox { .. }
                        ));
                let parent = measure_parent.then(|| {
                    [
                        parent_viewport.left(),
                        parent_viewport.top(),
                        parent_viewport.right(),
                        parent_viewport.bottom(),
                    ]
                });
                self.geometry
                    .secondary
                    .push_app_control(rect, frame.slot, parent);
            } else {
                self.geometry.secondary.push(rect, None);
            }
            enabled
        }

        fn paint(
            &mut self,
            ui: &mut egui::Ui,
            parent: Option<u32>,
            viewport: Rect,
            clip: Rect,
            depth: usize,
        ) {
            if depth >= crate::plots::app_control::MAX_APP_CONTROLS_PER_FIGURE {
                return;
            }
            let frames = self.frames;
            for frame in frames.iter().filter(|frame| frame.parent_slot == parent) {
                let bounds = if frame.grid.is_some() {
                    viewport
                } else {
                    rect_in(viewport, frame)
                };
                self.paint_child(ui, frame, viewport, bounds, clip, depth);
            }
        }

        fn paint_child(
            &mut self,
            ui: &mut egui::Ui,
            frame: &'a AppControlFrame,
            parent_viewport: Rect,
            bounds: Rect,
            clip: Rect,
            depth: usize,
        ) {
            if depth >= crate::plots::app_control::MAX_APP_CONTROLS_PER_FIGURE || !frame.is_valid()
            {
                return;
            }
            if !frame.visible {
                // PickableParts 'all': an invisible uicontrol still takes
                // ButtonDownFcn presses over its position, unpainted.
                let input = frame.classic_input;
                if self.interactive && input.pick_invisible && input.button_down {
                    let clipped = clip.intersect(bounds).intersect(ui.clip_rect());
                    if clipped.width() > 0.0 && clipped.height() > 0.0 {
                        if let Some(choice) = app_classic_input::gesture(
                            ui,
                            frame,
                            clipped,
                            self.layer.with(frame.slot),
                        ) {
                            self.geometry.record_choice(frame.slot, choice);
                            (self.activation)(AppControlActivation {
                                slot: frame.slot,
                                choice: Some(choice),
                            });
                        }
                    }
                }
                return;
            }
            let clipped = clip.intersect(bounds).intersect(ui.clip_rect());
            if clipped.width() <= 0.0 || clipped.height() <= 0.0 {
                return;
            }
            if self.track_tooltip && ui.rect_contains_pointer(clipped) {
                // Paint order selects the topmost control. Disabled controls
                // can still offer tooltips without a click target.
                self.tooltip = ((frame.kind.has_text_style() || frame.kind.has_tooltip_only())
                    && !frame.tooltip.is_empty())
                .then_some((clipped, frame.tooltip.as_str()));
            }
            let reports_button_down =
                frame.classic_input.button_down && !frame.classic_input.hit_test_off;
            if (frame.kind.is_pressable()
                && frame.takes_input()
                && !frame.classic_input.hit_test_off
                && frame
                    .choice
                    .as_ref()
                    .is_none_or(|choice| choice.renderable(frame.kind)))
                || (self.interactive && reports_button_down)
            {
                self.geometry.record_input(
                    frame.slot,
                    [clipped.min.x, clipped.min.y, clipped.max.x, clipped.max.y],
                );
            }
            let position = parent_relative(parent_viewport, bounds);
            if frame.kind.is_edit_field() {
                self.geometry.record(
                    frame.slot,
                    AppControlGeometry {
                        position,
                        inner_position: Some(position),
                    },
                );
                if !(self.editor)(ui, frame, bounds, clipped, self.layer, &mut self.geometry) {
                    paint_passive_edit_field(ui, frame, bounds, clipped, self.layer);
                }
                let region = [clipped.min.x, clipped.min.y, clipped.max.x, clipped.max.y];
                if !self.secondary_enabled(frame)
                    || !self.geometry.record_secondary_editor(frame.slot, region)
                {
                    // An unavailable editor may obscure another control,
                    // but it cannot give that control a physical hit.
                    self.geometry.secondary.push(region, None);
                }
                return;
            }
            if let Some(grid) = &frame.grid {
                let frames = self.frames;
                let children = grid_children(frames, self.tables, self.axes, frame.slot);
                let Some(layout) = grid.resolve(
                    f64::from(bounds.width()),
                    f64::from(bounds.height()),
                    children.clone(),
                    |child, query| {
                        self.intrinsic
                            .measure(ui.painter(), child, query, depth + 1)
                    },
                ) else {
                    return;
                };
                let scroll = grid
                    .scrollable
                    .then(|| {
                        self.scroll
                            .and_then(|attempt| attempt.grid_scroll(frame.slot, frame.parent_slot))
                    })
                    .flatten();
                let (offset, request) = scroll.unwrap_or(([0.0; 2], None));
                let reveal_cell = match request {
                    Some(GridScrollCommand::Reveal(key)) => {
                        children.clone().find_map(|(cell, child)| {
                            (child.key() == key && child.is_visible()).then_some(cell)
                        })
                    }
                    _ => None,
                };
                let viewport = layout.project_scroll(
                    offset,
                    request,
                    parent_relative(bounds, clipped),
                    reveal_cell,
                );
                let scroll_parent = scroll.is_some().then(|| {
                    let parent = self
                        .geometry
                        .secondary
                        .replace_grid_scroll_owner(Some(frame.slot));
                    self.geometry
                        .record_grid_scroll(frame.slot, viewport, parent);
                    parent
                });
                self.record_secondary(frame, clipped, parent_viewport);
                let [left, bottom, right, top] = grid.padding;
                self.geometry.record(
                    frame.slot,
                    AppControlGeometry {
                        position,
                        inner_position: Some([
                            position[0] + left,
                            position[1] + bottom,
                            (position[2] - left - right).max(0.0),
                            (position[3] - bottom - top).max(0.0),
                        ]),
                    },
                );
                if let Some(color) = frame.grid_background(|| {
                    *self
                        .grid_theme_background
                        .get_or_init(|| self.figure_palette.container_background_srgb())
                }) {
                    ui.painter()
                        .with_clip_rect(clipped)
                        .rect_filled(bounds, 0.0, rgb(color));
                }
                for (cell, child) in children {
                    if let Some(rect) = layout.rect(cell) {
                        let child_bounds = relative_rect(bounds, viewport.translate(rect));
                        match child {
                            GridChild::Control(control) => self.paint_child(
                                ui,
                                control,
                                bounds,
                                child_bounds,
                                clipped,
                                depth + 1,
                            ),
                            GridChild::Table(table) => {
                                let visible =
                                    child_bounds.intersect(clipped).intersect(ui.clip_rect());
                                if visible.width() <= 0.0 || visible.height() <= 0.0 {
                                    continue;
                                }
                                self.geometry.record_table_position(
                                    table.id(),
                                    parent_relative(bounds, child_bounds),
                                );
                                if self.interactive {
                                    // The frontmost painted component owns
                                    // the primary hit, even when this table
                                    // preview has no cell-edit callback.
                                    let _ = ui.interact(
                                        visible,
                                        self.layer.with(("grid-table", table.id())),
                                        Sense::click(),
                                    );
                                }
                                let enabled = self.secondary_enabled(frame);
                                (self.table_projection)(
                                    ui,
                                    table,
                                    child_bounds,
                                    clipped,
                                    bounds,
                                    enabled,
                                    &mut self.geometry,
                                );
                            }
                            GridChild::Axes(index) => {
                                let clip = clipped.intersect(ui.clip_rect());
                                let visible = child_bounds.intersect(clip);
                                if !visible.is_positive() {
                                    continue;
                                }
                                ui.painter()
                                    .with_clip_rect(visible)
                                    .add(crate::overlay::ordered_axes::anchor(index, visible));
                                if self.interactive {
                                    let _ = ui.interact(
                                        visible,
                                        self.layer.with(("grid-axes", index)),
                                        Sense::click(),
                                    );
                                }
                                let hit = [
                                    visible.left(),
                                    visible.top(),
                                    visible.right(),
                                    visible.bottom(),
                                ];
                                let input = if self.secondary_enabled(frame) {
                                    self.geometry.secondary.reserve_grid_axes(hit, index)
                                } else {
                                    self.geometry.secondary.push(hit, None);
                                    None
                                };
                                self.geometry.record_grid_axes_cell(
                                    crate::plots::app_geometry::GridAxesCell {
                                        index,
                                        outer: child_bounds,
                                        clip,
                                        parent: bounds,
                                        input,
                                    },
                                );
                            }
                        }
                    }
                }
                if let Some(parent) = scroll_parent {
                    self.geometry.secondary.replace_grid_scroll_owner(parent);
                }
                return;
            }
            // Scrollable panel: the same wheel and scroll-request route as a
            // scrollable Grid. The panel's own region joins its scroll owner.
            let panel_scroll = (frame.scrollable && frame.kind.has_panel_body())
                .then(|| self.container_scroll(frame, panel_content(bounds, frame)));
            let eligible = self.record_secondary(frame, clipped, parent_viewport);
            if let AppControlKind::TabGroup {
                location,
                selected_slot,
            } = frame.kind
            {
                self.paint_tab_group(
                    ui,
                    frame,
                    parent_viewport,
                    bounds,
                    clipped,
                    location,
                    selected_slot,
                    depth,
                );
                return;
            }
            let content = frame
                .kind
                .has_panel_body()
                .then(|| panel_content(bounds, frame));
            self.geometry.record(
                frame.slot,
                AppControlGeometry {
                    position,
                    inner_position: content
                        .map(|content| parent_relative(parent_viewport, content))
                        .or_else(|| frame.kind.has_matching_inner_position().then_some(position)),
                },
            );
            // The group transaction supports programmatic selection. It does
            // not admit gestures before the group has its own callback route.
            let interactive = self.interactive
                && crate::plots::app_control::classic_radio_parent(
                    self.frames,
                    frame.kind,
                    frame.parent_slot,
                )
                .is_none();
            let mut colors = *self
                .control_colors
                .get_or_init(|| ControlColors::from_palette(self.figure_palette));
            if frame.kind == AppControlKind::Label && frame.font_color.is_none() {
                // Default label text follows the fill it sits on (an
                // authored Figure, container or label color), not only the
                // app theme.
                if let Some(fill) = self.label_backdrop(frame) {
                    colors.text_srgb = crate::overlay::readable_text_on(
                        fill.map(|channel| (channel.clamp(0.0, 1.0) * 255.0).round() as u8),
                        colors.text_srgb,
                    );
                    let [r, g, b] = colors.text_srgb;
                    colors.text = Color32::from_rgb(r, g, b);
                }
            }
            let input = if frame.choice.is_some() {
                let painted =
                    app_choice::paint(ui, bounds, clip, self.layer, frame, interactive, &colors);
                if let Some(list) = painted.popup_list {
                    self.geometry.record_input_extension(
                        frame.slot,
                        [list.min.x, list.min.y, list.max.x, list.max.y],
                    );
                }
                if let Some(choice) = painted.activation.and_then(|input| input.choice) {
                    self.geometry.record_choice(frame.slot, choice);
                }
                painted.activation
            } else {
                paint_clipped(
                    ui,
                    bounds,
                    clip,
                    self.layer,
                    frame,
                    interactive,
                    &colors,
                    self.icon_texture,
                )
            };
            let input = if self.interactive && input.is_none() {
                // ButtonDownFcn and key callbacks of a classic control.
                app_classic_input::gesture(ui, frame, clipped, self.layer.with(frame.slot)).map(
                    |choice| {
                        self.geometry.record_choice(frame.slot, choice);
                        AppControlActivation {
                            slot: frame.slot,
                            choice: Some(choice),
                        }
                    },
                )
            } else {
                input
            };
            let input = if self.interactive && input.is_none() {
                // SizeChangedFcn/ResizeFcn: the first presented size and each change.
                // Keyed by the presented scene's frame list too: a scene that
                // superseded a refused report reports again.
                let scene = (self.frames.as_ptr() as usize, self.frames.len());
                presented_size_change(ui, frame, bounds, self.layer.with((frame.slot, scene))).map(
                    |choice| {
                        self.geometry.record_choice(frame.slot, choice);
                        AppControlActivation {
                            slot: frame.slot,
                            choice: Some(choice),
                        }
                    },
                )
            } else {
                input
            };
            if frame.classic_input.highlighted {
                app_classic_input::paint_highlight(
                    &ui.painter().with_clip_rect(clip.expand(4.0)),
                    bounds,
                    colors.ring,
                );
            }
            if let Some(input) = input {
                if eligible {
                    // Raw egui click responses don't give a custom widget
                    // focus. Use the admitted primary activation to select
                    // the same widget that keyboard context opening checks.
                    ui.memory_mut(|memory| memory.request_focus(self.layer.with(frame.slot)));
                }
                (self.activation)(input);
            }
            if eligible
                && self.interactive
                && frame.kind.is_pressable()
                && ui.memory(|memory| memory.has_focus(self.layer.with(frame.slot)))
            {
                let center = clipped.center();
                self.geometry.secondary.record_focus(
                    [center.x, center.y],
                    crate::plots::app_geometry::SecondaryTarget::AppControl(frame.slot),
                );
            }
            if let Some(content) = content {
                // Clipping 'off' lets children paint past the panel, within the
                // clip the panel itself received.
                let visible = if frame.children_unclipped {
                    content.union(clip).intersect(clip)
                } else {
                    clipped.intersect(content)
                };
                let (children, visible) = match &panel_scroll {
                    // A scrolled panel always clips to its content box.
                    Some((viewport, _, _)) => (*viewport, clipped.intersect(content)),
                    None => (content, visible),
                };
                if visible.width() > 0.0 && visible.height() > 0.0 && frame.enabled {
                    self.paint(ui, Some(frame.slot), children, visible, depth + 1);
                } else if visible.width() > 0.0 && visible.height() > 0.0 {
                    // Panel Enable 'off': its children fade and take no input.
                    let interactive = std::mem::replace(&mut self.interactive, false);
                    ui.scope(|ui| {
                        ui.multiply_opacity(0.5);
                        self.paint(ui, Some(frame.slot), children, visible, depth + 1);
                    });
                    self.interactive = interactive;
                }
                if let Some((_, projection, _)) = &panel_scroll {
                    let colors = *self
                        .control_colors
                        .get_or_init(|| ControlColors::from_palette(self.figure_palette));
                    paint_panel_scroll_bars(ui, content, visible, projection, colors.stroke);
                }
            }
            if let Some((_, _, Some(parent))) = panel_scroll {
                self.geometry.secondary.replace_grid_scroll_owner(parent);
            }
        }

        #[allow(clippy::too_many_arguments)]
        /// The scroll viewport, projection and previous scroll owner of a
        /// Scrollable panel or tab whose content box is `content`: the same
        /// wheel and scroll-request route as a scrollable Grid.
        fn container_scroll(
            &mut self,
            frame: &AppControlFrame,
            content: Rect,
        ) -> (
            Rect,
            crate::plots::app_grid::GridScrollProjection,
            Option<Option<u32>>,
        ) {
            let frames = self.frames;
            let extent = panel_scroll_extent(
                content,
                frames
                    .iter()
                    .filter(|child| child.parent_slot == Some(frame.slot)),
            );
            let scroll = self
                .scroll
                .and_then(|attempt| attempt.grid_scroll(frame.slot, frame.parent_slot));
            let (offset, request) = scroll.unwrap_or(([0.0; 2], None));
            let reveal = match request {
                Some(GridScrollCommand::Reveal(GraphicsGridChild::AppControl(slot))) => frames
                    .iter()
                    .find(|child| child.slot == slot && child.parent_slot == Some(frame.slot))
                    .map(|child| resolved_position(content, child)),
                _ => None,
            };
            let projection = panel_scroll_projection(content, extent, offset, request, reveal);
            let viewport = panel_scroll_viewport(content, extent, &projection);
            let owner = scroll.is_some().then(|| {
                let parent = self
                    .geometry
                    .secondary
                    .replace_grid_scroll_owner(Some(frame.slot));
                self.geometry
                    .record_grid_scroll(frame.slot, projection, parent);
                parent
            });
            (viewport, projection, owner)
        }

        /// ButtonDownFcn and SizeChangedFcn of a tab group or tab: the
        /// panel routes, sensed before the children so they take the
        /// pointer first.
        fn container_input(
            &mut self,
            ui: &mut egui::Ui,
            frame: &AppControlFrame,
            bounds: Rect,
            clipped: Rect,
        ) {
            if !self.interactive {
                return;
            }
            let scene = (self.frames.as_ptr() as usize, self.frames.len());
            let reported = self.container_reported;
            let choice =
                app_classic_input::gesture(ui, frame, clipped, self.layer.with(frame.slot))
                    .or_else(|| {
                        if reported {
                            ui.ctx().request_repaint();
                            return None;
                        }
                        presented_size_change(
                            ui,
                            frame,
                            bounds,
                            self.layer.with((frame.slot, scene)),
                        )
                    });
            if let Some(choice) = choice {
                self.container_reported = true;
                self.geometry.record_choice(frame.slot, choice);
                (self.activation)(AppControlActivation {
                    slot: frame.slot,
                    choice: Some(choice),
                });
            }
        }

        fn paint_tab_group(
            &mut self,
            ui: &mut egui::Ui,
            group: &AppControlFrame,
            group_parent: Rect,
            viewport: Rect,
            clip: Rect,
            location: TabLocation,
            selected_slot: Option<u32>,
            depth: usize,
        ) {
            let regions = location.regions([
                0.0,
                0.0,
                f64::from(viewport.width()),
                f64::from(viewport.height()),
            ]);
            let header = relative_rect(viewport, regions.header);
            let body = relative_rect(viewport, regions.body);
            self.geometry.record(
                group.slot,
                AppControlGeometry {
                    position: parent_relative(group_parent, viewport),
                    inner_position: Some(parent_relative(group_parent, body)),
                },
            );
            self.container_input(ui, group, viewport, clip.intersect(ui.clip_rect()));
            let frames = self.frames;
            let tabs = || direct_tabs(frames, group.slot).filter(|tab| tab.visible);
            let count = tabs().count();
            let header_clip = clip.intersect(header).intersect(ui.clip_rect());
            if count != 0 && header_clip.width() > 0.0 && header_clip.height() > 0.0 {
                let strip_colors = *self
                    .control_colors
                    .get_or_init(|| ControlColors::from_palette(self.figure_palette));
                // The strip hugs its tabs and sits at the start of the header,
                // as the Desktop's tabs list does: each tab is as wide as its
                // label plus the trigger padding.
                let cells = tab_cells(ui, header, location.horizontal(), tabs());
                let strip = cells
                    .iter()
                    .fold(Rect::NOTHING, |strip, cell| strip.union(*cell))
                    .expand(CONTROL_STYLE.tab_inset)
                    .intersect(header);
                ui.painter().with_clip_rect(header_clip).rect_filled(
                    strip,
                    CONTROL_STYLE.field_radius,
                    strip_colors.strip,
                );
                for (tab, cell) in tabs().zip(cells.iter().copied()) {
                    let cell_clip = header_clip.intersect(cell);
                    if cell_clip.width() <= 0.0 || cell_clip.height() <= 0.0 {
                        continue;
                    }
                    let eligible = self.record_secondary(tab, cell_clip, viewport);
                    let selected = selected_slot == Some(tab.slot);
                    if !selected {
                        self.geometry.record_input(
                            tab.slot,
                            [
                                cell_clip.min.x,
                                cell_clip.min.y,
                                cell_clip.max.x,
                                cell_clip.max.y,
                            ],
                        );
                    }
                    let response = (self.interactive && !selected)
                        .then(|| ui.interact(cell_clip, self.layer.with(tab.slot), Sense::click()));
                    if eligible && response.as_ref().is_some_and(egui::Response::has_focus) {
                        let center = cell_clip.center();
                        self.geometry.secondary.record_focus(
                            [center.x, center.y],
                            crate::plots::app_geometry::SecondaryTarget::AppControl(tab.slot),
                        );
                    }
                    let colors = *self
                        .control_colors
                        .get_or_init(|| ControlColors::from_palette(self.figure_palette));
                    // Tabs are segments of a muted strip: the selected
                    // tab is a raised field-colored segment, the others
                    // show muted text that darkens on hover.
                    let hovered = response.as_ref().is_some_and(egui::Response::hovered);
                    let painter = ui.painter().with_clip_rect(cell_clip);
                    let segment = cell;
                    if selected {
                        painter.rect_filled(segment, CONTROL_STYLE.small_radius, colors.field);
                    }
                    if response.as_ref().is_some_and(egui::Response::has_focus) {
                        painter.rect_stroke(
                            segment,
                            CONTROL_STYLE.small_radius,
                            egui::Stroke::new(CONTROL_STYLE.focus_width, colors.ring),
                            crate::overlay::OUTLINE_STROKE_KIND,
                        );
                    }
                    let default_text = if selected || hovered {
                        colors.text
                    } else {
                        colors.strip_text
                    };
                    let font = control_font(ui.ctx(), tab, true);
                    let fills = if crate::overlay::ui_font::is_ui_face(&font) {
                        crate::overlay::text_fill_offsets(false)
                    } else {
                        crate::overlay::medium_text_fill_offsets()
                    };
                    for &offset in fills {
                        painter.text(
                            cell.center() + offset,
                            Align2::CENTER_CENTER,
                            &tab.text,
                            font.clone(),
                            tab.font_color.map_or(default_text, rgb),
                        );
                    }
                    if response
                        .is_some_and(|response| response.clicked_by(egui::PointerButton::Primary))
                    {
                        (self.activation)(AppControlActivation {
                            slot: tab.slot,
                            choice: None,
                        });
                    }
                }
            }
            if let Some(tab) = tabs().find(|tab| Some(tab.slot) == selected_slot) {
                let body_clip = clip.intersect(body).intersect(ui.clip_rect());
                if body_clip.width() > 0.0 && body_clip.height() > 0.0 {
                    self.record_secondary(tab, body_clip, viewport);
                    let position = parent_relative(body, body);
                    self.geometry.record(
                        tab.slot,
                        AppControlGeometry {
                            position,
                            inner_position: Some(position),
                        },
                    );
                    let colors = *self
                        .control_colors
                        .get_or_init(|| ControlColors::from_palette(self.figure_palette));
                    let color = tab
                        .background_color
                        .or(group.background_color)
                        .map_or(colors.panel, rgb);
                    let painter = ui.painter().with_clip_rect(body_clip);
                    painter.rect_filled(body, 0.0, color);
                    painter.rect_stroke(
                        body,
                        0.0,
                        egui::Stroke::new(1.0_f32, colors.stroke),
                        crate::overlay::OUTLINE_STROKE_KIND,
                    );
                    self.container_input(ui, tab, body, body_clip);
                    if tab.scrollable {
                        // Tab Scrollable: the panel scroll route over the body.
                        let (children, projection, owner) = self.container_scroll(tab, body);
                        self.paint(ui, Some(tab.slot), children, body_clip, depth + 2);
                        paint_panel_scroll_bars(ui, body, body_clip, &projection, colors.stroke);
                        if let Some(parent) = owner {
                            self.geometry.secondary.replace_grid_scroll_owner(parent);
                        }
                    } else {
                        self.paint(ui, Some(tab.slot), body, body_clip, depth + 2);
                    }
                }
            }
        }
    }

    let mut paint = Layout {
        frames,
        tables,
        axes,
        figure_palette,
        figure_color,
        icon_texture,
        grid_theme_background: Default::default(),
        control_colors: Default::default(),
        scroll,
        layer,
        interactive,
        activation: &mut activation,
        editor: &mut editor,
        table_projection: &mut table_projection,
        intrinsic: IntrinsicMeasurements {
            frames,
            tables,
            axes,
            widths: [None; MAX_APP_CONTROLS_PER_FIGURE],
            heights: [None; MAX_APP_CONTROLS_PER_FIGURE],
        },
        geometry: base,
        // egui keeps the last interaction position for one frame after
        // PointerGone so drags can finish. A tooltip needs a live hover.
        track_tooltip: frames.iter().any(|frame| !frame.tooltip.is_empty())
            && ui.input(|input| input.pointer.hover_pos().is_some() && !input.pointer.any_down()),
        tooltip: None,
        container_reported: false,
    };
    paint.paint(ui, None, viewport, viewport, 0);
    if let Some((anchor, text)) = paint.tooltip {
        let colors = ControlColors::from_palette(figure_palette);
        paint_tooltip(ui, viewport, layer, anchor, text, &colors);
    }
    paint.geometry
}

/// Tab header cells, sized to their labels and packed from the start of
/// the header. Horizontal strips give each tab its label width plus
/// [`ControlStyle::tab_padding`] on each side; vertical strips give each tab
/// one row of the label height plus the same padding.
fn tab_cells<'f>(
    ui: &egui::Ui,
    header: Rect,
    horizontal: bool,
    tabs: impl Iterator<Item = &'f AppControlFrame>,
) -> Vec<Rect> {
    let inset = CONTROL_STYLE.tab_inset;
    let pad = CONTROL_STYLE.tab_padding;
    let mut cursor = if horizontal {
        header.left() + inset
    } else {
        header.top() + inset
    };
    tabs.map(|tab| {
        // Resolve the font before taking the font lock: control_font reads it.
        let font = control_font(ui.ctx(), tab, true);
        let size = ui.fonts(|fonts| {
            fonts
                .layout_no_wrap(tab.text.clone(), font, Color32::WHITE)
                .size()
        });
        let cell = if horizontal {
            let width = size.x + 2.0 * pad;
            Rect::from_min_max(
                pos2(cursor, header.top() + inset),
                pos2(cursor + width, header.bottom() - inset),
            )
        } else {
            let height = size.y + pad;
            Rect::from_min_max(
                pos2(header.left() + inset, cursor),
                pos2(header.right() - inset, cursor + height),
            )
        };
        cursor += if horizontal {
            cell.width()
        } else {
            cell.height()
        };
        cell
    })
    .collect()
}

fn paint_tooltip(
    ui: &egui::Ui,
    viewport: Rect,
    layer: Id,
    anchor: Rect,
    text: &str,
    colors: &ControlColors,
) {
    // Both selected hosts redraw on pointer input. Present this passive
    // overlay in that same frame; there is no idle timer or popup sizing pass.
    const PAD: f32 = 6.0;
    let clip = viewport.intersect(ui.clip_rect());
    if clip.width() <= PAD * 2.0 || clip.height() <= PAD * 2.0 {
        return;
    }
    let painter = ui
        .ctx()
        .layer_painter(LayerId::new(Order::Tooltip, layer.with("label-tooltip")))
        .with_clip_rect(clip);
    let color = colors.text;
    let galley = painter.layout(
        text.to_owned(),
        crate::overlay::ui_font::control_font(ui.ctx(), 12.0, false),
        color,
        ui.spacing().tooltip_width.min(clip.width() - PAD * 2.0),
    );
    let size = (galley.size() + Vec2::splat(PAD * 2.0)).min(clip.size());
    let below = anchor.bottom() + PAD;
    let y = if below + size.y <= clip.bottom() {
        below
    } else {
        anchor.top() - PAD - size.y
    };
    let origin = pos2(
        anchor
            .left()
            .clamp(clip.left(), (clip.right() - size.x).max(clip.left())),
        y.clamp(clip.top(), (clip.bottom() - size.y).max(clip.top())),
    );
    let rect = Rect::from_min_size(origin, size);
    painter.rect_filled(rect, CONTROL_STYLE.field_radius, colors.field);
    painter.rect_stroke(
        rect,
        CONTROL_STYLE.field_radius,
        egui::Stroke::new(1.0_f32, colors.stroke),
        crate::overlay::OUTLINE_STROKE_KIND,
    );
    painter
        .with_clip_rect(rect.intersect(clip))
        .galley(origin + Vec2::splat(PAD), galley, color);
}

pub(super) fn parent_relative(parent: Rect, rect: Rect) -> [f64; 4] {
    [
        f64::from(rect.left()) - f64::from(parent.left()),
        f64::from(parent.bottom()) - f64::from(rect.bottom()),
        f64::from(rect.width()),
        f64::from(rect.height()),
    ]
}

enum GridChild<'a> {
    Control(&'a AppControlFrame),
    Table(&'a UiTablePresentation),
    Axes(usize),
}

impl GridChild<'_> {
    fn key(&self) -> GraphicsGridChild {
        match *self {
            Self::Control(frame) => GraphicsGridChild::AppControl(frame.slot),
            Self::Table(table) => GraphicsGridChild::UiTable(table.id()),
            Self::Axes(index) => GraphicsGridChild::UiAxes(index),
        }
    }

    fn is_visible(&self) -> bool {
        !matches!(self, Self::Control(frame) if !frame.visible)
    }
}

fn grid_children<'a>(
    frames: &'a [AppControlFrame],
    tables: &'a [UiTablePresentation],
    axes: &'a [(usize, AppGridPlacement)],
    parent: u32,
) -> impl Iterator<Item = (GridCell, GridChild<'a>)> + Clone {
    grid_children_in_paint_order(frames, tables, axes.iter().copied(), parent)
        .into_iter()
        .filter_map(move |key| match key {
            runmat_value::GraphicsGridChild::AppControl(slot) => {
                let frame = frames.iter().find(|frame| frame.slot == slot)?;
                Some((frame.grid_cell?, GridChild::Control(frame)))
            }
            runmat_value::GraphicsGridChild::UiTable(id) => {
                let table = tables.iter().find(|table| table.id() == id)?;
                Some((table.grid_placement()?.cell, GridChild::Table(table)))
            }
            runmat_value::GraphicsGridChild::UiAxes(index) => {
                let (_, placement) = axes.iter().find(|(axis, _)| *axis == index)?;
                Some((placement.cell, GridChild::Axes(index)))
            }
        })
}

/// The active paint pass owns these metrics. Each width is independent of
/// allocation, and each wrapped height is reusable only at its exact width.
/// A new paint starts over for a changed viewport, font or frame.
struct IntrinsicMeasurements<'a> {
    frames: &'a [AppControlFrame],
    tables: &'a [UiTablePresentation],
    axes: &'a [(usize, AppGridPlacement)],
    // The existing table limit makes per-frame repeated nested-grid queries
    // bounded without a second table fitting cache.
    widths: [Option<f64>; MAX_APP_CONTROLS_PER_FIGURE],
    heights: [Option<(f64, f64)>; MAX_APP_CONTROLS_PER_FIGURE],
}

impl IntrinsicMeasurements<'_> {
    fn measure(
        &mut self,
        painter: &egui::Painter,
        child: &GridChild<'_>,
        query: GridMeasure,
        depth: usize,
    ) -> Option<f64> {
        let frame = match child {
            GridChild::Control(frame) => *frame,
            GridChild::Table(table) => {
                return super::plot_overlay::ui_table_overlay::measure(painter, table, query);
            }
            GridChild::Axes(_) => {
                let [_, _, width, height] = crate::plots::figure::UI_AXES_DEFAULT_POSITION;
                return Some(match query {
                    GridMeasure::NaturalWidth => width,
                    GridMeasure::HeightAtWidth(_) => height,
                });
            }
        };
        let index = usize::try_from(frame.slot).ok()?;
        if depth >= MAX_APP_CONTROLS_PER_FIGURE || index >= MAX_APP_CONTROLS_PER_FIGURE {
            return None;
        }
        let cached = match query {
            GridMeasure::NaturalWidth => self.widths[index],
            GridMeasure::HeightAtWidth(width) => self.heights[index]
                .filter(|(previous, _)| *previous == width)
                .map(|(_, height)| height),
        };
        if let Some(size) = cached {
            return Some(size);
        }
        let size = if let Some(grid) = &frame.grid {
            let frames = self.frames;
            let children = grid_children(frames, self.tables, self.axes, frame.slot);
            let descendant =
                |child: &GridChild<'_>, query| self.measure(painter, child, query, depth + 1);
            match query {
                GridMeasure::NaturalWidth => grid.preferred_width(children, descendant),
                GridMeasure::HeightAtWidth(width) => {
                    grid.preferred_height(width, children, descendant)
                }
            }?
        } else {
            measure_control(painter, frame, query)?
        };
        match query {
            GridMeasure::NaturalWidth => self.widths[index] = Some(size),
            GridMeasure::HeightAtWidth(width) => self.heights[index] = Some((width, size)),
        }
        Some(size)
    }
}
fn rect_in(viewport: Rect, frame: &AppControlFrame) -> Rect {
    relative_rect(viewport, resolved_position(viewport, frame))
}

/// The frame's lower-left pixel rectangle in a parent content box of this
/// size. A normalized Position resolves here, at paint time, so the control
/// follows every resize of its parent.
fn resolved_position(viewport: Rect, frame: &AppControlFrame) -> [f64; 4] {
    match frame.normalized_position {
        Some([x, y, width, height]) => {
            let parent = [f64::from(viewport.width()), f64::from(viewport.height())];
            [
                x * parent[0],
                y * parent[1],
                width * parent[0],
                height * parent[1],
            ]
        }
        None => frame.position,
    }
}

/// A scrollable panel's content extent around its content box of size
/// `[width, height]`: `[x_min, y_min, x_max, y_max]` over the box and every
/// visible child placed by Position (lower-left pixels).
fn panel_scroll_extent<'f>(
    content: Rect,
    children: impl Iterator<Item = &'f AppControlFrame>,
) -> [f64; 4] {
    let size = [f64::from(content.width()), f64::from(content.height())];
    children
        .filter(|child| child.visible && child.grid.is_none() && child.grid_cell.is_none())
        .map(|child| resolved_position(content, child))
        .filter(|rect| rect.iter().all(|value| value.is_finite()))
        .fold([0.0, 0.0, size[0], size[1]], |extent, rect| {
            [
                extent[0].min(rect[0]),
                extent[1].min(rect[1]),
                extent[2].max(rect[0] + rect[2]),
                extent[3].max(rect[1] + rect[3]),
            ]
        })
}

/// Scroll a panel's content: the offset runs from the top-left of the
/// extent (`[0, 0]` shows the top-left corner), within `limits`.
fn panel_scroll_projection(
    content: Rect,
    extent: [f64; 4],
    previous: [f64; 2],
    request: Option<GridScrollCommand>,
    reveal: Option<[f64; 4]>,
) -> crate::plots::app_grid::GridScrollProjection {
    use crate::plots::app_grid::GridScrollEdge;
    let limits = [
        (extent[2] - extent[0] - f64::from(content.width())).max(0.0),
        (extent[3] - extent[1] - f64::from(content.height())).max(0.0),
    ];
    let clamp = |offset: [f64; 2]| -> [f64; 2] {
        std::array::from_fn(|axis| {
            if offset[axis].is_finite() {
                offset[axis].clamp(0.0, limits[axis])
            } else {
                0.0
            }
        })
    };
    let edge = |current: f64, limit: f64, edge: Option<GridScrollEdge>| match edge {
        Some(GridScrollEdge::Leading) => 0.0,
        Some(GridScrollEdge::Trailing) => limit,
        None => current,
    };
    let offset = clamp(previous);
    let projected = match request {
        Some(GridScrollCommand::Edges {
            horizontal,
            vertical,
        }) => Some([
            edge(offset[0], limits[0], horizontal),
            edge(offset[1], limits[1], vertical),
        ]),
        // x at the left and y at the bottom of the view, in the panel's
        // lower-left content coordinates.
        Some(GridScrollCommand::Pixels { x, y }) => {
            Some([x - extent[0], extent[3] - f64::from(content.height()) - y])
        }
        // Bring the child into view, its top-left first when it is larger
        // than the view.
        Some(GridScrollCommand::Reveal(_)) => reveal.map(|rect| {
            let view = [f64::from(content.width()), f64::from(content.height())];
            let reveal = |current: f64, start: f64, end: f64, view: f64| {
                if end - start >= view || start < current {
                    start
                } else if end > current + view {
                    end - view
                } else {
                    current
                }
            };
            [
                reveal(
                    offset[0],
                    rect[0] - extent[0],
                    rect[0] + rect[2] - extent[0],
                    view[0],
                ),
                reveal(
                    offset[1],
                    extent[3] - rect[1] - rect[3],
                    extent[3] - rect[1],
                    view[1],
                ),
            ]
        }),
        None => None,
    };
    crate::plots::app_grid::GridScrollProjection {
        offset: projected.map_or(offset, clamp),
        limits,
        request_applied: projected.is_some(),
    }
}

/// The box a scrolled panel's children are placed in: the content box moved
/// so the projection's offset shows at its top-left.
fn panel_scroll_viewport(
    content: Rect,
    extent: [f64; 4],
    projection: &crate::plots::app_grid::GridScrollProjection,
) -> Rect {
    let dx = -(extent[0] + projection.offset[0]);
    let dy = extent[3] - f64::from(content.height()) - projection.offset[1];
    content.translate(vec2(dx as f32, dy as f32))
}

/// Thin bars along the right and bottom edges of a scrolled panel's content
/// box, sized to the visible fraction and placed at the offset.
fn paint_panel_scroll_bars(
    ui: &egui::Ui,
    content: Rect,
    clip: Rect,
    projection: &crate::plots::app_grid::GridScrollProjection,
    color: Color32,
) {
    const BAR: f32 = 6.0;
    let painter = ui.painter().with_clip_rect(clip);
    let [width, height] = [content.width(), content.height()];
    let [limit_x, limit_y] = projection.limits.map(|limit| limit as f32);
    let [offset_x, offset_y] = projection.offset.map(|offset| offset as f32);
    if limit_y > 0.0 && height > 0.0 {
        let length = (height * height / (height + limit_y)).max(BAR * 2.0);
        let top = content.top() + (height - length) * offset_y / limit_y;
        painter.rect_filled(
            Rect::from_min_size(pos2(content.right() - BAR - 1.0, top), vec2(BAR, length)),
            BAR / 2.0,
            color,
        );
    }
    if limit_x > 0.0 && width > 0.0 {
        let length = (width * width / (width + limit_x)).max(BAR * 2.0);
        let left = content.left() + (width - length) * offset_x / limit_x;
        painter.rect_filled(
            Rect::from_min_size(pos2(left, content.bottom() - BAR - 1.0), vec2(length, BAR)),
            BAR / 2.0,
            color,
        );
    }
}

fn relative_rect(viewport: Rect, position: [f64; 4]) -> Rect {
    let [left, bottom, width, height] = position.map(|value| value as f32);
    Rect::from_min_size(
        pos2(viewport.left() + left, viewport.bottom() - bottom - height),
        vec2(width, height),
    )
}

fn panel_content(panel: Rect, frame: &AppControlFrame) -> Rect {
    let [left, top, right, bottom] = frame.panel_content_insets().map(|inset| inset as f32);
    Rect::from_min_max(
        pos2(panel.left() + left, panel.top() + top),
        pos2(panel.right() - right, panel.bottom() - bottom),
    )
}

#[allow(clippy::too_many_arguments)]
fn paint_clipped(
    ui: &mut egui::Ui,
    rect: Rect,
    ancestor_clip: Rect,
    layer: Id,
    frame: &AppControlFrame,
    interactive: bool,
    colors: &ControlColors,
    icon_texture: IconTexture<'_>,
) -> Option<AppControlActivation> {
    // Keep the component anchored to the figure even when only part is on
    // screen. The exact clipped rectangle also bounds its hit target.
    let clip = rect.intersect(ancestor_clip).intersect(ui.clip_rect());
    if clip.width() <= 0.0 || clip.height() <= 0.0 {
        return None;
    }
    let label = matches!(frame.kind, AppControlKind::Label);
    let radio = matches!(frame.kind, AppControlKind::RadioButton { .. });
    let marked_choice = radio || matches!(frame.kind, AppControlKind::CheckBox { .. });
    let panel = frame.kind.has_panel_body();
    let pressed = matches!(frame.kind, AppControlKind::StateButton { value: true });
    let response = (frame.kind.is_pressable() && interactive && frame.takes_input())
        .then(|| ui.interact(clip, layer.with(frame.slot), Sense::click()));
    // A released state button uses the outline face; a pressed state button
    // and a push button use the filled face.
    let outline_face = matches!(frame.kind, AppControlKind::StateButton { value: false });
    let button_fill = if outline_face {
        if frame.enabled && response.as_ref().is_some_and(|response| response.hovered()) {
            colors.strip
        } else {
            colors.field
        }
    } else if pressed
        || (frame.enabled
            && response
                .as_ref()
                .is_some_and(|response| response.is_pointer_button_down_on()))
    {
        colors.pressed
    } else if frame.enabled && response.as_ref().is_some_and(|response| response.hovered()) {
        colors.hovered
    } else {
        colors.fill
    };
    let style = &CONTROL_STYLE;
    // Chrome strokes and the focus ring may reach past the control's own
    // rectangle; they stay inside the ancestors' clip. Text keeps `clip`.
    let chrome_clip = rect
        .expand(style.focus_width + 1.0)
        .intersect(ancestor_clip)
        .intersect(ui.clip_rect());
    let mut painter = ui.painter().with_clip_rect(chrome_clip);
    if frame.kind.has_styled_text() && !frame.enabled {
        painter.multiply_opacity(0.5);
    }
    if panel {
        let radius = style.panel_radius;
        painter.rect_filled(
            rect,
            radius,
            frame.background_color.map_or(colors.panel, rgb),
        );
        // Keep the whole outline inside the panel's cell: a grid clips each
        // cell to its rectangle, which hid the right and bottom edges.
        paint_panel_border(
            &painter,
            rect.shrink(1.0),
            radius,
            &frame.panel_border,
            colors.stroke,
        );
    } else if marked_choice {
        if let Some(color) = frame.background_color {
            painter.rect_filled(rect, 0.0, rgb(color));
        }
        let size = check_mark_extent(frame)
            .min(rect.height())
            .min(rect.width());
        let mark = Rect::from_min_size(
            pos2(rect.left(), rect.center().y - size * 0.5),
            vec2(size, size),
        );
        let checked = frame.kind.value() == Some(true);
        if radio {
            // The Desktop's radio item: a primary-bordered circle with a
            // primary dot when selected.
            let radius = size * 0.5;
            painter.circle_filled(mark.center(), radius, colors.field);
            painter.circle_stroke(
                mark.center(),
                radius - 0.5,
                egui::Stroke::new(1.0_f32, colors.fill),
            );
            if checked {
                painter.circle_filled(mark.center(), radius * 0.45, colors.fill);
            }
        } else {
            let radius = style.small_radius;
            painter.rect_filled(
                mark,
                radius,
                if checked { colors.fill } else { colors.field },
            );
            painter.rect_stroke(
                mark,
                radius,
                egui::Stroke::new(1.0_f32, colors.fill),
                crate::overlay::OUTLINE_STROKE_KIND,
            );
        }
        if !radio && checked {
            let at = |x, y| mark.min + vec2(x * size, y * size);
            let stroke = egui::Stroke::new((size * 0.12).max(1.0), colors.button_text);
            painter.line_segment([at(0.20, 0.49), at(0.42, 0.73)], stroke);
            painter.line_segment([at(0.42, 0.73), at(0.80, 0.26)], stroke);
        }
    } else if !label {
        let radius = style.button_radius;
        painter.rect_filled(
            rect,
            radius,
            frame.background_color.map_or(button_fill, rgb),
        );
        if outline_face {
            painter.rect_stroke(
                rect,
                radius,
                egui::Stroke::new(1.0_f32, colors.input),
                egui::StrokeKind::Inside,
            );
        }
        if response.as_ref().is_some_and(egui::Response::has_focus) {
            painter.rect_stroke(
                rect.expand(style.focus_width),
                radius + style.focus_width,
                egui::Stroke::new(style.focus_width, colors.ring),
                crate::overlay::OUTLINE_STROKE_KIND,
            );
        }
    } else if let Some(color) = frame.background_color {
        painter.rect_filled(rect, 0.0, rgb(color));
    }
    // A button's default text pairs with its default face; a button the
    // user recolored keeps the ordinary text color.
    let pressable_face =
        !label && !marked_choice && !panel && !outline_face && frame.background_color.is_none();
    let color = if label {
        rgb(frame.label_font_color(|| colors.text_srgb))
    } else {
        frame.font_color.map_or(
            if pressable_face {
                colors.button_text
            } else {
                colors.text
            },
            rgb,
        )
    };
    let text_left = rect.left() + check_mark_gutter(frame);
    if text_left < rect.right() {
        let text_rect = Rect::from_min_max(pos2(text_left, rect.top()), rect.max);
        let text_painter = painter.with_clip_rect(clip);
        let galley = control_galley(&text_painter, frame, color, Some(rect.width()));
        let bounds = styled_text_bounds(frame, &galley);
        let mut origin = control_text_origin(text_rect, frame, bounds);
        let button = matches!(
            frame.kind,
            AppControlKind::PushButton | AppControlKind::StateButton { .. }
        );
        let icon = frame.icon.as_ref().filter(|_| button).and_then(|icon| {
            let padding = control_padding(frame);
            let content = rect.shrink2(vec2(padding, 2.0));
            let text = (!frame.text.is_empty())
                .then(|| bounds.translate(origin.to_vec2()))
                .filter(|text| text.width() > 0.0);
            app_button_icon::place(frame, content, text).map(|placed| (icon, placed))
        });
        if let Some((icon, placed)) = &icon {
            origin += placed.text_offset;
            if placed.behind_text {
                app_button_icon::paint(&text_painter, icon, placed.icon, icon_texture);
            }
        }
        for &offset in control_text_fills(frame, galley_font(&galley)) {
            text_painter.galley(origin + offset, galley.clone(), color);
        }
        if let Some((icon, placed)) = icon.filter(|(_, placed)| !placed.behind_text) {
            app_button_icon::paint(&text_painter, icon, placed.icon, icon_texture);
        }
    }
    // State changes are performed by the Runtime owner. Painting a pressed
    // appearance never writes a value or fires a callback on its own.
    response
        .is_some_and(|response| response.clicked_by(egui::PointerButton::Primary))
        .then_some(AppControlActivation {
            slot: frame.slot,
            choice: None,
        })
}

fn control_text_origin(rect: Rect, frame: &AppControlFrame, galley_rect: Rect) -> Pos2 {
    let padding = control_padding(frame);
    let x = match frame.alignment {
        AppTextAlignment::Left => rect.left() + padding,
        AppTextAlignment::Center => rect.center().x,
        AppTextAlignment::Right => rect.right() - padding,
    };
    let (y, vertical) = if frame.kind.has_panel_body() {
        (
            rect.top() + 4.0 + control_points(frame) * 0.5,
            Align::Center,
        )
    } else {
        match frame.label_text_style.vertical_alignment {
            AppVerticalAlignment::Top => (rect.top(), Align::Min),
            AppVerticalAlignment::Center => (rect.center().y, Align::Center),
            AppVerticalAlignment::Bottom => (rect.bottom(), Align::Max),
        }
    };
    // The galley aligns individual lines around its own origin. Offset its
    // actual bounds to anchor the entire text without changing the clip.
    let anchor = Align2([horizontal_alignment(frame.alignment), vertical]);
    anchor.anchor_size(pos2(x, y), galley_rect.size()).min - galley_rect.min.to_vec2()
}

fn horizontal_alignment(alignment: AppTextAlignment) -> Align {
    match alignment {
        AppTextAlignment::Left => Align::Min,
        AppTextAlignment::Center => Align::Center,
        AppTextAlignment::Right => Align::Max,
    }
}

fn control_padding(frame: &AppControlFrame) -> f32 {
    if matches!(
        frame.kind,
        AppControlKind::Label | AppControlKind::CheckBox { .. }
    ) {
        0.0
    } else {
        6.0
    }
}

fn check_mark_extent(frame: &AppControlFrame) -> f32 {
    if matches!(
        frame.kind,
        AppControlKind::CheckBox { .. } | AppControlKind::RadioButton { .. }
    ) {
        (control_points(frame) + 2.0).clamp(6.0, 18.0)
    } else {
        0.0
    }
}

fn check_mark_gutter(frame: &AppControlFrame) -> f32 {
    let extent = check_mark_extent(frame);
    if extent > 0.0 {
        extent + 5.0
    } else {
        0.0
    }
}

fn is_bold(frame: &AppControlFrame) -> bool {
    frame.label_text_style.font_weight == AppFontWeight::Bold
}

/// The text size a host paints for a control: the user's FontSize, or the
/// documented default FontSize (12) when FontSize was never set.
pub(crate) fn control_points(frame: &AppControlFrame) -> f32 {
    if frame.font_size_set {
        frame.points as f32
    } else {
        CONTROL_STYLE.text_size
    }
}

/// Buttons and tabs use the Desktop's medium weight unless the text is bold.
/// The UI font has a medium face; other fonts get a second fill.
fn control_text_fills(frame: &AppControlFrame, font: Option<&FontId>) -> &'static [Vec2] {
    // The UI font has medium and semibold faces; other fonts get extra fills.
    if font.is_some_and(crate::overlay::ui_font::is_ui_face) {
        crate::overlay::text_fill_offsets(false)
    } else if !is_bold(frame) && frame.kind.is_button() {
        crate::overlay::medium_text_fill_offsets()
    } else {
        crate::overlay::text_fill_offsets(is_bold(frame))
    }
}

fn text_fill_expansion(frame: &AppControlFrame, font: Option<&FontId>) -> Vec2 {
    control_text_fills(frame, font)
        .iter()
        .copied()
        .fold(Vec2::ZERO, |extent, offset| extent.max(offset))
}

/// The font a control galley was laid out with.
fn galley_font(galley: &egui::Galley) -> Option<&FontId> {
    galley
        .job
        .sections
        .first()
        .map(|section| &section.format.font_id)
}

fn styled_text_bounds(frame: &AppControlFrame, galley: &egui::Galley) -> Rect {
    let mut bounds = galley.rect;
    if !galley.is_empty() {
        bounds.max += text_fill_expansion(frame, galley_font(galley));
    }
    bounds
}

/// The font a control's text paints with: its FontName when set (resolved
/// in the context's font registry), otherwise the UI font, in the medium face
/// for `medium` text. Size is [`control_points`].
pub(crate) fn control_font(ctx: &egui::Context, frame: &AppControlFrame, medium: bool) -> FontId {
    match frame.label_text_style.font_name.as_deref() {
        Some(name) => FontId::new(
            control_points(frame),
            crate::overlay::resolve_font_family(ctx, name),
        ),
        None if is_bold(frame) => {
            crate::overlay::ui_font::control_bold_font(ctx, control_points(frame))
        }
        None => crate::overlay::ui_font::control_font(ctx, control_points(frame), medium),
    }
}

/// Painting and fit sizing use the same selected font, padding and wrapped
/// line layout. Color does not change the metrics.
fn control_galley(
    painter: &egui::Painter,
    frame: &AppControlFrame,
    color: Color32,
    allocated_width: Option<f32>,
) -> std::sync::Arc<egui::Galley> {
    let font = control_font(
        painter.ctx(),
        frame,
        !is_bold(frame) && frame.kind.is_button(),
    );
    // Panel titles take FontAngle as styled control text does.
    if frame.kind.has_styled_text() || frame.kind.has_panel_body() {
        let wrap_width = allocated_width
            .filter(|_| frame.wrap)
            .map_or(f32::INFINITY, |width| {
                (width
                    - 2.0 * control_padding(frame)
                    - check_mark_gutter(frame)
                    - text_fill_expansion(frame, Some(&font)).x)
                    .max(1.0)
            });
        let interpreter = frame
            .label_text_style
            .interpreter
            .filter(|interpreter| *interpreter != crate::plots::text_markup::TextInterpreter::None);
        if let Some(interpreter) = interpreter {
            // uilabel Interpreter: the shared markup layout, with the
            // label's font as the base and its bold face for bold runs.
            let ctx = painter.ctx();
            let mut base = crate::overlay::text_markup::MarkupBase::new(font.size, color, false);
            base.italic = frame.label_text_style.italic;
            base.family = font.family.clone();
            base.bold_family =
                Some(crate::overlay::ui_font::control_bold_font(ctx, font.size).family);
            let markup = crate::overlay::text_markup::parsed(ctx, &frame.text, interpreter);
            return crate::overlay::text_markup::layout(
                ctx,
                &markup,
                &base,
                horizontal_alignment(frame.alignment),
                wrap_width,
            )
            .0;
        }
        let mut job = egui::text::LayoutJob::simple(frame.text.clone(), font, color, wrap_width);
        job.halign = horizontal_alignment(frame.alignment);
        job.sections[0].format.italics = frame.label_text_style.italic;
        return painter.layout_job(job);
    }
    if let Some(width) = allocated_width.filter(|_| frame.wrap) {
        painter.layout(
            frame.text.clone(),
            font,
            color,
            (width - control_padding(frame) * 2.0).max(1.0),
        )
    } else {
        painter.layout_no_wrap(frame.text.clone(), font, color)
    }
}

fn measure_control(
    painter: &egui::Painter,
    frame: &AppControlFrame,
    query: GridMeasure,
) -> Option<f64> {
    match frame.kind {
        AppControlKind::Label
        | AppControlKind::PushButton
        | AppControlKind::StateButton { .. }
        | AppControlKind::CheckBox { .. }
        | AppControlKind::RadioButton { .. } => {
            let width = match query {
                GridMeasure::NaturalWidth => None,
                GridMeasure::HeightAtWidth(width) => Some(width as f32),
            };
            let galley = control_galley(painter, frame, Color32::WHITE, width);
            let mut size = styled_text_bounds(frame, &galley).size();
            if matches!(
                frame.kind,
                AppControlKind::PushButton | AppControlKind::StateButton { .. }
            ) {
                size = app_button_icon::natural_extent(frame, size);
            }
            Some(match query {
                GridMeasure::NaturalWidth => {
                    f64::from(size.x + 2.0 * control_padding(frame) + check_mark_gutter(frame))
                }
                GridMeasure::HeightAtWidth(_) => f64::from(size.y.max(check_mark_extent(frame))),
            })
        }
        AppControlKind::Panel | AppControlKind::ButtonGroup | AppControlKind::TabGroup { .. } => {
            Some(match query {
                GridMeasure::NaturalWidth => frame.position[2],
                GridMeasure::HeightAtWidth(_) => frame.position[3],
            })
        }
        _ => None,
    }
}

/// Paint a panel border (R2026a Panel BorderType, BorderWidth, BorderColor,
/// HighlightColor). 'line' strokes the rounded box in BorderColor; etched
/// borders draw a shadow and a highlight line one width apart; beveled
/// borders light two sides and shade the other two.
fn paint_panel_border(
    painter: &egui::Painter,
    rect: Rect,
    radius: f32,
    border: &crate::plots::app_control::AppPanelBorder,
    theme: Color32,
) {
    use crate::plots::app_control::AppBorderType;
    let width = border.width as f32;
    if border.border_type == AppBorderType::None || width <= 0.0 {
        return;
    }
    let shadow = border.color.map_or(theme, rgb);
    let highlight = border.highlight.map_or(Color32::WHITE, rgb);
    let inside = egui::StrokeKind::Inside;
    match border.border_type {
        AppBorderType::None => {}
        AppBorderType::Line => {
            painter.rect_stroke(
                rect,
                radius,
                egui::Stroke::new(width, shadow),
                crate::overlay::OUTLINE_STROKE_KIND,
            );
        }
        AppBorderType::EtchedIn | AppBorderType::EtchedOut => {
            let (outer, inner) = if border.border_type == AppBorderType::EtchedIn {
                (shadow, highlight)
            } else {
                (highlight, shadow)
            };
            painter.rect_stroke(rect, radius, egui::Stroke::new(width, outer), inside);
            painter.rect_stroke(
                rect.shrink(width),
                radius,
                egui::Stroke::new(width, inner),
                inside,
            );
        }
        AppBorderType::BeveledIn | AppBorderType::BeveledOut => {
            let (top_left, bottom_right) = if border.border_type == AppBorderType::BeveledIn {
                (shadow, highlight)
            } else {
                (highlight, shadow)
            };
            let half = width * 0.5;
            let r = rect.shrink(half);
            let lit = egui::Stroke::new(width, top_left);
            let dark = egui::Stroke::new(width, bottom_right);
            painter.line_segment([r.left_bottom(), r.left_top()], lit);
            painter.line_segment([r.left_top(), r.right_top()], lit);
            painter.line_segment([r.right_top(), r.right_bottom()], dark);
            painter.line_segment([r.right_bottom(), r.left_bottom()], dark);
        }
    }
}

fn rgb([r, g, b]: [f64; 3]) -> Color32 {
    let byte = |channel: f64| (channel * 255.0).round() as u8;
    Color32::from_rgb(byte(r), byte(g), byte(b))
}

/// Desktop design tokens for one light/dark mode, as sRGB.
struct ControlTokens {
    background: [u8; 3],
    primary: [u8; 3],
    primary_foreground: [u8; 3],
    muted: [u8; 3],
    muted_foreground: [u8; 3],
    border: [u8; 3],
    input: [u8; 3],
    ring: [u8; 3],
}

/// The default look of app controls on every host, in one table. The values
/// follow the RunMat Desktop's own controls (its CSS design tokens and its
/// button, input and tabs components). Properties a user sets, such as
/// BackgroundColor, FontColor, FontName and FontSize, replace these
/// defaults; a Figure's Color still fills the Figure and its panels.
pub(crate) struct ControlStyle {
    light: ControlTokens,
    dark: ControlTokens,
    /// Corner radius of push and state buttons (points).
    pub(crate) button_radius: f32,
    /// Corner radius of edit fields, tooltips and tab strips (points).
    pub(crate) field_radius: f32,
    /// Corner radius of check marks and tab buttons (points).
    pub(crate) small_radius: f32,
    /// Corner radius of panels and button groups (points).
    pub(crate) panel_radius: f32,
    /// Inset of tab buttons inside the tab strip (points).
    pub(crate) tab_inset: f32,
    /// Horizontal padding on each side of a tab label (points): the
    /// Desktop's `px-3` tab triggers.
    pub(crate) tab_padding: f32,
    /// Width of the keyboard focus ring (points).
    pub(crate) focus_width: f32,
    /// Control text size when the user has not set FontSize (points): the
    /// documented default FontSize of app components (12).
    pub(crate) text_size: f32,
    /// Menu rows (uimenu, uicontextmenu) keep the Desktop's menu text size;
    /// menus have no FontSize property.
    pub(crate) menu_text_size: f32,
    /// How far hover and press move a button face toward the background.
    hover_mix: f32,
    pressed_mix: f32,
    /// Dark edit fields fill with the input token at this opacity over the
    /// Figure surface, the Desktop's `dark:bg-input/30` inputs. Light edit
    /// fields fill with the background token.
    dark_input_fill: f32,
}

pub(crate) const CONTROL_STYLE: ControlStyle = ControlStyle {
    light: ControlTokens {
        background: [255, 255, 255],
        primary: [23, 23, 23],
        primary_foreground: [250, 250, 250],
        muted: [245, 245, 245],
        muted_foreground: [115, 115, 115],
        border: [229, 229, 229],
        input: [229, 229, 229],
        ring: [10, 10, 10],
    },
    dark: ControlTokens {
        background: [9, 9, 11],
        primary: [244, 244, 245],
        primary_foreground: [24, 24, 27],
        muted: [24, 24, 27],
        muted_foreground: [161, 161, 170],
        border: [39, 39, 42],
        input: [63, 63, 70],
        ring: [212, 212, 216],
    },
    button_radius: 4.0,
    field_radius: 6.0,
    small_radius: 4.0,
    panel_radius: 8.0,
    tab_inset: 4.0,
    tab_padding: 12.0,
    focus_width: 2.0,
    text_size: crate::plots::app_control::DEFAULT_APP_CONTROL_TEXT_POINTS,
    menu_text_size: 14.0,
    hover_mix: 0.10,
    pressed_mix: 0.20,
    dark_input_fill: 0.30,
};

/// Opaque component colors for the effective Figure palette, from
/// [`CONTROL_STYLE`]. The plot overlay clears egui's widget fills so the plot
/// shows through, so app components draw their own chrome.
#[derive(Clone, Copy)]
pub(crate) struct ControlColors {
    fill: Color32,
    hovered: Color32,
    pressed: Color32,
    button_text: Color32,
    stroke: Color32,
    input: Color32,
    field: Color32,
    input_fill: Color32,
    panel: Color32,
    strip: Color32,
    strip_text: Color32,
    ring: Color32,
    text: Color32,
    text_srgb: [u8; 3],
}
impl ControlColors {
    pub(crate) fn from_palette(palette: &PlotThemeConfig) -> Self {
        let light = palette.base_figure_palette() == crate::styling::FigureThemeMode::Light;
        let tokens = if light {
            &CONTROL_STYLE.light
        } else {
            &CONTROL_STYLE.dark
        };
        let color = |[r, g, b]: [u8; 3]| Color32::from_rgb(r, g, b);
        let mix = |from: [u8; 3], to: [u8; 3], amount: f32| {
            color(std::array::from_fn(|index| {
                let from = f32::from(from[index]);
                (from + (f32::from(to[index]) - from) * amount).round() as u8
            }))
        };
        Self {
            fill: color(tokens.primary),
            hovered: mix(tokens.primary, tokens.background, CONTROL_STYLE.hover_mix),
            pressed: mix(tokens.primary, tokens.background, CONTROL_STYLE.pressed_mix),
            button_text: color(tokens.primary_foreground),
            stroke: color(tokens.border),
            input: color(tokens.input),
            field: color(tokens.background),
            input_fill: if light {
                color(tokens.background)
            } else {
                mix(
                    palette.container_background_srgb(),
                    tokens.input,
                    CONTROL_STYLE.dark_input_fill,
                )
            },
            // Panels take the Figure color, as a MATLAB panel does by default.
            panel: color(palette.container_background_srgb()),
            strip: color(tokens.muted),
            strip_text: color(tokens.muted_foreground),
            ring: color(tokens.ring),
            // Text keeps the Figure theme's text color, which labels and
            // fields share with axes text.
            text: color(palette.text_srgb()),
            text_srgb: palette.text_srgb(),
        }
    }

    /// Edit-field chrome for egui's text editor: the field radius, the input
    /// border and the focus ring.
    pub(crate) fn apply_field_visuals(&self, visuals: &mut egui::Visuals) {
        let radius = egui::CornerRadius::same(CONTROL_STYLE.field_radius as u8);
        for widget in [
            &mut visuals.widgets.inactive,
            &mut visuals.widgets.hovered,
            &mut visuals.widgets.active,
            &mut visuals.widgets.noninteractive,
        ] {
            widget.corner_radius = radius;
            widget.bg_stroke = egui::Stroke::new(1.0_f32, self.input);
        }
        visuals.selection.stroke = egui::Stroke::new(CONTROL_STYLE.focus_width, self.ring);
    }

    /// Colors for the Figure palette egui is currently painting with.
    pub(crate) fn for_visuals(visuals: &egui::Visuals) -> Self {
        Self::from_palette(
            &PlotThemeConfig::default().for_figure(if visuals.dark_mode {
                FigureThemeMode::Dark
            } else {
                FigureThemeMode::Light
            }),
        )
    }

    /// Menu chrome for egui's popups and menu rows: the popup radius,
    /// border and fill, and the row hover fill and radius.
    fn apply_menu_style(&self, ctx: &egui::Context, style: &mut egui::Style) {
        // Menu rows use the Desktop's menu text size and UI font.
        let font = crate::overlay::ui_font::control_font(ctx, CONTROL_STYLE.menu_text_size, false);
        for text_style in [egui::TextStyle::Body, egui::TextStyle::Button] {
            style.text_styles.insert(text_style, font.clone());
        }
        let visuals = &mut style.visuals;
        visuals.menu_corner_radius = egui::CornerRadius::same(CONTROL_STYLE.field_radius as u8);
        visuals.window_fill = self.field;
        visuals.panel_fill = self.field;
        visuals.window_stroke = egui::Stroke::new(1.0_f32, self.stroke);
        visuals.override_text_color = Some(self.text);
        let row = egui::CornerRadius::same(CONTROL_STYLE.small_radius as u8);
        for widget in [
            &mut visuals.widgets.hovered,
            &mut visuals.widgets.open,
            &mut visuals.widgets.active,
        ] {
            widget.weak_bg_fill = self.strip;
            widget.bg_fill = self.strip;
            widget.bg_stroke = egui::Stroke::NONE;
            widget.corner_radius = row;
            widget.fg_stroke.color = self.text;
        }
    }

    /// An edit field's fill and text color: the user's BackgroundColor and
    /// FontColor when set, otherwise the style defaults.
    pub(crate) fn edit_field_colors(&self, frame: &AppControlFrame) -> (Color32, Color32) {
        (
            frame.background_color.map_or(self.input_fill, rgb),
            frame.font_color.map_or(self.text, rgb),
        )
    }
}

#[cfg(test)]
#[test]
fn control_text_uses_the_desktop_size_until_font_size_is_set() {
    let mut button = AppControlFrame::defaults(1, AppControlKind::PushButton);
    assert_eq!(
        button.points, 12.0,
        "FontSize still reads its MATLAB default"
    );
    assert_eq!(control_points(&button), CONTROL_STYLE.text_size);
    button.points = 9.0;
    button.font_size_set = true;
    assert_eq!(control_points(&button), 9.0);
}

#[cfg(test)]
#[test]
fn button_click_is_only_an_intent_on_an_interactive_control() {
    let mut panel = AppControlFrame::defaults(3, AppControlKind::Panel);
    panel.position = [30.0, 50.0, 120.0, 120.0];
    for kind in [
        AppControlKind::PushButton,
        AppControlKind::StateButton { value: false },
        AppControlKind::CheckBox { value: false },
        AppControlKind::RadioButton { value: false },
    ] {
        panel.kind = AppControlKind::Panel;
        let mut button = AppControlFrame::defaults(5, kind);
        button.parent_slot = Some(3);
        button.position = [90.0, 10.0, 40.0, 20.0];
        for (interactive, visible, enabled, location, accepted, secondary) in [
            (
                false,
                true,
                true,
                pos2(136.0, 222.0),
                false,
                Some(SecondaryTarget::AppControl(5)),
            ),
            (
                true,
                true,
                true,
                pos2(136.0, 222.0),
                true,
                Some(SecondaryTarget::AppControl(5)),
            ),
            (
                true,
                true,
                true,
                pos2(154.0, 222.0),
                false,
                Some(SecondaryTarget::Figure),
            ),
            (
                true,
                false,
                true,
                pos2(136.0, 222.0),
                false,
                Some(SecondaryTarget::Figure),
            ),
            (true, true, false, pos2(136.0, 222.0), false, None),
        ] {
            panel.visible = visible;
            button.enabled = enabled;
            let frames = [panel.clone(), button.clone()];
            let (activation, mut geometry, focused) =
                click_with_geometry(&frames, interactive, location, vec2(400.0, 300.0));
            assert_eq!(
                activation,
                accepted.then_some(AppControlActivation {
                    slot: 5,
                    choice: None
                })
            );
            assert_eq!(focused, accepted.then_some(Id::new("fixture").with(5_u32)));
            geometry.secondary.set_viewport([0.0, 0.0, 400.0, 300.0]);
            assert_eq!(
                geometry.secondary.target([location.x, location.y]),
                secondary
            );
        }
        panel.kind = AppControlKind::ButtonGroup;
        panel.visible = true;
        button.enabled = true;
        if matches!(kind, AppControlKind::RadioButton { .. }) {
            // A grouped classic radio is selected through its group only.
            let mut selected = button.clone();
            selected.kind = AppControlKind::RadioButton { value: true };
            assert_eq!(
                click_at(&[panel.clone(), selected], true, pos2(136.0, 222.0)),
                None
            );
            assert_eq!(
                click_at(&[panel.clone(), button.clone()], true, pos2(136.0, 222.0)),
                None
            );
        } else {
            assert_eq!(
                click_at(&[panel.clone(), button.clone()], true, pos2(136.0, 222.0)),
                Some(AppControlActivation {
                    slot: 5,
                    choice: None
                })
            );
        }
        if kind.is_button() {
            let geometry = click_with_geometry(
                &[panel.clone(), button.clone()],
                true,
                pos2(136.0, 222.0),
                vec2(400.0, 300.0),
            )
            .1
            .get(5)
            .unwrap();
            assert_eq!(geometry.inner_position, Some(geometry.position));
        }
        assert_eq!(button.kind, kind);
    }

    let mut passive = AppControlFrame::defaults(7, AppControlKind::Label);
    passive.position = [100.0, 50.0, 50.0, 40.0];
    let location = pos2(135.0, 220.0);
    let mut geometry = click_with_geometry(
        &[panel.clone(), passive.clone()],
        false,
        location,
        vec2(400.0, 300.0),
    )
    .1;
    geometry.secondary.set_viewport([0.0, 0.0, 400.0, 300.0]);
    assert_eq!(
        geometry.secondary.target([location.x, location.y]),
        Some(SecondaryTarget::AppControl(7))
    );
    passive.enabled = false;
    let mut geometry =
        click_with_geometry(&[panel, passive], false, location, vec2(400.0, 300.0)).1;
    geometry.secondary.set_viewport([0.0, 0.0, 400.0, 300.0]);
    assert_eq!(
        geometry.secondary.target([location.x, location.y]),
        None,
        "disabled foreground blocks the eligible panel behind it"
    );
}

#[cfg(test)]
#[test]
fn tab_headers_and_selected_body_share_hierarchy() {
    let mut group = AppControlFrame::defaults(
        0,
        AppControlKind::TabGroup {
            location: TabLocation::Top,
            selected_slot: Some(1),
        },
    );
    group.position = [10.0, 40.0, 200.0, 180.0];
    let mut first = AppControlFrame::defaults(1, AppControlKind::Tab);
    first.parent_slot = Some(0);
    first.text = "Data".into();
    let mut second = AppControlFrame::defaults(2, AppControlKind::Tab);
    second.parent_slot = Some(0);
    second.text = "Plot".into();
    let mut first_button = AppControlFrame::defaults(3, AppControlKind::PushButton);
    first_button.parent_slot = Some(1);
    first_button.position = [20.0, 20.0, 60.0, 20.0];
    let mut second_button = AppControlFrame::defaults(4, AppControlKind::PushButton);
    second_button.parent_slot = Some(2);
    second_button.position = first_button.position;
    let mut frames = [group, first, second, first_button, second_button];
    assert_eq!(
        // Tabs are as wide as their labels and packed from the left:
        // "Plot" follows "Data", and the rest of the header is empty.
        click_at(&frames, true, pos2(100.0, 90.0)),
        Some(AppControlActivation {
            slot: 2,
            choice: None
        })
    );
    assert_eq!(click_at(&frames, true, pos2(190.0, 90.0)), None);
    assert_eq!(
        click_at(&frames, true, pos2(45.0, 225.0)),
        Some(AppControlActivation {
            slot: 3,
            choice: None
        })
    );
    frames[0].kind = AppControlKind::TabGroup {
        location: TabLocation::Top,
        selected_slot: Some(2),
    };
    assert_eq!(
        click_at(&frames, true, pos2(45.0, 225.0)),
        Some(AppControlActivation {
            slot: 4,
            choice: None
        })
    );
    assert!(click_at(&frames, false, pos2(45.0, 90.0)).is_none());
}

#[cfg(test)]
#[test]
fn grid_hit_targets_reflow_without_resizing_fixed_tracks() {
    use crate::plots::app_grid::{GridCell, GridSpec, GridTrack};

    let mut grid = AppControlFrame::defaults(0, AppControlKind::GridLayout);
    grid.grid = Some(GridSpec {
        rows: vec![GridTrack::Weighted(1.0)],
        columns: vec![
            GridTrack::Fixed(100.0),
            GridTrack::Weighted(2.0),
            GridTrack::Weighted(1.0),
        ],
        row_spacing: 0.0,
        column_spacing: 0.0,
        padding: [0.0; 4],
        scrollable: false,
    });
    let child = |slot: u8| {
        let mut frame = AppControlFrame::defaults(u32::from(slot), AppControlKind::PushButton);
        frame.parent_slot = Some(0);
        frame.grid_cell = Some(GridCell {
            row: [1, 1],
            column: [slot, slot],
        });
        frame
    };
    let frames = [grid, child(1), child(2), child(3)];
    let hit = |width, x| click_in_viewport(&frames, true, pos2(x, 80.0), vec2(width, 160.0));
    assert_eq!(
        hit(300.0, 50.0),
        Some(AppControlActivation {
            slot: 1,
            choice: None
        })
    );
    assert_eq!(
        hit(500.0, 50.0),
        Some(AppControlActivation {
            slot: 1,
            choice: None
        })
    );
    assert_eq!(
        hit(300.0, 110.0),
        Some(AppControlActivation {
            slot: 2,
            choice: None
        })
    );
    assert_eq!(
        hit(500.0, 110.0),
        Some(AppControlActivation {
            slot: 2,
            choice: None
        })
    );
    assert_eq!(
        hit(300.0, 250.0),
        Some(AppControlActivation {
            slot: 3,
            choice: None
        })
    );
    assert_eq!(
        hit(500.0, 250.0),
        Some(AppControlActivation {
            slot: 2,
            choice: None
        })
    );
    let sample = |width| click_with_geometry(&frames, true, pos2(50.0, 80.0), vec2(width, 160.0)).1;
    let narrow = sample(300.0);
    let wide = sample(500.0);
    assert_eq!(
        narrow.get(0).unwrap().inner_position,
        Some([0.0, 0.0, 300.0, 160.0])
    );
    assert_eq!(
        wide.get(0).unwrap().inner_position,
        Some([0.0, 0.0, 500.0, 160.0])
    );
    assert_eq!(narrow.get(1), wide.get(1));
    assert_eq!(wide.get(1).unwrap().position, [0.0, 0.0, 100.0, 160.0]);
    assert!(wide.get(2).unwrap().position[2] > narrow.get(2).unwrap().position[2]);
    assert!(wide.get(3).unwrap().position[0] > narrow.get(3).unwrap().position[0]);

    let palette = PlotThemeConfig::default();
    let light = palette.for_figure(FigureThemeMode::Light);
    let dark = palette.for_figure(FigureThemeMode::Dark);
    assert_ne!(
        light.container_background_srgb(),
        dark.container_background_srgb()
    );
    let paints_fill = |grid: &AppControlFrame, palette: &PlotThemeConfig, color: [u8; 3]| {
        let context = egui::Context::default();
        let viewport = Rect::from_min_size(pos2(0.0, 0.0), vec2(300.0, 180.0));
        let output = context.run(
            egui::RawInput {
                screen_rect: Some(viewport),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE)
                    .show(ctx, |ui| {
                        let id = ui.id();
                        paint_tree_with_editors(
                            ui,
                            viewport,
                            id,
                            std::slice::from_ref(grid),
                            &[],
                            &[],
                            palette,
                            &|_| None,
                            None,
                            false,
                            |_| {},
                            |_, _, _, _, _, _| false,
                            |_, _, _, _, _, _, _| {},
                        );
                    });
            },
        );
        output.shapes.iter().any(|clipped| {
            matches!(&clipped.shape, egui::Shape::Rect(rect)
                if rect.rect == viewport && rect.fill == Color32::from_rgb(color[0], color[1], color[2]))
        })
    };
    assert!(!paints_fill(
        &frames[0],
        &light,
        light.container_background_srgb()
    ));
    let mut themed = frames[0].clone();
    themed.grid_background_from_theme = true;
    assert!(paints_fill(
        &themed,
        &light,
        light.container_background_srgb()
    ));
    assert!(paints_fill(
        &themed,
        &dark,
        dark.container_background_srgb()
    ));
    themed.grid_background_from_theme = false;
    themed.background_color = Some([1.0, 0.0, 0.0]);
    assert!(paints_fill(&themed, &light, [255, 0, 0]));
    assert!(paints_fill(&themed, &dark, [255, 0, 0]));

    let measured_axes = |width: f32, visible: bool| {
        let context = egui::Context::default();
        let viewport = Rect::from_min_size(pos2(0.0, 0.0), vec2(width, 180.0));
        let mut grid = frames[0].clone();
        grid.visible = visible;
        let controls = [grid, frames[1].clone()];
        let axes = [(
            7,
            AppGridPlacement {
                parent_slot: 0,
                cell: GridCell {
                    row: [1, 1],
                    column: [2, 2],
                },
            },
        )];
        let mut cells = Vec::new();
        let _ = context.run(
            egui::RawInput {
                screen_rect: Some(viewport),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let id = ui.id();
                    cells = paint_tree_with_editors(
                        ui,
                        viewport,
                        id,
                        &controls,
                        &[],
                        &axes,
                        &palette,
                        &|_| None,
                        None,
                        false,
                        |_| {},
                        |_, _, _, _, _, _| false,
                        |_, _, _, _, _, _, _| {},
                    )
                    .grid_axes_cells()
                    .to_vec();
                });
            },
        );
        cells
    };
    let narrow_axes = measured_axes(300.0, true);
    let wide_axes = measured_axes(500.0, true);
    assert_eq!(narrow_axes.len(), 1);
    assert_eq!(narrow_axes[0].index, 7);
    assert_eq!(narrow_axes[0].outer.left(), wide_axes[0].outer.left());
    assert!(narrow_axes[0].outer.width() < wide_axes[0].outer.width());
    assert!(measured_axes(500.0, false).is_empty());

    let ordered_hit = |axes_on_top: bool| {
        use runmat_value::GraphicsGridChild;
        let context = egui::Context::default();
        let display = Rect::from_min_size(pos2(0.0, 0.0), vec2(300.0, 180.0));
        let mut grid = frames[0].clone();
        grid.background_color = Some([0.0, 0.0, 0.0]);
        grid.grid_child_order = vec![
            GraphicsGridChild::AppControl(1),
            GraphicsGridChild::UiAxes(7),
        ];
        if !axes_on_top {
            grid.grid_child_order.reverse();
        }
        let controls = [grid, frames[1].clone()];
        let axes = [(
            7,
            AppGridPlacement {
                parent_slot: 0,
                cell: GridCell {
                    row: [1, 1],
                    column: [1, 1],
                },
            },
        )];
        let mut hit = None;
        let _ = context.run(
            egui::RawInput {
                screen_rect: Some(display),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let id = ui.id();
                    let mut geometry = paint_tree_with_editors(
                        ui,
                        display,
                        id,
                        &controls,
                        &[],
                        &axes,
                        &palette,
                        &|_| None,
                        None,
                        true,
                        |_| {},
                        |_, _, _, _, _, _| false,
                        |_, _, _, _, _, _, _| {},
                    );
                    geometry.secondary.set_viewport([0.0, 0.0, 300.0, 180.0]);
                    let measured = geometry.grid_axes_cells()[0];
                    let inner = measured.outer.shrink(4.0);
                    geometry.secondary.measure_grid_axes(
                        measured.input.unwrap(),
                        7,
                        [inner.left(), inner.top(), inner.right(), inner.bottom()],
                        None,
                    );
                    hit = geometry.secondary.grid_axes_at([50.0, 80.0]);
                });
            },
        );
        hit
    };
    assert_eq!(ordered_hit(true), Some(7));
    assert_eq!(ordered_hit(false), None);

    // A real painted grid claims the blank cell, without stealing a
    // foreground child's hit. Release coordinates use its measured parent.
    {
        use crate::plots::app_geometry::{AppGeometrySurface, SecondaryContact, SecondaryContacts};
        use runmat_value::{GraphicsReceiverKind, GraphicsReceiverRef, GraphicsSceneLease};
        let context = egui::Context::default();
        let viewport = Rect::from_min_size(pos2(0.0, 0.0), vec2(300.0, 180.0));
        let surface = AppGeometrySurface::default();
        let figure = GraphicsReceiverRef::issued(GraphicsReceiverKind::Figure { figure: 42 }, 1);
        let scene = GraphicsSceneLease::candidate(42);
        let point = [270.0, 151.0];
        let screen = [310.0, 700.0];
        let publish = |contact: Option<SecondaryContact>| {
            let mut geometry = None;
            let _ = context.run(
                egui::RawInput {
                    screen_rect: Some(viewport),
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        geometry = Some(paint_tree(
                            ui,
                            viewport,
                            ui.id(),
                            &frames[..2],
                            true,
                            |_| {},
                        ));
                    });
                },
            );
            let mut geometry = geometry.expect("paint actual grid");
            geometry.secondary.set_viewport([0.0, 0.0, 300.0, 180.0]);
            assert_eq!(
                geometry.secondary.target(point),
                Some(SecondaryTarget::AppControl(0))
            );
            assert_eq!(
                geometry.secondary.target([50.0, 80.0]),
                Some(SecondaryTarget::AppControl(1))
            );
            geometry.secondary_contacts = SecondaryContacts::selected();
            if let Some(contact) = contact {
                geometry.secondary_contacts.push(contact);
                geometry
                    .secondary_contacts
                    .record_native_release(point, screen);
            }
            assert!(surface.presented(surface.begin(&figure, &scene).unwrap(), geometry));
        };
        publish(None);
        publish(Some(SecondaryContact::Press(point)));
        publish(Some(SecondaryContact::Release {
            point,
            clicked: true,
        }));
        let trigger = surface.take_context_trigger(&figure, &scene).unwrap();
        assert_eq!(trigger.target(), SecondaryTarget::AppControl(0));
        let interaction = trigger.interaction_coordinates().unwrap();
        assert_eq!(interaction.location, [270.0, 29.0]);
        assert_eq!(interaction.screen_location, screen);
        assert!(interaction.table.is_none());
    }

    {
        use crate::plots::app_geometry::{
            AppGeometrySurface, GridViewportBinding, GridViewportRead, GridViewportScene,
        };
        use crate::plots::app_grid::GridScrollEdge;
        use runmat_value::{GraphicsReceiverKind, GraphicsReceiverRef, GraphicsSceneLease};
        let context = egui::Context::default();
        let viewport = Rect::from_min_size(pos2(0.0, 0.0), vec2(280.0, 170.0));
        let surface = AppGeometrySurface::default();
        let figure = GraphicsReceiverRef::issued(GraphicsReceiverKind::Figure { figure: 43 }, 1);
        let grid_receiver = GraphicsReceiverRef::issued(
            GraphicsReceiverKind::AppControl {
                figure: 43,
                slot: 0,
            },
            2,
        );
        let scene = GraphicsSceneLease::candidate(43);
        let bindings = |figure: &GraphicsReceiverRef,
                        scene: &GraphicsSceneLease,
                        grid: &GraphicsReceiverRef,
                        parent: &GraphicsReceiverRef| {
            GridViewportScene::new(
                figure.clone(),
                scene.clone(),
                vec![GridViewportBinding::new(grid.clone(), parent.clone(), true)],
            )
            .unwrap()
        };
        let viewports = bindings(&figure, &scene, &grid_receiver, &figure);
        let begin = || {
            surface
                .begin_with_grid_viewports(&figure, &scene, Some(&viewports))
                .unwrap()
        };
        let in_view = |scene| {
            surface.read_grid_components_in_view(GridViewportRead {
                figure: &figure,
                scene,
                grid: &grid_receiver,
                components: &[
                    GraphicsGridChild::AppControl(1),
                    GraphicsGridChild::AppControl(2),
                    GraphicsGridChild::UiAxes(7),
                ],
            })
        };
        let mut grid = frames[0].clone();
        let spec = grid.grid.as_mut().unwrap();
        spec.rows = vec![GridTrack::Fixed(140.0); 2];
        spec.columns = vec![GridTrack::Fixed(160.0); 3];
        spec.scrollable = true;
        let mut last = child(2);
        last.grid_cell = Some(GridCell {
            row: [2, 2],
            column: [3, 3],
        });
        let controls = [grid, child(1), last];
        let axes = [(
            7,
            AppGridPlacement {
                parent_slot: 0,
                cell: GridCell {
                    row: [2, 2],
                    column: [2, 2],
                },
            },
        )];
        let paint_controls = |attempt: &AppGeometryAttempt,
                              controls: &[AppControlFrame],
                              axes: &[(usize, AppGridPlacement)],
                              viewport: Rect| {
            let mut observation = None;
            let _ = context.run(
                egui::RawInput {
                    screen_rect: Some(viewport),
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        let id = ui.id();
                        observation = Some(paint_tree_with_editors(
                            ui,
                            viewport,
                            id,
                            controls,
                            &[],
                            axes,
                            &palette,
                            &|_| None,
                            Some(attempt),
                            true,
                            |_| {},
                            |_, _, _, _, _, _| false,
                            |_, _, _, _, _, _, _| {},
                        ));
                    });
                },
            );
            let mut geometry = observation.unwrap();
            geometry.secondary.set_viewport([
                viewport.left(),
                viewport.top(),
                viewport.right(),
                viewport.bottom(),
            ]);
            for index in 0..geometry.grid_axes_cells().len() {
                let cell = geometry.grid_axes_cells()[index];
                if let Some(hit) = cell.input {
                    let inner = cell.outer.shrink(4.0);
                    geometry.secondary.measure_grid_axes(
                        hit,
                        cell.index,
                        [inner.left(), inner.top(), inner.right(), inner.bottom()],
                        None,
                    );
                }
            }
            geometry
        };
        let paint =
            |attempt: &AppGeometryAttempt| paint_controls(attempt, &controls, &axes, viewport);
        let submit = |attempt: AppGeometryAttempt| {
            let geometry = paint(&attempt);
            assert!(surface.presented(attempt, geometry));
            surface.read_grid_scroll(&figure, &scene, 0).unwrap()
        };
        let request = |command| {
            surface
                .begin_grid_scroll(&figure, &scene, &grid_receiver, command)
                .unwrap()
        };
        let initial = submit(begin());
        assert_eq!(initial.offset, [0.0, 0.0]);
        assert_eq!(initial.limits, [200.0, 110.0]);
        assert_eq!(in_view(&scene), Some(vec![1, 0, 1]));
        assert!(surface.read(&figure, &scene, 2).is_none());
        let repaint = begin();
        assert_eq!(in_view(&scene), Some(vec![1, 0, 1]));
        assert_eq!(surface.read_grid_scroll(&figure, &scene, 0), Some(initial));
        assert_eq!(submit(repaint), initial);
        assert!(surface
            .begin_grid_scroll(
                &figure,
                &scene,
                &grid_receiver,
                GridScrollCommand::Pixels { x: -1.0, y: 30.0 },
            )
            .is_none());
        assert_eq!(
            surface.read_grid_scroll(&figure, &scene, 0).unwrap(),
            initial
        );

        let attempt = request(GridScrollCommand::Pixels { x: 100.0, y: -30.0 });
        assert!(
            in_view(&scene).is_none(),
            "a scroll needs its own acknowledged paint"
        );
        let geometry = paint(&attempt);
        assert_eq!(
            geometry.get(2).unwrap().position,
            [220.0, -80.0, 160.0, 140.0]
        );
        assert_eq!(
            geometry.secondary.target([250.0, 130.0]),
            Some(SecondaryTarget::AppControl(2))
        );
        let chart = geometry.grid_axes_cells()[0];
        assert_eq!(
            chart.outer,
            Rect::from_min_size(pos2(60.0, 110.0), vec2(160.0, 140.0))
        );
        assert!(chart.clip.bottom() <= viewport.bottom());
        assert!(surface.presented(attempt, geometry));
        assert_eq!(
            surface.read_grid_scroll(&figure, &scene, 0).unwrap().offset,
            [100.0, 30.0]
        );

        let reveal = submit(request(GridScrollCommand::Reveal(
            GraphicsGridChild::AppControl(2),
        )));
        assert!(reveal.request_applied);
        assert_eq!(reveal.offset, [200.0, 110.0]);
        assert_eq!(in_view(&scene), Some(vec![0, 1, 1]));
        let top = GridScrollCommand::Edges {
            horizontal: None,
            vertical: Some(GridScrollEdge::Leading),
        };
        let abandoned = request(top);
        let abandoned_geometry = paint(&abandoned);
        let repaint = submit(begin());
        assert_eq!(repaint.offset, reveal.offset);
        assert!(!surface.presented(abandoned, abandoned_geometry));
        assert_eq!(submit(request(top)).offset, [200.0, 0.0]);
        let missing = submit(request(GridScrollCommand::Reveal(
            GraphicsGridChild::AppControl(9),
        )));
        assert!(!missing.request_applied);
        assert_eq!(missing.offset, [200.0, 0.0]);
        assert!(surface
            .begin_grid_scroll(
                &figure,
                &GraphicsSceneLease::candidate(43),
                &grid_receiver,
                top,
            )
            .is_none());
        assert_eq!(
            surface.read_grid_scroll(&figure, &scene, 0).unwrap().offset,
            missing.offset
        );

        // Physical wheel uses the acknowledged frontmost hit, including an
        // axes cell. Queue deltas without claiming an unpainted position.
        let point = [20.0, 150.0];
        let attempt = begin();
        let mut foreground = paint(&attempt);
        foreground.secondary.push([0.0, 140.0, 40.0, 169.0], None);
        assert!(surface.presented(attempt, foreground));
        assert!(!surface.queue_grid_wheel(&figure, &scene, point, [0.0, 40.0]));
        submit(begin());
        assert_eq!(surface.grid_axes_at(point), Some(7));
        assert!(!surface.queue_grid_wheel(&figure, &scene, point, [0.0; 2]));
        assert!(!surface.queue_grid_wheel(&figure, &scene, [300.0, 150.0], [0.0, 40.0]));
        assert!(!surface.queue_grid_wheel(
            &figure,
            &GraphicsSceneLease::candidate(43),
            point,
            [0.0, 40.0],
        ));
        assert!(surface.queue_grid_wheel(&figure, &scene, point, [0.0, 40.0]));
        assert!(surface.queue_grid_wheel(&figure, &scene, point, [0.0, 1000.0]));
        assert!(!surface.queue_grid_wheel(&figure, &scene, point, [0.0, 10.0]));
        assert_eq!(
            surface.read_grid_scroll(&figure, &scene, 0).unwrap().offset,
            missing.offset
        );
        assert_eq!(submit(begin()).offset, [200.0, 110.0]);
        assert!(surface.queue_grid_wheel(&figure, &scene, point, [0.0, -40.0]));
        let superseded = begin();
        let superseded_geometry = paint(&superseded);
        surface.invalidate_grid_pointer_frame(&figure, &scene);
        assert!(!surface.presented(superseded, superseded_geometry));
        assert!(surface.read_grid_scroll(&figure, &scene, 0).is_none());
        assert_eq!(submit(begin()).offset, [200.0, 110.0]);

        use crate::plots::app_geometry::GridScrollRequest;
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        };
        let allowed = Arc::new(AtomicBool::new(true));
        let request = |command| {
            let allowed = allowed.clone();
            GridScrollRequest::new(
                figure.clone(),
                scene.clone(),
                grid_receiver.clone(),
                command,
                move || allowed.load(Ordering::Acquire),
            )
            .unwrap()
        };
        let corner = request(GridScrollCommand::Edges {
            horizontal: Some(GridScrollEdge::Leading),
            vertical: Some(GridScrollEdge::Leading),
        });
        assert!(surface.queue_programmatic_grid_scroll(&corner));
        assert!(!surface.did_present_programmatic_grid_scroll(&corner));
        let attempt = begin();
        assert!(attempt.grid_request_admits_paint(|| true));
        assert_eq!(submit(attempt).offset, [0.0; 2]);
        assert!(surface.did_present_programmatic_grid_scroll(&corner));
        assert!(!surface.queue_programmatic_grid_scroll(&corner));
        assert_eq!(submit(begin()).offset, [0.0; 2]);
        assert!(!surface.did_present_programmatic_grid_scroll(&corner));

        let cancelled = request(GridScrollCommand::Reveal(GraphicsGridChild::AppControl(2)));
        assert!(surface.queue_programmatic_grid_scroll(&cancelled));
        let attempt = begin();
        assert!(!attempt.grid_request_admits_paint(|| false));
        allowed.store(false, Ordering::Release);
        assert!(!attempt.grid_request_admits_paint(|| true));
        drop(attempt);
        assert_eq!(submit(begin()).offset, [0.0; 2]);
        assert!(!surface.did_present_programmatic_grid_scroll(&cancelled));

        // Reflow carries only accepted offsets, never hits or queued wheel
        // motion. The next paint measures and clamps against its real size.
        let trailing = GridScrollCommand::Edges {
            horizontal: Some(GridScrollEdge::Trailing),
            vertical: Some(GridScrollEdge::Trailing),
        };
        assert_eq!(
            submit(
                surface
                    .begin_grid_scroll(&figure, &scene, &grid_receiver, trailing)
                    .unwrap()
            )
            .offset,
            [200.0, 110.0]
        );
        assert!(surface.queue_grid_wheel(&figure, &scene, point, [-200.0, -110.0]));
        surface.invalidate_grid_reflow(&figure, &scene, true);
        assert!(surface.read_grid_scroll(&figure, &scene, 0).is_none());
        assert!(in_view(&scene).is_none());
        assert!(surface.grid_axes_at(point).is_none());
        assert!(!surface.queue_grid_wheel(&figure, &scene, point, [-1.0, -1.0]));
        let wider = Rect::from_min_size(viewport.min, vec2(400.0, 230.0));
        let attempt = begin();
        let geometry = paint_controls(&attempt, &controls, &axes, wider);
        assert!(surface.presented(attempt, geometry));
        let clamped = surface.read_grid_scroll(&figure, &scene, 0).unwrap();
        assert_eq!(clamped.limits, [80.0, 50.0]);
        assert_eq!(clamped.offset, clamped.limits);

        let present_scene = |scene: &GraphicsSceneLease,
                             grids: &GridViewportScene,
                             controls: &[AppControlFrame]| {
            let attempt = surface
                .begin_with_grid_viewports(&figure, scene, Some(grids))
                .unwrap();
            let geometry = paint_controls(&attempt, controls, &axes, viewport);
            assert!(surface.presented(attempt, geometry));
            surface.read_grid_scroll(&figure, scene, 0).unwrap()
        };
        let successor = GraphicsSceneLease::candidate(43);
        let next_viewports = bindings(&figure, &successor, &grid_receiver, &figure);
        surface.invalidate_grid_reflow(&figure, &scene, true);
        assert_eq!(
            present_scene(&successor, &next_viewports, &controls).offset,
            clamped.offset
        );
        assert!(!surface.queue_grid_wheel(&figure, &scene, point, [30.0, 30.0]));

        let parent = GraphicsReceiverRef::issued(
            GraphicsReceiverKind::AppControl {
                figure: 43,
                slot: 3,
            },
            3,
        );
        let mut panel = AppControlFrame::defaults(3, AppControlKind::Panel);
        panel.position = [0.0, 0.0, 280.0, 170.0];
        let mut moved = controls.to_vec();
        moved[0].parent_slot = Some(3);
        moved.push(panel);
        let reparented = GraphicsSceneLease::candidate(43);
        let new_parent_viewports = bindings(&figure, &reparented, &grid_receiver, &parent);
        surface.invalidate_grid_reflow(&figure, &successor, true);
        assert_eq!(
            present_scene(&reparented, &new_parent_viewports, &moved).offset,
            [0.0; 2]
        );
        let attempt = surface
            .begin_grid_scroll(&figure, &reparented, &grid_receiver, trailing)
            .unwrap();
        let geometry = paint_controls(&attempt, &moved, &axes, viewport);
        assert!(surface.presented(attempt, geometry));
        assert_ne!(
            surface
                .read_grid_scroll(&figure, &reparented, 0)
                .unwrap()
                .offset,
            [0.0; 2]
        );

        let reused = GraphicsReceiverRef::issued(grid_receiver.kind(), grid_receiver.generation());
        let forged = GridScrollRequest::new(
            figure.clone(),
            reparented.clone(),
            reused.clone(),
            trailing,
            || true,
        )
        .unwrap();
        assert!(!surface.queue_programmatic_grid_scroll(&forged));
        let replacement = GraphicsSceneLease::candidate(43);
        let replaced_viewports = bindings(&figure, &replacement, &reused, &parent);
        surface.invalidate_grid_reflow(&figure, &reparented, true);
        assert_eq!(
            present_scene(&replacement, &replaced_viewports, &moved).offset,
            [0.0; 2]
        );
        assert!(in_view(&replacement).is_none());

        let attempt = surface
            .begin_grid_scroll(&figure, &replacement, &reused, trailing)
            .unwrap();
        let geometry = paint_controls(&attempt, &moved, &axes, viewport);
        assert!(surface.presented(attempt, geometry));
        assert_ne!(
            surface
                .read_grid_scroll(&figure, &replacement, 0)
                .unwrap()
                .offset,
            [0.0; 2]
        );
        let another_figure = GraphicsReceiverRef::issued(figure.kind(), figure.generation());
        let another_scene = GraphicsSceneLease::candidate(43);
        let another_viewports = bindings(&another_figure, &another_scene, &reused, &parent);
        let attempt = surface
            .begin_with_grid_viewports(&another_figure, &another_scene, Some(&another_viewports))
            .unwrap();
        let geometry = paint_controls(&attempt, &moved, &axes, viewport);
        assert!(surface.presented(attempt, geometry));
        assert_eq!(
            surface
                .read_grid_scroll(&another_figure, &another_scene, 0)
                .unwrap()
                .offset,
            [0.0; 2]
        );

        let empty = GraphicsSceneLease::candidate(43);
        let empty_viewports = bindings(&figure, &empty, &grid_receiver, &figure);
        let attempt = surface
            .begin_with_grid_viewports(&figure, &empty, Some(&empty_viewports))
            .unwrap();
        let geometry = paint_controls(&attempt, &controls[..1], &[], viewport);
        assert!(surface.presented(attempt, geometry));
        assert_eq!(
            surface.read_grid_scroll(&figure, &empty, 0).unwrap().limits,
            [0.0; 2]
        );
        assert!(!surface.queue_grid_wheel(&figure, &empty, point, [0.0, 40.0]));
    }

    // Two equal-length overlapping spans used to distribute their deficits
    // in paint order. Reassigning Children then moved the measured cells.
    let overlapping = GridSpec {
        rows: vec![GridTrack::Fixed(32.0)],
        columns: vec![GridTrack::Fit; 3],
        row_spacing: 0.0,
        column_spacing: 0.0,
        padding: [0.0; 4],
        scrollable: false,
    };
    let cell = |column| GridCell {
        row: [1, 1],
        column,
    };
    let left = (cell([1, 2]), 100.0);
    let right = (cell([2, 3]), 100.0);
    for children in [[left, right], [right, left]] {
        let measured = overlapping
            .resolve(200.0, 32.0, children.into_iter(), |width, _| Some(*width))
            .unwrap();
        for (column, expected) in [
            (1, [0.0, 0.0, 50.0, 32.0]),
            (2, [50.0, 0.0, 75.0, 32.0]),
            (3, [125.0, 0.0, 25.0, 32.0]),
        ] {
            assert_eq!(measured.rect(cell([column, column])), Some(expected));
        }
    }

    let mut label_frames = frames.clone();
    label_frames[1].kind = AppControlKind::Label;
    let label = click_with_geometry(&label_frames, true, pos2(50.0, 80.0), vec2(500.0, 160.0))
        .1
        .get(1)
        .unwrap();
    assert_eq!(label.inner_position, Some(label.position));
    assert_eq!(label.position, [0.0, 0.0, 100.0, 160.0]);
    let label = &mut label_frames[1];
    let bounds = Rect::from_min_size(pos2(5.0, 10.0), vec2(100.0, 160.0));
    let galley = Rect::from_min_size(pos2(-20.0, 0.0), vec2(20.0, 30.0));
    label.alignment = AppTextAlignment::Right;
    for (alignment, origin) in [
        (AppVerticalAlignment::Top, pos2(105.0, 10.0)),
        (AppVerticalAlignment::Center, pos2(105.0, 75.0)),
        (AppVerticalAlignment::Bottom, pos2(105.0, 140.0)),
    ] {
        label.label_text_style.vertical_alignment = alignment;
        assert_eq!(control_text_origin(bounds, label, galley), origin);
    }
    label.text = "Styled label".into();
    let probe_text = |frame: &AppControlFrame, palette: &PlotThemeConfig| {
        let mut measured = None;
        let context = egui::Context::default();
        let mut fonts = egui::FontDefinitions::default();
        let registered = egui::FontFamily::Name("Fixture Mono".into());
        let monospace = fonts.families[&egui::FontFamily::Monospace].clone();
        fonts.families.insert(registered, monospace);
        context.set_fonts(fonts);
        let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(300.0, 200.0));
        let output = context.run(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |context| {
                egui::CentralPanel::default().show(context, |ui| {
                    measured = measure_control(ui.painter(), frame, GridMeasure::NaturalWidth);
                    assert!(paint_clipped(
                        ui,
                        bounds,
                        screen,
                        Id::new("label-weight"),
                        frame,
                        false,
                        &ControlColors::from_palette(palette),
                        &|_| None,
                    )
                    .is_none());
                });
            },
        );
        let positions = output
            .shapes
            .into_iter()
            .filter_map(|clipped| match clipped.shape {
                egui::Shape::Text(text) if text.galley.job.text == frame.text => Some((
                    text.pos,
                    text.galley.job.sections[0].format.font_id.family.clone(),
                    text.galley.job.sections[0].format.color,
                )),
                _ => None,
            })
            .collect::<Vec<_>>();
        (measured.unwrap(), positions)
    };
    let (normal_width, normal) = probe_text(label, &light);
    let (_, dark_text) = probe_text(label, &dark);
    let srgba = |[red, green, blue]: [u8; 3]| Color32::from_rgb(red, green, blue);
    assert_eq!(normal.len(), 1);
    assert_eq!(dark_text.len(), 1);
    assert_eq!(normal[0].2, srgba(light.text_srgb()));
    assert_eq!(dark_text[0].2, srgba(dark.text_srgb()));
    assert_ne!(normal[0].2, dark_text[0].2);
    label.font_color = Some([1.0, 136.0 / 255.0, 0.0]);
    assert_eq!(
        probe_text(label, &light).1[0].2,
        Color32::from_rgb(255, 136, 0)
    );
    assert_eq!(
        probe_text(label, &dark).1[0].2,
        Color32::from_rgb(255, 136, 0)
    );
    label.font_color = None;
    label.label_text_style.font_weight = AppFontWeight::Bold;
    let (bold_width, bold) = probe_text(label, &light);
    assert_eq!(bold.len(), 4);
    assert!(bold_width > normal_width);
    for ((position, _, _), &offset) in bold.iter().zip(crate::overlay::text_fill_offsets(true)) {
        assert!(((*position - bold[0].0) - offset).length() < 0.001);
    }
    label.label_text_style.font_weight = AppFontWeight::Normal;
    label.text = "iiiiiiiiii".into();
    let (proportional_width, proportional) = probe_text(label, &light);
    label.label_text_style.font_name = Some("fixture mono".into());
    let (named_width, named) = probe_text(label, &light);
    assert_eq!(named[0].1, egui::FontFamily::Name("Fixture Mono".into()));
    assert!(named_width > proportional_width);
    label.label_text_style.font_name = Some("Unavailable font".into());
    let (fallback_width, fallback) = probe_text(label, &light);
    assert_eq!(fallback_width, proportional_width);
    assert_eq!(fallback[0].1, proportional[0].1);
    use crate::core::interaction::{egui_raw_input_from_plot_events, Modifiers, PlotEvent};
    let mut disabled_label = AppControlFrame::defaults(0, AppControlKind::Label);
    disabled_label.position = [20.0, 20.0, 80.0, 22.0];
    disabled_label.enabled = false;
    disabled_label.tooltip = "Threshold\nSample count".into();
    let context = egui::Context::default();
    let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(300.0, 200.0));
    let shows_tooltip = |control: &AppControlFrame, events| {
        let output = context.run(
            egui_raw_input_from_plot_events(screen, 1.0, events),
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    paint_tree(
                        ui,
                        screen,
                        Id::new("tooltip-fixture"),
                        std::slice::from_ref(control),
                        false,
                        |_| panic!("hover cannot publish a control activation"),
                    );
                });
            },
        );
        output.shapes.iter().any(|clipped|
            matches!(&clipped.shape, egui::Shape::Text(text) if text.galley.job.text == control.tooltip)
        )
    };
    let hover = |x, y| PlotEvent::MouseMove {
        position: glam::Vec2::new(x, y),
        delta: glam::Vec2::ZERO,
        buttons: 0,
        modifiers: Modifiers::default(),
    };
    for kind in [
        AppControlKind::Label,
        AppControlKind::PushButton,
        AppControlKind::StateButton { value: true },
    ] {
        disabled_label.kind = kind;
        assert!(!shows_tooltip(&disabled_label, Vec::new()));
        assert!(shows_tooltip(&disabled_label, vec![hover(40.0, 163.0)]));
        assert!(!shows_tooltip(&disabled_label, vec![hover(160.0, 163.0)]));
        assert!(shows_tooltip(&disabled_label, vec![hover(40.0, 163.0)]));
        assert!(!shows_tooltip(&disabled_label, vec![PlotEvent::MouseLeave]));
    }

    let mut fitted = frames;
    let spec = fitted[0].grid.as_mut().unwrap();
    spec.rows = vec![GridTrack::Fit, GridTrack::Weighted(1.0)];
    spec.columns = vec![GridTrack::Fit, GridTrack::Weighted(1.0)];
    fitted[3].grid_cell = Some(GridCell {
        row: [2, 2],
        column: [1, 1],
    });
    fitted[1].text = "M".into();
    let target = |frames: &[AppControlFrame], x, y| {
        click_in_viewport(frames, true, pos2(x, y), vec2(400.0, 160.0))
    };
    assert_eq!(
        target(&fitted, 80.0, 9.0),
        Some(AppControlActivation {
            slot: 2,
            choice: None
        })
    );
    assert_eq!(
        target(&fitted, 15.0, 25.0),
        Some(AppControlActivation {
            slot: 3,
            choice: None
        })
    );
    fitted[1].points = 36.0;
    fitted[1].font_size_set = true;
    fitted[1].text = "WWWWWW".into();
    assert_eq!(
        target(&fitted, 80.0, 9.0),
        Some(AppControlActivation {
            slot: 1,
            choice: None
        })
    );
    assert_eq!(
        target(&fitted, 15.0, 25.0),
        Some(AppControlActivation {
            slot: 1,
            choice: None
        })
    );

    fitted[0].grid.as_mut().unwrap().columns[0] = GridTrack::Fixed(50.0);
    fitted[1].points = 12.0;
    fitted[1].text = "many words repeated ".repeat(20);
    assert_eq!(
        target(&fitted, 15.0, 70.0),
        Some(AppControlActivation {
            slot: 3,
            choice: None
        })
    );
    fitted[1].wrap = true;
    assert_eq!(
        target(&fitted, 15.0, 70.0),
        Some(AppControlActivation {
            slot: 1,
            choice: None
        })
    );

    let [mut outer, mut leaf, neighbor, below] = fitted;
    outer.grid.as_mut().unwrap().columns[0] = GridTrack::Fit;
    let mut nested = AppControlFrame::defaults(4, AppControlKind::GridLayout);
    nested.parent_slot = Some(0);
    nested.grid_cell = leaf.grid_cell;
    nested.grid = Some(GridSpec {
        rows: vec![GridTrack::Weighted(1.0)],
        columns: vec![GridTrack::Weighted(1.0), GridTrack::Fixed(30.0)],
        row_spacing: 0.0,
        column_spacing: 0.0,
        padding: [0.0; 4],
        scrollable: false,
    });
    leaf.parent_slot = Some(nested.slot);
    leaf.text = "M".into();
    leaf.wrap = false;
    let mut nested_frames = [outer, nested, leaf, neighbor, below];
    assert_eq!(
        target(&nested_frames, 80.0, 9.0),
        Some(AppControlActivation {
            slot: 2,
            choice: None
        })
    );
    nested_frames[2].points = 36.0;
    nested_frames[2].font_size_set = true;
    nested_frames[2].text = "WWWWWW".into();
    assert_eq!(
        target(&nested_frames, 80.0, 9.0),
        Some(AppControlActivation {
            slot: 1,
            choice: None
        })
    );
    assert_eq!(
        target(&nested_frames, 15.0, 25.0),
        Some(AppControlActivation {
            slot: 1,
            choice: None
        })
    );

    nested_frames[0].grid.as_mut().unwrap().columns[0] = GridTrack::Fixed(60.0);
    nested_frames[2].points = 12.0;
    nested_frames[2].text = "many words repeated ".repeat(20);
    assert_eq!(
        target(&nested_frames, 15.0, 70.0),
        Some(AppControlActivation {
            slot: 3,
            choice: None
        })
    );
    nested_frames[2].wrap = true;
    assert_eq!(
        target(&nested_frames, 15.0, 70.0),
        Some(AppControlActivation {
            slot: 1,
            choice: None
        })
    );
}

#[cfg(test)]
fn click_at(
    frames: &[AppControlFrame],
    interactive: bool,
    location: egui::Pos2,
) -> Option<AppControlActivation> {
    click_in_viewport(frames, interactive, location, vec2(400.0, 300.0))
}

#[cfg(test)]
fn click_in_viewport(
    frames: &[AppControlFrame],
    interactive: bool,
    location: egui::Pos2,
    dimensions: egui::Vec2,
) -> Option<AppControlActivation> {
    click_with_geometry(frames, interactive, location, dimensions).0
}

#[cfg(test)]
fn click_with_geometry(
    frames: &[AppControlFrame],
    interactive: bool,
    location: egui::Pos2,
    dimensions: egui::Vec2,
) -> (Option<AppControlActivation>, AppFrameGeometry, Option<Id>) {
    use egui::{Event, Modifiers, PointerButton, RawInput};
    let screen = Rect::from_min_size(pos2(0.0, 0.0), dimensions);
    let context = egui::Context::default();
    let frame = |events| {
        let mut activation = None;
        let mut geometry = AppFrameGeometry::default();
        let _ = context.run(
            RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    geometry = paint_tree(
                        ui,
                        screen,
                        Id::new("fixture"),
                        frames,
                        interactive,
                        |value| {
                            assert!(activation.replace(value).is_none());
                        },
                    );
                });
            },
        );
        (activation, geometry)
    };
    let event = |pressed| Event::PointerButton {
        pos: location,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    assert!(frame(Vec::new()).0.is_none());
    assert!(frame(vec![Event::PointerMoved(location), event(true)])
        .0
        .is_none());
    let (activation, geometry) = frame(vec![event(false)]);
    (
        activation,
        geometry,
        context.memory(|memory| memory.focused()),
    )
}

/// Applies the menu chrome of [`CONTROL_STYLE`] to an egui context while a
/// menu bar or context menu paints, and restores the previous style after.
pub(crate) struct MenuStyleScope {
    ctx: egui::Context,
    previous: std::sync::Arc<egui::Style>,
}

impl MenuStyleScope {
    pub(crate) fn push(ctx: &egui::Context, palette: &PlotThemeConfig) -> Self {
        let previous = ctx.style();
        let mut style = (*previous).clone();
        ControlColors::from_palette(palette).apply_menu_style(ctx, &mut style);
        ctx.set_style(style);
        Self {
            ctx: ctx.clone(),
            previous,
        }
    }
}

impl Drop for MenuStyleScope {
    fn drop(&mut self) {
        self.ctx.set_style(self.previous.clone());
    }
}

#[cfg(test)]
#[test]
fn normalized_panels_resolve_against_the_painted_parent() {
    let mut panel = AppControlFrame::defaults(3, AppControlKind::Panel);
    panel.text.clear();
    panel.position = [1.0, 1.0, 1.0, 1.0];
    panel.normalized_position = Some([0.1, 0.1, 0.5, 0.5]);
    let mut outside = AppControlFrame::defaults(4, AppControlKind::Panel);
    outside.text.clear();
    outside.position = [1.0, 1.0, 1.0, 1.0];
    outside.normalized_position = Some([-0.25, 0.75, 0.5, 0.5]);
    let frames = [panel, outside];
    let away = pos2(399.0, 299.0);
    let small = click_with_geometry(&frames, true, away, vec2(400.0, 300.0)).1;
    let large = click_with_geometry(&frames, true, away, vec2(800.0, 600.0)).1;
    assert_eq!(small.get(3).unwrap().position, [40.0, 30.0, 200.0, 150.0]);
    assert_eq!(large.get(3).unwrap().position, [80.0, 60.0, 400.0, 300.0]);
    // Outside [0 1]: partly off the Figure, still placed by the fraction.
    assert_eq!(
        large.get(4).unwrap().position,
        [-200.0, 450.0, 400.0, 300.0]
    );
}

#[cfg(test)]
#[test]
fn scrollable_panels_show_overflowing_children_from_the_top_left() {
    let mut panel = AppControlFrame::defaults(3, AppControlKind::Panel);
    panel.text.clear();
    panel.position = [0.0, 0.0, 200.0, 100.0];
    let mut button = AppControlFrame::defaults(5, AppControlKind::PushButton);
    button.parent_slot = Some(3);
    // Above the content box: hidden unless the panel scrolls.
    button.position = [10.0, 150.0, 50.0, 20.0];
    let [left, top, _, bottom] = panel.panel_content_insets().map(|inset| inset as f32);
    let content_height = 100.0 - top - bottom;
    // With the view at the top, the button's top edge meets the content top.
    let at = pos2(left + 30.0, 300.0 - 100.0 + top + 10.0);
    let hidden = click_with_geometry(
        &[panel.clone(), button.clone()],
        true,
        at,
        vec2(400.0, 300.0),
    );
    assert_eq!(
        hidden.0, None,
        "an unscrollable panel clips the button away"
    );
    panel.scrollable = true;
    let shown = click_with_geometry(
        &[panel.clone(), button.clone()],
        true,
        at,
        vec2(400.0, 300.0),
    );
    assert_eq!(
        shown.0,
        Some(AppControlActivation {
            slot: 5,
            choice: None
        })
    );
    // Position still reads in the panel's own coordinates.
    assert_eq!(shown.1.get(5).unwrap().position, [10.0, 150.0, 50.0, 20.0]);
    let content = Rect::from_min_size(pos2(0.0, 0.0), vec2(198.0, content_height));
    let extent = panel_scroll_extent(content, [button.clone()].iter());
    assert_eq!(extent[3], 170.0);
    let bottom_edge = panel_scroll_projection(
        content,
        extent,
        [0.0; 2],
        Some(GridScrollCommand::Edges {
            horizontal: None,
            vertical: Some(crate::plots::app_grid::GridScrollEdge::Trailing),
        }),
        None,
    );
    assert_eq!(bottom_edge.offset, [0.0, 170.0 - f64::from(content_height)]);
    let revealed = panel_scroll_projection(
        content,
        extent,
        bottom_edge.offset,
        Some(GridScrollCommand::Reveal(GraphicsGridChild::AppControl(5))),
        Some([10.0, 150.0, 50.0, 20.0]),
    );
    assert_eq!(revealed.offset, [0.0, 0.0]);
}

#[cfg(test)]
#[test]
fn default_label_text_follows_an_authored_figure_or_container_color() {
    let dark = PlotThemeConfig::default().for_figure(FigureThemeMode::Dark);
    let paint_label = |frames: &[AppControlFrame], figure_color: Option<[f64; 3]>| {
        let context = egui::Context::default();
        let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(400.0, 300.0));
        let output = context.run(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |context| {
                egui::CentralPanel::default().show(context, |ui| {
                    paint_tree_onto(
                        AppFrameGeometry::default(),
                        ui,
                        screen,
                        Id::new("label-backdrop"),
                        frames,
                        &[],
                        &[],
                        &dark,
                        figure_color,
                        &|_| None,
                        None,
                        false,
                        |_| {},
                        |_, _, _, _, _, _| false,
                        |_, _, _, _, _, _, _| {},
                    );
                });
            },
        );
        output
            .shapes
            .into_iter()
            .find_map(|clipped| match clipped.shape {
                egui::Shape::Text(text) if text.galley.job.text == "Two" => {
                    Some(text.galley.job.sections[0].format.color)
                }
                _ => None,
            })
            .expect("the label text paints")
    };
    let bytes = |color: Color32| [color.r(), color.g(), color.b()];
    let mut label = AppControlFrame::defaults(1, AppControlKind::Label);
    label.text = "Two".into();
    label.position = [20.0, 20.0, 140.0, 30.0];
    let theme_text = dark.text_srgb();
    // The theme Figure fill keeps the theme's text color.
    assert_eq!(
        bytes(paint_label(std::slice::from_ref(&label), None)),
        theme_text
    );
    // A light authored Figure Color under the dark theme turns text dark.
    let light_figure = [0.9, 0.95, 1.0];
    let on_figure = bytes(paint_label(
        std::slice::from_ref(&label),
        Some(light_figure),
    ));
    assert!(crate::overlay::contrast_ratio([230, 242, 255], on_figure) >= 4.5);
    assert_ne!(on_figure, theme_text);
    // A theme-filled panel between the label and the Figure keeps theme text.
    let mut panel = AppControlFrame::defaults(2, AppControlKind::Panel);
    panel.text.clear();
    panel.position = [0.0, 0.0, 300.0, 200.0];
    let mut in_panel = label.clone();
    in_panel.parent_slot = Some(2);
    let frames = [panel.clone(), in_panel.clone()];
    assert_eq!(bytes(paint_label(&frames, Some(light_figure))), theme_text);
    // A light authored panel color turns its label's text dark too.
    panel.background_color = Some([1.0, 1.0, 0.8]);
    let frames = [panel, in_panel];
    let on_panel = bytes(paint_label(&frames, None));
    assert!(crate::overlay::contrast_ratio([255, 255, 204], on_panel) >= 4.5);
    // An explicit FontColor always wins.
    label.font_color = Some([1.0, 1.0, 1.0]);
    assert_eq!(
        bytes(paint_label(
            std::slice::from_ref(&label),
            Some(light_figure)
        )),
        [255, 255, 255]
    );
}
