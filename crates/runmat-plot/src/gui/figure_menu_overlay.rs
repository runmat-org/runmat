//! Real menu-bar and popup layout shared by the native and web surfaces.

use crate::plots::app_geometry::{ContextPopup, MenuBranches, SelectedMenuMnemonic};
use crate::plots::menu_bar::{MenuBarFrame, MenuBarItem};
use egui::{Context, Id, PointerButton, Rect, Ui};

pub(super) type MenuWidgetEpoch = (u64, u64);

#[derive(Default)]
pub(super) struct MenuPaint {
    pub(super) leaves: u64,
    pub(super) branches: MenuBranches,
    pub(super) selected: Option<u32>,
    pub(super) mnemonic: Option<SelectedMenuMnemonic>,
    pub(super) regions: Vec<[f32; 4]>,
    pub(super) popup_drawn: bool,
    #[cfg(any(feature = "gui", all(target_arch = "wasm32", feature = "web")))]
    focus: Vec<Id>,
}

/// One path of the existing egui popup roots, shared by pointer and keyboard.
/// Its epoch belongs to the selected surface, never to a menu number alone.
#[derive(Default)]
pub(super) struct MenuWidgetState {
    epoch: Option<MenuWidgetEpoch>,
    path: MenuPath,
    regions: Vec<[f32; 4]>,
    #[cfg(any(feature = "gui", all(target_arch = "wasm32", feature = "web")))]
    focus: Vec<Id>,
}

impl MenuWidgetState {
    pub(super) fn bind_epoch(&mut self, epoch: Option<MenuWidgetEpoch>) {
        if self.epoch != epoch {
            *self = Self {
                epoch,
                ..Self::default()
            };
        }
    }

    pub(super) fn close(&mut self) {
        self.path.close();
    }

    #[cfg(any(feature = "gui", all(target_arch = "wasm32", feature = "web")))]
    pub(super) fn is_open(&self) -> bool {
        self.path.open.is_some()
    }

    #[cfg(any(feature = "gui", all(target_arch = "wasm32", feature = "web")))]
    pub(super) fn owns_focus(&self, ctx: &Context) -> bool {
        ctx.memory(|memory| memory.focused().is_some_and(|id| self.focus.contains(&id)))
    }
}

#[derive(Default)]
struct MenuPath {
    open: Option<Box<OpenBranch>>,
}

struct OpenBranch {
    slot: u32,
    widget: egui::menu::MenuRoot,
    nested: MenuPath,
    opened_by: OpenedBy,
}

#[derive(Clone, Copy)]
enum OpenedBy {
    Pointer,
    Mnemonic(SelectedMenuMnemonic),
}

impl MenuPath {
    fn close(&mut self) {
        self.open = None;
    }
}

pub(super) fn paint_menu_bar(
    ctx: &Context,
    bar: &MenuBarFrame,
    theme: &crate::styling::PlotThemeConfig,
    epoch: Option<MenuWidgetEpoch>,
    state: &mut MenuWidgetState,
    mnemonic: Option<SelectedMenuMnemonic>,
) -> Option<MenuPaint> {
    state.bind_epoch(epoch);
    let _style = crate::overlay::app_control::MenuStyleScope::push(ctx, theme);
    let viewport = ctx.screen_rect();
    if !viewport.is_positive()
        || !bar
            .items()
            .iter()
            .any(|item| item.parent_slot.is_none() && item.visible)
    {
        return None;
    }
    let mut paint = MenuPaint::default();
    let layout = MenuLayout::new(ctx, bar.items(), theme, epoch.is_some(), mnemonic);
    if layout.interactive
        && ctx.input(|input| {
            input.key_pressed(egui::Key::Escape)
                || (input.pointer.any_pressed()
                    && input.pointer.interact_pos().is_some_and(|point| {
                        !state.regions.iter().any(|rect| contains(*rect, point))
                    }))
        })
    {
        state.path.close();
    }
    let response = egui::TopBottomPanel::top("runmat_figure_menu_bar").show(ctx, |ui| {
        // A press from a retired renderer epoch cannot complete on a widget
        // with the same label or slot after replacement, clear or rebind.
        ui.push_id(("selected-menu-bar", epoch), |ui| {
            egui::menu::bar(ui, |ui| {
                paint_children(ui, &layout, &mut state.path, None, false, &mut paint);
            });
        });
    });
    let bar_rect = response.response.rect.intersect(viewport);
    if !bar_rect.is_positive() {
        return None;
    }
    if epoch.is_some() {
        state.regions.clone_from(&paint.regions);
        #[cfg(any(feature = "gui", all(target_arch = "wasm32", feature = "web")))]
        state.focus.clone_from(&paint.focus);
        record_region(&mut paint, bar_rect);
    }
    Some(paint)
}

fn contains([x0, y0, x1, y1]: [f32; 4], point: egui::Pos2) -> bool {
    point.x >= x0 && point.x <= x1 && point.y >= y0 && point.y <= y1
}

#[derive(Clone, Copy)]
struct MenuAppearance {
    foreground: [u8; 3],
    mnemonic_hints: bool,
}

impl MenuAppearance {
    fn resolve(
        ctx: &Context,
        items: &[MenuBarItem],
        theme: &crate::styling::PlotThemeConfig,
        interactive: bool,
    ) -> Self {
        let mnemonic_hints = interactive
            && ctx.input(|input| input.focused && input.modifiers.alt)
            && items.iter().all(|item| item.caption().mnemonic.is_some());
        Self {
            foreground: theme.text_srgb(),
            mnemonic_hints,
        }
    }
}

struct MenuLayout<'a> {
    items: &'a [MenuBarItem],
    interactive: bool,
    appearance: MenuAppearance,
    pointer_motion: bool,
    mnemonic: Option<SelectedMenuMnemonic>,
}

impl<'a> MenuLayout<'a> {
    fn new(
        ctx: &Context,
        items: &'a [MenuBarItem],
        theme: &crate::styling::PlotThemeConfig,
        interactive: bool,
        mnemonic: Option<SelectedMenuMnemonic>,
    ) -> Self {
        let pointer_motion = ctx.input(|input| input.pointer.delta().length_sq() > 0.0);
        Self {
            items,
            interactive,
            appearance: MenuAppearance::resolve(ctx, items, theme, interactive),
            pointer_motion,
            mnemonic: mnemonic.filter(|_| interactive),
        }
    }
}

fn paint_children(
    ui: &mut Ui,
    layout: &MenuLayout<'_>,
    path: &mut MenuPath,
    parent: Option<u32>,
    in_popup: bool,
    paint: &mut MenuPaint,
) {
    let mut branches = Vec::new();
    let mut hovering_leaf = false;
    for item in layout
        .items
        .iter()
        .filter(|item| item.parent_slot == parent && item.visible)
    {
        if item.separator && in_popup {
            ui.separator();
        }
        let children = layout
            .items
            .iter()
            .filter(|child| child.parent_slot == Some(item.slot));
        let is_leaf = children.clone().next().is_none();
        let active = item.enabled && layout.interactive;
        if active && children.clone().any(|child| child.visible) {
            let label = menu_label(ui, item, false, in_popup, layout.appearance);
            let mut button = egui::Button::new(label);
            if path
                .open
                .as_ref()
                .is_some_and(|open| open.slot == item.slot)
            {
                button = button.fill(ui.visuals().widgets.open.weak_bg_fill);
            }
            let response = with_tooltip(ui.add(button), &item.tooltip);
            let rect = response.rect.intersect(ui.clip_rect());
            if !ui.is_sizing_pass() && rect.is_positive() {
                paint.branches.painted |= 1_u64 << item.slot;
                #[cfg(any(feature = "gui", all(target_arch = "wasm32", feature = "web")))]
                paint.focus.push(response.id);
                record_region(paint, rect);
                branches.push((item.slot, response));
            }
            continue;
        }
        let label = menu_label(
            ui,
            item,
            item.checked && in_popup && is_leaf,
            false,
            layout.appearance,
        );
        if !layout.interactive {
            ui.add_enabled(item.enabled, egui::Label::new(label));
            continue;
        }
        let button = with_tooltip(
            ui.add_enabled(active && is_leaf, egui::Button::new(label)),
            &item.tooltip,
        );
        let rect = button.rect.intersect(ui.clip_rect());
        if active && is_leaf && !ui.is_sizing_pass() && rect.is_positive() {
            paint.leaves |= 1_u64 << item.slot;
            #[cfg(any(feature = "gui", all(target_arch = "wasm32", feature = "web")))]
            paint.focus.push(button.id);
            record_region(paint, rect);
            hovering_leaf |= button.hovered();
            if let Some(action) = layout
                .mnemonic
                .filter(|action| !action.branch && action.slot == item.slot)
            {
                paint.mnemonic = Some(action);
            } else if layout.mnemonic.is_none()
                && button.clicked_by(PointerButton::Primary)
                && paint.selected.is_none()
            {
                paint.selected = Some(item.slot);
            }
        }
    }
    if ui.is_sizing_pass() {
        return;
    }

    if path
        .open
        .as_ref()
        .is_some_and(|open| !branches.iter().any(|(slot, _)| *slot == open.slot))
    {
        path.close();
    }
    let moving_toward_popup = path.open.as_ref().is_some_and(|open| {
        ui.input(|input| {
            let support = open.widget.menu_state.read().rect;
            input.pointer.hover_pos().is_some_and(|point| {
                support.contains(point)
                    || (layout.pointer_motion
                        && support.intersects_ray(point, input.pointer.direction().normalized()))
            })
        })
    });
    let keyboard = layout.mnemonic.and_then(|key| {
        key.branch
            .then(|| branches.iter().find(|(slot, _)| *slot == key.slot))
            .flatten()
            .map(|branch| (branch, OpenedBy::Mnemonic(key)))
    });
    let pointer = || {
        if layout.mnemonic.is_some() {
            return None;
        }
        let clicked = branches
            .iter()
            .find(|(_, button)| button.clicked_by(PointerButton::Primary));
        let hover = || {
            (layout.pointer_motion && !moving_toward_popup && (in_popup || path.open.is_some()))
                .then(|| branches.iter().find(|(_, button)| button.hovered()))
                .flatten()
        };
        clicked
            .or_else(hover)
            .map(|branch| (branch, OpenedBy::Pointer))
    };
    if let Some(((slot, button), opened_by)) = keyboard.or_else(pointer) {
        if path.open.as_ref().is_some_and(|open| open.slot == *slot) {
            if matches!(opened_by, OpenedBy::Pointer) && button.clicked_by(PointerButton::Primary) {
                path.close();
            }
        } else {
            let point = if in_popup {
                button.rect.right_top()
            } else {
                button.rect.left_bottom()
            };
            let point = button
                .ctx
                .layer_transform_to_global(button.layer_id)
                .map_or(point, |transform| transform * point);
            path.open = Some(Box::new(OpenBranch {
                slot: *slot,
                widget: egui::menu::MenuRoot::new(point, button.id),
                nested: MenuPath::default(),
                opened_by,
            }));
        }
    } else if in_popup
        && hovering_leaf
        && layout.pointer_motion
        && layout.mnemonic.is_none()
        && !moving_toward_popup
    {
        path.close();
    }
    let Some(open) = path.open.as_mut() else {
        return;
    };
    let Some((_, button)) = branches.iter().find(|(slot, _)| *slot == open.slot) else {
        return;
    };
    let mut popup_painted = false;
    let slot = open.slot;
    let (result, _) = open.widget.show(button, |ui| {
        popup_painted = !ui.is_sizing_pass();
        paint_children(ui, layout, &mut open.nested, Some(slot), true, paint);
    });
    let popup_rect = open
        .widget
        .menu_state
        .read()
        .rect
        .intersect(ui.ctx().screen_rect());
    if popup_painted && !result.is_close() && popup_rect.is_positive() {
        let bit = 1_u64 << slot;
        paint.branches.opened |= bit;
        record_region(paint, popup_rect);
        // This may be a discarded egui pass. The previous actually
        // presented frame fences the one opening, not a consumed paint
        // flag. A deeper key selected this frame wins over its ancestor.
        match open.opened_by {
            OpenedBy::Pointer => paint.branches.pointer_engaged |= bit,
            OpenedBy::Mnemonic(action) if paint.mnemonic.is_none() => paint.mnemonic = Some(action),
            OpenedBy::Mnemonic(_) => {}
        }
    } else if result.is_close() {
        path.close();
    }
}

fn menu_label(
    ui: &Ui,
    item: &MenuBarItem,
    checked: bool,
    nested_branch: bool,
    appearance: MenuAppearance,
) -> egui::WidgetText {
    let caption = item.caption();
    let prefix = if checked { "✓ " } else { "" };
    let suffix = if nested_branch { "  ⏵" } else { "" };
    if !item.enabled {
        return format!("{prefix}{}{suffix}", caption.text).into();
    }
    let [r, g, b] = item.foreground.unwrap_or(appearance.foreground);
    let color = egui::Color32::from_rgb(r, g, b);
    if let Some(underline) = caption.mnemonic.filter(|_| appearance.mnemonic_hints) {
        let mut job = egui::text::LayoutJob::default();
        let format = egui::text::TextFormat {
            color,
            font_id: egui::TextStyle::Button.resolve(ui.style()),
            ..Default::default()
        };
        let highlighted = egui::text::TextFormat {
            underline: egui::Stroke::new(1.0, color),
            ..format.clone()
        };
        job.append(prefix, 0.0, format.clone());
        job.append(&caption.text[..underline.start], 0.0, format.clone());
        job.append(&caption.text[underline.clone()], 0.0, highlighted);
        job.append(&caption.text[underline.end..], 0.0, format.clone());
        job.append(suffix, 0.0, format);
        return job.into();
    }
    let label = if checked || nested_branch {
        format!("{prefix}{}{suffix}", caption.text)
    } else {
        caption.text.into_owned()
    };
    egui::RichText::new(label).color(color).into()
}

fn with_tooltip(response: egui::Response, tip: &str) -> egui::Response {
    if tip.is_empty() {
        response
    } else if response.enabled() {
        response.on_hover_text(tip)
    } else {
        response.on_disabled_hover_text(tip)
    }
}

pub(super) struct OpenContextPopup {
    popup: ContextPopup,
    row_generation: u64,
    path: MenuPath,
    bounds: Vec<[f32; 4]>,
}

impl OpenContextPopup {
    pub(super) fn matches_presentation(
        &self,
        receipt: &crate::plots::app_geometry::ContextPopupPresentation,
    ) -> bool {
        self.popup.presentation().shares_opening(receipt)
    }

    pub(super) fn new(popup: ContextPopup, generation: u64) -> Self {
        Self {
            popup,
            row_generation: generation,
            path: MenuPath::default(),
            bounds: Vec::new(),
        }
    }

    pub(super) fn is_current(&self) -> bool {
        self.popup.is_current()
    }

    pub(super) fn record_presentation(
        &self,
        geometry: &mut crate::plots::app_geometry::AppFrameGeometry,
        paint: &MenuPaint,
    ) {
        if paint.popup_drawn {
            geometry.record_context_popup(
                &self.popup,
                paint.leaves,
                paint.selected,
                paint.branches,
            );
        }
    }

    pub(super) fn paint(
        &mut self,
        ctx: &Context,
        theme: &crate::styling::PlotThemeConfig,
        interactive: bool,
    ) -> Option<MenuPaint> {
        let _style = crate::overlay::app_control::MenuStyleScope::push(ctx, theme);
        let viewport = ctx.screen_rect();
        if !viewport.is_positive() || !self.is_current() {
            return None;
        }
        if interactive
            && ctx.input(|input| {
                input.key_pressed(egui::Key::Escape)
                    || (input.pointer.any_pressed()
                        && !self.bounds.is_empty()
                        && input.pointer.interact_pos().is_some_and(|pos| {
                            !self.bounds.iter().any(|&[x0, y0, x1, y1]| {
                                pos.x >= x0 && pos.x <= x1 && pos.y >= y0 && pos.y <= y1
                            })
                        }))
            })
        {
            return None;
        }

        let [x, y] = self.popup.position();
        let mut paint = MenuPaint::default();
        let layout = MenuLayout::new(ctx, self.popup.rows(), theme, interactive, None);
        let response = egui::Area::new(Id::new("runmat-context-popup"))
            .order(egui::Order::Foreground)
            .constrain_to(viewport)
            .fixed_pos(egui::pos2(x, y))
            .show(ctx, |ui| {
                paint.popup_drawn = !ui.is_sizing_pass();
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.push_id(self.row_generation, |ui| {
                        paint_children(ui, &layout, &mut self.path, None, true, &mut paint);
                    });
                })
            });
        let drawn = response.response.rect.intersect(viewport);
        paint.popup_drawn &= drawn.is_positive();
        record_region(&mut paint, drawn);
        self.bounds.clone_from(&paint.regions);
        Some(paint)
    }
}

fn record_region(paint: &mut MenuPaint, rect: Rect) {
    if rect.is_positive() {
        paint
            .regions
            .push([rect.min.x, rect.min.y, rect.max.x, rect.max.y]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_popup_click_selects_only_enabled_painted_leaf() {
        let context = Context::default();
        let surface = crate::plots::app_geometry::AppGeometrySurface::default();
        let figure = runmat_value::GraphicsReceiverRef::issued(
            runmat_value::GraphicsReceiverKind::Figure { figure: 1 },
            1,
        );
        let scene = runmat_value::GraphicsSceneLease::candidate(1);
        let item = |slot, parent_slot, text: &str, visible, enabled| MenuBarItem {
            slot,
            parent_slot,
            text: text.into(),
            tooltip: String::new(),
            foreground: (slot == 0).then_some([197, 71, 98]),
            accelerator: (slot <= 3).then_some(if slot == 0 { 'x' } else { 'Å' }),
            has_callback: slot <= 3,
            visible,
            enabled,
            checked: false,
            separator: false,
        };
        let bar = MenuBarFrame::new(
            runmat_value::GraphicsSceneLease::candidate(1),
            vec![
                item(0, None, "&Tools && More", true, true),
                item(1, Some(0), "&Open", true, true),
                item(2, Some(0), "&Disabled", true, false),
                item(3, Some(0), "&Hidden", false, true),
                // Mid-word mnemonic 'h'. Two siblings with one mnemonic
                // are ambiguous and never dispatched, so this must not be
                // "O&ther" ('t', the same as "&Tools").
                item(4, None, "Ot&her", true, true),
                item(5, Some(4), "&Inspect", true, true),
                item(6, Some(0), "&More", true, true),
                item(7, Some(6), "&Nested", true, true),
                item(8, Some(7), "&Resolve", true, true),
            ],
        )
        .unwrap();
        assert_eq!(bar.active_accelerator('å'), Some(1));
        assert_eq!(
            bar.active_accelerator('x'),
            None,
            "top-level menus do not accelerate"
        );
        let mut duplicate = bar.items().to_vec();
        let another = duplicate.iter_mut().find(|item| item.slot == 5).unwrap();
        another.accelerator = Some('å');
        another.has_callback = true;
        assert_eq!(
            MenuBarFrame::new(runmat_value::GraphicsSceneLease::candidate(1), duplicate)
                .unwrap()
                .active_accelerator('Å'),
            None,
            "ambiguous active shortcuts are never dispatched",
        );
        let mut previous = MenuWidgetState::default();
        let theme = crate::styling::PlotThemeConfig::default();
        let alt = std::cell::Cell::new(false);
        let mut frame = |events, key: Option<char>| {
            let attempt = surface.begin(&figure, &scene).unwrap();
            let epoch = attempt.input_epoch().map(|input| (input, 0));
            let mnemonic = key.and_then(|key| attempt.select_menu_mnemonic(&bar, key));
            let mut paint = None;
            let output = context.run(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(640.0, 480.0),
                    )),
                    events,
                    modifiers: egui::Modifiers {
                        alt: alt.get(),
                        ..egui::Modifiers::NONE
                    },
                    focused: true,
                    ..Default::default()
                },
                |ctx| paint = paint_menu_bar(ctx, &bar, &theme, epoch, &mut previous, mnemonic),
            );
            fn authored_color(shape: &egui::Shape, hint: bool) -> bool {
                match shape {
                    egui::Shape::Text(text) if text.galley.job.text == "Tools & More" => {
                        let color = egui::Color32::from_rgb(197, 71, 98);
                        let styled = text.override_text_color == Some(color)
                            || text
                                .galley
                                .job
                                .sections
                                .iter()
                                .any(|section| section.format.color == color);
                        let underlined = text.galley.job.sections.iter().any(|section| {
                            section.format.underline.width > 0.0
                                && &text.galley.job.text[section.byte_range.clone()] == "T"
                        });
                        styled && underlined == hint
                    }
                    egui::Shape::Vec(shapes) => {
                        shapes.iter().any(|shape| authored_color(shape, hint))
                    }
                    _ => false,
                }
            }
            assert!(output
                .shapes
                .iter()
                .any(|entry| authored_color(&entry.shape, alt.get())));
            let paint = paint.unwrap();
            let mut frame = crate::plots::app_geometry::AppFrameGeometry::default();
            frame.record_menu_bar(bar.revision(), paint.leaves, paint.branches);
            frame.record_menu_mnemonic(paint.mnemonic);
            let activation = surface
                .presented_with_gesture(attempt, frame, None, paint.selected)
                .map(|gesture| {
                    assert!(gesture
                        .menu_revision()
                        .unwrap()
                        .shares_lease(bar.revision()));
                    if !gesture.menu_branch_opened() {
                        previous.close();
                    }
                    (
                        gesture.slot(),
                        gesture.menu_branch_opened(),
                        gesture.menu_mnemonic(),
                    )
                });
            (paint, activation)
        };
        let center = |[x0, y0, x1, y1]: [f32; 4]| egui::pos2((x0 + x1) * 0.5, (y0 + y1) * 0.5);
        let button = |pos, pressed| egui::Event::PointerButton {
            pos,
            pressed,
            button: PointerButton::Primary,
            modifiers: egui::Modifiers::NONE,
        };
        frame(Vec::new(), None);
        let (initial, action) = frame(Vec::new(), None);
        assert_eq!(action, None);
        assert!(initial.selected.is_none());
        assert_eq!(initial.leaves, 0);
        alt.set(true);
        assert_eq!(
            frame(Vec::new(), None).1,
            None,
            "Alt renders a hint without activating a menu"
        );
        alt.set(false);
        let attempt = surface.begin(&figure, &scene).unwrap();
        let mut keyed = crate::plots::app_geometry::AppFrameGeometry::default();
        keyed.record_menu_bar(bar.revision(), 0, initial.branches);
        keyed.record_menu_accelerator(&bar, 'å');
        let key_gesture = surface
            .presented_with_gesture(attempt, keyed, None, None)
            .unwrap();
        assert_eq!(key_gesture.menu_accelerator(), Some('å'));
        assert_eq!(
            key_gesture.slot(),
            1,
            "a closed submenu's leaf can be selected by key"
        );
        drop(key_gesture);
        let root = center(initial.regions[0]);
        frame(
            vec![egui::Event::PointerMoved(root), button(root, true)],
            None,
        );
        assert_eq!(
            frame(vec![button(root, false)], None)
                .1
                .or_else(|| frame(Vec::new(), None).1),
            Some((0, true, None)),
            "a real branch opening is acknowledged through the renderer",
        );
        let (popup, action) = frame(Vec::new(), None);
        assert_eq!(action, None, "an open branch does not replay");
        assert_eq!(popup.leaves, 1 << 1);
        let leaf = center(popup.regions[2]);
        assert!(frame(
            vec![egui::Event::PointerMoved(leaf), button(leaf, true)],
            None
        )
        .0
        .selected
        .is_none());
        assert_eq!(
            frame(vec![button(leaf, false)], None).1,
            Some((1, false, None))
        );
        assert_eq!(frame(Vec::new(), None).1, None);
        let other = center(initial.regions[1]);
        frame(
            vec![egui::Event::PointerMoved(root), button(root, true)],
            None,
        );
        assert_eq!(
            frame(vec![button(root, false)], None)
                .1
                .or_else(|| frame(Vec::new(), None).1),
            Some((0, true, None))
        );
        assert_eq!(
            frame(vec![egui::Event::PointerMoved(other)], None)
                .1
                .or_else(|| frame(Vec::new(), None).1),
            Some((4, true, None)),
            "hover switches and activates the other visible branch",
        );
        assert_eq!(frame(Vec::new(), None).1, None);
        // The same state now opens two nested levels with no pointer motion.
        surface.invalidate();
        assert_eq!(
            frame(Vec::new(), Some('t')).1,
            None,
            "an unacknowledged replacement surface cannot consume the old key"
        );
        assert_eq!(frame(Vec::new(), None).1, None);
        alt.set(true);
        for (key, slot) in [('t', 0), ('m', 6), ('n', 7)] {
            let activated = frame(Vec::new(), Some(key))
                .1
                .or_else(|| frame(Vec::new(), None).1);
            assert_eq!(activated, Some((slot, true, Some(key))));
            assert_eq!(
                frame(Vec::new(), None).1,
                None,
                "redraw cannot replay an acknowledged opening"
            );
        }
        assert_eq!(frame(Vec::new(), Some('r')).1, Some((8, false, Some('r'))));
        assert_eq!(frame(Vec::new(), None).1, None);
    }
}
