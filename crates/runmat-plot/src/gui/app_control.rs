//! RunMat-styled controls in the common native/browser overlay.

use crate::plots::app_control::{AppControlFrame, AppControlKind, AppTextAlignment};
use egui::{pos2, vec2, Align2, Color32, FontId, Id, Rect, Sense};

/// Describes a click in the painted frame. The host must resolve this slot
/// under its original surface/scene/child selection before invoking anything.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppControlActivation {
    pub slot: u32,
}

/// Compose child coordinates against their owning panel's content rectangle,
/// and clip drawing and hit testing to all ancestor content rectangles.
/// Read-only scene playback supplies no interactive binding.
pub fn paint_tree(
    ui: &mut egui::Ui,
    viewport: Rect,
    layer: Id,
    frames: &[AppControlFrame],
    interactive: bool,
    mut activation: impl FnMut(AppControlActivation),
) {
    struct Layout<'a, F> {
        frames: &'a [AppControlFrame],
        layer: Id,
        interactive: bool,
        activation: &'a mut F,
    }

    impl<F: FnMut(AppControlActivation)> Layout<'_, F> {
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
                if !frame.visible || !frame.is_valid() {
                    continue;
                }
                if let Some(input) =
                    paint_clipped(ui, viewport, clip, self.layer, frame, self.interactive)
                {
                    (self.activation)(input);
                }
                if frame.kind.accepts_children() {
                    let panel = rect_in(viewport, frame);
                    let content = panel_content(panel, frame);
                    let visible = clip.intersect(content);
                    if visible.width() > 0.0 && visible.height() > 0.0 {
                        self.paint(ui, Some(frame.slot), content, visible, depth + 1);
                    }
                }
            }
        }
    }

    let mut paint = Layout {
        frames,
        layer,
        interactive,
        activation: &mut activation,
    };
    paint.paint(ui, None, viewport, viewport, 0);
}

fn rect_in(viewport: Rect, frame: &AppControlFrame) -> Rect {
    let [left, bottom, width, height] = frame.position.map(|value| value as f32);
    Rect::from_min_size(
        pos2(viewport.left() + left, viewport.bottom() - bottom - height),
        vec2(width, height),
    )
}

fn panel_content(panel: Rect, frame: &AppControlFrame) -> Rect {
    let inset = 4.0;
    let title = if frame.text.is_empty() {
        0.0
    } else {
        frame.points as f32 + 8.0
    };
    Rect::from_min_max(
        pos2(panel.left() + inset, panel.top() + inset + title),
        pos2(panel.right() - inset, panel.bottom() - inset),
    )
}

fn paint_clipped(
    ui: &mut egui::Ui,
    viewport: Rect,
    ancestor_clip: Rect,
    layer: Id,
    frame: &AppControlFrame,
    interactive: bool,
) -> Option<AppControlActivation> {
    if !frame.visible || !frame.is_valid() {
        return None;
    }
    let rect = rect_in(viewport, frame);
    // Keep the component anchored to the figure even when only part is on
    // screen. The exact clipped rectangle also bounds its hit target.
    let clip = rect.intersect(ancestor_clip).intersect(ui.clip_rect());
    if clip.width() <= 0.0 || clip.height() <= 0.0 {
        return None;
    }
    let label = matches!(frame.kind, AppControlKind::Label);
    let panel = frame.kind == AppControlKind::Panel;
    let pressed = matches!(frame.kind, AppControlKind::StateButton { value: true });
    let response = (frame.kind.is_button() && interactive && frame.enabled)
        .then(|| ui.interact(clip, layer.with(frame.slot), Sense::click()));
    let visuals = ui.visuals();
    let button = if pressed {
        &visuals.widgets.active
    } else if !frame.enabled {
        &visuals.widgets.noninteractive
    } else if response
        .as_ref()
        .is_some_and(|response| response.is_pointer_button_down_on())
    {
        &visuals.widgets.active
    } else if response.as_ref().is_some_and(|response| response.hovered()) {
        &visuals.widgets.hovered
    } else {
        &visuals.widgets.inactive
    };
    let painter = ui.painter().with_clip_rect(clip);
    if panel {
        painter.rect_filled(
            rect,
            4.0,
            frame.background_color.map_or(visuals.faint_bg_color, rgb),
        );
        painter.rect_stroke(
            rect,
            4.0,
            visuals.widgets.noninteractive.bg_stroke,
            crate::overlay::OUTLINE_STROKE_KIND,
        );
    } else if !label {
        painter.rect_filled(
            rect,
            4.0,
            frame.background_color.map_or(button.bg_fill, rgb),
        );
        painter.rect_stroke(
            rect,
            4.0,
            button.bg_stroke,
            crate::overlay::OUTLINE_STROKE_KIND,
        );
    } else if let Some(color) = frame.background_color {
        painter.rect_filled(rect, 0.0, rgb(color));
    }
    let color = frame.font_color.map_or_else(
        || {
            if label || panel {
                visuals.text_color()
            } else {
                button.fg_stroke.color
            }
        },
        rgb,
    );
    let padding = if label { 0.0 } else { 6.0 };
    let (x, anchor) = match frame.alignment {
        AppTextAlignment::Left => (rect.left() + padding, Align2::LEFT_CENTER),
        AppTextAlignment::Center => (rect.center().x, Align2::CENTER_CENTER),
        AppTextAlignment::Right => (rect.right() - padding, Align2::RIGHT_CENTER),
    };
    let font = FontId::proportional(frame.points as f32);
    let text_position = pos2(
        x,
        if panel {
            rect.top() + 4.0 + frame.points as f32 * 0.5
        } else {
            rect.center().y
        },
    );
    if frame.wrap {
        let galley = painter.layout(
            frame.text.clone(),
            font,
            color,
            (rect.width() - padding * 2.0).max(1.0),
        );
        let bounds = anchor.anchor_size(text_position, galley.size());
        painter.galley(bounds.min, galley, color);
    } else {
        painter.text(text_position, anchor, &frame.text, font, color);
    }
    // State changes are performed by the Runtime owner. Painting a pressed
    // appearance never writes a value or fires a callback on its own.
    response
        .is_some_and(|response| response.clicked())
        .then_some(AppControlActivation { slot: frame.slot })
}

fn rgb([r, g, b]: [f64; 3]) -> Color32 {
    let byte = |channel: f64| (channel * 255.0).round() as u8;
    Color32::from_rgb(byte(r), byte(g), byte(b))
}

#[cfg(test)]
#[test]
fn button_click_is_only_an_intent_on_an_interactive_control() {
    use egui::{Event, Modifiers, PointerButton, RawInput};

    let mut panel = AppControlFrame::defaults(3, AppControlKind::Panel);
    panel.position = [30.0, 50.0, 120.0, 120.0];
    let mut button = AppControlFrame::defaults(5, AppControlKind::StateButton { value: false });
    button.parent_slot = Some(3);
    button.position = [90.0, 10.0, 40.0, 20.0];
    let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(400.0, 300.0));
    for (interactive, visible, location, accepted) in [
        (false, true, pos2(136.0, 222.0), false),
        (true, true, pos2(136.0, 222.0), true),
        (true, true, pos2(154.0, 222.0), false),
        (true, false, pos2(136.0, 222.0), false),
    ] {
        panel.visible = visible;
        let frames = [panel.clone(), button.clone()];
        let context = egui::Context::default();
        let frame = |events| {
            let mut activation = None;
            let _ = context.run(
                RawInput {
                    screen_rect: Some(screen),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        paint_tree(
                            ui,
                            screen,
                            Id::new("fixture"),
                            &frames,
                            interactive,
                            |value| {
                                assert!(activation.replace(value).is_none());
                            },
                        );
                    });
                },
            );
            activation
        };
        let event = |pressed| Event::PointerButton {
            pos: location,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        assert!(frame(Vec::new()).is_none());
        assert!(frame(vec![Event::PointerMoved(location), event(true)]).is_none());
        assert_eq!(
            frame(vec![event(false)]),
            accepted.then_some(AppControlActivation { slot: 5 })
        );
    }
    assert_eq!(button.kind, AppControlKind::StateButton { value: false });
}
