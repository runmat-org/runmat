//! RunMat-styled controls in the common native/browser overlay.

use crate::plots::app_control::{AppControlFrame, AppControlKind, AppTextAlignment};
use egui::{pos2, vec2, Align2, Color32, FontId, Id, Rect, Sense};

/// Describes a click in the painted frame. The host must resolve this slot
/// under its original surface/scene/child selection before invoking anything.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppControlActivation {
    pub slot: u32,
}

/// Paint one admitted control. Only the bound host offers click interaction;
/// saved frames and read-only surfaces do not generate activation events.
pub fn paint(
    ui: &mut egui::Ui,
    viewport: Rect,
    figure_layer: Id,
    frame: &AppControlFrame,
    interactive: bool,
) -> Option<AppControlActivation> {
    if !frame.visible || !frame.is_valid() {
        return None;
    }
    let [left, bottom, width, height] = frame.position.map(|value| value as f32);
    let rect = Rect::from_min_size(
        pos2(viewport.left() + left, viewport.bottom() - bottom - height),
        vec2(width, height),
    );
    // Keep the component anchored to the figure even when only part is on
    // screen. The exact clipped rectangle also bounds its hit target.
    let clip = rect.intersect(viewport).intersect(ui.clip_rect());
    if clip.width() <= 0.0 || clip.height() <= 0.0 {
        return None;
    }
    let label = matches!(frame.kind, AppControlKind::Label);
    let pressed = matches!(frame.kind, AppControlKind::StateButton { value: true });
    let response = (!label && interactive && frame.enabled)
        .then(|| ui.interact(clip, figure_layer.with(frame.slot), Sense::click()));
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
    if !label {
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
            if label {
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
    let text_position = pos2(x, rect.center().y);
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

    let button = AppControlFrame::defaults(5, AppControlKind::StateButton { value: false });
    let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(400.0, 300.0));
    let location = pos2(150.0, 190.0);
    for interactive in [false, true] {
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
                        activation = paint(ui, screen, Id::new("fixture"), &button, interactive);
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
            interactive.then_some(AppControlActivation { slot: 5 })
        );
    }
    assert_eq!(button.kind, AppControlKind::StateButton { value: false });
}
