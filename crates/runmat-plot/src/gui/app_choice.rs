//! Classic slider, list box and pop-up menu painters in the Desktop look.
//!
//! The painters read [`AppChoiceState`] and report what a gesture chose as a
//! [`GraphicsAppControlChoice`]. They never change the state: the Runtime
//! owner applies the choice and presents the next frame. Drag previews, the
//! list scroll offset and the open pop-up list are presentation state kept
//! in egui memory for the exact layer and slot.

use super::{control_font, rgb, AppControlActivation, ControlColors, CONTROL_STYLE};
use crate::plots::app_control::{AppChoiceState, AppControlFrame, AppControlKind};
use egui::{pos2, vec2, Color32, Id, Order, Rect, Sense, Stroke};
use runmat_value::GraphicsAppControlChoice;

/// What one choice control painted and chose in this frame.
pub(super) struct ChoicePaint {
    pub(super) activation: Option<AppControlActivation>,
    /// The open pop-up list, which captures input outside the control.
    pub(super) popup_list: Option<Rect>,
}

impl ChoicePaint {
    fn none() -> Self {
        Self {
            activation: None,
            popup_list: None,
        }
    }
}

fn mix(from: Color32, to: Color32, amount: f32) -> Color32 {
    let channel =
        |a: u8, b: u8| (f32::from(a) + (f32::from(b) - f32::from(a)) * amount).round() as u8;
    Color32::from_rgb(
        channel(from.r(), to.r()),
        channel(from.g(), to.g()),
        channel(from.b(), to.b()),
    )
}

pub(super) fn paint(
    ui: &mut egui::Ui,
    rect: Rect,
    ancestor_clip: Rect,
    layer: Id,
    frame: &AppControlFrame,
    interactive: bool,
    colors: &ControlColors,
) -> ChoicePaint {
    let clip = rect.intersect(ancestor_clip).intersect(ui.clip_rect());
    let Some(state) = frame.choice.as_ref() else {
        return ChoicePaint::none();
    };
    if clip.width() <= 0.0 || clip.height() <= 0.0 || !state.renderable(frame.kind) {
        return ChoicePaint::none();
    }
    let id = layer.with(frame.slot);
    let live = interactive && frame.takes_input();
    let mut painter = ui.painter().with_clip_rect(clip);
    if !frame.enabled {
        painter.multiply_opacity(0.5);
    }
    match (state, frame.kind) {
        (
            AppChoiceState::Slider {
                value, min, max, ..
            },
            _,
        ) => slider(
            ui,
            &painter,
            rect,
            clip,
            id,
            frame,
            live,
            colors,
            (*value - *min) / (*max - *min),
        ),
        (
            AppChoiceState::List {
                items,
                selected,
                top,
                ..
            },
            AppControlKind::ListBox,
        ) => list_box(
            ui, &painter, rect, clip, id, frame, live, colors, items, selected, *top,
        ),
        (
            AppChoiceState::List {
                items, selected, ..
            },
            _,
        ) => popup_menu(
            ui,
            &painter,
            rect,
            clip,
            id,
            frame,
            live,
            colors,
            items,
            selected[0],
        ),
    }
}

fn activation(frame: &AppControlFrame, choice: GraphicsAppControlChoice) -> AppControlActivation {
    AppControlActivation {
        slot: frame.slot,
        choice: Some(choice),
    }
}

/// MATLAB orients a slider by its aspect ratio: wider than tall is
/// horizontal, with Min at the left; otherwise Min is at the bottom.
#[allow(clippy::too_many_arguments)]
fn slider(
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    rect: Rect,
    clip: Rect,
    id: Id,
    frame: &AppControlFrame,
    live: bool,
    colors: &ControlColors,
    fraction: f64,
) -> ChoicePaint {
    let horizontal = rect.width() >= rect.height();
    let thumb = 16.0_f32.min(rect.width()).min(rect.height());
    let radius = thumb * 0.5;
    let (start, end) = if horizontal {
        (
            pos2(rect.left() + radius, rect.center().y),
            pos2(rect.right() - radius, rect.center().y),
        )
    } else {
        (
            pos2(rect.center().x, rect.bottom() - radius),
            pos2(rect.center().x, rect.top() + radius),
        )
    };
    let along = |pointer: egui::Pos2| -> f64 {
        let span = end - start;
        let length = span.length_sq().max(f32::EPSILON);
        f64::from(((pointer - start).dot(span) / length).clamp(0.0, 1.0))
    };
    let response = live.then(|| ui.interact(clip, id, Sense::click_and_drag()));
    let drag_id = id.with("slider-drag");
    let mut shown = fraction.clamp(0.0, 1.0) as f32;
    let mut choice = None;
    if let Some(response) = &response {
        // The release frame may no longer report an interaction position;
        // the latest pointer position is where the gesture ended.
        let pointer = response
            .interact_pointer_pos()
            .or_else(|| ui.input(|input| input.pointer.latest_pos()));
        let thumb_at = |fraction: f32| start + (end - start) * fraction;
        if response.drag_started() {
            let on_thumb = pointer.is_some_and(|p| p.distance(thumb_at(shown)) <= radius + 2.0);
            ui.memory_mut(|memory| memory.data.insert_temp(drag_id, on_thumb));
        }
        let dragging_thumb =
            ui.memory(|memory| memory.data.get_temp::<bool>(drag_id)) == Some(true);
        if dragging_thumb {
            if let Some(pointer) = pointer {
                shown = along(pointer) as f32;
            }
        }
        if response.drag_stopped() {
            ui.memory_mut(|memory| memory.data.remove::<bool>(drag_id));
            if dragging_thumb {
                choice = Some(GraphicsAppControlChoice::SliderFraction(f64::from(shown)));
            } else if let Some(pointer) = pointer {
                choice = Some(GraphicsAppControlChoice::SliderStep {
                    increase: along(pointer) > fraction,
                    major: true,
                });
            }
        } else if response.clicked_by(egui::PointerButton::Primary) {
            // A trough click moves one major step toward the pointer.
            if let Some(pointer) = pointer {
                let at = along(pointer);
                if (at - fraction).abs() > f64::from(radius / (end - start).length().max(1.0)) {
                    choice = Some(GraphicsAppControlChoice::SliderStep {
                        increase: at > fraction,
                        major: true,
                    });
                }
            }
        } else if response.has_focus() {
            // Arrow keys move one minor step.
            let (increase, decrease) = ui.input(|input| {
                (
                    input.key_pressed(egui::Key::ArrowRight)
                        || input.key_pressed(egui::Key::ArrowUp),
                    input.key_pressed(egui::Key::ArrowLeft)
                        || input.key_pressed(egui::Key::ArrowDown),
                )
            });
            if increase != decrease {
                choice = Some(GraphicsAppControlChoice::SliderStep {
                    increase,
                    major: false,
                });
            }
        }
    }
    // The Desktop's slider: a thin primary/20 track, a primary range and a
    // background thumb with a primary/50 border.
    let track_width = 6.0_f32.min(thumb);
    let track = Rect::from_two_pos(start, end).expand(track_width * 0.5);
    let background = frame.background_color.map(rgb);
    if let Some(color) = background {
        painter.rect_filled(rect, 0.0, color);
    }
    let rail = mix(colors.field, colors.fill, 0.2);
    painter.rect_filled(track, track_width * 0.5, rail);
    let thumb_center = start + (end - start) * shown;
    painter.rect_filled(
        Rect::from_two_pos(start, thumb_center).expand(track_width * 0.5),
        track_width * 0.5,
        colors.fill,
    );
    let hovered = response.as_ref().is_some_and(|response| response.hovered());
    painter.circle_filled(thumb_center, radius, colors.field);
    painter.circle_stroke(
        thumb_center,
        radius - 0.5,
        Stroke::new(
            1.0_f32,
            mix(colors.field, colors.fill, if hovered { 0.8 } else { 0.5 }),
        ),
    );
    if response.as_ref().is_some_and(egui::Response::has_focus) {
        painter.circle_stroke(
            thumb_center,
            radius + CONTROL_STYLE.focus_width,
            Stroke::new(CONTROL_STYLE.focus_width, colors.ring),
        );
    }
    ChoicePaint {
        activation: choice.map(|choice| activation(frame, choice)),
        popup_list: None,
    }
}

fn row_height(ui: &egui::Ui, frame: &AppControlFrame) -> (egui::FontId, f32) {
    let font = control_font(ui.ctx(), frame, false);
    let height = ui.fonts(|fonts| fonts.row_height(&font)) + 6.0;
    (font, height)
}

fn item_text_color(frame: &AppControlFrame, colors: &ControlColors) -> Color32 {
    frame.font_color.map_or(colors.text, rgb)
}

#[allow(clippy::too_many_arguments)]
fn list_box(
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    rect: Rect,
    clip: Rect,
    id: Id,
    frame: &AppControlFrame,
    live: bool,
    colors: &ControlColors,
    items: &[String],
    selected: &[u32],
    top: u32,
) -> ChoicePaint {
    let (font, row) = row_height(ui, frame);
    let inset = 4.0;
    let fill = frame.background_color.map_or(colors.input_fill, rgb);
    painter.rect_filled(rect, CONTROL_STYLE.field_radius, fill);
    painter.rect_stroke(
        rect,
        CONTROL_STYLE.field_radius,
        Stroke::new(1.0_f32, colors.input),
        egui::StrokeKind::Inside,
    );
    let body = rect.shrink(inset);
    let visible = ((body.height() / row).floor() as usize).max(1);
    let last_top = items.len().saturating_sub(visible);
    // ListboxTop sets the first row. The wheel scrolls from there and reports
    // the new first row, which the Runtime owner writes back to ListboxTop;
    // until that frame arrives the scroll shows from egui memory.
    let scroll_id = id.with(("listbox-scroll", top));
    let mut first = ui
        .memory(|memory| memory.data.get_temp::<usize>(scroll_id))
        .unwrap_or(top as usize)
        .min(last_top);
    let response = live.then(|| ui.interact(clip, id, Sense::click()));
    let mut choice = None;
    if let Some(response) = &response {
        if response.hovered() {
            let delta = ui.input(|input| input.raw_scroll_delta.y);
            if delta.abs() >= 1.0 {
                let rows = (delta.abs() / row).ceil().max(1.0) as usize;
                let scrolled = if delta > 0.0 {
                    first.saturating_sub(rows)
                } else {
                    (first + rows).min(last_top)
                };
                if scrolled != first {
                    first = scrolled;
                    ui.memory_mut(|memory| memory.data.insert_temp(scroll_id, first));
                    choice = Some(GraphicsAppControlChoice::ListTop(first as u32));
                }
            }
        }
    }
    let scrollbar = items.len() > visible;
    let text_right = if scrollbar {
        body.right() - 8.0
    } else {
        body.right()
    };
    let hover = response
        .as_ref()
        .and_then(|response| response.hover_pos())
        .filter(|pointer| body.contains(*pointer));
    let text_painter = painter.with_clip_rect(painter.clip_rect().intersect(body));
    for (offset, item) in items.iter().enumerate().skip(first).take(visible + 1) {
        let y = body.top() + (offset - first) as f32 * row;
        let row_rect = Rect::from_min_max(pos2(body.left(), y), pos2(text_right, y + row));
        let is_selected = selected.contains(&(offset as u32));
        let text_color = if is_selected {
            colors.button_text
        } else {
            item_text_color(frame, colors)
        };
        if is_selected {
            text_painter.rect_filled(row_rect, CONTROL_STYLE.small_radius, colors.fill);
        } else if hover.is_some_and(|pointer| row_rect.contains(pointer)) {
            text_painter.rect_filled(row_rect, CONTROL_STYLE.small_radius, colors.strip);
        }
        let galley = text_painter.layout_no_wrap(item.clone(), font.clone(), text_color);
        text_painter.galley(
            pos2(
                row_rect.left() + 6.0,
                row_rect.center().y - galley.size().y * 0.5,
            ),
            galley,
            text_color,
        );
        if let Some(response) = &response {
            if response.clicked_by(egui::PointerButton::Primary)
                && response
                    .interact_pointer_pos()
                    .is_some_and(|pointer| row_rect.contains(pointer) && body.contains(pointer))
            {
                let modifiers = ui.input(|input| input.modifiers);
                choice = Some(GraphicsAppControlChoice::Item {
                    index: offset as u32,
                    toggle: modifiers.command,
                    extend: modifiers.shift,
                });
            }
        }
    }
    if scrollbar {
        let track = Rect::from_min_max(pos2(body.right() - 4.0, body.top()), body.max);
        let span = visible as f32 / items.len() as f32;
        let start = first as f32 / items.len() as f32;
        let thumb = Rect::from_min_max(
            pos2(track.left(), track.top() + track.height() * start),
            pos2(
                track.right(),
                track.top() + track.height() * (start + span).min(1.0),
            ),
        );
        painter.rect_filled(thumb, 2.0, colors.stroke);
    }
    ChoicePaint {
        activation: choice.map(|choice| activation(frame, choice)),
        popup_list: None,
    }
}

fn chevron(painter: &egui::Painter, center: egui::Pos2, size: f32, color: Color32) {
    let stroke = Stroke::new(1.5_f32, color);
    let half = size * 0.5;
    painter.line_segment(
        [
            center + vec2(-half, -half * 0.5),
            center + vec2(0.0, half * 0.5),
        ],
        stroke,
    );
    painter.line_segment(
        [
            center + vec2(0.0, half * 0.5),
            center + vec2(half, -half * 0.5),
        ],
        stroke,
    );
}

#[allow(clippy::too_many_arguments)]
fn popup_menu(
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    rect: Rect,
    clip: Rect,
    id: Id,
    frame: &AppControlFrame,
    live: bool,
    colors: &ControlColors,
    items: &[String],
    selected: u32,
) -> ChoicePaint {
    let (font, row) = row_height(ui, frame);
    let open_id = id.with("popup-open");
    // The Desktop's select trigger: an input-bordered field with the
    // selected item and a muted chevron.
    let fill = frame.background_color.map_or(colors.input_fill, rgb);
    painter.rect_filled(rect, CONTROL_STYLE.field_radius, fill);
    painter.rect_stroke(
        rect,
        CONTROL_STYLE.field_radius,
        Stroke::new(1.0_f32, colors.input),
        egui::StrokeKind::Inside,
    );
    let text_color = item_text_color(frame, colors);
    let chevron_size = 8.0_f32.min(rect.height() * 0.5);
    let text_clip = Rect::from_min_max(
        rect.min,
        pos2(rect.right() - chevron_size - 12.0, rect.bottom()),
    );
    let galley = painter.layout_no_wrap(items[selected as usize].clone(), font.clone(), text_color);
    painter
        .with_clip_rect(painter.clip_rect().intersect(text_clip))
        .galley(
            pos2(rect.left() + 8.0, rect.center().y - galley.size().y * 0.5),
            galley,
            text_color,
        );
    chevron(
        painter,
        pos2(rect.right() - 6.0 - chevron_size * 0.5, rect.center().y),
        chevron_size,
        colors.strip_text,
    );
    let Some(response) = live.then(|| ui.interact(clip, id, Sense::click())) else {
        ui.memory_mut(|memory| memory.data.remove::<bool>(open_id));
        return ChoicePaint::none();
    };
    if response.has_focus() {
        painter.rect_stroke(
            rect.expand(CONTROL_STYLE.focus_width),
            CONTROL_STYLE.field_radius + CONTROL_STYLE.focus_width,
            Stroke::new(CONTROL_STYLE.focus_width, colors.ring),
            crate::overlay::OUTLINE_STROKE_KIND,
        );
    }
    let mut open = ui.memory(|memory| memory.data.get_temp::<bool>(open_id)) == Some(true);
    if response.clicked_by(egui::PointerButton::Primary) {
        open = !open;
    }
    let mut result = ChoicePaint::none();
    if open {
        // The list opens below the field, or above it when the Figure has
        // no room below, and stays inside the Figure.
        let bounds = ui.clip_rect();
        let pad = 4.0;
        let height = (items.len() as f32 * row + 2.0 * pad).min(bounds.height());
        let width = rect.width().max(
            items
                .iter()
                .map(|item| {
                    painter
                        .layout_no_wrap(item.clone(), font.clone(), text_color)
                        .size()
                        .x
                })
                .fold(0.0, f32::max)
                + 40.0,
        );
        let below = rect.bottom() + 4.0;
        let top = if below + height <= bounds.bottom() {
            below
        } else {
            (rect.top() - 4.0 - height).max(bounds.top())
        };
        let left = rect.left().min(bounds.right() - width).max(bounds.left());
        let list = Rect::from_min_size(pos2(left, top), vec2(width, height));
        let list_layer = egui::LayerId::new(Order::Foreground, id.with("popup-list"));
        let list_painter = ui.ctx().layer_painter(list_layer).with_clip_rect(bounds);
        list_painter.rect_filled(list, CONTROL_STYLE.field_radius, colors.field);
        list_painter.rect_stroke(
            list,
            CONTROL_STYLE.field_radius,
            Stroke::new(1.0_f32, colors.stroke),
            egui::StrokeKind::Inside,
        );
        let list_response = egui::Area::new(id.with("popup-area"))
            .order(Order::Foreground)
            .fixed_pos(list.min)
            .show(ui.ctx(), |area| {
                area.set_clip_rect(list);
                area.allocate_rect(list, Sense::click())
            })
            .inner;
        let hover = list_response.hover_pos();
        let rows_painter = list_painter.with_clip_rect(list.shrink(1.0));
        for (index, item) in items.iter().enumerate() {
            let y = list.top() + pad + index as f32 * row;
            let row_rect = Rect::from_min_max(
                pos2(list.left() + pad, y),
                pos2(list.right() - pad, y + row),
            );
            if hover.is_some_and(|pointer| row_rect.contains(pointer)) {
                rows_painter.rect_filled(row_rect, CONTROL_STYLE.small_radius, colors.strip);
            }
            let galley = rows_painter.layout_no_wrap(item.clone(), font.clone(), text_color);
            rows_painter.galley(
                pos2(
                    row_rect.left() + 8.0,
                    row_rect.center().y - galley.size().y * 0.5,
                ),
                galley,
                text_color,
            );
            if index as u32 == selected {
                // The Desktop's select item marks the selected value.
                let at = |x: f32, y: f32| {
                    pos2(
                        row_rect.right() - 18.0 + x * 10.0,
                        row_rect.center().y - 5.0 + y * 10.0,
                    )
                };
                let stroke = Stroke::new(1.5_f32, text_color);
                rows_painter.line_segment([at(0.1, 0.5), at(0.4, 0.8)], stroke);
                rows_painter.line_segment([at(0.4, 0.8), at(0.9, 0.2)], stroke);
            }
            if list_response.clicked_by(egui::PointerButton::Primary)
                && list_response
                    .interact_pointer_pos()
                    .is_some_and(|pointer| row_rect.contains(pointer))
            {
                result.activation = Some(activation(
                    frame,
                    GraphicsAppControlChoice::Item {
                        index: index as u32,
                        toggle: false,
                        extend: false,
                    },
                ));
                open = false;
            }
        }
        let pressed_elsewhere = ui.input(|input| {
            input.pointer.any_pressed()
                && input
                    .pointer
                    .interact_pos()
                    .is_some_and(|pointer| !list.contains(pointer) && !rect.contains(pointer))
        });
        if pressed_elsewhere || ui.input(|input| input.key_pressed(egui::Key::Escape)) {
            open = false;
        }
        if open || result.activation.is_some() {
            result.popup_list = Some(list);
        }
    }
    ui.memory_mut(|memory| memory.data.insert_temp(open_id, open));
    result
}

#[cfg(test)]
mod tests {
    use super::super::paint_tree;
    use super::*;
    use crate::plots::app_control::AppControlFrame;

    /// Click each location in turn on one egui context; return what each
    /// release chose.
    fn clicks(frames: &[AppControlFrame], at: &[egui::Pos2]) -> Vec<Option<AppControlActivation>> {
        use egui::{Event, Modifiers, PointerButton, RawInput};
        let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(400.0, 300.0));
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
                        paint_tree(ui, screen, Id::new("fixture"), frames, true, |value| {
                            assert!(activation.replace(value).is_none());
                        });
                    });
                },
            );
            activation
        };
        at.iter()
            .map(|&location| {
                let event = |pressed| Event::PointerButton {
                    pos: location,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                };
                assert!(frame(Vec::new()).is_none());
                assert!(frame(vec![Event::PointerMoved(location), event(true)]).is_none());
                frame(vec![event(false)])
            })
            .collect()
    }

    fn control(slot: u32, kind: AppControlKind, position: [f64; 4]) -> AppControlFrame {
        let mut frame = AppControlFrame::defaults(slot, kind);
        frame.position = position;
        frame
    }

    fn list(frame: &mut AppControlFrame, names: &[&str], top: u32) {
        frame.choice = Some(AppChoiceState::List {
            items: names.iter().map(|name| (*name).to_owned()).collect(),
            selected: vec![0],
            top,
            multiselect: false,
        });
    }

    #[test]
    fn slider_clicks_step_toward_the_pointer_and_skip_the_thumb() {
        let frames = [control(
            1,
            AppControlKind::Slider,
            [20.0, 20.0, 200.0, 20.0],
        )];
        let chosen = clicks(&frames, &[pos2(200.0, 270.0), pos2(28.0, 270.0)]);
        assert_eq!(
            chosen[0].and_then(|activation| activation.choice),
            Some(GraphicsAppControlChoice::SliderStep {
                increase: true,
                major: true
            })
        );
        assert_eq!(chosen[0].map(|activation| activation.slot), Some(1));
        assert_eq!(chosen[1], None);
    }

    #[test]
    fn list_box_click_selects_the_row_under_the_pointer_from_listbox_top() {
        let mut frame = control(2, AppControlKind::ListBox, [20.0, 100.0, 120.0, 100.0]);
        list(
            &mut frame,
            &["Red", "Green", "Blue", "Cyan", "Magenta", "Yellow", "Black"],
            2,
        );
        let chosen = clicks(&[frame.clone()], &[pos2(60.0, 108.0)]);
        assert_eq!(
            chosen[0].and_then(|activation| activation.choice),
            Some(GraphicsAppControlChoice::Item {
                index: 2,
                toggle: false,
                extend: false
            })
        );
        // A Value past the items is not drawn and takes no input.
        frame.choice = Some(AppChoiceState::List {
            items: vec!["Red".into()],
            selected: vec![4],
            top: 0,
            multiselect: false,
        });
        assert_eq!(clicks(&[frame], &[pos2(60.0, 108.0)])[0], None);
    }

    #[test]
    fn list_box_wheel_reports_the_new_first_row_for_listbox_top() {
        use egui::{Event, Modifiers, MouseWheelUnit, RawInput};
        let mut frame = control(2, AppControlKind::ListBox, [20.0, 100.0, 120.0, 100.0]);
        list(
            &mut frame,
            &["Red", "Green", "Blue", "Cyan", "Magenta", "Yellow", "Black"],
            0,
        );
        let frames = [frame];
        let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(400.0, 300.0));
        let context = egui::Context::default();
        let run = |events| {
            let mut activation = None;
            let _ = context.run(
                RawInput {
                    screen_rect: Some(screen),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        paint_tree(ui, screen, Id::new("fixture"), &frames, true, |value| {
                            assert!(activation.replace(value).is_none());
                        });
                    });
                },
            );
            activation
        };
        let inside = pos2(60.0, 150.0);
        assert!(run(vec![Event::PointerMoved(inside)]).is_none());
        let wheel = |dy| Event::MouseWheel {
            unit: MouseWheelUnit::Point,
            delta: vec2(0.0, dy),
            modifiers: Modifiers::NONE,
        };
        // Scrolling down moves the first row; the owner writes ListboxTop.
        let down = run(vec![wheel(-40.0)]).expect("wheel scroll reports a choice");
        assert_eq!(down.slot, 2);
        assert!(matches!(
            down.choice,
            Some(GraphicsAppControlChoice::ListTop(first)) if first > 0
        ));
        // Scrolling up past the first row stops at row 0; at row 0 a further
        // scroll up changes nothing and reports nothing.
        let up = run(vec![wheel(400.0)]).expect("scroll back to the top");
        assert_eq!(up.choice, Some(GraphicsAppControlChoice::ListTop(0)));
        assert!(run(vec![wheel(400.0)]).is_none());
    }

    #[test]
    fn popup_menu_opens_on_click_and_selects_a_painted_item() {
        let mut frame = control(3, AppControlKind::PopupMenu, [250.0, 200.0, 100.0, 24.0]);
        list(&mut frame, &["sin", "cos", "tan"], 0);
        let chosen = clicks(&[frame], &[pos2(300.0, 88.0), pos2(300.0, 142.0)]);
        assert_eq!(chosen[0], None, "the first click only opens the list");
        assert_eq!(
            chosen[1].and_then(|activation| activation.choice),
            Some(GraphicsAppControlChoice::Item {
                index: 1,
                toggle: false,
                extend: false
            })
        );
    }
}
