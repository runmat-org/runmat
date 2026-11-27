//! Button Icon layout and painting (R2026a Button properties page: Icon,
//! IconAlignment). The Runtime owner resolved the icon to a predefined
//! status icon or prepared pixels; this module places and paints it.

use super::{AppControlFrame, IconTexture};
use crate::plots::app_control::{AppIconAlignment, AppTextAlignment, AppVerticalAlignment};
use crate::plots::figure::UiTableIcon;
use egui::{pos2, vec2, Pos2, Rect, Vec2};

/// Side of a predefined status icon, in points.
const STATUS_ICON_SIDE: f32 = 16.0;
/// Space between the icon and the text.
const ICON_GAP: f32 = 4.0;
/// The icon is not shown when less room than this is left beside the text.
const MIN_ICON_SIDE: f32 = 4.0;

/// Where the icon and the text go inside one button.
#[derive(Debug, PartialEq)]
pub(super) struct IconPlacement {
    pub(super) icon: Rect,
    /// Translation applied to the text's ordinary origin.
    pub(super) text_offset: Vec2,
    /// The icon paints before the text (center alignment).
    pub(super) behind_text: bool,
}

fn natural_size(icon: &UiTableIcon) -> Option<Vec2> {
    match icon {
        UiTableIcon::Hidden => None,
        UiTableIcon::Raster(image) => {
            let [width, height] = image.size().map(|side| side as f32);
            Some(vec2(width, height))
        }
        _ => Some(Vec2::splat(STATUS_ICON_SIDE)),
    }
}

/// The natural extent of a button's text and icon together, for layouts
/// that size a button to fit its content.
pub(super) fn natural_extent(frame: &AppControlFrame, text: Vec2) -> Vec2 {
    let Some(icon) = frame.icon.as_ref().and_then(natural_size) else {
        return text;
    };
    if frame.text.is_empty() {
        return icon;
    }
    match frame.icon_alignment {
        AppIconAlignment::Left
        | AppIconAlignment::Right
        | AppIconAlignment::LeftMargin
        | AppIconAlignment::RightMargin => vec2(text.x + ICON_GAP + icon.x, text.y.max(icon.y)),
        AppIconAlignment::Top | AppIconAlignment::Bottom => {
            vec2(text.x.max(icon.x), text.y + ICON_GAP + icon.y)
        }
        AppIconAlignment::Center => text.max(icon),
    }
}

/// Scale `size` down (never up) to fit `room`, keeping its aspect ratio.
fn fit(size: Vec2, room: Vec2) -> Option<Vec2> {
    if room.x < MIN_ICON_SIDE || room.y < MIN_ICON_SIDE {
        return None;
    }
    let scale = (room.x / size.x).min(room.y / size.y).min(1.0);
    Some(size * scale)
}

fn align_x(alignment: AppTextAlignment, content: Rect, width: f32) -> f32 {
    match alignment {
        AppTextAlignment::Left => content.left(),
        AppTextAlignment::Center => content.center().x - width * 0.5,
        AppTextAlignment::Right => content.right() - width,
    }
}

fn align_y(alignment: AppVerticalAlignment, content: Rect, height: f32) -> f32 {
    match alignment {
        AppVerticalAlignment::Top => content.top(),
        AppVerticalAlignment::Center => content.center().y - height * 0.5,
        AppVerticalAlignment::Bottom => content.bottom() - height,
    }
}

/// Place the icon against the text's ordinary bounds. `content` is the
/// button rectangle inside its padding; `text` is where the text would be
/// painted without an icon (empty for an empty Text).
pub(super) fn place(
    frame: &AppControlFrame,
    content: Rect,
    text: Option<Rect>,
) -> Option<IconPlacement> {
    let natural = natural_size(frame.icon.as_ref()?)?;
    let vertical = frame.label_text_style.vertical_alignment;
    let Some(text) = text.filter(|text| text.width() > 0.0) else {
        // An empty Text places the icon by HorizontalAlignment and
        // VerticalAlignment instead of IconAlignment.
        let size = fit(natural, content.size())?;
        let min = pos2(
            align_x(frame.alignment, content, size.x),
            align_y(vertical, content, size.y),
        );
        return Some(IconPlacement {
            icon: Rect::from_min_size(min, size),
            text_offset: Vec2::ZERO,
            behind_text: false,
        });
    };
    let alignment = frame.icon_alignment;
    // How far a horizontally centered or trailing group moves the text.
    let share = |alignment: AppTextAlignment, leading: bool| match (alignment, leading) {
        (AppTextAlignment::Left, true) | (AppTextAlignment::Right, false) => 1.0,
        (AppTextAlignment::Center, _) => 0.5,
        _ => 0.0,
    };
    let placement = match alignment {
        AppIconAlignment::Center => {
            let size = fit(natural, content.size())?;
            IconPlacement {
                icon: Rect::from_center_size(content.center(), size),
                text_offset: Vec2::ZERO,
                behind_text: true,
            }
        }
        AppIconAlignment::Left
        | AppIconAlignment::Right
        | AppIconAlignment::LeftMargin
        | AppIconAlignment::RightMargin => {
            let room = vec2(content.width() - text.width() - ICON_GAP, content.height());
            let size = fit(natural, room)?;
            let slot = size.x + ICON_GAP;
            let leading = matches!(
                alignment,
                AppIconAlignment::Left | AppIconAlignment::LeftMargin
            );
            let margin = matches!(
                alignment,
                AppIconAlignment::LeftMargin | AppIconAlignment::RightMargin
            );
            let y = text.center().y - size.y * 0.5;
            let (x, dx) = if margin {
                let x = if leading {
                    content.left()
                } else {
                    content.right() - size.x
                };
                // The text keeps its place unless the icon would cover it.
                let dx = if leading {
                    (x + slot - text.left()).max(0.0)
                } else {
                    (x - ICON_GAP - text.right()).min(0.0)
                };
                (x, dx)
            } else {
                let dx = if leading {
                    slot * share(frame.alignment, true)
                } else {
                    -slot * share(frame.alignment, false)
                };
                let x = if leading {
                    text.left() + dx - slot
                } else {
                    text.right() + dx + ICON_GAP
                };
                (x, dx)
            };
            IconPlacement {
                icon: Rect::from_min_size(pos2(x, y), size),
                text_offset: vec2(dx, 0.0),
                behind_text: false,
            }
        }
        AppIconAlignment::Top | AppIconAlignment::Bottom => {
            let room = vec2(content.width(), content.height() - text.height() - ICON_GAP);
            let size = fit(natural, room)?;
            let slot = size.y + ICON_GAP;
            let top = alignment == AppIconAlignment::Top;
            let share = match vertical {
                AppVerticalAlignment::Top => f32::from(u8::from(top)),
                AppVerticalAlignment::Center => 0.5,
                AppVerticalAlignment::Bottom => f32::from(u8::from(!top)),
            };
            let dy = if top { slot * share } else { -slot * share };
            let group_x = text.center().x;
            let y = if top {
                text.top() + dy - slot
            } else {
                text.bottom() + dy + ICON_GAP
            };
            IconPlacement {
                icon: Rect::from_min_size(pos2(group_x - size.x * 0.5, y), size),
                text_offset: vec2(0.0, dy),
                behind_text: false,
            }
        }
    };
    Some(placement)
}

/// Paint the placed icon. Pixels need the texture the host prepared; a
/// raster icon without one is not drawn.
pub(super) fn paint(
    painter: &egui::Painter,
    icon: &UiTableIcon,
    rect: Rect,
    icon_texture: IconTexture<'_>,
) {
    match icon {
        UiTableIcon::Hidden => {}
        UiTableIcon::Raster(image) => {
            if let Some(texture) = icon_texture(image) {
                painter.image(
                    texture,
                    rect,
                    Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
                    egui::Color32::WHITE,
                );
            }
        }
        status => crate::overlay::product_ui::paint_status_icon(painter, rect, status),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plots::app_control::AppControlKind;

    fn button(alignment: AppIconAlignment, text_alignment: AppTextAlignment) -> AppControlFrame {
        let mut frame = AppControlFrame::defaults(1, AppControlKind::PushButton);
        frame.icon = Some(UiTableIcon::Info);
        frame.icon_alignment = alignment;
        frame.alignment = text_alignment;
        frame
    }

    #[test]
    fn every_icon_alignment_places_the_icon_against_the_text() {
        let content = Rect::from_min_max(pos2(0.0, 0.0), pos2(200.0, 60.0));
        // Centered 40x14 text.
        let text = Rect::from_center_size(content.center(), vec2(40.0, 14.0));
        let at = |alignment, text_alignment| {
            place(&button(alignment, text_alignment), content, Some(text)).unwrap()
        };
        let left = at(AppIconAlignment::Left, AppTextAlignment::Center);
        assert_eq!(left.text_offset, vec2(10.0, 0.0));
        assert_eq!(left.icon.right() + ICON_GAP, text.left() + 10.0);
        let right = at(AppIconAlignment::Right, AppTextAlignment::Center);
        assert_eq!(right.text_offset, vec2(-10.0, 0.0));
        assert_eq!(right.icon.left() - ICON_GAP, text.right() - 10.0);
        let top = at(AppIconAlignment::Top, AppTextAlignment::Center);
        assert_eq!(top.text_offset, vec2(0.0, 10.0));
        assert_eq!(top.icon.bottom() + ICON_GAP, text.top() + 10.0);
        assert_eq!(top.icon.center().x, text.center().x);
        let bottom = at(AppIconAlignment::Bottom, AppTextAlignment::Center);
        assert_eq!(bottom.text_offset, vec2(0.0, -10.0));
        assert_eq!(bottom.icon.top() - ICON_GAP, text.bottom() - 10.0);
        let center = at(AppIconAlignment::Center, AppTextAlignment::Center);
        assert!(center.behind_text);
        assert_eq!(center.icon.center(), content.center());
        // Margins sit at the edge; centered text does not move.
        let margin = at(AppIconAlignment::LeftMargin, AppTextAlignment::Center);
        assert_eq!(margin.icon.left(), 0.0);
        assert_eq!(margin.text_offset, Vec2::ZERO);
        let margin = at(AppIconAlignment::RightMargin, AppTextAlignment::Center);
        assert_eq!(margin.icon.right(), 200.0);
        assert_eq!(margin.text_offset, Vec2::ZERO);
        // 'leftmargin' with left text equals 'left'.
        let text = Rect::from_min_size(pos2(0.0, 23.0), vec2(40.0, 14.0));
        let margin = place(
            &button(AppIconAlignment::LeftMargin, AppTextAlignment::Left),
            content,
            Some(text),
        )
        .unwrap();
        let left = place(
            &button(AppIconAlignment::Left, AppTextAlignment::Left),
            content,
            Some(text),
        )
        .unwrap();
        assert_eq!(margin, left);
    }

    #[test]
    fn empty_text_uses_the_text_alignment_and_full_text_hides_the_icon() {
        let content = Rect::from_min_max(pos2(0.0, 0.0), pos2(200.0, 60.0));
        let mut frame = button(AppIconAlignment::Top, AppTextAlignment::Right);
        frame.label_text_style.vertical_alignment = AppVerticalAlignment::Bottom;
        let placed = place(&frame, content, None).unwrap();
        assert_eq!(placed.icon.max, content.max);
        // Text that fills the button leaves no room for a side icon.
        let full = Rect::from_min_max(pos2(0.0, 23.0), pos2(198.0, 37.0));
        assert!(place(
            &button(AppIconAlignment::Left, AppTextAlignment::Left),
            content,
            Some(full)
        )
        .is_none());
        // Images scale down to fit, never up.
        let image = crate::plots::figure::UiTableRasterIcon::from_rgba8(
            2,
            2,
            vec![255; 16].into_boxed_slice(),
        )
        .map(std::sync::Arc::new)
        .unwrap();
        frame.icon = Some(UiTableIcon::Raster(image));
        assert_eq!(
            place(&frame, content, None).unwrap().icon.size(),
            vec2(2.0, 2.0)
        );
        frame.icon = Some(UiTableIcon::Hidden);
        assert!(place(&frame, content, None).is_none());
    }
}
