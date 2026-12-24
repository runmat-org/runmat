//! Flat drawings as plain values: boards, schematics and drawing sheets in millimeters, y up.
//!
//! The design crates lay a drawing out as items, and the renderer draws and picks them. Every item
//! carries the ID it picks as, so neither side needs the other's types.

use serde::{Deserialize, Serialize};

/// One thing drawn: a pad, a track, a line of text.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Item {
    /// The ID the item picks as; empty for decoration.
    #[serde(default)]
    pub id: String,
    pub kind: String,
    pub layer: String,
    /// The drawing style's name (`track`, `pad`, `courtyard`).
    pub style: String,
    pub shape: Shape,
    /// The net a copper item carries; empty for copper on no net.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub net: Option<String>,
    /// Stroke width; the style's own when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<f64>,
    /// Every layer of an item on more than one (a through-hole pad, a via).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Shape {
    Rect {
        x: f64,
        y: f64,
        w: f64,
        h: f64,
    },
    Circle {
        x: f64,
        y: f64,
        r: f64,
    },
    /// `points` holds x and y in turn.
    Polyline {
        points: Vec<f64>,
        #[serde(default)]
        closed: bool,
    },
    /// The outer ring, then its holes.
    Polygon {
        rings: Vec<Vec<f64>>,
    },
    Text(Text),
}

/// One line of text on its baseline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Text {
    pub x: f64,
    pub y: f64,
    pub text: String,
    /// Text height (the font's em).
    pub size: f64,
    #[serde(default)]
    pub anchor: TextAnchor,
    /// Degrees, counter-clockwise about the anchor.
    #[serde(default)]
    pub rotation: f64,
    /// Seen through the board: letters reflect across the vertical through the anchor, then turn.
    #[serde(default)]
    pub mirrored: bool,
    /// How long the text keeps its letters as it shrinks: 0 goes first, 2 last.
    #[serde(default = "last_to_go")]
    pub lod: u8,
    #[serde(default)]
    pub small: SmallText,
}

fn last_to_go() -> u8 {
    2
}

/// Which part of a line of text sits on its anchor point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TextAnchor {
    #[default]
    Start,
    Middle,
    End,
}

/// What text too small to read draws as.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SmallText {
    #[default]
    Bar,
    Hide,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Bounds {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

/// A drawing, given as what changed since the last one: runs of items kept and items that are new.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneEdit {
    /// Layers in draw order, bottom first.
    pub layers: Vec<String>,
    pub bounds: Bounds,
    pub parts: Vec<ScenePart>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScenePart {
    /// `[first, count]` of the last drawing's items.
    Keep(usize, usize),
    New(Vec<Item>),
}
