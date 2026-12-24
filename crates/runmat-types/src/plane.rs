//! Flat drawings as plain values: boards, schematics and drawing sheets in millimeters, y up.
//!
//! The design crates lay a drawing out as items, and the renderer draws and picks them. Every item
//! carries the ID it picks as, so neither side needs the other's types.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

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

impl Text {
    /// Level text that keeps its letters longest.
    pub fn new([x, y]: [f64; 2], text: String, size: f64, anchor: TextAnchor) -> Self {
        Self {
            x,
            y,
            text,
            size,
            anchor,
            rotation: 0.0,
            mirrored: false,
            lod: last_to_go(),
            small: SmallText::Bar,
        }
    }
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

impl Bounds {
    /// The box around the items' points; a page of 100 mm when there are none. A line of text counts
    /// as its anchor.
    pub fn of<'a>(items: impl IntoIterator<Item = &'a Item>) -> Self {
        let (mut low, mut high) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        let mut take = |x: f64, y: f64| {
            low = [low[0].min(x), low[1].min(y)];
            high = [high[0].max(x), high[1].max(y)];
        };
        for item in items {
            match &item.shape {
                Shape::Rect { x, y, w, h } => {
                    take(*x, *y);
                    take(x + w, y + h);
                }
                Shape::Circle { x, y, r } => {
                    take(x - r, y - r);
                    take(x + r, y + r);
                }
                Shape::Polyline { points, .. } => {
                    points.chunks_exact(2).for_each(|p| take(p[0], p[1]));
                }
                Shape::Polygon { rings } => {
                    let points = rings.iter().flat_map(|r| r.chunks_exact(2));
                    points.for_each(|p| take(p[0], p[1]));
                }
                Shape::Text(t) => take(t.x, t.y),
            }
        }
        if low[0] > high[0] {
            (low, high) = ([0.0; 2], [100.0; 2]);
        }
        Self {
            min_x: low[0],
            min_y: low[1],
            max_x: high[0],
            max_y: high[1],
        }
    }
}

/// A whole drawing.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Scene {
    pub items: Vec<Item>,
    /// Layers in draw order, bottom first.
    pub layers: Vec<String>,
    pub bounds: Bounds,
    /// What the view says about the drawing as a whole (`3 unrouted connections`).
    pub notes: Vec<String>,
}

/// A drawing, given as what changed since the last one: runs of items kept and items that are new.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneEdit {
    /// Layers in draw order, bottom first.
    pub layers: Vec<String>,
    pub bounds: Bounds,
    #[serde(default)]
    pub notes: Vec<String>,
    pub parts: Vec<ScenePart>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScenePart {
    /// `[first, count]` of the last drawing's items.
    Keep(usize, usize),
    New(Vec<Item>),
}

impl SceneEdit {
    /// What turns the drawing `last` into `next`. An item that is the same in both is kept wherever
    /// it moved to.
    pub fn between(last: &Scene, next: &Scene) -> Self {
        let mut places: HashMap<Name, Vec<usize>> = HashMap::new();
        for (i, item) in last.items.iter().enumerate() {
            places.entry(name(item)).or_default().push(i);
        }
        let mut parts = Vec::new();
        // An unchanged item usually follows the one before it.
        let mut after = 0;
        for item in &next.items {
            let is = |i: &usize| last.items.get(*i) == Some(item);
            let held = Some(after).filter(is).or_else(|| {
                let same = places.get(&name(item))?;
                same.iter().copied().find(is)
            });
            match (held, parts.last_mut()) {
                (Some(i), Some(ScenePart::Keep(first, count))) if *first + *count == i => {
                    *count += 1;
                }
                (Some(i), _) => parts.push(ScenePart::Keep(i, 1)),
                (None, Some(ScenePart::New(new))) => new.push(item.clone()),
                (None, _) => parts.push(ScenePart::New(vec![item.clone()])),
            }
            after = held.map_or(after, |i| i + 1);
        }
        Self {
            layers: next.layers.clone(),
            bounds: next.bounds,
            notes: next.notes.clone(),
            parts,
        }
    }
}

/// What an item is looked up by: its ID, kind, layer and first point. Items with one name are few.
type Name<'a> = (&'a str, &'a str, &'a str, [u64; 2]);

fn name(item: &Item) -> Name<'_> {
    let start = |points: &[f64]| [0, 1].map(|k| points.get(k).copied().unwrap_or(0.0));
    let at = match &item.shape {
        Shape::Rect { x, y, .. } | Shape::Circle { x, y, .. } => [*x, *y],
        Shape::Polyline { points, .. } => start(points),
        Shape::Polygon { rings } => rings.first().map_or([0.0; 2], |r| start(r)),
        Shape::Text(t) => [t.x, t.y],
    };
    (&item.id, &item.kind, &item.layer, at.map(f64::to_bits))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(id: &str, x: f64) -> Item {
        Item {
            id: id.into(),
            kind: "pad".into(),
            layer: "F.Cu".into(),
            style: "pad".into(),
            shape: Shape::Circle { x, y: 0.0, r: 1.0 },
            net: None,
            width: None,
            layers: Vec::new(),
        }
    }

    fn scene(items: &[Item]) -> Scene {
        Scene {
            items: items.to_vec(),
            ..Scene::default()
        }
    }

    #[test]
    fn an_edit_names_what_stays_and_carries_what_is_new() {
        let [a, b, c, d] = [dot("a", 0.0), dot("", 1.0), dot("", 2.0), dot("d", 3.0)];
        let last = scene(&[a.clone(), b.clone(), c.clone(), d.clone()]);
        let moved = dot("a", 9.0);
        let next = [
            moved.clone(),
            b.clone(),
            c.clone(),
            dot("e", 4.0),
            d.clone(),
            b,
        ];
        let edit = SceneEdit::between(&last, &scene(&next));
        let parts = [
            ScenePart::New(vec![moved]),
            ScenePart::Keep(1, 2),
            ScenePart::New(vec![dot("e", 4.0)]),
            ScenePart::Keep(3, 1),
            ScenePart::Keep(1, 1),
        ];
        assert_eq!(edit.parts, parts);
    }

    #[test]
    fn bounds_hold_every_point() {
        let mut line = dot("l", 0.0);
        line.shape = Shape::Polyline {
            points: vec![-5.0, 2.0, 7.0, -3.0],
            closed: false,
        };
        let bounds = Bounds::of(&[line, dot("a", 9.0)]);
        let sides = [bounds.min_x, bounds.min_y, bounds.max_x, bounds.max_y];
        assert_eq!(sides, [-5.0, -3.0, 10.0, 2.0]);
        assert_eq!(Bounds::of(&[]).max_x, 100.0);
    }
}
