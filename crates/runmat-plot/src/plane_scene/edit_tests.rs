//! An edited drawing is the one its items make sent whole: the same pixels, picks and requests for
//! letters after every step of long random runs of edits.

use super::cpu::CpuPainter;
use super::frame::View;
use super::plane::Plane;
use super::state::State;
use super::text::font::PlaneFont;
use runmat_types::plane::{Bounds, Item, Scene, SceneEdit, ScenePart, Shape, SmallText, Text};

/// Numbers that look random and are the same in every run.
struct Dice(u64);

impl Dice {
    fn below(&mut self, end: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % end
    }

    /// A place on the board to a tenth of a millimeter.
    fn at(&mut self, side: f64) -> [f64; 2] {
        [0; 2].map(|_| self.below((side * 10.0) as usize) as f64 / 10.0)
    }

    fn one<'a>(&mut self, of: &[&'a str]) -> &'a str {
        of[self.below(of.len())]
    }
}

const COPPER: [&str; 3] = ["F.Cu", "In1.Cu", "B.Cu"];

/// An item of any kind a board has, somewhere on it.
fn item(dice: &mut Dice, side: f64) -> Item {
    let [x, y] = dice.at(side);
    let id = dice.below(1_000_000);
    let layer = dice.one(&COPPER);
    let (kind, layer, style, shape, width) = match dice.below(12) {
        0..=3 => {
            let mut points = vec![x, y];
            // Most tracks are short; some cross the board.
            let reach = [1.0, 2.0, 5.0, side][dice.below(4)];
            for _ in 0..1 + dice.below(3) {
                let by = dice.at(reach);
                let n = points.len();
                points.extend([points[n - 2] + by[0], points[n - 1] + by[1] - reach / 2.0]);
            }
            let line = Shape::Polyline {
                points,
                closed: false,
            };
            let width = [0.15, 0.25, 0.8][dice.below(3)];
            ("track", layer, "track", line, Some(width))
        }
        4 | 5 => {
            let r = 0.2 + dice.below(8) as f64 / 10.0;
            ("pad", "Pads.TH", "padth", Shape::Circle { x, y, r }, None)
        }
        6 => (
            "pad",
            "Drills",
            "drill",
            Shape::Circle { x, y, r: 0.3 },
            None,
        ),
        7 => {
            let [w, h] = [1.2, 0.6];
            ("pad", layer, "pad", Shape::Rect { x, y, w, h }, None)
        }
        8 => {
            // A pour with a hole, of more corners than are drawn in one piece.
            let r = 1.0 + dice.below(side as usize * 5) as f64 / 10.0;
            let ring = |r: f64, sides: usize| -> Vec<f64> {
                let turn = std::f64::consts::TAU / sides as f64;
                let corner = |k: usize| {
                    let (sin, cos) = (k as f64 * turn).sin_cos();
                    let r = if k.is_multiple_of(2) { r } else { r * 0.8 };
                    [x + r * cos, y + r * sin]
                };
                (0..sides).flat_map(corner).collect()
            };
            let rings = vec![ring(r, 48), ring(r / 3.0, 6)];
            ("zone", layer, "fill", Shape::Polygon { rings }, None)
        }
        9 => {
            let r = 0.5;
            ("drc", "DRC", "drc", Shape::Circle { x, y, r }, None)
        }
        _ => {
            let text = dice.one(&["R17", "10 kΩ", "U3 pin", "抵抗"]).to_string();
            let mut text = Text::new([x, y], text, 0.8, Default::default());
            text.rotation = [0.0, 90.0, 37.0][dice.below(3)];
            text.mirrored = dice.below(4) == 0;
            if dice.below(3) == 0 {
                text.small = SmallText::Hide;
            }
            ("label", "F.SilkS", "silktext", Shape::Text(text), None)
        }
    };
    let net = (kind != "label" && kind != "drc").then(|| dice.one(&["GND", "VCC", "A"]).into());
    Item {
        id: format!("{kind}:{id}"),
        kind: kind.into(),
        layer: layer.into(),
        style: style.into(),
        shape,
        net,
        width,
        layers: Vec::new(),
    }
}

fn moved(item: &mut Item, [dx, dy]: [f64; 2]) {
    let pairs = |points: &mut Vec<f64>| {
        for p in points.chunks_exact_mut(2) {
            (p[0], p[1]) = (p[0] + dx, p[1] + dy);
        }
    };
    match &mut item.shape {
        Shape::Rect { x, y, .. } | Shape::Circle { x, y, .. } => (*x, *y) = (*x + dx, *y + dy),
        Shape::Polyline { points, .. } => pairs(points),
        Shape::Polygon { rings } => rings.iter_mut().for_each(pairs),
        Shape::Text(t) => (t.x, t.y) = (t.x + dx, t.y + dy),
    }
}

/// Changes the drawing in one way a person or a recompile does.
fn change(scene: &mut Scene, past: &[Scene], dice: &mut Dice, side: f64) -> &'static str {
    let count = scene.items.len();
    let first = dice.below(count);
    let some = first..(first + 1 + dice.below(6)).min(count);
    let done = match dice.below(10) {
        0..=2 => {
            let by = dice.at(6.0).map(|v| v - 3.0);
            scene.items[some].iter_mut().for_each(|i| moved(i, by));
            "move"
        }
        3 => {
            let new: Vec<Item> = (0..4).map(|_| item(dice, side)).collect();
            scene.items.splice(first..first, new);
            "add"
        }
        4 if count > 40 => {
            scene.items.drain(some);
            "delete"
        }
        5 => {
            for i in &mut scene.items[some] {
                i.width = i.width.map(|w| w * 1.5);
                i.net = i.net.take().filter(|_| dice.below(2) == 0);
                if COPPER.contains(&i.layer.as_str()) {
                    i.layer = dice.one(&COPPER).into();
                }
            }
            "restyle"
        }
        6 => {
            scene.layers.rotate_left(1);
            "layers"
        }
        7 => {
            let taken: Vec<Item> = scene.items.drain(some).collect();
            let to = dice.below(scene.items.len());
            scene.items.splice(to..to, taken);
            "reorder"
        }
        8 if !past.is_empty() => {
            *scene = past[dice.below(past.len())].clone();
            "undo"
        }
        _ => {
            // Past the board's edge, and by enough to need other tiles.
            moved(&mut scene.items[first], [side * 1.5, 0.0]);
            "move far"
        }
    };
    scene.bounds = Bounds::of(&scene.items);
    done
}

fn state(scene: &Scene, dice: &mut Dice) -> State {
    let mut id = || scene.items[dice.below(scene.items.len())].id.clone();
    let mut state = State {
        selected: vec![id(), id()],
        hovered: Some(id()),
        ..State::default()
    };
    match dice.below(4) {
        0 => state.nets = vec!["GND".into()],
        1 => state.active_layer = Some("In1.Cu".into()),
        _ => {}
    }
    state
}

fn plane() -> Plane {
    Plane::new(PlaneFont::parse(crate::ui_font_data::INTER_REGULAR).expect("font"))
}

fn views(b: &Bounds, side: f64) -> [View; 2] {
    let size = [240, 200];
    let fit = View {
        x: b.min_x,
        y: b.max_y,
        zoom: 240.0 / (b.max_x - b.min_x),
        size,
        ratio: 1.0,
    };
    let near = View {
        x: side * 0.3,
        y: side * 0.6,
        zoom: 700.0 / side,
        ..fit
    };
    [fit, near]
}

/// The plane kept through every edit against a new one that is sent the same items whole.
fn check(edited: &mut (Plane, CpuPainter), scene: &Scene, shown: &State, side: f64, step: &str) {
    let mut whole = plane();
    whole.edit(SceneEdit::between(&Scene::default(), scene));
    whole.show(shown.clone());
    let mut painter = CpuPainter::default();
    painter.take_drawing(&whole);
    let (plane, kept) = edited;
    kept.take_drawing(plane);
    let texts = |plane: &Plane, view: &View| -> Vec<String> {
        let wanted = plane.wanted(view).into_iter();
        wanted.map(|w| format!("{} {}", w.text, w.size)).collect()
    };
    for (nth, view) in views(&scene.bounds, side).iter().enumerate() {
        let one = kept.paint(plane, view).bytes();
        let two = painter.paint(&whole, view).bytes();
        let off = one.iter().zip(two).filter(|(a, b)| a != b).count();
        assert_eq!(off, 0, "{step}: bytes that differ in view {nth}");
        assert_eq!(texts(plane, view), texts(&whole, view), "{step}: letters");
    }
    let mut dice = Dice(9);
    for _ in 0..120 {
        let [x, y] = dice.at(side);
        assert_eq!(
            plane.at(x, y, 0.2),
            whole.at(x, y, 0.2),
            "{step}: picks at {x}, {y}"
        );
    }
}

#[test]
fn an_edited_drawing_is_the_one_sent_whole() {
    // Boards of a few and of many items to a tile, small and large.
    for (seed, count, side) in [(1, 60, 12.0), (2, 400, 40.0), (3, 900, 130.0)] {
        let mut dice = Dice(0x9e37_79b9 * seed);
        let items: Vec<Item> = (0..count).map(|_| item(&mut dice, side)).collect();
        let layers = ["B.Cu", "In1.Cu", "F.Cu", "Pads.TH", "Drills", "F.SilkS"];
        let mut scene = Scene {
            bounds: Bounds::of(&items),
            items,
            layers: layers.map(String::from).to_vec(),
            notes: Vec::new(),
        };
        let mut edited = (plane(), CpuPainter::default());
        edited.0.edit(SceneEdit::between(&Scene::default(), &scene));
        let mut past: Vec<Scene> = Vec::new();
        let mut done = Vec::new();
        for step in 0..60 {
            let last = scene.clone();
            let what = change(&mut scene, &past, &mut dice, side);
            past.push(last.clone());
            done.push(what);
            edited.0.edit(SceneEdit::between(&last, &scene));
            let shown = state(&scene, &mut dice);
            edited.0.show(shown.clone());
            let step = format!("board {seed}, edit {step} ({what})");
            check(&mut edited, &scene, &shown, side, &step);
        }
        for what in [
            "move", "add", "delete", "restyle", "layers", "reorder", "undo", "move far",
        ] {
            assert!(done.contains(&what), "board {seed} had no {what}");
        }
    }
}

/// A part of an edit may name an item another part keeps too.
#[test]
fn an_item_kept_twice_is_there_twice() {
    let mut dice = Dice(77);
    let items: Vec<Item> = (0..50).map(|_| item(&mut dice, 20.0)).collect();
    let mut scene = Scene {
        bounds: Bounds::of(&items),
        items,
        ..Scene::default()
    };
    let mut edited = (plane(), CpuPainter::default());
    edited.0.edit(SceneEdit::between(&Scene::default(), &scene));
    let keeps = [(10, 20), (0, 15), (12, 3), (40, 10)];
    let items = keeps.map(|(first, count)| scene.items[first..first + count].to_vec());
    scene.items = items.concat();
    edited.0.edit(SceneEdit {
        layers: Vec::new(),
        bounds: scene.bounds,
        notes: Vec::new(),
        parts: keeps
            .map(|(first, count)| ScenePart::Keep(first, count))
            .to_vec(),
    });
    check(&mut edited, &scene, &State::default(), 20.0, "kept twice");
}
