//! Leaders, dimensions and notes the drawings share.

use super::{arrowhead, text_width, Drawing, ROW, TEXT, THIN};
use crate::geom::poly::PolySet;
use crate::geom::{mm, to_mm, Coord, Point, Rect};

/// What a sheet says besides the board: its revision and the layout's own notes.
#[derive(Clone, Copy, Debug, Default)]
pub struct SheetText<'a> {
    pub revision: Option<&'a str>,
    pub notes: &'a [String],
}

impl SheetText<'_> {
    pub(super) fn revision(&self) -> Option<&str> {
        self.revision.map(str::trim).filter(|r| !r.is_empty())
    }
    /// `CAMERA FOLD DRAWING  REV B`.
    pub(super) fn heading(&self, board: &str, sheet: &str) -> String {
        let name = board.to_uppercase();
        match self.revision() {
            Some(r) => format!("{name} {sheet}  REV {}", r.to_uppercase()),
            None => format!("{name} {sheet}"),
        }
    }
    /// `camera fold drawing, revision B`.
    pub(super) fn title(&self, board: &str, sheet: &str) -> String {
        match self.revision() {
            Some(r) => format!("{board} {sheet}, revision {r}"),
            None => format!("{board} {sheet}"),
        }
    }
}

/// A length in millimetres to the micrometre.
pub(super) fn len(v: Coord) -> String {
    format!("{:.3}", to_mm(v))
}

/// A thickness in millimetres: to the micrometre, or to a tenth of one when it needs it.
pub(super) fn thick(v: Coord) -> String {
    match v % 1_000 {
        0 => len(v),
        _ => format!("{:.4}", to_mm(v)),
    }
}

/// An angle, without trailing zeros.
pub(super) fn deg(v: f64) -> String {
    let s = format!("{v:.2}");
    s.trim_end_matches('0').trim_end_matches('.').to_owned()
}

/// Where labels of `sizes` go so that none overlap and each is as near its target as the rest
/// allow. `targets` are in order; the result is the labels' centres.
fn spread(targets: &[Coord], sizes: &[Coord], gap: Coord) -> Vec<Coord> {
    // Least distance of each label from the first; what is left must not decrease.
    let mut from_first = vec![0; targets.len()];
    for k in 1..targets.len() {
        from_first[k] = from_first[k - 1] + (sizes[k - 1] + sizes[k]) / 2 + gap;
    }
    let mut groups: Vec<(Coord, Coord)> = Vec::new();
    for (t, f) in targets.iter().zip(&from_first) {
        groups.push((t - f, 1));
        while let [.., (a, n), (b, m)] = groups[..] {
            if a * m <= b * n {
                break;
            }
            groups.truncate(groups.len() - 2);
            groups.push((a + b, n + m));
        }
    }
    let shifts = groups
        .iter()
        .flat_map(|(sum, n)| std::iter::repeat_n(sum / n, *n as usize));
    shifts.zip(&from_first).map(|(s, f)| s + f).collect()
}

/// The side of the view its labels stand on, and where their leaders start to fan out.
#[derive(Clone, Copy)]
pub(super) enum Edge {
    Above(Coord),
    Below(Coord),
    Right(Coord),
}

/// Labels in a row along `edge`, each with a leader to its target.
pub(super) fn fan(d: &mut Drawing, mut items: Vec<(Point, String)>, edge: Edge) {
    let jog = mm(3.0);
    let along = |p: Point| match edge {
        Edge::Right(_) => p.y,
        _ => p.x,
    };
    items.sort_by(|a, b| along(a.0).cmp(&along(b.0)).then(a.1.cmp(&b.1)));
    let targets: Vec<Coord> = items.iter().map(|(p, _)| along(*p)).collect();
    let sizes: Vec<Coord> = items
        .iter()
        .map(|(_, t)| match edge {
            Edge::Right(_) => TEXT,
            _ => text_width(t, TEXT),
        })
        .collect();
    let gap = match edge {
        Edge::Right(_) => mm(0.6),
        _ => mm(1.5),
    };
    let at = spread(&targets, &sizes, gap);
    for (((target, text), c), size) in items.into_iter().zip(at).zip(sizes) {
        let (knee, end, text_at) = match edge {
            Edge::Above(y) => (
                Point::new(target.x, y),
                Point::new(c, y + jog),
                Point::new(c - size / 2, y + jog + mm(0.6)),
            ),
            Edge::Below(y) => (
                Point::new(target.x, y),
                Point::new(c, y - jog),
                Point::new(c - size / 2, y - jog - mm(0.6) - TEXT),
            ),
            Edge::Right(x) => (
                Point::new(x, target.y),
                Point::new(x + jog, c),
                Point::new(x + jog + mm(0.6), c - TEXT / 2),
            ),
        };
        d.line(vec![target, knee, end], THIN);
        d.text(text_at, TEXT, text);
    }
}

/// Names the corner of `bb` that X and Y are measured from.
pub(super) fn datum(d: &mut Drawing, bb: Rect) {
    let x = bb.min.x - mm(1.5) - text_width("datum", TEXT);
    d.text(Point::new(x, bb.min.y - mm(3.0)), TEXT, "datum");
}

/// The overall size of `bb`: a dimension line 5 mm under it and one 5 mm to its left. The
/// width is written clear of leaders that cross the line at `crossed`, where there is room.
pub(super) fn size_dimensions(
    d: &mut Drawing,
    bb: Rect,
    width: &str,
    height: &str,
    crossed: &[Coord],
) {
    let y = bb.min.y - mm(5.0);
    d.line(vec![Point::new(bb.min.x, y), Point::new(bb.max.x, y)], THIN);
    arrowhead(d, Point::new(bb.min.x, y), -1, 0);
    arrowhead(d, Point::new(bb.max.x, y), 1, 0);
    for x in [bb.min.x, bb.max.x] {
        d.line(
            vec![
                Point::new(x, bb.min.y - mm(1.0)),
                Point::new(x, y - mm(1.0)),
            ],
            THIN,
        );
    }
    let w = text_width(width, TEXT);
    let clear = |x: &Coord| {
        let near = |c: &Coord| (x - mm(0.6)..=x + w + mm(0.6)).contains(c);
        !crossed.iter().any(near)
    };
    let centered = bb.center().x - w / 2;
    let step = bb.width() / 20;
    let x = (0..10)
        .flat_map(|k| [centered + k * step, centered - k * step])
        .find(clear)
        .unwrap_or(centered);
    d.text(Point::new(x, y - mm(2.8)), TEXT, width);
    let x = bb.min.x - mm(5.0);
    d.line(vec![Point::new(x, bb.min.y), Point::new(x, bb.max.y)], THIN);
    arrowhead(d, Point::new(x, bb.min.y), 0, -1);
    arrowhead(d, Point::new(x, bb.max.y), 0, 1);
    for yy in [bb.min.y, bb.max.y] {
        d.line(
            vec![
                Point::new(bb.min.x - mm(1.0), yy),
                Point::new(x - mm(1.0), yy),
            ],
            THIN,
        );
    }
    d.text(
        Point::new(
            x - text_width(height, TEXT) - mm(1.5),
            bb.center().y - TEXT / 2,
        ),
        TEXT,
        height,
    );
}

/// The edges of `set`, closed.
pub(super) fn edges(d: &mut Drawing, set: &PolySet, width: Coord) {
    for mut r in set.rings() {
        r.extend(r.first().copied());
        d.line(r, width);
    }
}

/// A chain line from `a` to `b`: long dash, short dash.
pub(super) fn chain_line(d: &mut Drawing, a: Point, b: Point, width: Coord) {
    let ((ax, ay), (bx, by)) = (a.to_f(), b.to_f());
    let l = a.dist(b);
    let at = |t: f64| Point::from_f(ax + (bx - ax) * t / l, ay + (by - ay) * t / l);
    let mut t = 0.0;
    for dash in [1.5e6, 0.4e6].into_iter().cycle() {
        if t >= l {
            break;
        }
        d.line(vec![at(t), at((t + dash).min(l))], width);
        t += dash + 0.4e6;
    }
}

/// `text` in lines of at most `width` characters, broken at spaces.
fn wrap(text: &str, width: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for word in text.split_whitespace() {
        match out.last_mut() {
            Some(l) if l.chars().count() + 1 + word.chars().count() <= width => {
                l.push(' ');
                l.push_str(word);
            }
            _ => out.push(word.to_owned()),
        }
    }
    out
}

/// A heading with numbered notes under it, long ones wrapped; returns the bottom edge.
pub(super) fn notes(d: &mut Drawing, at: Point, title: &str, notes: &[String]) -> Coord {
    let mut y = at.y;
    d.text(at, TEXT, title);
    for (i, n) in notes.iter().enumerate() {
        for (k, l) in wrap(n, 100).into_iter().enumerate() {
            y -= ROW;
            let lead = if k == 0 {
                format!("{}. ", i + 1)
            } else {
                "   ".into()
            };
            d.text(Point::new(at.x, y), TEXT, format!("{lead}{l}"));
        }
    }
    y
}

/// The largest of `scales` at which `size` is no longer than `room`; the first when none is.
pub(super) fn scale(scales: &[i64], size: f64, room: f64) -> i64 {
    let fits = |s: &&i64| size * **s as f64 <= room;
    *scales.iter().rev().find(fits).unwrap_or(&scales[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_keep_apart_and_stay_near_their_targets() {
        assert_eq!(spread(&[0, 100], &[10, 10], 2), [0, 100]);
        assert_eq!(spread(&[50, 50, 50], &[10, 10, 10], 2), [38, 50, 62]);
        let at = spread(&[0, 1, 2, 90], &[10, 10, 10, 10], 2);
        assert!(at.windows(2).all(|w| w[1] - w[0] >= 12), "{at:?}");
        assert_eq!(at[3], 90);
        assert!(spread(&[], &[], 2).is_empty());
    }

    #[test]
    fn notes_wrap_at_spaces() {
        assert_eq!(wrap("one two three", 7), ["one two", "three"]);
        assert_eq!(wrap("unbreakable x", 4), ["unbreakable", "x"]);
    }
}
