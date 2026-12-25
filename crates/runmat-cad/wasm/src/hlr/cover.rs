//! Which samples of a view the model covers.
//!
//! The model's triangles are bucketed on a grid in view space, and a sample meets only the
//! triangles of its cell. A cell keeps its triangles nearest the viewer first, each with its box
//! in the view: a sample reads down the list to the first triangle that is behind it, and works
//! out the ray's crossing only for a triangle whose box it lies in. The box and the depth are
//! widened by more than the crossing's rounding, so they leave out only triangles the crossing
//! would refuse.

use super::{cross, dot, sub, Axes, Model, P3};

/// A triangle in a cell: its box in the view, in steps of the grid ([`Cover::step`]), and its
/// nearest point to the viewer, all widened. An airliner's view has millions of these, so an
/// entry stays at 16 bytes.
#[derive(Clone, Copy, Default)]
struct Entry {
    lo: [u16; 2],
    hi: [u16; 2],
    top: f32,
    /// Counted through the model's faces.
    tri: u32,
}
const _: () = assert!(std::mem::size_of::<Entry>() == 16);

/// The model's triangles as a view's samples meet them.
pub(super) struct Cover<'a> {
    model: &'a Model,
    axes: Axes,
    toward: P3,
    lo: [f64; 2],
    cell: f64,
    n: usize,
    /// Where each cell's entries start in `entries`; one more than there are cells.
    starts: Vec<u32>,
    entries: Vec<Entry>,
    /// The face of each triangle, and the first triangle of each face.
    faces: Vec<u32>,
    firsts: Vec<u32>,
    /// The model's box in model space, and the length of its diagonal.
    room: [P3; 2],
    reach: f64,
}

fn down(x: f64) -> f32 {
    (x as f32).next_down()
}
fn up(x: f64) -> f32 {
    (x as f32).next_up()
}

impl<'a> Cover<'a> {
    pub(super) fn new(model: &'a Model, axes: &Axes) -> Cover<'a> {
        let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
        let mut room = [[f64::MAX; 3], [f64::MIN; 3]];
        for p in model.faces.iter().flat_map(|f| &f.tris).flatten() {
            let q = [dot(*p, axes.u), dot(*p, axes.v)];
            for k in 0..2 {
                lo[k] = lo[k].min(q[k]);
                hi[k] = hi[k].max(q[k]);
            }
            for (k, x) in p.iter().enumerate() {
                room[0][k] = room[0][k].min(*x);
                room[1][k] = room[1][k].max(*x);
            }
        }
        // About four triangles per cell over the model's box. The cells only narrow the
        // candidates; the result is the same.
        let triangles: usize = model.faces.iter().map(|f| f.tris.len()).sum();
        let n = ((triangles as f64 / 4.0).sqrt() as usize).clamp(64, 512);
        let cell = ((hi[0] - lo[0]).max(hi[1] - lo[1]) / n as f64).max(1e-6);
        let mut faces = Vec::with_capacity(triangles);
        let mut firsts = Vec::with_capacity(model.faces.len());
        for (face, f) in model.faces.iter().enumerate() {
            firsts.push(faces.len() as u32);
            faces.extend(std::iter::repeat_n(face as u32, f.tris.len()));
        }
        let mut cover = Cover {
            model,
            axes: *axes,
            toward: axes.depth.map(|x| -x),
            lo,
            cell,
            n,
            starts: Vec::new(),
            entries: Vec::new(),
            faces,
            firsts,
            room,
            reach: dot(sub(room[1], room[0]), sub(room[1], room[0])).sqrt(),
        };
        cover.fill();
        cover
    }

    fn fill(&mut self) {
        let mut starts = vec![0u32; self.n * self.n + 1];
        self.each_triangle(|_, [x0, x1, y0, y1], n| {
            for y in y0..=y1 {
                for count in &mut starts[y * n + x0 + 1..=y * n + x1 + 1] {
                    *count += 1;
                }
            }
        });
        for i in 1..starts.len() {
            starts[i] += starts[i - 1];
        }
        let mut entries = vec![Entry::default(); starts[starts.len() - 1] as usize];
        let mut next = starts.clone();
        self.each_triangle(|entry, [x0, x1, y0, y1], n| {
            for y in y0..=y1 {
                for at in &mut next[y * n + x0..=y * n + x1] {
                    entries[*at as usize] = entry;
                    *at += 1;
                }
            }
        });
        for w in starts.windows(2) {
            entries[w[0] as usize..w[1] as usize].sort_unstable_by(|a, b| b.top.total_cmp(&a.top));
        }
        (self.starts, self.entries) = (starts, entries);
    }

    /// Calls `f` with each triangle a ray toward the viewer can cross, the cells its box spans
    /// (`[x0, x1, y0, y1]`) and the grid's width.
    fn each_triangle(&self, mut f: impl FnMut(Entry, [usize; 4], usize)) {
        let (axes, toward) = (&self.axes, self.toward);
        // A sample is this near every triangle ([`Cover::hides`]).
        let reach = 1.1 * self.reach;
        // The view's axes are square to its depth only to the digits they are written with.
        let lean = [dot(toward, axes.u).abs(), dot(toward, axes.v).abs()].map(|x| x * reach);
        for (first, tris) in self
            .firsts
            .iter()
            .zip(self.model.faces.iter().map(|f| &f.tris))
        {
            for (tri, t) in tris.iter().enumerate() {
                let [a, b, c] = *t;
                let (e1, e2) = (sub(b, a), sub(c, a));
                let det = dot(e1, cross(toward, e2)).abs();
                if det < 1e-12 {
                    continue; // Edge-on: a ray never crosses it.
                }
                let (l1, l2) = (dot(e1, e1).sqrt(), dot(e2, e2).sqrt());
                // How far from the triangle a crossing can be and still count: the share of its
                // sides `crosses` allows, and the rounding of a crossing as steep as this one.
                let slack = if det < 1e-10 * l1 * l2 {
                    f64::INFINITY
                } else {
                    1e-6 * (l1 + l2) + 1e-13 * reach * l1 * l2 / det + 1e-12 * reach
                };
                let along = |axis: P3| {
                    let d = t.map(|p| dot(p, axis));
                    (d[0].min(d[1]).min(d[2]), d[0].max(d[1]).max(d[2]))
                };
                let (u, v, w) = (along(axes.u), along(axes.v), along(toward));
                let entry = Entry {
                    lo: [
                        self.step(u.0 - slack - lean[0], 0).floor() as u16,
                        self.step(v.0 - slack - lean[1], 1).floor() as u16,
                    ],
                    hi: [
                        self.step(u.1 + slack + lean[0], 0).ceil() as u16,
                        self.step(v.1 + slack + lean[1], 1).ceil() as u16,
                    ],
                    top: up(w.1 + slack),
                    tri: first + tri as u32,
                };
                let span = [
                    self.index(u.0, 0),
                    self.index(u.1, 0),
                    self.index(v.0, 1),
                    self.index(v.1, 1),
                ];
                f(entry, span, self.n);
            }
        }
    }

    fn index(&self, v: f64, axis: usize) -> usize {
        (((v - self.lo[axis]) / self.cell).floor().max(0.0) as usize).min(self.n - 1)
    }

    /// Where a view coordinate lies on the grid, in 65,535ths of its width. Rounded down for a
    /// low end and up for a high one, and held to the grid by the conversion to `u16`.
    fn step(&self, v: f64, axis: usize) -> f64 {
        (v - self.lo[axis]) / (self.cell * self.n as f64) * f64::from(u16::MAX)
    }

    /// Whether the ray from `p` toward the viewer (against the view's depth) meets a triangle of
    /// a face other than `own` before it leaves the model.
    pub(super) fn hides(&self, p: P3, own: [usize; 2]) -> bool {
        let (u, v) = (dot(p, self.axes.u), dot(p, self.axes.v));
        let cell = self.index(v, 1) * self.n + self.index(u, 0);
        let entries = &self.entries[self.starts[cell] as usize..self.starts[cell + 1] as usize];
        // Far enough in front to hide, past rounding: a face that touches the sample (a frame's
        // flange against the skin's inside) doesn't hide it, and a 3 mm skin over it does, however
        // large the model. Fixed to the model's size it grew to 4 mm on an airliner.
        let tol = (1e-6 * self.cell * self.n as f64).max(1e-4);
        let crossed = |e: &Entry| {
            let face = self.faces[e.tri as usize] as usize;
            !own.contains(&face)
                && crosses(
                    &self.model.faces[face].tris[(e.tri - self.firsts[face]) as usize],
                    p,
                    self.toward,
                    tol,
                )
        };
        // A sample off the model's triangles (an edge of a component drawn as a box) is farther
        // from them than the entries are widened for.
        let near = 0.02 * self.reach;
        if (0..3).any(|k| p[k] < self.room[0][k] - near || p[k] > self.room[1][k] + near) {
            return entries.iter().any(crossed);
        }
        let depth = down(dot(p, self.toward) + 0.99 * tol * dot(self.toward, self.toward));
        let at = [self.step(u, 0), self.step(v, 1)];
        let (low, high) = (at.map(|x| x.floor() as u16), at.map(|x| x.ceil() as u16));
        entries
            .iter()
            .take_while(|e| e.top >= depth)
            .filter(|e| (0..2).all(|k| e.lo[k] <= high[k] && e.hi[k] >= low[k]))
            .any(crossed)
    }
}

/// Whether the ray from `p` along `toward` crosses the triangle more than `tol` away
/// (Möller–Trumbore).
pub(super) fn crosses(&[a, b, c]: &[P3; 3], p: P3, toward: P3, tol: f64) -> bool {
    let (e1, e2) = (sub(b, a), sub(c, a));
    let h = cross(toward, e2);
    let det = dot(e1, h);
    if det.abs() < 1e-12 {
        return false;
    }
    let s = sub(p, a);
    let u = dot(s, h) / det;
    let q = cross(s, e1);
    let v = dot(toward, q) / det;
    // Inclusive: a sample over a shared triangle edge or vertex is covered by its faces.
    let edge = 1e-7;
    if u < -edge || v < -edge || u + v > 1.0 + edge {
        return false;
    }
    dot(e2, q) / det > tol
}

#[cfg(test)]
mod tests {
    use super::super::{axes, Edge, Face};
    use super::*;

    /// A repeatable run of numbers in 0..1.
    struct Numbers(u64);
    impl Numbers {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn point(&mut self, size: f64) -> P3 {
            [0; 3].map(|_| (self.next() - 0.5) * size)
        }
    }

    fn plus(a: P3, b: P3) -> P3 {
        [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
    }

    /// Triangles of every size, thin ones, ones nearly edge-on to `depth`, and plates that touch.
    fn model(size: f64, depth: P3, numbers: &mut Numbers) -> Model {
        let mut faces = Vec::new();
        for i in 0..1500 {
            let a = numbers.point(size);
            let reach = size * [0.5, 0.05, 0.005][i % 3];
            let (mut e1, mut e2) = (numbers.point(reach), numbers.point(reach));
            match i % 7 {
                // Flat along an axis, as most of a real model is.
                0..=2 => (e1[i % 3], e2[i % 3]) = (0.0, 0.0),
                // A sliver.
                3 => e2 = plus(e1.map(|x| x * 0.7), numbers.point(reach * 1e-5)),
                // Nearly edge-on.
                4 => {
                    e1 = plus(
                        depth.map(|x| x * reach),
                        numbers.point(reach * 10f64.powi(-(i as i32 % 14))),
                    )
                }
                _ => {}
            }
            let tris = vec![
                [a, plus(a, e1), plus(a, e2)],
                [plus(a, e1), plus(plus(a, e1), e2), plus(a, e2)],
            ];
            faces.push(Face { tris, body: i });
        }
        Model {
            faces,
            edges: Vec::<Edge>::new(),
            axes: Vec::new(),
            bodies: 1500,
            sections: Vec::new(),
        }
    }

    #[test]
    fn a_sample_is_hidden_exactly_when_a_ray_meets_a_triangle_of_its_cell() {
        let mut numbers = Numbers(0x9e37_79b9_7f4a_7c15);
        let (mut hidden, mut clear) = (0, 0);
        for (size, view) in [
            (40.0, "front"),
            (60_000.0, "top"),
            (60_000.0, "isometric"),
            (900.0, "isometric"),
        ] {
            let axes = axes(view);
            let model = model(size, axes.depth, &mut numbers);
            let cover = Cover::new(&model, &axes);
            let toward = axes.depth.map(|x| -x);
            let tol = (1e-6 * cover.cell * cover.n as f64).max(1e-4);
            for i in 0..3_000 {
                // On a triangle, on its side, a hair off it, or anywhere, off the model too.
                let face = (numbers.next() * 1500.0) as usize;
                let [a, b, c] = model.faces[face].tris[i % 2];
                let (s, t) = (
                    numbers.next(),
                    if i % 3 == 0 { 0.0 } else { numbers.next() },
                );
                let on = plus(
                    a,
                    plus(
                        sub(b, a).map(|x| x * s),
                        sub(c, a).map(|x| x * t * (1.0 - s)),
                    ),
                );
                let p = match i % 5 {
                    0 => plus(on, numbers.point(tol * 4.0)),
                    1 => plus(on, toward.map(|x| x * tol * 2.0 * (numbers.next() - 0.5))),
                    2 => numbers.point(size * 1.3),
                    _ => on,
                };
                let own = [face, (numbers.next() * 1500.0) as usize];
                // Every triangle whose box reaches the sample's cell, one by one.
                let at = [
                    cover.index(dot(p, axes.u), 0),
                    cover.index(dot(p, axes.v), 1),
                ];
                let expected = model
                    .faces
                    .iter()
                    .enumerate()
                    .filter(|(f, _)| !own.contains(f))
                    .any(|(_, f)| {
                        f.tris.iter().any(|t| {
                            let within = |axis: P3, k: usize| {
                                let d = t.map(|p| cover.index(dot(p, axis), k));
                                (d[0].min(d[1]).min(d[2])..=d[0].max(d[1]).max(d[2]))
                                    .contains(&at[k])
                            };
                            within(axes.u, 0) && within(axes.v, 1) && crosses(t, p, toward, tol)
                        })
                    });
                assert_eq!(
                    cover.hides(p, own),
                    expected,
                    "{view} {size} mm: {p:?}, sample {i}"
                );
                if expected {
                    hidden += 1
                } else {
                    clear += 1
                }
            }
        }
        // The samples try both answers.
        assert!(
            hidden > 1_000 && clear > 1_000,
            "{hidden} hidden, {clear} clear"
        );
    }
}
