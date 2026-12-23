//! Structured test meshes: each box cell splits into 24 tetrahedra around its center, so no
//! tetrahedron has two exterior faces and mapped round surfaces keep good elements.
use runmat_analysis_fea::physics::structural::impact::{ImpactElements, SurfaceFace};
use std::collections::BTreeMap;

pub struct Mesh {
    pub x: Vec<[f64; 3]>,
    pub quadratic: Vec<[u32; 10]>,
    pub faces: Vec<SurfaceFace>,
}

const EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]];

impl Mesh {
    /// Cells between the given grid lines, moved by `map`; `project` places midsides of
    /// exterior edges.
    pub fn grid(
        lines: [&[f64]; 3],
        map: impl Fn([f64; 3]) -> [f64; 3],
        project: impl Fn([f64; 3], [f64; 3], [f64; 3]) -> [f64; 3],
    ) -> Self {
        let cells = [lines[0].len() - 1, lines[1].len() - 1, lines[2].len() - 1];
        // Doubled lattice: even entries are grid lines, odd entries cell middles.
        let mut ids: BTreeMap<[usize; 3], u32> = BTreeMap::new();
        let mut x = Vec::new();
        let at = |axis: usize, i: usize| {
            if i.is_multiple_of(2) {
                lines[axis][i / 2]
            } else {
                0.5 * (lines[axis][i / 2] + lines[axis][i / 2 + 1])
            }
        };
        let mut node = |key: [usize; 3], x: &mut Vec<[f64; 3]>| {
            *ids.entry(key).or_insert_with(|| {
                x.push(map([at(0, key[0]), at(1, key[1]), at(2, key[2])]));
                x.len() as u32 - 1
            })
        };
        let mut tets: Vec<[u32; 4]> = Vec::new();
        for k in 0..cells[2] {
            for j in 0..cells[1] {
                for i in 0..cells[0] {
                    let base = [2 * i, 2 * j, 2 * k];
                    let center = node([base[0] + 1, base[1] + 1, base[2] + 1], &mut x);
                    for axis in 0..3 {
                        for side in [0, 2] {
                            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                            let corner = |a: usize, b: usize| {
                                let mut key = base;
                                key[axis] += side;
                                key[u] += a;
                                key[v] += b;
                                key
                            };
                            let middle = node(corner(1, 1), &mut x);
                            let ring = [corner(0, 0), corner(2, 0), corner(2, 2), corner(0, 2)]
                                .map(|key| node(key, &mut x));
                            for e in 0..4 {
                                let mut tet = [ring[e], ring[(e + 1) % 4], middle, center];
                                if volume(&x, &tet) < 0.0 {
                                    tet.swap(0, 1);
                                }
                                tets.push(tet);
                            }
                        }
                    }
                }
            }
        }
        let mut count: BTreeMap<[u32; 3], ([u32; 3], usize)> = BTreeMap::new();
        for tet in &tets {
            for f in [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]] {
                let face = f.map(|n: usize| tet[n]);
                let mut key = face;
                key.sort_unstable();
                count.entry(key).or_insert((face, 0)).1 += 1;
            }
        }
        let exterior: Vec<[u32; 3]> = count
            .values()
            .filter(|(_, n)| *n == 1)
            .map(|(face, _)| *face)
            .collect();
        let mut outer = std::collections::BTreeSet::new();
        for face in &exterior {
            for e in 0..3 {
                let (a, b) = (face[e], face[(e + 1) % 3]);
                outer.insert((a.min(b), a.max(b)));
            }
        }
        let mut middles: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut middle = |a: u32, b: u32, x: &mut Vec<[f64; 3]>| {
            let key = (a.min(b), a.max(b));
            *middles.entry(key).or_insert_with(|| {
                let (p, q) = (x[a as usize], x[b as usize]);
                let m = std::array::from_fn(|i| 0.5 * (p[i] + q[i]));
                x.push(if outer.contains(&key) {
                    project(p, q, m)
                } else {
                    m
                });
                x.len() as u32 - 1
            })
        };
        let quadratic = tets
            .iter()
            .map(|tet| {
                let mut out = [0; 10];
                out[..4].copy_from_slice(tet);
                for (e, [a, b]) in EDGES.into_iter().enumerate() {
                    out[4 + e] = middle(tet[a], tet[b], &mut x);
                }
                out
            })
            .collect();
        let faces = exterior
            .iter()
            .map(|f| SurfaceFace {
                nodes: vec![
                    f[0],
                    f[1],
                    f[2],
                    middle(f[0], f[1], &mut x),
                    middle(f[1], f[2], &mut x),
                    middle(f[2], f[0], &mut x),
                ],
                body: 0,
            })
            .collect();
        Self {
            x,
            quadratic,
            faces,
        }
    }

    pub fn block(size: [f64; 3], cells: [usize; 3]) -> Self {
        let lines: [Vec<f64>; 3] = std::array::from_fn(|axis| {
            (0..=cells[axis])
                .map(|i| size[axis] * i as f64 / cells[axis] as f64)
                .collect()
        });
        Self::grid([&lines[0], &lines[1], &lines[2]], |p| p, |_, _, m| m)
    }

    /// The same shape in four-node elements: every ten-node element gives eight.
    pub fn linear(&self) -> (ImpactElements, Vec<SurfaceFace>) {
        let mut out = Vec::new();
        for n in &self.quadratic {
            for t in [
                [0, 4, 6, 7],
                [4, 1, 5, 8],
                [6, 5, 2, 9],
                [7, 8, 9, 3],
                [4, 5, 6, 8],
                [4, 6, 7, 8],
                [6, 9, 7, 8],
                [6, 5, 9, 8],
            ] {
                let mut tet = t.map(|i: usize| n[i]);
                if volume(&self.x, &tet) < 0.0 {
                    tet.swap(0, 1);
                }
                out.push(tet);
            }
        }
        let faces = self
            .faces
            .iter()
            .flat_map(|f| {
                let n = &f.nodes;
                [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]].map(|t| SurfaceFace {
                    nodes: t.iter().map(|&i: &usize| n[i]).collect(),
                    body: f.body,
                })
            })
            .collect();
        (ImpactElements::Linear(out), faces)
    }

    pub fn moved(mut self, by: [f64; 3]) -> Self {
        for x in &mut self.x {
            for axis in 0..3 {
                x[axis] += by[axis];
            }
        }
        self
    }
}

fn volume(x: &[[f64; 3]], t: &[u32; 4]) -> f64 {
    let p = t.map(|n| x[n as usize]);
    let d = |i: usize| -> [f64; 3] { std::array::from_fn(|a| p[i][a] - p[0][a]) };
    let (a, b, c) = (d(1), d(2), d(3));
    a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
}

/// Joins meshes as separate bodies.
pub fn assembly(parts: Vec<Mesh>) -> (Mesh, Vec<u32>, Vec<Vec<SurfaceFace>>) {
    let mut out = Mesh {
        x: Vec::new(),
        quadratic: Vec::new(),
        faces: Vec::new(),
    };
    let mut body = Vec::new();
    let mut sides = Vec::new();
    for (index, part) in parts.into_iter().enumerate() {
        let shift = out.x.len() as u32;
        out.x.extend(part.x);
        body.extend(vec![index as u32; part.quadratic.len()]);
        out.quadratic
            .extend(part.quadratic.iter().map(|e| e.map(|n| n + shift)));
        let faces: Vec<SurfaceFace> = part
            .faces
            .into_iter()
            .map(|f| SurfaceFace {
                nodes: f.nodes.into_iter().map(|n| n + shift).collect(),
                body: index as u32,
            })
            .collect();
        out.faces.extend(faces.clone());
        sides.push(faces);
    }
    (out, body, sides)
}
