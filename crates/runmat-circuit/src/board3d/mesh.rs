//! Triangles of the 3D view: flat caps, walls and prisms, in millimetres.

#[derive(Default)]
pub(super) struct Mesh {
    pub(super) positions: Vec<f64>,
    pub(super) triangles: Vec<u32>,
}

impl Mesh {
    pub(super) fn vertex(&mut self, x: f64, y: f64, z: f64) -> u32 {
        let k = (self.positions.len() / 3) as u32;
        self.positions.extend([x, y, z]);
        k
    }
    /// A flat convex ring at height `z`, facing up (or down when `down`).
    pub(super) fn cap(&mut self, ring: &[(f64, f64)], z: f64, down: bool) {
        if ring.len() < 3 {
            return;
        }
        let ccw = signed_area(ring) > 0.0;
        let base = self.vertex(ring[0].0, ring[0].1, z);
        let mut prev = self.vertex(ring[1].0, ring[1].1, z);
        for p in &ring[2..] {
            let next = self.vertex(p.0, p.1, z);
            if ccw != down {
                self.triangles.extend([base, prev, next]);
            } else {
                self.triangles.extend([base, next, prev]);
            }
            prev = next;
        }
    }
    /// A simple (possibly concave) ring at height `z`, by ear clipping.
    pub(super) fn polygon(&mut self, ring: &[(f64, f64)], z: f64, down: bool) {
        let mut idx: Vec<usize> = (0..ring.len()).collect();
        if signed_area(ring) < 0.0 {
            idx.reverse();
        }
        let verts: Vec<u32> = ring.iter().map(|p| self.vertex(p.0, p.1, z)).collect();
        let mut guard = 0;
        while idx.len() > 3 && guard < 10_000 {
            guard += 1;
            let n = idx.len();
            let mut clipped = false;
            for i in 0..n {
                let (a, b, c) = (idx[(i + n - 1) % n], idx[i], idx[(i + 1) % n]);
                let (pa, pb, pc) = (ring[a], ring[b], ring[c]);
                if cross(pa, pb, pc) <= 0.0 {
                    continue;
                }
                let inside = idx
                    .iter()
                    .any(|&k| k != a && k != b && k != c && in_triangle(ring[k], pa, pb, pc));
                if inside {
                    continue;
                }
                self.tri(verts[a], verts[b], verts[c], down);
                idx.remove(i);
                clipped = true;
                break;
            }
            if !clipped {
                break;
            }
        }
        if idx.len() == 3 {
            self.tri(verts[idx[0]], verts[idx[1]], verts[idx[2]], down);
        }
    }
    pub(super) fn tri(&mut self, a: u32, b: u32, c: u32, down: bool) {
        if down {
            self.triangles.extend([a, c, b]);
        } else {
            self.triangles.extend([a, b, c]);
        }
    }
    /// Vertical walls of a ring from `z0` up to `z1`.
    pub(super) fn walls(&mut self, ring: &[(f64, f64)], z0: f64, z1: f64) {
        let ccw = signed_area(ring) > 0.0;
        for k in 0..ring.len() {
            let (p, q) = (ring[k], ring[(k + 1) % ring.len()]);
            let a = self.vertex(p.0, p.1, z0);
            let b = self.vertex(q.0, q.1, z0);
            let c = self.vertex(q.0, q.1, z1);
            let d = self.vertex(p.0, p.1, z1);
            if ccw {
                self.triangles.extend([a, b, c, a, c, d]);
            } else {
                self.triangles.extend([a, c, b, a, d, c]);
            }
        }
    }
    /// A convex prism: ring from `z0` to `z1` with both caps.
    pub(super) fn prism(&mut self, ring: &[(f64, f64)], z0: f64, z1: f64) {
        self.cap(ring, z1, false);
        self.cap(ring, z0, true);
        self.walls(ring, z0, z1);
    }
}

pub(super) fn signed_area(r: &[(f64, f64)]) -> f64 {
    let mut a = 0.0;
    for k in 0..r.len() {
        let (p, q) = (r[k], r[(k + 1) % r.len()]);
        a += p.0 * q.1 - q.0 * p.1;
    }
    a / 2.0
}

fn cross(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

fn in_triangle(p: (f64, f64), a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> bool {
    cross(a, b, p) >= 0.0 && cross(b, c, p) >= 0.0 && cross(c, a, p) >= 0.0
}
