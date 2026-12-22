//! Graded Cartesian grids split into conforming tetrahedra (six Kuhn tetrahedra per cell).
//! The validation cases use them to build air boxes, PML layers, PEC rods and patches, and
//! lumped ports whose geometry lands exactly on grid planes.
use super::WaveMesh;
use std::collections::BTreeSet;

/// Largest ratio between neighbouring cell sizes that `graded_axis` produces.
pub const MAX_GROWTH: f64 = 1.3;

/// Axis nodes passing through every key position `(x, h)`, where `h` is the target cell
/// size at `x`. Between consecutive keys the size ramps geometrically (ratio at most
/// `MAX_GROWTH`) from the smaller target to the larger and stays at the larger one for the
/// rest of the segment.
pub fn graded_axis(keys: &[(f64, f64)]) -> Vec<f64> {
    graded_axis_with_growth(keys, MAX_GROWTH)
}

/// `graded_axis` with a caller-chosen largest neighbour ratio (> 1).
pub fn graded_axis_with_growth(keys: &[(f64, f64)], growth: f64) -> Vec<f64> {
    assert!(growth > 1.0, "growth ratio must exceed 1");
    let mut nodes = vec![keys[0].0];
    for pair in keys.windows(2) {
        let ((a, ha), (b, hb)) = (pair[0], pair[1]);
        let length = b - a;
        assert!(
            length > 0.0 && ha > 0.0 && hb > 0.0,
            "axis keys must increase"
        );
        let (small, large) = (ha.min(hb), ha.max(hb));
        let mut ramp = Vec::new();
        let mut size = small;
        while size < large {
            ramp.push(size);
            size *= growth;
        }
        let ramp_length: f64 = ramp.iter().sum();
        let mut sizes = if ramp_length >= length {
            // Too short for the full ramp: keep the ramp's shape and shrink it to fit.
            let mut taken = Vec::new();
            let mut sum = 0.0;
            for &s in &ramp {
                if sum + s > length && !taken.is_empty() {
                    break;
                }
                taken.push(s);
                sum += s;
            }
            taken
        } else {
            let rest = length - ramp_length;
            let n = (rest / large).ceil().max(1.0) as usize;
            ramp.extend(vec![rest / n as f64; n]);
            ramp
        };
        let total: f64 = sizes.iter().sum();
        sizes.iter_mut().for_each(|s| *s *= length / total);
        if ha > hb {
            sizes.reverse();
        }
        let mut x = a;
        for size in &sizes[..sizes.len() - 1] {
            x += size;
            nodes.push(x);
        }
        nodes.push(b);
    }
    nodes
}

/// Tensor-product grid with node coordinates `axes[0] × axes[1] × axes[2]`.
#[derive(Debug, Clone)]
pub struct StructuredGrid {
    pub axes: [Vec<f64>; 3],
}

const KUHN: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

impl StructuredGrid {
    pub fn new(x: Vec<f64>, y: Vec<f64>, z: Vec<f64>) -> Self {
        Self { axes: [x, y, z] }
    }

    fn counts(&self) -> [usize; 3] {
        self.axes.each_ref().map(|a| a.len())
    }

    pub fn node_index(&self, i: usize, j: usize, k: usize) -> usize {
        let [nx, ny, _] = self.counts();
        i + nx * (j + ny * k)
    }

    /// Tetrahedral mesh; `material` maps a tetrahedron centroid to a material index.
    pub fn mesh(&self, material: impl Fn([f64; 3]) -> usize) -> WaveMesh {
        let [nx, ny, nz] = self.counts();
        let mut nodes = Vec::with_capacity(nx * ny * nz);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    nodes.push([self.axes[0][i], self.axes[1][j], self.axes[2][k]]);
                }
            }
        }
        let mut tets = Vec::with_capacity(6 * (nx - 1) * (ny - 1) * (nz - 1));
        let mut tet_material = Vec::with_capacity(tets.capacity());
        for k in 0..nz - 1 {
            for j in 0..ny - 1 {
                for i in 0..nx - 1 {
                    for path in KUHN {
                        let mut at = [i, j, k];
                        let mut tet = [self.node_index(i, j, k); 4];
                        for (step, &axis) in path.iter().enumerate() {
                            at[axis] += 1;
                            tet[step + 1] = self.node_index(at[0], at[1], at[2]);
                        }
                        let centroid: [f64; 3] = std::array::from_fn(|a| {
                            tet.iter().map(|&n| nodes[n][a]).sum::<f64>() / 4.0
                        });
                        tets.push(tet);
                        tet_material.push(material(centroid));
                    }
                }
            }
        }
        WaveMesh {
            nodes,
            tets,
            tet_material,
        }
    }
}

/// Tetrahedra whose centroid lies inside the axis-aligned box.
pub fn tets_in_box(mesh: &WaveMesh, min: [f64; 3], max: [f64; 3]) -> Vec<usize> {
    (0..mesh.tets.len())
        .filter(|&t| {
            let c = centroid(mesh, &mesh.tets[t]);
            (0..3).all(|a| c[a] > min[a] && c[a] < max[a])
        })
        .collect()
}

/// Mesh faces lying in the plane `x[axis] = value` with centroid inside the rectangle
/// spanned by `min`/`max` on the other two axes.
pub fn faces_on_plane(
    mesh: &WaveMesh,
    axis: usize,
    value: f64,
    min: [f64; 3],
    max: [f64; 3],
) -> Vec<[usize; 3]> {
    let mut seen = BTreeSet::new();
    for tet in &mesh.tets {
        for skip in 0..4 {
            let mut tri = [0usize; 3];
            let mut n = 0;
            for (c, &node) in tet.iter().enumerate() {
                if c != skip {
                    tri[n] = node;
                    n += 1;
                }
            }
            if tri.iter().any(|&node| mesh.nodes[node][axis] != value) {
                continue;
            }
            let c: [f64; 3] = std::array::from_fn(|a| {
                tri.iter().map(|&node| mesh.nodes[node][a]).sum::<f64>() / 3.0
            });
            if (0..3)
                .filter(|&a| a != axis)
                .all(|a| c[a] > min[a] && c[a] < max[a])
            {
                tri.sort_unstable();
                seen.insert(tri);
            }
        }
    }
    seen.into_iter().collect()
}

/// All six faces of an axis-aligned box made of grid planes (those inside the mesh).
pub fn box_surface(mesh: &WaveMesh, min: [f64; 3], max: [f64; 3]) -> Vec<[usize; 3]> {
    let mut out = Vec::new();
    for axis in 0..3 {
        for value in [min[axis], max[axis]] {
            out.extend(faces_on_plane(mesh, axis, value, min, max));
        }
    }
    out
}

fn centroid(mesh: &WaveMesh, tet: &[usize; 4]) -> [f64; 3] {
    std::array::from_fn(|a| tet.iter().map(|&n| mesh.nodes[n][a]).sum::<f64>() / 4.0)
}
