//! Geometry of the non-orthogonality repair: face angles on a fixed connectivity and a
//! derivative-free search for one interior vertex. The search moves the vertex only where every
//! cell of its star stays positively oriented, keeps its smallest dihedral angle at or above the
//! floor (or its current value, when already below), and keeps its longest incident edge.
use runmat_meshing_core::{
    cell_centroid, face_non_orthogonality_degrees, tetrahedron_face_centroid,
};

/// Mesh coordinates on the connectivity of the converged topology. Connectivity never changes
/// during the repair; only `points` move.
pub(super) struct RepairMesh {
    pub(super) cells: Vec<[u32; 4]>,
    pub(super) neighbors: Vec<[Option<u32>; 4]>,
    pub(super) points: Vec<[f64; 3]>,
    star_offsets: Vec<usize>,
    star_cells: Vec<u32>,
}

/// Lexicographic objective of a star: the worst face angle, then the summed squared excess of
/// its faces over the cap.
#[derive(Clone, Copy, Debug, PartialEq)]
struct StarScore {
    maximum: f64,
    excess: f64,
}

impl StarScore {
    fn improves_on(self, other: Self) -> bool {
        self.maximum < other.maximum - 1.0e-9
            || (self.maximum <= other.maximum + 1.0e-12
                && self.excess < other.excess * (1.0 - 1.0e-9))
    }
}

const SEARCH_DIRECTIONS: [[f64; 3]; 14] = {
    const D: f64 = 0.577_350_269_189_625_8;
    [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [D, D, D],
        [D, D, -D],
        [D, -D, D],
        [D, -D, -D],
        [-D, D, D],
        [-D, D, -D],
        [-D, -D, D],
        [-D, -D, -D],
    ]
};
/// Probe budget of one vertex search; a star has about twenty cells, so one search costs a few
/// thousand face evaluations.
const MAXIMUM_PROBES: usize = 240;
const STEP_HALVINGS: u32 = 7;

impl RepairMesh {
    pub(super) fn new(
        cells: Vec<[u32; 4]>,
        neighbors: Vec<[Option<u32>; 4]>,
        points: Vec<[f64; 3]>,
    ) -> Self {
        let mut counts = vec![0_usize; points.len() + 1];
        for cell in &cells {
            for vertex in cell {
                counts[*vertex as usize + 1] += 1;
            }
        }
        for index in 1..counts.len() {
            counts[index] += counts[index - 1];
        }
        let mut cursor = counts.clone();
        let mut star_cells = vec![0_u32; cells.len() * 4];
        for (index, cell) in cells.iter().enumerate() {
            for vertex in cell {
                star_cells[cursor[*vertex as usize]] = index as u32;
                cursor[*vertex as usize] += 1;
            }
        }
        Self {
            cells,
            neighbors,
            points,
            star_offsets: counts,
            star_cells,
        }
    }

    pub(super) fn star(&self, vertex: u32) -> &[u32] {
        &self.star_cells[self.star_offsets[vertex as usize]..self.star_offsets[vertex as usize + 1]]
    }

    fn corners(&self, cell: u32) -> [[f64; 3]; 4] {
        self.cells[cell as usize].map(|vertex| self.points[vertex as usize])
    }

    /// Angle of the face of `cell` opposite corner `opposite`; a degenerate face counts as 180.
    pub(super) fn face_angle(&self, cell: u32, opposite: usize) -> f64 {
        let corners = self.corners(cell);
        let centroid = cell_centroid(&corners);
        let target = match self.neighbors[cell as usize][opposite] {
            Some(neighbor) => cell_centroid(&self.corners(neighbor)),
            None => tetrahedron_face_centroid(&corners, opposite),
        };
        face_non_orthogonality_degrees(&corners, centroid, opposite, target).unwrap_or(180.0)
    }

    /// Every face over `cap`, once, with its angle and its two cells' vertices.
    pub(super) fn faces_over(&self, cap: f64) -> Vec<(f64, [u32; 5])> {
        let mut faces = Vec::new();
        for cell in 0..self.cells.len() as u32 {
            for opposite in 0..4 {
                let neighbor = self.neighbors[cell as usize][opposite];
                if neighbor.is_some_and(|neighbor| neighbor < cell) {
                    continue;
                }
                let angle = self.face_angle(cell, opposite);
                if angle > cap {
                    let vertices = self.cells[cell as usize];
                    let far = neighbor
                        .and_then(|neighbor| {
                            self.cells[neighbor as usize]
                                .into_iter()
                                .find(|vertex| !vertices.contains(vertex))
                        })
                        .unwrap_or(vertices[opposite]);
                    faces.push((
                        angle,
                        [vertices[0], vertices[1], vertices[2], vertices[3], far],
                    ));
                }
            }
        }
        faces
    }

    fn star_score(&self, vertex: u32, cap: f64) -> StarScore {
        let mut score = StarScore {
            maximum: 0.0,
            excess: 0.0,
        };
        for cell in self.star(vertex) {
            for opposite in 0..4 {
                let angle = self.face_angle(*cell, opposite);
                score.maximum = score.maximum.max(angle);
                let over = (angle - cap).max(0.0);
                score.excess += over * over;
            }
        }
        score
    }

    fn incident_edge_bounds(&self, vertex: u32) -> f64 {
        let origin = self.points[vertex as usize];
        let mut longest: f64 = 0.0;
        for cell in self.star(vertex) {
            for other in self.cells[*cell as usize] {
                longest = longest.max(distance(origin, self.points[other as usize]));
            }
        }
        longest
    }

    /// Shape floors of each star cell at the current position: (signed volume, smallest dihedral).
    fn star_shape(&self, vertex: u32) -> Vec<(f64, f64)> {
        self.star(vertex)
            .iter()
            .map(|cell| {
                let corners = self.corners(*cell);
                (
                    signed_volume(&corners),
                    crate::cdt::volume_quality::euclidean_minimum_dihedral_degrees(corners, 0),
                )
            })
            .collect()
    }

    fn admissible(
        &self,
        vertex: u32,
        floors: &[(f64, f64)],
        dihedral_floor: f64,
        longest_edge: f64,
    ) -> bool {
        if self.incident_edge_bounds(vertex) > longest_edge {
            return false;
        }
        self.star(vertex)
            .iter()
            .zip(floors)
            .all(|(cell, (volume, dihedral))| {
                let corners = self.corners(*cell);
                let moved = signed_volume(&corners);
                keeps_orientation(moved, *volume)
                    && crate::cdt::volume_quality::euclidean_minimum_dihedral_degrees(corners, 0)
                        >= dihedral_floor.min(*dihedral)
            })
    }

    /// Moves `vertex` to lower the worst face angle of its star (then the summed excess over
    /// `cap`). Returns whether the vertex moved. Deterministic: a fixed probe order and budget.
    pub(super) fn relax_vertex(&mut self, vertex: u32, cap: f64, dihedral_floor: f64) -> bool {
        let start = self.points[vertex as usize];
        let floors = self.star_shape(vertex);
        let longest_edge = self.incident_edge_bounds(vertex);
        let mut best = self.star_score(vertex, cap);
        if best.maximum <= cap {
            return false;
        }
        let mut current = start;
        let mut probes = 0;
        let try_point = |mesh: &mut Self, point: [f64; 3], best: &mut StarScore| -> bool {
            mesh.points[vertex as usize] = point;
            if mesh.admissible(vertex, &floors, dihedral_floor, longest_edge) {
                let score = mesh.star_score(vertex, cap);
                if score.improves_on(*best) {
                    *best = score;
                    return true;
                }
            }
            false
        };
        // Smoothing target first: the volume-weighted centroid of the star.
        if let Some(target) = self.star_centroid(vertex) {
            for fraction in [1.0, 0.5, 0.25] {
                probes += 1;
                let point = lerp(start, target, fraction);
                if try_point(self, point, &mut best) {
                    current = point;
                    break;
                }
            }
        }
        let mut step = 0.25 * longest_edge;
        let mut halvings = 0;
        while halvings <= STEP_HALVINGS && probes < MAXIMUM_PROBES {
            let mut moved = false;
            for direction in SEARCH_DIRECTIONS {
                probes += 1;
                let point = std::array::from_fn(|axis| current[axis] + step * direction[axis]);
                if try_point(self, point, &mut best) {
                    current = point;
                    moved = true;
                    break;
                }
                if probes >= MAXIMUM_PROBES {
                    break;
                }
            }
            if !moved {
                step *= 0.5;
                halvings += 1;
            }
        }
        self.points[vertex as usize] = current;
        current != start
    }

    /// Moves `vertices` back to their `original` positions. A cell between a vertex that goes
    /// back and one that stays moved can turn inside out or flatten; every moved vertex of such a
    /// cell goes back too, until no cell does. Returns the number of vertices moved back.
    pub(super) fn revert(&mut self, original: &[[f64; 3]], vertices: Vec<u32>) -> usize {
        let mut pending = vertices;
        let mut reverted = 0;
        while let Some(vertex) = pending.pop() {
            let index = vertex as usize;
            if self.points[index] == original[index] {
                continue;
            }
            self.points[index] = original[index];
            reverted += 1;
            for cell in self.star(vertex) {
                let vertices = self.cells[*cell as usize];
                let converged = signed_volume(&vertices.map(|corner| original[corner as usize]));
                if !keeps_orientation(signed_volume(&self.corners(*cell)), converged) {
                    pending.extend(vertices);
                }
            }
        }
        reverted
    }

    fn star_centroid(&self, vertex: u32) -> Option<[f64; 3]> {
        let mut sum = [0.0; 3];
        let mut weight = 0.0;
        for cell in self.star(vertex) {
            let corners = self.corners(*cell);
            let volume = signed_volume(&corners).abs();
            let centroid = cell_centroid(&corners);
            for axis in 0..3 {
                sum[axis] += volume * centroid[axis];
            }
            weight += volume;
        }
        (weight > 0.0).then(|| sum.map(|value| value / weight))
    }
}

/// Whether a cell keeps the orientation of its `reference` signed volume and more than a
/// thousandth of its size.
fn keeps_orientation(volume: f64, reference: f64) -> bool {
    volume.signum() == reference.signum() && volume.abs() > 1.0e-3 * reference.abs()
}

fn lerp(from: [f64; 3], to: [f64; 3], fraction: f64) -> [f64; 3] {
    std::array::from_fn(|axis| from[axis] + fraction * (to[axis] - from[axis]))
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn signed_volume(points: &[[f64; 3]; 4]) -> f64 {
    let u = [
        points[1][0] - points[0][0],
        points[1][1] - points[0][1],
        points[1][2] - points[0][2],
    ];
    let v = [
        points[2][0] - points[0][0],
        points[2][1] - points[0][1],
        points[2][2] - points[0][2],
    ];
    let w = [
        points[3][0] - points[0][0],
        points[3][1] - points[0][1],
        points[3][2] - points[0][2],
    ];
    (u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
        + u[2] * (v[0] * w[1] - v[1] * w[0]))
        / 6.0
}
