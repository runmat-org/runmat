//! Volume-weighted motion measures of each solid part.

use super::{BLOCK_MOVEMENT, LARGE_ROTATION_RAD, LARGE_STRAIN, SOFT_STRAIN};

pub(super) type Vector = [f64; 3];

/// One tetrahedron: its corners come first in `nodes` and `positions`, then any mid-edge nodes.
pub(super) struct Element<'a> {
    pub(super) part: usize,
    pub(super) nodes: &'a [usize],
    pub(super) positions: &'a [Vector],
}

/// The motion of one part, in metres, radians and cubic metres.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Body {
    pub(super) volume: f64,
    /// Volume that turns by the large-movement rotation or more.
    pub(super) turned_volume: f64,
    /// Volume strained by the large-movement strain or more.
    pub(super) strained_volume: f64,
    /// Volume strained by the soft-support strain or more.
    pub(super) soft_volume: f64,
    /// Largest rigid motion of a node of the part.
    pub(super) block_motion: f64,
    pub(super) block_rms: f64,
    /// Root mean square of what remains after the rigid motion.
    pub(super) shape_rms: f64,
    /// Angle of the rigid motion.
    pub(super) turn: f64,
    /// The rigid motion is mainly a turn, and `direction` is its axis; otherwise a slide along it.
    pub(super) turns: bool,
    pub(super) direction: Vector,
}

pub(super) struct Measured {
    pub(super) parts: Vec<Body>,
    /// Diagonal of the bounding box of all solid elements.
    pub(super) size: f64,
    pub(super) largest_displacement: f64,
}

#[derive(Clone, Copy)]
pub(super) struct Bounds {
    low: Vector,
    high: Vector,
}

impl Default for Bounds {
    fn default() -> Self {
        Self {
            low: [f64::INFINITY; 3],
            high: [f64::NEG_INFINITY; 3],
        }
    }
}

impl Bounds {
    pub(super) fn include(&mut self, point: Vector) {
        self.low = std::array::from_fn(|axis| self.low[axis].min(point[axis]));
        self.high = std::array::from_fn(|axis| self.high[axis].max(point[axis]));
    }

    pub(super) fn diagonal(&self) -> f64 {
        let span = subtract(self.high, self.low);
        if span.iter().all(|value| value.is_finite()) {
            length(span)
        } else {
            0.0
        }
    }
}

/// The least-squares rigid motion of one part, about its centroid.
#[derive(Clone, Copy, Default)]
struct Rigid {
    centroid: Vector,
    translation: Vector,
    rotation: Vector,
    /// Volume-weighted moment matrix `Σ w (|r|² I − r rᵀ)`.
    moment: [Vector; 3],
    /// `Σ w r × (u − translation)`.
    angular: Vector,
}

impl Rigid {
    fn motion(&self, position: Vector) -> Vector {
        add(
            self.translation,
            cross(self.rotation, subtract(position, self.centroid)),
        )
    }
}

/// Measures every part. Each element spreads its volume evenly over its nodes. The elements are
/// read again for the rigid fit only when a displacement reaches the block limit, so an ordinary
/// study costs one reading and nothing is stored per element.
pub(super) fn measure<'a>(
    elements: usize,
    parts: usize,
    element: &impl Fn(usize) -> Element<'a>,
    displacement: &impl Fn(usize) -> Vector,
) -> Measured {
    let mut bodies = vec![Body::default(); parts];
    let mut rigid = vec![Rigid::default(); parts];
    let mut bounds = Bounds::default();
    let mut largest_displacement = 0.0_f64;
    for index in 0..elements {
        let element = element(index);
        let volume = corner_volume(element.positions);
        let body = &mut bodies[element.part];
        let fit = &mut rigid[element.part];
        body.volume += volume;
        let weight = volume / element.nodes.len() as f64;
        for (&node, &position) in element.nodes.iter().zip(element.positions) {
            let moved = displacement(node);
            bounds.include(position);
            largest_displacement = largest_displacement.max(length(moved));
            fit.centroid = add(fit.centroid, scale(position, weight));
            fit.translation = add(fit.translation, scale(moved, weight));
        }
        let corners = std::array::from_fn(|corner| displacement(element.nodes[corner]));
        let gradient = corner_gradient(element.positions, corners);
        if rotation_angle(&gradient) >= LARGE_ROTATION_RAD {
            body.turned_volume += volume;
        }
        let strain = largest_principal(&symmetric(&gradient), SOFT_STRAIN);
        if strain >= SOFT_STRAIN {
            body.soft_volume += volume;
        }
        if strain >= LARGE_STRAIN {
            body.strained_volume += volume;
        }
    }
    let size = bounds.diagonal();
    if largest_displacement >= BLOCK_MOVEMENT * size && size > 0.0 {
        fit_rigid_motion(elements, element, displacement, &mut bodies, &mut rigid);
    }
    Measured {
        parts: bodies,
        size,
        largest_displacement,
    }
}

fn fit_rigid_motion<'a>(
    elements: usize,
    element: &impl Fn(usize) -> Element<'a>,
    displacement: &impl Fn(usize) -> Vector,
    bodies: &mut [Body],
    rigid: &mut [Rigid],
) {
    for (fit, body) in rigid.iter_mut().zip(bodies.iter()) {
        fit.centroid = scale(fit.centroid, 1.0 / body.volume);
        fit.translation = scale(fit.translation, 1.0 / body.volume);
    }
    for index in 0..elements {
        let element = element(index);
        let weight = corner_volume(element.positions) / element.nodes.len() as f64;
        let fit = &mut rigid[element.part];
        for (&node, &position) in element.nodes.iter().zip(element.positions) {
            let arm = subtract(position, fit.centroid);
            let relative = subtract(displacement(node), fit.translation);
            let square = dot(arm, arm);
            for row in 0..3 {
                for column in 0..3 {
                    let unit = if row == column { square } else { 0.0 };
                    fit.moment[row][column] += weight * (unit - arm[row] * arm[column]);
                }
            }
            fit.angular = add(fit.angular, scale(cross(arm, relative), weight));
        }
    }
    for fit in rigid.iter_mut() {
        fit.rotation = solve_symmetric(&fit.moment, fit.angular);
    }
    for index in 0..elements {
        let element = element(index);
        let weight = corner_volume(element.positions) / element.nodes.len() as f64;
        let fit = &rigid[element.part];
        let body = &mut bodies[element.part];
        for (&node, &position) in element.nodes.iter().zip(element.positions) {
            let block = fit.motion(position);
            let shape = subtract(displacement(node), block);
            body.block_rms += weight * dot(block, block);
            body.shape_rms += weight * dot(shape, shape);
            body.block_motion = body.block_motion.max(length(block));
        }
    }
    for (body, fit) in bodies.iter_mut().zip(rigid.iter()) {
        body.block_rms = (body.block_rms / body.volume).sqrt();
        body.shape_rms = (body.shape_rms / body.volume).sqrt();
        body.turn = length(fit.rotation);
        // The trace of the moment matrix is twice the summed square distance from the centroid;
        // √12 times that radius is the length of a uniform bar.
        let trace = fit.moment[0][0] + fit.moment[1][1] + fit.moment[2][2];
        let extent = (12.0 * 0.5 * trace / body.volume).sqrt();
        body.turns = body.turn * extent >= 0.5 * body.block_motion;
        body.direction = if body.turns {
            fit.rotation
        } else {
            fit.translation
        };
    }
}

fn corner_volume(positions: &[Vector]) -> f64 {
    let [a, b, c] = edges(positions);
    dot(cross(a, b), c).abs() / 6.0
}

fn edges(positions: &[Vector]) -> [Vector; 3] {
    std::array::from_fn(|edge| subtract(positions[edge + 1], positions[0]))
}

/// `H[i][j] = ∂u_i/∂x_j` of the straight tetrahedron through the corners.
fn corner_gradient(positions: &[Vector], corners: [Vector; 4]) -> [Vector; 3] {
    let [a, b, c] = edges(positions);
    let determinant = dot(cross(a, b), c);
    // The columns of the inverse edge matrix are the reciprocal vectors of the edges.
    let reciprocal = [cross(b, c), cross(c, a), cross(a, b)];
    let mut gradient = [[0.0; 3]; 3];
    if determinant == 0.0 {
        return gradient;
    }
    for (edge, vector) in reciprocal.iter().enumerate() {
        let change = subtract(corners[edge + 1], corners[0]);
        for (row, value) in gradient.iter_mut().zip(change) {
            for (entry, component) in row.iter_mut().zip(vector) {
                *entry += value * component / determinant;
            }
        }
    }
    gradient
}

fn rotation_angle(gradient: &[Vector; 3]) -> f64 {
    0.5 * length([
        gradient[2][1] - gradient[1][2],
        gradient[0][2] - gradient[2][0],
        gradient[1][0] - gradient[0][1],
    ])
}

fn symmetric(gradient: &[Vector; 3]) -> [Vector; 3] {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| 0.5 * (gradient[row][column] + gradient[column][row]))
    })
}

/// The largest absolute eigenvalue of a symmetric matrix, or zero when its norm already shows
/// that it stays below `floor`.
fn largest_principal(matrix: &[Vector; 3], floor: f64) -> f64 {
    let norm = matrix.iter().map(|row| dot(*row, *row)).sum::<f64>().sqrt();
    if norm.is_nan() || norm < floor {
        return 0.0;
    }
    let mean = (matrix[0][0] + matrix[1][1] + matrix[2][2]) / 3.0;
    let mut deviator = *matrix;
    for (axis, row) in deviator.iter_mut().enumerate() {
        row[axis] -= mean;
    }
    let square = deviator.iter().map(|row| dot(*row, *row)).sum::<f64>();
    let radius = (square / 6.0).sqrt();
    if radius <= f64::EPSILON * norm {
        return mean.abs();
    }
    let determinant = dot(cross(deviator[0], deviator[1]), deviator[2]);
    let angle = (determinant / (2.0 * radius.powi(3)))
        .clamp(-1.0, 1.0)
        .acos()
        / 3.0;
    let highest = mean + 2.0 * radius * angle.cos();
    let lowest = mean + 2.0 * radius * (angle + 2.0 * std::f64::consts::FRAC_PI_3).cos();
    highest.abs().max(lowest.abs())
}

/// Solves `matrix x = right` by Cramer's rule; zero for a singular matrix.
fn solve_symmetric(matrix: &[Vector; 3], right: Vector) -> Vector {
    let [a, b, c] = *matrix;
    let determinant = dot(cross(a, b), c);
    if determinant == 0.0 || !determinant.is_finite() {
        return [0.0; 3];
    }
    let reciprocal = [cross(b, c), cross(c, a), cross(a, b)];
    let mut solution = [0.0; 3];
    for (vector, value) in reciprocal.iter().zip(right) {
        solution = add(solution, scale(*vector, value / determinant));
    }
    solution
}

fn add(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|axis| a[axis] + b[axis])
}

fn subtract(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|axis| a[axis] - b[axis])
}

fn scale(a: Vector, factor: f64) -> Vector {
    a.map(|value| value * factor)
}

fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vector, b: Vector) -> Vector {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(super) fn length(a: Vector) -> f64 {
    dot(a, a).sqrt()
}
