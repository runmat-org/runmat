//! Largest natural frequency of one element with lumped mass.
//!
//! The largest eigenvalue over all elements bounds the largest eigenvalue of the assembled
//! system (Irons and Treharne 1971), so it gives a stable step without a global solve.
use super::super::tensor::{add_outer, dot};

/// Power iterations. The Rayleigh quotient approaches the eigenvalue from below; after this
/// many iterations the shortfall of the frequency is well inside the 0.9 step factor.
const ITERATIONS: usize = 24;

/// Largest circular frequency from physical shape gradients and volume weights at the
/// integration points, nodal masses and the isotropic Lame constants.
pub(in super::super) fn largest_frequency<const N: usize, const G: usize>(
    gradients: &[[[f64; 3]; N]; G],
    weights: &[f64; G],
    masses: &[f64; N],
    lame: f64,
    shear: f64,
) -> f64 {
    // An irregular start vector has a part along every eigenvector.
    let mut vector = [[0.0; 3]; N];
    for (node, value) in vector.iter_mut().enumerate() {
        for (axis, entry) in value.iter_mut().enumerate() {
            let phase = 1.0 + node as f64 * 2.399_963 + axis as f64 * 1.324_718;
            *entry = phase.sin() / masses[node].sqrt();
        }
    }
    let mut eigenvalue = 0.0;
    for _ in 0..ITERATIONS {
        let mut force = [[0.0; 3]; N];
        for (gradient, weight) in gradients.iter().zip(weights) {
            let mut l = [[0.0; 3]; 3];
            for (value, g) in vector.iter().zip(gradient) {
                add_outer(&mut l, value, g);
            }
            let volumetric = lame * (l[0][0] + l[1][1] + l[2][2]);
            let mut stress = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    stress[i][j] = shear * (l[i][j] + l[j][i]) * weight;
                }
                stress[i][i] += volumetric * weight;
            }
            for (value, g) in force.iter_mut().zip(gradient) {
                for i in 0..3 {
                    value[i] += dot(stress[i], *g);
                }
            }
        }
        // Mass-weighted Rayleigh quotient, then the next M-normalized iterate.
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        for node in 0..N {
            numerator += dot(vector[node], force[node]);
            denominator += masses[node] * dot(vector[node], vector[node]);
        }
        eigenvalue = numerator / denominator;
        let mut length = 0.0;
        for node in 0..N {
            for i in 0..3 {
                vector[node][i] = force[node][i] / masses[node];
            }
            length += masses[node] * dot(vector[node], vector[node]);
        }
        let scale = length.sqrt().recip();
        if !scale.is_finite() {
            break;
        }
        for value in &mut vector {
            for entry in value {
                *entry *= scale;
            }
        }
    }
    eigenvalue.max(0.0).sqrt()
}
