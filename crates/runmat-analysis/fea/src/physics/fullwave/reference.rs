//! Change of the reference impedances of an S-matrix.
//!
//! The waves at port i are defined by V = √Z (a + b) and I = (a − b)/√Z, for a lumped port
//! with its resistance and for a guided mode with its line impedance (Marks and Williams,
//! *J. Res. NIST* 97(5), 1992, up to the common amplitude factor). V and I do not depend on
//! the reference, so with r = √(Z/Z') per port the new waves are
//!
//! a' = ½ [r (1 + S) + r⁻¹ (1 − S)] a,   b' = ½ [r (1 + S) − r⁻¹ (1 − S)] a,
//!
//! and S' = b' a'⁻¹. This form needs no Z- or Y-matrix, which an open or a short would make
//! singular.
use super::{c64, invalid, port_drives, FullWaveError, FullWaveProblem, FullWaveSweepPoint};
use runmat_sparse_solvers::dense::DenseLu;

/// Reference impedance of every S-matrix port at one solved frequency: the reference
/// resistance of a lumped port, the modal impedance of a wave port, or `None` for a wave
/// port without an impedance definition.
pub fn port_references(problem: &FullWaveProblem, point: &FullWaveSweepPoint) -> Vec<Option<c64>> {
    port_drives(problem)
        .into_iter()
        .enumerate()
        .map(|(index, drive)| match drive {
            None => Some(c64::new(problem.ports[index].reference_impedance_ohm, 0.0)),
            Some((port, mode)) => {
                let id = &problem.wave_ports[port].id;
                point
                    .wave_modes
                    .iter()
                    .find(|m| m.port_id == *id && m.mode == mode + 1)
                    .and_then(|m| m.impedance_ohm)
            }
        })
        .collect()
}

/// S-matrix `s`, referenced to `from` per port, referenced to `to` instead (Ω).
pub fn renormalize(
    s: &[Vec<c64>],
    from: &[c64],
    to: &[f64],
) -> Result<Vec<Vec<c64>>, FullWaveError> {
    let n = s.len();
    if from.len() != n || to.len() != n || s.iter().any(|row| row.len() != n) {
        return Err(invalid(
            "a change of reference needs a square S-matrix and one impedance per port",
        ));
    }
    if from
        .iter()
        .any(|z| !(z.re.is_finite() && z.im.is_finite() && z.re > 0.0))
        || to.iter().any(|z| !(z.is_finite() && *z > 0.0))
    {
        return Err(invalid(
            "reference impedances must have a positive real part",
        ));
    }
    if from.iter().zip(to).all(|(z, t)| *z == c64::new(*t, 0.0)) {
        return Ok(s.to_vec());
    }
    let ratio: Vec<c64> = from.iter().zip(to).map(|(z, t)| (z / t).sqrt()).collect();
    let wave = |i: usize, j: usize, sign: f64| {
        let one = if i == j { 1.0 } else { 0.0 };
        0.5 * (ratio[i] * (s[i][j] + one) + sign * ratio[i].inv() * (-s[i][j] + one))
    };
    // S' a' = b' transposed: a'ᵀ S'ᵀ = b'ᵀ, one row of S' per solve.
    let transposed: Vec<c64> = (0..n * n).map(|k| wave(k % n, k / n, 1.0)).collect();
    let failed = |e: runmat_sparse_solvers::error::SolverError| FullWaveError::Solve(e.to_string());
    let lu = DenseLu::from_row_major(&transposed, n, 0.0).map_err(failed)?;
    (0..n)
        .map(|i| {
            let mut row: Vec<c64> = (0..n).map(|j| wave(i, j, -1.0)).collect();
            lu.solve_in_place(&mut row).map_err(failed)?;
            Ok(row)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// S of a load network given by its Z-matrix, one-port and two-port forms.
    fn one_port(z: c64, z0: c64) -> c64 {
        (z - z0) / (z + z0)
    }

    #[test]
    fn a_load_keeps_its_impedance() {
        let load = c64::new(20.0, -35.0);
        for from in [c64::new(75.0, 0.0), c64::new(48.0, -3.0)] {
            let s = renormalize(&[vec![one_port(load, from)]], &[from], &[50.0]).unwrap();
            assert!((s[0][0] - one_port(load, c64::new(50.0, 0.0))).norm() < 1e-14);
        }
        // An open and a short, where Z or Y does not exist.
        for gamma in [1.0, -1.0] {
            let s = renormalize(
                &[vec![c64::new(gamma, 0.0)]],
                &[c64::new(75.0, 0.0)],
                &[50.0],
            );
            assert!((s.unwrap()[0][0] - gamma).norm() < 1e-14);
        }
    }

    /// A matched line of impedance Z and electrical length θ, seen from 50 Ω on one side and
    /// 25 Ω on the other, against its ABCD matrix (Pozar, *Microwave Engineering*, table 4.2).
    #[test]
    fn a_line_between_unequal_references_matches_its_abcd_form() {
        let (z, theta) = (70.0, 0.7_f64);
        let (z1, z2) = (50.0_f64, 25.0_f64);
        let phase = c64::new(theta.cos(), -theta.sin());
        let zero = c64::new(0.0, 0.0);
        let line = vec![vec![zero, phase], vec![phase, zero]];
        let s = renormalize(&line, &[c64::new(z, 0.0); 2], &[z1, z2]).unwrap();
        let a = c64::new(theta.cos(), 0.0);
        let (b, c) = (
            c64::new(0.0, z * theta.sin()),
            c64::new(0.0, theta.sin() / z),
        );
        let sum = a * z2 + b + c * z1 * z2 + a * z1;
        let s11 = (a * z2 + b - c * z1 * z2 - a * z1) / sum;
        let s22 = (-a * z2 + b - c * z1 * z2 + a * z1) / sum;
        let s21 = 2.0 * (z1 * z2).sqrt() / sum;
        assert!((s[0][0] - s11).norm() < 1e-14);
        assert!((s[1][1] - s22).norm() < 1e-14);
        assert!((s[1][0] - s21).norm() < 1e-14 && (s[0][1] - s21).norm() < 1e-14);
    }

    #[test]
    fn mismatched_or_nonphysical_references_are_rejected() {
        let s = vec![vec![c64::new(0.1, 0.0)]];
        let fifty = c64::new(50.0, 0.0);
        assert!(renormalize(&s, &[fifty, fifty], &[50.0]).is_err());
        assert!(renormalize(&s, &[fifty], &[0.0]).is_err());
        assert!(renormalize(&s, &[c64::new(-1.0, 4.0)], &[50.0]).is_err());
    }
}
