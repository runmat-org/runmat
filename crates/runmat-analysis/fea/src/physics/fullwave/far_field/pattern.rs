//! Pattern evaluation: radiated field in any direction, sphere integrals and gridded
//! output.
use super::super::response::FieldEvaluator;
use super::super::space::{cross, dot};
use super::super::{c64, invalid, FullWaveError, FullWaveProblem, FullWaveSolution};
use super::super::{ETA0_OHM, SPEED_OF_LIGHT_M_PER_S};
use super::currents::{
    equivalent_currents, multiplicity, CurrentElement, PlaneRole, SymmetryPlane,
};
use super::quantities::{axial_ratio_and_tilt, ludwig3, AntennaPowers};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Orientation of the pattern sphere: θ is measured from `boresight`, φ from `reference`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FarFieldFrame {
    pub boresight: [f64; 3],
    pub reference: [f64; 3],
}

impl Default for FarFieldFrame {
    fn default() -> Self {
        Self {
            boresight: [0.0, 0.0, 1.0],
            reference: [1.0, 0.0, 0.0],
        }
    }
}

/// Directions (r̂, θ̂, φ̂) of one point of the pattern sphere.
struct Direction {
    r: [f64; 3],
    theta: [f64; 3],
    phi: [f64; 3],
}

impl FarFieldFrame {
    fn validate(&self) -> Result<(), FullWaveError> {
        let unit = |v: [f64; 3]| (dot(v, v) - 1.0).abs() < 1e-9;
        if unit(self.boresight)
            && unit(self.reference)
            && dot(self.boresight, self.reference).abs() < 1e-9
        {
            Ok(())
        } else {
            Err(invalid(
                "the pattern frame needs orthogonal unit boresight and reference vectors",
            ))
        }
    }

    fn direction(&self, theta: f64, phi: f64) -> Direction {
        let third = cross(self.boresight, self.reference);
        let (st, ct) = theta.sin_cos();
        let (sp, cp) = phi.sin_cos();
        let combine = |x: f64, y: f64, z: f64| -> [f64; 3] {
            std::array::from_fn(|k| x * self.reference[k] + y * third[k] + z * self.boresight[k])
        };
        Direction {
            r: combine(st * cp, st * sp, ct),
            theta: combine(ct * cp, ct * sp, -st),
            phi: combine(-sp, cp, 0.0),
        }
    }
}

/// Far zone of one driven port. Phases refer to the coordinate origin.
pub struct FarField {
    k0: f64,
    frequency_hz: f64,
    driven_port: String,
    frame: FarFieldFrame,
    elements: Vec<CurrentElement>,
    grounds: Vec<HalfSpace>,
    powers: AntennaPowers,
    sphere: SphereRule,
}

/// Radiating side of a ground plane.
#[derive(Debug, Clone, Copy, PartialEq)]
struct HalfSpace {
    axis: usize,
    sign: f64,
}

/// Gauss–Legendre in cos θ, uniform in φ.
#[derive(Debug, Clone)]
struct SphereRule {
    /// (θ, φ, solid-angle weight)
    points: Vec<(f64, f64, f64)>,
}

impl SphereRule {
    /// Exact for |E|² of a source of radius `radius_m`: a field with N ≈ k a + 10
    /// spherical-harmonic degrees squares to degree 2N. θ is split at the equator so a
    /// half-space pattern is integrated without crossing its edge when the ground is
    /// normal to boresight.
    fn for_source(k_radius: f64) -> Self {
        let n = (k_radius.ceil() as usize + 10).max(12);
        let gauss = gauss_legendre(n);
        let n_phi = 2 * (n + n % 2);
        let mut points = Vec::with_capacity(2 * n * n_phi);
        for half in [0.5, -0.5] {
            for &(x, w) in &gauss {
                let theta = (half + 0.5 * x).acos();
                for j in 0..n_phi {
                    let phi = 2.0 * PI * (j as f64 + 0.5) / n_phi as f64;
                    points.push((theta, phi, 0.5 * w * 2.0 * PI / n_phi as f64));
                }
            }
        }
        Self { points }
    }
}

/// Gauss–Legendre nodes and weights on [−1, 1] by Newton iteration.
fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut derivative = 1.0;
            for _ in 0..100 {
                let (mut p0, mut p1) = (1.0, x);
                for k in 2..=n {
                    let k = k as f64;
                    (p0, p1) = (p1, ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k);
                }
                derivative = n as f64 * (x * p1 - p0) / (x * x - 1.0);
                let step = p1 / derivative;
                x -= step;
                if step.abs() < 1e-15 {
                    break;
                }
            }
            (x, 2.0 / ((1.0 - x * x) * derivative * derivative))
        })
        .collect()
}

/// Antenna quantities on a θ × φ grid. Field arrays are row-major, θ first. Complex
/// values are `[re, im]`. Fields are r·E·e^{ikr} in volts, for a 1 V peak incident wave
/// at the driven port.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FarFieldPattern {
    pub frequency_hz: f64,
    pub driven_port: String,
    pub frame: FarFieldFrame,
    /// Azimuth of the Ludwig-3 reference polarization, rad.
    pub reference_polarization_phi_rad: f64,
    pub theta_rad: Vec<f64>,
    pub phi_rad: Vec<f64>,
    pub e_theta_v: Vec<[f64; 2]>,
    pub e_phi_v: Vec<[f64; 2]>,
    /// Linear ratios (not dB).
    pub directivity: Vec<f64>,
    pub gain: Vec<f64>,
    pub realized_gain: Vec<f64>,
    /// Gain of the co- and cross-polar components (Ludwig 3); they sum to `gain`.
    pub co_polar_gain: Vec<f64>,
    pub cross_polar_gain: Vec<f64>,
    /// `None` where the polarization is exactly linear (an infinite ratio).
    pub axial_ratio: Vec<Option<f64>>,
    pub tilt_rad: Vec<f64>,
    pub right_handed: Vec<bool>,
    pub powers: AntennaPowers,
}

impl FarField {
    /// Transform the excitation of port `driven`. `planes` lists every symmetry or ground
    /// plane that bounds the model.
    pub fn new(
        problem: &FullWaveProblem,
        solution: &FullWaveSolution,
        driven: usize,
        planes: &[SymmetryPlane],
        frame: FarFieldFrame,
    ) -> Result<Self, FullWaveError> {
        let evaluator = FieldEvaluator::new(problem)?;
        Self::with_evaluator(problem, &evaluator, solution, driven, planes, frame)
    }

    /// `new` with a caller-owned evaluator, for several excitations of one mesh.
    pub fn with_evaluator(
        problem: &FullWaveProblem,
        evaluator: &FieldEvaluator<'_>,
        solution: &FullWaveSolution,
        driven: usize,
        planes: &[SymmetryPlane],
        frame: FarFieldFrame,
    ) -> Result<Self, FullWaveError> {
        frame.validate()?;
        let excitation = solution
            .excitations
            .get(driven)
            .ok_or_else(|| invalid("driven port index is out of range"))?;
        let elements = equivalent_currents(
            problem,
            evaluator,
            &excitation.coefficients,
            solution.frequency_hz,
            planes,
        )?;
        let mut grounds = Vec::new();
        for plane in planes.iter().filter(|p| p.role == PlaneRole::Ground) {
            let inside = problem
                .mesh
                .nodes
                .iter()
                .map(|n| n[plane.axis] - plane.offset_m)
                .fold(0.0_f64, |a, b| if b.abs() > a.abs() { b } else { a });
            grounds.push(HalfSpace {
                axis: plane.axis,
                sign: inside.signum(),
            });
        }
        let copies = multiplicity(planes);
        let accepted = copies * excitation.power.accepted_w;
        let incident = copies * excitation.power.incident_w;
        let mut field = Self::from_elements(solution.frequency_hz, elements, grounds, frame);
        field.driven_port = excitation.driven_port.clone();
        let radiated = field.integrate(|e| e.intensity());
        field.powers = AntennaPowers {
            incident_w: incident,
            accepted_w: accepted,
            radiated_w: radiated,
            absorbed_by_open_boundary_w: copies * excitation.power.radiated_w(),
            radiation_efficiency: radiated / accepted,
            total_efficiency: radiated / incident,
        };
        Ok(field)
    }

    fn from_elements(
        frequency_hz: f64,
        elements: Vec<CurrentElement>,
        grounds: Vec<HalfSpace>,
        frame: FarFieldFrame,
    ) -> Self {
        let k0 = 2.0 * PI * frequency_hz / SPEED_OF_LIGHT_M_PER_S;
        let radius = elements
            .iter()
            .map(|e| dot(e.position, e.position).sqrt())
            .fold(0.0, f64::max);
        Self {
            k0,
            frequency_hz,
            driven_port: String::new(),
            frame,
            elements,
            grounds,
            powers: AntennaPowers {
                incident_w: 0.0,
                accepted_w: 0.0,
                radiated_w: 0.0,
                absorbed_by_open_boundary_w: 0.0,
                radiation_efficiency: 0.0,
                total_efficiency: 0.0,
            },
            sphere: SphereRule::for_source(k0 * radius),
        }
    }

    pub fn powers(&self) -> AntennaPowers {
        self.powers
    }

    /// (E_θ, E_φ) in volts (r·E·e^{ikr}) at one direction of the frame.
    pub fn field(&self, theta: f64, phi: f64) -> (c64, c64) {
        let e = self.sample(theta, phi);
        (e.theta, e.phi)
    }

    fn sample(&self, theta: f64, phi: f64) -> Sample {
        let direction = self.frame.direction(theta, phi);
        let zero = c64::new(0.0, 0.0);
        if self
            .grounds
            .iter()
            .any(|g| g.sign * direction.r[g.axis] < -1e-12)
        {
            return Sample {
                theta: zero,
                phi: zero,
            };
        }
        let (mut n_theta, mut n_phi, mut l_theta, mut l_phi) = (zero, zero, zero, zero);
        for element in &self.elements {
            let phase = self.k0 * dot(direction.r, element.position);
            let (sin, cos) = phase.sin_cos();
            let rotate = c64::new(cos, sin);
            n_theta += project(element.electric, direction.theta) * rotate;
            n_phi += project(element.electric, direction.phi) * rotate;
            l_theta += project(element.magnetic, direction.theta) * rotate;
            l_phi += project(element.magnetic, direction.phi) * rotate;
        }
        let scale = c64::new(0.0, self.k0 / (4.0 * PI));
        Sample {
            theta: -scale * (l_phi + n_theta * ETA0_OHM),
            phi: scale * (l_theta - n_phi * ETA0_OHM),
        }
    }

    fn integrate(&self, integrand: impl Fn(&Sample) -> f64 + Sync + Send) -> f64 {
        runmat_cpu_execution::ordered_map(&self.sphere.points, |&(theta, phi, weight)| {
            weight * integrand(&self.sample(theta, phi))
        })
        .into_iter()
        .sum()
    }

    /// Evaluate the pattern on a grid of angles (rad).
    pub fn pattern(
        &self,
        theta_rad: &[f64],
        phi_rad: &[f64],
        reference_polarization_phi_rad: f64,
    ) -> FarFieldPattern {
        let angles: Vec<(f64, f64)> = theta_rad
            .iter()
            .flat_map(|&t| phi_rad.iter().map(move |&p| (t, p)))
            .collect();
        let samples =
            runmat_cpu_execution::ordered_map(&angles, |&(theta, phi)| self.sample(theta, phi));
        let p = &self.powers;
        let over = |power: f64| -> Vec<f64> {
            samples
                .iter()
                .map(|e| 4.0 * PI * e.intensity() / power)
                .collect()
        };
        let mut co = Vec::with_capacity(samples.len());
        let mut cx = Vec::with_capacity(samples.len());
        let mut ellipse = Vec::with_capacity(samples.len());
        for (e, &(_, phi)) in samples.iter().zip(&angles) {
            let (a, b) = ludwig3(e.theta, e.phi, phi, reference_polarization_phi_rad);
            let gain = |v: c64| 4.0 * PI * v.norm_sqr() / (2.0 * ETA0_OHM) / p.accepted_w;
            co.push(gain(a));
            cx.push(gain(b));
            ellipse.push(axial_ratio_and_tilt(e.theta, e.phi));
        }
        FarFieldPattern {
            frequency_hz: self.frequency_hz,
            driven_port: self.driven_port.clone(),
            frame: self.frame,
            reference_polarization_phi_rad,
            theta_rad: theta_rad.to_vec(),
            phi_rad: phi_rad.to_vec(),
            e_theta_v: samples.iter().map(|e| [e.theta.re, e.theta.im]).collect(),
            e_phi_v: samples.iter().map(|e| [e.phi.re, e.phi.im]).collect(),
            directivity: over(p.radiated_w),
            gain: over(p.accepted_w),
            realized_gain: over(p.incident_w),
            co_polar_gain: co,
            cross_polar_gain: cx,
            axial_ratio: ellipse
                .iter()
                .map(|e| Some(e.axial_ratio).filter(|r| r.is_finite()))
                .collect(),
            tilt_rad: ellipse.iter().map(|e| e.tilt_rad).collect(),
            right_handed: ellipse.iter().map(|e| e.right_handed).collect(),
            powers: self.powers,
        }
    }

    /// Envelope correlation of two excitations of one antenna system in an isotropic,
    /// polarization-balanced environment (Vaughan and Andersen, IEEE TVT 36(4), 1987).
    pub fn envelope_correlation(&self, other: &Self) -> Result<f64, FullWaveError> {
        if self.frequency_hz != other.frequency_hz
            || self.frame != other.frame
            || self.grounds != other.grounds
        {
            return Err(invalid(
                "envelope correlation needs two patterns at one frequency, in one frame and over one ground",
            ));
        }
        let rule = if self.sphere.points.len() >= other.sphere.points.len() {
            &self.sphere
        } else {
            &other.sphere
        };
        let terms = runmat_cpu_execution::ordered_map(&rule.points, |&(theta, phi, weight)| {
            let (a, b) = (self.sample(theta, phi), other.sample(theta, phi));
            (
                (a.theta * b.theta.conj() + a.phi * b.phi.conj()) * weight,
                a.intensity() * weight,
                b.intensity() * weight,
            )
        });
        let mut cross = c64::new(0.0, 0.0);
        let (mut first, mut second) = (0.0, 0.0);
        for (c, a, b) in terms {
            cross += c;
            first += a;
            second += b;
        }
        Ok(cross.norm_sqr() / (4.0 * ETA0_OHM * ETA0_OHM * first * second))
    }
}

struct Sample {
    theta: c64,
    phi: c64,
}

impl Sample {
    /// Radiation intensity r²|E|²/(2η), W/sr.
    fn intensity(&self) -> f64 {
        (self.theta.norm_sqr() + self.phi.norm_sqr()) / (2.0 * ETA0_OHM)
    }
}

fn project(v: [c64; 3], u: [f64; 3]) -> c64 {
    v[0] * u[0] + v[1] * u[1] + v[2] * u[2]
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
