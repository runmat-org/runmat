//! Gray radiation from the outside faces of the solids to their surroundings, solved together
//! with the conjugate energy equation by the damped Newton iteration of heat conduction.
//!
//! The flow is solved before the temperatures and does not depend on them, so the fourth-power
//! loss is the only nonlinear term. Each correction solves the whole coupled system with the
//! exact derivative of the face loss. The iteration works on departures from one reference
//! temperature: conduction, advection and interface rows sum to zero, so an absolute
//! temperature would only add rounding noise to the residual power.
use super::{
    assembly::{boundary_operator, new_assembler, AssembledEnergy, BoundaryTerm},
    solve_linear, ConjugateHeatError as Error, ConjugateHeatInput, ConjugateHeatPolicy,
};
use crate::{
    algebra::{spmv, MatrixProperties, OperatorRole, RealSparseMatrix, SparsePattern},
    contracts::{
        ThermalNonlinearSampleEvidence, THERMAL_MAXIMUM_BACKTRACKING_TRIALS,
        THERMAL_MAXIMUM_NEWTON_CORRECTIONS,
    },
    excitation::ExcitationSamplePoint,
    physics::thermal::radiation::{integrate_face, RadiationError, RadiationFaceForm},
    topology::AnalysisProjection,
};
use runmat_analysis_core::SurfaceEmissivity;

/// One radiating outside face of a solid with its side-owned degrees of freedom.
#[derive(Debug)]
pub(super) struct RadiatingFace {
    pub face: usize,
    pub element: usize,
    pub dofs: Vec<usize>,
    pub ambient_k: f64,
    pub emissivity: SurfaceEmissivity,
}

impl RadiatingFace {
    /// Outward loss and its exact derivative at the temperatures `at` gives each dof.
    pub(super) fn form(
        &self,
        projection: &AnalysisProjection,
        at: impl Fn(usize) -> f64,
    ) -> Result<RadiationFaceForm, RadiationError> {
        self.exchange(projection, at, self.ambient_k)
    }

    /// What the face takes in from its surroundings, the counterpart of h T_ambient.
    pub(super) fn received(
        &self,
        projection: &AnalysisProjection,
    ) -> Result<RadiationFaceForm, RadiationError> {
        self.exchange(projection, |_| self.ambient_k, 0.0)
    }

    fn exchange(
        &self,
        projection: &AnalysisProjection,
        at: impl Fn(usize) -> f64,
        ambient_k: f64,
    ) -> Result<RadiationFaceForm, RadiationError> {
        let mut temperatures = [0.0; 6];
        for (temperature, &dof) in temperatures.iter_mut().zip(&self.dofs) {
            *temperature = at(dof);
        }
        integrate_face(
            projection,
            &projection.boundary_faces[self.face],
            &temperatures[..self.dofs.len()],
            ambient_k,
            self.emissivity,
        )
    }
}

pub(super) fn radiation_error(error: RadiationError) -> Error {
    Error::InvalidDetail(error.to_string())
}

/// A convection face with its ambient measured from the reference temperature.
struct ConvectionFace {
    dofs: Vec<usize>,
    matrix: Vec<f64>,
    load: Vec<f64>,
}

struct Residual {
    power_w: Vec<f64>,
    /// The net power the model exchanges, the scale the state is accepted against.
    scale_w: f64,
    /// `scale_w` or, when larger, the heat its radiating faces emit and receive, both counted.
    /// Near equilibrium the net power vanishes; this one does not while a face radiates.
    exchanged_w: f64,
}

pub(super) struct RadiatingSolution {
    pub temperature_k: Vec<f64>,
    pub linear_iterations: u64,
    pub evidence: ThermalNonlinearSampleEvidence,
}

struct Equation<'a> {
    input: &'a ConjugateHeatInput<'a>,
    system: &'a AssembledEnergy,
    /// The steady operator, plus the heat capacity over the interval of a transient step.
    linear: RealSparseMatrix,
    /// Departures the interval leaves from, and its duration.
    previous: Option<(Vec<f64>, f64)>,
    convection: Vec<ConvectionFace>,
    /// The entries the radiating faces couple; the assembled operator drops entries that cancel.
    radiating: SparsePattern,
    reference_k: f64,
}

/// Solve the steady state, or one backward-Euler interval from `departure` (temperatures, s).
pub(super) fn solve(
    input: &ConjugateHeatInput<'_>,
    system: &AssembledEnergy,
    departure: Option<(&[f64], f64)>,
) -> Result<RadiatingSolution, Error> {
    let ambients = system.radiation.iter().map(|face| face.ambient_k).chain(
        system.boundary.iter().filter_map(|term| match term {
            BoundaryTerm::Convection { ambient_k, .. } => Some(*ambient_k),
            BoundaryTerm::HeatFlux { .. } => None,
        }),
    );
    let prescribed = system.dirichlet.iter().copied().flatten();
    let hottest = prescribed.clone().chain(ambients).fold(0.0, f64::max);
    let reference_k = prescribed.clone().next().unwrap_or(hottest);
    // A steady solve starts at the hottest temperature the loads and constraints name. The loss
    // is convex in the temperature, so an iterate above the solution does not overshoot below
    // 0 K. A model with only 0 K surroundings starts at its reference temperature.
    let start_k = match &input.model.thermal {
        Some(thermal) if hottest == 0.0 => thermal.reference_temperature.canonical_value(),
        _ => hottest,
    };
    let mut current: Vec<f64> = match departure {
        Some((temperature, _)) => temperature.iter().map(|t| t - reference_k).collect(),
        None => vec![start_k - reference_k; system.dofs.count()],
    };
    let previous = departure.map(|(_, duration_s)| (current.clone(), duration_s));
    for (value, prescribed) in current.iter_mut().zip(&system.dirichlet) {
        if let Some(prescribed) = prescribed {
            *value = prescribed - reference_k;
        }
    }
    let equation = Equation::new(input, system, previous, reference_k)?;
    equation.iterate(current, |state, residual| {
        equation.correction(state, residual)
    })
}

impl<'a> Equation<'a> {
    fn new(
        input: &'a ConjugateHeatInput<'a>,
        system: &'a AssembledEnergy,
        previous: Option<(Vec<f64>, f64)>,
        reference_k: f64,
    ) -> Result<Self, Error> {
        let mut terms = vec![(1.0, &system.full)];
        if let Some((_, duration_s)) = &previous {
            terms.push((1.0 / duration_s, &system.capacity));
        }
        let linear = RealSparseMatrix::scaled_sum(
            &terms,
            OperatorRole::EffectiveTangent,
            MatrixProperties::GENERAL,
        )
        .map_err(|e| Error::Operator(e.to_string()))?;
        let mut convection = Vec::new();
        for term in &system.boundary {
            let BoundaryTerm::Convection {
                face,
                coefficient,
                ambient_k,
            } = *term
            else {
                continue;
            };
            let (face, matrix, load) = boundary_operator(
                input.projection,
                &BoundaryTerm::Convection {
                    face,
                    coefficient,
                    ambient_k: ambient_k - reference_k,
                },
            )?;
            let f = &input.projection.boundary_faces[face];
            convection.push(ConvectionFace {
                dofs: system.dofs.face_dofs(f, f.adjacent_element_indices[0]),
                matrix,
                load,
            });
        }
        Ok(Self {
            input,
            system,
            linear,
            previous,
            convection,
            radiating: radiating_pattern(system)?,
            reference_k,
        })
    }

    /// Residual power of every equation, and the largest power the model exchanges: stored, lost
    /// through its boundaries, supplied at prescribed temperatures or applied.
    /// `None` when the trial temperatures are not physical.
    fn residual(&self, departure: &[f64]) -> Result<Option<Residual>, Error> {
        let mut power_w =
            spmv(&self.linear, departure).map_err(|e| Error::Operator(e.to_string()))?;
        let mut stored_w = 0.0;
        if let Some((previous, duration_s)) = &self.previous {
            let change = departure
                .iter()
                .zip(previous)
                .map(|(now, before)| (now - before) / duration_s)
                .collect::<Vec<_>>();
            stored_w = magnitude(
                &spmv(&self.system.capacity, &change)
                    .map_err(|e| Error::Operator(e.to_string()))?,
            );
            let before = spmv(&self.system.capacity, previous)
                .map_err(|e| Error::Operator(e.to_string()))?;
            for (power, before) in power_w.iter_mut().zip(before) {
                *power -= before / duration_s;
            }
        }
        for (power, applied) in power_w.iter_mut().zip(&self.system.applied) {
            *power -= applied;
        }
        let mut boundary_w = 0.0;
        let mut gross_w = 0.0;
        for face in &self.convection {
            let n = face.dofs.len();
            for (i, &row) in face.dofs.iter().enumerate() {
                power_w[row] -= face.load[i];
                let loss = (0..n)
                    .map(|j| face.matrix[i * n + j] * departure[face.dofs[j]])
                    .sum::<f64>()
                    - face.load[i];
                boundary_w += loss.abs();
            }
        }
        for face in &self.system.radiation {
            let form = match self.form(face, departure) {
                Ok(form) => form,
                Err(RadiationError::InvalidState) => return Ok(None),
                Err(error) => return Err(radiation_error(error)),
            };
            boundary_w += form.absolute_transfer_w;
            let received_w = received_w(self.input.projection, face)?;
            // Emitted = net loss + received.
            gross_w += (form.outward_power_w + 2.0 * received_w).abs();
            for (i, &row) in face.dofs.iter().enumerate() {
                power_w[row] += form.outward_nodal_power_w[i];
            }
        }
        let prescribed_w = power_w
            .iter()
            .zip(&self.system.dirichlet)
            .filter(|(_, prescribed)| prescribed.is_some())
            .map(|(power, _)| power.abs())
            .sum::<f64>();
        let scale_w = stored_w
            .max(boundary_w)
            .max(prescribed_w)
            .max(magnitude(&self.system.applied));
        if !scale_w.is_finite() || power_w.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }
        Ok(Some(Residual {
            power_w,
            scale_w,
            exchanged_w: scale_w.max(gross_w),
        }))
    }

    fn form(
        &self,
        face: &RadiatingFace,
        departure: &[f64],
    ) -> Result<RadiationFaceForm, RadiationError> {
        face.form(self.input.projection, |dof| {
            self.reference_k + departure[dof]
        })
    }

    fn free<'b>(&'b self, power_w: &'b [f64]) -> impl Iterator<Item = f64> + 'b {
        power_w
            .iter()
            .zip(&self.system.dirichlet)
            .filter(|(_, prescribed)| prescribed.is_none())
            .map(|(power, _)| *power)
    }

    /// One Newton correction: the operator with the exact derivative of the radiated loss.
    fn correction(&self, departure: &[f64], residual: &Residual) -> Result<(Vec<f64>, u64), Error> {
        let n = departure.len();
        // The iterate holds the prescribed temperatures, so their corrections are zero.
        let mask = self
            .system
            .dirichlet
            .iter()
            .map(Option::is_some)
            .collect::<Vec<_>>();
        let rhs = (0..n)
            .map(|d| if mask[d] { 0.0 } else { -residual.power_w[d] })
            .collect::<Vec<_>>();
        if rhs.iter().all(|&v| v == 0.0) {
            return Ok((vec![0.0; n], 0));
        }
        let mut radiated = new_assembler(&self.radiating)?;
        for face in &self.system.radiation {
            let form = self.form(face, departure).map_err(radiation_error)?;
            for (i, &row) in face.dofs.iter().enumerate() {
                for (j, &column) in face.dofs.iter().enumerate() {
                    radiated.add(row, column, form.tangent_w_per_k[i][j]);
                }
            }
        }
        let radiated = radiated
            .finish()
            .map_err(|e| Error::Operator(e.to_string()))?;
        let tangent = RealSparseMatrix::scaled_sum(
            &[(1.0, &self.linear), (1.0, &radiated)],
            OperatorRole::EffectiveTangent,
            MatrixProperties::GENERAL,
        )
        .map_err(|e| Error::Operator(e.to_string()))?
        .with_identity_constraints(&mask)
        .map_err(|e| Error::Operator(e.to_string()))?;
        let held = mask
            .iter()
            .map(|&held| held.then_some(0.0))
            .collect::<Vec<_>>();
        // The accepted state is judged by its residual power against the power the model
        // exchanges, so the correction may leave the same share of that power unsolved. Against
        // its own right-hand side, a sum over many nodes shrinks to rounding noise near the end.
        let target = self.input.policy.linear_relative_tolerance;
        let share = residual.exchanged_w / norm(rhs.iter().copied());
        solve_linear(
            &tangent,
            &rhs,
            &held,
            ConjugateHeatPolicy {
                linear_relative_tolerance: target * share.max(1.0),
            },
        )
    }

    /// The conduction iteration: a step is taken when it lowers the residual or already meets
    /// the target, and the state is accepted when the residual, the temperature change and the
    /// summed power of the free equations all meet the study's algebraic target.
    fn iterate(
        &self,
        mut current: Vec<f64>,
        correct: impl Fn(&[f64], &Residual) -> Result<(Vec<f64>, u64), Error>,
    ) -> Result<RadiatingSolution, Error> {
        let target = self.input.policy.linear_relative_tolerance;
        let mut residual = self
            .residual(&current)?
            .ok_or_else(|| radiation_error(RadiationError::InvalidState))?;
        let mut linear_iterations = 0;
        let mut backtracking_count = 0;
        for iteration_count in 1..=THERMAL_MAXIMUM_NEWTON_CORRECTIONS {
            if crate::is_fea_cancelled() {
                return Err(Error::Cancelled);
            }
            let (correction, iterations) = correct(&current, &residual)?;
            linear_iterations += iterations;
            let before = norm(self.free(&residual.power_w));
            let mut alpha = 1.0;
            let mut accepted = None;
            for trial in 0..THERMAL_MAXIMUM_BACKTRACKING_TRIALS {
                let candidate = current
                    .iter()
                    .zip(&correction)
                    .map(|(value, delta)| value + alpha * delta)
                    .collect::<Vec<_>>();
                if let Some(trial_residual) = self.residual(&candidate)? {
                    let after = norm(self.free(&trial_residual.power_w));
                    let equilibrium = relative(after, trial_residual.scale_w);
                    if after <= (1.0 - 1.0e-4 * alpha) * before || equilibrium <= target {
                        accepted = Some((candidate, trial_residual, equilibrium));
                        break;
                    }
                }
                if trial + 1 < THERMAL_MAXIMUM_BACKTRACKING_TRIALS {
                    backtracking_count += 1;
                }
                alpha *= 0.5;
            }
            let Some((candidate, trial_residual, equilibrium)) = accepted else {
                return Err(Error::RadiationLineSearchExhausted);
            };
            let increment = relative(
                norm(candidate.iter().zip(&current).map(|(a, b)| a - b)),
                norm(candidate.iter().copied()).max(norm(current.iter().copied())),
            );
            current = candidate;
            residual = trial_residual;
            let balance = relative(
                self.free(&residual.power_w).sum::<f64>().abs(),
                residual.scale_w,
            );
            if equilibrium <= target && increment <= target && balance <= target {
                return Ok(RadiatingSolution {
                    temperature_k: self.absolute(&current),
                    linear_iterations,
                    evidence: ThermalNonlinearSampleEvidence {
                        time_s: runmat_types::physical::Time::new(sample_time_s(self.input.sample)),
                        iteration_count,
                        backtracking_count,
                        relative_equilibrium_residual: equilibrium,
                        relative_increment: increment,
                        power_scale_w: runmat_types::physical::Power::new(residual.scale_w),
                    },
                });
            }
        }
        Err(Error::RadiationCorrectionsExhausted)
    }

    fn absolute(&self, departure: &[f64]) -> Vec<f64> {
        departure
            .iter()
            .zip(&self.system.dirichlet)
            .map(|(value, prescribed)| prescribed.unwrap_or(self.reference_k + value))
            .collect()
    }
}

fn radiating_pattern(system: &AssembledEnergy) -> Result<SparsePattern, Error> {
    let mut rows = vec![Vec::<usize>::new(); system.dofs.count()];
    for face in &system.radiation {
        for &row in &face.dofs {
            rows[row].extend_from_slice(&face.dofs);
        }
    }
    let mut offsets = Vec::with_capacity(rows.len() + 1);
    let mut columns = Vec::new();
    offsets.push(0u64);
    for row in &mut rows {
        row.sort_unstable();
        row.dedup();
        columns.extend(row.iter().map(|&column| column as u64));
        offsets.push(columns.len() as u64);
    }
    SparsePattern::try_new(rows.len() as u64, rows.len() as u64, offsets, columns)
        .map_err(|e| Error::Operator(e.to_string()))
}

fn received_w(projection: &AnalysisProjection, face: &RadiatingFace) -> Result<f64, Error> {
    Ok(face
        .received(projection)
        .map_err(radiation_error)?
        .outward_power_w)
}

fn sample_time_s(sample: ExcitationSamplePoint<'_>) -> f64 {
    match sample {
        ExcitationSamplePoint::TimeSeconds { value, .. } => value,
        _ => 0.0,
    }
}

fn magnitude(values: &[f64]) -> f64 {
    values.iter().map(|v| v.abs()).sum()
}

fn norm(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(0.0, f64::hypot)
}

fn relative(numerator: f64, denominator: f64) -> f64 {
    if numerator == 0.0 && denominator == 0.0 {
        0.0
    } else {
        numerator / denominator
    }
}

#[cfg(test)]
mod tests;
