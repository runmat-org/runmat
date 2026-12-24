//! Frequency-domain full-wave Maxwell solver for radiating problems (antennas, ports,
//! S-parameters). Time convention exp(+iωt). The unknown is the electric field E in the
//! first-kind Nédélec space of order 1 or 2 (`topology::nedelec`, the crate's one edge
//! kernel). The weak form, scaled by μ0, is
//!
//! ∫ curl w · ν_r curl E − k0² w · ε_r E dV + i k0 η0 Σ_S Y ∫_S w_t · E_t dS
//!     = −i k0 η0 ∫ w · J_imp dV,
//!
//! with ν_r = μ_r⁻¹ and ε_r = ε_r' − i ε_r'' − i σ/(ω ε0) per element. The boundary and
//! source terms are:
//!
//! - Perfectly matched layer: Cartesian stretched coordinates. Inside the layer, ε_r and
//!   μ_r are multiplied by Λ = diag(s_y s_z / s_x, s_x s_z / s_y, s_x s_y / s_z), with
//!   s = 1 − i s''_max (d/T)^m. The tensors are diagonal only in the frame of an
//!   axis-aligned box; `CartesianPml` is axis-aligned by construction and admission rejects
//!   a box that is not.
//! - First-order absorbing boundary (Silver–Müller): Y = 1/η of the adjacent medium.
//! - Surface-impedance conductor (Leontovich): Y = 1/Z_s with Z_s = (1 + i)/(σδ).
//! - Perfect electric conductor: the tangential degrees of freedom on PEC edges, faces and
//!   volumes are eliminated.
//! - Unlisted exterior faces carry the natural condition n × H = 0 (a magnetic wall, or a
//!   symmetry plane for fields with no tangential H).
//! - Lumped ports: a Norton source with internal resistance Z0 between two terminals a
//!   length L apart along a direction û. Its current is spread uniformly over a sheet or
//!   block of measure M, and its voltage is V = −(L/M) ∫ E·û. The current delivered to the
//!   structure is I = I_s − V/Z0. With V_s = 2 V the incident wave is 1 V, so
//!   S_ij = (V_i − δ_ij) √(Z0_j / Z0_i).
//! - Wave ports: the modes of a guide that ends on a planar boundary face, matched exactly
//!   (`wave_port`). In the S-matrix, lumped ports come first, then the driven modes of
//!   each wave port.
//!
//! All ports share one factorization per frequency (`solve::complex_symmetric`). The linear
//! solve sits behind `linear::solve_columns`, which chooses between that factorization and
//! a preconditioned iteration (`solve::complex_schwarz`, `LinearMethod`).
//!
//! # Accuracy of the linear solve
//!
//! Every port solution meets ‖b − A x‖ ≤ 1e-8 ‖b‖, or the frequency fails. The residual is
//! computed in double precision from the assembled matrix, whatever was factored.
//!
//! - Factors in single precision (`LinearMethod::AutoMixedPrecision`): refinement has to reach
//!   1e-12. When a step no longer halves the residual before that, the factor is discarded and
//!   the matrix is factored in double precision.
//! - Factors in double precision: refinement aims at 1e-13 and stops where rounding ends it.
//!   On matrices close to singular that can be above 1e-12: a patch antenna of 1.3 million
//!   unknowns ended at 1.6e-12. Such a result is accepted within 1e-8, and
//!   `SolveDiagnostics::linear_summary` says so.
//! - Iterative solver: stops at 5e-9.
//!
//! A residual bounds the error of the solution only up to the condition number of the matrix.
//! A replaced pivot is a sign of a large one, so `FactorCounts` counts them.
//!
//! References: J.-M. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed.
//! (2014), chapters 8–9 (vector elements, PML and ports); J. P. Webb, "Hierarchal vector
//! basis functions of arbitrary order for triangular and tetrahedral finite elements",
//! IEEE TAP 47(8), 1999.
// Element kernels index several parallel fixed-size arrays (basis values, curls, the
// element matrix) by the same local basis index; iterator chains would obscure them.
#![allow(clippy::needless_range_loop)]
pub mod adaptive;
mod assemble;
mod decompose;
pub mod far_field;
pub mod grid;
mod linear;
mod method;
mod operator;
mod precision;
pub mod reference;
mod response;
mod space;
mod sweep;
mod sweep_point;
pub mod touchstone;
#[cfg(test)]
mod tests;
mod wave_port;

pub use crate::solve::scaled_factor::FactorCounts;
use method::PointMemory;
pub use method::{LinearSolver, MethodChoice, MethodReason};
pub use response::{
    FieldEvaluator, FullWaveExcitation, FullWaveSolution, PortResponse, PowerBalance,
    SolveDiagnostics, SurfaceFacet,
};
pub use runmat_sparse_solvers::c64;
pub use sweep::{sweep, sweep_on_communicator, FrequencySolver, PerFrequency, SweepOptions};
pub use sweep_point::FullWaveSweepPoint;
use thiserror::Error;
pub use wave_port::{WaveImpedance, WaveModeReport, WavePort};

/// Speed of light in vacuum, m/s.
pub const SPEED_OF_LIGHT_M_PER_S: f64 = 299_792_458.0;
/// Vacuum permeability, H/m (CODATA 2018).
pub const MU0_H_PER_M: f64 = 1.256_637_062_12e-6;
/// Vacuum permittivity, F/m.
pub const EPS0_F_PER_M: f64 = 1.0 / (MU0_H_PER_M * SPEED_OF_LIGHT_M_PER_S * SPEED_OF_LIGHT_M_PER_S);
/// Free-space wave impedance, Ω.
pub const ETA0_OHM: f64 = MU0_H_PER_M * SPEED_OF_LIGHT_M_PER_S;

#[derive(Debug, Clone, Error, PartialEq)]
pub enum FullWaveError {
    #[error("invalid full-wave input: {0}")]
    InvalidInput(String),
    #[error("unsupported full-wave configuration: {0}")]
    Unsupported(String),
    #[error("full-wave solve failed: {0}")]
    Solve(String),
}

/// Tetrahedral mesh in metres with one material index per tetrahedron. Node indices are
/// the orientation keys of the Nédélec space.
#[derive(Debug, Clone, PartialEq)]
pub struct WaveMesh {
    pub nodes: Vec<[f64; 3]>,
    pub tets: Vec<[usize; 4]>,
    pub tet_material: Vec<usize>,
}

/// Linear isotropic medium. Dielectric loss is a negative imaginary part of the relative
/// permittivity (ε_r = ε_r' (1 − i tan δ)); conduction adds −iσ/(ωε0).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaveMaterial {
    pub relative_permittivity: c64,
    pub relative_permeability: c64,
    pub conductivity_s_per_m: f64,
}

impl WaveMaterial {
    pub const VACUUM: Self = Self {
        relative_permittivity: c64::new(1.0, 0.0),
        relative_permeability: c64::new(1.0, 0.0),
        conductivity_s_per_m: 0.0,
    };

    pub fn dielectric(relative_permittivity: f64, loss_tangent: f64) -> Self {
        Self {
            relative_permittivity: c64::new(
                relative_permittivity,
                -relative_permittivity * loss_tangent,
            ),
            ..Self::VACUUM
        }
    }
}

/// Axis-aligned Cartesian PML. Every point outside `[inner_min, inner_max]` is stretched
/// along each axis by its distance beyond the inner box on that axis. The layer must be
/// meshed: the mesh boundary is at most `thickness_m` beyond the inner box, and is
/// usually backed by PEC or left natural.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CartesianPml {
    pub inner_min_m: [f64; 3],
    pub inner_max_m: [f64; 3],
    /// Layer thickness per axis (both sides of that axis).
    pub thickness_m: [f64; 3],
    /// Polynomial grading order m of the stretch, typically 2–3.
    pub grading_order: f64,
    /// Theoretical normal-incidence reflection of the layer backed by PEC, e.g. 1e-6.
    pub target_reflection: f64,
}

/// Condition imposed on a set of surface triangles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WaveBoundary {
    /// Tangential E = 0.
    Pec,
    /// First-order (Silver–Müller) absorbing boundary into the adjacent medium.
    Absorbing,
    /// Leontovich surface impedance Z_s (Ω); see `surface_impedance_of_conductor`. On an
    /// exterior face it is the conductor behind the face. On an interior sheet the total
    /// current of both sides meets Z_s once: the loss is right when one side carries the
    /// current, as under a patch, and at most twice the true loss when both do. Mesh the
    /// conductor's thickness and exclude its volume to resolve the two sides.
    Impedance { surface_impedance_ohm: c64 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct WaveSurface {
    pub triangles: Vec<[usize; 3]>,
    pub boundary: WaveBoundary,
}

/// Region a lumped port spans: surface triangles (a current sheet) or tetrahedra (a
/// current block).
#[derive(Debug, Clone, PartialEq)]
pub enum PortSupport {
    Surface(Vec<[usize; 3]>),
    Volume(Vec<usize>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct LumpedPort {
    pub id: String,
    pub support: PortSupport,
    /// Unit vector from the port's negative terminal to its positive terminal.
    pub direction: [f64; 3],
    /// Terminal separation along `direction`, m.
    pub length_m: f64,
    /// Reference impedance of the full (unreduced) port, Ω.
    pub reference_impedance_ohm: f64,
    /// Ratio of the modelled port impedance to the full port impedance when symmetry
    /// planes cut the port: for example 2 when a magnetic wall halves the width and the
    /// gap is kept whole. Use 1 for an unreduced model. Reported Z and S are for the
    /// full port.
    pub symmetry_impedance_factor: f64,
}

/// One radiating study.
#[derive(Debug, Clone, PartialEq)]
pub struct FullWaveProblem {
    pub mesh: WaveMesh,
    pub materials: Vec<WaveMaterial>,
    /// Nédélec order: 1 or 2.
    pub element_order: usize,
    pub pml: Option<CartesianPml>,
    pub surfaces: Vec<WaveSurface>,
    /// Thin-wire PEC edges (tangential E = 0 along each).
    pub pec_edges: Vec<[usize; 2]>,
    /// Solid PEC tetrahedra: all their edge and face unknowns are eliminated.
    pub pec_tets: Vec<usize>,
    pub ports: Vec<LumpedPort>,
    pub wave_ports: Vec<WavePort>,
    /// Optional closed region (tetrahedra) whose boundary carries a Poynting flux
    /// integral, an independent check on the radiated power.
    pub flux_region: Vec<usize>,
}

/// Leontovich surface impedance of a good conductor at frequency f: (1 + i)/(σδ), with
/// δ = sqrt(2/(ωμσ)). In exp(+iωt) the conductor's field lags, so the reactance is
/// inductive (+i).
pub fn surface_impedance_of_conductor(
    conductivity_s_per_m: f64,
    relative_permeability: f64,
    frequency_hz: f64,
) -> c64 {
    let omega = 2.0 * std::f64::consts::PI * frequency_hz;
    let delta = (2.0 / (omega * MU0_H_PER_M * relative_permeability * conductivity_s_per_m)).sqrt();
    let r = 1.0 / (conductivity_s_per_m * delta);
    c64::new(r, r)
}

/// How each frequency's linear system is solved. Both methods accept a port only at the same
/// true residual.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LinearMethod {
    /// Direct in double precision where its factors fit the memory of the run; iterative
    /// otherwise, and when the direct solver fails. `SolveDiagnostics::method` tells which one
    /// ran and why.
    #[default]
    Auto,
    /// `Auto` with the direct solver's factors in single precision where refinement brings the
    /// residual to 1e-12, in about half the time and memory. See "Accuracy of the linear
    /// solve" in the module documentation. It has to be asked for.
    AutoMixedPrecision,
    /// Factorization of the whole matrix in double precision: the reference, and the larger
    /// memory.
    Direct,
    /// Preconditioned GMRES. First-order elements always use the direct solver, because the
    /// preconditioner factors the first-order system.
    Iterative,
}

/// Solve one frequency with each port driven in turn, all other ports terminated in
/// their reference impedance. Runs on the installed CPU pool, or on a pool of every
/// available core when none is installed.
pub fn solve(
    problem: &FullWaveProblem,
    frequency_hz: f64,
) -> Result<FullWaveSolution, FullWaveError> {
    solve_with(problem, frequency_hz, LinearMethod::Auto)
}

/// `solve` with a chosen linear solver.
pub fn solve_with(
    problem: &FullWaveProblem,
    frequency_hz: f64,
    method: LinearMethod,
) -> Result<FullWaveSolution, FullWaveError> {
    on_cpu_pool(|| {
        let space = space::WaveSpace::build(problem)?;
        let reuse = linear::Reuse::default();
        let memory = PointMemory::Process(None);
        solve_on_space(problem, &space, frequency_hz, method, &reuse, memory)
            .map(|(solution, _)| solution)
    })
}

/// Number of unknowns of the reduced system (after PEC elimination), for sizing a run
/// before any assembly.
pub fn unknown_count(problem: &FullWaveProblem) -> Result<usize, FullWaveError> {
    Ok(space::WaveSpace::build(problem)?.free_count())
}

fn problem_port_ids(problem: &FullWaveProblem) -> Vec<String> {
    problem
        .ports
        .iter()
        .map(|p| p.id.clone())
        .chain(problem.wave_ports.iter().flat_map(WavePort::port_ids))
        .collect()
}

/// What each S-matrix port drives: `None` for a lumped port, (wave port, mode) otherwise.
fn port_drives(problem: &FullWaveProblem) -> Vec<Option<(usize, usize)>> {
    let lumped = std::iter::repeat_n(None, problem.ports.len());
    let waves = problem
        .wave_ports
        .iter()
        .enumerate()
        .flat_map(|(p, port)| (0..port.driven_modes).map(move |m| Some((p, m))));
    lumped.chain(waves).collect()
}

fn on_cpu_pool<T: Send>(
    work: impl FnOnce() -> Result<T, FullWaveError> + Send,
) -> Result<T, FullWaveError> {
    if runmat_cpu_execution::current_threads() > 1 {
        return work();
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    if threads <= 1 {
        return work();
    }
    runmat_cpu_execution::with_cpu_pool(threads, work)
        .map_err(|error| FullWaveError::Solve(format!("CPU pool unavailable: {error}")))?
}

/// (real, imaginary) of every unknown, one vector per driven port.
type RightHandSides = Vec<Vec<(f64, f64)>>;

/// Matrix and right-hand sides of one frequency, on the kept pattern where there is one.
fn assemble_system(
    problem: &FullWaveProblem,
    space: &space::WaveSpace,
    wave: assemble::Wave,
    wave_ports: &[wave_port::PortModes],
    reuse: &linear::Reuse,
) -> Result<(operator::Operator, RightHandSides), FullWaveError> {
    let assembled = |pattern| {
        let mut system = assemble::assemble(problem, space, wave, pattern)?;
        let dimension = wave_port::append_wave_ports(
            wave_ports,
            wave,
            space.free_count() + problem.ports.len(),
            &port_drives(problem),
            &mut system.entries,
            &mut system.columns,
        );
        let operator = system.volume.finish(dimension, &system.entries)?;
        Ok(operator.map(|operator| (operator, system.columns)))
    };
    let mut system = match reuse.pattern.get() {
        Some(pattern) => assembled(Some(pattern))?,
        None => None,
    };
    if system.is_none() {
        system = assembled(None)?;
    }
    system.ok_or_else(|| FullWaveError::Solve("the matrix was not assembled".into()))
}

fn solve_on_space(
    problem: &FullWaveProblem,
    space: &space::WaveSpace,
    frequency_hz: f64,
    method: LinearMethod,
    reuse: &linear::Reuse,
    memory: PointMemory,
) -> Result<(FullWaveSolution, u64), FullWaveError> {
    let started = runmat_time::Instant::now();
    if crate::is_fea_cancelled() {
        return Err(FullWaveError::Solve("cancelled".into()));
    }
    let wave = assemble::Wave::new(frequency_hz)?;
    let wave_ports = wave_port::solve_all_ports(problem, space, wave)?;
    let (operator, columns) = assemble_system(problem, space, wave, &wave_ports, reuse)?;
    let assembled = runmat_time::Instant::now();
    let solved = linear::solve_columns(problem, space, method, &operator, &columns, reuse, memory)?;
    // Kept only after a solve, so that the pattern of a failed frequency is not.
    let _ = reuse.pattern.set(operator.pattern.clone());
    drop((operator, columns));
    let working_bytes = solved.working_bytes;
    let factored = runmat_time::Instant::now();
    let mut solution = response::recover(problem, space, frequency_hz, solved, &wave_ports)?;
    let recovered = runmat_time::Instant::now();
    let d = &mut solution.diagnostics;
    d.threads = runmat_cpu_execution::current_threads();
    d.ranks = 1;
    d.lanes = 1;
    d.assembly_s = (assembled - started).as_secs_f64();
    d.solve_s = (factored - assembled).as_secs_f64();
    d.recovery_s = (recovered - factored).as_secs_f64();
    Ok((solution, working_bytes))
}

fn invalid(message: impl Into<String>) -> FullWaveError {
    FullWaveError::InvalidInput(message.into())
}

/// Condition estimate of the matrix of one frequency, scaled as the direct solver scales it.
#[cfg(test)]
fn condition_estimate(problem: &FullWaveProblem, frequency_hz: f64) -> f64 {
    let space = space::WaveSpace::build(problem).unwrap();
    let wave = assemble::Wave::new(frequency_hz).unwrap();
    let ports = wave_port::solve_all_ports(problem, &space, wave).unwrap();
    let estimate = || {
        let reuse = linear::Reuse::default();
        let (operator, _) = assemble_system(problem, &space, wave, &ports, &reuse)?;
        let condition = crate::solve::condition::scaled_condition(operator.view());
        condition.map_err(|error| FullWaveError::Solve(error.to_string()))
    };
    on_cpu_pool(estimate).unwrap()
}
