//! Turbulent pipe flow against the friction-factor correlations, and the laminar limit.
//!
//! The pipe is a graded O-grid section ([`fixtures::pipe_section`]) swept along z, with a
//! one-seventh power-law inlet profile so the flow develops within the pipe, a single no-slip
//! wall and a zero-pressure outlet. The friction factor is measured from the section-mean
//! pressure gradient over the downstream part of the pipe, with the mean speed and hydraulic
//! diameter of the faceted section (so the polygon's area deficit does not bias it).
//!
//! The Reynolds sweep runs one case per test (`cargo test ... -- --ignored pipe_friction_re`)
//! so the cases can run in parallel; `scripts/qualification/turbulence-validation.sh` runs them.
use super::super::qualification::fixture::{self, Fixture, ReferenceCase};
use super::super::*;
use crate::topology::{AnalysisProjection, FiniteVolumeTopology};
use runmat_analysis_core::*;
use runmat_meshing_core::{fixtures, PersistentEntityId, PersistentEntityKind};

/// Step lines of the flow and turbulence solve on stderr (once per test process), at `RUST_LOG`
/// or else `info`.
pub(super) fn log_steps() {
    let filter = std::env::var("RUST_LOG").unwrap_or_else(|_| "info".into());
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new(filter))
        .with_writer(std::io::stderr)
        .try_init();
}

/// Runs `work` on an admitted CPU pool with the matching solver plan: `TURBULENCE_THREADS`
/// threads, or every core.
pub(super) fn parallel<T: Send>(work: impl FnOnce() -> T + Send) -> T {
    use crate::planning::resource::{LocalExecutionPlan, LocalThreadCount};
    let threads = std::env::var("TURBULENCE_THREADS")
        .ok()
        .and_then(|v| v.parse::<u16>().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get().min(u16::MAX as usize) as u16)
        });
    let plan =
        LocalExecutionPlan::from_thread_count(LocalThreadCount::new(threads).unwrap()).unwrap();
    runmat_cpu_execution::with_cpu_pool(usize::from(threads), || {
        crate::solve::shared_sparse::with_solver_plan(plan, work)
    })
    .unwrap()
}

/// The pressure-velocity driver of the validation runs: `TURBULENCE_DRIVER=segregated` selects
/// relaxed SIMPLE, anything else the coupled solve. Every result line names it.
pub(super) fn driver() -> PressureVelocityCoupling {
    match std::env::var("TURBULENCE_DRIVER").as_deref() {
        Ok("segregated") => PressureVelocityCoupling::Segregated,
        _ => PressureVelocityCoupling::Coupled,
    }
}

const DENSITY: f64 = 1000.0;
const VISCOSITY: f64 = 1e-3;
const DIAMETER: f64 = 0.05;

/// A pipe case: mesh layout and the measured quantities.
struct Pipe {
    fixture: Fixture,
    /// Mean speed and hydraulic diameter of the faceted section.
    speed: f64,
    hydraulic_diameter: f64,
    length: f64,
}

fn entity(name: &str) -> PersistentEntityId {
    fixtures::fixture_entity(PersistentEntityKind::Face, name)
}

/// Pipe of diameter 50 mm and `length_diameters` diameters at Reynolds number `re` (water),
/// with `rings` graded wall layers whose first is `wall_fraction` of the ring depth.
fn pipe(
    re: f64,
    rings: usize,
    wall_fraction: f64,
    length_diameters: f64,
    layers_per_diameter: usize,
    turbulence: Option<FluidTurbulence>,
) -> Pipe {
    let radius = 0.5 * DIAMETER;
    let section = fixtures::pipe_section(radius, 6, rings, wall_fraction);
    let length = length_diameters * DIAMETER;
    let layers = (length_diameters * layers_per_diameter as f64).round() as usize;
    let z = (0..=layers)
        .map(|k| length * k as f64 / layers as f64)
        .collect::<Vec<_>>();
    let mut mesh = fixtures::extruded_mesh(&section, &z, "inlet", "outlet");
    // Each inlet face gets its own entity so it can carry its own profile speed.
    for face in &mut mesh.topology.boundary_faces {
        if face.provenance[0] == entity("inlet") {
            face.provenance = vec![entity(&format!("inlet-{}", face.face_id))];
        }
    }
    mesh.seal_canonical_digest().unwrap();
    let source = AnalysisProjection::derive(&mesh).unwrap();
    let topology = FiniteVolumeTopology::derive(&source, fixture::geometry_policy()).unwrap();
    let area = section
        .triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| section.points[i]);
            0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs()
        })
        .sum::<f64>();
    let perimeter = section
        .boundary_edges
        .keys()
        .map(|&(a, b)| {
            let (p, q) = (section.points[a], section.points[b]);
            (p[0] - q[0]).hypot(p[1] - q[1])
        })
        .sum::<f64>();
    let hydraulic_diameter = 4.0 * area / perimeter;
    let speed = re * VISCOSITY / (DENSITY * hydraulic_diameter);
    // One-seventh power-law inlet, scaled face by face to the exact mean speed.
    let inlet_faces = source
        .boundary_faces
        .iter()
        .filter(|f| f.centroid_m[2].abs() < 1e-12)
        .collect::<Vec<_>>();
    let shape = |f: &&crate::topology::ProjectedBoundaryFace| {
        let r = f.centroid_m[0].hypot(f.centroid_m[1]);
        (1.0 - (r / radius).min(1.0)).max(0.0).powf(1.0 / 7.0)
    };
    let shaped_flux = inlet_faces
        .iter()
        .map(|f| shape(f) * f.area_m2.canonical_value())
        .sum::<f64>();
    let peak = speed * area / shaped_flux;
    let mut constraints = Vec::new();
    for f in &inlet_faces {
        let name = format!("inlet-{}", f.face_id);
        let mut target = RegionTarget::boundary(name.clone());
        target.bind_resolved_entities(vec![entity(&name)]).unwrap();
        constraints.push(FluidConstraint {
            constraint_id: name,
            kind: FluidConstraintKind::PrescribedVelocity {
                target,
                value: PrescribedValue::Constant([0.0, 0.0, peak * shape(f)].map(Velocity::new)),
            },
        });
    }
    let mut wall = RegionTarget::boundary("wall".to_string());
    wall.bind_resolved_entities(vec![entity("wall")]).unwrap();
    constraints.push(FluidConstraint {
        constraint_id: "wall".into(),
        kind: FluidConstraintKind::NoSlipWall { target: wall },
    });
    let mut outlet = RegionTarget::boundary("outlet".to_string());
    outlet
        .bind_resolved_entities(vec![entity("outlet")])
        .unwrap();
    let operators = vec![AnalysisBoundary {
        boundary_id: "outlet".into(),
        target: outlet,
        operator: BoundaryOperator::FluidOutletPressure {
            value: PrescribedValue::Constant(Pressure::new(0.0)),
        },
    }];
    let mut material = fixture::material();
    material.density = MassDensity::new(DENSITY);
    material.dynamic_viscosity = DynamicViscosity::new(VISCOSITY);
    let mut policy = fixture::policy();
    policy.physical_relative_tolerance = 1e-8;
    policy.maximum_outer_iterations = 4000;
    policy.maximum_resident_bytes = None;
    policy.maximum_operator_work = None;
    policy.maximum_authority_items = 1_000_000;
    policy.gmres_restart = 128;
    // Each linear step only needs to undercut the 1e-8 physical acceptance, which is checked
    // on its own.
    policy.linear_relative_tolerance = 1e-9;
    if driver() == PressureVelocityCoupling::Segregated {
        // Each SIMPLE outer step solves the current defect, so its inner solves only reduce it;
        // the outer acceptance stays at 1e-8.
        policy.linear_relative_tolerance = 1e-3;
        policy.pressure_velocity_coupling = PressureVelocityCoupling::Segregated;
        policy.maximum_outer_iterations = 20_000;
    }
    Pipe {
        fixture: Fixture {
            mesh,
            source,
            topology,
            constraints,
            operators,
            signals: Vec::new(),
            actions: Vec::new(),
            material,
            policy,
            reference: ReferenceCase::Couette,
            rotated: false,
            turbulence,
        },
        speed,
        hydraulic_diameter,
        length,
    }
}

/// Volume-weighted mean pressure of the cells within half a layer of `z`.
fn section_pressure(f: &Fixture, pressure: &[f64], z: f64, half_width: f64) -> f64 {
    let (mut sum, mut volume) = (0.0, 0.0);
    for (cell, p) in f.topology.cells.iter().zip(pressure) {
        if (cell.centroid_m[2] - z).abs() <= half_width {
            sum += p * cell.volume_m3;
            volume += cell.volume_m3;
        }
    }
    sum / volume
}

/// Darcy friction factor over [0.6 L, 0.9 L], and the solved result.
fn friction_factor(pipe: &Pipe) -> (f64, CanonicalFluidResult) {
    log_steps();
    let result = parallel(|| {
        CanonicalFluidProblem::prepare(pipe.fixture.input())
            .unwrap()
            .solve()
            .unwrap()
    });
    let pressure = result.pressure_pa.canonical_values();
    let half = 0.5 * DIAMETER;
    let (z1, z2) = (0.6 * pipe.length, 0.9 * pipe.length);
    let drop = section_pressure(&pipe.fixture, pressure, z1, half)
        - section_pressure(&pipe.fixture, pressure, z2, half);
    let gradient = drop / (z2 - z1);
    let f = gradient * pipe.hydraulic_diameter / (0.5 * DENSITY * pipe.speed * pipe.speed);
    (f, result)
}

fn blasius(re: f64) -> f64 {
    0.316 * re.powf(-0.25)
}

/// Petukhov's smooth-pipe friction factor, the one Gnielinski's correlation uses.
fn petukhov(re: f64) -> f64 {
    (0.790 * re.ln() - 1.64).powi(-2)
}

fn sst(intensity: f64) -> FluidTurbulence {
    FluidTurbulence {
        model: TurbulenceModel::KOmegaSst,
        inlet_intensity: intensity,
        inlet_length_scale: InletLengthScale::HydraulicDiameter { metres: DIAMETER },
    }
}

/// Graded wall layer per Reynolds number: the sublayer resolved (first-cell y⁺ about 1 to 3) at
/// 5 000 and 10 000, the log layer (y⁺ about 20 to 50) at 20 000 and 50 000, so the sweep runs
/// the automatic wall treatment at both ends.
fn check_pipe_friction(re: f64, rings: usize, wall_fraction: f64) {
    let pipe = pipe(re, rings, wall_fraction, 30.0, 3, Some(sst(0.05)));
    let (f, result) = friction_factor(&pipe);
    let turbulence = result.turbulence.as_ref().unwrap();
    let [low, high] = turbulence.wall_y_plus_range;
    let (b, pk) = (blasius(re), petukhov(re));
    eprintln!(
        "pipe Re {re} ({:?} driver): f = {f:.5}, Blasius {b:.5} ({:+.1} %), Petukhov {pk:.5} ({:+.1} %), \
         y+ {low:.2}..{high:.2}, cells {}, outer {}, k/omega residuals {:?}",
        driver(),
        100.0 * (f / b - 1.0),
        100.0 * (f / pk - 1.0),
        pipe.fixture.topology.cells.len(),
        result.outer_iterations,
        turbulence.residual_relative,
    );
    assert!(
        (f / b - 1.0).abs() <= 0.10,
        "Blasius: f = {f}, reference {b}"
    );
    assert!(
        (f / pk - 1.0).abs() <= 0.10,
        "Petukhov: f = {f}, reference {pk}"
    );
}

#[test]
#[ignore = "turbulent pipe validation; run by scripts/qualification/turbulence-validation.sh"]
fn pipe_friction_re_5000() {
    check_pipe_friction(5_000.0, 12, 0.04);
}

#[test]
#[ignore = "turbulent pipe validation; run by scripts/qualification/turbulence-validation.sh"]
fn pipe_friction_re_10000() {
    check_pipe_friction(10_000.0, 14, 0.02);
}

#[test]
#[ignore = "turbulent pipe validation; run by scripts/qualification/turbulence-validation.sh"]
fn pipe_friction_re_20000() {
    check_pipe_friction(20_000.0, 6, 0.2);
}

#[test]
#[ignore = "turbulent pipe validation; run by scripts/qualification/turbulence-validation.sh"]
fn pipe_friction_re_50000() {
    check_pipe_friction(50_000.0, 8, 0.08);
}

/// With turbulence on at Re 40 the flow is laminar: the pressure drop matches the laminar
/// solve on the same mesh and the eddy viscosity decays to a negligible share downstream.
#[test]
#[ignore = "turbulent pipe validation; run by scripts/qualification/turbulence-validation.sh"]
fn laminar_limit_re_40() {
    let laminar = pipe(40.0, 6, 0.2, 10.0, 4, None);
    let turbulent = pipe(40.0, 6, 0.2, 10.0, 4, Some(sst(0.01)));
    let (f_laminar, _) = friction_factor(&laminar);
    let (f_turbulent, result) = friction_factor(&turbulent);
    let fields = result.turbulence.as_ref().unwrap();
    let downstream_eddy = turbulent
        .fixture
        .topology
        .cells
        .iter()
        .zip(&fields.eddy_viscosity_pa_s)
        .filter(|(c, _)| c.centroid_m[2] > 0.5 * turbulent.length)
        .map(|(_, m)| *m)
        .fold(0.0, f64::max);
    // Decay of the inlet eddy viscosity along the pipe: the largest μ_t/μ per tenth of it.
    let mut decay = [0.0f64; 10];
    for (cell, m) in turbulent
        .fixture
        .topology
        .cells
        .iter()
        .zip(&fields.eddy_viscosity_pa_s)
    {
        let slot = ((cell.centroid_m[2] / turbulent.length * 10.0) as usize).min(9);
        decay[slot] = decay[slot].max(*m / VISCOSITY);
    }
    let decay = decay.map(|v| format!("{v:.2e}"));
    eprintln!("laminar limit Re 40: max mu_t/mu per tenth of the pipe {decay:?}");
    eprintln!(
        "laminar limit Re 40: f laminar {f_laminar:.5}, turbulent {f_turbulent:.5} \
         ({:+.3} %), 64/Re {:.5}, downstream max mu_t/mu {:.2e}",
        100.0 * (f_turbulent / f_laminar - 1.0),
        64.0 / 40.0,
        downstream_eddy / VISCOSITY
    );
    assert!((f_turbulent / f_laminar - 1.0).abs() <= 0.01);
    assert!(downstream_eddy / VISCOSITY <= 0.01);
}

/// A small turbulent pipe converges to the acceptance tolerance with positive k and ω, a wall
/// distance field and a y⁺ report. Ignored until the coupled flow solve converges reliably at
/// Re above about 2 000 on graded pipe meshes: the laminar Re 2 000 pipe stalls in its first
/// coupled linear step (1 000 Krylov iterations) on 2026-12-17.
#[test]
#[ignore = "waits on coupled flow-solver robustness at Re > 2000; run by scripts/qualification/turbulence-validation.sh"]
fn small_turbulent_pipe_converges_with_positive_k_and_omega() {
    let mut pipe = pipe(10_000.0, 4, 0.2, 4.0, 2, Some(sst(0.05)));
    pipe.fixture.policy.physical_relative_tolerance = 1e-6;
    log_steps();
    let result = parallel(|| {
        CanonicalFluidProblem::prepare(pipe.fixture.input())
            .unwrap()
            .solve()
            .unwrap()
    });
    let fields = result.turbulence.unwrap();
    assert!(fields.kinetic_energy_m2_per_s2.iter().all(|k| *k > 0.0));
    assert!(fields.specific_dissipation_per_s.iter().all(|w| *w > 0.0));
    assert!(fields.residual_relative.iter().all(|r| *r <= 1e-6));
    let [low, high] = fields.wall_y_plus_range;
    assert!(low > 0.0 && high >= low);
    let mean_eddy =
        fields.eddy_viscosity_pa_s.iter().sum::<f64>() / fields.eddy_viscosity_pa_s.len() as f64;
    // Turbulent pipe flow at Re 10 000: the eddy viscosity is several times the molecular one.
    assert!(mean_eddy > VISCOSITY, "mean mu_t {mean_eddy}");
    // Laminar problems carry no turbulence fields.
    pipe.fixture.turbulence = None;
    let laminar = CanonicalFluidProblem::prepare(pipe.fixture.input())
        .unwrap()
        .solve()
        .unwrap();
    assert!(laminar.turbulence.is_none());
}

/// Diagnostic: one pipe solve configured from the environment (`PROBE_RE`, `PROBE_RINGS`,
/// `PROBE_WALL`, `PROBE_LENGTH`, `PROBE_LAYERS`, `PROBE_TURBULENT`, `TURBULENCE_DRIVER`), for
/// isolating flow-solver and closure behaviour on one mesh.
#[test]
#[ignore = "diagnostic; configured from the environment"]
fn probe_pipe() {
    let env = |name: &str, default: f64| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(default)
    };
    let re = env("PROBE_RE", 400.0);
    let rings = env("PROBE_RINGS", 4.0) as usize;
    let wall = env("PROBE_WALL", 0.2);
    let length = env("PROBE_LENGTH", 4.0);
    let layers = env("PROBE_LAYERS", 2.0) as usize;
    let turbulent = env("PROBE_TURBULENT", 0.0) > 0.0;
    let pipe = pipe(
        re,
        rings,
        wall,
        length,
        layers,
        turbulent.then(|| sst(0.05)),
    );
    eprintln!("probe cells {}", pipe.fixture.topology.cells.len());
    let (f, result) = friction_factor(&pipe);
    eprintln!(
        "probe Re {re}: f {f:.5} (64/Re {:.5}, Blasius {:.5}), outer {}",
        64.0 / re,
        blasius(re),
        result.outer_iterations
    );
}
