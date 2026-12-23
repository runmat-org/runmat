//! Drop and impact solver against closed-form and published solutions. Run in release:
//! `cargo test --release -p runmat-analysis-fea --test impact_verification -- --nocapture`.
#[path = "impact_verification/mesh.rs"]
mod mesh;

use mesh::{assembly, Mesh};
use runmat_analysis_fea::physics::structural::impact::material::{
    FlowLaw, Hardening, ImpactMaterial, RateLaw,
};
use runmat_analysis_fea::physics::structural::impact::*;

#[derive(Default)]
struct Recorder(Vec<ImpactSnapshot>);

impl ImpactObserver for Recorder {
    fn snapshot(&mut self, snapshot: ImpactSnapshot) {
        self.0.push(snapshot);
    }
}

fn run(model: &ImpactModel, end_time: f64, outputs: usize) -> (ImpactSummary, Vec<ImpactSnapshot>) {
    let threads = std::env::var("THREADS")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));
    // The pool may first wait for other tests, so the clock starts inside it.
    let (summary, recorder, seconds) = runmat_cpu_execution::with_cpu_pool(threads, || {
        let started = std::time::Instant::now();
        let mut recorder = Recorder::default();
        let controls = ImpactControls {
            end_time,
            output_intervals: outputs,
            added_mass_limit: 0.0,
        };
        let summary = solve(model, &controls, &mut recorder).expect("impact solve");
        (summary, recorder.0, started.elapsed().as_secs_f64())
    })
    .unwrap();
    println!(
        "  {} elements, {} steps of {:.2e} s, {:.1} s on {threads} threads, energy error {:.2} %",
        model.elements.len(),
        summary.steps,
        summary.first_step,
        seconds,
        100.0 * summary.energy_error
    );
    (summary, recorder)
}

fn model(mesh: Mesh, material: ImpactMaterial, velocity: [f64; 3]) -> ImpactModel {
    ImpactModel {
        initial_velocity: vec![velocity; mesh.x.len()],
        element_material: vec![0; mesh.quadratic.len()],
        element_body: vec![0; mesh.quadratic.len()],
        coordinates: mesh.x,
        elements: ImpactElements::Quadratic(mesh.quadratic),
        materials: vec![material],
        body_count: 1,
        gravity: [0.0; 3],
        floor: None,
        exterior: mesh.faces,
        interfaces: Vec::new(),
        bonded: Vec::new(),
        held: Vec::new(),
    }
}

fn floor(friction: f64) -> Option<RigidFloor> {
    Some(RigidFloor {
        normal: [0.0, 0.0, 1.0],
        offset: 0.0,
        friction,
    })
}

/// Compares a value with its reference, prints both and fails outside the tolerance.
fn check(name: &str, value: f64, reference: f64, tolerance: f64) {
    let error = (value - reference) / reference;
    println!(
        "  {name}: {value:.5e}, reference {reference:.5e}, {:+.2} %",
        100.0 * error
    );
    assert!(
        error.abs() <= tolerance,
        "{name}: {value:e} against {reference:e}, limit {tolerance}"
    );
}

/// Holds the nodes on the planes x = 0 and y = 0 in their normal directions.
fn quarter_symmetry(x: &[[f64; 3]]) -> Vec<HeldNode> {
    x.iter()
        .enumerate()
        .filter(|(_, x)| x[0].abs() < 1e-12 || x[1].abs() < 1e-12)
        .map(|(node, x)| HeldNode {
            node: node as u32,
            axes: [x[0].abs() < 1e-12, x[1].abs() < 1e-12, false],
        })
        .collect()
}

fn graded(first: f64, length: f64, cells: usize) -> Vec<f64> {
    // Geometric spacing that starts at `first` and covers `length`.
    let sum = |r: f64| (0..cells).map(|i| first * r.powi(i as i32)).sum::<f64>();
    let (mut low, mut high) = (1.0, 10.0);
    for _ in 0..100 {
        let r = 0.5 * (low + high);
        if sum(r) < length {
            low = r;
        } else {
            high = r;
        }
    }
    let mut out = vec![0.0];
    for i in 0..cells {
        out.push(out[i] + first * low.powi(i as i32));
    }
    *out.last_mut().unwrap() = length;
    out
}

/// One-dimensional wave theory: wall stress rho c v, contact time 2 L / c, rebound at the
/// impact speed (Johnson, *Impact Strength of Materials*, 1972; Graff, *Wave Motion in Elastic
/// Solids*, 1975, section 2.4).
// witness: FEA-IMPACT-DYNAMICS-001/references @ structural_impact/tet10/numerical_kernel; coverage: partial;
//   check: impact-elastic-bar; boundary: One-dimensional elastic waves in one bar; no plastic
//   flow.
#[test]
fn elastic_bar_on_a_rigid_wall_follows_wave_theory() {
    let (youngs, density, speed) = (200e9, 7800.0, 5.0);
    let (side, length) = (4e-3, 100e-3);
    let c = f64::sqrt(youngs / density);
    let contact = 2.0 * length / c;
    let plateau = density * c * speed * side * side;
    let mesh = Mesh::block([side, side, length], [2, 2, 50]);
    let mut model = model(
        mesh,
        ImpactMaterial::elastic(density, youngs, 0.0),
        [0.0, 0.0, -speed],
    );
    model.floor = floor(0.0);
    let (summary, out) = run(&model, 1.5 * contact, 300);
    let force: Vec<(f64, f64)> = out
        .iter()
        .map(|s| (s.time, s.history.floor_force[2]))
        .collect();
    let steady: Vec<f64> = force
        .iter()
        .filter(|(t, _)| *t > 0.2 * contact && *t < 0.8 * contact)
        .map(|p| p.1)
        .collect();
    check(
        "wall force (N)",
        steady.iter().sum::<f64>() / steady.len() as f64,
        plateau,
        0.01,
    );
    let last = force.iter().rposition(|(_, f)| *f > 0.5 * plateau).unwrap();
    check("contact time (s)", force[last].0, contact, 0.02);
    let mass = summary.total_mass;
    check(
        "rebound speed (m/s)",
        out.last().unwrap().history.momentum[2] / mass,
        speed,
        0.02,
    );
    assert!(summary.energy_error < 0.01);
}

/// Two equal bars: the struck bar leaves with the speed of the striker, which stops.
// witness: FEA-IMPACT-DYNAMICS-001/references @ structural_impact/tet10/numerical_kernel; coverage: partial;
//   check: impact-two-bars; boundary: Contact between two deformable bodies with matching end
//   faces.
#[test]
fn equal_elastic_bars_exchange_velocities() {
    let (youngs, density, speed) = (200e9, 7800.0, 5.0);
    let (side, length) = (4e-3, 100e-3);
    let c = f64::sqrt(youngs / density);
    let contact = 2.0 * length / c;
    // Different meshes, so the faces do not match node for node.
    let (mesh, body, sides) = assembly(vec![
        Mesh::block([side, side, length], [2, 2, 50]),
        Mesh::block([side, side, length], [3, 3, 50]).moved([0.0, 0.0, length]),
    ]);
    let mut model = model(
        mesh,
        ImpactMaterial::elastic(density, youngs, 0.0),
        [0.0; 3],
    );
    for (element, body) in body.iter().enumerate() {
        if let ImpactElements::Quadratic(list) = &model.elements {
            for node in list[element] {
                model.initial_velocity[node as usize] = [0.0, 0.0, -speed * f64::from(*body)];
            }
        }
    }
    model.element_body = body;
    model.body_count = 2;
    let near = |faces: &[SurfaceFace]| {
        faces
            .iter()
            .filter(|f| {
                f.nodes
                    .iter()
                    .all(|&n| (model.coordinates[n as usize][2] - length).abs() < 1e-9)
            })
            .cloned()
            .collect::<Vec<_>>()
    };
    model.interfaces = vec![ImpactInterface {
        name: "ends".into(),
        law: InterfaceLaw::Contact { friction: 0.0 },
        primary: near(&sides[0]),
        secondary: near(&sides[1]),
    }];
    let (summary, out) = run(&model, 1.5 * contact, 300);
    let half = 0.5 * density * c * speed * side * side;
    let steady: Vec<f64> = out
        .iter()
        .filter(|s| s.time > 0.2 * contact && s.time < 0.8 * contact)
        .map(|s| -s.history.interface_force[0][2])
        .collect();
    check(
        "contact force (N)",
        steady.iter().sum::<f64>() / steady.len() as f64,
        half,
        0.01,
    );
    let mut speeds = [0.0; 2];
    for s in &out {
        let bodies = s.history.body_force.iter().zip(&summary.body_mass);
        for (speed, (force, mass)) in speeds.iter_mut().zip(bodies) {
            *speed += force[2] * out[1].time / mass;
        }
    }
    check("struck bar speed (m/s)", -speeds[0], speed, 0.02);
    check("striker speed change (m/s)", speeds[1], speed, 0.02);
    let start = -speed * summary.body_mass[1];
    check(
        "total momentum (kg m/s)",
        out.last().unwrap().history.momentum[2],
        start,
        1e-9,
    );
    assert!(summary.energy_error < 0.01);
}

/// Hertz's quasi-static impact of a sphere on a rigid plane (Johnson, *Contact Mechanics*,
/// 1985, section 11.4): peak force and contact time.
// witness: FEA-IMPACT-DYNAMICS-001/references @ structural_impact/tet10/numerical_kernel; coverage: partial;
//   check: impact-hertz-sphere; boundary: Frictionless elastic contact at 1 m/s, where the
//   contact radius is 4 % of the ball radius.
#[test]
#[cfg_attr(debug_assertions, ignore = "takes minutes; run in release")]
fn sphere_impact_follows_hertz() {
    let (youngs, poisson, density) = (200e9, 0.3, 7800.0);
    let radius: f64 = 10e-3;
    // Slow enough that the contact radius is 4 % of the ball radius: Hertz takes the ball
    // for a half-space. At 8.5 m/s it is 10 % and the force is 4.4 % above Hertz on
    // every mesh.
    let speed = 1.0;
    // A cube of equal cells, rounded to the unit ball, then moved by the conformal map of the
    // ball onto itself that shrinks the cells near the contact point nine times.
    let cells = 8;
    let line = |from: i32| -> Vec<f64> {
        (from..=cells)
            .map(|i| f64::from(i) / f64::from(cells))
            .collect()
    };
    let shift: f64 = 0.8;
    let (positive, vertical) = (line(0), line(-cells));
    let ball = |p: [f64; 3]| {
        let size = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let cube = p[0].abs().max(p[1].abs()).max(p[2].abs());
        let t = cube * cube;
        let scale = (1.0 - t) * 0.65 + if size > 0.0 { t * cube / size } else { 0.0 };
        let x = p.map(|value| value * scale);
        let from = [x[0], x[1], x[2] - shift];
        let square = |v: [f64; 3]| v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        let below = 1.0 - 2.0 * shift * x[2] + shift * shift * square(x);
        let map = |i: usize| (1.0 - shift * shift) * from[i] / below;
        [
            map(0) * radius,
            map(1) * radius,
            (map(2) - square(from) * shift / below + 1.0) * radius,
        ]
    };
    let mesh = Mesh::grid([&positive, &positive, &vertical], ball, |a, b, m| {
        let r = |p: [f64; 3]| (p[0] * p[0] + p[1] * p[1] + (p[2] - radius).powi(2)).sqrt();
        if (r(a) - radius).abs() < 1e-9 && (r(b) - radius).abs() < 1e-9 {
            let s = radius / r(m);
            [m[0] * s, m[1] * s, radius + (m[2] - radius) * s]
        } else {
            m
        }
    });
    let held = quarter_symmetry(&mesh.x);
    let mut model = model(
        mesh,
        ImpactMaterial::elastic(density, youngs, poisson),
        [0.0, 0.0, -speed],
    );
    model.floor = floor(0.0);
    model.held = held;
    let modulus = youngs / (1.0 - poisson * poisson);
    let mass = 4.0 / 3.0 * std::f64::consts::PI * radius.powi(3) * density;
    let depth = (15.0 * mass * speed * speed / (16.0 * radius.sqrt() * modulus)).powf(0.4);
    let peak = 4.0 / 3.0 * modulus * radius.sqrt() * depth.powf(1.5);
    let contact = 2.9432 * depth / speed;
    let (summary, out) = run(&model, 1.3 * contact, 130);
    check("mass (kg)", 4.0 * summary.total_mass, mass, 0.002);
    let force: Vec<f64> = out.iter().map(|s| 4.0 * s.history.floor_force[2]).collect();
    check(
        "peak force (N)",
        force.iter().copied().fold(0.0, f64::max),
        peak,
        0.03,
    );
    let last = force.iter().rposition(|f| *f > 0.002 * peak).unwrap();
    check("contact time (s)", out[last].time, contact, 0.03);
    assert!(summary.energy_error < 0.01);
}

#[derive(Clone, Copy, PartialEq)]
enum Wall {
    /// The struck face stays on the wall and slides along it, as the published solutions take it.
    Held,
    /// The wall only pushes, so the rim of the mushroom may lift off.
    Contact,
}

/// Final length and largest radius of the copper Taylor bar.
fn taylor_bar(linear: bool, cells: [usize; 2], wall: Wall) -> (f64, f64) {
    let (radius, length) = (3.2e-3, 32.4e-3);
    let across: Vec<f64> = (0..=cells[0]).map(|i| i as f64 / cells[0] as f64).collect();
    let along = graded(0.5 * length / cells[1] as f64, length, cells[1]);
    let disc = |p: [f64; 3]| {
        let (size, square) = (p[0].hypot(p[1]), p[0].max(p[1]));
        let scale = if size > 0.0 {
            let t = square * square;
            (1.0 - t) * 0.8 + t * square / size
        } else {
            0.8
        };
        [p[0] * scale * radius, p[1] * scale * radius, p[2]]
    };
    let mesh = Mesh::grid([&across, &across, &along], disc, |a, b, m| {
        if (a[0].hypot(a[1]) - radius).abs() < 1e-9 && (b[0].hypot(b[1]) - radius).abs() < 1e-9 {
            let s = radius / m[0].hypot(m[1]);
            [m[0] * s, m[1] * s, m[2]]
        } else {
            m
        }
    });
    let mut held = quarter_symmetry(&mesh.x);
    let base: Vec<u32> = (0..mesh.x.len() as u32)
        .filter(|&node| mesh.x[node as usize][2].abs() < 1e-12)
        .collect();
    let mut material = ImpactMaterial::elastic(8930.0, 117e9, 0.35);
    material.flow = Some(FlowLaw {
        hardening: Hardening::Linear {
            yield_stress: 400e6,
            modulus: 100e6,
        },
        rate: RateLaw::Independent,
        thermal: None,
    });
    let split = linear.then(|| mesh.linear());
    let mut model = model(mesh, material, [0.0, 0.0, -227.0]);
    if let Some((elements, faces)) = split {
        model.element_material = vec![0; elements.len()];
        model.element_body = vec![0; elements.len()];
        model.elements = elements;
        model.exterior = faces;
    }
    match wall {
        Wall::Contact => model.floor = floor(0.0),
        Wall::Held => {
            for &node in &base {
                model.initial_velocity[node as usize] = [0.0; 3];
                match held.iter_mut().find(|held| held.node == node) {
                    Some(held) => held.axes[2] = true,
                    None => held.push(HeldNode {
                        node,
                        axes: [false, false, true],
                    }),
                }
            }
        }
    }
    model.held = held;
    let (summary, out) = run(&model, 80e-6, 40);
    assert!(
        summary.energy_error < 0.02,
        "energy {}",
        summary.energy_error
    );
    let last = out.last().unwrap();
    let moved = |node: usize| -> [f64; 3] {
        std::array::from_fn(|a| model.coordinates[node][a] + last.displacement[node][a])
    };
    let count = model.coordinates.len();
    let top = (0..count).map(|n| moved(n)[2]).fold(0.0, f64::max);
    let bottom = (0..count)
        .map(|n| moved(n)[2])
        .fold(f64::INFINITY, f64::min);
    let wide = (0..count)
        .map(|n| moved(n)[0].hypot(moved(n)[1]))
        .fold(0.0, f64::max);
    let strain = last.plastic_strain.iter().copied().fold(0.0, f64::max);
    println!("  greatest plastic strain (element mean): {strain:.3}");
    (top - bottom, wide)
}

/// Copper Taylor bar, 227 m/s, 80 us, struck face held on the wall. Published solutions of the
/// same bar and material: length 21.5 mm and radius 7.24 mm (AIP Advances 11, 125024, 2021);
/// others span lengths of 21.15 to 21.5 mm and radii of 6.98 to 7.24 mm, among them the
/// 7.13 mm taken here (cited in Proc. R. Soc. A 476, 20200045, 2020).
// witness: FEA-IMPACT-DYNAMICS-001/references @ structural_impact/tet10/numerical_kernel; coverage: partial;
//   check: impact-taylor-bar; boundary: Linear hardening with the struck face held on the
//   wall, as in the published solutions.
#[test]
#[cfg_attr(debug_assertions, ignore = "takes minutes; run in release")]
fn copper_taylor_bar_matches_published_shape() {
    let (length, radius) = taylor_bar(false, [3, 18], Wall::Held);
    check("final length (m)", length, 21.5e-3, 0.015);
    check("mushroom radius (m)", radius, 7.13e-3, 0.03);
}

/// The linear element with nodal volumes must not lock.
// witness: FEA-IMPACT-DYNAMICS-001/references @ structural_impact/tet4/numerical_kernel; coverage: partial;
//   check: impact-taylor-bar; boundary: The same bar with linear elements.
#[test]
#[cfg_attr(debug_assertions, ignore = "takes minutes; run in release")]
fn linear_elements_do_not_lock_in_the_taylor_bar() {
    let (length, radius) = taylor_bar(true, [3, 18], Wall::Held);
    check("final length (m)", length, 21.5e-3, 0.015);
    check("mushroom radius (m)", radius, 7.13e-3, 0.03);
}

/// On a wall that only pushes, the rim lifts off and the mushroom ends 2 to 3 % wider. An
/// axisymmetric solution with four-node cells and a rate-form stress update shows the same: with
/// 16 by 100 cells, 21.48 mm and 7.34 mm on this wall against 21.43 mm and 7.19 mm held.
#[test]
#[cfg_attr(debug_assertions, ignore = "takes minutes; run in release")]
fn copper_taylor_bar_lifts_its_rim_off_a_contact_wall() {
    let (length, radius) = taylor_bar(false, [3, 18], Wall::Contact);
    check("final length (m)", length, 21.48e-3, 0.015);
    check("mushroom radius (m)", radius, 7.34e-3, 0.03);
}

/// A block sliding on the floor under gravity: it slows at `mu g` and friction takes up the
/// lost energy.
// witness: FEA-IMPACT-DYNAMICS-001/references @ structural_impact/tet10/numerical_kernel; coverage: partial;
//   check: impact-friction; boundary: Steady sliding on the floor; stick is not covered.
#[test]
fn friction_slows_a_sliding_block() {
    let mesh = Mesh::block([10e-3, 10e-3, 2e-3], [5, 5, 1]);
    let mut material = ImpactMaterial::elastic(2700.0, 1e9, 0.3);
    material.mass_damping = 0.0;
    let gravity = 1000.0;
    let mut model = model(mesh, material, [2.0, 0.0, 0.0]);
    model.floor = floor(0.3);
    model.gravity = [0.0, 0.0, -gravity];
    let time = 3e-3;
    let (summary, out) = run(&model, time, 30);
    let last = &out.last().unwrap().history;
    let normal: f64 = out.iter().map(|s| s.history.floor_force[2]).sum::<f64>() * time / 30.0;
    let slowed = 2.0 - last.momentum[0] / summary.total_mass;
    check(
        "speed lost (m/s)",
        slowed,
        0.3 * normal / summary.total_mass,
        0.01,
    );
    check(
        "friction work (J)",
        last.energy.friction,
        0.5 * summary.total_mass * (4.0 - (2.0 - slowed).powi(2)),
        0.02,
    );
    assert!(summary.energy_error < 0.01);
}

/// Corner drop with friction and plastic flow: impulse equals momentum change, and the energy
/// terms, each computed on its own, balance.
// witness: FEA-IMPACT-DYNAMICS-001/balance @ structural_impact/tet10/numerical_kernel; coverage: partial;
//   check: impact-balance; boundary: One corner drop with friction, plastic flow and gravity.
#[test]
fn corner_drop_balances_energy_and_momentum() {
    let mesh = Mesh::block([12e-3, 8e-3, 3e-3], [9, 6, 3]);
    let mut material = ImpactMaterial::elastic(2700.0, 70e9, 0.33);
    material.flow = Some(FlowLaw {
        hardening: Hardening::Linear {
            yield_stress: 280e6,
            modulus: 700e6,
        },
        rate: RateLaw::CowperSymonds {
            reference: 6500.0,
            exponent: 4.0,
        },
        thermal: None,
    });
    let down = [0.6, 0.48, 0.64];
    let speed = 20.0;
    let mut model = model(mesh, material, down.map(|d| -d * speed));
    model.floor = Some(RigidFloor {
        normal: down,
        offset: 0.0,
        friction: 0.3,
    });
    model.gravity = down.map(|d| -9.80665 * d);
    let (summary, out) = run(&model, 60e-6, 60);
    let dt = 1e-6;
    let mut impulse = [0.0; 3];
    for s in &out[1..] {
        for (sum, force) in impulse.iter_mut().zip(s.history.floor_force) {
            *sum += force * dt;
        }
    }
    let last = &out.last().unwrap().history;
    for axis in 0..3 {
        let change = last.momentum[axis] - out[0].history.momentum[axis];
        let weight = -9.80665 * down[axis] * summary.total_mass * 60e-6;
        check("impulse (N s)", impulse[axis] + weight, change, 1e-9);
    }
    println!("  {:?}", last.energy);
    assert!(last.energy.plastic > 0.05 * out[0].history.energy.kinetic);
    assert!(summary.energy_error < 0.01, "{}", summary.energy_error);
}

/// Results must not depend on how many threads ran the solver.
// witness: FEA-IMPACT-DYNAMICS-001/thread_invariance @ structural_impact/tet10/parallel_cpu; coverage: complete;
//   boundary: One and seven threads give identical numbers.
#[test]
fn thread_count_does_not_change_results() {
    let mesh = Mesh::block([4e-3, 4e-3, 10e-3], [3, 3, 8]);
    let mut model = model(
        mesh,
        ImpactMaterial::elastic(2700.0, 70e9, 0.33),
        [0.0, 0.0, -5.0],
    );
    model.floor = floor(0.2);
    let solve_on = |threads| {
        runmat_cpu_execution::with_cpu_pool(threads, || {
            let mut out = Recorder::default();
            let controls = ImpactControls {
                end_time: 5e-6,
                output_intervals: 2,
                added_mass_limit: 0.02,
            };
            let summary = solve(&model, &controls, &mut out).unwrap();
            assert!(summary.added_mass <= 0.0200001 * summary.total_mass);
            out.0
        })
        .unwrap()
    };
    assert_eq!(solve_on(1), solve_on(7));
}

// witness: FEA-IMPACT-DYNAMICS-001/balance @ structural_impact/tet10/numerical_kernel; coverage: partial;
//   boundary: Two elastic blocks that touch, one smaller than the other, with aligned and with
//   shifted meshes, at rest relative to each other. Contact adds no energy and no force.
#[test]
fn parts_that_rest_on_each_other_stay_at_rest() {
    for shift in [[30e-3, 7e-3, 4e-3], [31.3e-3, 8.1e-3, 4e-3]] {
        let (mesh, body, _) = assembly(vec![
            Mesh::block([150e-3, 72e-3, 4e-3], [30, 14, 1]),
            Mesh::block([90e-3, 58e-3, 4e-3], [18, 11, 1]).moved(shift),
        ]);
        let material = ImpactMaterial::elastic(2700.0, 70e9, 0.33);
        let mut model = model(mesh, material, [-2.6, 0.0, -3.5]);
        model.element_body = body;
        model.body_count = 2;
        model.interfaces = vec![ImpactInterface {
            name: "parts".into(),
            law: InterfaceLaw::Contact { friction: 0.2 },
            primary: model.exterior.clone(),
            secondary: Vec::new(),
        }];
        let (summary, out) = run(&model, 20e-6, 4);
        assert!(summary.energy_error < 1e-9, "{}", summary.energy_error);
        let last = out.last().unwrap().history.energy;
        assert!(last.elastic + last.contact + last.friction < 1e-9 * last.kinetic);
    }
}

// witness: FEA-IMPACT-DYNAMICS-001/balance @ structural_impact/tet10/numerical_kernel; coverage: partial;
//   boundary: A block thrown at another block: contact between all bodies stops it, unless the
//   two are listed as joined. Being joined to a third body changes nothing.
#[test]
fn only_directly_joined_parts_pass_through_each_other() {
    for (bonded, meets) in [(vec![[0, 2], [2, 1]], true), (vec![[0, 1]], false)] {
        let (mesh, body, _) = assembly(vec![
            Mesh::block([20e-3, 20e-3, 5e-3], [4, 4, 1]),
            Mesh::block([12e-3, 12e-3, 5e-3], [3, 3, 1]).moved([4e-3, 4e-3, 5.05e-3]),
            Mesh::block([5e-3, 5e-3, 5e-3], [1, 1, 1]).moved([0.0, 0.0, 50e-3]),
        ]);
        let material = ImpactMaterial::elastic(2700.0, 70e9, 0.33);
        let mut model = model(mesh, material, [0.0; 3]);
        if let ImpactElements::Quadratic(list) = &model.elements {
            for (element, _) in body.iter().enumerate().filter(|(_, body)| **body == 1) {
                for node in list[element] {
                    model.initial_velocity[node as usize] = [0.0, 0.0, -5.0];
                }
            }
        }
        model.element_body = body;
        model.body_count = 3;
        model.interfaces = vec![ImpactInterface {
            name: "parts".into(),
            law: InterfaceLaw::Contact { friction: 0.0 },
            primary: model.exterior.clone(),
            secondary: Vec::new(),
        }];
        model.bonded = bonded;
        let (_, out) = run(&model, 20e-6, 20);
        let peak = out
            .iter()
            .map(|s| s.history.body_force[0][2].abs())
            .fold(0.0, f64::max);
        assert_eq!(peak > 100.0, meets, "force on the struck block: {peak} N");
    }
}

/// Speed on an assembly of a phone's size. Run by name with `--ignored`; it checks nothing.
#[test]
#[ignore = "timing only"]
fn phone_sized_assembly_speed() {
    let (mesh, body, sides) = assembly(vec![
        Mesh::block([150e-3, 72e-3, 4e-3], [60, 29, 2]),
        Mesh::block([90e-3, 58e-3, 4e-3], [36, 23, 2]).moved([30e-3, 7e-3, 4e-3]),
        Mesh::block([150e-3, 72e-3, 3e-3], [60, 29, 1]).moved([0.0, 0.0, 8e-3]),
    ]);
    let mut material = ImpactMaterial::elastic(2700.0, 70e9, 0.33);
    material.flow = Some(FlowLaw {
        hardening: Hardening::Linear {
            yield_stress: 280e6,
            modulus: 700e6,
        },
        rate: RateLaw::Independent,
        thermal: None,
    });
    let down = [0.6, 0.0, 0.8];
    let mut model = model(mesh, material, down.map(|d| -4.4 * d));
    model.element_body = body;
    model.body_count = 3;
    model.floor = Some(RigidFloor {
        normal: down,
        offset: 0.0,
        friction: 0.3,
    });
    let at = |faces: &[SurfaceFace], height: f64| {
        faces
            .iter()
            .filter(|face| {
                face.nodes
                    .iter()
                    .all(|&n| (model.coordinates[n as usize][2] - height).abs() < 1e-9)
            })
            .cloned()
            .collect::<Vec<_>>()
    };
    let tie = |name: &str, lower: usize, height: f64| ImpactInterface {
        name: name.into(),
        law: InterfaceLaw::Tied { reach: None },
        primary: at(&sides[lower], height),
        secondary: at(&sides[lower + 1], height),
    };
    let ties = [tie("lower", 0, 4e-3), tie("upper", 1, 8e-3)];
    // Contact covers the faces that are not bonded, as in a study.
    let bonded: std::collections::HashSet<&[u32]> = ties
        .iter()
        .flat_map(|tie| tie.primary.iter().chain(&tie.secondary))
        .map(|face| face.nodes.as_slice())
        .collect();
    let free = model
        .exterior
        .iter()
        .filter(|face| !bonded.contains(face.nodes.as_slice()))
        .cloned()
        .collect();
    let contact = ImpactInterface {
        name: "parts".into(),
        law: InterfaceLaw::Contact { friction: 0.2 },
        primary: free,
        secondary: Vec::new(),
    };
    model.interfaces = ties.into_iter().chain([contact]).collect();
    model.bonded = vec![[0, 1], [1, 2]];
    run(&model, 100e-6, 1);
}
