//! Radiation from the plate of a conjugate study against scalar surface balances solved by
//! bisection here, the conduction procedure on the same mesh and the retained energy balance.
use super::*;
use crate::{execution::ThermalWorkload, ComputeBackend, ThermalProcedureControl};

const SIGMA: f64 = 5.670_374_419e-8;
const EMISSIVITY: f64 = 0.8;
const SURROUNDINGS: f64 = 290.0;
const HOT: f64 = 700.0;
const AREA: f64 = 2.0 * 0.5;

fn radiate(case: &mut Case, name: &str, emissivity: f64) {
    let target = boundary(&case.mesh, name);
    case.model.boundaries.push(AnalysisBoundary {
        boundary_id: format!("radiation_{name}"),
        target,
        operator: BoundaryOperator::ThermalRadiation {
            ambient_temperature: PrescribedValue::Constant(Temperature::new(SURROUNDINGS)),
            emissivity: SurfaceEmissivity::new(emissivity),
        },
    });
}

fn convect(case: &mut Case, name: &str, coefficient: f64, ambient: f64) {
    let target = boundary(&case.mesh, name);
    case.model.boundaries.push(AnalysisBoundary {
        boundary_id: format!("convection_{name}"),
        target,
        operator: BoundaryOperator::ThermalConvection {
            ambient_temperature: PrescribedValue::Constant(Temperature::new(ambient)),
            coefficient: HeatTransferCoefficient::new(coefficient),
        },
    });
}

/// The unheated case: a coolant layer at rest above the plate, its lid held at `HOT`.
fn unheated(transfer: ThermalInterfaceTransfer) -> Case {
    let mut c = case([3, 10, 2], transfer);
    c.model.boundaries.clear();
    prescribe(&mut c, "channel_y_max", HOT);
    c
}

fn still(p: &Prepared) -> Vec<f64> {
    vec![0.0; p.topology.faces.len()]
}

/// The root of a decreasing `net` heat gain between two temperatures.
fn bisect(net: impl Fn(f64) -> f64) -> f64 {
    let (mut low, mut high) = (1.0, 2000.0);
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if net(middle) > 0.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    0.5 * (low + high)
}

fn radiated_flux(surface: f64) -> f64 {
    EMISSIVITY * SIGMA * (surface.powi(4) - SURROUNDINGS.powi(4))
}

fn close(actual: f64, expected: f64, relative: f64) {
    assert!(
        (actual - expected).abs() <= relative * expected.abs(),
        "{actual} vs {expected}"
    );
}

#[test]
fn radiating_plate_under_a_still_coolant_matches_the_surface_balance() {
    // Heat crosses the coolant, the wetted wall and the plate in series and leaves the plate's
    // lower face by radiation, alone and beside convection to air at another temperature.
    let resistance = 0.05;
    for transfer in [
        ThermalInterfaceTransfer::Perfect,
        ThermalInterfaceTransfer::Resistance(ThermalContactResistance::new(resistance)),
        ThermalInterfaceTransfer::Conductance(HeatTransferCoefficient::new(1.0 / resistance)),
    ] {
        let contact = match transfer {
            ThermalInterfaceTransfer::Perfect => 0.0,
            _ => resistance,
        };
        for coefficient in [0.0, 7.0] {
            let air = 310.0;
            let mut c = unheated(transfer.clone());
            radiate(&mut c, "plate_y_min", EMISSIVITY);
            if coefficient > 0.0 {
                convect(&mut c, "plate_y_min", coefficient, air);
            }
            let p = prepare(&c);
            let flux = still(&p);
            let problem = ConjugateHeatProblem::prepare(input(&c, &p, &flux)).unwrap();
            let result = problem.solve().unwrap();

            let series = (HEIGHT - PLATE) / K_FLUID + contact + PLATE / K_SOLID;
            let through = |surface: f64| (HOT - surface) / series;
            let convected = |surface: f64| coefficient * (surface - air);
            let surface = bisect(|ts| through(ts) - radiated_flux(ts) - convected(ts));
            let q = through(surface);
            for (node, t) in p.projection.nodes.iter().zip(&result.temperature_k) {
                let y = node.coordinates_m.canonical_value()[1];
                let expected = if y <= PLATE + 1e-12 {
                    surface + q * y / K_SOLID
                } else {
                    HOT - q * (HEIGHT - y) / K_FLUID
                };
                close(*t, expected, 1e-9);
            }
            for (_, t) in &result.interface_second_side_temperature_k {
                close(*t, HOT - q * (HEIGHT - PLATE) / K_FLUID, 1e-9);
            }
            let energy = &result.evidence.energy;
            close(
                energy.radiative_loss_w.unwrap(),
                radiated_flux(surface) * AREA,
                1e-8,
            );
            close(
                energy.radiative_loss_w.unwrap() + energy.convective_loss_w,
                -energy.prescribed_temperature_heat_w,
                1e-8,
            );
            assert!(energy.relative_imbalance < 1e-9, "{energy:?}");
            let [interface] = result.evidence.interfaces.as_slice() else {
                panic!("one declared interface");
            };
            close(interface.heat_into_first_side_w, q * AREA, 1e-8);
            let nonlinear = result.nonlinear.unwrap();
            assert!(nonlinear.iteration_count > 1 && nonlinear.satisfies(1e-10));

            problem.recover(&result).unwrap();
            let mut tampered = result.clone();
            tampered.evidence.energy.radiative_loss_w = None;
            assert!(problem.recover(&tampered).is_err());
            let mut tampered = result.clone();
            tampered.nonlinear = None;
            assert!(problem.recover(&tampered).is_err());
        }
    }
}

#[test]
fn a_face_touching_a_resistive_wall_radiates_at_the_plate_temperature() {
    // The plate conducts so well that it nearly holds one temperature, so its end face, which
    // shares an edge with the wetted wall, has a hand balance; the coolant side of that edge is
    // far hotter. The heat enters along the whole plate and leaves at one end, so the plate's
    // own temperature drop is known by hand and bounds the error of the hand balance.
    let conductance = 2.0;
    let conductivity = 2e4;
    let mut c = unheated(ThermalInterfaceTransfer::Conductance(
        HeatTransferCoefficient::new(conductance),
    ));
    c.model.materials[0]
        .thermal
        .as_mut()
        .unwrap()
        .conductivity_w_per_mk = runmat_types::physical::Quantity::new(conductivity);
    radiate(&mut c, "plate_x_max", EMISSIVITY);
    let p = prepare(&c);
    let flux = still(&p);
    let problem = ConjugateHeatProblem::prepare(input(&c, &p, &flux)).unwrap();
    let result = problem.solve().unwrap();
    let end = PLATE * 0.5;
    let length = AREA / 0.5;
    let series = (HEIGHT - PLATE) / K_FLUID + 1.0 / conductance;
    let plate = bisect(|t| (HOT - t) / series * AREA - radiated_flux(t) * end);
    let radiated = radiated_flux(plate) * end;
    let drop = radiated / conductivity * (length / (2.0 * end) + PLATE / AREA);
    assert!(drop < 1.0, "the plate drops {drop} K");
    close(
        result.evidence.energy.radiative_loss_w.unwrap(),
        radiated,
        drop / (HOT - plate),
    );
    for (node, t) in p.projection.nodes.iter().zip(&result.temperature_k) {
        if node.coordinates_m.canonical_value()[1] <= PLATE + 1e-12 {
            assert!((t - plate).abs() <= drop, "{t} vs {plate} within {drop}");
        }
    }
    for (_, coolant) in &result.interface_second_side_temperature_k {
        let jump = radiated / AREA / conductance;
        assert!(
            (coolant - plate - jump).abs() <= 2.0 * drop,
            "{coolant} vs {plate} + {jump} within {drop}"
        );
        assert!(jump > 50.0, "{jump}");
    }
}

#[test]
fn a_still_coolant_gives_the_conduction_procedure_temperatures() {
    // With no flow the conjugate equation is conduction through two bodies, which the thermal
    // procedure solves on the same mesh with its own assembly and Newton iteration.
    let mut c = unheated(ThermalInterfaceTransfer::Perfect);
    radiate(&mut c, "plate_y_min", EMISSIVITY);
    radiate(&mut c, "plate_x_max", 0.35);
    convect(&mut c, "plate_x_min", 12.0, 280.0);
    let p = prepare(&c);
    let flux = still(&p);
    let conjugate = ConjugateHeatProblem::prepare(input(&c, &p, &flux))
        .unwrap()
        .solve()
        .unwrap();

    let mut model = c.model.clone();
    model.cfd = None;
    model.interfaces.clear();
    model.materials[1].fluid = None;
    model.material_assignments[1].target =
        PropertyRegionTarget::solid(runmat_meshing_core::fixtures::fixture_region("channel"));
    model.sequence =
        AnalysisSequence::from_steps("conduction", vec![ProcedureStep::thermal_steady("heat")]);
    let conduction = ThermalWorkload {
        model,
        initial_fields: Vec::new(),
        step_id: ProcedureStepId("heat".into()),
        backend: ComputeBackend::Cpu,
        procedure: ThermalProcedureControl::Steady,
        residual_target: 1e-10,
    }
    .execute(&c.mesh)
    .unwrap();
    let reference = conduction.temperature_snapshots[0].as_host_f64().unwrap();
    assert_eq!(reference.len(), conjugate.temperature_k.len());
    for (a, b) in conjugate.temperature_k.iter().zip(reference) {
        close(*a, *b, 1e-8);
    }
    let balance = &conduction.energy_balances[0];
    let energy = &conjugate.evidence.energy;
    close(
        energy.radiative_loss_w.unwrap() + energy.convective_loss_w,
        balance.boundary_loss_w.canonical_value(),
        1e-7,
    );
}

#[test]
fn a_moving_coolant_balances_its_enthalpy_with_the_radiated_heat() {
    let mut c = case([8, 10, 2], ThermalInterfaceTransfer::Perfect);
    c.model.boundaries.clear();
    prescribe(&mut c, "channel_x_min", HOT);
    radiate(&mut c, "plate_y_min", EMISSIVITY);
    let p = prepare(&c);
    let flux = p
        .topology
        .faces
        .iter()
        .map(|f| 1e-4 * f.owner_area_vector_m2[0])
        .collect::<Vec<_>>();
    let problem = ConjugateHeatProblem::prepare(input(&c, &p, &flux)).unwrap();
    let result = problem.solve().unwrap();
    let energy = &result.evidence.energy;
    assert!(energy.relative_imbalance < 1e-8, "{energy:?}");
    let radiated = energy.radiative_loss_w.unwrap();
    assert!(radiated > 10.0, "{energy:?}");
    close(
        -energy.enthalpy_outflow_w - energy.prescribed_temperature_heat_w,
        radiated,
        1e-6,
    );
    problem.recover(&result).unwrap();
}

#[test]
fn a_radiating_plate_cools_by_the_backward_euler_hand_step() {
    // A one-temperature plate all but cut off from its coolant loses rho c V (T0 - T1) / dt by
    // radiation at the arriving temperature T1, a scalar equation per step.
    let mut c = unheated(ThermalInterfaceTransfer::Conductance(
        HeatTransferCoefficient::new(1e-9),
    ));
    c.model.constraints.clear();
    c.model.materials[0]
        .thermal
        .as_mut()
        .unwrap()
        .conductivity_w_per_mk = runmat_types::physical::Quantity::new(1e6);
    radiate(&mut c, "plate_y_min", EMISSIVITY);
    let p = prepare(&c);
    let flux = still(&p);
    let problem = ConjugateHeatProblem::prepare(input(&c, &p, &flux)).unwrap();
    let mut state = problem.uniform_state(HOT);
    let capacity = 2700.0 * 900.0 * PLATE * AREA;
    let dt = 5000.0;
    let mut plate = HOT;
    for _ in 0..4 {
        let next = problem.step_backward_euler(&state, dt).unwrap();
        let arrived = bisect(|t| capacity * (plate - t) / dt - radiated_flux(t) * AREA);
        for (node, t) in p.projection.nodes.iter().zip(&next.temperature_k) {
            if node.coordinates_m.canonical_value()[1] <= PLATE + 1e-12 {
                close(*t, arrived, 1e-5);
            }
        }
        let energy = &next.evidence.energy;
        close(
            energy.radiative_loss_w.unwrap(),
            radiated_flux(arrived) * AREA,
            4e-5,
        );
        close(
            -energy.stored_heat_rate_w,
            energy.radiative_loss_w.unwrap(),
            1e-7,
        );
        assert!(energy.relative_imbalance < 1e-8, "{energy:?}");
        problem.recover_step(&state, &next, dt).unwrap();
        state = next;
        plate = arrived;
    }
    assert!(plate < HOT - 50.0);
}

#[test]
fn equilibrium_with_the_surroundings_exchanges_nothing() {
    let mut c = unheated(ThermalInterfaceTransfer::Perfect);
    c.model.constraints.clear();
    prescribe(&mut c, "channel_y_max", SURROUNDINGS);
    radiate(&mut c, "plate_y_min", EMISSIVITY);
    convect(&mut c, "plate_y_min", 7.0, SURROUNDINGS);
    let p = prepare(&c);
    let flux = still(&p);
    let result = ConjugateHeatProblem::prepare(input(&c, &p, &flux))
        .unwrap()
        .solve()
        .unwrap();
    for t in &result.temperature_k {
        close(*t, SURROUNDINGS, 1e-10);
    }
    assert!(result.evidence.energy.radiative_loss_w.unwrap().abs() < 1e-6);
}

#[test]
fn radiation_from_the_fluid_or_the_wetted_wall_is_refused() {
    for (face, sentence) in [
        (
            "channel_x_max",
            "Radiation load `radiation_channel_x_max` acts on a face of the fluid.",
        ),
        ("interface_channel_plate", "selects an interface face"),
    ] {
        let mut c = unheated(ThermalInterfaceTransfer::Perfect);
        radiate(&mut c, face, EMISSIVITY);
        let p = prepare(&c);
        let flux = still(&p);
        let Err(error) = ConjugateHeatProblem::prepare(input(&c, &p, &flux)) else {
            panic!("{face} must be refused");
        };
        assert!(error.to_string().contains(sentence), "{error}");
    }
}

/// A retained result as 0.7.8 wrote it, before radiation had an entry.
#[test]
fn results_without_a_radiation_entry_still_open_and_keep_their_form() {
    let old = r#"{"temperature_k":[300.0,301.5],"interface_second_side_temperature_k":[],"linear_iterations":1,"evidence":{"algebraic_relative_residual":1e-12,"interfaces":[{"interface_id":"wetted_wall","face_count":2,"area_m2":1.0,"heat_into_second_side_w":5.0,"heat_into_first_side_w":-5.0,"relative_imbalance":0.0,"maximum_temperature_jump_k":0.0,"law_relative_residual":0.0}],"energy":{"applied_heat_w":5.0,"convective_loss_w":1.0,"enthalpy_outflow_w":4.0,"prescribed_temperature_heat_w":0.0,"stored_heat_rate_w":0.0,"relative_imbalance":0.0}}}"#;
    let opened: ConjugateHeatResult = serde_json::from_str(old).unwrap();
    assert_eq!(opened.evidence.energy.radiative_loss_w, None);
    assert_eq!(opened.nonlinear, None);
    assert_eq!(serde_json::to_string(&opened).unwrap(), old);
}

#[test]
fn a_uniform_state_that_radiates_to_colder_surroundings_is_refused() {
    let mut c = unheated(ThermalInterfaceTransfer::Perfect);
    radiate(&mut c, "plate_y_min", EMISSIVITY);
    let p = prepare(&c);
    let flux = still(&p);
    let problem = ConjugateHeatProblem::prepare(input(&c, &p, &flux)).unwrap();
    let uniform = vec![HOT; problem.degrees_of_freedom()];
    let evidence = evidence::evaluate(&problem.input, &problem.system, &uniform, None).unwrap();
    assert!(!evidence.accepted(problem.input.policy.linear_relative_tolerance));
}
