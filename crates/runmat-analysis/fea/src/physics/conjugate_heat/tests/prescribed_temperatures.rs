//! Studies driven by prescribed temperatures, with no other load or a very small one: hand series
//! conduction, the conduction procedure on the same mesh, and temperatures that must be refused.
use super::*;
use crate::{execution::ThermalWorkload, ComputeBackend, ThermalProcedureControl};

const COLD: f64 = 300.0;

/// Temperatures held on two faces and no load.
fn held(faces: [(&str, f64); 2]) -> Case {
    let mut c = case([3, 5, 2], ThermalInterfaceTransfer::Perfect);
    c.model.boundaries.clear();
    for (name, value) in faces {
        prescribe(&mut c, name, value);
    }
    c
}

/// The coolant's top at `COLD` and the plate's underside `difference` hotter.
fn layered(difference: f64) -> Case {
    held([("channel_y_max", COLD), ("plate_y_min", COLD + difference)])
}

fn flow(p: &Prepared, speed: f64) -> Vec<f64> {
    p.topology
        .faces
        .iter()
        .map(|f| speed * f.owner_area_vector_m2[0])
        .collect()
}

fn limit(problem: &ConjugateHeatProblem<'_>) -> f64 {
    problem.input.policy.linear_relative_tolerance
}

/// Heat crosses the plate and the resting coolant in series.
fn assert_series(p: &Prepared, temperature_k: &[f64], difference: f64, tolerance_k: f64) {
    let q = difference / (PLATE / K_SOLID + (HEIGHT - PLATE) / K_FLUID);
    for (node, t) in p.projection.nodes.iter().zip(temperature_k) {
        let y = node.coordinates_m.canonical_value()[1];
        let hand = if y <= PLATE + 1e-12 {
            COLD + difference - q * y / K_SOLID
        } else {
            COLD + q * (HEIGHT - y) / K_FLUID
        };
        assert!((t - hand).abs() <= tolerance_k, "{t} vs {hand}");
    }
}

/// Every free temperature in turn, wrong by a hundredth of a kelvin, must be refused.
fn assert_spoiled_is_refused(problem: &ConjugateHeatProblem<'_>, result: &ConjugateHeatResult) {
    let values = problem
        .system
        .dofs
        .join(
            &result.temperature_k,
            &result.interface_second_side_temperature_k,
        )
        .unwrap();
    for free in (0..values.len()).filter(|&d| problem.system.dirichlet[d].is_none()) {
        let mut spoiled = values.clone();
        spoiled[free] += 0.01;
        let evidence = evidence::evaluate(&problem.input, &problem.system, &spoiled, None).unwrap();
        assert!(!evidence.accepted(limit(problem)), "dof {free}");
    }
}

#[test]
fn a_plate_and_a_coolant_held_at_two_temperatures_conduct_in_series() {
    for difference in [77.7, 0.1] {
        let c = layered(difference);
        let p = prepare(&c);
        let still = flow(&p, 0.0);
        let problem = ConjugateHeatProblem::prepare(input(&c, &p, &still)).unwrap();
        let result = problem.solve().unwrap();
        assert_series(&p, &result.temperature_k, difference, 1e-9);
        let through = difference / (PLATE / K_SOLID + (HEIGHT - PLATE) / K_FLUID) * 2.0 * 0.5;
        let [interface] = result.evidence.interfaces.as_slice() else {
            panic!("one declared interface");
        };
        assert!((interface.heat_into_second_side_w - through).abs() < 1e-6 * through);
        problem.recover(&result).unwrap();
        assert_spoiled_is_refused(&problem, &result);
    }
}

#[test]
fn a_very_small_heat_flux_beside_held_temperatures_solves() {
    for tiny in [1e-3, 1e-9] {
        let mut c = layered(77.7);
        let target = boundary(&c.mesh, "plate_x_min");
        c.model.boundaries.push(AnalysisBoundary {
            boundary_id: "leak".into(),
            target,
            operator: BoundaryOperator::ThermalHeatFlux {
                value: PrescribedValue::Constant(HeatFlux::new(tiny)),
            },
        });
        let p = prepare(&c);
        let still = flow(&p, 0.0);
        let problem = ConjugateHeatProblem::prepare(input(&c, &p, &still)).unwrap();
        let result = problem.solve().unwrap();
        assert_series(&p, &result.temperature_k, 77.7, 1e-4);
        problem.recover(&result).unwrap();
        assert_spoiled_is_refused(&problem, &result);
    }
}

#[test]
fn a_study_with_a_load_still_refuses_a_wrong_temperature() {
    let mut c = case([3, 5, 2], ThermalInterfaceTransfer::Perfect);
    prescribe(&mut c, "channel_y_max", COLD);
    let p = prepare(&c);
    let still = flow(&p, 0.0);
    let problem = ConjugateHeatProblem::prepare(input(&c, &p, &still)).unwrap();
    let result = problem.solve().unwrap();
    assert_spoiled_is_refused(&problem, &result);
}

#[test]
fn a_warm_plate_beside_a_cool_inlet_heats_the_coolant() {
    let c = held([("channel_x_min", COLD), ("plate_y_min", 350.0)]);
    let p = prepare(&c);
    let moving = flow(&p, 1e-4);
    let problem = ConjugateHeatProblem::prepare(input(&c, &p, &moving)).unwrap();
    let result = problem.solve().unwrap();
    let energy = &result.evidence.energy;
    assert!(energy.relative_imbalance < 1e-8, "{energy:?}");
    assert!(result
        .temperature_k
        .iter()
        .any(|t| *t > 310.0 && *t < 340.0));
    problem.recover(&result).unwrap();
    assert_spoiled_is_refused(&problem, &result);
}

#[test]
fn an_all_but_resting_coolant_gives_the_conduction_procedure_temperatures() {
    let c = held([("channel_x_min", COLD), ("plate_y_min", 350.0)]);
    let p = prepare(&c);
    let creeping = flow(&p, 1e-16);
    let result = ConjugateHeatProblem::prepare(input(&c, &p, &creeping))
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
        residual_target: 1e-12,
    }
    .execute(&c.mesh)
    .unwrap();
    let reference = conduction.temperature_snapshots[0].as_host_f64().unwrap();
    assert_eq!(reference.len(), result.temperature_k.len());
    for (a, b) in result.temperature_k.iter().zip(reference) {
        assert!((a - b).abs() < 1e-6, "{a} vs {b}");
    }
}

#[test]
fn equal_prescribed_temperatures_leave_every_temperature_at_that_value() {
    for value in [COLD, 377.7] {
        let c = held([("channel_x_min", value), ("plate_y_min", value)]);
        let p = prepare(&c);
        for speed in [0.0, 1e-4] {
            let velocity = flow(&p, speed);
            let problem = ConjugateHeatProblem::prepare(input(&c, &p, &velocity)).unwrap();
            let steady = problem.solve().unwrap();
            let start = problem.uniform_state(value);
            let step = problem.step_backward_euler(&start, 100.0).unwrap();
            for result in [&steady, &step] {
                for t in &result.temperature_k {
                    assert!((t - value).abs() <= 1e-11, "{t} vs {value}");
                }
            }
            problem.recover(&steady).unwrap();
            problem.recover_step(&start, &step, 100.0).unwrap();
            assert_spoiled_is_refused(&problem, &steady);
        }
    }
}

#[test]
fn steps_between_two_held_temperatures_settle_at_the_steady_state() {
    // Late steps are far longer than the model's time constant, so the stored heat vanishes.
    let c = layered(77.7);
    let p = prepare(&c);
    let still = flow(&p, 0.0);
    let problem = ConjugateHeatProblem::prepare(input(&c, &p, &still)).unwrap();
    let mut state = problem.uniform_state(COLD);
    for duration_s in [1e3, 1e5, 1e8, 1e12, 1e12] {
        let next = problem.step_backward_euler(&state, duration_s).unwrap();
        problem.recover_step(&state, &next, duration_s).unwrap();
        state = next;
    }
    assert_series(&p, &state.temperature_k, 77.7, 1e-8);
}

/// A plate of `conductivity` over a resting coolant, its underside `difference` hotter.
fn conducting(conductivity: f64, cells: [usize; 3], difference: f64) -> Case {
    let mut c = case(cells, ThermalInterfaceTransfer::Perfect);
    c.model.materials[0]
        .thermal
        .as_mut()
        .unwrap()
        .conductivity_w_per_mk = runmat_types::physical::Quantity::new(conductivity);
    c.model.boundaries.clear();
    prescribe(&mut c, "channel_y_max", COLD);
    prescribe(&mut c, "plate_y_min", COLD + difference);
    c
}

#[test]
fn a_residual_at_its_rounding_error_is_accepted_with_the_right_heat() {
    // The temperatures are stored in kelvin near 300, so a good conductor cannot show a power
    // balance finer than eps |A| |T|, however exact the solution is.
    for (conductivity, cells, difference) in [
        (400.0, [6, 20, 4], 1.0),
        (400.0, [6, 20, 4], 0.1),
        (40.0, [3, 5, 2], 0.01),
    ] {
        let c = conducting(conductivity, cells, difference);
        let p = prepare(&c);
        let still = flow(&p, 0.0);
        let problem = ConjugateHeatProblem::prepare(input(&c, &p, &still)).unwrap();
        let result = problem.solve().unwrap();
        assert!(result.evidence.algebraic_relative_residual > 10.0 * limit(&problem));
        assert!(result.evidence.residual_over_rounding.unwrap() < 1.0);
        problem.recover(&result).unwrap();
        let q = difference / (PLATE / conductivity + (HEIGHT - PLATE) / K_FLUID);
        for (node, t) in p.projection.nodes.iter().zip(&result.temperature_k) {
            let y = node.coordinates_m.canonical_value()[1];
            let hand = if y <= PLATE + 1e-12 {
                COLD + difference - q * y / conductivity
            } else {
                COLD + q * (HEIGHT - y) / K_FLUID
            };
            assert!((t - hand).abs() < 1e-10, "{t} vs {hand}");
        }
        let interface = &result.evidence.interfaces[0];
        let area = 2.0 * 0.5;
        for heat in [
            interface.heat_into_second_side_w,
            -interface.heat_into_first_side_w,
        ] {
            assert!((heat / (q * area) - 1.0).abs() < 1e-6, "{heat} vs {q}");
        }
        // A temperature wrong by a ten-thousandth of a kelvin is far above rounding.
        let free = (0..problem.degrees_of_freedom())
            .filter(|&d| problem.system.dirichlet[d].is_none())
            .step_by(5);
        for d in free {
            for wrong in [0.01, 1e-4] {
                let mut spoiled = result.temperature_k.clone();
                spoiled[d] += wrong;
                let evidence =
                    evidence::evaluate(&problem.input, &problem.system, &spoiled, None).unwrap();
                assert!(
                    !evidence.accepted(limit(&problem)),
                    "dof {d} off by {wrong}"
                );
            }
        }
    }
}

#[test]
fn rounding_error_that_is_large_beside_the_heat_is_still_refused() {
    // At a thousandth of a kelvin the rounding error exceeds a millionth of the heat.
    let c = conducting(400.0, [6, 20, 4], 1e-3);
    let p = prepare(&c);
    let still = flow(&p, 0.0);
    let problem = ConjugateHeatProblem::prepare(input(&c, &p, &still)).unwrap();
    assert!(problem.solve().is_err());
    let system = &problem.system;
    let (values, _) = solve_linear(
        &system.constrained,
        &system.constrained_rhs,
        &system.dirichlet,
        problem.input.policy,
    )
    .unwrap();
    let evidence = evidence::evaluate(&problem.input, system, &values, None).unwrap();
    assert!(evidence.residual_over_rounding.unwrap() < 1.0);
    assert!(evidence.algebraic_relative_residual > 1e-6);
}

#[test]
fn a_model_cools_to_within_a_thousandth_of_a_kelvin_of_its_one_held_temperature() {
    let mut c = layered(0.0);
    c.model.constraints.pop();
    let p = prepare(&c);
    let still = flow(&p, 0.0);
    let problem = ConjugateHeatProblem::prepare(input(&c, &p, &still)).unwrap();
    let mut state = problem.uniform_state(350.0);
    for _ in 0..5 {
        let next = problem.step_backward_euler(&state, 2e7).unwrap();
        problem.recover_step(&state, &next, 2e7).unwrap();
        state = next;
    }
    assert!(state.evidence.residual_over_rounding.is_some());
    assert!(state.temperature_k.iter().all(|t| (t - COLD).abs() < 1e-3));
}
