//! Pressure outlet law for re-entering flow (`boundary::outlet`): total pressure, normal
//! direction, one law in solver and recovery, and the backflow record with its repair.
use super::*;
use runmat_analysis_core::{BoundaryOperator, PrescribedValue, Pressure};

fn first_outlet(p: &CanonicalFluidProblem<'_>) -> usize {
    p.boundaries
        .iter()
        .position(|b| matches!(b, boundary::FaceBoundary::PressureOutlet { .. }))
        .unwrap()
}

#[test]
fn outlet_inflow_carries_normal_momentum_at_total_pressure() {
    let f = case(2, ReferenceCase::Couette, false);
    let p = CanonicalFluidProblem::prepare(f.input()).unwrap();
    let u = vec![[0.1, 0.0, 0.0]; f.topology.cells.len()];
    let pressure = vec![0.0; u.len()];
    let mut q = pressure::h_flux(&p, &u, &vec![[0.0; 3]; u.len()]).unwrap();
    let outlet = first_outlet(&p);
    let face = &f.topology.faces[outlet];
    let area = face.area_m2.canonical_value();
    let authored = match p.boundaries[outlet] {
        boundary::FaceBoundary::PressureOutlet { pressure, .. } => pressure,
        _ => unreachable!(),
    };
    let reference = p.pressure_reference_pa.canonical_values()[face.owner];
    let gauge = authored - reference;
    // Outflow and zero flux see exactly the authored static pressure.
    for flux in [2e-5, 0.0] {
        q[outlet] = flux;
        p.outlet_inflow_pressure.bind(&p, &q);
        assert_eq!(
            boundary::outlet::face_static_gauge_pressure(&p, outlet, reference),
            Some(gauge)
        );
    }
    let still =
        momentum::assemble(&p, &u, &pressure, &q, momentum::MomentumMode::Original).unwrap();
    // Inflow: the face static pressure drops by ½ρu_n², and the entering fluid carries
    // u_n n̂, an explicit term ρ q² a / A² on the owner row. The matrix is unchanged.
    let inflow = -1e-5;
    q[outlet] = inflow;
    p.outlet_inflow_pressure.bind(&p, &q);
    let un = inflow / area;
    let expected = gauge - 0.5 * p.density * un * un;
    let bound = boundary::outlet::face_static_gauge_pressure(&p, outlet, reference).unwrap();
    assert!((bound - expected).abs() <= 1e-15 * expected.abs().max(1.0));
    p.outlet_inflow_pressure.bind(&p, &{
        let mut zero = q.clone();
        zero[outlet] = 0.0;
        zero
    });
    let reversed =
        momentum::assemble(&p, &u, &pressure, &q, momentum::MomentumMode::Original).unwrap();
    assert_eq!(still.matrix.values(), reversed.matrix.values());
    assert_eq!(still.diagonal, reversed.diagonal);
    let advected = geometry_ops::scale(
        face.owner_area_vector_m2,
        p.density * inflow * inflow / (area * area),
    );
    for (c, (a, b)) in still.rhs.iter().zip(&reversed.rhs).enumerate() {
        let change = geometry_ops::sub(*a, *b);
        let want = if c == face.owner { advected } else { [0.0; 3] };
        assert!(
            norm(sub(change, want)) <= 1e-15 * norm(*a).max(1.0),
            "cell {c}: {change:?} vs {want:?}"
        );
    }
    // The law is continuously differentiable at zero flux: both inflow terms are quadratic.
    let tiny = -1e-9 * area;
    assert!(boundary::outlet::inflow_dynamic_pressure(&p, outlet, tiny) < 1e-17);
    // The recovery binds the flux it evaluates; the assembled Jacobian keeps the
    // matrix-free action at the reversed state.
    assert!(recovery::evaluate(&p, &u, &pressure, &q).is_ok());
    assert_eq!(
        boundary::outlet::face_static_gauge_pressure(&p, outlet, reference),
        Some(expected)
    );
    let change = (0..u.len())
        .map(|c| [1e-3 * c as f64, -2e-3, 5e-4])
        .collect::<Vec<_>>();
    let (assembled, free) =
        coupled::assembled_and_matrix_free_rows(&p, &u, &pressure, &q, &change).unwrap();
    let scale = free.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for (a, b) in assembled.iter().zip(&free) {
        assert!((a - b).abs() <= 1e-10 * scale, "{a} vs {b}");
    }
}

/// A Couette slab whose outlet faces below mid-height are held 40 Pa above the rest: flow must
/// re-enter there and leave through the upper faces.
fn forced_backflow() -> fixture::Fixture {
    let mut f = case(3, ReferenceCase::Couette, false);
    for b in &mut f.operators {
        let id = b
            .boundary_id
            .strip_prefix("outlet-")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap();
        let centroid = f
            .source
            .boundary_faces
            .iter()
            .find(|face| face.face_id == id)
            .unwrap()
            .centroid_m;
        if centroid[1] < 0.5 {
            b.operator = BoundaryOperator::FluidOutletPressure {
                value: PrescribedValue::Constant(Pressure::new(40.0)),
            };
        }
    }
    f
}

#[test]
fn forced_outlet_backflow_converges_bounded_at_total_pressure() {
    for coupling in [
        PressureVelocityCoupling::Coupled,
        PressureVelocityCoupling::Segregated,
    ] {
        let mut f = forced_backflow();
        f.policy.pressure_velocity_coupling = coupling;
        f.policy.maximum_outer_iterations = 4000;
        let p = CanonicalFluidProblem::prepare(f.input()).unwrap();
        let result = p.solve().unwrap_or_else(|e| panic!("{coupling:?}: {e}"));
        let residual = p.recover(&result).unwrap();
        let u = result.velocity_m_per_s.canonical_values();
        let q = result.face_volume_flux_m3_per_s.canonical_values();
        // Bounded: the Couette inlet carries at most 1 m/s and 40 Pa drives O(1) m/s.
        let fastest = u.iter().map(|v| norm(*v)).fold(0.0, f64::max);
        assert!(fastest < 10.0, "{coupling:?}: |u| reached {fastest}");
        let forces = &residual.face_forces;
        let mut entering = 0;
        for (i, face) in f.topology.faces.iter().enumerate() {
            let boundary::FaceBoundary::PressureOutlet { pressure, .. } = p.boundaries[i] else {
                continue;
            };
            let area = face.area_m2.canonical_value();
            let un = q[i].min(0.0) / area;
            entering += usize::from(q[i] < 0.0);
            // The retained face force carries the total-pressure law at the retained flux.
            let static_pressure = pressure - 0.5 * p.density * un * un;
            let want = geometry_ops::scale(face.owner_area_vector_m2, -static_pressure);
            let got = forces.pressure_traction_n.canonical_values()[i];
            assert!(
                norm(sub(got, want)) <= 1e-12 * norm(want).max(1e-12),
                "{coupling:?} face {i}: {got:?} vs {want:?}"
            );
        }
        println!("{coupling:?}: {entering} outlet faces re-enter, |u| at most {fastest:.4} m/s");
        assert!(entering > 0, "{coupling:?}: no face re-entered");
        let reported = residual
            .boundary_balances
            .iter()
            .filter(|b| b.inflow.pressure_outlet && b.inflow.face_count > 0)
            .collect::<Vec<_>>();
        assert_eq!(
            reported
                .iter()
                .map(|b| b.inflow.face_count as usize)
                .sum::<usize>(),
            entering
        );
        for b in reported {
            assert!(b.inflow.volume_flow_rate_m3_per_s > 0.0);
            assert!(b.inflow.inflow_fraction > 0.0 && b.inflow.inflow_fraction <= 1.0);
            let Some(FluidOutletRepair::ExtendOutlet {
                boundary_id,
                diameters,
                length_m,
            }) = b.inflow.repair(&b.authority_id)
            else {
                panic!("{coupling:?}: no repair for {}", b.authority_id);
            };
            assert_eq!(boundary_id, b.authority_id);
            assert!(diameters >= MINIMUM_OUTLET_EXTENSION_DIAMETERS);
            assert_eq!(
                length_m,
                f64::from(diameters) * b.inflow.equivalent_diameter_m
            );
        }
    }
}

#[test]
fn outlet_repair_is_offered_only_for_outlet_backflow() {
    assert_eq!(suggested_extension_diameters(0.0), 5);
    assert_eq!(suggested_extension_diameters(50.0), 5);
    assert_eq!(suggested_extension_diameters(400.0), 24);
    assert_eq!(suggested_extension_diameters(f64::INFINITY), 5);
    let record = CanonicalFluidBoundaryInflow {
        pressure_outlet: true,
        face_count: 3,
        volume_flow_rate_m3_per_s: 1e-7,
        inflow_fraction: 0.02,
        equivalent_diameter_m: 0.008,
        reynolds_number: 400.0,
    };
    assert_eq!(
        record.repair("port_B"),
        Some(FluidOutletRepair::ExtendOutlet {
            boundary_id: "port_B".into(),
            diameters: 24,
            length_m: 24.0 * 0.008,
        })
    );
    let wire = serde_json::to_value(record.repair("port_B").unwrap()).unwrap();
    assert_eq!(wire["repair"], "extend_outlet");
    for record in [
        CanonicalFluidBoundaryInflow {
            face_count: 0,
            ..record.clone()
        },
        CanonicalFluidBoundaryInflow {
            pressure_outlet: false,
            ..record.clone()
        },
    ] {
        assert_eq!(record.repair("port_B"), None);
    }
}

#[test]
fn outlet_static_pressure_keeps_inflow_below_the_resolution_of_an_absolute_reference() {
    let mut f = case(2, ReferenceCase::Couette, false);
    let authored = 101_325.0;
    for b in &mut f.operators {
        b.operator = BoundaryOperator::FluidOutletPressure {
            value: PrescribedValue::Constant(Pressure::new(authored)),
        };
    }
    let p = CanonicalFluidProblem::prepare(f.input()).unwrap();
    let u = vec![[0.1, 0.0, 0.0]; f.topology.cells.len()];
    let mut q = pressure::h_flux(&p, &u, &vec![[0.0; 3]; u.len()]).unwrap();
    let outlet = first_outlet(&p);
    let face = &p.topology.faces[outlet];
    // The solver's own reference for this face is the authored outlet pressure.
    let reference = p.pressure_reference_pa.canonical_values()[face.owner];
    assert_eq!(reference, authored);
    // A re-entering flux whose dynamic pressure is far below the spacing of doubles near
    // 1e5 Pa: subtracted from the absolute pressure it would round away.
    q[outlet] = -1e-9 * face.area_m2.canonical_value();
    p.outlet_inflow_pressure.bind(&p, &q);
    let dynamic = boundary::outlet::inflow_dynamic_pressure(&p, outlet, q[outlet]);
    assert!(dynamic > 0.0 && authored - dynamic == authored);
    assert_eq!(
        boundary::outlet::face_static_gauge_pressure(&p, outlet, reference),
        Some(-dynamic)
    );
}
