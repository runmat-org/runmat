use super::*;

// Boundary: the derived floor separates straight slivers that assembly's rigidity test accepts
// from those it refuses, for each element order; Tet10 needs a far higher floor than Tet4.
#[test]
fn assembly_floor_separates_admitted_and_refused_slivers() {
    let tet10 = assembly_minimum_scaled_jacobian(ElementOrder::Tet10);
    let tet4 = assembly_minimum_scaled_jacobian(ElementOrder::Tet4);
    assert!((1.0e-3..1.0e-2).contains(&tet10), "Tet10 floor {tet10}");
    assert!(tet4 < 1.0e-5, "Tet4 floor {tet4}");
    // The canonical sliver's scaled Jacobian is proportional to its height near zero.
    let height_at =
        |floor: f64| floor / tetrahedron_scaled_jacobian(&canonical_sliver(1.0e-3)) * 1.0e-3;
    let at = height_at(tet10);
    assert!(straight_element_passes(
        ElementOrder::Tet10,
        canonical_sliver(at * 1.01)
    ));
    assert!(!straight_element_passes(
        ElementOrder::Tet10,
        canonical_sliver(at * 0.99)
    ));
    // The volume's former default floor admits a Tet10 that assembly refuses.
    assert!(!straight_element_passes(
        ElementOrder::Tet10,
        canonical_sliver(height_at(1.0e-3))
    ));
    assert!(straight_element_passes(
        ElementOrder::Tet4,
        canonical_sliver(height_at(1.0e-3))
    ));
}

// Regression: a run whose ledger refuses the derivation's work must not set the process-wide
// floor. Before the derivation ran detached, every sliver failed under such a ledger and the
// Tet10 floor became 1.0 (the tuning-fork example then failed at volume meshing).
#[test]
fn assembly_floor_does_not_depend_on_the_callers_ledger() {
    use runmat_simulation_usage::{OperationCount, UsageContext, UsageLedger};
    let refusing = UsageContext::new(std::sync::Arc::new(
        UsageLedger::new(OperationCount::from_operations(1), OperationCount::ZERO).unwrap(),
    ));
    for order in [ElementOrder::Tet10, ElementOrder::Tet4] {
        let detached = derive_assembly_minimum_scaled_jacobian(order);
        let under_refusal = refusing.run_sync(|| derive_assembly_minimum_scaled_jacobian(order));
        assert_eq!(
            under_refusal, detached,
            "{order:?} floor under a refusing ledger"
        );
    }
    assert!(derive_assembly_minimum_scaled_jacobian(ElementOrder::Tet10) < 1.0e-2);
    assert_eq!(
        refusing
            .ledger()
            .snapshot()
            .unwrap()
            .completed
            .total()
            .unwrap(),
        OperationCount::ZERO
    );
}

#[test]
fn rigidity_test_names_a_degenerate_element() {
    let corners = [[0.0, 0.0, 0.0]; 4];
    assert_eq!(
        element_rigidity(&corners, &[0.0; 144]),
        Err(ElementRigidityShortfall::DegenerateGeometry)
    );
}
