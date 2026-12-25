use runmat_execution::Digest;

use crate::constraints::ResolvedConstraintMatrix;

use super::*;

#[test]
fn a_prescribed_displacement_starts_at_its_value_whatever_the_initial_condition_says() {
    let mut model = beam_model();
    let layout = beam_layout();
    let mut constrained = vec![false; layout.total_dof_count()];
    constrained[0] = true;
    let mut prescribed = vec![0.0; layout.total_dof_count()];
    prescribed[0] = 0.25;
    let view = StructuralInitialConstraintView {
        displacement_constraints: None,
        velocity_constraints: None,
        affine_reduction: None,
        direct_constrained_dofs: &constrained,
        direct_prescribed_displacement: &prescribed,
    };

    let state = realize_with_constraints(
        &model,
        None,
        &layout,
        StructuralInitialStateRealizationBasis::CanonicalTopology,
        view,
        STEP_ID,
    )
    .expect("direct constraint default");
    assert_eq!(state.displacement[0], 0.25);
    assert_eq!(state.velocity[0], 0.0);
    assert_eq!(state.evidence.direct_constrained_dof_count, 1);
    assert_eq!(state.evidence.authored_displacement_dof_count, 0);
    assert_eq!(state.evidence.constraint_derived_displacement_dof_count, 1);
    assert_eq!(
        state.evidence.zero_default_displacement_dof_count,
        layout.total_dof_count() - 1
    );
    assert_eq!(state.evidence.authored_velocity_dof_count, 0);
    assert_eq!(state.evidence.constraint_derived_velocity_dof_count, 1);
    assert_eq!(
        state.evidence.zero_default_velocity_dof_count,
        layout.total_dof_count() - 1
    );

    model.initial_conditions = vec![
        displacement(
            "agreeing-u",
            InitialConditionTarget::WholeModel,
            [0.25, 0.0, 0.0],
        ),
        velocity(
            "agreeing-v",
            InitialConditionTarget::WholeModel,
            [0.0, 0.0, 0.0],
        ),
    ];
    realize_with_constraints(
        &model,
        None,
        &layout,
        StructuralInitialStateRealizationBasis::CanonicalTopology,
        view,
        STEP_ID,
    )
    .expect("authored values may agree with direct constraints");

    model.initial_conditions = vec![
        displacement(
            "other-u",
            InitialConditionTarget::WholeModel,
            [0.5, 0.0, 0.0],
        ),
        velocity(
            "other-v",
            InitialConditionTarget::WholeModel,
            [0.75, 0.0, 0.0],
        ),
    ];
    let state = realize_with_constraints(
        &model,
        None,
        &layout,
        StructuralInitialStateRealizationBasis::CanonicalTopology,
        view,
        STEP_ID,
    )
    .expect("the prescribed DOF starts at its prescribed value");
    assert_eq!((state.displacement[0], state.velocity[0]), (0.25, 0.0));
    assert_eq!((state.displacement[6], state.velocity[6]), (0.5, 0.75));
    assert_eq!(state.evidence.constraint_derived_displacement_dof_count, 1);
    assert_eq!(state.evidence.constraint_derived_velocity_dof_count, 1);

    model.initial_conditions = vec![
        displacement("one", InitialConditionTarget::WholeModel, [0.5, 0.0, 0.0]),
        displacement("two", InitialConditionTarget::WholeModel, [0.0, 0.0, 0.0]),
    ];
    assert!(matches!(
        realize_with_constraints(
            &model,
            None,
            &layout,
            StructuralInitialStateRealizationBasis::CanonicalTopology,
            view,
            STEP_ID,
        ),
        Err(StructuralInitialStateError::ConflictingValue { row: 0, .. })
    ));
}

/// A support whose displacement follows a signal starts with the displacement and the velocity
/// of that signal, and a relation carries both to the DOF it ties to the support.
#[test]
fn a_moving_support_starts_with_its_own_displacement_and_velocity() {
    let mut model = beam_model();
    let layout = beam_layout();
    let displacement_rows = ResolvedConstraintMatrix {
        full_dof_count: layout.total_dof_count(),
        row_offsets: vec![0, 1, 3],
        column_indices: vec![0, 0, 6],
        coefficients: vec![1.0, 1.0, -1.0],
        right_hand_side: vec![0.25, 0.0],
        row_identities: vec![Digest::sha256(b"moving-x"), Digest::sha256(b"tied-x")],
        constraint_ids: vec!["moving-x".into(), "tied-x".into()],
    };
    let mut velocity_rows = displacement_rows.clone();
    velocity_rows.right_hand_side[0] = -0.5;
    let reduction = displacement_rows.affine_reduction().unwrap();
    let realize = |model: &runmat_analysis_core::AnalysisModel| {
        realize_with_constraints(
            model,
            None,
            &layout,
            StructuralInitialStateRealizationBasis::CanonicalTopology,
            StructuralInitialConstraintView {
                displacement_constraints: Some(&displacement_rows),
                velocity_constraints: Some(&velocity_rows),
                affine_reduction: Some(&reduction),
                direct_constrained_dofs: &[],
                direct_prescribed_displacement: &[],
            },
            STEP_ID,
        )
        .expect("moving support")
    };
    let undeclared = realize(&model);
    model.initial_conditions = vec![
        displacement(
            "rest-u",
            InitialConditionTarget::WholeModel,
            [0.0, 0.0, 0.0],
        ),
        velocity(
            "rest-v",
            InitialConditionTarget::WholeModel,
            [0.0, 0.0, 0.0],
        ),
    ];
    let at_rest = realize(&model);
    for state in [&undeclared, &at_rest] {
        assert_eq!((state.displacement[0], state.displacement[6]), (0.25, 0.25));
        assert_eq!((state.velocity[0], state.velocity[6]), (-0.5, -0.5));
    }
    assert_eq!(undeclared.displacement, at_rest.displacement);
    assert_eq!(undeclared.velocity, at_rest.velocity);
}

#[test]
fn affine_constraint_recovers_dependent_initial_state_and_validates_both_kinematics() {
    let mut model = beam_model();
    let layout = beam_layout();
    let matrix = ResolvedConstraintMatrix {
        full_dof_count: layout.total_dof_count(),
        row_offsets: vec![0, 2],
        column_indices: vec![0, 6],
        coefficients: vec![1.0, -1.0],
        right_hand_side: vec![0.25],
        row_identities: vec![Digest::sha256(b"relative-x")],
        constraint_ids: vec!["relative-x".into()],
    };
    let reduction = matrix.affine_reduction().expect("affine reduction");
    let view = StructuralInitialConstraintView {
        displacement_constraints: Some(&matrix),
        velocity_constraints: None,
        affine_reduction: Some(&reduction),
        direct_constrained_dofs: &[],
        direct_prescribed_displacement: &[],
    };
    model.initial_conditions = vec![
        displacement(
            "tip-u",
            InitialConditionTarget::Region(runmat_analysis_core::RegionTarget::point("node:2")),
            [1.0, 0.0, 0.0],
        ),
        velocity(
            "tip-v",
            InitialConditionTarget::Region(runmat_analysis_core::RegionTarget::point("node:2")),
            [2.0, 0.0, 0.0],
        ),
    ];
    let state = realize_with_constraints(
        &model,
        None,
        &layout,
        StructuralInitialStateRealizationBasis::CanonicalTopology,
        view,
        STEP_ID,
    )
    .expect("affine-compatible initial state");
    assert_eq!(state.displacement[0], 1.25);
    assert_eq!(state.displacement[6], 1.0);
    assert_eq!(state.velocity[0], 2.0);
    assert_eq!(state.velocity[6], 2.0);
    assert_eq!(state.evidence.constraint_equation_count, 1);
    assert_eq!(
        state.evidence.maximum_displacement_constraint_residual_bits,
        0.0_f64.to_bits()
    );
    assert_eq!(
        state.evidence.maximum_velocity_constraint_residual_bits,
        0.0_f64.to_bits()
    );

    model.initial_conditions.push(displacement(
        "root-u",
        InitialConditionTarget::Region(runmat_analysis_core::RegionTarget::point("node:1")),
        [9.0, 0.0, 0.0],
    ));
    assert!(matches!(
        realize_with_constraints(
            &model,
            None,
            &layout,
            StructuralInitialStateRealizationBasis::CanonicalTopology,
            view,
            STEP_ID,
        ),
        Err(StructuralInitialStateError::DisplacementConstraintViolation {
            constraint_id,
            authored_initial_condition_ids,
            ..
        }) if constraint_id == "relative-x"
            && authored_initial_condition_ids == vec!["root-u".to_string(), "tip-u".to_string()]
    ));

    model.initial_conditions = vec![
        velocity(
            "root-v",
            InitialConditionTarget::Region(runmat_analysis_core::RegionTarget::point("node:1")),
            [9.0, 0.0, 0.0],
        ),
        velocity(
            "tip-v",
            InitialConditionTarget::Region(runmat_analysis_core::RegionTarget::point("node:2")),
            [2.0, 0.0, 0.0],
        ),
    ];
    assert!(matches!(
        realize_with_constraints(
            &model,
            None,
            &layout,
            StructuralInitialStateRealizationBasis::CanonicalTopology,
            view,
            STEP_ID,
        ),
        Err(StructuralInitialStateError::VelocityConstraintViolation {
            constraint_id,
            authored_initial_condition_ids,
            ..
        }) if constraint_id == "relative-x"
            && authored_initial_condition_ids == vec!["root-v".to_string(), "tip-v".to_string()]
    ));
}

#[test]
fn affine_constraint_recovers_nonzero_prescribed_initial_velocity() {
    let model = beam_model();
    let layout = beam_layout();
    let displacement = ResolvedConstraintMatrix {
        full_dof_count: layout.total_dof_count(),
        row_offsets: vec![0, 2],
        column_indices: vec![0, 6],
        coefficients: vec![1.0, -1.0],
        right_hand_side: vec![0.25],
        row_identities: vec![Digest::sha256(b"moving-relative-x")],
        constraint_ids: vec!["moving-relative-x".into()],
    };
    let mut velocity = displacement.clone();
    velocity.right_hand_side = vec![-0.5];
    let reduction = displacement.affine_reduction().unwrap();
    let state = realize_with_constraints(
        &model,
        None,
        &layout,
        StructuralInitialStateRealizationBasis::CanonicalTopology,
        StructuralInitialConstraintView {
            displacement_constraints: Some(&displacement),
            velocity_constraints: Some(&velocity),
            affine_reduction: Some(&reduction),
            direct_constrained_dofs: &[],
            direct_prescribed_displacement: &[],
        },
        STEP_ID,
    )
    .expect("nonzero affine velocity should be realized from its exact row space");
    assert_eq!(state.displacement[0], 0.25);
    assert_eq!(state.displacement[6], 0.0);
    assert_eq!(state.velocity[0], -0.5);
    assert_eq!(state.velocity[6], 0.0);
    assert_eq!(
        state.evidence.maximum_velocity_constraint_residual_bits,
        0.0_f64.to_bits()
    );

    let mut incompatible_velocity = velocity;
    incompatible_velocity.coefficients[1] = 1.0;
    assert!(matches!(
        realize_with_constraints(
            &model,
            None,
            &layout,
            StructuralInitialStateRealizationBasis::CanonicalTopology,
            StructuralInitialConstraintView {
                displacement_constraints: Some(&displacement),
                velocity_constraints: Some(&incompatible_velocity),
                affine_reduction: Some(&reduction),
                direct_constrained_dofs: &[],
                direct_prescribed_displacement: &[],
            },
            STEP_ID,
        ),
        Err(StructuralInitialStateError::InvalidConstraintInputs { .. })
    ));
}
