use crate::{
    assembly::AssemblySummary,
    contracts::{FeaRunError, LinearStaticSolveOptions},
    diagnostics::FeaDiagnosticSeverity,
    planning::resource::SolverAdmissionResourcePolicy,
    progress::check_cancelled,
    solve::{
        backend::build_backend,
        linear::{
            solve_structural_system_with_settings, LinearSolveResult, ScopedLinearSolveSettings,
        },
        recover_structural_static_balance, StructuralStaticBalance,
    },
};

pub(super) fn solve_static_system(
    summary: &AssemblySummary,
    options: &LinearStaticSolveOptions,
    admission: Option<&SolverAdmissionResourcePolicy>,
    planned_reduced_support: Option<&crate::algebra::SparsePattern>,
    elastic: Option<&mut crate::algebra::LinearPreparationReuse>,
) -> Result<LinearSolveResult, FeaRunError> {
    let algebra_backend = build_backend(options.algebra_backend_kind);
    if options.initial_displacement.as_ref().is_some_and(|values| {
        values.len() != summary.dof_count || values.iter().any(|value| !value.is_finite())
    }) {
        return Err(FeaRunError::InvalidModel(format!(
            "initial displacement state must contain exactly {} finite solver DOFs",
            summary.dof_count
        )));
    }
    // The elastic rigidity path proves without a factor and always solves with AMG-PCG.
    let preconditioner = if elastic.is_some() {
        crate::solve::preconditioner::SpdPreconditionerKind::Amg
    } else {
        options.preconditioner_kind
    };
    // Only the elastic path solves with multigrid; it aggregates the solid's nodal blocks.
    let rigid_body_modes = elastic
        .is_some()
        .then(|| solid_rigid_body_modes(summary, options))
        .flatten();
    let mut settings =
        ScopedLinearSolveSettings::with_default_tolerance(options.local_execution, admission);
    settings.preparation = elastic;
    // A linear static study solves one load step.
    let _step = crate::progress::solver::StepScope::open(1, 1);
    settings.multigrid = multigrid_layout(rigid_body_modes.as_ref());
    let result = solve_structural_system_with_settings(
        summary,
        preconditioner,
        options.algebra_backend_kind,
        algebra_backend.as_ref(),
        options.initial_displacement.as_deref(),
        planned_reduced_support,
        settings,
    )
    .map_err(|error| {
        if crate::is_fea_cancelled() {
            FeaRunError::Cancelled
        } else {
            FeaRunError::Solve(error.to_string())
        }
    })?;
    finish_static_solve(summary, result)
}

pub(super) async fn solve_static_system_with_owner<O, F, A>(
    summary: &AssemblySummary,
    options: &LinearStaticSolveOptions,
    admission: Option<&SolverAdmissionResourcePolicy>,
    planned_reduced_support: Option<&crate::algebra::SparsePattern>,
    elastic: Option<&mut crate::algebra::LinearPreparationReuse>,
    before_capacity: O,
) -> Result<LinearSolveResult, A>
where
    O: FnMut(crate::algebra::NumericalCapacityPhase, runmat_simulation_usage::OperationCount) -> F,
    F: std::future::Future<Output = Result<(), A>>,
    A: From<FeaRunError>,
{
    use crate::algebra::coercivity::NumericalCapacityError;
    use crate::solve::linear::{
        solve_operator_system_with_settings_owned, ScopedLinearSolveSettings,
    };
    if options.initial_displacement.as_ref().is_some_and(|values| {
        values.len() != summary.dof_count || values.iter().any(|value| !value.is_finite())
    }) {
        return Err(FeaRunError::InvalidModel(format!(
            "initial displacement state must contain exactly {} finite solver DOFs",
            summary.dof_count
        ))
        .into());
    }
    let preconditioner = if elastic.is_some() {
        crate::solve::preconditioner::SpdPreconditionerKind::Amg
    } else {
        options.preconditioner_kind
    };
    if summary.affine_constraint_reduction.is_some() || summary.constraint_matrix.is_some() {
        let derived_reduction = if summary.affine_constraint_reduction.is_none() {
            summary
                .constraint_matrix
                .as_ref()
                .and_then(|matrix| matrix.affine_reduction().ok())
        } else {
            None
        };
        let reduction = summary
            .affine_constraint_reduction
            .as_ref()
            .or(derived_reduction.as_ref())
            .ok_or_else(|| {
                FeaRunError::Solve(
                    "canonical structural constraint matrix has no affine reduction".into(),
                )
            })?;
        let kind = if elastic.is_some() {
            preconditioner
        } else {
            crate::solve::preconditioner::SpdPreconditionerKind::Auto
        };
        let mut settings =
            ScopedLinearSolveSettings::with_default_tolerance(options.local_execution, admission);
        settings.preparation = elastic;
        let view = crate::solve::linear::StructuralLinearSystemView {
            planned_reduced_support,
            ..crate::solve::linear::StructuralLinearSystemView::from(summary)
        };
        let result = crate::solve::solve_affine_constraint_system_with_kind_owned(
            &view,
            reduction,
            options.algebra_backend_kind,
            options.initial_displacement.as_deref(),
            crate::solve::AffineOwnedSolveOptions::new(settings, kind, false),
            before_capacity,
        )
        .await
        .map_err(|error| match error {
            NumericalCapacityError::Admission(error) => error,
            NumericalCapacityError::Numerical(crate::algebra::ScopedSpmvError::Usage(cause)) => {
                FeaRunError::Usage(cause).into()
            }
            NumericalCapacityError::Numerical(error) => {
                FeaRunError::Solve(error.to_string()).into()
            }
        })?;
        return finish_static_solve(summary, result).map_err(Into::into);
    }
    // Only the elastic path solves with multigrid; it aggregates the solid's nodal blocks.
    let rigid_body_modes = elastic
        .is_some()
        .then(|| solid_rigid_body_modes(summary, options))
        .flatten();
    let mut settings =
        ScopedLinearSolveSettings::with_default_tolerance(options.local_execution, admission);
    settings.preparation = elastic;
    settings.multigrid = multigrid_layout(rigid_body_modes.as_ref());
    let result = solve_operator_system_with_settings_owned(
        &summary.operator,
        preconditioner,
        options.algebra_backend_kind,
        options.initial_displacement.as_deref(),
        settings,
        before_capacity,
    )
    .await
    .map_err(|error| match error {
        NumericalCapacityError::Admission(error) => error,
        NumericalCapacityError::Numerical(error) => error.into(),
    })?;
    finish_static_solve(summary, result).map_err(Into::into)
}

/// The six rigid-body modes of a translational solid whose solver rows are node-major
/// (`u_x, u_y, u_z` for each solver-mesh node), from the node positions. The elastic path's plan
/// sizes its hierarchy for these nodal blocks (`estimate::amg_bytes(.., 3)`), as the modal LOBPCG
/// hierarchy does. Aggregating each displacement component as its own scalar field cannot
/// represent rotations, so conjugate gradients on bending-dominated solids (thin plates, slender
/// beams) then needs thousands of iterations. `None` when the rows are not whole translational
/// nodes, the solver mesh does not supply every node, or the assembled solid's nodes do not follow
/// the solver-mesh node order.
fn solid_rigid_body_modes(
    summary: &AssemblySummary,
    options: &LinearStaticSolveOptions,
) -> Option<runmat_sparse_solvers::precond::NearNullspace> {
    let mesh = options.solver_mesh.as_ref()?;
    rigid_body_modes_in_mesh_order(summary, mesh)
}

fn rigid_body_modes_in_mesh_order(
    summary: &AssemblySummary,
    mesh: &runmat_meshing_core::SolverMeshArtifact,
) -> Option<runmat_sparse_solvers::precond::NearNullspace> {
    let nodes = summary.structural_node_count;
    // Rows are canonical (node, component) order, so three translational rows for every node and
    // no other rows means row `3 n + c` is component `c` of node `n`.
    let whole_translational_nodes = nodes > 0
        && summary.structural_rotational_dof_count == 0
        && summary.structural_translational_dof_count == summary.dof_count
        && summary.dof_count == 3 * nodes
        && summary.operator.dof_count() == summary.dof_count
        && mesh.topology.nodes.len() == nodes;
    if !whole_translational_nodes {
        return None;
    }
    let coordinates = mesh
        .topology
        .nodes
        .iter()
        .flat_map(|node| node.coordinates_m.canonical_value())
        .collect::<Vec<f64>>();
    // Row `3 n + c` belongs to structural node `n`, and the modes take node `n`'s position from
    // solver-mesh node `n`. A different numbering would still converge, but with a preconditioner
    // that no longer reproduces rotations, so slow convergence would return without an error.
    let order_holds = solid_nodes_follow_mesh_order(summary, &coordinates);
    debug_assert!(
        order_holds,
        "assembled solid nodes must follow the solver-mesh node order"
    );
    if !order_holds {
        tracing::warn!(
            target: "fea.linear_static",
            nodes,
            "assembled solid nodes do not follow the solver-mesh node order; the elastic \
             multigrid falls back to the scalar layout without rigid-body modes"
        );
        return None;
    }
    Some(runmat_sparse_solvers::precond::rigid_body_modes(
        &coordinates,
        3,
    ))
}

/// Whether every assembled solid element node `n` sits at solver-mesh node `n`'s position
/// (`coordinates` is node-major `x, y, z`). One pass over the element connectivity with no
/// allocation; positions are copied from the same mesh values, so they compare exactly. A solid
/// without element geometry cannot show its order and does not pass.
fn solid_nodes_follow_mesh_order(summary: &AssemblySummary, coordinates: &[f64]) -> bool {
    use crate::assembly::SolidRecoveryGeometry;
    let mesh_node = |index: usize| coordinates.get(3 * index..3 * index + 3);
    let element_nodes_match = |indices: &[usize], positions: &[[f64; 3]]| {
        indices
            .iter()
            .zip(positions)
            .all(|(&index, position)| mesh_node(index) == Some(position.as_slice()))
    };
    !summary.structural_solid_recovery.is_empty()
        && summary
            .structural_solid_recovery
            .iter()
            .all(|element| match &element.geometry {
                SolidRecoveryGeometry::Tetrahedron4 {
                    node_indices,
                    coordinates_m,
                } => element_nodes_match(node_indices, coordinates_m.canonical_values()),
                SolidRecoveryGeometry::Tetrahedron10 {
                    node_indices,
                    coordinates_m,
                } => element_nodes_match(node_indices, coordinates_m.canonical_values()),
            })
}

fn multigrid_layout(
    rigid_body_modes: Option<&runmat_sparse_solvers::precond::NearNullspace>,
) -> crate::solve::shared_sparse::MultigridLayout<'_> {
    rigid_body_modes.map_or(
        crate::solve::shared_sparse::MultigridLayout::SCALAR,
        crate::solve::shared_sparse::MultigridLayout::translational_solid,
    )
}

fn finish_static_solve(
    summary: &AssemblySummary,
    result: LinearSolveResult,
) -> Result<LinearSolveResult, FeaRunError> {
    check_cancelled("fea.run_linear_static")?;
    if !result.converged {
        let reason = result
            .diagnostics
            .iter()
            .find(|diagnostic| diagnostic.severity == FeaDiagnosticSeverity::Error)
            .map(|diagnostic| format!("{}: {}", diagnostic.code, diagnostic.message))
            .or_else(|| super::short_beams::stopped_by_rounding(summary, &result))
            .unwrap_or_else(|| {
                format!(
                    "linear static solve did not converge after {} iterations (residual norm {})",
                    result.iterations, result.residual_norm
                )
            });
        return Err(FeaRunError::Solve(reason));
    }
    Ok(result)
}

pub(super) fn recover_static_balance(
    summary: &AssemblySummary,
    displacement: &[f64],
    options: &LinearStaticSolveOptions,
) -> Result<StructuralStaticBalance, FeaRunError> {
    recover_structural_static_balance(summary, displacement, options.local_execution)
        .map_err(|error| error.into_run_error())
}

pub(super) async fn recover_static_balance_with_owner<O, F, A>(
    summary: &AssemblySummary,
    displacement: &[f64],
    options: &LinearStaticSolveOptions,
    mut before: O,
) -> Result<StructuralStaticBalance, A>
where
    O: FnMut(crate::algebra::NumericalCapacityPhase, runmat_simulation_usage::OperationCount) -> F,
    F: std::future::Future<Output = Result<(), A>>,
    A: From<FeaRunError>,
{
    use crate::algebra::{
        capacity::PhaseCapacityOwner, coercivity::NumericalCapacityError, NumericalCapacityPhase,
    };
    let owner = PhaseCapacityOwner::new(&mut before, NumericalCapacityPhase::StaticBalance);
    crate::solve::recover_structural_static_balance_with_capacity(
        summary,
        displacement,
        options.local_execution,
        Some(&owner),
    )
    .await
    .map_err(|error| match error {
        NumericalCapacityError::Numerical(error) => error.into_run_error().into(),
        NumericalCapacityError::Admission(error) => error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        algebra::{
            AssembledRealSystem, CanonicalRealOperators, MatrixProperties, OperatorRole,
            RealSparseMatrix,
        },
        assembly::{assemble_structural_system, StructuralFormulationRequirement},
        excitation::{realize_step_excitations, ExcitationSamplePoint},
        fixtures::{fixture_model, FixtureId},
    };

    #[test]
    fn invalid_exact_operator_stops_static_pipeline_before_field_recovery() {
        let model = fixture_model(FixtureId::StructuralBeamCantileverEndMomentReference);
        let excitations = realize_step_excitations(
            &model,
            &model.sequence.steps[0],
            ExcitationSamplePoint::Static,
        )
        .unwrap();
        let mut summary = assemble_structural_system(
            &model,
            &excitations,
            None,
            StructuralFormulationRequirement::PhysicalDiscretization,
        )
        .unwrap();
        let dofs = summary.dof_count;
        let operators = summary.operator.operators();
        summary.operator = AssembledRealSystem::try_new(
            CanonicalRealOperators::try_new(
                RealSparseMatrix::diagonal(
                    vec![-1.0; dofs],
                    OperatorRole::Stiffness,
                    MatrixProperties::SYMMETRIC_POSITIVE_DEFINITE,
                )
                .unwrap(),
                operators.mass().clone(),
                operators.damping().clone(),
            )
            .unwrap(),
            vec![false; dofs],
            vec![1.0; dofs],
        )
        .unwrap();
        let error = solve_static_system(
            &summary,
            &LinearStaticSolveOptions::default(),
            None,
            None,
            None,
        )
        .expect_err("invalid exact operator must not yield a recoverable static solution");
        assert!(
            matches!(error, FeaRunError::Solve(message) if message.contains("FEA_INVALID_REAL_SYSTEM"))
        );
    }

    /// Release builds fall back to the scalar layout; debug builds stop at the assertion.
    #[test]
    #[cfg_attr(
        debug_assertions,
        should_panic(expected = "assembled solid nodes must follow the solver-mesh node order")
    )]
    fn rigid_body_modes_need_the_solver_mesh_node_order() {
        let model = fixture_model(FixtureId::CantileverLinearStatic);
        let mesh = crate::tests::single_tetrahedron_solver_mesh_for_model(&model);
        let excitations = realize_step_excitations(
            &model,
            &model.sequence.steps[0],
            ExcitationSamplePoint::Static,
        )
        .unwrap();
        let summary = assemble_structural_system(
            &model,
            &excitations,
            Some(mesh.clone()),
            StructuralFormulationRequirement::PhysicalDiscretization,
        )
        .expect("the Tet4 solid should assemble");
        let mut options = LinearStaticSolveOptions {
            solver_mesh: Some(mesh),
            ..LinearStaticSolveOptions::default()
        };
        let mesh_coordinates = |options: &LinearStaticSolveOptions| {
            options
                .solver_mesh
                .as_ref()
                .unwrap()
                .topology
                .nodes
                .iter()
                .flat_map(|node| node.coordinates_m.canonical_value())
                .collect::<Vec<f64>>()
        };

        assert!(solid_nodes_follow_mesh_order(
            &summary,
            &mesh_coordinates(&options)
        ));
        let modes = solid_rigid_body_modes(&summary, &options)
            .expect("a translational Tet4 solid in mesh order gets rigid-body modes");
        let layout = multigrid_layout(Some(&modes));
        assert_eq!(layout.block_size, 3);
        assert!(layout.near_nullspace.is_some());

        // Renumber the solver mesh so structural node `n` is no longer mesh node `n`.
        options
            .solver_mesh
            .as_mut()
            .unwrap()
            .topology
            .nodes
            .swap(0, 1);
        assert!(!solid_nodes_follow_mesh_order(
            &summary,
            &mesh_coordinates(&options)
        ));
        let permuted = solid_rigid_body_modes(&summary, &options);
        assert!(permuted.is_none());
        let layout = multigrid_layout(permuted.as_ref());
        assert_eq!(layout.block_size, 1);
        assert!(layout.near_nullspace.is_none());
    }
}
