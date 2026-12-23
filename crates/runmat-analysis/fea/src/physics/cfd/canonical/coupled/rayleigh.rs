//! Test probe of the sweep's Schur approximation against the exact Schur complement.
use super::super::{
    geometry_ops::*, linear, linear::momentum_amg_options, CanonicalFluidError as Error,
    CanonicalFluidProblem,
};
use super::simple::{pressure_schur, ComponentPreconditioner};
use super::{freeze, residual};
use crate::{
    algebra::spmv,
    solve::shared_sparse::{ambient_plan, control, with_plan},
};
use runmat_sparse_solvers::{
    krylov::{GmresWorkspace, PreconditionerSide},
    precond::Amg,
    SolverError,
};

/// Rayleigh quotients `zᵀ S z` of the exact Schur complement of the coupled linear step and
/// `zᵀ S̃ z` of the sweep's pressure operator, for a pressure increment `z` at the frozen
/// iterate (u, p, q). `S z` is the weighted continuity change of the coupled increment
/// `(−J⁻¹ G z, z)` with `J` solved to 1e-10 or better; the second value is the same for the
/// sweep's own velocity correction `−G z / a_P` (SIMPLE's operator).
pub(in super::super) fn schur_rayleigh_quotients(
    p: &CanonicalFluidProblem<'_>,
    u: &[V],
    pressure_values: &[f64],
    q: &[f64],
    z: &[f64],
) -> Result<(f64, f64, f64), Error> {
    let n = u.len();
    let frozen = freeze(p, u, pressure_values, q, None)?;
    let base_residual = residual(p, &frozen, u, pressure_values)?;
    let (laplacian, _) = pressure_schur(p, &frozen.rf, &frozen.rau, false, None)?;
    let blocks = super::super::jacobian::component_operators(
        p,
        &frozen.matrix,
        &frozen.viscosity_gradients,
    )?;
    let operator_error = |e: SolverError| Error::Operator(e.to_string());
    let zero = vec![0.0; n];
    let zero_force = pressure_force(p, &zero, &pressure_gradient(p, &zero)?)?;
    let force = pressure_force(p, z, &pressure_gradient(p, z)?)?;
    let mut rhs = vec![0.0; 3 * n];
    for c in 0..n {
        for k in 0..3 {
            rhs[k * n + c] = -(force[c][k] - zero_force[c][k]);
        }
    }
    let mut velocity = vec![0.0; 3 * n];
    let report = with_plan(ambient_plan(), || {
        let amg = |k: usize| Amg::new(blocks[k].view(), momentum_amg_options(), control());
        let preconditioner = ComponentPreconditioner {
            n,
            factors: [amg(0)?, amg(1)?, amg(2)?],
        };
        let view = frozen.jacobian.view(&p.momentum_jacobian);
        linear::restarted_gmres(
            &mut GmresWorkspace::default(),
            &view,
            Some(&preconditioner),
            &rhs,
            &mut velocity,
            1e-12,
            2000,
            200,
            PreconditionerSide::Right,
        )
    })
    .map_err(operator_error)?;
    assert!(
        report.relative_residual <= 1e-10,
        "momentum solve {report:?}"
    );
    let trial_p = (0..n)
        .map(|c| pressure_values[c] + z[c])
        .collect::<Vec<_>>();
    let w = frozen.continuity_weight;
    let quotient = |change: &dyn Fn(usize) -> V| -> Result<f64, Error> {
        let trial_u = (0..n).map(|c| add(u[c], change(c))).collect::<Vec<_>>();
        let shifted = residual(p, &frozen, &trial_u, &trial_p)?;
        Ok((0..n)
            .map(|c| z[c] * (shifted[3 * n + c] - base_residual[3 * n + c]) / w)
            .sum::<f64>())
    };
    let exact = quotient(&|c| [velocity[c], velocity[n + c], velocity[2 * n + c]])?;
    // The sweep's own correction z_u = −(G z)/a_P: the operator its pressure step stands for.
    let simple = quotient(&|c| std::array::from_fn(|k| rhs[k * n + c] / frozen.diagonal[c]))?;
    let action = spmv(&laplacian, z).map_err(|e| Error::Operator(e.to_string()))?;
    let approximate = z.iter().zip(&action).map(|(a, b)| a * b).sum::<f64>();
    Ok((exact, simple, approximate))
}
