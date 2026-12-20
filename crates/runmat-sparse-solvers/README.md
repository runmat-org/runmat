# runmat-sparse-solvers

`runmat-sparse-solvers` is the sparse linear algebra layer behind RunPhysics finite element solves and RunMat's sparse builtins, such as `pcg` and `gmres`. It works on plain slices and its own matrix types, with no dependency on RunMat runtime values. It provides:

- storage: `CsrMatrix` / `CsrRef` (compressed sparse rows, real or complex), `BsrMatrix` for vector degrees of freedom, and `TripletBuilder` for assembly;
- threaded kernels with fixed reduction orders (`par`), so results are bitwise identical for every thread count;
- direct factorizations (`direct`): supernodal Cholesky, LDLᵀ with dynamic regularization, Bunch–Kaufman LBLᵀ for symmetric indefinite systems, LU and QR on faer, with AMD and multilevel nested dissection orderings, reusable symbolic analysis and memory estimates before numeric work;
- Krylov methods (`krylov`): PCG, MINRES, GMRES(m)/FGMRES and BiCGStab for real and complex systems;
- preconditioners (`precond`): Jacobi and block Jacobi, ILU(0), ILUT, smoothed-aggregation algebraic multigrid with near-nullspace modes, auxiliary-space (curl-curl) and additive Schwarz;
- eigensolvers (`eigen`): shift-invert block Lanczos with thick restart and Sturm checks, and LOBPCG, for generalized symmetric problems such as modal and buckling analysis;
- an automatic direct or iterative `policy` with explicit overrides.

Work runs on the caller's installed Rayon pool (see `runmat-cpu-execution`). The crate never creates a global pool; outside an admitted pool everything runs serially.

This crate is part of RunPhysics, RunMat's simulation product, and also serves the RunMat runtime. Most users want RunPhysics, or RunMat's sparse functions, instead. The API is internal to RunMat: it changes between releases without notice and is not stable for outside use.

## Example

Factor a symmetric positive definite matrix with sparse Cholesky and solve in place:

```rust
use runmat_sparse_solvers::direct::{DirectOptions, DirectSolver, FactorKind};
use runmat_sparse_solvers::{SolveControl, SolverResult, TripletBuilder};

fn solve() -> SolverResult<Vec<f64>> {
    // 1-D Laplacian: 2 on the diagonal, -1 on both off-diagonals.
    let n = 5;
    let mut t = TripletBuilder::new(n, n);
    for i in 0..n {
        t.push(i, i, 2.0);
        if i + 1 < n {
            t.push(i, i + 1, -1.0);
            t.push(i + 1, i, -1.0);
        }
    }
    let a = t.build();

    let options = DirectOptions::new(FactorKind::Cholesky);
    let solver = DirectSolver::<f64>::new(a.as_ref().into(), options, SolveControl::NONE)?;
    let mut x = vec![1.0; n]; // right-hand side, overwritten with the solution
    solver.solve_in_place(&mut x, 1)?;
    Ok(x)
}
```

## Part of RunPhysics

RunPhysics runs finite element and multiphysics studies on exact CAD geometry. It shares one runtime, matrix and GPU math layer, parallel and distributed execution layer, and sign-in with RunMat and CompileCAD.

- Product: https://runphysics.com
- Docs: https://runphysics.com/docs/simulation/solves
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
