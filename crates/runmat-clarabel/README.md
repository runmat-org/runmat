# runmat-clarabel

`runmat-clarabel` is RunMat's copy of [Clarabel.rs](https://github.com/oxfordcontrol/Clarabel.rs) 0.11.1, the interior-point conic optimization solver by Paul Goulart, Yuwen Chen and contributors. RunMat's `quadprog`, `lsqlin` and `coneprog` builtins, `optimproblem` models with linear and quadratic terms, and the linear steps of `ga` solve their problems with it. The numerical algorithm is upstream's, unchanged. RunMat adds one method, `DefaultSolver::solve_with_progress`, an async solve that awaits a progress callback between iterations so a host can report progress or stop the solve; see [UPSTREAM.md](UPSTREAM.md) for the pinned source, its checksum and the full list of changes.

The library name stays `clarabel`, so upstream code and examples compile unchanged. Most users want the `runmat` CLI or the `runmat` npm package and call the optimization builtins instead. Outside users can use the synchronous Clarabel API as upstream documents it; `solve_with_progress` is a RunMat addition and may change between RunMat releases.

## The solver

__Clarabel.rs__ is a Rust implementation of an interior point numerical solver for convex optimization problems using a novel homogeneous embedding.  Clarabel.rs solves the following problem:

$$
\begin{array}{r}
\text{minimize} & \frac{1}{2}x^T P x + q^T x\\\\[2ex]
 \text{subject to} & Ax + s = b \\\\[1ex]
        & s \in \mathcal{K}
 \end{array}
$$

with decision variables
$x \in \mathbb{R}^n$,
$s \in \mathbb{R}^m$
and data matrices
$P=P^\top \succeq 0$,
$q \in \mathbb{R}^n$,
$A \in \mathbb{R}^{m \times n}$, and
$b \in \mathbb{R}^m$.
The convex set $\mathcal{K}$ is a composition of convex cones.

__For more information see the Clarabel Documentation ([stable](https://clarabel.org) |  [dev](https://clarabel.org/dev)).__

Clarabel is also available in a Julia implementation: [Clarabel.jl](https://github.com/oxfordcontrol/Clarabel.jl).

### Features

* __Versatile__: Clarabel.rs solves linear programs (LPs), quadratic programs (QPs), second-order cone programs (SOCPs) and semidefinite programs (SDPs). It also solves problems with exponential, power cone and generalized power cone constraints. Semidefinite cones need the `sdp` feature and a BLAS/LAPACK source (`sdp-accelerate`, `sdp-mkl`, `sdp-netlib`, ...).
* __Quadratic objectives__: Unlike interior point solvers based on the standard homogeneous self-dual embedding (HSDE), Clarabel.rs handles quadratic objectives without requiring any epigraphical reformulation of the objective.   It can therefore be significantly faster than other HSDE-based solvers for problems with quadratic objective functions.
* __Infeasibility detection__: Infeasible problems are detected using a homogeneous embedding technique.

## Usage

```toml
[dependencies]
runmat-clarabel = "0.7"
```

```rust
use clarabel::algebra::*;
use clarabel::solver::*;

let P = CscMatrix::from(&[[6., 0.], [0., 4.]]);
let q = vec![-1., -4.];
let A = CscMatrix::from(&[
    [1., -2.], // equality constraint
    [1., 0.],  // upper bounds
    [0., 1.],
    [-1., 0.], // lower bounds
    [0., -1.],
]);
let b = vec![0., 1., 1., 1., 1.];
let cones = [ZeroConeT(1), NonnegativeConeT(4)];

let mut solver = DefaultSolver::new(&P, &q, &A, &b, &cones, DefaultSettings::default()).unwrap();
solver.solve();
println!("x = {:?}", solver.solution.x);
```

More examples are in `examples/rust`. The upstream [Clarabel documentation](https://clarabel.org) covers settings, cone types and the Python interface.

## Citing
```
@misc{Clarabel_2024,
      title={Clarabel: An interior-point solver for conic programs with quadratic objectives}, 
      author={Paul J. Goulart and Yuwen Chen},
      year={2024},
      eprint={2405.12762},
      archivePrefix={arXiv},
      primaryClass={math.OC}
}
```

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs, including the optimization builtins this solver backs.

- Product page: https://runmat.com/math/optimization
- Docs: https://runmat.com/docs/math
- Repository: https://github.com/runmat-org/runmat
- Upstream: https://github.com/oxfordcontrol/Clarabel.rs

## License

`runmat-clarabel` is licensed under the Apache License 2.0, the license of the upstream Clarabel.rs it derives from; see [LICENSE.md](LICENSE.md). Copyright remains with the upstream contributors. The rest of RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
