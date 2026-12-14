# Simulation usage accounting

Simulation is unmetered on every plan, and every license includes local
simulation. Local runs mesh and solve offline, with no allowance, sign-in or
connection to RunMat Server. Each run still measures the work it does and
reports it, so you can compare runs and size larger jobs.

Usage accounting measures that work as the floating-point operations the run performs:
meshing, assembly, solvers and result recovery. The same algorithm on the same
model counts the same work however fast it runs, on however many cores or GPUs.
The count does not measure physical quantities, CAD dimensions, accuracy or
elapsed time. It depends on the physics, mesh, load cases, iterations and
numerical algorithms; geometry alone does not determine it.

## The unit

Usage is counted in GFLOP. One GFLOP is exactly 1,000,000,000 measured
floating-point operations. GFLOP measures an amount of work; GFLOP/s measures
speed and is not the unit of the count.

Larger amounts display on decimal scales of the same count:

| Display unit | Operations |
| --- | ---: |
| GFLOP | 1,000,000,000 |
| TFLOP | 1,000,000,000,000 |
| PFLOP | 1,000,000,000,000,000 |

2,500 GFLOP and 2.5 TFLOP describe the same work. Usage accounting stores the exact integer
count; the decimal display does not round it.

## What is counted

Each numerical step counts the operations of a defined reference algorithm. The
count does not come from hardware instruction counters or from elapsed time.

| Operation | Measured operations |
| --- | ---: |
| Real addition, subtraction, multiplication or division | 1 each |
| Fused multiply-add | 2 |
| Real square root or transcendental function (`sqrt`, `exp`, `log`, `pow`, `atan2`, …) | 1 per evaluation |
| Complex arithmetic | Its real operations, for example 6 for a complex multiplication |
| Vector, SIMD or GPU arithmetic | The operations for each active element |

Single and double precision count the same. Parallel execution and instruction
fusion add nothing. A different algorithm or a different number of iterations on
the same model can do a different amount of work, and the count reflects it.

Metered steps follow reference schedules. For example, a real dot product
of length n counts 2n − 1, and each conjugate-gradient iteration counts its
matrix application, preconditioner application, dot products and vector updates.
[How each operation is counted](./usage-accounting-reference.md) lists the
schedules for meshing predicates, sparse factorizations and substitutions,
iterative solvers, result recovery and transient integration, and which
schedules are still being written before accounting version 1 is published.

## What is not counted

- OCCT CAD preparation and tessellation (excluded from accounting version `rsua-1`).
- In release 0.7.0 (`rsua-1`), two kinds of kernel whose pivoting or iteration has no
  approved reference schedule yet: sparse LU and Bunch–Kaufman factorizations and
  their substitutions, and the modal and buckling eigen kernels (dense symmetric
  eigen-decomposition, Lanczos and LOBPCG iteration, shift selection and eigenpair
  postprocessing). The solutions are still produced. The matrix applications,
  vector operations, preconditioners, LLT and LDLT solves and assembly around
  them are counted.
- Integer arithmetic, comparisons, memory movement, communication and waiting. Some
  meshing work is therefore uncounted; the accounting assigns it no conversion weight.
- Input validation, field-shape checks and diagnostic formatting.
- Loading, viewing or copying a result that already exists.
- Ordinary math execution outside a simulation run.

Memory, CPU capacity and wall-time limits come from the machine that runs the
study and are separate from the operation count. The number of machines one
cluster run can spread across is a plan entitlement, separate from this count.

## Reuse, cancellations and retries

Reusing an existing output does not count its construction again. New work that
uses it is counted. Solving a new load case on an existing mesh counts the new
assembly and solve, not the mesh. Applying an existing factorization to another
right-hand side counts the substitutions, not the factorization.

Work is counted when a step completes:

- A step that is refused before it starts counts nothing.
- A step that fails before it produces a result counts nothing for that step.
  Steps completed earlier keep their count.
- Cancelling after a step completes does not erase that step's count.
- An iterative solve that converges early counts only the iterations it ran.
  Unused maximum iteration counts are never counted.

## Estimates

A pre-run estimate is not the measured count. Adaptive meshing, nonlinear
convergence and iterative solves can need more work than planned. No estimate or
count refuses a local run.

## Usage receipts

Each run can report a usage receipt with:

- the accounting version;
- the run identity;
- completed work by category, such as meshing, assembly, factorization and
  solver iterations;
- the exact total operations.

Accounting versions stay published so past receipts can be read under the rules
they were counted with. Published example totals come from actual runs.

## How each operation is counted

The per-algorithm schedules (meshing predicates, sparse LLT and LDLT, iterative
solvers, structural result recovery and transient integration) are in
[How each operation is counted](./usage-accounting-reference.md).

## Read next

- [How each operation is counted](./usage-accounting-reference.md)
- [Declarations](./language/reference/declarations.md)
