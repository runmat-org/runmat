# runmat-constraint

`runmat-constraint` solves 2D sketch constraints and 3D assembly mates for CompileCAD. A `System` holds points, lines, circles, arcs, ellipses, B-splines and NURBS, rigid bodies and mate connectors, and the constraints between them. `solve` places recognized rigid clusters directly, splits the rest with a Dulmage–Mendelsohn decomposition and solves each block with damped Newton steps, Levenberg–Marquardt or Powell's dog leg, using exact Jacobians from forward-mode automatic differentiation. The `SolveReport` gives the degrees of freedom, redundant and conflicting constraints, and per-entity DOF. `drag` moves chosen variables toward a target while the constraints hold.

The same system and options give bit-identical values, iteration counts and diagnostics: the solver uses no hash maps, no threads and fixed iteration orders. Its only dependency is `serde` (default feature `serde`), which serializes reports and options.

This crate is part of RunMat's CAD layer; `runmat-cad` calls it for sketches and mates, and most users want CompileCAD instead. Its API changes between releases and is not stable for outside use.

## Example

```rust
use runmat_constraint::*;

let mut s = System::new();
let a = s.point2(0.0, 0.0);
let b = s.point2(9.0, 1.0);
let l = s.line(a, b).unwrap();
s.constrain(Constraint::Fix(a)).unwrap();
s.constrain(Constraint::Horizontal(l)).unwrap();
s.constrain(Constraint::Length { line: l, value: 10.0 }).unwrap();

let report = solve(&s, &SolveOptions::default());
assert_eq!(report.status, Status::WellDefined);
assert!((report.values[s.entity_vars(b)[0].index()] - 10.0).abs() < 1e-9);
```

## Part of CompileCAD

CompileCAD models parts, assemblies, drawings and circuit boards as text files; this solver runs every sketch and mate in them.

- Product: https://compilecad.com
- Docs: https://compilecad.com/docs/mcad/part/sketches and https://compilecad.com/docs/mcad/assembly/mates
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
