# runmat-circuit-sim

`runmat-circuit-sim` is CompileCAD's circuit simulator, a SPICE-class engine written from the published algorithms. It parses SPICE netlists (`.model`, nested `.subckt` with parameters, `.param` expressions, `.include`, `.lib`, `.options`, `.ic`, `.nodeset`) and runs operating point, DC sweep, AC small-signal, noise and transient analyses with modified nodal analysis on a sparse LU. Operating points use damped Newton with gmin and source stepping; transients use trapezoidal or Gear-2 integration with truncation-error step control. Monte Carlo tolerance runs use every core with a deterministic seed per run, and each run reports its measured operation counts.

Devices: R, C, L and mutual inductance; independent sources with `PULSE`, `SIN`, `EXP` and `PWL`; linear and `POLY` controlled sources; diodes; Gummel–Poon bipolar transistors; MOSFET levels 1, 2 and 3; voltage- and current-controlled switches; ideal and macromodel op-amps. `measure` evaluates `.meas`-style measurements on results.

This crate is part of RunMat's electrical CAD layer, where `runmat-circuit-spice` runs it on designs; most users want CompileCAD instead. Its API changes between releases and is not stable for outside use.

## Example

```rust
use runmat_circuit_sim::{simulate, Analysis, Design, TranSpec};

let deck = "rc\nV1 in 0 PULSE(0 1 0 1n 1n 1 2)\nR1 in out 1k\nC1 out 0 1u\n";
// The closure resolves `.include` and `.lib` names to netlist text.
let design = Design::from_netlist(deck, &|_| None)?;
let outcome = simulate(
    &design,
    &Analysis::Tran(TranSpec { tstep: 10e-6, tstop: 5e-3, tstart: 0.0, tmax: None, uic: false }),
)?;
let wave = outcome.result.real().unwrap();
let v_out = wave.at("v(out)", 1e-3); // about 0.632 V, one time constant in
```

## Part of CompileCAD

CompileCAD runs this engine on the simulation sections of `.circuit` designs, from the desktop app, the browser, the command line and the agent.

- Product: https://compilecad.com/#electrical
- Docs: https://compilecad.com/docs/ecad/guides/run-a-simulation and https://compilecad.com/docs/ecad/circuit/simulation
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
