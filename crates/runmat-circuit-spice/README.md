# runmat-circuit-spice

`runmat-circuit-spice` simulates CompileCAD circuit designs. It writes a SPICE deck from an elaborated design and its part pool: each component becomes its part's subcircuit or a primitive from its parameters, stimuli become sources between nets, and optional zero-volt sense sources make every pin current, and so device power, exact for any model. `study` runs a design's `simulation` section (operating point, DC sweep, AC, transient, noise, temperature sweeps and Monte Carlo over component tolerances) and `report` returns one JSON report for both the agent's `design.simulate` tool and the desktop app's simulation pane.

Engines plug in through the `SpiceEngine` trait. The native engine runs `runmat-circuit-sim`. The `ngspice` module loads the ngspice shared library at run time when it is installed; nothing links to it. `fake::FakeEngine` solves resistive DC circuits exactly for tests. `power_map` turns an operating point into per-component dissipation, the power input of a board study in CompileCAD.

This crate is part of RunMat's electrical CAD layer; most users want CompileCAD instead. Its API changes between releases and is not stable for outside use.

## Part of CompileCAD

CompileCAD runs circuit simulations from the desktop app, the browser, the command line and the agent, on the same `.circuit` files that hold the schematic.

- Product: https://compilecad.com/#electrical
- Docs: https://compilecad.com/docs/ecad/guides/run-a-simulation and https://compilecad.com/docs/ecad/circuit/simulation
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
