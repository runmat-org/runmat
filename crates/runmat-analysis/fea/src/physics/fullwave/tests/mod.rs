//! Validation of the full-wave solver. `transmission_line` runs in the ordinary suite
//! (closed forms on a parallel-plate TEM line); `antenna` holds the qualification cases
//! (dipole, dipole over ground, patch, V09 screen), which are `#[ignore]`d for their run
//! time and run with `--ignored`.
mod antenna;
mod far_field;
mod iterative;
mod loss;
mod patch;
mod phone;
mod transmission_line;
mod wave_ports;
