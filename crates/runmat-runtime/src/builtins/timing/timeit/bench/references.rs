//! Computers RunMat measured with the `bench` tasks. Each row is the fastest
//! of repeated `t = bench(N)` runs per task, in seconds, measured with the
//! release CLI named in `measured_with`. Replace a row only with a new
//! measurement; never derive one.

/// One measured reference computer.
#[derive(Debug, Clone, Copy)]
pub struct BenchReference {
    /// Operating system and hardware, in plain words.
    pub label: &'static str,
    /// The RunMat build and method that produced the row.
    pub measured_with: &'static str,
    /// LU, FFT, ODE, Sparse, 2-D and 3-D, in seconds.
    pub times: [f64; 6],
}

pub const BENCH_REFERENCES: &[BenchReference] = &[BenchReference {
    label: "Linux cloud VM, 32 vCPU x86-64, 256 GB, no display",
    measured_with:
        "PLACEHOLDER: not yet measured; replace with the release CLI measurement before publishing",
    times: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
}];
