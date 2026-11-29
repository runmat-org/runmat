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
    label: "Linux cloud VM, 32 vCPU AMD EPYC 7B13, 256 GB, no display",
    measured_with: "RunMat 0.7.3 development release CLI (design/073-devtools8 e85a59e839), \
        headless (drawnow completes without presenting), fastest of t = bench(5), 2026-11-29",
    times: [0.1247, 0.0231, 9.9406, 0.0212, 0.7213, 0.0514],
}];
