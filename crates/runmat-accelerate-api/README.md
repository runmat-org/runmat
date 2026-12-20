# runmat-accelerate-api

`runmat-accelerate-api` defines the contract between RunMat and its GPU providers. It holds the `AccelProvider` trait that a backend implements, the `GpuTensorHandle` that RunMat values store for device-resident arrays, and the provider registry the runtime uses to find the active provider. It also carries what the runtime and providers exchange around a computation: device inventory and information, precision and class metadata on handles, residency marks and cleanup, numeric upload and readback ownership, auto-offload and workgroup hints, provider telemetry, and request types for operations such as fused elementwise and reduction kernels, matrix multiply, covariance, IIR filters, spectral transforms, sparse operations and random numbers. With the `wgpu` feature it exposes wgpu buffers and contexts to crates that share the device.

Crates that hold or pass GPU arrays without running kernels, such as `runmat-value`, `runmat-plot`, `runmat-mex` and `runmat-telemetry`, depend on this crate alone and stay independent of the GPU implementation in `runmat-accelerate`.

This crate is part of RunMat's GPU math layer; most users want the `runmat` CLI or the `runmat` npm package instead. Its API is not stable for outside use.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs. RunMat, CompileCAD and RunPhysics share this GPU math layer.

- Product page: https://runmat.com/runtime/gpu
- Docs: https://runmat.com/docs/runtime/gpu/wgpu
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
