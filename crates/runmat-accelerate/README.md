# runmat-accelerate

`runmat-accelerate` runs RunMat array math on GPUs. It reads an acceleration graph (`AccelGraph`) of the compiled program's array operations, fuses chains of elementwise operations and reductions into single kernels, keeps arrays resident on the device between operations, and decides per operation whether to offload work automatically (auto-offload), using thresholds it can calibrate against the device. It ships a wgpu provider with WGSL kernels that runs on Vulkan, Metal and DirectX 12 natively, can fall back to OpenGL, and uses WebGPU in the browser. An in-process CPU provider serves hosts without a usable GPU, and an optional CUDA driver provider (`cuda` feature) registers ahead of wgpu when the driver is present. `placement_report` and `auto_offload_report` explain where each operation ran and why.

This crate is part of RunMat's GPU math layer; most users want the `runmat` CLI or the `runmat` npm package and control acceleration with the `accelerate` settings (`enabled`, `provider`, `auto_offload`, `allow_inprocess_fallback`). Its API is not stable for outside use.

## Hosts

A host calls `initialize_acceleration_provider_with(&AccelerateInitOptions { .. })` once at startup. The options choose the provider (`Auto`, `Wgpu` or `InProcess`), the wgpu power preference, whether the in-process fallback is allowed, and the auto-offload policy. `reinitialize_acceleration_provider_with` applies new options later. `configure_auto_offload` changes the offload policy alone.

## Cargo features

- `wgpu`: the wgpu provider and its shader toolchain. Hosts that want GPU execution enable it.
- `cuda`: the CUDA driver provider, loaded at run time with `libloading` (native only).
- `rocm`, `metal`, `vulkan`, `opencl`: reserved names with no backend behind them. Metal and Vulkan are reached through the `wgpu` feature.

The `wgpu_profile` binary profiles the wgpu provider on a native host.

The provider trait and GPU tensor handle types that other crates program against live in `runmat-accelerate-api`.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs. RunMat, CompileCAD and RunPhysics share this GPU math layer.

- Product page: https://runmat.com/runtime/gpu
- Docs: https://runmat.com/docs/runtime/gpu
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
