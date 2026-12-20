# runmat-mex

`runmat-mex` runs MEX functions in RunMat. It implements the MATLAB-compatible C Matrix and C MEX APIs, the Fortran Matrix and MEX APIs, the C++ MEX and Data API, and the GPU array API (`mxGPUArray`), and ships the matching headers in `include/` (`mex.h`, `matrix.h`, `fintrf.h`, `mex.hpp`, `gpu/mxGPUArray.h` and others). The crate parses `mex` build arguments and compiles C, C++, Fortran and CUDA sources into modules (`MexBuild`), loads modules and calls their entry points (`MexModule`, `MexInvocation`), and converts between `mxArray` and RunMat values (`value_to_mx`, `value_from_mx`). Compatible arrays share the RunMat host allocation for the length of a call; other layouts go through explicit conversions. Each module image has one in-process owner; other RunMat sessions run the same module in an isolated extension host with its own copy of the library. MEX loading is native only.

`compatibility` lists every API symbol with its availability (`C_MEX_API`, `C_MATRIX_API`, `FORTRAN_MEX_API`, `FORTRAN_MATRIX_API`, `GPU_MATRIX_API`), so callers can check which functions a module may use.

This crate is part of RunMat's interop layer; most users build and call MEX files from MATLAB-syntax code in the `runmat` CLI or RunMat Desktop and set `foreign.mex` options in their settings. Its API is not stable for outside use.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs and calls into Python, Java, C, C++, Fortran and MEX code.

- Product page: https://runmat.com/runtime/interop
- Docs: https://runmat.com/docs/interop/mex
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
