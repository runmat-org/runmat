# runmat-native-ffi

`runmat-native-ffi` lets RunMat code call functions in C shared libraries. It describes a library's symbols as portable metadata (prototypes, structures, enumerations, type aliases, calling conventions, and pointer direction and ownership), prepares that metadata from C headers by running `clang` (`prepare_header`, `prepare_native_interface`), validates and normalizes it, loads the library (`LoadedLibrary`), and calls symbols through `libffi` (`invoke_symbol`), including callbacks into RunMat and pointer arguments that outlive one call (`NativePointer`). Prepared interfaces can be bundled with a content identity so packages and cluster bundles carry them. Metadata types build on every target; loading and calling are native only and sit behind small audited `unsafe` boundaries.

This crate is part of RunMat's interop layer; most users load C and C++ libraries from MATLAB-syntax code in the `runmat` CLI or RunMat Desktop instead. Its API is not stable for outside use.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs and calls into Python, Java, C, C++, Fortran and MEX code.

- Product page: https://runmat.com/runtime/interop
- Docs: https://runmat.com/docs/interop/c-and-cpp
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
