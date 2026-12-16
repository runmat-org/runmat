# runmat-python

`runmat-python` lets RunMat code call CPython. It discovers a Python installation (`discover_python`), loads the interpreter's stable ABI dynamically, so RunMat does not link against one Python version, runs Python work on a dedicated interpreter lane, and tracks Python objects as RunMat handles. Python exceptions come back as `PythonError` values with their Python frames. `PythonValue` and `PythonArray` describe values crossing the boundary, including buffer-backed arrays, datetimes and timedeltas. Python can run in process or out of process (`PythonExecutionMode`). The crate also identifies installed wheels and module paths so packages and cluster bundles can reproduce an environment. Conversion to and from RunMat values and the runtime policy stay in `runmat-runtime`. Python interop is native only; the WebAssembly build does not include the interpreter session.

This crate is part of RunMat's interop layer; most users call Python from MATLAB-syntax code in the `runmat` CLI or RunMat Desktop and configure it with the `foreign.python` settings (`executable`, version bounds, `execution_mode`, `module_paths`). Its API is not stable for outside use.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs and calls into Python, Java, C, C++, Fortran and MEX code.

- Product page: https://runmat.com/runtime/interop
- Docs: https://runmat.com/docs/interop/python
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
