---
description: Call existing Python, C and C++, Java and Fortran libraries from RunMat instead of rewriting them. Choose the interop route for a library, and use it from MATLAB code and from Engineering Model Language (EML) files.
keywords: [interop, Python, C, C++, Java, Fortran, MEX, loadlibrary, calllib, shared library, existing code]
---
# When to use interop

Interop lets RunMat code call a library written in another language. Use it when a library already does the work: a sizing routine in Python, a vendor's C library, a Java client, a validated Fortran solver. Call it as it is, and keep its tests and its owners, instead of porting it to MATLAB syntax.

MATLAB-syntax code (`.m` files) calls a library directly. Engineering Model Language (EML) files call MATLAB functions, so a part, a circuit or a study reaches a library through a short `.m` wrapper function.

```mermaid
flowchart TB
    eml["EML file: .part, .circuit, .fea, …"] --> wrapper[".m wrapper function"]
    m[".m script or function"] --> lib
    wrapper --> lib["Python, C or C++, Java or Fortran library"]
```

## Choose a route

| Library | Route | Page |
|---|---|---|
| A Python module or package | `py.<module>.<name>`, `pyrun`, `pyrunfile` | [Python](/docs/interop/python) |
| A C or C++ shared library with a C header | `loadlibrary` and `calllib`, or the `clib.*` namespace | [C and C++ libraries](/docs/interop/c-and-cpp) |
| C, C++ or CUDA source written against the MEX API | `mex` builds a module that RunMat calls by name | [MEX functions](/docs/interop/mex) |
| Java classes on a classpath | Java objects and methods called by name | [Java](/docs/interop/java) |
| Fortran source or a Fortran library | A Fortran MEX gateway, or `loadlibrary` for routines exported with `bind(C)` | [Fortran](/docs/interop/fortran) |

Interop runs on native hosts: RunMat Desktop and the `runmat` command line, and remote workers that host native code. Each page describes its limits for compiled programs, remote runs and the browser.

When Python, a MEX file or a native library runs in its own process, that process ends with the RunMat program that started it. If RunMat is closed or killed during a call, the call has one second to end by itself, and then its process ends. A file that the call was writing at that moment can be incomplete, so write to a temporary file and rename it when it is complete.

## Read next

- [Using interop from EML](/docs/interop/from-eml): a part and a study that call libraries through `.m` wrappers.
- [Python](/docs/interop/python)
