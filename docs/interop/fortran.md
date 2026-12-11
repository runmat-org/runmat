---
description: Call Fortran code from RunMat. Build a Fortran MEX gateway with mex, or load a Fortran library whose routines are exported with bind(C) through loadlibrary and calllib.
keywords: [Fortran, Fortran MEX, fintrf.h, gfortran, bind(C), iso_c_binding, loadlibrary, calllib, legacy code]
---
# Fortran

RunMat calls Fortran code two ways. A Fortran MEX gateway is a `mexFunction` subroutine that RunMat builds with `mex` and calls by name. A Fortran library whose routines are exported with `bind(C)` loads through `loadlibrary` and `calllib`, with a C header that declares them. Use a gateway when you write the entry point; use `loadlibrary` when the library already exists and exports C names.

## A Fortran MEX gateway

Save this gateway as `times_two.F`. It doubles every element of a double array:

```fortran
#include "fintrf.h"
      subroutine mexFunction(nlhs, plhs, nrhs, prhs)
      implicit none
      integer nlhs, nrhs
      mwPointer plhs(*), prhs(*)
      mwPointer mxGetDoubles, mxCreateDoubleMatrix
      mwPointer mxGetM, mxGetN
      mwSize m, n, count
      integer*4 mxIsDouble
      real*8, allocatable :: values(:)

      if (nrhs .ne. 1 .or. nlhs .gt. 1) then
         call mexErrMsgIdAndTxt('Example:TimesTwo:Arguments',
     +        'Expected one double input and one output.')
      endif
      if (mxIsDouble(prhs(1)) .eq. 0) then
         call mexErrMsgIdAndTxt('Example:TimesTwo:Type',
     +        'Expected a double input.')
      endif
      m = mxGetM(prhs(1))
      n = mxGetN(prhs(1))
      count = m * n
      allocate(values(count))
      call mxCopyPtrToReal8(mxGetDoubles(prhs(1)), values, count)
      values = 2.0d0 * values
      plhs(1) = mxCreateDoubleMatrix(m, n, mxREAL)
      call mxCopyReal8ToPtr(values, mxGetDoubles(plhs(1)), count)
      deallocate(values)
      end
```

Build it and call it from a RunMat session:

```matlab
mex("times_two.F")
y = times_two([3.5 -2 1])
```

```text
y =
     7    -4     2
```

From the shell, `runmat mex -o times_two times_two.F` builds the same module. The build writes the module and its `.runmat.json` manifest beside the source; keep them together.

### Toolchain and API

- Fortran sources are `.f`, `.for`, `.f77`, `.f90`, `.f95`, `.f03` and `.f08` files. `.F`, as in the example, is fixed-form source that `gfortran` preprocesses, so `#include "fintrf.h"` works. The compiler is `FC`, then `F77`, otherwise `gfortran`. Fixed-form suffixes keep fixed-form compilation.
- Fortran gateways need a GNU-compatible `gfortran` ABI. They run on macOS and Linux; Windows rejects the GNU Fortran ABI before compilation.
- The default API is `-R2017b`: native-width `mwSize` and `mwIndex`, and separate real and imaginary buffers.
- Gateways include `fintrf.h`. RunMat preserves Fortran calling conventions, character arguments for callbacks and diagnostics, Fortran container indexing, the dense copy helpers (`mxCopyPtrToReal8`, `mxCopyReal8ToPtr` and the others), separate and interleaved complex values, native handles, sparse CSC data, lifecycle callbacks, and the 32-bit `-compatibleArrayDims` contract.
- A module can mix C and Fortran sources: RunMat compiles each translation unit with its own driver and links once with `gfortran`. Fortran and CUDA gateways cannot be combined in one module.

[MEX functions](/docs/interop/mex) covers the rest of the build: options, manifests, module state, isolation, packages, standalone programs and remote runs. All of it applies to Fortran modules.

## A Fortran library through `loadlibrary`

A routine written with `bind(C)` has a C name and C argument passing, so RunMat loads it like a C library. This routine computes the amplitude ratio of a damped oscillator at several frequencies:

```fortran
! A routine from an existing Fortran library, exported with a C name.
subroutine damped_amplitude(n, freq, fn, zeta, amp) bind(C, name="damped_amplitude")
  use iso_c_binding, only: c_int, c_double
  integer(c_int), value :: n
  real(c_double), intent(in) :: freq(n)
  real(c_double), value :: fn, zeta
  real(c_double), intent(out) :: amp(n)
  real(c_double) :: r
  integer :: i
  do i = 1, n
    r = freq(i) / fn
    amp(i) = 1.0d0 / sqrt((1.0d0 - r * r)**2 + (2.0d0 * zeta * r)**2)
  end do
end subroutine damped_amplitude
```

Build it as a shared library and write a C header that declares the routine:

```sh
gfortran -shared -fPIC -o libdamping.so damping.f90
```

```c
void damped_amplitude(int n, const double *freq, double fn, double zeta, double *amp);
```

Load the library, pass an output buffer with `libpointer`, and read the result:

```matlab
loadlibrary("./libdamping.so", "damping.h", "alias", "damping");
freq = [10 50 100 200];
out = libpointer("doublePtr", zeros(1, 4));
calllib("damping", "damped_amplitude", int32(4), freq, 100, 0.05, out);
amp = out.Value
unloadlibrary("damping");
```

```text
amp =
     1.0100     1.3304    10.0000     0.3326
```

On macOS the library file is `libdamping.dylib`. [C and C++ libraries](/docs/interop/c-and-cpp) covers prepared interfaces, `clib.*` calls, callbacks and trust settings, which apply to Fortran libraries the same way.

## Read next

- [Using interop from EML](/docs/interop/from-eml): a study whose load comes from a Fortran gateway.
- [MEX functions](/docs/interop/mex)
