# runmat-java

`runmat-java` lets RunMat code call Java. It finds a JVM installation (`discover_jvm`), starts the JVM through JNI, keeps the session's layered classpath, selects among overloaded constructors and methods by reflection and conversion cost, invokes them on a dedicated Java lane with callbacks back into RunMat, and tracks Java objects as RunMat handles in a `JavaObjectRegistry`. Java exceptions come back as `JavaException` values with their Java stack frames. The crate also identifies JAR artifacts so packages and cluster bundles can carry them. Conversion between Java values and RunMat values, and the session policy, stay in `runmat-runtime`. Java interop is native only; the WebAssembly build does not include it.

This crate is part of RunMat's interop layer; most users call Java from MATLAB-syntax code in the `runmat` CLI or RunMat Desktop and configure it with the `foreign.java` settings (`home`, `classpath`, `options`, version bounds). Its API is not stable for outside use.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs and calls into Python, Java, C, C++, Fortran and MEX code.

- Product page: https://runmat.com/runtime/interop
- Docs: https://runmat.com/docs/interop/java
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
