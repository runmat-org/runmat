// Some classic Matrix modules also declare libmat.so without using
// MAT-file functions. No file API is provided. Resolve eagerly so a
// module requiring any such function fails before its gateway is called.
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>

extern const char *runmatResolveGateway(void *, const char *);
static void *module;
static void *cxx_runtime;
static char *module_name;

__attribute__((visibility("default")))
const char *runmatOpenMatrixModule(const char *path, const char *name,
                                   const char *runtime) {
    module_name = strdup(name);
    if (!module_name) return "could not allocate module name";
    // Load a caller-selected C++ runtime in this extension's namespace only.
    // Its SONAME then satisfies the module's dependency even when the search
    // path contains another libstdc++. Do not alter the driver's environment.
    if (runtime && *runtime) {
        if (*runtime != '/')
            return "RUNMAT_MEX_LIBSTDCXX must be an absolute path to libstdc++.so.6";
        cxx_runtime = dlopen(runtime, RTLD_LOCAL | RTLD_NOW);
        if (!cxx_runtime) {
            const char *error = dlerror();
            return error ? error : "cannot open RUNMAT_MEX_LIBSTDCXX";
        }
    }
    module = dlopen(path, RTLD_LOCAL | RTLD_NOW);
    if (!module) {
        const char *error = dlerror();
        return error ? error : "failed to load Matrix module";
    }
    return runmatResolveGateway(module, module_name);
}

__attribute__((destructor)) static void close_module(void) {
    if (module) dlclose(module);
    if (cxx_runtime) dlclose(cxx_runtime);
    free(module_name);
}
