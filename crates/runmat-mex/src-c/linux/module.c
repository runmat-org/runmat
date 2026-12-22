// Some classic Matrix modules also declare libmat.so without using
// MAT-file functions. No file API is provided. Resolve eagerly so a
// module requiring any such function fails before its gateway is called.
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>

extern const char *runmatResolveGateway(void *, const char *);
static void *module;
static char *module_name;

__attribute__((visibility("default")))
const char *runmatOpenMatrixModule(const char *path, const char *name) {
    module_name = strdup(name);
    if (!module_name) return "could not allocate module name";
    module = dlopen(path, RTLD_LOCAL | RTLD_NOW);
    if (!module) {
        const char *error = dlerror();
        return error ? error : "failed to load Matrix module";
    }
    return runmatResolveGateway(module, module_name);
}

__attribute__((destructor)) static void close_module(void) {
    if (module) dlclose(module);
    free(module_name);
}
