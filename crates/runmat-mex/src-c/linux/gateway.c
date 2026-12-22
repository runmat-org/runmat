#include <dlfcn.h>
#include "matrix.h"

typedef void (*Gateway)(int, mxArray **, int, const mxArray **);
extern void runmatSetGateway(Gateway, const char *);

__attribute__((visibility("default")))
const char *runmatResolveGateway(void *module, const char *name) {
    dlerror();
    Gateway gateway = (Gateway)dlsym(module, "mexFunction");
    if (!gateway) {
        const char *error = dlerror();
        return error ? error : "missing mexFunction";
    }
    runmatSetGateway(gateway, name);
    return NULL;
}
