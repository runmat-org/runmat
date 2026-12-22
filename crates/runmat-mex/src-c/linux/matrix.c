// The host binding, error target, locks and exit handler belong to a
// single extension in a dedicated loader namespace.
// Use public visibility for the Matrix and MEX declarations only.
#include "mex.h"
static const char *module_name;
#define RUNMAT_MEX_FUNCTION_NAME module_name
#include "../runmat_mex_support.c"

typedef void (*Gateway)(int, mxArray **, int, const mxArray **);
static Gateway gateway;

RUNMAT_MEX_HOST_EXPORT void runmatSetGateway(Gateway entry, const char *name) {
    gateway = entry;
    module_name = name;
}

void mexFunction(int nlhs, mxArray **lhs, int nrhs, const mxArray **rhs) {
    gateway(nlhs, lhs, nrhs, rhs);
}
