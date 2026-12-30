// Some classic gateways link libeng even though they use only the Matrix
// and MEX APIs. Export no symbols. RTLD_NOW must reject actual Engine calls.
typedef int runmat_no_engine_exports;
