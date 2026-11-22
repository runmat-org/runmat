// Linked into the sidecar by Emscripten. Calls carry only a cancellation bit
// or the UTF-8 bytes of one progress event; neither callback evaluates code.
addToLibrary({
  runmat_fea_is_cancelled: () => globalThis.__runmatFeaCancelled?.() ? 1 : 0,
  runmat_fea_emit_progress__deps: ["$UTF8ToString"],
  runmat_fea_emit_progress: (ptr, len) => {
    globalThis.__runmatFeaProgress?.(UTF8ToString(ptr >>> 0, len >>> 0));
  },
});
