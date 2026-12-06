//! `runmat_core_surface_host` selects the session's selected-surface app
//! host entry points: the browser session (`wasm32`) and a native embedding
//! host built with `surface-host` (Desktop).
use std::env;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(runmat_core_surface_host)");
    let wasm = env::var("CARGO_CFG_TARGET_ARCH").is_ok_and(|arch| arch == "wasm32");
    if wasm || env::var_os("CARGO_FEATURE_SURFACE_HOST").is_some() {
        println!("cargo:rustc-cfg=runmat_core_surface_host");
    }
}
