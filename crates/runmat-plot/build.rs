//! `runmat_plot_surface` selects the selected-surface renderer (`web`): the
//! Figure renderer that owns one host surface, paints app controls and takes
//! their input. The browser build (`wasm32` with `web`) has it, and a native
//! embedding host selects it with `surface-host`.
use std::env;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(runmat_plot_surface)");
    let wasm = env::var("CARGO_CFG_TARGET_ARCH").is_ok_and(|arch| arch == "wasm32");
    if (wasm && env::var_os("CARGO_FEATURE_WEB").is_some())
        || env::var_os("CARGO_FEATURE_SURFACE_HOST").is_some()
    {
        println!("cargo:rustc-cfg=runmat_plot_surface");
    }
}
