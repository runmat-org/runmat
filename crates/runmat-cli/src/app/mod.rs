pub mod bootstrap;
pub mod dispatch;
mod fea_admission;
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub mod native_graphics;

/// Stack budget for CLI command and interpreter lanes, including their reactors.
pub const EXECUTION_STACK_BYTES: usize = 64 * 1024 * 1024;
