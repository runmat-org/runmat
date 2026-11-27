#![forbid(unsafe_op_in_unsafe_fn)]

mod handle;
mod root;
mod safepoint;
mod trace;

pub use handle::GcHandle;
pub use root::{GcRoot, RootId, RootInfo, RootScannerStats};
pub use safepoint::{
    install_safepoint_handler, safepoint_poll, set_stop_requested, stop_requested,
};
pub use trace::{Trace, Tracer};
