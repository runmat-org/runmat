//! Selected native script vaults. Linux remains qualification-only.

#[cfg(target_os = "macos")]
mod foreground;
#[cfg(all(test, target_os = "linux"))]
mod linux;

#[cfg(target_os = "macos")]
pub(super) use foreground::{execute, provision_macos_entry};
