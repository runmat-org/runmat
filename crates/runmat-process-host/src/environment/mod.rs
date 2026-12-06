mod allowlist;
mod sanitize;

pub use allowlist::EnvironmentAllowlist;
#[cfg(windows)]
pub(crate) use sanitize::resolved_environment;
pub use sanitize::{apply_environment, EnvironmentPolicy};
