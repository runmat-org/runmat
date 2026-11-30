//! Session-owned listener settings (`pctconfig`).
//!
//! The session keeps one value. `pctconfig` reads and replaces it; a native
//! host that opens a listening port for this session reads it through
//! `RuntimeContext::listener_settings` (and `RunMatSession`) before binding.
//! Local process pools talk to their workers over process pipes, and remote
//! workers that join through the relay open no port, so neither reads it.

use super::RuntimeContext;
use runmat_execution::host::{ListenerHostname, ListenerSettings};
use std::cell::RefCell;

#[derive(Debug, Default)]
pub(crate) struct ListenerSettingsState(RefCell<Option<ListenerSettings>>);

/// The settings a new session starts with: ephemeral ports and this
/// machine's host name. The browser has no host name to advertise.
fn session_default() -> ListenerSettings {
    #[cfg(not(target_arch = "wasm32"))]
    let hostname = {
        let name = gethostname::gethostname();
        name.to_str().and_then(ListenerHostname::parse)
    };
    #[cfg(target_arch = "wasm32")]
    let hostname: Option<ListenerHostname> = None;
    ListenerSettings {
        ports: Default::default(),
        hostname,
    }
}

impl RuntimeContext {
    /// The session's current `pctconfig` settings.
    pub fn listener_settings(&self) -> ListenerSettings {
        self.state()
            .listener_settings
            .0
            .borrow_mut()
            .get_or_insert_with(session_default)
            .clone()
    }

    pub(crate) fn replace_listener_settings(&self, settings: ListenerSettings) {
        *self.state().listener_settings.0.borrow_mut() = Some(settings);
    }
}
