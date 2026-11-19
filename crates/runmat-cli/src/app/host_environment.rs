//! Process restrictions shared by interactive CLI host effects. CI, headless
//! and SSH markers are presence checks, even if a marker has an empty value.

pub(crate) struct InteractiveHostEnvironment {
    suppressed: bool,
    ssh: bool,
}

impl InteractiveHostEnvironment {
    pub(crate) fn current() -> Self {
        Self::from_presence(|name| std::env::var_os(name).is_some())
    }

    pub(crate) fn from_presence(mut present: impl FnMut(&str) -> bool) -> Self {
        Self {
            suppressed: ["CI", "GITHUB_ACTIONS", "HEADLESS", "NO_GUI"]
                .into_iter()
                .any(&mut present),
            ssh: ["SSH_CLIENT", "SSH_CONNECTION", "SSH_TTY"]
                .into_iter()
                .any(present),
        }
    }

    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    pub(crate) fn auto_graphics_disabled(&self, display_advertised: impl FnOnce() -> bool) -> bool {
        self.suppressed || (self.ssh && !display_advertised())
    }

    pub(crate) fn allows_external_web(&self) -> bool {
        // A forwarded display can present plots over SSH; it cannot select
        // the Mac's local desktop and browser for a remote terminal.
        !self.suppressed && !self.ssh
    }
}
