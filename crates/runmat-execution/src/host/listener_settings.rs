//! Session communication settings that `pctconfig` reads and changes.
//!
//! A session owns one `ListenerSettings` value. A native host that opens a
//! listening port for that session (a direct worker or client listener)
//! binds inside `ports` and advertises `hostname` with the bound port.

use std::num::NonZeroU16;
use std::sync::Arc;

/// Local bind port policy: an inclusive range, or ephemeral ports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ListenerPorts(Option<(NonZeroU16, NonZeroU16)>);

impl ListenerPorts {
    /// Let the operating system assign an ephemeral port.
    pub const EPHEMERAL: Self = Self(None);

    /// Admit inclusive nonzero bounds. Equal bounds select one fixed port.
    pub fn inclusive(first: u16, last: u16) -> Option<Self> {
        let first = NonZeroU16::new(first)?;
        let last = NonZeroU16::new(last)?;
        (first <= last).then_some(Self(Some((first, last))))
    }

    pub fn inclusive_bounds(self) -> Option<(u16, u16)> {
        self.0.map(|(first, last)| (first.get(), last.get()))
    }
}

/// A short or fully qualified DNS hostname, or an IP address literal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListenerHostname(Arc<str>);

impl ListenerHostname {
    pub const MAX_BYTES: usize = 253;

    /// Validate the spelling. A trailing root dot is accepted and removed.
    pub fn parse(name: &str) -> Option<Self> {
        if name.parse::<std::net::IpAddr>().is_ok() {
            return Some(Self(Arc::from(name)));
        }
        let canonical = name.strip_suffix('.').unwrap_or(name);
        let valid = !canonical.is_empty()
            && canonical.len() <= Self::MAX_BYTES
            && canonical.split('.').all(|label| {
                !label.is_empty()
                    && label.len() <= 63
                    && !label.starts_with('-')
                    && !label.ends_with('-')
                    && label
                        .bytes()
                        .all(|ch| ch.is_ascii_alphanumeric() || ch == b'-')
            });
        valid.then(|| Self(Arc::from(canonical)))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// `host:port` for a route record; IPv6 literals are bracketed.
    pub fn authority(&self, port: u16) -> String {
        if self.0.contains(':') {
            format!("[{}]:{port}", self.0)
        } else {
            format!("{}:{port}", self.0)
        }
    }
}

/// The settings one session publishes to its listeners.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ListenerSettings {
    pub ports: ListenerPorts,
    /// `None` when the host has no name to advertise (the browser).
    pub hostname: Option<ListenerHostname>,
}

/// Properties supplied to one `pctconfig` call. A missing property stays
/// unchanged; all supplied properties apply together.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ListenerSettingsUpdate {
    pub ports: Option<ListenerPorts>,
    pub hostname: Option<ListenerHostname>,
}

impl ListenerSettingsUpdate {
    pub fn is_empty(&self) -> bool {
        self.ports.is_none() && self.hostname.is_none()
    }
}

impl ListenerSettings {
    pub fn with_update(mut self, update: &ListenerSettingsUpdate) -> Self {
        if let Some(ports) = update.ports {
            self.ports = ports;
        }
        if let Some(hostname) = &update.hostname {
            self.hostname = Some(hostname.clone());
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ports_and_hostnames_validate() {
        assert_eq!(
            ListenerPorts::inclusive(21000, 22000)
                .unwrap()
                .inclusive_bounds(),
            Some((21000, 22000))
        );
        assert!(ListenerPorts::inclusive(0, 10).is_none());
        assert!(ListenerPorts::inclusive(10, 9).is_none());
        assert_eq!(ListenerPorts::default(), ListenerPorts::EPHEMERAL);
        for name in [
            "fdm4",
            "desktop24.subnet6.companydomain.com",
            "10.0.0.2",
            "::1",
        ] {
            assert!(ListenerHostname::parse(name).is_some(), "{name}");
        }
        assert_eq!(ListenerHostname::parse("host.").unwrap().as_str(), "host");
        for name in [
            "",
            "-host",
            "bad_name",
            "a..b",
            "host name",
            &"a".repeat(64),
        ] {
            assert!(ListenerHostname::parse(name).is_none(), "{name}");
        }
        assert_eq!(
            ListenerHostname::parse("fdm4").unwrap().authority(21000),
            "fdm4:21000"
        );
        assert_eq!(
            ListenerHostname::parse("::1").unwrap().authority(7),
            "[::1]:7"
        );
    }
}
