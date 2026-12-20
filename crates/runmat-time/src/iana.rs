//! Explicit regional time-zone identities from the pinned IANA database.

use jiff::tz::TimeZone;

include!(concat!(env!("OUT_DIR"), "/iana_zones.rs"));

/// An exact database name with immutable, precompiled transition rules.
/// Resolving a name does not allocate, open a file, or consult the host.
#[derive(Clone, Copy)]
pub struct IanaTimeZone {
    name: &'static str,
    rules: &'static TimeZone,
}

impl IanaTimeZone {
    /// The longest supported bundled names fit in this ASCII byte limit.
    pub const MAX_NAME_LEN: usize = 64;

    pub const VERSION: &'static str = TZDB_VERSION;

    pub fn available() -> impl Iterator<Item = Self> {
        IANA_NAMES.iter().map(|&(name, index)| Self {
            name,
            rules: &IANA_RULES[index],
        })
    }

    pub fn find(name: &str) -> Option<Self> {
        let zone = Self::lookup(name)?;
        (zone.name == name).then_some(zone)
    }

    fn lookup(name: &str) -> Option<Self> {
        if name.len() > Self::MAX_NAME_LEN {
            return None;
        }
        let key = || name.bytes().map(|byte| byte.to_ascii_lowercase());
        let index = IANA_NAMES
            .binary_search_by(|(candidate, _)| {
                candidate
                    .bytes()
                    .map(|byte| byte.to_ascii_lowercase())
                    .cmp(key())
            })
            .ok()?;
        let (name, rules) = IANA_NAMES[index];
        Some(Self {
            name,
            rules: &IANA_RULES[rules],
        })
    }

    pub fn name(self) -> &'static str {
        self.name
    }

    /// Zone aliases can share these rules. Use `name()` for the exact identity.
    pub fn rules(self) -> &'static TimeZone {
        self.rules
    }

    /// Capture the bare browser's default zone. The locale query is performed
    /// once when the timing service is created, outside builtin execution.
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    pub fn browser_default() -> Option<Self> {
        let format =
            js_sys::Intl::DateTimeFormat::new(&js_sys::Array::new(), &js_sys::Object::new());
        let name = js_sys::Reflect::get(&format.resolved_options(), &"timeZone".into())
            .ok()?
            .as_string()?;
        Self::lookup(&name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_accepts_each_bundled_name_with_its_exact_spelling() {
        assert_eq!(IANA_NAMES.len(), jiff_tzdb::available().count());
        for name in jiff_tzdb::available() {
            let zone = IanaTimeZone::find(name).expect("bundled time-zone identity");
            assert_eq!(zone.name(), name);
            let (_, tzif) = jiff_tzdb::get(name).expect("expected bundled data");
            let parsed = TimeZone::tzif(name, tzif).expect("valid bundled rules");
            for instant in [
                "0001-01-01T12:00:00Z",
                "1850-01-01T12:00:00Z",
                "1884-07-01T12:00:00Z",
                "1900-01-01T12:00:00Z",
                "1970-01-01T00:00:00Z",
                "2024-03-10T06:59:59Z",
                "2024-03-10T07:00:00Z",
                "2024-11-03T05:59:59Z",
                "2024-11-03T06:00:00Z",
                "2077-03-01T12:00:00Z",
                "2077-07-01T12:00:00Z",
                "9998-01-01T12:00:00Z",
                "9998-07-01T12:00:00Z",
            ] {
                let instant = instant.parse().expect("valid reference instant");
                assert_eq!(
                    zone.rules().to_offset(instant),
                    parsed.to_offset(instant),
                    "{name} at {instant}"
                );
            }
        }
        for name in [
            "america/new_york",
            "America/Invalid",
            "local",
            "UTCLeapSeconds",
        ] {
            assert!(IanaTimeZone::find(name).is_none());
        }
        let alias = IanaTimeZone::find("US/Eastern").expect("bundled alias");
        let name = IanaTimeZone::find("America/New_York").expect("bundled zone");
        assert!(std::ptr::eq(alias.rules(), name.rules()));
        assert_ne!(alias.name(), name.name());
        assert_eq!(
            IanaTimeZone::lookup("america/new_york").unwrap().name(),
            name.name()
        );
    }
}
