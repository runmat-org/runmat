//! Explicit regional time-zone identities from the pinned IANA database.

/// An exact database name with the matching immutable TZif rules. Resolving a
/// name does not allocate, open a file, or consult the system time zone.
#[derive(Clone, Copy)]
pub struct IanaTimeZone {
    name: &'static str,
    tzif: &'static [u8],
}

impl IanaTimeZone {
    /// The longest supported bundled names fit in this ASCII byte limit.
    pub const MAX_NAME_LEN: usize = 64;

    pub fn find(name: &str) -> Option<Self> {
        if name.len() > Self::MAX_NAME_LEN {
            return None;
        }
        let (canonical, tzif) = jiff_tzdb::get(name)?;
        // jiff-tzdb's case-insensitive index is a lookup tool; the stored
        // database spelling is the wire identity.
        (canonical == name).then_some(Self {
            name: canonical,
            tzif,
        })
    }

    pub fn name(self) -> &'static str {
        self.name
    }

    pub fn tzif(self) -> &'static [u8] {
        self.tzif
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_accepts_each_bundled_name_with_its_exact_spelling() {
        for name in jiff_tzdb::available() {
            let zone = IanaTimeZone::find(name).expect("bundled time-zone identity");
            assert_eq!(zone.name(), name);
            assert!(zone.tzif().starts_with(b"TZif"));
        }
        for name in [
            "america/new_york",
            "America/Invalid",
            "local",
            "UTCLeapSeconds",
        ] {
            assert!(IanaTimeZone::find(name).is_none());
        }
    }
}
