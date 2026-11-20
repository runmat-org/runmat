//! Runtime class identity and storage constants. Public contracts and
//! documentation belong to the `runmat-builtins` catalog.

pub(super) const BUILTIN_NAME: &str = "duration";
pub(super) const DURATION_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::standard::DURATION;
pub(super) const DAYS_FIELD: &str = runmat_builtins::DURATION_DAYS_PROPERTY;
pub(super) const FORMAT_FIELD: &str = "Format";
pub(crate) const DEFAULT_DURATION_FORMAT: &str = "hh:mm:ss";
pub(super) const SECONDS_PER_DAY: f64 = 86_400.0;

#[derive(Clone, Copy)]
pub(crate) enum FixedDurationUnit {
    Second,
    Minute,
    Hour,
    Day,
    Year,
}

impl FixedDurationUnit {
    pub(crate) const fn days(self) -> f64 {
        match self {
            Self::Second => 1.0 / SECONDS_PER_DAY,
            Self::Minute => 60.0 / SECONDS_PER_DAY,
            Self::Hour => 3600.0 / SECONDS_PER_DAY,
            Self::Day => 1.0,
            Self::Year => 365.2425,
        }
    }
}

pub(super) static DURATION_CLASS_REGISTERED: crate::class_registry::ClassRegistration =
    crate::class_registry::ClassRegistration::new(DURATION_CLASS);
