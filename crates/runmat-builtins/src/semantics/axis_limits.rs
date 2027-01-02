//! Limit controls shared by static inference and graphics execution.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimitFamily {
    Spatial,
    Color,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimitToken {
    Auto,
    Manual,
    Mode,
    Method,
    Tight,
    Padded,
    TickAligned,
}

impl LimitFamily {
    pub fn token(self, text: &str) -> Option<LimitToken> {
        use LimitToken::*;
        Some(match text.trim().to_ascii_lowercase().as_str() {
            "auto" => Auto,
            "manual" => Manual,
            _ if self == Self::Color => return None,
            "mode" => Mode,
            "method" => Method,
            "tight" => Tight,
            "padded" => Padded,
            "tickaligned" => TickAligned,
            _ => return None,
        })
    }

    /// Missing facts defer to execution. Only the outward infinity can
    /// request a data-derived endpoint.
    pub fn accepts(self, lower: Option<f64>, upper: Option<f64>) -> bool {
        lower.is_none_or(|x| x.is_finite() || self == Self::Spatial && x == f64::NEG_INFINITY)
            && upper.is_none_or(|x| x.is_finite() || self == Self::Spatial && x == f64::INFINITY)
            && lower.zip(upper).is_none_or(|(lo, hi)| lo < hi)
    }
}
