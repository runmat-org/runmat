//! `matlab.automation.Verbosity`, shared by the build tool's `-verbosity`
//! option and the build runner that renders its output.

/// Output detail levels in increasing order, with their numeric values 0-4.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum Verbosity {
    None,
    Terse,
    #[default]
    Concise,
    Detailed,
    Verbose,
}

impl Verbosity {
    /// Accept a level name (any letter case) or its numeric value 0-4.
    pub fn parse(text: &str) -> Option<Self> {
        Some(match text.to_ascii_lowercase().as_str() {
            "none" | "0" => Self::None,
            "terse" | "1" => Self::Terse,
            "concise" | "2" => Self::Concise,
            "detailed" | "3" => Self::Detailed,
            "verbose" | "4" => Self::Verbose,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Terse => "Terse",
            Self::Concise => "Concise",
            Self::Detailed => "Detailed",
            Self::Verbose => "Verbose",
        }
    }
}
