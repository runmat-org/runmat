use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum CompatMode {
    #[serde(rename = "runmat")]
    RunMat,
    #[default]
    #[serde(rename = "matlab")]
    Matlab,
    #[serde(rename = "strict")]
    Strict,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParserOptions {
    #[serde(default)]
    pub compat_mode: CompatMode,
    #[serde(skip)]
    allow_staged_class_inheritance: bool,
}

impl Default for ParserOptions {
    fn default() -> Self {
        Self::new(CompatMode::Matlab)
    }
}

impl ParserOptions {
    pub fn new(compat_mode: CompatMode) -> Self {
        Self {
            compat_mode,
            allow_staged_class_inheritance: false,
        }
    }

    /// Opt into the selected compiler's staged class-graph syntax. Serialized
    /// language settings and normal parser entrypoints cannot enable it.
    #[doc(hidden)]
    pub fn with_staged_class_inheritance(mut self) -> Self {
        self.allow_staged_class_inheritance = true;
        self
    }

    pub(crate) fn staged_class_inheritance(self) -> bool {
        self.allow_staged_class_inheritance
    }
}

/// In-process parse selection. Every profile accepts ignored `~` function
/// inputs; the compiler stages preserve their positions through execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseProfile {
    pub(crate) options: ParserOptions,
}

impl From<ParserOptions> for ParseProfile {
    fn from(options: ParserOptions) -> Self {
        Self { options }
    }
}

impl CompatMode {
    /// Whether semantic lowering should allow RunMat-only extension syntax.
    pub fn allows_runmat_extensions(self) -> bool {
        matches!(self, Self::RunMat)
    }
}

#[cfg(test)]
mod tests {
    use super::CompatMode;

    #[test]
    fn only_runmat_mode_enables_runmat_extensions() {
        assert!(CompatMode::RunMat.allows_runmat_extensions());
        assert!(!CompatMode::Matlab.allows_runmat_extensions());
        assert!(!CompatMode::Strict.allows_runmat_extensions());
    }
}
