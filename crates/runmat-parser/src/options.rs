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
}

impl Default for ParserOptions {
    fn default() -> Self {
        Self::new(CompatMode::Matlab)
    }
}

impl ParserOptions {
    pub fn new(compat_mode: CompatMode) -> Self {
        Self { compat_mode }
    }
}

/// In-process parse selection. Every profile accepts ignored `~` function
/// inputs; the compiler stages preserve their positions through execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseProfile {
    pub(crate) options: ParserOptions,
    /// Editor-only recovery: accept `x.` before the end of a statement or a
    /// closing bracket as `x` and report the dot separately. Compilers never
    /// select it, so `x.` stays a syntax error for execution.
    pub(crate) recover_incomplete_member_access: bool,
}

impl From<ParserOptions> for ParseProfile {
    fn from(options: ParserOptions) -> Self {
        Self {
            options,
            recover_incomplete_member_access: false,
        }
    }
}

impl ParseProfile {
    /// The same syntax with editor recovery for a member access the user is
    /// still typing. See [`crate::parse_recovering_incomplete_members`].
    pub fn with_incomplete_member_recovery(mut self) -> Self {
        self.recover_incomplete_member_access = true;
        self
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
