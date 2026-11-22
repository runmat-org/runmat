use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualificationKind {
    VerificationFailed,
    AssumptionFailed,
    AssertionFailed,
    FatalAssertionFailed,
}

impl QualificationKind {
    pub fn passing_identifier(self) -> &'static str {
        match self {
            Self::VerificationFailed => "RunMat:Test:VerificationPassed",
            Self::AssumptionFailed => "RunMat:Test:AssumptionPassed",
            Self::AssertionFailed => "RunMat:Test:AssertionPassed",
            Self::FatalAssertionFailed => "RunMat:Test:FatalAssertionPassed",
        }
    }

    pub fn passing_event(self) -> &'static str {
        self.passing_identifier()
            .strip_prefix("RunMat:Test:")
            .expect("qualification namespace is static")
    }

    pub fn passing_kind(identifier: &str) -> Option<Self> {
        [
            Self::VerificationFailed,
            Self::AssumptionFailed,
            Self::AssertionFailed,
            Self::FatalAssertionFailed,
        ]
        .into_iter()
        .find(|kind| kind.passing_identifier() == identifier)
    }

    pub fn aborts_test(self) -> bool {
        !matches!(self, Self::VerificationFailed)
    }

    pub fn aborts_run(self) -> bool {
        matches!(self, Self::FatalAssertionFailed)
    }
}
