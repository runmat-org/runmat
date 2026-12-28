//! The paths in a value's error as people write them ([`shown_paths`]).

use super::ValueError;
use runmat_language::semantic::shown_paths::shown_paths;

/// `error` with every path in it as people write it.
pub(super) fn in_error(mut error: ValueError) -> ValueError {
    error.message = shown_paths(&error.message);
    if let Some(used) = &mut error.outside {
        used.file = used.file.take().map(|file| shown_paths(&file));
    }
    error
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inspect::m_values::{OutsideCodeKind, OutsideCodeUse};

    #[test]
    fn the_place_of_refused_code_is_shown_the_same_way() {
        let error = in_error(ValueError {
            message: "//?/C:/p/lift.m:3: refused".into(),
            outside: Some(OutsideCodeUse {
                kind: OutsideCodeKind::Program,
                function: "system".into(),
                line: Some(3),
                file: Some("//?/C:/p/lift.m".into()),
            }),
        });
        assert_eq!(error.message, "C:/p/lift.m:3: refused");
        assert_eq!(error.outside.unwrap().file.as_deref(), Some("C:/p/lift.m"));
    }
}
