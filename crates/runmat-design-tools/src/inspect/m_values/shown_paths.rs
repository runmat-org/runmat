//! Paths in what a person reads. On Windows a resolved path starts with `\\?\`, which says only how
//! the system reads the rest. People know the path without it. This changes text alone, after
//! every file was opened.

use super::ValueError;

/// `error` with every path in it as people write it.
pub(super) fn in_error(mut error: ValueError) -> ValueError {
    error.message = in_text(&error.message);
    if let Some(used) = &mut error.outside {
        used.file = used.file.take().map(|file| in_text(&file));
    }
    error
}

/// `text` with `\\?\C:\p` as `C:\p` and `\\?\UNC\server\share` as `\\server\share`, and the same
/// for paths written with `/`. Anything else that has these characters stays, such as an address.
fn in_text(text: &str) -> String {
    let mut shown = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(['\\', '/']) {
        let (before, from) = rest.split_at(at);
        shown.push_str(before);
        let (kept, after) = match resolved_start(from) {
            Some(start) if !shown.ends_with(':') => start,
            // Past every separator here, so that a longer run of them is no path either.
            _ => {
                let end = from.find(|c| !matches!(c, '\\' | '/'));
                from.split_at(end.unwrap_or(from.len()))
            }
        };
        shown.push_str(kept);
        rest = after;
    }
    shown + rest
}

/// What to show for the start of a resolved path, and the text after that start.
fn resolved_start(text: &str) -> Option<(&str, &str)> {
    for (prefix, separator) in [(r"\\?\", '\\'), ("//?/", '/')] {
        let Some(path) = text.strip_prefix(prefix) else {
            continue;
        };
        if let Some(share) = path
            .strip_prefix("UNC")
            .and_then(|p| p.strip_prefix(separator))
        {
            return Some((&prefix[..2], share));
        }
        let mut start = path.chars();
        let drive = start.next().is_some_and(|c| c.is_ascii_alphabetic());
        if drive && start.next() == Some(':') && start.next() == Some(separator) {
            return Some(("", path));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inspect::m_values::{OutsideCodeKind, OutsideCodeUse};

    #[test]
    fn a_resolved_path_is_shown_as_people_write_it() {
        for (text, shown) in [
            (
                "//?/D:/My Project/size.m:2: Assertion failed.",
                "D:/My Project/size.m:2: Assertion failed.",
            ),
            (
                r"D:/p/size.m:2: RunMat looked for \\?\D:\p\wind.txt. Paths start here.",
                r"D:/p/size.m:2: RunMat looked for D:\p\wind.txt. Paths start here.",
            ),
            (
                r"\\?\UNC\server\share\a.m:1: no",
                r"\\server\share\a.m:1: no",
            ),
            ("//?/UNC/server/share/a.m:1: no", "//server/share/a.m:1: no"),
            (
                "//?/C:/a.m:1: '//?/D:/b.csv' is missing",
                "C:/a.m:1: 'D:/b.csv' is missing",
            ),
        ] {
            assert_eq!(in_text(text), shown);
        }
    }

    #[test]
    fn other_text_stays_as_it_is() {
        for text in [
            "",
            "/work/p/size.m:2: too wide",
            r"C:\work\a.m and \\server\share\a.m",
            "http://?/C:/a and http://a/b?/c",
            r"\\?\Volume{0000}\a.m",
            r"\\?\UNCLE\a.m",
            "///?/C:/a",
            "ends with //?/",
            r"é \ ü // ?",
        ] {
            assert_eq!(in_text(text), text);
        }
    }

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
