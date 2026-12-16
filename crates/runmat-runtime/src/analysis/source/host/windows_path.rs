use std::path::{Component, Path, Prefix};

/// Compare normalized source components across Win32 and extended-length namespaces.
/// Keep the original paths for I/O, including their long-path prefixes.
pub(super) fn strip_root<'a>(path: &'a Path, root: &Path) -> Option<&'a Path> {
    let mut remaining = path.components();
    for expected in root.components() {
        let actual = remaining.next()?;
        let equal = match (expected, actual) {
            (Component::Prefix(expected), Component::Prefix(actual)) => {
                match (expected.kind(), actual.kind()) {
                    (
                        Prefix::Disk(left) | Prefix::VerbatimDisk(left),
                        Prefix::Disk(right) | Prefix::VerbatimDisk(right),
                    ) => left.eq_ignore_ascii_case(&right),
                    (
                        Prefix::UNC(left_server, left_share)
                        | Prefix::VerbatimUNC(left_server, left_share),
                        Prefix::UNC(right_server, right_share)
                        | Prefix::VerbatimUNC(right_server, right_share),
                    ) => left_server == right_server && left_share == right_share,
                    _ => expected == actual,
                }
            }
            _ => expected == actual,
        };
        if !equal {
            return None;
        }
    }
    Some(remaining.as_path())
}

#[cfg(test)]
mod tests;
