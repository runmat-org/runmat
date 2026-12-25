//! Workspace paths for the design file types (`.part`, `.assembly`, `.drawing`, `.circuit`,
//! `.circuit.layout`): `/`-separated paths in the host's file map, where a leading `/` is the
//! workspace root (`/cabin/seat_frame.part`) and a relative path is relative to the workspace
//! (`cabin/seat_frame.part`).
//!
//! These came down from `runmat-cad` (`modules`) and `runmat-circuit` (`runtime`) unchanged in
//! 0.7.4 step 0. Two normalizations still differ at the root, and both are kept as they were:
//! [`normalize`] drops a `..` that would leave the root, while [`resolve_path`] keeps it on a
//! relative path. `.fea` sources use [`super::module_graph::resolve_logical_path`], which refuses
//! a path that leaves its source root.

/// The kinds a design declares, with their file extensions.
pub const DESIGN_KINDS: &[(&str, &str)] = &[
    ("part", ".part"),
    ("assembly", ".assembly"),
    ("circuit", ".circuit"),
    ("drawing", ".drawing"),
];

/// The kind a design file's extension declares (`.circuit.layout` is not a definition).
pub fn kind_of_file(path: &str) -> Option<&'static str> {
    DESIGN_KINDS
        .iter()
        .find(|(_, ext)| path.ends_with(ext))
        .map(|(k, _)| *k)
}

/// Whether a `from` path names one design file or module (the file form) rather than a folder.
pub fn is_file_path(from: &str) -> bool {
    kind_of_file(from).is_some() || from.ends_with(".circuit.layout") || from.ends_with(".module")
}

/// The folder holding `path`: `""` for a relative top-level file, `"/"` for a file at the root
/// of an absolute workspace (`/airliner.assembly`).
pub fn folder_of(path: &str) -> &str {
    match path.rsplit_once('/') {
        Some(("", _)) if path.starts_with('/') => "/",
        Some((d, _)) => d,
        None => "",
    }
}

/// `a/./b/../c` → `a/c`, keeping the root a path starts with (`/`, `C:/`). Joins such as
/// `"/" + "/a.m"` write `//`, so here a leading `//` is the workspace root `/`, never a share.
pub fn normalize(path: &str) -> String {
    let root_len = if path.starts_with("//") && !path.starts_with("//?/") {
        1
    } else {
        host_root_len(path)
    };
    normalize_below(path, root_len)
}

/// `rel` in `folder`, normalized. Unlike [`normalize`] on the joined text, it keeps the host root
/// of a `folder` on a network share (`//server/share/p`).
pub fn join(folder: &str, rel: &str) -> String {
    if folder.is_empty() {
        return normalize(rel);
    }
    let path = format!("{folder}/{rel}");
    if folder.starts_with("//") {
        normalize_below(&path, host_root_len(&path))
    } else {
        normalize(&path)
    }
}

fn normalize_below(path: &str, root_len: usize) -> String {
    let (root, body) = path.split_at(root_len);
    let mut out: Vec<&str> = Vec::new();
    for seg in body.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                out.pop();
            }
            s => out.push(s),
        }
    }
    format!("{root}{}", out.join("/"))
}

/// The length of the root a `/`-separated host path starts with, or 0 for a relative path:
/// `/` (`/w/a.m`), a drive (`C:/w/a.m`), a network share (`//server/share/a.m`), or a verbatim
/// prefix (`//?/C:/w/a.m`, `//?/UNC/server/share/a.m`). Windows host paths reach this module
/// with `\` already written `/`. `..` never leaves the root.
pub fn host_root_len(path: &str) -> usize {
    fn drive_len(path: &str) -> Option<usize> {
        let b = path.as_bytes();
        (b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':').then(|| match b.get(2) {
            Some(b'/') => 3,
            _ => 2,
        })
    }
    /// `server/share/`: through the slash after the second segment, or the whole text.
    fn share_len(rest: &str) -> usize {
        let mut slashes = rest.match_indices('/').map(|(i, _)| i);
        match (slashes.next(), slashes.next()) {
            (Some(_), Some(second)) => second + 1,
            _ => rest.len(),
        }
    }
    if let Some(rest) = path.strip_prefix("//?/") {
        let at = path.len() - rest.len();
        if let Some(unc) = rest.strip_prefix("UNC/") {
            return at + 4 + share_len(unc);
        }
        return at
            + drive_len(rest).unwrap_or_else(|| rest.find('/').map_or(rest.len(), |i| i + 1));
    }
    if let Some(rest) = path.strip_prefix("//") {
        return 2 + share_len(rest);
    }
    if let Some(len) = drive_len(path) {
        return len;
    }
    usize::from(path.starts_with('/'))
}

/// `from` resolved against the folder of `base` (a file path), with `.` and `..` removed. A
/// `from` that starts at a root (`/w/a.part`, `C:/w/a.part`) ignores `base`; a relative `from`
/// keeps the host root of `base` (`C:/`, `//server/share/`) as written.
pub fn resolve_path(base: &str, from: &str) -> String {
    // In an import a leading `//` marks the project root, which callers resolve before they
    // reach this function, so a `from` is rooted only by `/` or a drive, never a share.
    let from_rooted = from.starts_with('/') || host_root_len(from) > 0;
    let joined = if from_rooted {
        from.to_owned()
    } else {
        match base.rsplit_once('/') {
            Some((dir, _)) => format!("{dir}/{from}"),
            None => from.to_owned(),
        }
    };
    let root_len = if from.starts_with('/') {
        1
    } else {
        host_root_len(&joined)
    };
    let (root, body) = joined.split_at(root_len);
    let absolute = root_len > 0;
    let mut parts: Vec<&str> = Vec::new();
    for part in body.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                if parts.last().is_some_and(|p| *p != "..") {
                    parts.pop();
                } else if !absolute {
                    parts.push("..");
                }
            }
            p => parts.push(p),
        }
    }
    format!("{root}{}", parts.join("/"))
}

/// A file name up to its first `.` (`cabin/seat-frame.part` → `seat-frame`).
pub fn stem(file: &str) -> &str {
    let name = file.rsplit('/').next().unwrap_or(file);
    name.split('.').next().unwrap_or(name)
}

/// The name standing for a file's single design: its stem, each character a name cannot hold
/// written `_` (`engine-a.part` → `engine_a`).
pub fn stem_name(file: &str) -> String {
    let mut name: String = stem(file)
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if name.chars().next().is_none_or(|c| c.is_ascii_digit()) {
        name.insert(0, '_');
    }
    name
}

/// The ancestors of `folder`, nearest first, ending at the workspace root (`""` or `/`).
pub fn ancestors(folder: &str) -> Vec<String> {
    let mut out = vec![folder.to_string()];
    let mut at = folder.to_string();
    while !at.is_empty() && at != "/" {
        at = match at.rsplit_once('/') {
            Some(("", _)) if at.starts_with('/') => "/".into(),
            Some((d, _)) => d.into(),
            None => String::new(),
        };
        out.push(at.clone());
    }
    out
}

/// The project marker: the folder that holds it, outermost first, is the project root.
pub const PROJECT_MANIFEST: &str = "runmat.toml";

/// The rest of a project-root path, `//bracket` → `bracket`: in a `from` or `import` path of a
/// design file, a `.m` import or a `.fea` import, a leading `//` names the project root.
pub fn project_root_relative(from: &str) -> Option<&str> {
    from.strip_prefix("//")
}

/// Each folder at or above `folder`, nearest first, with the `runmat.toml` path that would make
/// it the project root. An absolute folder (`/w/p`, `C:/w/p`, `//server/share/p`) ends at its
/// root; a relative one at the workspace's (`""`).
pub fn project_root_markers(folder: &str) -> Vec<(String, String)> {
    let root_len = host_root_len(folder);
    ancestors(folder)
        .into_iter()
        // The root is written with its `/` and a folder without.
        .filter(|at| at.len() + 1 >= root_len)
        .map(|at| {
            let marker = join(&at, PROJECT_MANIFEST);
            (at, marker)
        })
        .collect()
}

/// The project root (`//`) seen from `folder`: the outermost folder at or above it that holds a
/// `runmat.toml`. `has_file` says whether a workspace path names a file. Every host resolves
/// `//` with this function: the design scope, `.m` imports and the command-line workspace.
pub fn project_root(folder: &str, has_file: impl Fn(&str) -> bool) -> Option<String> {
    project_root_markers(folder)
        .into_iter()
        .filter(|(_, marker)| has_file(marker))
        .map(|(folder, _)| folder)
        .last()
}

/// The `+a/+b` folder path of the package `a.b`.
pub fn package_path(package: &str) -> String {
    package
        .split('.')
        .map(|s| format!("+{s}"))
        .collect::<Vec<_>>()
        .join("/")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_roots_are_recognized_in_slash_spelling() {
        for (path, root) in [
            ("/w/a.m", "/"),
            ("C:/w/a.m", "C:/"),
            ("d:/", "d:/"),
            ("C:", "C:"),
            ("//server/share/w/a.m", "//server/share/"),
            ("//?/C:/w/a.m", "//?/C:/"),
            ("//?/UNC/server/share/w/a.m", "//?/UNC/server/share/"),
            ("w/a.m", ""),
            ("a.m", ""),
        ] {
            assert_eq!(&path[..host_root_len(path)], root, "{path}");
        }
    }

    #[test]
    fn project_root_markers_end_at_the_host_root() {
        let markers = |folder| -> Vec<String> {
            project_root_markers(folder)
                .into_iter()
                .map(|(_, marker)| marker)
                .collect()
        };
        assert_eq!(markers("p"), ["p/runmat.toml", "runmat.toml"]);
        assert_eq!(markers("/p"), ["/p/runmat.toml", "/runmat.toml"]);
        assert_eq!(markers("C:/p"), ["C:/p/runmat.toml", "C:/runmat.toml"]);
        assert_eq!(
            markers("//server/share/p"),
            ["//server/share/p/runmat.toml", "//server/share/runmat.toml"]
        );
        assert_eq!(
            markers("//?/UNC/server/share/p"),
            [
                "//?/UNC/server/share/p/runmat.toml",
                "//?/UNC/server/share/runmat.toml"
            ]
        );
    }

    #[test]
    fn joins_keep_the_host_root() {
        for (folder, rel, joined) in [
            ("", "a.part", "a.part"),
            ("/", "a.part", "/a.part"),
            ("/", "/a.part", "/a.part"),
            ("/w/p", "../a.part", "/w/a.part"),
            ("C:/w", "lib/a.part", "C:/w/lib/a.part"),
            ("//server/share", "a.part", "//server/share/a.part"),
            ("//server/share/p", "../../a.part", "//server/share/a.part"),
        ] {
            assert_eq!(join(folder, rel), joined, "{folder} + {rel}");
        }
    }

    #[test]
    fn rooted_from_paths_ignore_the_importer_folder() {
        let importer = "D:/ci/runmat/crates/runmat-runtime/";
        assert_eq!(
            resolve_path(importer, "D:/ci/_temp/x/lib/shop.module"),
            "D:/ci/_temp/x/lib/shop.module"
        );
        assert_eq!(
            resolve_path(importer, "/lib/shop.module"),
            "/lib/shop.module"
        );
        assert_eq!(
            resolve_path("C:/w/sub/a.m", "../lib/shop.module"),
            "C:/w/lib/shop.module"
        );
        assert_eq!(resolve_path("C:/a.m", "../../x.part"), "C:/x.part");
        assert_eq!(
            resolve_path("//server/share/w/a.m", "lib/x.part"),
            "//server/share/w/lib/x.part"
        );
        assert_eq!(
            resolve_path("//server/share/a.m", "../x.part"),
            "//server/share/x.part"
        );
        assert_eq!(resolve_path("//?/C:/w/a.m", "./x.part"), "//?/C:/w/x.part");
        assert_eq!(normalize("//runmat.toml"), "/runmat.toml");
        assert_eq!(normalize("C:/w/./a.m"), "C:/w/a.m");
        assert_eq!(normalize("/w/../../a.m"), "/a.m");
        assert_eq!(normalize("w/../../a.m"), "a.m");
        // Unchanged workspace forms.
        assert_eq!(
            resolve_path("/p/sub/rig.assembly", "../a.part"),
            "/p/a.part"
        );
        assert_eq!(resolve_path("p/rig.assembly", "../../a.part"), "../a.part");
        assert_eq!(resolve_path("/p/a.m", "//lib/x.part"), "/lib/x.part");
    }
}
