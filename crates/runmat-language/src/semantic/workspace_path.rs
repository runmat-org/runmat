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

/// `a/./b/../c` → `a/c`, keeping a leading `/`.
pub fn normalize(path: &str) -> String {
    let mut out: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                out.pop();
            }
            s => out.push(s),
        }
    }
    let joined = out.join("/");
    if path.starts_with('/') {
        format!("/{joined}")
    } else {
        joined
    }
}

/// `from` resolved against the folder of `base` (a file path), with `.` and `..` removed.
pub fn resolve_path(base: &str, from: &str) -> String {
    let joined = if from.starts_with('/') {
        from.to_owned()
    } else {
        match base.rsplit_once('/') {
            Some((dir, _)) => format!("{dir}/{from}"),
            None => from.to_owned(),
        }
    };
    let absolute = joined.starts_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for part in joined.split('/') {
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
    let body = parts.join("/");
    if absolute {
        format!("/{body}")
    } else {
        body
    }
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

/// The `+a/+b` folder path of the package `a.b`.
pub fn package_path(package: &str) -> String {
    package
        .split('.')
        .map(|s| format!("+{s}"))
        .collect::<Vec<_>>()
        .join("/")
}
