//! `.m` calls from design values, as the hosts exchange them (report 12 §2.3–2.6): the key a
//! call's result is kept under, a call a compile could not answer, the result a host returns,
//! and the text checks every design dialect makes on a function (its parameters, its effects).
//! Parts (runmat-cad) and circuits (runmat-circuit) share these, so a host runs either kind's
//! calls the same way.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// The error a call fails with while its result is still to be evaluated.
pub const PENDING: &str = "waiting for the RunMat runtime to evaluate this value";

/// One call the table couldn't answer: what the host runs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PendingCall {
    /// The [`call_key`] the result is stored under.
    pub key: String,
    /// The function, defined in `sources[0]`.
    pub function: String,
    /// `(path, text)` of the function's file, then the `.m` files it can call without a `use`.
    pub sources: Vec<(String, String)>,
    /// SI doubles, in the order the `function` line declares them.
    pub arguments: Vec<f64>,
    /// The use is marked `volatile`: the host runs the call once each time the design
    /// regenerates, and keeps its result for that regeneration only.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub volatile: bool,
}

/// A result the host evaluated: the result's elements, or the error the function raised.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TableResult {
    Values(Vec<f64>),
    Error { error: String },
}

/// The key of one call: the sources' paths and texts, the function and the arguments bit for
/// bit. Editing any reached `.m` file, or changing an argument, gives a new key.
pub fn call_key(sources: &[(String, String)], function: &str, arguments: &[f64]) -> String {
    let mut h = Sha256::new();
    let mut part = |b: &[u8]| {
        h.update((b.len() as u64).to_be_bytes());
        h.update(b);
    };
    part(b"runmat-cad/m-call/v1");
    part(function.as_bytes());
    for (path, text) in sources {
        part(path.as_bytes());
        part(text.as_bytes());
    }
    for a in arguments {
        part(&a.to_bits().to_be_bytes());
    }
    hex::encode(h.finalize())
}

/// The key of a call whose use is marked `volatile`. Another use of the same call without the
/// mark has the [`call_key`], and keeps its result.
pub fn volatile_call_key(
    sources: &[(String, String)],
    function: &str,
    arguments: &[f64],
) -> String {
    format!("volatile-{}", call_key(sources, function, arguments))
}

/// The parameter names of `name`'s `function` line.
pub fn parameters_of(text: &str, name: &str) -> Option<Vec<String>> {
    text.lines().find_map(|line| {
        let rest = line.trim().strip_prefix("function")?;
        let rest = rest.trim_start();
        let after = rest.split_once('=').map_or(rest, |(_, r)| r).trim_start();
        let after = after.strip_prefix(name)?;
        let after = after.trim_start();
        if after.is_empty() || after.starts_with('%') {
            return Some(Vec::new());
        }
        let inner = after.strip_prefix('(')?.split_once(')')?.0;
        Some(
            inner
                .split(',')
                .map(|p| p.trim().to_string())
                .filter(|p| !p.is_empty() && p != "~")
                .collect(),
        )
    })
}

/// Builtins whose use makes a value function effectful (report 12 §2.6).
pub const EFFECTFUL: &[(&str, &str)] = &[
    ("rand", "unseeded randomness"),
    ("randn", "unseeded randomness"),
    ("randi", "unseeded randomness"),
    ("randperm", "unseeded randomness"),
    ("tic", "the clock"),
    ("toc", "the clock"),
    ("clock", "the clock"),
    ("now", "the clock"),
    ("datetime", "the clock"),
    ("fopen", "file access"),
    ("fwrite", "file access"),
    ("fprintf", "file access"),
    ("save", "file access"),
    ("load", "file access"),
    ("readtable", "file access"),
    ("readmatrix", "file access"),
    ("webread", "the network"),
    ("websave", "the network"),
    ("input", "user input"),
    ("system", "a shell command"),
    ("getenv", "the environment"),
];

/// The builtins of [`EFFECTFUL`] that a design value can't use, marked `volatile` or not. The
/// runtime's computation-only session refuses them and says why. `system` isn't one: a person
/// can allow programs for a project.
pub const NEVER_IN_A_DESIGN_VALUE: &[&str] =
    &["fwrite", "save", "webread", "websave", "input", "getenv"];

/// The first effect a function's text uses, ignoring comments and strings.
pub fn effect_of(text: &str) -> Option<String> {
    first_effect(text, |_| true)
}

/// The first effect a function's text uses that a design value marked `volatile` can have.
pub fn volatile_effect_of(text: &str) -> Option<String> {
    first_effect(text, |builtin| !NEVER_IN_A_DESIGN_VALUE.contains(&builtin))
}

fn first_effect(text: &str, counts: impl Fn(&str) -> bool) -> Option<String> {
    for line in text.lines() {
        let code = strip_comment_and_strings(line);
        let mut word = String::new();
        let flush = |w: &mut String, next: Option<char>| -> Option<String> {
            let found = (!w.is_empty() && next != Some('.'))
                .then(|| {
                    EFFECTFUL
                        .iter()
                        .find(|(b, _)| *b == w.as_str() && counts(b))
                })
                .flatten()
                .map(|(b, why)| format!("`{b}` ({why})"));
            w.clear();
            found
        };
        let mut prev = ' ';
        let chars: Vec<char> = code.chars().collect();
        for (i, &c) in chars.iter().enumerate() {
            if c.is_alphanumeric() || c == '_' {
                if word.is_empty() && prev == '.' {
                    word.push('.'); // a field or method, never a builtin
                }
                word.push(c);
            } else if let Some(e) = flush(&mut word, chars.get(i).copied()) {
                return Some(e);
            }
            prev = c;
        }
        if let Some(e) = flush(&mut word, None) {
            return Some(e);
        }
    }
    None
}

/// `line` without its `%` comment and string contents (a transpose is kept).
pub fn strip_comment_and_strings(line: &str) -> String {
    let mut out = String::new();
    let mut quote: Option<char> = None;
    let mut prev = ' ';
    for c in line.chars() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => {}
            None if c == '%' => break,
            // A transpose follows a name, a bracket or another transpose; a quote opens a string.
            None if c == '"'
                || (c == '\'' && !(prev.is_alphanumeric() || ")]}'_.".contains(prev))) =>
            {
                quote = Some(c)
            }
            None => out.push(c),
        }
        prev = c;
    }
    out
}

/// The extensions a MEX function's binary can carry, on every platform.
pub const MEX_EXTENSIONS: &[&str] = &[
    "mexa64",
    "mexmaca64",
    "mexmaci64",
    "mexw64",
    "mexglx",
    "mexw32",
    "mexmaci",
    "mex",
];

/// Files beside a function, relative to its folder, whose bytes its result can depend on
/// through interop: the MEX binary of each name it calls (`times_two.mexa64` for
/// `times_two(x)`), the Python module files of each `py.<module>.…` reference
/// (`<module>.py`, `<package>/__init__.py`, `<package>/<module>.py`), and the shared
/// libraries and headers named in `loadlibrary`, `calllib` and `unloadlibrary` calls
/// (`<name>.so`, `<name>.dylib`, `<name>.dll`, `lib<name>.so`, `lib<name>.dylib`, and a named
/// header). A host digests the candidates that exist, so rebuilding a library changes the
/// identity of every value computed through it.
pub fn interop_candidates(text: &str) -> std::collections::BTreeSet<String> {
    let mut out = std::collections::BTreeSet::new();
    for line in text.lines() {
        let code = strip_comment_and_strings(line);
        for chain in dotted_words(&code) {
            let segments: Vec<&str> = chain.split('.').collect();
            if segments.len() > 2 && segments[0] == "py" {
                // `py.pkg.sub.fn`: the module is every prefix of the path below `py`.
                let modules = &segments[1..segments.len() - 1];
                for depth in 1..=modules.len() {
                    let path = modules[..depth].join("/");
                    out.insert(format!("{path}.py"));
                    out.insert(format!("{path}/__init__.py"));
                }
            } else if segments.len() == 1 {
                for extension in MEX_EXTENSIONS {
                    out.insert(format!("{chain}.{extension}"));
                }
            }
        }
        for library in library_arguments(line) {
            if library.contains('.') {
                out.insert(library);
                continue;
            }
            for name in [library.clone(), format!("lib{library}")] {
                for extension in ["so", "dylib", "dll"] {
                    out.insert(format!("{name}.{extension}"));
                }
            }
        }
    }
    out
}

/// The digest of the interop files a function reaches ([`interop_candidates`]): each existing
/// file's path relative to the function's folder and its bytes, in any order. `None` when no
/// candidate exists, so a function without interop keeps the identity its sources alone give it.
pub fn interop_files_digest<'a>(
    files: impl IntoIterator<Item = (&'a str, &'a [u8])>,
) -> Option<[u8; 32]> {
    let sorted: std::collections::BTreeMap<&str, &[u8]> = files.into_iter().collect();
    if sorted.is_empty() {
        return None;
    }
    let mut h = Sha256::new();
    h.update(b"runmat/m-interop-files/v1");
    for (relative, bytes) in sorted {
        for part in [relative.as_bytes(), Sha256::digest(bytes).as_slice()] {
            h.update((part.len() as u64).to_be_bytes());
            h.update(part);
        }
    }
    Some(h.finalize().into())
}

/// Each name or dotted name in `code` (comments and strings removed); a field after `.` joins
/// the chain before it, so `py.numpy.sum` is one entry.
fn dotted_words(code: &str) -> Vec<String> {
    let mut chains = Vec::new();
    let mut chain = String::new();
    // Inside a word that names no call: a field of an indexed value (`a(1).b`).
    let mut skipping = false;
    let mut prev = ' ';
    for c in code.chars() {
        if c.is_alphanumeric() || c == '_' {
            if chain.is_empty() && (skipping || prev == '.') {
                skipping = true;
            } else {
                chain.push(c);
            }
        } else if c == '.' && !chain.is_empty() && !chain.ends_with('.') {
            chain.push('.');
        } else {
            skipping = false;
            if !chain.is_empty() {
                chains.push(chain.trim_end_matches('.').to_string());
                chain.clear();
            }
        }
        prev = c;
    }
    if !chain.is_empty() {
        chains.push(chain.trim_end_matches('.').to_string());
    }
    chains
        .into_iter()
        .filter(|chain| chain.chars().next().is_some_and(|c| c.is_alphabetic()))
        .collect()
}

/// The quoted arguments of `loadlibrary`, `calllib` and `unloadlibrary` calls on `line`: the
/// library name (and, for `loadlibrary`, its header).
fn library_arguments(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let code = line.split('%').next().unwrap_or(line);
    for call in ["loadlibrary", "calllib", "unloadlibrary"] {
        let mut rest = code;
        while let Some(at) = rest.find(call) {
            let before = rest[..at].chars().last();
            rest = &rest[at + call.len()..];
            if before.is_some_and(|c| c.is_alphanumeric() || c == '_' || c == '.') {
                continue;
            }
            let Some(args) = rest.trim_start().strip_prefix('(') else {
                continue;
            };
            let args = args.split(')').next().unwrap_or(args);
            // `calllib` names the library first; `loadlibrary` names the library and its header.
            let take = if call == "loadlibrary" { 2 } else { 1 };
            for arg in args.split(',').take(take) {
                let arg = arg.trim();
                let quoted = arg
                    .strip_prefix('\'')
                    .and_then(|a| a.strip_suffix('\''))
                    .or_else(|| arg.strip_prefix('"').and_then(|a| a.strip_suffix('"')));
                if let Some(name) = quoted.filter(|n| !n.is_empty() && !n.contains(['/', '\\'])) {
                    out.push(name.to_string());
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod interop_tests {
    use super::{interop_candidates, interop_files_digest};

    #[test]
    fn rebuilding_a_library_changes_the_digest() {
        assert_eq!(interop_files_digest([]), None);
        let first = interop_files_digest([("times_two.mexa64", b"build 1".as_slice())]);
        assert!(first.is_some());
        assert_eq!(
            interop_files_digest([("times_two.mexa64", b"build 1".as_slice())]),
            first
        );
        assert_ne!(
            interop_files_digest([("times_two.mexa64", b"build 2".as_slice())]),
            first
        );
        // The same bytes under another name are another library.
        assert_ne!(
            interop_files_digest([("other.mexa64", b"build 1".as_slice())]),
            first
        );
    }

    #[test]
    fn mex_python_and_library_files_a_wrapper_reaches() {
        let text = "function y = wrap(x)\n% calls helper(x) in a comment\n\
            y = times_two(x) + double(py.shaftlib.solver.diameter(x));\n\
            loadlibrary('gearlib', 'gearlib.h');\n\
            z = calllib(\"gearlib\", 'ratio', 2e3);\nend\n";
        let found = interop_candidates(text);
        for expected in [
            "times_two.mexa64",
            "times_two.mexmaca64",
            "times_two.mexw64",
            "shaftlib.py",
            "shaftlib/__init__.py",
            "shaftlib/solver.py",
            "shaftlib/solver/__init__.py",
            "gearlib.so",
            "libgearlib.dylib",
            "gearlib.dll",
            "gearlib.h",
        ] {
            assert!(found.contains(expected), "{expected}: {found:?}");
        }
        // Comments, numbers' exponents, fields and strings name no file.
        let fields = interop_candidates("y = s(1).gain + 2e3;\n");
        assert!(!fields
            .iter()
            .any(|f| f.starts_with("gain") || f.starts_with("ain")));
        assert!(!fields.iter().any(|f| f.starts_with("e3")));
        for absent in ["helper.mexa64", "e3.mexa64", "diameter.mexa64", "ratio.so"] {
            assert!(!found.contains(absent), "{absent}");
        }
    }
}
