use super::*;

fn catalog() -> impl Iterator<Item = &'static runmat_builtins::BuiltinCatalogEntry> {
    runmat_builtins::builtin_catalog_entries().iter().copied()
}

/// A reviewed name has to be a builtin, and one the catalog alone would refuse.
#[test]
fn every_reviewed_builtin_exists_and_needs_the_review() {
    let reviewed: Vec<_> = REVIEWED
        .iter()
        .chain(CALCULATING.iter().copied().flatten())
        .collect();
    assert_eq!(
        reviewed.iter().collect::<HashSet<_>>().len(),
        reviewed.len()
    );
    for name in reviewed {
        let entry = runmat_builtins::builtin_catalog_entry_by_name(name)
            .unwrap_or_else(|| panic!("{name} is not a builtin"));
        assert!(
            entry
                .contract
                .effects
                .iter()
                .any(|effect| !stays_inside(*effect))
                || entry
                    .contract
                    .capabilities
                    .iter()
                    .any(|need| !provided(*need)),
            "{name} is admitted by its declared effects"
        );
    }
}

/// A name without a catalog entry is refused, whatever it is.
#[test]
fn a_builtin_nobody_declared_is_refused() {
    assert!(!admits_builtin("a_builtin_nobody_declared"));
    for function in runmat_builtins::builtin_functions() {
        if runmat_builtins::builtin_catalog_entry_by_name(function.name).is_none() {
            assert!(!admits_builtin(function.name), "{}", function.name);
        }
    }
}

#[test]
fn builtins_that_reach_outside_are_refused() {
    for name in [
        "system",
        "unix",
        "dos",
        "perl",
        "fwrite",
        "delete",
        "mkdir",
        "rmdir",
        "movefile",
        "copyfile",
        "save",
        "writematrix",
        "writetable",
        "csvwrite",
        "websave",
        "webread",
        "webwrite",
        "tcpclient",
        "tcpserver",
        "sendmail",
        "setenv",
        "getenv",
        "cd",
        "pyrun",
        "pyrunfile",
        "javaObject",
        "javaMethod",
        "loadlibrary",
        "calllib",
        "mex",
        "figure",
        "plot",
        "input",
        "clipboard",
        "getSecret",
        "setpref",
        "savepath",
        "run",
        "diary",
        "batch",
        "parpool",
        "h5write",
        "timer",
        "histogram",
        "colormap",
    ] {
        assert!(!admits_builtin(name), "{name}");
    }
    for name in [
        "sin",
        "readmatrix",
        "fileread",
        "eval",
        "feval",
        "cellfun",
        "fprintf",
        "rng",
        "fopen",
        "h5read",
        "freqz",
        "ga",
        "optimvar",
    ] {
        assert!(admits_builtin(name), "{name}");
    }
}

#[test]
fn a_refusal_says_what_is_not_allowed_and_what_to_do_instead() {
    for (names, says) in [
        (&["system", "perl"][..], "runs another program"),
        (&["pyrun", "pyrunfile"], "runs Python"),
        (&["javaObject"], "runs Java"),
        (&["calllib"], "runs a native library"),
        (&["mex", "h5read"], "uses compiled code"),
        (&["getSecret", "isSecret"], "uses stored secrets"),
        (
            &["webread", "webwrite", "tcpclient", "sendmail"],
            "uses the network",
        ),
        (
            &["delete", "writematrix", "save", "fwrite"],
            "can change files",
        ),
        (
            &["figure", "input", "uigetfile"],
            "uses a window or asks a person",
        ),
        (&["pwd", "getenv", "tempname"], "depends on the computer"),
        (
            &["setpref", "parfeval", "timer"],
            "isn't known to only calculate",
        ),
    ] {
        for name in names {
            let text = refusal(name);
            assert!(text.starts_with(&format!("'{name}' {says}")), "{text}");
            assert!(text.contains("design values can't"), "{text}");
            assert!(!admits_builtin(name), "{name}");
        }
    }
}

/// The names are not in the catalog's effects: they read what the whole program shares.
#[test]
fn saved_simulation_results_are_refused() {
    for name in SHARED_RESULTS {
        assert!(runmat_builtins::builtin_catalog_entry_by_name(name).is_some());
        assert!(!admits_builtin(name), "{name}");
        let text = refusal(name);
        assert!(text.contains("reads saved simulation results"), "{text}");
    }
}

/// A builtin that reads files has to read them through the session's view of its project. A new
/// one is added to this list after its reading was looked at.
#[test]
fn a_new_builtin_that_reads_files_has_to_be_classified() {
    let mut admitted: Vec<_> = catalog()
        .filter(|entry| entry.contract.effects.contains(&EffectKind::FilesystemRead))
        .map(|entry| entry.identity.name)
        .filter(|name| admits_builtin(name))
        .collect();
    admitted.sort_unstable();
    assert_eq!(
        admitted.join("\n"),
        include_str!("reads_files.txt").trim_end()
    );
}

/// The catalog's own category says what a builtin is for. One in a category that reaches outside
/// is admitted only from this list, so a new one is classified by hand.
#[test]
fn a_new_builtin_with_an_outside_purpose_has_to_be_classified() {
    let mut admitted: Vec<_> = catalog()
        .filter(|entry| {
            [
                "io/http",
                "io/net",
                "io/archive",
                "interop",
                "foreign",
                "parallel/cluster",
            ]
            .iter()
            .any(|outside| entry.category.starts_with(outside))
        })
        .map(|entry| entry.identity.name)
        .filter(|name| admits_builtin(name))
        .collect();
    admitted.sort_unstable();
    let known = include_str!("outside_purpose_admitted.txt");
    assert_eq!(admitted.join("\n"), known.trim_end());
}

/// Allowing outside code admits the builtins that run it, and no builtin that only writes files,
/// uses the network or opens a window. A new builtin of these categories is classified by hand.
#[test]
fn every_builtin_about_outside_code_is_classified() {
    for entry in catalog() {
        let name = entry.identity.name;
        let kind = outside_code_kind(name);
        if entry.category.starts_with("interop/") {
            assert!(
                kind.is_some() || NOT_CALLS.contains(&name),
                "{name} has no kind"
            );
        } else {
            assert_eq!(kind.is_some(), PROGRAMS.contains(&name), "{name}");
        }
    }
    for name in NOT_CALLS {
        assert!(!admits_builtin(name), "{name}");
    }
    for (name, kind) in [
        ("system", OutsideCodeKind::Program),
        ("pyrun", OutsideCodeKind::Python),
        ("javaMethod", OutsideCodeKind::Java),
        ("calllib", OutsideCodeKind::NativeLibrary),
    ] {
        assert_eq!(outside_code_kind(name), Some(kind), "{name}");
    }
}

/// Code that reaches the operating system by itself, past the session's files and services. Each
/// file here belongs to a builtin or a service the session refuses, or only reads a setting of
/// RunMat's own. Before adding one, check that a computation-only session can't reach it.
#[test]
fn a_file_with_direct_system_access_has_to_be_classified() {
    let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap();
    let mut found = Vec::new();
    for name in [
        "runmat-runtime",
        "runmat-vm",
        "runmat-core",
        "runmat-accelerate",
    ] {
        visit(&crates.join(name).join("src"), crates, &mut found);
    }
    found.sort_unstable();
    assert_eq!(
        found.join("\n"),
        include_str!("system_access.txt").trim_end()
    );
}

#[test]
fn every_way_to_write_direct_system_access_is_found() {
    for code in [
        "use std::fs;\nfs::read(path)",
        "use std::{\n    fs,\n    io,\n};",
        "use std::{env, io};",
        "let file = File::open(path)?;",
        "let file = std::fs::OpenOptions::new();",
        "let home = std::env::var(name);",
        "std::process::exit(1);",
        "use std::process::Command;",
        "let file = hdf5::File::open(path);",
        "Library::new(path)",
    ] {
        assert!(reaches_the_system(code), "{code}");
    }
    for code in [
        "// std::fs::read(path)",
        "use std::{io, sync::Arc};",
        "runmat_filesystem::read_async(path)",
        "use crate::builtins::io::hdf5::bounded::Archive;",
        "use runmat_filesystem::{File, OpenOptions};",
    ] {
        assert!(!reaches_the_system(code), "{code}");
    }
}

fn reaches_the_system(code: &str) -> bool {
    const ACCESS: &[&str] = &[
        "std::fs::",
        "std::env::",
        "std::process::",
        "std::net::",
        "tokio::fs",
        "Command::new(",
        "TcpStream::connect",
        "UdpSocket",
        "libloading",
        "Library::new(",
        "reqwest::",
        "NativeFsProvider",
        // The native file library opens paths itself.
        "hdf5::",
        " File::open(",
        "(File::open(",
        "File::open)",
    ];
    let code: String = code
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .flat_map(|line| [line, "\n"])
        .collect::<String>()
        // This crate's own module, whose files are looked at themselves.
        .replace("io::hdf5::", "");
    ACCESS.iter().any(|access| code.contains(access))
        || code.split(';').any(|statement| {
            // `use std::fs;` and `use std::{fs, io};`, on one line or several.
            statement
                .rsplit_once("use std::")
                .is_some_and(|(_, names)| {
                    names
                        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                        .any(|name| ["fs", "env", "process", "net"].contains(&name))
                })
        })
}

fn visit(dir: &std::path::Path, root: &std::path::Path, found: &mut Vec<String>) {
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.contains("test") {
            continue;
        }
        if path.is_dir() {
            visit(&path, root, found);
        } else if name.ends_with(".rs") {
            let text = std::fs::read_to_string(&path).unwrap();
            let code = text.split("#[cfg(test)]\nmod ").next().unwrap();
            if reaches_the_system(code) {
                let place = path.strip_prefix(root).unwrap();
                found.push(place.to_string_lossy().replace('\\', "/"));
            }
        }
    }
}
