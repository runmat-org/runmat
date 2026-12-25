//! A part or an assembly as a simulation study's geometry source.
//!
//! A study that names `file = "./arm.part"` (or an `.assembly`) gets its exact geometry from one
//! regeneration on the installed kernel: [`study_geometry`] regenerates the design and writes the
//! exact B-rep as STEP AP242 in memory, the same artifact the design's STEP export is. Its
//! regions travel as the entity names of that artifact: every face of a face region carries the
//! region's name (or `label`), and every output body is a product under its output's name. The
//! study reads those names exactly as it reads the names of an imported STEP file, so the
//! geometry and its regions come from the same evaluation and cannot disagree.
//!
//! The bytes are deterministic. The writer's timestamp is replaced by a fixed one, the assembly
//! occurrence ids (which the writer numbers from a process-wide counter, so a second write of the
//! same assembly in one process would carry new ones) are renumbered in file order, and the
//! header's description carries the SHA-256 of the design's source closure (the file and every
//! part, sub-assembly and imported STEP file it reads). The study's geometry identity therefore
//! changes when any of those sources changes and stays the same when none does, however many
//! times one process regenerates the design.

use crate::runtime::{dependency_files, Files};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

/// The design file kinds a study can read as geometry.
pub fn is_study_design(path: &str) -> bool {
    path.ends_with(".part") || path.ends_with(".assembly")
}

/// The exact STEP AP242 bytes of the part or assembly at `path`, regenerated from `files` (which
/// hold it and every file it reads) in its named `configuration` (the default when `None`).
pub fn study_geometry(
    path: &str,
    files: &Files,
    configuration: Option<&str>,
) -> Result<Vec<u8>, String> {
    let text = files
        .get(path)
        .ok_or_else(|| format!("`{path}` is not among the design files read"))?;
    let step = crate::runtime::values_host::with_files(files, || {
        if path.ends_with(".assembly") {
            super::assembly_step_in(path, text, files, configuration, None)
                .map(|out| out.map(|out| out.step))
        } else if path.ends_with(".part") {
            super::part_study_step_in(path, text, files, configuration)
        } else {
            Err(format!("`{path}` is not a .part or .assembly file"))
        }
    })?;
    let step = step.ok_or_else(|| {
        if path.ends_with(".assembly") {
            format!("`{path}` places no part, or the installed design kernel writes no exact STEP")
        } else {
            format!("the installed design kernel writes no exact STEP for `{path}`")
        }
    })?;
    let text = String::from_utf8(step).map_err(|_| "the kernel's STEP file is not text")?;
    Ok(deterministic_step(&text, &source_closure_digest(path, files)).into_bytes())
}

/// Every file `path` reads, transitively, that `files` holds, `path` first.
pub fn source_closure(path: &str, files: &Files) -> Vec<String> {
    let mut seen = BTreeSet::from([path.to_owned()]);
    let mut order = vec![path.to_owned()];
    let mut next = 0;
    while next < order.len() {
        let current = order[next].clone();
        next += 1;
        let Some(text) = files.get(&current) else {
            continue;
        };
        if !(is_study_design(&current)) {
            continue;
        }
        for dependency in dependency_files(&current, text, files) {
            if files.contains_key(&dependency) && seen.insert(dependency.clone()) {
                order.push(dependency);
            }
        }
        // The `.m` functions its values call, with everything they can call in their folders.
        for file in value_functions(&current, text, files) {
            if seen.insert(file.clone()) {
                order.push(file);
            }
        }
    }
    order
}

/// The `.m` files `files` holds in the folders the functions of `path`'s values are found in.
fn value_functions(path: &str, text: &str, files: &Files) -> Vec<String> {
    if !path.ends_with(".part") {
        return Vec::new();
    }
    let Some(document) = runmat_cad::syntax::parse_part(path, text).document else {
        return Vec::new();
    };
    let folders = runmat_cad::value::m_functions::call_folders(path, text, &document);
    files
        .keys()
        .filter(|file| {
            file.ends_with(".m")
                && folders
                    .iter()
                    .any(|f| f.strip_suffix('/') == Some(folder(file)))
        })
        .cloned()
        .collect()
}

/// SHA-256 over the source closure: each file's path relative to `path`'s folder and the
/// SHA-256 of its text, in path order. Moving the project folder leaves it unchanged.
pub fn source_closure_digest(path: &str, files: &Files) -> String {
    let mut entries: Vec<(String, String)> = source_closure(path, files)
        .into_iter()
        .filter_map(|file| {
            let text = files.get(&file)?;
            Some((
                relative_to(folder(path), &file),
                hex::encode(Sha256::digest(text.as_bytes())),
            ))
        })
        .collect();
    entries.sort();
    let mut hasher = Sha256::new();
    for (file, digest) in entries {
        hasher.update(file.as_bytes());
        hasher.update([0]);
        hasher.update(digest.as_bytes());
        hasher.update([b'\n']);
    }
    hex::encode(hasher.finalize())
}

fn folder(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(folder, _)| folder)
}

/// `file` relative to `base` (both slash-separated, normalized).
fn relative_to(base: &str, file: &str) -> String {
    let base: Vec<&str> = base.split('/').filter(|s| !s.is_empty()).collect();
    let target: Vec<&str> = file.split('/').filter(|s| !s.is_empty()).collect();
    let common = base.iter().zip(&target).take_while(|(a, b)| a == b).count();
    let mut out: Vec<&str> = vec![".."; base.len() - common];
    out.extend(&target[common..]);
    out.join("/")
}

/// The STEP text with a fixed `FILE_NAME` timestamp, a `FILE_DESCRIPTION` naming the source
/// closure's digest and the assembly occurrence ids numbered in file order. The rest of the data
/// section is untouched.
fn deterministic_step(step: &str, closure: &str) -> String {
    let Some(end) = step.find("ENDSEC;") else {
        return step.to_owned();
    };
    let (header, data) = step.split_at(end);
    let header = replace_statement(header, "FILE_DESCRIPTION(", |_| {
        format!("FILE_DESCRIPTION(('RunMat study geometry','sources sha256:{closure}'),'2;1');")
    });
    let header = replace_statement(&header, "FILE_NAME(", |statement| {
        replace_quoted(statement, 1, "1970-01-01T00:00:00")
    });
    format!("{header}{}", renumber_occurrences(data))
}

/// `data` with the id (first attribute) of each `NEXT_ASSEMBLY_USAGE_OCCURRENCE` set to 1, 2, …
/// in file order. The writer numbers these ids from a counter that lives as long as the process,
/// so the second write of an assembly would otherwise read `'3','4'` where the first read `'1','2'`.
fn renumber_occurrences(data: &str) -> String {
    const OCCURRENCE: &str = "NEXT_ASSEMBLY_USAGE_OCCURRENCE(";
    let mut out = String::with_capacity(data.len());
    let mut rest = data;
    let mut next = 1usize;
    // Statement by statement, so text inside a quoted string is never read as an entity.
    while let Some(len) = statement_len(rest) {
        let statement = &rest[..len];
        let entity = statement
            .split_once('=')
            .map(|(_, entity)| entity.trim_start())
            .filter(|entity| entity.starts_with(OCCURRENCE));
        match entity {
            Some(entity) if entity[OCCURRENCE.len()..].trim_start().starts_with('\'') => {
                let head = statement.len() - entity.len() + OCCURRENCE.len();
                out.push_str(&statement[..head]);
                out.push_str(&replace_quoted(&statement[head..], 0, &next.to_string()));
                next += 1;
            }
            _ => out.push_str(statement),
        }
        rest = &rest[len..];
    }
    out.push_str(rest);
    out
}

/// `text` with the statement starting at `start` (through its `;`) replaced by `with(statement)`.
fn replace_statement(text: &str, start: &str, with: impl Fn(&str) -> String) -> String {
    let Some(at) = text.find(start) else {
        return text.to_owned();
    };
    let Some(len) = statement_len(&text[at..]) else {
        return text.to_owned();
    };
    format!(
        "{}{}{}",
        &text[..at],
        with(&text[at..at + len]),
        &text[at + len..]
    )
}

/// The length of the statement at the start of `text` through its terminating `;`, skipping
/// quoted strings (STEP doubles a quote inside a string).
fn statement_len(text: &str) -> Option<usize> {
    let mut quoted = false;
    for (i, c) in text.char_indices() {
        match c {
            '\'' => quoted = !quoted,
            ';' if !quoted => return Some(i + 1),
            _ => {}
        }
    }
    None
}

/// `statement` with its `index`th quoted string (0-based) replaced by `value`.
fn replace_quoted(statement: &str, index: usize, value: &str) -> String {
    let mut seen = 0;
    let mut open = None;
    for (i, c) in statement.char_indices() {
        if c != '\'' {
            continue;
        }
        match open {
            None => open = Some(i),
            Some(start) => {
                // A doubled quote is an escaped quote inside the string.
                if statement[i + 1..].starts_with('\'') {
                    continue;
                }
                if seen == index {
                    return format!("{}'{value}'{}", &statement[..start], &statement[i + 1..]);
                }
                seen += 1;
                open = None;
            }
        }
    }
    statement.to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: &str = "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('Open CASCADE Model'),'2;1');\nFILE_NAME('Open CASCADE Shape Model','2026-11-07T09:25:36',('Author'),(\n    'Open CASCADE'),'Open CASCADE STEP processor 7.8','Open CASCADE 7.8'\n  ,'Unknown');\nFILE_SCHEMA(('X'));\nENDSEC;\nDATA;\n#1 = PRODUCT('a;b','2026-11-07T09:25:36','',(#2));\nENDSEC;\n";

    #[test]
    fn header_timestamp_is_fixed_and_names_the_source_closure() {
        let out = deterministic_step(HEADER, "abc");
        assert!(
            out.contains("FILE_DESCRIPTION(('RunMat study geometry','sources sha256:abc'),'2;1');")
        );
        assert!(out.contains("FILE_NAME('Open CASCADE Shape Model','1970-01-01T00:00:00',"));
        // The data section is untouched, timestamp-like strings included.
        assert!(out.contains("#1 = PRODUCT('a;b','2026-11-07T09:25:36','',(#2));"));
        // A later write (the header's timestamp comes first) gives the same bytes.
        let later = HEADER.replacen("2026-11-07T09:25:36", "2026-11-08T11:11:11", 1);
        assert_ne!(later, HEADER);
        assert_eq!(deterministic_step(&later, "abc"), out);
    }

    /// The camera drone's arm study regenerated twice in one browser geometry host wrote
    /// `NEXT_ASSEMBLY_USAGE_OCCURRENCE('1','arm',…)` and then `('3','arm',…)`: the check's digest
    /// and the Model view's preview digest differed, and the preview said the geometry changed
    /// after checking. Both writes give the same bytes.
    #[test]
    fn a_second_write_of_an_assembly_gives_the_same_bytes() {
        let write = |first: usize| {
            format!(
                "ISO-10303-21;\nHEADER;\nFILE_NAME('m','2026-12-12T10:38:52',(''),(''),'','','');\nENDSEC;\nDATA;\n\
#5 = PRODUCT_DEFINITION('design','',#6,#7);\n\
#3214 = NEXT_ASSEMBLY_USAGE_OCCURRENCE('{}','arm','',#5,#31,$);\n\
#4604 = NEXT_ASSEMBLY_USAGE_OCCURRENCE(\n  '{}','motor_pod','',#5,#3218,$);\n\
#4605 = NEXT_ASSEMBLY_USAGE_OCCURRENCE($,'unnamed','',#5,#3219,$);\n\
#4606 = PRODUCT('x;y','NEXT_ASSEMBLY_USAGE_OCCURRENCE(','',(#2));\nENDSEC;\nEND-ISO-10303-21;\n",
                first,
                first + 1
            )
        };
        let first = deterministic_step(&write(1), "abc");
        assert_eq!(deterministic_step(&write(3), "abc"), first);
        assert!(first.contains("#3214 = NEXT_ASSEMBLY_USAGE_OCCURRENCE('1','arm','',#5,#31,$);"));
        assert!(first.contains("NEXT_ASSEMBLY_USAGE_OCCURRENCE(\n  '2','motor_pod'"));
        // An occurrence without an id keeps its attributes; other entities are untouched.
        assert!(
            first.contains("#4605 = NEXT_ASSEMBLY_USAGE_OCCURRENCE($,'unnamed','',#5,#3219,$);")
        );
        assert!(first.contains("#5 = PRODUCT_DEFINITION('design','',#6,#7);"));
    }

    #[test]
    fn the_source_closure_follows_an_assemblys_parts_and_a_parts_step_imports() {
        let mut files = Files::new();
        files.insert(
            "/p/sim/study.assembly".into(),
            "import { arm } from \"../mech/arm\"\n\nassembly study {\n    instance arm : arm\n}\n"
                .into(),
        );
        files.insert(
            "/p/mech/arm/arm.part".into(),
            "part arm {\n    feature s = import(source = \"./arm.step\", digest = arm_step)\n}\n"
                .into(),
        );
        files.insert("/p/mech/arm/arm.step".into(), "ISO-10303-21;".into());
        files.insert("/p/mech/other/other.part".into(), "runmat 0.7\n".into());
        let closure = source_closure("/p/sim/study.assembly", &files);
        assert_eq!(closure[0], "/p/sim/study.assembly");
        assert!(
            closure.contains(&"/p/mech/arm/arm.part".to_owned()),
            "{closure:?}"
        );
        assert!(
            closure.contains(&"/p/mech/arm/arm.step".to_owned()),
            "{closure:?}"
        );
        assert!(!closure.contains(&"/p/mech/other/other.part".to_owned()));
        let before = source_closure_digest("/p/sim/study.assembly", &files);
        // Unrelated files leave the identity alone; a dependency's edit changes it.
        files.insert("/p/mech/other/other.part".into(), "// edited\n".into());
        assert_eq!(
            before,
            source_closure_digest("/p/sim/study.assembly", &files)
        );
        files.insert("/p/mech/arm/arm.step".into(), "ISO-10303-21; edited".into());
        assert_ne!(
            before,
            source_closure_digest("/p/sim/study.assembly", &files)
        );
        // Moving the project keeps the identity.
        let moved: Files = files
            .iter()
            .map(|(k, v)| (k.replacen("/p/", "/q/r/", 1), v.clone()))
            .collect();
        assert_eq!(
            source_closure_digest("/p/sim/study.assembly", &files),
            source_closure_digest("/q/r/sim/study.assembly", &moved)
        );
    }

    #[test]
    fn a_part_whose_feature_fails_is_refused_with_that_error() {
        let mut files = Files::new();
        let part = "part skid {\n    feature rail = extrude(profile = sketch.missing, distance = 3 mm)\n}\n";
        files.insert("/p/mech/skid.part".into(), part.into());
        let error = study_geometry("/p/mech/skid.part", &files, None)
            .expect_err("a failed feature refuses the study geometry");
        assert!(
            error.starts_with("`skid.part` doesn't regenerate (line 2): "),
            "{error}"
        );
        assert!(error.contains("missing"), "{error}");
    }

    #[test]
    fn relative_paths_climb_out_of_the_study_folder() {
        assert_eq!(
            relative_to("/p/sim", "/p/mech/arm.part"),
            "../mech/arm.part"
        );
        assert_eq!(relative_to("/p/sim", "/p/sim/a.part"), "a.part");
    }
}
