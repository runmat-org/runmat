//! Declaring a material for a design file: the project's `materials.module` holds the
//! declaration and the file imports it. The material picker (`manage.material`) and the
//! undeclared-material quick fix write the same two edits.
//!
//! The project's module is the nearest `materials.module` in the file's folder or a folder above
//! it, among the files the host supplied. Without one, `materials.module` is created beside the
//! file. A module that already declares the material gets no second declaration. The import
//! goes into an existing import from that module, or on a new line above the first statement.

use std::collections::BTreeMap;

/// The file name of a project's material module.
pub const MODULE: &str = "materials.module";

/// A text insertion: the byte offset and the text inserted there.
pub type Insertion = (usize, String);

/// The edits that declare and import a material in one file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Declaring {
    /// The module's path.
    pub module: String,
    /// The module's text before the edit, when the host holds it; `None` means it is created.
    pub module_text: Option<String>,
    /// The declaration added to the module; `None` when the module declares the name already.
    pub declaration: Option<Insertion>,
    /// The import added to the design file.
    pub import: Insertion,
}

/// The project's module for the file at `path`, and its text when the host holds it.
pub fn module_for<'a>(
    path: &str,
    files: &'a BTreeMap<String, String>,
) -> (String, Option<&'a String>) {
    let mut folder = path.rsplit_once('/').map_or("", |(folder, _)| folder);
    loop {
        let candidate = format!("{folder}/{MODULE}");
        if let Some(text) = files.get(&candidate) {
            return (candidate, Some(text));
        }
        match folder.rsplit_once('/') {
            Some((up, _)) if !up.is_empty() => folder = up,
            _ => break,
        }
    }
    let folder = path.rsplit_once('/').map_or("", |(folder, _)| folder);
    (format!("{folder}/{MODULE}"), None)
}

/// The import path from the file at `path` to `module`, which is in the file's folder or a
/// folder above it: `./materials.module`, `../materials.module`, `../../materials.module`.
pub fn import_path(path: &str, module: &str) -> String {
    let here = path.rsplit_once('/').map_or("", |(folder, _)| folder);
    let there = module.rsplit_once('/').map_or("", |(folder, _)| folder);
    let up = here
        .split('/')
        .count()
        .saturating_sub(there.split('/').count());
    if up == 0 {
        format!("./{MODULE}")
    } else {
        format!("{}{MODULE}", "../".repeat(up))
    }
}

/// The insertion that imports `name` from `from` into `source`: inside the braces of an import
/// from it, or a new line above the first line that is not blank, a comment or an import.
pub fn import_insertion(source: &str, name: &str, from: &str) -> Insertion {
    let quoted = format!("from \"{from}\"");
    let mut offset = 0;
    let mut insert_at = None;
    for line in source.split_inclusive('\n') {
        let trimmed = line.trim();
        if trimmed.starts_with("import {") && trimmed.ends_with(&quoted) {
            if let Some(close) = line.find('}') {
                let before = line[..close].trim_end();
                return (offset + before.len(), format!(", {name}"));
            }
        }
        if insert_at.is_none()
            && !(trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with("import"))
        {
            insert_at = Some(offset);
        }
        offset += line.len();
    }
    (
        insert_at.unwrap_or(0),
        format!("import {{ {name} }} {quoted}\n"),
    )
}

/// The insertion that adds `name`'s declaration ([`super::declaration`]) at the end of the
/// module `text` (`None`: a new, empty module).
pub fn declaration_insertion(text: Option<&str>, name: &str) -> Insertion {
    let declaration = super::declaration(name);
    match text {
        Some(text) => {
            let separator = if text.ends_with("\n\n") || text.is_empty() {
                ""
            } else if text.ends_with('\n') {
                "\n"
            } else {
                "\n\n"
            };
            (text.len(), format!("{separator}{declaration}"))
        }
        None => (0, declaration),
    }
}

/// What writing material `name` (with or without the `material.` prefix) into the file at
/// `path` needs: `None` when `imported`, the names the file's imports bring in, has it.
pub fn declaring(
    path: &str,
    source: &str,
    imported: &[&str],
    files: &BTreeMap<String, String>,
    name: &str,
) -> Option<Declaring> {
    let name = super::material_name(name);
    if imported.contains(&name) {
        return None;
    }
    let (module, text) = module_for(path, files);
    let declared = text.is_some_and(|t| runmat_language::shared::read_module(t).exports(name));
    Some(Declaring {
        declaration: (!declared).then(|| declaration_insertion(text.map(String::as_str), name)),
        import: import_insertion(source, name, &import_path(path, &module)),
        module_text: text.cloned(),
        module,
    })
}

/// `text` with `insertion` applied.
pub fn apply(text: &str, (at, inserted): &Insertion) -> String {
    let mut out = String::with_capacity(text.len() + inserted.len());
    out.push_str(&text[..*at]);
    out.push_str(inserted);
    out.push_str(&text[*at..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_nearest_module_is_used_and_the_import_reaches_it() {
        let mut files = BTreeMap::new();
        files.insert(
            "/p/materials.module".to_owned(),
            "material oak = { mass_density = 750 kg/m^3 }\n".to_owned(),
        );
        let source = "// A bracket.\npart bracket {\n}\n";
        let found = declaring("/p/mech/bracket.part", source, &[], &files, "material.abs").unwrap();
        assert_eq!(found.module, "/p/materials.module");
        assert_eq!(
            found.declaration,
            Some((
                files["/p/materials.module"].len(),
                "\n/// ABS\nmaterial abs = { mass_density = 1050 kg/m^3, color = \"#e6e6e0\" }\n"
                    .to_owned()
            ))
        );
        assert_eq!(
            found.import,
            (
                "// A bracket.\n".len(),
                "import { abs } from \"../materials.module\"\n".to_owned()
            )
        );
        // The module declares oak already: only the import is written.
        let oak = declaring("/p/mech/bracket.part", source, &[], &files, "oak").unwrap();
        assert_eq!(oak.declaration, None);
        // An import from the module takes the name inside its braces.
        let importing = "import { oak } from \"../materials.module\"\npart bracket {\n}\n";
        let (at, text) = import_insertion(importing, "abs", "../materials.module");
        assert_eq!(
            apply(importing, &(at, text)),
            "import { oak, abs } from \"../materials.module\"\npart bracket {\n}\n"
        );
    }

    #[test]
    fn without_a_module_one_is_created_beside_the_file() {
        let found = declaring(
            "/p/block.part",
            "part block {\n}\n",
            &[],
            &BTreeMap::new(),
            "x",
        )
        .unwrap();
        assert_eq!(found.module, "/p/materials.module");
        assert_eq!(found.module_text, None);
        assert_eq!(found.declaration, Some((0, "material x = {}\n".to_owned())));
        assert_eq!(
            found.import,
            (0, "import { x } from \"./materials.module\"\n".to_owned())
        );
    }
}
