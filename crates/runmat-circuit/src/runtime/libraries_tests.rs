use super::*;

const HEAD: &str = "";

/// A file with `imports` (`(path, names as the import list writes them)`) and `body`.
fn lib(imports: &[(&str, &str)], body: &str) -> String {
    let uses: String = imports
        .iter()
        .map(|(path, names)| format!("import {{ {names} }} from \"{path}\"\n"))
        .collect();
    format!("{HEAD}{uses}\n{body}\n")
}

fn part(mpn: &str, package: &str) -> String {
    format!("part \"{mpn}\" = {{ manufacturer = \"M\", package = {package}, pins = [{{ name = A, pad = \"1\" }}, {{ name = B, pad = \"2\" }}] }}")
}

fn files(entries: &[(&str, String)]) -> Files {
    entries
        .iter()
        .map(|(p, t)| (p.to_string(), t.clone()))
        .collect()
}

fn design(path: &str, f: &Files) -> Design {
    let parsed = parse_circuit(path, &f[path]);
    parsed
        .design
        .unwrap_or_else(|| panic!("{path}: {:?}", parsed.diagnostics))
}

fn resolved(path: &str, f: &Files) -> Result<(Design, Origins), LibraryError> {
    resolve(path, &f[path], &design(path, f), f)
}

#[test]
fn a_library_brings_its_declarations_and_those_it_uses_into_scope() {
    let f = files(&[
        ("/p/lib/base.module", lib(&[], &part("R-BASE", "\"R0402\""))),
        (
            "/p/lib/a.module",
            lib(&[("base.module", "\"R-BASE\"")], &part("R-A", "\"R0603\"")),
        ),
        // `b` reaches `base` too: the same file, not a second declaration.
        (
            "/p/lib/b.module",
            lib(
                &[("./base.module", "\"R-BASE\"")],
                &part("R-B", "\"R0805\""),
            ),
        ),
        (
            "/p/top.module",
            lib(
                &[
                    ("lib/a.module", "\"R-A\""),
                    ("lib/b.module", "\"R-B\""),
                    ("lib/base.module", "\"R-BASE\""),
                ],
                "",
            ),
        ),
    ]);
    let (scope, origins) = resolved("/p/top.module", &f).unwrap();
    assert_eq!(
        scope.parts.keys().collect::<Vec<_>>(),
        ["R-A", "R-B", "R-BASE"]
    );
    assert_eq!(
        origins[&("part".to_string(), "R-BASE".to_string())],
        "/p/lib/base.module"
    );
    assert_eq!(
        library_dependencies("/p/top.module", &design("/p/top.module", &f)),
        ["/p/lib/a.module", "/p/lib/b.module", "/p/lib/base.module"]
    );
    // Only what a file imports comes into its scope.
    let f = files(&[
        ("/p/lib/base.module", lib(&[], &part("R-BASE", "\"R0402\""))),
        (
            "/p/lib/a.module",
            lib(
                &[],
                &format!(
                    "{}\n\n{}",
                    part("R-A", "\"R0603\""),
                    part("R-X", "\"R0603\"")
                ),
            ),
        ),
        ("/p/top.module", lib(&[("lib/a.module", "\"R-A\"")], "")),
    ]);
    let (scope, _) = resolved("/p/top.module", &f).unwrap();
    assert_eq!(scope.parts.keys().collect::<Vec<_>>(), ["R-A"]);
    let f = files(&[
        ("/p/lib/a.module", lib(&[], &part("R-A", "\"R0603\""))),
        ("/p/top.module", lib(&[("lib/a.module", "\"R-Z\"")], "")),
    ]);
    assert_eq!(
        resolved("/p/top.module", &f).unwrap_err().message,
        "the library \"lib/a.module\" declares no `R-Z`"
    );
}

#[test]
fn a_name_declared_in_two_files_names_both() {
    let f = files(&[
        ("/p/a.module", lib(&[], &part("R1", "\"R0402\""))),
        ("/p/b.module", lib(&[], &part("R1", "\"R0603\""))),
        (
            "/p/top.module",
            lib(&[("a.module", "R1"), ("b.module", "R1 as r1_b")], ""),
        ),
    ]);
    let e = resolved("/p/top.module", &f).unwrap_err();
    assert_eq!(
        e.message,
        "part `R1` is declared in both /p/a.module and /p/b.module; rename one or remove one"
    );
    // A file's own declaration and a used one of the same name, too.
    let f = files(&[
        ("/p/a.module", lib(&[], &part("R1", "\"R0402\""))),
        (
            "/p/top.module",
            lib(&[("a.module", "R1")], &part("R1", "\"R0603\"")),
        ),
    ]);
    assert!(resolved("/p/top.module", &f)
        .unwrap_err()
        .message
        .contains("both /p/top.module and /p/a.module"));
}

#[test]
fn a_cycle_lists_the_chain_and_a_missing_file_names_its_path() {
    let f = files(&[
        ("/p/a.module", lib(&[("b.module", "x")], "")),
        ("/p/b.module", lib(&[("a.module", "x")], "")),
        ("/p/top.module", lib(&[("a.module", "x")], "")),
    ]);
    let e = resolved("/p/top.module", &f).unwrap_err();
    assert_eq!(e.file, "/p/b.module");
    assert_eq!(
        e.message,
        "these libraries use each other in a cycle: /p/a.module → /p/b.module → /p/a.module"
    );
    let text = &f["/p/b.module"];
    assert_eq!(&text[e.start..e.end], "\"a.module\"");

    let f = files(&[("/p/top.module", lib(&[("lib/gone.module", "x")], ""))]);
    let e = resolved("/p/top.module", &f).unwrap_err();
    assert_eq!(
        e.message,
        "\"lib/gone.module\" can't be read: no file /p/lib/gone.module"
    );

    let f = files(&[
        (
            "/p/board.circuit",
            format!("{HEAD}circuit board {{\n    sheet main {{\n    }}\n}}\n"),
        ),
        ("/p/top.module", lib(&[("board.circuit", "board")], "")),
    ]);
    // An imported circuit is no library: its sheets come in through `resolve_uses`.
    let (scope, _) = resolved("/p/top.module", &f).unwrap();
    assert!(scope.parts.is_empty());
}

#[test]
fn a_library_part_names_a_footprint_from_another_library() {
    let lcc = "footprint lcc4 = {\n    pads = [\n        { number = \"1\", shape = rect, size = [1, 1] mm, at = [-1, 0] mm, layers = smd },\n        { number = \"2\", shape = rect, size = [1, 1] mm, at = [1, 0] mm, layers = smd }\n    ],\n    courtyard = rect([-2, -1] mm, [2, 1] mm)\n}";
    let f = files(&[
        ("/p/footprints/lcc4.module", lib(&[], lcc)),
        (
            "/p/parts.module",
            lib(
                &[("footprints/lcc4.module", "lcc4")],
                &part("MOD-1", "lcc4"),
            ),
        ),
    ]);
    let own = design("/p/parts.module", &f);
    let (scope, _) = resolved("/p/parts.module", &f).unwrap();
    assert_eq!(
        library_findings("/p/parts.module", &own, &scope, &f),
        Vec::<String>::new()
    );
    // Without the footprint library, the part names what it can't find.
    let f = files(&[("/p/parts.module", lib(&[], &part("MOD-1", "lcc4")))]);
    let own = design("/p/parts.module", &f);
    assert_eq!(
        library_findings("/p/parts.module", &own, &own, &f),
        ["part `MOD-1`: no footprint `lcc4` is declared here or in a library this file uses"]
    );
}
