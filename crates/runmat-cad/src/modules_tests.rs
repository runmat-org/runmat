use super::*;
use crate::syntax::{parse_assembly_in, parse_drawing_in, print_assembly};

const SEAT: &str = "part seat_frame {\n}\n";

fn part(name: &str) -> String {
    format!("part {name} {{\n}}\n")
}

fn files() -> Vec<(String, String)> {
    vec![
        ("/p/runmat.toml".into(), String::new()),
        ("/p/skeleton.part".into(), part("skeleton")),
        ("/p/cabin/seat_frame.part".into(), SEAT.into()),
        ("/p/cabin/galley.part".into(), part("galley")),
        (
            "/p/cabin/bulk.m".into(),
            "function x = bulk()\nx = 1;\nend\n".into(),
        ),
        ("/p/+hardware/rivet.part".into(), part("rivet")),
        ("/p/+hardware/+fasteners/nut.part".into(), part("nut")),
    ]
}

fn scope_with(extra: &[(&str, &str)]) -> ModuleScope {
    let mut all = files();
    all.extend(extra.iter().map(|(p, t)| (p.to_string(), t.to_string())));
    ModuleScope::from_files(all.iter().map(|(p, t)| (p.as_str(), t.as_str())))
}

const CABIN: &str = r#"import * as hw from "../+hardware"
import { seat_frame } from "./seat_frame.part"
import { galley } from "./galley.part"
import { rivet } from "../+hardware/rivet.part"
import { nut } from "../+hardware/+fasteners"
import { skeleton } from ".."

assembly cabin {
    instance seat : seat_frame
    instance galley : galley
    instance rivet : rivet
    instance nut : nut
    instance skeleton : skeleton
    instance rivet2 : hw.rivet
}
"#;

#[test]
fn symbols_resolve_through_folders_aliases_and_packages() {
    let scope = scope_with(&[("/p/cabin/cabin.assembly", CABIN)]);
    let parsed = parse_assembly_in("/p/cabin/cabin.assembly", CABIN, &scope);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    let doc = parsed.document.unwrap();
    let files: Vec<&str> = doc
        .occurrences
        .iter()
        .map(|o| o.source.definition.file.as_str())
        .collect();
    assert_eq!(
        files,
        [
            "/p/cabin/seat_frame.part",
            "/p/cabin/galley.part",
            "/p/+hardware/rivet.part",
            "/p/+hardware/+fasteners/nut.part",
            "/p/skeleton.part",
            "/p/+hardware/rivet.part",
        ]
    );
    // `.m` stems are in the folder's scope too (report 12 §3.2), for value calls.
    assert!(scope.scope.folders["/p/cabin"].functions.contains("bulk"));
}

#[test]
fn printing_writes_the_module_form_and_reads_back() {
    let scope = scope_with(&[("/p/cabin/cabin.assembly", CABIN)]);
    let doc = parse_assembly_in("/p/cabin/cabin.assembly", CABIN, &scope)
        .document
        .unwrap();
    let text = print_assembly(&doc, &[]).unwrap();
    // Each design prints through an import of its file.
    for line in [
        "import { seat_frame } from \"./seat_frame.part\"\n",
        "import { rivet } from \"../+hardware/rivet.part\"\n",
        "import { nut } from \"../+hardware/+fasteners/nut.part\"\n",
        "import { skeleton } from \"../skeleton.part\"\n",
        "    instance seat : seat_frame\n",
        "    instance rivet2 : rivet\n",
    ] {
        assert!(text.contains(line), "{line}---\n{text}");
    }
    let again = parse_assembly_in("/p/cabin/cabin.assembly", &text, &scope);
    assert!(
        again.diagnostics.is_empty(),
        "{:?}\n{text}",
        again.diagnostics
    );
    assert_eq!(again.document.unwrap().occurrences, doc.occurrences);
}

#[test]
fn unknown_and_duplicate_designs_are_errors_naming_the_files() {
    let text = "import { seet_frame } from \"./seet_frame.part\"\n\nassembly cabin {\n    instance seat : seet_frame\n}\n";
    let scope = scope_with(&[("/p/cabin/cabin.assembly", text)]);
    let parsed = parse_assembly_in("/p/cabin/cabin.assembly", text, &scope);
    let m = &parsed.diagnostics[0].message;
    assert!(
        m.contains("`./seet_frame.part` is neither a design file nor a folder")
            && m.contains("did you mean `./seat_frame.part`?"),
        "{m}"
    );
    assert!(
        parsed.diagnostics[0].span.start > 0,
        "the error sits on the occurrence"
    );

    // Imported from the folder, the name is the folder's, and two files declare it.
    let text = "import { galley } from \".\"\n\nassembly cabin {\n    instance g : galley\n}\n";
    let other = "part galley_b {\n    output galley = { body = feature.x.body }\n}\n";
    let scope = scope_with(&[
        ("/p/cabin/cabin.assembly", text),
        ("/p/cabin/galley_b.part", other),
    ]);
    let parsed = parse_assembly_in("/p/cabin/cabin.assembly", text, &scope);
    let m = &parsed.diagnostics[0].message;
    assert!(
        m.contains("declared twice")
            && m.contains("/p/cabin/galley.part")
            && m.contains("/p/cabin/galley_b.part"),
        "{m}"
    );
    assert_eq!(scope.problems().len(), 1);
}

#[test]
fn use_cycles_between_folders_are_errors() {
    let a = "import { b } from \"../b\"\n\nassembly a {\n    instance b : b\n}\n";
    let b = "import { a } from \"../a\"\n\nassembly b {\n    instance a : a\n}\n";
    let scope = scope_with(&[
        ("/p/a/a.assembly", a),
        ("/p/b/b.assembly", b),
        ("/p/b/b.part", &part("b")),
    ]);
    let cycles: Vec<String> = scope.problems().iter().map(problem_text).collect();
    assert_eq!(
        cycles,
        ["folders use each other in a cycle: /p/a → /p/b → /p/a"]
    );
}

#[test]
fn importing_a_module_from_a_folder_above_is_no_folder_cycle() {
    // The top assembly places a part from a subfolder; that part imports its material from the
    // project's module at the top. The module names no designs, so the folders form no cycle.
    let top = "import { arm } from \"./arm\"\n\nassembly top {\n    instance arm : arm\n}\n";
    let arm = "import { steel } from \"../materials.module\"\n\npart arm {\n}\n";
    let scope = scope_with(&[
        ("/p/top.assembly", top),
        ("/p/arm/arm.part", arm),
        ("/p/materials.module", "material steel = {}\n"),
    ]);
    assert_eq!(
        scope
            .problems()
            .iter()
            .map(problem_text)
            .collect::<Vec<_>>(),
        Vec::<String>::new()
    );
}

#[test]
fn interface_frames_and_drawing_models_name_designs() {
    let text = r#"import { skeleton } from "./skeleton.part"
import { cabin } from "./cabin"

assembly top {
    instance skeleton : skeleton
    instance cabin : cabin = {
        placement = attach(own = { anchor = origin }, to = { frame = interface, part = skeleton, name = cabin })
    }
}
"#;
    let cabin = "assembly cabin {\n}\n";
    let scope = scope_with(&[
        ("/p/top.assembly", text),
        ("/p/cabin/cabin.assembly", cabin),
    ]);
    let parsed = parse_assembly_in("/p/top.assembly", text, &scope);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    let doc = parsed.document.unwrap();
    let json = serde_json::to_string(&doc.occurrences[1].placement).unwrap();
    assert!(json.contains("\"file\":\"/p/skeleton.part\""), "{json}");
    let printed = print_assembly(&doc, &[]).unwrap();
    assert!(
        printed.contains("frame = interface, part = skeleton, name = cabin"),
        "{printed}"
    );
    assert!(
        printed.contains("import { cabin } from \"./cabin/cabin.assembly\"")
            && printed.contains("instance cabin : cabin"),
        "{printed}"
    );

    let drawing = r#"import { seat_frame } from "./cabin"

drawing seat {
    format a3 = { size = iso(name = A3), title_block = [] }

    sheet s1 {
        format = a3
        scale = 1/1
        projection = third_angle

        view front = standard(orientation = front, model = seat_frame, at = [150, 165] mm, display = hidden_lines)
    }
}
"#;
    let scope = scope_with(&[("/p/seat.drawing", drawing)]);
    let parsed = parse_drawing_in("/p/seat.drawing", drawing, &scope);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    assert_eq!(
        parsed.document.unwrap().views[0].model.file.as_str(),
        "/p/cabin/seat_frame.part"
    );
}

#[test]
fn dependencies_list_the_files_and_folders_a_file_imports() {
    // A file import lists its file; a folder import lists the folder.
    assert_eq!(
        dependencies("/p/cabin/cabin.assembly", CABIN),
        [
            "/p/",
            "/p/+hardware/",
            "/p/+hardware/+fasteners/",
            "/p/+hardware/rivet.part",
            "/p/cabin/galley.part",
            "/p/cabin/seat_frame.part",
        ]
    );
}

#[test]
fn module_text_is_relative_or_a_package() {
    assert_eq!(module_text("/p/a.assembly", "/p/b.part"), None);
    assert_eq!(
        module_text("/p/a.assembly", "/p/cabin/b.part").as_deref(),
        Some("./cabin")
    );
    assert_eq!(
        module_text("/p/wing/a.assembly", "/p/cabin/b.part").as_deref(),
        Some("../cabin")
    );
    assert_eq!(
        module_text("/p/wing/a.assembly", "/p/b.part").as_deref(),
        Some("..")
    );
    assert_eq!(
        module_text("/p/wing/a.assembly", "/p/+hw/b.part").as_deref(),
        Some("hw")
    );
    assert_eq!(
        module_text("a.assembly", "+hw/+x/b.part").as_deref(),
        Some("hw.x")
    );
}

/// A package is searched for in the referring folder, then each folder above it, as MATLAB's
/// path is searched in order (report 12 §3.2: the first on the path wins). A `+hardware` in
/// `cabin/` shadows the project's for designs in `cabin/`; other folders still reach the
/// project's.
#[test]
fn a_nearer_package_shadows_an_outer_one() {
    let scope = scope_with(&[
        ("/p/cabin/+hardware/rivet.part", &part("rivet")),
        ("/p/wing/rib.part", &part("rib")),
    ]);
    assert_eq!(
        scope.locate("/p/cabin/cabin.assembly", "part", "rivet", Some("hardware")),
        Ok("/p/cabin/+hardware/rivet.part".to_string())
    );
    assert_eq!(
        scope.locate("/p/wing/wing.assembly", "part", "rivet", Some("hardware")),
        Ok("/p/+hardware/rivet.part".to_string())
    );
    // The two `rivet`s are in different folders: no duplicate.
    assert!(scope.problems().is_empty(), "{:?}", scope.problems());
}

/// An override's replacement names its design the way an instance does: by the local name an
/// import gives, pinned on the import line. It binds to the file and prints back by that name;
/// a name no import gives is an error, even when the folder holds the design.
#[test]
fn a_replacement_names_its_design_by_symbol() {
    let text = "import { row } from \"./row.assembly\"\nimport { galley } from \"./galley.part\"\nimport { rivet } from \"../+hardware/rivet.part\" @ \"B\"\n\nassembly cabin {\n    instance row : row = {\n        overrides = {\n            seat = { replace = galley }\n            bolt = { replace = rivet }\n        }\n    }\n}\n";
    let row =
        "import { seat_frame } from \"./seat_frame.part\"\n\nassembly row {\n    instance seat : seat_frame\n    instance bolt : seat_frame\n}\n";
    let scope = scope_with(&[
        ("/p/cabin/cabin.assembly", text),
        ("/p/cabin/row.assembly", row),
    ]);
    let parsed = parse_assembly_in("/p/cabin/cabin.assembly", text, &scope);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    let doc = parsed.document.unwrap();
    let replaced: Vec<String> = doc.occurrences[0]
        .overrides
        .iter()
        .filter_map(|o| match &o.set {
            crate::assembly::OverrideKind::Replace { source } => {
                Some(source.definition.file.0.clone())
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        replaced,
        ["/p/cabin/galley.part", "/p/+hardware/rivet.part"]
    );
    let printed = print_assembly(&doc, &[]).unwrap();
    assert!(
        printed.contains("seat = { replace = galley }\n"),
        "{printed}"
    );
    assert!(
        printed.contains("bolt = { replace = rivet }\n"),
        "{printed}"
    );
    assert!(
        printed.contains("import { rivet } from \"../+hardware/rivet.part\" @ \"B\"\n"),
        "{printed}"
    );
    let again = parse_assembly_in("/p/cabin/cabin.assembly", &printed, &scope);
    assert_eq!(
        again.document.unwrap().occurrences,
        doc.occurrences,
        "{printed}"
    );
    // `galley.part` sits in the folder, but nothing imports it.
    let unimported = text.replace("import { galley } from \"./galley.part\"\n", "");
    let refused = parse_assembly_in("/p/cabin/cabin.assembly", &unimported, &scope);
    assert!(
        refused
            .diagnostics
            .iter()
            .any(|d| d.message.contains("`galley` is not imported")),
        "{:?}",
        refused.diagnostics
    );
}

/// A written definition record (a mirror's opposite hand) names an imported design; the
/// folder is not searched, and a written `from` is refused.
#[test]
fn a_written_definition_names_an_imported_design() {
    let row = "import { seat_frame } from \"./seat_frame.part\"\n\nassembly row {\n    instance seat : seat_frame\n}\n";
    let text = |imports: &str, record: &str| {
        format!(
            "{imports}\nassembly cabin {{\n    instance seat : seat_frame\n    mirror seat_port = {{ seeds = [seat], plane = explicit(point = [0 mm, 0 mm, 0 mm], normal = [0, 1, 0]), hand = opposite(source = {{ definition = {record} }}, configuration = {{ select = named, name = port }}, point = [0 mm, 0 mm, 0 mm], normal = [0, 1, 0]) }}\n}}\n"
        )
    };
    let imports = "import { seat_frame } from \"./seat_frame.part\"\nimport { galley } from \"./galley.part\"\n";
    let good = text(imports, "{ kind = part, name = galley }");
    let scope = scope_with(&[("/p/cabin/row.assembly", row)]);
    let parsed = parse_assembly_in("/p/cabin/cabin.assembly", &good, &scope);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    let printed = print_assembly(&parsed.document.unwrap(), &[]).unwrap();
    assert!(
        printed.contains("definition = { kind = part, name = galley }"),
        "{printed}"
    );
    assert!(
        printed.contains("import { galley } from \"./galley.part\"\n"),
        "{printed}"
    );
    for (imports, record, message) in [
        (
            "import { seat_frame } from \"./seat_frame.part\"\n",
            "{ kind = part, name = galley }",
            "`galley` is not imported",
        ),
        (
            imports,
            "{ kind = part, name = galley, from = \"./galley.part\" }",
            "names an imported design",
        ),
        (
            imports,
            "{ kind = assembly, name = galley }",
            "not an assembly",
        ),
    ] {
        let refused = parse_assembly_in("/p/cabin/cabin.assembly", &text(imports, record), &scope);
        assert!(
            refused
                .diagnostics
                .iter()
                .any(|d| d.message.contains(message)),
            "{record}: {:?}",
            refused.diagnostics
        );
    }
}

/// The sandbox puts a launched project at the workspace root (`/cabin/cabin.assembly`,
/// `/skeleton.part`): the root is the folder `/`, and the dependencies a host lists are
/// absolute.
#[test]
fn a_project_at_the_workspace_root_resolves_and_lists_absolute_folders() {
    let at_root = |p: &str| p.strip_prefix("/p").unwrap().to_string();
    let mut all: Vec<(String, String)> =
        files().into_iter().map(|(p, t)| (at_root(&p), t)).collect();
    all.push(("/cabin/cabin.assembly".into(), CABIN.into()));
    let scope = ModuleScope::from_files(all.iter().map(|(p, t)| (p.as_str(), t.as_str())));
    assert_eq!(folder_of("/skeleton.part"), "/");
    assert_eq!(scope.root.as_deref(), Some("/"));
    let parsed = parse_assembly_in("/cabin/cabin.assembly", CABIN, &scope);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    let files: Vec<String> = parsed
        .document
        .unwrap()
        .occurrences
        .iter()
        .map(|o| o.source.definition.file.as_str().to_string())
        .collect();
    assert_eq!(
        files,
        [
            "/cabin/seat_frame.part",
            "/cabin/galley.part",
            "/+hardware/rivet.part",
            "/+hardware/+fasteners/nut.part",
            "/skeleton.part",
            "/+hardware/rivet.part"
        ]
    );
    let top = "import { cabin } from \"./cabin\"\nimport { skeleton } from \"./skeleton.part\"\n\nassembly top {\n    instance cabin : cabin\n    instance skeleton : skeleton\n}\n";
    assert_eq!(
        dependencies("/top.assembly", top),
        ["/cabin/", "/skeleton.part"]
    );
    assert_eq!(
        module_text("/top.assembly", "/+hardware/rivet.part").as_deref(),
        Some("hardware")
    );
    assert_eq!(
        module_text("/top.assembly", "/cabin/galley.part").as_deref(),
        Some("./cabin")
    );
}

/// A `file = …` key names a design by its path, which is an error that says how to name the
/// design. (`from` may name a design file: see `modules::file_form`.) A STEP file keeps its path.
#[test]
fn a_design_named_by_a_file_key_is_an_error_that_says_to_name_the_design() {
    let bracket = part("bracket");
    let drawing = "drawing d {\n    sheet s1 {\n        format = a3\n        scale = 1/1\n        projection = third_angle\n\n        view front = standard(orientation = front, model = { file = \"bracket.part\" }, at = [150, 165] mm, display = hidden_lines)\n    }\n}\n";
    let scope = scope_with(&[("/p/d.drawing", drawing), ("/p/bracket.part", &bracket)]);
    let parsed = parse_drawing_in("/p/d.drawing", drawing, &scope);
    let messages: Vec<&str> = parsed
        .diagnostics
        .iter()
        .map(|d| d.message.as_str())
        .collect();
    assert!(
        messages.contains(
            &"name the design: write `import { bracket } from \"./bracket.part\"`, then `model = bracket`, not the file \"bracket.part\""
        ),
        "{messages:?}"
    );
}

#[test]
fn imports_name_designs_without_their_kind() {
    let text = r#"import { seat_frame, galley as kitchen } from "./cabin"
import { skeleton } from "./skeleton.part"
import * as hw from "./+hardware"

assembly top {
    instance seat : seat_frame
}
"#;
    let scope = scope_with(&[("/p/top.assembly", text)]);
    let parsed = parse_assembly_in("/p/top.assembly", text, &scope);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    // (symbol, path, alias) per imported name.
    type Imported<'a> = (Option<(String, String)>, &'a str, Option<&'a str>);
    let uses: Vec<Imported> = parsed
        .uses
        .iter()
        .map(|u| (u.symbol.clone(), u.from.as_str(), u.alias.as_deref()))
        .collect();
    let named = |kind: &str, name: &str| Some((kind.to_string(), name.to_string()));
    assert_eq!(
        uses,
        [
            (named("", "seat_frame"), "./cabin", None),
            (named("", "galley"), "./cabin", Some("kitchen")),
            (named("part", "skeleton"), "./skeleton.part", None),
            (None, "./+hardware", Some("hw")),
        ]
    );
    // The kind comes from the declaration, through a folder or a file.
    assert_eq!(
        scope.kind_of("/p/top.assembly", "galley", Some("./cabin")),
        Ok("part".to_string())
    );
    assert_eq!(
        scope.locate("/p/top.assembly", "", "galley", Some("./cabin")),
        Ok("/p/cabin/galley.part".to_string())
    );
    assert_eq!(
        scope.locate("/p/top.assembly", "", "skeleton", Some("./skeleton.part")),
        Ok("/p/skeleton.part".to_string())
    );
    assert!(scope
        .kind_of("/p/top.assembly", "missing", Some("./cabin"))
        .is_err());
    // The folder scan reads imports too: `hw` is a folder alias of `/p`.
    assert_eq!(
        scope.module_folder("/p", "hw"),
        Ok("/p/+hardware".to_string())
    );
}

/// On Windows a `from` may start at a drive. It names the same file from any folder.
#[test]
fn a_from_that_starts_at_a_drive_is_absolute() {
    let on_drive = |p: &str| format!("C:{p}");
    let all: Vec<(String, String)> = files()
        .into_iter()
        .map(|(p, t)| (on_drive(&p), t))
        .collect();
    let scope = ModuleScope::from_files(all.iter().map(|(p, t)| (p.as_str(), t.as_str())));
    let top = "import { skeleton } from \"C:/p/skeleton.part\"\n\nassembly top {\n    instance skeleton : skeleton\n}\n";
    for path in [
        "C:/p/top.assembly",
        "C:/p/cabin/top.assembly",
        "D:/q/top.assembly",
    ] {
        assert_eq!(dependencies(path, top), ["C:/p/skeleton.part"], "{path}");
        let parsed = parse_assembly_in(path, top, &scope);
        assert!(
            parsed.diagnostics.is_empty(),
            "{path}: {:?}",
            parsed.diagnostics
        );
        let document = parsed.document.unwrap();
        assert_eq!(
            document.occurrences[0].source.definition.file.as_str(),
            "C:/p/skeleton.part",
            "{path}"
        );
    }
    let folder =
        "import { cabin } from \"C:/p/cabin\"\n\nassembly top {\n    instance cabin : cabin\n}\n";
    assert_eq!(dependencies("D:/q/top.assembly", folder), ["C:/p/cabin/"]);
}
