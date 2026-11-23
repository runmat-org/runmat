//! Library `.module` files: the `footprint`, `symbol` and `part` declarations read and print
//! back exactly, a generated package prints as a footprint declaration, and a design compiles
//! against the library entries it imports, gathered the way the browser host gathers them.

use runmat_circuit::library::footprint::from_string;
use runmat_circuit::runtime::{check, compile, dependencies, CompileOptions, Files};
use runmat_circuit::syntax::{footprint_decl, parse_circuit, print_circuit};

/// The spec's GPS module footprint, a symbol and two parts, as the printer writes them.
const LIBRARY: &str = r#"footprint gps_lcc6 = {
    description = "6-pad LCC GPS module, 10.1 x 9.7 mm"
    pads = [
        { number = "1", shape = rect, size = [0.8, 1.5] mm, at = [-4.05, -2.54] mm, layers = smd },
        { number = "2", shape = rect, size = [0.8, 1.5] mm, at = [-4.05, 0] mm, layers = smd },
        { number = "3", shape = rect, size = [0.8, 1.5] mm, at = [-4.05, 2.54] mm, layers = smd },
        { number = "4", shape = roundrect, size = [0.8, 1.5] mm, ratio = 0.1, at = [4.05, 2.54] mm, layers = smd, paste = false },
        { number = "5", shape = oval, size = [0.8, 1.5] mm, at = [4.05, 0] mm, rotation = 90 deg, layers = smd, mask_expand = 0.05 mm },
        { number = "6", shape = circle, size = [1.6, 1.6] mm, at = [0, 0] mm, layers = through, drill = 1 mm },
        { number = "", shape = circle, size = [1, 1] mm, at = [0, 3] mm, layers = hole, drill = 1 mm },
    ]
    courtyard = rect([-5.3, -5.1] mm, [5.3, 5.1] mm)
    silk = [
        line([-5.05, -4.85] mm, [5.05, -4.85] mm),
        circle([-5.6, -4.6] mm, 0.15 mm, fill = true),
    ]
    fab = [rect([-5.05, -4.85] mm, [5.05, 4.85] mm), text([0, 0] mm, "${REFERENCE}")]
    body = { height = 2.4 mm, model = "models/gps_module.step" }
}

symbol buffer = {
    body = [polygon([[-2.54, -2.54], [-2.54, 2.54], [2.54, 0]] mm)]
    pins = [
        { name = IN, at = [-5.08, 0] mm, dir = right },
        { name = OUT, at = [5.08, 0] mm, dir = left },
        { name = VCC, at = [0, 5.08] mm, dir = down, length = 3.81 mm },
    ]
}

part "ADC-QFN24" = {
    manufacturer = "Sample Catalog"
    package = "QFN24_4mm_P0.5_EP2.6"
    pins = [
        { name = AIN, pads = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"], type = input },
        { name = GND, pads = ["13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25"], type = power_in },
    ]
}

part "GPS-M6" = {
    manufacturer = "Sample Catalog"
    package = gps_lcc6
    symbol = buffer
    body = "models/gps.part"
    pins = [
        { name = IN, pad = "1", type = input },
        { name = OUT, pad = "2", type = output },
        { name = VCC, pads = ["3", "6"], type = power_in },
    ]
    nc = ["4", "5"]
}
"#;

#[test]
fn every_library_declaration_kind_refuses_a_duplicate_name() {
    let library = parse_circuit("/p/lib.module", LIBRARY).design.unwrap();
    let declarations = [
        (
            "footprint",
            "gps_lcc6",
            footprint_decl::statement("gps_lcc6", &library.footprints["gps_lcc6"]).unwrap(),
        ),
        (
            "symbol",
            "buffer",
            runmat_circuit::syntax::symbol_decl::statement("buffer", &library.symbols["buffer"])
                .unwrap(),
        ),
        (
            "part",
            "GPS-M6",
            runmat_circuit::syntax::part_decl::statement(&library.parts["GPS-M6"]).unwrap(),
        ),
    ];
    for (kind, name, declaration) in declarations {
        let parsed = parse_circuit("/p/lib.module", &format!("{LIBRARY}\n{declaration}\n"));
        assert!(parsed.design.is_none(), "{kind} duplicate was accepted");
        assert!(
            parsed
                .diagnostics
                .iter()
                .any(|error| error.message == format!("{kind} `{name}` is declared twice")),
            "{kind}: {:?}",
            parsed.diagnostics
        );
    }
}

#[test]
fn a_library_reads_and_prints_back_exactly() {
    let parsed = parse_circuit("/p/lib.module", LIBRARY);
    let lib = parsed
        .design
        .unwrap_or_else(|| panic!("{:?}", parsed.diagnostics));
    assert!(lib.library);
    assert_eq!(lib.footprints["gps_lcc6"].pads.len(), 7);
    assert_eq!(lib.parts["GPS-M6"].footprint.as_deref(), Some("gps_lcc6"));
    assert_eq!(lib.symbols["buffer"].pins[2].angle, 270.0);
    let printed = print_circuit(&lib).unwrap();
    assert_eq!(printed, LIBRARY);
}

#[test]
fn a_generated_package_prints_as_a_footprint_declaration() {
    for s in [
        "QFN24_4mm_P0.5_EP2.6",
        "SOIC8",
        "R0402@A",
        "PinHeader2x05",
        "MountingHole_3.2mm_Pad6",
        "BGA256_16x16_P1",
        "SOT223",
        "DFN8_3x3mm_P0.65_EP1.6x2.4",
        "SMDConn4_P1_MP1.2x1.8",
    ] {
        let mut generated = from_string(s).unwrap();
        let text = format!(
            "{}\n",
            footprint_decl::statement("detached", &generated).unwrap()
        );
        let parsed = parse_circuit("/p/f.module", &text);
        let lib = parsed
            .design
            .unwrap_or_else(|| panic!("{s}: {:?}\n{text}", parsed.diagnostics));
        let read = &lib.footprints["detached"];
        generated.name = read.name.clone();
        generated.uuid = read.uuid;
        assert_eq!(read, &generated, "{s}\n{text}");
    }
}

#[test]
fn declaration_errors_name_the_footprint_and_pad() {
    let bad = |body: &str| {
        let text = format!("footprint f = {{\n    pads = [{body}],\n    courtyard = [line([0, 0] mm, [1, 0] mm), line([1, 0] mm, [1, 1] mm)]\n}}\n");
        parse_circuit("/p/f.module", &text)
            .diagnostics
            .into_iter()
            .map(|d| d.message)
            .collect::<Vec<_>>()
    };
    let m = bad("{ number = \"1\", shape = rect, size = [1, 1] mm, at = [0, 0] mm, layers = smd }");
    assert!(
        m.iter()
            .any(|m| m
                .starts_with("footprint `f`: the courtyard is not closed; its outline ends at")),
        "{m:?}"
    );
    let m = bad("{ number = \"1\", shape = rect, size = [1, 1] mm, layers = through }");
    assert!(
        m.iter()
            .any(|m| m == "footprint `f`: pad `1` goes through the board and needs a `drill`"),
        "{m:?}"
    );
    let m =
        bad("{ number = \"1\", shape = rect, size = [1, 1] mm, layers = through, drill = none }");
    assert!(
        m.iter()
            .any(|m| m
                == "footprint `f`: pad `1` writes `drill = no_hole` in place of `drill = none`"),
        "{m:?}"
    );
    let m = bad("{ number = \"1\", shape = rect, size = [1, 1] mm, at = [0, 0] mm, layers = through, drill = no_hole }");
    assert!(
        !m.iter().any(|m| m.contains("pad `1`")),
        "a through pad with `drill = no_hole` reads: {m:?}"
    );
    let m = bad("{ number = \"1\", shape = star, size = [1, 1] mm }");
    assert!(
        m.iter().any(|m| m.contains("pad `1` has shape `star`")),
        "{m:?}"
    );
}

/// A project in the standard layout: a footprint library, a parts library that uses it, and a
/// board that uses the parts library.
fn project() -> Files {
    let footprint = LIBRARY.split("symbol buffer").next().unwrap().to_string();
    let parts = format!(
        "import {{ gps_lcc6 }} from \"./footprints/gps_lcc6.module\"\n\nsymbol buffer{}",
        LIBRARY.split("symbol buffer").nth(1).unwrap()
    );
    let board = r#"import { "ADC-QFN24", "GPS-M6" } from "../library/parts.module"

circuit sensor_board {
    sheet main {
        component U1 : "ADC-QFN24"
        component U2 : "GPS-M6"
        net GND = { global = true, power_flag = true }
        net VCC = { global = true, power_flag = true }
        connect [net.GND, U1.GND]
        connect [net.VCC, U2.VCC]
        connect [net.SIG, U2.OUT, U1.AIN]
        no_erc = [U2.IN]
    }
}
"#;
    [
        (
            "/p/electrical/library/footprints/gps_lcc6.module",
            footprint,
        ),
        ("/p/electrical/library/parts.module", parts),
        (
            "/p/electrical/sensor_board/sensor_board.circuit",
            board.to_string(),
        ),
    ]
    .into_iter()
    .map(|(p, t)| (p.to_string(), t))
    .collect()
}

/// The browser host's gather: the compiler names a file's dependencies, the host reads each
/// that exists and asks again for each file it read.
fn gather(path: &str, disk: &Files) -> Files {
    let mut files = Files::new();
    let mut queue = dependencies(path, &disk[path]);
    while let Some(next) = queue.pop() {
        if files.contains_key(&next) || next == path {
            continue;
        }
        if let Some(text) = disk.get(&next) {
            files.insert(next.clone(), text.clone());
            queue.extend(dependencies(&next, text));
        }
    }
    files
}

#[test]
fn a_board_compiles_against_the_libraries_its_use_lines_reach() {
    let disk = project();
    let board = "/p/electrical/sensor_board/sensor_board.circuit";
    let files = gather(board, &disk);
    assert!(files.contains_key("/p/electrical/library/parts.module"));
    assert!(
        files.contains_key("/p/electrical/library/footprints/gps_lcc6.module"),
        "a library's own libraries are gathered"
    );
    let out = compile(board, &disk[board], &files, &CompileOptions::default());
    assert!(out.index.is_some(), "{:?}", out.diagnostics);
    // Each library compiles on its own, clean.
    for lib in [
        "/p/electrical/library/parts.module",
        "/p/electrical/library/footprints/gps_lcc6.module",
    ] {
        let out = check(
            lib,
            &disk[lib],
            &gather(lib, &disk),
            &CompileOptions::default(),
        );
        assert_eq!(
            out.diagnostics
                .iter()
                .map(|d| d.message.clone())
                .collect::<Vec<_>>(),
            Vec::<String>::new(),
            "{lib}"
        );
    }
}

#[test]
fn a_library_that_isnt_loaded_or_is_wrong_says_so_on_the_use_line() {
    let disk = project();
    let board = "/p/electrical/sensor_board/sensor_board.circuit";
    let out = check(
        board,
        &disk[board],
        &Files::new(),
        &CompileOptions::default(),
    );
    let d = &out.diagnostics[0];
    assert_eq!(
        d.message,
        "\"../library/parts.module\" can't be read: no file /p/electrical/library/parts.module"
    );
    // A pad left without a pin is a finding on the part, in the library.
    let parts = "/p/electrical/library/parts.module";
    let text = disk[parts].replace("\n    nc = [\"4\", \"5\"]", "");
    let out = check(
        parts,
        &text,
        &gather(parts, &disk),
        &CompileOptions::default(),
    );
    let m: Vec<String> = out.diagnostics.iter().map(|d| d.message.clone()).collect();
    assert!(m.iter().any(|m| m.starts_with("part `GPS-M6`: its footprint has 6 pads and its pins land on 4; pads `4`, `5` have no pin")), "{m:?}\n{text}");
}

#[test]
fn a_module_keeps_its_private_entries_and_a_circuit_file_is_no_library() {
    // `private` prints back, and an import of a private entry is an error on the import line.
    let private = LIBRARY.replacen("footprint gps_lcc6", "private footprint gps_lcc6", 1);
    let parsed = parse_circuit("/p/lib.module", &private);
    let lib = parsed
        .design
        .unwrap_or_else(|| panic!("{:?}", parsed.diagnostics));
    assert!(lib.private.contains("gps_lcc6"));
    assert_eq!(print_circuit(&lib).unwrap(), private);
    let mut disk = project();
    let parts = "/p/electrical/library/parts.module";
    let footprints = "/p/electrical/library/footprints/gps_lcc6.module";
    disk.insert(
        footprints.into(),
        disk[footprints].replacen("footprint gps_lcc6", "private footprint gps_lcc6", 1),
    );
    let out = check(
        parts,
        &disk[parts],
        &gather(parts, &disk),
        &CompileOptions::default(),
    );
    assert_eq!(
        out.diagnostics[0].message,
        "`gps_lcc6` is private to \"./footprints/gps_lcc6.module\"; a module's private entries are for its own use"
    );
    // Library entries in a `.circuit` with no circuit: the file is renamed to a module.
    let old = parse_circuit("/p/lib.circuit", LIBRARY);
    assert!(old.design.is_none());
    assert_eq!(
        old.diagnostics[0].message,
        "library entries live in a `.module` file since 0.7.4: rename this file to `lib.module` and import from that path"
    );
    // A circuit's own declarations take no `private`.
    let circuit = format!("{private}\ncircuit c {{\n    sheet main {{\n    }}\n}}\n");
    assert!(parse_circuit("/p/c.circuit", &circuit)
        .diagnostics
        .iter()
        .any(|d| d.message.starts_with("`private` keeps a module's entry")));
}

#[test]
fn every_diagnostic_carries_a_stable_code() {
    let module = "footprint f = {\n    pads = [{ number = \"1\", shape = rect, size = [1, 1] mm, at = [0, 0] mm, layers = through, drill = none }]\n    courtyard = rect([-1, -1] mm, [1, 1] mm)\n}\n";
    let parsed = parse_circuit("/p/f.module", module);
    let codes: Vec<&str> = parsed.diagnostics.iter().map(|d| d.stable_code()).collect();
    assert_eq!(
        codes,
        vec!["circuit.form.replaced"],
        "{:?}",
        parsed.diagnostics
    );
    // A parse error, a declaration error and a value error, each through the check the editor
    // and the agent run: every diagnostic names its code.
    for (path, text, code) in [
        ("/p/a.circuit", "circuit a {\n    sheet main {\n        net X = {\n    }\n}\n", "lang.syntax."),
        ("/p/b.circuit", "circuit b {\n    root = main\n    sheet main { }\n}\ncircuit c {\n    root = main\n    sheet main { }\n}\n", "circuit.declaration."),
        ("/p/c.module", module, "circuit.form.replaced"),
    ] {
        let out = check(path, text, &Files::new(), &CompileOptions::default());
        assert!(!out.diagnostics.is_empty(), "{path}");
        for d in &out.diagnostics {
            let got = d.code.as_deref().unwrap_or_default();
            assert!(!got.is_empty(), "{path}: {d:?}");
        }
        assert!(
            out.diagnostics
                .iter()
                .any(|d| d.code.as_deref().is_some_and(|c| c.starts_with(code))),
            "{path}: {:?}",
            out.diagnostics
        );
    }
}
