use super::*;

const BRACKET: &str = include_str!("../../../../runmat-cad/tests/corpus/documents/bracket.part");
const ASSEMBLY: &str =
    include_str!("../../../../runmat-cad/tests/corpus/documents/synth0.assembly");
const DRAWING: &str = include_str!("../../../../runmat-cad/tests/corpus/documents/rig.drawing");
const CIRCUIT: &str = include_str!("../../../../runmat-circuit/tests/projects/io/io.circuit");
const LAYOUT: &str = include_str!("../../../../runmat-circuit/tests/projects/io/io.circuit.layout");
const LOCK: &str = include_str!("../../../../runmat-circuit/tests/projects/io/io.circuit.lock");

fn uri(path: &str) -> Url {
    Url::parse(&format!("file://{path}")).unwrap()
}

fn analyze(path: &str, text: &str, files: &DesignFiles) -> DesignDocumentAnalysis {
    let uri = uri(path);
    let dialect = design_dialect(&uri).expect("a design file");
    DesignDocumentAnalysis::analyze(&uri, dialect, text, files, &DesignValues::new())
}

fn circuit_files() -> DesignFiles {
    DesignFiles::from([
        ("/p/io.circuit".to_string(), CIRCUIT.to_string()),
        ("/p/io.circuit.lock".to_string(), LOCK.to_string()),
        ("/p/io.circuit.layout".to_string(), LAYOUT.to_string()),
    ])
}

/// The position of the `nth` occurrence of `needle`, `into` characters in.
fn at(text: &str, needle: &str, nth: usize, into: usize) -> Position {
    let offset = text
        .match_indices(needle)
        .nth(nth)
        .unwrap_or_else(|| panic!("{needle} #{nth} not in the text"))
        .0
        + into;
    offset_to_position(text, offset)
}

fn hover_text(analysis: &DesignDocumentAnalysis, position: Position) -> String {
    match analysis.hover(&position).expect("a hover").contents {
        HoverContents::Markup(m) => m.value,
        other => panic!("{other:?}"),
    }
}

fn labels(items: &[CompletionItem]) -> Vec<&str> {
    items.iter().map(|i| i.label.as_str()).collect()
}

#[test]
fn every_design_file_type_gets_tokens_and_diagnostics() {
    let files = circuit_files();
    for (path, text) in [
        ("/p/bracket.part", BRACKET),
        ("/p/synth0.assembly", ASSEMBLY),
        ("/p/rig.drawing", DRAWING),
        ("/p/io.circuit", CIRCUIT),
        ("/p/io.circuit.layout", LAYOUT),
    ] {
        let analysis = analyze(path, text, &files);
        let lexical = DesignDocumentAnalysis::lexical_semantic_tokens(analysis.dialect(), text);
        let tokens = analysis.semantic_tokens();
        assert!(
            lexical.data.len() > 20,
            "{path}: {} lexical tokens",
            lexical.data.len()
        );
        assert!(tokens.data.len() >= lexical.data.len(), "{path}");
        assert!(
            tokens.data.iter().any(|t| t.token_type == KEYWORD),
            "{path}: no keyword tokens"
        );
        assert!(
            tokens
                .data
                .iter()
                .any(|t| t.token_modifiers_bitset & DECLARATION != 0),
            "{path}: no declared names marked"
        );
        // Tokens never overlap and stay in order.
        let (mut line, mut start, mut end) = (0u32, 0u32, 0u32);
        for t in &tokens.data {
            if t.delta_line > 0 {
                line += t.delta_line;
                start = t.delta_start;
            } else {
                start += t.delta_start;
                assert!(start >= end, "{path}: overlapping tokens on line {line}");
            }
            end = start + t.length;
        }
        assert!(
            !analysis.document_symbols().is_empty(),
            "{path}: no symbols"
        );
        let _ = analysis.diagnostics();
    }
}

#[test]
fn a_part_reports_regeneration_problems_where_they_are_written() {
    let analysis = analyze("/p/bracket.part", BRACKET, &DesignFiles::new());
    let diagnostics = analysis.diagnostics();
    let missing = at(BRACKET, "feature round_missing", 0, 0).line;
    assert!(
        diagnostics.iter().any(|d| d.range.start.line >= missing
            && d.range.start.line <= missing + 3
            && d.source.as_deref() == Some("runmat-cad")),
        "{diagnostics:#?}"
    );
    assert!(analysis.status_message().contains("error"));
}

#[test]
fn a_typed_error_shows_as_a_syntax_diagnostic() {
    let broken = BRACKET.replace("feature body = extrude(", "feature body = extrude((");
    let analysis = analyze("/p/bracket.part", &broken, &DesignFiles::new());
    assert!(analysis
        .diagnostics()
        .iter()
        .any(|d| matches!(&d.code, Some(NumberOrString::String(code)) if code.starts_with("lang.syntax."))));
}

#[test]
fn hover_shows_resolved_values_with_units() {
    let analysis = analyze("/p/bracket.part", BRACKET, &DesignFiles::new());
    let text = hover_text(&analysis, at(BRACKET, "input.width", 0, 7));
    assert!(text.contains("input width : length = 80 mm"), "{text}");
    assert!(text.contains("**Value:** 80 mm (length)"), "{text}");
    let feature = hover_text(&analysis, at(BRACKET, "feature.body", 0, 9));
    assert!(feature.contains("extrude"), "{feature}");
}

#[test]
fn part_completion_offers_features_topology_and_roles() {
    let analysis = analyze("/p/bracket.part", BRACKET, &DesignFiles::new());
    let after_feature = at(BRACKET, "feature.body.face.end", 0, "feature.".len());
    let items = analysis.completion_items(&after_feature);
    for name in ["body", "cut", "h", "round"] {
        assert!(labels(&items).contains(&name), "{:?}", labels(&items));
    }
    let topology = analysis.completion_items(&at(
        BRACKET,
        "feature.body.face.end",
        0,
        "feature.body.".len(),
    ));
    assert!(
        labels(&topology).contains(&"face"),
        "{:?}",
        labels(&topology)
    );
    let roles = analysis.completion_items(&at(
        BRACKET,
        "feature.body.face.end",
        0,
        "feature.body.face.".len(),
    ));
    assert!(
        labels(&roles).contains(&"end") && labels(&roles).contains(&"side"),
        "{:?}",
        labels(&roles)
    );
    let inputs = analysis.completion_items(&at(BRACKET, "input.width", 0, "input.".len()));
    assert_eq!(labels(&inputs), vec!["depth", "thickness", "width"]);
    let entities = analysis.completion_items(&at(BRACKET, "s1.l1)", 0, "s1.".len()));
    assert!(labels(&entities).contains(&"l4"), "{:?}", labels(&entities));
    let units = analysis.completion_items(&at(BRACKET, "80 mm", 0, 3));
    assert!(labels(&units).contains(&"mm"));
}

#[test]
fn definition_references_and_rename_follow_the_names() {
    let analysis = analyze("/p/bracket.part", BRACKET, &DesignFiles::new());
    let use_site = at(BRACKET, "sketch.s1", 0, "sketch.".len());
    let definition = analysis.definition(&use_site).expect("a definition");
    assert_eq!(
        definition.range.start,
        at(BRACKET, "sketch s1 on", 0, "sketch ".len())
    );
    // `input.width`: the declaration and four uses.
    let refs = analysis.references(&at(BRACKET, "input width", 0, 6), true);
    assert_eq!(refs.len(), 5, "{refs:#?}");
    let edit = analysis
        .rename(&at(BRACKET, "input.width", 0, 7), "span")
        .unwrap()
        .expect("an edit");
    let edits = edit.changes.unwrap().into_values().next().unwrap();
    assert_eq!(edits.len(), 5);
    assert!(edits.iter().all(|e| e.new_text == "span"));
    // A sketch entity through its sketch: `s1.l1`.
    let entity = analysis.definition(&at(BRACKET, "s1.l1)", 0, 3)).unwrap();
    assert_eq!(entity.range.start, at(BRACKET, "l1 = line", 0, 0));
    assert!(analysis
        .rename(&at(BRACKET, "input.width", 0, 7), "depth")
        .is_err());
}

#[test]
fn a_layouts_circuit_symbol_goes_to_its_file() {
    // The import names the circuit's file.
    let analysis = analyze("/p/io.circuit.layout", LAYOUT, &circuit_files());
    let location = analysis
        .definition(&at(LAYOUT, "\"./io.circuit\"", 0, 3))
        .expect("the circuit file");
    assert_eq!(location.uri.path(), "/p/io.circuit");
}

#[test]
fn circuit_hover_shows_parts_instances_and_pins() {
    let analysis = analyze("/p/io.circuit", CIRCUIT, &circuit_files());
    let errors: Vec<_> = analysis
        .diagnostics()
        .into_iter()
        .filter(|d| d.severity == Some(DiagnosticSeverity::ERROR))
        .collect();
    assert!(errors.is_empty(), "{errors:#?}");
    let u = hover_text(
        &analysis,
        at(CIRCUIT, "component U :", 0, "component ".len()),
    );
    assert!(u.contains("OPA4171"), "{u}");
    assert!(u.contains("Instances"), "{u}");
    let gnd = hover_text(&analysis, at(CIRCUIT, "net.GND", 0, 5));
    assert!(gnd.contains("pins"), "{gnd}");
    // `RS."1"` names component RS.
    let rs = analysis.definition(&at(CIRCUIT, "RS.\"1\"", 0, 0)).unwrap();
    assert_eq!(
        rs.range.start,
        at(CIRCUIT, "component RS", 0, "component ".len())
    );
    let parts = analysis.completion_items(&at(CIRCUIT, ": OPA4171", 0, ": ".len()));
    assert!(
        labels(&parts).contains(&"OPA4171"),
        "{:?}",
        &labels(&parts)[..10.min(parts.len())]
    );
    let nets = analysis.completion_items(&at(CIRCUIT, "net.IN,", 0, "net.".len()));
    assert!(labels(&nets).contains(&"GND"));
}

#[test]
fn a_layout_names_nets_from_its_tracks() {
    let analysis = analyze("/p/io.circuit.layout", LAYOUT, &circuit_files());
    let refs = analysis.references(&at(LAYOUT, "net GND", 0, 4), false);
    assert!(refs.len() > 10, "{}", refs.len());
    let u1 = hover_text(
        &analysis,
        at(LAYOUT, "footprint U1 ", 0, "footprint ".len()),
    );
    assert!(u1.contains("OPA4171"), "{u1}");
}

#[test]
fn formatting_is_stable_on_formatted_sources() {
    let commented = BRACKET.replacen("part bracket", "// A bracket.\npart bracket", 1);
    let analysis = analyze("/p/bracket.part", &commented, &DesignFiles::new());
    let edits = analysis.formatting_edits();
    let formatted = edits
        .first()
        .map_or(commented.clone(), |e| e.new_text.clone());
    assert!(
        formatted.contains("// A bracket.\npart bracket"),
        "{formatted}"
    );
    let again = analyze("/p/bracket.part", &formatted, &DesignFiles::new());
    assert!(again.formatting_edits().is_empty());
}

#[test]
fn workspace_symbols_name_declarations_by_kind() {
    let analysis = analyze("/p/bracket.part", BRACKET, &DesignFiles::new());
    let all = analysis.workspace_symbols(None);
    let names: Vec<&str> = all.iter().map(|s| s.name.as_str()).collect();
    assert!(names.contains(&"feature.body"), "{names:?}");
    assert!(names.contains(&"input.width"), "{names:?}");
    let found = analysis.workspace_symbols(Some("WIDTH"));
    assert!(
        !found.is_empty()
            && found
                .iter()
                .all(|s| s.name.to_ascii_lowercase().contains("width"))
    );
}

#[test]
fn circuit_simulation_words_and_units_color_and_complete() {
    let v = highlight::dialect_vocabulary(Dialect::Circuit);
    // Analysis and measure kinds read as functions; a measure's `spec` as a clause.
    for word in [
        "noise",
        "temperature",
        "monte_carlo",
        "tran",
        "output_noise",
        "noise_density",
        "rise_time",
    ] {
        assert_eq!(
            v.words.get(word).map(|c| c.token_type),
            Some(FUNCTION),
            "{word}"
        );
    }
    assert_eq!(v.words.get("spec").map(|c| c.token_type), Some(KEYWORD));
    // Every SI symbol under every prefix the circuit reader takes, and its named units.
    for unit in [
        "uA", "nV", "nF", "pF", "kohm", "MHz", "degC", "dB", "ppm", "mil",
    ] {
        assert!(v.units.contains(unit), "{unit}");
    }
}

/// A design named by symbol opens its declaration in whichever file of its folder holds it,
/// and hover says where it resolved from (report 12 §3.8).
#[test]
fn designs_named_by_symbol_go_to_their_declaration_across_folders() {
    let text = "import { seat_frame } from \".\"\nimport { rivet } from \"hardware\"\n\nassembly cabin {\n    instance seat : seat_frame\n    instance rivet : rivet\n}\n";
    let files = DesignFiles::from([
        (
            "/p/cabin/seats.part".to_string(),
            "part seats {\n    output seat_frame = { body = feature.b.body }\n}\n".to_string(),
        ),
        (
            "/p/+hardware/rivet.part".to_string(),
            "part rivet {\n}\n".to_string(),
        ),
    ]);
    let analysis = analyze("/p/cabin/cabin.assembly", text, &files);
    let seat = analysis
        .definition(&at(text, "seat_frame", 0, 2))
        .expect("a definition");
    assert_eq!(seat.uri.path(), "/p/cabin/seats.part");
    assert_eq!(seat.range.start, Position::new(1, 11), "the output's name");
    let rivet = analysis
        .definition(&at(text, "rivet }", 0, 1))
        .expect("a definition");
    assert_eq!(rivet.uri.path(), "/p/+hardware/rivet.part");
    let Some(HoverContents::Markup(hover)) = analysis
        .hover(&at(text, "rivet }", 0, 1))
        .map(|h| h.contents)
    else {
        panic!("a hover")
    };
    assert!(
        hover.value.contains("resolved from `hardware`"),
        "{}",
        hover.value
    );
    assert!(
        hover.value.contains("/p/+hardware/rivet.part"),
        "{}",
        hover.value
    );
}

/// Renaming a design renames its declaration and every import that resolves to it, in any
/// folder; an import of another folder's design of the same name is left alone.
#[test]
fn renaming_a_design_follows_the_resolver_across_folders() {
    let cabin = "import { seat_frame } from \"./seat_frame.part\"\n\nassembly cabin {\n    instance seat : seat_frame\n}\n";
    let top = "import { seat_frame } from \"./cabin\"\nimport { seat_frame as seat_frame_2 } from \"./cockpit\"\n\nassembly airliner {\n    instance seat : seat_frame\n    instance pilot_seat : seat_frame_2\n}\n";
    let part = "part seat_frame {\n}\n";
    let files = DesignFiles::from([
        ("/p/cabin/seat_frame.part".to_string(), part.to_string()),
        ("/p/cockpit/seat_frame.part".to_string(), part.to_string()),
        ("/p/cabin/cabin.assembly".to_string(), cabin.to_string()),
        ("/p/airliner.assembly".to_string(), top.to_string()),
    ]);
    let analysis = analyze("/p/cabin/cabin.assembly", cabin, &files);
    let at_name = at(cabin, "seat_frame", 0, 3);
    let (_, current) = analysis.prepare_rename(&at_name).expect("renamable");
    assert_eq!(current, "seat_frame");
    let edit = analysis
        .rename(&at_name, "seat_base")
        .unwrap()
        .expect("an edit");
    let changes = edit.changes.unwrap();
    let mut by_file: Vec<(String, usize)> = changes
        .iter()
        .map(|(u, e)| (u.path().to_string(), e.len()))
        .collect();
    by_file.sort();
    assert_eq!(
        by_file,
        [
            ("/p/airliner.assembly".to_string(), 1),
            ("/p/cabin/cabin.assembly".to_string(), 1),
            ("/p/cabin/seat_frame.part".to_string(), 1)
        ],
        "the cockpit's seat_frame is another design"
    );
    let top_edit = &changes
        .iter()
        .find(|(u, _)| u.path() == "/p/airliner.assembly")
        .unwrap()
        .1[0];
    assert_eq!(
        top_edit.range.start,
        Position::new(0, 9),
        "the first import, of ./cabin"
    );
    // The import keeps the file's local name, so `instance seat : seat_frame` still reads.
    assert_eq!(top_edit.new_text, "seat_base as seat_frame");
}

/// On a `use` line, completion offers this folder's designs of the kind, and after `from "`
/// the other folders.
#[test]
fn use_lines_complete_designs_and_folders() {
    let files = DesignFiles::from([
        (
            "/p/cabin/seat_frame.part".to_string(),
            "part seat_frame {\n}\n".to_string(),
        ),
        (
            "/p/cabin/galley.part".to_string(),
            "part galley {\n}\n".to_string(),
        ),
        (
            "/p/wing/rib.part".to_string(),
            "part rib {\n}\n".to_string(),
        ),
    ]);
    let text = "import { se\n\nassembly cabin {\n}\n";
    let analysis = analyze("/p/cabin/cabin.assembly", text, &files);
    let labels: Vec<String> = analysis
        .completion_items(&at(text, "import { se", 0, 11))
        .into_iter()
        .map(|c| c.label)
        .collect();
    assert_eq!(labels, ["seat_frame"]);
    let text = "import { rib } from \"\n\nassembly cabin {\n}\n";
    let analysis = analyze("/p/cabin/cabin.assembly", text, &files);
    let labels: Vec<String> = analysis
        .completion_items(&at(text, "from \"", 0, 6))
        .into_iter()
        .map(|c| c.label)
        .collect();
    assert_eq!(labels, ["../wing"]);
}

/// A value computed by an `.m` function: the editor resolves the function through the folder
/// scope and names it in the hover. The call doesn't run in the editor, so it reports no
/// problem for it or for what depends on it.
#[test]
fn a_value_from_an_m_function_names_its_function_in_the_hover_and_reports_no_problem() {
    let part = "part boss {\n    input lift : length = 8 mm\n    let base = baseRadius(lift = input.lift) as m\n    let half = input.lift / 2\n    sketch s on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = base)\n    }\n    feature disc = extrude(profile = sketch.s, distance = 5 mm)\n}\n";
    let files = DesignFiles::from([(
        "/p/baseRadius.m".to_string(),
        "function rb = baseRadius(lift)\nrb = 2 * lift;\nend\n".to_string(),
    )]);
    let analysis = analyze("/p/boss.part", part, &files);
    assert!(
        analysis.problems.is_empty(),
        "{:?}",
        analysis
            .problems
            .iter()
            .map(|p| &p.message)
            .collect::<Vec<_>>()
    );
    let hover = hover_text(&analysis, at(part, "let base", 0, 5));
    assert!(
        hover.contains("**Computed by** `baseRadius` in `p/baseRadius.m`"),
        "{hover}"
    );
    let hover = hover_text(&analysis, at(part, "let half", 0, 5));
    assert!(hover.contains("**Value:** 4 mm"), "{hover}");
}

/// The host supplies only the files the server lists as dependencies, so a part's `.m`
/// functions resolve only when their folders are listed: the part's own folder (at the
/// workspace root too) and its `private/` folder. The files read from those listings give the
/// hover its function and file.
#[test]
fn a_parts_dependencies_list_the_folders_its_m_functions_can_be_in() {
    let part = "part boss {\n    input lift : length = 8 mm\n    let base = baseRadius(lift = input.lift) as m\n    sketch s on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = base)\n    }\n    feature disc = extrude(profile = sketch.s, distance = 5 mm)\n}\n";
    let function = "function rb = baseRadius(lift)\nrb = 2 * lift;\nend\n";
    for (path, folder) in [("/boss.part", "/"), ("/parts/boss.part", "/parts/")] {
        let listed = design_dependencies(Dialect::Part, path, part);
        assert!(listed.iter().any(|d| d == folder), "{path}: {listed:?}");
        // The host reads the listed folders' files, as the Desktop's supplyDesignFiles does.
        let m = format!("{folder}baseRadius.m");
        let files = DesignFiles::from([(m.clone(), function.to_string())]);
        let analysis = analyze(path, part, &files);
        assert!(
            analysis.problems.is_empty(),
            "{path}: {:?}",
            analysis
                .problems
                .iter()
                .map(|p| &p.message)
                .collect::<Vec<_>>()
        );
        let hover = hover_text(&analysis, at(part, "let base", 0, 5));
        assert!(
            hover.contains(&format!(
                "**Computed by** `baseRadius` in `{}`",
                m.trim_start_matches('/')
            )),
            "{hover}"
        );
    }
    let plain = "part plate {\n    sketch s on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = 4 mm)\n    }\n    feature disc = extrude(profile = sketch.s, distance = 5 mm)\n}\n";
    assert!(design_dependencies(Dialect::Part, "/plate.part", plain).is_empty());
}

/// Once the host has run a part's `.m` calls and supplied their results, the hover shows the
/// computed value with the function and its file, as Properties does; a value that depends on
/// it evaluates too.
#[test]
fn a_value_the_host_ran_shows_in_the_hover_with_its_function() {
    let part = "part boss {\n    input lift : length = 8 mm\n    let base = baseRadius(lift = input.lift) as m\n    let wide = base * 2\n    sketch s on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = base)\n    }\n    feature disc = extrude(profile = sketch.s, distance = 5 mm)\n}\n";
    let files = DesignFiles::from([(
        "/p/baseRadius.m".to_string(),
        "function rb = baseRadius(lift)\nrb = 2 * lift;\nend\n".to_string(),
    )]);
    let uri = uri("/p/boss.part");
    let first =
        DesignDocumentAnalysis::analyze(&uri, Dialect::Part, part, &files, &DesignValues::new());
    let pending = first.projection.as_ref().expect("a projection")["pending_values"].clone();
    let calls = pending.as_array().expect("pending calls");
    assert_eq!(calls.len(), 1, "{pending}");
    assert_eq!(calls[0]["function"], "baseRadius");
    assert_eq!(calls[0]["arguments"][0].as_f64(), Some(0.008));
    let key = calls[0]["key"].as_str().expect("a key").to_string();
    let values = DesignValues::from([(
        key,
        runmat_cad::value::m_table::TableResult::Values(vec![0.016]),
    )]);
    let analysis = DesignDocumentAnalysis::analyze(&uri, Dialect::Part, part, &files, &values);
    assert!(
        analysis.problems.is_empty(),
        "{:?}",
        analysis
            .problems
            .iter()
            .map(|p| &p.message)
            .collect::<Vec<_>>()
    );
    let hover = hover_text(&analysis, at(part, "let base", 0, 5));
    assert!(hover.contains("**Value:** 16 mm"), "{hover}");
    assert!(
        hover.contains("**Computed by** `baseRadius` in `p/baseRadius.m`"),
        "{hover}"
    );
    let hover = hover_text(&analysis, at(part, "let wide", 0, 5));
    assert!(hover.contains("**Value:** 32 mm"), "{hover}");
}

/// A host sends each call's newest result, and `null` for one that no longer holds.
#[test]
fn a_result_the_host_takes_back_is_forgotten() {
    let mut values = DesignValues::new();
    for sent in [
        serde_json::json!({ "base": [0.016], "wide": [0.032] }),
        serde_json::json!({ "base": null, "wide": [0.04] }),
    ] {
        update_design_values(&mut values, serde_json::from_value(sent).unwrap());
    }
    let wide = runmat_cad::value::m_table::TableResult::Values(vec![0.04]);
    assert_eq!(values, DesignValues::from([("wide".to_string(), wide)]));
}

/// A circuit component value computed by an `.m` function (PCB-38): the hover names the
/// param, the function and its file, read from the source while the value waits for the
/// runtime.
#[test]
fn a_circuit_value_from_an_m_function_names_its_function_in_the_hover() {
    let circuit = CIRCUIT.replacen(
        "component RS : \"R0402-10K\"",
        "component RS : \"R0402-10K\" = { value = rcResistor(fc = 160 Hz, c = 100 nF) as ohm }",
        1,
    );
    assert!(
        circuit.contains("rcResistor"),
        "the fixture has component RS"
    );
    let mut files = circuit_files();
    files.insert("/p/io.circuit".into(), circuit.clone());
    files.insert(
        "/p/rcResistor.m".into(),
        "function r = rcResistor(fc, c)\n    r = 1 / (2 * pi * fc * c);\nend\n".into(),
    );
    let analysis = analyze("/p/io.circuit", &circuit, &files);
    let hover = hover_text(&analysis, at(&circuit, "component RS", 0, 11));
    assert!(
        hover.contains("**value**")
            && hover.contains("computed by `rcResistor` in `p/rcResistor.m`"),
        "{hover}"
    );
}

/// The airliner's rivet with its countersunk head widened by an Offset face (Direct) on the
/// cone, as the editor writes it. The grid test kernel can't move a curved face; that is the
/// test double's limit, so the editor reports no error for the edit on either kernel.
#[test]
fn a_direct_edit_the_test_kernel_cant_make_is_not_reported_as_an_error() {
    const RIVET: &str = r##"import { aluminum_2117 } from "./materials.module"

part rivet {
    sketch s on origin.yz {
        l1 = line(start = [0 mm, -16 mm], end = [2.4 mm, -16 mm])
        l2 = line(start = [2.4 mm, -16 mm], end = [2.4 mm, -3.6 mm])
        l3 = line(start = [2.4 mm, -3.6 mm], end = [5 mm, -1 mm])
        l4 = line(start = [5 mm, -1 mm], end = [0 mm, -1 mm])
        l5 = line(start = [0 mm, -1 mm], end = [0 mm, -16 mm])
    }
    feature body = revolve(profile = sketch.s, axis = origin.z, angle = 360 deg)
    feature offset1 = direct.move_faces(faces = [feature.body.face.side(s.l3)], motion = offset(distance = 0.5 mm))

    output rivet = { body = feature.body.body, part_number = "MS20426AD6", material = "aluminum_2117", color = "#BFC4CB" }
}
"##;
    // On OCCT (the native server) the edit regenerates; on the test kernel (the browser build,
    // and `--no-default-features`) the kernel refuses it, and the editor leaves that out.
    let parsed = runmat_cad::syntax::parse_part("/p/rivet.part", RIVET);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    let analysis = analyze("/p/rivet.part", RIVET, &DesignFiles::new());
    let diagnostics = analysis.diagnostics();
    assert!(
        diagnostics
            .iter()
            .all(|d| d.severity != Some(DiagnosticSeverity::ERROR)
                && !d.message.contains("fake kernel")),
        "{diagnostics:#?}"
    );
    // A real model error in the same part is still reported.
    let broken = RIVET.replace("side(s.l3)", "side(s.l9)");
    let diagnostics = analyze("/p/rivet.part", &broken, &DesignFiles::new()).diagnostics();
    assert!(
        diagnostics
            .iter()
            .any(|d| d.severity == Some(DiagnosticSeverity::ERROR)),
        "{diagnostics:#?}"
    );
}

#[test]
fn a_doc_comment_shows_in_the_hover_completion_and_outline() {
    let text = BRACKET.replacen(
        "    input width",
        "    /// The bracket's width across the flange.\n    /// Set by the mounting rail.\n    input width",
        1,
    );
    let analysis = analyze("/p/bracket.part", &text, &DesignFiles::new());
    let hover = hover_text(&analysis, at(&text, "input.width", 0, 7));
    assert!(
        hover.contains("The bracket's width across the flange.\nSet by the mounting rail."),
        "{hover}"
    );
    let items = analysis.completion_items(&at(&text, "input.width", 0, "input.".len()));
    let width = items
        .iter()
        .find(|item| item.label == "width")
        .unwrap_or_else(|| panic!("{:?}", labels(&items)));
    assert!(
        format!("{:?}", width.documentation).contains("Set by the mounting rail."),
        "{:?}",
        width.documentation
    );
    let outline = format!("{:?}", analysis.document_symbols());
    assert!(
        outline.contains("input · The bracket's width across the flange."),
        "{outline}"
    );
}

#[test]
fn package_none_offers_the_field_wiring_rewrite() {
    let text = "part \"RCPT-20A\" = {\n    manufacturer = \"Sample Catalog\"\n    package = none\n    pins = [{ name = HOT, type = passive }]\n}\n";
    let analysis = analyze("/p/devices.module", text, &DesignFiles::new());
    let at = at(text, "none", 0, 0);
    let actions = analysis.code_actions(Range::new(at, at));
    let titles: Vec<String> = actions
        .iter()
        .filter_map(|a| match a {
            lsp_types::CodeActionOrCommand::CodeAction(a) => Some(a.title.clone()),
            _ => None,
        })
        .collect();
    assert!(
        titles.iter().any(|t| t == "Write wiring = field"),
        "{titles:?} {:?}",
        analysis.diagnostics()
    );
}

#[test]
fn a_module_material_hovers_completes_and_goes_to_its_declaration() {
    let module = "/// White oak, air dry\nmaterial oak = {\n    mass_density = 700 kg/m^3\n    elastic = { youngs_modulus = 11 GPa, poisson_ratio = 0.35 }\n}\nmaterial oak_dry = { extends = oak, mass_density = 650 kg/m^3 }\n";
    let part = "import { oak_dry } from \"./lib/shop.module\"\n\npart plate {\n    sketch s1 on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [10 mm, 0 mm])\n        l2 = line(start = [10 mm, 0 mm], end = [10 mm, 10 mm])\n        l3 = line(start = [10 mm, 10 mm], end = [0 mm, 0 mm])\n    }\n    feature body = extrude(profile = sketch.s1, distance = 1 mm)\n    output plate = { body = feature.body.body, material = material.oak_dry }\n}\n";
    let files = DesignFiles::from([
        ("/p/lib/shop.module".to_string(), module.to_string()),
        ("/p/plate.part".to_string(), part.to_string()),
    ]);
    let analysis = analyze("/p/plate.part", part, &files);
    let hover = hover_text(&analysis, at(part, "material.oak_dry", 0, 12));
    assert!(hover.contains("extends oak"), "{hover}");
    assert!(hover.contains("`mass_density` = 650 kg/m^3"), "{hover}");
    assert!(
        hover.contains("`elastic.youngs_modulus` = 11 GPa"),
        "{hover}"
    );
    assert!(hover.contains("White oak"), "{hover}");
    let target = analysis
        .definition(&at(part, "material.oak_dry", 0, 12))
        .expect("a definition");
    assert_eq!(target.uri.path(), "/p/lib/shop.module");
    assert_eq!(target.range.start.line, 5);
    let on_import = hover_text(&analysis, at(part, "oak_dry", 0, 2));
    assert!(on_import.contains("650 kg/m^3"), "{on_import}");

    let module_analysis = analyze("/p/lib/shop.module", module, &files);
    assert!(
        module_analysis.problems.is_empty(),
        "{:?}",
        module_analysis
            .problems
            .iter()
            .map(|p| &p.message)
            .collect::<Vec<_>>()
    );
    let top = module_analysis.completion_items(&at(module, "mass_density = 700", 0, 0));
    assert!(labels(&top).contains(&"thermal"), "{:?}", labels(&top));
    let inner = module_analysis.completion_items(&at(module, "youngs_modulus", 0, 0));
    assert!(
        labels(&inner).contains(&"poisson_ratio"),
        "{:?}",
        labels(&inner)
    );
    assert!(
        !labels(&inner).contains(&"mass_density"),
        "{:?}",
        labels(&inner)
    );

    let bad = module.replace("mass_density = 700", "density = 700");
    let bad_analysis = analyze("/p/lib/shop.module", &bad, &files);
    assert!(
        bad_analysis
            .problems
            .iter()
            .any(|p| p.code.as_deref() == Some("lang.module.material.unknown_field")),
        "{:?}",
        bad_analysis
            .problems
            .iter()
            .map(|p| &p.message)
            .collect::<Vec<_>>()
    );
}

#[test]
fn material_completion_offers_imported_then_declared_then_marked_library_names() {
    let module = "/// White oak\nmaterial oak = { mass_density = 700 kg/m^3 }\n/// Eastern white pine\nmaterial pine = { mass_density = 400 kg/m^3 }\n";
    let part = "import { oak } from \"./materials.module\"\n\npart plate {\n    sketch s1 on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = 5 mm)\n    }\n    feature body = extrude(profile = sketch.s1, distance = 1 mm)\n    output plate = { body = feature.body.body, material = oak }\n}\n";
    let files = DesignFiles::from([
        ("/p/materials.module".to_string(), module.to_string()),
        ("/p/plate.part".to_string(), part.to_string()),
    ]);
    let analysis = analyze("/p/plate.part", part, &files);
    let mut items = analysis.completion_items(&at(part, "material = oak", 0, 11));
    items.sort_by(|a, b| a.sort_text.cmp(&b.sort_text));
    let names = labels(&items);
    assert_eq!(&names[..2], &["oak", "pine"], "{names:?}");
    // The imported one adds nothing; the declared one adds its name to the import.
    assert!(items[0].additional_text_edits.is_none());
    let edits = items[1].additional_text_edits.as_ref().expect("an import");
    assert_eq!(edits[0].new_text, ", pine");
    // Library names follow, marked as not declared; the registry's raw ids are gone.
    let steel = items
        .iter()
        .find(|i| i.label == "steel_1018")
        .expect("library");
    assert_eq!(
        steel
            .label_details
            .as_ref()
            .and_then(|d| d.description.as_deref()),
        Some("library, not declared")
    );
    assert!(steel.additional_text_edits.is_none());
    assert!(
        !names.iter().any(|n| n.starts_with("material.")),
        "{names:?}"
    );
}

const ARMREST: &str = "// An armrest.\n\nimport { polycarbonate } from \"../materials.module\"\n\npart seat_armrest {\n    sketch s on origin.zx {\n        l1 = line(start = [595 mm, -150 mm], end = [595 mm, 200 mm])\n        l2 = line(start = [595 mm, 200 mm], end = [420 mm, 200 mm])\n        l3 = line(start = [420 mm, 200 mm], end = [595 mm, -150 mm])\n    }\n    feature body = extrude(profile = sketch.s, distance = 40 mm, symmetric = true)\n\n    output seat_armrest = {\n        body = feature.body.body\n        part_number = \"CAB-ST-130\"\n        material = polycarbonate\n        color = \"#4C535B\"\n    }\n}\n";
const ARMREST_MATERIALS: &str = "/// Shop materials.\nmaterial leather = {}\n\nmaterial polycarbonate = { mass_density = 1200 kg/m^3, color = \"#e6e6e0\" }\n";

fn armrest_files(part: &str) -> DesignFiles {
    DesignFiles::from([
        (
            "/air/materials.module".to_string(),
            ARMREST_MATERIALS.to_string(),
        ),
        ("/air/cabin/seat_armrest.part".to_string(), part.to_string()),
    ])
}

#[test]
fn an_imported_name_goes_to_its_module_declaration_from_the_import_and_each_use() {
    let analysis = analyze(
        "/air/cabin/seat_armrest.part",
        ARMREST,
        &armrest_files(ARMREST),
    );
    let declaration = at(ARMREST_MATERIALS, "polycarbonate =", 0, 0);
    for (needle, into) in [
        ("{ polycarbonate }", 4),
        ("= polycarbonate", 5),
        ("= polycarbonate", "= polycarbonate".len()),
    ] {
        let target = analysis
            .definition(&at(ARMREST, needle, 0, into))
            .unwrap_or_else(|| panic!("a definition at {needle}+{into}"));
        assert_eq!(
            target.uri.path(),
            "/air/materials.module",
            "{needle}+{into}"
        );
        assert_eq!(target.range.start, declaration, "{needle}+{into}");
    }
    // References from a use list the import and the use, in this file.
    let refs = analysis.references(&at(ARMREST, "= polycarbonate", 0, 5), true);
    assert_eq!(refs.len(), 2, "{refs:#?}");
}

#[test]
fn local_feature_and_sketch_references_go_to_their_declarations() {
    let analysis = analyze(
        "/air/cabin/seat_armrest.part",
        ARMREST,
        &armrest_files(ARMREST),
    );
    let sketch = analysis
        .definition(&at(ARMREST, "sketch.s,", 0, "sketch.".len()))
        .expect("the sketch");
    assert_eq!(sketch.uri.path(), "/air/cabin/seat_armrest.part");
    assert_eq!(
        sketch.range.start,
        at(ARMREST, "sketch s on", 0, "sketch ".len())
    );
    let feature = analysis
        .definition(&at(ARMREST, "feature.body.body", 0, "feature.".len() + 1))
        .expect("the feature");
    assert_eq!(
        feature.range.start,
        at(ARMREST, "feature body =", 0, "feature ".len())
    );
}

#[test]
fn a_parts_dependencies_list_the_modules_its_imports_name() {
    let listed = design_dependencies(Dialect::Part, "/air/cabin/seat_armrest.part", ARMREST);
    assert!(
        listed.iter().any(|d| d == "/air/materials.module"),
        "{listed:?}"
    );
    let rooted = ARMREST.replace("../materials.module", "//lib/shop.module");
    let listed = design_dependencies(Dialect::Part, "/air/cabin/seat_armrest.part", &rooted);
    assert!(listed.iter().any(|d| d == "/lib/shop.module"), "{listed:?}");
}

/// The check of a part reads its gauge table and its library files as the app's build does: with
/// them there is no problem to report, and with one missing the problem is that file.
#[test]
fn a_part_is_checked_with_its_tables_and_library_files() {
    let part = "part cover {\n    sheet_metal = { gauges = \"tables/shop.csv\", gauge = \"B\" }\n    sketch s1 on origin.zx {\n        up = line(start = [0 mm, 30 mm], end = [0 mm, 0 mm])\n        base = line(start = [0 mm, 0 mm], end = [50 mm, 0 mm])\n    }\n    feature base = sheet_metal.base_flange(profile = sketch.s1, depth = 40 mm, rules = { thickness = 2 mm, bend_radius = 2 mm, rule = k_factor(k = 0.44) })\n    feature pin = library(def = \"library/pin.part\")\n}\n";
    let table = "gauge,thickness_mm,bend_radius_mm,k_factor\nB,2,3,0.4\n";
    let pin = "part pin {\n    sketch s on origin.xy {\n        c = circle(center = [90 mm, 30 mm], radius = 6 mm)\n    }\n    feature body = extrude(profile = sketch.s, distance = 20 mm)\n}\n";
    let (at, table_at, pin_at) = ("/p/cover.part", "/p/tables/shop.csv", "/p/library/pin.part");
    let listed = design_dependencies(Dialect::Part, at, part);
    assert!(
        [table_at, pin_at]
            .iter()
            .all(|f| listed.iter().any(|d| d == f)),
        "{listed:?}"
    );
    let messages = |files: &[(&str, &str)]| -> Vec<String> {
        let files = files.iter().map(|(p, t)| (p.to_string(), t.to_string()));
        let analysis = analyze(at, part, &files.collect());
        analysis
            .problems
            .iter()
            .map(|p| p.message.clone())
            .collect()
    };
    let all = [(table_at, table), (pin_at, pin)];
    assert_eq!(messages(&all), Vec::<String>::new());
    let named = |files: &[(&str, &str)], name: &str| {
        let found = messages(files);
        assert!(found.iter().any(|m| m.contains(name)), "{name}: {found:?}");
    };
    named(&all[..1], "library/pin.part");
    named(&all[1..], "tables/shop.csv");
}
