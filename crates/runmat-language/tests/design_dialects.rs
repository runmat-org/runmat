//! The design dialects on the shared grammar: generic forms, the lossless tree and the views.

use runmat_language::ast::{self, Expr, Headed, Item, Statement};
use runmat_language::tree::NodeKind;
use runmat_language::{parse_source, Dialect};

const PART: &str = r#"// A bracket, written by hand.
import { aluminum as al } from "./materials"
import * as lib from "./fasteners"
import { skeleton } from "//wing/skeleton" @ "R3"

part bracket {
    input width : length = 80 mm   // the overall width
    input thickness : length = 8 mm
    let half = input.width / 2
    property finish : text = "anodized"

    construct {
        plane base = origin.xy
        sketch profile on plane.base {
            line l1 = line(start = [0, 0] mm, end = [input.width, 0 mm])
            constrain horizontal(l1)
            constrain distance(l1.start, l1.end) = 60 mm
            solved {
                l1.end = [80, 0] mm
            }
        }
        feature body = extrude { profile = sketch.profile, distance = input.thickness }
        result = feature.body
    }

    when input.width > 100 mm {
        feature rib = rib { thickness = 2 mm }
    }

    region mount_face : face {
        select feature.body.face.end
        expect exactly_one
    }

    export hardpoint = feature.body.face.end
    check mass_budget = part.bracket.mass <= 2 kg
    link verifies feature.body to "checks/mass.fea#check.mass_budget"
    tolerance = 10 mm ± 0.1 mm
    asymmetric = 10 mm ± [0.02 mm, 0 mm]
    density = airDensity(altitude = 10 km) as kg/m^3
    pinned = part.skeleton.publish.station_pitch @ "R3"
    ratio = 5 %
    volatile_value = volatile sensor(channel = 2)
}
"#;

#[test]
fn a_part_parses_every_generic_form_without_diagnostics_and_keeps_every_byte() {
    let syntax = parse_source(Dialect::Part, PART);
    assert!(syntax.diagnostics.is_empty(), "{:#?}", syntax.diagnostics);
    assert_eq!(syntax.syntax().text(), PART);
    let file = syntax.file();
    // Design files carry no version header since 0.7.3.
    assert_eq!(file.version(false), None);
    assert_eq!(file.version(true), None);
    let items = file.items();
    assert_eq!(items.len(), 4);
    // Imports name designs without their kind; a folder import's names get theirs at bind.
    // (symbol, from, alias, revision) of each imported name.
    type Imported = (
        Option<(String, String)>,
        String,
        Option<String>,
        Option<String>,
    );
    let imported: Vec<Imported> = items[..3]
        .iter()
        .flat_map(|item| {
            let Item::Import(import) = item else {
                panic!("{item:?}")
            };
            runmat_language::document::import_items(import)
        })
        .map(|u| (u.symbol, u.from, u.alias, u.revision))
        .collect();
    let named = |name: &str| Some((String::new(), name.to_string()));
    assert_eq!(
        imported,
        [
            (
                named("aluminum"),
                "./materials".into(),
                Some("al".into()),
                None
            ),
            (None, "./fasteners".into(), Some("lib".into()), None),
            (
                named("skeleton"),
                "//wing/skeleton".into(),
                None,
                Some("R3".into())
            ),
        ]
    );
    let Item::Declaration(part) = &items[3] else {
        panic!()
    };
    assert_eq!(part.keyword(), "part");
    assert_eq!(part.name().unwrap().text(), "bracket");
    let statements = part.block().unwrap().statements();
    let kinds: Vec<NodeKind> = statements.iter().map(|s| s.syntax().kind()).collect();
    use NodeKind::*;
    assert_eq!(
        kinds,
        vec![
            ValueStatement,
            ValueStatement,
            ValueStatement,
            ValueStatement,
            BlockStatement,
            When,
            BlockStatement,
            Publish,
            Check,
            Link,
            Assignment,
            Assignment,
            Assignment,
            Assignment,
            Assignment,
            Assignment
        ]
    );
    let Statement::Value(width) = &statements[0] else {
        panic!()
    };
    assert_eq!(width.keyword(), "input");
    assert_eq!(width.type_text().as_deref(), Some("length"));
    let Some(Expr::Quantity(quantity)) = width.value() else {
        panic!()
    };
    assert_eq!(quantity.unit(), "mm");
    let Statement::Block(construct) = &statements[4] else {
        panic!()
    };
    let inner = construct.block().unwrap().statements();
    let Statement::Block(sketch) = &inner[1] else {
        panic!()
    };
    assert_eq!(sketch.keyword(), "sketch");
    assert_eq!(sketch.name().unwrap().text(), "profile");
    assert_eq!(sketch.clauses()[0].word(), "on");
    let sketch_statements = sketch.block().unwrap().statements();
    assert!(matches!(sketch_statements[1], Statement::Constrain(_)));
    let Statement::Constrain(distance) = &sketch_statements[2] else {
        panic!()
    };
    assert!(distance.equals().is_some());
    assert!(matches!(sketch_statements[3], Statement::Solved(_)));
    let Statement::Block(region) = &statements[6] else {
        panic!()
    };
    assert_eq!(region.type_text().as_deref(), Some("face"));
    let tolerance = |index: usize| match &statements[index] {
        Statement::Assignment(assignment) => assignment.value().unwrap(),
        _ => panic!(),
    };
    assert!(matches!(tolerance(10), Expr::Toleranced(_)));
    assert!(matches!(tolerance(11), Expr::Toleranced(_)));
    let Expr::Coerce(coerce) = tolerance(12) else {
        panic!()
    };
    assert_eq!(coerce.unit(), "kg/m^3");
    let Expr::Pinned(pin) = tolerance(13) else {
        panic!()
    };
    assert_eq!(pin.revision().as_deref(), Some("R3"));
    let Expr::Quantity(percent) = tolerance(14) else {
        panic!()
    };
    assert_eq!(percent.unit(), "%");
    assert!(matches!(tolerance(15), Expr::PrefixApplication(_)));
}

#[test]
fn design_dialects_report_misplaced_and_malformed_items() {
    let syntax = parse_source(
        Dialect::Part,
        "part a {\n  constrain\n}\nassembly b {}\nrunmat 0.7\n}\n",
    );
    let messages: Vec<&str> = syntax
        .diagnostics
        .iter()
        .map(|d| d.message.as_str())
        .collect();
    assert!(
        messages.iter().any(|m| m.contains("`constrain` requires")),
        "{messages:?}"
    );
    assert!(
        messages.iter().any(|m| m.contains("does not start a part")),
        "{messages:?}"
    );
    assert!(
        messages.iter().any(|m| m.contains("no version header")),
        "{messages:?}"
    );
    assert!(
        messages.iter().any(|m| m.contains("unmatched")),
        "{messages:?}"
    );
    assert_eq!(
        syntax.syntax().text(),
        "part a {\n  constrain\n}\nassembly b {}\nrunmat 0.7\n}\n"
    );
}

#[test]
fn the_fea_dialect_is_the_fea_parser() {
    let source = "study s {\n    use material.steel\n}\n";
    let syntax = parse_source(Dialect::Fea, source);
    let module = runmat_language::parse_fea(source);
    assert_eq!(syntax.tree, module.tree);
    assert_eq!(syntax.diagnostics, module.diagnostics);
}

#[test]
fn the_design_formatter_is_idempotent_and_keeps_comments() {
    let once = runmat_language::format_source(Dialect::Part, PART, Default::default());
    assert!(once.diagnostics.is_empty(), "{:#?}", once.diagnostics);
    assert!(once.source.contains("// the overall width"));
    assert!(once.source.contains("10 mm ± 0.1 mm"), "{}", once.source);
    assert!(once.source.contains("@ \"R3\""), "{}", once.source);
    assert!(once.source.contains("5 %"), "{}", once.source);
    let twice = runmat_language::format_source(Dialect::Part, &once.source, Default::default());
    assert_eq!(once.source, twice.source);
}

#[test]
fn design_punctuation_stays_invalid_in_fea_sources() {
    let module = runmat_language::parse_fea("study s {\n    x = 5 %\n}\n");
    assert!(module
        .tokens
        .diagnostics
        .iter()
        .any(|d| d.message.contains("invalid character `%` in FEA source")));
}

#[test]
fn a_name_the_fea_dialect_reserves_is_a_name_in_a_design() {
    let text = "import { esc } from \"./esc.circuit\"\n\nlayout esc {\n    circuit = esc\n    net_class signal = { track_width = 0.15 mm, clearance = 0.15 mm }\n    net_class table = { track_width = 0.2 mm }\n    net DRV_EN : signal\n}\n";
    let syntax = parse_source(Dialect::CircuitLayout, text);
    let messages: Vec<&str> = syntax
        .diagnostics
        .iter()
        .map(|d| d.message.as_str())
        .collect();
    assert!(messages.is_empty(), "{messages:?}");
    assert_eq!(syntax.syntax().text(), text);
}

#[test]
fn a_design_version_header_in_a_study_is_named_as_such() {
    let module = runmat_language::parse_fea("runmat 0.7\nstd 1\n\nmodel m {}\n");
    let headers: Vec<(usize, &str)> = module
        .diagnostics
        .iter()
        .map(|d| (d.span.start, d.message.as_str()))
        .collect();
    assert_eq!(headers.len(), 2, "{headers:?}");
    assert_eq!(headers[0].0, 0);
    assert_eq!(headers[1].0, 11);
    assert!(headers
        .iter()
        .all(|(_, message)| message.contains("`.fea` sources have no version header")));
}

#[test]
fn references_take_quoted_segments_and_scopes_take_the_assign_relation() {
    let circuit = parse_source(
        Dialect::Circuit,
        "circuit c {\n    sheet main {\n        connect [net.\"+5V\", R1.\"1\", U1.\"A.IN+\"]\n    }\n}\n",
    );
    assert!(circuit.diagnostics.is_empty(), "{:?}", circuit.diagnostics);
    let references: Vec<Vec<String>> = circuit
        .syntax()
        .descendants()
        .into_iter()
        .filter_map(ast::Reference::cast)
        .map(|r| r.segments())
        .collect();
    assert!(references.contains(&vec!["net".to_string(), "+5V".to_string()]));
    assert!(references.contains(&vec!["R1".to_string(), "1".to_string()]));
    assert!(references.contains(&vec!["U1".to_string(), "A.IN+".to_string()]));

    let part = parse_source(
        Dialect::Part,
        "part p {\n    assign material.pex to feature.pipe.body\n}\n",
    );
    assert!(part.diagnostics.is_empty(), "{:?}", part.diagnostics);
    let assign = part
        .syntax()
        .descendants()
        .into_iter()
        .find_map(ast::Assign::cast)
        .expect("an assign relation");
    assert!(
        matches!(assign.value(), Some(Expr::Reference(r)) if r.segments() == ["material", "pex"])
    );
    assert!(
        matches!(assign.target(), Some(Expr::Reference(r)) if r.segments() == ["feature", "pipe", "body"])
    );
}

#[test]
fn design_files_import_names_and_namespaces() {
    let source = "import { seat_frame, galley as kitchen, } from \"./cabin\" @ \"R3\"\nimport * as hw from \"./+hardware\"\nimport {\n    skeleton\n} from \"./skeleton.part\"\n\nassembly top {\n}\n";
    let syntax = parse_source(Dialect::Assembly, source);
    assert!(syntax.diagnostics.is_empty(), "{:?}", syntax.diagnostics);
    assert_eq!(syntax.syntax().text(), source);
    let imports: Vec<ast::Import> = syntax
        .file()
        .items()
        .into_iter()
        .filter_map(|item| match item {
            Item::Import(import) => Some(import),
            _ => None,
        })
        .collect();
    assert_eq!(imports.len(), 3);
    let specs: Vec<(String, Option<String>)> = imports[0]
        .specs()
        .into_iter()
        .map(|spec| (spec.name.text(), spec.alias.map(|alias| alias.text())))
        .collect();
    assert_eq!(
        specs,
        [
            ("seat_frame".to_string(), None),
            ("galley".to_string(), Some("kitchen".to_string()))
        ]
    );
    assert_eq!(imports[0].path().as_deref(), Some("./cabin"));
    assert_eq!(imports[0].pin().as_deref(), Some("R3"));
    assert_eq!(
        imports[1].namespace().map(|n| n.text()).as_deref(),
        Some("hw")
    );
    assert!(imports[1].specs().is_empty());
    assert_eq!(imports[2].specs()[0].name.text(), "skeleton");

    for (bad, message) in [
        ("import { } from \"./a\"\npart p {\n}\n", "takes `{ <name>"),
        ("import { a } \"./a\"\npart p {\n}\n", "takes `{ <name>"),
        ("import { a } from cabin\npart p {\n}\n", "quoted path"),
        ("import * from \"./a\"\npart p {\n}\n", "takes `{ <name>"),
    ] {
        let syntax = parse_source(Dialect::Part, bad);
        assert!(
            syntax
                .diagnostics
                .iter()
                .any(|d| d.message.contains(message)),
            "{bad}: {:?}",
            syntax.diagnostics
        );
    }
}
