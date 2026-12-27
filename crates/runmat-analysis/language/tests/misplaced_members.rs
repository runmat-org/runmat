//! A name written where no rule reads it stops the check with the place it belongs.
mod support;

use runmat_analysis_language::*;
use support::{source_module, TestHost};

const SOURCE: &str = r#"
geometry part {
    // geometry
    construct {
        feature body = box(width = 1 m, depth = 1 m, height = 1 m)
        result = feature.body
    }
    region pad : face { select result; expect one_or_more }
}
mesh volume on geometry.part {
    tetrahedra { order = linear; target_size = 0.5 m; maximum_deviation = 0.01 m }
}
model loaded {
    // model
    constraint support { structural.fixed { target = geometry.part.region.pad } }
}
execution single {
    resources { cpu_threads_per_worker = 1 }
}
study solve {
    // study
    input factor : dimensionless = 1
    geometry = geometry.part
    mesh = mesh.volume
    model = model.loaded
    execution = execution.single
    analysis static { structural static {} }
    output swing = component(analysis.static.field.node.displacement, component = x)
}
sweep factors over study.solve {
    // sweep
    axis factor { low = 1; high = 2 }
    execution = execution.single
}
"#;

fn check(source: &str) -> Vec<FeaDiagnostic> {
    FeaCompiler::new(&TestHost::default())
        .check(CheckRequest {
            modules: ModuleGraphRequest {
                source_root: LogicalSourcePath::new("project").unwrap(),
                root: source_module("project/main.fea", source, 1),
            },
        })
        .diagnostics
}

/// `SOURCE` with `text` written inside its `place`, and the messages reported on that text.
fn messages(place: &str, text: &str) -> Vec<String> {
    let mark = format!("    // {place}\n");
    let start = SOURCE.find(&mark).unwrap() + 4;
    let source = SOURCE.replace(&mark, &format!("    {text}\n"));
    check(&source)
        .into_iter()
        .filter(|diagnostic| {
            let span = diagnostic.location.as_ref().unwrap().span;
            span.start >= start && span.end <= start + text.len()
        })
        .map(|diagnostic| diagnostic.message)
        .collect()
}

#[test]
fn a_misplaced_block_or_setting_is_refused_with_the_place_it_belongs() {
    assert_eq!(check(SOURCE), Vec::new());
    const EXECUTION: &str = "`execution` stands at the top level of the file as `execution <name> { … }`; move this out of the study and select it here with `execution = execution.<name>`";
    for (place, text, expected) in [
        (
            "study",
            "execution { resources { cpu_threads_per_worker = 1 } }",
            EXECUTION,
        ),
        (
            "study",
            "execution other { resources { cpu_threads_per_worker = 1 } }",
            EXECUTION,
        ),
        (
            "study",
            "cpu_threads_per_worker = 1",
            "`cpu_threads_per_worker` belongs in an `execution <name> { … }` declaration at the top level of the file; move it there and select it in the study with `execution = execution.<name>`",
        ),
        (
            "study",
            "mesh fine on geometry.part { tetrahedra { order = linear } }",
            "`mesh` stands at the top level of the file as `mesh <name> on geometry.<name> { … }`; move this out of the study and select it here with `mesh = mesh.<name>`",
        ),
        (
            "study",
            "sweep other over study.solve { }",
            "`sweep` stands at the top level of the file as `sweep <name> over study.<name> { … }`; move this out of the study",
        ),
        (
            "study",
            "material soft = { mass_density = 1 kg/m^3 }",
            "a study imports its materials: move `material` to a `.module` file and import it at the top of this file",
        ),
        (
            "study",
            "material cad from geometry.part.cad_material(\"material-steel\") { use mass_density }",
            "`material` stands at the top level of the file as `material <name> from geometry.<name>.cad_material(\"<id>\") { … }`; move this out of the study",
        ),
        (
            "study",
            "executoin { resources { cpu_threads_per_worker = 1 } }",
            "`executoin` is not a member of a study; did you mean `execution`?",
        ),
        (
            "study",
            "import { steel } from \"./materials.module\"",
            "`import` stands at the top of the file, before every declaration; move it there",
        ),
        (
            "study",
            "load_case extra { }",
            "`load_case` belongs in a `model` declaration; move it there",
        ),
        (
            "study",
            "load_cases = []",
            "`load_cases` belongs in an `analysis` step of a study; move it there",
        ),
        (
            "study",
            "assessment = 3",
            "`assessment` in a study is written `assessment <name> { … }`",
        ),
        (
            "study",
            "analyse static { structural static {} }",
            "`analyse` is not a member of a study; did you mean `analysis`?",
        ),
        (
            "study",
            "analyze static using model.loaded",
            "`analyze` is not a member of a study",
        ),
        (
            "geometry",
            "execution { resources { cpu_threads_per_worker = 1 } }",
            "`execution` stands at the top level of the file as `execution <name> { … }`; move this out of the geometry and select it in the study with `execution = execution.<name>`",
        ),
        (
            "geometry",
            "unit = mm",
            "`unit` is not a member of a geometry; did you mean `units`?",
        ),
        (
            "geometry",
            "target_size = 1 mm",
            "`target_size` belongs in a `mesh` declaration; move it there",
        ),
        (
            "model",
            "execution { resources { cpu_threads_per_worker = 1 } }",
            "`execution` stands at the top level of the file as `execution <name> { … }`; move this out of the model and select it in the study with `execution = execution.<name>`",
        ),
        (
            "model",
            "material soft = { mass_density = 1 kg/m^3 }",
            "a study imports its materials: move `material` to a `.module` file and import it at the top of this file",
        ),
        (
            "sweep",
            "execution { resources { cpu_threads_per_worker = 1 } }",
            "`execution` stands at the top level of the file as `execution <name> { … }`; move this out of the sweep and select it here with `execution = execution.<name>`",
        ),
        (
            "sweep",
            "combined = zip",
            "`combined` is not a member of a sweep; did you mean `combine`?",
        ),
    ] {
        // One line gets one message, whether it is misplaced, misspelled or both.
        assert_eq!(messages(place, text), [expected], "{place}: {text}");
    }
}

#[test]
fn every_misplaced_line_of_a_file_is_reported_at_once() {
    let mut source = SOURCE.to_string();
    for place in ["geometry", "model", "study", "sweep"] {
        source = source.replace(
            &format!("    // {place}\n"),
            "    first_unknown = 1\n    second_unknown { size = 1 }\n",
        );
    }
    let reported = check(&source)
        .into_iter()
        .filter(|diagnostic| diagnostic.message.contains("is not a member of a "))
        .map(|diagnostic| {
            let location = diagnostic.location.unwrap();
            source[..location.span.start].lines().count()
        })
        .collect::<std::collections::BTreeSet<_>>();
    let written = source
        .lines()
        .enumerate()
        .filter(|(_, line)| line.contains("_unknown"))
        .map(|(index, _)| index + 1)
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(written.len(), 8);
    assert_eq!(reported, written);
}
