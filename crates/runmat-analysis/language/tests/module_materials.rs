//! A study imports its materials from `.module` files (0.7.4): the shared resolver follows
//! `extends`, `private` and re-exports, a `material` declaration in a `.fea` file is refused,
//! and each module the study reads enters its source digests.

mod support;

use runmat_analysis_language::*;
use support::{source_module, TestHost};

const STEEL: &str = r#"/// Structural steel
material steel = {
    mass_density = 7850 kg/m^3
    elastic = { youngs_modulus = 200 GPa, poisson_ratio = 0.3 }
}

/// Steel at 400 degC: the stiffness drops, the rest is steel's.
material steel_hot = { extends = steel, elastic = { youngs_modulus = 160 GPa } }

private material scrap = { mass_density = 1 kg/m^3 }

input wall : length = 3 mm
"#;

fn check(host: &TestHost, source: &str) -> CheckedFeaProgram {
    FeaCompiler::new(host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", source, 1),
        },
    })
}

fn codes(program: &CheckedFeaProgram) -> Vec<String> {
    program
        .bound
        .graph
        .diagnostics
        .iter()
        .chain(&program.bound.diagnostics)
        .chain(&program.diagnostics)
        .map(|diagnostic| diagnostic.code.clone())
        .collect()
}

fn material<'a>(
    program: &'a CheckedFeaProgram,
    module: &str,
    name: &str,
) -> &'a runmat_analysis_core::MaterialModel {
    program
        .materials
        .iter()
        .find(|((path, key), _)| path.as_str() == module && key.name == name)
        .map(|(_, material)| material)
        .unwrap_or_else(|| panic!("no {module}#{name} in {:?}", program.materials.keys()))
}

#[test]
fn an_imported_material_lowers_with_its_extends_chain_applied() {
    let host = TestHost::default().with_module("project/materials/steel.module", STEEL, 2);
    let program = check(
        &host,
        "import { steel, steel_hot as hot } from \"./materials/steel.module\"\n",
    );
    assert!(program.is_valid(), "{:#?}", codes(&program));
    let hot = material(&program, "project/materials/steel.module", "steel_hot");
    let mechanical = hot.require_mechanical().unwrap();
    assert_eq!(mechanical.youngs_modulus_pa.canonical_value(), 160e9);
    assert_eq!(mechanical.poisson_ratio.canonical_value(), 0.3);
    assert_eq!(
        hot.mass_density_kg_per_m3
            .map(|density| density.canonical_value()),
        Some(7850.0)
    );
    // The local name `hot` binds `material.hot` to the module's `steel_hot`.
    let symbol = &program.bound.symbols[&LogicalSourcePath::new("project/main.fea").unwrap()]
        [&FeaSymbolKey {
            kind: FeaSymbolKind::Material,
            name: "hot".into(),
        }];
    assert_eq!(
        symbol.origin,
        FeaSymbolOrigin::Import {
            target_module: LogicalSourcePath::new("project/materials/steel.module").unwrap(),
            target: FeaSymbolKey {
                kind: FeaSymbolKind::Material,
                name: "steel_hot".into(),
            },
        }
    );
}

#[test]
fn a_reexported_material_resolves_to_the_module_that_declares_it() {
    let host = TestHost::default()
        .with_module("project/materials/steel.module", STEEL, 2)
        .with_module(
            "project/shop.module",
            "export { steel } from \"./materials/steel.module\"\n",
            3,
        );
    let program = check(&host, "import { steel } from \"./shop.module\"\n");
    assert!(program.is_valid(), "{:#?}", codes(&program));
    material(&program, "project/materials/steel.module", "steel");
    // Both files the resolution read are study source.
    let digests = program.bound.graph.source_digests();
    for path in ["project/shop.module", "project/materials/steel.module"] {
        assert!(
            digests.contains_key(&LogicalSourcePath::new(path).unwrap()),
            "{path}: {digests:?}"
        );
    }
}

#[test]
fn a_private_material_another_kind_and_a_missing_name_are_refused_at_the_import() {
    let host = TestHost::default().with_module("project/steel.module", STEEL, 2);
    let program = check(
        &host,
        "import { scrap, wall, brass } from \"./steel.module\"\n",
    );
    assert!(!program.is_valid());
    let messages = program
        .bound
        .diagnostics
        .iter()
        .map(|diagnostic| (diagnostic.code.as_str(), diagnostic.message.as_str()))
        .collect::<Vec<_>>();
    assert!(
        messages.contains(&(
            "fea.binding.module_import",
            "`scrap` is private to `project/steel.module`; only that module uses it"
        )),
        "{messages:#?}"
    );
    assert!(
        messages.contains(&(
            "fea.binding.module_kind",
            "`wall` in `./steel.module` is an input, not a material: a study imports materials from a `.module`"
        )),
        "{messages:#?}"
    );
    assert!(
        messages.contains(&(
            "fea.binding.module_import",
            "`project/steel.module` declares no `brass`"
        )),
        "{messages:#?}"
    );
}

#[test]
fn a_material_declared_in_a_study_names_the_module_form() {
    let program = check(
        &TestHost::default(),
        "material steel {\n    mass_density = 7850 kg/m^3\n}\n",
    );
    assert!(!program.is_valid());
    let diagnostic = program
        .bound
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.code == "fea.binding.material_declaration")
        .expect("the study's material is refused");
    assert_eq!(
        diagnostic.message,
        "a study imports its materials: move `material steel` to a `.module` file, written `material steel = { … }`, and import it with `import { steel } from \"./materials.module\"`"
    );
    assert!(program.materials.is_empty());
}

/// The host's digest of each `.module` the study reads is one of the study's source digests,
/// and the lowered material follows the module's text, so both the source revision and the
/// checked program change with a material.
#[test]
fn a_changed_material_changes_the_study_identity() {
    let source = "import { steel } from \"./steel.module\"\n";
    let path = LogicalSourcePath::new("project/steel.module").unwrap();
    let checked = |text: &str, digest: u8| {
        let host = TestHost::default().with_module("project/steel.module", text, digest);
        check(&host, source)
    };
    let before = checked(STEEL, 2);
    let after = checked(&STEEL.replace("200 GPa", "210 GPa"), 3);
    assert_eq!(
        before.bound.graph.source_digests()[&path],
        SourceDigest([2; 32])
    );
    assert_eq!(
        after.bound.graph.source_digests()[&path],
        SourceDigest([3; 32])
    );
    let modulus = |program: &CheckedFeaProgram| {
        material(program, "project/steel.module", "steel")
            .require_mechanical()
            .unwrap()
            .youngs_modulus_pa
            .canonical_value()
    };
    assert_eq!(modulus(&before), 200e9);
    assert_eq!(modulus(&after), 210e9);
    let dependencies = before.bound.graph.source_dependencies().unwrap();
    assert!(dependencies.contains(&path), "{dependencies:?}");
}

#[test]
fn a_shape_error_in_the_module_is_reported_in_the_module() {
    let host = TestHost::default().with_module(
        "project/steel.module",
        "material steel = { elastic = { youngs_modulus = 200 m, poisson_ratio = 0.3 } }\n",
        2,
    );
    let program = check(&host, "import { steel } from \"./steel.module\"\n");
    assert!(!program.is_valid());
    let diagnostic = program
        .bound
        .graph
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.code == "lang.module.material.invalid")
        .expect("the module reader reports the unit");
    assert_eq!(
        diagnostic.location.as_ref().unwrap().path.as_str(),
        "project/steel.module"
    );
    assert!(program.materials.is_empty());
}
