mod support;

use runmat_analysis_language::*;
use support::{source_module, TestHost};

// witness: FEA-AUTHORING-COMPOSITION-001/explicit_imports @
//   shared_infrastructure/mesh_independent/source_check;
//   boundary: Mock host checks three-module transitive imports, explicit model/function binding and
//   symbol-use provenance; no geometry execution, numerical result or remote equivalence.
#[test]
fn compiler_loads_transitive_modules_and_binds_explicit_symbols() {
    let host = TestHost::default()
        .with_geometry("project/unused.step", 10)
        .with_function("project/pulse.m", "pulse", Vec::new(), Vec::new())
        .with_module(
            "project/models/bracket.fea",
            "import { steel } from \"../materials/steel.module\"\nmodel bracket {\n}\n",
            2,
        )
        .with_module(
            "project/materials/steel.module",
            "/// steel\nmaterial steel = {}\n",
            3,
        );
    let root = source_module(
        "project/main.fea",
        "import { bracket } from \"./models/bracket.fea\"\nimport { pulse } from \"./pulse.m\"\nstudy main {\nmodel = model.bracket\n}\n",
        1,
    );
    let program = FeaCompiler::new(&host).check_bindings(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root,
        },
    });

    assert!(program.is_valid(), "{:#?}", program.diagnostics);
    // Two `.fea` modules and one `.module`, which the graph reads as a shared file.
    assert_eq!(program.graph.modules.len(), 2);
    assert_eq!(program.graph.edges.len(), 1);
    assert_eq!(
        program
            .graph
            .shared
            .keys()
            .map(|p| p.as_str())
            .collect::<Vec<_>>(),
        ["project/materials/steel.module"]
    );
    assert_eq!(program.graph.catalog_fingerprint, [7; 32]);
    let root_symbols = &program.symbols[&LogicalSourcePath::new("project/main.fea").unwrap()];
    assert!(root_symbols.contains_key(&FeaSymbolKey {
        kind: FeaSymbolKind::Model,
        name: "bracket".to_string(),
    }));
    assert!(root_symbols.contains_key(&FeaSymbolKey {
        kind: FeaSymbolKind::Function,
        name: "pulse".to_string(),
    }));
    assert_eq!(program.functions.len(), 1);
    assert_eq!(program.symbol_uses.len(), 1);
    assert_eq!(program.symbol_uses[0].module.as_str(), "project/main.fea");
    assert_eq!(
        program.symbol_uses[0].target_module.as_str(),
        "project/models/bracket.fea"
    );
    assert_eq!(program.symbol_uses[0].target.kind, FeaSymbolKind::Model);
    assert_eq!(program.symbol_uses[0].target.name, "bracket");
}

#[test]
fn one_imported_name_binds_every_declaration_of_that_name_under_its_alias() {
    let host = TestHost::default()
        .with_function("project/pulse.m", "pulse", Vec::new(), Vec::new())
        .with_module(
            "project/library.fea",
            "geometry bracket {\n}\nmesh bracket on geometry.bracket {\n}\nmodel mounting {\n}\n",
            2,
        );
    let root = source_module(
        "project/main.fea",
        "import { bracket as part, mounting } from \"./library.fea\"\nimport { pulse as drive } from \"./pulse.m\"\nmodel main {\n    include model.mounting\n}\nstudy s {\n    mesh = mesh.part\n    load = drive\n}\n",
        1,
    );
    let program = FeaCompiler::new(&host).check_bindings(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root,
        },
    });
    assert!(program.is_valid(), "{:#?}", program.diagnostics);
    let main = LogicalSourcePath::new("project/main.fea").unwrap();
    let mut keys = program.symbols[&main]
        .keys()
        .map(|key| (key.kind, key.name.as_str()))
        .collect::<Vec<_>>();
    keys.sort();
    assert_eq!(
        keys,
        [
            (FeaSymbolKind::Geometry, "part"),
            (FeaSymbolKind::Mesh, "part"),
            (FeaSymbolKind::Model, "main"),
            (FeaSymbolKind::Model, "mounting"),
            (FeaSymbolKind::Study, "s"),
            (FeaSymbolKind::Function, "drive"),
        ]
    );
    assert_eq!(
        program.functions[&(main.clone(), "drive".to_string())]
            .symbol
            .as_str(),
        "pulse"
    );
    let uses = program
        .symbol_uses
        .iter()
        .filter(|usage| usage.module == main)
        .map(|usage| (usage.target.kind, usage.target.name.as_str()))
        .collect::<Vec<_>>();
    assert_eq!(
        uses,
        [
            (FeaSymbolKind::Model, "mounting"),
            (FeaSymbolKind::Mesh, "bracket"),
            (FeaSymbolKind::Function, "pulse"),
        ]
    );
}

#[test]
fn importing_a_name_the_file_does_not_declare_is_an_error() {
    let host = TestHost::default().with_module("project/library.fea", "model mounting {\n}\n", 2);
    let root = source_module(
        "project/main.fea",
        "import { bracket } from \"./library.fea\"\n",
        1,
    );
    let program = FeaCompiler::new(&host).check_bindings(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root,
        },
    });
    let messages = program
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.code == "fea.binding.missing_export")
        .map(|diagnostic| diagnostic.message.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        messages,
        ["module `project/library.fea` does not declare `bracket`"]
    );
}

// witness: FEA-AUTHORING-COMPOSITION-001/explicit_imports @
//   shared_infrastructure/mesh_independent/source_check;
//   boundary: Mock-host binding diagnostics identify cyclic imports, duplicate symbols and missing
//   exports; no complete semantic or numerical qualification.
#[test]
fn compiler_reports_cycles_duplicates_and_missing_exports() {
    let host = TestHost::default()
        .with_module(
            "project/a.fea",
            "import { b } from \"./b.fea\"\nmodel a {\n}\n",
            2,
        )
        .with_module(
            "project/b.fea",
            "import { a } from \"./a.fea\"\nmodel b {\n}\n",
            3,
        )
        .with_module("project/materials.module", "material aluminum = {}\n", 4);
    let root = source_module(
        "project/main.fea",
        "import { a } from \"./a.fea\"\nimport { c } from \"./b.fea\"\nimport { steel } from \"./materials.module\"\nmodel d {\n}\nmodel d {\n}\n",
        1,
    );
    let program = FeaCompiler::new(&host).check_bindings(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root,
        },
    });

    let codes = program
        .graph
        .diagnostics
        .iter()
        .chain(&program.diagnostics)
        .map(|diagnostic| diagnostic.code.as_str())
        .collect::<Vec<_>>();
    assert!(codes.contains(&"fea.module.import_cycle"));
    assert!(codes.contains(&"fea.binding.missing_export"));
    assert!(codes.contains(&"fea.binding.module_import"));
    assert!(codes.contains(&"fea.binding.duplicate_symbol"));
    assert!(!program.is_valid());
}

// witness: FEA-AUTHORING-COMPILER-002/module_graph_pass @
//   shared_infrastructure/mesh_independent/source_check; coverage: partial;
//   boundary: An import that escapes the declared source root is rejected with
//   fea.module.invalid_path; cycle and digest retention are covered by sibling tests.
#[test]
fn compiler_rejects_imports_outside_the_declared_source_root() {
    let host = TestHost::default();
    let root = source_module(
        "project/main.fea",
        "import { steel } from \"../steel.fea\"\n",
        1,
    );
    let program = FeaCompiler::new(&host).check_bindings(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root,
        },
    });
    assert!(program
        .graph
        .diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "fea.module.invalid_path"));
    assert!(!program.is_valid());
}

#[test]
fn an_imported_function_may_not_take_the_name_of_a_fea_word() {
    let host =
        TestHost::default().with_function("project/linear.m", "linear", Vec::new(), Vec::new());
    let check = |source: &str| {
        FeaCompiler::new(&host).check_bindings(CheckRequest {
            modules: ModuleGraphRequest {
                source_root: LogicalSourcePath::new("project").unwrap(),
                root: source_module("project/main.fea", source, 1),
            },
        })
    };

    let program = check("import { linear } from \"./linear.m\"\nstudy s {\n}\n");
    let words = program
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.code == "fea.binding.function_word")
        .collect::<Vec<_>>();
    assert_eq!(words.len(), 1, "{:#?}", program.diagnostics);
    assert_eq!(
        words[0].message,
        "`linear` is a `.fea` word: import the function under another name, as in `import { linear as linear_fn } from \"./linear.m\"`"
    );
    assert!(program.functions.is_empty());

    let program = check("import { linear as ramp } from \"./linear.m\"\nstudy s {\n}\n");
    assert!(program.is_valid(), "{:#?}", program.diagnostics);
    assert_eq!(program.functions.len(), 1);
}
