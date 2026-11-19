use runmat_hir::{lower, ClassKind, LoweringContext};
use runmat_types::{ExternalClassDeclaration, QualifiedName, SymbolName};

fn lower_source(source: &str) -> runmat_hir::HirAssembly {
    let program = runmat_parser::parse(source).expect("parse source");
    lower(&program, &LoweringContext::empty())
        .expect("lower source")
        .assembly
}

#[test]
fn script_sections_and_general_test_attributes_survive_semantic_lowering() {
    let source = "%% first\nx = 1;\n%% second\ny = 2;\nclassdef (TestTags={'fast','unit'}) SampleTest\n  properties(TestParameter)\n    Mode = 'fast'\n  end\n  methods(Test, ParameterCombination='sequential')\n    function testValue(obj)\n    end\n  end\nend";
    let assembly = lower_source(source);
    assert_eq!(assembly.modules[0].script_sections.len(), 2);
    assert_eq!(assembly.modules[0].script_sections[0].title, "first");
    assert_eq!(assembly.modules[0].script_sections[1].ordinal, 2);

    let class = &assembly.classes[0];
    assert_eq!(class.declaration.declared_attributes[0].name, "TestTags");
    assert_eq!(
        class.declaration.declared_attributes[0].value.as_deref(),
        Some("{'fast','unit'}")
    );
    assert_eq!(
        &source[class.declaration.declared_attributes[0].span.start
            ..class.declaration.declared_attributes[0].span.end],
        "TestTags={'fast','unit'}"
    );

    let property = &class.declaration.properties[0];
    assert_eq!(property.declared_attributes[0].name, "TestParameter");
    assert_eq!(
        &source[property.span.start..property.span.end],
        "Mode = 'fast'"
    );

    let method = &class.declaration.methods[0];
    assert_eq!(method.declared_attributes[0].name, "Test");
    assert_eq!(
        method.declared_attributes[1].value.as_deref(),
        Some("'sequential'")
    );
}

#[test]
fn external_superclass_uses_shared_immutable_hierarchy_metadata() {
    let declaration = ExternalClassDeclaration {
        name: QualifiedName(vec![
            SymbolName("runmat".into()),
            SymbolName("testing".into()),
            SymbolName("MetadataBase".into()),
        ]),
        parent: Some(QualifiedName(vec![SymbolName("handle".into())])),
        kind: ClassKind::Handle,
        is_sealed: false,
        is_abstract: false,
        properties: vec![
            runmat_types::ExternalPropertyDeclaration {
                name: "Zed".into(),
                attributes: runmat_types::PropertyAttributes::default(),
            },
            runmat_types::ExternalPropertyDeclaration {
                name: "HiddenValue".into(),
                attributes: runmat_types::PropertyAttributes {
                    is_hidden: true,
                    ..Default::default()
                },
            },
            runmat_types::ExternalPropertyDeclaration {
                name: "Alpha".into(),
                attributes: runmat_types::PropertyAttributes::default(),
            },
        ],
        methods: Vec::new(),
        array_shape: None,
    };
    let display = declaration.display_declaration();
    assert!(std::ptr::eq(display.name(), &declaration.name));
    assert_eq!(display.declared_kind(), ClassKind::Handle);
    let properties = display.declared_properties();
    assert_eq!(properties.len(), 3);
    assert_eq!(properties.clone().rev().next().unwrap().name().0, "Alpha");
    assert_eq!(
        properties
            .filter(|property| property.has_public_nonhidden_get())
            .map(|property| property.name().0.as_str())
            .collect::<Vec<_>>(),
        ["Zed", "Alpha"]
    );
    assert!(display
        .declared_properties()
        .next()
        .unwrap()
        .declared_attributes()
        .is_none());
    assert_eq!(display.declared_hidden(), None);
    assert_eq!(display.declared_abstract(), Some(false));
    assert_eq!(
        display
            .declared_properties()
            .next()
            .unwrap()
            .declared_abstract(),
        None
    );
    let program = runmat_parser::parse("classdef SampleTest < runmat.testing.MetadataBase\nend")
        .expect("parse source");
    let declarations = [declaration];
    let assembly = lower(
        &program,
        &LoweringContext::empty().with_external_class_declarations(&declarations),
    )
    .expect("lower source")
    .assembly;
    let class = &assembly.classes[0];
    assert_eq!(
        class.declaration.inheritance.builtin_super_class.as_deref(),
        Some("runmat.testing.MetadataBase")
    );
    assert!(matches!(class.declaration.kind, ClassKind::Handle));
}
