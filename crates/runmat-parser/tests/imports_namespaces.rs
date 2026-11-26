use runmat_parser::{Expr, ImportFromNames, Stmt};

mod parse;
use parse::parse;

#[test]
fn import_wildcard_and_specific() {
    let program = parse("import pkg.*; import pkg.sub.Class").unwrap();
    assert_eq!(program.body.len(), 2);
    match &program.body[0] {
        Stmt::Import { path, wildcard, .. } => {
            let expected: Vec<String> = vec!["pkg".to_string()];
            assert_eq!(path, &expected);
            assert!(*wildcard);
        }
        _ => panic!("expected import"),
    }
    match &program.body[1] {
        Stmt::Import { path, wildcard, .. } => {
            let expected: Vec<String> =
                vec!["pkg".to_string(), "sub".to_string(), "Class".to_string()];
            assert_eq!(path, &expected);
            assert!(!*wildcard);
        }
        _ => panic!("expected import"),
    }
}

#[test]
fn metaclass_with_qualified_name() {
    let program = parse("?pkg.sub.Class").unwrap();
    match &program.body[0] {
        Stmt::ExprStmt(Expr::MetaClass(name, _), _, _) => {
            assert_eq!(name, "pkg.sub.Class");
        }
        _ => panic!("expected metaclass expression"),
    }
}

#[test]
fn imports_then_metaclass_contexts() {
    let program = parse("import pkg.*; import other.Class; ?pkg.sub.M").unwrap();
    assert_eq!(program.body.len(), 3);
    match &program.body[2] {
        Stmt::ExprStmt(Expr::MetaClass(name, _), _, _) => assert_eq!(name, "pkg.sub.M"),
        _ => panic!("expected metaclass expression after imports"),
    }
}

#[test]
fn import_from_a_quoted_path_names_a_design_file() {
    let src = "import * as arm from \"mechanical/arm/arm.part\"\nimport { oak, wall_t as t } from \"lib/shop.module\";\nimport pkg.*\nx = arm.inputs.length;";
    let program = parse(src).unwrap();
    assert_eq!(program.body.len(), 4);
    match &program.body[0] {
        Stmt::ImportFrom {
            from,
            from_span,
            names: ImportFromNames::Namespace { alias, alias_span },
            ..
        } => {
            assert_eq!(from, "mechanical/arm/arm.part");
            assert_eq!(
                &src[from_span.start..from_span.end],
                "\"mechanical/arm/arm.part\""
            );
            assert_eq!(alias, "arm");
            assert_eq!(&src[alias_span.start..alias_span.end], "arm");
        }
        other => panic!("expected a namespace import, got {other:?}"),
    }
    match &program.body[1] {
        Stmt::ImportFrom {
            from,
            names: ImportFromNames::Named(names),
            ..
        } => {
            assert_eq!(from, "lib/shop.module");
            let pairs: Vec<(&str, &str)> =
                names.iter().map(|n| (n.name.as_str(), n.local())).collect();
            assert_eq!(pairs, [("oak", "oak"), ("wall_t", "t")]);
        }
        other => panic!("expected a named import, got {other:?}"),
    }
    // MATLAB's package import keeps its meaning beside the new form.
    assert!(matches!(
        &program.body[2],
        Stmt::Import { wildcard: true, .. }
    ));
}

#[test]
fn import_from_reports_a_missing_path_or_name_list_close() {
    assert!(parse("import * as arm from arm.part").is_err());
    assert!(parse("import * arm from \"arm.part\"").is_err());
    assert!(parse("import { a b } from \"shop.module\"").is_err());
    assert!(parse("import { } from \"shop.module\"").is_err());
    assert!(parse("import { a } \"shop.module\"").is_err());
}
