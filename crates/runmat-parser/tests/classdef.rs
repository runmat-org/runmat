use runmat_parser::Stmt;

mod parse;
use parse::parse;

fn single_stmt(src: &str) -> Stmt {
    let program = parse(src).unwrap();
    assert_eq!(program.body.len(), 1);
    program.body.into_iter().next().unwrap()
}

#[test]
fn classdef_minimal_empty() {
    let src = "classdef A\nend";
    let stmt = single_stmt(src);
    match stmt {
        Stmt::ClassDef {
            name,
            super_class,
            members,
            ..
        } => {
            assert_eq!(name, "A");
            assert!(super_class.is_none());
            assert!(members.is_empty());
        }
        _ => panic!("expected classdef"),
    }
}

#[test]
fn classdef_with_super_and_all_blocks() {
    let src = r#"
classdef MyClass < handle
  properties
    a, b; c
  end
  methods
    function y = f(x)
      y = x;
    end
    function z = g(u,v)
      z = u;
    end
  end
  events
    Started, Stopped;
  end
  enumeration
    Red, Green; Blue
  end
  arguments
    x, y;
  end
end
"#;
    let stmt = single_stmt(src);
    match stmt {
        Stmt::ClassDef {
            name,
            super_class,
            members,
            ..
        } => {
            assert_eq!(name, "MyClass");
            assert_eq!(super_class.as_deref(), Some("handle"));
            assert!(!members.is_empty());
        }
        _ => panic!("expected classdef"),
    }
}

#[test]
fn classdef_multiple_properties_lines_and_commas() {
    let src = r#"
classdef C
  properties
    a, b;
    c (1,2) double {mustBeFinite} = [1 2]
  end
end
"#;
    let stmt = single_stmt(src);
    match stmt {
        Stmt::ClassDef { members, .. } => {
            let runmat_parser::ClassMember::Properties { names, .. } = &members[0] else {
                panic!("expected properties");
            };
            assert_eq!(names.len(), 3);
            assert!(names[..2].iter().all(|p| p.validation.is_none()));
            let constraint = names[2].validation.as_ref().unwrap();
            assert_eq!(constraint.name, "c");
            assert!(constraint.size.is_some());
            assert_eq!(constraint.class_name.as_deref(), Some("double"));
            assert_eq!(constraint.validators.len(), 1);
            assert!(names[2].default.is_some());
        }
        _ => panic!("expected classdef"),
    }
}

#[test]
fn classdef_parses_class_level_attributes() {
    let src = "classdef (Sealed) A\nend";
    let stmt = single_stmt(src);
    match stmt {
        Stmt::ClassDef {
            attributes, name, ..
        } => {
            assert_eq!(name, "A");
            assert_eq!(attributes.len(), 1);
            assert_eq!(attributes[0].name, "Sealed");
        }
        _ => panic!("expected classdef"),
    }
    let src = "classdef (~Hidden, Abstract=false) A\nend";
    let Stmt::ClassDef { attributes, .. } = single_stmt(src) else {
        panic!("classdef");
    };
    assert_eq!(attributes.len(), 2);
    assert_eq!(attributes[0].name, "Hidden");
    assert_eq!(attributes[0].value.as_deref(), Some("false"));
    assert_eq!(attributes[0].span.start, src.find('~').unwrap());
    assert_eq!(attributes[1].name, "Abstract");
    assert_eq!(attributes[1].value.as_deref(), Some("false"));
}

#[test]
fn classdef_parses_accessors_and_qualified_method_names() {
    let src = r#"
classdef D
  properties(Dependent)
    p
  end
  methods
    function val = get.p(obj)
      val = 2;
    end
    function obj = set.p(obj, val)
      obj = obj;
    end
    function y = pkg.sub.ops.apply(varargin)
      y = varargin{1};
    end
  end
end
"#;
    let stmt = single_stmt(src);
    let Stmt::ClassDef { members, .. } = stmt else {
        panic!("expected classdef");
    };
    let methods = members
        .into_iter()
        .find_map(|member| match member {
            runmat_parser::ClassMember::Methods { body, .. } => Some(body),
            _ => None,
        })
        .expect("methods block");
    let names: Vec<String> = methods
        .into_iter()
        .filter_map(|stmt| match stmt {
            Stmt::Function { name, .. } => Some(name),
            _ => None,
        })
        .collect();
    assert_eq!(names, ["get.p", "set.p", "pkg.sub.ops.apply"]);
}

#[test]
fn classdef_methods_two_functions() {
    let src = r#"
classdef C
  methods
    function y = f(x)
      y = x;
    end
    function z = g(u)
      z = u;
    end
  end
end
"#;
    let stmt = single_stmt(src);
    match stmt {
        Stmt::ClassDef { .. } => {}
        _ => panic!("expected classdef"),
    }
}

#[test]
fn classdef_super_constructor_stmt_parses_as_semantic_super_ctor_call() {
    let src = "classdef B < A\nmethods\nfunction obj = B(v)\nobj@A(v);\nend\nend\nend";
    let program = runmat_parser::parse(src).expect("parse");
    let Stmt::ClassDef { members, .. } = &program.body[0] else {
        panic!("expected classdef");
    };
    let methods_body = match &members[0] {
        runmat_parser::ClassMember::Methods { body, .. } => body,
        _ => panic!("expected methods block"),
    };
    let Stmt::Function { body, .. } = &methods_body[0] else {
        panic!("expected constructor function");
    };
    let Stmt::Assign(var, expr, ..) = &body[0] else {
        panic!("expected rewritten assignment");
    };
    assert_eq!(var, "obj");
    let runmat_parser::Expr::SuperConstructorCall {
        current_class,
        super_class,
        args,
        ..
    } = expr
    else {
        panic!("expected semantic super constructor call");
    };
    assert_eq!(current_class, "B");
    assert_eq!(super_class, "A");
    assert_eq!(args.len(), 1);
}

#[test]
fn classdef_qualified_super_constructor_stmt_parses_as_semantic_super_ctor_call() {
    let src = "classdef B < pkg.A\nmethods\nfunction obj = B(v)\nobj@pkg.A(v);\nend\nend\nend";
    let program = runmat_parser::parse(src).expect("parse");
    let Stmt::ClassDef { members, .. } = &program.body[0] else {
        panic!("expected classdef");
    };
    let methods_body = match &members[0] {
        runmat_parser::ClassMember::Methods { body, .. } => body,
        _ => panic!("expected methods block"),
    };
    let Stmt::Function { body, .. } = &methods_body[0] else {
        panic!("expected constructor function");
    };
    let Stmt::Assign(var, expr, ..) = &body[0] else {
        panic!("expected rewritten assignment");
    };
    assert_eq!(var, "obj");
    let runmat_parser::Expr::SuperConstructorCall {
        current_class,
        super_class,
        args,
        ..
    } = expr
    else {
        panic!("expected semantic super constructor call");
    };
    assert_eq!(current_class, "B");
    assert_eq!(super_class, "pkg.A");
    assert_eq!(args.len(), 1);
}

#[test]
fn classdef_events_and_enumerations_arguments() {
    let src = r#"
classdef C
  events
    Ready, Done
  end
  enumeration
    Red, Green
  end
  arguments
    a, b
  end
end
"#;
    let stmt = single_stmt(src);
    match stmt {
        Stmt::ClassDef { .. } => {}
        _ => panic!("expected classdef"),
    }
}

#[test]
fn classdef_missing_end_in_block_errors() {
    let src = r#"
classdef C
  properties
    a, b
  methods
    function y = f(x)
      y = x;
    end
  end
end
"#; // missing 'end' after properties
    let err = parse(src).unwrap_err();
    assert!(err.message.contains("expected 'end'"));
}

#[test]
fn classdef_enumeration_and_arguments_blocks_parse() {
    let src = r#"
        classdef MyEnum
            enumeration
                Red, Green, Blue
            end
        end

        classdef C
            properties
                x
            end
            methods
                function obj = C()
                    obj.x = 1;
                end
            end
            arguments(Input)
                a
                b
            end
        end
    "#;
    let ast = runmat_parser::parse(src).unwrap();
    // Ensure both classes are present
    assert!(matches!(ast.body[0], runmat_parser::Stmt::ClassDef { .. }));
    assert!(matches!(ast.body[1], runmat_parser::Stmt::ClassDef { .. }));
}

/// Multiple inheritance (`<  A & B`) and the HandleCompatible attribute are
/// MATLAB syntax; the ordinary parse accepts them.
#[test]
fn classdef_multiple_inheritance_parses_by_default() {
    let stmt = single_stmt(
        "classdef (HandleCompatible) D < matlab.io.Datastore & matlab.io.datastore.Subsettable\nend",
    );
    match stmt {
        Stmt::ClassDef {
            super_class,
            direct_superclasses: Some(parents),
            ..
        } => {
            assert!(super_class.is_none());
            assert_eq!(
                parents.names,
                vec![
                    "matlab.io.Datastore".to_string(),
                    "matlab.io.datastore.Subsettable".to_string()
                ]
            );
            assert_eq!(parents.handle_compatible, Some(true));
        }
        other => panic!("expected a multiple-inheritance classdef, got {other:?}"),
    }
}
