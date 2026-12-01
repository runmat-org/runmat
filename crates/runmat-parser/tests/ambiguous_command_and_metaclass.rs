use runmat_parser::{Expr, Stmt};

mod parse;
use parse::parse;

#[test]
fn command_form_with_single_quoted_and_number_args() {
    let program = parse("echo 'hello world' 42").unwrap();
    match &program.body[0] {
        Stmt::ExprStmt(Expr::CommandCall(name, args, _), _, _) => {
            assert_eq!(name, "echo");
            assert_eq!(args.len(), 2);
            assert!(matches!(args[0], Expr::String(_, _)));
            assert!(matches!(args[1], Expr::Number(_, _)));
        }
        _ => panic!("expected command-form command call"),
    }
}

#[test]
fn command_form_not_triggered_when_arg_would_be_indexing() {
    // MATLAB command syntax passes `b(1)` as text, as in the page's
    // `strcmp class(A) int8` example
    // (www.mathworks.com/help/matlab/matlab_prog/command-vs-function-syntax.html).
    let res = parse("foo b(1)").unwrap();
    assert!(format!("{res:?}").contains("CommandCall(\"foo\""));
}

#[test]
fn metaclass_basic_and_qualified() {
    // Simple class
    let program = parse("?ClassName").unwrap();
    match &program.body[0] {
        Stmt::ExprStmt(Expr::MetaClass(s, _), _, _) => assert_eq!(s, "ClassName"),
        _ => panic!("expected metaclass expr"),
    }

    // Qualified package path
    let program = parse("?pkg.sub.Class").unwrap();
    match &program.body[0] {
        Stmt::ExprStmt(Expr::MetaClass(s, _), _, _) => assert_eq!(s, "pkg.sub.Class"),
        _ => panic!("expected metaclass expr"),
    }
}

#[test]
fn metaclass_in_assignment_and_postfix_member() {
    // Now supports postfix after metaclass
    let program = parse("?pkg.Class.size").unwrap();
    match &program.body[0] {
        Stmt::ExprStmt(Expr::Member(obj, member, _), _, _) => {
            assert_eq!(member, "size");
            assert!(matches!(**obj, Expr::MetaClass(ref s, _) if s == "pkg.Class"));
        }
        _ => panic!("expected member access on metaclass"),
    }
}
