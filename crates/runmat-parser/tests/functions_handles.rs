use runmat_parser::{BinOp, Expr, Stmt};

mod parse;
use parse::parse;

#[test]
fn anonymous_function_and_handle_parse() {
    // @(x) x^2
    let program = parse("@(x) x^2").unwrap();
    match &program.body[0] {
        Stmt::ExprStmt(Expr::AnonFunc { params, body, .. }, _, _) => {
            let expected: Vec<String> = vec!["x".into()];
            assert_eq!(params, &expected);
            assert!(matches!(**body, Expr::Binary(_, BinOp::Pow, _, _)));
        }
        _ => panic!("expected anonymous function expr stmt"),
    }

    // @sin
    let program = parse("@sin").unwrap();
    match &program.body[0] {
        Stmt::ExprStmt(Expr::FuncHandle(name, _), _, _) => assert_eq!(name, "sin"),
        _ => panic!("expected function handle expr stmt"),
    }

    // @pkg.remote_inc
    let program = parse("@pkg.remote_inc").unwrap();
    match &program.body[0] {
        Stmt::ExprStmt(Expr::FuncHandle(name, _), _, _) => assert_eq!(name, "pkg.remote_inc"),
        _ => panic!("expected qualified function handle expr stmt"),
    }
}

#[test]
fn anonymous_function_accepts_ignored_inputs() {
    let program = parse("f = @(~, y, ~) y + 1;").unwrap();
    match &program.body[0] {
        Stmt::Assign(_, Expr::AnonFunc { params, .. }, _, _) => {
            let expected: Vec<String> = vec!["~".into(), "y".into(), "~".into()];
            assert_eq!(params, &expected);
        }
        other => panic!("expected anonymous function assignment, got {other:?}"),
    }
}
