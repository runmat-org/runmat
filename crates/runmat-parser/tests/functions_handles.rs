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
    let program = parse("f = @(~,e)''; g = @()'ok'; x = (1)';").unwrap();
    assert!(matches!(
        program.body.last(),
        Some(Stmt::Assign(
            _,
            Expr::Unary(runmat_parser::UnOp::Transpose, _, _),
            _,
            _
        ))
    ));
    for (stmt, expected) in program.body.iter().zip(["''", "'ok'"]) {
        assert!(
            matches!(stmt, Stmt::Assign(_, Expr::AnonFunc { body, .. }, _, _)
            if matches!(body.as_ref(), Expr::String(text, _) if text == expected))
        );
    }

    let program = parse("f = @(~, y, ~) y + 1;").unwrap();
    match &program.body[0] {
        Stmt::Assign(_, Expr::AnonFunc { params, .. }, _, _) => {
            let expected: Vec<String> = vec!["~".into(), "y".into(), "~".into()];
            assert_eq!(params, &expected);
        }
        other => panic!("expected anonymous function assignment, got {other:?}"),
    }
}

#[test]
fn anonymous_function_text_is_normalized() {
    let text = |source: &str| match &parse(source).unwrap().body[0] {
        Stmt::Assign(_, Expr::AnonFunc { text, .. }, _, _) => text.clone(),
        other => panic!("expected anonymous function assignment, got {other:?}"),
    };
    assert_eq!(text("f = @(x) x + 1;"), "@(x)x+1");
    assert_eq!(
        text("f = @(x,y) sqrt(x.^2 + y.^2);"),
        "@(x,y)sqrt(x.^2+y.^2)"
    );
    assert_eq!(
        text("f = @(src, evt) disp(evt.EventName);"),
        "@(src,evt)disp(evt.EventName)"
    );
    assert_eq!(text("f = @() disp( 'a b' );"), "@()disp('a b')");
    assert_eq!(text("f = @(x) [x 1];"), "@(x)[x,1]");
    assert_eq!(text("f = @(x) [x -1];"), "@(x)[x,-1]");
    assert_eq!(text("f = @(x) [x - 1];"), "@(x)[x-1]");
    assert_eq!(text("f = @(x) {x' 'a'};"), "@(x){x','a'}");
    assert_eq!(text("f = @(x) [x 1; 2 3];"), "@(x)[x,1;2,3]");
    assert_eq!(text("f = @(x) f2(x, ...\n 2);"), "@(x)f2(x,2)");
    assert_eq!(text("f = @(~, y) @(z) y + z;"), "@(~,y)@(z)y+z");
}
