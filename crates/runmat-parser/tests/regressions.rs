#[test]
fn seed_script_with_matrix_rows_parses() {
    let src = "seed = 0;\n    G = [\n        2, -1, 0;\n        0, 1, 3;\n        4, 2, -2\n    ];\n    Q = [\n        1, 2;\n        3, 4;\n        5, 6\n    ];\n    Q = mtimes(G, Q);\n    norms = sqrt(sum(Q.^2, 1) + 1e-6);\n    Q = Q ./ norms;\n";
    assert!(
        runmat_parser::parse(src).is_ok(),
        "parser should accept matrix rows with newlines"
    );
}

#[test]
fn comments_are_not_parser_tokens() {
    let src = "% Grid\nx = 1;\n% Constants\ny = x + 2;";
    assert!(
        runmat_parser::parse(src).is_ok(),
        "parser should treat comments as trivia"
    );
}

/// MATLAB ends a matrix or cell row at a line break inside the brackets,
/// e.g. the multi-line Layer arrays in the R2026a gruLayer and dropoutLayer
/// examples (https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/nnet.cnn.layer.grulayer.html).
#[test]
fn line_breaks_inside_brackets_end_rows() {
    use runmat_parser::{Expr, Stmt};
    let rows = |src: &str| -> Vec<usize> {
        let program = runmat_parser::parse(src).expect("parse");
        let Some(Stmt::Assign(_, expr, _, _)) = program.body.first() else {
            panic!("assignment")
        };
        match expr {
            Expr::Tensor(rows, _) | Expr::Cell(rows, _) => rows.iter().map(Vec::len).collect(),
            other => panic!("literal, got {other:?}"),
        }
    };
    assert_eq!(rows("x = [1\n2];"), [1, 1]);
    assert_eq!(rows("x = [ ...\n    1\n    2\n    3];"), [1, 1, 1]);
    assert_eq!(rows("x = [1 2 ...\n 3\n4 5 6];"), [3, 3]);
    assert_eq!(rows("x = [1;\n2;\n];"), [1, 1]);
    assert_eq!(rows("x = [\n 1, 2,\n 3, 4\n];"), [2, 2]);
    assert_eq!(rows("x = {'a'\n'b'};"), [1, 1]);
    assert_eq!(rows("x = [1, 2];"), [2]);
}
