//! MATLAB command syntax for any function name, per "Choose Command Syntax or
//! Function Syntax"
//! (www.mathworks.com/help/matlab/matlab_prog/command-vs-function-syntax.html).

use runmat_parser::{
    parse_with_options, parse_with_profile_and_variables, CompatMode, Expr, ParserOptions, Stmt,
};

mod parse;
use parse::parse;

/// The command name and its arguments as passed text, or `None` when the
/// first statement is not command syntax.
fn command(source: &str) -> Option<(String, Vec<String>)> {
    let program = parse(source).unwrap_or_else(|err| panic!("{source:?}: {err:?}"));
    match program.body.first()? {
        Stmt::ExprStmt(Expr::CommandCall(name, args, _), _, _) => Some((
            name.clone(),
            args.iter()
                .map(|arg| match arg {
                    Expr::Ident(word, _) | Expr::Number(word, _) => word.clone(),
                    Expr::String(text, _) if text.starts_with('\'') => {
                        text[1..text.len() - 1].replace("''", "'")
                    }
                    Expr::String(text, _) if text.starts_with('"') => {
                        text[1..text.len() - 1].replace("\"\"", "\"")
                    }
                    other => panic!("{source:?}: unexpected argument {other:?}"),
                })
                .collect(),
        )),
        _ => None,
    }
}

fn assert_command(source: &str, name: &str, args: &[&str]) {
    let (actual_name, actual_args) =
        command(source).unwrap_or_else(|| panic!("{source:?} must be command syntax"));
    assert_eq!(actual_name, name, "{source:?}");
    assert_eq!(actual_args, args, "{source:?}");
}

fn assert_expression(source: &str) {
    assert!(
        command(source).is_none(),
        "{source:?} must stay an expression"
    );
}

#[test]
fn words_with_dots_slashes_and_dashes_are_command_arguments() {
    assert_command("type band.xml", "type", &["band.xml"]);
    assert_command("load durer.mat", "load", &["durer.mat"]);
    assert_command("edit ../src/model.m", "edit", &["../src/model.m"]);
    assert_command(
        "whos -file durer.mat X",
        "whos",
        &["-file", "durer.mat", "X"],
    );
    assert_command("disp hello world", "disp", &["hello", "world"]);
    assert_command("isnumeric 500", "isnumeric", &["500"]);
    assert_command("round 3.499", "round", &["3.499"]);
    assert_command("strcmp class(A) int8", "strcmp", &["class(A)", "int8"]);
    assert_command("isequal A B", "isequal", &["A", "B"]);
    assert_command("open filename", "open", &["filename"]);
    assert_command("mytool --verbose a,b", "mytool", &["--verbose", "a"]);
    assert_command("pkg install ~/x@1.2", "pkg", &["install", "~/x@1.2"]);
}

#[test]
fn quotes_group_words() {
    assert_command("disp 'hello world'", "disp", &["hello world"]);
    assert_command("disp 'it''s'", "disp", &["it's"]);
    assert_command("disp \"string\"", "disp", &["\"string\""]);
    assert_command("disp \"a b\" c", "disp", &["\"a b\"", "c"]);
    assert_command("disp pre'a b'post", "disp", &["prea bpost"]);
}

#[test]
fn statement_ends_at_comma_semicolon_newline_and_comment() {
    assert_command("type band.xml; x = 1;", "type", &["band.xml"]);
    assert_command("type band.xml, x = 1;", "type", &["band.xml"]);
    assert_command("type band.xml % show it", "type", &["band.xml"]);
    assert_command("type a.xml ...\n  b.xml", "type", &["a.xml", "b.xml"]);
    let program = parse("type band.xml; y = 2;\ndisp done.").unwrap();
    assert_eq!(program.body.len(), 3);
    assert!(matches!(program.body[1], Stmt::Assign(ref name, _, _, _) if name == "y"));
    assert!(matches!(
        program.body[2],
        Stmt::ExprStmt(Expr::CommandCall(ref name, _, _), _, _) if name == "disp"
    ));
}

/// "Space after an identifier, but not after a potential operator, implies a
/// function call using command syntax"; spaces on both sides or on neither
/// side imply an operation.
#[test]
fn operator_whitespace_decides_command_or_expression() {
    assert_command("ls ./d", "ls", &["./d"]);
    assert_command("mytool ./d", "mytool", &["./d"]);
    assert_command("mytool -x", "mytool", &["-x"]);
    assert_command("mytool +x", "mytool", &["+x"]);
    assert_command("mytool *.m", "mytool", &["*.m"]);
    assert_command("mytool ==x", "mytool", &["==x"]);
    assert_command("mytool :all", "mytool", &[":all"]);
    for source in [
        "mytool ./ d",
        "mytool./d",
        "mytool - x",
        "mytool-x",
        "mytool + 1",
        "mytool * 2",
        "mytool == x",
        "mytool ~= x",
        "mytool < 3",
        "mytool & y",
        "mytool : 3",
        "mytool .^ 2",
        "mytool ^ 2",
    ] {
        assert_expression(source);
    }
}

/// "An equal sign implies assignment"; "An open parenthesis after an
/// identifier implies a function call."
#[test]
fn assignment_and_parentheses_are_not_command_syntax() {
    assert!(matches!(
        parse("ls =d").unwrap().body[0],
        Stmt::Assign(ref name, _, _, _) if name == "ls"
    ));
    assert_expression("disp ('x')");
    assert_expression("disp('x')");
    assert_expression("disp");
    assert_expression("disp;");
    assert_expression("disp % note");
}

/// A name the code assigns is a variable, so `x -1` subtracts.
#[test]
fn assigned_names_stay_expressions() {
    for source in [
        "x = 3;\nx -1",
        "x(2) = 3;\nx -1",
        "s.f = 3;\ns -1",
        "[a, b] = deal(1, 2);\nb -1",
        "for k = 1:3\nk -1\nend",
        "function y = f(x)\ny = x;\nx -1\nend",
        "function f()\nglobal g\ng -1\nend",
    ] {
        let program = parse(source).unwrap_or_else(|err| panic!("{source:?}: {err:?}"));
        let text = format!("{program:?}");
        assert!(
            !text.contains("CommandCall"),
            "{source:?} must keep the variable expression: {text}"
        );
    }
    // The function's own name is not a variable.
    let program = parse("function f(x)\nend\nf -1").unwrap();
    assert!(format!("{program:?}").contains("CommandCall(\"f\""));
}

/// At the prompt, a variable from an earlier submission is a variable too.
#[test]
fn workspace_variables_stay_expressions() {
    let profile: runmat_parser::ParseProfile = ParserOptions::new(CompatMode::Matlab).into();
    let program = parse_with_profile_and_variables("x -1", profile, ["x"]).unwrap();
    assert!(!format!("{program:?}").contains("CommandCall"));
    // Other names keep command syntax.
    let program = parse_with_profile_and_variables("ls -1", profile, ["x"]).unwrap();
    assert!(format!("{program:?}").contains("CommandCall(\"ls\""));
}

#[test]
fn strict_mode_keeps_expressions() {
    let program = parse_with_options("mytool -1", ParserOptions::new(CompatMode::Strict)).unwrap();
    assert!(!format!("{program:?}").contains("CommandCall"));
}

#[test]
fn documented_commands_from_the_brief() {
    assert_command("format +", "format", &["+"]);
    assert!(command("format + x").is_none());
    assert_command("format long g", "format", &["longg"]);
    assert_command("format short eng", "format", &["shorteng"]);
    assert_command("hold on", "hold", &["on"]);
    assert_command("clear all", "clear", &["all"]);
    assert_command("clear global", "clear", &["global"]);
    assert_command("clear global x y", "clear", &["global", "x", "y"]);
    assert_command("cd folder", "cd", &["folder"]);
    assert_command("cd ..", "cd", &[".."]);
    assert_command("close all force", "close", &["all", "force"]);
}
