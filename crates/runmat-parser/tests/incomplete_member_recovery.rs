//! Editor recovery for a member access whose name is still being typed.

use runmat_parser::{
    parse_recovering_incomplete_members, parse_with_options, CompatMode, ParserOptions,
};

fn recover(source: &str) -> runmat_parser::RecoveredProgram {
    parse_recovering_incomplete_members(source, ParserOptions::new(CompatMode::Matlab).into())
        .expect("editor recovery accepts the incomplete member access")
}

#[test]
fn trailing_dot_parses_as_its_receiver_and_reports_the_dot() {
    let source = "plots = 1;\nplots.\ny = 2;\n";
    let recovered = recover(source);
    assert_eq!(recovered.program.body.len(), 3);
    assert_eq!(recovered.incomplete_member_dots.len(), 1);
    let dot = recovered.incomplete_member_dots[0];
    assert_eq!(&source[dot.start..dot.end], ".");
    assert_eq!(dot.start, source.find("plots.").unwrap() + "plots".len());
}

#[test]
fn trailing_dot_recovers_before_eof_separators_and_closers() {
    for source in [
        "s.a = 1;\ns.",
        "s.a = 1;\ns.;\n",
        "s.a = 1;\nx = s.a.\n",
        "s.a = 1;\nc = {s.};\n",
        "s.a = 1;\ndisp(s.)\n",
        "s.a = 1;\ndisp(s.);\n",
        "s.a = 1;\nfprintf('%d\\n', s.)\n",
    ] {
        assert_eq!(recover(source).incomplete_member_dots.len(), 1, "{source}");
    }
}

#[test]
fn a_call_argument_reports_its_dot_once() {
    // `disp(s.)` is first tried as an assignment target and then parsed as a
    // call; the abandoned attempt must not leave a second copy of the dot.
    let source = "s.a = 1;\ndisp(s.)\ny = 2;\n";
    let recovered = recover(source);
    assert_eq!(recovered.program.body.len(), 3);
    assert_eq!(recovered.incomplete_member_dots.len(), 1);
    let dot = recovered.incomplete_member_dots[0];
    assert_eq!(dot.start, source.find("s.)").unwrap() + 1);
}

#[test]
fn compilers_still_reject_the_incomplete_member_access() {
    assert!(parse_with_options("s.a = 1;\ns.\n", ParserOptions::default()).is_err());
}

#[test]
fn other_syntax_errors_are_not_recovered() {
    assert!(parse_recovering_incomplete_members(
        "s.\nx = (1 + \n",
        ParserOptions::default().into()
    )
    .is_err());
    assert!(parse_recovering_incomplete_members("s.+\n", ParserOptions::default().into()).is_err());
}

#[test]
fn complete_member_access_and_operators_are_unchanged() {
    let recovered = recover("s.a = 1;\ny = s.a .* 2;\nz = s.a.';\nw = s.a.^2;\n");
    assert!(recovered.incomplete_member_dots.is_empty());
}
