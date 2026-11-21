use runmat_parser::Stmt;

mod parse;
use parse::parse;

#[test]
fn varargin_must_be_last_param() {
    let err = parse("function y = f(varargin, x)\nend").unwrap_err();
    assert!(err.message.contains("varargin"));
}

#[test]
fn varargout_must_be_last_output() {
    let err = parse("function [varargout, y] = f(x)\nend").unwrap_err();
    assert!(err.message.contains("varargout"));
}

#[test]
fn simple_varargs_function_parses() {
    let program = parse("function varargout = f(varargin)\nend").unwrap();
    match &program.body[0] {
        Stmt::Function {
            name,
            inputs,
            outputs,
            ..
        } => {
            assert_eq!(name, "f");
            let [input] = inputs.signature.as_slice() else {
                panic!("expected only varargin");
            };
            assert_eq!(input.name(), Some("varargin"));
            assert_eq!(outputs.as_slice(), ["varargout"]);
        }
        _ => panic!("expected function stmt"),
    }
}
