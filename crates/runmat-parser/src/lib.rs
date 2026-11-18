mod ast;
mod error;
pub mod fea;
mod options;
mod parser;
mod span;

pub use ast::{
    Attr, BinOp, ClassMember, ClassNamedDecl, ClassPropertyDecl, Expr, FunctionArgDim,
    FunctionArgSizeSpec, FunctionArgValidationDecl, FunctionArgValidatorDecl,
    FunctionArgumentsBlockKind, LValue, MultiAssignTarget, Program, ScriptSection, SpmdHeader,
    Stmt, UnOp,
};
pub use error::SyntaxError;
pub use options::{CompatMode, ParserOptions};
pub use parser::{parse, parse_with_options, parse_with_options_observing_line_comments};
pub use runmat_types::{IntegerLiteral, IntegerLiteralClass};
pub use span::Span;
