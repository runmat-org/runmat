use serde::{Deserialize, Serialize};

use crate::{IntegerLiteral, Span};

mod parallel;
pub use parallel::SpmdHeader;

#[derive(Debug, PartialEq, Clone, Serialize, Deserialize)]
pub enum Expr {
    Number(String, Span),
    /// A numeric literal immediately suffixed by i or j; never a name lookup.
    ImaginaryNumber(String, Span),
    IntegerLiteral(IntegerLiteral, Span),
    String(String, Span),
    Ident(String, Span),
    EndKeyword(Span), // 'end' used in indexing contexts
    Unary(UnOp, Box<Expr>, Span),
    Binary(Box<Expr>, BinOp, Box<Expr>, Span),
    Tensor(Vec<Vec<Expr>>, Span),
    Cell(Vec<Vec<Expr>>, Span),
    StructLiteral(Vec<(String, Expr)>, Span),
    ObjectLiteral(String, Vec<(String, Expr)>, Span),
    Index(Box<Expr>, Vec<Expr>, Span),
    IndexCell(Box<Expr>, Vec<Expr>, Span),
    Range(Box<Expr>, Option<Box<Expr>>, Box<Expr>, Span),
    Colon(Span),
    NameValueArg(String, Box<Expr>, Span),
    FuncCall(String, Vec<Expr>, Span),
    SuperConstructorCall {
        current_class: String,
        super_class: String,
        args: Vec<Expr>,
        span: Span,
    },
    SuperMethodCall {
        current_class: String,
        super_class: String,
        method: String,
        args: Vec<Expr>,
        span: Span,
    },
    CommandCall(String, Vec<Expr>, Span),
    Member(Box<Expr>, String, Span),
    // Dynamic field: s.(expr)
    MemberDynamic(Box<Expr>, Box<Expr>, Span),
    DottedInvoke(Box<Expr>, String, Vec<Expr>, Span),
    MethodCall(Box<Expr>, String, Vec<Expr>, Span),
    AnonFunc {
        params: Vec<String>,
        body: Box<Expr>,
        /// Normalized source text (`@(x)x+1`): what func2str and handle
        /// display show. Whitespace between tokens is dropped; inside `[]` or
        /// `{}` a gap between two elements becomes a comma.
        #[serde(default)]
        text: String,
        span: Span,
    },
    FuncHandle(String, Span),
    MetaClass(String, Span),
}

impl Expr {
    pub fn span(&self) -> Span {
        match self {
            Expr::Number(_, span)
            | Expr::ImaginaryNumber(_, span)
            | Expr::IntegerLiteral(_, span)
            | Expr::String(_, span)
            | Expr::Ident(_, span)
            | Expr::EndKeyword(span)
            | Expr::Unary(_, _, span)
            | Expr::Binary(_, _, _, span)
            | Expr::Tensor(_, span)
            | Expr::Cell(_, span)
            | Expr::StructLiteral(_, span)
            | Expr::ObjectLiteral(_, _, span)
            | Expr::Index(_, _, span)
            | Expr::IndexCell(_, _, span)
            | Expr::Range(_, _, _, span)
            | Expr::Colon(span)
            | Expr::NameValueArg(_, _, span)
            | Expr::FuncCall(_, _, span)
            | Expr::SuperConstructorCall { span, .. }
            | Expr::SuperMethodCall { span, .. }
            | Expr::CommandCall(_, _, span)
            | Expr::Member(_, _, span)
            | Expr::MemberDynamic(_, _, span)
            | Expr::DottedInvoke(_, _, _, span)
            | Expr::MethodCall(_, _, _, span)
            | Expr::FuncHandle(_, span)
            | Expr::MetaClass(_, span) => *span,
            Expr::AnonFunc { span, .. } => *span,
        }
    }

    pub fn with_span(self, span: Span) -> Expr {
        match self {
            Expr::Number(value, _) => Expr::Number(value, span),
            Expr::ImaginaryNumber(value, _) => Expr::ImaginaryNumber(value, span),
            Expr::IntegerLiteral(value, _) => Expr::IntegerLiteral(value, span),
            Expr::String(value, _) => Expr::String(value, span),
            Expr::Ident(value, _) => Expr::Ident(value, span),
            Expr::EndKeyword(_) => Expr::EndKeyword(span),
            Expr::Unary(op, expr, _) => Expr::Unary(op, expr, span),
            Expr::Binary(lhs, op, rhs, _) => Expr::Binary(lhs, op, rhs, span),
            Expr::Tensor(rows, _) => Expr::Tensor(rows, span),
            Expr::Cell(rows, _) => Expr::Cell(rows, span),
            Expr::StructLiteral(fields, _) => Expr::StructLiteral(fields, span),
            Expr::ObjectLiteral(class_name, fields, _) => {
                Expr::ObjectLiteral(class_name, fields, span)
            }
            Expr::Index(base, indices, _) => Expr::Index(base, indices, span),
            Expr::IndexCell(base, indices, _) => Expr::IndexCell(base, indices, span),
            Expr::Range(start, step, end, _) => Expr::Range(start, step, end, span),
            Expr::Colon(_) => Expr::Colon(span),
            Expr::NameValueArg(name, value, _) => Expr::NameValueArg(name, value, span),
            Expr::FuncCall(name, args, _) => Expr::FuncCall(name, args, span),
            Expr::SuperConstructorCall {
                current_class,
                super_class,
                args,
                ..
            } => Expr::SuperConstructorCall {
                current_class,
                super_class,
                args,
                span,
            },
            Expr::SuperMethodCall {
                current_class,
                super_class,
                method,
                args,
                ..
            } => Expr::SuperMethodCall {
                current_class,
                super_class,
                method,
                args,
                span,
            },
            Expr::CommandCall(name, args, _) => Expr::CommandCall(name, args, span),
            Expr::Member(base, name, _) => Expr::Member(base, name, span),
            Expr::MemberDynamic(base, name, _) => Expr::MemberDynamic(base, name, span),
            Expr::DottedInvoke(base, name, args, _) => Expr::DottedInvoke(base, name, args, span),
            Expr::MethodCall(base, name, args, _) => Expr::MethodCall(base, name, args, span),
            Expr::AnonFunc {
                params, body, text, ..
            } => Expr::AnonFunc {
                params,
                body,
                text,
                span,
            },
            Expr::FuncHandle(name, _) => Expr::FuncHandle(name, span),
            Expr::MetaClass(name, _) => Expr::MetaClass(name, span),
        }
    }
}

#[derive(Debug, PartialEq, Copy, Clone, Serialize, Deserialize)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    RightDiv,
    Pow,
    LeftDiv,
    Colon,
    // Element-wise operations
    ElemMul,     // .*
    ElemDiv,     // ./
    ElemPow,     // .^
    ElemLeftDiv, // .\
    // Logical operations
    AndAnd, // && (short-circuit)
    OrOr,   // || (short-circuit)
    BitAnd, // &
    BitOr,  // |
    // Comparison operations
    Equal,        // ==
    NotEqual,     // ~=
    Less,         // <
    LessEqual,    // <=
    Greater,      // >
    GreaterEqual, // >=
}

#[derive(Debug, PartialEq, Copy, Clone, Serialize, Deserialize)]
pub enum UnOp {
    Plus,
    Minus,
    Transpose,
    NonConjugateTranspose,
    Not, // ~
}

#[derive(Debug, PartialEq)]
pub enum Stmt {
    ExprStmt(Expr, bool, Span), // Expression and whether it's semicolon-terminated (suppressed)
    Assign(String, Expr, bool, Span), // Variable, Expression, and whether it's semicolon-terminated (suppressed)
    MultiAssign(Vec<MultiAssignTarget>, Expr, bool, Span),
    AssignLValue(LValue, Expr, bool, Span),
    If {
        cond: Expr,
        then_body: Vec<Stmt>,
        elseif_blocks: Vec<(Expr, Vec<Stmt>)>,
        else_body: Option<Vec<Stmt>>,
        span: Span,
    },
    While {
        cond: Expr,
        body: Vec<Stmt>,
        span: Span,
    },
    For {
        var: String,
        expr: Expr,
        body: Vec<Stmt>,
        span: Span,
    },
    ParFor {
        var: String,
        expr: Expr,
        maximum_workers: Option<Expr>,
        body: Vec<Stmt>,
        span: Span,
    },
    Spmd {
        header: SpmdHeader,
        body: Vec<Stmt>,
        span: Span,
    },
    Switch {
        expr: Expr,
        cases: Vec<(Expr, Vec<Stmt>)>,
        otherwise: Option<Vec<Stmt>>,
        span: Span,
    },
    TryCatch {
        try_body: Vec<Stmt>,
        catch_var: Option<String>,
        catch_body: Vec<Stmt>,
        span: Span,
    },
    Global(Vec<String>, Span),
    Persistent(Vec<String>, Span),
    Break(Span),
    Continue(Span),
    Return(Span),
    Function {
        name: String,
        inputs: FunctionInputDeclarations,
        outputs: Vec<String>,
        body: Vec<Stmt>,
        isolated: bool,
        is_async: bool,
        span: Span,
    },
    Import {
        path: Vec<String>,
        wildcard: bool,
        span: Span,
    },
    /// `import * as arm from "arm.part"` or `import { oak, wall_t as t } from "shop.module"`:
    /// names from a RunMat design file or module. The quoted `from` path tells it apart from
    /// MATLAB's `import pkg.fn`.
    ImportFrom {
        /// The path as written, without its quotes.
        from: String,
        from_span: Span,
        names: ImportFromNames,
        span: Span,
    },
    ClassDef {
        attributes: Vec<Attr>,
        name: String,
        super_class: Option<String>,
        direct_superclasses: Option<ClassParentSyntax>,
        members: Vec<ClassMember>,
        span: Span,
    },
}

/// What an `import … from "…"` line brings into the workspace.
#[derive(Debug, PartialEq, Clone)]
pub enum ImportFromNames {
    /// `* as arm`: the whole file under one name.
    Namespace { alias: String, alias_span: Span },
    /// `{ oak, wall_t as t }`.
    Named(Vec<ImportFromName>),
}

/// One name of `import { … } from "…"`.
#[derive(Debug, PartialEq, Clone)]
pub struct ImportFromName {
    /// The name the file exports.
    pub name: String,
    pub name_span: Span,
    /// `as t`: the workspace name, when it differs.
    pub alias: Option<(String, Span)>,
}

impl ImportFromName {
    /// The workspace variable this name binds.
    pub fn local(&self) -> &str {
        self.alias.as_ref().map_or(&self.name, |(alias, _)| alias)
    }
}

impl ImportFromNames {
    /// Each workspace variable the import binds, with its span.
    pub fn locals(&self) -> Vec<(&str, Span)> {
        match self {
            ImportFromNames::Namespace { alias, alias_span } => vec![(alias.as_str(), *alias_span)],
            ImportFromNames::Named(names) => names
                .iter()
                .map(|n| match &n.alias {
                    Some((alias, span)) => (alias.as_str(), *span),
                    None => (n.name.as_str(), n.name_span),
                })
                .collect(),
        }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct ClassParentSyntax {
    pub names: Vec<String>,
    pub handle_compatible: Option<bool>,
}

#[derive(Debug, PartialEq, Clone)]
pub enum MultiAssignTarget {
    Discard,
    LValue(LValue),
}

impl Stmt {
    pub fn span(&self) -> Span {
        match self {
            Stmt::ExprStmt(_, _, span)
            | Stmt::Assign(_, _, _, span)
            | Stmt::MultiAssign(_, _, _, span)
            | Stmt::AssignLValue(_, _, _, span)
            | Stmt::Global(_, span)
            | Stmt::Persistent(_, span)
            | Stmt::Break(span)
            | Stmt::Continue(span)
            | Stmt::Return(span) => *span,
            Stmt::If { span, .. }
            | Stmt::While { span, .. }
            | Stmt::For { span, .. }
            | Stmt::ParFor { span, .. }
            | Stmt::Spmd { span, .. }
            | Stmt::Switch { span, .. }
            | Stmt::TryCatch { span, .. }
            | Stmt::Function { span, .. }
            | Stmt::Import { span, .. }
            | Stmt::ImportFrom { span, .. }
            | Stmt::ClassDef { span, .. } => *span,
        }
    }
}

#[derive(Debug, PartialEq, Clone, Serialize, Deserialize)]
pub enum LValue {
    Var(String),
    Member(Box<Expr>, String),
    MemberDynamic(Box<Expr>, Box<Expr>),
    Index(Box<Expr>, Vec<Expr>),
    IndexCell(Box<Expr>, Vec<Expr>),
}

#[derive(Debug, PartialEq, Clone, Serialize, Deserialize)]
pub struct Attr {
    pub name: String,
    pub value: Option<String>,
    pub span: Span,
}

#[derive(Debug, PartialEq, Clone, Serialize, Deserialize)]
pub struct ClassPropertyDecl {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validation: Option<Box<FunctionArgValidationDecl>>,
    pub default: Option<Expr>,
    pub span: Span,
}

#[derive(Debug, PartialEq, Clone, Serialize, Deserialize)]
pub struct ClassNamedDecl {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arguments: Vec<Expr>,
    pub name: String,
    pub span: Span,
}

#[derive(Debug, PartialEq, Clone, Serialize, Deserialize)]
pub enum FunctionArgDim {
    Any,
    Exact(usize),
}

#[derive(Debug, PartialEq, Clone, Serialize, Deserialize)]
pub struct FunctionArgSizeSpec {
    pub rows: FunctionArgDim,
    pub cols: FunctionArgDim,
    #[serde(default)]
    pub trailing: Vec<FunctionArgDim>,
}

#[derive(Debug, PartialEq, Clone, Serialize, Deserialize)]
pub struct FunctionArgValidationDecl {
    pub name: String,
    pub size: Option<FunctionArgSizeSpec>,
    pub class_name: Option<String>,
    pub validators: Vec<FunctionArgValidatorDecl>,
    pub default_value: Option<Expr>,
    pub has_unsupported_trailing: bool,
}

/// Ordered source declarations for a named function and its arguments blocks.
#[derive(Debug, PartialEq, Clone, Default)]
pub struct FunctionInputDeclarations {
    pub signature: Vec<FunctionInputDeclaration>,
    pub argument_blocks: Vec<FunctionArgumentBlock>,
}

impl FunctionInputDeclarations {
    pub fn named_argument_validations(&self) -> impl Iterator<Item = &FunctionArgValidationDecl> {
        self.argument_blocks
            .iter()
            .flat_map(|block| &block.declarations)
            .filter_map(FunctionArgumentDeclaration::validation)
    }
}

/// The source declaration of one input position.
/// An ignored input is a position, never a lexical name.
#[derive(Debug, PartialEq, Clone)]
pub enum FunctionInputDeclaration {
    Named { name: String, span: Span },
    Ignored(Span),
}

impl FunctionInputDeclaration {
    pub fn name(&self) -> Option<&str> {
        match self {
            Self::Named { name, .. } => Some(name),
            Self::Ignored(_) => None,
        }
    }

    pub fn span(&self) -> Span {
        match self {
            Self::Named { span, .. } | Self::Ignored(span) => *span,
        }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub struct FunctionArgumentBlock {
    pub kind: FunctionArgumentsBlockKind,
    pub declarations: Vec<FunctionArgumentDeclaration>,
}

#[derive(Debug, PartialEq, Clone)]
pub enum FunctionArgumentDeclaration {
    Named {
        validation: Box<FunctionArgValidationDecl>,
        span: Span,
    },
    Ignored(Span),
}

impl FunctionArgumentDeclaration {
    pub fn name(&self) -> Option<&str> {
        self.validation().map(|validation| validation.name.as_str())
    }

    pub fn span(&self) -> Span {
        match self {
            Self::Named { span, .. } | Self::Ignored(span) => *span,
        }
    }

    pub fn validation(&self) -> Option<&FunctionArgValidationDecl> {
        match self {
            Self::Named { validation, .. } => Some(validation.as_ref()),
            Self::Ignored(_) => None,
        }
    }
}

#[derive(Debug, PartialEq, Clone, Serialize, Deserialize)]
pub enum FunctionArgumentsBlockKind {
    Input,
    Repeating,
    Output,
    Unsupported(Vec<Attr>),
}

#[derive(Debug, PartialEq, Clone, Serialize, Deserialize)]
pub struct FunctionArgValidatorDecl {
    pub name: String,
    pub args: Vec<Expr>,
}

#[derive(Debug, PartialEq)]
pub enum ClassMember {
    Properties {
        attributes: Vec<Attr>,
        names: Vec<ClassPropertyDecl>,
        span: Span,
    },
    Methods {
        attributes: Vec<Attr>,
        body: Vec<Stmt>,
        span: Span,
    },
    Events {
        attributes: Vec<Attr>,
        names: Vec<ClassNamedDecl>,
        span: Span,
    },
    Enumeration {
        attributes: Vec<Attr>,
        names: Vec<ClassNamedDecl>,
        span: Span,
    },
    Arguments {
        attributes: Vec<Attr>,
        names: Vec<ClassNamedDecl>,
        span: Span,
    },
}

#[derive(Debug, PartialEq)]
pub struct Program {
    pub body: Vec<Stmt>,
    pub sections: Vec<ScriptSection>,
}

#[derive(Debug, PartialEq, Clone, Serialize, Deserialize)]
pub struct ScriptSection {
    pub ordinal: u32,
    pub title: String,
    pub marker_span: Span,
    pub body_span: Span,
}
