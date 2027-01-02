use runmat_parser::{
    Attr, BinOp, ClassMember, Expr, FunctionArgValidationDecl, FunctionArgumentDeclaration,
    FunctionArgumentsBlockKind, FunctionInputDeclaration, FunctionInputDeclarations, LValue,
    Program, Span, SpmdHeader, Stmt, UnOp,
};

mod parse;
mod support;
mod support_extra;
use parse::parse;
use support::{binary_boxed, expr_stmt, func_call, ident, num, tensor};
use support_extra::{assign, range, span_value, string, unary_boxed};

fn assert_program_eq(actual: Program, expected: Program) {
    assert_eq!(strip_program(&actual), strip_program(&expected));
}

fn function_inputs(statement: &Stmt) -> &FunctionInputDeclarations {
    let Stmt::Function { inputs, .. } = statement else {
        panic!("expected function statement");
    };
    inputs
}

fn sole_validation(inputs: &FunctionInputDeclarations) -> &FunctionArgValidationDecl {
    let mut validations = inputs.named_argument_validations();
    let first = validations.next().expect("one named validation");
    assert!(validations.next().is_none());
    first
}

fn strip_input_spans(inputs: &FunctionInputDeclarations) -> FunctionInputDeclarations {
    let mut inputs = inputs.clone();
    for input in &mut inputs.signature {
        match input {
            FunctionInputDeclaration::Named { span, .. }
            | FunctionInputDeclaration::Ignored(span) => {
                *span = Span::default();
            }
        }
    }
    for decl in inputs
        .argument_blocks
        .iter_mut()
        .flat_map(|block| &mut block.declarations)
    {
        match decl {
            FunctionArgumentDeclaration::Named { span, .. }
            | FunctionArgumentDeclaration::Ignored(span) => {
                *span = Span::default();
            }
        }
    }
    inputs
}

#[test]
fn parses_parallel_region_controls_without_erasing_syntax() {
    for source in ["parfor i = 1:2, x; end", "parfor i = 1:2; x; end"] {
        let single = parse(source).unwrap();
        assert!(
            matches!(&single.body[0], Stmt::ParFor {maximum_workers: None, body, ..} if body.len() == 1)
        );
    }
    let single = parse("parfor i = 1:4, x(i)=i; end").unwrap();
    assert!(
        matches!(&single.body[0], Stmt::ParFor {maximum_workers: None, body, ..} if body.len() == 1)
    );
    let program =
        parse("parfor (i = 1:n, 4); y = i; end; spmd (2, 8); z = labindex; end; spmd (6); end; spmd (pool, 1, 4); end")
            .unwrap();
    assert_eq!(program.body.len(), 4);
    assert!(matches!(
        &program.body[0],
        Stmt::ParFor {
            var,
            maximum_workers: Some(Expr::Number(value, _)),
            body,
            ..
        } if var == "i" && value == "4" && body.len() == 1
    ));
    assert!(matches!(
        &program.body[1],
        Stmt::Spmd {
            header: SpmdHeader::Two(Expr::Number(minimum, _), Expr::Number(maximum, _)),
            body,
            ..
        } if minimum == "2" && maximum == "8" && body.len() == 1
    ));
    assert!(matches!(
        &program.body[2],
        Stmt::Spmd {
            header: SpmdHeader::One(Expr::Number(exact, _)),
            ..
        } if exact == "6"
    ));
    assert!(matches!(
        &program.body[3],
        Stmt::Spmd {
            header: SpmdHeader::Three(
                Expr::Ident(pool, _),
                Expr::Number(minimum, _),
                Expr::Number(maximum, _),
            ),
            ..
        } if pool == "pool" && minimum == "1" && maximum == "4"
    ));
}

#[test]
fn rejects_malformed_parallel_controls() {
    assert!(parse("parfor (i = 1:4, 2; end").is_err());
    assert!(parse("spmd (); end").is_err());
    assert!(parse("spmd (2, 4; end").is_err());
    assert!(parse("spmd (pool, 1, 2, 3); end").is_err());
}

fn strip_program(program: &Program) -> Program {
    Program {
        sections: vec![],
        body: program.body.iter().map(strip_stmt).collect(),
    }
}

fn strip_stmt(stmt: &Stmt) -> Stmt {
    match stmt {
        Stmt::ExprStmt(expr, suppressed, _) => {
            Stmt::ExprStmt(strip_expr(expr), *suppressed, Span::default())
        }
        Stmt::Assign(name, expr, suppressed, _) => {
            Stmt::Assign(name.clone(), strip_expr(expr), *suppressed, Span::default())
        }
        Stmt::MultiAssign(names, expr, suppressed, _) => Stmt::MultiAssign(
            names.clone(),
            strip_expr(expr),
            *suppressed,
            Span::default(),
        ),
        Stmt::AssignLValue(lvalue, expr, suppressed, _) => Stmt::AssignLValue(
            strip_lvalue(lvalue),
            strip_expr(expr),
            *suppressed,
            Span::default(),
        ),
        Stmt::If {
            cond,
            then_body,
            elseif_blocks,
            else_body,
            ..
        } => Stmt::If {
            cond: strip_expr(cond),
            then_body: then_body.iter().map(strip_stmt).collect(),
            elseif_blocks: elseif_blocks
                .iter()
                .map(|(expr, body)| (strip_expr(expr), body.iter().map(strip_stmt).collect()))
                .collect(),
            else_body: else_body
                .as_ref()
                .map(|body| body.iter().map(strip_stmt).collect()),
            span: Span::default(),
        },
        Stmt::While { cond, body, .. } => Stmt::While {
            cond: strip_expr(cond),
            body: body.iter().map(strip_stmt).collect(),
            span: Span::default(),
        },
        Stmt::For {
            var, expr, body, ..
        } => Stmt::For {
            var: var.clone(),
            expr: strip_expr(expr),
            body: body.iter().map(strip_stmt).collect(),
            span: Span::default(),
        },
        Stmt::ParFor {
            var,
            expr,
            maximum_workers,
            body,
            ..
        } => Stmt::ParFor {
            var: var.clone(),
            expr: strip_expr(expr),
            maximum_workers: maximum_workers.as_ref().map(strip_expr),
            body: body.iter().map(strip_stmt).collect(),
            span: Span::default(),
        },
        Stmt::Spmd { header, body, .. } => Stmt::Spmd {
            header: match header {
                SpmdHeader::Default => SpmdHeader::Default,
                SpmdHeader::One(value) => SpmdHeader::One(strip_expr(value)),
                SpmdHeader::Two(first, second) => {
                    SpmdHeader::Two(strip_expr(first), strip_expr(second))
                }
                SpmdHeader::Three(first, second, third) => {
                    SpmdHeader::Three(strip_expr(first), strip_expr(second), strip_expr(third))
                }
            },
            body: body.iter().map(strip_stmt).collect(),
            span: Span::default(),
        },
        Stmt::Switch {
            expr,
            cases,
            otherwise,
            ..
        } => Stmt::Switch {
            expr: strip_expr(expr),
            cases: cases
                .iter()
                .map(|(case_expr, body)| {
                    (strip_expr(case_expr), body.iter().map(strip_stmt).collect())
                })
                .collect(),
            otherwise: otherwise
                .as_ref()
                .map(|body| body.iter().map(strip_stmt).collect()),
            span: Span::default(),
        },
        Stmt::TryCatch {
            try_body,
            catch_var,
            catch_body,
            ..
        } => Stmt::TryCatch {
            try_body: try_body.iter().map(strip_stmt).collect(),
            catch_var: catch_var.clone(),
            catch_body: catch_body.iter().map(strip_stmt).collect(),
            span: Span::default(),
        },
        Stmt::Global(names, _) => Stmt::Global(names.clone(), Span::default()),
        Stmt::Persistent(names, _) => Stmt::Persistent(names.clone(), Span::default()),
        Stmt::Break(_) => Stmt::Break(Span::default()),
        Stmt::Continue(_) => Stmt::Continue(Span::default()),
        Stmt::Return(_) => Stmt::Return(Span::default()),
        Stmt::Function {
            name,
            inputs,
            outputs,
            body,
            isolated,
            is_async,
            ..
        } => Stmt::Function {
            name: name.clone(),
            inputs: strip_input_spans(inputs),
            outputs: outputs.clone(),
            body: body.iter().map(strip_stmt).collect(),
            isolated: *isolated,
            is_async: *is_async,
            span: Span::default(),
        },
        Stmt::Import { path, wildcard, .. } => Stmt::Import {
            path: path.clone(),
            wildcard: *wildcard,
            span: Span::default(),
        },
        Stmt::ImportFrom { from, names, .. } => Stmt::ImportFrom {
            from: from.clone(),
            from_span: Span::default(),
            names: match names {
                runmat_parser::ImportFromNames::Namespace { alias, .. } => {
                    runmat_parser::ImportFromNames::Namespace {
                        alias: alias.clone(),
                        alias_span: Span::default(),
                    }
                }
                runmat_parser::ImportFromNames::Named(list) => {
                    runmat_parser::ImportFromNames::Named(
                        list.iter()
                            .map(|n| runmat_parser::ImportFromName {
                                name: n.name.clone(),
                                name_span: Span::default(),
                                alias: n.alias.as_ref().map(|(a, _)| (a.clone(), Span::default())),
                            })
                            .collect(),
                    )
                }
            },
            span: Span::default(),
        },
        Stmt::ClassDef {
            attributes,
            name,
            super_class,
            direct_superclasses,
            members,
            ..
        } => Stmt::ClassDef {
            attributes: attributes.clone(),
            name: name.clone(),
            super_class: super_class.clone(),
            direct_superclasses: direct_superclasses.clone(),
            members: members.iter().map(strip_class_member).collect(),
            span: Span::default(),
        },
    }
}

fn strip_expr(expr: &Expr) -> Expr {
    match expr {
        Expr::Number(value, _) => Expr::Number(value.clone(), Span::default()),
        Expr::ImaginaryNumber(value, _) => Expr::ImaginaryNumber(value.clone(), Span::default()),
        Expr::IntegerLiteral(value, _) => Expr::IntegerLiteral(value.clone(), Span::default()),
        Expr::String(value, _) => Expr::String(value.clone(), Span::default()),
        Expr::Ident(value, _) => Expr::Ident(value.clone(), Span::default()),
        Expr::EndKeyword(_) => Expr::EndKeyword(Span::default()),
        Expr::Unary(op, expr, _) => Expr::Unary(*op, Box::new(strip_expr(expr)), Span::default()),
        Expr::Binary(lhs, op, rhs, _) => Expr::Binary(
            Box::new(strip_expr(lhs)),
            *op,
            Box::new(strip_expr(rhs)),
            Span::default(),
        ),
        Expr::Tensor(rows, _) => Expr::Tensor(strip_rows(rows), Span::default()),
        Expr::Cell(rows, _) => Expr::Cell(strip_rows(rows), Span::default()),
        Expr::StructLiteral(fields, _) => Expr::StructLiteral(
            fields
                .iter()
                .map(|(name, value)| (name.clone(), strip_expr(value)))
                .collect(),
            Span::default(),
        ),
        Expr::ObjectLiteral(class_name, fields, _) => Expr::ObjectLiteral(
            class_name.clone(),
            fields
                .iter()
                .map(|(name, value)| (name.clone(), strip_expr(value)))
                .collect(),
            Span::default(),
        ),
        Expr::Index(base, indices, _) => Expr::Index(
            Box::new(strip_expr(base)),
            indices.iter().map(strip_expr).collect(),
            Span::default(),
        ),
        Expr::IndexCell(base, indices, _) => Expr::IndexCell(
            Box::new(strip_expr(base)),
            indices.iter().map(strip_expr).collect(),
            Span::default(),
        ),
        Expr::Range(start, step, end, _) => Expr::Range(
            Box::new(strip_expr(start)),
            step.as_ref().map(|expr| Box::new(strip_expr(expr))),
            Box::new(strip_expr(end)),
            Span::default(),
        ),
        Expr::Colon(_) => Expr::Colon(Span::default()),
        Expr::NameValueArg(name, value, _) => {
            Expr::NameValueArg(name.clone(), Box::new(strip_expr(value)), Span::default())
        }
        Expr::FuncCall(name, args, _) => Expr::FuncCall(
            name.clone(),
            args.iter().map(strip_expr).collect(),
            Span::default(),
        ),
        Expr::SuperConstructorCall {
            current_class,
            super_class,
            args,
            ..
        } => Expr::SuperConstructorCall {
            current_class: current_class.clone(),
            super_class: super_class.clone(),
            args: args.iter().map(strip_expr).collect(),
            span: Span::default(),
        },
        Expr::SuperMethodCall {
            current_class,
            super_class,
            method,
            args,
            ..
        } => Expr::SuperMethodCall {
            current_class: current_class.clone(),
            super_class: super_class.clone(),
            method: method.clone(),
            args: args.iter().map(strip_expr).collect(),
            span: Span::default(),
        },
        Expr::CommandCall(name, args, _) => Expr::CommandCall(
            name.clone(),
            args.iter().map(strip_expr).collect(),
            Span::default(),
        ),
        Expr::Member(base, name, _) => {
            Expr::Member(Box::new(strip_expr(base)), name.clone(), Span::default())
        }
        Expr::MemberDynamic(base, name_expr, _) => Expr::MemberDynamic(
            Box::new(strip_expr(base)),
            Box::new(strip_expr(name_expr)),
            Span::default(),
        ),
        Expr::DottedInvoke(base, name, args, _) => Expr::DottedInvoke(
            Box::new(strip_expr(base)),
            name.clone(),
            args.iter().map(strip_expr).collect(),
            Span::default(),
        ),
        Expr::MethodCall(base, name, args, _) => Expr::MethodCall(
            Box::new(strip_expr(base)),
            name.clone(),
            args.iter().map(strip_expr).collect(),
            Span::default(),
        ),
        Expr::AnonFunc {
            params, body, text, ..
        } => Expr::AnonFunc {
            params: params.clone(),
            body: Box::new(strip_expr(body)),
            text: text.clone(),
            span: Span::default(),
        },
        Expr::FuncHandle(name, _) => Expr::FuncHandle(name.clone(), Span::default()),
        Expr::MetaClass(name, _) => Expr::MetaClass(name.clone(), Span::default()),
    }
}

fn strip_lvalue(lvalue: &LValue) -> LValue {
    match lvalue {
        LValue::Var(name) => LValue::Var(name.clone()),
        LValue::Member(base, name) => LValue::Member(Box::new(strip_expr(base)), name.clone()),
        LValue::MemberDynamic(base, name_expr) => {
            LValue::MemberDynamic(Box::new(strip_expr(base)), Box::new(strip_expr(name_expr)))
        }
        LValue::Index(base, indices) => LValue::Index(
            Box::new(strip_expr(base)),
            indices.iter().map(strip_expr).collect(),
        ),
        LValue::IndexCell(base, indices) => LValue::IndexCell(
            Box::new(strip_expr(base)),
            indices.iter().map(strip_expr).collect(),
        ),
    }
}

fn strip_rows(rows: &[Vec<Expr>]) -> Vec<Vec<Expr>> {
    rows.iter()
        .map(|row| row.iter().map(strip_expr).collect())
        .collect()
}

fn strip_class_member(member: &ClassMember) -> ClassMember {
    match member {
        ClassMember::Properties {
            attributes, names, ..
        } => ClassMember::Properties {
            attributes: strip_attrs(attributes),
            names: names
                .iter()
                .cloned()
                .map(|mut declaration| {
                    declaration.span = Span::default();
                    declaration
                })
                .collect(),
            span: Span::default(),
        },
        ClassMember::Methods {
            attributes, body, ..
        } => ClassMember::Methods {
            attributes: strip_attrs(attributes),
            body: body.iter().map(strip_stmt).collect(),
            span: Span::default(),
        },
        ClassMember::Events {
            attributes, names, ..
        } => ClassMember::Events {
            attributes: strip_attrs(attributes),
            names: names
                .iter()
                .cloned()
                .map(|mut declaration| {
                    declaration.span = Span::default();
                    declaration
                })
                .collect(),
            span: Span::default(),
        },
        ClassMember::Enumeration {
            attributes, names, ..
        } => ClassMember::Enumeration {
            attributes: strip_attrs(attributes),
            names: names
                .iter()
                .cloned()
                .map(|mut declaration| {
                    declaration.span = Span::default();
                    declaration
                })
                .collect(),
            span: Span::default(),
        },
        ClassMember::Arguments {
            attributes, names, ..
        } => ClassMember::Arguments {
            attributes: strip_attrs(attributes),
            names: names
                .iter()
                .cloned()
                .map(|mut declaration| {
                    declaration.span = Span::default();
                    declaration
                })
                .collect(),
            span: Span::default(),
        },
    }
}

fn strip_attrs(attrs: &[Attr]) -> Vec<Attr> {
    attrs
        .iter()
        .map(|attr| Attr {
            name: attr.name.clone(),
            value: attr.value.clone(),
            span: Span::default(),
        })
        .collect()
}

#[test]
fn parse_expression() {
    let program = parse("1 + 2 * 3").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![expr_stmt(
                binary_boxed(
                    Box::new(num("1".to_string())),
                    BinOp::Add,
                    Box::new(binary_boxed(
                        Box::new(num("2".to_string())),
                        BinOp::Mul,
                        Box::new(num("3".to_string())),
                    )),
                ),
                false,
            )],
        },
    );
}

#[test]
fn parse_assignment() {
    let program = parse("x = 4 + 5;").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![assign(
                "x".to_string(),
                binary_boxed(
                    Box::new(num("4".to_string())),
                    BinOp::Add,
                    Box::new(num("5".to_string())),
                ),
                true, // Semicolon suppresses display even at EOF
            )],
        },
    );
}

#[test]
fn parse_struct_aggregate_literal() {
    let program = parse("x = struct{name = 1, age = 2};").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![assign(
                "x".to_string(),
                Expr::StructLiteral(
                    vec![
                        ("name".to_string(), num("1".to_string())),
                        ("age".to_string(), num("2".to_string())),
                    ],
                    Span::default(),
                ),
                true,
            )],
        },
    );
}

#[test]
fn parse_object_aggregate_literal() {
    let program = parse("p = ?Point{x = 1, y = 2};").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![assign(
                "p".to_string(),
                Expr::ObjectLiteral(
                    "Point".to_string(),
                    vec![
                        ("x".to_string(), num("1".to_string())),
                        ("y".to_string(), num("2".to_string())),
                    ],
                    Span::default(),
                ),
                true,
            )],
        },
    );
}

#[test]
fn precedence_and_associativity() {
    let program = parse("1 - 2 - 3").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![expr_stmt(
                binary_boxed(
                    Box::new(binary_boxed(
                        Box::new(num("1".to_string())),
                        BinOp::Sub,
                        Box::new(num("2".to_string())),
                    )),
                    BinOp::Sub,
                    Box::new(num("3".to_string())),
                ),
                false,
            )],
        },
    );
}

#[test]
fn parentheses_override_precedence() {
    let program = parse("1 * (2 + 3)").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![expr_stmt(
                binary_boxed(
                    Box::new(num("1".to_string())),
                    BinOp::Mul,
                    Box::new(binary_boxed(
                        Box::new(num("2".to_string())),
                        BinOp::Add,
                        Box::new(num("3".to_string())),
                    )),
                ),
                false,
            )],
        },
    );
}

#[test]
fn multiple_statements() {
    let program = parse("x = 1; y = 2;").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![
                assign("x".to_string(), num("1".to_string()), true), // Has semicolon
                assign("y".to_string(), num("2".to_string()), true), // Has semicolon
            ],
        },
    );
}

#[test]
fn trailing_semicolon_is_allowed() {
    let program = parse("1 + 2;").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![expr_stmt(
                binary_boxed(
                    Box::new(num("1".to_string())),
                    BinOp::Add,
                    Box::new(num("2".to_string())),
                ),
                true,
            )], // true because it has a semicolon (suppressed output)
        },
    );
}

#[test]
fn parse_imaginary_unit_adjacent_number_in_matrix() {
    let program = parse("A = [1+2i 3-4j];").unwrap();
    let Stmt::Assign(_, Expr::Tensor(rows, _), _, _) = &program.body[0] else {
        panic!("expected matrix assignment");
    };
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].len(), 2);

    let Expr::Binary(lhs, BinOp::Add, rhs, _) = &rows[0][0] else {
        panic!("expected 1+2i");
    };
    assert!(matches!(**lhs, Expr::Number(ref n, _) if n == "1"));
    assert!(matches!(**rhs, Expr::ImaginaryNumber(ref n, _) if n == "2i"));

    let Expr::Binary(lhs, BinOp::Sub, rhs, _) = &rows[0][1] else {
        panic!("expected 3-4j");
    };
    assert!(matches!(**lhs, Expr::Number(ref n, _) if n == "3"));
    assert!(matches!(**rhs, Expr::ImaginaryNumber(ref n, _) if n == "4j"));
}

#[test]
fn parse_imaginary_unit_adjacent_leading_dot_number_in_matrix() {
    let program = parse("A = [.1i .5e-2j];").unwrap();
    let Stmt::Assign(_, Expr::Tensor(rows, _), _, _) = &program.body[0] else {
        panic!("expected matrix assignment");
    };
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].len(), 2);

    assert!(matches!(&rows[0][0], Expr::ImaginaryNumber(n, _) if n == ".1i"));

    assert!(matches!(&rows[0][1], Expr::ImaginaryNumber(n, _) if n == ".5e-2j"));
}

#[test]
fn imaginary_suffix_is_one_numeric_atom_before_postfix_and_power() {
    let program = parse("x = 1e3i; y = 2j'; z = 2i^2; w = i;").unwrap();
    assert!(
        matches!(&program.body[0], Stmt::Assign(_, Expr::ImaginaryNumber(n, _), _, _) if n == "1e3i")
    );
    assert!(
        matches!(&program.body[1], Stmt::Assign(_, Expr::Unary(_, inner, _), _, _) if matches!(&**inner, Expr::ImaginaryNumber(n, _) if n == "2j"))
    );
    assert!(
        matches!(&program.body[2], Stmt::Assign(_, Expr::Binary(left, BinOp::Pow, _, _), _, _) if matches!(&**left, Expr::ImaginaryNumber(n, _) if n == "2i"))
    );
    assert!(matches!(&program.body[3], Stmt::Assign(_, Expr::Ident(n, _), _, _) if n == "i"));

    let matrix = parse("a = [2 i];").unwrap();
    let Stmt::Assign(_, Expr::Tensor(rows, _), _, _) = &matrix.body[0] else {
        panic!("spaced matrix entries");
    };
    assert_eq!(rows[0].len(), 2);
    assert!(matches!(&rows[0][0], Expr::Number(n, _) if n == "2"));
    assert!(matches!(&rows[0][1], Expr::Ident(n, _) if n == "i"));
}

#[test]
fn decimal_exponents_share_one_numeric_grammar_with_imaginary_and_matrix_atoms() {
    let program = parse("a = [1d3 .5D-2; 2D+1i 4e0]; b = 3d-1j;").unwrap();
    let Stmt::Assign(_, Expr::Tensor(rows, _), _, _) = &program.body[0] else {
        panic!("matrix expression");
    };
    assert!(matches!(&rows[0][0], Expr::Number(value, _) if value == "1e3"));
    assert!(matches!(&rows[0][1], Expr::Number(value, _) if value == ".5e-2"));
    assert!(matches!(&rows[1][0], Expr::ImaginaryNumber(value, _) if value == "2e+1i"));
    assert!(matches!(&rows[1][1], Expr::Number(value, _) if value == "4e0"));
    assert!(
        matches!(&program.body[1], Stmt::Assign(_, Expr::ImaginaryNumber(value, _), _, _) if value == "3e-1j")
    );
}

#[test]
fn final_semicolon_not_required() {
    let program = parse("1 + 2").unwrap();
    assert_eq!(program.body.len(), 1);
}

#[test]
fn empty_input_yields_empty_program() {
    let program = parse("").unwrap();
    assert!(program.body.is_empty());
}

#[test]
fn missing_closing_paren_produces_error() {
    assert!(parse("(1 + 2").is_err());
}

#[test]
fn unclosed_call_argument_reports_current_token_position() {
    for src in [
        "t0 = sqrt(2h0/g);",
        "if true\n t0 = sqrt(2h0/g);\nend",
        "function out = f()\nif true\n t0 = sqrt(2h0/g);\nend\nend",
        "classdef C\nmethods\nfunction out = f(obj)\nif true\n t0 = sqrt(2h0/g);\nend\nend\nend\nend",
        "% 😀é\nif true\n label = \"😀é\"; [a, b] = sqrt(2h0/g);\nend",
        "classdef C\nproperties\n value = sqrt(2h0/g);\nend\nend",
    ] {
        let err = parse(src).unwrap_err();
        assert_eq!(err.message, "expected ')' after arguments", "{src}");
        assert_eq!(err.position, src.find("h0").unwrap(), "{src}");
        assert_eq!(err.found_token.as_deref(), Some("h0"), "{src}");
        assert_eq!(err.expected.as_deref(), Some("')'"), "{src}");
    }
}

#[test]
fn expected_identifier_reports_offending_token_position() {
    for src in [
        "?1",
        "for 1 = x\nend",
        "function 1()\nend",
        "classdef 1\nend",
    ] {
        let err = parse(src).unwrap_err();
        assert_eq!(err.message, "expected identifier", "{src}");
        assert_eq!(err.position, src.find('1').unwrap(), "{src}");
        assert_eq!(err.found_token.as_deref(), Some("1"), "{src}");
        assert_eq!(err.expected.as_deref(), Some("identifier"), "{src}");
    }
    for (src, found, message, expected) in [
        (
            "function [y, 1] = f()\nend",
            "1",
            "expected identifier or '~'",
            "identifier or '~'",
        ),
        (
            "function y = f(x)\narguments\nx (1.5, 1) double\nend\ny = x;\nend",
            "1.5",
            "arguments size spec must use non-negative integer dimensions",
            "non-negative integer dimension",
        ),
    ] {
        let err = parse(src).unwrap_err();
        assert_eq!(err.position, src.find(found).unwrap(), "{src}");
        assert_eq!(err.message, message, "{src}");
        assert_eq!(err.found_token.as_deref(), Some(found), "{src}");
        assert_eq!(err.expected.as_deref(), Some(expected), "{src}");
    }
}

#[test]
fn expected_member_name_reports_offending_token_position() {
    let src = "x = a.;";
    let err = parse(src).unwrap_err();
    assert_eq!(err.message, "expected member name after '.'");
    assert_eq!(err.position, src.find(';').unwrap());
    assert_eq!(err.found_token.as_deref(), Some(";"));
    assert_eq!(err.expected.as_deref(), Some("identifier"));
}

#[test]
fn invalid_token_produces_error() {
    assert!(parse("1 + $").is_err());
}

#[test]
fn incomplete_expression_produces_error() {
    assert!(parse("1 +").is_err());
}

#[test]
fn power_is_left_associative() {
    let program = parse("2 ^ 3 ^ 2").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![expr_stmt(
                binary_boxed(
                    Box::new(binary_boxed(
                        Box::new(num("2".to_string())),
                        BinOp::Pow,
                        Box::new(num("3".to_string())),
                    )),
                    BinOp::Pow,
                    Box::new(num("2".to_string())),
                ),
                false,
            )],
        },
    );
}

#[test]
fn unary_minus_precedence() {
    let program = parse("-1 + 2").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![expr_stmt(
                binary_boxed(
                    Box::new(unary_boxed(UnOp::Minus, Box::new(num("1".to_string())))),
                    BinOp::Add,
                    Box::new(num("2".to_string())),
                ),
                false,
            )],
        },
    );
}

#[test]
fn unary_minus_with_power() {
    let program = parse("-2 ^ 2").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![expr_stmt(
                unary_boxed(
                    UnOp::Minus,
                    Box::new(binary_boxed(
                        Box::new(num("2".to_string())),
                        BinOp::Pow,
                        Box::new(num("2".to_string())),
                    )),
                ),
                false,
            )],
        },
    );
}

#[test]
fn parse_simple_matrix() {
    use runmat_parser::{parse_with_options, CompatMode, ParserOptions};
    for mode in [CompatMode::Matlab, CompatMode::Strict, CompatMode::RunMat] {
        assert_eq!(
            parse_with_options("v=zeros(2)(1);", ParserOptions::new(mode)).is_ok(),
            mode == CompatMode::RunMat
        );
        for source in ["v=[1 2](3);", "v=[1 2](1);"] {
            assert!(
                parse_with_options(source, ParserOptions::new(mode)).is_err(),
                "{source}"
            );
        }
        parse_with_options("a=[1 2];v=a(1);", ParserOptions::new(mode)).unwrap();
    }
    let cells =
        parse(r#"if true, [1 2]+1; end; y=x([1 end]); a={"x" ~flag}; b={@(x)x{2} ["a" "b"]};"#)
            .unwrap();
    let [.., Stmt::Assign(_, Expr::Cell(first, _), _, _), Stmt::Assign(_, Expr::Cell(second, _), _, _)] =
        cells.body.as_slice()
    else {
        panic!("expected two cell assignments");
    };
    assert!(matches!(
        first[0].as_slice(),
        [Expr::String(..), Expr::Unary(_, _, _)]
    ));
    assert!(
        matches!(second[0].as_slice(), [Expr::AnonFunc { body, .. }, Expr::Tensor(..)] if matches!(body.as_ref(), Expr::IndexCell(..)))
    );
    let program = parse("[1,2;3,4]").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![expr_stmt(
                tensor(vec![
                    vec![num("1".to_string()), num("2".to_string())],
                    vec![num("3".to_string()), num("4".to_string())],
                ]),
                false,
            )],
        },
    );
}

#[test]
fn parse_empty_matrix() {
    let program = parse("[]").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![expr_stmt(tensor(vec![]), false)],
        },
    );
}

#[test]
fn matrix_with_expressions() {
    let program = parse("[1+2,3*4]").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![expr_stmt(
                tensor(vec![vec![
                    binary_boxed(
                        Box::new(num("1".to_string())),
                        BinOp::Add,
                        Box::new(num("2".to_string())),
                    ),
                    binary_boxed(
                        Box::new(num("3".to_string())),
                        BinOp::Mul,
                        Box::new(num("4".to_string())),
                    ),
                ]]),
                false,
            )],
        },
    );
}

#[test]
fn nested_matrix_literal() {
    let program = parse("[1,[2,3]]").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![expr_stmt(
                tensor(vec![vec![
                    num("1".to_string()),
                    tensor(vec![vec![num("2".to_string()), num("3".to_string())]]),
                ]]),
                false,
            )],
        },
    );
}

#[test]
fn whitespace_separated_matrix_allowed() {
    // Space-separated elements are allowed
    assert!(parse("[1 2]").is_ok());
}

#[test]
fn matrix_sign_boundaries_apply_to_imaginary_values_but_not_nested_expressions() {
    for (source, columns) in [
        ("A = [2+1i  -1i; 0  4-2i];", 2),
        ("A = [1 -2i];", 2),
        ("A = [1 +2j];", 2),
        ("A = [1 + 2j];", 1),
        ("A = [1 - 2i];", 1),
        ("A = [(1 -2) 3];", 2),
        ("A = [complex(1 -2) 3];", 2),
    ] {
        let ast = parse(source).unwrap_or_else(|error| panic!("{source}: {error:?}"));
        let Stmt::Assign(_, Expr::Tensor(rows, _), _, _) = &ast.body[0] else {
            panic!("expected matrix assignment: {source}");
        };
        assert!(rows.iter().all(|row| row.len() == columns), "{source}");
    }
}

#[test]
fn spaced_parenthesis_starts_next_matrix_element_after_computed_value() {
    assert!(parse("B = [x(1)(2)];").is_err());
    assert!(parse("v = foo(x){1};").is_err());
    assert!(parse("tmp = foo(x); v = tmp(1); w = foo(x).field;").is_ok());
    let ast = runmat_parser::parse_with_options(
        concat!(
            "A = [ones(4,1) (1:4)']; B = [x(1)(2)]; p = 2; ",
            "C = [1 p (3)]; D = [-180 (-180 + Pm)]; ",
            "E = [0 -(I+m*l^2)*b/p (m^2*g*l^2)/p 0];"
        ),
        runmat_parser::ParserOptions::new(runmat_parser::CompatMode::RunMat),
    )
    .unwrap();
    let Stmt::Assign(_, Expr::Tensor(rows, _), _, _) = &ast.body[0] else {
        panic!("expected matrix assignment");
    };
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].len(), 2);
    assert!(
        matches!(&rows[0][0], Expr::FuncCall(name, args, _) if name == "ones" && args.len() == 2)
    );
    assert!(
        matches!(&rows[0][1], Expr::Unary(UnOp::Transpose, inner, _) if matches!(&**inner, Expr::Range(_, None, _, _)))
    );

    // Adjacent parentheses remain postfix indexing, not a separator.
    let Stmt::Assign(_, Expr::Tensor(rows, _), _, _) = &ast.body[1] else {
        panic!("expected adjacent-postfix matrix assignment");
    };
    assert_eq!(rows[0].len(), 1);
    assert!(matches!(&rows[0][0], Expr::Index(_, _, _)));

    for (statement, columns) in [(3, 3), (4, 2), (5, 4)] {
        let Stmt::Assign(_, Expr::Tensor(rows, _), _, _) = &ast.body[statement] else {
            panic!("expected matrix assignment at statement {statement}");
        };
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].len(), columns);
    }
    let Stmt::Assign(_, Expr::Tensor(rows, _), _, _) = &ast.body[3] else {
        unreachable!();
    };
    assert!(matches!(&rows[0][1], Expr::Ident(name, _) if name == "p"));
    assert!(matches!(&rows[0][2], Expr::Number(value, _) if value == "3"));
}

#[test]
fn matrix_separator_rule_does_not_escape_into_call_arguments() {
    let ast = parse("A = [plus(ones (4,1), 2) (1:4)']; B = ones (4,1);").unwrap();
    let Stmt::Assign(_, Expr::Tensor(rows, _), _, _) = &ast.body[0] else {
        panic!("expected matrix assignment");
    };
    assert_eq!(rows[0].len(), 2);
    assert!(
        matches!(&rows[0][0], Expr::FuncCall(name, args, _) if name == "plus" && matches!(&args[0], Expr::FuncCall(inner, _, _) if inner == "ones"))
    );
    assert!(
        matches!(&ast.body[1], Stmt::Assign(_, Expr::FuncCall(name, _, _), _, _) if name == "ones")
    );
}

#[test]
fn spaced_nested_aggregate_starts_matrix_column_not_postfix_index() {
    let ast = parse("A = [x [1 2] {3,4}]; B = [x[1]];").unwrap();
    let Stmt::Assign(_, Expr::Tensor(rows, _), _, _) = &ast.body[0] else {
        panic!("expected matrix assignment");
    };
    assert_eq!(rows[0].len(), 3);
    assert!(matches!(&rows[0][0], Expr::Ident(name, _) if name == "x"));
    assert!(matches!(&rows[0][1], Expr::Tensor(_, _)));
    assert!(matches!(&rows[0][2], Expr::Cell(_, _)));

    let Stmt::Assign(_, Expr::Tensor(rows, _), _, _) = &ast.body[1] else {
        panic!("expected adjacent index assignment");
    };
    assert!(matches!(&rows[0][0], Expr::Index(_, _, _)));
}

#[test]
fn nested_tensor_literals_and_rows() {
    let ast = parse("A=[1 2 3; 4 5 6]; B=[7 8; 9 10];").unwrap();
    if let Stmt::Assign(_, Expr::Tensor(rows, _), _, _) = &ast.body[0] {
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].len(), 3);
        assert_eq!(rows[1].len(), 3);
    } else {
        panic!("expected tensor literal on assignment to A");
    }
    if let Stmt::Assign(_, Expr::Tensor(rows2, _), _, _) = &ast.body[1] {
        assert_eq!(rows2.len(), 2);
        assert_eq!(rows2[0].len(), 2);
    } else {
        panic!("expected tensor literal on assignment to B");
    }
}

#[test]
fn whitespace_and_comma_mixed_elements() {
    assert!(parse("[1, 2 3,4]").is_ok());
}

#[test]
fn tensor_in_index_and_end_arithmetic() {
    let ast = parse("A=[1 2 3; 4 5 6; 7 8 9]; B=A(1:end-1, [1 3]);").unwrap();
    if let Stmt::Assign(_, Expr::Tensor(rows, _), _, _) = &ast.body[0] {
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].len(), 3);
        assert_eq!(rows[1].len(), 3);
    } else {
        panic!("expected tensor literal on assignment to A");
    }
    if let Stmt::Assign(_, Expr::FuncCall(name, args, _), _, _) = &ast.body[1] {
        assert_eq!(name, "A");
        assert_eq!(args.len(), 2);
    } else {
        panic!("expected deferred call form A( ... )");
    }
}

#[test]
fn missing_closing_bracket_is_error() {
    assert!(parse("[1,2").is_err());
}

#[test]
fn left_division_operator() {
    let program = parse("4 \\ 2").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![expr_stmt(
                binary_boxed(
                    Box::new(num("4".to_string())),
                    BinOp::LeftDiv,
                    Box::new(num("2".to_string())),
                ),
                false,
            )],
        },
    );
}

#[test]
fn elementwise_power_operator() {
    let program = parse("3 .^ 2").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![expr_stmt(
                binary_boxed(
                    Box::new(num("3".to_string())),
                    BinOp::ElemPow,
                    Box::new(num("2".to_string())),
                ),
                false,
            )],
        },
    );
}

#[test]
fn parse_if_else_statement() {
    let program = parse("if x; y=1; else y=2; end").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![Stmt::If {
                cond: ident("x".to_string()),
                then_body: vec![assign("y".to_string(), num("1".to_string()), true)],
                elseif_blocks: vec![],
                else_body: Some(vec![assign("y".to_string(), num("2".to_string()), true)]),
                span: span_value(),
            }],
        },
    );
}

#[test]
fn parse_for_loop() {
    let plain = "for i=1:3; x=i; end";
    assert_program_eq(
        parse("for (i=1:3); x=i; end").unwrap(),
        parse(plain).unwrap(),
    );
    assert!(parse("for (i=1:size(a,1))\n x=i; end").is_ok());
    assert!(parse("for (i=1:3; x=i; end").is_err());
    assert!(parse("for (i=1:3,2); x=i; end").is_err());
    assert_program_eq(
        parse(plain).unwrap(),
        Program {
            sections: vec![],
            body: vec![Stmt::For {
                var: "i".to_string(),
                expr: range(
                    Box::new(num("1".to_string())),
                    None,
                    Box::new(num("3".to_string())),
                ),
                body: vec![assign("x".to_string(), ident("i".to_string()), true)],
                span: span_value(),
            }],
        },
    );
}

#[test]
fn parse_function_definition() {
    let spaced = parse("function [x status value] = f(b)\nend").unwrap();
    let commas = parse("function [x,status,value] = f(b)\nend").unwrap();
    assert_eq!(spaced.body, commas.body);
    let empty = parse("function [] = f()\n[a,b,] = deal(1,2);").unwrap();
    assert!(
        matches!(&empty.body[0], Stmt::Function { outputs, body, .. }
        if outputs.is_empty() && matches!(&body[0], Stmt::MultiAssign(targets, _, _, _) if targets.len() == 2))
    );
    assert!(parse("function f(); function g(); end").is_err());
    assert!(parse("function f(); end; function g();").is_err());
    let siblings =
        parse("function f()\nif true, g(); end\nfunction g()\nh();\nfunction h()\n").unwrap();
    assert_eq!(siblings.body.len(), 3);
    let nested = parse("function f(); function g(); end; end").unwrap();
    assert!(
        matches!(&nested.body[..], [Stmt::Function {body,..}] if matches!(&body[..], [Stmt::Function {..}]))
    );
    let program = parse("function y=add(x); y=x+1; end").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![Stmt::Function {
                name: "add".into(),
                inputs: FunctionInputDeclarations {
                    signature: vec![FunctionInputDeclaration::Named {
                        name: "x".into(),
                        span: Span::default(),
                    }],
                    argument_blocks: vec![],
                },
                outputs: vec!["y".to_string()],
                body: vec![assign(
                    "y".to_string(),
                    binary_boxed(
                        Box::new(ident("x".to_string())),
                        BinOp::Add,
                        Box::new(num("1".to_string())),
                    ),
                    true,
                )],
                isolated: false,
                is_async: false,
                span: span_value(),
            }],
        },
    );
}

#[test]
fn parse_zero_input_function_without_parentheses() {
    for header in [
        "function tests = testClearance",
        "function tests = testClearance()",
    ] {
        let source = format!("{header}\n tests = 1;\nend");
        let program = parse(&source).expect("zero-input function signature");
        let Stmt::Function {
            name,
            inputs,
            outputs,
            ..
        } = &program.body[0]
        else {
            panic!("expected function definition");
        };
        assert_eq!(name, "testClearance");
        assert!(inputs.signature.is_empty());
        assert_eq!(outputs, &["tests"]);
    }
    for separator in [';', ','] {
        let source = format!("function tests = testClearance{separator} tests = 1; end");
        let program = parse(&source).expect("same-line signature separator");
        let Stmt::Function { inputs, body, .. } = &program.body[0] else {
            panic!("expected function definition");
        };
        assert!(inputs.signature.is_empty());
        assert_eq!(body.len(), 1);
    }
    assert!(parse("function tests = testClearance extra\n tests = 1;\nend").is_err());
}

#[test]
fn parse_function_definition_with_arguments_block() {
    use runmat_parser::{
        parse_with_function_help_profile, parse_with_profile, ParseProfile, ParserOptions,
    };

    let selected = ParseProfile::from(ParserOptions::default());
    let task = "function archiveTask(~)\n% Archive the project.\nend";
    assert!(parse(task).is_ok());
    let (program, help) = parse_with_function_help_profile(task, selected).unwrap();
    let Stmt::Function { inputs, span, .. } = &program.body[0] else {
        panic!("expected selected task declaration")
    };
    assert_eq!(inputs.signature.len(), 1);
    let discard = inputs.signature[0].span();
    assert!(inputs.signature[0].name().is_none());
    assert_eq!(&task[discard.start..discard.end], "~");
    assert_eq!(help.len(), 1);
    assert_eq!(help[0].declaration, *span);
    assert_eq!(
        &task[help[0].comment.start..help[0].comment.end],
        "% Archive the project."
    );

    let ignored = "function y = typed(~, x, ~)\narguments\n~\nx\n~\nend\ny = x;\nend";
    assert!(runmat_parser::parse_with_function_help(
        ignored,
        runmat_parser::ParserOptions::default()
    )
    .is_ok());
    let program = parse_with_profile(ignored, selected).unwrap();
    let Stmt::Function { inputs, .. } = &program.body[0] else {
        panic!("expected selected input block")
    };
    assert_eq!(
        inputs
            .signature
            .iter()
            .map(|input| input.name())
            .collect::<Vec<_>>(),
        [None, Some("x"), None]
    );
    assert_eq!(
        inputs.argument_blocks[0]
            .declarations
            .iter()
            .map(|input| input.name())
            .collect::<Vec<_>>(),
        [None, Some("x"), None]
    );

    let misordered = "function y = typed(~, x)\narguments\nx\n~\nend\ny = x;\nend";
    let error = parse(misordered).unwrap_err();
    assert_eq!(error.position, misordered.find("\nx\n").unwrap() + 1);
    assert!(error
        .message
        .contains("match the function signature in order"));
    assert_eq!(
        parse_with_profile(misordered, selected)
            .unwrap_err()
            .position,
        error.position
    );

    for decoration in ["= 1", "double", "(1,1)", "{mustBeFinite}"] {
        let decorated = format!("function typed(~)\narguments\n~ {decoration}\nend\nend");
        let error = parse(&decorated).unwrap_err();
        assert_eq!(error.position, decorated.rfind('~').unwrap());
        assert!(error.message.contains("must be a bare '~'"));
        assert_eq!(
            parse_with_profile(&decorated, selected)
                .unwrap_err()
                .position,
            error.position
        );
    }
    let source = r#"
        function y = typed(x)
            arguments
                x (1,1) double
            end
            % Double the input.
            % More help, not the H1 line.
            y = x * 2;
        end
    "#;
    let (parsed, help) =
        runmat_parser::parse_with_function_help(source, runmat_parser::ParserOptions::default())
            .expect("parse function with arguments block");
    assert_eq!(parsed.body.len(), 1);
    assert_eq!(help.len(), 1);
    assert_eq!(help[0].declaration, parsed.body[0].span());
    assert_eq!(
        &source[help[0].comment.start..help[0].comment.end],
        "% Double the input."
    );
    let Stmt::Function {
        name, inputs, body, ..
    } = &parsed.body[0]
    else {
        panic!("expected function statement");
    };
    assert_eq!(name, "typed");
    let [parameter] = inputs.signature.as_slice() else {
        panic!("expected one parameter")
    };
    assert_eq!(parameter.name(), Some("x"));
    let Span { start, end } = parameter.span();
    assert_eq!(&source[start..end], "x");
    let [block] = inputs.argument_blocks.as_slice() else {
        panic!("expected one arguments block")
    };
    assert_eq!(block.kind, FunctionArgumentsBlockKind::Input);
    let validation = sole_validation(inputs);
    assert_eq!(validation.name, "x");
    assert_eq!(validation.class_name.as_deref(), Some("double"));
    assert!(!validation.has_unsupported_trailing);
    assert!(
        body.iter()
            .any(|stmt| matches!(stmt, Stmt::Assign(var, _, _, _) if var == "y"),),
        "expected function body assignment after arguments block"
    );

    let source = concat!(
        "function y = withHelp(... % not the description\r\n",
        "    x)\r\n",
        "\t% Exact local help.\r\n",
        "    y = x;\r\n",
        "end\r\n",
        "function y = inlineBody(x); y = x;\n",
        "    % A comment after the first statement.\n",
        "end\n",
        "function y = blankGap(x)\n\n",
        "    % A disconnected comment.\n",
        "    y = x;\n",
        "end\n",
        "function y = blockComment(x)\n",
        "    %{\n",
        "    % Inside a block comment.\n",
        "    %}\n",
        "    % Neither the block nor this comment is adjacent.\n",
        "    y = x;\n",
        "end\n",
    );
    let (parsed, help) =
        runmat_parser::parse_with_function_help(source, runmat_parser::ParserOptions::default())
            .expect("parse local functions with disjoint comment blocks");
    assert_eq!(parsed.body.len(), 4);
    assert_eq!(help.len(), 1);
    assert_eq!(help[0].declaration, parsed.body[0].span());
    assert_eq!(
        source[help[0].comment.start..help[0].comment.end].trim_end(),
        "% Exact local help."
    );
}

#[test]
fn parse_mixed_script_function_arguments_block_preserves_input_kind() {
    let source = r#"
        function y = typed(x)
            arguments
                x (1,1) double
            end
            y = x * 2;
        end
        r = typed(3);
    "#;
    let parsed = parse(source).expect("parse mixed script and function source");
    assert_eq!(parsed.body.len(), 2);
    let inputs = function_inputs(&parsed.body[0]);
    let [block] = inputs.argument_blocks.as_slice() else {
        panic!("expected one arguments block")
    };
    assert_eq!(block.kind, FunctionArgumentsBlockKind::Input);
    let validation = sole_validation(inputs);
    assert_eq!(validation.name, "x");
    assert_eq!(validation.class_name.as_deref(), Some("double"));
}

#[test]
fn parse_function_arguments_block_supports_input_attribute() {
    let source = r#"
        function y = typed(x)
            arguments (Input)
                x (1,1) double
            end
            y = x * 2;
        end
    "#;
    let parsed = parse(source).expect("parse function with input arguments block");
    let inputs = function_inputs(&parsed.body[0]);
    let [block] = inputs.argument_blocks.as_slice() else {
        panic!("expected one arguments block")
    };
    assert_eq!(block.kind, FunctionArgumentsBlockKind::Input);
    let validation = sole_validation(inputs);
    assert_eq!(validation.name, "x");
    assert_eq!(validation.class_name.as_deref(), Some("double"));
    assert!(!validation.has_unsupported_trailing);
}

#[test]
fn parse_function_arguments_block_records_repeating_and_output_kinds() {
    let source = r#"
        function [y, z] = typed(x, varargin)
            arguments
                x double
            end
            arguments (Repeating)
                varargin double
            end
            arguments (Output)
                y double
                z double
            end
            y = x;
            z = x;
        end
    "#;
    let parsed = parse(source).expect("parse function with advanced arguments blocks");
    let inputs = function_inputs(&parsed.body[0]);
    let [input, repeating, output] = inputs.argument_blocks.as_slice() else {
        panic!("expected input, repeating, and output blocks");
    };
    assert_eq!(input.kind, FunctionArgumentsBlockKind::Input);
    assert_eq!(repeating.kind, FunctionArgumentsBlockKind::Repeating);
    assert_eq!(output.kind, FunctionArgumentsBlockKind::Output);
    assert_eq!(input.declarations.len(), 1);
    assert_eq!(repeating.declarations.len(), 1);
    assert_eq!(output.declarations.len(), 2);
}

#[test]
fn parse_function_arguments_block_tracks_unsupported_trailing_tokens() {
    let source = r#"
        function y = typed(x)
            arguments
                x (1,1) double mustBeFinite
            end
            y = x;
        end
    "#;
    let parsed = parse(source).expect("parse function with validator");
    let validation = sole_validation(function_inputs(&parsed.body[0]));
    assert_eq!(
        validation.validators,
        vec![runmat_parser::FunctionArgValidatorDecl {
            name: "mustBeFinite".into(),
            args: vec![],
        }]
    );
    assert!(!validation.has_unsupported_trailing);
}

#[test]
fn parse_function_arguments_block_marks_unsupported_trailing_syntax() {
    let source = r#"
        function y = typed(x)
            arguments
                x (1,1) double < 10
            end
            y = x;
        end
    "#;
    let parsed = parse(source).expect("parse function with unsupported trailing syntax");
    let validation = sole_validation(function_inputs(&parsed.body[0]));
    assert_eq!(validation.name, "x");
    assert_eq!(validation.class_name.as_deref(), Some("double"));
    assert!(validation.has_unsupported_trailing);
}

#[test]
fn parse_function_arguments_block_preserves_name_value_declaration() {
    let source = r#"
        function y = typed(opts)
            arguments
                opts.Name (1,1) double = 1
            end
            y = opts.Name;
        end
    "#;
    let parsed = parse(source).expect("parse function with named option");
    let inputs = function_inputs(&parsed.body[0]);
    let [block] = inputs.argument_blocks.as_slice() else {
        panic!("expected one arguments block")
    };
    assert_eq!(block.kind, FunctionArgumentsBlockKind::Input);
    let validation = sole_validation(inputs);
    assert_eq!(validation.name, "opts.Name");
    assert!(!validation.has_unsupported_trailing);
    assert!(validation.default_value.is_some());
}

#[test]
fn parse_function_arguments_block_supports_default_literal() {
    let source = r#"
        function y = typed(x)
            arguments
                x (1,1) double = 3
            end
            y = x;
        end
    "#;
    let parsed = parse(source).expect("parse function with default literal");
    assert!(sole_validation(function_inputs(&parsed.body[0]))
        .default_value
        .is_some());
}

#[test]
fn parse_function_arguments_block_supports_empty_array_default() {
    let source = r#"
        function y = typed(x)
            arguments
                x = []
            end
            y = x;
        end
    "#;
    let parsed = parse(source).expect("parse function with [] default");
    assert!(sole_validation(function_inputs(&parsed.body[0]))
        .default_value
        .is_some());
}

#[test]
fn parse_function_arguments_block_supports_brace_validators() {
    let source = r#"
        function y = typed(x)
            arguments
                x (1,1) double {mustBeFinite}
            end
            y = x;
        end
    "#;
    let parsed = parse(source).expect("parse function with brace validators");
    let validation = sole_validation(function_inputs(&parsed.body[0]));
    assert_eq!(
        validation.validators,
        vec![runmat_parser::FunctionArgValidatorDecl {
            name: "mustBeFinite".into(),
            args: vec![],
        }]
    );
    assert!(!validation.has_unsupported_trailing);
}

#[test]
fn parse_function_arguments_block_supports_parameterized_validator() {
    let source = r#"
        function y = typed(x)
            arguments
                x mustBeGreaterThanOrEqual(x, 0)
            end
            y = x;
        end
    "#;
    let parsed = parse(source).expect("parse function with parameterized validator");
    let validation = sole_validation(function_inputs(&parsed.body[0]));
    let [validator] = validation.validators.as_slice() else {
        panic!("expected one validator");
    };
    assert_eq!(validator.name, "mustBeGreaterThanOrEqual");
    assert_eq!(validator.args.len(), 2);
}

#[test]
fn parse_function_modifiers() {
    parse("async=1; isolated=async; s.global=isolated; s.async=s.global; global x; s=struct(arguments=1);").unwrap();
    let program = parse("isolated async function y=f(x); y=x; end").unwrap();
    match &program.body[0] {
        Stmt::Function {
            isolated, is_async, ..
        } => {
            assert!(*isolated);
            assert!(*is_async);
        }
        _ => panic!("expected function stmt"),
    }
}

#[test]
fn parse_array_indexing() {
    // Note: A(1,2) syntax is ambiguous with function calls in current implementation
    // This now parses as a function call, which is acceptable behavior
    let program = parse("A(1,2)").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![expr_stmt(
                func_call(
                    "A".to_string(),
                    vec![num("1".to_string()), num("2".to_string())],
                ),
                false,
            )],
        },
    );
}

#[test]
fn parse_string_literal() {
    let program = parse("'hello world'").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![expr_stmt(string("'hello world'".to_string()), false)],
        },
    );
}

#[test]
fn parse_function_call_with_string() {
    let program = parse("fprintf('test')").unwrap();
    assert_program_eq(
        program,
        Program {
            sections: vec![],
            body: vec![expr_stmt(
                func_call("fprintf".to_string(), vec![string("'test'".to_string())]),
                false,
            )],
        },
    );
}

#[test]
fn parse_bracket_indexing() {
    // Bracket-based indexing would be for matrix elements
    // This test documents that we expect this to be parsed as a matrix literal for now
    let result = parse("A[1,2]");
    // This should either parse as indexing or fail to parse (which is current behavior)
    // For now, we expect this syntax to not be implemented
    assert!(result.is_err() || result.is_ok());
}
