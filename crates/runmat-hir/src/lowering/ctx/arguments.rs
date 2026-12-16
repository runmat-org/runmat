//! Lower declarations that execute user expressions into the owning function.
//! The ordinary fixed-input ABI continues to handle literal-only contracts.
use super::{HirError, LoweringCtx, Span};
use runmat_parser::{
    BinOp as Op, Expr as E, FunctionArgDim, FunctionArgValidationDecl as Decl,
    FunctionArgumentsBlockKind as Kind, FunctionInputDeclaration as Input,
    FunctionInputDeclarations as Inputs, LValue, Stmt as S, UnOp,
};
use std::collections::HashSet;

#[derive(Default)]
pub(super) struct Plan {
    pub inputs: Inputs,
    pub entry: Vec<S>,
    pub exit: Vec<S>,
}

// Construct nodes directly so declaration expressions keep their source spans,
// lexical bindings and normal dispatch (including local validator functions).
#[derive(Clone, Copy)]
struct Nodes(Span);
impl Nodes {
    fn id(self, name: &str) -> E {
        E::Ident(name.into(), self.0)
    }
    fn num(self, n: usize) -> E {
        E::Number(n.to_string(), self.0)
    }
    fn text(self, name: &str) -> E {
        E::String(format!("'{name}'"), self.0)
    }
    fn call(self, name: &str, args: Vec<E>) -> E {
        E::FuncCall(name.into(), args, self.0)
    }
    fn op(self, a: E, op: Op, b: E) -> E {
        E::Binary(Box::new(a), op, Box::new(b), self.0)
    }
    fn neg(self, v: E) -> E {
        E::Unary(UnOp::Not, Box::new(v), self.0)
    }
    fn assign(self, name: &str, value: E) -> S {
        S::Assign(name.into(), value, true, self.0)
    }
    fn when(self, cond: E, then_body: Vec<S>) -> S {
        S::If {
            cond,
            then_body,
            elseif_blocks: vec![],
            else_body: None,
            span: self.0,
        }
    }
    fn fail(self, id: &str, message: &str) -> S {
        S::ExprStmt(
            self.call("error", vec![self.text(id), self.text(message)]),
            true,
            self.0,
        )
    }
    fn cell(self, i: E) -> E {
        E::IndexCell(Box::new(self.id("varargin")), vec![i], self.0)
    }

    fn checks(self, d: &Decl, value: E, output: bool) -> Vec<S> {
        let mut checks = Vec::new();
        if let Some(class) = &d.class_name {
            let is_class = self.call("isa", vec![value.clone(), self.text(class)]);
            let bad = self.fail(
                if output {
                    "RunMat:OutputValidationClass"
                } else {
                    "RunMat:ArgumentValidationClass"
                },
                "Argument class does not match declaration",
            );
            checks.push(self.when(self.neg(is_class), vec![bad]));
        }
        if let Some(size) = &d.size {
            let dims = [&size.rows, &size.cols].into_iter().chain(&size.trailing);
            let mut invalid = self.op(
                self.call("ndims", vec![value.clone()]),
                Op::Greater,
                self.num(2 + size.trailing.len()),
            );
            for (axis, dim) in dims.enumerate() {
                if let FunctionArgDim::Exact(n) = dim {
                    let actual = self.call("size", vec![value.clone(), self.num(axis + 1)]);
                    invalid = self.op(
                        invalid,
                        Op::OrOr,
                        self.op(actual, Op::NotEqual, self.num(*n)),
                    );
                }
            }
            let bad = self.fail(
                if output {
                    "RunMat:OutputValidationSize"
                } else {
                    "RunMat:ArgumentValidationSize"
                },
                "Argument dimensions do not match declaration",
            );
            checks.push(self.when(invalid, vec![bad]));
        }
        for validator in &d.validators {
            let mut args = validator.args.clone();
            if !args
                .iter()
                .any(|arg| matches!(arg,E::Ident(name,_) if name==&d.name))
            {
                args.insert(0, value.clone());
            }
            checks.push(S::ExprStmt(self.call(&validator.name, args), true, self.0));
        }
        checks
    }
}

pub(super) fn plan(inputs: &Inputs, outputs: &[String], span: Span) -> Result<Plan, HirError> {
    let mut plan = Plan {
        inputs: inputs.clone(),
        ..Plan::default()
    };
    let mut options = Vec::new();
    let mut repeating = Vec::new();
    let mut names = HashSet::new();
    let mut seen = HashSet::new();
    let mut fixed = Vec::new();
    let mut error = None;
    for block in &mut plan.inputs.argument_blocks {
        block.declarations.retain(|arg| {
            let Some(d) = arg.validation() else {
                return true;
            };
            let n = Nodes(arg.span());
            if d.has_unsupported_trailing || matches!(block.kind, Kind::Unsupported(_)) {
                return true;
            }
            if !seen.insert((block.kind == Kind::Output, d.name.clone())) {
                error = Some(
                    HirError::new(format!("duplicate declaration '{}'", d.name))
                        .with_identifier(super::IDENT_FUNCTION_ARGUMENT_VALIDATION_DUPLICATE)
                        .with_span(n.0),
                );
                return true;
            }
            if block.kind == Kind::Output {
                if !outputs.contains(&d.name) || d.default_value.is_some() {
                    error = Some(
                        HirError::new(
                            "output declaration must name a function result without a default",
                        )
                        .with_span(n.0),
                    );
                }
                plan.exit.extend(n.checks(d, n.id(&d.name), true));
                return false;
            }
            let (name, field) = d
                .name
                .split_once('.')
                .map_or((d.name.as_str(), None), |(name, field)| (name, Some(field)));
            let Some(index) = inputs.signature.iter().position(|p| p.name() == Some(name)) else {
                return true;
            };
            if block.kind == Kind::Repeating {
                names.insert(name.to_owned());
                repeating.push((n, d.clone()));
                return false;
            }
            if let Some(field) = field {
                names.insert(name.to_owned());
                options.push((n, name.to_owned(), field.to_owned(), d.clone()));
                return false;
            }
            let computed = d
                .default_value
                .as_ref()
                .is_some_and(|v| LoweringCtx::lower_function_argument_default(v, n.0).is_err());
            let custom = d
                .validators
                .iter()
                .any(|v| !LoweringCtx::is_builtin_function_argument_validator(&v.name));
            let convert = d.class_name.as_deref() == Some("string");
            if computed
                || custom
                || convert
                || d.size.as_ref().is_some_and(|s| !s.trailing.is_empty())
            {
                if let Some(default) = &d.default_value {
                    fixed.push(n.when(
                        n.op(n.id("nargin"), Op::Less, n.num(index + 1)),
                        vec![n.assign(name, default.clone())],
                    ));
                }
                if convert {
                    fixed.push(n.assign(name, n.call("string", vec![n.id(name)])));
                    // [] converts to a 0-by-0 string array. A declared vector
                    // gives it an orientation before size checks and validators.
                    if let Some(shape) = d.size.as_ref().filter(|s| s.trailing.is_empty()) {
                        let orientation = match (&shape.rows, &shape.cols) {
                            (FunctionArgDim::Exact(1), FunctionArgDim::Any) => Some((1, 0)),
                            (FunctionArgDim::Any, FunctionArgDim::Exact(1)) => Some((0, 1)),
                            _ => None,
                        };
                        if let Some((rows, cols)) = orientation {
                            let dims = n.call("size", vec![n.id(name)]);
                            let empty = E::Tensor(vec![vec![n.num(0), n.num(0)]], n.0);
                            fixed.push(n.when(
                                n.call("isequal", vec![dims, empty]),
                                vec![n.assign(
                                    name,
                                    n.call("reshape", vec![n.id(name), n.num(rows), n.num(cols)]),
                                )],
                            ));
                        }
                    }
                }
                fixed.extend(n.checks(d, n.id(name), false));
                return false;
            }
            true
        });
    }
    if let Some(err) = error {
        return Err(err);
    }
    plan.inputs
        .argument_blocks
        .retain(|b| !b.declarations.is_empty() || matches!(b.kind, Kind::Unsupported(_)));
    plan.entry = fixed;
    if names.is_empty() {
        return Ok(plan);
    }
    let at = inputs
        .signature
        .iter()
        .position(|p| p.name().is_some_and(|name| names.contains(name)))
        .unwrap();
    if inputs.signature[at..]
        .iter()
        .any(|p| !p.name().is_some_and(|name| names.contains(name)))
    {
        return Err(HirError::new(
            "repeating and named declarations must follow positional inputs",
        )
        .with_span(span));
    }
    plan.inputs.signature.truncate(at);
    plan.inputs.signature.push(Input::Named {
        name: "varargin".into(),
        span,
    });
    let n = Nodes(span);
    let tail = n.id("varargin");
    let count = n.call("numel", vec![tail.clone()]);
    let cursor = "__runmat$option_cursor";
    let pos = n.id(cursor);
    let mut supplied = count.clone();
    if !options.is_empty() {
        let mut roots = HashSet::new();
        for (node, group, _, _) in &options {
            if roots.insert(group) {
                plan.entry
                    .push(node.assign(group, node.call("struct", vec![])));
            }
        }
        plan.entry.push(n.assign(cursor, n.num(1)));
        if !repeating.is_empty() {
            let is_text = n.op(
                n.call("ischar", vec![n.cell(pos.clone())]),
                Op::OrOr,
                n.call("isstring", vec![n.cell(pos.clone())]),
            );
            plan.entry.push(S::While {
                cond: n.op(
                    n.op(pos.clone(), Op::LessEqual, count.clone()),
                    Op::AndAnd,
                    n.neg(is_text),
                ),
                body: vec![n.assign(cursor, n.op(pos.clone(), Op::Add, n.num(repeating.len())))],
                span,
            });
        }
        let last = "__runmat$positional_count";
        plan.entry
            .push(n.assign(last, n.op(pos.clone(), Op::Sub, n.num(1))));
        supplied = n.id(last);
        let mut choose = vec![n.fail("RunMat:UnknownOption", "Unknown named argument")];
        for (node, group, field, _) in options.iter().rev() {
            let store = S::AssignLValue(
                LValue::Member(Box::new(node.id(group)), field.clone()),
                n.cell(n.op(pos.clone(), Op::Add, n.num(1))),
                true,
                node.0,
            );
            choose = vec![S::If {
                cond: n.call("strcmpi", vec![n.cell(pos.clone()), node.text(field)]),
                then_body: vec![store],
                elseif_blocks: vec![],
                else_body: Some(choose),
                span: node.0,
            }];
        }
        let mut body = vec![n.when(
            n.op(pos.clone(), Op::Equal, count.clone()),
            vec![n.fail(
                "RunMat:MissingOptionValue",
                "Named argument requires a value",
            )],
        )];
        body.extend(choose);
        body.push(n.assign(cursor, n.op(pos.clone(), Op::Add, n.num(2))));
        plan.entry.push(S::While {
            cond: n.op(pos, Op::LessEqual, count),
            body,
            span,
        });
        for (node, group, field, d) in options {
            let present = node.call("isfield", vec![node.id(&group), node.text(&field)]);
            let mut checks = node.checks(
                &d,
                E::Member(Box::new(node.id(&group)), field.clone(), node.0),
                false,
            );
            if let Some(default) = d.default_value {
                let store = S::AssignLValue(
                    LValue::Member(Box::new(node.id(&group)), field),
                    default,
                    true,
                    node.0,
                );
                plan.entry.push(node.when(node.neg(present), vec![store]));
                plan.entry.append(&mut checks);
            } else if !checks.is_empty() {
                plan.entry.push(node.when(present, checks));
            }
        }
    }
    let width = repeating.len();
    if width > 1 {
        let remainder = n.call("mod", vec![supplied.clone(), n.num(width)]);
        plan.entry.push(n.when(
            n.op(remainder, Op::NotEqual, n.num(0)),
            vec![n.fail(
                "RunMat:NotEnoughInputs",
                "Incomplete repeating argument group",
            )],
        ));
    }
    for (index, (node, d)) in repeating.into_iter().enumerate() {
        let range = E::Range(
            Box::new(n.num(index + 1)),
            Some(Box::new(n.num(width))),
            Box::new(supplied.clone()),
            span,
        );
        let iter = "__runmat$group_index";
        let checks = node.checks(&d, node.cell(n.id(iter)), false);
        if !checks.is_empty() {
            plan.entry.push(S::For {
                var: iter.into(),
                expr: range.clone(),
                body: checks,
                span: node.0,
            });
        }
        plan.entry.push(node.assign(
            &d.name,
            E::Index(Box::new(tail.clone()), vec![range], node.0),
        ));
    }
    Ok(plan)
}

#[derive(Default)]
pub(super) struct PropertySetters {
    pub implicit: Vec<runmat_parser::ClassMember>,
    pub prologues: std::collections::HashMap<String, Vec<S>>,
}

/// Run property checks inside the setter, before an authored setter can
/// mutate its receiver. An implicit setter writes through the same backing
/// slot as an explicit one, so failed validation never publishes a value.
pub(super) fn property_setters(
    members: &[runmat_parser::ClassMember],
    handle: bool,
) -> Result<PropertySetters, HirError> {
    use runmat_parser::{Attr, ClassMember};
    let properties = members
        .iter()
        .filter_map(|member| match member {
            ClassMember::Properties { names, .. } => Some(names),
            _ => None,
        })
        .flatten()
        .filter_map(|property| Some((property, property.validation.as_ref()?)));
    let mut updated = PropertySetters::default();
    for (property, declaration) in properties {
        let span = property.span;
        let n = Nodes(span);
        let setter = format!("set.{}", property.name);
        let existing = members.iter().find_map(|member| {
            let ClassMember::Methods { body, .. } = member else {
                return None;
            };
            body.iter()
                .find(|stmt| matches!(stmt, S::Function {name, ..} if name == &setter))
        });
        let input = if let Some(S::Function { inputs, .. }) = existing {
            inputs
                .signature
                .get(1)
                .and_then(Input::name)
                .ok_or_else(|| {
                    HirError::new("a validated property setter needs a named value input")
                        .with_span(span)
                })?
                .to_owned()
        } else {
            "value".to_owned()
        };
        let input = input.as_str();
        let mut checks = Vec::new();
        if let Some(class) = declaration.class_name.as_deref() {
            let value = n.id(input);
            checks.push(n.when(
                n.neg(n.call("isa", vec![value.clone(), n.text(class)])),
                vec![n.assign(input, n.call(class, vec![value]))],
            ));
        }
        checks.extend(n.checks(declaration, n.id(input), false));
        if existing.is_some() {
            updated.prologues.insert(setter, checks);
        } else {
            checks.push(S::AssignLValue(
                LValue::Member(Box::new(n.id("obj")), property.name.clone()),
                n.id(input),
                true,
                span,
            ));
            updated.implicit.push(ClassMember::Methods {
                attributes: vec![Attr {
                    name: "Hidden".into(),
                    value: None,
                    span,
                }],
                body: vec![S::Function {
                    name: setter,
                    inputs: Inputs {
                        signature: ["obj", input]
                            .into_iter()
                            .map(|name| Input::Named {
                                name: name.into(),
                                span,
                            })
                            .collect(),
                        argument_blocks: vec![],
                    },
                    outputs: if handle { vec![] } else { vec!["obj".into()] },
                    body: checks,
                    isolated: false,
                    is_async: false,
                    span,
                }],
                span,
            });
        }
    }
    Ok(updated)
}
