//! Variables that grow inside `for` and `while` loops (Code Analyzer check
//! `AGROW`). An assignment grows its variable on every iteration when it
//! appends past the end (`x(end+1) = v`, `x{end+1} = v`), concatenates the
//! variable with new values (`x = [x v]`), or assigns an indexed element of
//! a variable that the enclosing body never assigned as a whole before the
//! loop (`x(k) = v` with no `x = zeros(...)` first). An assignment of an
//! empty `[]` or `{}` does not count as preallocation. Function inputs,
//! global and persistent names count as preallocated. In a `parfor` body,
//! and in loops nested in one, appending past the end and concatenation are
//! growth, as in any loop. Indexed assignment of a variable that was not
//! preallocated is not: `parfor` slices that output across iterations.
use runmat_parser::{ClassMember, Expr, LValue, MultiAssignTarget, Program, Span, Stmt};
use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopGrowth {
    pub name: String,
    /// The variable name at the growing assignment.
    pub span: Span,
}

pub(crate) fn growing_assignments(program: &Program) -> Vec<LoopGrowth> {
    let mut found = Vec::new();
    body(&program.body, HashSet::new(), &mut found);
    found.sort_by_key(|growth| growth.span.start);
    found
}

fn body(statements: &[Stmt], mut preallocated: HashSet<String>, found: &mut Vec<LoopGrowth>) {
    block(statements, Loops::default(), &mut preallocated, found);
}

/// The loops that enclose a statement.
#[derive(Clone, Copy, Default)]
struct Loops {
    depth: usize,
    /// Inside a `parfor` body, where indexed outputs are sliced.
    parfor: bool,
}

impl Loops {
    fn inside(self) -> bool {
        self.depth > 0
    }
    fn enter(self, parfor: bool) -> Self {
        Self {
            depth: self.depth + 1,
            parfor: self.parfor || parfor,
        }
    }
}

fn block(
    statements: &[Stmt],
    loops: Loops,
    preallocated: &mut HashSet<String>,
    found: &mut Vec<LoopGrowth>,
) {
    for statement in statements {
        match statement {
            Stmt::Assign(name, value, _, span) => {
                if loops.inside() {
                    if concatenates(value, name) {
                        found.push(LoopGrowth {
                            name: name.clone(),
                            span: name_span(*span, name),
                        });
                    }
                } else if is_empty(value) {
                    preallocated.remove(name);
                } else {
                    preallocated.insert(name.clone());
                }
            }
            Stmt::AssignLValue(target, ..) => {
                if loops.inside() {
                    if let Some(growth) = indexed_growth(target, preallocated, loops.parfor) {
                        found.push(growth);
                    }
                }
            }
            Stmt::MultiAssign(targets, ..) => {
                for target in targets {
                    match target {
                        MultiAssignTarget::LValue(LValue::Var(name)) => {
                            if !loops.inside() {
                                preallocated.insert(name.clone());
                            }
                        }
                        MultiAssignTarget::LValue(target) if loops.inside() => {
                            if let Some(growth) = indexed_growth(target, preallocated, loops.parfor)
                            {
                                found.push(growth);
                            }
                        }
                        _ => {}
                    }
                }
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => {
                block(body, loops.enter(false), preallocated, found);
            }
            Stmt::ParFor { body, .. } => {
                block(body, loops.enter(true), preallocated, found);
            }
            Stmt::If {
                then_body,
                elseif_blocks,
                else_body,
                ..
            } => {
                block(then_body, loops, preallocated, found);
                for (_, branch) in elseif_blocks {
                    block(branch, loops, preallocated, found);
                }
                if let Some(branch) = else_body {
                    block(branch, loops, preallocated, found);
                }
            }
            Stmt::Switch {
                cases, otherwise, ..
            } => {
                for (_, branch) in cases {
                    block(branch, loops, preallocated, found);
                }
                if let Some(branch) = otherwise {
                    block(branch, loops, preallocated, found);
                }
            }
            Stmt::TryCatch {
                try_body,
                catch_body,
                ..
            } => {
                block(try_body, loops, preallocated, found);
                block(catch_body, loops, preallocated, found);
            }
            Stmt::Global(names, _) | Stmt::Persistent(names, _) => {
                preallocated.extend(names.iter().cloned());
            }
            Stmt::Function {
                inputs, body: own, ..
            } => {
                let names = inputs
                    .signature
                    .iter()
                    .filter_map(|input| input.name())
                    .map(str::to_owned)
                    .collect();
                body(own, names, found);
            }
            Stmt::ClassDef { members, .. } => {
                for member in members {
                    if let ClassMember::Methods { body: methods, .. } = member {
                        body(methods, HashSet::new(), found);
                    }
                }
            }
            Stmt::Spmd { .. }
            | Stmt::ExprStmt(..)
            | Stmt::Break(_)
            | Stmt::Continue(_)
            | Stmt::Return(_)
            | Stmt::Import { .. }
            | Stmt::ImportFrom { .. } => {}
        }
    }
}

fn indexed_growth(
    target: &LValue,
    preallocated: &HashSet<String>,
    sliced: bool,
) -> Option<LoopGrowth> {
    let (LValue::Index(base, args) | LValue::IndexCell(base, args)) = target else {
        return None;
    };
    let Expr::Ident(name, span) = base.as_ref() else {
        return None;
    };
    let unallocated = !sliced && !preallocated.contains(name);
    (args.iter().any(mentions_end) || unallocated).then(|| LoopGrowth {
        name: name.clone(),
        span: *span,
    })
}

/// `[x v]`, `[x; v]`, `{x{:} v}` style growth: the variable itself is one of
/// the concatenated elements.
fn concatenates(value: &Expr, name: &str) -> bool {
    let (Expr::Tensor(rows, _) | Expr::Cell(rows, _)) = value else {
        return false;
    };
    rows.iter().flatten().any(|element| match element {
        Expr::Ident(element, _) => element == name,
        Expr::IndexCell(base, args, _) => {
            matches!(base.as_ref(), Expr::Ident(element, _) if element == name)
                && matches!(args.as_slice(), [Expr::Colon(_)])
        }
        _ => false,
    })
}

fn is_empty(value: &Expr) -> bool {
    matches!(value, Expr::Tensor(rows, _) | Expr::Cell(rows, _) if rows.iter().all(Vec::is_empty))
}

/// `end` in a subscript of this assignment. An `end` inside a nested
/// subscript (`x(y(end))`) refers to that inner array.
fn mentions_end(expr: &Expr) -> bool {
    match expr {
        Expr::EndKeyword(_) => true,
        Expr::Unary(_, inner, _) => mentions_end(inner),
        Expr::Binary(left, _, right, _) => mentions_end(left) || mentions_end(right),
        Expr::Range(start, step, stop, _) => {
            mentions_end(start) || step.as_deref().is_some_and(mentions_end) || mentions_end(stop)
        }
        Expr::Tensor(rows, _) => rows.iter().flatten().any(mentions_end),
        _ => false,
    }
}

fn name_span(statement: Span, name: &str) -> Span {
    Span {
        start: statement.start,
        end: statement.start + name.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(source: &str) -> Vec<String> {
        let program = runmat_parser::parse(source).expect("parse");
        growing_assignments(&program)
            .into_iter()
            .map(|growth| growth.name)
            .collect()
    }

    #[test]
    fn growth_in_loops_is_found_and_preallocation_is_respected() {
        assert_eq!(names("for i = 1:10\n  x(i) = i;\nend\n"), ["x"]);
        assert_eq!(names("x = [];\nfor i = 1:10\n  x(i) = i;\nend\n"), ["x"]);
        assert!(names("x = zeros(1, 10);\nfor i = 1:10\n  x(i) = i;\nend\n").is_empty());
        assert_eq!(
            names("x = zeros(1, 10);\nk = 0;\nwhile k < 3\n  k = k + 1;\n  x(end+1) = k;\nend\n"),
            ["x"]
        );
        assert_eq!(names("s = '';\nfor i = 1:3\n  s = [s 'a'];\nend\n"), ["s"]);
        assert_eq!(names("c = {};\nfor i = 1:3\n  c{end+1} = i;\nend\n"), ["c"]);
        assert!(names("y = 1:5;\nfor i = 1:3\n  y = y + 1;\nend\n").is_empty());
        assert!(names("x(3) = 1;\nparfor i = 1:3\n  z(i) = i;\nend\n").is_empty());
        assert!(names("function y = f(y)\nfor i = 1:3\n  y(i) = 0;\nend\nend\n").is_empty());
        assert_eq!(
            names("function y = f(n)\nfor i = 1:n\n  y(i) = i;\nend\nend\n"),
            ["y"]
        );
        assert!(names("x = ones(3);\nfor i = 1:3\n  x(i, y(end)) = 0;\nend\n").is_empty());
    }

    #[test]
    fn parfor_concatenation_grows_and_sliced_outputs_do_not() {
        assert_eq!(names("r = [];\nparfor i = 1:4\n  r = [r i];\nend\n"), ["r"]);
        assert_eq!(
            names("c = {};\nparfor i = 1:4\n  c = [c {i}];\nend\n"),
            ["c"]
        );
        assert_eq!(names("parfor i = 1:4\n  v(end+1) = i;\nend\n"), ["v"]);
        assert!(names("parfor i = 1:4\n  z(i) = i;\nend\n").is_empty());
        assert!(
            names("parfor i = 1:4\n  for j = 1:3\n    m(i, j) = i * j;\n  end\nend\n").is_empty()
        );
        assert_eq!(
            names("parfor i = 1:4\n  t = [];\n  for j = 1:3\n    t = [t j];\n  end\nend\n"),
            ["t"]
        );
        assert_eq!(
            names("function y = f(n)\nparfor i = 1:n\n  y = [y i];\nend\nend\n"),
            ["y"]
        );
    }

    #[test]
    fn growth_spans_cover_the_variable_name() {
        let source = "for i = 1:2\n  total = [total i];\n  v(end+1) = i;\nend\n";
        let program = runmat_parser::parse(source).expect("parse");
        let found = growing_assignments(&program);
        let text: Vec<&str> = found
            .iter()
            .map(|growth| &source[growth.span.start..growth.span.end])
            .collect();
        assert_eq!(text, ["total", "v"]);
    }
}
