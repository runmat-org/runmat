use crate::{MirClassDefaultLiteral, MirClassPropertyDefault};
use runmat_builtins::BuiltinConstantLiteral;
use runmat_hir::{HirAssembly, HirExpr, HirExprKind};

pub(super) fn project(hir: &HirAssembly) -> Vec<MirClassPropertyDefault> {
    let mut defaults = Vec::new();
    for class in &hir.classes {
        let mut constants = std::collections::HashMap::new();
        let identity =
            runmat_types::ClassIdentity::from_qualified_name(&class.declaration.name).ok();
        for property in &class.declaration.properties {
            if let Some(literal) = class.property_default(&property.name).and_then(|expr| {
                let mut resolved = expr.clone();
                if let Some(class) = identity.as_ref() {
                    resolve_constants(&mut resolved, class.display_name(), &constants);
                }
                project_literal(&resolved)
            }) {
                if property.attributes.is_constant {
                    if let MirClassDefaultLiteral::Num(number) = &literal {
                        constants.insert(property.name.0.clone(), *number);
                    }
                }
                defaults.push(MirClassPropertyDefault {
                    class: class.declaration.id,
                    property: property.name.clone(),
                    literal,
                });
            }
        }
    }
    defaults
        .sort_by(|left, right| (left.class, &left.property).cmp(&(right.class, &right.property)));
    defaults
}

// Only inline references to earlier numeric constants of this class.
fn resolve_constants(
    expr: &mut HirExpr,
    class: &str,
    constants: &std::collections::HashMap<String, f64>,
) {
    match &mut expr.kind {
        HirExprKind::Member { base, member, .. } => {
            let HirExprKind::Call(call) = &base.kind else {
                return;
            };
            if matches!(&call.callee,runmat_hir::HirCallableRef::Builtin(id) if id.0=="classref")
                && matches!(call.args.as_slice(), [name] if matches!(&name.kind,HirExprKind::String(s) if s.0==class))
            {
                if let Some(n) = constants.get(&member.0) {
                    expr.kind = HirExprKind::Number(n.to_string());
                }
            }
        }
        HirExprKind::Unary(_, inner) => resolve_constants(inner, class, constants),
        HirExprKind::Binary(a, _, b) => {
            resolve_constants(a, class, constants);
            resolve_constants(b, class, constants);
        }
        HirExprKind::Call(call) => {
            for arg in &mut call.args {
                resolve_constants(arg, class, constants);
            }
        }
        _ => {}
    }
}

fn project_literal(expr: &HirExpr) -> Option<MirClassDefaultLiteral> {
    fn eval_numeric(expr: &HirExpr) -> Option<f64> {
        match &expr.kind {
            HirExprKind::Constant(name) if name.0 == "pi" => Some(std::f64::consts::PI),
            HirExprKind::Number(text) => text.parse::<f64>().ok().filter(|value| value.is_finite()),
            HirExprKind::Unary(runmat_hir::OperatorKind::UnaryPlus, inner) => eval_numeric(inner),
            HirExprKind::Unary(runmat_hir::OperatorKind::UnaryMinus, inner) => {
                eval_numeric(inner).map(|value| -value)
            }
            HirExprKind::Binary(left, op, right) => {
                let left = eval_numeric(left)?;
                let right = eval_numeric(right)?;
                let value = match op {
                    runmat_hir::OperatorKind::Add => Some(left + right),
                    runmat_hir::OperatorKind::Subtract => Some(left - right),
                    runmat_hir::OperatorKind::MatrixMultiply
                    | runmat_hir::OperatorKind::ElementwiseMultiply => Some(left * right),
                    runmat_hir::OperatorKind::Mrdivide
                    | runmat_hir::OperatorKind::ElementwiseDivide => Some(left / right),
                    runmat_hir::OperatorKind::Mldivide
                    | runmat_hir::OperatorKind::ElementwiseLeftDivide => Some(right / left),
                    runmat_hir::OperatorKind::MatrixPower
                    | runmat_hir::OperatorKind::ElementwisePower
                        if left < 0.0 && right.fract() != 0.0 =>
                    {
                        None
                    }
                    runmat_hir::OperatorKind::MatrixPower
                    | runmat_hir::OperatorKind::ElementwisePower => Some(left.powf(right)),
                    _ => None,
                };
                value.filter(|value| value.is_finite())
            }
            _ => None,
        }
    }

    match &expr.kind {
        HirExprKind::Number(_) => eval_numeric(expr).map(MirClassDefaultLiteral::Num),
        HirExprKind::IntegerLiteral(value) => Some(MirClassDefaultLiteral::Int(value.clone())),
        HirExprKind::String(text) => {
            let decoded = text.runtime_text();
            Some(if text.is_character_row() {
                MirClassDefaultLiteral::CharRow(decoded)
            } else {
                MirClassDefaultLiteral::String(decoded)
            })
        }
        HirExprKind::Call(call) => {
            use MirClassDefaultLiteral as Literal;
            let runmat_hir::HirCallableRef::Builtin(id) = &call.callee else {
                return None;
            };
            match id.0.as_str() {
                "zeros" | "ones" => {
                    let dim = |arg: &HirExpr| {
                        let n = eval_numeric(arg)?;
                        (n.fract() == 0. && (0.0..=65536.).contains(&n)).then_some(n as usize)
                    };
                    let (rows, cols) = match call.args.as_slice() {
                        [a, b] => (dim(a)?, dim(b)?),
                        [a] => (dim(a)?, dim(a)?),
                        [] => (1, 1),
                        _ => return None,
                    };
                    let count = rows.checked_mul(cols)?;
                    if count > 65_536 {
                        return None;
                    }
                    let fill = if id.0 == "ones" { 1. } else { 0. };
                    Some(Literal::Matrix {
                        rows,
                        cols,
                        elements: vec![Literal::Num(fill); count],
                    })
                }
                "datetime.empty" if call.args.is_empty() => Some(Literal::EmptyDatetime),
                "duration.empty" if call.args.is_empty() => Some(Literal::EmptyDuration),
                "containers.Map" if call.args.is_empty() => Some(Literal::EmptyMap),
                "struct" if call.args.len() % 2 == 0 => {
                    let mut fields = Vec::new();
                    for pair in call.args.chunks_exact(2) {
                        let (Literal::String(key) | Literal::CharRow(key)) =
                            project_literal(&pair[0])?
                        else {
                            return None;
                        };
                        let value = project_literal(&pair[1])?;
                        if matches!(value, Literal::Cell { .. })
                            || fields.iter().any(|(k, _)| k == &key)
                        {
                            return None;
                        }
                        fields.push((key, value));
                    }
                    Some(Literal::Struct(fields))
                }
                _ => None,
            }
        }
        HirExprKind::StructLiteral(fields) => Some(MirClassDefaultLiteral::Struct(
            fields
                .iter()
                .map(|(k, v)| Some((k.0.clone(), project_literal(v)?)))
                .collect::<Option<_>>()?,
        )),
        HirExprKind::Constant(name) if name.0 == "pi" => {
            eval_numeric(expr).map(MirClassDefaultLiteral::Num)
        }
        HirExprKind::Constant(name) => {
            runmat_builtins::builtin_constant_catalog_entry_by_name(&name.0)
                .and_then(|entry| entry.literal)
                .map(|literal| match literal {
                    BuiltinConstantLiteral::Logical(value) => MirClassDefaultLiteral::Bool(value),
                })
        }
        HirExprKind::Tensor(rows) => project_matrix(rows),
        HirExprKind::Cell(rows) => project_cell(rows),
        HirExprKind::Range(start, step, end) => project_range(start, step.as_deref(), end),
        _ => eval_numeric(expr).map(MirClassDefaultLiteral::Num),
    }
}

/// One element of a folded concatenation, before the result class is chosen.
#[derive(Clone)]
enum GridElement {
    Num(f64),
    Bool(bool),
    Text(String),
    Char(char),
}

/// A row-major block of elements, the unit MATLAB concatenation combines.
struct Grid {
    rows: usize,
    cols: usize,
    elements: Vec<GridElement>,
}

impl Grid {
    fn scalar(element: GridElement) -> Self {
        Self {
            rows: 1,
            cols: 1,
            elements: vec![element],
        }
    }

    fn is_empty(&self) -> bool {
        self.rows == 0 || self.cols == 0
    }
}

/// Fold a bracket literal of constant elements with MATLAB concatenation rules:
/// numbers and logicals give a double array (all-logical stays logical), any
/// string element gives a string array (each character row becomes one string),
/// and character rows alone concatenate into one character row. Other mixes are
/// left to runtime evaluation.
fn project_matrix(rows: &[Vec<HirExpr>]) -> Option<MirClassDefaultLiteral> {
    let mut projected = Vec::with_capacity(rows.len());
    for row in rows {
        let mut items = Vec::with_capacity(row.len());
        for expr in row {
            items.push(project_literal(expr)?);
        }
        projected.push(items);
    }
    let any_text = projected.iter().flatten().any(literal_has_text);
    let mut row_grids = Vec::with_capacity(projected.len());
    for items in projected {
        let mut blocks = Vec::with_capacity(items.len());
        for item in items {
            let block = literal_grid(item, any_text)?;
            if !block.is_empty() {
                blocks.push(block);
            }
        }
        if let Some(row) = concat_horizontal(blocks)? {
            row_grids.push(row);
        }
    }
    let Some(grid) = concat_vertical(row_grids)? else {
        return Some(MirClassDefaultLiteral::Matrix {
            rows: 0,
            cols: 0,
            elements: Vec::new(),
        });
    };
    let all_bool = grid
        .elements
        .iter()
        .all(|element| matches!(element, GridElement::Bool(_)));
    let all_char = grid
        .elements
        .iter()
        .all(|element| matches!(element, GridElement::Char(_)));
    if all_char {
        if grid.rows != 1 {
            return None;
        }
        return Some(MirClassDefaultLiteral::CharRow(
            grid.elements
                .iter()
                .map(|element| match element {
                    GridElement::Char(ch) => *ch,
                    _ => unreachable!("all elements are characters"),
                })
                .collect(),
        ));
    }
    let mut elements = Vec::with_capacity(grid.elements.len());
    for element in grid.elements {
        elements.push(match element {
            GridElement::Bool(value) if all_bool => MirClassDefaultLiteral::Bool(value),
            GridElement::Bool(value) => MirClassDefaultLiteral::Num(f64::from(u8::from(value))),
            GridElement::Num(value) if !any_text => MirClassDefaultLiteral::Num(value),
            GridElement::Text(value) if any_text => MirClassDefaultLiteral::String(value),
            _ => return None,
        });
    }
    if grid.rows == 1 && grid.cols == 1 {
        return elements.pop();
    }
    Some(MirClassDefaultLiteral::Matrix {
        rows: grid.rows,
        cols: grid.cols,
        elements,
    })
}

fn literal_has_text(literal: &MirClassDefaultLiteral) -> bool {
    match literal {
        MirClassDefaultLiteral::String(_) => true,
        MirClassDefaultLiteral::Matrix { elements, .. } => elements.iter().any(literal_has_text),
        _ => false,
    }
}

fn literal_grid(literal: MirClassDefaultLiteral, any_text: bool) -> Option<Grid> {
    Some(match literal {
        MirClassDefaultLiteral::Num(value) => Grid::scalar(GridElement::Num(value)),
        MirClassDefaultLiteral::Bool(value) => Grid::scalar(GridElement::Bool(value)),
        MirClassDefaultLiteral::String(value) => Grid::scalar(GridElement::Text(value)),
        MirClassDefaultLiteral::CharRow(value) if any_text => {
            Grid::scalar(GridElement::Text(value))
        }
        MirClassDefaultLiteral::CharRow(value) => {
            let elements: Vec<_> = value.chars().map(GridElement::Char).collect();
            Grid {
                rows: usize::from(!elements.is_empty()),
                cols: elements.len(),
                elements,
            }
        }
        MirClassDefaultLiteral::Matrix {
            rows,
            cols,
            elements,
        } => {
            let mut grid_elements = Vec::with_capacity(elements.len());
            for element in elements {
                let Grid { elements, .. } = literal_grid(element, any_text)?;
                grid_elements.extend(elements);
            }
            Grid {
                rows,
                cols,
                elements: grid_elements,
            }
        }
        MirClassDefaultLiteral::Struct(_)
        | MirClassDefaultLiteral::EmptyDatetime
        | MirClassDefaultLiteral::EmptyDuration
        | MirClassDefaultLiteral::EmptyMap
        | MirClassDefaultLiteral::Int(_)
        | MirClassDefaultLiteral::Cell { .. } => return None,
    })
}

fn concat_horizontal(blocks: Vec<Grid>) -> Option<Option<Grid>> {
    let Some(rows) = blocks.first().map(|block| block.rows) else {
        return Some(None);
    };
    if blocks.iter().any(|block| block.rows != rows) {
        return None;
    }
    let cols = blocks.iter().map(|block| block.cols).sum();
    let mut elements = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for block in &blocks {
            elements.extend_from_slice(&block.elements[row * block.cols..(row + 1) * block.cols]);
        }
    }
    Some(Some(Grid {
        rows,
        cols,
        elements,
    }))
}

fn concat_vertical(rows: Vec<Grid>) -> Option<Option<Grid>> {
    let Some(cols) = rows.first().map(|row| row.cols) else {
        return Some(None);
    };
    if rows.iter().any(|row| row.cols != cols) {
        return None;
    }
    let total_rows = rows.iter().map(|row| row.rows).sum();
    let elements = rows.into_iter().flat_map(|row| row.elements).collect();
    Some(Some(Grid {
        rows: total_rows,
        cols,
        elements,
    }))
}

/// Fold a brace literal whose elements are all constant. Each element becomes one
/// cell; nested brace concatenation is left to runtime evaluation.
fn project_cell(rows: &[Vec<HirExpr>]) -> Option<MirClassDefaultLiteral> {
    let rows: Vec<&Vec<HirExpr>> = rows.iter().filter(|row| !row.is_empty()).collect();
    let cols = rows.first().map_or(0, |row| row.len());
    if rows.iter().any(|row| row.len() != cols) {
        return None;
    }
    let mut elements = Vec::with_capacity(rows.len() * cols);
    for expr in rows.iter().copied().flatten() {
        let literal = project_literal(expr)?;
        if matches!(literal, MirClassDefaultLiteral::Cell { .. }) {
            return None;
        }
        elements.push(literal);
    }
    Some(MirClassDefaultLiteral::Cell {
        rows: rows.len(),
        cols,
        elements,
    })
}

/// Fold `start:step:end` when every operand is an integer-valued constant, so the
/// elements are exact; fractional ranges are left to the runtime colon owner.
fn project_range(
    start: &HirExpr,
    step: Option<&HirExpr>,
    end: &HirExpr,
) -> Option<MirClassDefaultLiteral> {
    const MAX_FOLDED_RANGE: f64 = 65_536.0;
    let numeric = |expr: &HirExpr| match project_literal(expr)? {
        MirClassDefaultLiteral::Num(value) if value.fract() == 0.0 => Some(value),
        _ => None,
    };
    let start = numeric(start)?;
    let step = match step {
        Some(step) => numeric(step)?,
        None => 1.0,
    };
    let end = numeric(end)?;
    if step == 0.0 {
        return None;
    }
    let count = ((end - start) / step).floor() + 1.0;
    let count = if count.is_finite() && count > 0.0 {
        count
    } else {
        0.0
    };
    if count > MAX_FOLDED_RANGE {
        return None;
    }
    let elements: Vec<_> = (0..count as usize)
        .map(|index| MirClassDefaultLiteral::Num(start + step * index as f64))
        .collect();
    if elements.len() == 1 {
        return elements.into_iter().next();
    }
    Some(MirClassDefaultLiteral::Matrix {
        rows: 1,
        cols: elements.len(),
        elements,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn left_division_default_uses_left_divisor() {
        let ast = runmat_parser::parse(
            "classdef NumericDefault\n properties\n left = 8 \\ 2;\n right = 8 / 2;\n end\nend",
        )
        .expect("class syntax");
        let hir = runmat_hir::lower(&ast, &runmat_hir::LoweringContext::empty())
            .expect("class lowering")
            .assembly;
        let defaults = project(&hir);
        assert!(defaults.iter().any(|default| {
            default.property.display_name() == "left"
                && default.literal == MirClassDefaultLiteral::Num(0.25)
        }));
        assert!(defaults.iter().any(|default| {
            default.property.display_name() == "right"
                && default.literal == MirClassDefaultLiteral::Num(4.0)
        }));
    }

    #[test]
    fn unsupported_complex_or_nonfinite_numeric_defaults_are_not_folded_to_real_values() {
        let ast = runmat_parser::parse(
            "classdef NumericDefault\n properties\n complexValue = (-1)^0.5;\n overflowValue = 1e308 * 1e308;\n realValue = (-2)^2;\n end\nend",
        )
        .expect("class syntax");
        let hir = runmat_hir::lower(&ast, &runmat_hir::LoweringContext::empty())
            .expect("class lowering")
            .assembly;
        let defaults = project(&hir);
        assert!(!defaults.iter().any(|default| {
            matches!(
                default.property.display_name(),
                "complexValue" | "overflowValue"
            )
        }));
        assert!(defaults.iter().any(|default| {
            default.property.display_name() == "realValue"
                && default.literal == MirClassDefaultLiteral::Num(4.0)
        }));
    }

    #[test]
    fn logical_defaults_use_the_catalog_literal_not_constant_name_spelling() {
        let ast = runmat_parser::parse(
            "classdef LogicalDefault\n properties\n enabled = true;\n disabled = false;\n end\nend",
        )
        .expect("class syntax");
        let hir = runmat_hir::lower(&ast, &runmat_hir::LoweringContext::empty())
            .expect("class lowering")
            .assembly;
        let defaults = project(&hir);
        assert!(defaults.iter().any(|default| {
            default.property.display_name() == "enabled"
                && default.literal == MirClassDefaultLiteral::Bool(true)
        }));
        assert!(defaults.iter().any(|default| {
            default.property.display_name() == "disabled"
                && default.literal == MirClassDefaultLiteral::Bool(false)
        }));
    }

    fn defaults_of(source: &str) -> Vec<MirClassPropertyDefault> {
        let ast = runmat_parser::parse(source).expect("class syntax");
        let hir = runmat_hir::lower(&ast, &runmat_hir::LoweringContext::empty())
            .expect("class lowering")
            .assembly;
        project(&hir)
    }

    fn default_named<'a>(
        defaults: &'a [MirClassPropertyDefault],
        name: &str,
    ) -> Option<&'a MirClassDefaultLiteral> {
        defaults
            .iter()
            .find(|default| default.property.display_name() == name)
            .map(|default| &default.literal)
    }

    #[test]
    fn bracket_and_brace_defaults_fold_with_concatenation_rules() {
        use MirClassDefaultLiteral as L;
        let defaults = defaults_of(
            "classdef ArrayDefault\n properties\n row = [1 2 3];\n grid = [1 2; 3 4];\n flags = [true false];\n mixed = [true 2];\n names = [\"a\" 'bc'];\n chars = ['ab' 'c'];\n none = [];\n cells = {1, 'x'};\n noCells = {};\n span = 1:3;\n spliced = [0 1:2];\n one = \"s\";\n end\nend",
        );
        let num = |values: &[f64]| values.iter().copied().map(L::Num).collect::<Vec<_>>();
        assert_eq!(
            default_named(&defaults, "row"),
            Some(&L::Matrix {
                rows: 1,
                cols: 3,
                elements: num(&[1.0, 2.0, 3.0])
            })
        );
        assert_eq!(
            default_named(&defaults, "grid"),
            Some(&L::Matrix {
                rows: 2,
                cols: 2,
                elements: num(&[1.0, 2.0, 3.0, 4.0])
            })
        );
        assert_eq!(
            default_named(&defaults, "flags"),
            Some(&L::Matrix {
                rows: 1,
                cols: 2,
                elements: vec![L::Bool(true), L::Bool(false)]
            })
        );
        assert_eq!(
            default_named(&defaults, "mixed"),
            Some(&L::Matrix {
                rows: 1,
                cols: 2,
                elements: num(&[1.0, 2.0])
            })
        );
        assert_eq!(
            default_named(&defaults, "names"),
            Some(&L::Matrix {
                rows: 1,
                cols: 2,
                elements: vec![L::String("a".into()), L::String("bc".into())],
            })
        );
        assert_eq!(
            default_named(&defaults, "chars"),
            Some(&L::CharRow("abc".into()))
        );
        assert_eq!(
            default_named(&defaults, "none"),
            Some(&L::Matrix {
                rows: 0,
                cols: 0,
                elements: Vec::new()
            })
        );
        assert_eq!(
            default_named(&defaults, "cells"),
            Some(&L::Cell {
                rows: 1,
                cols: 2,
                elements: vec![L::Num(1.0), L::CharRow("x".into())],
            })
        );
        assert_eq!(
            default_named(&defaults, "noCells"),
            Some(&L::Cell {
                rows: 0,
                cols: 0,
                elements: Vec::new()
            })
        );
        assert_eq!(
            default_named(&defaults, "span"),
            Some(&L::Matrix {
                rows: 1,
                cols: 3,
                elements: num(&[1.0, 2.0, 3.0])
            })
        );
        assert_eq!(
            default_named(&defaults, "spliced"),
            Some(&L::Matrix {
                rows: 1,
                cols: 3,
                elements: num(&[0.0, 1.0, 2.0])
            })
        );
        assert_eq!(
            default_named(&defaults, "one"),
            Some(&L::String("s".into()))
        );
    }
}
