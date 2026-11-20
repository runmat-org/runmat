use runmat_hir::{HirAssembly, HirExprKind, HirPlace, HirStmtKind};
use runmat_value::Value;

use crate::{
    approximate_size_bytes, matlab_class_name, numeric_dtype_label, preview_numeric_values,
    value_shape,
};

use super::{WorkspaceEntry, WorkspacePreview, WorkspaceResidency};

const WORKSPACE_PREVIEW_LIMIT: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FinalStmtEmitDisposition {
    Inline,
    #[allow(dead_code)]
    NeedsFallback,
    Suppressed,
    /// This statement owns its console output and never returns an implicit value.
    ConsoleOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DisplayContext {
    pub first_assign_var: Option<usize>,
    pub single_assign_var: Option<usize>,
    pub single_stmt_non_assign: bool,
    pub final_stmt_emit: FinalStmtEmitDisposition,
    pub last_assign_var: Option<usize>,
    pub last_expr_emits: bool,
}

pub(crate) struct ExecutionDisplayContext {
    pub context: DisplayContext,
    pub display_var_ids: Vec<usize>,
}

/// Format value type information like MATLAB (e.g., "1000x1 vector", "3x3 matrix")
pub(crate) fn format_type_info(value: &Value) -> String {
    match value {
        Value::Int(_) => "scalar".to_string(),
        Value::Num(_) => "scalar".to_string(),
        Value::Bool(_) => "logical scalar".to_string(),
        Value::String(_) => "string".to_string(),
        Value::StringArray(sa) => {
            // MATLAB displays string arrays as m x n string array; for test's purpose, we classify scalar string arrays as "string"
            if sa.shape == vec![1, 1] {
                "string".to_string()
            } else if sa.shape.len() > 2 {
                let dims: Vec<String> = sa.shape.iter().map(|d| d.to_string()).collect();
                format!("{} string array", dims.join("x"))
            } else {
                format!("{}x{} string array", sa.rows(), sa.cols())
            }
        }
        Value::CharArray(ca) => {
            if ca.data().len() == 1 {
                "char".to_string()
            } else {
                format!(
                    "{} char array",
                    ca.shape
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join("x")
                )
            }
        }
        Value::Tensor(m) => {
            if m.rows() == 1 && m.cols() == 1 {
                "scalar".to_string()
            } else if m.rows() == 1 || m.cols() == 1 {
                format!("{}x{} vector", m.rows(), m.cols())
            } else {
                format!("{}x{} matrix", m.rows(), m.cols())
            }
        }
        Value::Symbolic(_) => "sym scalar".to_string(),
        Value::SymbolicArray(array) => {
            let is_scalar = array.shape.is_empty() || array.shape == [1] || array.shape == [1, 1];
            if is_scalar {
                "sym scalar".to_string()
            } else if array.shape.len() > 2 {
                let shape = array
                    .shape
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("x");
                format!("{shape} sym array")
            } else {
                let (rows, cols) = if array.shape.len() == 1 {
                    (1, array.shape[0])
                } else {
                    (
                        array.shape.first().copied().unwrap_or(1),
                        array.shape.get(1).copied().unwrap_or(1),
                    )
                };
                if rows == 1 || cols == 1 {
                    format!("{}x{} sym vector", rows, cols)
                } else {
                    format!("{}x{} sym matrix", rows, cols)
                }
            }
        }
        Value::Cell(cells) => {
            if cells.data().len() == 1 {
                "1x1 cell".to_string()
            } else {
                format!("{}x1 cell array", cells.data().len())
            }
        }
        Value::Struct(_) => "scalar struct".to_string(),
        Value::StructArray(array) => format!(
            "{} struct array",
            array
                .shape()
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join("x")
        ),
        Value::GpuTensor(h) => {
            if h.shape().len() == 2 {
                let r = h.shape()[0];
                let c = h.shape()[1];
                if r == 1 && c == 1 {
                    "scalar (gpu)".to_string()
                } else if r == 1 || c == 1 {
                    format!("{r}x{c} vector (gpu)")
                } else {
                    format!("{r}x{c} matrix (gpu)")
                }
            } else {
                format!("Tensor{:?} (gpu)", h.shape())
            }
        }
        _ => "value".to_string(),
    }
}

pub(crate) fn execution_display_context(
    assembly: &HirAssembly,
    layout: Option<&runmat_vm::VmAssemblyLayout>,
) -> ExecutionDisplayContext {
    display_context(assembly, layout).unwrap_or_else(|| ExecutionDisplayContext {
        display_var_ids: Vec::new(),
        context: DisplayContext {
            first_assign_var: None,
            single_assign_var: None,
            single_stmt_non_assign: false,
            final_stmt_emit: FinalStmtEmitDisposition::Suppressed,
            last_assign_var: None,
            last_expr_emits: false,
        },
    })
}

fn display_context(
    assembly: &HirAssembly,
    layout: Option<&runmat_vm::VmAssemblyLayout>,
) -> Option<ExecutionDisplayContext> {
    let entrypoint = assembly.entrypoints.first()?;
    let function = assembly
        .functions
        .iter()
        .find(|f| f.id == entrypoint.target)?;
    let function_layout = layout?.functions.get(&function.id)?;
    let slot_for_place = |place: &HirPlace| match place {
        HirPlace::Binding(binding) => function_layout
            .binding_slots
            .get(binding)
            .map(|slot| slot.0),
        _ => None,
    };
    let slot_for_binding_expr = |expr: &runmat_hir::HirExpr| match &expr.kind {
        HirExprKind::Binding(binding) => function_layout
            .binding_slots
            .get(binding)
            .map(|slot| slot.0),
        _ => None,
    };

    let statements = &function.body.statements;
    let vault_owns_output = |stmt: &runmat_hir::HirStmt| {
        stmt.direct_builtin_result_use(runmat_mir::SCRIPT_SECRET_BUILTIN)
            .is_some()
    };
    let (single_assign_var, single_stmt_non_assign) = if statements.len() == 1 {
        match &statements[0].kind {
            HirStmtKind::Assign(_, _, _) if vault_owns_output(&statements[0]) => (None, false),
            HirStmtKind::Assign(place, _, _) => (slot_for_place(place), false),
            _ => (None, true),
        }
    } else {
        (None, false)
    };

    let first_assign_var = statements.first().and_then(|stmt| match &stmt.kind {
        HirStmtKind::Assign(place, _, _) if !vault_owns_output(stmt) => slot_for_place(place),
        _ => None,
    });

    let mut final_stmt_emit = FinalStmtEmitDisposition::Suppressed;
    for stmt in statements.iter().rev() {
        if vault_owns_output(stmt) {
            final_stmt_emit = FinalStmtEmitDisposition::ConsoleOnly;
            break;
        }
        match &stmt.kind {
            HirStmtKind::ExprStmt(expr, suppressed) => {
                final_stmt_emit = expr_emit_disposition(expr, *suppressed);
                break;
            }
            HirStmtKind::Assign(_, _, _) | HirStmtKind::MultiAssign(_, _, _) => break,
            _ => continue,
        }
    }

    let mut last_assign_var = None;
    for stmt in statements.iter().rev() {
        match &stmt.kind {
            HirStmtKind::Assign(place, _, suppressed) => {
                last_assign_var = if *suppressed || vault_owns_output(stmt) {
                    None
                } else {
                    slot_for_place(place)
                };
                break;
            }
            HirStmtKind::ExprStmt(_, _) | HirStmtKind::MultiAssign(_, _, _) => break,
            _ => continue,
        }
    }

    let mut last_expr_emits = false;
    for stmt in statements.iter().rev() {
        match &stmt.kind {
            HirStmtKind::ExprStmt(expr, suppressed) => {
                last_expr_emits = !vault_owns_output(stmt)
                    && matches!(
                        expr_emit_disposition(expr, *suppressed),
                        FinalStmtEmitDisposition::Inline
                    );
                break;
            }
            HirStmtKind::Assign(_, _, _) | HirStmtKind::MultiAssign(_, _, _) => break,
            _ => continue,
        }
    }

    let mut display_var_ids = Vec::new();
    for stmt in statements {
        if vault_owns_output(stmt) {
            continue;
        }
        match &stmt.kind {
            HirStmtKind::Assign(place, _, suppressed) if !*suppressed => {
                display_var_ids.extend(slot_for_place(place));
            }
            HirStmtKind::ExprStmt(expr, suppressed) if !*suppressed => {
                display_var_ids.extend(slot_for_binding_expr(expr));
            }
            HirStmtKind::MultiAssign(targets, _, suppressed) if !*suppressed => {
                display_var_ids.extend(targets.targets.iter().filter_map(|target| match target {
                    runmat_hir::OutputTarget::Place(place) => slot_for_place(place),
                    _ => None,
                }));
            }
            _ => {}
        }
    }

    Some(ExecutionDisplayContext {
        context: DisplayContext {
            first_assign_var,
            single_assign_var,
            single_stmt_non_assign,
            final_stmt_emit,
            last_assign_var,
            last_expr_emits,
        },
        display_var_ids,
    })
}

fn expr_emit_disposition(expr: &runmat_hir::HirExpr, suppressed: bool) -> FinalStmtEmitDisposition {
    if suppressed || !expr.emits_statement_output() {
        return FinalStmtEmitDisposition::Suppressed;
    }
    FinalStmtEmitDisposition::Inline
}

pub(crate) fn last_emit_var_index(bytecode: &runmat_vm::Bytecode) -> Option<usize> {
    for instr in bytecode.instructions.iter().rev() {
        if let runmat_vm::Instr::EmitVar { var_index, .. } = instr {
            return Some(*var_index);
        }
    }
    None
}

pub(crate) fn last_store_var_index(bytecode: &runmat_vm::Bytecode) -> Option<usize> {
    for instr in bytecode.instructions.iter().rev() {
        match instr {
            runmat_vm::Instr::StoreVar(var_index) | runmat_vm::Instr::StoreLocal(var_index) => {
                return Some(*var_index);
            }
            _ => {}
        }
    }
    None
}

/// The legacy result recovery scans for a store, not an emitted value. In
/// a vault-bearing entry that store may hold a script-owned secret. Retain
/// the VM's explicit outputs, but never infer one by reading a frame slot.
pub(crate) fn allows_implicit_slot_result(bytecode: &runmat_vm::Bytecode) -> bool {
    !bytecode
        .instructions
        .iter()
        .any(|instruction| matches!(instruction, runmat_vm::Instr::CallLocalScriptSecret(_)))
}

pub(crate) fn workspace_entry(name: &str, value: &Value) -> WorkspaceEntry {
    let dtype = numeric_dtype_label(value).map(|label| label.to_string());
    let preview = preview_numeric_values(value, WORKSPACE_PREVIEW_LIMIT)
        .map(|(values, truncated)| WorkspacePreview { values, truncated });
    let residency = if matches!(value, Value::GpuTensor(_)) {
        WorkspaceResidency::Gpu
    } else {
        WorkspaceResidency::Cpu
    };
    WorkspaceEntry {
        name: name.into(),
        class_name: matlab_class_name(value),
        dtype,
        shape: value_shape(value).unwrap_or_default(),
        is_gpu: matches!(value, Value::GpuTensor(_)),
        size_bytes: approximate_size_bytes(value),
        preview,
        residency,
        preview_token: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::{StructArray, StructValue, SymbolicArray, SymbolicExpr};

    #[test]
    fn vault_statements_own_console_output_without_implicit_slot_results() {
        use runmat_hir::{BuiltinId, HirCallableRef};

        for (source, first_is_ordinary_assignment, ends_with_vault) in [
            ("figure('fixture')", false, true),
            ("figure('fixture');", false, true),
            ("x = figure('fixture')", false, true),
            ("x = figure('fixture');", false, true),
            ("y = 42\nx = figure('fixture')", true, true),
            ("x = figure('fixture');\ny = 42", false, false),
        ] {
            let ast = runmat_parser::parse(source).expect("parse fixture");
            let mut hir = runmat_hir::lower(&ast, &runmat_hir::LoweringContext::empty())
                .expect("lower fixture")
                .assembly;
            let target = hir.entrypoints[0].target;
            let function = hir.functions.iter_mut().find(|f| f.id == target).unwrap();
            // Use an existing resolved builtin to preserve real statement intent
            // without advertising the vault builtin in the production catalog.
            for statement in &mut function.body.statements {
                let expr = match &mut statement.kind {
                    HirStmtKind::ExprStmt(expr, _) | HirStmtKind::Assign(_, expr, _) => expr,
                    _ => continue,
                };
                if let HirExprKind::Call(call) = &mut expr.kind {
                    assert!(
                        matches!(&call.callee, HirCallableRef::Builtin(id) if id.0 == "figure")
                    );
                    call.callee = HirCallableRef::Builtin(BuiltinId(
                        runmat_mir::SCRIPT_SECRET_BUILTIN.into(),
                    ));
                }
            }
            let mir = runmat_mir::lowering::lower_assembly(&hir).expect("lower MIR");
            let layout = runmat_vm::derive_layout(&hir, &mir).expect("derive layout");
            let bytecode = runmat_vm::compile(&hir, &mir, hir.entrypoints[0].id).expect("compile");
            let display = execution_display_context(&hir, Some(&layout));

            assert!(!allows_implicit_slot_result(&bytecode), "{source}");
            assert_eq!(display.context.single_assign_var, None, "{source}");
            assert_eq!(
                display.context.final_stmt_emit == FinalStmtEmitDisposition::ConsoleOnly,
                ends_with_vault,
                "{source}"
            );
            assert_eq!(
                display.context.last_assign_var.is_none(),
                ends_with_vault,
                "{source}"
            );
            assert_eq!(
                display.context.first_assign_var.is_some(),
                first_is_ordinary_assignment,
                "{source}"
            );
            let expected = display
                .context
                .first_assign_var
                .or(display.context.last_assign_var)
                .into_iter()
                .collect::<Vec<_>>();
            assert_eq!(display.display_var_ids, expected, "{source}");
        }
    }

    fn structure(payload: f64) -> StructValue {
        let mut value = runmat_value::UnboundedStructValueBuilder::with_capacity(1);
        value.insert("payload", Value::Num(payload));
        value.finish()
    }

    #[test]
    fn symbolic_nd_array_is_not_labeled_scalar() {
        let array = SymbolicArray::new(
            vec![SymbolicExpr::variable("x"), SymbolicExpr::variable("y")],
            vec![1, 1, 2],
        )
        .expect("symbolic array");

        assert_eq!(
            format_type_info(&Value::SymbolicArray(array)),
            "1x1x2 sym array"
        );
    }

    #[test]
    fn symbolic_one_dimensional_array_is_row_vector() {
        let array = SymbolicArray::new(
            vec![SymbolicExpr::variable("x"), SymbolicExpr::variable("y")],
            vec![2],
        )
        .expect("symbolic array");

        assert_eq!(
            format_type_info(&Value::SymbolicArray(array)),
            "1x2 sym vector"
        );
    }

    #[test]
    fn structure_array_workspace_metadata_reports_class_shape_and_dimensions() {
        let array = StructArray::with_fields(
            vec!["payload".into()],
            vec![
                structure(1.0),
                structure(2.0),
                structure(3.0),
                structure(4.0),
            ],
            vec![2, 1, 2],
        )
        .expect("structure array");
        let value = Value::StructArray(array);

        assert_eq!(format_type_info(&value), "2x1x2 struct array");
        let entry = workspace_entry("records", &value);
        assert_eq!(entry.class_name, "struct");
        assert_eq!(entry.shape, [2, 1, 2]);
    }
}
