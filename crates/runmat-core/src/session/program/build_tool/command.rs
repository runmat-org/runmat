//! Dispatch compiler-projected BuildTool commands from the exact caller.

use super::*;
use runmat_mir::{MirCallArg, MirCallee, MirConstant, MirOperand, MirRvalue, MirStmtKind};
use runmat_parser::build_tool::{parse_build_tool_words, BuildToolAction};
use runmat_runtime::{execution::RootedValueSequence, source_context::RuntimeSourceRef};
use runmat_types::{CallableIdentity, Span};

impl SessionProgramService {
    pub(in crate::session::program) fn build_tool_command_at(
        &self,
        runtime: &RuntimeContext,
        source: RuntimeSourceRef,
        span: Span,
        word_count: usize,
    ) -> Option<Rc<ForegroundBuildToolFrame>> {
        let frame = self.build_tool_frame.borrow().clone()?;
        if source.resolve_in(runtime) != Some(frame.source)
            || frame.check_frame(runtime).is_err()
            || command_words(&frame.command_unit, span)?.1.len() != word_count
        {
            return None;
        }
        Some(frame)
    }

    pub(in crate::session::program) fn foreground_build_tool_command(
        &self,
        runtime: RuntimeContext,
        source: RuntimeSourceRef,
        span: Span,
        word_count: usize,
    ) -> Option<RuntimeServiceFuture<Result<RootedValueSequence, RuntimeError>>> {
        let frame = self.build_tool_command_at(&runtime, source, span, word_count)?;
        let prepare = || {
            frame.check(&runtime)?;
            let (syntax, words) =
                command_words(&frame.command_unit, span).ok_or_else(frame_required)?;
            let command = parse_build_tool_words(
                words.iter().map(|arg| {
                    let MirCallArg::Single(MirOperand::Constant(MirConstant::String(word))) = arg
                    else {
                        unreachable!("selected literal command word");
                    };
                    match syntax {
                        // Command words arrive decoded; function-form
                        // arguments keep their authored text literal.
                        runmat_hir::CallSyntax::Plain => literal_text(&word.0),
                        _ => word.0.clone(),
                    }
                }),
                span,
            )
            .map_err(|error| {
                runmat_runtime::build_runtime_error(error.to_string())
                    .with_identifier("RunMat:BuildTool:InvalidCommand")
                    .build()
            })?;
            let output =
                RootedValueSequence::in_context(runmat_value::ValueSequence::empty(), &runtime)?;
            let capture = self.capture_from_foreground_build_tool(
                runtime.clone(),
                command.build_file.map(PathBuf::from),
            )?;
            Ok::<_, RuntimeError>((command.action, capture, output))
        };
        let prepared = prepare();
        let frame = Rc::downgrade(&frame);
        Some(Box::pin(async move {
            let (action, captured, output) = prepared?;
            let intent = if action.is_run() {
                RuntimeBuildToolIntent::Run
            } else {
                RuntimeBuildToolIntent::List
            };
            let compiled = captured.await?.compile(runtime.clone())?.await?;
            let authored = compiled.author(runtime.clone(), intent)?.await?;
            match action {
                BuildToolAction::Run(tasks) => {
                    authored
                        .run(runtime.clone(), tasks, Vec::new(), false)?
                        .await?
                }
                BuildToolAction::RunWithSkip { task_names, skip } => {
                    authored
                        .run(runtime.clone(), task_names, skip, false)?
                        .await?
                }
                BuildToolAction::RunContinuing { task_names, skip } => {
                    authored
                        .run(runtime.clone(), task_names, skip, true)?
                        .await?
                }
                BuildToolAction::List => {
                    for task in authored.tasks(&runtime)? {
                        frame
                            .upgrade()
                            .ok_or_else(frame_required)?
                            .check(&runtime)?;
                        runmat_runtime::console::record_console_line(
                            runmat_runtime::console::ConsoleStream::Stdout,
                            if task.description.is_empty() {
                                task.name
                            } else {
                                format!("{} - {}", task.name, task.description)
                            },
                        )?;
                    }
                }
            }
            frame
                .upgrade()
                .ok_or_else(frame_required)?
                .check(&runtime)?;
            Ok(output)
        }))
    }
}

/// Only command words recorded on the primary interpreted entry may execute.
/// An explicit call, handle, nested source, or equal text supplies no proof.
/// A bare `buildtool` statement is the command with no words, and the
/// function form `buildtool("check","-skip","lint")` with literal text
/// arguments is the same command. The compiler records both as plain calls
/// to the unresolved name; a binding, local function or path function named
/// `buildtool` resolves the name first and never reaches this selection.
fn command_words(
    unit: &ExecutableUnit,
    span: Span,
) -> Option<(runmat_hir::CallSyntax, &[MirCallArg])> {
    let function = unit.bytecode().active_function?;
    let body = unit.mir().bodies.get(&function)?;
    let mut matches = body
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|stmt| {
            let MirStmtKind::Expr(MirRvalue::Call(call)) = &stmt.kind else {
                return None;
            };
            let command_syntax = matches!(
                call.syntax,
                runmat_hir::CallSyntax::Command | runmat_hir::CallSyntax::Plain
            );
            (stmt.span == span
                && command_syntax
                && matches!(&call.callee, MirCallee::Static(CallableIdentity::DynamicName(name)) if name.0 == "buildtool")
                && call.requested_outputs.known_count() == Some(0)
                && call.args.iter().all(|arg| {
                    matches!(arg, MirCallArg::Single(MirOperand::Constant(MirConstant::String(_))))
                }))
            .then_some((call.syntax.clone(), call.args.as_slice()))
        });
    let selected = matches.next()?;
    matches.next().is_none().then_some(selected)
}

/// The text of a string (`"..."`) or character (`'...'`) literal.
fn literal_text(literal: &str) -> String {
    for quote in ['"', '\''] {
        if let Some(body) = literal
            .strip_prefix(quote)
            .and_then(|rest| rest.strip_suffix(quote))
        {
            return body.replace(&format!("{quote}{quote}"), &quote.to_string());
        }
    }
    literal.to_owned()
}
