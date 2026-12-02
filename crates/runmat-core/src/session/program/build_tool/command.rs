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
        words: Vec<String>,
    ) -> Option<RuntimeServiceFuture<Result<RootedValueSequence, RuntimeError>>> {
        let frame = self.build_tool_command_at(&runtime, source, span, words.len())?;
        let prepare = || {
            frame.check(&runtime)?;
            let command = parse_build_tool_words(words, span).map_err(|error| {
                runmat_runtime::build_runtime_error(error.to_string())
                    .with_identifier("RunMat:BuildTool:InvalidCommand")
                    .build()
            })?;
            let output =
                RootedValueSequence::in_context(runmat_value::ValueSequence::empty(), &runtime)?;
            if matches!(command.action, BuildToolAction::Init) {
                return Ok::<_, RuntimeError>((command, None, output));
            }
            let task_arguments = task_argument_groups(&runtime, &command)?;
            let capture = self.capture_from_foreground_build_tool(
                runtime.clone(),
                command.build_file.clone().map(PathBuf::from),
            )?;
            Ok((command, Some((capture, task_arguments)), output))
        };
        let prepared = prepare();
        let frame = Rc::downgrade(&frame);
        Some(Box::pin(async move {
            let (command, captured, output) = prepared?;
            let Some((captured, task_arguments)) = captured else {
                crate::build_tool::create_starter_build_file()
                    .await
                    .map_err(|message| {
                        runmat_runtime::build_runtime_error(message)
                            .with_identifier("RunMat:BuildTool:BuildFileExists")
                            .build()
                    })?;
                return Ok(output);
            };
            let intent = if command.action.is_run() {
                RuntimeBuildToolIntent::Run
            } else {
                RuntimeBuildToolIntent::List
            };
            if command.options.ui {
                // RunMat has no Test Browser yet; results stay in the
                // command window (engineering gap, see the CLI guide).
                runmat_runtime::emit_command_warning(
                    "buildtool",
                    "RunMat:BuildTool:TestBrowserUnavailable",
                    "The Test Browser is not available; TestTask results are shown in the Command Window.",
                )?;
            }
            if command.options.parallel {
                runmat_runtime::emit_command_warning(
                    "buildtool",
                    "RunMat:BuildTool:ParallelUnavailable",
                    "Tasks cannot run on parallel pool workers yet; running the build serially.",
                )?;
            }
            let compiled = captured.await?.compile(runtime.clone())?.await?;
            let authored = compiled.author(runtime.clone(), intent)?.await?;
            let verbosity = command.options.verbosity.unwrap_or_default();
            let list_all = matches!(command.action, BuildToolAction::ListAll);
            let (tasks, skip, continue_on_failure) = match command.action {
                BuildToolAction::Run(tasks) => (tasks, Vec::new(), false),
                BuildToolAction::RunWithSkip { task_names, skip } => (task_names, skip, false),
                BuildToolAction::RunContinuing { task_names, skip } => (task_names, skip, true),
                BuildToolAction::Init => unreachable!("-init does not select a BuildFile"),
                BuildToolAction::List | BuildToolAction::ListAll => {
                    let tasks = authored
                        .tasks(&runtime)?
                        .into_iter()
                        .filter(|task| list_all || !task.group_member)
                        .collect::<Vec<_>>();
                    let width = tasks
                        .iter()
                        .map(|task| task.name.chars().count())
                        .max()
                        .unwrap_or(0);
                    for task in tasks {
                        frame
                            .upgrade()
                            .ok_or_else(frame_required)?
                            .check(&runtime)?;
                        runmat_runtime::console::record_console_line(
                            runmat_runtime::console::ConsoleStream::Stdout,
                            if task.description.is_empty() {
                                task.name
                            } else {
                                format!("{:<width$} - {}", task.name, task.description)
                            },
                        )?;
                    }
                    frame
                        .upgrade()
                        .ok_or_else(frame_required)?
                        .check(&runtime)?;
                    return Ok(output);
                }
            };
            let options = runmat_runtime::context::RuntimeBuildPlanRunOptions {
                skip,
                continue_on_failure,
                task_arguments,
                verbosity,
            };
            authored.run(runtime.clone(), tasks, options)?.await?;
            frame
                .upgrade()
                .ok_or_else(frame_required)?
                .check(&runtime)?;
            Ok(output)
        }))
    }
}

/// Root command-syntax task arguments as one cell group per named task.
fn task_argument_groups(
    runtime: &RuntimeContext,
    command: &runmat_parser::build_tool::BuildToolCommand,
) -> Result<Option<runmat_runtime::context::RuntimeBuildTaskArguments>, RuntimeError> {
    use runmat_parser::build_tool::BuildToolTaskArgument;
    use runmat_value::{CellArray, Value};
    if command.task_arguments.is_empty() {
        return Ok(None);
    }
    let cell = |values: Vec<Value>| {
        let count = values.len();
        CellArray::new(values, 1, count)
            .map(Value::Cell)
            .map_err(|message| runmat_runtime::build_runtime_error(message).build())
    };
    let groups = command
        .task_arguments
        .iter()
        .map(|arguments| {
            cell(
                arguments
                    .iter()
                    .map(|argument| match argument {
                        BuildToolTaskArgument::String(text) => Value::from(text.as_str()),
                        BuildToolTaskArgument::Char(text) => {
                            Value::CharArray(runmat_value::CharArray::new_row(text))
                        }
                        BuildToolTaskArgument::Number(value) => Value::Num(*value),
                        BuildToolTaskArgument::Logical(value) => Value::Bool(*value),
                    })
                    .collect(),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let outer = cell(groups)?;
    runmat_runtime::context::RuntimeBuildTaskArguments::retain(
        runtime,
        &outer,
        command.task_arguments.len(),
    )
    .map(Some)
}

/// Only command words recorded on the primary interpreted entry may execute.
/// An explicit call, handle, nested source, or equal text supplies no proof.
/// A bare `buildtool` statement is the command with no words, and the
/// function form `buildtool("check","-skip","lint")` is the same command;
/// its arguments may be any single-valued expressions that evaluate to text. The compiler records both as plain calls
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
                && call.args.iter().all(|arg| match call.syntax {
                    // Command words are always literal text.
                    runmat_hir::CallSyntax::Command => matches!(
                        arg,
                        MirCallArg::Single(MirOperand::Constant(MirConstant::String(_)))
                    ),
                    // The function form evaluates each argument, so
                    // `buildtool(task)` takes a variable.
                    _ => matches!(arg, MirCallArg::Single(_)),
                }))
            .then_some((call.syntax.clone(), call.args.as_slice()))
        });
    let selected = matches.next()?;
    matches.next().is_none().then_some(selected)
}
