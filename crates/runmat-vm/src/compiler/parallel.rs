use runmat_mir::{MirCall, MirCallArg};

use crate::compiler::CompileError;
use crate::instr::Instr;
use runmat_runtime::call::arguments::ArgumentSpec;

use super::core::Compiler;
use runmat_builtins::{BuiltinExecutorIntrinsic, ParallelExecutorIntrinsic};

impl Compiler {
    pub(super) fn try_compile_parallel_call(
        &mut self,
        call: &MirCall,
    ) -> Result<bool, CompileError> {
        let Some(BuiltinExecutorIntrinsic::Parallel(intrinsic)) = call.executor_intrinsic() else {
            return Ok(false);
        };
        // These instructions always publish one value (a pool, future or
        // job). A statement that requests no output discards it, so the
        // operand stack agrees at every control-flow join (try/catch, if).
        let discards_single_result = call.requested_outputs.known_count() == Some(0)
            && !matches!(
                intrinsic,
                ParallelExecutorIntrinsic::FetchOutputs
                    | ParallelExecutorIntrinsic::FetchNext
                    | ParallelExecutorIntrinsic::Wait
            );
        match intrinsic {
            ParallelExecutorIntrinsic::EnsurePool => {
                let args = self.compile_parallel_arguments(&call.args)?;
                self.emit(Instr::EnsurePool(args));
            }
            ParallelExecutorIntrinsic::CurrentPool => {
                let args = self.compile_parallel_arguments(&call.args)?;
                self.emit(Instr::CurrentPool(args));
            }
            ParallelExecutorIntrinsic::ScheduleFeval => {
                self.compile_scheduled_call(call, "parfeval", false)?;
            }
            ParallelExecutorIntrinsic::ScheduleFevalOnAll => {
                self.compile_scheduled_call(call, "parfevalOnAll", true)?;
            }
            ParallelExecutorIntrinsic::SubmitBatch => {
                let args = self.compile_parallel_arguments(&call.args)?;
                self.emit(Instr::SubmitBatch { args });
            }
            ParallelExecutorIntrinsic::SubmitJob => {
                // MATLAB submit has no output argument.
                if call
                    .requested_outputs
                    .known_count()
                    .is_some_and(|count| count > 0)
                {
                    return Err(self
                        .compile_error("submit does not return an output")
                        .with_identifier("RunMat:submit:TooManyOutputs"));
                }
                if !has_expansion(&call.args) && call.args.len() != 1 {
                    return Err(self
                        .compile_error("submit requires one job that createJob returned")
                        .with_identifier("RunMat:submit:InvalidInput"));
                }
                let args = self.compile_parallel_arguments(&call.args)?;
                self.emit(Instr::SubmitJob { args });
            }
            ParallelExecutorIntrinsic::FetchOutputs => {
                // A comma-separated list expands at run time; the dispatch
                // checks the expanded count against the same rule.
                if !has_expansion(&call.args)
                    && (call.args.is_empty() || !(call.args.len() - 1).is_multiple_of(2))
                {
                    return Err(self
                        .compile_error(
                            "fetchOutputs requires a future followed by complete name-value pairs",
                        )
                        .with_identifier("RunMat:fetchOutputs:InvalidInput"));
                }
                let args = self.compile_parallel_arguments(&call.args)?;
                let requested_outputs = call.requested_outputs.known_count().ok_or_else(|| {
                    self.compile_error(
                        "fetchOutputs output count cannot be derived from an assignment destination",
                    )
                })?;
                // A statement call requests no outputs; the dispatch stages
                // the first output for ans when the futures produced one.
                self.emit(Instr::FetchOutputs {
                    args,
                    requested_outputs,
                    automatic_statement: requested_outputs == 0,
                });
            }
            ParallelExecutorIntrinsic::FetchNext => {
                if !has_expansion(&call.args) && !matches!(call.args.len(), 1 | 2) {
                    return Err(self
                        .compile_error("fetchNext requires a future array and optional timeout")
                        .with_identifier("RunMat:fetchNext:InvalidInput"));
                }
                let args = self.compile_parallel_arguments(&call.args)?;
                let requested_outputs = call.requested_outputs.known_count().ok_or_else(|| {
                    self.compile_error(
                        "fetchNext output count cannot be derived from an assignment destination",
                    )
                })?;
                self.emit(Instr::FetchNext {
                    args,
                    requested_outputs,
                });
            }
            ParallelExecutorIntrinsic::Wait => {
                if !has_expansion(&call.args) && !matches!(call.args.len(), 1..=3) {
                    return Err(self
                        .compile_error(
                            "wait accepts a job or futures, optional state and optional timeout",
                        )
                        .with_identifier("RunMat:wait:UnsupportedOptions"));
                }
                let args = self.compile_parallel_arguments(&call.args)?;
                let requested_outputs = call.requested_outputs.known_count().ok_or_else(|| {
                    self.compile_error(
                        "wait output count cannot be derived from an assignment destination",
                    )
                })?;
                self.emit(Instr::WaitFutures {
                    args,
                    requested_outputs,
                });
            }
        }
        if discards_single_result {
            self.emit(Instr::Pop);
        }
        Ok(true)
    }

    fn compile_scheduled_call(
        &mut self,
        call: &MirCall,
        builtin: &str,
        on_all: bool,
    ) -> Result<(), CompileError> {
        if !has_expansion(&call.args) && call.args.len() < 2 {
            return Err(self
                .compile_error(format!(
                    "{builtin} requires a function handle and output count"
                ))
                .with_identifier(format!("RunMat:{builtin}:NotEnoughInputs")));
        }
        let args = self.compile_parallel_arguments(&call.args)?;
        self.emit(Instr::ScheduleFeval { args, on_all });
        Ok(())
    }

    /// Push each argument's operands and return its argument specs. A member
    /// access, cell expansion or captured comma-separated list becomes one
    /// spec that the dispatch expands, as for an ordinary builtin call.
    fn compile_parallel_arguments(
        &mut self,
        arguments: &[MirCallArg],
    ) -> Result<Vec<ArgumentSpec>, CompileError> {
        let (specs, _) = self.mir_call_arg_specs(arguments)?;
        for argument in arguments {
            self.compile_mir_call_arg(argument)?;
        }
        Ok(specs)
    }
}

fn has_expansion(arguments: &[MirCallArg]) -> bool {
    arguments
        .iter()
        .any(|argument| !matches!(argument, MirCallArg::Single(_)))
}
