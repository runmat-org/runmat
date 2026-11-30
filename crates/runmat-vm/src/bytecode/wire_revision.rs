use super::{Bytecode, BytecodeSubscriptStep, FunctionRegistry, Instr};

/// Exact paired instruction/component revision. This is transport provenance,
/// not executable or receiver authority; it is never a serialized body field.
/// Revisions are ordered: each one carries every instruction form of the
/// revisions before it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum InstructionWireRevision {
    Legacy,
    DisplayFacts,
    #[default]
    AutomaticStatement,
    DirectSuperclasses,
    // The unpublished free-only checkpoint and its dotted successor share
    // one authored-argument wire. Older stock pairs cannot carry either.
    AuthoredArguments,
    /// Parallel executor instructions (`parfeval`, `batch`, `parpool`, `gcp`,
    /// `fetchOutputs`, `fetchNext`) carry argument specs, so a member access
    /// or comma-separated list expands at dispatch. Earlier revisions carried
    /// a fixed operand count and cannot carry these instructions.
    ParallelArguments,
    /// Executable units whose functions carry ignored `~` input positions.
    /// The standalone bytecode codecs do not carry this revision.
    OrderedInputs,
}

impl InstructionWireRevision {
    const ALL: [Self; 7] = [
        Self::Legacy,
        Self::DisplayFacts,
        Self::AutomaticStatement,
        Self::DirectSuperclasses,
        Self::AuthoredArguments,
        Self::ParallelArguments,
        Self::OrderedInputs,
    ];

    /// Choose the paired wire for fresh compiler output. Imported artifacts
    /// must instead preserve their separately admitted original revision.
    pub fn for_compiled_instructions<'a>(instructions: impl Iterator<Item = &'a Instr>) -> Self {
        let mut revision = Self::default();
        for instruction in instructions {
            if subscript_steps(instruction)
                .iter()
                .any(BytecodeSubscriptStep::has_authored_arguments)
            {
                revision = revision.max(Self::AuthoredArguments);
            }
            match instruction {
                Instr::CallAuthoredFree { .. } => {
                    revision = revision.max(Self::AuthoredArguments);
                }
                Instr::RegisterClass {
                    direct_superclasses: Some(_),
                    ..
                } => {
                    revision = revision.max(Self::DirectSuperclasses);
                }
                _ if is_parallel_argument_instruction(instruction) => {
                    revision = revision.max(Self::ParallelArguments);
                }
                _ => {}
            }
        }
        revision
    }

    pub fn from_pair(bytecode: u16, registry: u16) -> Option<Self> {
        Self::from_bytecode(bytecode)
            .filter(|revision| revision.function_registry_schema() == registry)
    }

    pub(crate) fn from_bytecode(bytecode: u16) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|revision| revision.bytecode_schema() == bytecode)
    }

    /// Admit the complete set of components that describe executable function
    /// inputs. A valid standalone instruction pair does not authorize a
    /// different MIR body or VM frame layout in a compiler product.
    pub fn from_executable_revisions(
        revisions: &runmat_execution::ExecutableComponentRevisions,
    ) -> Option<Self> {
        let instruction = Self::from_pair(
            revisions.bytecode_schema,
            revisions.function_registry_schema,
        )?;
        let (mir, layout) = instruction.executable_layout_schemas();
        (revisions.mir_schema == mir && revisions.vm_layout_schema == layout).then_some(instruction)
    }

    /// Select the ordered-input pair when any compiled body carries ignored
    /// `~` positions. That pair is a superset of every earlier instruction wire.
    pub fn with_ordered_inputs(self, has_ordered_inputs: bool) -> Self {
        if has_ordered_inputs {
            Self::OrderedInputs
        } else {
            self
        }
    }

    /// The MIR and frame-layout component revisions that accompany this pair.
    /// Preserve these historical revisions when re-exporting an old product.
    pub fn executable_layout_schemas(self) -> (u16, u16) {
        match self {
            Self::Legacy
            | Self::DisplayFacts
            | Self::AutomaticStatement
            | Self::DirectSuperclasses
            | Self::AuthoredArguments
            | Self::ParallelArguments => (24, 5),
            Self::OrderedInputs => (runmat_mir::ORDERED_INPUT_MIR_SCHEMA_VERSION, 6),
        }
    }

    pub const fn bytecode_schema(self) -> u16 {
        match self {
            Self::Legacy => 27,
            Self::DisplayFacts => 28,
            Self::AutomaticStatement => 33,
            Self::DirectSuperclasses => 34,
            Self::AuthoredArguments => 35,
            Self::OrderedInputs => 38,
            Self::ParallelArguments => 37,
        }
    }

    pub const fn function_registry_schema(self) -> u16 {
        match self {
            Self::Legacy => 19,
            Self::DisplayFacts => 20,
            Self::AutomaticStatement => 25,
            Self::DirectSuperclasses => 26,
            Self::AuthoredArguments => 27,
            Self::OrderedInputs => 30,
            Self::ParallelArguments => 29,
        }
    }

    pub fn validate_bytecode(self, bytecode: &Bytecode) -> Result<(), &'static str> {
        self.validate_instructions(&bytecode.instructions)?;
        for body in bytecode.bound_functions.values() {
            self.validate_body(body)?;
        }
        self.validate_registry(&bytecode.function_registry)
    }

    pub fn validate_registry(self, registry: &FunctionRegistry) -> Result<(), &'static str> {
        for body in registry.functions.values() {
            self.validate_body(body)?;
        }
        Ok(())
    }

    fn validate_body(self, body: &super::FunctionBytecode) -> Result<(), &'static str> {
        if self < Self::OrderedInputs && body.ordered_inputs.is_some() {
            return Err("legacy bytecode cannot carry a checked ordered input declaration");
        }
        body.verify_ordered_inputs()?;
        self.validate_instructions(&body.instructions)
    }

    fn validate_instructions(self, instructions: &[Instr]) -> Result<(), &'static str> {
        for instruction in instructions {
            if matches!(
                instruction,
                Instr::CallLocalScriptSecret(..) | Instr::EmitLocalScriptSecretMask
            ) {
                return Err("interpreter transport cannot carry local script vault instructions");
            }
            if self < Self::AutomaticStatement
                && matches!(
                    instruction,
                    Instr::CallAutomaticStatement { .. }
                        | Instr::PublishAutomaticStatement { .. }
                        | Instr::FetchOutputs {
                            automatic_statement: true,
                            ..
                        }
                        | Instr::ReadSubscriptPath {
                            context: runmat_types::ObjectIndexingContext::AutomaticStatement,
                            ..
                        }
                        | Instr::CaptureSubscriptPath {
                            context: runmat_types::ObjectIndexingContext::AutomaticStatement,
                            ..
                        }
                )
            {
                return Err("older interpreter transport cannot carry automatic statement results");
            }
            if let Instr::RegisterClass {
                direct_superclasses: Some(_),
                ..
            } = instruction
            {
                if self < Self::DirectSuperclasses {
                    return Err("older interpreter transport cannot carry direct superclass lists");
                }
                instruction.class_parents()?;
            }
            if let Instr::CallAuthoredFree { .. } = instruction {
                if self < Self::AuthoredArguments {
                    return Err(
                        "older interpreter transport cannot carry authored free-call arguments",
                    );
                }
                instruction.validate_authored_free_call()?;
            }
            let steps = subscript_steps(instruction);
            if steps
                .iter()
                .any(BytecodeSubscriptStep::has_authored_arguments)
            {
                if self < Self::AuthoredArguments {
                    return Err(
                        "older interpreter transport cannot carry authored dotted-call arguments",
                    );
                }
                let [step] = steps else {
                    return Err("authored dotted arguments require a single prepared invocation");
                };
                if !matches!(
                    instruction,
                    Instr::ReadSubscriptPath { .. } | Instr::CaptureSubscriptPath { .. }
                ) {
                    return Err("authored dotted arguments cannot occur in a receiver prefix");
                }
                step.validate_authored_arguments()?;
            }
            if self < Self::ParallelArguments && is_parallel_argument_instruction(instruction) {
                return Err(
                    "older interpreter transport cannot carry parallel executor argument specs",
                );
            }
            if self > Self::Legacy {
                continue;
            }
            if let Instr::RegisterClass {
                display,
                properties,
                methods,
                ..
            } = instruction
            {
                if display.is_some()
                    || properties.iter().any(|property| {
                        property.is_hidden.is_some() || property.is_abstract.is_some()
                    })
                    || methods.iter().any(|method| method.display.is_some())
                {
                    return Err(
                        "legacy bytecode 27/function registry 19 cannot carry class display facts",
                    );
                }
            }
        }
        Ok(())
    }
}

fn is_parallel_argument_instruction(instruction: &Instr) -> bool {
    matches!(
        instruction,
        Instr::ScheduleFeval { .. }
            | Instr::SubmitBatch { .. }
            | Instr::SubmitJob { .. }
            | Instr::EnsurePool(_)
            | Instr::CurrentPool(_)
            | Instr::FetchOutputs { .. }
            | Instr::FetchNext { .. }
            | Instr::WaitFutures { .. }
    )
}

fn subscript_steps(instruction: &Instr) -> &[BytecodeSubscriptStep] {
    match instruction {
        Instr::ReadSubscriptPath { steps, .. } | Instr::CaptureSubscriptPath { steps, .. } => steps,
        Instr::BeginSubscriptEndReceiver { prefix } => prefix,
        _ => &[],
    }
}
