use super::{Bytecode, BytecodeSubscriptStep, FunctionRegistry, Instr};

/// Exact paired instruction/component revision. This is transport provenance,
/// not executable or receiver authority; it is never a serialized body field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InstructionWireRevision {
    Legacy,
    DisplayFacts,
    #[default]
    AutomaticStatement,
    DirectSuperclasses,
    // The unpublished free-only checkpoint and its dotted successor share
    // one authored-argument wire. Older stock pairs cannot carry either.
    AuthoredArguments,
    /// Reserved compiler-product pairing. Public matching and the standalone
    /// bytecode codecs do not admit this revision.
    OrderedInputs,
}

impl InstructionWireRevision {
    const ALL: [Self; 5] = [
        Self::Legacy,
        Self::DisplayFacts,
        Self::AutomaticStatement,
        Self::DirectSuperclasses,
        Self::AuthoredArguments,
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
                return Self::AuthoredArguments;
            }
            match instruction {
                Instr::CallAuthoredFree { .. } => return Self::AuthoredArguments,
                Instr::RegisterClass {
                    direct_superclasses: Some(_),
                    ..
                } => {
                    revision = Self::DirectSuperclasses;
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

    pub(crate) fn staged_ordered_executable(
        revisions: &runmat_execution::ExecutableComponentRevisions,
    ) -> Option<Self> {
        let revision = Self::OrderedInputs;
        let (mir, layout) = revision.executable_layout_schemas();
        (revisions.mir_schema == mir
            && revisions.vm_layout_schema == layout
            && revisions.bytecode_schema == revision.bytecode_schema()
            && revisions.function_registry_schema == revision.function_registry_schema())
        .then_some(revision)
    }

    /// The MIR and frame-layout component revisions that accompany this pair.
    /// Preserve these historical revisions when re-exporting an old product.
    pub fn executable_layout_schemas(self) -> (u16, u16) {
        match self {
            Self::Legacy
            | Self::DisplayFacts
            | Self::AutomaticStatement
            | Self::DirectSuperclasses
            | Self::AuthoredArguments => (24, 5),
            Self::OrderedInputs => (25, 6),
        }
    }

    pub const fn bytecode_schema(self) -> u16 {
        match self {
            Self::Legacy => 27,
            Self::DisplayFacts => 28,
            Self::AutomaticStatement => 33,
            Self::DirectSuperclasses => 34,
            Self::AuthoredArguments => 35,
            Self::OrderedInputs => 36,
        }
    }

    pub const fn function_registry_schema(self) -> u16 {
        match self {
            Self::Legacy => 19,
            Self::DisplayFacts => 20,
            Self::AutomaticStatement => 25,
            Self::DirectSuperclasses => 26,
            Self::AuthoredArguments => 27,
            Self::OrderedInputs => 28,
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
        if self != Self::OrderedInputs && body.ordered_inputs.is_some() {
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
            if !matches!(
                self,
                Self::AutomaticStatement
                    | Self::DirectSuperclasses
                    | Self::AuthoredArguments
                    | Self::OrderedInputs
            ) && matches!(
                instruction,
                Instr::CallAutomaticStatement { .. }
                    | Instr::PublishAutomaticStatement { .. }
                    | Instr::ReadSubscriptPath {
                        context: runmat_types::ObjectIndexingContext::AutomaticStatement,
                        ..
                    }
                    | Instr::CaptureSubscriptPath {
                        context: runmat_types::ObjectIndexingContext::AutomaticStatement,
                        ..
                    }
            ) {
                return Err("older interpreter transport cannot carry automatic statement results");
            }
            if let Instr::RegisterClass {
                direct_superclasses: Some(_),
                ..
            } = instruction
            {
                if !matches!(
                    self,
                    Self::DirectSuperclasses | Self::AuthoredArguments | Self::OrderedInputs
                ) {
                    return Err("older interpreter transport cannot carry direct superclass lists");
                }
                instruction.class_parents()?;
            }
            if let Instr::CallAuthoredFree { .. } = instruction {
                if !matches!(self, Self::AuthoredArguments | Self::OrderedInputs) {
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
                if !matches!(self, Self::AuthoredArguments | Self::OrderedInputs) {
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
            if self != Self::Legacy {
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

fn subscript_steps(instruction: &Instr) -> &[BytecodeSubscriptStep] {
    match instruction {
        Instr::ReadSubscriptPath { steps, .. } | Instr::CaptureSubscriptPath { steps, .. } => steps,
        Instr::BeginSubscriptEndReceiver { prefix } => prefix,
        _ => &[],
    }
}
