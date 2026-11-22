use super::{Bytecode, FunctionRegistry, Instr};

/// Exact paired instruction/component revision. This is transport provenance,
/// not executable or receiver authority; it is never a serialized body field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InstructionWireRevision {
    Legacy,
    DisplayFacts,
    #[default]
    AutomaticStatement,
    DirectSuperclasses,
}

impl InstructionWireRevision {
    const ALL: [Self; 4] = [
        Self::Legacy,
        Self::DisplayFacts,
        Self::AutomaticStatement,
        Self::DirectSuperclasses,
    ];

    /// Choose the paired wire for fresh compiler output. Imported artifacts
    /// must instead preserve their separately admitted original revision.
    pub fn for_compiled_instructions<'a>(
        mut instructions: impl Iterator<Item = &'a Instr>,
    ) -> Self {
        if instructions.any(|instruction| {
            matches!(
                instruction,
                Instr::RegisterClass {
                    direct_superclasses: Some(_),
                    ..
                }
            )
        }) {
            Self::DirectSuperclasses
        } else {
            Self::default()
        }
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

    pub const fn bytecode_schema(self) -> u16 {
        match self {
            Self::Legacy => 27,
            Self::DisplayFacts => 28,
            Self::AutomaticStatement => 33,
            Self::DirectSuperclasses => 34,
        }
    }

    pub const fn function_registry_schema(self) -> u16 {
        match self {
            Self::Legacy => 19,
            Self::DisplayFacts => 20,
            Self::AutomaticStatement => 25,
            Self::DirectSuperclasses => 26,
        }
    }

    pub fn validate_bytecode(self, bytecode: &Bytecode) -> Result<(), &'static str> {
        self.validate_instructions(&bytecode.instructions)?;
        for body in bytecode.bound_functions.values() {
            self.validate_instructions(&body.instructions)?;
        }
        self.validate_registry(&bytecode.function_registry)
    }

    pub fn validate_registry(self, registry: &FunctionRegistry) -> Result<(), &'static str> {
        for body in registry.functions.values() {
            self.validate_instructions(&body.instructions)?;
        }
        Ok(())
    }

    fn validate_instructions(self, instructions: &[Instr]) -> Result<(), &'static str> {
        for instruction in instructions {
            if matches!(
                instruction,
                Instr::CallLocalScriptSecret(..) | Instr::EmitLocalScriptSecretMask
            ) {
                return Err("interpreter transport cannot carry local script vault instructions");
            }
            if !matches!(self, Self::AutomaticStatement | Self::DirectSuperclasses)
                && matches!(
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
                )
            {
                return Err("older interpreter transport cannot carry automatic statement results");
            }
            if let Instr::RegisterClass {
                direct_superclasses: Some(_),
                ..
            } = instruction
            {
                if self != Self::DirectSuperclasses {
                    return Err("older interpreter transport cannot carry direct superclass lists");
                }
                instruction.class_parents()?;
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
