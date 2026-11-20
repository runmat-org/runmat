use super::{Bytecode, FunctionRegistry, Instr};

/// Exact paired instruction/component revision. This is transport provenance,
/// not executable or receiver authority; it is never a serialized body field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InstructionWireRevision {
    Legacy,
    #[default]
    DisplayFacts,
}

impl InstructionWireRevision {
    pub fn from_pair(bytecode: u16, registry: u16) -> Option<Self> {
        match (bytecode, registry) {
            (27, 19) => Some(Self::Legacy),
            (28, 20) => Some(Self::DisplayFacts),
            _ => None,
        }
    }

    pub fn bytecode_schema(self) -> u16 {
        match self {
            Self::Legacy => 27,
            Self::DisplayFacts => 28,
        }
    }

    pub fn function_registry_schema(self) -> u16 {
        match self {
            Self::Legacy => 19,
            Self::DisplayFacts => 20,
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
            if self == Self::DisplayFacts {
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
