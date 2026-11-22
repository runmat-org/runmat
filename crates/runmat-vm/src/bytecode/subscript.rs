use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BytecodeSubscriptSelector {
    Value,
    Colon,
    /// A prepared source argument whose contents become parentheses selectors.
    Expansion(runmat_runtime::call::arguments::ArgumentSpec),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BytecodeDottedInvokeArgument {
    Colon,
    Call(runmat_runtime::call::arguments::ArgumentSpec),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BytecodeSubscriptStep {
    Parentheses {
        selectors: Vec<BytecodeSubscriptSelector>,
    },
    Braces {
        selectors: Vec<BytecodeSubscriptSelector>,
    },
    Member(runmat_types::MemberName),
    DynamicMember,
    DottedInvoke {
        member: runmat_types::MemberName,
        arguments: Vec<BytecodeDottedInvokeArgument>,
        semantic_fallback: Option<std::sync::Arc<runmat_types::CallableIdentity>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        authored_arguments: Option<std::sync::Arc<runmat_types::AuthoredCallLayout>>,
    },
}

impl BytecodeSubscriptStep {
    pub(crate) fn has_authored_arguments(&self) -> bool {
        matches!(
            self,
            Self::DottedInvoke {
                authored_arguments: Some(_),
                ..
            }
        )
    }

    pub(crate) fn validate_authored_arguments(&self) -> Result<(), &'static str> {
        use runmat_runtime::call::arguments::ArgumentSpec;
        let Self::DottedInvoke {
            member,
            arguments,
            authored_arguments: Some(layout),
            ..
        } = self
        else {
            return Ok(());
        };
        if member.0 != "run" || layout.validate(arguments.len()).is_err() {
            return Err("invalid authored dotted-call argument positions");
        }
        if arguments.iter().any(|arg| {
            matches!(
                arg,
                BytecodeDottedInvokeArgument::Call(ArgumentSpec::Expansion(_))
            )
        }) || layout.named_pair_starts().iter().any(|&slot| {
            !matches!(
                arguments[slot],
                BytecodeDottedInvokeArgument::Call(ArgumentSpec::Single)
            )
        }) {
            return Err("authored dotted-call key and capture roles do not match their operands");
        }
        Ok(())
    }

    pub fn operand_count(&self) -> usize {
        match self {
            Self::Parentheses { selectors } | Self::Braces { selectors } => selectors
                .iter()
                .map(|selector| match selector {
                    BytecodeSubscriptSelector::Value => 1,
                    BytecodeSubscriptSelector::Colon => 0,
                    BytecodeSubscriptSelector::Expansion(spec) => spec.stack_operand_count(),
                })
                .sum(),
            Self::DynamicMember => 1,
            Self::DottedInvoke { arguments, .. } => arguments
                .iter()
                .map(|argument| match argument {
                    BytecodeDottedInvokeArgument::Colon => 0,
                    BytecodeDottedInvokeArgument::Call(spec) => spec.stack_operand_count(),
                })
                .sum(),
            Self::Member(_) => 0,
        }
    }
}
