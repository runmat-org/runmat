use super::super::descriptor::{ENVIRONMENT, FOREIGN_ERRORS};
use crate::*;

const PYENV_SIGNATURES: &[BuiltinSignatureDescriptor] = &[
    BuiltinSignatureDescriptor {
        label: "environment = pyenv()",
        inputs: &[],
        outputs: ENVIRONMENT,
    },
    BuiltinSignatureDescriptor {
        label: "environment = pyenv(name, value, ...)",
        inputs: &[super::super::descriptor::PAIRS],
        outputs: ENVIRONMENT,
    },
];

pub const PYENV_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: PYENV_SIGNATURES,
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: FOREIGN_ERRORS,
};
