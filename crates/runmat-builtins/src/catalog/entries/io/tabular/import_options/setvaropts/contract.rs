use super::super::shared::{INVALID, OPTIONS, PAIRS, SELECTION, UPDATED};
use crate::*;

const NAME: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "name",
    ty: BuiltinParamType::PropertyName,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Variable option name.",
};
const VALUE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "value",
    ty: BuiltinParamType::PropertyValue,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Value for this option.",
};

pub const SETVAROPTS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "updatedOpts = setvaropts(opts, nameValuePairs...)",
            inputs: &[OPTIONS, NAME, VALUE, PAIRS],
            outputs: &UPDATED,
        },
        BuiltinSignatureDescriptor {
            label: "updatedOpts = setvaropts(opts, selection, nameValuePairs...)",
            inputs: &[OPTIONS, SELECTION, NAME, VALUE, PAIRS],
            outputs: &UPDATED,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[INVALID],
};
