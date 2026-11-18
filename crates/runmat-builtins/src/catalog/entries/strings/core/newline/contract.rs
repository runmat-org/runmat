use crate::*;
const OUTPUTS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "c",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "1-by-1 character array containing a line feed.",
}];
const SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "c = newline",
    inputs: &[],
    outputs: &OUTPUTS,
}];
pub const NEWLINE_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.NEWLINE.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:newline:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "newline: too many output arguments",
};
pub const NEWLINE_ERROR_CHARACTER_OUTPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.NEWLINE.CHARACTER_OUTPUT",
    identifier: Some("RunMat:newline:CharacterOutput"),
    when: "The selected host cannot allocate or publish the character output.",
    message: "newline: character output allocation failed",
};
pub const NEWLINE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        NEWLINE_ERROR_TOO_MANY_OUTPUTS,
        NEWLINE_ERROR_CHARACTER_OUTPUT,
    ],
};
