use crate::*;
const EXPRESSION: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "expr",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Regular-expression text.",
};
const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "NameValue",
    ty: BuiltinParamType::BoundedNameValuePairs(4),
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "DotExceptNewline, FreeSpacing, IgnoreCase, and Anchors options.",
};
const OUTPUTS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "pat",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Host pattern value.",
}];
const SIGNATURES: [BuiltinSignatureDescriptor; 2] = [
    BuiltinSignatureDescriptor {
        label: "pat = regexpPattern(expr)",
        inputs: &[EXPRESSION],
        outputs: &OUTPUTS,
    },
    BuiltinSignatureDescriptor {
        label: "pat = regexpPattern(expr,Name=Value)",
        inputs: &[EXPRESSION, OPTIONS],
        outputs: &OUTPUTS,
    },
];
pub const REGEXP_PATTERN_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.REGEXP_PATTERN.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:regexpPattern:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "regexpPattern: too many output arguments",
};
pub const REGEXP_PATTERN_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[REGEXP_PATTERN_ERROR_TOO_MANY_OUTPUTS],
};
pub const REGEXP_PATTERN_INTEGER_AUDIT: BuiltinIntegerAuditDescriptor = BuiltinIntegerAuditDescriptor {
    kind: BuiltinIntegerAuditKind::NotApplicable, canonical_builtin: None,
    notes: "The expression must be host text. Logical or scalar double 0/1 option values do not change expression placement. Integer and resident expressions reject without provider access.",
};
