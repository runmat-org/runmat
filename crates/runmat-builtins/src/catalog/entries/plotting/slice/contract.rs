use crate::*;

pub const SLICE_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "too-many-outputs",
    identifier: Some("RunMat:slice:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "slice returns at most one output",
};

const OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "s",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The native Surface object created for the slice.",
}];
const INPUTS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "args", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Variadic,
    default: None, description: "Optional leading axes; optional X,Y,Z; V,xslice,yslice,zslice; optional interpolation method. See the supported host forms and limits.",
}];
const SIGNATURES: [BuiltinSignatureDescriptor; 4] = [
    BuiltinSignatureDescriptor {
        label: "s = slice(V,xslice,yslice,zslice)",
        inputs: &INPUTS,
        outputs: &OUTPUT,
    },
    BuiltinSignatureDescriptor {
        label: "s = slice(X,Y,Z,V,xslice,yslice,zslice)",
        inputs: &INPUTS,
        outputs: &OUTPUT,
    },
    BuiltinSignatureDescriptor {
        label: "s = slice(___,method)",
        inputs: &INPUTS,
        outputs: &OUTPUT,
    },
    BuiltinSignatureDescriptor {
        label: "s = slice(ax,___)",
        inputs: &INPUTS,
        outputs: &OUTPUT,
    },
];
pub const SLICE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[SLICE_ERROR_TOO_MANY_OUTPUTS],
};
