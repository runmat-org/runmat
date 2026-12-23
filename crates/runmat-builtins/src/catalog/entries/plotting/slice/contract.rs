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
const fn input(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
        description,
    }
}

const AX: BuiltinParamDescriptor = BuiltinParamDescriptor {
    ty: BuiltinParamType::AxesHandle,
    ..input("ax", "Target axes.")
};
const X: BuiltinParamDescriptor = input("X", "Grid x coordinates.");
const Y: BuiltinParamDescriptor = input("Y", "Grid y coordinates.");
const Z: BuiltinParamDescriptor = input("Z", "Grid z coordinates.");
const V: BuiltinParamDescriptor = input("V", "Volume samples.");
const SX: BuiltinParamDescriptor = input("xslice", "Slice x coordinates.");
const SY: BuiltinParamDescriptor = input("yslice", "Slice y coordinates.");
const SZ: BuiltinParamDescriptor = input("zslice", "Slice z coordinates.");
const METHOD: BuiltinParamDescriptor = BuiltinParamDescriptor {
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Optional,
    default: Some("linear"),
    ..input("method", "Interpolation method.")
};
const SIGNATURES: [BuiltinSignatureDescriptor; 4] = [
    BuiltinSignatureDescriptor {
        label: "s = slice(V,xslice,yslice,zslice[,method])",
        inputs: &[V, SX, SY, SZ, METHOD],
        outputs: &OUTPUT,
    },
    BuiltinSignatureDescriptor {
        label: "s = slice(X,Y,Z,V,xslice,yslice,zslice[,method])",
        inputs: &[X, Y, Z, V, SX, SY, SZ, METHOD],
        outputs: &OUTPUT,
    },
    BuiltinSignatureDescriptor {
        label: "s = slice(ax,V,xslice,yslice,zslice[,method])",
        inputs: &[AX, V, SX, SY, SZ, METHOD],
        outputs: &OUTPUT,
    },
    BuiltinSignatureDescriptor {
        label: "s = slice(ax,X,Y,Z,V,xslice,yslice,zslice[,method])",
        inputs: &[AX, X, Y, Z, V, SX, SY, SZ, METHOD],
        outputs: &OUTPUT,
    },
];
pub const SLICE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[SLICE_ERROR_TOO_MANY_OUTPUTS],
};
