use crate::*;

const TEXT_OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "text",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Host text result.",
}];
const LOGICAL_OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "tf",
    ty: BuiltinParamType::LogicalArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Host logical scalar.",
}];
const NO_INPUTS: [BuiltinParamDescriptor; 0] = [];
const VERSION_OPTION: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "option",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "-release, -description, or -java.",
}];
const VER_INPUTS: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        name: "product",
        ty: BuiltinParamType::StringScalar,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Product name.",
    },
    BuiltinParamDescriptor {
        name: "requiredVersion",
        ty: BuiltinParamType::StringScalar,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Version to compare.",
    },
];
const VERSION_SIGNATURES: [BuiltinSignatureDescriptor; 2] = [
    BuiltinSignatureDescriptor {
        label: "v = version",
        inputs: &NO_INPUTS,
        outputs: &TEXT_OUTPUT,
    },
    BuiltinSignatureDescriptor {
        label: "v = version(option)",
        inputs: &VERSION_OPTION,
        outputs: &TEXT_OUTPUT,
    },
];
const ISDEPLOYED_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "tf = isdeployed",
    inputs: &NO_INPUTS,
    outputs: &LOGICAL_OUTPUT,
}];
const VER_LESS_THAN_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "tf = verLessThan(product, requiredVersion)",
    inputs: &VER_INPUTS,
    outputs: &LOGICAL_OUTPUT,
}];

pub const VERSION_INVALID_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.VERSION.INVALID_INPUT",
    identifier: Some("RunMat:runtimeCompat:InvalidInput"),
    when: "Argument count, text control, or option is invalid.",
    message: "version: expected zero or one supported text option",
};
pub const ISDEPLOYED_INVALID_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.ISDEPLOYED.INVALID_INPUT",
    identifier: Some("RunMat:runtimeCompat:InvalidInput"),
    when: "Any input argument is supplied.",
    message: "isdeployed: expected no input arguments",
};
pub const VER_LESS_THAN_INVALID_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.VER_LESS_THAN.INVALID_INPUT",
    identifier: Some("RunMat:runtimeCompat:InvalidInput"),
    when: "A product or version control is not a text scalar.",
    message: "runtime compatibility helper: expected text scalar",
};
pub const VERSION_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &VERSION_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[VERSION_INVALID_INPUT],
};
pub const ISDEPLOYED_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &ISDEPLOYED_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[ISDEPLOYED_INVALID_INPUT],
};
pub const VER_LESS_THAN_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &VER_LESS_THAN_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[VER_LESS_THAN_INVALID_INPUT],
};

pub const ISDEPLOYED_INTEGER_AUDIT: BuiltinIntegerAuditDescriptor = BuiltinIntegerAuditDescriptor {
    kind: BuiltinIntegerAuditKind::NotApplicable,
    canonical_builtin: None,
    notes: "No inputs; no integer data, controls, outputs, or provider surface.",
};
pub const VERSION_INTEGER_AUDIT: BuiltinIntegerAuditDescriptor = BuiltinIntegerAuditDescriptor {
    kind: BuiltinIntegerAuditKind::NotApplicable, canonical_builtin: None,
    notes: "Only a documented text option is accepted; integer and resident inputs reject before provider access.",
};
pub const VER_LESS_THAN_INTEGER_AUDIT: BuiltinIntegerAuditDescriptor =
    BuiltinIntegerAuditDescriptor {
        kind: BuiltinIntegerAuditKind::NotApplicable,
        canonical_builtin: None,
        notes:
            "Only two text controls are accepted; native integers are not version-number aliases.",
    };

pub(super) const COMPUTER_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "[platform,maxsize,endian] = computer()",
            inputs: &[],
            outputs: &[
                BuiltinParamDescriptor {
                    name: "platform",
                    ..TEXT_OUTPUT[0]
                },
                BuiltinParamDescriptor {
                    name: "maxsize",
                    ty: BuiltinParamType::NumericScalar,
                    description: "Element limit.",
                    ..TEXT_OUTPUT[0]
                },
                BuiltinParamDescriptor {
                    name: "endian",
                    description: "Byte order.",
                    ..TEXT_OUTPUT[0]
                },
            ],
        },
        BuiltinSignatureDescriptor {
            label: "arch = computer('arch')",
            inputs: &[BuiltinParamDescriptor {
                description: "Architecture selector.",
                ..VERSION_OPTION[0]
            }],
            outputs: &TEXT_OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    errors: &[BuiltinErrorDescriptor {
        code: "RM.COMPUTER.INVALID_INPUT",
        identifier: Some("RunMat:computer:InvalidArgument"),
        when: "The option or requested output count is invalid.",
        message: "computer: expected no inputs or 'arch' with one output",
    }],
    ..VERSION_DESCRIPTOR
};

const PRODUCT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "product",
    description: "Product name or toolbox folder.",
    ..VERSION_OPTION[0]
};
const PRODUCTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "products",
    ty: BuiltinParamType::Any,
    description: "Installed product records with Name, Version, Release and Date fields.",
    ..TEXT_OUTPUT[0]
}];
pub const VER_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "products = ver()",
            inputs: &[],
            outputs: PRODUCTS,
        },
        BuiltinSignatureDescriptor {
            label: "products = ver(product)",
            inputs: &[PRODUCT],
            outputs: PRODUCTS,
        },
    ],
    errors: &[BuiltinErrorDescriptor {
        code: "RM.VER.INVALID_INPUT",
        identifier: Some("RunMat:ver:InvalidArgument"),
        when: "The product is not a text scalar or the argument count is invalid.",
        message: "ver: expected zero inputs or a product name",
    }],
    ..VERSION_DESCRIPTOR
};
pub const LICENSE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "tf = license('test', feature)",
        inputs: &[
            BuiltinParamDescriptor {
                description: "The test operation.",
                ..VERSION_OPTION[0]
            },
            BuiltinParamDescriptor {
                name: "feature",
                description: "License feature name.",
                ..VERSION_OPTION[0]
            },
        ],
        outputs: &LOGICAL_OUTPUT,
    }],
    errors: &[BuiltinErrorDescriptor {
        code: "RM.LICENSE.INVALID_INPUT",
        identifier: Some("RunMat:license:InvalidArgument"),
        when: "The operation or feature name is invalid.",
        message: "license: expected 'test' and a feature name",
    }],
    ..VERSION_DESCRIPTOR
};

const PATH_OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "path",
    ty: BuiltinParamType::Any,
    description: "Path as a character vector.",
    ..TEXT_OUTPUT[0]
}];
const HOST_NUMBER: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "n",
    ty: BuiltinParamType::NumericScalar,
    description: "Host query result.",
    ..TEXT_OUTPUT[0]
}];

pub const TOOLBOXDIR_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "toolboxdir(toolboxName)",
        inputs: &[BuiltinParamDescriptor {
            name: "toolboxName",
            description:
                "The result is a path. Use isfolder to check whether the toolbox is installed.",
            ..VERSION_OPTION[0]
        }],
        outputs: &PATH_OUTPUT,
    }],
    errors: &[BuiltinErrorDescriptor {
        code: "RM.TOOLBOXDIR.INVALID_INPUT",
        identifier: Some("RunMat:toolboxdir:InvalidArgument"),
        when: "The request is invalid or unavailable.",
        message: "toolboxdir: invalid request",
    }],
    ..VERSION_DESCRIPTOR
};

pub const DOCROOT_DESCRIPTOR:BuiltinDescriptor=BuiltinDescriptor{
 signatures:&[BuiltinSignatureDescriptor{label:"p = docroot",inputs:&[],outputs:&PATH_OUTPUT},BuiltinSignatureDescriptor{label:"docroot(folder)",inputs:&[BuiltinParamDescriptor{name:"folder",description:"The default path is the help folder under the installation root. Pass an absolute path to change it for the current session.",..VERSION_OPTION[0]}],outputs:&PATH_OUTPUT}],
 errors:&[BuiltinErrorDescriptor{code:"RM.DOCROOT.INVALID_INPUT",identifier:Some("RunMat:docroot:InvalidArgument"),when:"The request is invalid or unavailable.",message:"docroot: invalid request"}],
 ..VERSION_DESCRIPTOR
};

pub const FEATURE_DESCRIPTOR:BuiltinDescriptor=BuiltinDescriptor{
 signatures:&[BuiltinSignatureDescriptor{label:"feature(query)",inputs:&[BuiltinParamDescriptor{name:"query",description:"Use getpid on native hosts for the process ID. numcores reports the available parallelism when the host provides it. Other queries raise an error.",..VERSION_OPTION[0]}],outputs:&HOST_NUMBER}],
 errors:&[BuiltinErrorDescriptor{code:"RM.FEATURE.INVALID_INPUT",identifier:Some("RunMat:feature:InvalidArgument"),when:"The request is invalid or unavailable.",message:"feature: invalid request"}],
 ..VERSION_DESCRIPTOR
};
