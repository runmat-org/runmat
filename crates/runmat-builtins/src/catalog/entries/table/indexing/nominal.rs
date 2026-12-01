//! Legacy nominal read methods; these identities do not create global aliases.
use crate::*;

mod documentation;
use documentation::{
    ADDLEVELS_DOCUMENTATION, DROPLEVELS_DOCUMENTATION, GETLABELS_DOCUMENTATION,
    GETLEVELS_DOCUMENTATION, ISLEVEL_DOCUMENTATION, ISUNDEFINED_DOCUMENTATION,
    LEVELCOUNTS_DOCUMENTATION, MERGELEVELS_DOCUMENTATION, REORDERLEVELS_DOCUMENTATION,
    SETLABELS_DOCUMENTATION, SUBSREF_DOCUMENTATION,
};

const A: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "A",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A legacy nominal array.",
};
const QUERY: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "levels",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Character, string or cell array of character-vector level labels.",
};
const MEMBERSHIP: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "tf",
    ty: BuiltinParamType::LogicalArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "True for each label in the dictionary, including unused levels.",
};
const UPDATED: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "B",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Nominal array with the original observation shape and the updated dictionary.",
};
const S: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "S",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Standard subscript structure or structure array.",
};
const LABELS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "labels",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Row cell array of character-vector level labels.",
};
const LEVELS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "L",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Row nominal array with one observation per declared level.",
};
const DIMENSION: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "dim",
    ty: BuiltinParamType::NumericScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Positive single or double integer selecting a dimension.",
};
const COUNTS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "C",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description:
        "Double array with one count for each declared level along the selected dimension.",
};
const UNDEFINED: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "tf",
    ty: BuiltinParamType::LogicalArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Logical array with the same size as A, true for undefined observations.",
};
const OUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "out",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Selected nominal array or the result of a declared method path.",
};
const ERRORS: &[BuiltinErrorDescriptor] = &[
    super::super::shared::TABLE_ERROR_INVALID_ARGUMENT,
    super::super::shared::TABLE_ERROR_INVALID_INDEX,
    super::super::shared::TABLE_ERROR_INVALID_VARIABLE,
];
const GETLABELS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "labels = nominal.getlabels(A)",
        inputs: &[A],
        outputs: &[LABELS],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: ERRORS,
};
const ISLEVEL_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "tf = islevel(levels, A)",
        inputs: &[QUERY, A],
        outputs: &[MEMBERSHIP],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: ERRORS,
};
const DROPLEVELS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "B = nominal.droplevels(A)",
            inputs: &[A],
            outputs: &[UPDATED],
        },
        BuiltinSignatureDescriptor {
            label: "B = nominal.droplevels(A, oldlevels)",
            inputs: &[
                A,
                BuiltinParamDescriptor {
                    name: "oldlevels",
                    ..QUERY
                },
            ],
            outputs: &[UPDATED],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: ERRORS,
};
const ADDLEVELS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "B = nominal.addlevels(A, newlevels)",
        inputs: &[
            A,
            BuiltinParamDescriptor {
                name: "newlevels",
                ..QUERY
            },
        ],
        outputs: &[UPDATED],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: ERRORS,
};
const MERGELEVELS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "B = nominal.mergelevels(A, oldlevels)",
            inputs: &[
                A,
                BuiltinParamDescriptor {
                    name: "oldlevels",
                    ..QUERY
                },
            ],
            outputs: &[UPDATED],
        },
        BuiltinSignatureDescriptor {
            label: "B = nominal.mergelevels(A, oldlevels, newlevel)",
            inputs: &[
                A,
                BuiltinParamDescriptor {
                    name: "oldlevels",
                    ..QUERY
                },
                BuiltinParamDescriptor {
                    name: "newlevel",
                    ..QUERY
                },
            ],
            outputs: &[UPDATED],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: ERRORS,
};
const REORDERLEVELS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "B = nominal.reorderlevels(A, newlevels)",
        inputs: &[
            A,
            BuiltinParamDescriptor {
                name: "newlevels",
                ..QUERY
            },
        ],
        outputs: &[UPDATED],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: ERRORS,
};
const SETLABELS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "B = nominal.setlabels(A, labels)",
            inputs: &[
                A,
                BuiltinParamDescriptor {
                    name: "labels",
                    ..QUERY
                },
            ],
            outputs: &[UPDATED],
        },
        BuiltinSignatureDescriptor {
            label: "B = nominal.setlabels(A, labels, levels)",
            inputs: &[
                A,
                BuiltinParamDescriptor {
                    name: "labels",
                    ..QUERY
                },
                QUERY,
            ],
            outputs: &[UPDATED],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: ERRORS,
};
const GETLEVELS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "L = nominal.getlevels(A)",
        inputs: &[A],
        outputs: &[LEVELS],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: ERRORS,
};
const LEVELCOUNTS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "C = nominal.levelcounts(A)",
            inputs: &[A],
            outputs: &[COUNTS],
        },
        BuiltinSignatureDescriptor {
            label: "C = nominal.levelcounts(A, dim)",
            inputs: &[A, DIMENSION],
            outputs: &[COUNTS],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: ERRORS,
};
const ISUNDEFINED_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "tf = nominal.isundefined(A)",
        inputs: &[A],
        outputs: &[UNDEFINED],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: ERRORS,
};
const SUBSREF_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "out = nominal.subsref(A, S)",
        inputs: &[A, S],
        outputs: &[OUT],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: ERRORS,
};

pub(super) const GETLABELS_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "nominal.getlabels",
    GETLABELS_DOCUMENTATION,
    &GETLABELS_DESCRIPTOR,
    super::inference::nominal_getlabels,
    false,
    &[],
);
pub(super) const GETLEVELS_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "nominal.getlevels",
    GETLEVELS_DOCUMENTATION,
    &GETLEVELS_DESCRIPTOR,
    super::inference::nominal_getlevels,
    false,
    &[],
);
pub(super) const ISLEVEL_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "islevel",
    ISLEVEL_DOCUMENTATION,
    &ISLEVEL_DESCRIPTOR,
    super::inference::nominal_islevel,
    false,
    &[],
);
pub(super) const DROPLEVELS_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "nominal.droplevels",
    DROPLEVELS_DOCUMENTATION,
    &DROPLEVELS_DESCRIPTOR,
    super::inference::nominal_droplevels,
    false,
    &[],
);
pub(super) const ADDLEVELS_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "nominal.addlevels",
    ADDLEVELS_DOCUMENTATION,
    &ADDLEVELS_DESCRIPTOR,
    super::inference::nominal_addlevels,
    false,
    &[],
);
pub(super) const SETLABELS_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "nominal.setlabels",
    SETLABELS_DOCUMENTATION,
    &SETLABELS_DESCRIPTOR,
    super::inference::nominal_setlabels,
    false,
    &[],
);
pub(super) const LEVELCOUNTS_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "nominal.levelcounts",
    LEVELCOUNTS_DOCUMENTATION,
    &LEVELCOUNTS_DESCRIPTOR,
    super::inference::nominal_levelcounts,
    false,
    &[],
);
pub(super) const ISUNDEFINED_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "nominal.isundefined",
    ISUNDEFINED_DOCUMENTATION,
    &ISUNDEFINED_DESCRIPTOR,
    super::inference::nominal_isundefined,
    false,
    &[],
);
pub(super) const SUBSREF_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "nominal.subsref",
    SUBSREF_DOCUMENTATION,
    &SUBSREF_DESCRIPTOR,
    super::inference::nominal_subsref,
    false,
    &[],
);
pub(super) const MERGELEVELS_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "nominal.mergelevels",
    MERGELEVELS_DOCUMENTATION,
    &MERGELEVELS_DESCRIPTOR,
    super::inference::nominal_mergelevels,
    false,
    &[],
);
pub(super) const REORDERLEVELS_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "nominal.reorderlevels",
    REORDERLEVELS_DOCUMENTATION,
    &REORDERLEVELS_DESCRIPTOR,
    super::inference::nominal_reorderlevels,
    false,
    &[],
);
