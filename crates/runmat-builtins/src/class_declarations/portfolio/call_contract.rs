//! Call descriptions for the authored Portfolio stage. These are not
//! included in compiler, runtime, or documentation registration.

use crate::{
    BuiltinCatalogIdentity, BuiltinCompletionPolicy, BuiltinDescriptor, BuiltinErrorDescriptor,
    BuiltinOutputMode, BuiltinParamArity, BuiltinParamDescriptor, BuiltinParamType,
    BuiltinSignatureDescriptor,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortfolioCall {
    Constructor,
    GetBudget,
    GetAssetMoments,
    GetBounds,
    SetBounds,
    SetDefaultConstraints,
}

impl PortfolioCall {
    pub const STAGED: [Self; 6] = [
        Self::Constructor,
        Self::GetBudget,
        Self::GetAssetMoments,
        Self::GetBounds,
        Self::SetBounds,
        Self::SetDefaultConstraints,
    ];

    pub fn method_name(self) -> Option<&'static str> {
        self.identity().name.strip_prefix("Portfolio.")
    }

    pub const fn identity(self) -> BuiltinCatalogIdentity {
        BuiltinCatalogIdentity {
            name: match self {
                Self::Constructor => "Portfolio",
                Self::GetBudget => "Portfolio.getBudget",
                Self::GetAssetMoments => "Portfolio.getAssetMoments",
                Self::GetBounds => "Portfolio.getBounds",
                Self::SetBounds => "Portfolio.setBounds",
                Self::SetDefaultConstraints => "Portfolio.setDefaultConstraints",
            },
        }
    }

    pub const fn descriptor(self) -> &'static BuiltinDescriptor {
        match self {
            Self::Constructor => &CONSTRUCTOR,
            Self::GetBudget => &GET_BUDGET,
            Self::GetAssetMoments => &GET_MOMENTS,
            Self::GetBounds => &GET_BOUNDS,
            Self::SetBounds => &SET_BOUNDS,
            Self::SetDefaultConstraints => &SET_DEFAULTS,
        }
    }

    pub const fn output_error(self) -> &'static BuiltinErrorDescriptor {
        &TOO_MANY_OUTPUTS
    }
}

const PORTFOLIO: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "p",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "An authored Portfolio value.",
};
const PAIRS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "Name,Value",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Complete property names or documented aliases, and their values.",
};
const LOWER_BUDGET: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "LowerBudget",
    ty: BuiltinParamType::NumericScalar,
    description: "The authored lower budget, or [] when absent.",
    ..PORTFOLIO
};
const UPPER_BUDGET: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "UpperBudget",
    description: "The authored upper budget, or [] when absent.",
    ..LOWER_BUDGET
};
const ASSET_MEAN: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "AssetMean",
    ty: BuiltinParamType::NumericArray,
    description: "The authored asset means.",
    ..PORTFOLIO
};
const ASSET_COVAR: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "AssetCovar",
    description: "The authored covariance matrix.",
    ..ASSET_MEAN
};
const LOWER_BOUND: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "LowerBound",
    ty: BuiltinParamType::NumericArray,
    description: "The lower weights, or [] when absent.",
    ..PORTFOLIO
};
const UPPER_BOUND: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "UpperBound",
    description: "The upper weights, or [] when absent.",
    ..LOWER_BOUND
};
const CONSTRAINT_OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    description: "Optional BoundType and NumAssets name-value pairs.",
    ..PAIRS
};
const ASSET_COUNT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "NumAssets",
    ty: BuiltinParamType::IntegerScalar,
    arity: BuiltinParamArity::Optional,
    description: "The asset count of an unsized model.",
    ..PORTFOLIO
};
const TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.PORTFOLIO.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:Portfolio:TooManyOutputs"),
    when: "The requested output count exceeds the selected Portfolio call's outputs.",
    message: "Too many output arguments for the selected Portfolio call.",
};

const CONSTRUCTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "p = Portfolio",
            inputs: &[],
            outputs: &[PORTFOLIO],
        },
        BuiltinSignatureDescriptor {
            label: "p = Portfolio(Name,Value)",
            inputs: &[PAIRS],
            outputs: &[PORTFOLIO],
        },
        BuiltinSignatureDescriptor {
            label: "q = Portfolio(p,Name,Value)",
            inputs: &[PORTFOLIO, PAIRS],
            outputs: &[PORTFOLIO],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::HiddenInternal,
    errors: &[TOO_MANY_OUTPUTS],
};
const GET_BUDGET: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "[LowerBudget,UpperBudget] = getBudget(p)",
        inputs: &[PORTFOLIO],
        outputs: &[LOWER_BUDGET, UPPER_BUDGET],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[TOO_MANY_OUTPUTS],
};
const GET_MOMENTS: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "[AssetMean,AssetCovar] = getAssetMoments(p)",
        inputs: &[PORTFOLIO],
        outputs: &[ASSET_MEAN, ASSET_COVAR],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[TOO_MANY_OUTPUTS],
};
const GET_BOUNDS: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "[LowerBound,UpperBound] = getBounds(p)",
        inputs: &[PORTFOLIO],
        outputs: &[LOWER_BOUND, UPPER_BOUND],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[TOO_MANY_OUTPUTS],
};
const SET_BOUNDS: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "p = setBounds(p,LowerBound,Name,Value)",
            inputs: &[PORTFOLIO, LOWER_BOUND, CONSTRAINT_OPTIONS],
            outputs: &[PORTFOLIO],
        },
        BuiltinSignatureDescriptor {
            label: "p = setBounds(p,LowerBound,UpperBound,Name,Value)",
            inputs: &[PORTFOLIO, LOWER_BOUND, UPPER_BOUND, CONSTRAINT_OPTIONS],
            outputs: &[PORTFOLIO],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[TOO_MANY_OUTPUTS],
};
const SET_DEFAULTS: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "p = setDefaultConstraints(p,NumAssets)",
        inputs: &[PORTFOLIO, ASSET_COUNT],
        outputs: &[PORTFOLIO],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[TOO_MANY_OUTPUTS],
};
