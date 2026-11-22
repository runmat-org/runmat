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
    SetAssetList,
    SetInitPort,
    SetCosts,
    GetCosts,
    EstimatePortRisk,
    EstimatePortReturn,
    EstimatePortMoments,
    EstimateFrontierLimits,
    EstimateFrontier,
    EstimateFrontierByReturn,
    EstimateFrontierByRisk,
}

impl PortfolioCall {
    pub const STAGED: [Self; 17] = [
        Self::Constructor,
        Self::GetBudget,
        Self::GetAssetMoments,
        Self::GetBounds,
        Self::SetBounds,
        Self::SetDefaultConstraints,
        Self::SetAssetList,
        Self::SetInitPort,
        Self::SetCosts,
        Self::GetCosts,
        Self::EstimatePortRisk,
        Self::EstimatePortReturn,
        Self::EstimatePortMoments,
        Self::EstimateFrontierLimits,
        Self::EstimateFrontier,
        Self::EstimateFrontierByReturn,
        Self::EstimateFrontierByRisk,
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
                Self::SetAssetList => "Portfolio.setAssetList",
                Self::SetInitPort => "Portfolio.setInitPort",
                Self::SetCosts => "Portfolio.setCosts",
                Self::GetCosts => "Portfolio.getCosts",
                Self::EstimatePortRisk => "Portfolio.estimatePortRisk",
                Self::EstimatePortReturn => "Portfolio.estimatePortReturn",
                Self::EstimatePortMoments => "Portfolio.estimatePortMoments",
                Self::EstimateFrontierLimits => "Portfolio.estimateFrontierLimits",
                Self::EstimateFrontier => "Portfolio.estimateFrontier",
                Self::EstimateFrontierByReturn => "Portfolio.estimateFrontierByReturn",
                Self::EstimateFrontierByRisk => "Portfolio.estimateFrontierByRisk",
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
            Self::SetAssetList => &SET_ASSET_LIST,
            Self::SetInitPort => &SET_INIT_PORT,
            Self::SetCosts => &SET_COSTS,
            Self::GetCosts => &GET_COSTS,
            Self::EstimatePortRisk => &ESTIMATE_RISK,
            Self::EstimatePortReturn => &ESTIMATE_RETURN,
            Self::EstimatePortMoments => &ESTIMATE_MOMENTS,
            Self::EstimateFrontierLimits => &FRONTIER_LIMITS,
            Self::EstimateFrontier => &FRONTIER_GRID,
            Self::EstimateFrontierByReturn => &FRONTIER_BY_RETURN,
            Self::EstimateFrontierByRisk => &FRONTIER_BY_RISK,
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
const ASSET_IDENTIFIERS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "AssetList",
    description: "Asset names as a text vector, cell row or separate text arguments.",
    ..PAIRS
};
const INITIAL_HOLDINGS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "InitPort",
    ty: BuiltinParamType::NumericArray,
    description: "The initial portfolio weights in asset order.",
    ..PORTFOLIO
};
const BUY_COST: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "BuyCost",
    description: "The proportional purchase cost per asset.",
    ..INITIAL_HOLDINGS
};
const SELL_COST: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "SellCost",
    description: "The proportional sale cost per asset.",
    ..BUY_COST
};
const PORT_WEIGHTS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "pwgt",
    ty: BuiltinParamType::NumericArray,
    description: "The real double weight matrix, with one portfolio per column.",
    ..PORTFOLIO
};
const PORT_RISK: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "prsk",
    description: "A column of standard deviations in input portfolio order.",
    ..PORT_WEIGHTS
};
const PORT_RETURN: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "pret",
    description: "A column of expected portfolio returns in input portfolio order.",
    ..PORT_WEIGHTS
};
const PURCHASES: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "pbuy",
    description: "Purchases by asset and solution, relative to the starting holdings.",
    ..PORT_WEIGHTS
};
const SALES: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "psell",
    description: "Sales by asset and solution, relative to the starting holdings.",
    ..PORT_WEIGHTS
};
const CHOICE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "Choice",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Optional,
    description: "Min, Max or Both endpoints; defaults to Both.",
    ..PORTFOLIO
};
const POINT_COUNT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "NumPorts",
    description: "Positive count of equally spaced efficient return points.",
    ..ASSET_COUNT
};
const TARGET_RETURN: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "TargetReturn",
    description: "Vector of expected return targets, in caller order.",
    ..PORT_WEIGHTS
};
const TARGET_RISK: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "TargetRisk",
    description: "Vector of standard deviation targets, in caller order.",
    ..PORT_WEIGHTS
};
const METHOD: BuiltinParamDescriptor = BuiltinParamDescriptor {
    description: "Optional Method name/value pair: direct or iterative.",
    ..PAIRS
};
const FRONTIER_RESULTS: &[BuiltinParamDescriptor] = &[PORT_WEIGHTS, PURCHASES, SALES];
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
const ESTIMATE_RISK: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "prsk = estimatePortRisk(p,pwgt)",
        inputs: &[PORTFOLIO, PORT_WEIGHTS],
        outputs: &[PORT_RISK],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[TOO_MANY_OUTPUTS],
};
const ESTIMATE_RETURN: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "pret = estimatePortReturn(p,pwgt)",
        inputs: &[PORTFOLIO, PORT_WEIGHTS],
        outputs: &[PORT_RETURN],
    }],
    ..ESTIMATE_RISK
};
const ESTIMATE_MOMENTS: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "[prsk,pret] = estimatePortMoments(p,pwgt)",
        inputs: &[PORTFOLIO, PORT_WEIGHTS],
        outputs: &[PORT_RISK, PORT_RETURN],
    }],
    ..ESTIMATE_RISK
};
const FRONTIER_LIMITS: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "[pwgt,pbuy,psell] = estimateFrontierLimits(p,Choice)",
        inputs: &[PORTFOLIO, CHOICE],
        outputs: FRONTIER_RESULTS,
    }],
    ..ESTIMATE_RISK
};
const FRONTIER_GRID: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "[pwgt,pbuy,psell] = estimateFrontier(p,NumPorts)",
        inputs: &[PORTFOLIO, POINT_COUNT],
        outputs: FRONTIER_RESULTS,
    }],
    ..ESTIMATE_RISK
};
const FRONTIER_BY_RETURN: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "[pwgt,pbuy,psell] = estimateFrontierByReturn(p,TargetReturn)",
        inputs: &[PORTFOLIO, TARGET_RETURN],
        outputs: FRONTIER_RESULTS,
    }],
    ..ESTIMATE_RISK
};
const FRONTIER_BY_RISK: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "[pwgt,pbuy,psell] = estimateFrontierByRisk(p,TargetRisk,Name,Value)",
        inputs: &[PORTFOLIO, TARGET_RISK, METHOD],
        outputs: FRONTIER_RESULTS,
    }],
    ..ESTIMATE_RISK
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
const SET_ASSET_LIST: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "p = setAssetList(p)",
            inputs: &[PORTFOLIO],
            outputs: &[PORTFOLIO],
        },
        BuiltinSignatureDescriptor {
            label: "p = setAssetList(p,AssetList)",
            inputs: &[PORTFOLIO, ASSET_IDENTIFIERS],
            outputs: &[PORTFOLIO],
        },
    ],
    ..SET_DEFAULTS
};
const SET_INIT_PORT: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "p = setInitPort(p,InitPort,NumAssets)",
        inputs: &[PORTFOLIO, INITIAL_HOLDINGS, ASSET_COUNT],
        outputs: &[PORTFOLIO],
    }],
    ..SET_DEFAULTS
};
const SET_COSTS: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "p = setCosts(p,BuyCost,SellCost,InitPort,NumAssets)",
        inputs: &[
            PORTFOLIO,
            BUY_COST,
            BuiltinParamDescriptor {
                arity: BuiltinParamArity::Optional,
                ..SELL_COST
            },
            BuiltinParamDescriptor {
                arity: BuiltinParamArity::Optional,
                ..INITIAL_HOLDINGS
            },
            ASSET_COUNT,
        ],
        outputs: &[PORTFOLIO],
    }],
    ..SET_DEFAULTS
};
const GET_COSTS: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "[BuyCost,SellCost] = getCosts(p)",
        inputs: &[PORTFOLIO],
        outputs: &[BUY_COST, SELL_COST],
    }],
    ..GET_BOUNDS
};
