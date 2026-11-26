//! Catalog entries for the `Portfolio` constructor and its methods
//! (runtime owner: builtins/finance/portfolio.rs). Every method takes the
//! Portfolio object first and is also callable as `p.method(...)`.

use crate::catalog::inference::finish_fixed;
use crate::*;
use runmat_types::{CallInference, CallRequest, DynamicReason, ValueFact};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    finish_fixed(
        entry,
        request,
        ValueFact::unknown(DynamicReason::Unspecified),
        Vec::new(),
    )
}

const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Portfolio runtime owner",
    target: BuiltinDocumentationLinkTarget::Source(
        "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/finance/portfolio.rs",
    ),
};

const VERIFICATION: [BuiltinEvidenceReference; 2] = [
    BuiltinEvidenceReference {
        kind: BuiltinEvidenceKind::IntegrationTest,
        label: "Portfolio construction, setters, frontier, Sharpe ratio, custom objectives and plots through the compiled VM",
        location: "crates/runmat-vm/tests/finance_portfolio.rs",
    },
    BuiltinEvidenceReference {
        kind: BuiltinEvidenceKind::IntegrationTest,
        label: "Portfolio catalog examples in the browser",
        location: "crates/runmat-wasm/tests/numerics_family_browser.rs",
    },
];

const CONTRACT: BuiltinContractDeclaration = BuiltinContractDeclaration {
    maturity: BuiltinContractMaturity::Complete,
    inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
    compatibility: BuiltinCompatibility::Matlab,
    async_behavior: BuiltinAsyncBehavior::MaySuspend,
    purity: BuiltinPurity::Impure,
    semantic_kind: BuiltinSemanticKind::General,
    workspace_effect: None,
    environment_effect: None,
    effects: &[
        runmat_types::EffectKind::MaySuspend,
        runmat_types::EffectKind::MayThrow,
    ],
    capabilities: &[],
};

const PLACEMENT: BuiltinPlacementContract = BuiltinPlacementContract {
    preparation: BuiltinOperandPreparation::RuntimeOwned,
    portability: BuiltinPortability::NativeAndWasm,
    accelerator: BuiltinAcceleratorPolicy::Forbidden,
    residency: BuiltinResidencyPolicy::GatherToHost,
    fusion: BuiltinFusionPolicy::Boundary,
    distributed: BuiltinDistributedPolicy::InspectHandles,
};

const LINK: BuiltinLinkContract = BuiltinLinkContract {
    reachability: BuiltinReachability::Always,
    policy: BuiltinLinkPolicy::PortableRuntime,
    execution_stack: runmat_types::ExecutionStackRequirement::Any,
    artifact_dependencies: &[],
};

const OBJ: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "obj",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A Portfolio object.",
};

const ARGS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "args",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "The documented inputs of this method.",
};

const OUTS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "outputs",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "The documented outputs of this method.",
};

const ERRORS: &[BuiltinErrorDescriptor] = &[
    BuiltinErrorDescriptor {
        code: "RM.PORTFOLIO.INVALID_INPUT",
        identifier: Some("RunMat:Portfolio:InvalidInput"),
        when: "An input has the wrong size, type or value, or a required property (such as AssetCovar) is not set.",
        message: "Portfolio: the input is invalid.",
    },
    BuiltinErrorDescriptor {
        code: "RM.PORTFOLIO.INFEASIBLE",
        identifier: Some("RunMat:Portfolio:InfeasibleSet"),
        when: "The constraints admit no portfolio.",
        message: "Portfolio: the portfolio set is empty.",
    },
    BuiltinErrorDescriptor {
        code: "RM.PORTFOLIO.UNBOUNDED",
        identifier: Some("RunMat:Portfolio:UnboundedSet"),
        when: "The portfolio set is unbounded in the direction of the objective.",
        message: "Portfolio: the portfolio set is unbounded.",
    },
];

macro_rules! portfolio_entry {
    (
        $entry:ident, $name:literal, $page:literal, $summary:literal, $description:literal,
        signatures: [$($signature:literal),* $(,)?],
        completion: $completion:ident,
        examples: $examples:expr,
        exemption: $exemption:expr $(,)?
    ) => {
        pub const $entry: BuiltinCatalogEntry = BuiltinCatalogEntry {
            audience: BuiltinCatalogAudience::Public,
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            identity: BuiltinCatalogIdentity { name: $name },
            category: "finance/portfolio",
            documentation: BuiltinDocumentation {
                authority: BuiltinDocumentationAuthority::Catalog,
                title: Some($name),
                slug: Some($name),
                summary: $summary,
                description: $description,
                keywords: &["Portfolio", "mean-variance", "efficient frontier", $name],
                related: &["Portfolio", "estimateFrontier", "setDefaultConstraints", "quadprog"],
                sections: &[],
                examples: $examples,
                example_exemption: $exemption,
                faqs: &[],
                links: &[
                    BuiltinDocumentationLink {
                        label: concat!("MathWorks R2026a ", $name, " reference"),
                        target: BuiltinDocumentationLinkTarget::External(concat!(
                            "https://www.mathworks.com/help/finance/", $page, ".html"
                        )),
                    },
                    SOURCE,
                ],
                media: &[],
                evidence: BuiltinDocumentationEvidence {
                    implementation: &[SOURCE],
                    verification: &VERIFICATION,
                    notes: &[concat!(
                        "Reviewed against the MathWorks R2026a reference www.mathworks.com/help/finance/",
                        $page,
                        ".html: every documented syntax, input and output."
                    )],
                },
                introduced: None,
                status: Some(BuiltinDocumentationStatus::Stable),
            },
            descriptor: &BuiltinDescriptor {
                signatures: &[$(BuiltinSignatureDescriptor {
                    label: $signature,
                    inputs: &[OBJ, ARGS],
                    outputs: &[OUTS],
                }),*],
                output_mode: BuiltinOutputMode::ByRequestedOutputCount,
                completion_policy: BuiltinCompletionPolicy::$completion,
                errors: ERRORS,
            },
            contract: CONTRACT,
            placement: PLACEMENT,
            link: LINK,
            bindings: &REQUIRED_DEFAULT_BINDING,
            extensions: &[],
            integer_capabilities: &[],
            integer_audit: None,
            suppress_auto_output: false,
        };
    };
}

macro_rules! method {
    ($entry:ident, $name:literal, $page:literal, $summary:literal, $description:literal, [$($signature:literal),* $(,)?]) => {
        portfolio_entry!(
            $entry, $name, $page, $summary, $description,
            signatures: [$($signature),*],
            completion: Public,
            examples: &[],
            exemption: Some("A Portfolio method: exercised by the Portfolio examples and the compiled VM and browser Portfolio tests."),
        );
    };
}

const fn example(
    id: &'static str,
    title: &'static str,
    program: &'static str,
    checks: &'static str,
) -> BuiltinExample {
    BuiltinExample {
        id,
        title,
        program,
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: checks },
    }
}

const PORTFOLIO_EXAMPLES: &[BuiltinExample] = &[
    example(
        "frontier",
        "Estimate the efficient frontier of a long-only, fully invested portfolio",
        "m = [0.05; 0.1; 0.12; 0.18];\nC = [0.0064 0.00408 0.00192 0; 0.00408 0.0289 0.0204 0.0119; 0.00192 0.0204 0.0576 0.0336; 0 0.0119 0.0336 0.1225];\np = Portfolio('AssetMean', m, 'AssetCovar', C);\np = setDefaultConstraints(p);\npwgt = estimateFrontier(p, 5);\n[prsk, pret] = estimatePortMoments(p, pwgt);",
        "assert(isequal(size(pwgt), [4 5])); assert(all(abs(sum(pwgt) - 1) < 1e-6)); assert(all(pwgt(:) > -1e-8)); assert(all(diff(pret) > 0)); assert(all(diff(prsk) > 0));",
    ),
    example(
        "sharpe",
        "Find the portfolio with the maximum Sharpe ratio",
        "m = [0.05; 0.1; 0.12; 0.18];\nC = [0.0064 0.00408 0.00192 0; 0.00408 0.0289 0.0204 0.0119; 0.00192 0.0204 0.0576 0.0336; 0 0.0119 0.0336 0.1225];\np = Portfolio('AssetMean', m, 'AssetCovar', C, 'RiskFreeRate', 0.02);\np = setDefaultConstraints(p);\nw = estimateMaxSharpeRatio(p);\nwi = estimateMaxSharpeRatio(p, 'Method', 'iterative');",
        "assert(abs(sum(w) - 1) < 1e-6); assert(norm(w - wi) < 1e-3);",
    ),
    example(
        "constraints",
        "Bounds, groups and a turnover limit",
        "m = [0.05; 0.1; 0.12; 0.18];\nC = diag([0.0064 0.0289 0.0576 0.1225]);\np = Portfolio('AssetMean', m, 'AssetCovar', C, 'InitPort', 0.25*ones(4,1));\np = setDefaultConstraints(p);\np = setBounds(p, 0.05, 0.5);\np = setGroups(p, [1 1 0 0], 0.3, 0.6);\np = setTurnover(p, 0.2);\nw = estimateFrontierByReturn(p, 0.11);",
        "assert(all(w >= 0.05 - 1e-6) && all(w <= 0.5 + 1e-6)); s = sum(w(1:2)); assert(s >= 0.3 - 1e-6 && s <= 0.6 + 1e-6); assert(0.5*sum(abs(w - 0.25)) <= 0.2 + 1e-6); assert(all(checkFeasibility(p, w)));",
    ),
];

portfolio_entry!(
    PORTFOLIO_CATALOG_ENTRY, "Portfolio", "portfolio",
    "Create a Portfolio object for mean-variance portfolio optimization.",
    "`p = Portfolio` creates an empty Portfolio object. `p = Portfolio(Name,Value)` sets properties by name (case-insensitive; the shortcuts `n`/`num`, `mean`, `covar`, `rfr`, `lb`, `ub`, `ae`, `be`, `ai`, `bi`, `assetnames`/`assets`, `group` and `budget` are accepted, and `budget` sets both budget limits). `p = Portfolio(p,Name,Value)` returns a copy of `p` with the named properties changed. The properties are the asset moments (`AssetMean`, `AssetCovar`, `RiskFreeRate`), the initial portfolio and costs (`InitPort`, `BuyCost`, `SellCost`), and the constraints: bounds and `BoundType`, budget, linear equality and inequality, groups, group ratios, turnover and one-way turnover, tracking error, asset-count limits and the conditional budget. Scalar properties expand to `NumAssets` once it is known; set methods such as `setBounds` and `setAssetMoments` validate their inputs the same way.",
    signatures: ["p = Portfolio", "p = Portfolio(Name,Value)", "p = Portfolio(p,Name,Value)"],
    completion: Public,
    examples: PORTFOLIO_EXAMPLES,
    exemption: None,
);

method!(SET_ASSET_LIST_CATALOG_ENTRY, "setAssetList", "portfolio.setassetlist", "Set the asset names of a Portfolio.", "`obj = setAssetList(obj,AssetList)` sets `AssetList` from a cell array of character vectors or a string array; `setAssetList(obj,'a','b',...)` takes the names as separate inputs. With no list, default names `Asset1`, `Asset2`, ... are created for `NumAssets` assets (one asset when NumAssets is unset). Pass `[]` to clear the list.", ["obj = setAssetList(obj,AssetList)", "obj = setAssetList(obj,'asset1','asset2',...)"]);
method!(SET_INIT_PORT_CATALOG_ENTRY, "setInitPort", "portfolio.setinitport", "Set the initial portfolio.", "`obj = setInitPort(obj,InitPort,NumAssets)` sets the initial or current portfolio. A scalar expands to `NumAssets` assets. Pass `[]` to remove it; an unset initial portfolio is zero in turnover and cost calculations.", ["obj = setInitPort(obj,InitPort)", "obj = setInitPort(obj,InitPort,NumAssets)"]);
method!(SET_DEFAULT_CONSTRAINTS_CATALOG_ENTRY, "setDefaultConstraints", "portfolio.setdefaultconstraints", "Set long-only, fully invested constraints.", "`obj = setDefaultConstraints(obj,NumAssets)` sets `LowerBound` to 0, clears `UpperBound`, and sets `LowerBudget` and `UpperBudget` to 1 (`sum(Port) = 1`, `Port >= 0`). Other constraints are unchanged. NumAssets defaults to 1 when the object does not set it.", ["obj = setDefaultConstraints(obj)", "obj = setDefaultConstraints(obj,NumAssets)"]);
method!(GET_ASSET_MOMENTS_CATALOG_ENTRY, "getAssetMoments", "portfolio.getassetmoments", "Get the asset mean and covariance.", "`[AssetMean,AssetCovar] = getAssetMoments(obj)` returns the mean of asset returns (a column vector) and their covariance.", ["[AssetMean,AssetCovar] = getAssetMoments(obj)"]);
method!(SET_ASSET_MOMENTS_CATALOG_ENTRY, "setAssetMoments", "portfolio.setassetmoments", "Set the asset mean and covariance.", "`obj = setAssetMoments(obj,AssetMean,AssetCovar,NumAssets)` sets the moments of asset returns. A scalar mean expands to NumAssets; a scalar covariance is a common variance and a vector covariance is the diagonal. The covariance must be symmetric positive semidefinite.", ["obj = setAssetMoments(obj,AssetMean)", "obj = setAssetMoments(obj,AssetMean,AssetCovar,NumAssets)"]);
method!(ESTIMATE_ASSET_MOMENTS_CATALOG_ENTRY, "estimateAssetMoments", "portfolio.estimateassetmoments", "Estimate the asset mean and covariance from data.", "`obj = estimateAssetMoments(obj,AssetReturns,Name,Value)` estimates `AssetMean` and `AssetCovar` from a matrix, table or timetable with one column per asset. `DataFormat` is \"Returns\" (default) or \"Prices\" (simple returns are computed first). With `MissingData` false (default), rows with NaN are dropped; with true, an expectation conditional maximization estimate uses every observation. `Probabilities` weights the observations (weighted mean, population covariance); without it the covariance uses 1/(n-1). `GetAssetList` true sets `AssetList` from the table variable names or default names.", ["obj = estimateAssetMoments(obj,AssetReturns)", "obj = estimateAssetMoments(___,Name,Value)"]);
method!(SET_COSTS_CATALOG_ENTRY, "setCosts", "portfolio.setcosts", "Set proportional buy and sell costs.", "`obj = setCosts(obj,BuyCost,SellCost,InitPort,NumAssets)` sets proportional transaction costs. Net returns subtract `BuyCost'*max(0,Port-InitPort) + SellCost'*max(0,InitPort-Port)`. Scalars expand to NumAssets; `[]` clears a cost.", ["obj = setCosts(obj,BuyCost)", "obj = setCosts(obj,BuyCost,SellCost,InitPort,NumAssets)"]);
method!(ADD_EQUALITY_CATALOG_ENTRY, "addEquality", "portfolio.addequality", "Add linear equality constraints.", "`obj = addEquality(obj,AEquality,bEquality)` appends rows to the linear equality constraints `AEquality*Port = bEquality`.", ["obj = addEquality(obj,AEquality,bEquality)"]);
method!(ADD_GROUP_RATIO_CATALOG_ENTRY, "addGroupRatio", "portfolio.addgroupratio", "Add group ratio constraints.", "`obj = addGroupRatio(obj,GroupA,GroupB,LowerRatio,UpperRatio)` appends rows to the group ratio constraints `(GroupB*Port).*LowerRatio <= GroupA*Port <= (GroupB*Port).*UpperRatio`.", ["obj = addGroupRatio(obj,GroupA,GroupB,LowerRatio)", "obj = addGroupRatio(obj,GroupA,GroupB,LowerRatio,UpperRatio)"]);
method!(ADD_GROUPS_CATALOG_ENTRY, "addGroups", "portfolio.addgroups", "Add group constraints.", "`obj = addGroups(obj,GroupMatrix,LowerGroup,UpperGroup)` appends rows to the group constraints `LowerGroup <= GroupMatrix*Port <= UpperGroup`. A scalar limit expands to every new group.", ["obj = addGroups(obj,GroupMatrix,LowerGroup)", "obj = addGroups(obj,GroupMatrix,LowerGroup,UpperGroup)"]);
method!(ADD_INEQUALITY_CATALOG_ENTRY, "addInequality", "portfolio.addinequality", "Add linear inequality constraints.", "`obj = addInequality(obj,AInequality,bInequality)` appends rows to the linear inequality constraints `AInequality*Port <= bInequality`.", ["obj = addInequality(obj,AInequality,bInequality)"]);
method!(
    GET_BOUNDS_CATALOG_ENTRY,
    "getBounds",
    "portfolio.getbounds",
    "Get the lower and upper bounds.",
    "`[LowerBound,UpperBound] = getBounds(obj)` returns the bound vectors.",
    ["[LowerBound,UpperBound] = getBounds(obj)"]
);
method!(
    GET_BUDGET_CATALOG_ENTRY,
    "getBudget",
    "portfolio.getbudget",
    "Get the budget limits.",
    "`[LowerBudget,UpperBudget] = getBudget(obj)` returns the budget limits.",
    ["[LowerBudget,UpperBudget] = getBudget(obj)"]
);
method!(
    GET_COSTS_CATALOG_ENTRY,
    "getCosts",
    "portfolio.getcosts",
    "Get the buy and sell costs.",
    "`[BuyCost,SellCost] = getCosts(obj)` returns the proportional transaction costs.",
    ["[BuyCost,SellCost] = getCosts(obj)"]
);
method!(GET_EQUALITY_CATALOG_ENTRY, "getEquality", "portfolio.getequality", "Get the linear equality constraints.", "`[AEquality,bEquality] = getEquality(obj)` returns the equality constraint matrix and right-hand side.", ["[AEquality,bEquality] = getEquality(obj)"]);
method!(GET_GROUP_RATIO_CATALOG_ENTRY, "getGroupRatio", "portfolio.getgroupratio", "Get the group ratio constraints.", "`[GroupA,GroupB,LowerRatio,UpperRatio] = getGroupRatio(obj)` returns the group ratio constraints.", ["[GroupA,GroupB,LowerRatio,UpperRatio] = getGroupRatio(obj)"]);
method!(
    GET_GROUPS_CATALOG_ENTRY,
    "getGroups",
    "portfolio.getgroups",
    "Get the group constraints.",
    "`[GroupMatrix,LowerGroup,UpperGroup] = getGroups(obj)` returns the group constraints.",
    ["[GroupMatrix,LowerGroup,UpperGroup] = getGroups(obj)"]
);
method!(GET_INEQUALITY_CATALOG_ENTRY, "getInequality", "portfolio.getinequality", "Get the linear inequality constraints.", "`[AInequality,bInequality] = getInequality(obj)` returns the inequality constraint matrix and right-hand side.", ["[AInequality,bInequality] = getInequality(obj)"]);
method!(GET_ONE_WAY_TURNOVER_CATALOG_ENTRY, "getOneWayTurnover", "portfolio.getonewayturnover", "Get the one-way turnover limits.", "`[BuyTurnover,SellTurnover] = getOneWayTurnover(obj)` returns the purchase and sale turnover limits.", ["[BuyTurnover,SellTurnover] = getOneWayTurnover(obj)"]);
method!(SET_GROUPS_CATALOG_ENTRY, "setGroups", "portfolio.setgroups", "Set group constraints.", "`obj = setGroups(obj,GroupMatrix,LowerGroup,UpperGroup)` replaces the group constraints `LowerGroup <= GroupMatrix*Port <= UpperGroup`. A scalar limit expands to every group; `[]` removes the constraints.", ["obj = setGroups(obj,GroupMatrix,LowerGroup)", "obj = setGroups(obj,GroupMatrix,LowerGroup,UpperGroup)"]);
method!(SET_INEQUALITY_CATALOG_ENTRY, "setInequality", "portfolio.setinequality", "Set linear inequality constraints.", "`obj = setInequality(obj,AInequality,bInequality)` replaces the constraints `AInequality*Port <= bInequality`; `[]` removes them.", ["obj = setInequality(obj,AInequality,bInequality)"]);
method!(SET_BOUNDS_CATALOG_ENTRY, "setBounds", "portfolio.setbounds", "Set lower and upper bounds and the bound type.", "`obj = setBounds(obj,LowerBound,UpperBound,Name,Value)` sets the bounds. With `BoundType` 'Simple' (default) every weight satisfies `LowerBound <= Port <= UpperBound`; with 'Conditional' a weight is either 0 or within its bounds (semicontinuous; conditional bounds cannot be negative). BoundType may be one value or one per asset. Scalars expand to NumAssets; mis-ordered bounds are swapped; `[]` clears a bound.", ["obj = setBounds(obj,LowerBound)", "obj = setBounds(obj,LowerBound,UpperBound)", "obj = setBounds(___,Name,Value)"]);
method!(SET_BUDGET_CATALOG_ENTRY, "setBudget", "portfolio.setbudget", "Set the budget limits.", "`obj = setBudget(obj,LowerBudget,UpperBudget)` sets `LowerBudget <= sum(Port) <= UpperBudget`. The rest of the capital is in the risk-free asset.", ["obj = setBudget(obj,LowerBudget)", "obj = setBudget(obj,LowerBudget,UpperBudget)"]);
method!(SET_CONDITIONAL_BUDGET_CATALOG_ENTRY, "setConditionalBudget", "portfolio.setconditionalbudget", "Set the conditional budget constraint.", "`obj = setConditionalBudget(obj,ConditionalBudgetThreshold,ConditionalUpperBudget)` limits the total weight of the assets whose weight is at least their threshold: the sum of `w(i)` over `w(i) >= ConditionalBudgetThreshold(i)` is at most `ConditionalUpperBudget`. An Inf threshold excludes the asset. Estimates need finite bounds. When every threshold is at least the upper budget the constraint is redundant and a warning is issued.", ["obj = setConditionalBudget(obj,ConditionalBudgetThreshold,ConditionalUpperBudget)"]);
method!(SET_EQUALITY_CATALOG_ENTRY, "setEquality", "portfolio.setequality", "Set linear equality constraints.", "`obj = setEquality(obj,AEquality,bEquality)` replaces the constraints `AEquality*Port = bEquality`; `[]` removes them.", ["obj = setEquality(obj,AEquality,bEquality)"]);
method!(SET_GROUP_RATIO_CATALOG_ENTRY, "setGroupRatio", "portfolio.setgroupratio", "Set group ratio constraints.", "`obj = setGroupRatio(obj,GroupA,GroupB,LowerRatio,UpperRatio)` replaces the constraints `(GroupB*Port).*LowerRatio <= GroupA*Port <= (GroupB*Port).*UpperRatio`. A scalar ratio expands to every group.", ["obj = setGroupRatio(obj,GroupA,GroupB,LowerRatio)", "obj = setGroupRatio(obj,GroupA,GroupB,LowerRatio,UpperRatio)"]);
method!(SET_ONE_WAY_TURNOVER_CATALOG_ENTRY, "setOneWayTurnover", "portfolio.setonewayturnover", "Set one-way turnover limits.", "`obj = setOneWayTurnover(obj,BuyTurnover,SellTurnover,InitPort,NumAssets)` limits purchases `sum(max(0,Port-InitPort)) <= BuyTurnover` and sales `sum(max(0,InitPort-Port)) <= SellTurnover`.", ["obj = setOneWayTurnover(obj,BuyTurnover)", "obj = setOneWayTurnover(obj,BuyTurnover,SellTurnover,InitPort,NumAssets)"]);
method!(SET_TURNOVER_CATALOG_ENTRY, "setTurnover", "portfolio.setturnover", "Set the average turnover limit.", "`obj = setTurnover(obj,Turnover,InitPort,NumAssets)` limits the average turnover `0.5*sum(abs(Port-InitPort)) <= Turnover`.", ["obj = setTurnover(obj,Turnover)", "obj = setTurnover(obj,Turnover,InitPort,NumAssets)"]);
method!(SET_TRACKING_PORT_CATALOG_ENTRY, "setTrackingPort", "portfolio.settrackingport", "Set the tracking portfolio.", "`obj = setTrackingPort(obj,TrackingPort,NumAssets)` sets the benchmark used by the tracking-error constraint.", ["obj = setTrackingPort(obj,TrackingPort)", "obj = setTrackingPort(obj,TrackingPort,NumAssets)"]);
method!(SET_TRACKING_ERROR_CATALOG_ENTRY, "setTrackingError", "portfolio.settrackingerror", "Set the tracking-error limit.", "`obj = setTrackingError(obj,TrackingError,TrackingPort,NumAssets)` adds `(Port-TrackingPort)'*AssetCovar*(Port-TrackingPort) <= TrackingError^2`. The tracking portfolio defaults to 0. `setTrackingError(obj,[])` removes the constraint.", ["obj = setTrackingError(obj,TrackingError)", "obj = setTrackingError(obj,TrackingError,TrackingPort,NumAssets)"]);
method!(SET_MIN_MAX_NUM_ASSETS_CATALOG_ENTRY, "setMinMaxNumAssets", "portfolio.setminmaxnumassets", "Set limits on the number of assets held.", "`obj = setMinMaxNumAssets(obj,MinNumAssets,MaxNumAssets)` limits how many assets have a nonzero weight. Use 'Conditional' bounds so that an asset that is held satisfies its bounds. Estimates then solve a mixed-integer problem; `[]` removes a limit.", ["obj = setMinMaxNumAssets(obj,MinNumAssets,MaxNumAssets)"]);
method!(CHECK_FEASIBILITY_CATALOG_ENTRY, "checkFeasibility", "portfolio.checkfeasibility", "Check portfolios against the constraints.", "`status = checkFeasibility(obj,pwgt)` returns a logical row with one element per column of `pwgt`, true when that portfolio satisfies every constraint of `obj` within 1e-8.", ["status = checkFeasibility(obj,pwgt)"]);
method!(ESTIMATE_BOUNDS_CATALOG_ENTRY, "estimateBounds", "portfolio.estimatebounds", "Estimate the global bounds of the portfolio set.", "`[glb,gub,isbounded] = estimateBounds(obj,obtainExactBounds)` returns the smallest and largest weight of each asset over the portfolio set, ignoring conditional bounds, asset-count limits and the conditional budget. Unbounded directions are -Inf/Inf with `isbounded` false. An empty set returns NaN bounds and `isbounded = []`. With `obtainExactBounds` false, finite bounds already set are used without solving.", ["[glb,gub,isbounded] = estimateBounds(obj)", "[glb,gub,isbounded] = estimateBounds(obj,obtainExactBounds)"]);
method!(ESTIMATE_FRONTIER_CATALOG_ENTRY, "estimateFrontier", "portfolio.estimatefrontier", "Estimate portfolios on the efficient frontier.", "`[pwgt,pbuy,psell] = estimateFrontier(obj,NumPorts)` returns NumPorts (default 10) efficient portfolios spaced equally in return from the minimum-risk to the maximum-return portfolio. `pbuy` and `psell` are purchases and sales relative to InitPort (zero when unset). With NumPorts 1 the minimum-risk portfolio is returned.", ["[pwgt,pbuy,psell] = estimateFrontier(obj)", "[pwgt,pbuy,psell] = estimateFrontier(obj,NumPorts)"]);
method!(ESTIMATE_FRONTIER_BY_RETURN_CATALOG_ENTRY, "estimateFrontierByReturn", "portfolio.estimatefrontierbyreturn", "Estimate efficient portfolios with target returns.", "`[pwgt,pbuy,psell] = estimateFrontierByReturn(obj,TargetReturn)` returns the minimum-risk portfolio for each target return. A target outside the efficient range is replaced by the minimum or maximum efficient return.", ["[pwgt,pbuy,psell] = estimateFrontierByReturn(obj,TargetReturn)"]);
method!(ESTIMATE_FRONTIER_BY_RISK_CATALOG_ENTRY, "estimateFrontierByRisk", "portfolio.estimatefrontierbyrisk", "Estimate efficient portfolios with target risks.", "`[pwgt,pbuy,psell] = estimateFrontierByRisk(obj,TargetRisk,'Method',m)` returns the maximum-return portfolio for each target standard deviation. 'direct' (default) solves one conic problem per target; 'iterative' searches over return. A target outside the efficient range is replaced by the minimum or maximum efficient risk.", ["[pwgt,pbuy,psell] = estimateFrontierByRisk(obj,TargetRisk)", "[pwgt,pbuy,psell] = estimateFrontierByRisk(___,Name,Value)"]);
method!(ESTIMATE_FRONTIER_LIMITS_CATALOG_ENTRY, "estimateFrontierLimits", "portfolio.estimatefrontierlimits", "Estimate the endpoints of the efficient frontier.", "`[pwgt,pbuy,psell] = estimateFrontierLimits(obj,Choice)` returns the minimum-risk and maximum-return portfolios ('Both', default), or only one of them ('Min' or 'Max').", ["[pwgt,pbuy,psell] = estimateFrontierLimits(obj)", "[pwgt,pbuy,psell] = estimateFrontierLimits(obj,Choice)"]);
method!(PLOT_FRONTIER_CATALOG_ENTRY, "plotFrontier", "portfolio.plotfrontier", "Plot the efficient frontier.", "`[prsk,pret,h] = plotFrontier(obj,...)` plots the efficient frontier (10 portfolios by default, a given number, given portfolio weights, or given risks and returns) as a line named \"Efficient Frontier\" with LineWidth 2. The title is the object's Name or \"Efficient Frontier\"; the axis labels are \"Standard Deviation of Portfolio Returns\" and \"Mean of Portfolio Returns\". When InitPort is set, the initial portfolio is plotted and labeled. Axes can be given first or with 'Parent'. `h` holds the graphics objects.", ["[prsk,pret] = plotFrontier(obj)", "[prsk,pret] = plotFrontier(obj,NumPortfolios)", "[prsk,pret] = plotFrontier(obj,PortfolioWeights)", "[prsk,pret] = plotFrontier(obj,PortfolioRisks,PortfolioReturns)", "[prsk,pret] = plotFrontier(ax,obj,___)", "[prsk,pret,h] = plotFrontier(___,'Parent',ax)"]);
method!(ESTIMATE_MAX_SHARPE_RATIO_CATALOG_ENTRY, "estimateMaxSharpeRatio", "portfolio.estimatemaxsharperatio", "Estimate the efficient portfolio with the maximum Sharpe ratio.", "`[pwgt,pbuy,psell] = estimateMaxSharpeRatio(obj,'Method',m,'TolX',tol)` maximizes `(return - RiskFreeRate)/risk` (RiskFreeRate 0 when unset). 'direct' (default) solves one problem after the substitution `y = k*x`; 'iterative' searches the frontier by return with step tolerance TolX (default 1e-6). Problems with conditional bounds or asset-count limits use the iterative search. When the maximum return is below RiskFreeRate, the maximum-return portfolio is returned.", ["[pwgt,pbuy,psell] = estimateMaxSharpeRatio(obj)", "[pwgt,pbuy,psell] = estimateMaxSharpeRatio(___,Name,Value)"]);
method!(ESTIMATE_PORT_MOMENTS_CATALOG_ENTRY, "estimatePortMoments", "portfolio.estimateportmoments", "Estimate portfolio risks and returns.", "`[prsk,pret] = estimatePortMoments(obj,pwgt)` returns the standard deviation and the mean of each portfolio's return.", ["[prsk,pret] = estimatePortMoments(obj,pwgt)"]);
method!(ESTIMATE_PORT_RETURN_CATALOG_ENTRY, "estimatePortReturn", "portfolio.estimateportreturn", "Estimate portfolio returns.", "`pret = estimatePortReturn(obj,pwgt)` returns `RiskFreeRate*(1-sum(pwgt)) + AssetMean'*pwgt` less buy and sell costs relative to InitPort, one element per column of pwgt.", ["pret = estimatePortReturn(obj,pwgt)"]);
method!(
    ESTIMATE_PORT_RISK_CATALOG_ENTRY,
    "estimatePortRisk",
    "portfolio.estimateportrisk",
    "Estimate portfolio risks.",
    "`prsk = estimatePortRisk(obj,pwgt)` returns `sqrt(diag(pwgt'*AssetCovar*pwgt))`.",
    ["prsk = estimatePortRisk(obj,pwgt)"]
);
method!(ESTIMATE_CUSTOM_OBJECTIVE_PORTFOLIO_CATALOG_ENTRY, "estimateCustomObjectivePortfolio", "portfolio.estimatecustomobjectiveportfolio", "Optimize a custom objective over the portfolio set.", "`[pwgt,pbuy,psell,exitflag] = estimateCustomObjectivePortfolio(obj,fun,Name,Value)` minimizes (or, with `ObjectiveSense` \"maximize\", maximizes) `fun(Port)` over the constraints of obj with fmincon. `TargetReturn` adds a net return floor and `TargetVolatility` a risk limit; `InitialPoint` defaults to equal weights. With conditional bounds, asset-count limits or a conditional budget, a branch and bound over fmincon relaxations solves the mixed-integer problem; the objective must then be convex. `exitflag` is an `OptimizationExitflag` member (such as `OptimalSolution`) for continuous problems and an integer for mixed-integer problems.", ["[pwgt,pbuy,psell,exitflag] = estimateCustomObjectivePortfolio(obj,fun)", "[pwgt,pbuy,psell,exitflag] = estimateCustomObjectivePortfolio(___,Name,Value)"]);
method!(SET_SOLVER_CATALOG_ENTRY, "setSolver", "portfolio.setsolver", "Choose the solver for continuous problems.", "`obj = setSolver(obj,solverType,Name,Value)` or `setSolver(obj,solverType,options)` sets `solverType` ('quadprog' (default), 'lcprog' or 'fmincon') and `solverOptions`. For quadprog and fmincon the options are an optimoptions object; for lcprog a structure with MaxIter (default `1 + n^3`), TieBreak (`'first'` (default), `'last'` or `'random'`: the pivot row chosen among ties) and TolPiv (default `1e-9`: pivots of smaller magnitude count as zero). With 'lcprog', minimum-risk problems are solved as the linear complementarity problem of their optimality conditions by Lemke's complementary pivoting; an empty portfolio set ends in a ray and is reported as infeasible, and reaching MaxIter is an error. Maximum-return problems use linprog and problems with a tracking-error or risk cone use coneprog whichever solver is set.", ["obj = setSolver(obj,solverType)", "obj = setSolver(obj,solverType,Name,Value)", "obj = setSolver(obj,solverType,optimoptions)"]);
method!(SET_SOLVER_MINLP_CATALOG_ENTRY, "setSolverMINLP", "portfolio.setsolverminlp", "Choose the solver for mixed-integer problems.", "`obj = setSolverMINLP(obj,solverTypeMINLP,Name,Value)` sets `solverTypeMINLP` ('OuterApproximation' (default), 'ExtendedCP' or 'TrustRegionCP') and the options structure `solverOptionsMINLP` with the documented defaults (MaxIterations 1000, AbsoluteGapTolerance 1e-7, RelativeGapTolerance 1e-5, ...). Mixed-integer problems arise from conditional bounds, asset-count limits and the conditional budget.", ["obj = setSolverMINLP(obj,solverTypeMINLP)", "obj = setSolverMINLP(___,Name,Value)"]);

portfolio_entry!(
    PORTFOLIO_OBJECTIVE_CATALOG_ENTRY, "__runmat_portfolio_objective", "portfolio.estimatecustomobjectiveportfolio",
    "Internal objective callback of estimateCustomObjectivePortfolio.",
    "Evaluates the user objective on the asset weights of fmincon's extended variable vector.",
    signatures: ["f = __runmat_portfolio_objective(fun,n,sense,z)"],
    completion: HiddenInternal,
    examples: &[],
    exemption: Some("Internal callback; exercised by estimateCustomObjectivePortfolio tests."),
);
portfolio_entry!(
    PORTFOLIO_NONLCON_CATALOG_ENTRY, "__runmat_portfolio_nonlcon", "portfolio.estimatecustomobjectiveportfolio",
    "Internal constraint callback of estimateCustomObjectivePortfolio.",
    "Evaluates the tracking-error and target-volatility limits for fmincon.",
    signatures: ["[c,ceq] = __runmat_portfolio_nonlcon(C,xT,te2,vol2,z)"],
    completion: HiddenInternal,
    examples: &[],
    exemption: Some("Internal callback; exercised by estimateCustomObjectivePortfolio tests."),
);

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &PORTFOLIO_CATALOG_ENTRY,
    &SET_ASSET_LIST_CATALOG_ENTRY,
    &SET_INIT_PORT_CATALOG_ENTRY,
    &SET_DEFAULT_CONSTRAINTS_CATALOG_ENTRY,
    &GET_ASSET_MOMENTS_CATALOG_ENTRY,
    &SET_ASSET_MOMENTS_CATALOG_ENTRY,
    &ESTIMATE_ASSET_MOMENTS_CATALOG_ENTRY,
    &SET_COSTS_CATALOG_ENTRY,
    &ADD_EQUALITY_CATALOG_ENTRY,
    &ADD_GROUP_RATIO_CATALOG_ENTRY,
    &ADD_GROUPS_CATALOG_ENTRY,
    &ADD_INEQUALITY_CATALOG_ENTRY,
    &GET_BOUNDS_CATALOG_ENTRY,
    &GET_BUDGET_CATALOG_ENTRY,
    &GET_COSTS_CATALOG_ENTRY,
    &GET_EQUALITY_CATALOG_ENTRY,
    &GET_GROUP_RATIO_CATALOG_ENTRY,
    &GET_GROUPS_CATALOG_ENTRY,
    &GET_INEQUALITY_CATALOG_ENTRY,
    &GET_ONE_WAY_TURNOVER_CATALOG_ENTRY,
    &SET_GROUPS_CATALOG_ENTRY,
    &SET_INEQUALITY_CATALOG_ENTRY,
    &SET_BOUNDS_CATALOG_ENTRY,
    &SET_BUDGET_CATALOG_ENTRY,
    &SET_CONDITIONAL_BUDGET_CATALOG_ENTRY,
    &SET_EQUALITY_CATALOG_ENTRY,
    &SET_GROUP_RATIO_CATALOG_ENTRY,
    &SET_ONE_WAY_TURNOVER_CATALOG_ENTRY,
    &SET_TURNOVER_CATALOG_ENTRY,
    &SET_TRACKING_PORT_CATALOG_ENTRY,
    &SET_TRACKING_ERROR_CATALOG_ENTRY,
    &SET_MIN_MAX_NUM_ASSETS_CATALOG_ENTRY,
    &CHECK_FEASIBILITY_CATALOG_ENTRY,
    &ESTIMATE_BOUNDS_CATALOG_ENTRY,
    &ESTIMATE_FRONTIER_CATALOG_ENTRY,
    &ESTIMATE_FRONTIER_BY_RETURN_CATALOG_ENTRY,
    &ESTIMATE_FRONTIER_BY_RISK_CATALOG_ENTRY,
    &ESTIMATE_FRONTIER_LIMITS_CATALOG_ENTRY,
    &PLOT_FRONTIER_CATALOG_ENTRY,
    &ESTIMATE_MAX_SHARPE_RATIO_CATALOG_ENTRY,
    &ESTIMATE_PORT_MOMENTS_CATALOG_ENTRY,
    &ESTIMATE_PORT_RETURN_CATALOG_ENTRY,
    &ESTIMATE_PORT_RISK_CATALOG_ENTRY,
    &ESTIMATE_CUSTOM_OBJECTIVE_PORTFOLIO_CATALOG_ENTRY,
    &SET_SOLVER_CATALOG_ENTRY,
    &SET_SOLVER_MINLP_CATALOG_ENTRY,
    &PORTFOLIO_OBJECTIVE_CATALOG_ENTRY,
    &PORTFOLIO_NONLCON_CATALOG_ENTRY,
];

pub(super) fn extend_entries(values: &mut Vec<&'static crate::BuiltinCatalogEntry>) {
    values.extend(ENTRIES.iter().copied());
}
