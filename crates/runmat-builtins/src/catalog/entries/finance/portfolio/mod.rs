//! Catalog entries for the `Portfolio` constructor and its methods
//! (runtime owner: builtins/finance/portfolio.rs). Every method takes the
//! Portfolio object first and is also callable as `p.method(...)`.

use crate::catalog::inference::finish_positional;
use crate::*;
use runmat_types::{CallInference, CallRequest, DynamicReason, ValueFact};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    finish_positional(
        entry,
        request,
        ValueFact::unknown(DynamicReason::Unspecified),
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

const fn parameter(name: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description: name,
        ..OBJ
    }
}
const fn optional(name: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        arity: BuiltinParamArity::Optional,
        ..parameter(name)
    }
}
const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "options",
    ty: BuiltinParamType::NameValuePairs,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Name-value options.",
};
const ASSETS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    arity: BuiltinParamArity::Variadic,
    ..parameter("additionalAssets")
};

macro_rules! form {
    ($label:literal, $inputs:expr, $outputs:expr) => {
        BuiltinSignatureDescriptor {
            label: $label,
            inputs: $inputs,
            outputs: $outputs,
        }
    };
}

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
        signatures: [$($signature:expr),* $(,)?],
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
                signatures: &[$($signature),*],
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
    ($entry:ident, $name:literal, $page:literal, $summary:literal, $description:literal, [$($signature:expr),* $(,)?]) => {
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
    signatures: [form!("p = Portfolio", &[], &[parameter("p")]), form!("p = Portfolio(p)", &[parameter("p")], &[parameter("p")]), form!("p = Portfolio(Name,Value)", &[OPTIONS], &[parameter("p")]), form!("p = Portfolio(p,Name,Value)", &[parameter("p"), OPTIONS], &[parameter("p")])],
    completion: Public,
    examples: PORTFOLIO_EXAMPLES,
    exemption: None,
);

mod estimation;
mod properties;

use estimation::*;
use properties::*;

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
