//! Maximum likelihood point-estimate and confidence-interval contract.

use crate::*;
use runmat_types::{
    CallInference, CallRequest, EffectKind, ExecutionStackRequirement, NumericClass, NumericDomain,
    NumericFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

const INPUTS: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        name: "x",
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Real dense host double or single vector of observations, or a two-column matrix of [lower upper] rows for interval-censored data.",
    },
    BuiltinParamDescriptor {
        name: "NameValue",
        ty: BuiltinParamType::NameValuePairs,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Supported options: Distribution, NTrials, mu, Theta, Frequency, Alpha, Censoring, TruncationBounds, pdf, cdf, logpdf, logsf, nloglf, Start, LowerBound, UpperBound, Options, and OptimFun.",
    },
];
const POINT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "phat",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Row vector of maximum likelihood parameter estimates (single for single data).",
};
const INTERVAL: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "pci",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Optional,
    default: None,
    description:
        "2-by-k array of lower and upper confidence limits for the fitted parameters (single for single data).",
};
const SIGNATURES: [BuiltinSignatureDescriptor; 2] = [
    BuiltinSignatureDescriptor {
        label: "phat = mle(x, Name=Value, ...)",
        inputs: &INPUTS,
        outputs: &[POINT],
    },
    BuiltinSignatureDescriptor {
        label: "[phat,pci] = mle(x, Name=Value, ...)",
        inputs: &INPUTS,
        outputs: &[POINT, INTERVAL],
    },
];
pub const MLE_ERROR_INVALID_ARGUMENT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.MLE.INVALID_ARGUMENT",
    identifier: Some("RunMat:mle:InvalidArgument"),
    when: "An observation, frequency, or supported option is invalid.",
    message: "mle: invalid argument",
};

const ERRORS: [BuiltinErrorDescriptor; 3] = [
    MLE_ERROR_INVALID_ARGUMENT,
    BuiltinErrorDescriptor {
        code: "RM.MLE.NUMERICAL",
        identifier: Some("RunMat:mle:Numerical"),
        when: "A fit or confidence bound cannot be computed within the available numerical range.",
        message: "mle: numerical failure",
    },
    BuiltinErrorDescriptor {
        code: "RM.MLE.UNSUPPORTED_FORM",
        identifier: Some("RunMat:mle:UnsupportedForm"),
        when: "The requested output, family, or likelihood form is not supported.",
        message: "mle: unsupported form",
    },
];
pub const MLE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &ERRORS,
};

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("mle"),
    slug: Some("mle"),
    summary: "Estimate distribution parameters by maximum likelihood.",
    description: "`phat = mle(x)` fits a Normal distribution to a real dense double vector. Use `Distribution` to choose another supported family and `Frequency` to count repeated observations without expanding the sample.",
    keywords: &["mle", "maximum likelihood", "statistics", "distribution", "frequency"],
    related: &["fitdist"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Point estimates",
            paragraphs: &[
                "Normal returns `[mu sigma]`, with variance divided by the total frequency. Lognormal returns the mean and standard deviation of the logged observations and requires positive values. Exponential returns the mean and requires nonnegative observations and a positive mean. Poisson returns the rate and requires nonnegative integer observations.",
                "Gamma returns `[shape scale]`. Weibull, also spelled `wbl`, returns `[scale shape]`. These fits require distinct positive observations and a converged shape estimate.",
                "Bernoulli returns `p` and requires 0/1 data. Binomial returns `p` and requires `NTrials`, a positive integer scalar or one count per observation; each observation must be an integer between 0 and its trial count. Geometric returns `p = 1/(1+mean)` for nonnegative integer data. Discrete Uniform, also `unid`, returns the maximum of positive integer data. Uniform returns `[a b]`, the minimum and maximum. Rayleigh returns the scale `sqrt(sum(x.^2)/(2n))` for nonnegative data. Half Normal, also `hn`, returns `sigma` with location `mu` (default 0); data below `mu` is an error. InverseGaussian returns `[mu lambda]` for positive data.",
                "Supply one nonnegative integer-valued double frequency per observation. A zero frequency, a NaN observation, or a NaN frequency omits that observation. Retained observations and frequencies must be finite.",
                "Use either `Name=Value` or quoted name-value pairs.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Confidence limits",
            paragraphs: &[
                "`[phat,pci] = mle(...)` returns a confidence interval for each parameter. Each column of `pci` corresponds to a parameter in `phat`; the first row contains lower limits and the second contains upper limits.",
                "RunMat uses exact equal-tailed intervals for uncensored Normal, Lognormal, Exponential, and Poisson fits. An all-zero Poisson sample has a lower limit of zero. Gamma and Weibull use asymptotic Wald intervals based on the joint information in log-parameter coordinates.",
                "Bernoulli and Binomial use exact Clopper-Pearson intervals on the total successes and trials (lower limit 0 when no success, upper limit 1 when every trial succeeds). Rayleigh uses the exact chi-square pivot with `2n` degrees of freedom. Uniform and Discrete Uniform use the exact one-sided pivot of the sample range or maximum at level `Alpha`: the maximum is the lower limit of `n` and `floor(max/Alpha^(1/n))` its upper limit; Uniform gives `a` the interval `[max - r, min]` and `b` the interval `[max, min + r]` with `r = (max - min)/Alpha^(1/n)`. Geometric uses a Wald interval on `p` clipped to [0,1]. Half Normal and InverseGaussian use Wald intervals in log-parameter coordinates.",
                "Beta, BirnbaumSaunders, Burr, Extreme Value (`ev`), Generalized Extreme Value (`gev`, parameters `[k sigma mu]`), Generalized Pareto (`gp`, parameters `[k sigma]`), Logistic, LogLogistic, Nakagami, Negative Binomial (`nbin`, parameters `[R P]`), Rician and tLocationScale have no closed-form estimates. RunMat maximizes their likelihood with the Nelder-Mead search that `fminsearch` uses, from moment-based starting values, over logarithms of the positive parameters. Their intervals are Wald intervals from the observed information (the inverse of the Hessian of the negative log-likelihood): positive parameters use the interval of their logarithm, the Rician noncentrality `s` uses a symmetric interval clipped at zero, and other parameters use a symmetric interval. `Theta` sets the Generalized Pareto threshold (default 0); every observation must be at or above it.",
                "`Alpha` sets the significance level. It must be strictly between zero and one and defaults to `0.05` for 95% confidence. It does not affect the point estimates.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Censored, interval and truncated data",
            paragraphs: &[
                "`Censoring` marks each observation as fully observed (0), right-censored (1) or left-censored (-1); a logical vector marks right-censored observations. Interval-censored data is a two-column matrix of `[lower upper]` rows: `[t t]` is observed, `[-Inf t]` left-censored, `[t Inf]` right-censored and `[a b]` known to lie between `a` and `b`. `Censoring` is ignored for two-column data.",
                "`TruncationBounds=[L U]` fits the distribution truncated to `[L, U]`. Every observation must lie within the bounds.",
                "An observed value contributes `log f(x)` to the log-likelihood, a left-censored value `log F(x)`, a right-censored value `log(1 - F(x))` and an interval `log(F(b) - F(a))`; truncation subtracts `log(F(U) - F(L))` per observation. RunMat maximizes this likelihood with the Nelder-Mead search that `fminsearch` uses, starting from the family's fit to the observed values (interval midpoints), over logarithms of the positive parameters. Pass `Start` to choose the starting values. Intervals are Wald intervals from the observed information, on the log scale for positive parameters.",
                "`Censoring` and two-column interval data apply to Birnbaum-Saunders, Burr, Exponential, Extreme Value, Gamma, InverseGaussian, Logistic, LogLogistic, Lognormal, Nakagami, Normal, Rician, tLocationScale and Weibull. `TruncationBounds` applies to Beta, Birnbaum-Saunders, Burr, Exponential, Extreme Value, Gamma, Generalized Extreme Value, Generalized Pareto, Half Normal, InverseGaussian, Logistic, LogLogistic, Lognormal, Nakagami, Normal, Poisson, Rayleigh, Rician, Stable, tLocationScale and Weibull. Other families raise `RunMat:mle:InvalidArgument` for censored or truncated data. Each family's own distribution function gives `F`. For Rician data, `1 - F(x)` is the Marcum Q function `Q1(s/sigma, x/sigma)`, evaluated as its Poisson mixture of regularized gamma tails so that both tails keep full relative accuracy.",
                "Burr and Stable fits of truncated, left-censored or interval-censored data require `Start`.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Custom distributions",
            paragraphs: &[
                "Define the distribution with `pdf` (and `cdf` for censored or truncated data), with `logpdf` (and `logsf`, the log survival function, for censored or truncated data), or with `nloglf`. `pdf`, `cdf`, `logpdf` and `logsf` are called as `f(x, p1, ..., pk)` with `x` a column of observations and each parameter a scalar, and return one value per observation. `nloglf` is called as `nloglf(params, data, cens, freq)` with `params` a row vector, and receives the truncation bounds as a fifth argument when `TruncationBounds` is set; it returns the scalar negative log-likelihood. Any function may be given as a cell array `{f, a1, a2, ...}`; the extra arguments follow the parameters.",
                "`Start` is required and sets the number of parameters. `LowerBound` and `UpperBound` bound each parameter (defaults `-Inf` and `Inf`). `Options` is a `statset` structure; RunMat reads `MaxIter` (default 200), `MaxFunEvals` (default 400), `TolX` and `TolFun` (default 1e-6) and `FunValCheck` (default \"on\": a NaN negative log-likelihood raises `RunMat:mle:InvalidFunctionValue`). `Options` also applies to built-in families fitted to censored or truncated data, which otherwise converge to `TolX` 1e-10 and `TolFun` 1e-12.",
                "`OptimFun=\"fminsearch\"` (default) searches the parameters directly and treats a point outside the bounds as having zero likelihood. `OptimFun=\"fmincon\"` searches transformed coordinates that map onto the bounds, so the estimate can reach a bound exactly. Intervals for custom distributions are symmetric Wald intervals from the observed information.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Single-precision data",
            paragraphs: &[
                "Single-precision data is fitted in double precision; `phat` and `pci` are returned as single.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Stable distribution",
            paragraphs: &[
                "`Distribution=\"Stable\"` returns `[alpha beta gam delta]` for the stable distribution S(alpha, beta, gam, delta; 0) of the stable distribution reference: shape `0 < alpha <= 2`, skewness `-1 <= beta <= 1`, scale `gam > 0` and location `delta`. For example, `alpha = 2` is the normal distribution with standard deviation `sqrt(2)*gam`, and `alpha = 1, beta = 0` is the Cauchy distribution.",
                "The stable density has no closed form. RunMat evaluates it, and the distribution function for `TruncationBounds`, by numerical inversion of the characteristic function, in the direct integration form of Nolan (1997) that the reference names, with adaptive Gauss-Kronrod quadrature. As in the reference, `alpha` within 0.02 of 1 is treated as 1. The search starts from `delta` at the median, `alpha` matched to the ratio of the 5-95 and 25-75 percentile spreads, `gam` from the interquartile range and `beta = 0`; parameters are searched within their ranges. `pci` holds Wald intervals clipped to the parameter ranges, on the log scale for `gam`.",
                "Censoring does not apply to the Stable family.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Workspace and gpuArray data",
            paragraphs: &[
                "Fitting requires an unbounded host-memory policy. Normal and Lognormal fits require a positive estimated scale. RunMat reports a numerical error if the confidence bounds exceed the supported precision or the pivot does not converge.",
                "gpuArray data and option values are gathered to the host for the fit, and `phat` and `pci` are returned as gpuArrays on the same device. Custom `pdf`, `cdf`, `logpdf`, `logsf` and `nloglf` functions receive the gathered host values. The Stable family does not accept gpuArray data and raises `RunMat:mle:InvalidArgument`.",
            ],
        },
    ],
    examples: &[BuiltinExample {
        id: "example-1",
        title: "Fit a Normal distribution with repeated observations and confidence limits",
        program: "x = [1;3;NaN];\nw = [1;3;2];\n[p,ci] = mle(x, Frequency=w)",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(size(p),[1 2])); assert(abs(p(1)-2.5)<1e-12); assert(abs(p(2)-sqrt(0.75))<1e-12); assert(isequal(size(ci),[2 2]) && all(ci(1,:) < p & p < ci(2,:)));",
        },
    },
    BuiltinExample {
        id: "example-2",
        title: "Fit a Generalized Extreme Value distribution by likelihood search",
        program: "x = [0.5 1.2 2.3 0.8 1.9 3.1 1.1 0.7 2.6 1.4 4.2 0.9 1.6 2.0 1.3];\n[p,ci] = mle(x, Distribution=\"gev\")",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(size(p),[1 3]) && p(2) > 0); assert(isequal(size(ci),[2 3]) && all(ci(1,:) < p & p < ci(2,:)));",
        },
    },
    BuiltinExample {
        id: "example-3",
        title: "Fit a custom exponential density to right-censored data",
        program: "x = [0.5 1.2 2.3 0.8 1.9 3.1 1.1 0.7 2.6 1.4];\nc = [0 0 1 0 0 1 0 0 0 0];\npdf = @(t, lambda) lambda * exp(-lambda * t);\ncdf = @(t, lambda) 1 - exp(-lambda * t);\nlambda = mle(x, pdf=pdf, cdf=cdf, Start=1, Censoring=c)",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(abs(lambda - sum(1 - c) / sum(x)) < 1e-3);",
        },
    },
    BuiltinExample {
        id: "example-4",
        title: "Fit a Birnbaum-Saunders distribution to doubly censored data",
        program: "x = [0.21 0.35 0.48 0.52 0.66 0.81 0.95 1.10 1.42 1.90 0.15 2.40];\nc = [0 0 0 0 0 0 0 0 0 0 -1 1];\n[p,ci] = mle(x, Distribution=\"BirnbaumSaunders\", Censoring=c)",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(size(p),[1 2]) && all(p > 0)); assert(isequal(size(ci),[2 2]) && all(ci(1,:) < p & p < ci(2,:)));",
        },
    },
    BuiltinExample {
        id: "example-5",
        title: "Fit a stable distribution with a capped search",
        program: "x = [-2.1 -0.9 -0.4 -0.2 0.0 0.1 0.3 0.4 0.6 0.9 1.3 2.2 4.8 -6.5 0.2 -0.1 0.5 -0.6 1.1 -1.4];\np = mle(x, Distribution=\"Stable\", Options=statset(\"MaxIter\", 40, \"MaxFunEvals\", 80))",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(size(p),[1 4]) && p(1) > 0 && p(1) <= 2 && abs(p(2)) <= 1 && p(3) > 0);",
        },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[
        BuiltinDocumentationLink { label: "fitdist", target: BuiltinDocumentationLinkTarget::Builtin("fitdist") },
        BuiltinDocumentationLink { label: "MATLAB R2026a reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/stats/mle.html") },
    ],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
            label: "Maximum likelihood estimates and confidence intervals",
            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/stats/summary/fitted_distribution/mle.rs"),
        }],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::IntegrationTest,
            label: "Compiled point estimates and confidence intervals",
            location: "crates/runmat-vm/tests/stats_ml.rs",
        }],
        notes: &["Reviewed against the MathWorks mle reference (www.mathworks.com/help/releases/R2026a/stats/mle.html): every Distribution value including Stable, the Censoring and TruncationBounds family lists, two-column interval data, Start requirements for Burr and Stable, custom pdf/cdf, logpdf/logsf and nloglf forms, Options and OptimFun, and the GPU usage notes (Stable excluded). The stable density follows the stable distribution reference (www.mathworks.com/help/stats/stable-distribution.html): S0 parameterization, direct integration (Nolan 1997), alpha within 0.02 of 1 rounded to 1."],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Stable),
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        return crate::catalog::inference::finish_positional(
            entry,
            request,
            ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue),
        );
    }
    let kind = ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Double,
        domain: NumericDomain::Real,
    });
    let point = ValueFact::proven(
        kind.clone(),
        ShapeFact::from(vec![Some(1), None]),
        StorageFact::Unknown,
    );
    let interval = ValueFact::proven(
        kind,
        ShapeFact::from(vec![Some(2), None]),
        StorageFact::Dense,
    );
    crate::catalog::inference::finish_fixed_outputs(
        entry,
        request,
        vec![point, interval],
        Vec::new(),
    )
}

pub const MLE_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "mle" },
    category: "stats/summary",
    documentation: DOCUMENTATION,
    descriptor: &MLE_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Pure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[EffectKind::MaySuspend, EffectKind::MayThrow],
        capabilities: &[],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Forbidden,
        residency: BuiltinResidencyPolicy::Host,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::Unsupported,
    },
    link: BuiltinLinkContract {
        reachability: BuiltinReachability::Always,
        policy: BuiltinLinkPolicy::PortableRuntime,
        execution_stack: ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: false,
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&MLE_CATALOG_ENTRY];
