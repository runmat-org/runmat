use super::{CONTRACT, LINK, OUTPUT, PLACEMENT, REFERENCE, SOURCE, VERIFICATION};
use crate::*;

const PLOT_REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks R2026a lime plot reference",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/stats/lime.plot.html",
    ),
};

const BLACKBOX: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "blackbox",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A regression or classification model object, or a function handle that returns one prediction per row of its input.",
};

const REST: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "Name,Value",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Options: QueryPoint, NumImportantPredictors, Type, DataLocality, NumNeighbors, NumSyntheticData, KernelWidth, BetaTolerance, SimpleModelType, CategoricalPredictors, Distance, Cov, P, Scale.",
};

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "results = lime(blackbox)",
            inputs: &[BLACKBOX],
            outputs: &OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "results = lime(blackbox,X)",
            inputs: &[
                BLACKBOX,
                BuiltinParamDescriptor {
                    name: "X",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Predictor data: a numeric matrix or a table, one row per observation.",
                },
            ],
            outputs: &OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "results = lime(blackbox,'CustomSyntheticData',customSyntheticData)",
            inputs: &[
                BLACKBOX,
                BuiltinParamDescriptor {
                    name: "customSyntheticData",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Pregenerated synthetic predictor data: a numeric matrix or a table.",
                },
            ],
            outputs: &OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "results = lime(___,'QueryPoint',queryPoint,'NumImportantPredictors',numImportantPredictors)",
            inputs: &[
                BuiltinParamDescriptor {
                    name: "___",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Variadic,
                    default: None,
                    description: "Any of the input combinations above.",
                },
                BuiltinParamDescriptor {
                    name: "queryPoint",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "One observation: a row vector or a one-row table.",
                },
                BuiltinParamDescriptor {
                    name: "numImportantPredictors",
                    ty: BuiltinParamType::IntegerScalar,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "The number of predictors the simple model uses.",
                },
            ],
            outputs: &OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "results = lime(___,Name,Value)",
            inputs: &[BLACKBOX, REST],
            outputs: &OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.LIME.INVALID_ARGUMENT",
            identifier: Some("RunMat:lime:InvalidArgument"),
            when: "An input or option is invalid: a function handle without Type or data, data that does not match the predictors, a missing value in the query point, a metric option for another metric, or an unsupported model.",
            message: "lime inputs must follow the documented syntaxes.",
        },
        BuiltinErrorDescriptor {
            code: "RM.LIME.TOO_MANY_OUTPUTS",
            identifier: Some("RunMat:lime:TooManyOutputs"),
            when: "More than one output is requested.",
            message: "lime returns one output.",
        },
    ],
};

pub const LIME_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "lime" },
    category: "stats/ml",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("lime"),
        slug: Some("lime"),
        summary: "Explain one prediction of a black-box model with a simple local model (LIME).",
        description: "`results = lime(blackbox,X)` creates a `lime` object for the model or function `blackbox` and the predictor data `X`. With `'QueryPoint',q,'NumImportantPredictors',m` it also explains the prediction at `q` with a simple model that uses at most `m` predictors: a weighted linear model or a shallow decision tree fitted to synthetic samples near `q`. `fit(results,q,m)` explains another point, and `plot(results)` shows the simple model.",
        keywords: &[
            "lime",
            "explainable",
            "interpretability",
            "local explanation",
            "surrogate model",
            "machine learning",
        ],
        related: &["fit", "plot", "fitctree", "fitclinear", "knnsearch", "pdist2", "predict"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Black boxes and predictor data",
                paragraphs: &[
                    "`blackbox` is a regression or classification model object (its class name starts with `Regression`, `CompactRegression`, `Classification` or `CompactClassification`), predicted through `predict`, or a function handle `f` that returns one prediction per row of a matrix or table. A function handle needs `'Type','regression'` or `'Type','classification'`, and X or `'CustomSyntheticData'`. A full model such as a `fitctree` tree carries its predictor data, so `lime(mdl)` needs no X.",
                    "X is a numeric matrix or a table with the predictors of the model, in the same order and without the response. Rows of X with missing values are dropped, and the `X` property keeps the remaining rows. Sparse data and ordinal categorical predictors are rejected. `'CustomSyntheticData',D` supplies the synthetic samples directly; `NumSyntheticData` is then the number of rows of D and X is empty.",
                    "Categorical predictors: in a table, logical, categorical, string, char and cellstr variables are categorical. `'CategoricalPredictors'` takes indices, a logical vector, predictor names or `'all'`; a model object supplies its own `CategoricalPredictors`. The `CategoricalPredictors` property lists their indices.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Algorithm",
                paragraphs: &[
                    "1. Synthetic data: continuous predictors are drawn from one multivariate normal distribution with the sample mean and covariance (`mvnrnd`), each categorical predictor from a multinomial distribution with the observed proportions (`rand`); both use the session random stream, so `rng` makes results reproducible. With `'DataLocality','global'` (default) the parameters come from all of X and lime draws `NumSyntheticData` (default 5000) samples once. With `'local'` they come from the `NumNeighbors` (default 1500, at most the number of observations) nearest neighbors of the query point (`knnsearch`), and every fit draws a new set.",
                    "2. The black box predicts every synthetic sample (`Fitted`). 3. Distances from the query point use `Distance`. 4. Each sample's weight is `exp(-(d/(sqrt(p)*KernelWidth))^2/2)`, where p is the number of predictors and `KernelWidth` defaults to 0.75. Distances are taken on the predictor values as given, so for predictors on large scales use `'seuclidean'` or a larger `KernelWidth`. If every weight underflows to zero, lime raises an error.",
                    "5. Simple model. Linear (default): categorical predictors become dummy variables with the query point's category as the reference group; weighted group orthogonal matching pursuit (one group per predictor) selects at most `numImportantPredictors` predictors. Regression fits the fitrlinear least-squares ridge objective with `Lambda = 1/n` and the kernel weights, solved exactly, so the solution satisfies every `BetaTolerance` (default 1e-4). Classification fits `fitclinear` one-vs-all: response +1 where the black box predicts the query point's class and -1 elsewhere; `SimpleModelFitted` is +1 when the simple model agrees with `BlackboxFitted`. Predictors whose coefficients are exactly zero are not reported, so `ImportantPredictors` may hold fewer than `numImportantPredictors` entries.",
                    "Tree (`'SimpleModelType','tree'`): classification fits `fitctree` with the kernel weights and `MaxNumSplits = numImportantPredictors`; regression fits a weighted regression tree with the fitrtree defaults (squared-error splits level by level, MinParentSize 10, MinLeafSize 1, best category subsets for categorical predictors). `ImportantPredictors` lists the predictors with positive predictor importance.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Distance metrics",
                paragraphs: &[
                    "Continuous data: `'euclidean'` (default), `'seuclidean'` (with `'Scale'`), `'mahalanobis'` (with `'Cov'`), `'cityblock'`, `'minkowski'` (with `'P'`, default 2), `'chebychev'`, `'cosine'`, `'correlation'`, `'spearman'`, or a function handle `D2 = distfun(ZI,ZJ)` that takes one 1-by-p observation and an s-by-p matrix and returns an s-by-1 vector. Query distances run on `pdist2` and neighbor searches on `knnsearch`; without `Scale` or `Cov` each uses the standard deviation or covariance of its own reference data (the synthetic data for weights, X for neighbors). `Cov`, `P` and `Scale` are valid only with their metric.",
                    "Mixed continuous and categorical data: `'goodall3'` (default) and `'ofd'`. Each predictor contributes to the mean over the p predictors: a continuous predictor contributes |x-q| divided by its range in the predictor data. In goodall3 a matching category contributes f(f-1)/(N(N-1)), where f is its count among the N observations, and a mismatch contributes 1. In ofd a match contributes 0 and a mismatch 1-1/(1+log(N/f(x))log(N/f(q))).",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Properties",
                paragraphs: &[
                    "All properties are read-only: `BlackboxModel`, `CategoricalPredictors`, `DataLocality`, `NumImportantPredictors`, `NumSyntheticData`, `QueryPoint`, `Type`, `X`, `BlackboxFitted` (the black-box prediction at the query point), `Fitted` (its predictions for `SyntheticData`), `ImportantPredictors` (column vector of predictor indices), `SimpleModel` (a `RegressionLinear`, `ClassificationLinear`, `RegressionTree` or `ClassificationTree` object), `SimpleModelFitted` and `SyntheticData`. Before a simple model is fitted the query-dependent properties are empty.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "plot",
                paragraphs: &[
                    "`plot(results)`, `plot(ax,results)` and `f = plot(___)` draw a horizontal bar graph of the simple model: coefficients sorted by magnitude (title \"LIME with Linear Model\", x-label \"Coefficient\") or predictor importance (title \"LIME with Decision Tree Model\", x-label \"Predictor Importance\"), with the y-label \"Predictor\". A categorical predictor shows its largest dummy variable, named like `Origin (EU vs. US)`. The subtitle shows the black-box and simple-model predictions at the query point; for a linear classification model a `SimpleModelFitted` of -1 reads `Not A`, where A is the black-box class. `f` is the figure handle.",
                ],
            },
        ],
        examples: &[
            BuiltinExample {
                id: "linear-handle",
                title: "Explain a regression function with a linear simple model",
                program: "rng('default');\nX = randn(300,3);\nf = @(X) 3*X(:,1) - 2*X(:,2) + 0.1*X(:,3);\nresults = lime(f, X, 'Type', 'regression', 'QueryPoint', [0.5 -0.5 0], ...\n    'NumImportantPredictors', 2, 'NumSyntheticData', 2000);\nimp = results.ImportantPredictors'\nbeta = results.SimpleModel.Beta'",
                display_output: Some("imp = [1 2]\nbeta = [3 -2] (to within 0.05)"),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(isequal(imp, [1 2])); assert(all(abs(beta - [3 -2]) < 0.05)); assert(abs(results.BlackboxFitted - 2.5) < 1e-12); assert(abs(results.SimpleModelFitted - 2.5) < 0.05);",
                },
            },
            BuiltinExample {
                id: "tree-classifier",
                title: "Explain a classification tree with a tree simple model and plot it",
                program: "rng('default');\nX = [randn(100,2) + 1.5; randn(100,2) - 1.5];\nY = [ones(100,1); 2*ones(100,1)];\nmdl = fitctree(X, Y);\nresults = lime(mdl, 'QueryPoint', [1 1], 'NumImportantPredictors', 2, ...\n    'SimpleModelType', 'tree', 'NumSyntheticData', 1000);\nf = plot(results);",
                display_output: None,
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::BrowserGraphics,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Figure {
                    minimum_figures: 1,
                    assertions: "assert(results.BlackboxFitted == 1); assert(isa(results.SimpleModel, 'ClassificationTree')); assert(numel(findobj(gca, 'Type', 'bar')) == 1);",
                },
            },
            BuiltinExample {
                id: "table-fit",
                title: "Explain a function of a table with a categorical predictor",
                program: "rng('default');\nWeight = 2 + rand(120,1);\nOrigin = repmat([\"US\"; \"EU\"; \"JP\"], 40, 1);\ntbl = table(Weight, Origin);\nf = @(T) 10*T.Weight + 5*(T.Origin == \"EU\");\nresults = lime(f, tbl, 'Type', 'regression', 'NumSyntheticData', 1000);\nresults = fit(results, tbl(2,:), 2);\ncat = results.CategoricalPredictors",
                display_output: Some("cat = 2"),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(cat == 2); assert(isa(results.SimpleModel, 'RegressionLinear')); assert(istable(results.SyntheticData)); assert(height(results.SyntheticData) == 1000); assert(abs(results.BlackboxFitted - f(tbl(2,:))) < 1e-12);",
                },
            },
            BuiltinExample {
                id: "local",
                title: "Generate synthetic data from the nearest neighbors of the query point",
                program: "rng('default');\nX = randn(400,2);\nf = @(X) sin(X(:,1)) + X(:,2).^2;\nresults = lime(f, X, 'Type', 'regression', 'DataLocality', 'local', ...\n    'NumNeighbors', 60, 'NumSyntheticData', 500);\nresults = fit(results, [0 1], 2, 'Distance', 'cityblock', 'KernelWidth', 0.5);\nn = results.NumSyntheticData",
                display_output: Some("n = 500"),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(n == 500); assert(strcmp(results.DataLocality, 'local')); assert(isequal(size(results.SyntheticData), [500 2])); assert(abs(results.SimpleModel.Beta(end) - 2) < 0.5);",
                },
            },
        ],
        example_exemption: None,
        faqs: &[],
        links: &[REFERENCE, PLOT_REFERENCE, SOURCE],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[SOURCE],
            verification: &VERIFICATION,
            notes: &[
                "Reviewed against the MathWorks lime reference (www.mathworks.com/help/stats/lime.html, R2026a) and lime.plot and lime.fit: the five constructor syntaxes, the 14 properties, every name-value argument with its default, the algorithm steps and the plot content.",
                "The page names the goodall3 and ofd metrics but gives no formulas; RunMat uses the Boriah, Chandola and Kumar (2008) definitions, which match the page's descriptions (a mismatch adds 1/p in goodall3; ofd gives a match zero distance and rarer mismatches more).",
            ],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Stable),
    },
    descriptor: &DESCRIPTOR,
    contract: CONTRACT,
    placement: PLACEMENT,
    link: LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: false,
};
