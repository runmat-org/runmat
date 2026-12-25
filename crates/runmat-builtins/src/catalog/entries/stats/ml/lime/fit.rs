use super::{CONTRACT, LINK, OUTPUT, PLACEMENT, SOURCE, VERIFICATION};
use crate::*;

const REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks R2026a lime fit reference",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/stats/lime.fit.html",
    ),
};

const RESULTS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "results",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A lime object.",
};

const QUERY: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "queryPoint",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "One observation: a row vector or a one-row table.",
};

const COUNT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "numImportantPredictors",
    ty: BuiltinParamType::IntegerScalar,
    arity: BuiltinParamArity::Optional,
    default: None,
    description: "The number of predictors the simple model uses (default: the object's NumImportantPredictors).",
};

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "newresults = fit(results,queryPoint,numImportantPredictors)",
            inputs: &[RESULTS, QUERY, COUNT],
            outputs: &OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "newresults = fit(results,queryPoint,numImportantPredictors,Name,Value)",
            inputs: &[
                RESULTS,
                QUERY,
                COUNT,
                BuiltinParamDescriptor {
                    name: "Name,Value",
                    ty: BuiltinParamType::NameValuePairs,
                    arity: BuiltinParamArity::Variadic,
                    default: None,
                    description: "BetaTolerance, Cov, Distance, KernelWidth, NumNeighbors, NumSyntheticData, P, Scale, SimpleModelType.",
                },
            ],
            outputs: &OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.FIT.UNSUPPORTED_OBJECT",
            identifier: Some("RunMat:fit:UnsupportedObject"),
            when: "The first input is not a lime object.",
            message: "fit: the first input must be a lime object.",
        },
        BuiltinErrorDescriptor {
            code: "RM.FIT.INVALID_ARGUMENT",
            identifier: Some("RunMat:lime:InvalidArgument"),
            when: "The query point or an option is invalid, or numImportantPredictors is missing and the object has none.",
            message: "fit inputs must follow the documented syntaxes.",
        },
    ],
};

pub const FIT_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "fit" },
    category: "stats/ml",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("fit"),
        slug: Some("fit"),
        summary: "Fit the simple model of a lime object for a new query point.",
        description: "`newresults = fit(results,queryPoint,numImportantPredictors)` returns a copy of the `lime` object `results` that explains the black-box prediction at `queryPoint` with a simple model of at most `numImportantPredictors` predictors. Assign the output to `results` to replace it.",
        keywords: &["fit", "lime", "explainable", "local explanation"],
        related: &["lime", "plot"],
        sections: &[BuiltinDocumentationSection {
            heading: "Options",
            paragraphs: &[
                "Every option defaults to the value the object was created with: `SimpleModelType`, `KernelWidth`, `BetaTolerance`, `Distance` (with `Cov`, `P` or `Scale`), `NumNeighbors` and `NumSyntheticData`. A value given to `fit` applies to the returned object. A new `Distance` starts without the previous metric's `Cov`, `P` or `Scale`. `NumNeighbors` is valid only for `'DataLocality','local'`.",
                "With global data locality, `fit` reuses the object's synthetic data and predictions. With local data locality, `fit` estimates the distribution from the `NumNeighbors` nearest neighbors of the query point and draws `NumSyntheticData` new samples, which become the new object's `SyntheticData` and `Fitted`. The algorithm and the simple models are described on the `lime` page.",
            ],
        }],
        examples: &[BuiltinExample {
            id: "refit",
            title: "Explain a second query point with a tree simple model",
            program: "rng('default');\nX = randn(300,3);\nf = @(X) 4*(X(:,1) > 0) + X(:,3);\nresults = lime(f, X, 'Type', 'regression', 'NumSyntheticData', 1000);\nresults = fit(results, [0.2 0 0], 1, 'SimpleModelType', 'tree');\nimp = results.ImportantPredictors",
            display_output: Some("imp = 1"),
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(imp == 1); assert(isa(results.SimpleModel, 'RegressionTree')); assert(results.NumImportantPredictors == 1);",
            },
        }],
        example_exemption: None,
        faqs: &[],
        links: &[REFERENCE, SOURCE],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[SOURCE],
            verification: &VERIFICATION,
            notes: &["Reviewed against the MathWorks lime.fit reference (www.mathworks.com/help/stats/lime.fit.html, R2026a): both syntaxes, every name-value argument and its default from the lime object, and the local-locality regeneration of synthetic data."],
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
