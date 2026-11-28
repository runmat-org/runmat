//! `bench`: the six-task speed check and its comparison with measured computers.

use crate::*;
use runmat_types::{CallInference, CallRequest, DynamicReason, EffectKind, ValueFact};

const COUNT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "N",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: Some("1"),
    description: "Number of times to run the six tasks; 0 shows only the reference computers.",
};
const TIMES: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "t",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "N-by-6 double matrix of seconds: LU, FFT, ODE, Sparse, 2-D and 3-D.",
};

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "bench",
            inputs: &[],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "bench(N)",
            inputs: &[COUNT],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "t = bench(N)",
            inputs: &[COUNT],
            outputs: &[TIMES],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.BENCH.COUNT",
            identifier: Some("RunMat:bench:InvalidCount"),
            when: "N is not a nonnegative integer scalar, or exceeds 1000.",
            message: "bench: N must be a nonnegative integer scalar",
        },
        BuiltinErrorDescriptor {
            code: "RM.BENCH.GRAPHICS",
            identifier: Some("RunMat:bench:GraphicsUnavailable"),
            when: "N is above zero and the session has no host that presents figures.",
            message: "bench times 2-D and 3-D graphics, and this session has no figure display",
        },
        BuiltinErrorDescriptor {
            code: "RM.BENCH.INPUTS",
            identifier: Some("RunMat:bench:TooManyInputs"),
            when: "More than one input is supplied.",
            message: "bench accepts at most one input",
        },
        BuiltinErrorDescriptor {
            code: "RM.BENCH.OUTPUTS",
            identifier: Some("RunMat:bench:TooManyOutputs"),
            when: "More than one output is requested.",
            message: "bench returns at most one output",
        },
        BuiltinErrorDescriptor {
            code: "RM.BENCH.CLOCK",
            identifier: Some("RunMat:bench:PhysicalClockUnavailable"),
            when: "The session has no physical performance clock.",
            message: "selected host does not provide physical performance time",
        },
    ],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() > 1 {
        diagnostics.push(crate::catalog::inference::argument_error(
            "RM-CATALOG-BENCH-ARITY",
            "bench accepts at most one input",
            1,
        ));
    }
    let outputs = if request.outputs.requested.known_count() == Some(0) {
        vec![]
    } else {
        vec![ValueFact::unknown(DynamicReason::RuntimeValue)]
    };
    crate::catalog::inference::finish_fixed_outputs(entry, request, outputs, diagnostics)
}

const SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection {
        heading: "Tasks",
        paragraphs: &[
            "`bench` times six fixed tasks and returns their times in this order: LU (factor a 512-by-512 dense matrix), FFT (transform 65,536 samples), ODE (solve the van der Pol equation with `ode45` over [0, 400]), Sparse (solve a 4096-by-4096 tridiagonal system with `\\`), 2-D (draw 20 frames of line plots with `plot` and `drawnow`) and 3-D (turn a 160-by-160 `surf` through 24 views with `view` and `drawnow`).",
            "Each task runs in a private workspace, so variables in your workspace do not change the tasks and the tasks leave no variables behind. The graphics tasks open a figure and close it when they finish. Every numerical task gathers its results, so a task that runs on a GPU is timed until its results are on the host.",
            "The times measure this session on this computer. They depend on the RunMat build, other work on the computer and, for the graphics tasks, the host that draws the figures. A session with no figure display, such as the command-line tool in headless mode, cannot run the graphics tasks: `bench` and `bench(N)` with N above zero fail with `RunMat:bench:GraphicsUnavailable` before any task runs, and `bench(0)` still shows the reference computers.",
        ],
    },
    BuiltinDocumentationSection {
        heading: "Comparison",
        paragraphs: &[
            "`bench` and `bench(N)` print a table of times and open the Computer Type Comparison figure: a horizontal bar chart of the total time of each computer, fastest at the top, with this computer's bar drawn again in a second color. With `N` runs, the comparison uses the fastest run of each task.",
            "The other rows are computers that RunMat measured with the same tasks, listed by operating system and hardware. `bench(0)` shows only those rows and runs no task; `t = bench(0)` returns a 0-by-6 matrix.",
            "`t = bench(N)` returns the N-by-6 matrix of times in seconds, one row per run, and shows no comparison.",
        ],
    },
];

const EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "times",
    title: "Time the tasks three times",
    program: "t = bench(3);\nsize(t)\nmin(t)",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Succeeds,
}];

pub(super) const BENCH: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "bench" },
    category: "timing",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("bench"),
        slug: Some("bench"),
        summary: "Time six standard tasks and compare this computer with measured computers.",
        description: "`bench` times LU, FFT, ODE, Sparse, 2-D and 3-D tasks on this computer, prints the times beside computers RunMat measured, and shows them in a comparison figure. `t = bench(N)` returns the times of N runs.",
        keywords: &["bench", "benchmark", "speed", "performance", "timing"],
        related: &["timeit", "tic", "toc", "profile"],
        sections: SECTIONS,
        examples: EXAMPLES,
        example_exemption: None,
        faqs: &[],
        links: &[BuiltinDocumentationLink {
            label: "MathWorks R2026a bench reference",
            target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/bench.html"),
        }],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "bench session runs",
                location: "runmat_core::session bench tests",
            }],
            notes: &[],
        },
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Stable),
    },
    descriptor: &DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            EffectKind::UserInterface,
            EffectKind::Clock,
            EffectKind::HostCallback,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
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
        execution_stack: runmat_types::ExecutionStackRequirement::Process,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: false,
};
