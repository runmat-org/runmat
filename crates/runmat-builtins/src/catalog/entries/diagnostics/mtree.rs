use crate::catalog::inference::finish_fixed_outputs;
use crate::*;
use runmat_types::{
    CallInference, CallRequest, CapabilityRequirement, DynamicReason, EffectKind, ValueFact,
};

const SOURCE_INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
        name: "source",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "MATLAB source text as a character vector, character matrix or string scalar, or a file name with '-file'.",
    };
const INPUTS: &[BuiltinParamDescriptor] = &[
    SOURCE_INPUT,
    BuiltinParamDescriptor {
        name: "option",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Optional,
        default: None,
        description: "'-file' to read the source from a file.",
    },
];
const TEXT_INPUTS: &[BuiltinParamDescriptor] = &[SOURCE_INPUT];
const OUTPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "T",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Node set holding every node of the parse tree.",
}];

pub const MTREE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "T = mtree(text)",
            inputs: TEXT_INPUTS,
            outputs: OUTPUTS,
        },
        BuiltinSignatureDescriptor {
            label: "T = mtree(filename, '-file')",
            inputs: INPUTS,
            outputs: OUTPUTS,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM-MTREE-INPUT",
            identifier: Some("RunMat:mtree:InvalidInput"),
            when: "The source, option, member or subscript is invalid.",
            message: "invalid mtree input",
        },
        BuiltinErrorDescriptor {
            code: "RM-MTREE-FILE",
            identifier: Some("RunMat:mtree:FileNotFound"),
            when: "The '-file' source is not in the current folder or on the search path.",
            message: "cannot open file",
        },
        BuiltinErrorDescriptor {
            code: "RM-MTREE-RANGE",
            identifier: Some("RunMat:mtree:NodeOutOfRange"),
            when: "A node number or set index is outside the tree or set.",
            message: "node is out of range",
        },
        BuiltinErrorDescriptor {
            code: "RM-MTREE-PARSER",
            identifier: Some("RunMat:mtree:ParserUnavailable"),
            when: "The host provides no source parser.",
            message: "this host does not provide a source parser",
        },
    ],
};

const SUBSREF_INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "T",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "mtree node set.",
    },
    BuiltinParamDescriptor {
        name: "S",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Standard object subscript structure.",
    },
];
const SUBSREF_OUTPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "value",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Member value or selected node set.",
}];

pub const MTREE_SUBSREF_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "value = mtree.subsref(T, S)",
        inputs: SUBSREF_INPUTS,
        outputs: SUBSREF_OUTPUTS,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM-MTREE-SUBSREF-INPUT",
            identifier: Some("RunMat:mtree:InvalidInput"),
            when: "The receiver, member or subscript is invalid.",
            message: "invalid mtree input",
        },
        BuiltinErrorDescriptor {
            code: "RM-MTREE-SUBSREF-MEMBER",
            identifier: Some("MATLAB:noSuchMethodOrField"),
            when: "The member is not an mtree member.",
            message: "Unrecognized method, property, or field",
        },
        BuiltinErrorDescriptor {
            code: "RM-MTREE-SUBSREF-RANGE",
            identifier: Some("RunMat:mtree:NodeOutOfRange"),
            when: "A node number or set index is outside the tree or set.",
            message: "node is out of range",
        },
    ],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    finish_fixed_outputs(
        entry,
        request,
        vec![ValueFact::unknown(DynamicReason::RuntimeValue)],
        vec![],
    )
}

const PLACEMENT: BuiltinPlacementContract = BuiltinPlacementContract {
    preparation: BuiltinOperandPreparation::RuntimeOwned,
    portability: BuiltinPortability::NativeAndWasm,
    accelerator: BuiltinAcceleratorPolicy::Forbidden,
    residency: BuiltinResidencyPolicy::Host,
    fusion: BuiltinFusionPolicy::Boundary,
    distributed: BuiltinDistributedPolicy::Unsupported,
};
const LINK: BuiltinLinkContract = BuiltinLinkContract {
    reachability: BuiltinReachability::Always,
    policy: BuiltinLinkPolicy::PortableRuntime,
    execution_stack: runmat_types::ExecutionStackRequirement::Any,
    artifact_dependencies: &[],
};

pub const MTREE_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "mtree" },
    category: "diagnostics",
    descriptor: &MTREE_DESCRIPTOR,
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("mtree"),
        slug: Some("mtree"),
        summary: "Parse MATLAB source into a set of tree nodes without running it.",
        description: "Call `T = mtree(text)` or `T = mtree('analysis.m', '-file')`, then find nodes by kind and read their names, lines and character positions. MathWorks publishes no formal reference for mtree; RunMat implements the commonly used members listed here.",
        keywords: &["parse tree", "source analysis", "mtfind", "syntax tree"],
        related: &["checkcode", "codeIssues"],
        sections: &[
            BuiltinDocumentationSection { heading: "Parse text or a file", paragraphs: &[
                "Pass source text as a character vector, a character matrix (its rows become lines) or a string scalar. With `'-file'`, the first input is a file name; a relative name not found in the current folder is looked up on the search path. Comments are not nodes.",
                "The result is a node set that holds every node in source order, numbered from 1. Node 1 is the first top-level node: `FUNCTION` for a function file, `CLASSDEF` for a class file and `EXPR` for a script. A syntax error produces a tree with one `ERR` node whose string is the parser message.",
            ] },
            BuiltinDocumentationSection { heading: "Select nodes", paragraphs: &[
                "`T.mtfind('Kind', K)` returns the nodes of the set whose kind is `K`; `K` can be a cell array of kinds. `T.select(i)` returns the set holding node number `i` of the whole tree, as returned by `indices`. `T(k)` selects the `k`-th nodes of the set, and a logical vector with one element per node selects by mask.",
                "`count` is the number of nodes in the set and `indices` their node numbers. `kinds` and `strings` return each node's kind and text as a column cell array; `kind` returns the first node's kind. `lineno` and `lastone` return each node's first and last line, and `position` its 1-based character offset in the text. Identifiers and literals carry their text; other nodes have an empty string.",
            ] },
            BuiltinDocumentationSection { heading: "Node kinds", paragraphs: &[
                "Function definitions are `FUNCTION`, class definitions `CLASSDEF`, and each expression or assignment statement is wrapped in an `EXPR` node. Names, including called functions, are `ID`. Anonymous-function parameters and their uses in the body are `ANONID`. The `lastone` of a `FUNCTION` node is the line of its `end`, nested functions included.",
                "RunMat names the other kinds: `EQUALS` (assignment), `CALL` and `DCALL` (function and command-syntax calls), `SUBSCR` and `CELL` (paren and brace indexing), `DOT` with `FIELD` (field access), `ANON`, `AT` (function handle), `LB` and `LC` with `ROW` (matrix and cell literals), `INT`, `DOUBLE`, `CHARVECTOR` and `STRING` literals, operators such as `PLUS` or `EQ`, `NOT` for `~` (including ignored inputs and outputs), and the control-flow kinds `IF`, `ELSEIF`, `ELSE`, `FOR`, `PARFOR`, `WHILE`, `SWITCH`, `CASE`, `OTHERWISE`, `TRY` and `CATCH`. Tree navigation members such as parent and child links are not available.",
            ] },
        ],
        examples: &[BuiltinExample {
            id: "function-blocks",
            title: "Find the first and last line of each function",
            program: "T = mtree(sprintf('function a = f(x)\\na = x;\\nend\\nfunction g\\nend'));\nfns = T.mtfind('Kind', 'FUNCTION');\nfirst = fns.lineno;\nlast = fns.lastone;",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(first, [1; 4]));\nassert(isequal(last, [3; 5]));" },
        }],
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[EffectKind::EnvironmentRead, EffectKind::FilesystemRead, EffectKind::HostCallback, EffectKind::MaySuspend, EffectKind::MayThrow],
        capabilities: &[CapabilityRequirement::HostRuntime, CapabilityRequirement::Filesystem],
    },
    placement: PLACEMENT,
    link: LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: Some(&BuiltinIntegerAuditDescriptor { kind: BuiltinIntegerAuditKind::NotApplicable, canonical_builtin: None, notes: "Source text, file names and options are text." }),
    suppress_auto_output: false,
};

pub const MTREE_SUBSREF_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "mtree.subsref" },
    category: "diagnostics",
    descriptor: &MTREE_SUBSREF_DESCRIPTOR,
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("mtree.subsref"),
        slug: Some("mtree-subsref"),
        summary: "Read a member of an mtree node set or select nodes from it.",
        description: "The runtime calls `value = mtree.subsref(T, S)` for `T.member`, `T.mtfind(...)`, `T.select(i)` and `T(k)`. Selections return new node sets; the receiver is unchanged.",
        keywords: &["mtree", "subsref", "parse tree"],
        related: &["mtree"],
        sections: &[BuiltinDocumentationSection { heading: "Members", paragraphs: &[
            "Members are `count`, `indices`, `kind`, `kinds`, `strings`, `lineno`, `lastone`, `position`, `mtfind` and `select`; their behavior is described on the mtree page. Further subscripts apply to the returned value, so `T.select(1).kind` and `T.strings{2}` work. Any other member name raises `MATLAB:noSuchMethodOrField`.",
        ] }],
        examples: &[BuiltinExample {
            id: "anonymous-parameters",
            title: "Locate anonymous-function parameters",
            program: "T = mtree('f = @(x, yyz) strrep(x, ''x'', yyz)');\nanon = T.mtfind('Kind', 'ANONID');\nnames = anon.strings;\nat = anon.position;",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(names, {'x'; 'yyz'; 'x'; 'yyz'}));\nassert(isequal(at, [7; 10; 22; 30]));" },
        }],
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::DeterministicReadOnly,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[EffectKind::MaySuspend, EffectKind::MayThrow],
        capabilities: &[],
    },
    placement: PLACEMENT,
    link: LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: Some(&BuiltinIntegerAuditDescriptor { kind: BuiltinIntegerAuditKind::NotApplicable, canonical_builtin: None, notes: "Node numbers are doubles; member names are text." }),
    suppress_auto_output: false,
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] =
    &[&MTREE_CATALOG_ENTRY, &MTREE_SUBSREF_CATALOG_ENTRY];
