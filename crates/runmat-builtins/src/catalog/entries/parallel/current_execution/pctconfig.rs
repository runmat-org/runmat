use crate::*;
use runmat_types::{CallInference, CallRequest, EffectKind, StructFact, ValueFact, ValueKindFact};
use std::collections::BTreeMap;

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_fixed(
        entry,
        request,
        ValueFact::scalar(ValueKindFact::Struct(StructFact::scalar(
            BTreeMap::new(),
            false,
        ))),
        Vec::new(),
    )
}

const OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "config",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Structure with fields portrange and hostname holding the session's settings after the call.",
}];
const PAIRS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "Name",
        ty: BuiltinParamType::StringScalar,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "'hostname' or 'portrange' (any letter case). Also accepted: a scalar structure of properties, or a cell array of names followed by a cell array of values.",
    },
    BuiltinParamDescriptor {
        name: "Value",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "hostname: character vector or string scalar. portrange: [minport maxport] or 0 for ephemeral ports.",
    },
];

pub const PCTCONFIG_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor { label: "config = pctconfig()", inputs: &[], outputs: OUTPUT },
        BuiltinSignatureDescriptor { label: "pctconfig(Name,Value)", inputs: PAIRS, outputs: &[] },
        BuiltinSignatureDescriptor { label: "config = pctconfig(Name,Value,...)", inputs: PAIRS, outputs: OUTPUT },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor { code: "RM.PCTCONFIG.INVALID_OPTIONS", identifier: Some("RunMat:pctconfig:InvalidOptions"),
            when: "The arguments are not name-value pairs, a scalar structure, or matching cell arrays of names and values.",
            message: "pctconfig expects name-value pairs, a scalar structure, or a cell array of names with a cell array of values" },
        BuiltinErrorDescriptor { code: "RM.PCTCONFIG.UNKNOWN_PROPERTY", identifier: Some("RunMat:pctconfig:UnknownProperty"),
            when: "A property name is neither 'hostname' nor 'portrange'.",
            message: "'name' is not a pctconfig property; the properties are 'hostname' and 'portrange'" },
        BuiltinErrorDescriptor { code: "RM.PCTCONFIG.INVALID_PORT_RANGE", identifier: Some("RunMat:pctconfig:InvalidPortRange"),
            when: "portrange is not 0 or an ordered pair of integer ports from 1 to 65535.",
            message: "'portrange' must be 0 for ephemeral ports or a two-element vector [minport maxport]" },
        BuiltinErrorDescriptor { code: "RM.PCTCONFIG.INVALID_HOSTNAME", identifier: Some("RunMat:pctconfig:InvalidHostname"),
            when: "hostname is not text, or not a valid host name or IP address.",
            message: "'hostname' must be a short or fully qualified host name, or an IP address" },
        BuiltinErrorDescriptor { code: "RM.PCTCONFIG.TOO_MANY_OUTPUTS", identifier: Some("RunMat:pctconfig:TooManyOutputs"),
            when: "More than one output is requested.", message: "pctconfig returns one structure" },
        BuiltinErrorDescriptor { code: "RM.PCTCONFIG.UNAVAILABLE_IN_BROWSER", identifier: Some("RunMat:pctconfig:UnavailableInBrowser"),
            when: "A setting is changed in the browser, where the session opens no listening ports.",
            message: "pctconfig settings are not yet available in the browser in this release" },
    ],
};

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("pctconfig"),
    slug: Some("pctconfig"),
    summary: "Query or set the host name and port range this session uses for listening ports.",
    description: "Session settings for the host name that peers use to reach this session and the port range for its listening ports.",
    keywords: &["pctconfig", "port range", "hostname", "listening port", "parallel", "network"],
    related: &["parpool", "parcluster", "batch"],
    sections: &[
        BuiltinDocumentationSection { heading: "Calling forms", paragraphs: &[
            "config = pctconfig() returns the current settings as a structure with fields portrange and hostname. A new session starts with portrange 0 (ephemeral ports) and hostname set to this machine's host name.",
            "pctconfig(Name,Value) sets one or more properties. config = pctconfig(Name,Value,...) also returns the settings after the change. Name-value arguments can be pairs such as pctconfig('hostname','fdm4','portrange',[21000 22000]), Name=Value syntax, a scalar structure whose field names are property names, or a cell array of names followed by a cell array of values. Property names match in any letter case, and a later value for the same property replaces an earlier one.",
            "portrange is [minport maxport], a row or column of two integers with 1 <= minport <= maxport <= 65535, or 0 for ephemeral ports. The output always reports a range as a 1-by-2 double row. hostname is a character vector or string scalar holding a short host name, a fully qualified domain name, or an IP address; a trailing dot is removed.",
            "All supplied properties are validated before any of them changes, so a call with one invalid value leaves both settings unchanged. The settings belong to the session: they do not persist to a later session, and each worker session has its own. To set a worker's port range, call pctconfig in its taskStartup file.",
        ] },
        BuiltinDocumentationSection { heading: "Where the settings apply", paragraphs: &[
            "A native host that opens a listening port for the session binds a port inside portrange (or an ephemeral port for 0) and advertises hostname with the bound port as the route peers connect to. Set them before starting the pool or job that opens the port.",
            "Local process pools (parpool('Processes'), batch and createJob on the local cluster) communicate with their workers over process pipes and open no listening port, and remote workers that join through the relay connect outward. Those paths run the same with any settings.",
            "In the browser, pctconfig() reports portrange 0 and an empty hostname because the browser session opens no listening ports. Changing a setting there is refused with RunMat:pctconfig:UnavailableInBrowser.",
            "The reference example's displayed output also lists poolstarttimeout. The reference does not document it as a property, and RunMat does not report it.",
        ] },
    ],
    examples: &[BuiltinExample {
        id: "pctconfig-set-and-query",
        title: "Set the host name and port range, then read them back",
        program: "pctconfig('hostname','fdm4','portrange',[21000 22000]);\nconfig = pctconfig();",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Native,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(strcmp(config.hostname,'fdm4')); assert(isequal(config.portrange,[21000 22000]));" },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MathWorks R2026a reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/parallel-computing/pctconfig.html") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink { label: "Session listener settings", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/context/listener_settings.rs") }],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::IntegrationTest, label: "CLI pctconfig forms", location: "crates/runmat-cli/tests/parallel_execution.rs::pctconfig_queries_and_sets_session_listener_settings" }],
        notes: &["Documented behavior from the R2026a reference page; no executable reference run."],
    },
    introduced: None,
    status: None,
};

pub const PCTCONFIG_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "pctconfig" },
    category: "parallel",
    documentation: DOCUMENTATION,
    descriptor: &PCTCONFIG_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::NeverSuspends,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            EffectKind::EnvironmentRead,
            EffectKind::EnvironmentWrite,
            EffectKind::MayThrow,
        ],
        capabilities: &[],
    },
    placement: super::CURRENT_PLACEMENT,
    link: super::CURRENT_LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: false,
};
