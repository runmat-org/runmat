use super::contract::*;
use super::{documentation, inference};
use crate::*;

pub const PLOT_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "plot" },
    category: "plotting",
    documentation: documentation::DOCUMENTATION,
    descriptor: &PLOT_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::infer,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            runmat_types::EffectKind::UserInterface,
            runmat_types::EffectKind::HostCallback,
            runmat_types::EffectKind::MaySuspend,
            runmat_types::EffectKind::MayThrow,
        ],
        capabilities: &[runmat_types::CapabilityRequirement::UserInterface],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Optional,
        residency: BuiltinResidencyPolicy::PreserveInputs,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::Unsupported,
    },
    link: BuiltinLinkContract {
        reachability: BuiltinReachability::Always,
        policy: BuiltinLinkPolicy::PortableRuntime,
        execution_stack: runmat_types::ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &PLOT_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: true,
};

const LAT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "lat",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Latitudes in degrees.",
};
const LON: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "lon",
    description: "Longitudes in degrees.",
    ..LAT
};
const REST: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "options",
    description: "Line specification, more coordinate pairs and line properties.",
    arity: BuiltinParamArity::Variadic,
    ty: BuiltinParamType::Any,
    ..LAT
};
const LINE: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "h",
    ty: BuiltinParamType::Any,
    description: "Line objects in series order.",
    ..LAT
}];
pub const GEOPLOT_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "h = geoplot(lat,lon,...)",
            inputs: &[LAT, LON, REST],
            outputs: LINE,
        },
        BuiltinSignatureDescriptor {
            label: "h = geoplot(ax,lat,lon,...)",
            inputs: &[
                BuiltinParamDescriptor {
                    name: "ax",
                    ty: BuiltinParamType::AxesHandle,
                    description: "Target axes.",
                    ..LAT
                },
                LAT,
                LON,
                REST,
            ],
            outputs: LINE,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[],
};
pub const GEOPLOT_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
    identity:BuiltinCatalogIdentity{name:"geoplot"},
    descriptor:&GEOPLOT_DESCRIPTOR,
    documentation:BuiltinDocumentation{
        authority:BuiltinDocumentationAuthority::Catalog,
        title:Some("geoplot"),
        keywords:&["latitude","longitude","map"],
        summary:"Plot geographic lines from latitude and longitude pairs.",
        description:concat!(
            "Supply coordinates in degrees and use NaN to break a line. ",
            "RunMat draws an offline Mercator grid on ordinary axes and clips the projection near the poles. ",
            "Read LatitudeData and LongitudeData to recover the original degrees. ",
            "Geographic axes, online basemaps and table inputs are unavailable."
        ),
        examples:&[BuiltinExample::checked(
            "Cross the antimeridian",
            "h = geoplot([40 41],[179 -179]);",
            "assert(isequal(h.LongitudeData(:),[179;-179]));",
            BuiltinExampleHarness::BrowserGraphics,
        )],
        status:Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    ..PLOT_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &super::FPLOT_CATALOG_ENTRY,
    &super::FPLOT3_CATALOG_ENTRY,
    &PLOT_CATALOG_ENTRY,
    &GEOPLOT_CATALOG_ENTRY,
];
