//! Input and result facts for coordinate frames and structural constraints.
use crate::fea_contract::{
    identities::{FEA_DISPLACEMENT_CLASS, FEA_POSITION_CLASS, FEA_ROTATION_CLASS},
    model_types::classes::*,
    policy_types::inference::{infer_policy, PolicyArg, PolicyCall},
};
use crate::*;
use runmat_types::{CallInference, CallRequest, EffectKind};

const AXES: &[PolicyArg] = &[
    PolicyArg::Text,
    PolicyArg::Typed(&[FEA_POSITION_CLASS]),
    PolicyArg::Typed(&[FEA_DIRECTION_CLASS]),
    PolicyArg::Typed(&[FEA_DIRECTION_CLASS]),
];

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let BuiltinInferenceRule::Identity(rule) = entry.contract.inference_rule else {
        unreachable!("constraint constructors use identity inference")
    };
    infer_policy(
        request,
        entry,
        rule.policy_call()
            .expect("constraint constructor declaration"),
    )
}

macro_rules! constructor {
    ($name:ident, $class:ident, $args:expr) => {
        pub(super) const $name: &PolicyCall = &PolicyCall {
            result: $class,
            arguments: $args,
        };
    };
}

constructor!(CARTESIAN, FEA_CARTESIAN_COORDINATE_FRAME_CLASS, AXES);
constructor!(CYLINDRICAL, FEA_CYLINDRICAL_COORDINATE_FRAME_CLASS, AXES);
constructor!(SPHERICAL, FEA_SPHERICAL_COORDINATE_FRAME_CLASS, AXES);
constructor!(GLOBAL_FRAME, FEA_GLOBAL_COORDINATE_FRAME_CLASS, &[]);
constructor!(MATERIAL_FRAME, FEA_MATERIAL_COORDINATE_FRAME_CLASS, &[]);
constructor!(ELEMENT_FRAME, FEA_ELEMENT_COORDINATE_FRAME_CLASS, &[]);
constructor!(
    BOUNDARY_NORMAL_TANGENT,
    FEA_BOUNDARY_NORMAL_TANGENT_FRAME_CLASS,
    &[]
);
constructor!(
    REFERENCE_POINT,
    FEA_REFERENCE_POINT_CLASS,
    &[PolicyArg::Text, PolicyArg::Typed(&[FEA_POSITION_CLASS])]
);
constructor!(TRANSLATION, FEA_STRUCTURAL_TRANSLATION_DOF_CLASS, &[]);
constructor!(ROTATION, FEA_STRUCTURAL_ROTATION_DOF_CLASS, &[]);
constructor!(
    TRANSLATION_VALUE,
    FEA_STRUCTURAL_TRANSLATION_DOF_VALUE_CLASS,
    &[
        PolicyArg::Typed(&[FEA_STRUCTURAL_TRANSLATION_DOF_CLASS]),
        PolicyArg::Typed(&[FEA_DISPLACEMENT_CLASS])
    ]
);
constructor!(
    ROTATION_VALUE,
    FEA_STRUCTURAL_ROTATION_DOF_VALUE_CLASS,
    &[
        PolicyArg::Typed(&[FEA_STRUCTURAL_ROTATION_DOF_CLASS]),
        PolicyArg::Typed(&[FEA_ROTATION_CLASS])
    ]
);

pub(super) const fn entry(
    provenance: BuiltinCatalogProvenance,
    name: &'static str,
    documentation: BuiltinDocumentation,
    descriptor: &'static BuiltinDescriptor,
    call: &'static PolicyCall,
) -> BuiltinCatalogEntry {
    let mut entry = crate::fea_contract::catalog_entry::policy_entry(
        crate::fea_contract::catalog_entry::ConstructorEntryDefinition {
            provenance,
            name,
            documentation,
            descriptor,
            inference: infer,
            integer_capabilities: &[],
            integer_audit: Some(&super::constraint_support::FEA_TYPED_CONSTRAINT_INTEGER_AUDIT),
            filesystem_read: false,
            distributed: BuiltinDistributedPolicy::Unsupported,
        },
        call,
    );
    // Registration and validation remain observable runtime effects.
    entry.contract.compatibility = BuiltinCompatibility::Matlab;
    entry.contract.async_behavior = BuiltinAsyncBehavior::MaySuspend;
    entry.contract.purity = BuiltinPurity::Impure;
    entry.contract.effects = &[
        EffectKind::MaySuspend,
        EffectKind::MayThrow,
        EffectKind::Unknown,
    ];
    entry
}
