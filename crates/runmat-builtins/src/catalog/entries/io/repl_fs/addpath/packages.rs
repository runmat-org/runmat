use super::*;
use crate::catalog::inference::{argument_error, finish_fixed};
use runmat_types::*;
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let signature = &entry.descriptor.signatures[0];
    let minimum = signature
        .inputs
        .iter()
        .filter(|p| matches!(p.arity, BuiltinParamArity::Required))
        .count();
    if request.arguments.len() < minimum
        || (request.arguments.len() > signature.inputs.len() && entry.identity.name != "mpmcreate")
        || (entry.identity.name == "mpmcreate" && !request.arguments.len().is_multiple_of(2))
    {
        diagnostics.push(argument_error(
            "RM-CATALOG-MPM",
            "Incorrect number of package arguments",
            0,
        ));
    }
    let class = "matlab.mpm.Package";
    let output = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(StaticClassIdentity::new(class).owned()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(false),
        }),
        if entry.identity.name == "mpmlist" {
            ShapeFact::Unknown
        } else {
            ShapeFact::Scalar
        },
        StorageFact::Opaque,
    );
    finish_fixed(entry, request, output, diagnostics)
}
const fn param(
    name: &'static str,
    description: &'static str,
    arity: BuiltinParamArity,
) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description,
        ty: BuiltinParamType::Any,
        arity,
        default: None,
    }
}
const ERRORS: &[BuiltinErrorDescriptor] = &[
    BuiltinErrorDescriptor {
        code: "RM.MPM.INVALID",
        identifier: Some("RunMat:mpm:InvalidPackage"),
        when: "The package definition, dependency or location is invalid.",
        message: "Invalid package",
    },
    BuiltinErrorDescriptor {
        code: "RM.MPM.OUTPUTS",
        identifier: Some("RunMat:mpm:TooManyOutputs"),
        when: "More than one result was requested.",
        message: "Expected at most one output",
    },
];
use BuiltinParamArity::{Optional, Required};
macro_rules! package {
    ($id:ident,$name:literal,$examples:expr,$summary:literal,$writes:expr,$list:expr,$label:literal,[$($arg:expr),*])=>{
        pub const $id:BuiltinCatalogEntry=BuiltinCatalogEntry{
            identity:BuiltinCatalogIdentity{name:$name},
            provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
            descriptor:&BuiltinDescriptor{signatures:&[BuiltinSignatureDescriptor{label:$label,inputs:&[$($arg),*],outputs:&[param("result","A matlab.mpm.Package object or array.",Required)]}],errors:ERRORS,output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public},
            contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),compatibility:BuiltinCompatibility::Matlab,environment_effect:if $list{None}else{Some(BuiltinEnvironmentEffect::PathMutation)},
effects:if $list{&[EffectKind::EnvironmentRead,EffectKind::FilesystemRead,EffectKind::UserInterface,EffectKind::MaySuspend,EffectKind::MayThrow]}else if $writes{&[EffectKind::EnvironmentRead,EffectKind::EnvironmentWrite,EffectKind::FilesystemRead,EffectKind::FilesystemWrite,EffectKind::MaySuspend,EffectKind::MayThrow]}else{&super::contract::EFFECTS},
capabilities:&[CapabilityRequirement::Filesystem],..ADDPATH_CATALOG_ENTRY.contract},
            integer_audit:Some(&BuiltinIntegerAuditDescriptor{kind:BuiltinIntegerAuditKind::NotApplicable,canonical_builtin:None,notes:"Package commands accept text arguments."}),
            extensions:&[],integer_capabilities:&[],
            documentation:BuiltinDocumentation{
                authority:BuiltinDocumentationAuthority::Catalog,title:Some($name),keywords: &["packages","local"],examples: $examples,summary:$summary,
                description:"Create a local package with mpmcreate or activate a local folder with mpminstall. RunMat uses source folders in place for the current session. Use runmat package install for a persistent project. Registry downloads and archive installation are unavailable.",
                status:Some(BuiltinDocumentationStatus::Partial),
                ..BuiltinDocumentation::EMPTY},
            suppress_auto_output:$list,..ADDPATH_CATALOG_ENTRY
        };
    }
}

package!(
    MPMCREATE_CATALOG_ENTRY,
    "mpmcreate",
    &[crate::BuiltinExample::checked(
        "Create a versioned package",
        "p = mpmcreate('example','work','Version','2.1.0');",
        "assert(strcmp(p.Version,'2.1.0'));",
        crate::BuiltinExampleHarness::NativeFilesystem
    )],
    "Create a package definition and activate local source folders.",
    true,
    false,
    "pkg = mpmcreate(name,location,...)",
    [
        param("name", "Package name.", Required),
        param("location", "Local package folder.", Required),
        param(
            "options",
            "Version, ID, DisplayName or Summary pairs.",
            BuiltinParamArity::Variadic
        )
    ]
);
package!(
    MPMLIST_CATALOG_ENTRY,
    "mpmlist",
    &[crate::BuiltinExample::checked(
        "Look up a package by name",
        "mpmcreate('example','work'); p = mpmlist('Name','example');",
        "assert(numel(p)==1);",
        crate::BuiltinExampleHarness::NativeFilesystem
    )],
    "List local packages by keyword or exact name.",
    false,
    true,
    "packages = mpmlist(keyword)",
    [
        param("keyword", "Search term or Name.", Optional),
        param("name", "Exact package name.", Optional)
    ]
);
package!(
    MPMINSTALL_CATALOG_ENTRY,
    "mpminstall",
    &[crate::BuiltinExample::checked("Check for a missing package folder","missing = tempname; rejected = false; try; mpminstall(missing); catch; rejected = true; end","assert(rejected);",crate::BuiltinExampleHarness::NativeFilesystem)],
    "Activate a local package and its dependencies.",
    false,
    false,
    "pkg = mpminstall(location)",
    [param(
        "location",
        "Folder containing resources/mpackage.json.",
        Required
    )]
);
