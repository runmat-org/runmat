use super::temporal::temporal_infer;
use super::*;

macro_rules! tabular_entry {
    ($entry:ident,$descriptor:ident,$name:literal,$minus:literal) => {
        pub const $descriptor: BuiltinDescriptor = BuiltinDescriptor {
            signatures: &[BuiltinSignatureDescriptor { label:if $minus { "C = T.uminus()" } else { "C = T.uplus()" },inputs:INPUTS,outputs:OUTPUTS }],
            output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::MethodOnly,
            errors:&[BuiltinErrorDescriptor { code:"RM.TABULAR_UNARY.INVALID_INPUT",identifier:Some("RunMat:UnaryTable:InvalidInput"),when:"Receiver class, variable storage or result row count is invalid, or excess outputs are requested.",message:"tabular unary operation: invalid receiver or variable result" }],
        };
        pub const $entry: BuiltinCatalogEntry = BuiltinCatalogEntry {
            identity:BuiltinCatalogIdentity { name:$name },descriptor:&$descriptor,
            documentation:BuiltinDocumentation {
                title:Some($name),slug:Some($name),summary:"Apply unary arithmetic to each tabular variable.",
                description:"The bound unary method applies unary arithmetic once to each variable and preserves the table or timetable class, variable ordering, Properties, row names and row times. Every variable must support the operation and preserve its row count. Errors leave the input unchanged. Exact structure and object replacement retain managed ownership across variable calls.",
                sections:&[],
                examples:&[BuiltinExample {
                    id:"bound-tabular-unary",title:"Call a bound tabular unary method",
                    program:if $minus { "T = table([1;-2]); U = T.uminus();" } else { "T = table([1;-2]); U = T.uplus();" },
                    display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Portable,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,
                    verification:BuiltinExampleVerification::Assertions { source:if $minus { "assert(isequal(U.Var1, [-1;2])); assert(isequal(T.Var1, [1;-2]));" } else { "assert(isequal(U.Var1, [1;-2]));" } },
                }],
                ..documentation($name,$minus)
            },
            contract:BuiltinContractDeclaration { maturity:BuiltinContractMaturity::Complete,inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(temporal_infer)),..UPLUS_CATALOG_ENTRY.contract },
            placement:BuiltinPlacementContract { distributed:BuiltinDistributedPolicy::Unsupported,..UPLUS_CATALOG_ENTRY.placement },
            integer_capabilities:&[],integer_audit:Some(&BuiltinIntegerAuditDescriptor { kind:BuiltinIntegerAuditKind::NotApplicable,canonical_builtin:None,notes:"The receiver is a tabular value object. Integer variables use the ordinary uplus/uminus integer contract; the receiver is not an integer alias." }),
            ..UPLUS_CATALOG_ENTRY
        };
    };
}
tabular_entry!(
    TABLE_UPLUS_CATALOG_ENTRY,
    TABLE_UPLUS_DESCRIPTOR,
    "table.uplus",
    false
);
tabular_entry!(
    TABLE_UMINUS_CATALOG_ENTRY,
    TABLE_UMINUS_DESCRIPTOR,
    "table.uminus",
    true
);
tabular_entry!(
    TIMETABLE_UPLUS_CATALOG_ENTRY,
    TIMETABLE_UPLUS_DESCRIPTOR,
    "timetable.uplus",
    false
);
tabular_entry!(
    TIMETABLE_UMINUS_CATALOG_ENTRY,
    TIMETABLE_UMINUS_DESCRIPTOR,
    "timetable.uminus",
    true
);
