use super::{inference::*, symamd::*};
use crate::catalog::inference::{argument_error, default_double_scalar, finish_fixed_outputs};
use crate::*;
use runmat_types::{CallInference, CallRequest, ShapeFact, StorageFact, ValueFact, ValueKindFact};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let symbolic = entry.identity.name == "symbfact";
    let mut errors = vec![];
    let max = if symbolic { 3 } else { 2 };
    if request.arguments.is_empty() || request.arguments.len() > max {
        errors.push(argument_error(
            "RM-CATALOG-SYMBOLIC-ARITY",
            "unsupported number of structural analysis inputs",
            request.arguments.len().min(max),
        ));
    }
    let a = request.arguments.first();
    if let Some(input) = a {
        matrix_admission(
            input,
            if request.arguments.len() == 1 {
                StructureOperation::Symamd
            } else {
                StructureOperation::Bandwidth
            },
            &mut errors,
        );
    }
    let row = permutation(if request.arguments.len() == 1 {
        a
    } else {
        None
    });
    let outputs = if symbolic {
        let pattern = ValueFact::proven(
            ValueKindFact::Logical,
            ShapeFact::from(vec![None, None]),
            StorageFact::Sparse,
        );
        vec![
            row.clone(),
            default_double_scalar(),
            row.clone(),
            row,
            pattern,
        ]
    } else {
        vec![row.clone(), row]
    };
    finish_fixed_outputs(entry, request, outputs, errors)
}

const fn param(
    name: &'static str,
    description: &'static str,
    arity: BuiltinParamArity,
) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description,
        arity,
        ty: BuiltinParamType::Any,
        default: None,
    }
}
use BuiltinParamArity::{Optional, Required};
const KIND:BuiltinParamDescriptor=param("type","Use sym for the upper triangle, lo for the lower triangle, col for column intersections or row for row intersections.",Optional);
const POST: BuiltinParamDescriptor = param("post", "Postorder permutation.", Optional);
const PARENT: &str = "Parent indices with zero for roots.";
macro_rules! analysis {
    ($name:literal,$entry:ident,$desc:ident,$label:literal,$in:expr,$out:expr,$text:literal,$program:literal,$check:literal) => {
        pub const $desc: BuiltinDescriptor = BuiltinDescriptor {
            signatures: &[BuiltinSignatureDescriptor {
                label: $label,
                inputs: $in,
                outputs: $out,
            }],
            errors: &[BuiltinErrorDescriptor {
                code: concat!("RM.", $name, ".INVALID_INPUT"),
                identifier: Some(concat!("RunMat:", $name, ":InvalidInput")),
                when: "Unsupported matrix, option or argument count.",
                message: concat!($name, ": invalid input"),
            }],
            ..SYMAMD_DESCRIPTOR
        };
        pub const $entry: BuiltinCatalogEntry = BuiltinCatalogEntry {
            identity: BuiltinCatalogIdentity { name: $name },
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            descriptor: &$desc,
            contract: BuiltinContractDeclaration {
                inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
                ..SYMAMD_CATALOG_ENTRY.contract
            },
            integer_capabilities: &[BuiltinIntegerCapabilityDescriptor {
                form: concat!($name, "(integer_A)"),
                notes: "Use exact zero tests to compute the elimination tree.",
                ..SYMAMD_INTEGER_CAPABILITIES[0]
            }],
            documentation: BuiltinDocumentation {
                authority: BuiltinDocumentationAuthority::Catalog,
                title: Some($name),
                slug: Some($name),
                summary: $text,
                description: $text,
                keywords: &[$name, "sparse", "elimination"],
                related: &["chol", "symamd"],
                examples: &[BuiltinExample {
                    id: concat!("structure-", $name),
                    title: $text,
                    program: $program,
                    display_output: None,
                    compatibility: BuiltinExampleCompatibility::Matlab,
                    harness: BuiltinExampleHarness::Native,
                    fixture: BuiltinExampleFixture::None,
                    requirements: BuiltinExampleRequirements::NONE,
                    verification: BuiltinExampleVerification::Assertions { source: $check },
                }],
                ..BuiltinDocumentation::EMPTY
            },
            ..SYMAMD_CATALOG_ENTRY
        };
    };
}
analysis!(
    "etree",
    ETREE_CATALOG_ENTRY,
    ETREE_DESCRIPTOR,
    "[parent,post] = etree(A,type)",
    &[SYMAMD_INPUTS[0], KIND],
    &[param("parent", PARENT, Required), POST],
    "Compute the elimination tree and its postorder from a matrix pattern.",
    "[p,q]=etree(sparse([2 1;1 2]));",
    "assert(isequal(p,[2 0]) && isequal(q,[1 2]));"
);
analysis!("symbfact",SYMBFACT_CATALOG_ENTRY,SYMBFACT_DESCRIPTOR,"[count,h,parent,post,R] = symbfact(A,type,orientation)",&[SYMAMD_INPUTS[0],KIND,param("orientation","Specify lower to transpose the output pattern.",Optional)],&[param("count","Row counts of the upper factor.",Required),param("h","Tree height.",Optional),param("parent",PARENT,Optional),POST,param("R","Sparse factor pattern.",Optional)],"Compute symbolic Cholesky row counts, tree height, parents, postorder and the optional sparse factor pattern.","[c,h]=symbfact(sparse([2 1;1 2]));","assert(isequal(c,[2 1]) && h==2);");
