use super::{inference::*, symamd::*};
use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{CallInference, CallRequest, ShapeFact};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let name = entry.identity.name;
    let rectangular = name == "colamd";
    let mut errors = vec![];
    let count = request.arguments.len();
    if count == 0
        || (if name == "dissect" {
            count.is_multiple_of(2)
        } else {
            count > 2
        })
    {
        errors.push(argument_error(
            "RM-CATALOG-ORDERING-ARITY",
            "unsupported ordering argument count",
            count.saturating_sub(1),
        ));
    }
    let a = request.arguments.first();
    if let Some(input) = a {
        matrix_admission(
            input,
            if rectangular {
                StructureOperation::Bandwidth
            } else {
                StructureOperation::Symamd
            },
            &mut errors,
        );
    }
    let mut p = permutation(a);
    let outputs = if rectangular {
        let n = a.and_then(|v| v.shape.known_dims()?.get(1).copied().flatten());
        p.shape = ShapeFact::from(vec![Some(1), n]);
        let mut stats = permutation(None);
        stats.shape = ShapeFact::from(vec![Some(1), Some(20)]);
        vec![p, stats]
    } else {
        vec![p]
    };
    finish_fixed_outputs(entry, request, outputs, errors)
}
const P: BuiltinParamDescriptor = BuiltinParamDescriptor {
    description: "One-based permutation of matrix columns.",
    ..SYMAMD_OUTPUT[0]
};
const OPT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    ty: BuiltinParamType::Any,
    ..SYMAMD_INPUTS[1]
};
macro_rules! ordering {
    ($name:literal,$entry:ident,$desc:ident,$label:literal,$opts:expr,$out:expr,$mode:ident,$text:literal,$program:literal) => {
        pub const $desc: BuiltinDescriptor = BuiltinDescriptor {
            signatures: &[BuiltinSignatureDescriptor {
                label: $label,
                inputs: &[SYMAMD_INPUTS[0], $opts],
                outputs: $out,
            }],
            errors: &[BuiltinErrorDescriptor {
                code: concat!("RM.", $name, ".INVALID_INPUT"),
                identifier: Some(concat!("RunMat:", $name, ":InvalidInput")),
                when: "Unsupported matrix, option or argument count.",
                message: concat!($name, ": invalid input"),
            }],
            output_mode: BuiltinOutputMode::$mode,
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
                ..SYMAMD_INTEGER_CAPABILITIES[0]
            }],
            documentation: BuiltinDocumentation {
                authority: BuiltinDocumentationAuthority::Catalog,
                title: Some($name),
                slug: Some($name),
                summary: $text,
                description: $text,
                keywords: &[$name, "sparse", "ordering"],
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
                    verification: BuiltinExampleVerification::Assertions {
                        source: "assert(isequal(sort(p),1:3));",
                    },
                }],
                ..BuiltinDocumentation::EMPTY
            },
            ..SYMAMD_CATALOG_ENTRY
        };
    };
}
ordering!("amd",AMD_CATALOG_ENTRY,AMD_DESCRIPTOR,"p = amd(A,opts)",BuiltinParamDescriptor{name:"opts",description:"Structure with dense and aggressive controls.",..OPT},&[P],Fixed,"Order the symmetric union of a matrix pattern and its transpose by approximate minimum degree.","p=amd(sparse([2 1 0;1 2 1;0 1 2]));");
ordering!(
    "colamd",
    COLAMD_CATALOG_ENTRY,
    COLAMD_DESCRIPTOR,
    "[p,stats] = colamd(A,knobs)",
    BuiltinParamDescriptor {
        description: "Row threshold, column threshold and optional verbosity flag.",
        ..OPT
    },
    &[P, SYMAMD_OUTPUT[1]],
    ByRequestedOutputCount,
    "Reduce fill by approximate minimum degree ordering of the columns of a rectangular matrix.",
    "p=colamd(sparse([1 0 1;0 1 1]));"
);
ordering!("dissect",DISSECT_CATALOG_ENTRY,DISSECT_DESCRIPTOR,"p = dissect(A,...)",BuiltinParamDescriptor{name:"options",description:"VertexWeights, NumSeparators, NumIterations, MaxImbalance and MaxDegreeThreshold name-value pairs.",arity:BuiltinParamArity::Variadic,..OPT},&[P],Fixed,"Order matrix columns by nested dissection with weighted breadth-first separators.","p=dissect(sparse([2 1 0;1 2 1;0 1 2]));");
