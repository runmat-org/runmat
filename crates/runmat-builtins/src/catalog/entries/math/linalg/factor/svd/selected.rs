use super::super::inference::{
    binary64_output, dimensions, double_scalar, matrix_input, matrix_shape, minimum_extent,
};
use super::*;
use crate::catalog::inference::finish_fixed_outputs;
use crate::*;
use runmat_types::*;
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let rank = entry.identity.name == "sprank";
    let diagnostics = matrix_input(
        request,
        if rank { 1 } else { 3 },
        false,
        "RM-SPARSE-ARITY",
        "RM-SPARSE-TYPE",
    );
    if rank {
        return finish_fixed_outputs(entry, request, vec![double_scalar()], diagnostics);
    }
    let input = request
        .arguments
        .first()
        .cloned()
        .unwrap_or_else(|| ValueFact::unknown(DynamicReason::RuntimeValue));
    let (m, n) = dimensions(&input).unwrap_or((None, None));
    let k = if request.arguments.len() == 1 {
        minimum_extent(&input).map(|n| n.min(6))
    } else {
        None
    };
    let first = match request.outputs.requested.known_count() {
        Some(0 | 1) => binary64_output(&input, matrix_shape(k, Some(1)), true, true),
        Some(_) => binary64_output(&input, matrix_shape(m, k), false, true),
        None => ValueFact::unknown(DynamicReason::RuntimeValue),
    };
    finish_fixed_outputs(
        entry,
        request,
        vec![
            first,
            binary64_output(&input, matrix_shape(k, k), true, true),
            binary64_output(&input, matrix_shape(n, k), false, true),
            double_scalar(),
        ],
        diagnostics,
    )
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
use BuiltinParamArity::{Optional, Required};
const MATRIX: BuiltinParamDescriptor = param("A", "Input matrix.", Required);
macro_rules! sparse {
    ($id:ident,$name:literal,$examples:expr,$summary:literal,$description:literal,$mode:ident,$label:literal,[$($arg:expr),*],[$($out:expr),*])=>{
        pub const $id:BuiltinCatalogEntry=BuiltinCatalogEntry{
            identity:BuiltinCatalogIdentity{name:$name},
            provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
            descriptor:&BuiltinDescriptor{signatures:&[BuiltinSignatureDescriptor{label:$label,inputs:&[$($arg),*],outputs:&[$($out),*]}],errors:&[
                BuiltinErrorDescriptor{code:"RM-SPARSE-TYPE",identifier:Some(concat!("RunMat:",$name,":InvalidInput")),when:"Input type, dimensions or selection is invalid.",message:"Invalid input"},
                BuiltinErrorDescriptor{code:"RM-SPARSE-OUTPUTS",identifier:Some(concat!("RunMat:",$name,":TooManyOutputs")),when:"Too many outputs requested.",message:"Too many outputs"}
            ],output_mode:BuiltinOutputMode::$mode,completion_policy:BuiltinCompletionPolicy::Public},
            contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),..SVD_CATALOG_ENTRY.contract},
            extensions:&[],integer_capabilities:&[],
            documentation:BuiltinDocumentation{authority:BuiltinDocumentationAuthority::Catalog,title:Some($name),keywords: &["sparse","matrix"],examples: $examples,summary:$summary,description:$description,status:Some(BuiltinDocumentationStatus::Partial),..BuiltinDocumentation::EMPTY},
            ..SVD_CATALOG_ENTRY
        };
    }
}
sparse!(SPRANK_CATALOG_ENTRY,"sprank",
    &[crate::BuiltinExample::checked("Compute structural rank","r = sprank(sparse([1 1;1 1]));","assert(r==2);",crate::BuiltinExampleHarness::Native)],"Compute structural rank.","Match columns to distinct rows at nonzero entries. The resulting count is an upper bound on numerical rank. Sparse inputs use their stored pattern without forming a dense matrix.",Fixed,"r = sprank(A)",[MATRIX],[param("r","Structural rank.",Required)]);
sparse!(SVDS_CATALOG_ENTRY,"svds",
    &[crate::BuiltinExample::checked("Find the largest singular value","v = svds(sparse([3 0;0 1]),1);","assert(abs(v-3)<1e-10);",crate::BuiltinExampleHarness::Native)],"Select singular values and vectors.","Choose the largest or smallest k singular values in descending order. The default selects up to six largest values. RunMat uses double precision. For sparse matrices above 4,194,304 elements, block iteration supports the largest singular values of real matrices and checks both residuals. Smaller inputs use a thin host factorization. Operator inputs and iterative controls are unavailable.",ByRequestedOutputCount,"[U,S,V,flag] = svds(A,k,sigma)",[MATRIX,param("k","Number of values.",Optional),param("sigma","largest or smallest.",Optional)],[param("U","Singular values for one output, otherwise left vectors.",Required),param("S","Diagonal matrix.",Optional),param("V","Right vectors.",Optional),param("flag","Zero on success.",Optional)]);
