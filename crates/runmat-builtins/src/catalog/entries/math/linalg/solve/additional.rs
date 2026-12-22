use super::entry::{solve_entry, SolveEntrySpec};
use crate::*;
use BuiltinParamArity::{Optional, Required};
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
const A: BuiltinParamDescriptor = param("A", "Floating-point matrix.", Required);
macro_rules! solver {
    ($id:ident,$name:literal,$label:literal,$inputs:expr,$outputs:expr,$mode:ident,$rule:path,$summary:literal,$detail:literal,$program:literal,$check:literal) => {
        pub(super) const $id: BuiltinCatalogEntry = solve_entry(SolveEntrySpec {
            name: $name,
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            documentation: BuiltinDocumentation {
                authority: BuiltinDocumentationAuthority::Catalog,
                title: Some($name),
                slug: Some($name),
                summary: $summary,
                description: $detail,
                keywords: &[$name, "matrix"],
                related: &["qr", "svd"],
                examples: &[BuiltinExample {
                    id: concat!("matrix-", $name),
                    title: $summary,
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
            descriptor: &BuiltinDescriptor {
                signatures: &[BuiltinSignatureDescriptor {
                    label: $label,
                    inputs: $inputs,
                    outputs: $outputs,
                }],
                output_mode: BuiltinOutputMode::$mode,
                completion_policy: BuiltinCompletionPolicy::Public,
                errors: &[BuiltinErrorDescriptor {
                    code: concat!("RM.", stringify!($id), ".INVALID_INPUT"),
                    identifier: Some(concat!("RunMat:", $name, ":InvalidInput")),
                    when: "Invalid matrix, option or arity.",
                    message: concat!($name, ": invalid input"),
                }],
            },
            inference: IdentityInferenceRule::new($rule),
            extensions: &[],
            integer_capabilities: &[],
            residency: BuiltinResidencyPolicy::GatherToHost,
            maturity: BuiltinContractMaturity::Incomplete,
        });
    };
}
solver!(LSQMINNORM,"lsqminnorm","X = lsqminnorm(A,B,tol,rankWarn,RegularizationFactor,alpha)",
 &[A,param("B","Right-hand sides.",Required),param("tol","Absolute rank tolerance.",Optional),param("rankWarn","Use warn to report low rank.",Optional),param("RegularizationFactor","RegularizationFactor option name.",Optional),param("alpha","Tikhonov regularization factor.",Optional)],
 &[param("X","Minimum-norm solution columns.",Required)],Fixed,super::inference::infer_linsolve,
 "Find minimum-norm least-squares solutions.","A complete orthogonal decomposition selects the shortest solution for each right-hand side. RegularizationFactor adds a penalty on the solution norm.",
 "x=lsqminnorm([1 1],2);","assert(norm(x-[1;1])<1e-12);");

solver!(BALANCE,"balance","[S,P,B] = balance(A,option)",&[A,param("option","Use noperm to disable permutation.",Optional)],&[param("S","Balanced matrix, transformation or scale vector depending on output count.",Required),param("P","Balanced matrix or permutation vector.",Optional),param("B","Balanced matrix.",Optional)],ByRequestedOutputCount,super::inference::infer_balance,
"Balance a matrix by a similarity transformation.","Request two outputs for the transformation and balanced matrix or three for separate scale and permutation vectors.",
"A=[1 1024;1 2];[T,B]=balance(A);","assert(norm(A*T-T*B)<1e-10);");

solver!(CONDEST,"condest","[c,v] = condest(A,t)",&[A,param("t","Positive block size, default two.",Optional)],&[param("c","Lower bound on the 1-norm condition number.",Required),param("v","Unit 1-norm witness.",Optional)],ByRequestedOutputCount,super::inference::infer_condest,
"Estimate the 1-norm condition number.","Block inverse and adjoint solves estimate the inverse norm without constructing the inverse. A larger block size tests more directions.",
"A=sparse(diag([1 4 2]));[c,v]=condest(A);","assert(abs(c-4)<1e-10 && abs(norm(v,1)-1)<1e-10);");

solver!(LSQR,"lsqr","[x,flag,relres,iter,resvec,lsvec] = lsqr(A,b,tol,maxit,M1,M2,x0)",&[param("A","Matrix or operator function handle.",Required),param("b","Right-hand side column.",Required),param("tol","Convergence tolerance.",Optional),param("maxit","Iteration limit.",Optional),param("M1","Right preconditioner or its first factor.",Optional),param("M2","Second factor.",Optional),param("x0","Starting vector.",Optional)],
 &[param("x","Solution column.",Required),param("flag","Zero on convergence.",Optional),param("relres","Relative residual.",Optional),param("iter","Iteration of the returned solution.",Optional),param("resvec","Residual norm history.",Optional),param("lsvec","Scaled normal equation errors.",Optional)],ByRequestedOutputCount,super::inference::infer_lsqr,
 "Iteratively solve rectangular least-squares systems.","Pass a matrix or a function that implements the notransp and transp products. Preconditioner functions solve the corresponding systems.",
 "A=sparse([1 0;0 2;0 0]);[x,flag]=lsqr(A,[1;4;0]);","assert(flag==0 && norm(x-[1;2])<1e-10);");
