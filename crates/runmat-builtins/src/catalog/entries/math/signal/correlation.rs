use crate::catalog::inference::finish_positional;
use crate::*;
use runmat_types::{CallInference, CallRequest, DynamicReason, ValueFact};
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
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    finish_positional(
        entry,
        request,
        ValueFact::unknown(DynamicReason::RuntimeValue),
    )
}
pub const XCORR_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
 provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),identity:BuiltinCatalogIdentity{name:"xcorr"},
 descriptor:&BuiltinDescriptor{
 signatures:&[BuiltinSignatureDescriptor{label:"[r,lags] = xcorr(x,y,maxlag,scaleopt)",inputs:&[param("x","Vector or matrix of samples.",Required),param("y","Second vector. Omit to correlate every pair of columns.",Optional),param("maxlag","Maximum absolute lag in samples.",Optional),param("scaleopt","none, biased, unbiased, coeff or normalized.",Optional)],outputs:&[param("r","Compute cross-correlation or autocorrelation.",Required),param("lags","Lags in samples.",Optional)]}],
 output_mode:BuiltinOutputMode::ByRequestedOutputCount,completion_policy:BuiltinCompletionPolicy::Public,
 errors:&[BuiltinErrorDescriptor{code:"RM.XCORR.INVALID_INPUT",identifier:Some("RunMat:signal:InvalidInput"),when:"Invalid argument or output count.",message:"xcorr: invalid input"}]},
 contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),..super::HANN_CATALOG_ENTRY.contract},
 placement:BuiltinPlacementContract{residency:BuiltinResidencyPolicy::GatherToHost,..super::HANN_CATALOG_ENTRY.placement},
 integer_capabilities:&[],extensions:&[],
 documentation:BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,title:Some("xcorr"),slug:Some("xcorr"),summary:"Compute cross-correlation or autocorrelation.",
 description:"For each lag k, sum x(j+k) times the conjugate of y(j). Shorter vectors are padded with zeros. Scaling requires equal lengths. With one matrix input, each result column represents one ordered pair of input columns.",
 keywords:&["signal"],related:&["conv","hann"],
 examples:&[BuiltinExample{id:"xcorr-basic",title:"Compute cross-correlation or autocorrelation.",program:"[r,k]=xcorr([1 2 3]);",display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Native,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:"assert(isequal(r,[3 8 14 8 3]) && isequal(k,-2:2));"}}],
 ..BuiltinDocumentation::EMPTY},
 ..super::HANN_CATALOG_ENTRY
};
pub const CCONV_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
 provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),identity:BuiltinCatalogIdentity{name:"cconv"},
 descriptor:&BuiltinDescriptor{
 signatures:&[BuiltinSignatureDescriptor{label:"c = cconv(x,y,n)",inputs:&[param("x","First vector.",Required),param("y","Second vector.",Required),param("n","Positive period in samples.",Optional)],outputs:&[param("c","Compute circular convolution.",Required)]}],
 output_mode:BuiltinOutputMode::ByRequestedOutputCount,completion_policy:BuiltinCompletionPolicy::Public,
 errors:&[BuiltinErrorDescriptor{code:"RM.CCONV.INVALID_INPUT",identifier:Some("RunMat:signal:InvalidInput"),when:"Invalid argument or output count.",message:"cconv: invalid input"}]},
 contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),..super::HANN_CATALOG_ENTRY.contract},
 placement:BuiltinPlacementContract{residency:BuiltinResidencyPolicy::GatherToHost,..super::HANN_CATALOG_ENTRY.placement},
 integer_capabilities:&[],extensions:&[],
 documentation:BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,title:Some("cconv"),slug:Some("cconv"),summary:"Compute circular convolution.",
 description:"Fold each vector modulo the period before convolution. The default period equals the sum of the two lengths minus one, giving linear convolution.",
 keywords:&["signal"],related:&["conv","hann"],
 examples:&[BuiltinExample{id:"cconv-basic",title:"Compute circular convolution.",program:"c=cconv([1 2],[3 4],2);",display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Native,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:"assert(isequal(c,[11 10]));"}}],
 ..BuiltinDocumentation::EMPTY},
 ..super::HANN_CATALOG_ENTRY
};
pub const RECTWIN_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "rectwin" },
    descriptor: &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "w = rectwin(L,typeName)",
            inputs: &[
                param("L", "Nonnegative window length.", Required),
                param("typeName", "single or double.", Optional),
            ],
            outputs: &[param("w", "Generate a rectangular window.", Required)],
        }],
        output_mode: BuiltinOutputMode::ByRequestedOutputCount,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &[BuiltinErrorDescriptor {
            code: "RM.RECTWIN.INVALID_INPUT",
            identifier: Some("RunMat:signal:InvalidInput"),
            when: "Invalid argument or output count.",
            message: "rectwin: invalid input",
        }],
    },
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        ..super::HANN_CATALOG_ENTRY.contract
    },
    placement: BuiltinPlacementContract {
        residency: BuiltinResidencyPolicy::GatherToHost,
        ..super::HANN_CATALOG_ENTRY.placement
    },
    integer_capabilities: &[],
    extensions: &[],
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("rectwin"),
        slug: Some("rectwin"),
        summary: "Generate a rectangular window.",
        description:
            "Return a column of ones with the specified length. The default output type is double.",
        keywords: &["signal"],
        related: &["conv", "hann"],
        examples: &[BuiltinExample {
            id: "rectwin-basic",
            title: "Generate a rectangular window.",
            program: "w=rectwin(3);",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Native,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(isequal(w,ones(3,1)));",
            },
        }],
        ..BuiltinDocumentation::EMPTY
    },
    ..super::HANN_CATALOG_ENTRY
};

pub const TF2SS_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
 provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),identity:BuiltinCatalogIdentity{name:"tf2ss"},
 descriptor:&BuiltinDescriptor{
 signatures:&[BuiltinSignatureDescriptor{label:"[A,B,C,D] = tf2ss(b,a)",inputs:&[param("b","Numerator coefficients in descending powers, one row per output.",Required),param("a","Denominator coefficients in descending powers.",Required)],outputs:&[param("A","State matrix.",Required),param("B","Input column.",Optional),param("C","Output matrix.",Optional),param("D","Feedthrough column.",Optional)]}],
 output_mode:BuiltinOutputMode::ByRequestedOutputCount,completion_policy:BuiltinCompletionPolicy::Public,
 errors:&[BuiltinErrorDescriptor{code:"RM.TF2SS.INVALID_INPUT",identifier:Some("RunMat:signal:InvalidInput"),when:"Invalid argument or output count.",message:"tf2ss: invalid input"}]},
 contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),..super::HANN_CATALOG_ENTRY.contract},
 placement:BuiltinPlacementContract{residency:BuiltinResidencyPolicy::GatherToHost,..super::HANN_CATALOG_ENTRY.placement},
 integer_capabilities:&[],extensions:&[],
 documentation:BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,title:Some("tf2ss"),slug:Some("tf2ss"),summary:"Convert a transfer function to state-space matrices.",
 description:"The first row of A contains the negated denominator coefficients after division by the leading coefficient. For multiple outputs each numerator row shares the same denominator. Pad the numerator with trailing zeros before conversion when modeling a delay in discrete time.",
 keywords:&["signal"],related:&["filter","freqz"],
 examples:&[BuiltinExample{id:"tf2ss-basic",title:"Convert a transfer function to state-space matrices.",program:"[A,B,C,D]=tf2ss([2 7 9],[2 4 6]);",display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Native,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:"assert(isequal(A,[-2 -3;1 0]) && isequal(B,[1;0]) && isequal(C,[1.5 1.5]) && D==1);"}}],
 ..BuiltinDocumentation::EMPTY},
 ..super::HANN_CATALOG_ENTRY
};

pub const TF2ZP_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
 provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),identity:BuiltinCatalogIdentity{name:"tf2zp"},
 descriptor:&BuiltinDescriptor{
 signatures:&[BuiltinSignatureDescriptor{label:"[z,p,k] = tf2zp(b,a)",inputs:&[param("b","Numerator coefficient rows.",Required),param("a","Denominator coefficient vector.",Required)],outputs:&[param("z","Zero columns with Inf padding.",Required),param("p","Pole column.",Optional),param("k","Gain column.",Optional)]}],
 output_mode:BuiltinOutputMode::ByRequestedOutputCount,completion_policy:BuiltinCompletionPolicy::Public,
 errors:&[BuiltinErrorDescriptor{code:"RM.TF2ZP.INVALID_INPUT",identifier:Some("RunMat:signal:InvalidInput"),when:"Invalid argument or output count.",message:"tf2zp: invalid input"}]},
 contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),..super::HANN_CATALOG_ENTRY.contract},
 placement:BuiltinPlacementContract{residency:BuiltinResidencyPolicy::GatherToHost,..super::HANN_CATALOG_ENTRY.placement},
 integer_capabilities:&[],extensions:&[],
 documentation:BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,title:Some("tf2zp"),slug:Some("tf2zp"),summary:"Convert transfer coefficients to zeros, poles and gains.",
 description:"Each numerator row defines one output with the common denominator a. Shorter zero columns are padded with Inf.",
 keywords:&["signal"],related:&["tf2ss","roots"],
 examples:&[BuiltinExample{id:"tf2zp-basic",title:"Convert transfer coefficients to zeros, poles and gains.",program:"[z,p,k]=tf2zp([2 4],[2 6]);",display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Native,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:"assert(z==-2 && p==-3 && k==1);"}}],
 ..BuiltinDocumentation::EMPTY},
 ..super::HANN_CATALOG_ENTRY
};

pub const ZP2TF_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
 provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),identity:BuiltinCatalogIdentity{name:"zp2tf"},
 descriptor:&BuiltinDescriptor{
 signatures:&[BuiltinSignatureDescriptor{label:"[b,a] = zp2tf(z,p,k)",inputs:&[param("z","Zero columns with optional Inf padding.",Required),param("p","Pole column.",Required),param("k","Gain column.",Required)],outputs:&[param("b","Numerator rows.",Required),param("a","Monic denominator row.",Optional)]}],
 output_mode:BuiltinOutputMode::ByRequestedOutputCount,completion_policy:BuiltinCompletionPolicy::Public,
 errors:&[BuiltinErrorDescriptor{code:"RM.ZP2TF.INVALID_INPUT",identifier:Some("RunMat:signal:InvalidInput"),when:"Invalid argument or output count.",message:"zp2tf: invalid input"}]},
 contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),..super::HANN_CATALOG_ENTRY.contract},
 placement:BuiltinPlacementContract{residency:BuiltinResidencyPolicy::GatherToHost,..super::HANN_CATALOG_ENTRY.placement},
 integer_capabilities:&[],extensions:&[],
 documentation:BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,title:Some("zp2tf"),slug:Some("zp2tf"),summary:"Convert zeros, poles and gains to transfer coefficients.",
 description:"Use one column of zeros per gain. Supply complex roots in conjugate pairs. Inf entries in the zero columns represent absent roots.",
 keywords:&["signal"],related:&["tf2ss","roots"],
 examples:&[BuiltinExample{id:"zp2tf-basic",title:"Convert zeros, poles and gains to transfer coefficients.",program:"[b,a]=zp2tf(-2,-3,1);",display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Native,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:"assert(isequal(b,[1 2])&&isequal(a,[1 3]));"}}],
 ..BuiltinDocumentation::EMPTY},
 ..super::HANN_CATALOG_ENTRY
};

pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] = &[
    &CCONV_CATALOG_ENTRY,
    &RECTWIN_CATALOG_ENTRY,
    &TF2SS_CATALOG_ENTRY,
    &TF2ZP_CATALOG_ENTRY,
    &ZP2TF_CATALOG_ENTRY,
    &XCORR_CATALOG_ENTRY,
];
