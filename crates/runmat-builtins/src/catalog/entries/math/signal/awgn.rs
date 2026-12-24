use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{CallInference, CallRequest, DynamicReason, EffectKind, ValueFact};
use BuiltinParamArity::{Optional, Required};

const fn param(
    ty: BuiltinParamType,
    name: &'static str,
    description: &'static str,
) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description,
        ty,
        arity: Required,
        default: None,
    }
}
const X: BuiltinParamDescriptor = param(
    BuiltinParamType::NumericArray,
    "X",
    "Real or complex floating point samples, channels and optional batches.",
);
const SNR: BuiltinParamDescriptor = param(
    BuiltinParamType::NumericArray,
    "snr",
    "One ratio or one per batch.",
);
const POWER: BuiltinParamDescriptor = param(
    BuiltinParamType::Any,
    "signalpower",
    "Signal power or measured for scalar SNR.",
);
const SOURCE: BuiltinParamDescriptor = param(
    BuiltinParamType::Any,
    "source",
    "A uint32-valued seed or RandStream.",
);
const UNITS: BuiltinParamDescriptor =
    param(BuiltinParamType::StringScalar, "powertype", "dB or linear.");
const OUTPUTS: &[BuiltinParamDescriptor] = &[
    param(
        BuiltinParamType::NumericArray,
        "Y",
        "Signal with added noise.",
    ),
    BuiltinParamDescriptor {
        arity: Optional,
        ..param(
            BuiltinParamType::NumericArray,
            "var",
            "Noise variance in linear units.",
        )
    },
];

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum AwgnUnits {
    Decibels,
    Linear,
}
impl AwgnUnits {
    pub fn parse(text: &str) -> Option<Self> {
        if text.eq_ignore_ascii_case("linear") {
            Some(Self::Linear)
        } else if text.eq_ignore_ascii_case("db") {
            Some(Self::Decibels)
        } else {
            None
        }
    }
}

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut errors = Vec::new();
    let n = request.arguments.len();
    if !entry.descriptor.accepts_input_count(n) {
        errors.push(argument_error(
            "RM-AWGN-INPUTS",
            "Expected signal, SNR, optional power, random source and units.",
            n.saturating_sub(1),
        ));
    }
    for (i, literal) in request.literals.literal_args.iter().enumerate().skip(2) {
        if let Some(text) = crate::catalog::inference::literal_text(literal) {
            let valid = if i == 2 {
                text.eq_ignore_ascii_case("measured")
            } else {
                i + 1 == n && AwgnUnits::parse(&text).is_some()
            };
            if !valid {
                errors.push(argument_error(
                    "RM-AWGN-CONTROL",
                    "Expected measured power or trailing dB or linear units.",
                    i,
                ));
            }
        }
    }
    let result = |index: usize| {
        let mut out = ValueFact::unknown(DynamicReason::RuntimeValue);
        if let Some(input) = request.arguments.get(index) {
            out.shape = input.shape.clone();
        }
        out
    };
    finish_fixed_outputs(entry, request, vec![result(0), result(1)], errors)
}
pub const AWGN_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry {
 provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),identity:BuiltinCatalogIdentity{name:"awgn"},
 descriptor:&BuiltinDescriptor{
 signatures:&[
 BuiltinSignatureDescriptor{label:"[Y,var] = awgn(X,snr)",inputs:&[X,SNR],outputs:OUTPUTS},
 BuiltinSignatureDescriptor{label:"[Y,var] = awgn(X,snr,signalpower)",inputs:&[X,SNR,POWER],outputs:OUTPUTS},
 BuiltinSignatureDescriptor{label:"[Y,var] = awgn(X,snr,signalpower,powertype)",inputs:&[X,SNR,POWER,UNITS],outputs:OUTPUTS},
 BuiltinSignatureDescriptor{label:"[Y,var] = awgn(X,snr,signalpower,source)",inputs:&[X,SNR,POWER,SOURCE],outputs:OUTPUTS},
 BuiltinSignatureDescriptor{label:"[Y,var] = awgn(X,snr,signalpower,source,powertype)",inputs:&[X,SNR,POWER,SOURCE,UNITS],outputs:OUTPUTS},
 ],
 output_mode:BuiltinOutputMode::ByRequestedOutputCount,completion_policy:BuiltinCompletionPolicy::Public,
 errors:&[BuiltinErrorDescriptor{code:"RM.AWGN.INVALID_INPUT",identifier:Some("RunMat:signal:InvalidInput"),when:"Invalid arguments or output count.",message:"awgn: invalid input"}]},
 contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),purity:BuiltinPurity::Impure,effects:&[EffectKind::Randomness,EffectKind::MaySuspend,EffectKind::MayThrow],..super::HANN_CATALOG_ENTRY.contract},
 placement:BuiltinPlacementContract{residency:BuiltinResidencyPolicy::GatherToHost,..super::HANN_CATALOG_ENTRY.placement},
 integer_capabilities:&[],extensions:&[],
 documentation:BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,title:Some("awgn"),slug:Some("awgn"),summary:"Add white Gaussian noise to a signal.",
 description:"The default signal power is one watt. Specify power and SNR in decibels or pass 'linear' for watts and a linear ratio. With 'measured', the calculation averages squared magnitudes across all samples and channels. A seed starts a separate Twister stream. A supplied RandStream advances as it generates noise. Numeric signals use host storage. Deep learning arrays are unsupported.",
 status:Some(BuiltinDocumentationStatus::Partial),
 keywords:&["signal","noise"],related:&["randn","rng"],
 examples:&[BuiltinExample{id:"awgn-power",title:"Measure signal power before adding noise.",program:"[y,v]=awgn([2 2],10,'measured',42);",display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Native,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:"assert(isequal(size(y),[1 2]) && abs(v-0.4)<1e-12);"}}],
 ..BuiltinDocumentation::EMPTY},
 ..super::HANN_CATALOG_ENTRY
};

pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] = &[
    &AWGN_CATALOG_ENTRY,
];
