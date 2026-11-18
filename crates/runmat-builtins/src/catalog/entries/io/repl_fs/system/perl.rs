use crate::{
    catalog::inference::{argument_error, finish_fixed_outputs},
    *,
};
use runmat_types::{
    CallInference, CallRequest, EffectKind, NumericClass, NumericDomain, NumericFact, ShapeFact,
    StorageFact, ValueFact, ValueKindFact,
};

const NAME: &str = "perl";
const FILE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "perlfile",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Perl script filename, absolute or on the MATLAB search path.",
};
const ARGUMENTS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "arg",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Text passed to the script as one argument per value.",
};
const RESULT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "result",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Captured script output as a character row.",
};
const STATUS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "status",
    ty: BuiltinParamType::NumericScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Integer exit status, represented as a double.",
};
pub const PERL_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "result = perl(perlfile)",
            inputs: &[FILE],
            outputs: &[RESULT],
        },
        BuiltinSignatureDescriptor {
            label: "result = perl(perlfile,arg1,...,argN)",
            inputs: &[FILE, ARGUMENTS],
            outputs: &[RESULT],
        },
        BuiltinSignatureDescriptor {
            label: "[result,status] = perl(perlfile,arg1,...,argN)",
            inputs: &[FILE, ARGUMENTS],
            outputs: &[RESULT, STATUS],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM-PERL-INPUT",
            identifier: Some("RunMat:perl:InvalidInput"),
            when: "A filename or argument is invalid, or more than two outputs are requested.",
            message: "Invalid Perl filename, argument, or output count.",
        },
        BuiltinErrorDescriptor {
            code: "RM-PERL-NOT-FOUND",
            identifier: Some("RunMat:perl:ScriptNotFound"),
            when: "The selected filesystem cannot find the script.",
            message: "Perl script was not found.",
        },
        BuiltinErrorDescriptor {
            code: "RM-PERL-HOST",
            identifier: Some("RunMat:perl:ProcessFailed"),
            when: "The native process service cannot launch or finish the interpreter.",
            message: "Perl process failed to start or finish.",
        },
    ],
};

const REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks Perl command",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/matlab/ref/perl.html",
    ),
};
const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label:"Perl process invocation",target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/io/repl_fs/compat/perl.rs"),
};

pub const PERL_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: NAME },
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some(NAME), slug: Some(NAME),
        summary: "Run a local Perl script and capture its output and exit status.",
        description: "Use `[result,status] = perl('report.pl', 'weekly totals')` to run a local script. The script receives `weekly totals` as one argument. Request only `result` when you do not need the exit status.",
        keywords: &["Perl", "script", "native process", "exit status"],
        related: &["system", "which", "addpath"],
        sections: &[BuiltinDocumentationSection {heading:"Select a script and interpreter",paragraphs:&[
            "A bare script filename searches the current folder, then the MATLAB search path. A filename that includes a path uses that path directly. Install Perl on the native process host; RunMat uses its interpreter lookup and does not bundle Perl on Windows.",
            "RunMat passes arguments directly to Perl. The result contains standard output followed by captured standard error. A nonzero exit status still returns the captured text. The selected host must grant native process and script access. Browsers and finite resource contexts that cannot admit complete child output refuse this operation.",
        ]}],
        example_exemption: Some("This operation requires a separately installed native Perl interpreter. The owning process fixture checks the script argument, result and status without relying on a system installation."),
        links: &[REFERENCE,SOURCE],
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &PERL_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        compatibility: BuiltinCompatibility::Matlab,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        effects: &[EffectKind::EnvironmentRead, EffectKind::FilesystemRead, EffectKind::HostCallback, EffectKind::MaySuspend, EffectKind::MayThrow, EffectKind::Unknown],
        ..super::SYSTEM_CATALOG_ENTRY.contract
    },
    integer_audit: None,
    suppress_auto_output: false,
    ..super::SYSTEM_CATALOG_ENTRY
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.is_empty() {
        diagnostics.push(argument_error(
            "RM-PERL-FILE",
            "perl requires a script filename",
            0,
        ));
    }
    for (index, argument) in request.arguments.iter().enumerate() {
        if !super::super::text_input::scalar(argument) {
            diagnostics.push(argument_error(
                "RM-PERL-TEXT",
                "perl requires text scalar arguments",
                index,
            ));
        }
    }
    let text = ValueFact::proven(
        ValueKindFact::Character,
        ShapeFact::from(vec![Some(1), None]),
        StorageFact::Dense,
    );
    let status = ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Double,
        domain: NumericDomain::Real,
    }));
    finish_fixed_outputs(entry, request, vec![text, status], diagnostics)
}
