use super::transformation::{param, with_callback, Transformation};
use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{
    standard, CallInference, CallRequest, ObjectFact, ShapeFact, StorageFact, ValueFact,
    ValueKindFact,
};

#[derive(Default)]
pub struct TimeGridOptions {
    pub method: Option<usize>,
    pub step: Option<usize>,
    pub rate: Option<usize>,
    pub constant: Option<usize>,
    pub ends: Option<usize>,
    pub edge: Option<usize>,
}
impl TimeGridOptions {
    // Positions are relative to the arguments following the time basis.
    pub fn bind(
        count: usize,
        mut text: impl FnMut(usize) -> Option<String>,
    ) -> Result<Self, &'static str> {
        let mut options = Self::default();
        if count % 2 == 1 {
            options.method = Some(0);
        }
        for i in (count % 2..count).step_by(2) {
            let Some(key) = text(i) else { continue };
            let slot = match key.to_ascii_lowercase().as_str() {
                "timestep" => &mut options.step,
                "samplerate" | "samplingrate" => &mut options.rate,
                "constant" => &mut options.constant,
                "endvalues" => &mut options.ends,
                "includededge" => &mut options.edge,
                _ => return Err("unknown time grid option"),
            };
            if slot.replace(i + 1).is_some() {
                return Err("duplicate time grid option");
            }
        }
        if options.step.is_some() && options.rate.is_some() {
            return Err("choose TimeStep or SampleRate");
        }
        Ok(options)
    }
}

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let sync = entry.identity.name == "synchronize";
    let mut diagnostics = vec![];
    let args = &request.arguments;
    if args.len() < 2 {
        diagnostics.push(argument_error(
            "RM-TIMETABLE-ARITY",
            "expected at least two inputs",
            0,
        ));
    }
    let mut basis = if sync { 2 } else { 1 };
    for (i, v) in args.iter().take(basis).enumerate() {
        match &v.kind {
            ValueKindFact::Unknown => {}
            ValueKindFact::Object(o)
                if o.runtime_class
                    .as_ref()
                    .is_none_or(|c| c == &standard::TIMETABLE.owned()) => {}
            _ => diagnostics.push(argument_error(
                "RM-TIMETABLE-INPUT",
                "expected a timetable",
                i,
            )),
        }
    }
    if sync {
        while matches!(args.get(basis).map(|a|&a.kind),Some(ValueKindFact::Object(o)) if o.runtime_class==Some(standard::TIMETABLE.owned()))
        {
            basis += 1;
        }
    }
    if let Some(v) = args.get(basis) {
        let certain = !sync
            || match &v.kind {
                ValueKindFact::Unknown => false,
                ValueKindFact::Object(o) => o.runtime_class.is_some(),
                _ => true,
            };
        if certain {
            let start = basis + 1;
            if let Err(msg) = TimeGridOptions::bind(args.len() - start, |i| {
                request.literals.literal_string_at(start + i)
            }) {
                diagnostics.push(argument_error("RM-TIMETABLE-OPTION", msg, start));
            }
        }
    }
    let result = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(standard::TIMETABLE.owned()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(false),
        }),
        ShapeFact::Scalar,
        StorageFact::Opaque,
    );
    finish_fixed_outputs(entry, request, vec![result], diagnostics)
}
const GRID:Transformation=Transformation{
    provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
    sections:&[BuiltinDocumentationSection{
        heading:"Row times",
        paragraphs:&["Supply a time vector or request a regular grid using TimeStep or SampleRate. Select a method to fill missing observations, interpolate values or aggregate rows in time bins. Use IncludedEdge to choose which bin owns a boundary."],
    }],
    implementation:&[BuiltinDocumentationLink{
        label:"Timing and alignment",
        target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/builtins/resample.rs"),
    }],
    infer,
};
const FIRST: BuiltinParamDescriptor = param("TT1", "Input timetable.");
const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    arity: BuiltinParamArity::Variadic,
    ..param("options", "Method and name-value pairs.")
};
const fn descriptor(signatures: &'static [BuiltinSignatureDescriptor]) -> BuiltinDescriptor {
    BuiltinDescriptor {
        signatures,
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &super::super::shared::TABLE_ERRORS,
    }
}
const RESULTS: &[BuiltinParamDescriptor] =
    &[param("TT", "Timetable aligned to the new row times.")];
const fn example(program: &'static str, source: &'static str) -> BuiltinExample {
    BuiltinExample {
        id: "time-grid",
        title: "Align observations by time",
        program,
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source },
    }
}
pub(super) const RETIME:BuiltinCatalogEntry=with_callback(GRID.entry(
    "retime",
    &descriptor(&[BuiltinSignatureDescriptor{
        label:"TT = retime(TT1, times, options)",
        inputs:&[FIRST,param("times","New row times or time step."),OPTIONS],
        outputs:RESULTS,
    }]),
    "Resample observations on a new time grid.",
    &[example("A=timetable(seconds([0;2]),[3;7],'VariableNames',{'X'}); B=retime(A,seconds([0;1;2]),'linear');","assert(isequal(B.X,[3;5;7]));")],
));
pub(super) const SYNCHRONIZE:BuiltinCatalogEntry=with_callback(GRID.entry(
    "synchronize",
    &descriptor(&[BuiltinSignatureDescriptor{
        label:"TT = synchronize(TT1, TT2, options)",
        inputs:&[FIRST,param("TT2","Second timetable."),BuiltinParamDescriptor{description:"Additional timetables, time basis, method and name-value pairs.",..OPTIONS}],
        outputs:RESULTS,
    }]),
    "Combine timetables using a common set of row times.",
    &[example("A=timetable(seconds([0;2]),[3;7],'VariableNames',{'X'}); B=timetable(seconds([1;2]),[1;2],'VariableNames',{'Y'}); C=synchronize(A,B);","assert(isequaln(C.X,[3;NaN;7]) && isequaln(C.Y,[NaN;1;2]));")],
));
