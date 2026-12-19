use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{
    standard, CallInference, CallRequest, EffectKind, NumericClass, NumericDomain, NumericFact,
    ObjectFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

#[derive(Clone, Copy)]
pub enum CalendarWeek {
    Year,
    Month,
    IsoYear,
    IsoMonth,
}
impl CalendarWeek {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "weekofyear" => Some(Self::Year),
            "weekofmonth" => Some(Self::Month),
            "iso-weekofyear" => Some(Self::IsoYear),
            "iso-weekofmonth" => Some(Self::IsoMonth),
            _ => None,
        }
    }
}
#[path = "part_inference.rs"]
mod part_inference;
use part_inference::infer;
const fn param(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description,
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
    }
}
const fn entry(
    rule: fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
    name: &'static str,
    summary: &'static str,
    descriptor: &'static BuiltinDescriptor,
    examples: &'static [BuiltinExample],
) -> BuiltinCatalogEntry {
    let mut e = super::super::second::SECOND_CATALOG_ENTRY;
    e.identity = BuiltinCatalogIdentity { name };
    e.provenance = BuiltinCatalogProvenance::new(file!(), module_path!());
    e.descriptor = descriptor;
    e.integer_audit = None;
    e.contract.inference_rule = BuiltinInferenceRule::Identity(IdentityInferenceRule::new(rule));
    e.contract.effects = &[EffectKind::MaySuspend, EffectKind::MayThrow];
    if matches!(name.as_bytes(), b"timezones") {
        e.contract.purity = BuiltinPurity::Impure;
        e.contract.effects = &[
            EffectKind::Clock,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ];
    }
    e.documentation = BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some(name),
        slug: Some(name),
        summary,
        description: summary,
        keywords: &["datetime", "calendar"],
        related: &["datetime"],
        sections: &[],
        examples,
        example_exemption: None,
        faqs: &[],
        links: &[],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation:&[BuiltinDocumentationLink{label:"Calendar components",target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/datetime/parts.rs")}],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Calendar components",
                location: "crates/runmat-runtime/src/builtins/datetime/tests.rs",
            }],
            notes: &[],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Partial),
    };
    e
}
macro_rules! calendar {
    ($id:ident,$name:literal,$summary:literal,$label:literal,$input:expr,$outputs:expr,$mode:ident,$code:literal,$check:literal) => {
        pub const $id: BuiltinCatalogEntry = entry(
            |r, e| infer($name, r, e),
            $name,
            $summary,
            &BuiltinDescriptor {
                signatures: &[BuiltinSignatureDescriptor {
                    label: $label,
                    inputs: $input,
                    outputs: $outputs,
                }],
                output_mode: BuiltinOutputMode::$mode,
                completion_policy: BuiltinCompletionPolicy::Public,
                errors: &DATETIME_ERRORS,
            },
            &[BuiltinExample {
                id: "leap-day",
                title: "Read a leap day",
                program: concat!("t = datetime(2024,2,29,3,4,5);\n", $code),
                display_output: None,
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: concat!("assert(", $check, ");"),
                },
            }],
        );
    };
}
const DATE_PARAM: BuiltinParamDescriptor = param("t", "Datetime array.");
const DATE: &[BuiltinParamDescriptor] = &[DATE_PARAM];
calendar!(
    YMD_CATALOG_ENTRY,
    "ymd",
    "Extract the year, month and day in local civil time.",
    "[Y,M,D] = ymd(t)",
    DATE,
    &[
        param("Y", "Year."),
        param("M", "Month."),
        param("D", "Day.")
    ],
    ByRequestedOutputCount,
    "[y,m,d] = ymd(t);",
    "y == 2024 && m == 2 && d == 29"
);
calendar!(
    HMS_CATALOG_ENTRY,
    "hms",
    "Split a datetime or duration into hours, minutes and seconds.",
    "[H,M,S] = hms(t)",
    &[param("t", "Datetime or duration array.")],
    &[
        param("H", "Hours."),
        param("M", "Minutes."),
        param("S", "Seconds.")
    ],
    ByRequestedOutputCount,
    "[h,m,s] = hms(t);",
    "h == 3 && m == 4 && s == 5"
);
calendar!(
    QUARTER_CATALOG_ENTRY,
    "quarter",
    "Return the calendar quarter containing each date.",
    "q = quarter(t)",
    DATE,
    &[param(
        "q",
        "Return the calendar quarter containing each date."
    )],
    Fixed,
    "q = quarter(t);",
    "q == 1"
);
calendar!(
    WEEK_CATALOG_ENTRY,
    "week",
    "Return the week number in the year or month using Sunday or ISO week boundaries.",
    "w = week(t, weekType)",
    &[
        DATE_PARAM,
        BuiltinParamDescriptor {
            arity: BuiltinParamArity::Optional,
            ..param(
                "weekType",
                "weekofyear, weekofmonth, iso-weekofyear or iso-weekofmonth."
            )
        }
    ],
    &[param(
        "w",
        "Return the week number in the year or month using Sunday or ISO week boundaries."
    )],
    Fixed,
    "w = week(t,'iso-weekofyear');",
    "w == 9"
);
calendar!(
    ISWEEKEND_CATALOG_ENTRY,
    "isweekend",
    "Identify Saturdays and Sundays in local civil time.",
    "[tf] = isweekend(t)",
    DATE,
    &[param(
        "tf",
        "Identify Saturdays and Sundays in local civil time."
    )],
    ByRequestedOutputCount,
    "tf = isweekend(t);",
    "~tf"
);
calendar!(
    POSIXTIME_CATALOG_ENTRY,
    "posixtime",
    "Return elapsed seconds since 1 January 1970 UTC. Unzoned dates use UTC.",
    "p = posixtime(t)",
    DATE,
    &[param(
        "p",
        "Return elapsed seconds since 1 January 1970 UTC. Unzoned dates use UTC."
    )],
    Fixed,
    "p = posixtime(t);",
    "p == 1709175845"
);
calendar!(
    TIMEOFDAY_CATALOG_ENTRY,
    "timeofday",
    "Return elapsed time since local midnight and the start of the local day.",
    "[T,D] = timeofday(t)",
    DATE,
    &[param("T", "Elapsed duration."), param("D", "Start of day.")],
    ByRequestedOutputCount,
    "[elapsed,dayStart] = timeofday(t);",
    "seconds(elapsed) == 11045 && hour(dayStart) == 0"
);
calendar!(
    ISDST_CATALOG_ENTRY,
    "isdst",
    "Identify instants in daylight saving time. Unzoned and missing dates return false.",
    "tf = isdst(t)",
    DATE,
    &[param("tf", "Daylight saving indicator.")],
    Fixed,
    "tf = isdst(t);",
    "~tf"
);
calendar!(
    TZOFFSET_CATALOG_ENTRY,
    "tzoffset",
    "Return the offset from UTC and the daylight saving shift as durations.",
    "[dt,dst] = tzoffset(t)",
    DATE,
    &[
        param("dt", "Offset from UTC."),
        param("dst", "Daylight saving shift.")
    ],
    ByRequestedOutputCount,
    "[dt,dst] = tzoffset(datetime(2024,7,1,'TimeZone','America/New_York'));",
    "hours(dt) == -4 && hours(dst) == 1"
);

pub fn is_calendar_area(area: &str) -> bool {
    [
        "All",
        "Africa",
        "America",
        "Antarctica",
        "Arctic",
        "Asia",
        "Atlantic",
        "Australia",
        "Europe",
        "Indian",
        "Pacific",
        "Etc",
    ]
    .iter()
    .any(|name| name.eq_ignore_ascii_case(area))
}
calendar!(
 TIMEZONES_CATALOG_ENTRY,
 "timezones",
 "List names, geographic areas, standard UTC offsets and daylight saving changes for the current year in the bundled time zone database.",
 "[T,vers] = timezones(area)",
 &[BuiltinParamDescriptor{arity:BuiltinParamArity::Optional,..param("area","Geographic area or All.")}],
 &[param("T","Time zone table."),param("vers","Database version.")],
 ByRequestedOutputCount,
 "[T,vers] = timezones('Australia');",
 "height(T) > 0 && ~isempty(vers)"
);

const COMPONENTS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    arity: BuiltinParamArity::Optional,
    ..param(
        "components",
        "Select years, quarters, months, weeks, days or elapsed time.",
    )
};
const METHOD_KEY: BuiltinParamDescriptor = BuiltinParamDescriptor {
    arity: BuiltinParamArity::Optional,
    ty: BuiltinParamType::StringScalar,
    ..param(
        "ArithmeticMethod",
        "Name of the calendar arithmetic option.",
    )
};
const METHOD_VALUE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    arity: BuiltinParamArity::Optional,
    ty: BuiltinParamType::StringScalar,
    ..param(
        "method",
        "Use default, endofmonth for months or endofquarter for quarters.",
    )
};
const DIFFERENCE: &[BuiltinParamDescriptor] = &[param(
    "dt",
    "Calendar duration containing the requested components.",
)];
calendar!(
    BETWEEN_CATALOG_ENTRY,
    "between",
    "Measure the calendar interval between two datetime arrays.",
    "dt = between(t1,t2,components,ArithmeticMethod=method)",
    &[
        param("t1", "Starting datetimes."),
        param("t2", "Ending datetimes."),
        COMPONENTS,
        METHOD_KEY,
        METHOD_VALUE
    ],
    DIFFERENCE,
    Fixed,
    "d = between(t,t+caldays(3));",
    "caldays(d) == 3"
);
calendar!(
    CALDIFF_CATALOG_ENTRY,
    "caldiff",
    "Measure successive calendar intervals along one dimension.",
    "dt = caldiff(t,components,dim,ArithmeticMethod=method)",
    &[
        param("t", "Datetime array."),
        COMPONENTS,
        BuiltinParamDescriptor {
            arity: BuiltinParamArity::Optional,
            ..param("dim", "Positive dimension to difference.")
        },
        METHOD_KEY,
        METHOD_VALUE
    ],
    DIFFERENCE,
    Fixed,
    "d = caldiff([t t+caldays(1)]);",
    "caldays(d) == 1"
);
