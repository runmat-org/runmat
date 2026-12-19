use crate::*;

const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "RunMat datetime constructor",
    target: BuiltinDocumentationLinkTarget::Source(
        "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/datetime/constructor_builtin.rs",
    ),
};
const TEXT_SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "RunMat datetime text decoding",
    target: BuiltinDocumentationLinkTarget::Source(
        "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/datetime/text_parsing.rs",
    ),
};
const TESTS: &[BuiltinEvidenceReference] = &[
    BuiltinEvidenceReference {
        kind: BuiltinEvidenceKind::UnitTest,
        label: "Datetime construction, conversions, modes, arrays, and invalid inputs",
        location: "crates/runmat-runtime/src/builtins/datetime/tests.rs",
    },
    BuiltinEvidenceReference {
        kind: BuiltinEvidenceKind::IntegrationTest,
        label: "Datetime calls through the VM",
        location: "crates/runmat-vm/tests/datetime.rs",
    },
];

pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("datetime"),
    slug: Some("datetime"),
    summary: "Create host datetime arrays from text, date vectors, or calendar components.",
    description: "`datetime` constructs host-side datetime objects from date/time text, numeric m-by-3 or m-by-6 date vectors, or calendar components. An explicit `ConvertFrom='datenum'` form reads serial date numbers. `datetime()` reads the current local date and time.",
    keywords: &["datetime", "date", "time", "serial date number", "datenum", "Format", "MATLAB compatibility"],
    related: &["year", "month", "day", "hour", "minute", "second", "datenum", "datevec", "datestr", "calendarDuration", "duration", "string", "char", "disp"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Inputs and shapes",
            paragraphs: &[
                "`datetime(Y,M,D)` and `datetime(Y,M,D,H,MI,S)` accept scalar or equally sized arrays of real numeric components. Scalars expand to the non-scalar component shape. A seventh millisecond component is supported; when it is supplied, the second component must be integral. The constructor accepts double, single, and all eight fixed-width integer classes. Date-vector matrices have three or six columns and return one datetime per row.",
                "Calendar components carry into adjacent units. NaN components produce NaT, and infinite components retain an infinite serial marker in the current host representation. Integer values are checked in exact storage before conversion to RunMat's floating serial-date representation.",
                "String scalars, string arrays, character arrays, and cell arrays of character vectors accept common ISO-like date/time text, `dd-MMM-yyyy`, and the relative words `now`, `today`, `tomorrow`, and `yesterday`. Character-array rows yield a datetime column; cell arrays retain their shape. Relative words read the local clock.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Options and compatibility",
            paragraphs: &[
                "Get the current time in a specific zone with `datetime('now','TimeZone','Asia/Seoul')`. Add `'Format','d-MMM-y HH:mm:ss Z'` to show the local date, time and UTC offset.",
                "`Format` controls display, and `InputFormat` specifies how to parse text. `ConvertFrom='datenum'` interprets numeric input as serial date numbers. Use `yyyymmdd` for packed dates such as 20240229, or `excel` and `excel1904` for spreadsheet serials. The `juliandate` and `modifiedjuliandate` forms count days, and `ntfs` counts 100-nanosecond intervals since January 1, 1601 UTC. Use `ConvertFrom='posixtime'` for Unix seconds. For unzoned timestamps, `datetime(x,'ConvertFrom','epochtime','Epoch','2000-01-01','TicksPerSecond',1000)` counts milliseconds from January 1, 2000. The default epoch is January 1, 1970 and the default rate is one tick per second. To construct a zoned datetime array from seconds since the Unix epoch, use `datetime(x,'ConvertFrom','posixtime','TimeZone','UTC')`. You can also give a fixed offset such as `'+05:30'` or a bundled IANA name such as `'America/New_York'`. Use the name's exact spelling. `NaN` entries become `NaT`.",
                "Every input form takes `'TimeZone'`: components (scalars or arrays), date vectors, text and cell text with or without `InputFormat`, and serial dates. The supplied clock times are read in that zone, for example `datetime(2024,3,10,1,30,0,'TimeZone','America/New_York')`. A clock time that falls in a daylight-saving gap moves forward by the gap length (2:30 becomes 3:30 when clocks spring forward at 2:00); one that falls in a repeated hour takes the earlier instant. `datetime(t,'TimeZone',tz)` on a zoned `t` keeps each instant and displays it in `tz`; `datetime(t,'TimeZone','')` keeps the clock times without a zone. The special `'local'` and `'UTCLeapSeconds'` zones, other epochs, `Locale`, `PivotYear`, `Epoch`, and `TicksPerSecond` are unavailable. A zoned construction does not accept gpuArray inputs; gather them first.",
                "A one-argument numeric input outside the m-by-3 and m-by-6 date-vector forms is treated as a raw serial date only in RunMat mode. Four- and five-component calls, logical numeric inputs, and resident numeric inputs are also RunMat-only extensions. MATLAB mode rejects these extension forms, including resident input before provider access.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Representation and execution",
            paragraphs: &[
                "A datetime is a host object. Unzoned values store serial dates; zoned values store signed whole seconds and nanoseconds separately and retain `TimeZone` and `Format`. Zoned POSIX construction takes real dense host input. RunMat mode may gather admitted resident input for unzoned construction; the result is still a host object.",
                "The no-argument and relative-text forms read the runtime clock. POSIX construction, comparisons and clipping do not consult the local clock or the operating system's time-zone files. Native and browser runtimes use the same value representation and bundled rules.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Related operations",
            paragraphs: &[
                concat!(
                    "Assign `t.Format` to change rendering without changing the stored date. For unzoned values, use linear indexing, component extraction, date arithmetic and calendarDuration arithmetic. Zoned values support absolute comparisons, dense array clipping and MAT file round trips. To display fractional seconds for zoned values, use 3, 6 or 9 `S` characters; use `Z` or `ZZZZZ` for the numeric offset. ",
                    "RunMat uses its bundled time-zone rules for named-zone display. A session with a finite host memory budget can compare and clip named-zone values, but cannot format their local times. Components of a zoned value (`year`, `month`, `day`, `hour`, `minute`, `second`, `weekday`, `datevec`, `datenum`) are its clock time in its own time zone. ",
                    "Adding a duration or a number of days adds exact elapsed time, so `t + hours(24)` can change the clock time across a daylight-saving transition; adding a calendarDuration moves the clock, so `t + caldays(1)` keeps it. The difference of two zoned values is their elapsed time as a duration. ",
                    "`dateshift` works on the clock time in the value's zone, `isbetween` compares instants, and linear indexing keeps the instants and zone. Zoned and unzoned values do not combine in arithmetic or comparison. Durable workspace snapshots of zoned values are unavailable.",
                ),
                "`datenum`, `datevec`, `datestr`, `weekday`, `eomday`, `etime`, and `isbetween` cover common legacy serial-date workflows. Business-day functions provide market-calendar calculations; their exact limitations are documented with those functions.",
            ],
        },
    ],
    examples: &[
        BuiltinExample {
            id: "components", title: "Construct a scalar from calendar components",
            program: "t = datetime(2024,4,9,13,30,0); disp(t);",
            display_output: Some("09-Apr-2024 13:30:00"), compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(isdatetime(t)); assert(year(t)==2024); assert(month(t)==4); assert(day(t)==9); assert(hour(t)==13); assert(minute(t)==30);" },
        },
        BuiltinExample {
            id: "text-array", title: "Parse two text dates",
            program: "t = datetime([\"2024-04-09 13:30:00\"; \"2024-04-10 08:15:00\"]); disp(t);",
            display_output: Some("09-Apr-2024 13:30:00\n10-Apr-2024 08:15:00"), compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(year(t),[2024;2024])); assert(isequal(day(t),[9;10])); assert(isequal(hour(t),[13;8]));" },
        },
        BuiltinExample {
            id: "cellstr-input-format", title: "Parse a cell array of character vectors",
            program: "dates = {'2024-04-09';'2024-04-10'}; t = datetime(dates,'InputFormat','yyyy-MM-dd'); disp(t);",
            display_output: Some("09-Apr-2024\n10-Apr-2024"), compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(year(t),[2024;2024])); assert(isequal(day(t),[9;10]));" },
        },
        BuiltinExample {
            id: "extract-components", title: "Extract calendar and clock components",
            program: "t = datetime(2024,4,9,13,30,5); y = year(t); m = month(t); d = day(t); h = hour(t); fprintf('y = %.0f\\nm = %.0f\\nd = %.0f\\nh = %.0f\\n',y,m,d,h);",
            display_output: Some("y = 2024\nm = 4\nd = 9\nh = 13"), compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            // This date's binary64 serial has spacing 2^-33 days; allow two spacings.
            verification: BuiltinExampleVerification::Assertions { source: "assert(y==2024); assert(m==4); assert(d==9); assert(h==13); assert(minute(t)==30); assert(abs(second(t)-5)<=86400*2^-32);" },
        },
        BuiltinExample {
            id: "serial-datenum", title: "Convert explicit serial date numbers",
            program: "serials = [739351; 739352]; t = datetime(serials,'ConvertFrom','datenum'); disp(t);",
            display_output: Some("09-Apr-2024 00:00:00\n10-Apr-2024 00:00:00"), compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(datenum(t),serials)); assert(isequal(year(t),[2024;2024])); assert(isequal(month(t),[4;4])); assert(isequal(day(t),[9;10]));" },
        },
        BuiltinExample {
            id: "display-format", title: "Change display format without changing the date",
            program: "t = datetime(2024,4,9,13,30,0); before = datenum(t); t.Format = 'yyyy-MM-dd HH:mm:ss'; disp(t);",
            display_output: Some("2024-04-09 13:30:00"), compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(datenum(t)==before); assert(strcmp(t.Format,'yyyy-MM-dd HH:mm:ss'));" },
        },
        BuiltinExample {
            id: "month-end", title: "Add a calendar month at month end",
            program: "t = datetime(2024,1,31,'Format','yyyy-MM-dd'); shifted = t + calmonths(1); disp(shifted);",
            display_output: Some("2024-02-29"), compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(year(shifted)==2024); assert(month(shifted)==2); assert(day(shifted)==29);" },
        },
        BuiltinExample {
            id: "day-arithmetic", title: "Shift a date and subtract two datetimes",
            program: "t0 = datetime(2024,4,9); t1 = t0 + 7; delta = t1 - t0; fprintf('delta = %.0f\\n',delta);",
            display_output: Some("delta = 7"), compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(day(t1)==16); assert(delta==7);" },
        },
        BuiltinExample {
            id: "serial-helpers", title: "Use serial-date conversion helpers",
            program: "n = datenum(2024,4,9); v = datevec(n); s = datestr(n,'yyyy-mm-dd'); disp(s);",
            display_output: Some("2024-04-09"), compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(v(1)==2024); assert(v(2)==4); assert(v(3)==9); assert(strcmp(s,'2024-04-09'));" },
        },
        BuiltinExample {
            id: "implicit-serial-extension", title: "Use RunMat's implicit serial-date form",
            program: "serial = datenum(2024,4,9); t = datetime(serial);",
            display_output: None, compatibility: BuiltinExampleCompatibility::RunMat,
            harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(isdatetime(t)); assert(datenum(t)==serial);" },
        },
    ],
    example_exemption: None,
    faqs: &[
        BuiltinDocumentationFaq { question: "What does `Format` change?", answer: "Only display text. The serial date is unchanged, so comparison and arithmetic refer to the same date and time." },
        BuiltinDocumentationFaq { question: "Can I index a datetime array?", answer: "Yes. Linear `()` indexing returns datetime values. Component functions return numeric values." },
        BuiltinDocumentationFaq { question: "Does datetime run on the GPU?", answer: "No. MATLAB mode rejects resident numeric constructor input before provider access. RunMat mode can gather it and returns a host datetime object." },
        BuiltinDocumentationFaq { question: "How is subtraction interpreted?", answer: "Subtracting another datetime returns a numeric day interval; subtracting a numeric day count shifts the datetime." },
    ],
    links: &[
        BuiltinDocumentationLink { label: "MATLAB datetime reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/datetime.html") },
        BuiltinDocumentationLink { label: "string", target: BuiltinDocumentationLinkTarget::Builtin("string") },
        BuiltinDocumentationLink { label: "char", target: BuiltinDocumentationLinkTarget::Builtin("char") },
        BuiltinDocumentationLink { label: "disp", target: BuiltinDocumentationLinkTarget::Builtin("disp") },
        BuiltinDocumentationLink { label: "calendarDuration", target: BuiltinDocumentationLinkTarget::Builtin("calendarDuration") },
        BuiltinDocumentationLink { label: "duration", target: BuiltinDocumentationLinkTarget::Builtin("duration") },
        SOURCE,
        TEXT_SOURCE,
    ],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[SOURCE, TEXT_SOURCE], verification: TESTS,
        notes: &["Named time zones, UTC and fixed offsets are available for POSIX-time construction and the single text input 'now'. Every other input form reads its clock times in the requested zone (named zones resolve gaps forward and repeated hours to the earlier instant). Locale, PivotYear and other epoch conversions remain unsupported. Native and browser execution still need integrated qualification."],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const NAT_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("NaT"),
    slug: Some("nat"),
    summary: "Create datetime arrays of Not-a-Time values.",
    description: "`NaT` returns a scalar datetime that represents a missing date and time. `NaT(n)` returns an n-by-n array, `NaT(sz1,...,szN)` and `NaT(sz)` return arrays of the given size, and the `Format` and `TimeZone` name-value arguments set those properties. NaT values display as `NaT`, and comparisons with NaT are false, as with NaN.",
    keywords: &["NaT", "Not-a-Time", "missing datetime", "datetime", "MATLAB compatibility"],
    related: &["datetime", "NaN"],
    sections: &[BuiltinDocumentationSection {
        heading: "Call forms",
        paragraphs: &[
            "`NaT`, `NaT(n)`, `NaT(sz1,...,szN)`, `NaT(sz)`, `NaT(___,'Format',fmt)` and `NaT(___,'TimeZone',tz)`. Size inputs are integers; a negative extent gives an empty dimension.",
        ],
    }],
    examples: &[BuiltinExample {
        id: "missing-dates", title: "Create an array of missing datetime values",
        program: "t = NaT(2,3);\nsz = size(t);\ns = string(t(2,3));",
        display_output: Some("sz = 2 3"), compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(sz, [2 3])); assert(s == \"NaT\"); assert(isdatetime(t));" },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[
        BuiltinDocumentationLink { label: "MATLAB NaT reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/nat.html") },
        BuiltinDocumentationLink { label: "datetime", target: BuiltinDocumentationLinkTarget::Builtin("datetime") },
    ],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[SOURCE],
        verification: TESTS,
        notes: &["Reference: www.mathworks.com/help/matlab/ref/nat.html"],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Stable),
};
