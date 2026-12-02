use crate::*;

pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("parquetwrite"), slug: Some("parquetwrite"),
    summary: "Write a table or timetable to a Parquet file.",
    description: "Call `parquetwrite(filename, T)` to export a table or timetable. RunMat uses Parquet 2.0 with Snappy compression by default and replaces an existing destination through the selected filesystem.",
    keywords: &["parquetwrite", "table", "Parquet", "row groups"],
    related: &["parquetread", "parquetinfo", "writetable"],
    sections: &[
        BuiltinDocumentationSection { heading: "Exported columns", paragraphs: &[
            "The writer uses the table's variable order and preserves real numeric classes and logical values. Floating-point NaN values become nulls. String columns, character rows, and single-column cell arrays of character vectors are written as Parquet STRING with Arrow LargeString metadata. Missing strings become nulls; empty text stays empty. Set VariableNames to replace all column names. Exported names can contain spaces and non-ASCII characters.",
            "Duration columns use Parquet local TIME with microsecond precision. Use missing values or durations from zero up to, but not including, 24 hours. The writer stores missing durations as nulls and drops fractional microseconds. Display formats are not stored.",
            "Datetime columns use Parquet TIMESTAMP in microseconds. Unzoned datetimes keep their civil date and time at the precision available in RunMat's serial-day storage. Zoned datetimes store UTC instants and retain their original time zone in the Arrow schema. The writer stores NaT as null and leaves out datetime display formats.",
            "Categorical columns use an Arrow UTF-8 dictionary with the ordinal flag. Undefined values become nulls. RunMat records the full level order, including unused levels, and preserves the Protected flag in Arrow field metadata. Readers that ignore Arrow metadata can still read the labels as text.",
            "A cell column of string scalars or string column vectors becomes a Parquet LIST with an Arrow LargeList of LargeString values. Each table row contributes one list. An empty vector stays an empty list; missing strings remain null items. Mixed cell element classes are rejected.",
            "An unnamed-row table variable with matching height becomes a Parquet STRUCT. Its fields keep their original order and may contain flat string, character, cellstr, double, integer, or logical columns. Compression and encoding choices for the nested table apply to its physical fields.",
            "The writer exports timetable row times as the first column, using the row dimension name. This column uses Snappy compression and automatic encoding. Data-variable options apply to the remaining columns. Read the file with OutputType='timetable' or pass its time column name as RowTimes to restore the axis. A zoned datetime axis keeps its time zone at microsecond precision.",
            "Version accepts '2.0' or '1.0'. Version 1.0 writes uint32 columns as int64.",
        ] },
        BuiltinDocumentationSection { heading: "Compression and row groups", paragraphs: &[
            "VariableCompression accepts snappy, brotli, zstd, gzip, and uncompressed. VariableEncoding accepts auto, plain, and dictionary. Supply one choice for all columns or one per column. Auto uses plain encoding for logical columns and allows dictionary encoding for other columns.",
            "RowGroupHeights accepts a positive group height or a vector of group heights that add up to the number of rows. The last group may be shorter when you specify a scalar. This writer cannot create an explicitly empty group in a file with data.",
        ] },
        BuiltinDocumentationSection { heading: "Current support", paragraphs: &[
            "parquetwrite runs in native sessions and in the browser, where a local file goes to the session's file system. The file can also be at a writable remote location (s3://, gs://, wasbs://, wasb://, hdfs://, runmat-server://, or an https:// S3 or Azure Blob object URL); other http(s):// URLs are read only. The workspace needs unbounded host memory.",
            "Use single-column variables, character rows, nested tables and timetables (written as Parquet structs), or cell columns of numeric, logical, string or cell rows (written as Parquet lists). Table row names become a leading text column named after the first dimension name. Timetable row axes support datetime and duration; duration axes must fit the Parquet TIME range. The writer does not support calendarDuration variables.",
        ] },
    ],
    examples: &[BuiltinExample {
        id: "write-table", title: "Export with small row groups",
        program: "T = table([1; 2; 3], 'VariableNames', {'sample'});\nparquetwrite('samples.parquet', T, RowGroupHeights=2);",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::NativeFilesystem,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "R = parquetread('samples.parquet'); assert(isequal(R.sample, [1; 2; 3]));" },
    }],
    example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MATLAB R2026a parquetwrite", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/matlab/ref/parquetwrite.html") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink { label: "Parquet writer", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/builtins/io/parquet.rs") }],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Exact columns and Parquet metadata", location: "builtins::table::builtins::io::parquet::encoding::tests::parquetwrite_emits_exact_columns_and_row_groups" }],
        notes: &[],
    },
    introduced: None, status: None,
};
