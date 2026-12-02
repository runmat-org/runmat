use crate::*;

pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("parquetDatastore"),
    slug: Some("parquetDatastore"),
    summary: "Describe Parquet files for deferred tabular reads.",
    description: "`parquetDatastore(files, ...)` captures file locations and tabular read options for a selected `tall` workflow, in native and browser runtimes.",
    keywords: &[
        "parquetDatastore",
        "datastore",
        "parquet",
        "table",
    ],
    related: &[
        "arrayDatastore",
    ],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Behavior",
            paragraphs: &[
                "Pass a character row vector or string scalar for one file or folder, or a string array or cell array of character vectors for several. The constructor validates the location values and records the specifications without opening files. It rejects missing or empty paths and cells that contain anything other than character vectors.",
                "`ReadSize` accepts `'rowgroup'` (the default), `'file'`, or a positive double integer. `BlockSize` retains a positive double partition size and defaults to 128000000 bytes; it does not change native range request limits.",
                "`PartitionMethod` controls how an admitted local process pool groups work for `readall` with `UseParallel=true`. Use `'file'` with file-mode `ReadSize`, `'rowgroup'` with row-group or numeric `ReadSize`, or `'bytes'` with row-group `ReadSize` to group adjacent row groups by their compressed size and `BlockSize`. `'auto'` uses files with file-mode `ReadSize` and row groups otherwise. Serial reads ignore `PartitionMethod`.",
                "Use `VariableNames` to name all physical columns in file order. `VariableNamingRule` defaults to `'modify'`; choose `'preserve'` to keep literal names. `SelectedVariableNames` selects a nonempty set of those resulting names in the requested order. The first pinned file supplies physical names and types. Later files must match its schema.",
                "Read `ds.VariableNames` or `ds.SelectedVariableNames` to inspect the effective names from the first pinned Parquet schema without decoding data rows or moving the cursor. `VariableNames` is a cell row of character vectors; the selection defaults to all logical names in schema order.",
                "Assign `VariableNames`, `SelectedVariableNames`, or `VariableNamingRule` in the selected workspace. RunMat validates the resulting projection against the original first pinned schema before publishing it. Changing the naming rule from `'modify'` to `'preserve'` retains the existing variable names.",
                "Use `OutputType='table'` for tables, or `OutputType='timetable'` for timetables. `RowTimes` selects a datetime or duration column by its resulting name or its one-based source-column index. A timetable without `RowTimes` uses the first datetime or duration column. The default `OutputType='auto'` produces a timetable only when you specify `RowTimes`. The selected time column becomes the row axis and is removed from the data variables.",
                "Option names are case-insensitive. Repeated options keep the last validated value. Unknown options and invalid values raise an error. Native integer constructor arguments are rejected before resident reads.",
                "In a selected workspace, `ds.Files` and `ds.Folders` resolve the original immutable file inventory on demand. Reading either property leaves the cursor unchanged and does not open data files. Reading these properties without a pinned inventory returns an error.",
                "Assign a nonempty string array or cell array of character vectors to `ds.Files`. Use full paths to files in the original pinned inventory. RunMat checks the replacement Parquet metadata and projection before it publishes the list, its read-only `Folders` column, and a reset cursor. A failed replacement leaves the current list and read position unchanged. A tall plan created before the assignment keeps its original input list.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Data handling and outputs",
            paragraphs: &[
                "Pass the datastore to `tall` in an unrestricted session with selected immutable inputs and a range-capable filesystem provider. Locations can be local or remote: `s3://`, `gs://`, `wasbs://`, `hdfs://` and `runmat-server://` locations (folders and wildcards included), `https://` S3 and Azure Blob object URLs, and internet `http(s)://` file URLs, which are read only and take no wildcards because a web server cannot list folders. By default, a folder visits its immediate pinned `.parquet` and `.parq` files. A local location can use `*` in a file or folder name, such as `runs*/result*.parquet`; matching uses the same immutable inventory. Set `IncludeSubfolders=true` to descend into pinned subfolders and use `FileExtensions` to select custom extensions. These options are set during construction.",
                "`gather` applies the column projection and reads one Parquet row group at a time without a whole-file fallback. `gather(tail(T,k))` retains only the trailing observations.",
                "Use `readall(ds)` or `ds.readall()` for the same complete serial scan without advancing the cursor. Set `RowFilter` to a typed `rowfilter` condition to return matching rows. Predicates may reference variables that are not returned. Filtering checks the original Arrow values before converting nulls or projecting the output.",
                "`readall(ds,UseParallel=true)` requires a selected local process pool and a verified worker memory limit on Linux or Windows. macOS and Browser/Wasm do not provide this worker path. Both serial and parallel decoding require an unrestricted host memory workspace.",
                "Parquet FLOAT columns stay `single` in serial and parallel reads. A missing FLOAT value becomes a single-precision NaN.",
                "Datastore aliases share the original selected cursor. Use `data = read(ds)` or `data = ds.read()` to read one row group or file, according to `ReadSize`. The cursor advances only after the selected read and output preparation succeed. A physically empty file returns a typed empty table or timetable in file mode. In row-group mode a file with no groups supplies no read unit. Filtering can return an empty result for a nonempty unit. Use `hasdata(ds)` to check for another unit and `reset(ds)` to restart the selection.",
                "Use `preview(ds)` or `ds.preview()` to view up to eight matching table rows from the start. Preview leaves the shared cursor unchanged, including after a read or at exhaustion.",
                "Without a `RowFilter`, numeric `ReadSize` returns up to that many observations per read across row groups and files, with a shorter final read at exhaustion. Changing between a numeric size and a file or row-group size restarts the same input selection. Changing one numeric size to another preserves the current position. Reset before changing from row-group to file mode partway through a file.",
                "Pass a fresh `matlab.io.datastore.FileSet` of explicit files from the same selected native session as `parquetDatastore(fs)`. The datastore retains the original file order, extents, and revisions without advancing the FileSet. Apply `FileExtensions` or `IncludeSubfolders` to ordinary locations instead of an already-resolved FileSet.",
                "Use `parquetread` to read supported nested LIST and STRUCT columns, or omit them from the datastore's selected variables. The datastore path does not support nested outputs, timetable preview, `[data,info] = read(ds)`, numeric `ReadSize` with a `RowFilter`, advanced or blocked FileSet state, or DsFileSet locations.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Remote locations",
            paragraphs: &["A location may be a remote folder, file or wildcard pattern given by its full URL: `s3://bucket/path`, `wasbs://container@account/path`, `gs://bucket/path`, `hdfs:///path` or `hdfs://host:port/path`, and `runmat-server://org/project/path` for a RunMat server project. The host that starts the run lists \
                the remote objects in the run's immutable input inventory with each object's version (its ETag or generation, its modification time and length on HDFS, or the server's content hash). Reads use that version: object stores answer with `If-Match` where the service supports it; otherwise RunMat compares \
                the version before and after each read. A remote object that changed after the run started fails the read with an error that names it; run again to read the new version. A remote location that the inventory does not list is refused inside the run, as an unlisted local file is. Credentials come from the \
                environment variables listed in Work with Remote Data (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_DEFAULT_REGION`; `MW_WASB_SAS_TOKEN` or `MW_WASB_SECRET_KEY`; the Hadoop installation variables), plus `GOOGLE_APPLICATION_CREDENTIALS` for `gs://` and `RUNMAT_SERVER_URL` and \
                `RUNMAT_API_KEY` for `runmat-server://`."],
        },
    ],
    examples: &[
        BuiltinExample {
            id: "standalone-descriptor-contract",
            title: "Create parquet datastore descriptor",
            program: "ds = parquetDatastore('data.parquet')",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(isa(ds, 'parquetDatastore'));\nassert(strcmp(ds.ReadSize, 'rowgroup'));\nassert(ds.BlockSize == 128000000);",
            },
        },
    ],
    example_exemption: None,
    faqs: &[
    ],
    links: &[
        BuiltinDocumentationLink {
            label: "arrayDatastore",
            target: BuiltinDocumentationLinkTarget::Builtin("arrayDatastore"),
        },
    ],
    media: &[
    ],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[
            BuiltinDocumentationLink {
                label: "`crates/runmat-runtime/src/builtins/table/mod.rs`",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/mod.rs"),
            },
            BuiltinDocumentationLink {
                label: "Descriptor constructor and admission",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/builtins/constructors.rs"),
            },
            BuiltinDocumentationLink {
                label: "Table selector consumers",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/object/selectors.rs"),
            },
        ],
        verification: &[
            BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Descriptor semantics, integers and validation",
                location: "crates/runmat-runtime/src/builtins/table/tests.rs",
            },
            BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Typed descriptor inference",
                location: "crates/runmat-builtins/src/catalog/entries/table/descriptor_objects/tests.rs",
            },
        ],
        notes: &[
        ],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
