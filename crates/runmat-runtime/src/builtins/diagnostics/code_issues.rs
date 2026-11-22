//! Read-only report object over the selected source analyzer.
pub mod export;
pub mod fix;
mod issue_rows;

use crate::builtins::common::{fs::path_to_string, validation::value_text_scalar_string};
use crate::call::BuiltinArguments;
use crate::class_registry::{
    register_builtin_class, ClassRegistration, RuntimeClass, RuntimeMethod, RuntimeProperty,
};
use crate::context::{
    host_allocation::require_unbounded_workspace, AnalyzedSource, AnalyzerConfiguration,
    RuntimeContext,
};
use crate::execution::{
    object::{construct_object_from_fields_with_native, ObjectNativeInitialization},
    RootedValue,
};
use crate::{build_runtime_error, BuiltinResult, GpuGatherRetry, RuntimeError};
use runmat_types::{MemberAccess, StaticClassIdentity};
use runmat_value::{AnalyzerReportEvidence, AnalyzerSourceRevision, StringArray, Value};
use std::path::{Path, PathBuf};

const NAME: &str = "codeIssues";
const CLASS: StaticClassIdentity = StaticClassIdentity::new(NAME);
static REGISTERED: ClassRegistration = ClassRegistration::new(CLASS);
const PROPERTIES: [&str; 6] = [
    "Date",
    "Release",
    "Files",
    "CodeAnalyzerConfiguration",
    "Issues",
    "SuppressedIssues",
];

fn invalid(detail: impl std::fmt::Display) -> RuntimeError {
    build_runtime_error(format!("{NAME}: {detail}"))
        .with_builtin(NAME)
        .with_identifier("RunMat:CodeAnalyzer:InvalidIssueRequest")
        .with_gpu_gather_retry(GpuGatherRetry::Never)
        .build()
}

fn text(value: &Value) -> BuiltinResult<String> {
    value_text_scalar_string(value).ok_or_else(|| invalid("expected a nonmissing text scalar"))
}

fn names(value: &Value) -> BuiltinResult<Vec<String>> {
    let result = match value {
        Value::StringArray(value) => value
            .data()
            .iter()
            .map(|item| {
                item.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| invalid("a path cannot be missing"))
            })
            .collect::<BuiltinResult<Vec<_>>>()?,
        Value::Cell(value) => value
            .data()
            .iter()
            .map(|item| {
                if !matches!(item, Value::CharArray(_)) {
                    return Err(invalid("each path in a cell must be a character vector"));
                }
                text(item)
            })
            .collect::<BuiltinResult<Vec<_>>>()?,
        _ => vec![text(value)?],
    };
    if result.is_empty() || result.iter().any(String::is_empty) {
        return Err(invalid("supply a nonempty file or folder name"));
    }
    Ok(result)
}

fn flag(value: &Value) -> BuiltinResult<bool> {
    let bit = match value {
        Value::Bool(flag) => Some(*flag),
        Value::LogicalArray(value) if value.data.len() == 1 => Some(value.data[0] != 0),
        Value::Num(0.0) => Some(false),
        Value::Num(1.0) => Some(true),
        Value::Int(value) => match value.try_to_u64() {
            Some(0) => Some(false),
            Some(1) => Some(true),
            _ => None,
        },
        Value::Tensor(value) if value.len() == 1 => value.numeric_value_at(0).and_then(|n| match n
            .materialize_f64()
        {
            0.0 => Some(false),
            1.0 => Some(true),
            _ => None,
        }),
        _ => None,
    };
    bit.ok_or_else(|| invalid("IncludeSubfolders must be logical or numeric 0 or 1"))
}

struct Options {
    paths: Vec<String>,
    descend: bool,
    configuration: String,
}

fn options(args: &BuiltinArguments) -> BuiltinResult<Options> {
    let positional = args.len() % 2;
    let paths = if positional == 1 {
        names(&args[0])?
    } else {
        Vec::new()
    };
    let mut configuration = None;
    let mut descend = None;
    for index in (positional..args.len()).step_by(2) {
        match text(&args[index])?.to_ascii_lowercase().as_str() {
            "includesubfolders" if descend.is_none() => descend = Some(flag(&args[index + 1])?),
            "codeanalyzerconfiguration" if configuration.is_none() => {
                let filename = text(&args[index + 1])?;
                if filename.is_empty() || filename.contains('\0') {
                    return Err(invalid("a configuration filename must be nonempty"));
                }
                configuration = Some(filename);
            }
            option => {
                return Err(invalid(format_args!(
                    "unknown or repeated option '{option}'"
                )))
            }
        }
    }
    Ok(Options {
        paths,
        descend: descend.unwrap_or(true),
        configuration: configuration.unwrap_or_else(|| "active".into()),
    })
}

fn register() {
    REGISTERED.ensure(|| {
        let properties = PROPERTIES
            .into_iter()
            .map(|name| {
                (
                    name.into(),
                    RuntimeProperty {
                        display: None,
                        name: name.into(),
                        is_static: false,
                        is_constant: false,
                        is_dependent: false,
                        get_access: MemberAccess::Public,
                        set_access: MemberAccess::Private,
                        default_value: None,
                    },
                )
            })
            .collect();
        register_builtin_class(
            CLASS,
            RuntimeClass {
                display: None,
                name: CLASS.into(),
                parent: None,
                properties,
                methods: [("export", "export"), ("fix", "codeIssues.fix")]
                    .into_iter()
                    .map(|(name, function)| {
                        (
                            name.into(),
                            RuntimeMethod {
                                display: None,
                                name: name.into(),
                                role: runmat_types::ClassMethodRole::Ordinary,
                                is_static: false,
                                is_abstract: false,
                                is_sealed: false,
                                access: MemberAccess::Public,
                                function_name: function.into(),
                                implicit_class_argument: None,
                            },
                        )
                    })
                    .collect(),
                events: Default::default(),
            },
        );
    });
}

#[runmat_macros::runtime_builtin(
    name = "codeIssues",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::diagnostics::code_issues"
)]
pub async fn code_issues_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime =
        runtime.ok_or_else(|| invalid("source analysis requires an active Runtime session"))?;
    if crate::output_count::current_output_count_in(Some(&runtime)).is_some_and(|count| count > 1) {
        return Err(invalid("expected at most one output"));
    }
    require_unbounded_workspace(
        Some(&runtime),
        NAME,
        "source analysis has no finite workspace bound",
    )?;
    let options = options(&args)?;
    let configuration = match options.configuration.as_str() {
        "active" => AnalyzerConfiguration::Active,
        "factory" => AnalyzerConfiguration::Factory,
        filename => {
            let (_, path) = runtime
                .scope(async { runmat_filesystem::capture_provider_path(Path::new(filename)) })
                .await
                .map_err(invalid)?;
            AnalyzerConfiguration::File(path)
        }
    };
    let configuration_file = match &configuration {
        AnalyzerConfiguration::File(path) => Some(path.clone()),
        _ => None,
    };
    let reports = runtime
        .analyze_m_targets_with_configuration(NAME, &options.paths, options.descend, configuration)
        .await?;
    report_object(&runtime, reports, options.configuration, configuration_file).await
}

async fn report_object(
    runtime: &RuntimeContext,
    reports: Vec<AnalyzedSource>,
    configuration_name: String,
    configuration_file: Option<PathBuf>,
) -> BuiltinResult<RootedValue> {
    let [issues, suppressed] = runtime.analyzer_issue_tables(&reports)?;
    let date = crate::dispatcher::call_builtin_async_with_outputs_in_context(
        runtime,
        "datetime",
        &[Value::string("now")],
        1,
    )
    .await?;
    let files = StringArray::new(
        reports
            .iter()
            .map(|report| path_to_string(&report.path))
            .collect(),
        vec![reports.len(), 1],
    )
    .map(Value::StringArray)
    .map_err(invalid)?;
    let release = Value::string(concat!("RunMat ", env!("CARGO_PKG_VERSION")));
    let configuration = Value::string(configuration_name);
    let values = [
        date.value(),
        &release,
        &files,
        &configuration,
        issues.value(),
        suppressed.value(),
    ];
    let _scope = runtime.enter();
    register();
    let provider = reports
        .first()
        .and_then(|source| source.provider_identity.as_ref())
        .filter(|provider| {
            reports.iter().all(|source| {
                source
                    .provider_identity
                    .as_ref()
                    .is_some_and(|identity| provider.ptr_eq(identity))
            })
        })
        .cloned();
    let mut evidence = AnalyzerReportEvidence::new(
        reports
            .into_iter()
            .map(|report| AnalyzerSourceRevision {
                path: report.path,
                digest: report.source_revision,
            })
            .collect(),
        configuration_file,
    );
    if let Some(provider) = provider {
        evidence = evidence.with_live_origin(runtime.session_lease(), provider);
    }
    construct_object_from_fields_with_native(
        Some(runtime),
        CLASS.display_name(),
        PROPERTIES.into_iter().zip(values),
        Some(ObjectNativeInitialization::AnalyzerReport(evidence)),
    )
}
