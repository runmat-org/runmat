use std::path::PathBuf;

use crate::commands::outside_code;
use clap::{Args, ValueEnum};
use uuid::Uuid;

#[derive(Args, Clone, Debug)]
pub struct TestArgs {
    /// Test files or directories (defaults to manifest test roots); a .circuit or .circuit.layout
    /// runs its circuit checks
    #[arg(value_name = "PATH")]
    pub targets: Vec<PathBuf>,

    #[arg(long = outside_code::OPTION_NAME, value_name = "PROJECT", help = outside_code::HELP)]
    pub allow_outside_code: Option<PathBuf>,

    /// Retain tests whose display name contains this value
    #[arg(long = "name", value_name = "PATTERN")]
    pub names: Vec<String>,

    /// Require a test tag (repeatable)
    #[arg(long = "tag")]
    pub tags: Vec<String>,

    /// Exclude a test tag (repeatable)
    #[arg(long = "exclude-tag")]
    pub excluded_tags: Vec<String>,

    /// Maximum local fixture groups executing concurrently
    #[arg(short = 'j', long)]
    pub jobs: Option<usize>,

    /// Remote cluster ID; overrides [test.cluster].profile
    #[arg(long)]
    pub cluster: Option<String>,

    /// Remote project used for admission and billing
    #[arg(long, value_parser = runmat_server_client::auth::parse_project_id_input)]
    pub project: Option<Uuid>,

    /// Authorized remote execution queue
    #[arg(long)]
    pub queue: Option<String>,

    /// Optional independent endpoint identity pin for remote tests
    #[arg(long)]
    pub trust_identity: Option<String>,

    /// Maximum remote fixture groups executing concurrently
    #[arg(long = "max-workers")]
    pub max_workers: Option<usize>,

    /// Worker isolation policy
    #[arg(long, value_enum)]
    pub isolation: Option<TestIsolationArg>,

    /// Per-test timeout in milliseconds
    #[arg(long = "timeout-ms")]
    pub timeout_ms: Option<u64>,

    /// Add a test support source path
    #[arg(long = "path", value_name = "DIRECTORY")]
    pub paths: Vec<PathBuf>,

    /// Allow one parent environment variable in workers
    #[arg(long = "allow-env", value_name = "NAME")]
    pub environment_allowlist: Vec<String>,

    /// Emit a report format (repeatable)
    #[arg(long = "report", value_enum)]
    pub reports: Vec<TestReportArg>,

    /// Collect backend-independent function and statement coverage
    #[arg(long)]
    pub coverage: bool,

    /// Emit a coverage report format (repeatable)
    #[arg(long = "coverage-format", value_enum)]
    pub coverage_formats: Vec<TestCoverageFormatArg>,

    /// Include coverage only below this project-relative root (repeatable)
    #[arg(long = "coverage-root", value_name = "DIRECTORY")]
    pub coverage_roots: Vec<PathBuf>,

    /// Exclude a project-relative coverage glob (repeatable)
    #[arg(long = "coverage-exclude", value_name = "GLOB")]
    pub coverage_exclude: Vec<String>,

    /// Include generated/build output in coverage
    #[arg(long)]
    pub coverage_include_generated: bool,

    /// Include vendored dependencies in coverage
    #[arg(long)]
    pub coverage_include_vendor: bool,

    /// Directory for direct report files and run-scoped captured artifacts
    #[arg(long = "report-dir", default_value = "test-results")]
    pub report_dir: PathBuf,

    /// Select one deterministic zero-based shard
    #[arg(long = "shard-index", requires = "shard_count")]
    pub shard_index: Option<u32>,

    /// Number of deterministic shards
    #[arg(long = "shard-count", requires = "shard_index")]
    pub shard_count: Option<u32>,

    /// Discover and print selected tests without executing them
    #[arg(long)]
    pub list: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum TestIsolationArg {
    Auto,
    Process,
    Session,
    None,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum TestReportArg {
    Human,
    Json,
    Junit,
    Tap,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum TestCoverageFormatArg {
    Json,
    Lcov,
    Cobertura,
    Html,
}
