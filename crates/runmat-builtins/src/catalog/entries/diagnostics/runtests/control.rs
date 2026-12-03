/// The supported in-program test controls, shared by static and runtime admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntestsOption {
    IncludeSubfolders,
    UseParallel,
    BaseFolder,
    Name,
    ProcedureName,
    OutputDetail,
    LoggingLevel,
    Tag,
    Coverage,
    /// `ReportCoverageFor`: the source files and folders to report coverage
    /// for. It turns coverage on; the report lists only those sources.
    ReportCoverageFor,
    /// `Strict`: a warning issued by a test is a qualification failure.
    Strict,
    /// `Selector`: a `matlab.unittest.selectors` object. MATLAB's runtests
    /// has no such option; the TestTask `Selector` property reaches the
    /// runner through it.
    Selector,
}

impl RuntestsOption {
    pub fn parse(name: &str) -> Option<Self> {
        let normalized: String = name
            .chars()
            .filter(|ch| !ch.is_ascii_whitespace() && *ch != '_' && *ch != '-')
            .flat_map(char::to_lowercase)
            .collect();
        Some(match normalized.as_str() {
            "includesubfolders" => Self::IncludeSubfolders,
            "useparallel" => Self::UseParallel,
            "basefolder" => Self::BaseFolder,
            "name" => Self::Name,
            "procedurename" => Self::ProcedureName,
            "outputdetail" => Self::OutputDetail,
            "logginglevel" => Self::LoggingLevel,
            "tag" => Self::Tag,
            "coverage" => Self::Coverage,
            "reportcoveragefor" => Self::ReportCoverageFor,
            "strict" => Self::Strict,
            "selector" => Self::Selector,
            _ => return None,
        })
    }
}
