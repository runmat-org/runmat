#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CovRowsOption {
    All,
    OmitRows,
    PartialRows,
}

impl CovRowsOption {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "all" | "includenan" | "includemissing" => Some(Self::All),
            "omitrows" | "omit" => Some(Self::OmitRows),
            "partialrows" | "partial" | "pairwise" => Some(Self::PartialRows),
            _ => None,
        }
    }
}

/// Paired vectors stay paired even when a normalization or missing-data flag
/// follows them. Only a matrix can take an implicit vector of row weights.
pub fn cov_uses_row_weights([rows, cols]: [usize; 2], candidate: [usize; 2]) -> bool {
    rows != 1 && cols != 1 && (candidate == [rows, 1] || candidate == [1, rows])
}
