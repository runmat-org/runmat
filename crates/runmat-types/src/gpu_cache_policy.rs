/// Caching of freed device memory (MATLAB GPUDevice `CachePolicy`):
/// `minimum` keeps none, `balanced` keeps a moderate amount and `maximum`
/// keeps the most, trading device memory for fewer allocations.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum GpuCachePolicy {
    Minimum,
    #[default]
    Balanced,
    Maximum,
}

impl GpuCachePolicy {
    pub const ALL: [Self; 3] = [Self::Minimum, Self::Balanced, Self::Maximum];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Minimum => "minimum",
            Self::Balanced => "balanced",
            Self::Maximum => "maximum",
        }
    }

    /// Case-insensitive policy name.
    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|policy| policy.name().eq_ignore_ascii_case(text))
    }
}
