mod descriptor;
mod documentation;
mod entry;
mod extensions;
mod inference;
mod integer;
#[cfg(test)]
mod tests;

pub use descriptor::{
    INTERP1_DESCRIPTOR, INTERP1_ERROR_INTERNAL, INTERP1_ERROR_INVALID_ARGUMENT,
    INTERP1_ERROR_INVALID_INPUT,
};
pub use entry::INTERP1_CATALOG_ENTRY;
pub use extensions::*;
pub use integer::*;

pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] = &[&INTERP1_CATALOG_ENTRY];

/// Methods specific to one-dimensional interpolation. The multidimensional
/// grid operators have a different set of supported kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interp1Method {
    Linear,
    Nearest,
    Previous,
    Next,
    Pchip,
    Cubic,
    Spline,
    Makima,
}

impl Interp1Method {
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "linear" => Some(Self::Linear),
            "nearest" => Some(Self::Nearest),
            "previous" => Some(Self::Previous),
            "next" => Some(Self::Next),
            "pchip" => Some(Self::Pchip),
            "cubic" => Some(Self::Cubic),
            "spline" => Some(Self::Spline),
            "makima" => Some(Self::Makima),
            _ => None,
        }
    }
}
