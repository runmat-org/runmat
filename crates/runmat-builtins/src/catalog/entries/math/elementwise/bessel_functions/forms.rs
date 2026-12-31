use super::{
    BESSELH_CATALOG_ENTRY, BESSELI_CATALOG_ENTRY, BESSELJ_CATALOG_ENTRY, BESSELK_CATALOG_ENTRY,
    BESSELY_CATALOG_ENTRY,
};
use crate::{BuiltinCatalogEntry, BuiltinErrorDescriptor, BuiltinSignatureDescriptor};

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum BesselFamily {
    J,
    I,
    Y,
    K,
    H,
}

#[derive(Debug, Clone, Copy)]
pub struct BesselForm {
    pub signature: &'static BuiltinSignatureDescriptor,
    pub argument: usize,
    pub kind: Option<usize>,
    pub scale: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
pub enum BesselControl {
    Kind,
    Scale,
}

impl BesselControl {
    pub fn accepts(self, value: f64) -> bool {
        match self {
            Self::Kind => matches!(value, 1.0 | 2.0),
            Self::Scale => matches!(value, 0.0 | 1.0),
        }
    }

    pub fn requirement(self) -> &'static str {
        match self {
            Self::Kind => "K must be a real floating scalar equal to 1 or 2",
            Self::Scale => "scale must be a real floating scalar equal to 0 or 1",
        }
    }
}

impl BesselFamily {
    pub fn entry(self) -> &'static BuiltinCatalogEntry {
        match self {
            Self::J => &BESSELJ_CATALOG_ENTRY,
            Self::I => &BESSELI_CATALOG_ENTRY,
            Self::Y => &BESSELY_CATALOG_ENTRY,
            Self::K => &BESSELK_CATALOG_ENTRY,
            Self::H => &BESSELH_CATALOG_ENTRY,
        }
    }

    /// The three-input Hankel form takes K before Z. All other three-input
    /// forms end in scale. Resolve slots directly from the catalog signature.
    pub fn select(self, count: usize) -> Option<BesselForm> {
        let signature = self
            .entry()
            .descriptor
            .signatures
            .iter()
            .find(|s| s.inputs.len() == count)?;
        let position = |name: &str| signature.inputs.iter().position(|input| input.name == name);
        Some(BesselForm {
            signature,
            argument: position("Z")?,
            kind: position("K"),
            scale: position("scale"),
        })
    }

    pub fn arity_message(self) -> &'static str {
        match self {
            Self::H => "expected (nu,Z), (nu,K,Z) or (nu,K,Z,scale)",
            _ => "expected (nu,Z) or (nu,Z,scale)",
        }
    }

    pub fn complex_for_real(self, nu: f64, z: f64) -> bool {
        match self {
            Self::H => true,
            Self::K | Self::Y => z < 0.0,
            Self::I | Self::J => z < 0.0 && nu.fract() != 0.0,
        }
    }

    pub fn error(self, kind: BesselError) -> &'static BuiltinErrorDescriptor {
        &self.entry().descriptor.errors[kind as usize]
    }
}

/// Shared order of the error descriptors for all five functions.
#[derive(Debug, Clone, Copy)]
pub enum BesselError {
    InvalidArgument,
    InvalidInput,
    SizeMismatch,
    Numerical,
    Internal,
    TooManyOutputs,
}
