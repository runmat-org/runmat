use runmat_types::LiteralValue;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CumulativeKind {
    Sum,
    Product,
    Minimum,
    Maximum,
}
impl CumulativeKind {
    pub const fn has_indices(self) -> bool {
        matches!(self, Self::Minimum | Self::Maximum)
    }
    pub fn catalog_entry(self) -> &'static crate::BuiltinCatalogEntry {
        match self {
            Self::Sum => &super::CUMSUM_CATALOG_ENTRY,
            Self::Product => &super::CUMPROD_CATALOG_ENTRY,
            Self::Minimum => &super::CUMMIN_CATALOG_ENTRY,
            Self::Maximum => &super::CUMMAX_CATALOG_ENTRY,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CumulativeScanDirection {
    Forward,
    Reverse,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CumulativeMissingMode {
    Include,
    Omit,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CumulativeControl {
    Direction(CumulativeScanDirection),
    Missing(CumulativeMissingMode),
}
impl CumulativeControl {
    /// The public text boundary preserves the established trimmed,
    /// case-insensitive grammar. Execution retains the decoded identity.
    pub fn from_public_option(value: &str) -> Option<Self> {
        Self::from_public_characters(value.chars())
    }

    /// Decode borrowed UTF-8 or character storage without copying a control
    /// into an unadmitted String. Both public representations share one grammar.
    pub fn from_public_characters(
        value: impl DoubleEndedIterator<Item = char> + Clone,
    ) -> Option<Self> {
        Self::from_public_units(value.map(u32::from))
    }
    /// Recognize borrowed UTF-16 controls without allocating or normalizing raw units.
    pub fn from_public_code_units(
        value: impl DoubleEndedIterator<Item = u16> + Clone,
    ) -> Option<Self> {
        Self::from_public_units(value.map(u32::from))
    }
    fn from_public_units(mut value: impl DoubleEndedIterator<Item = u32> + Clone) -> Option<Self> {
        while value
            .clone()
            .next()
            .is_some_and(|unit| char::from_u32(unit).is_some_and(char::is_whitespace))
        {
            value.next();
        }
        while value
            .clone()
            .next_back()
            .is_some_and(|unit| char::from_u32(unit).is_some_and(char::is_whitespace))
        {
            value.next_back();
        }
        [
            ("forward", Self::Direction(CumulativeScanDirection::Forward)),
            ("reverse", Self::Direction(CumulativeScanDirection::Reverse)),
            ("includenan", Self::Missing(CumulativeMissingMode::Include)),
            (
                "includemissing",
                Self::Missing(CumulativeMissingMode::Include),
            ),
            ("omitnan", Self::Missing(CumulativeMissingMode::Omit)),
            ("omitmissing", Self::Missing(CumulativeMissingMode::Omit)),
        ]
        .into_iter()
        .find_map(|(name, control)| {
            value
                .clone()
                .map(|unit| {
                    if (65..=90).contains(&unit) {
                        unit + 32
                    } else {
                        unit
                    }
                })
                .eq(name.chars().map(u32::from))
                .then_some(control)
        })
    }
    pub fn from_literal(value: &LiteralValue) -> Option<Self> {
        match value {
            LiteralValue::String(text)
            | LiteralValue::Character(text)
            | LiteralValue::Keyword(text) => Self::from_public_option(text),
            _ => None,
        }
    }
}

/// A dimension placeholder and a dimension can coexist in the leading
/// placeholder form. Unknowns keep all compatible signatures alive in inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanArgument {
    Empty,
    Dimension(usize),
    Option(CumulativeControl),
    Unknown,
    UnknownText,
    UnknownDimension,
}

impl ScanArgument {
    fn matches(self, name: &str) -> bool {
        match self {
            Self::Unknown => true,
            Self::UnknownText => matches!(name, "direction" | "nanflag"),
            Self::Empty => matches!(name, "placeholder" | "dim"),
            Self::Dimension(_) | Self::UnknownDimension => name == "dim",
            Self::Option(CumulativeControl::Direction(_)) => name == "direction",
            Self::Option(CumulativeControl::Missing(_)) => name == "nanflag",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CumulativeOptions {
    pub dimension: Option<usize>,
    pub direction: CumulativeScanDirection,
    pub missing: CumulativeMissingMode,
    pub explicit_missing: bool,
}

impl CumulativeKind {
    pub const fn default_missing(self) -> CumulativeMissingMode {
        match self {
            Self::Minimum | Self::Maximum => CumulativeMissingMode::Omit,
            Self::Sum | Self::Product => CumulativeMissingMode::Include,
        }
    }

    pub fn bind_scan(
        self,
        controls: &[ScanArgument],
        outputs: usize,
    ) -> Result<
        (
            &'static crate::BuiltinSignatureDescriptor,
            CumulativeOptions,
        ),
        &'static str,
    > {
        let descriptor = self.catalog_entry().descriptor;
        let mut options = CumulativeOptions {
            dimension: None,
            direction: CumulativeScanDirection::Forward,
            missing: self.default_missing(),
            explicit_missing: false,
        };
        let mut direction = false;
        for control in controls {
            match *control {
                ScanArgument::Dimension(n) => {
                    if n == 0 {
                        return Err("dimension must be positive");
                    }
                    if options.dimension.replace(n).is_some() {
                        return Err("dimension specified more than once");
                    }
                }
                ScanArgument::Option(CumulativeControl::Direction(d)) => {
                    if direction {
                        return Err("direction specified more than once");
                    }
                    direction = true;
                    options.direction = d;
                }
                ScanArgument::Option(CumulativeControl::Missing(m)) => {
                    if options.explicit_missing {
                        return Err("missing-value handling specified more than once");
                    }
                    options.explicit_missing = true;
                    options.missing = m;
                }
                _ => {}
            }
        }
        let signature = descriptor
            .signatures
            .iter()
            .find(|form| {
                form.inputs.len() == controls.len() + 1
                    && outputs <= form.outputs.len()
                    && controls
                        .iter()
                        .zip(&form.inputs[1..])
                        .all(|(control, param)| control.matches(param.name))
            })
            .ok_or("invalid cumulative scan controls or output count")?;
        Ok((signature, options))
    }
}

// Declare exact ordered forms once for the four scans. A leading [] may
// precede a separate dimension in the existing extended call syntax.
macro_rules! scan_signatures {
    ($signatures:ident, $prefix:literal, $input:ident, $output:ident, $kind:expr) => {
        const DIM: BuiltinParamDescriptor = BuiltinParamDescriptor {
            name: "dim", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required,
            default: Some("[]"), description: "Positive integer scalar dimension or [] for the first nonsingleton dimension.",
        };
        const PLACEHOLDER: BuiltinParamDescriptor = BuiltinParamDescriptor {
            name:"placeholder", ty:BuiltinParamType::Any, arity:BuiltinParamArity::Required,
            default:None,description:"Empty array preceding an explicit scan dimension.",
        };
        const DIRECTION: BuiltinParamDescriptor = BuiltinParamDescriptor {
            name:"direction", ty:BuiltinParamType::StringScalar, arity:BuiltinParamArity::Required,
            default:Some("\"forward\""), description:"Scan forward or in reverse.",
        };
        const NANFLAG: BuiltinParamDescriptor = BuiltinParamDescriptor {
            name:"nanflag", ty:BuiltinParamType::StringScalar, arity:BuiltinParamArity::Required,
            default:Some(match ($kind).default_missing() {
                crate::CumulativeMissingMode::Include => "\"includenan\"",
                crate::CumulativeMissingMode::Omit => "\"omitnan\"",
            }), description:"Include or omit missing values using includenan, includemissing, omitnan or omitmissing.",
        };
        pub(super) const $signatures: [BuiltinSignatureDescriptor;27]=[
            super::super::controls::scan_form!($prefix, $input, $output),
            super::super::controls::scan_form!($prefix, $input, $output, DIM => "dim"),
            super::super::controls::scan_form!($prefix, $input, $output, DIRECTION => "direction"),
            super::super::controls::scan_form!($prefix, $input, $output, NANFLAG => "nanflag"),
            super::super::controls::scan_form!($prefix, $input, $output, DIM => "dim", DIRECTION => "direction"),
            super::super::controls::scan_form!($prefix, $input, $output, DIM => "dim", NANFLAG => "nanflag"),
            super::super::controls::scan_form!($prefix, $input, $output, DIRECTION => "direction", DIM => "dim"),
            super::super::controls::scan_form!($prefix, $input, $output, DIRECTION => "direction", NANFLAG => "nanflag"),
            super::super::controls::scan_form!($prefix, $input, $output, NANFLAG => "nanflag", DIM => "dim"),
            super::super::controls::scan_form!($prefix, $input, $output, NANFLAG => "nanflag", DIRECTION => "direction"),
            super::super::controls::scan_form!($prefix, $input, $output, DIM => "dim", DIRECTION => "direction", NANFLAG => "nanflag"),
            super::super::controls::scan_form!($prefix, $input, $output, DIM => "dim", NANFLAG => "nanflag", DIRECTION => "direction"),
            super::super::controls::scan_form!($prefix, $input, $output, DIRECTION => "direction", DIM => "dim", NANFLAG => "nanflag"),
            super::super::controls::scan_form!($prefix, $input, $output, DIRECTION => "direction", NANFLAG => "nanflag", DIM => "dim"),
            super::super::controls::scan_form!($prefix, $input, $output, NANFLAG => "nanflag", DIM => "dim", DIRECTION => "direction"),
            super::super::controls::scan_form!($prefix, $input, $output, NANFLAG => "nanflag", DIRECTION => "direction", DIM => "dim"),
            super::super::controls::scan_form!($prefix, $input, $output, PLACEHOLDER => "[]", DIM => "dim"),
            super::super::controls::scan_form!($prefix, $input, $output, PLACEHOLDER => "[]", DIM => "dim", DIRECTION => "direction"),
            super::super::controls::scan_form!($prefix, $input, $output, PLACEHOLDER => "[]", DIM => "dim", NANFLAG => "nanflag"),
            super::super::controls::scan_form!($prefix, $input, $output, PLACEHOLDER => "[]", DIRECTION => "direction", DIM => "dim"),
            super::super::controls::scan_form!($prefix, $input, $output, PLACEHOLDER => "[]", NANFLAG => "nanflag", DIM => "dim"),
            super::super::controls::scan_form!($prefix, $input, $output, PLACEHOLDER => "[]", DIM => "dim", DIRECTION => "direction", NANFLAG => "nanflag"),
            super::super::controls::scan_form!($prefix, $input, $output, PLACEHOLDER => "[]", DIM => "dim", NANFLAG => "nanflag", DIRECTION => "direction"),
            super::super::controls::scan_form!($prefix, $input, $output, PLACEHOLDER => "[]", DIRECTION => "direction", DIM => "dim", NANFLAG => "nanflag"),
            super::super::controls::scan_form!($prefix, $input, $output, PLACEHOLDER => "[]", DIRECTION => "direction", NANFLAG => "nanflag", DIM => "dim"),
            super::super::controls::scan_form!($prefix, $input, $output, PLACEHOLDER => "[]", NANFLAG => "nanflag", DIM => "dim", DIRECTION => "direction"),
            super::super::controls::scan_form!($prefix, $input, $output, PLACEHOLDER => "[]", NANFLAG => "nanflag", DIRECTION => "direction", DIM => "dim"),
        ];
    };
}

macro_rules! scan_form {
    ($prefix:literal, $input:ident, $output:ident $(, $param:ident => $label:literal)*) => {
        BuiltinSignatureDescriptor {
            label:concat!($prefix,"(A" $(,", ",$label)*,")"),
            inputs:&[$input $(,$param)*],
            outputs:&$output,
        }
    };
}
pub(in crate::catalog) use {scan_form, scan_signatures};
