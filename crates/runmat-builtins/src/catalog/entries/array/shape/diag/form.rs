//! Select the operation from shape, independently of numeric storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiagForm {
    Construct {
        length: usize,
        rows: usize,
        columns: usize,
    },
    Extract {
        length: usize,
    },
    Column {
        length: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiagFormError {
    VectorInput,
    VectorControls,
    MatrixSize,
    Overflow,
}

impl DiagFormError {
    pub fn message(self) -> &'static str {
        match self {
            Self::VectorInput => "diag: 'vector' requires a vector input",
            Self::VectorControls => {
                "diag: 'vector' cannot be combined with offsets or size overrides"
            }
            Self::MatrixSize => "diag: size overrides require vector inputs",
            Self::Overflow => "diag: result dimensions exceed supported limits",
        }
    }
}

impl DiagForm {
    pub fn select(
        rows: usize,
        columns: usize,
        offset: isize,
        size: Option<(usize, usize)>,
        vector: bool,
    ) -> Result<Self, DiagFormError> {
        // A 1-by-0 or 0-by-1 vector has no entries, even with a nonzero offset.
        let length = match (rows, columns) {
            (1, n) | (n, 1) => n,
            _ if vector => return Err(DiagFormError::VectorInput),
            _ if size.is_some() => return Err(DiagFormError::MatrixSize),
            _ => {
                let shift = offset.unsigned_abs();
                let length = if offset >= 0 {
                    rows.min(columns.saturating_sub(shift))
                } else {
                    rows.saturating_sub(shift).min(columns)
                };
                return Ok(Self::Extract { length });
            }
        };
        if vector {
            if offset != 0 || size.is_some() {
                return Err(DiagFormError::VectorControls);
            }
            return Ok(Self::Column { length });
        }
        let (rows, columns) = match size {
            Some(dims) => dims,
            None => {
                let side = length
                    .checked_add(offset.unsigned_abs())
                    .ok_or(DiagFormError::Overflow)?;
                (side, side)
            }
        };
        rows.checked_mul(columns).ok_or(DiagFormError::Overflow)?;
        Ok(Self::Construct {
            length,
            rows,
            columns,
        })
    }

    pub fn dimensions(self) -> [usize; 2] {
        match self {
            Self::Construct { rows, columns, .. } => [rows, columns],
            Self::Extract { length } | Self::Column { length } => [length, 1],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiagTemplate {
    Like,
    Logical,
    Double,
    Integer(runmat_types::IntegerClass),
}

impl DiagTemplate {
    pub fn class(keyword: &str) -> Option<Self> {
        match keyword {
            "logical" => Some(Self::Logical),
            "double" => Some(Self::Double),
            _ => runmat_types::IntegerClass::from_class_name(keyword).map(Self::Integer),
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct DiagOptions {
    pub vector: bool,
    pub template: Option<DiagTemplate>,
}

impl DiagOptions {
    /// Returns true when the next argument is a prototype, even if it is text.
    pub fn take_keyword(&mut self, keyword: &str) -> Result<bool, &'static str> {
        if keyword == "vector" {
            if self.vector {
                return Err("diag: duplicate 'vector' option");
            }
            self.vector = true;
            return Ok(false);
        }
        let next = if keyword == "like" {
            DiagTemplate::Like
        } else {
            DiagTemplate::class(keyword).ok_or("diag: unrecognised option")?
        };
        match (self.template, next) {
            (None, _) => self.template = Some(next),
            (Some(DiagTemplate::Like), DiagTemplate::Like) => {
                return Err("diag: duplicate 'like' option")
            }
            (Some(DiagTemplate::Like), _) | (Some(_), DiagTemplate::Like) => {
                return Err("diag: cannot combine 'like' with class overrides")
            }
            _ => return Err("diag: duplicate output class"),
        }
        Ok(next == DiagTemplate::Like)
    }
}

/// Reject fractional offsets and the positive exclusive bound before casting.
pub fn diag_float_offset(value: f64) -> Result<isize, &'static str> {
    if !value.is_finite() {
        return Err("diag: diagonal offset must be finite");
    }
    if value.fract() != 0.0 {
        return Err("diag: diagonal offset must be an integer");
    }
    if value < isize::MIN as f64 || value >= -(isize::MIN as f64) {
        return Err("diag: diagonal offset is outside the supported range");
    }
    Ok(value as isize)
}
