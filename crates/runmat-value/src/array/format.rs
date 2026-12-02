use super::*;

pub(crate) fn write_integer_complex_value(
    out: &mut dyn std::fmt::Write,
    real: &IntValue,
    imaginary: &IntValue,
) -> std::fmt::Result {
    // Every signed and unsigned integer storage class is exact in i128.
    let (real, imaginary) = (real.to_i128(), imaginary.to_i128());
    match (real, imaginary) {
        (real, 0) => write!(out, "{real}"),
        (0, imaginary) => write!(out, "{imaginary}i"),
        (real, imaginary) if imaginary < 0 => write!(out, "{real}{imaginary}i"),
        (real, imaginary) => write!(out, "{real}+{imaginary}i"),
    }
}

const MAX_ND_DISPLAY_ELEMENTS: usize = 4096;

pub(crate) fn should_expand_nd_display(shape: &[usize]) -> bool {
    shape.len() > 2
        && matches!(
            total_len(shape),
            Some(total) if total > 0 && total <= MAX_ND_DISPLAY_ELEMENTS
        )
}

pub(crate) fn write_dimensions(f: &mut dyn fmt::Write, shape: &[usize]) -> fmt::Result {
    for (axis, dimension) in shape.iter().enumerate() {
        if axis > 0 {
            f.write_char('x')?;
        }
        write!(f, "{dimension}")?;
    }
    Ok(())
}

pub(crate) fn write_nd_pages(
    f: &mut dyn fmt::Write,
    shape: &[usize],
    mut write_element: impl FnMut(&mut dyn fmt::Write, usize) -> fmt::Result,
) -> fmt::Result {
    if shape.len() <= 2 {
        return Ok(());
    }
    let rows = shape[0];
    let cols = shape[1];
    if rows == 0 || cols == 0 {
        return write!(f, "[]");
    }
    let Some(page_count) = total_len(&shape[2..]) else {
        return write!(f, "Tensor(shape={shape:?})");
    };
    if page_count == 0 {
        return write!(f, "[]");
    }
    let page_len = rows.checked_mul(cols).ok_or(fmt::Error)?;
    for page_index in 0..page_count {
        if page_index > 0 {
            write!(f, "\n\n")?;
        }
        let mut coordinates = page_index;
        write!(f, "(:,:")?;
        for &extent in &shape[2..] {
            write!(f, ",{}", coordinates % extent + 1)?;
            coordinates /= extent;
        }
        write!(f, ") =")?;

        let page_base = page_index.checked_mul(page_len).ok_or(fmt::Error)?;
        for r in 0..rows {
            writeln!(f)?;
            write!(f, "  ")?;
            for c in 0..cols {
                if c > 0 {
                    write!(f, "  ")?;
                }
                let linear = page_base + r + c * rows;
                write_element(f, linear)?;
            }
        }
    }
    Ok(())
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mode = get_display_format();
        let write_element = |f: &mut dyn fmt::Write, idx| {
            let value = self.numeric_value_at(idx).ok_or(fmt::Error)?;
            match value.into_int_value() {
                Some(value) => value.write_decimal(f),
                None => crate::write_number(f, value.materialize_f64(), mode),
            }
        };

        match self.shape().len() {
            0 | 1 => {
                // Treat as row vector for display
                write!(f, "[")?;
                for i in 0..self.len() {
                    if i > 0 {
                        write!(f, " ")?;
                    }
                    write_element(f, i)?;
                }
                write!(f, "]")
            }
            2 => {
                let rows = self.rows();
                let cols = self.cols();
                // Display as matrix
                for r in 0..rows {
                    writeln!(f)?;
                    write!(f, "  ")?; // Indent
                    for c in 0..cols {
                        if c > 0 {
                            write!(f, "  ")?;
                        }
                        write_element(f, r + c * rows)?;
                    }
                }
                Ok(())
            }
            _ => {
                if should_expand_nd_display(self.shape()) {
                    write_nd_pages(f, self.shape(), write_element)
                } else {
                    write!(f, "Tensor(shape={:?})", self.shape())
                }
            }
        }
    }
}

impl fmt::Display for SymbolicArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.shape.len() {
            0 | 1 => {
                write!(f, "[")?;
                for (i, expr) in self.data.iter().enumerate() {
                    if i > 0 {
                        write!(f, " ")?;
                    }
                    write!(f, "{expr}")?;
                }
                write!(f, "]")
            }
            2 => {
                let rows = self.rows();
                let cols = self.cols();
                for r in 0..rows {
                    writeln!(f)?;
                    write!(f, "  ")?;
                    for c in 0..cols {
                        if c > 0 {
                            write!(f, "  ")?;
                        }
                        write!(f, "{}", self.data[r + c * rows])?;
                    }
                }
                Ok(())
            }
            _ => {
                if should_expand_nd_display(&self.shape) {
                    write_nd_pages(f, &self.shape, |f, idx| write!(f, "{}", self.data[idx]))
                } else {
                    write!(f, "SymbolicArray(shape={:?})", self.shape)
                }
            }
        }
    }
}

impl fmt::Display for StringArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (rows, cols) = match self.shape.len() {
            0 => (0, 0),
            1 => (1, self.shape[0]),
            _ => (self.shape[0], self.shape[1]),
        };
        let count = self.data.len();
        if count == 1 && rows == 1 && cols == 1 {
            return write_string_element(f, &self.data[0]);
        }
        if self.shape.len() > 2 {
            write_dimensions(f, &self.shape)?;
            return f.write_str(" string array");
        }
        write!(f, "{rows}x{cols} string array")?;
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        for r in 0..rows {
            writeln!(f)?;
            write!(f, "  ")?;
            for c in 0..cols {
                if c > 0 {
                    write!(f, "  ")?;
                }
                write_string_element(f, &self.data[r + c * rows])?;
            }
        }
        Ok(())
    }
}

pub(crate) fn write_string_element(f: &mut dyn fmt::Write, value: &StringElement) -> fmt::Result {
    let Some(text) = value.as_str() else {
        return f.write_str("<missing>");
    };
    f.write_char('"')?;
    for (index, part) in text.split('"').enumerate() {
        if index > 0 {
            f.write_str("\\\"")?;
        }
        f.write_str(part)?;
    }
    f.write_char('"')
}

impl fmt::Display for LogicalArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.data.len() == 1 {
            return write!(f, "{}", if self.data[0] != 0 { 1 } else { 0 });
        }
        match self.shape.len() {
            0 => write!(f, "[]"),
            1 => {
                write!(f, "[")?;
                for (i, v) in self.data.iter().enumerate() {
                    if i > 0 {
                        write!(f, " ")?;
                    }
                    write!(f, "{}", if *v != 0 { 1 } else { 0 })?;
                }
                write!(f, "]")
            }
            2 => {
                let rows = self.shape[0];
                let cols = self.shape[1];
                // Display as matrix
                for r in 0..rows {
                    writeln!(f)?;
                    write!(f, "  ")?; // Indent
                    for c in 0..cols {
                        if c > 0 {
                            write!(f, "  ")?;
                        }
                        let idx = r + c * rows;
                        write!(f, "{}", if self.data[idx] != 0 { 1 } else { 0 })?;
                    }
                }
                Ok(())
            }
            _ => {
                if should_expand_nd_display(&self.shape) {
                    write_nd_pages(f, &self.shape, |f, idx| {
                        write!(f, "{}", if self.data[idx] != 0 { 1 } else { 0 })
                    })
                } else {
                    write_dimensions(f, &self.shape)?;
                    f.write_str(" logical array")
                }
            }
        }
    }
}

impl fmt::Display for CharArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.shape.len() > 2 {
            write_dimensions(f, &self.shape)?;
            return f.write_str(" char array");
        }
        for r in 0..self.rows {
            writeln!(f)?;
            write!(f, "  ")?; // Indent
            let row = &self.data()[r * self.cols..(r + 1) * self.cols];
            let decoded = || char::decode_utf16(row.iter().map(|unit| unit.raw()));
            if decoded().all(|unit| unit.is_ok()) {
                for character in decoded() {
                    write!(f, "{}", character.map_err(|_| fmt::Error)?)?;
                }
            } else {
                // Ordinary Value display escapes every surrogate in an
                // invalid row, including valid pairs earlier in that row.
                for unit in row {
                    if unit.is_surrogate() {
                        write!(f, "\\u{:04X}", unit.raw())?;
                    } else if let Some(value) = char::from_u32(unit.raw() as u32) {
                        write!(f, "{value}")?;
                    }
                }
            }
        }
        Ok(())
    }
}

// From implementations for Value
