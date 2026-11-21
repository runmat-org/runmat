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

fn column_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = Vec::with_capacity(shape.len());
    let mut stride = 1usize;
    for &dim in shape {
        strides.push(stride);
        stride = stride.saturating_mul(dim);
    }
    strides
}

fn decode_page_coords(mut page_index: usize, page_shape: &[usize]) -> Vec<usize> {
    let mut coords = Vec::with_capacity(page_shape.len());
    for &dim in page_shape {
        if dim == 0 {
            coords.push(0);
        } else {
            coords.push(page_index % dim);
            page_index /= dim;
        }
    }
    coords
}

pub(crate) fn write_nd_pages(
    f: &mut fmt::Formatter<'_>,
    shape: &[usize],
    mut write_element: impl FnMut(&mut fmt::Formatter<'_>, usize) -> fmt::Result,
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
    let strides = column_major_strides(shape);
    for page_index in 0..page_count {
        if page_index > 0 {
            write!(f, "\n\n")?;
        }
        let coords = decode_page_coords(page_index, &shape[2..]);
        write!(f, "(:, :")?;
        for &coord in &coords {
            write!(f, ", {}", coord + 1)?;
        }
        write!(f, ") =")?;

        let mut page_base = 0usize;
        for (offset, &coord) in coords.iter().enumerate() {
            page_base += coord * strides[offset + 2];
        }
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
        let format_element = |idx: usize| {
            let value = self
                .numeric_value_at(idx)
                .expect("display index is within tensor storage");
            match value.into_int_value() {
                Some(value) => value.decimal_string(),
                None => format_number(value.materialize_f64()),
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
                    write!(f, "{}", format_element(i))?;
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
                        write!(f, "{}", format_element(r + c * rows))?;
                    }
                }
                Ok(())
            }
            _ => {
                if should_expand_nd_display(self.shape()) {
                    write_nd_pages(f, self.shape(), |f, idx| {
                        write!(f, "{}", format_element(idx))
                    })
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
            let v = &self.data[0];
            return match v {
                StringElement::Missing => write!(f, "<missing>"),
                StringElement::Text(text) => {
                    let escaped = text.as_str().replace('"', "\\\"");
                    write!(f, "\"{escaped}\"")
                }
            };
        }
        if self.shape.len() > 2 {
            let dims: Vec<String> = self.shape.iter().map(|d| d.to_string()).collect();
            return write!(f, "{} string array", dims.join("x"));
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
                let v = &self.data[r + c * rows];
                match v {
                    StringElement::Missing => write!(f, "<missing>")?,
                    StringElement::Text(text) => {
                        let escaped = text.as_str().replace('"', "\\\"");
                        write!(f, "\"{escaped}\"")?;
                    }
                }
            }
        }
        Ok(())
    }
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
                    let dims: Vec<String> = self.shape.iter().map(|d| d.to_string()).collect();
                    write!(f, "{} logical array", dims.join("x"))
                }
            }
        }
    }
}

impl fmt::Display for CharArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.shape.len() > 2 {
            let dims: Vec<String> = self.shape.iter().map(|d| d.to_string()).collect();
            return write!(f, "{} char array", dims.join("x"));
        }
        for r in 0..self.rows {
            writeln!(f)?;
            write!(f, "  ")?; // Indent
            let row = &self.data()[r * self.cols..(r + 1) * self.cols];
            match String::from_utf16(&row.iter().map(|unit| unit.raw()).collect::<Vec<_>>()) {
                Ok(text) => write!(f, "{text}")?,
                Err(_) => {
                    for unit in row {
                        if unit.is_surrogate() {
                            write!(f, "\\u{:04X}", unit.raw())?;
                        } else if let Some(value) = char::from_u32(unit.raw() as u32) {
                            write!(f, "{value}")?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

// From implementations for Value
