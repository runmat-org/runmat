/// Zero-based bounds. An omitted final row or column extends to the file boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DelimitedRange {
    pub start_row: usize,
    pub start_col: usize,
    pub end_row: Option<usize>,
    pub end_col: Option<usize>,
}
impl DelimitedRange {
    pub fn parse(text: &str) -> Result<Self, &'static str> {
        let text = text.trim();
        if text.is_empty() {
            return Err("Range string cannot be empty");
        }
        let pair = text.split_once("..").or_else(|| text.split_once(':'));
        let (first, last) = pair.map_or((text, None), |(a, b)| (a, Some(b)));
        let (row, start_col) = cell(first)?;
        let (end_row, end_col) = match last {
            Some(s) => {
                let (row, col) = cell(s)?;
                (row, Some(col))
            }
            None => (None, None),
        };
        Ok(Self {
            start_row: row.unwrap_or(0),
            start_col,
            end_row,
            end_col,
        })
    }

    pub fn ordered(self) -> Result<Self, &'static str> {
        if self.end_row.is_some_and(|r| r < self.start_row)
            || self.end_col.is_some_and(|c| c < self.start_col)
        {
            return Err("Range must satisfy R1 <= R2 and C1 <= C2");
        }
        Ok(self)
    }
}

fn cell(token: &str) -> Result<(Option<usize>, usize), &'static str> {
    let token = token.trim();
    let token = token.strip_prefix('$').unwrap_or(token);
    let mut column = 0usize;
    let mut count = 0;
    for b in token.bytes().take_while(u8::is_ascii_alphabetic) {
        column = column
            .checked_mul(26)
            .and_then(|n| n.checked_add(usize::from(b.to_ascii_uppercase() - b'A' + 1)))
            .ok_or("Range column index overflowed")?;
        count += 1;
    }
    let col = column.checked_sub(1).ok_or("Range must specify a column")?;
    let row = &token[count..];
    if row.is_empty() {
        return Ok((None, col));
    }
    let digits = row.strip_prefix('$').unwrap_or(row);
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err("invalid Range component");
    }
    let n = digits
        .parse::<usize>()
        .map_err(|_| "invalid row index in Range")?;
    Ok((
        Some(n.checked_sub(1).ok_or("Range rows must be >= 1")?),
        col,
    ))
}

#[cfg(test)]
#[test]
fn csvread_and_dlmread_a1_ranges_keep_order_and_reject_scrambled_coordinates() {
    let bounds = DelimitedRange::parse("$a$2..AA10").unwrap();
    assert_eq!(
        bounds,
        DelimitedRange {
            start_row: 1,
            start_col: 0,
            end_row: Some(9),
            end_col: Some(26)
        }
    );
    assert!(DelimitedRange::parse("B2:A1").unwrap().ordered().is_err());
    for bad in [
        "1A",
        "A1B2",
        "A0",
        "$A$",
        "A1..B3..C4",
        "A1:",
        "A1..1",
        "A1..B+2",
    ] {
        assert!(DelimitedRange::parse(bad).is_err(), "{bad}");
    }
}
