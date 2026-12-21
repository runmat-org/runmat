use crate::array::{should_expand_nd_display, write_nd_pages};
use crate::*;
use std::fmt::{self, Write};

mod context;
pub use context::{
    get_display_format, get_display_presentation, select_display_format_owner,
    select_optional_display_format_owner, set_display_format, set_display_spacing,
    DisplayFormatOwner, DisplayFormatSelectionGuard, DisplayPresentation, DisplaySpacing,
};

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum FormatMode {
    /// 4 decimal places, fixed or scientific (MATLAB default).
    #[default]
    Short,
    /// 15 decimal places, fixed or scientific.
    Long,
    /// Always scientific notation, 4 decimal places.
    ShortE,
    /// Always scientific notation, 14 decimal places.
    LongE,
    /// Compact: shorter of fixed/scientific, 5 significant digits.
    ShortG,
    /// Compact: shorter of fixed/scientific, 15 significant digits.
    LongG,
    /// Engineering notation with four fractional digits.
    ShortEng,
    /// Engineering notation with fifteen significant digits.
    LongEng,
    /// Fixed notation with two fractional digits.
    Bank,
    /// Show only a value's sign.
    Plus,
    /// Rational approximation (p/q).
    Rational,
    /// IEEE 754 hexadecimal representation.
    Hex,
}

/// Format a number using the selected session owner, or the bare-value fallback.
pub fn format_number(value: f64) -> String {
    let mut text = String::new();
    write_number(&mut text, value, get_display_format()).expect("writing to a String");
    text
}

/// Write the numeric display representation without allocating an intermediate string.
pub fn write_number(out: &mut dyn fmt::Write, value: f64, mode: FormatMode) -> fmt::Result {
    if mode == FormatMode::Plus && !value.is_nan() {
        return out.write_str(match value.partial_cmp(&0.0) {
            Some(std::cmp::Ordering::Greater) => "+",
            Some(std::cmp::Ordering::Less) => "-",
            _ => " ",
        });
    }
    if value.is_nan() {
        return out.write_str("NaN");
    }
    if value.is_infinite() {
        return out.write_str(if value.is_sign_negative() {
            "-Inf"
        } else {
            "Inf"
        });
    }
    if mode == FormatMode::Hex {
        return write!(out, "{:016x}", value.to_bits());
    }
    let v = if value == 0.0 { 0.0 } else { value };
    match mode {
        FormatMode::Short => write_fixed_or_scientific(out, v, 4, 4),
        FormatMode::Long => write_fixed_or_scientific(out, v, 15, 14),
        FormatMode::ShortE => write_scientific(out, v, 4),
        FormatMode::LongE => write_scientific(out, v, 14),
        FormatMode::ShortG => write_compact(out, v, 5),
        FormatMode::LongG => write_compact(out, v, 15),
        FormatMode::ShortEng => write_engineering(out, v, Some(4)),
        FormatMode::LongEng => write_engineering(out, v, None),
        FormatMode::Bank => write!(out, "{v:.2}"),
        FormatMode::Plus => unreachable!("sign display handled before numeric formatting"),
        FormatMode::Rational => write_rational(out, v),
        FormatMode::Hex => unreachable!("hex mode handled before zero normalization"),
    }
}

/// Write a single-precision value. The long styles show the digits a single
/// carries (format.html: "long" has 7 digits after the decimal point for
/// single, "longE" and "longG" likewise), and hex shows its 32 bits; the other
/// styles match double.
pub fn write_single_number(out: &mut dyn fmt::Write, value: f32, mode: FormatMode) -> fmt::Result {
    let v = f64::from(value);
    if !value.is_finite() || mode == FormatMode::Plus {
        return write_number(out, v, mode);
    }
    let v = if v == 0.0 { 0.0 } else { v };
    match mode {
        FormatMode::Hex => write!(out, "{:08x}", value.to_bits()),
        FormatMode::Long => write_fixed_or_scientific(out, v, 7, 7),
        FormatMode::LongE => write_scientific(out, v, 7),
        FormatMode::LongG => write_compact(out, v, 7),
        FormatMode::LongEng => write_engineering(out, v, Some(6)),
        other => write_number(out, v, other),
    }
}

// Used only for scientific notation or the compact fixed interval [1e-4, 1e6).
// The largest supported mantissa has 19 fractional digits; even with a sign,
// point, seven integer digits, and an exponent, the scratch fits on the stack.
struct NumberScratch {
    bytes: [u8; 40],
    len: usize,
}

impl NumberScratch {
    fn new() -> Self {
        Self {
            bytes: [0; 40],
            len: 0,
        }
    }

    fn as_str(&self) -> &str {
        std::str::from_utf8(&self.bytes[..self.len]).expect("whole UTF-8 writes")
    }

    fn clear(&mut self) {
        self.len = 0;
    }
}

impl fmt::Write for NumberScratch {
    fn write_str(&mut self, value: &str) -> fmt::Result {
        let end = self.len.checked_add(value.len()).ok_or(fmt::Error)?;
        self.bytes
            .get_mut(self.len..end)
            .ok_or(fmt::Error)?
            .copy_from_slice(value.as_bytes());
        self.len = end;
        Ok(())
    }
}

fn scientific_parts(text: &str) -> Result<(&str, i32), fmt::Error> {
    let (mantissa, exponent) = text.split_once('e').ok_or(fmt::Error)?;
    Ok((mantissa, exponent.parse().map_err(|_| fmt::Error)?))
}

fn write_exponent(out: &mut dyn fmt::Write, exponent: i32, width: usize) -> fmt::Result {
    let sign = if exponent < 0 { '-' } else { '+' };
    write!(out, "e{sign}{:0width$}", exponent.unsigned_abs())
}

fn write_scientific(out: &mut dyn fmt::Write, v: f64, decimals: usize) -> fmt::Result {
    let mut scratch = NumberScratch::new();
    write!(scratch, "{v:.decimals$e}")?;
    let (mantissa, exponent) = scientific_parts(scratch.as_str())?;
    out.write_str(mantissa)?;
    write_exponent(out, exponent, 2)
}

fn write_engineering(
    out: &mut dyn fmt::Write,
    value: f64,
    fractional_digits: Option<usize>,
) -> fmt::Result {
    // Place the decimal point using the digits from the scientific formatter.
    // Scaling the float itself could underflow for the smallest subnormals.
    let magnitude = value.abs();
    let mut scratch = NumberScratch::new();
    write!(scratch, "{magnitude:e}")?;
    let (_, exponent) = scientific_parts(scratch.as_str())?;
    let decimals = fractional_digits.map_or(14, |count| count + exponent.rem_euclid(3) as usize);
    scratch.clear();
    write!(scratch, "{magnitude:.decimals$e}")?;
    let (mantissa, exponent) = scientific_parts(scratch.as_str())?;
    let leading_digits = exponent.rem_euclid(3) as usize + 1;
    let exponent = exponent.div_euclid(3) * 3;
    let decimals = fractional_digits.unwrap_or(15 - leading_digits);
    let mut digits = mantissa.chars().filter(|digit| *digit != '.');
    if value.is_sign_negative() {
        out.write_char('-')?;
    }
    for _ in 0..leading_digits {
        out.write_char(digits.next().unwrap_or('0'))?;
    }
    out.write_char('.')?;
    for _ in 0..decimals {
        out.write_char(digits.next().unwrap_or('0'))?;
    }
    write_exponent(out, exponent, 3)
}

fn write_fixed_or_scientific(
    out: &mut dyn fmt::Write,
    v: f64,
    fixed: usize,
    scientific: usize,
) -> fmt::Result {
    let abs = v.abs();
    if abs == 0.0 {
        return out.write_str("0");
    }
    if v.fract() == 0.0 && abs < 1e15 {
        return write!(out, "{}", v as i64);
    }
    let lower = if fixed == 4 { 0.01 } else { 0.001 };
    if (lower..10000.0).contains(&abs) {
        write!(out, "{v:.fixed$}")
    } else {
        write_scientific(out, v, scientific)
    }
}

fn trim_decimal(s: &str) -> &str {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        s
    }
}

fn write_compact(out: &mut dyn fmt::Write, v: f64, sig_digits: usize) -> fmt::Result {
    let abs = v.abs();
    if abs == 0.0 {
        return out.write_str("0");
    }
    let mut scratch = NumberScratch::new();
    if !(1e-4..1e6).contains(&abs) {
        let dec = sig_digits - 1;
        write!(scratch, "{v:.dec$e}")?;
        let (mantissa, exponent) = scientific_parts(scratch.as_str())?;
        out.write_str(trim_decimal(mantissa))?;
        return write_exponent(out, exponent, 2);
    }
    let exp10 = abs.log10().floor() as i32;
    let decimals = ((sig_digits as i32 - 1 - exp10).max(0)) as usize;
    let pow = 10f64.powi(decimals as i32);
    let rounded = (v * pow).round() / pow;
    write!(scratch, "{rounded:.decimals$}")?;
    let text = trim_decimal(scratch.as_str());
    out.write_str(if text.is_empty() || text == "-0" {
        "0"
    } else {
        text
    })
}

fn write_rational(out: &mut dyn fmt::Write, v: f64) -> fmt::Result {
    if v == 0.0 {
        return out.write_str("0");
    }
    let negative = v < 0.0;
    let abs = v.abs();
    if v.fract() == 0.0 && abs < 1e15 {
        return write!(out, "{}", v as i64);
    }
    // Continued fraction convergents; stop at the first one within MATLAB's
    // 5e-7 relative tolerance (matches `format rational` behaviour for pi → 355/113).
    let tol = 5e-7 * abs;
    let max_d = 1_000_000i64;
    let mut n0: i64 = 1;
    let mut n1: i64 = abs.floor() as i64;
    let mut d0: i64 = 0;
    let mut d1: i64 = 1;
    let mut a = abs;
    let mut best_n = n1;
    let mut best_d = d1;
    for _ in 0..50 {
        if (abs - best_n as f64 / best_d as f64).abs() <= tol {
            break;
        }
        let f = a.fract();
        if f < 1e-10 {
            break;
        }
        a = 1.0 / f;
        let q = a.floor() as i64;
        let Some(n2) = q.checked_mul(n1).and_then(|v| v.checked_add(n0)) else {
            break;
        };
        let Some(d2) = q.checked_mul(d1).and_then(|v| v.checked_add(d0)) else {
            break;
        };
        if d2 > max_d {
            break;
        }
        best_n = n2;
        best_d = d2;
        n0 = n1;
        n1 = n2;
        d0 = d1;
        d1 = d2;
    }
    let sign = if negative { "-" } else { "" };
    if best_d == 1 {
        write!(out, "{sign}{best_n}")
    } else {
        write!(out, "{sign}{best_n}/{best_d}")
    }
}

/// Write both components with one selected presentation and no intermediate text.
pub fn write_complex_number(
    out: &mut dyn fmt::Write,
    real: f64,
    imaginary: f64,
    mode: FormatMode,
) -> fmt::Result {
    if imaginary == 0.0 {
        return write_number(out, real, mode);
    }
    if real == 0.0 {
        write_number(out, imaginary, mode)?;
    } else {
        write_number(out, real, mode)?;
        out.write_char(if imaginary < 0.0 { '-' } else { '+' })?;
        write_number(
            out,
            if imaginary < 0.0 {
                imaginary.abs()
            } else {
                imaginary
            },
            mode,
        )?;
    }
    out.write_char('i')
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Int(i) => i.write_decimal(f),
            Value::Num(n) => write_number(f, *n, get_display_format()),
            Value::Complex(re, im) => write_complex_number(f, *re, *im, get_display_format()),
            Value::Bool(b) => write!(f, "{}", if *b { 1 } else { 0 }),
            Value::LogicalArray(la) => write!(f, "{la}"),
            // A string scalar displays with double quotes, as in MATLAB.
            Value::String(element) => crate::array::format::write_string_element(f, element),
            Value::StringArray(sa) => write!(f, "{sa}"),
            Value::CharArray(ca) => write!(f, "{ca}"),
            Value::Tensor(m) => write!(f, "{m}"),
            Value::SparseTensor(m) => write!(f, "{m}"),
            Value::ComplexTensor(m) => write!(f, "{m}"),
            Value::Symbolic(expr) => write!(f, "{expr}"),
            Value::SymbolicArray(array) => write!(f, "{array}"),
            Value::Cell(ca) => ca.fmt(f),

            Value::GpuTensor(h) => write!(
                f,
                "GpuTensor(shape={:?}, device={}, buffer={})",
                h.shape(),
                h.device_id(),
                h.buffer_id()
            ),
            Value::Object(obj) => {
                write!(f, "{}(props={})", obj.class_name(), obj.properties().len())
            }
            Value::ObjectArray(array) => write!(f, "{array}"),
            Value::HandleObject(h) => {
                write!(
                    f,
                    "<handle {} @0x{:x} valid={}>",
                    h.class_name,
                    h.target.addr(),
                    h.valid
                )
            }
            Value::Listener(l) => {
                write!(
                    f,
                    "<listener id={} {}@0x{:x} '{}' enabled={} valid={}>",
                    l.id,
                    l.class_name(),
                    l.target.addr(),
                    l.event_name,
                    l.enabled,
                    l.valid
                )
            }
            Value::Struct(st) => {
                write!(f, "struct {{")?;
                for (i, (key, val)) in st.fields.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}: {}", key, val)?;
                }
                write!(f, "}}")
            }
            Value::StructArray(array) => array.fmt(f),
            Value::OutputList(values) => {
                write!(f, "[")?;
                for (i, value) in values.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", value)?;
                }
                write!(f, "]")
            }
            Value::FunctionHandle(name)
            | Value::ExternalFunctionHandle(name)
            | Value::MethodFunctionHandle(name) => {
                write!(f, "@{name}")
            }
            Value::BoundFunctionHandle(handle) => write!(f, "@{}", handle.name),
            Value::ScopedFunctionHandle(_) => write!(f, "@<invocation-scoped callable>"),
            Value::Closure(c) => match c.source_text() {
                Some(text) => write!(f, "{text}"),
                None => write!(
                    f,
                    "<closure {} captures={}>",
                    c.function_name,
                    c.captures.len()
                ),
            },
            Value::ClassRef(name) => write!(f, "<class {name}>"),
            Value::MException(e) => write!(
                f,
                "MException(identifier='{}', message='{}')",
                e.identifier, e.message
            ),
            Value::Future(handle) => write!(f, "<future {}>", handle.id),
            Value::Task(handle) => write!(f, "<task {}>", handle.id),
            Value::Pool(handle) => write!(f, "<pool {}>", handle.handle.id),
            Value::Job(handle) => write!(f, "<job {}>", handle.id),
            Value::Distributed(handle) => write!(f, "<distributed {}>", handle.id),
            Value::Composite(handle) => write!(f, "<composite {}>", handle.id),
            Value::Foreign(reference) => write!(
                f,
                "<foreign {}:{}@{}>",
                reference.type_identity.family, reference.type_identity.name, reference.generation
            ),
        }
    }
}

impl fmt::Display for ComplexTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mode = get_display_format();
        match self.shape().len() {
            0 | 1 => {
                write!(f, "[")?;
                for i in 0..self.len() {
                    if i > 0 {
                        write!(f, " ")?;
                    }
                    self.write_element(f, i, mode)?;
                }
                write!(f, "]")
            }
            2 => {
                let rows = self.rows();
                let cols = self.cols();
                write!(f, "[")?;
                for r in 0..rows {
                    for c in 0..cols {
                        if c > 0 {
                            write!(f, " ")?;
                        }
                        self.write_element(f, r + c * rows, mode)?;
                    }
                    if r + 1 < rows {
                        write!(f, "; ")?;
                    }
                }
                write!(f, "]")
            }
            _ => {
                if should_expand_nd_display(self.shape()) {
                    write_nd_pages(f, self.shape(), |f, idx| self.write_element(f, idx, mode))
                } else {
                    write!(f, "ComplexTensor(shape={:?})", self.shape())
                }
            }
        }
    }
}

#[cfg(test)]
mod display_tests {
    use super::{
        format_number, set_display_format, write_number, ComplexTensor, FormatMode,
        IntegerComplexStorage, IntegerStorage, LogicalArray, Tensor,
    };

    #[test]
    fn fmt_rational_large_value_with_tiny_fract_does_not_overflow() {
        // abs ~1e15 with a small fractional part: q*n1 would overflow i64 without
        // checked arithmetic.
        let result = std::panic::catch_unwind(|| {
            write_number(
                &mut String::new(),
                1_000_000_000_000_000.000_1,
                FormatMode::Rational,
            )
        });
        assert!(
            matches!(result, Ok(Ok(()))),
            "fmt_rational panicked on large value with tiny fract"
        );

        // Negative counterpart.
        let result = std::panic::catch_unwind(|| {
            write_number(
                &mut String::new(),
                -1_000_000_000_000_000.000_1,
                FormatMode::Rational,
            )
        });
        assert!(
            matches!(result, Ok(Ok(()))),
            "fmt_rational panicked on negative large value with tiny fract"
        );
    }

    #[test]
    fn tensor_nd_display_uses_page_headers() {
        let tensor = Tensor::new(
            vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            vec![2, 3, 2],
        )
        .expect("tensor");
        let rendered = tensor.to_string();
        assert!(rendered.contains("(:,:,1) ="));
        assert!(rendered.contains("(:,:,2) ="));
        assert!(rendered.contains("  1  0  0"));
    }

    #[test]
    fn dense_integer_tensor_display_uses_exact_storage_values() {
        let vector = Tensor::new_integer(
            IntegerStorage::U64(vec![u64::MAX, 9_007_199_254_740_993]),
            vec![2],
        )
        .expect("uint64 vector");
        assert_eq!(
            vector.to_string(),
            "[18446744073709551615 9007199254740993]"
        );

        let matrix = Tensor::new_integer(
            IntegerStorage::I64(vec![i64::MIN, -1, 1, i64::MAX]),
            vec![2, 2],
        )
        .expect("int64 matrix");
        let rendered = matrix.to_string();
        assert!(rendered.contains("-9223372036854775808"));
        assert!(rendered.contains("9223372036854775807"));
    }

    #[test]
    fn dense_integer_nd_display_uses_exact_storage_values() {
        let tensor = Tensor::new_integer(
            IntegerStorage::U64(vec![u64::MAX, 9_007_199_254_740_993, 7, 8]),
            vec![1, 1, 2, 2],
        )
        .expect("uint64 nd tensor");
        assert_eq!(
            tensor.to_string(),
            "(:,:,1,1) =\n  18446744073709551615\n\n(:,:,2,1) =\n  9007199254740993\n\n(:,:,1,2) =\n  7\n\n(:,:,2,2) =\n  8"
        );
    }

    #[test]
    fn tensor_nd_display_falls_back_for_large_arrays() {
        let tensor = Tensor::new(vec![0.0; 4097], vec![1, 1, 4097]).expect("tensor");
        assert_eq!(tensor.to_string(), "Tensor(shape=[1, 1, 4097])");
    }

    #[test]
    fn logical_nd_display_uses_headers_and_fallback_summary() {
        let logical =
            LogicalArray::new(vec![1, 0, 0, 1, 1, 0, 0, 1], vec![2, 2, 2]).expect("logical");
        let rendered = logical.to_string();
        assert!(rendered.contains("(:,:,1) ="));
        assert!(rendered.contains("(:,:,2) ="));

        let large = LogicalArray::new(vec![1; 4097], vec![1, 1, 4097]).expect("large logical");
        assert_eq!(large.to_string(), "1x1x4097 logical array");
    }

    #[test]
    fn complex_nd_display_uses_page_headers() {
        let complex = ComplexTensor::new(
            vec![(1.0, 0.0), (0.0, 1.0), (0.0, 0.0), (1.0, 0.0)],
            vec![2, 1, 2],
        )
        .expect("complex");
        let rendered = complex.to_string();
        assert!(rendered.contains("(:,:,1) ="));
        assert!(rendered.contains("(:,:,2) ="));
    }

    #[test]
    fn typed_complex_integer_display_uses_exact_components() {
        let storage = IntegerComplexStorage::new(
            IntegerStorage::U64(vec![u64::MAX, 1_u64 << 63]),
            IntegerStorage::U64(vec![7, 0]),
        )
        .expect("matching components");
        let tensor = ComplexTensor::new_integer(storage, vec![1, 2]).expect("typed complex");
        assert_eq!(
            tensor.to_string(),
            format!("[{}+7i {}]", u64::MAX, 1_u64 << 63)
        );

        let negative_imaginary = IntegerComplexStorage::new(
            IntegerStorage::I64(vec![1]),
            IntegerStorage::I64(vec![i64::MIN]),
        )
        .expect("matching components");
        let tensor =
            ComplexTensor::new_integer(negative_imaginary, vec![1, 1]).expect("typed complex");
        assert_eq!(
            tensor.to_string(),
            format!("[1-{}i]", i64::MIN.unsigned_abs())
        );
    }

    #[test]
    fn character_and_nested_cell_display_preserve_utf16_row_fallback() {
        use crate::{CellArray, CharArray, Utf16CodeUnit, Value};

        let array = CharArray::from_code_units(
            [0xd83d, 0xde42, b'!' as u16, 0xd83d, 0xde42, 0xd800]
                .map(Utf16CodeUnit::from_raw)
                .to_vec(),
            2,
            3,
        )
        .unwrap();
        assert_eq!(array.to_string(), "\n  🙂!\n  \\uD83D\\uDE42\\uD800");
        let cell = CellArray::new(vec![Value::CharArray(array)], 1, 1).unwrap();
        assert_eq!(
            cell.to_string(),
            "1x1 cell array\n  {\n  🙂!\n  \\uD83D\\uDE42\\uD800}"
        );
    }

    #[test]
    fn format_hex_preserves_negative_zero_sign_bit() {
        set_display_format(FormatMode::Hex);
        assert_eq!(format_number(-0.0), "8000000000000000");
        assert_eq!(format_number(0.0), "0000000000000000");
        set_display_format(FormatMode::Short);
    }

    #[test]
    fn numeric_modes_handle_engineering_carry_subnormals_and_signed_zero() {
        let owner = super::DisplayFormatOwner::new(FormatMode::ShortEng);
        let _scope = super::select_display_format_owner(&owner);
        assert_eq!(format_number(12_345.0), "12.3450e+003");
        assert_eq!(format_number(999.99996), "1.0000e+003");
        assert_eq!(format_number(-0.0012), "-1.2000e-003");
        assert_eq!(format_number(f64::from_bits(1)), "4.9407e-324");
        owner.set(FormatMode::LongEng);
        assert_eq!(format_number(12_345.0), "12.3450000000000e+003");
        owner.set(FormatMode::Short);
        assert_eq!(format_number(0.001), "1.0000e-03");
        assert_eq!(format_number(0.01), "0.0100");
        owner.set(FormatMode::Bank);
        assert_eq!(format_number(-3.125), "-3.12");
        assert_eq!(format_number(-0.0), "0.00");
        owner.set(FormatMode::Plus);
        assert_eq!(format_number(f64::INFINITY), "+");
        assert_eq!(format_number(-7.0), "-");
        assert_eq!(format_number(-0.0), " ");
    }
}
