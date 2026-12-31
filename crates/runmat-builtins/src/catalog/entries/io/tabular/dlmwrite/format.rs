pub const DLMWRITE_FORMAT_LIMIT: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DlmWriteSpecifier {
    Fixed,
    Exponent,
    General,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DlmWriteSign {
    None,
    Plus,
    Space,
}

#[derive(Clone, Copy, Debug)]
pub struct DlmWriteFormat {
    pub specifier: DlmWriteSpecifier,
    pub uppercase: bool,
    pub alternate: bool,
    pub sign: DlmWriteSign,
    pub left_adjust: bool,
    pub zero_pad: bool,
    pub width: Option<usize>,
    pub precision: Option<usize>,
}

impl DlmWriteFormat {
    pub fn parse(input: &str) -> Result<Self, String> {
        use std::iter::Peekable;
        use std::str::Chars;

        fn parse_number(
            chars: &mut Peekable<Chars<'_>>,
            label: &str,
        ) -> Result<Option<usize>, String> {
            let mut value: usize = 0;
            let mut saw_digit = false;
            while let Some(&ch) = chars.peek() {
                if ch.is_ascii_digit() {
                    saw_digit = true;
                    value = value
                        .checked_mul(10)
                        .and_then(|v| v.checked_add((ch as u8 - b'0') as usize))
                        .ok_or_else(|| {
                            format!("dlmwrite: {label} too large in precision format")
                        })?;
                    chars.next();
                } else {
                    break;
                }
            }
            if saw_digit && value > DLMWRITE_FORMAT_LIMIT {
                return Err(format!(
                    "dlmwrite: {label} exceeds maximum supported precision format size"
                ));
            }
            Ok(if saw_digit { Some(value) } else { None })
        }

        let mut chars = input.chars().peekable();
        match chars.next() {
            Some('%') => {}
            _ => {
                return Err("dlmwrite: precision format must start with '%'".to_owned());
            }
        }

        let mut left_adjust = false;
        let mut sign = DlmWriteSign::None;
        let mut zero_pad = false;
        let mut alternate = false;
        while let Some(&ch) = chars.peek() {
            match ch {
                '-' => {
                    left_adjust = true;
                    zero_pad = false;
                    chars.next();
                }
                '+' => {
                    sign = DlmWriteSign::Plus;
                    chars.next();
                }
                ' ' => {
                    if sign != DlmWriteSign::Plus {
                        sign = DlmWriteSign::Space;
                    }
                    chars.next();
                }
                '0' => {
                    if !left_adjust {
                        zero_pad = true;
                    }
                    chars.next();
                }
                '#' => {
                    alternate = true;
                    chars.next();
                }
                _ => break,
            }
        }

        let width = parse_number(&mut chars, "field width")?;
        let precision = if matches!(chars.peek(), Some('.')) {
            chars.next();
            parse_number(&mut chars, "precision")?.or(Some(0))
        } else {
            None
        };

        if matches!(chars.peek(), Some('l' | 'L' | 'h')) {
            return Err(
                "dlmwrite: length modifiers are not supported in precision formats".to_owned(),
            );
        }

        let spec_ch = chars
            .next()
            .ok_or_else(|| "dlmwrite: incomplete precision format".to_owned())?;
        if chars.next().is_some() {
            return Err("dlmwrite: unexpected trailing characters in precision format".to_owned());
        }

        let (specifier, uppercase) = match spec_ch {
            'f' => (DlmWriteSpecifier::Fixed, false),
            'F' => (DlmWriteSpecifier::Fixed, true),
            'e' => (DlmWriteSpecifier::Exponent, false),
            'E' => (DlmWriteSpecifier::Exponent, true),
            'g' => (DlmWriteSpecifier::General, false),
            'G' => (DlmWriteSpecifier::General, true),
            other => {
                return Err(format!(
                    "dlmwrite: unsupported precision format specifier '{other}'"
                ));
            }
        };

        Ok(Self {
            specifier,
            uppercase,
            alternate,
            sign,
            left_adjust,
            zero_pad: zero_pad && !left_adjust,
            width,
            precision,
        })
    }
}
