//! Bounded reader for the protobuf TextFormat used by Caffe deploy files.
use std::borrow::Cow;

pub(super) const MAX_BYTES: usize = 8 * 1024 * 1024;
const MAX_TOKENS: usize = 262_144;
const MAX_DEPTH: usize = 16;
const MAX_LIST: usize = 4_096;
const MAX_STRING_BYTES: usize = 4_096;
const MAX_ATOM_BYTES: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ErrorKind {
    Invalid,
    Unsupported,
    Limit,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Error {
    pub kind: ErrorKind,
    pub at: usize,
    pub detail: &'static str,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Caffe prototxt byte {}: {}", self.at + 1, self.detail)
    }
}

impl std::error::Error for Error {}

pub(super) type Result<T> = std::result::Result<T, Error>;

pub(super) fn error(at: usize, detail: &'static str) -> Error {
    Error {
        at,
        detail,
        kind: ErrorKind::Invalid,
    }
}

pub(super) fn unsupported(at: usize, detail: &'static str) -> Error {
    Error {
        at,
        detail,
        kind: ErrorKind::Unsupported,
    }
}

pub(super) fn limit(at: usize, detail: &'static str) -> Error {
    Error {
        at,
        detail,
        kind: ErrorKind::Limit,
    }
}

#[derive(Debug)]
pub(super) struct Field<'a> {
    pub name: &'a str,
    pub at: usize,
    pub value: FieldValue<'a>,
}

#[derive(Debug)]
pub(super) enum FieldValue<'a> {
    Message(Message<'a>),
    List(Vec<FieldValue<'a>>),
    Atom(&'a str),
    Text(Cow<'a, str>),
}

#[derive(Debug)]
pub(super) struct Message<'a> {
    pub at: usize,
    fields: Vec<Field<'a>>,
}

pub(super) fn empty_message(at: usize) -> Message<'static> {
    Message {
        at,
        fields: Vec::new(),
    }
}

impl<'a> Message<'a> {
    pub fn only(&self, allowed: &[&str]) -> Result<()> {
        if let Some(field) = self
            .fields
            .iter()
            .find(|field| !allowed.contains(&field.name))
        {
            return Err(unsupported(
                field.at,
                "field is outside the supported Caffe deployment schema",
            ));
        }
        Ok(())
    }

    pub fn one(&self, name: &str) -> Result<Option<&FieldValue<'a>>> {
        let mut fields = self.fields.iter().filter(|field| field.name == name);
        let Some(field) = fields.next() else {
            return Ok(None);
        };
        if fields.next().is_some() || matches!(field.value, FieldValue::List(_)) {
            return Err(error(
                field.at,
                "singular field is repeated or given as a list",
            ));
        }
        Ok(Some(&field.value))
    }

    pub fn repeated<'m>(&'m self, name: &'m str) -> impl Iterator<Item = &'m FieldValue<'a>> + 'm {
        self.fields
            .iter()
            .filter(move |field| field.name == name)
            .flat_map(|field| match &field.value {
                FieldValue::List(items) => items.as_slice(),
                value => std::slice::from_ref(value),
            })
    }
}

impl<'a> FieldValue<'a> {
    pub fn message(&self, at: usize) -> Result<&Message<'a>> {
        match self {
            Self::Message(message) => Ok(message),
            _ => Err(error(at, "expected a message")),
        }
    }

    pub fn text(&self, at: usize) -> Result<Cow<'a, str>> {
        match self {
            Self::Text(text) => Ok(text.clone()),
            _ => Err(error(at, "expected a quoted string")),
        }
    }

    pub fn atom(&self, at: usize) -> Result<&'a str> {
        match self {
            Self::Atom(atom) => Ok(atom),
            _ => Err(error(at, "expected a numeric, boolean, or enum token")),
        }
    }

    pub fn integer(&self, at: usize) -> Result<i64> {
        let atom = self.atom(at)?;
        let (negative, digits) = if let Some(digits) = atom.strip_prefix('-') {
            (true, digits)
        } else {
            (false, atom.strip_prefix('+').unwrap_or(atom))
        };
        let number = if let Some(hex) = digits
            .strip_prefix("0x")
            .or_else(|| digits.strip_prefix("0X"))
        {
            u64::from_str_radix(hex, 16)
        } else if digits.len() > 1 && digits.starts_with('0') {
            u64::from_str_radix(digits, 8)
        } else {
            digits.parse::<u64>()
        };
        number
            .ok()
            .and_then(|n| {
                let n = i128::from(n);
                i64::try_from(if negative { -n } else { n }).ok()
            })
            .ok_or_else(|| error(at, "expected a representable signed integer"))
    }
}

#[derive(Clone, Copy, Debug)]
enum Token<'a> {
    Word(&'a str),
    Number(&'a str),
    Quoted(&'a str),
    Mark(u8),
    End,
}

struct Parser<'a> {
    source: &'a str,
    offset: usize,
    count: usize,
    next: Option<(usize, Token<'a>)>,
}

pub(super) fn parse(bytes: &[u8]) -> Result<Message<'_>> {
    if bytes.is_empty() {
        return Err(error(0, "deployment text is empty"));
    }
    if bytes.len() > MAX_BYTES {
        return Err(limit(0, "deployment text exceeds 8 MiB"));
    }
    let source =
        std::str::from_utf8(bytes).map_err(|err| error(err.valid_up_to(), "expected UTF-8"))?;
    Parser {
        source,
        offset: 0,
        count: 0,
        next: None,
    }
    .message(0, None, 0)
}

impl<'a> Parser<'a> {
    fn scan(&mut self) -> Result<(usize, Token<'a>)> {
        let bytes = self.source.as_bytes();
        loop {
            while bytes.get(self.offset).is_some_and(u8::is_ascii_whitespace) {
                self.offset += 1;
            }
            if bytes.get(self.offset) != Some(&b'#') {
                break;
            }
            while bytes.get(self.offset).is_some_and(|&b| b != b'\n') {
                self.offset += 1;
            }
        }
        let at = self.offset;
        let Some(&first) = bytes.get(at) else {
            return Ok((at, Token::End));
        };
        if self.count == MAX_TOKENS {
            return Err(limit(at, "token count exceeds the deployment limit"));
        }
        self.count += 1;
        self.offset += 1;
        let token = match first {
            b'{' | b'}' | b'<' | b'>' | b'[' | b']' | b':' | b',' | b';' => Token::Mark(first),
            b'\'' | b'"' => {
                let start = self.offset;
                loop {
                    match bytes.get(self.offset).copied() {
                        Some(byte) if byte == first => break,
                        Some(b'\n' | b'\r') | None => {
                            return Err(error(at, "unterminated quoted string"));
                        }
                        Some(b'\\') => {
                            self.offset += 1;
                            if matches!(bytes.get(self.offset), None | Some(b'\n' | b'\r')) {
                                return Err(error(at, "invalid quoted escape"));
                            }
                        }
                        Some(_) => {}
                    }
                    self.offset += 1;
                    if self.offset - start > MAX_STRING_BYTES {
                        return Err(limit(at, "quoted string exceeds the deployment limit"));
                    }
                }
                let text = &self.source[start..self.offset];
                self.offset += 1;
                Token::Quoted(text)
            }
            byte if byte.is_ascii_alphabetic() || byte == b'_' => {
                while bytes
                    .get(self.offset)
                    .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
                {
                    self.offset += 1;
                }
                Token::Word(&self.source[at..self.offset])
            }
            byte if byte.is_ascii_digit() || matches!(byte, b'+' | b'-' | b'.') => {
                while bytes
                    .get(self.offset)
                    .is_some_and(|b| b.is_ascii_alphanumeric() || matches!(*b, b'+' | b'-' | b'.'))
                {
                    self.offset += 1;
                }
                let text = &self.source[at..self.offset];
                if text.len() > MAX_ATOM_BYTES {
                    return Err(limit(at, "atom exceeds the deployment limit"));
                }
                if !numeric_token(text) {
                    return Err(error(at, "invalid or oversized numeric token"));
                }
                Token::Number(text)
            }
            _ => return Err(error(at, "unexpected character in deployment text")),
        };
        if matches!(token, Token::Word(_) | Token::Number(_)) && self.offset - at > MAX_ATOM_BYTES {
            return Err(limit(at, "atom exceeds the deployment limit"));
        }
        Ok((at, token))
    }

    fn peek(&mut self) -> Result<(usize, Token<'a>)> {
        if self.next.is_none() {
            self.next = Some(self.scan()?);
        }
        Ok(self.next.expect("lookahead"))
    }

    fn take(&mut self) -> Result<(usize, Token<'a>)> {
        self.next.take().map_or_else(|| self.scan(), Ok)
    }

    fn message(&mut self, at: usize, end: Option<u8>, depth: usize) -> Result<Message<'a>> {
        if depth > MAX_DEPTH {
            return Err(limit(at, "message nesting exceeds the deployment limit"));
        }
        let mut fields = Vec::new();
        loop {
            let (at, token) = self.take()?;
            let name = match token {
                Token::End if end.is_none() => break,
                Token::Mark(mark) if Some(mark) == end => break,
                Token::Word(name) => name,
                _ => return Err(error(at, "expected a field name or matching message close")),
            };
            let colon = matches!(self.peek()?.1, Token::Mark(b':'));
            if colon {
                self.take()?;
            } else if !matches!(self.peek()?.1, Token::Mark(b'{' | b'<' | b'[')) {
                return Err(error(at, "scalar field requires a colon"));
            }
            let value = self.value(depth)?;
            if !colon
                && matches!(&value, FieldValue::List(items) if items.iter().any(|value| !matches!(value, FieldValue::Message(_))))
            {
                return Err(error(at, "scalar list requires a colon"));
            }
            fields.push(Field { name, at, value });
            if matches!(self.peek()?.1, Token::Mark(b';' | b',')) {
                self.take()?;
            }
        }
        Ok(Message { at, fields })
    }

    fn value(&mut self, depth: usize) -> Result<FieldValue<'a>> {
        let (at, token) = self.take()?;
        match token {
            Token::Mark(open @ (b'{' | b'<')) => self
                .message(at, Some(if open == b'{' { b'}' } else { b'>' }), depth + 1)
                .map(FieldValue::Message),
            Token::Mark(b'[') => {
                let mut list = Vec::new();
                if !matches!(self.peek()?.1, Token::Mark(b']')) {
                    loop {
                        if list.len() == MAX_LIST {
                            return Err(limit(at, "repeated list exceeds the deployment limit"));
                        }
                        if matches!(self.peek()?.1, Token::Mark(b'[')) {
                            return Err(error(at, "TextFormat lists may not be nested"));
                        }
                        list.push(self.value(depth)?);
                        let (offset, next) = self.peek()?;
                        match next {
                            Token::Mark(b',') => {
                                self.take()?;
                            }
                            Token::Mark(b']') => break,
                            _ => return Err(error(offset, "expected a comma or list close")),
                        }
                    }
                }
                self.take()?;
                Ok(FieldValue::List(list))
            }
            Token::Word(atom) | Token::Number(atom) => Ok(FieldValue::Atom(atom)),
            Token::Quoted(text) => {
                let mut value = unescape(text, at)?;
                while let (_, Token::Quoted(text)) = self.peek()? {
                    self.take()?;
                    let suffix = unescape(text, at)?;
                    if value.len() + suffix.len() > MAX_STRING_BYTES {
                        return Err(limit(
                            at,
                            "concatenated string exceeds the deployment limit",
                        ));
                    }
                    value.to_mut().push_str(&suffix);
                }
                Ok(FieldValue::Text(value))
            }
            _ => Err(error(at, "expected a field value")),
        }
    }
}

fn numeric_token(text: &str) -> bool {
    let unsigned = text.strip_prefix(['+', '-']).unwrap_or(text);
    if let Some(hex) = unsigned
        .strip_prefix("0x")
        .or_else(|| unsigned.strip_prefix("0X"))
    {
        return !hex.is_empty() && hex.bytes().all(|byte| byte.is_ascii_hexdigit());
    }
    text.strip_suffix(['f', 'F'])
        .unwrap_or(text)
        .parse::<f64>()
        .is_ok()
}

fn unescape(text: &str, at: usize) -> Result<Cow<'_, str>> {
    if !text.as_bytes().contains(&b'\\') {
        return Ok(Cow::Borrowed(text));
    }
    let bytes = text.as_bytes();
    let mut result = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while let Some(&byte) = bytes.get(index) {
        index += 1;
        if byte != b'\\' {
            result.push(byte);
            continue;
        }
        let escaped = *bytes
            .get(index)
            .ok_or_else(|| error(at, "invalid quoted escape"))?;
        index += 1;
        let decoded = match escaped {
            b'\\' | b'\'' | b'"' | b'?' => escaped,
            b'a' => 7,
            b'b' => 8,
            b'f' => 12,
            b'n' => b'\n',
            b'r' => b'\r',
            b't' => b'\t',
            b'v' => 11,
            b'0'..=b'7' => {
                let mut value = u16::from(escaped - b'0');
                for _ in 0..2 {
                    let Some(&digit @ b'0'..=b'7') = bytes.get(index) else {
                        break;
                    };
                    value = value * 8 + u16::from(digit - b'0');
                    index += 1;
                }
                u8::try_from(value).map_err(|_| error(at, "octal escape exceeds one byte"))?
            }
            b'x' | b'X' => {
                let mut value = 0;
                let mut count = 0;
                while count < 2 {
                    let Some(digit) = bytes.get(index).and_then(|&b| char::from(b).to_digit(16))
                    else {
                        break;
                    };
                    value = value * 16 + digit as u8;
                    index += 1;
                    count += 1;
                }
                if count == 0 {
                    return Err(error(at, "hex escape has no digits"));
                }
                value
            }
            b'u' | b'U' => return Err(unsupported(at, "Unicode escape syntax is unsupported")),
            _ => return Err(error(at, "invalid quoted escape")),
        };
        result.push(decoded);
    }
    String::from_utf8(result)
        .map(Cow::Owned)
        .map_err(|_| error(at, "quoted text is not UTF-8"))
}
