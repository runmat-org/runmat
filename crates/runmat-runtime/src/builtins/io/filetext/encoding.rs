//! One encoding policy for batch text readers and incremental file input.

use encoding_rs::{Encoding, UTF_8};

mod input;
pub(crate) use input::{EncodedInput, EncodedInputStep, TextInputBox};

#[derive(Clone, Copy)]
pub(crate) enum TextEncoding {
    Bytes,
    Ascii,
    Encoded(&'static Encoding),
}

impl TextEncoding {
    pub(super) fn encode(self, text: &str) -> Result<std::borrow::Cow<'_, [u8]>, String> {
        use std::borrow::Cow;
        match self {
            Self::Bytes | Self::Ascii => {
                let max = if matches!(self, Self::Ascii) {
                    127
                } else {
                    255
                };
                text.chars()
                    .map(|c| {
                        if (c as u32) <= max {
                            Ok(c as u8)
                        } else {
                            Err("character outside requested encoding".to_owned())
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()
                    .map(Cow::Owned)
            }
            Self::Encoded(enc) if enc == encoding_rs::UTF_16LE || enc == encoding_rs::UTF_16BE => {
                Ok(Cow::Owned(
                    text.encode_utf16()
                        .flat_map(|u| {
                            if enc == encoding_rs::UTF_16LE {
                                u.to_le_bytes()
                            } else {
                                u.to_be_bytes()
                            }
                        })
                        .collect(),
                ))
            }
            Self::Encoded(enc) => {
                let (bytes, _, errors) = enc.encode(text);
                if errors {
                    Err(format!("character outside {}", enc.name()))
                } else {
                    Ok(bytes)
                }
            }
        }
    }

    pub(crate) fn parse(label: &str) -> Result<Self, String> {
        let label = label.trim();
        if label.is_empty()
            || label.eq_ignore_ascii_case("utf-8")
            || label.eq_ignore_ascii_case("utf8")
        {
            return Ok(Self::Encoded(UTF_8));
        }
        if ["binary", "latin1", "latin-1", "iso-8859-1"]
            .iter()
            .any(|alias| label.eq_ignore_ascii_case(alias))
        {
            return Ok(Self::Bytes);
        }
        if ["ascii", "us-ascii", "us_ascii", "usascii"]
            .iter()
            .any(|alias| label.eq_ignore_ascii_case(alias))
        {
            return Ok(Self::Ascii);
        }
        if label.eq_ignore_ascii_case("system") {
            return Ok(Self::Encoded(if cfg!(windows) {
                encoding_rs::WINDOWS_1252
            } else {
                UTF_8
            }));
        }
        Encoding::for_label(label.as_bytes())
            .map(Self::Encoded)
            .ok_or_else(|| format!("unsupported encoding '{label}'"))
    }
}
