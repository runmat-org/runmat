//! Shared, byte-bounded protobuf wire framing for model importers.

#[derive(Debug)]
pub(in crate::builtins::deep_learning) enum ReadError {
    Invalid(&'static str),
    Unsupported(&'static str),
}

use ReadError::Invalid;
type Result<T> = std::result::Result<T, ReadError>;

#[derive(Clone, Copy)]
pub(in crate::builtins::deep_learning) enum WireValue<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Fixed32([u8; 4]),
    Fixed64([u8; 8]),
}

impl<'a> WireValue<'a> {
    pub(in crate::builtins::deep_learning) fn varint(self) -> Result<u64> {
        match self {
            Self::Varint(n) => Ok(n),
            _ => Err(Invalid("expected a protobuf integer")),
        }
    }

    pub(in crate::builtins::deep_learning) fn bytes(self) -> Result<&'a [u8]> {
        match self {
            Self::Bytes(bytes) => Ok(bytes),
            _ => Err(Invalid("expected a protobuf byte field")),
        }
    }
}

pub(in crate::builtins::deep_learning) struct Wire<'a>(&'a [u8]);

impl<'a> Wire<'a> {
    pub(in crate::builtins::deep_learning) fn new(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }

    pub(in crate::builtins::deep_learning) fn is_empty(&self) -> bool {
        self.remaining() == 0
    }

    pub(in crate::builtins::deep_learning) fn remaining(&self) -> usize {
        self.0.len()
    }

    pub(in crate::builtins::deep_learning) fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let (head, tail) = self
            .0
            .split_at_checked(count)
            .ok_or(Invalid("truncated protobuf field"))?;
        self.0 = tail;
        Ok(head)
    }

    pub(in crate::builtins::deep_learning) fn varint(&mut self) -> Result<u64> {
        let mut value = 0u64;
        for shift in (0..=63).step_by(7) {
            let byte = self.take(1)?[0];
            if shift == 63 && byte > 1 {
                return Err(Invalid("protobuf integer overflow"));
            }
            value |= u64::from(byte & 0x7f) << shift;
            if byte < 0x80 {
                return Ok(value);
            }
        }
        Err(Invalid("unterminated protobuf integer"))
    }

    pub(in crate::builtins::deep_learning) fn next(
        &mut self,
    ) -> Result<Option<(u64, WireValue<'a>)>> {
        if self.0.is_empty() {
            return Ok(None);
        }
        let key = self.varint()?;
        let tag = key >> 3;
        if tag == 0 || tag >= 1 << 29 {
            return Err(Invalid("invalid protobuf field number"));
        }
        let value = match key & 7 {
            0 => WireValue::Varint(self.varint()?),
            1 => WireValue::Fixed64(self.take(8)?.try_into().expect("fixed width")),
            2 => {
                let length = usize::try_from(self.varint()?)
                    .map_err(|_| Invalid("protobuf size overflow"))?;
                WireValue::Bytes(self.take(length)?)
            }
            5 => WireValue::Fixed32(self.take(4)?.try_into().expect("fixed width")),
            _ => return Err(Invalid("unsupported protobuf wire type")),
        };
        Ok(Some((tag, value)))
    }
}
