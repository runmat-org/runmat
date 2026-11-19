//! CBOR control frames. File contents do not pass through this codec.
use super::MAX_WORKSPACE_CONTROL_BYTES;
use serde::{de::DeserializeOwned, Serialize};
use std::io::{self, Write};

pub fn encode<T: Serialize>(value: &T) -> io::Result<Vec<u8>> {
    let mut output = ControlBody(Vec::new());
    match ciborium::into_writer(value, &mut output) {
        Ok(()) => Ok(output.0),
        Err(ciborium::ser::Error::Io(error)) => Err(error),
        Err(error) => Err(io::Error::new(io::ErrorKind::InvalidInput, error)),
    }
}

pub fn decode<T: DeserializeOwned>(bytes: &[u8]) -> io::Result<T> {
    if bytes.len() > MAX_WORKSPACE_CONTROL_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "workspace control message exceeds its transport budget",
        ));
    }
    let mut reader = io::Cursor::new(bytes);
    let value = ciborium::de::from_reader_with_recursion_limit(&mut reader, 16)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    if reader.position() != bytes.len() as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "trailing workspace control message data",
        ));
    }
    Ok(value)
}

struct ControlBody(Vec<u8>);

impl Write for ControlBody {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let next = self
            .0
            .len()
            .checked_add(bytes.len())
            .filter(|size| *size <= MAX_WORKSPACE_CONTROL_BYTES)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "workspace control message exceeds its transport budget",
                )
            })?;
        if next > self.0.capacity() {
            let capacity = (self.0.capacity() * 2)
                .min(MAX_WORKSPACE_CONTROL_BYTES)
                .max(next)
                .max(1024);
            self.0
                .try_reserve_exact(capacity - self.0.len())
                .map_err(io::Error::other)?;
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
