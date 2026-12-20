//! Level-5 MCOS string objects. Object IDs are one-based. Payload indexes
//! in the saveobj table are zero-based. One subsystem serves the workspace.
use super::*;
use crate::builtins::io::mat::strings;

struct Encoder<'a> {
    bytes: &'a mut Vec<u8>,
    owner: MatEncodingOwner,
}
impl Encoder<'_> {
    fn put(&mut self, data: &[u8]) -> BuiltinResult<()> {
        reserve(self.bytes, data.len(), self.owner)?;
        self.bytes.extend_from_slice(data);
        Ok(())
    }
    fn words(&mut self, words: &[u32]) -> BuiltinResult<()> {
        for w in words {
            self.put(&w.to_le_bytes())?
        }
        Ok(())
    }
    fn start(&mut self, kind: u32) -> BuiltinResult<usize> {
        begin_tag(self.bytes, kind, self.owner)
    }
    fn end(&mut self, start: usize) -> BuiltinResult<()> {
        end_tag(self.bytes, start, self.owner)
    }
    fn field(&mut self, kind: u32, data: &[u8]) -> BuiltinResult<()> {
        let tag = self.start(kind)?;
        self.put(data)?;
        self.end(tag)
    }
    fn matrix(&mut self, class: u32, rows: u32, cols: u32) -> BuiltinResult<usize> {
        let start = self.start(MI_MATRIX)?;
        self.words(&[MI_UINT32, 8, class, 0, MI_INT32, 8, rows, cols, MI_INT8, 0])?;
        Ok(start)
    }
    fn opaque(&mut self, name: &str, class: &str) -> BuiltinResult<usize> {
        let start = self.start(MI_MATRIX)?;
        self.words(&[MI_UINT32, 8, 17, 0])?;
        self.field(MI_INT8, name.as_bytes())?;
        self.field(MI_INT8, b"MCOS")?;
        self.field(MI_INT8, class.as_bytes())?;
        Ok(start)
    }
    fn class_defaults(&mut self) -> BuiltinResult<()> {
        let cells = self.matrix(1, 2, 1)?;
        for _ in 0..2 {
            let empty = self.matrix(2, 1, 1)?;
            self.words(&[MI_INT32, 4, 1, 0, MI_INT8, 0])?;
            self.end(empty)?;
        }
        self.end(cells)
    }
    fn metadata(&mut self, n: u32) -> BuiltinResult<()> {
        let data = strings::metadata(n).ok_or_else(|| {
            self.owner.error(
                MatEncodingFailure::Io,
                "MAT string metadata exceeds format limits",
            )
        })?;
        let header = self.matrix(9, data.len() as u32, 1)?;
        self.field(MI_UINT8, &data)?;
        self.end(header)
    }
}
pub(super) fn reference(
    bytes: &mut Vec<u8>,
    owner: MatEncodingOwner,
    name: &str,
    index: usize,
) -> BuiltinResult<()> {
    let id = u32::try_from(index)
        .map_err(|_| owner.error(MatEncodingFailure::Io, "too many MAT objects"))?;
    let mut w = Encoder { bytes, owner };
    let object = w.opaque(name, "string")?;
    let payload = w.matrix(13, 6, 1)?;
    w.words(&[MI_UINT32, 24, 0xdd000000, 2, 1, 1, id, 1])?;
    w.end(payload)?;
    w.end(object)
}

pub(super) async fn subsystem(
    bytes: &mut Vec<u8>,
    vars: &[MatVar],
    owner: MatEncodingOwner,
    cooperation: &mut Option<&mut MatCodecCooperation<'_>>,
) -> BuiltinResult<()> {
    let inputs = vars.iter().filter_map(|v| {
        if let MatData::Strings { values } = &v.array.data {
            Some((&v.array.dims, values))
        } else {
            None
        }
    });
    let n = inputs.clone().count();
    if n == 0 {
        return Ok(());
    }
    let invalid = || {
        owner.error(
            MatEncodingFailure::Io,
            "MAT string subsystem exceeds Level-5 limits",
        )
    };
    let n = u32::try_from(n)
        .ok()
        .filter(|n| *n <= (u32::MAX - 144) / 48)
        .ok_or_else(invalid)?;
    let offset = bytes.len() as u64;
    bytes[116..124].copy_from_slice(&offset.to_le_bytes());
    let mut w = Encoder { bytes, owner };
    let system = w.matrix(9, 1, 0)?;
    let data = w.start(MI_UINT8)?;
    w.put(&[0, 1, b'I', b'M', 0, 0, 0, 0])?;
    let record = w.matrix(2, 1, 1)?;
    w.words(&[MI_INT32, 4, 5, 0])?;
    w.field(MI_INT8, b"MCOS\0")?;
    let wrapper = w.opaque("", "FileWrapper__")?;
    let cells = w.matrix(1, n + 5, 1)?;
    w.metadata(n)?;
    w.words(&[MI_MATRIX, 0])?;
    for (dims, values) in inputs {
        let payload = w.matrix(15, 1, 0)?;
        let raw = w.start(super::super::super::format::MI_UINT64)?;
        for (i, word) in strings::payload(dims, values).enumerate() {
            if i % 2048 == 0 {
                completed(cooperation, 2048).await?;
            }
            w.put(&word.to_le_bytes())?;
        }
        w.end(raw)?;
        let words = u32::try_from((w.bytes.len() - raw - 8) / 8).map_err(|_| invalid())?;
        w.bytes[payload + 36..payload + 40].copy_from_slice(&words.to_le_bytes());
        w.end(payload)?;
    }
    w.class_defaults()?;
    let aliases = w.matrix(13, 2, 1)?;
    w.words(&[MI_UINT32, 8, 0, 0])?;
    w.end(aliases)?;
    w.class_defaults()?;
    for tag in [cells, wrapper, record, data] {
        w.end(tag)?
    }
    let len = u32::try_from(w.bytes.len() - data - 8).map_err(|_| invalid())?;
    w.bytes[system + 36..system + 40].copy_from_slice(&len.to_le_bytes());
    w.end(system)
}
