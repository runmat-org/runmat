//! Level-5 MCOS objects. Object IDs are one-based. Payload indexes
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
    fn class_defaults(&mut self, width: u32) -> BuiltinResult<()> {
        let cells = self.matrix(1, width, 1)?;
        for _ in 0..width {
            let empty = self.matrix(2, 1, 0)?;
            self.words(&[MI_INT32, 4, 1, 0, MI_INT8, 0])?;
            self.end(empty)?;
        }
        self.end(cells)
    }
    fn metadata(&mut self, directory: &strings::Directory) -> BuiltinResult<()> {
        let data = directory.metadata().ok_or_else(|| {
            self.owner.error(
                MatEncodingFailure::Io,
                "MAT object metadata exceeds format limits",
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
    class: &str,
    words: &[u32],
) -> BuiltinResult<()> {
    let mut w = Encoder { bytes, owner };
    let object = w.opaque(name, class)?;
    let count = u32::try_from(words.len())
        .ok()
        .filter(|&n| n <= u32::MAX / 4)
        .ok_or_else(|| {
            owner.error(
                MatEncodingFailure::Io,
                "MAT object reference exceeds format limits",
            )
        })?;
    let payload = w.matrix(13, count, 1)?;
    let tag = w.start(MI_UINT32)?;
    w.words(words)?;
    w.end(tag)?;
    w.end(payload)?;
    w.end(object)
}

pub(super) async fn subsystem(
    bytes: &mut Vec<u8>,
    vars: &[MatVar],
    directory: &strings::Directory,
    owner: MatEncodingOwner,
    cooperation: &mut Option<&mut MatCodecCooperation<'_>>,
) -> BuiltinResult<()> {
    let n = directory.payloads;
    if n == 0 {
        return Ok(());
    }
    let invalid = || {
        owner.error(
            MatEncodingFailure::Io,
            "MAT object subsystem exceeds Level-5 limits",
        )
    };
    n.checked_add(5).ok_or_else(invalid)?;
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
    w.metadata(directory)?;
    w.words(&[MI_MATRIX, 0])?;
    for var in vars {
        let object =
            crate::builtins::io::mat::function::workspace(&var.array).unwrap_or(&var.array);
        if let Some(fields) = strings::fields(&object.data) {
            for field in fields {
                let layout = super::plan::plan_matrix(field, None, owner, cooperation).await?;
                reserve(w.bytes, layout.total_bytes, owner)?;
                super::append_matrix(w.bytes, None, field, None, &layout, owner, cooperation)
                    .await?;
            }
            continue;
        }
        let MatData::Strings { values } = &var.array.data else {
            continue;
        };
        let dims = &var.array.dims;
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
    w.class_defaults(directory.width())?;
    let aliases = w.matrix(13, directory.width(), 1)?;
    w.field(MI_UINT32, &vec![0; directory.width() as usize * 4])?;
    w.end(aliases)?;
    w.class_defaults(directory.width())?;
    for tag in [cells, wrapper, record, data] {
        w.end(tag)?
    }
    let len = u32::try_from(w.bytes.len() - data - 8).map_err(|_| invalid())?;
    w.bytes[system + 36..system + 40].copy_from_slice(&len.to_le_bytes());
    w.end(system)
}
