//! Reader for the published BERT parameter files: a MessagePack map tree
//! whose leaves are arrays stored as extension type 1 holding
//! `(shape, dtype name, little-endian C-order bytes)`.
//!
//! Only the subset that these files use is read: maps with text keys,
//! arrays, text, integers, binary and extension values. Anything else is
//! reported as a malformed file.

use std::collections::BTreeMap;
use std::ops::Range;

/// One stored float32 array: its shape (row-major, as stored) and the byte
/// range of its values in the file.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StoredArray {
    pub shape: Vec<usize>,
    pub bytes: Range<usize>,
}

impl StoredArray {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    /// The values as f32, in stored (row-major) order.
    pub fn values(&self, file: &[u8]) -> Vec<f32> {
        file[self.bytes.clone()]
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect()
    }
}

/// Every array in the file, keyed by its `/`-joined path.
pub(crate) fn read_arrays(file: &[u8]) -> Result<BTreeMap<String, StoredArray>, String> {
    let mut reader = Reader { bytes: file, at: 0 };
    let mut arrays = BTreeMap::new();
    reader.tree(&mut String::new(), &mut arrays, 0)?;
    if reader.at != file.len() {
        return Err("trailing bytes after the parameter tree".into());
    }
    Ok(arrays)
}

const MAX_DEPTH: usize = 16;

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

enum Item<'a> {
    Map(usize),
    Array(usize),
    Text(&'a str),
    Unsigned(u64),
    Binary(Range<usize>),
    Extension(i8, Range<usize>),
    Other,
}

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<Range<usize>, String> {
        let end = self
            .at
            .checked_add(count)
            .filter(|end| *end <= self.bytes.len())
            .ok_or("the parameter file ends early")?;
        let range = self.at..end;
        self.at = end;
        Ok(range)
    }

    fn uint(&mut self, width: usize) -> Result<u64, String> {
        let range = self.take(width)?;
        Ok(self.bytes[range]
            .iter()
            .fold(0u64, |acc, byte| (acc << 8) | u64::from(*byte)))
    }

    fn len(&mut self, width: usize) -> Result<usize, String> {
        usize::try_from(self.uint(width)?).map_err(|_| "length overflow".to_string())
    }

    fn item(&mut self) -> Result<Item<'a>, String> {
        let tag = self.bytes[self.take(1)?.start];
        Ok(match tag {
            0x00..=0x7f => Item::Unsigned(u64::from(tag)),
            0x80..=0x8f => Item::Map(usize::from(tag & 0x0f)),
            0x90..=0x9f => Item::Array(usize::from(tag & 0x0f)),
            0xa0..=0xbf => self.text(usize::from(tag & 0x1f))?,
            0xc0 | 0xc2 | 0xc3 => Item::Other,
            0xc4 => {
                let n = self.len(1)?;
                Item::Binary(self.take(n)?)
            }
            0xc5 => {
                let n = self.len(2)?;
                Item::Binary(self.take(n)?)
            }
            0xc6 => {
                let n = self.len(4)?;
                Item::Binary(self.take(n)?)
            }
            0xc7..=0xc9 => {
                let n = self.len(1 << (tag - 0xc7))?;
                let kind = self.bytes[self.take(1)?.start] as i8;
                Item::Extension(kind, self.take(n)?)
            }
            0xcc => Item::Unsigned(self.uint(1)?),
            0xcd => Item::Unsigned(self.uint(2)?),
            0xce => Item::Unsigned(self.uint(4)?),
            0xcf => Item::Unsigned(self.uint(8)?),
            0xd4..=0xd8 => {
                let n = 1usize << (tag - 0xd4);
                let kind = self.bytes[self.take(1)?.start] as i8;
                Item::Extension(kind, self.take(n)?)
            }
            0xd9 => {
                let n = self.len(1)?;
                self.text(n)?
            }
            0xda => {
                let n = self.len(2)?;
                self.text(n)?
            }
            0xdb => {
                let n = self.len(4)?;
                self.text(n)?
            }
            0xdc => Item::Array(self.len(2)?),
            0xdd => Item::Array(self.len(4)?),
            0xde => Item::Map(self.len(2)?),
            0xdf => Item::Map(self.len(4)?),
            _ => return Err(format!("unsupported MessagePack tag 0x{tag:02x}")),
        })
    }

    fn text(&mut self, count: usize) -> Result<Item<'a>, String> {
        let range = self.take(count)?;
        std::str::from_utf8(&self.bytes[range])
            .map(Item::Text)
            .map_err(|_| "a parameter name is not UTF-8".to_string())
    }

    fn tree(
        &mut self,
        path: &mut String,
        arrays: &mut BTreeMap<String, StoredArray>,
        depth: usize,
    ) -> Result<(), String> {
        if depth > MAX_DEPTH {
            return Err("the parameter tree is nested too deeply".into());
        }
        match self.item()? {
            Item::Map(count) => {
                for _ in 0..count {
                    let Item::Text(key) = self.item()? else {
                        return Err("parameter tree keys must be text".into());
                    };
                    let base = path.len();
                    if !path.is_empty() {
                        path.push('/');
                    }
                    path.push_str(key);
                    self.tree(path, arrays, depth + 1)?;
                    path.truncate(base);
                }
                Ok(())
            }
            Item::Extension(1, range) => {
                let array = self.stored_array(range)?;
                arrays.insert(path.clone(), array);
                Ok(())
            }
            Item::Extension(..) => Err(format!("unsupported stored value at {path}")),
            Item::Array(count) => {
                for _ in 0..count {
                    self.skip(depth + 1)?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn skip(&mut self, depth: usize) -> Result<(), String> {
        if depth > MAX_DEPTH {
            return Err("the parameter tree is nested too deeply".into());
        }
        match self.item()? {
            Item::Map(count) => (0..count * 2).try_for_each(|_| self.skip(depth + 1)),
            Item::Array(count) => (0..count).try_for_each(|_| self.skip(depth + 1)),
            _ => Ok(()),
        }
    }

    /// Decode the `(shape, dtype, bytes)` triple of an array extension.
    fn stored_array(&mut self, range: Range<usize>) -> Result<StoredArray, String> {
        let mut inner = Reader {
            bytes: &self.bytes[..range.end],
            at: range.start,
        };
        let Item::Array(3) = inner.item()? else {
            return Err("a stored array must be (shape, dtype, data)".into());
        };
        let Item::Array(rank) = inner.item()? else {
            return Err("a stored array shape must be a list".into());
        };
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            let Item::Unsigned(extent) = inner.item()? else {
                return Err("a stored array extent must be a non-negative integer".into());
            };
            shape.push(usize::try_from(extent).map_err(|_| "extent overflow")?);
        }
        let Item::Text(dtype) = inner.item()? else {
            return Err("a stored array type must be text".into());
        };
        if dtype != "float32" {
            return Err(format!("unsupported stored array type {dtype}"));
        }
        let Item::Binary(bytes) = inner.item()? else {
            return Err("stored array values must be binary".into());
        };
        let count = shape
            .iter()
            .try_fold(1usize, |acc, extent| acc.checked_mul(*extent))
            .and_then(|count| count.checked_mul(4))
            .ok_or("stored array size overflow")?;
        if bytes.len() != count || inner.at != range.end {
            return Err("stored array byte length disagrees with its shape".into());
        }
        Ok(StoredArray { shape, bytes })
    }
}

/// Test writer for the same format (fixture models in unit tests).
#[cfg(test)]
pub(crate) fn write_arrays(arrays: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
    // Build a nested map from the `/` paths.
    #[derive(Default)]
    struct Node<'a> {
        children: BTreeMap<&'a str, Node<'a>>,
        leaf: Option<(&'a [usize], &'a [f32])>,
    }
    let mut root = Node::default();
    for (path, shape, values) in arrays {
        let mut node = &mut root;
        for part in path.split('/') {
            node = node.children.entry(part).or_default();
        }
        node.leaf = Some((shape, values));
    }
    fn text(out: &mut Vec<u8>, value: &str) {
        let len = value.len();
        if len < 32 {
            out.push(0xa0 | len as u8);
        } else {
            out.push(0xda);
            out.extend((len as u16).to_be_bytes());
        }
        out.extend(value.as_bytes());
    }
    fn uint(out: &mut Vec<u8>, value: usize) {
        out.push(0xce);
        out.extend((value as u32).to_be_bytes());
    }
    fn node(out: &mut Vec<u8>, node: &Node<'_>) {
        if let Some((shape, values)) = node.leaf {
            let mut inner = vec![0x93, 0x90 | shape.len() as u8];
            for extent in shape {
                uint(&mut inner, *extent);
            }
            text(&mut inner, "float32");
            inner.push(0xc6);
            inner.extend(((values.len() * 4) as u32).to_be_bytes());
            inner.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            out.push(0xc9);
            out.extend((inner.len() as u32).to_be_bytes());
            out.push(1);
            out.extend(inner);
            return;
        }
        out.push(0xde);
        out.extend((node.children.len() as u16).to_be_bytes());
        for (key, child) in &node.children {
            text(out, key);
            self::node(out, child);
        }
    }
    let mut out = Vec::new();
    node(&mut out, &root);
    out
}
