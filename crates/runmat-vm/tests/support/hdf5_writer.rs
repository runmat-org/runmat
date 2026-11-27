//! Minimal HDF5 writer for authored test model files (native and browser).
//!
//! Layout follows the HDF5 File Format Specification 3.0 as written by the
//! library with its earliest-format defaults: superblock 0, version 1 object
//! headers, symbol-table groups (one B-tree leaf, one symbol node), version 1
//! attribute messages, variable-length strings in one global heap collection,
//! and contiguous little-endian float32 datasets.
#![allow(dead_code)]

pub enum Attr {
    /// Scalar variable-length UTF-8 string (as h5py writes Python `str`/`bytes`).
    Text(String),
    /// One-dimensional fixed-width NUL-padded ASCII strings (h5py `np.array([b'..'])`).
    Names(Vec<String>),
    /// One-dimensional variable-length strings.
    TextList(Vec<String>),
}

pub enum Node {
    Group(Group),
    Dataset { shape: Vec<u64>, data: Vec<f32> },
}

#[derive(Default)]
pub struct Group {
    pub attrs: Vec<(String, Attr)>,
    pub children: Vec<(String, Node)>,
}

impl Group {
    pub fn attr(mut self, name: &str, value: Attr) -> Self {
        self.attrs.push((name.to_owned(), value));
        self
    }
    pub fn child(mut self, name: &str, node: Node) -> Self {
        self.children.push((name.to_owned(), node));
        self
    }
}

const UNDEF: u64 = u64::MAX;
const LEAF_K: usize = 32;
const INTERNAL_K: usize = 16;

struct Writer {
    out: Vec<u8>,
    heap_objects: Vec<Vec<u8>>,
    heap_address: u64,
}

fn pad8(bytes: &mut Vec<u8>) {
    while !bytes.len().is_multiple_of(8) {
        bytes.push(0);
    }
}

fn u16le(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn u32le(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn u64le(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn collect_texts(group: &Group, out: &mut Vec<String>) {
    for (_, attr) in &group.attrs {
        match attr {
            Attr::Text(text) => out.push(text.clone()),
            Attr::TextList(texts) => out.extend(texts.iter().cloned()),
            Attr::Names(_) => {}
        }
    }
    for (_, node) in &group.children {
        if let Node::Group(child) = node {
            collect_texts(child, out);
        }
    }
}

fn dataspace(dims: Option<&[u64]>) -> Vec<u8> {
    let mut v = vec![1u8, dims.map_or(0, |d| d.len() as u8), 0, 0, 0, 0, 0, 0];
    for &d in dims.unwrap_or(&[]) {
        u64le(&mut v, d);
    }
    v
}

fn vlen_string_type() -> Vec<u8> {
    // Class 9 version 1; type 1 (string), NUL-terminated padding, UTF-8.
    let mut v = vec![0x19, 0x01, 0x01, 0x00];
    u32le(&mut v, 16);
    // Base type: 1-byte unsigned fixed-point character.
    v.extend_from_slice(&[0x10, 0x00, 0x00, 0x00]);
    u32le(&mut v, 1);
    u16le(&mut v, 0);
    u16le(&mut v, 8);
    v
}

fn fixed_string_type(width: usize) -> Vec<u8> {
    // Class 3 version 1; NUL-padded ASCII.
    let mut v = vec![0x13, 0x01, 0x00, 0x00];
    u32le(&mut v, width as u32);
    v
}

fn float32_type() -> Vec<u8> {
    let mut v = vec![0x11, 0x20, 0x1f, 0x00];
    u32le(&mut v, 4);
    u16le(&mut v, 0);
    u16le(&mut v, 32);
    v.extend_from_slice(&[23, 8, 0, 23]);
    u32le(&mut v, 127);
    v
}

fn message(kind: u16, body: &[u8], out: &mut Vec<u8>) {
    let mut body = body.to_vec();
    pad8(&mut body);
    u16le(out, kind);
    u16le(out, body.len() as u16);
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&body);
}

impl Writer {
    fn here(&self) -> u64 {
        self.out.len() as u64
    }

    fn align(&mut self) {
        pad8(&mut self.out);
    }

    fn heap_ref(&mut self, text: &str, body: &mut Vec<u8>) {
        let index = self
            .heap_objects
            .iter()
            .position(|object| object == text.as_bytes())
            .expect("collected heap text")
            + 1;
        u32le(body, text.len() as u32);
        u64le(body, self.heap_address);
        u32le(body, index as u32);
    }

    fn attribute(&mut self, name: &str, attr: &Attr) -> Vec<u8> {
        let (datatype, space, data) = match attr {
            Attr::Text(text) => {
                let mut data = Vec::new();
                self.heap_ref(text, &mut data);
                (vlen_string_type(), dataspace(None), data)
            }
            Attr::TextList(texts) => {
                let mut data = Vec::new();
                for text in texts {
                    self.heap_ref(text, &mut data);
                }
                (
                    vlen_string_type(),
                    dataspace(Some(&[texts.len() as u64])),
                    data,
                )
            }
            Attr::Names(names) => {
                let width = names.iter().map(String::len).max().unwrap_or(1).max(1);
                let mut data = Vec::new();
                for name in names {
                    data.extend_from_slice(name.as_bytes());
                    data.resize(data.len() + width - name.len(), 0);
                }
                (
                    fixed_string_type(width),
                    dataspace(Some(&[names.len() as u64])),
                    data,
                )
            }
        };
        let mut body = vec![1u8, 0];
        u16le(&mut body, name.len() as u16 + 1);
        u16le(&mut body, datatype.len() as u16);
        u16le(&mut body, space.len() as u16);
        let padded = |bytes: &[u8], body: &mut Vec<u8>| {
            body.extend_from_slice(bytes);
            pad8(body);
        };
        let mut name_bytes = name.as_bytes().to_vec();
        name_bytes.push(0);
        padded(&name_bytes, &mut body);
        padded(&datatype, &mut body);
        padded(&space, &mut body);
        body.extend_from_slice(&data);
        body
    }

    fn object_header(&mut self, messages: Vec<(u16, Vec<u8>)>) -> u64 {
        self.align();
        let mut encoded = Vec::new();
        for (kind, body) in &messages {
            message(*kind, body, &mut encoded);
        }
        let at = self.here();
        let mut header = vec![1u8, 0];
        u16le(&mut header, messages.len() as u16);
        u32le(&mut header, 1);
        u32le(&mut header, encoded.len() as u32);
        u32le(&mut header, 0);
        self.out.extend_from_slice(&header);
        self.out.extend_from_slice(&encoded);
        at
    }

    fn dataset(&mut self, shape: &[u64], data: &[f32]) -> u64 {
        self.align();
        let address = self.here();
        for value in data {
            self.out.extend_from_slice(&value.to_le_bytes());
        }
        let mut layout = vec![3u8, 1];
        u64le(&mut layout, address);
        u64le(&mut layout, (data.len() * 4) as u64);
        self.object_header(vec![
            (0x0001, dataspace(Some(shape))),
            (0x0003, float32_type()),
            (0x0005, vec![2, 1, 1, 0]),
            (0x0008, layout),
        ])
    }

    fn group(&mut self, group: &Group) -> u64 {
        let mut children: Vec<(String, u64)> = group
            .children
            .iter()
            .map(|(name, node)| {
                let at = match node {
                    Node::Group(child) => self.group(child),
                    Node::Dataset { shape, data } => self.dataset(shape, data),
                };
                (name.clone(), at)
            })
            .collect();
        children.sort_by(|a, b| a.0.cmp(&b.0));
        assert!(children.len() <= 2 * LEAF_K, "one symbol node per group");
        // Local heap: offset 0 is the empty name.
        let mut segment = vec![0u8; 8];
        let mut offsets = Vec::new();
        for (name, _) in &children {
            offsets.push(segment.len() as u64);
            segment.extend_from_slice(name.as_bytes());
            segment.push(0);
            pad8(&mut segment);
        }
        self.align();
        let data_at = self.here();
        self.out.extend_from_slice(&segment);
        let heap_at = self.here();
        self.out.extend_from_slice(b"HEAP");
        self.out.extend_from_slice(&[0, 0, 0, 0]);
        u64le(&mut self.out, segment.len() as u64);
        // No free block: the library's free-list sentinel is 1.
        u64le(&mut self.out, 1);
        u64le(&mut self.out, data_at);
        // Symbol table node with room for 2K entries.
        let snod_at = self.here();
        self.out.extend_from_slice(b"SNOD");
        self.out.extend_from_slice(&[1, 0]);
        u16le(&mut self.out, children.len() as u16);
        for slot in 0..2 * LEAF_K {
            if let Some(((_, header), offset)) = children.get(slot).zip(offsets.get(slot)) {
                u64le(&mut self.out, *offset);
                u64le(&mut self.out, *header);
                self.out.extend_from_slice(&[0; 24]);
            } else {
                self.out.extend_from_slice(&[0; 40]);
            }
        }
        // One leaf B-tree node allocated at full size.
        let tree_at = self.here();
        self.out.extend_from_slice(b"TREE");
        self.out.extend_from_slice(&[0, 0]);
        u16le(&mut self.out, u16::from(!children.is_empty()));
        u64le(&mut self.out, UNDEF);
        u64le(&mut self.out, UNDEF);
        let mut body = Vec::new();
        u64le(&mut body, 0);
        if !children.is_empty() {
            u64le(&mut body, snod_at);
            u64le(&mut body, *offsets.last().unwrap());
        }
        body.resize((2 * INTERNAL_K + 1) * 8 + 2 * INTERNAL_K * 8, 0);
        self.out.extend_from_slice(&body);
        let mut table = Vec::new();
        u64le(&mut table, tree_at);
        u64le(&mut table, heap_at);
        let mut messages = vec![(0x0011u16, table)];
        for (name, attr) in &group.attrs {
            let body = self.attribute(name, attr);
            messages.push((0x000C, body));
        }
        self.object_header(messages)
    }
}

pub fn write(root: &Group) -> Vec<u8> {
    let mut texts = Vec::new();
    collect_texts(root, &mut texts);
    texts.dedup();
    let mut unique: Vec<Vec<u8>> = Vec::new();
    for text in texts {
        if !unique.iter().any(|t| t == text.as_bytes()) {
            unique.push(text.into_bytes());
        }
    }
    let mut w = Writer {
        out: vec![0u8; 96],
        heap_objects: unique,
        heap_address: 0,
    };
    // Global heap collection (at least 4096 bytes, as the library allocates).
    w.heap_address = w.here();
    let mut collection = Vec::new();
    for (index, object) in w.heap_objects.iter().enumerate() {
        u16le(&mut collection, index as u16 + 1);
        u16le(&mut collection, 1);
        u32le(&mut collection, 0);
        u64le(&mut collection, object.len() as u64);
        collection.extend_from_slice(object);
        pad8(&mut collection);
    }
    let size = (16 + collection.len() + 16).max(4096);
    let free = size - 16 - collection.len();
    u16le(&mut collection, 0);
    u16le(&mut collection, 0);
    u32le(&mut collection, 0);
    u64le(&mut collection, free as u64);
    collection.resize(size - 16, 0);
    w.out.extend_from_slice(b"GCOL");
    w.out.extend_from_slice(&[1, 0, 0, 0]);
    u64le(&mut w.out, size as u64);
    w.out.extend_from_slice(&collection);
    let root_at = w.group(root);
    let eof = w.here();
    let mut sb = Vec::new();
    sb.extend_from_slice(b"\x89HDF\r\n\x1a\n");
    sb.extend_from_slice(&[0, 0, 0, 0, 0, 8, 8, 0]);
    u16le(&mut sb, LEAF_K as u16);
    u16le(&mut sb, INTERNAL_K as u16);
    u32le(&mut sb, 0);
    u64le(&mut sb, 0);
    u64le(&mut sb, UNDEF);
    u64le(&mut sb, eof);
    u64le(&mut sb, UNDEF);
    // Root symbol table entry (no cached scratch data).
    u64le(&mut sb, 0);
    u64le(&mut sb, root_at);
    u32le(&mut sb, 0);
    u32le(&mut sb, 0);
    sb.extend_from_slice(&[0; 16]);
    assert_eq!(sb.len(), 96);
    w.out[..96].copy_from_slice(&sb);
    w.out
}
