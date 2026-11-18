use super::*;
use crate::builtins::deep_learning::model::tensorflow::tests::{bytes, integer, shape, varint};
use runmat_value::NumericStorage;

pub(in crate::builtins::deep_learning::model::tensorflow) const BIAS: &str =
    "dense/bias/.ATTRIBUTES/VARIABLE_VALUE";
pub(in crate::builtins::deep_learning::model::tensorflow) const KERNEL: &str =
    "dense/kernel/.ATTRIBUTES/VARIABLE_VALUE";
const UNRELATED: &str = "dense/unused/.ATTRIBUTES/VARIABLE_VALUE";

fn stored_block(table: &mut Vec<u8>, records: &[(&str, &[u8])]) -> Vec<u8> {
    let offset = table.len();
    let mut previous = "";
    for (key, value) in records {
        let shared = key
            .bytes()
            .zip(previous.bytes())
            .take_while(|(a, b)| a == b)
            .count();
        let suffix = &key.as_bytes()[shared..];
        varint(shared as u64, table);
        varint(suffix.len() as u64, table);
        varint(value.len() as u64, table);
        table.extend_from_slice(suffix);
        table.extend_from_slice(value);
        previous = key;
    }
    table.extend(0u32.to_le_bytes()); // first restart offset
    table.extend(1u32.to_le_bytes()); // restart count
    let size = table.len() - offset;
    table.push(0); // kNoCompression
    let checksum = table::masked_crc32c(&table[offset..]);
    table.extend(checksum.to_le_bytes());
    let mut handle = Vec::new();
    varint(offset as u64, &mut handle);
    varint(size as u64, &mut handle);
    handle
}

fn entry(dtype: u64, dims: &[i64], offset: usize, data: &[u8], slice: bool) -> Vec<u8> {
    let mut out = Vec::new();
    integer(&mut out, 1, dtype);
    shape(&mut out, 2, dims);
    if offset != 0 {
        integer(&mut out, 4, offset as u64);
    }
    integer(&mut out, 5, data.len() as u64);
    varint((6 << 3) | 5, &mut out);
    out.extend(table::masked_crc32c(data).to_le_bytes());
    if slice {
        bytes(&mut out, 7, b"");
    }
    out
}

fn fixture() -> (Vec<u8>, Vec<u8>) {
    let mut version = Vec::new();
    integer(&mut version, 1, 1);
    let mut header = Vec::new();
    integer(&mut header, 1, 1);
    bytes(&mut header, 3, version);
    let bias = [1f32, -0.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    let kernel = [9f64, -0., 5., 6., 7., 8.]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect::<Vec<_>>();
    let bias_record = entry(1, &[2], 0, &bias, false);
    let kernel_record = entry(2, &[3, 2], bias.len(), &kernel, false);
    let unrelated_record = entry(2, &[3, 2], bias.len(), &kernel, true);
    let mut index = Vec::new();
    let first = stored_block(&mut index, &[("", &header), (BIAS, &bias_record)]);
    let second = stored_block(
        &mut index,
        &[(KERNEL, &kernel_record), (UNRELATED, &unrelated_record)],
    );
    let meta = stored_block(&mut index, &[]);
    let indexes = stored_block(&mut index, &[(BIAS, &first), ("e", &second)]);
    let footer = index.len();
    index.extend(meta);
    index.extend(indexes);
    index.resize(footer + 40, 0);
    index.extend(0xdb47_7524_8b80_fb57u64.to_le_bytes());
    (index, [bias, kernel].concat())
}

#[cfg(not(target_arch = "wasm32"))]
pub(in crate::builtins::deep_learning::model::tensorflow) fn feature_checkpoint(
    kernel: [f32; 6],
    bias: [f32; 2],
) -> (Vec<u8>, Vec<u8>) {
    f32_bundle(&[(BIAS, &[2], &bias), (KERNEL, &[3, 2], &kernel)])
}

#[cfg(not(target_arch = "wasm32"))]
pub(in crate::builtins::deep_learning::model::tensorflow) fn f32_bundle(
    tensors: &[(&str, &[i64], &[f32])],
) -> (Vec<u8>, Vec<u8>) {
    let mut version = Vec::new();
    integer(&mut version, 1, 1);
    let mut header = Vec::new();
    integer(&mut header, 1, 1);
    bytes(&mut header, 3, version);
    let mut shard = Vec::new();
    let mut entries = Vec::new();
    for &(key, shape, words) in tensors {
        let offset = shard.len();
        shard.extend(words.iter().copied().flat_map(f32::to_le_bytes));
        entries.push((key, entry(1, shape, offset, &shard[offset..], false)));
    }
    let mut records = vec![("", header.as_slice())];
    records.extend(entries.iter().map(|(key, value)| (*key, value.as_slice())));
    let mut table = Vec::new();
    let data = stored_block(&mut table, &records);
    let meta = stored_block(&mut table, &[]);
    let index = stored_block(&mut table, &[(records.last().unwrap().0, &data)]);
    let footer = table.len();
    table.extend(meta);
    table.extend(index);
    table.resize(footer + 40, 0);
    table.extend(0xdb47_7524_8b80_fb57u64.to_le_bytes());
    (table, shard)
}

#[test]
fn tensor_flow_bundle_validates_index_and_named_native_tensor_extents() {
    // Independent CRC32C check value 0xe3069283, then the on-disk mask.
    assert_eq!(table::masked_crc32c(b"123456789"), 0xc78a_b0e5);
    let (index, shard) = fixture();
    let decoded = Index::decode(&index).unwrap();
    let mut budget = 64;
    let kernel = decoded
        .numeric(&shard, KERNEL, Float::Double, &[3, 2], &mut budget)
        .unwrap();
    assert_eq!(kernel.dims, [3, 2]);
    let NumericStorage::F64(kernel) = kernel.data else {
        panic!("exact double")
    };
    assert_eq!(kernel, [9., 0., 5., 6., 7., 8.]);
    assert_eq!(kernel[1].to_bits(), (-0f64).to_bits());
    let bias = decoded
        .numeric(&shard, BIAS, Float::Single, &[2], &mut budget)
        .unwrap();
    let NumericStorage::F32(bias) = bias.data else {
        panic!("exact single")
    };
    assert_eq!(bias[1].to_bits(), (-0f32).to_bits());
    assert_eq!(budget, 8);
    assert!(decoded
        .numeric(&shard, KERNEL, Float::Double, &[2, 3], &mut budget)
        .is_err());
    assert!(decoded
        .numeric(&shard, KERNEL, Float::Single, &[3, 2], &mut budget)
        .is_err());
    assert!(matches!(
        decoded.numeric(&shard, UNRELATED, Float::Double, &[3, 2], &mut budget),
        Err(Unsupported(
            "partitioned TensorBundle tensors are unsupported"
        ))
    ));
    assert!(decoded
        .numeric(&shard[..8], KERNEL, Float::Double, &[3, 2], &mut budget)
        .is_err());
    let mut changed = shard;
    changed[1] ^= 1;
    assert!(matches!(
        decoded.numeric(&changed, BIAS, Float::Single, &[2], &mut budget),
        Err(Invalid("TensorBundle tensor checksum disagrees"))
    ));
    assert_eq!(budget, 8);
    let mut changed = index;
    changed[4] ^= 1;
    assert!(matches!(
        Index::decode(&changed),
        Err(Invalid("TensorBundle table block checksum disagrees"))
    ));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn tensor_flow_bundle_reads_fixed_members_from_a_single_captured_folder() {
    use crate::builtins::deep_learning::model::file_input::ModelFolderInput;
    use futures::executor::block_on;
    let _provider = runmat_filesystem::provider_override_lock();
    let directory = tempfile::tempdir().unwrap();
    std::fs::create_dir(directory.path().join("variables")).unwrap();
    let (index, shard) = fixture();
    for (path, data) in [(INDEX, index), (NUMERIC_SHARD, shard)] {
        std::fs::write(directory.path().join(path), data).unwrap();
    }
    let source = ModelFolderInput::capture(directory.path(), "TensorBundle fixture").unwrap();
    let index = block_on(source.read(INDEX, MAX_INDEX)).unwrap();
    let view = Index::decode(&index).unwrap();
    // If the shard read recaptured the ambient provider it would not see
    // the checkpoint member prepared above.
    let _other_provider = runmat_filesystem::replace_provider(std::sync::Arc::new(
        runmat_filesystem::MemoryFsProvider::new(),
    ));
    let shard = block_on(source.read(NUMERIC_SHARD, MAX_SHARD)).unwrap();
    let mut budget = 8;
    let bias = view
        .numeric(&shard, BIAS, Float::Single, &[2], &mut budget)
        .unwrap();
    assert!(matches!(bias.data, NumericStorage::F32(bias) if bias[0] == 1.0));
    assert!(block_on(source.read("../not-a-member", 1)).is_err());
    source.check().unwrap();
}
