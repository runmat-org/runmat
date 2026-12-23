# runmat-canonical-codec

`runmat-canonical-codec` encodes serde types as canonical CBOR, so the same value always produces the same bytes, and decodes bytes from untrusted sources within explicit limits. Each encoding starts with a caller-chosen prefix (ending in a NUL byte) and domain string, so bytes written for one contract never decode as another. `CanonicalLimits` bounds the encoded size, collection lengths, string lengths and nesting depth; decoding rejects input that exceeds them or is not in canonical form. Floats round-trip exactly, including negative zero. The crate also streams an encoding to a sink without storing it (for hashing), profiles the memory an encode or decode will need before doing it, and accepts a cancellation check. RunMat's runtime, execution runner and node agent use it for the records they store, hash and send between processes.

This crate is part of the RunMat runtime; most users want the `runmat` CLI or the `runmat` npm package instead. Its API is not stable for outside use.

## Usage

```rust
use std::collections::BTreeMap;
use runmat_canonical_codec::{decode_contract, encode_contract, CanonicalLimits};
use serde::{Deserialize, Serialize};

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Record {
    values: BTreeMap<String, f64>,
}

const PREFIX: &[u8] = b"example-record/v1\0";
const DOMAIN: &str = "example.record/v1";
// encoded bytes, collection items, string bytes, nesting depth
const LIMITS: CanonicalLimits = CanonicalLimits::new(4096, 32, 128, 8);

let record = Record { values: BTreeMap::from([("a".into(), -0.0), ("b".into(), 2.0)]) };
let bytes = encode_contract(PREFIX, DOMAIN, &record, LIMITS).unwrap();
let decoded: Record = decode_contract(PREFIX, DOMAIN, &bytes, LIMITS).unwrap();
assert_eq!(decoded, record);
assert_eq!(encode_contract(PREFIX, DOMAIN, &decoded, LIMITS).unwrap(), bytes);
```

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs, locally and on clusters.

- Product page: https://runmat.com
- Docs: https://runmat.com/docs
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
