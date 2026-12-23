use super::parse_source_sha256;

#[test]
fn source_digest_parser_requires_exact_sha256_hex() {
    assert_eq!(parse_source_sha256(&"ab".repeat(32)).unwrap(), [0xab; 32]);
    assert!(parse_source_sha256("").is_err());
    assert!(parse_source_sha256(&"zz".repeat(32)).is_err());
}
