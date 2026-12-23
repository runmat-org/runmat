use super::*;

#[test]
fn processor_frequency_accepts_only_a_complete_nonzero_kilohertz_record() {
    assert_eq!(
        read_hertz(b"2136001\n".as_slice()).map(NonZeroU64::get),
        Some(2_136_001_000)
    );
    assert_eq!(
        read_hertz(b"2136001\n".as_slice().chain(b"2\n".as_slice())),
        None
    );
    for unavailable in [
        b"".as_slice(),
        b"0\n",
        b"2136001",
        b"2136001 kHz\n",
        b"2136001\n2600000\n",
        b"18446744073709551615\n",
        b"000000000000000000001\n",
        b"00000000000000000000001\n2",
    ] {
        assert_eq!(read_hertz(unavailable), None);
    }
}
