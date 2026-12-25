use super::*;

#[test]
fn reused_sample_workspace_discards_invalid_old_bytes_before_utf8_access() {
    let mut workspace = ExactHostEffectBytes::test_buffer(16);
    workspace.append(&[0xff]).expect("previous invalid bytes");
    let mut samples = SampleRows::new(Some(workspace));
    samples.push(3, "1,2").expect("fresh sample");
    let line = samples.lines[0];
    assert_eq!(line.number, 3);
    assert_eq!(&samples.text.as_str()[line.start..line.end], "1,2");
}
