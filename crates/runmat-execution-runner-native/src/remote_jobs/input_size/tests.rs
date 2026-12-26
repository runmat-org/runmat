use super::*;
use runmat_execution::value::{InlineValue, StringElement};

const KIB: usize = 1024;

fn graph(lengths: &[usize]) -> PayloadGraph {
    PayloadGraph {
        roots: Vec::new(),
        nodes: lengths
            .iter()
            .map(|&length| GraphNode::Leaf {
                value: ValuePayload::Inline(Box::new(InlineValue::String(StringElement::from(
                    "a".repeat(length),
                )))),
            })
            .collect(),
    }
}

#[test]
fn inputs_above_the_limit_are_named_with_size_and_limit() {
    assert_eq!(too_large(&graph(&[900 * KIB])), None);
    assert_eq!(
        too_large(&graph(&[10, 8 * KIB * KIB])).unwrap(),
        "An input of the parallel task (8.0 MB) is too large to send to a cluster worker. All \
         values of one task together may have at most 1.0 MB. Create the data inside the \
         function instead."
    );
    assert_eq!(
        too_large(&graph(&[900 * KIB, 800 * KIB])).unwrap(),
        "The inputs of the parallel task (1.7 MB together, the largest has 900.0 KB) are too \
         large to send to a cluster worker. All values of one task together may have at most \
         1.0 MB. Create the data inside the function instead."
    );
}

#[test]
fn sizes_that_look_equal_get_more_digits() {
    let mib = 1024 * KIB as u64;
    assert_eq!(sizes(8 * mib, 5 * mib), ("8.0 MB".into(), "5.0 MB".into()));
    assert_eq!(
        sizes(mib + 11 * KIB as u64, mib),
        ("1.01 MB".into(), "1.00 MB".into())
    );
    assert_eq!(
        sizes(8 * 1024 * mib + 1, 8 * 1024 * mib),
        ("8589934593 bytes".into(), "8589934592 bytes".into())
    );
}
