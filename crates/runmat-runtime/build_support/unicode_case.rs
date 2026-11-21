use regex_syntax::hir::{ClassUnicode, ClassUnicodeRange};
use std::{fmt::Write as _, fs, path::Path};

pub(super) fn write_simple_fold_table(path: &Path) {
    let mut source = String::from("const SIMPLE_CASE_FOLD: &[(u32, u32)] = &[\n");
    // Use the same Unicode equivalence classes as the regex matcher. Each
    // nontrivial class maps to its first scalar, so literal matching needs
    // neither a regex compiler nor a second buffer for folded text.
    for scalar in (0..=u32::from(char::MAX)).filter_map(char::from_u32) {
        let mut class = ClassUnicode::new([ClassUnicodeRange::new(scalar, scalar)]);
        class
            .try_case_fold_simple()
            .expect("the runtime build enables regex-syntax unicode-case");
        let first = class.ranges()[0].start();
        if first != scalar {
            writeln!(
                source,
                "    (0x{:X}, 0x{:X}),",
                u32::from(scalar),
                u32::from(first)
            )
            .expect("write Unicode case fold to string");
        }
    }
    source.push_str("];\n");
    fs::write(path, source).expect("write generated Unicode simple case-fold table");
}
