use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, Write},
    path::PathBuf,
};

fn main() -> io::Result<()> {
    println!("cargo:rerun-if-changed=build.rs");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    let mut output = io::BufWriter::new(fs::File::create(out.join("iana_zones.rs"))?);

    writeln!(
        output,
        "pub const TZDB_VERSION: &str = {:?};",
        jiff_tzdb::VERSION.expect("pinned time zone version")
    )?;
    let mut names: Vec<_> = jiff_tzdb::available().collect();
    names.sort_unstable_by_key(|name| name.to_ascii_lowercase());
    let mut rule_index = BTreeMap::new();
    let mut rule_names = Vec::new();
    let mut indexed_names = Vec::new();
    for name in names {
        let (canonical, bytes) = jiff_tzdb::get(name).expect("indexed database entry");
        assert_eq!(name, canonical);
        let index = *rule_index.entry(bytes).or_insert_with(|| {
            let index = rule_names.len();
            rule_names.push(name);
            index
        });
        indexed_names.push((name, index));
    }

    // Compile each distinct TZif payload once. Names remain separate so an
    // alias keeps its wire spelling even when it shares transition rules.
    writeln!(output, "static IANA_RULES: &[TimeZone] = &[")?;
    for name in rule_names {
        writeln!(output, "    jiff::tz::get!({name:?}),")?;
    }
    writeln!(output, "];\nstatic IANA_NAMES: &[(&str, usize)] = &[")?;
    for (name, index) in indexed_names {
        writeln!(output, "    ({name:?}, {index}),")?;
    }
    writeln!(output, "];")?;
    output.flush()
}
