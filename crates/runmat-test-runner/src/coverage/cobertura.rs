use runmat_test::coverage::{CoverageAggregate, CoverageMetric};
use std::collections::BTreeMap;

use crate::reporter::RenderedReport;

/// Render a Cobertura report. With a `root` folder, each package is the
/// folder of its files relative to `root` (`.` for `root` itself), each
/// filename is relative to `root`, and `<sources>` names `root`.
pub(super) fn render(coverage: &CoverageAggregate, root: Option<&str>) -> RenderedReport {
    let functions = coverage.summary(CoverageMetric::Function);
    let all_lines = coverage
        .files()
        .into_iter()
        .flat_map(|file| lines_for_file(coverage, &file.owner_identity, &file.relative_path))
        .collect::<Vec<_>>();
    let lines_valid = all_lines.len() as u64;
    let lines_covered = all_lines.iter().filter(|(_, hits)| *hits != 0).count() as u64;
    let line_rate = rate(lines_covered, lines_valid);
    let branch_rate = 0.0;
    let mut output = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<coverage version=\"runmat\" lines-valid=\"{}\" lines-covered=\"{}\" line-rate=\"{line_rate:.6}\" branches-valid=\"0\" branches-covered=\"0\" branch-rate=\"{branch_rate:.6}\">\n  {}\n  <packages>\n",
        lines_valid,
        lines_covered,
        match root {
            Some(root) => format!("<sources>\n    <source>{}</source>\n  </sources>", xml(root)),
            None => "<sources/>".to_owned(),
        }
    );
    for file in coverage.files() {
        let lines = lines_for_file(coverage, &file.owner_identity, &file.relative_path);
        let file_rate = rate(
            lines.iter().filter(|(_, hits)| **hits != 0).count() as u64,
            lines.len() as u64,
        );
        let (package, filename) =
            package_and_filename(&file.owner_identity, &file.relative_path, root);
        output.push_str(&format!(
            "    <package name=\"{}\" line-rate=\"{file_rate:.6}\" branch-rate=\"0\">\n      <classes>\n        <class name=\"{}\" filename=\"{}\" line-rate=\"{file_rate:.6}\" branch-rate=\"0\">\n          <methods/>\n          <lines>\n",
            xml(&package),
            xml(&file.relative_path),
            xml(&filename),
        ));
        for (line, hits) in lines {
            output.push_str(&format!(
                "            <line number=\"{}\" hits=\"{}\" branch=\"false\"/>\n",
                line, hits
            ));
        }
        output.push_str("          </lines>\n        </class>\n      </classes>\n    </package>\n");
    }
    output.push_str(&format!(
        "  </packages>\n  <!-- functions-covered={} functions-valid={} -->\n</coverage>\n",
        functions.covered, functions.instrumented
    ));
    super::report("coverage.xml", "application/xml", output)
}

fn lines_for_file(
    coverage: &CoverageAggregate,
    owner_identity: &str,
    relative_path: &str,
) -> BTreeMap<u32, u64> {
    let mut lines = BTreeMap::<u32, u64>::new();
    for site in coverage.sites.iter().filter(|site| {
        site.instrumented
            && site.metric == CoverageMetric::Statement
            && site.owner_identity == owner_identity
            && site.relative_path == relative_path
    }) {
        // A line's hits are the times it ran: the most-executed statement
        // that starts on it, not the sum over the statements it holds.
        let hits = lines.entry(site.start_line).or_default();
        *hits = (*hits).max(coverage.count(site));
    }
    lines
}

/// The package (folder) and filename of a source in the report. With a
/// `root`, a `path:` owner (the absolute folder of the file) becomes the
/// folder relative to `root`, and the filename the path relative to `root`;
/// a folder outside `root` stays absolute. Without a `root`, or for other
/// owners (project packages), the owner identity is the package name.
fn package_and_filename(owner: &str, relative_path: &str, root: Option<&str>) -> (String, String) {
    let (Some(folder), Some(root)) = (owner.strip_prefix("path:"), root) else {
        return (owner.to_owned(), relative_path.to_owned());
    };
    let folder = folder.replace('\\', "/");
    let folder = folder.trim_end_matches('/');
    let root = root.replace('\\', "/");
    let root = root.trim_end_matches('/');
    let relative_folder = if folder == root {
        Some(String::new())
    } else {
        folder.strip_prefix(&format!("{root}/")).map(str::to_owned)
    };
    match relative_folder {
        Some(package) if package.is_empty() => (".".to_owned(), relative_path.to_owned()),
        Some(package) => {
            let filename = format!("{package}/{relative_path}");
            (package, filename)
        }
        None => (folder.to_owned(), format!("{folder}/{relative_path}")),
    }
}

fn rate(covered: u64, valid: u64) -> f64 {
    if valid == 0 {
        0.0
    } else {
        covered as f64 / valid as f64
    }
}

fn xml(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}
