use runmat_test::event::TestEvent;
use runmat_test::result::RunResult;

use super::{RenderedReport, Reporter};
use crate::RunnerResult;

#[derive(Default)]
pub struct TapReporter {
    original: bool,
    process_output: super::process_output::ProcessOutputReports,
}

impl TapReporter {
    pub fn original_format() -> Self {
        Self {
            original: true,
            ..Self::default()
        }
    }
}

impl Reporter for TapReporter {
    fn event(&mut self, event: &TestEvent) -> RunnerResult<()> {
        self.process_output.observe(event);
        Ok(())
    }

    fn finish(&mut self, result: &RunResult) -> RunnerResult<RenderedReport> {
        let header = if self.original {
            ""
        } else {
            "TAP version 13\n"
        };
        let mut tap = format!("{header}1..{}\n", result.tests.len());
        for (index, test) in result.tests.iter().enumerate() {
            tap.push_str(&format!(
                "{} {} - {}\n",
                if test.state.is_success() {
                    "ok"
                } else {
                    "not ok"
                },
                index + 1,
                test.report_identity
                    .as_ref()
                    .map(runmat_test::result::TestReportIdentity::human_label)
                    .unwrap_or_else(|| test.test_id.as_str().to_owned())
                    .replace(['\n', '\r'], " ")
            ));
        }
        tap.push_str(&self.process_output.tap());
        Ok(RenderedReport {
            name: "test-results.tap".into(),
            media_type: "application/tap".into(),
            bytes: tap.into_bytes(),
        })
    }
}
