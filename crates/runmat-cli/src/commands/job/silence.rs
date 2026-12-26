//! Tells the person who follows a run that its machine has stopped answering, and when it answers
//! again.

use std::time::Duration;

use chrono::{DateTime, Local, Utc};
use runmat_server_client::execution::RunResponse;
use tokio::time::Instant;

/// A main program that lives gives a sign of life more often than this.
const SILENCE: Duration = Duration::from_secs(2 * 60);
/// After a longer pause between two answers of the server, the time counts from the start. The
/// machine may not have reached the server either.
const GAP: Duration = Duration::from_secs(30);

/// What Ctrl-C does in the command that follows the run.
#[derive(Clone, Copy)]
pub(crate) enum CtrlC {
    Cancels,
    Detaches,
}

#[derive(Debug, PartialEq)]
enum Notice {
    Silent(DateTime<Utc>),
    Answers,
}

/// Follows the last sign of life of one run. It measures the silence itself, because the clocks of
/// this computer and the server may differ.
pub(crate) struct Silence {
    ctrl_c: CtrlC,
    json: bool,
    last: Option<DateTime<Utc>>,
    since: Instant,
    seen: Instant,
    told: bool,
}

impl Silence {
    pub(crate) fn new(ctrl_c: CtrlC, json: bool) -> Self {
        let now = Instant::now();
        Self {
            ctrl_c,
            json,
            last: None,
            since: now,
            seen: now,
            told: false,
        }
    }

    /// Takes the newest state of a run that has not ended.
    pub(super) fn observe(&mut self, run: &RunResponse) {
        if let Some(notice) = self.notice(run.last_heard_at, Instant::now()) {
            eprintln!("{}", self.line(&notice, &run.id));
        }
    }

    fn notice(&mut self, heard: Option<DateTime<Utc>>, now: Instant) -> Option<Notice> {
        let heard = heard?;
        let gap = now.duration_since(self.seen) > GAP;
        self.seen = now;
        if self.last != Some(heard) {
            self.last = Some(heard);
            self.since = now;
            return std::mem::take(&mut self.told).then_some(Notice::Answers);
        }
        if gap {
            self.since = now;
        }
        if self.told || now.duration_since(self.since) < SILENCE {
            return None;
        }
        self.told = true;
        Some(Notice::Silent(heard))
    }

    fn line(&self, notice: &Notice, run_id: &str) -> String {
        match (notice, self.json) {
            (Notice::Silent(heard), true) => serde_json::json!({
                "event": "machine-silent", "runId": run_id, "lastHeardAt": heard,
            })
            .to_string(),
            (Notice::Answers, true) => {
                serde_json::json!({"event": "machine-answers", "runId": run_id}).to_string()
            }
            (Notice::Silent(heard), false) => {
                let cancel = match self.ctrl_c {
                    CtrlC::Cancels => "Press Ctrl-C to cancel it.".into(),
                    CtrlC::Detaches => {
                        format!("To cancel it, use `runmat job cancel {run_id}`.")
                    }
                };
                format!(
                    "The machine of this run hasn't answered since {}. The run may still be going on there. {cancel}",
                    heard.with_timezone(&Local).format("%H:%M")
                )
            }
            (Notice::Answers, false) => "The machine answers again.".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(second: i64) -> Option<DateTime<Utc>> {
        DateTime::from_timestamp(1_600_000_000 + second, 0)
    }

    /// Asks every second from `from` to `to` and returns what is told, with its second.
    fn ask(
        silence: &mut Silence,
        begin: Instant,
        seconds: std::ops::RangeInclusive<u64>,
        heard: Option<DateTime<Utc>>,
    ) -> Vec<(u64, Notice)> {
        seconds
            .filter_map(|second| {
                let now = begin + Duration::from_secs(second);
                silence.notice(heard, now).map(|notice| (second, notice))
            })
            .collect()
    }

    #[test]
    fn a_server_that_sends_no_sign_of_life_causes_no_line() {
        let mut silence = Silence::new(CtrlC::Detaches, false);
        assert_eq!(ask(&mut silence, Instant::now(), 0..=1000, None), []);
    }

    #[test]
    fn silence_is_told_once_after_two_minutes_and_again_when_it_comes_back() {
        let mut silence = Silence::new(CtrlC::Detaches, false);
        let begin = Instant::now();
        let first = at(0).unwrap();
        assert_eq!(ask(&mut silence, begin, 0..=119, at(0)), []);
        assert_eq!(
            ask(&mut silence, begin, 120..=600, at(0)),
            [(120, Notice::Silent(first))]
        );
        assert_eq!(
            ask(&mut silence, begin, 601..=700, at(601)),
            [(601, Notice::Answers)]
        );
        assert_eq!(
            ask(&mut silence, begin, 701..=900, at(601)),
            [(721, Notice::Silent(at(601).unwrap()))]
        );
        assert_eq!(
            ask(&mut silence, begin, 901..=901, at(901)),
            [(901, Notice::Answers)]
        );
    }

    #[test]
    fn a_machine_that_answers_in_time_causes_no_line() {
        let mut silence = Silence::new(CtrlC::Detaches, false);
        let begin = Instant::now();
        for round in 0..10 {
            let seconds = round * 119..=round * 119 + 118;
            assert_eq!(ask(&mut silence, begin, seconds, at(round as i64)), []);
        }
    }

    #[test]
    fn an_outage_of_the_server_is_no_silence_of_the_machine() {
        let mut silence = Silence::new(CtrlC::Detaches, false);
        let begin = Instant::now();
        assert_eq!(ask(&mut silence, begin, 0..=10, at(0)), []);
        assert_eq!(ask(&mut silence, begin, 300..=419, at(0)), []);
        assert_eq!(
            ask(&mut silence, begin, 420..=420, at(0)),
            [(420, Notice::Silent(at(0).unwrap()))]
        );
    }

    #[test]
    fn the_line_says_how_to_cancel_in_this_command() {
        let heard = at(0).unwrap();
        let time = heard.with_timezone(&Local).format("%H:%M");
        let silent = Notice::Silent(heard);
        let start = format!(
            "The machine of this run hasn't answered since {time}. The run may still be going on there."
        );
        let cancels = Silence::new(CtrlC::Cancels, false);
        assert_eq!(
            cancels.line(&silent, "run"),
            format!("{start} Press Ctrl-C to cancel it.")
        );
        let detaches = Silence::new(CtrlC::Detaches, false);
        assert_eq!(
            detaches.line(&silent, "run"),
            format!("{start} To cancel it, use `runmat job cancel run`.")
        );
        assert_eq!(
            detaches.line(&Notice::Answers, "run"),
            "The machine answers again."
        );
    }

    #[test]
    fn json_output_gets_events() {
        let silence = Silence::new(CtrlC::Detaches, true);
        let event = |notice| {
            serde_json::from_str::<serde_json::Value>(&silence.line(&notice, "run")).unwrap()
        };
        assert_eq!(
            event(Notice::Silent(at(0).unwrap())),
            serde_json::json!({
                "event": "machine-silent", "runId": "run", "lastHeardAt": "2020-09-13T12:26:40Z",
            })
        );
        assert_eq!(
            event(Notice::Answers),
            serde_json::json!({"event": "machine-answers", "runId": "run"})
        );
    }
}
