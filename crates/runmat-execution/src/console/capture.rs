use super::*;

/// The last record of a capture that left out what the program printed after it.
const SHORTENED: &str =
    "\nThis run printed more than a cluster run keeps, so the rest of its output isn't shown.\n";

/// One source's bounded ordered inventory. Overflow permanently rejects the
/// capture: later writes cannot hide a missing write or restore completeness.
/// A capture made by `shortening` ends with a line that says so instead.
pub struct ConsoleCapture {
    limits: ConsoleLimits,
    records: Vec<ConsoleRecord>,
    text_bytes: u64,
    rejected: Option<ConsoleRejection>,
    shortens: bool,
    shortened: bool,
}

impl ConsoleCapture {
    pub fn new(limits: ConsoleLimits) -> Result<Self, ContractError> {
        limits.validate()?;
        Ok(Self {
            limits,
            records: Vec::new(),
            text_bytes: 0,
            rejected: None,
            shortens: false,
            shortened: false,
        })
    }

    /// A capture that `to_retain` closes with one line when the limits are reached.
    pub fn shortening(limits: ConsoleLimits) -> Result<Self, ContractError> {
        let mut capture = Self::new(limits)?;
        capture.shortens = true;
        Ok(capture)
    }

    /// What to retain for a write: the write itself, the closing line, or nothing. The room for
    /// the closing line is kept free from the start, and a write that doesn't fit is left out whole.
    pub fn to_retain<'t>(
        &mut self,
        stream: ConsoleStream,
        text: &'t str,
    ) -> Option<(ConsoleStream, &'t str)> {
        let clears = stream == ConsoleStream::ClearScreen;
        if !self.shortens || (clears && !text.is_empty()) {
            return Some((stream, text));
        }
        if self.shortened {
            return None;
        }
        let bytes = self.text_bytes.saturating_add(text.len() as u64);
        if self.records.len() + 1 < self.limits.max_records as usize
            && bytes.saturating_add(SHORTENED.len() as u64) <= self.limits.max_text_bytes
        {
            return Some((stream, text));
        }
        if clears {
            return None;
        }
        self.shortened = true;
        let open_line = self
            .records
            .last()
            .is_some_and(|last| !last.text.is_empty() && !last.text.ends_with('\n'));
        Some((
            ConsoleStream::Stderr,
            if open_line {
                SHORTENED
            } else {
                SHORTENED.trim_start()
            },
        ))
    }

    pub fn limits(&self) -> ConsoleLimits {
        self.limits
    }
    pub fn text_bytes(&self) -> u64 {
        self.text_bytes
    }

    pub fn records(&self) -> &[ConsoleRecord] {
        &self.records
    }

    pub fn rejected(&self) -> Option<ConsoleRejection> {
        self.rejected
    }

    /// Reject the original source controls before a shared owner admits a
    /// retained allocation. This preserves sticky source-overflow evidence.
    pub fn check_borrowed_record(
        &mut self,
        stream: ConsoleStream,
        text: &str,
    ) -> Result<(), ContractError> {
        self.precheck(stream, text)
    }

    pub fn push(&mut self, stream: ConsoleStream, text: String) -> Result<(), ContractError> {
        self.precheck(stream, &text)?;
        self.reserve_record()?;
        self.push_prechecked(stream, text);
        Ok(())
    }

    /// Reject a borrowed write before allocating its retained text. A host
    /// must not clone an oversized or already-rejected record first.
    pub fn push_borrowed(
        &mut self,
        stream: ConsoleStream,
        text: &str,
    ) -> Result<(), ContractError> {
        self.precheck(stream, text)?;
        self.reserve_record()?;
        let mut retained = String::new();
        retained
            .try_reserve_exact(text.len())
            .map_err(|_| ContractError::invalid("console capture", "text allocation failed"))?;
        retained.push_str(text);
        self.push_prechecked(stream, retained);
        Ok(())
    }

    fn precheck(&mut self, stream: ConsoleStream, text: &str) -> Result<(), ContractError> {
        if let Some(limit) = self.rejected {
            return Err(limit_error(limit, self.limits));
        }
        if stream == ConsoleStream::ClearScreen && !text.is_empty() {
            self.rejected = Some(ConsoleRejection::InvalidControlRecord);
            return Err(limit_error(
                ConsoleRejection::InvalidControlRecord,
                self.limits,
            ));
        }
        let limit = if self.records.len() >= self.limits.max_records as usize {
            Some(ConsoleRejection::RecordLimit)
        } else if self
            .text_bytes
            .checked_add(text.len() as u64)
            .is_none_or(|bytes| bytes > self.limits.max_text_bytes)
        {
            Some(ConsoleRejection::TextByteLimit)
        } else {
            None
        };
        if let Some(limit) = limit {
            self.rejected = Some(limit);
            return Err(limit_error(limit, self.limits));
        }
        Ok(())
    }

    fn push_prechecked(&mut self, stream: ConsoleStream, text: String) {
        self.text_bytes += text.len() as u64;
        self.records.push(ConsoleRecord {
            sequence: self.records.len() as u64 + 1,
            stream,
            text: text.into_boxed_str(),
        });
    }

    fn reserve_record(&mut self) -> Result<(), ContractError> {
        if self.records.len() == self.records.capacity() {
            // Lazy exact growth matches the per-record owner's geometric
            // capacity quote, including the first record of a quiet source.
            let next = (self.records.len() + 1)
                .next_power_of_two()
                .min(self.limits.max_records as usize);
            self.records
                .try_reserve_exact(next - self.records.len())
                .map_err(|_| {
                    ContractError::invalid("console capture", "record allocation failed")
                })?;
        }
        Ok(())
    }

    /// Move the original inventory, retaining a rejected prefix even if the
    /// program otherwise returned successfully. No transcript clone is needed.
    pub fn finish(self, completed: bool) -> ConsoleTranscript {
        ConsoleTranscript {
            schema_version: CONSOLE_TRANSCRIPT_SCHEMA_VERSION,
            source_receipt: None,
            limits: self.limits,
            // Seal by moving the original inventory. Quiet completed sources
            // must not retain every pre-admitted record slot for the root's
            // lifetime. Pending reservations cover this bounded shrink.
            records: self.records.into_boxed_slice().into_vec(),
            text_bytes: self.text_bytes,
            completion: match self.rejected {
                Some(reason) => ConsoleCompletion::Rejected { reason },
                None if completed => ConsoleCompletion::Complete,
                None => ConsoleCompletion::Interrupted,
            },
        }
    }
}

fn limit_error(limit: ConsoleRejection, limits: ConsoleLimits) -> ContractError {
    let (field, limit) = match limit {
        ConsoleRejection::InvalidControlRecord => {
            return ContractError::invalid("console record", "clear screen carries text")
        }
        ConsoleRejection::RecordLimit => ("console records", u64::from(limits.max_records)),
        ConsoleRejection::TextByteLimit => ("console UTF-8 bytes", limits.max_text_bytes),
    };
    ContractError::Limit { field, limit }
}

#[cfg(test)]
mod borrowed_tests {
    use super::*;

    #[test]
    fn sealing_releases_unused_slots_without_cloning_or_losing_records() {
        let limits = ConsoleLimits {
            max_records: 4096,
            max_text_bytes: 1024,
        };
        let empty = ConsoleCapture::new(limits).unwrap().finish(true);
        assert_eq!(empty.records.capacity(), 0);
        let mut capture = ConsoleCapture::new(limits).unwrap();
        assert_eq!(capture.records.capacity(), 0);
        capture
            .push(ConsoleStream::Stdout, "original".into())
            .unwrap();
        let transcript = capture.finish(false);
        assert_eq!(transcript.records.len(), 1);
        assert_eq!(transcript.records.capacity(), 1);
        assert_eq!(transcript.records[0].text.as_ref(), "original");
        assert_eq!(transcript.completion(), ConsoleCompletion::Interrupted);
        transcript.validate().unwrap();
        let receipt = transcript.receipt().unwrap();
        let decoded: ConsoleTranscript =
            serde_json::from_slice(&serde_json::to_vec(&transcript).unwrap()).unwrap();
        assert_eq!(decoded.records.capacity(), decoded.records.len());
        assert_eq!(decoded.receipt().unwrap(), receipt);
    }

    fn retain(capture: &mut ConsoleCapture, stream: ConsoleStream, text: &str) {
        if let Some((stream, text)) = capture.to_retain(stream, text) {
            capture.push_borrowed(stream, text).unwrap();
        }
    }

    #[test]
    fn a_shortening_capture_ends_with_one_line_when_the_records_are_used_up() {
        let limits = ConsoleLimits {
            max_records: 4,
            max_text_bytes: 1000,
        };
        for (writes, shortened) in [(3, false), (4, true), (5000, true)] {
            let mut capture = ConsoleCapture::shortening(limits).unwrap();
            for _ in 0..writes {
                retain(&mut capture, ConsoleStream::Stdout, "step\n");
            }
            retain(&mut capture, ConsoleStream::ClearScreen, "");
            let transcript = capture.finish(true);
            transcript.validate().unwrap();
            assert_eq!(transcript.completion(), ConsoleCompletion::Complete);
            let mut expected = vec!["step\n"; 3];
            if shortened {
                expected.push(SHORTENED.trim_start());
            }
            let texts = transcript.records().iter().map(|r| r.text.as_ref());
            assert_eq!(texts.collect::<Vec<_>>(), expected);
        }
    }

    #[test]
    fn a_shortening_capture_leaves_out_a_whole_write_that_does_not_fit() {
        let limits = ConsoleLimits {
            max_records: 100,
            max_text_bytes: 10 + SHORTENED.len() as u64,
        };
        let mut capture = ConsoleCapture::shortening(limits).unwrap();
        retain(&mut capture, ConsoleStream::Stdout, "λλλλλ");
        assert_eq!(capture.text_bytes(), 10);
        retain(&mut capture, ConsoleStream::Stdout, &"λ".repeat(1000));
        retain(&mut capture, ConsoleStream::Stdout, "a");
        let transcript = capture.finish(true);
        transcript.validate().unwrap();
        assert_eq!(transcript.completion(), ConsoleCompletion::Complete);
        assert_eq!(transcript.records().len(), 2);
        // The line starts on its own even if the last text has no line end.
        assert_eq!(transcript.records()[1].text.as_ref(), SHORTENED);
        assert_eq!(transcript.records()[1].stream, ConsoleStream::Stderr);
    }

    #[test]
    fn a_shortening_capture_still_rejects_an_invalid_control_record() {
        let mut capture = ConsoleCapture::shortening(ConsoleLimits::CLUSTER_RUN).unwrap();
        let (stream, text) = capture.to_retain(ConsoleStream::ClearScreen, "x").unwrap();
        assert!(capture.push_borrowed(stream, text).is_err());
        assert_eq!(
            capture.rejected(),
            Some(ConsoleRejection::InvalidControlRecord)
        );
    }

    #[test]
    fn oversized_borrowed_text_rejects_before_retention_and_remains_sticky() {
        let mut capture = ConsoleCapture::new(ConsoleLimits {
            max_records: 1,
            max_text_bytes: 2,
        })
        .unwrap();
        let source = "borrowed text that cannot fit";
        assert!(capture
            .push_borrowed(ConsoleStream::Stdout, source)
            .is_err());
        assert_eq!(capture.rejected(), Some(ConsoleRejection::TextByteLimit));
        assert!(capture.records().is_empty());
        assert_eq!(capture.text_bytes(), 0);
        assert!(capture.push_borrowed(ConsoleStream::Stdout, "ok").is_err());
        assert!(capture.records().is_empty());
    }
}
