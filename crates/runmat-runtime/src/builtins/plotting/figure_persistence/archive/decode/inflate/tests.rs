use super::*;
use flate2::{write::ZlibEncoder, Compression};
use std::cell::Cell;
use std::io::Write;
use std::rc::Rc;

struct CancelAfterProgress {
    calls: Rc<Cell<usize>>,
}

impl StagedWriteCooperation for CancelAfterProgress {
    async fn completed(&mut self, _work: usize) -> BuiltinResult<()> {
        let call = self.calls.get() + 1;
        self.calls.set(call);
        if call == 3 {
            return Err(
                crate::build_runtime_error("openfig: execution was cancelled")
                    .with_builtin(OPENFIG)
                    .with_identifier("RunMat:Cancelled")
                    .build(),
            );
        }
        Ok(())
    }
}

#[test]
fn incremental_decompression_can_cancel_after_bounded_progress() {
    let payload = (0usize..32 * 1024)
        .map(|index| (index.wrapping_mul(31) % 251) as u8)
        .collect::<Vec<_>>();
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(&payload).expect("compress fixture");
    let stored = encoder.finish().expect("finish fixture");
    let calls = Rc::new(Cell::new(0));
    let mut cooperation = CancelAfterProgress {
        calls: calls.clone(),
    };

    let error = futures::executor::block_on(decompress_payload(
        &stored,
        payload.len(),
        OPENFIG,
        &mut cooperation,
    ))
    .expect_err("output checkpoint cancels after one decompression call");

    assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
    assert_eq!(calls.get(), 3);
}
