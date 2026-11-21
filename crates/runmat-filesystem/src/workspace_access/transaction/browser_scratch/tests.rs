use super::*;
use crate::{FsResourceLease, FsResourceRevision};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst},
    Arc,
};

#[derive(Default)]
struct Probe {
    opened: AtomicUsize,
    maximum_read: AtomicUsize,
    maximum_write: AtomicUsize,
    flushes: AtomicUsize,
    closes: AtomicUsize,
}

struct Lease {
    live: AtomicBool,
    revision: AtomicU64,
}

impl FsResourceLease for Lease {
    fn contract(&self) -> FsResourceContract {
        FsResourceContract {
            revision: FsResourceRevision::for_provider(
                "browser-workspace-scratch-test",
                &self.revision.load(SeqCst).to_le_bytes(),
            ),
            opened_input_handle: Some(FsFilePayloadContract::CallerOwnedBuffer),
            opened_output_handle: Some(FsFilePayloadContract::CallerOwnedBuffer),
        }
    }

    fn is_valid(&self) -> bool {
        self.live.load(SeqCst)
    }
}

struct FakeBacking {
    probe: Arc<Probe>,
    extent: Vec<u8>,
    lease: Option<Arc<Lease>>,
    retire_during_read: Option<Arc<Lease>>,
}

impl ScratchBacking for FakeBacking {
    fn resource_lease(&self) -> Option<FsResourceLeaseHandle> {
        self.lease
            .as_ref()
            .map(|lease| FsResourceLeaseHandle::Owned(lease.clone()))
    }

    fn existing_extent(&self) -> io::Result<u64> {
        self.probe.opened.fetch_add(1, SeqCst);
        Ok(self.extent.len() as u64)
    }

    fn read_at(&mut self, offset: u64, output: &mut [u8]) -> io::Result<usize> {
        let offset = offset as usize;
        self.probe.maximum_read.fetch_max(output.len(), SeqCst);
        output.copy_from_slice(&self.extent[offset..offset + output.len()]);
        if let Some(lease) = self.retire_during_read.take() {
            lease.live.store(false, SeqCst);
        }
        Ok(output.len())
    }

    fn write_at(&mut self, offset: u64, input: &[u8]) -> io::Result<usize> {
        let offset = offset as usize;
        self.probe.maximum_write.fetch_max(input.len(), SeqCst);
        self.extent
            .resize(self.extent.len().max(offset + input.len()), 0);
        self.extent[offset..offset + input.len()].copy_from_slice(input);
        Ok(input.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.probe.flushes.fetch_add(1, SeqCst);
        Ok(())
    }

    fn close(self: Box<Self>) -> io::Result<()> {
        self.probe.closes.fetch_add(1, SeqCst);
        Ok(())
    }
}

fn fixture() -> (FakeBacking, Arc<Probe>, Arc<Lease>) {
    let probe = Arc::new(Probe::default());
    let lease = Arc::new(Lease {
        live: AtomicBool::new(true),
        revision: AtomicU64::new(1),
    });
    (
        FakeBacking {
            probe: probe.clone(),
            extent: Vec::new(),
            lease: Some(lease.clone()),
            retire_during_read: None,
        },
        probe,
        lease,
    )
}

#[test]
fn selected_scratch_copies_bounded_windows_and_retires_exact_backing() {
    const PART: usize = MAX_WORKSPACE_HOST_PART_BYTES;
    let (backing, probe, lease) = fixture();
    let mut scratch = SelectedScratch::admit(Box::new(backing), (PART + 5) as u64).unwrap();
    let payload = (0..PART + 5)
        .map(|index| (index % 251) as u8)
        .collect::<Vec<_>>();
    assert_eq!(scratch.write_at(0, &payload).unwrap(), PART);
    assert!(scratch.write_at((PART + 1) as u64, b"x").is_err());
    assert_eq!(scratch.write_at(PART as u64, &payload[PART..]).unwrap(), 5);
    assert_eq!(scratch.extent().unwrap(), (PART + 5) as u64);
    assert!(scratch.write_at((PART + 5) as u64, b"x").is_err());
    scratch.flush().unwrap();

    let mut received = vec![0; payload.len()];
    assert_eq!(scratch.read_at(0, &mut received).unwrap(), PART);
    assert_eq!(
        scratch.read_at(PART as u64, &mut received[PART..]).unwrap(),
        5
    );
    assert_eq!(
        scratch.read_at((PART + 5) as u64, &mut received).unwrap(),
        0
    );
    assert_eq!(received, payload);
    assert_eq!(probe.maximum_write.load(SeqCst), PART);
    assert_eq!(probe.maximum_read.load(SeqCst), PART);

    // A replacement contract cannot reactivate the old handle even when
    // the lease owner still reports its generic service as healthy.
    lease.revision.store(2, SeqCst);
    assert_eq!(
        scratch.flush().unwrap_err().kind(),
        ErrorKind::PermissionDenied
    );
    assert_eq!(probe.flushes.load(SeqCst), 1);
    scratch.retire().unwrap();
    drop(scratch);
    assert_eq!(probe.closes.load(SeqCst), 1);
}

#[test]
fn scratch_admission_refuses_missing_lease_and_clears_a_canceled_read() {
    let (mut unissued, probe, _) = fixture();
    unissued.lease = None;
    assert_eq!(
        SelectedScratch::admit(Box::new(unissued), 7)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Unsupported,
    );
    assert_eq!(probe.opened.load(SeqCst), 0);
    assert_eq!(probe.closes.load(SeqCst), 1);

    let (mut backing, probe, lease) = fixture();
    backing.retire_during_read = Some(lease.clone());
    let mut scratch = SelectedScratch::admit(Box::new(backing), 7).unwrap();
    assert_eq!(scratch.write_at(0, b"private").unwrap(), 7);
    let mut output = [0xff; 7];
    assert_eq!(
        scratch.read_at(0, &mut output).unwrap_err().kind(),
        ErrorKind::PermissionDenied
    );
    assert_eq!(output, [0; 7]);
    assert_eq!(
        scratch.extent().unwrap_err().kind(),
        ErrorKind::PermissionDenied
    );
    drop(scratch);
    assert_eq!(probe.closes.load(SeqCst), 1);
}
