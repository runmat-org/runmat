//! A single Linux descriptor packet on the existing private request socket.
//! Callers own the adjoining bounded frame and the meanings of its handles.

use super::{BlockingControl, ControlConnection, ControlWriter};
use rustix::fd::{AsFd, BorrowedFd};
use rustix::net::{
    recvmsg, sendmsg, sockopt::socket_peercred, RecvAncillaryBuffer, RecvAncillaryMessage,
    RecvFlags, ReturnFlags, SendAncillaryBuffer, SendAncillaryMessage, SendFlags,
};
use std::{
    fs::File,
    io::{self, IoSlice, IoSliceMut},
    mem::MaybeUninit,
    time::Duration,
};

pub const MAX_CONTROL_DESCRIPTORS: usize = 64;
const DESCRIPTOR_MARKER: [u8; 1] = [0xd3];

impl ControlConnection {
    /// Only the directly owned child may receive a private descriptor grant.
    /// Authenticate both independently connected sockets before initial bytes.
    pub fn check_exact_linux_child(&self, child_pid: u32) -> io::Result<()> {
        check_peer(&self.reader.0, child_pid)?;
        check_peer(
            self.writer.0.as_ref().ok_or(io::ErrorKind::BrokenPipe)?,
            child_pid,
        )
    }
}

impl ControlWriter {
    /// Send one ordered descriptor packet after its ordinary metadata frame.
    /// This method must have exclusive use of the writer through completion.
    pub async fn send_linux_descriptors(
        &mut self,
        child_pid: u32,
        descriptors: &[BorrowedFd<'_>],
    ) -> io::Result<()> {
        check_count(descriptors.len())?;
        let stream = self.0.as_ref().ok_or(io::ErrorKind::BrokenPipe)?;
        check_peer(stream, child_pid)?;
        stream
            .async_io(tokio::io::Interest::WRITABLE, || {
                let mut backing = [MaybeUninit::uninit();
                    rustix::cmsg_space!(ScmRights(MAX_CONTROL_DESCRIPTORS))];
                let mut control = SendAncillaryBuffer::new(&mut backing);
                if !control.push(SendAncillaryMessage::ScmRights(descriptors)) {
                    return Err(protocol("private descriptor packet exceeds its bound"));
                }
                let bytes = sendmsg(
                    stream,
                    &[IoSlice::new(&DESCRIPTOR_MARKER)],
                    &mut control,
                    SendFlags::NOSIGNAL | SendFlags::DONTWAIT,
                )
                .map_err(io::Error::from)?;
                if bytes != DESCRIPTOR_MARKER.len() {
                    return Err(protocol(
                        "private descriptor packet was not sent exactly once",
                    ));
                }
                Ok(())
            })
            .await
    }
}

impl BlockingControl {
    pub fn check_exact_linux_parent(&self) -> io::Result<()> {
        self.selected_parent().map(|_| ())
    }

    fn selected_parent(&self) -> io::Result<rustix::process::Pid> {
        let parent = rustix::process::getppid()
            .ok_or_else(|| protocol("private descriptor bootstrap lacks its parent process"))?;
        let parent_pid = parent.as_raw_nonzero().get() as u32;
        check_peer(&self.reader, parent_pid)?;
        check_peer(&self.writer, parent_pid)?;
        Ok(parent)
    }

    /// Receive descriptors only from the process that directly spawned this
    /// child. Read the metadata frame first using an unbuffered reader.
    pub fn receive_linux_descriptors(
        &mut self,
        expected: usize,
        wait: Duration,
    ) -> io::Result<Vec<File>> {
        check_count(expected)?;
        if wait.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        let parent = self.selected_parent()?;
        let previous = self.reader.read_timeout()?;
        self.reader.set_read_timeout(Some(wait))?;
        let result = receive(&self.reader, expected);
        self.reader.set_read_timeout(previous)?;
        if rustix::process::getppid() != Some(parent) {
            return Err(protocol(
                "private descriptor bootstrap lost its original parent",
            ));
        }
        result
    }
}

fn receive(stream: &super::BlockingControlReader, expected: usize) -> io::Result<Vec<File>> {
    let mut backing =
        [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(MAX_CONTROL_DESCRIPTORS))];
    let mut control = RecvAncillaryBuffer::new(&mut backing);
    let mut marker = [0];
    let received = recvmsg(
        stream,
        &mut [IoSliceMut::new(&mut marker)],
        &mut control,
        RecvFlags::CMSG_CLOEXEC,
    )
    .map_err(io::Error::from)?;
    if received.bytes != marker.len()
        || marker != DESCRIPTOR_MARKER
        || received
            .flags
            .intersects(ReturnFlags::TRUNC | ReturnFlags::CTRUNC)
    {
        return Err(protocol("invalid or truncated private descriptor packet"));
    }
    let mut packets = control.drain();
    let Some(RecvAncillaryMessage::ScmRights(descriptors)) = packets.next() else {
        return Err(protocol("private descriptor packet omitted its handles"));
    };
    let descriptors: Vec<File> = descriptors.map(File::from).collect();
    if descriptors.len() != expected || packets.next().is_some() {
        return Err(protocol(
            "private descriptor packet differs from its admitted count",
        ));
    }
    Ok(descriptors)
}

fn check_count(count: usize) -> io::Result<()> {
    if count == 0 || count > MAX_CONTROL_DESCRIPTORS {
        return Err(protocol("invalid private descriptor count"));
    }
    Ok(())
}

fn check_peer(socket: impl AsFd, expected_pid: u32) -> io::Result<()> {
    let peer = socket_peercred(socket).map_err(io::Error::from)?;
    if peer.pid.as_raw_nonzero().get() as u32 != expected_pid
        || peer.uid != rustix::process::geteuid()
    {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "private descriptor socket belongs to a different process",
        ));
    }
    Ok(())
}

fn protocol(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ipc::private_control::{connect_host_blocking, PrivateControlListener};
    use crate::ipc::{read_payload, read_payload_blocking, write_payload, FrameLimits};
    use crate::{HostCommand, StdioPolicy};
    use std::io::Write;

    const PROBE: &str = "RUNMAT_LINUX_DESCRIPTOR_CHILD_TEST";
    const CHILD: &str = "ipc::private_control::linux_descriptors::tests::selected_descriptor_child";
    const LIMITS: FrameLimits = FrameLimits {
        max_message_bytes: 128,
    };

    #[test]
    fn selected_descriptor_child() {
        let Some(mode) = std::env::var_os(PROBE) else {
            return;
        };
        let mut control = connect_host_blocking().unwrap();
        let metadata = read_payload_blocking(&mut control.reader, LIMITS).unwrap();
        assert_eq!(metadata, b"original-directory-packet");
        let received = control.receive_linux_descriptors(2, Duration::from_secs(2));
        if mode != "present" {
            assert!(received.is_err());
            return;
        }
        let files = received.unwrap();
        for (index, file) in files.iter().enumerate() {
            assert!(file.metadata().unwrap().is_dir());
            assert!(rustix::io::fcntl_getfd(file)
                .unwrap()
                .contains(rustix::io::FdFlags::CLOEXEC));
            let fd = rustix::fs::openat2(
                file,
                "proof",
                rustix::fs::OFlags::RDONLY | rustix::fs::OFlags::CLOEXEC,
                rustix::fs::Mode::empty(),
                rustix::fs::ResolveFlags::BENEATH | rustix::fs::ResolveFlags::NO_SYMLINKS,
            )
            .unwrap();
            let mut proof = [0];
            std::io::Read::read_exact(&mut File::from(fd), &mut proof).unwrap();
            assert_eq!(proof, [b'A' + index as u8]);
        }
        // The packet did not consume the next normal frame.
        assert_eq!(
            read_payload_blocking(&mut control.reader, LIMITS).unwrap(),
            b"after"
        );
        control.writer.write_all(&[0, 0, 0, 3]).unwrap();
        control.writer.write_all(b"ack").unwrap();
    }

    #[tokio::test]
    #[ignore = "requires Linux openat2"]
    async fn selected_child_receives_ordered_cloexec_descriptors_over_private_bootstrap() {
        let temp = tempfile::tempdir().unwrap();
        let mut directories = Vec::new();
        for proof in [b'A', b'B'] {
            let path = temp.path().join(char::from(proof).to_string());
            std::fs::create_dir(&path).unwrap();
            std::fs::write(path.join("proof"), [proof]).unwrap();
            directories.push(File::open(path).unwrap());
        }
        for mode in ["present", "short", "missing"] {
            let listener = PrivateControlListener::bind().unwrap();
            let mut command = HostCommand::new(std::env::current_exe().unwrap());
            command.arguments = vec!["--exact".into(), CHILD.into(), "--nocapture".into()];
            command.environment.insert(PROBE.into(), mode.into());
            command.stdio = StdioPolicy::PrivateControl(listener.endpoint().clone());
            let mut child = command.spawn().await.unwrap();
            let child_pid = child.id().unwrap();
            let receipt = tokio::time::timeout(Duration::from_secs(8), async {
                let mut control = listener.accept().await.unwrap();
                assert!(control.check_exact_linux_child(std::process::id()).is_err());
                control.check_exact_linux_child(child_pid).unwrap();
                write_payload(&mut control.writer, b"original-directory-packet", LIMITS)
                    .await
                    .unwrap();
                let descriptors: Vec<_> = directories.iter().map(AsFd::as_fd).collect();
                if mode == "present" {
                    control
                        .writer
                        .send_linux_descriptors(child_pid, &descriptors)
                        .await
                        .unwrap();
                    write_payload(&mut control.writer, b"after", LIMITS)
                        .await
                        .unwrap();
                    assert_eq!(
                        read_payload(&mut control.reader, LIMITS).await.unwrap(),
                        b"ack"
                    );
                } else if mode == "short" {
                    control
                        .writer
                        .send_linux_descriptors(child_pid, &descriptors[..1])
                        .await
                        .unwrap();
                } else {
                    tokio::io::AsyncWriteExt::shutdown(&mut control.writer)
                        .await
                        .unwrap();
                }
                child.wait_and_retire_tree().await.unwrap()
            })
            .await;
            let exit = match receipt {
                Ok(exit) => exit,
                Err(error) => {
                    child.terminate_tree().await.unwrap();
                    panic!("private child descriptor test did not complete: {error}");
                }
            };
            assert!(exit.success);
        }
    }
}
