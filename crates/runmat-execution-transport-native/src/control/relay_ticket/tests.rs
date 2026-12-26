use super::*;

struct Sandbox(PathBuf);

impl Sandbox {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("runmat-ticket-{:032x}", rand::random::<u128>()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn ticket() -> RelayTicketAnswer {
    RelayTicketAnswer::Ticket(RelayTicket {
        relay_path: "/relay".into(),
        relay_protocol: "protocol".into(),
        relay_ticket: "secret-ticket".into(),
    })
}

#[test]
fn a_ticket_is_private_used_once_and_never_printed() {
    let sandbox = Sandbox::new();
    let folder = RelayTicketFolder::create(&sandbox.0).unwrap();
    folder.request(2).unwrap();
    assert_eq!(folder.newest_request(0).unwrap().0, Some(2));
    assert!(folder.take_answer(2).unwrap().is_none());
    folder.answer(2, ticket()).unwrap();
    assert!(!folder.is_requested(2));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(folder.path()), 0o700);
        assert_eq!(mode(&folder.path().join("ticket-2.json")), 0o600);
    }
    assert_eq!(folder.take_answer(2).unwrap(), Some(ticket()));
    assert!(folder.take_answer(2).unwrap().is_none());
    assert_eq!(std::fs::read_dir(folder.path()).unwrap().count(), 0);
    assert!(!format!("{:?}", ticket()).contains("secret-ticket"));
}

#[test]
fn a_malformed_answer_is_refused_without_its_content() {
    let sandbox = Sandbox::new();
    let folder = RelayTicketFolder::create(&sandbox.0).unwrap();
    std::fs::write(
        folder.path().join("ticket-3.json"),
        br#"{"secret-ticket":"secret-ticket"}"#,
    )
    .unwrap();
    let error = folder.take_answer(3).unwrap_err().to_string();
    assert!(!error.contains("secret-ticket"), "{error}");
    folder.answer(4, ticket()).unwrap();
    std::fs::rename(
        folder.path().join("ticket-4.json"),
        folder.path().join("ticket-5.json"),
    )
    .unwrap();
    assert!(folder.take_answer(5).is_err());
}

#[test]
fn foreign_requests_are_removed_and_a_number_counts_once() {
    let sandbox = Sandbox::new();
    let folder = RelayTicketFolder::create(&sandbox.0).unwrap();
    let request = |name: &str| folder.path().join(name);
    folder.request(7).unwrap();
    folder.request(9).unwrap();
    std::fs::write(request("request-10.json"), vec![b' '; 5000]).unwrap();
    std::fs::write(request("request-+13.json"), b"{}").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(request("request-9.json"), request("request-14.json")).unwrap();
    let (newest, problem) = folder.newest_request(0).unwrap();
    assert_eq!(newest, Some(9));
    assert!(problem.is_some());
    let (newest, problem) = folder.newest_request(0).unwrap();
    assert_eq!(newest, Some(9));
    assert!(problem.is_none());
    // Number 9 is answered: neither it nor an older one counts again.
    assert_eq!(folder.newest_request(9).unwrap().0, None);
    assert!(!folder.is_requested(7) && !folder.is_requested(9));
}
