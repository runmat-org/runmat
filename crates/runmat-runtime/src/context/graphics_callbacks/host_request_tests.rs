use super::*;

#[test]
fn queued_rejection_and_ticket_drop_never_publish() {
    let (reply, ticket) = HostReply::new();
    reply.reject_queued(GraphicsCallbackHostFailure::Retired);
    assert_eq!(
        ticket.disposition(),
        GraphicsCallbackDisposition::NotPublished
    );
    assert_eq!(
        futures::executor::block_on(ticket),
        Err(GraphicsCallbackHostFailure::Retired)
    );

    let (reply, mut ticket) = HostReply::new();
    assert_eq!(ticket.abandon(), GraphicsCallbackDisposition::NotPublished);
    reply.reject_queued(GraphicsCallbackHostFailure::Retired);
    assert_eq!(
        ticket.disposition(),
        GraphicsCallbackDisposition::NotPublished
    );
    assert!(!reply.begin());
}
