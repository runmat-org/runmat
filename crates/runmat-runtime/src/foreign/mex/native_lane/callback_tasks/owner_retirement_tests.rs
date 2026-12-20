use super::*;

#[test]
fn cancelling_one_idle_owner_retires_only_its_tasks() {
    let tasks = CallbackTasks::new();
    let child = NativeLaneOwner::default();
    let parent = NativeLaneOwner::default();
    for (number, owner) in [(1, &child), (2, &parent)] {
        let id = CallbackTaskId(number);
        let wake = Arc::new(TaskWake {
            id,
            queued: AtomicBool::new(false),
            queue: Arc::clone(&tasks.ready),
        });
        tasks.tasks.borrow_mut().insert(
            id,
            Rc::new(CallbackTask::new(
                (*owner).clone(),
                number,
                Box::pin(futures::future::pending()),
                wake,
            )),
        );
    }
    tasks.cancel_for(&child);
    assert!(!tasks.tasks.borrow().contains_key(&CallbackTaskId(1)));
    assert!(tasks.tasks.borrow().contains_key(&CallbackTaskId(2)));
    assert!(tasks.ready.pop().is_none());
}
