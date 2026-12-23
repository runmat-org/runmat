use super::*;

#[test]
fn single_thread_scope_observes_and_restores_the_linked_model() {
    let Some(api) = api() else {
        // A missing symbol is expected on older releases. On a
        // supported system this fixture must catch loader mistakes.
        let output = std::process::Command::new("/usr/bin/sw_vers")
            .args(["-productVersion"])
            .output()
            .expect("read macOS test host version");
        assert!(output.status.success());
        let version = std::str::from_utf8(&output.stdout).unwrap();
        let major: u32 = version.trim().split('.').next().unwrap().parse().unwrap();
        assert!(
            major < 15,
            "missing Accelerate thread controls on macOS {version}"
        );
        return;
    };
    let before = api.model();
    let (ready, observe) = std::sync::mpsc::channel();
    let (sample, react) = std::sync::mpsc::channel();
    let other = std::thread::spawn(move || {
        let former = api.model();
        ready.send(()).unwrap();
        react.recv().unwrap();
        assert_eq!(api.model(), former);
        ready.send(()).unwrap();
    });
    observe.recv().unwrap();
    with_single_thread(|| {
        assert_eq!(api.model(), SINGLE);
        sample.send(()).unwrap();
        observe.recv().unwrap();
        with_single_thread(|| assert_eq!(api.model(), SINGLE)).unwrap();
        assert_eq!(api.model(), SINGLE);
        let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        runtime.initialize_computational_thread_policy();
        assert_eq!(runtime.computational_thread_maximum(), Some(1));
        runtime
    })
    .map(|selected| assert_eq!(selected.computational_thread_maximum(), Some(1)))
    .unwrap();
    other.join().unwrap();
    assert_eq!(api.model(), before);
}
