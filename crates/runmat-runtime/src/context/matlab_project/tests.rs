use super::*;
use crate::context::{HostInteraction, RuntimeServiceFuture, RuntimeServicePorts};
use std::cell::RefCell;

#[derive(Default)]
struct ProjectHost {
    owner: RefCell<Option<MatlabProjectLifecycleOwner>>,
    selections: Cell<usize>,
}

impl RuntimeHostService for ProjectHost {
    fn console(&self, _: crate::console::ConsoleStream, _: crate::console::ConsoleText) {}
    fn warning(&self, _: crate::warning_store::RuntimeWarning) {}
    fn interact(
        &self,
        _: HostInteraction,
    ) -> RuntimeServiceFuture<BuiltinResult<crate::interaction::InteractionResponse>> {
        Box::pin(async {
            Err(unavailable(
                "project selection cannot interact with the host",
            ))
        })
    }
    fn select_captured_matlab_project(
        &self,
        _: &MatlabProjectDescriptor,
    ) -> BuiltinResult<Option<MatlabProjectLifecycleOwner>> {
        self.selections.set(self.selections.get() + 1);
        Ok(self.owner.borrow().clone())
    }
}

fn capture(runtime: &RuntimeContext) -> CapturedMatlabProject {
    let root = PathBuf::from(if cfg!(windows) {
        r"C:\workspace"
    } else {
        "/workspace"
    });
    CapturedMatlabProject::from_verified_descriptor(
        runtime,
        root.clone(),
        root.join("example.prj"),
        MatlabProjectLayout::FixedPathMultiFile,
        Digest::sha256(b"marker"),
        Digest::sha256(b"definition"),
        MatlabProjectReadback {
            name: Some(MatlabProjectNameEvidence::from_verified_record(
                "Captured project".to_owned(),
                Digest::sha256(b"name-definition"),
                Some(Digest::sha256(b"name-pointer")),
            )),
            startup: None,
            can_open: false,
        },
    )
}

#[test]
fn selected_project_lifecycle_requires_the_exact_descriptor_session_and_host() {
    const OPEN: MatlabProjectState = MatlabProjectState {
        load_state: MatlabProjectLoadState::Open,
        read_only: false,
    };
    const CLOSED: MatlabProjectState = MatlabProjectState {
        load_state: MatlabProjectLoadState::Closed,
        read_only: true,
    };
    let host = Rc::new(ProjectHost::default());
    let ports = || RuntimeServicePorts::default().with_host(host.clone());
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(ports());
    let project = capture(&runtime);
    let equal_bytes = capture(&runtime);
    let owner = MatlabProjectLifecycleOwner::new((*project).clone(), OPEN);
    host.owner.replace(Some(owner.clone()));

    // Matching the same path, layout and both hashes is not identity.
    assert_eq!(project.marker_digest(), equal_bytes.marker_digest());
    assert!(equal_bytes.select(&runtime).is_err());
    let bound = project.select(&runtime).unwrap().unwrap();
    let loaded = bound.read(&runtime).unwrap();
    assert_eq!(loaded.root_folder, project.root());
    assert_eq!(loaded.state, OPEN);
    assert_eq!(host.selections.get(), 2);

    assert!(owner.update(CLOSED));
    assert_eq!(
        project
            .select(&runtime)
            .unwrap()
            .unwrap()
            .read(&runtime)
            .unwrap()
            .state,
        CLOSED
    );
    assert_eq!(host.selections.get(), 2);

    let foreign = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(ports());
    assert!(bound.read(&foreign).is_err());
    let other_host = Rc::new(ProjectHost::default());
    let rebound = runtime
        .clone()
        .with_service_ports(RuntimeServicePorts::default().with_host(other_host.clone()));
    assert!(bound.read(&rebound).is_err());
    assert_eq!(other_host.selections.get(), 0);

    let restricted = runtime
        .clone()
        .with_service_ports(ports().for_isolated_script_worker().with_host(host.clone()));
    assert!(restricted.service_ports().host().is_some());
    assert!(bound.read(&restricted).is_err());
    assert_eq!(host.selections.get(), 2);

    owner.retire();
    assert!(!owner.update(OPEN));
    host.owner.replace(Some(MatlabProjectLifecycleOwner::new(
        (*project).clone(),
        OPEN,
    )));
    assert!(
        project.select(&runtime).is_err(),
        "do not replace the capture's retired lease"
    );
    assert_eq!(host.selections.get(), 2);

    let no_owner = capture(&runtime);
    host.owner.replace(None);
    assert!(no_owner.select(&runtime).unwrap().is_none());
    host.owner.replace(Some(MatlabProjectLifecycleOwner::new(
        (*no_owner).clone(),
        OPEN,
    )));
    assert!(no_owner.select(&runtime).unwrap().is_none());
    assert_eq!(host.selections.get(), 3);

    let released = capture(&runtime);
    host.owner.replace(Some(MatlabProjectLifecycleOwner::new(
        (*released).clone(),
        OPEN,
    )));
    let retained = released.select(&runtime).unwrap().unwrap();
    host.owner.replace(None);
    assert!(
        retained.read(&runtime).is_err(),
        "the selection must not keep the host lease alive"
    );

    #[cfg(not(target_arch = "wasm32"))]
    {
        let standalone =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let local = capture(&standalone);
        assert!(local
            .bind_explicit_local_inspection(&standalone, Path::new("example.prj"))
            .is_err());
        let inspection = local
            .bind_explicit_local_inspection(&standalone, local.marker())
            .expect("inspect the original native capture");
        let selected = local.select(&standalone).unwrap().unwrap();
        assert!(inspection.owns(selected));
        assert_eq!(selected.read(&standalone).unwrap().state, CLOSED);
        assert!(!inspection.owner.update(OPEN));
        let value = selected.issue_explicit_receiver(&standalone).unwrap();
        let _alias = crate::execution::RootedValue::in_context(value.clone(), &standalone)
            .expect("hold a language alias after retirement");
        let Value::HandleObject(ref receiver) = value else {
            panic!("the explicit inspection must issue a scalar Project handle");
        };
        assert_eq!(receiver.class_name, MATLAB_PROJECT);
        assert_eq!(
            value,
            selected.issue_explicit_receiver(&standalone).unwrap()
        );
        assert!(standalone.matlab_project_inspection_is_live(receiver));
        assert!(!standalone
            .matlab_project_inspection_loaded(receiver)
            .unwrap());
        assert!(!crate::is_handle_valid(receiver), "no ambient validity");
        assert!(!foreign.matlab_project_inspection_is_live(receiver));
        assert!(foreign.matlab_project_inspection_loaded(receiver).is_err());
        let lookalike =
            gc_allocate_rooted(Value::Object(ObjectInstance::new(MATLAB_PROJECT))).unwrap();
        assert!(!standalone.matlab_project_inspection_is_live(&HandleRef {
            class_name: MATLAB_PROJECT.into(),
            target: lookalike.handle(),
            valid: true
        }));
        assert_eq!(
            standalone
                .read_matlab_project_inspection_member(receiver, "RootFolder")
                .unwrap()
                .string_text(),
            runmat_filesystem::ordinary_host_path(local.root()).to_str()
        );
        assert_eq!(
            standalone
                .read_matlab_project_inspection_member(receiver, "Name")
                .unwrap()
                .string_text(),
            Some("Captured project")
        );
        assert!(foreign
            .read_matlab_project_inspection_member(receiver, "Name")
            .is_err());
        assert_eq!(
            standalone
                .read_matlab_project_inspection_member(receiver, "ReadOnly")
                .unwrap(),
            Value::Bool(true)
        );
        assert!(crate::execution::value_codec::encode_inline_value(&value).is_err());
        let hosted = standalone.clone().with_service_ports(ports());
        assert!(selected.read(&hosted).is_err());
        assert!(!hosted.matlab_project_inspection_is_live(receiver));
        let restricted = standalone
            .clone()
            .with_service_ports(RuntimeServicePorts::default().for_isolated_script_worker());
        assert!(selected.read(&restricted).is_err());
        assert!(!restricted.matlab_project_inspection_is_live(receiver));
        drop(inspection);
        assert!(selected.read(&standalone).is_err());
        assert!(!standalone.matlab_project_inspection_is_live(receiver));
        assert!(standalone
            .matlab_project_inspection_loaded(receiver)
            .is_err());
        assert!(standalone
            .read_matlab_project_inspection_member(receiver, "RootFolder")
            .is_err());
        assert!(standalone
            .read_matlab_project_inspection_member(receiver, "Name")
            .is_err());
        assert!(local
            .bind_explicit_local_inspection(&standalone, local.marker())
            .is_err());

        let recaptured = capture(&standalone);
        let successor = recaptured
            .bind_explicit_local_inspection(&standalone, recaptured.marker())
            .expect("a newly authorized capture can be inspected");
        let current = recaptured.select(&standalone).unwrap().unwrap();
        assert!(successor.owns(current));
        assert!(!successor.owns(selected));
        assert!(selected.read(&standalone).is_err());
        assert_ne!(value, current.issue_explicit_receiver(&standalone).unwrap());
        assert!(!standalone.matlab_project_inspection_is_live(receiver));
    }
}
