//! Exact project discovery receipt and an explicit host lifecycle selection.
//! A descriptor supplies identity and a root, never an opened-project state.

use super::{RuntimeContext, RuntimeHostService};
use crate::{BuiltinResult, RuntimeError};
use runmat_execution::Digest;
#[cfg(not(target_arch = "wasm32"))]
use runmat_gc::{gc_allocate_rooted, gc_with_value, ExplicitRoot};
#[cfg(not(target_arch = "wasm32"))]
use runmat_types::standard::MATLAB_PROJECT;
#[cfg(not(target_arch = "wasm32"))]
use runmat_value::{HandleRef, ObjectInstance, Value};
#[cfg(not(target_arch = "wasm32"))]
use std::{cell::RefCell, sync::Arc};
use std::{
    cell::{Cell, OnceCell},
    path::{Path, PathBuf},
    rc::{Rc, Weak},
    sync::Weak as SessionLease,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MatlabProjectLayout {
    FixedPathMultiFile,
    MultiFile,
    SingleFile,
}

#[derive(Clone, Debug)]
pub struct MatlabProjectDescriptor(Rc<Descriptor>);

#[derive(Debug)]
struct Descriptor {
    root: PathBuf,
    marker: PathBuf,
    layout: MatlabProjectLayout,
    marker_digest: Digest,
    definition_digest: Digest,
    name: Option<MatlabProjectNameEvidence>,
}

/// The authored name and exact XML record(s) that selected it. The optional
/// second digest belongs to a fixed-path pointer, never to a live lookup.
#[derive(Debug)]
pub struct MatlabProjectNameEvidence {
    text: String,
    definition_digest: Digest,
    pointer_digest: Option<Digest>,
}

/// Original bytes of one retained project-root-relative startup input.
/// This is read evidence, not permission to compile or run the source.
pub struct MatlabProjectStartupInput {
    path: PathBuf,
    source_digest: Digest,
    source: Box<[u8]>,
    pointer_digest: Digest,
    definition_digest: Digest,
}

impl MatlabProjectStartupInput {
    #[doc(hidden)]
    pub fn from_verified_source(
        path: PathBuf,
        source_digest: Digest,
        source: Box<[u8]>,
        pointer_digest: Digest,
        definition_digest: Digest,
    ) -> Self {
        Self {
            path,
            source_digest,
            source,
            pointer_digest,
            definition_digest,
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn source(&self) -> &[u8] {
        &self.source
    }

    pub fn source_digest(&self) -> Digest {
        self.source_digest
    }

    pub fn pointer_digest(&self) -> Digest {
        self.pointer_digest
    }

    pub fn definition_digest(&self) -> Digest {
        self.definition_digest
    }
}

#[doc(hidden)]
pub struct MatlabProjectReadback {
    pub name: Option<MatlabProjectNameEvidence>,
    pub startup: Option<Box<[MatlabProjectStartupInput]>>,
    pub can_open: bool,
}

impl MatlabProjectNameEvidence {
    #[doc(hidden)]
    pub fn from_verified_record(
        text: String,
        definition_digest: Digest,
        pointer_digest: Option<Digest>,
    ) -> Self {
        Self {
            text,
            definition_digest,
            pointer_digest,
        }
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn definition_digest(&self) -> Digest {
        self.definition_digest
    }

    pub fn pointer_digest(&self) -> Option<Digest> {
        self.pointer_digest
    }
}

impl MatlabProjectDescriptor {
    pub fn root(&self) -> &Path {
        &self.0.root
    }
    pub fn marker(&self) -> &Path {
        &self.0.marker
    }
    pub fn layout(&self) -> MatlabProjectLayout {
        self.0.layout
    }
    pub fn marker_digest(&self) -> Digest {
        self.0.marker_digest
    }
    pub fn definition_digest(&self) -> Digest {
        self.0.definition_digest
    }
    pub fn name_evidence(&self) -> Option<&MatlabProjectNameEvidence> {
        self.0.name.as_ref()
    }

    /// Identical paths and bytes are not permission to adopt another capture.
    pub fn same_capture(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

/// Descriptor bound to the session that actually inspected the captured VFS.
/// The first explicit selector wins; an old capture cannot select a successor
/// after rejection or retirement. No RuntimeContext or host is retained.
pub struct CapturedMatlabProject {
    descriptor: MatlabProjectDescriptor,
    startup: Option<Box<[MatlabProjectStartupInput]>>,
    #[cfg(not(target_arch = "wasm32"))]
    can_open: bool,
    session: SessionLease<()>,
    selection: OnceCell<Selection>,
    selecting: Cell<bool>,
}

enum Selection {
    Unavailable,
    Rejected,
    Selected(SelectedMatlabProject),
}

impl std::fmt::Debug for CapturedMatlabProject {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.debug_struct("CapturedMatlabProject")
            .field("descriptor", &self.descriptor)
            .field("selected", &self.selection.get().is_some())
            .finish()
    }
}

impl CapturedMatlabProject {
    #[doc(hidden)]
    pub fn from_verified_descriptor(
        runtime: &RuntimeContext,
        root: PathBuf,
        marker: PathBuf,
        layout: MatlabProjectLayout,
        marker_digest: Digest,
        definition_digest: Digest,
        readback: MatlabProjectReadback,
    ) -> Self {
        Self {
            descriptor: MatlabProjectDescriptor(Rc::new(Descriptor {
                root,
                marker,
                layout,
                marker_digest,
                definition_digest,
                name: readback.name,
            })),
            startup: readback.startup,
            #[cfg(not(target_arch = "wasm32"))]
            can_open: readback.can_open,
            session: runtime.session_lease(),
            selection: OnceCell::new(),
            selecting: Cell::new(false),
        }
    }

    /// Read the fully verified startup sequence only within the originating
    /// live session. Unavailable metadata is distinct from a verified empty
    /// sequence. The result grants no opening or execution authority.
    pub fn captured_startup_inputs(
        &self,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<&[MatlabProjectStartupInput]> {
        check_session(&self.session, runtime)?;
        runtime
            .service_ports()
            .require_selected_local_effect(runmat_types::EffectKind::FilesystemRead)?;
        self.startup
            .as_deref()
            .ok_or_else(|| unavailable("no verified project startup input sequence"))
    }

    /// Bind this exact verified capture for an explicit native command.
    /// The command can inspect it without opening it or executing project
    /// hooks. The returned owner retires the observation at command exit,
    /// even if the caller keeps the capture or a derived Plan.
    #[cfg(not(target_arch = "wasm32"))]
    #[doc(hidden)]
    pub fn bind_explicit_local_inspection(
        &self,
        runtime: &RuntimeContext,
        marker: &Path,
    ) -> BuiltinResult<MatlabProjectInspectionLease> {
        check_session(&self.session, runtime)?;
        if !runtime
            .service_ports()
            .allows_explicit_local_matlab_project_inspection()
        {
            return Err(unavailable(
                "local project inspection is unavailable in this host",
            ));
        }
        if !marker.is_absolute() || marker != self.marker() {
            return Err(unavailable(
                "the explicit project marker must be the absolute canonical .prj captured with the BuildFile",
            ));
        }
        let (owner, _) = self.bind_local(
            runtime,
            SelectionAuthority::ExplicitLocalInspection,
            MatlabProjectState {
                load_state: MatlabProjectLoadState::Closed,
                read_only: true,
            },
        )?;
        Ok(MatlabProjectInspectionLease { owner })
    }

    /// Admit the narrowly supported installation before running a hook or
    /// publishing an open Project. The owning Core session drives the scripts.
    #[cfg(not(target_arch = "wasm32"))]
    #[doc(hidden)]
    pub fn admit_local_open(
        &self,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<&[MatlabProjectStartupInput]> {
        if !self.can_open
            || self.selecting.get()
            || self.selection.get().is_some()
            || !runtime
                .service_ports()
                .allows_explicit_local_matlab_project_inspection()
        {
            return Err(unavailable(
                "this capture has no supported native Project opening",
            ));
        }
        self.captured_startup_inputs(runtime)
    }

    /// Called by the owning Core session after its captured startup scripts
    /// have all completed. Selection is never published during startup.
    #[cfg(not(target_arch = "wasm32"))]
    #[doc(hidden)]
    pub fn publish_local_open_after_startup(
        &self,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<MatlabProjectOpenLease> {
        self.admit_local_open(runtime)?;
        let (owner, selected) = self.bind_local(
            runtime,
            SelectionAuthority::SessionLocalOpen,
            MatlabProjectState {
                load_state: MatlabProjectLoadState::Open,
                read_only: false,
            },
        )?;
        Ok(MatlabProjectOpenLease { owner, selected })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn bind_local(
        &self,
        runtime: &RuntimeContext,
        authority: SelectionAuthority,
        state: MatlabProjectState,
    ) -> BuiltinResult<(MatlabProjectLifecycleOwner, SelectedMatlabProject)> {
        if self.selecting.get() || self.selection.get().is_some() {
            return Err(unavailable(
                "the original project selection has already been decided",
            ));
        }
        let owner = MatlabProjectLifecycleOwner::new(self.descriptor.clone(), state);
        owner.0.inspection.replace(Some(ExplicitInspection {
            proof: Arc::new(()),
            receiver: None,
        }));
        let selected = SelectedMatlabProject {
            descriptor: self.descriptor.clone(),
            session: self.session.clone(),
            authority,
            owner: Rc::downgrade(&owner.0),
        };
        selected.read(runtime)?;
        self.selection
            .set(Selection::Selected(selected.clone()))
            .map_err(|_| unavailable("the original project selection has already been decided"))?;
        Ok((owner, selected))
    }

    /// The host has already retained this exact closed observation. Merely
    /// building a Plan must never ask a host to open or select a project.
    #[cfg(not(target_arch = "wasm32"))]
    #[doc(hidden)]
    pub fn retained_local_project(&self) -> Option<SelectedMatlabProject> {
        match self.selection.get()? {
            Selection::Selected(selected)
                if matches!(
                    &selected.authority,
                    SelectionAuthority::ExplicitLocalInspection
                        | SelectionAuthority::SessionLocalOpen
                ) =>
            {
                Some(selected.clone())
            }
            _ => None,
        }
    }

    /// Select only a host's already retained project. This never opens one,
    /// runs hooks, recaptures a filesystem path, or chooses a RunMat package.
    pub fn select(
        &self,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<Option<&SelectedMatlabProject>> {
        check_session(&self.session, runtime)?;
        if self.selecting.replace(true) {
            return Err(unavailable("project selection is already in progress"));
        }
        struct Guard<'a>(&'a Cell<bool>);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                self.0.set(false);
            }
        }
        let _guard = Guard(&self.selecting);
        if self.selection.get().is_none() {
            let selected = match self.select_original(runtime) {
                Ok(Some(project)) => Selection::Selected(project),
                Ok(None) => Selection::Unavailable,
                Err(error) => {
                    let _ = self.selection.set(Selection::Rejected);
                    return Err(error);
                }
            };
            let _ = self.selection.set(selected);
        }
        match self.selection.get().expect("selection was recorded") {
            Selection::Selected(project) => {
                project.read(runtime)?;
                Ok(Some(project))
            }
            Selection::Unavailable => Ok(None),
            Selection::Rejected => Err(unavailable("the initial project selection was rejected")),
        }
    }

    fn select_original(
        &self,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<Option<SelectedMatlabProject>> {
        let Some(host) = runtime.service_ports().matlab_project_host() else {
            return Ok(None);
        };
        host.check_execution()?;
        let requested = host.select_captured_matlab_project(&self.descriptor);
        check_session(&self.session, runtime)?;
        host.check_execution()?;
        let Some(owner) = requested? else {
            return Ok(None);
        };
        if !owner.0.descriptor.same_capture(&self.descriptor) {
            return Err(unavailable("host selected a different project capture"));
        }
        let selected = SelectedMatlabProject {
            descriptor: self.descriptor.clone(),
            session: self.session.clone(),
            authority: SelectionAuthority::Host(Rc::downgrade(host)),
            owner: Rc::downgrade(&owner.0),
        };
        selected.read(runtime)?;
        Ok(Some(selected))
    }
}

impl std::ops::Deref for CapturedMatlabProject {
    type Target = MatlabProjectDescriptor;
    fn deref(&self) -> &Self::Target {
        &self.descriptor
    }
}

/// The selected host's authenticated load state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MatlabProjectLoadState {
    Closed,
    Open,
}

/// Keep loaded state and permissions as separate host observations. Neither
/// value follows from the descriptor or from the other observation alone.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MatlabProjectState {
    pub load_state: MatlabProjectLoadState,
    pub read_only: bool,
}

#[derive(Clone, Debug)]
pub struct MatlabProjectLifecycleOwner(Rc<Lifecycle>);

#[derive(Debug)]
struct Lifecycle {
    descriptor: MatlabProjectDescriptor,
    state: Cell<Option<MatlabProjectState>>,
    #[cfg(not(target_arch = "wasm32"))]
    inspection: RefCell<Option<ExplicitInspection>>,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
struct ExplicitInspection {
    proof: Arc<()>,
    receiver: Option<ExplicitRoot>,
}

impl MatlabProjectLifecycleOwner {
    /// Called only after the host has identified the exact retained project.
    /// The host owns the strong lease for as long as its observation is valid.
    pub fn new(descriptor: MatlabProjectDescriptor, state: MatlabProjectState) -> Self {
        Self(Rc::new(Lifecycle {
            descriptor,
            state: Cell::new(Some(state)),
            #[cfg(not(target_arch = "wasm32"))]
            inspection: RefCell::new(None),
        }))
    }

    /// Publish an observed change on a still-issued owner. A retired owner
    /// cannot be revived; a closed CLI inspection cannot become an open
    /// project. This operation does not open or close a project.
    pub fn update(&self, state: MatlabProjectState) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        if self.0.inspection.borrow().is_some() {
            return false;
        }
        if self.0.state.get().is_none() {
            return false;
        }
        self.0.state.set(Some(state));
        true
    }

    pub fn retire(&self) {
        self.0.state.set(None);
        #[cfg(not(target_arch = "wasm32"))]
        let retired = self.0.inspection.take();
        #[cfg(not(target_arch = "wasm32"))]
        drop(retired);
    }
}

/// Strong owner of one explicit inspection. Dropping it does not close or
/// otherwise change any MATLAB project on disk or in another application.
#[cfg(not(target_arch = "wasm32"))]
pub struct MatlabProjectInspectionLease {
    owner: MatlabProjectLifecycleOwner,
}

#[cfg(not(target_arch = "wasm32"))]
impl MatlabProjectInspectionLease {
    pub fn owns(&self, project: &SelectedMatlabProject) -> bool {
        Weak::ptr_eq(&Rc::downgrade(&self.owner.0), &project.owner)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for MatlabProjectInspectionLease {
    fn drop(&mut self) {
        self.owner.retire();
    }
}

/// Strong lease for one completed native opening. Closing invalidates exact
/// aliases; the supported opening proof excludes every required shutdown hook.
#[cfg(not(target_arch = "wasm32"))]
pub struct MatlabProjectOpenLease {
    owner: MatlabProjectLifecycleOwner,
    selected: SelectedMatlabProject,
}

#[cfg(not(target_arch = "wasm32"))]
impl MatlabProjectOpenLease {
    pub fn selection(&self) -> &SelectedMatlabProject {
        &self.selected
    }

    pub fn is_capture(&self, capture: &CapturedMatlabProject) -> bool {
        self.owner.0.descriptor.same_capture(&capture.descriptor)
    }

    pub fn retire(&self) {
        self.owner.retire();
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for MatlabProjectOpenLease {
    fn drop(&mut self) {
        self.retire();
    }
}

#[derive(Clone)]
enum SelectionAuthority {
    Host(Weak<dyn RuntimeHostService>),
    #[cfg(not(target_arch = "wasm32"))]
    ExplicitLocalInspection,
    #[cfg(not(target_arch = "wasm32"))]
    SessionLocalOpen,
}

/// A retained selection may be inspected only by its original live session
/// and host. It deliberately keeps no strong host, lifecycle, or session ref.
#[derive(Clone)]
pub struct SelectedMatlabProject {
    descriptor: MatlabProjectDescriptor,
    session: SessionLease<()>,
    authority: SelectionAuthority,
    owner: Weak<Lifecycle>,
}

pub struct MatlabProjectProperties<'a> {
    pub root_folder: &'a Path,
    pub state: MatlabProjectState,
}

impl SelectedMatlabProject {
    /// Return the same scalar receiver to Plan authoring and each task. One
    /// root belongs to the command's inspection, never to its language aliases.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn issue_explicit_receiver(&self, runtime: &RuntimeContext) -> BuiltinResult<Value> {
        super::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "selected Project inspection",
            "a Project handle requires unrestricted workspace",
        )?;
        let properties = self.read(runtime)?;
        if !matches!(
            &self.authority,
            SelectionAuthority::ExplicitLocalInspection | SelectionAuthority::SessionLocalOpen
        ) {
            return Err(unavailable(
                "a scalar Project requires a retained native lifecycle",
            ));
        }
        let owner = self
            .owner
            .upgrade()
            .ok_or_else(|| unavailable("the original project lifecycle owner retired"))?;
        let handle = |target| {
            Value::HandleObject(HandleRef {
                class_name: MATLAB_PROJECT.into(),
                target,
                valid: true,
            })
        };
        let proof = {
            let inspection = owner.inspection.borrow();
            let inspection = inspection
                .as_ref()
                .ok_or_else(|| unavailable("the original project inspection retired"))?;
            if let Some(root) = &inspection.receiver {
                return Ok(handle(root.handle()));
            }
            Arc::downgrade(&inspection.proof)
        };
        // RootFolder uses the ordinary host spelling, like the Plan's
        // RootFolder: on Windows the captured root is canonical and carries
        // the verbatim \\?\ prefix.
        let root_folder = runmat_filesystem::ordinary_host_path(properties.root_folder);
        let text = root_folder
            .to_str()
            .ok_or_else(|| unavailable("the selected Project root folder is not valid UTF-8"))?;
        let backing = ObjectInstance::new(MATLAB_PROJECT).with_matlab_project_inspection(
            text.into(),
            self.descriptor
                .name_evidence()
                .map(|name| name.text().into()),
            self.session.clone(),
            proof,
            properties.state.load_state == MatlabProjectLoadState::Open,
            properties.state.read_only,
        );
        let root = gc_allocate_rooted(Value::Object(backing)).map_err(|source| {
            crate::build_runtime_error("could not allocate the selected Project handle")
                .with_identifier("RunMat:buildplan:ProjectUnavailable")
                .with_source(source)
                .build()
        })?;
        self.read(runtime)?;
        let target = {
            let mut inspection = owner.inspection.borrow_mut();
            let inspection = inspection
                .as_mut()
                .ok_or_else(|| unavailable("the original project inspection retired"))?;
            if let Some(existing) = &inspection.receiver {
                existing.handle()
            } else {
                let target = root.handle();
                inspection.receiver = Some(root);
                target
            }
        };
        Ok(handle(target))
    }

    pub fn read(&self, runtime: &RuntimeContext) -> BuiltinResult<MatlabProjectProperties<'_>> {
        check_session(&self.session, runtime)?;
        match &self.authority {
            SelectionAuthority::Host(original) => {
                let host = runtime
                    .service_ports()
                    .matlab_project_host()
                    .filter(|host| Weak::ptr_eq(original, &Rc::downgrade(host)))
                    .ok_or_else(|| {
                        unavailable("the original project host is no longer selected")
                    })?;
                host.check_execution()?;
            }
            #[cfg(not(target_arch = "wasm32"))]
            SelectionAuthority::ExplicitLocalInspection | SelectionAuthority::SessionLocalOpen => {
                if !runtime
                    .service_ports()
                    .allows_explicit_local_matlab_project_inspection()
                {
                    return Err(unavailable(
                        "the explicit local inspection is no longer selected",
                    ));
                }
            }
        }
        check_session(&self.session, runtime)?;
        let state = self
            .owner
            .upgrade()
            .and_then(|owner| owner.state.get())
            .ok_or_else(|| unavailable("the original project lifecycle owner retired"))?;
        Ok(MatlabProjectProperties {
            root_folder: self.descriptor.root(),
            state,
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl RuntimeContext {
    fn with_live_matlab_project_inspection<T>(
        &self,
        receiver: &HandleRef,
        read: impl FnOnce(
            &runmat_value::StringElement,
            Option<&runmat_value::StringElement>,
            bool,
            bool,
        ) -> T,
    ) -> Option<T> {
        if !receiver.valid
            || receiver.class_name != MATLAB_PROJECT
            || self.is_cancelled()
            || !self
                .service_ports()
                .allows_explicit_local_matlab_project_inspection()
        {
            return None;
        }
        let session = self.session_lease();
        gc_with_value(&receiver.target, |target| {
            let Value::Object(object) = target else {
                return None;
            };
            if !object.is_class(MATLAB_PROJECT) || !crate::object_handle_flag_valid(object) {
                return None;
            }
            object
                .matlab_project_inspection_fields(&session)
                .map(|(root, name, loaded, read_only)| read(root, name, loaded, read_only))
        })
        .ok()
        .flatten()
    }

    pub(crate) fn matlab_project_inspection_is_live(&self, receiver: &HandleRef) -> bool {
        self.with_live_matlab_project_inspection(receiver, |_, _, _, _| ())
            .is_some()
    }

    pub(crate) fn matlab_project_inspection_loaded(
        &self,
        receiver: &HandleRef,
    ) -> BuiltinResult<bool> {
        self.with_live_matlab_project_inspection(receiver, |_, _, loaded, _| loaded)
            .ok_or_else(|| unavailable("the original Project inspection is not live"))
    }

    pub(crate) fn read_matlab_project_inspection_member(
        &self,
        receiver: &HandleRef,
        name: &str,
    ) -> BuiltinResult<Value> {
        super::host_allocation::require_unbounded_workspace(
            Some(self),
            "selected Project inspection",
            "reading a Project inspection requires unrestricted workspace",
        )?;
        self.with_live_matlab_project_inspection(receiver, |root, project_name, _, read_only| {
            match name {
                "RootFolder" => Ok(Value::String(root.clone())),
                "Name" => project_name
                    .cloned()
                    .map(Value::String)
                    .ok_or_else(|| unavailable("the selected Project has no verified name record")),
                "ReadOnly" => Ok(Value::Bool(read_only)),
                _ => Err(unavailable(
                    "this property is unavailable on the selected Project",
                )),
            }
        })
        .ok_or_else(|| unavailable("the original Project inspection is not live"))?
    }
}

fn check_session(session: &SessionLease<()>, runtime: &RuntimeContext) -> BuiltinResult<()> {
    if runtime.is_cancelled() {
        return Err(crate::execution::ExecutionServiceError::Cancelled
            .into_runtime_error_in_context(Some(runtime)));
    }
    if session.strong_count() == 0 || !SessionLease::ptr_eq(session, &runtime.session_lease()) {
        return Err(unavailable(
            "the project capture belongs to another or retired session",
        ));
    }
    Ok(())
}

pub(super) fn unavailable(detail: &'static str) -> RuntimeError {
    crate::build_runtime_error(detail)
        .with_identifier("RunMat:buildplan:ProjectUnavailable")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

#[cfg(test)]
mod tests {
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
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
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

        let foreign =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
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
}
