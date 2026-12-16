//! GC root scanning and management
//!
//! Handles the identification and scanning of GC roots - objects that
//! should not be collected because they are reachable from the program's
//! execution context (stacks, global variables, etc.).

use crate::Value;
use crate::{GcError, GcHandle, Result};
use runmat_gc_api::{GcRoot, RootId, RootInfo, RootScannerStats, Trace, Tracer};
use runmat_time::Instant;
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};

mod retained;
pub(crate) use retained::RegisteredRoot;
pub use retained::ValueRoot;

/// Recursively collect immediate GC roots from an owned Value tree.
///
/// This helper deliberately does not dereference collected `GcHandle`s. Root
/// scanning should discover handles reachable from ordinary Rust-owned values;
/// the collector is responsible for tracing each discovered GC object.
pub(crate) fn collect_value_roots(value: &Value, roots: &mut Vec<GcHandle>) {
    struct RootCollector<'a> {
        roots: &'a mut Vec<GcHandle>,
    }

    impl Tracer for RootCollector<'_> {
        fn mark(&mut self, handle: GcHandle) {
            self.roots.push(handle);
        }
    }

    value.trace(&mut RootCollector { roots });
}

/// A root representing an interpreter's value stack
pub struct StackRoot {
    /// Reference to the stack (non-owning)
    stack: NonNull<Vec<Value>>,
    description: String,
}

impl StackRoot {
    /// Create a new stack root
    ///
    /// # Safety
    ///
    /// The stack must remain valid and allocated for the whole period this root
    /// is registered with a `RootScanner`. Collection must not scan this root
    /// concurrently with mutation of the referenced vector.
    pub unsafe fn new(stack: NonNull<Vec<Value>>, description: String) -> Self {
        Self { stack, description }
    }
}

impl GcRoot for StackRoot {
    fn scan(&self) -> Vec<GcHandle> {
        // SAFETY: `StackRoot::new` requires the vector to remain valid while the
        // root is registered. The VM registration guard unregisters before the
        // stack vector is dropped.
        let stack = unsafe { self.stack.as_ref() };
        let mut roots = Vec::new();

        for value in stack {
            collect_value_roots(value, &mut roots);
        }

        roots
    }

    fn description(&self) -> String {
        self.description.clone()
    }

    fn estimated_size(&self) -> usize {
        // SAFETY: same invariant as `scan`.
        let stack = unsafe { self.stack.as_ref() };
        stack.len() * std::mem::size_of::<Value>()
    }

    fn is_active(&self) -> bool {
        true
    }
}

/// A root representing an array of variables
pub struct VariableArrayRoot {
    /// Reference to the variable array (non-owning)  
    vars: NonNull<Vec<Value>>,
    description: String,
}

impl VariableArrayRoot {
    /// Create a new variable array root
    ///
    /// # Safety
    ///
    /// The variables vector must remain valid and allocated for the whole period
    /// this root is registered with a `RootScanner`. Collection must not scan
    /// this root concurrently with mutation of the referenced vector.
    pub unsafe fn new(vars: NonNull<Vec<Value>>, description: String) -> Self {
        Self { vars, description }
    }
}

impl GcRoot for VariableArrayRoot {
    fn scan(&self) -> Vec<GcHandle> {
        // SAFETY: `VariableArrayRoot::new` requires the vector to remain valid
        // while the root is registered. The VM registration guard unregisters
        // before the variables vector is dropped.
        let vars = unsafe { self.vars.as_ref() };
        let mut roots = Vec::new();

        for value in vars {
            collect_value_roots(value, &mut roots);
        }

        roots
    }

    fn description(&self) -> String {
        self.description.clone()
    }

    fn estimated_size(&self) -> usize {
        // SAFETY: same invariant as `scan`.
        let vars = unsafe { self.vars.as_ref() };
        vars.len() * std::mem::size_of::<Value>()
    }

    fn is_active(&self) -> bool {
        true
    }
}

/// A root for global/static values
pub struct GlobalRoot {
    /// Owned global values
    values: Vec<Value>,
    description: String,
}

impl GlobalRoot {
    pub fn new(values: Vec<Value>, description: String) -> Self {
        Self {
            values,
            description,
        }
    }

    pub fn add_value(&mut self, value: Value) {
        self.values.push(value);
    }

    pub fn remove_value(&mut self, index: usize) -> Option<Value> {
        if index < self.values.len() {
            Some(self.values.remove(index))
        } else {
            None
        }
    }
}

impl GcRoot for GlobalRoot {
    fn scan(&self) -> Vec<GcHandle> {
        let mut roots = Vec::new();
        for value in &self.values {
            collect_value_roots(value, &mut roots);
        }
        roots
    }

    fn description(&self) -> String {
        self.description.clone()
    }

    fn estimated_size(&self) -> usize {
        self.values.len() * std::mem::size_of::<Value>()
    }
}

/// Manages all GC roots in the system
pub struct RootScanner {
    /// Registered roots
    roots: parking_lot::RwLock<HashMap<RootId, RegisteredRoot>>,

    /// Next root ID to assign
    next_id: AtomicUsize,

    /// Statistics
    scans_performed: AtomicUsize,
    total_roots_found: AtomicUsize,
}

impl RootScanner {
    pub fn new() -> Self {
        Self {
            roots: parking_lot::RwLock::new(HashMap::new()),
            next_id: AtomicUsize::new(1),
            scans_performed: AtomicUsize::new(0),
            total_roots_found: AtomicUsize::new(0),
        }
    }

    /// Register a new GC root
    pub fn register_root(&self, root: Box<dyn GcRoot>) -> Result<RootId> {
        self.register(RegisteredRoot::Opaque(root))
    }

    pub fn register_value_root(&self, root: Box<dyn ValueRoot>) -> Result<RootId> {
        self.register(RegisteredRoot::Values(root))
    }

    /// Snapshot all registered retained values, or fail closed for an opaque
    /// active root or an unavailable registration lock.
    pub fn visit_retained_values(
        &self,
        excluded: &[RootId],
        visitor: &mut dyn FnMut(&Value) -> Option<()>,
    ) -> Option<()> {
        let roots = self.roots.try_read()?;
        for (_, root) in roots
            .iter()
            .filter(|(id, root)| !excluded.contains(id) && root.is_active())
        {
            root.visit_retained_values(visitor)?;
        }
        Some(())
    }

    /// Visit one known value registration without treating another root for
    /// the same handle as equivalent. Missing, inactive, or opaque roots make
    /// an ownership projection incomplete.
    pub fn visit_registered_values(
        &self,
        registration: RootId,
        visitor: &mut dyn FnMut(&Value) -> Option<()>,
    ) -> Option<()> {
        let roots = self.roots.try_read()?;
        let root = roots.get(&registration)?;
        root.is_active().then_some(())?;
        root.visit_retained_values(visitor)
    }

    #[cfg(test)]
    fn retained_values(&self) -> Option<Vec<Value>> {
        self.retained_values_excluding(&[])
    }

    #[cfg(test)]
    fn retained_values_excluding(&self, excluded: &[RootId]) -> Option<Vec<Value>> {
        let mut values = Vec::new();
        self.visit_retained_values(excluded, &mut |value| {
            values.push(value.clone());
            Some(())
        })?;
        Some(values)
    }

    fn register(&self, root: RegisteredRoot) -> Result<RootId> {
        let id = RootId(self.next_id.fetch_add(1, Ordering::Relaxed));

        log::debug!("Registering GC root {}: {}", id.0, root.description());

        let mut roots = self.roots.write();
        roots.insert(id, root);

        Ok(id)
    }

    /// Unregister a GC root
    pub fn unregister_root(&self, root_id: RootId) -> Result<()> {
        drop(self.take_root(root_id)?);
        Ok(())
    }

    pub(crate) fn take_root(&self, root_id: RootId) -> Result<RegisteredRoot> {
        log::debug!("Unregistering GC root {}", root_id.0);
        let removed = {
            let mut roots = self.roots.write();
            roots.remove(&root_id)
        };
        removed
            .ok_or_else(|| GcError::RootRegistrationFailed(format!("Root {} not found", root_id.0)))
    }

    /// Scan all roots and return reachable objects
    pub fn scan_roots(&self) -> Result<Vec<GcHandle>> {
        log::trace!("Starting root scan");
        let scan_start = Instant::now();

        let roots = self.roots.read();
        let mut all_roots = Vec::new();
        for (&root_id, root) in roots.iter() {
            if !root.is_active() {
                continue;
            }

            log::trace!("Scanning root {}: {}", root_id.0, root.description());
            let root_objects = root.scan();
            log::trace!(
                "Found {} objects from root {}",
                root_objects.len(),
                root_id.0
            );

            all_roots.extend(root_objects);
        }

        // Update statistics
        self.scans_performed.fetch_add(1, Ordering::Relaxed);
        self.total_roots_found
            .fetch_add(all_roots.len(), Ordering::Relaxed);

        let scan_duration = scan_start.elapsed();
        log::debug!(
            "Root scan completed: {} roots found in {:?}",
            all_roots.len(),
            scan_duration
        );

        Ok(all_roots)
    }

    /// Remove inactive roots from this thread-local scanner.
    ///
    /// The GC-level registration accounting lives outside `RootScanner`, so the
    /// caller must decrement its active-root accounting by the returned count.
    pub fn remove_inactive_roots(&self) -> usize {
        let inactive_ids = {
            let roots = self.roots.read();
            roots
                .iter()
                .filter_map(|(&root_id, root)| (!root.is_active()).then_some(root_id))
                .collect::<Vec<_>>()
        };
        if inactive_ids.is_empty() {
            return 0;
        }

        let mut roots = self.roots.write();
        let mut removed = 0usize;
        for root_id in inactive_ids {
            if roots.remove(&root_id).is_some() {
                removed += 1;
            }
        }
        removed
    }

    /// Get information about all registered roots
    pub fn root_info(&self) -> Vec<RootInfo> {
        let roots = self.roots.read();
        roots
            .iter()
            .map(|(&id, root)| RootInfo {
                id,
                description: root.description(),
                estimated_size: root.estimated_size(),
                is_active: root.is_active(),
            })
            .collect()
    }

    /// Get scanner statistics
    pub fn stats(&self) -> RootScannerStats {
        let roots = self.roots.read();
        RootScannerStats {
            registered_roots: roots.len(),
            scans_performed: self.scans_performed.load(Ordering::Relaxed),
            total_roots_found: self.total_roots_found.load(Ordering::Relaxed),
            average_roots_per_scan: if self.scans_performed.load(Ordering::Relaxed) > 0 {
                self.total_roots_found.load(Ordering::Relaxed) as f64
                    / self.scans_performed.load(Ordering::Relaxed) as f64
            } else {
                0.0
            },
        }
    }

    /// Clear roots registered in this scanner.
    ///
    /// This is intended for whole-context teardown and test reset. Normal root
    /// lifetimes should unregister through `unregister_root` so external
    /// accounting remains paired with registration.
    pub fn clear(&self) {
        self.roots.write().clear();
        self.next_id.store(1, Ordering::Relaxed);
        self.scans_performed.store(0, Ordering::Relaxed);
        self.total_roots_found.store(0, Ordering::Relaxed);
    }
}

impl Default for RootScanner {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::{Closure, HandleRef, Listener, ObjectInstance};

    #[test]
    fn unregister_drops_root_after_scanner_and_admission_guards() {
        use std::sync::{atomic::AtomicBool, Arc};

        struct Reentrant {
            completed: Arc<AtomicBool>,
        }
        impl GcRoot for Reentrant {
            fn scan(&self) -> Vec<GcHandle> {
                Vec::new()
            }
            fn description(&self) -> String {
                "reentrant root".into()
            }
        }
        impl Drop for Reentrant {
            fn drop(&mut self) {
                let admission_free = crate::ROOT_ADMISSION.try_write().is_some();
                let scanner_free =
                    crate::ROOT_SCANNER.with(|scanner| scanner.roots.try_write().is_some());
                // Fail the witness rather than hanging if either lock is held.
                if !(admission_free && scanner_free) {
                    return;
                }
                let id =
                    crate::gc_register_root(Box::new(GlobalRoot::new(Vec::new(), "nested".into())))
                        .expect("nested registration from root destructor");
                crate::gc_unregister_root(id).expect("nested root unregister");
                self.completed.store(true, Ordering::SeqCst);
            }
        }
        crate::gc_test_context(|| {
            let completed = Arc::new(AtomicBool::new(false));
            let id = crate::gc_register_root(Box::new(Reentrant {
                completed: Arc::clone(&completed),
            }))
            .expect("outer root registration");
            crate::gc_unregister_root(id).expect("outer root unregister");
            assert!(
                completed.load(Ordering::SeqCst),
                "root destruction must permit registration reentry"
            );
        });
    }

    fn ptr_addr(ptr: GcHandle) -> usize {
        ptr.addr()
    }

    #[test]
    fn test_global_root() {
        let values = vec![Value::Num(42.0), Value::String("test".to_string().into())];

        let root = GlobalRoot::new(values, "test global".to_string());
        assert_eq!(root.description(), "test global");
        assert!(root.is_active());

        let scanned = root.scan();
        assert_eq!(scanned.len(), 0);
    }

    #[test]
    fn global_root_scans_direct_handle_and_listener_targets() {
        crate::gc_test_context(|| {
            let target =
                crate::gc_allocate(Value::Object(ObjectInstance::new("widget".to_string())))
                    .expect("target allocation");
            let callback = crate::gc_allocate(Value::function_handle("onEvent".to_string()))
                .expect("callback allocation");

            let values = vec![
                Value::HandleObject(HandleRef {
                    class_name: "widget".into(),
                    target,
                    valid: true,
                }),
                Value::Listener(Listener {
                    lifetime: None,
                    id: 1,
                    target,
                    target_class_name: "widget".into(),
                    event_name: "Changed".into(),
                    callback,
                    enabled: true,
                    valid: true,
                }),
            ];

            let root = GlobalRoot::new(values, "handles".to_string());
            let scanned = root.scan();
            let scanned_addrs: Vec<usize> = scanned.into_iter().map(ptr_addr).collect();

            assert!(scanned_addrs.contains(&ptr_addr(target)));
            assert!(scanned_addrs.contains(&ptr_addr(callback)));
        });
    }

    #[test]
    fn global_root_scans_owned_nested_value_containers() {
        crate::gc_test_context(|| {
            let handle_target =
                crate::gc_allocate(Value::Object(ObjectInstance::new("nested".to_string())))
                    .expect("target allocation");
            let callback = crate::gc_allocate(Value::function_handle("cb".to_string()))
                .expect("callback allocation");

            let handle = Value::HandleObject(HandleRef {
                class_name: "nested".into(),
                target: handle_target,
                valid: true,
            });
            let listener = Value::Listener(Listener {
                lifetime: None,
                id: 7,
                target: handle_target,
                target_class_name: "nested".into(),
                event_name: "Changed".into(),
                callback,
                enabled: true,
                valid: true,
            });

            let mut object = runmat_value::UnboundedObjectBuilder::new("owner");
            object.insert("h".to_string(), handle.clone());
            let object = object.finish();

            let mut struct_value = runmat_value::UnboundedStructValueBuilder::with_capacity(2);
            struct_value.insert(
                "closure".to_string(),
                Value::Closure(Closure::new(
                    "f".into(),
                    None,
                    Default::default(),
                    None,
                    vec![listener],
                    None,
                )),
            );
            struct_value.insert("object".to_string(), Value::Object(object));

            let root = GlobalRoot::new(
                vec![Value::Struct(struct_value.finish())],
                "nested".to_string(),
            );
            let scanned = root.scan();
            let scanned_addrs: Vec<usize> = scanned.into_iter().map(ptr_addr).collect();

            assert!(scanned_addrs.contains(&ptr_addr(handle_target)));
            assert!(scanned_addrs.contains(&ptr_addr(callback)));
        });
    }

    #[test]
    fn test_root_scanner() {
        let scanner = RootScanner::new();

        let root = Box::new(GlobalRoot::new(vec![Value::Num(1.0)], "test".to_string()));

        let root_id = scanner.register_root(root).expect("should register");

        let roots = scanner.scan_roots().expect("should scan");
        assert_eq!(roots.len(), 0); // No GC handles yet

        let info = scanner.root_info();
        assert_eq!(info.len(), 1);
        assert_eq!(info[0].description, "test");

        scanner.unregister_root(root_id).expect("should unregister");

        let info = scanner.root_info();
        assert_eq!(info.len(), 0);
    }

    #[test]
    fn test_stack_root() {
        let stack = vec![Value::Num(1.0), Value::Bool(true)];

        let root = unsafe { StackRoot::new(NonNull::from(&stack), "test stack".to_string()) };

        assert_eq!(root.description(), "test stack");
        assert!(root.is_active());
        assert!(root.estimated_size() > 0);

        let scanned = root.scan();
        assert_eq!(scanned.len(), 0);
    }

    #[test]
    fn test_variable_array_root() {
        let vars = vec![Value::Num(42.0), Value::String("test".to_string().into())];

        let root = unsafe { VariableArrayRoot::new(NonNull::from(&vars), "test vars".to_string()) };

        assert_eq!(root.description(), "test vars");
        assert!(root.is_active());
        assert!(root.estimated_size() > 0);
    }

    #[test]
    fn test_root_scanner_stats() {
        let scanner = RootScanner::new();

        let initial_stats = scanner.stats();
        assert_eq!(initial_stats.registered_roots, 0);
        assert_eq!(initial_stats.scans_performed, 0);

        let _root_id = scanner
            .register_root(Box::new(GlobalRoot::new(vec![], "test".to_string())))
            .expect("should register");

        let _roots = scanner.scan_roots().expect("should scan");

        let stats = scanner.stats();
        assert_eq!(stats.registered_roots, 1);
        assert_eq!(stats.scans_performed, 1);
    }
}
