//! Non-portable retention of the original session's authored BuildFile.

use std::{any::Any, fmt, rc::Rc, sync::Weak};

/// The Plan value owns the host retention. Copies of the Plan share it.
/// Reading an ordinary property never returns this token or keeps it alive.
#[doc(hidden)]
#[derive(Clone)]
pub struct BuildPlanSourceLease {
    issuer: Weak<()>,
    owner: Rc<dyn Any>,
}

impl BuildPlanSourceLease {
    #[doc(hidden)]
    pub fn from_retained_owner<T: 'static>(issuer: Weak<()>, owner: Rc<T>) -> Self {
        Self { issuer, owner }
    }

    #[doc(hidden)]
    pub fn is_issued_in(&self, issuer: &Weak<()>) -> bool {
        self.issuer.ptr_eq(issuer) && self.issuer.strong_count() != 0
    }

    #[doc(hidden)]
    pub fn retained_owner<T: 'static>(&self, issuer: &Weak<()>) -> Option<Rc<T>> {
        if !self.is_issued_in(issuer) {
            return None;
        }
        self.owner.clone().downcast().ok()
    }
}

impl PartialEq for BuildPlanSourceLease {
    fn eq(&self, rhs: &Self) -> bool {
        self.issuer.ptr_eq(&rhs.issuer) && Rc::ptr_eq(&self.owner, &rhs.owner)
    }
}

impl fmt::Debug for BuildPlanSourceLease {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BuildPlanSourceLease")
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{UnboundedObjectBuilder, Value};
    use std::sync::Arc;

    #[test]
    fn loaded_plan_owner_follows_value_copies_but_not_extracted_root_folder() {
        struct Original;
        let session = Arc::new(());
        let other_session = Arc::new(());
        let source = Rc::new(Original);
        let weak = Rc::downgrade(&source);
        let mut builder = UnboundedObjectBuilder::new(runmat_types::standard::BUILD_PLAN);
        builder.insert("RootFolder".into(), Value::string("/captured"));
        let mut original = builder.finish();
        assert!(original.attach_loaded_build_plan_unbounded(
            BuildPlanSourceLease::from_retained_owner(Arc::downgrade(&session), source)
        ));
        let text = original.property("RootFolder").unwrap().clone();
        let mut edited = original.clone().into_unbounded_builder().unwrap();
        edited.insert("DefaultTasks".into(), Value::string("alias"));
        let edited = edited.finish();
        drop(original);
        assert!(weak.upgrade().is_some());
        let source = edited.loaded_build_plan_lease().unwrap();
        assert!(source
            .retained_owner::<Original>(&Arc::downgrade(&session))
            .is_some());
        assert!(source
            .retained_owner::<Original>(&Arc::downgrade(&other_session))
            .is_none());
        let issuer = Arc::downgrade(&session);
        drop(session);
        assert!(source.retained_owner::<Original>(&issuer).is_none());
        drop(edited);
        assert!(
            weak.upgrade().is_none(),
            "pathname text cannot keep the owner alive"
        );
        assert_eq!(text, Value::string("/captured"));
    }
}
