//! Values retained while a sequence destination is prepared across calls.
use super::*;
use crate::object::indexing::{ObjectIndexComponent, ObjectIndexSelector};
use runmat_gc::{Trace, Tracer};

impl Trace for AssignmentStepSpec {
    fn trace(&self, tracer: &mut dyn Tracer) {
        visit_specs(std::slice::from_ref(self), &mut |value| value.trace(tracer));
    }
}

impl Trace for SequenceDestinationBuilder {
    fn trace(&self, tracer: &mut dyn Tracer) {
        self.visit_retained_values(&mut |value| value.trace(tracer));
    }
}

impl Trace for PreparedDestinationKind {
    fn trace(&self, tracer: &mut dyn Tracer) {
        visit_destination_kind(self, &mut |value| value.trace(tracer));
    }
}

impl Trace for PreparedSequenceDestination {
    fn trace(&self, tracer: &mut dyn Tracer) {
        self.visit_retained_values(&mut |value| value.trace(tracer));
    }
}

impl SequenceDestinationBuilder {
    pub fn visit_retained_values(&self, visitor: &mut impl FnMut(&Value)) {
        visitor(&self.current);
        visit_prepared_steps(&self.steps, visitor);
        if let Some(suffix) = &self.object_suffix {
            visitor(&suffix.target);
            visit_specs(&suffix.structural_steps, visitor);
            visit_subscripts(&suffix.steps, visitor);
        }
    }
}

impl PreparedSequenceDestination {
    pub fn visit_retained_values(&self, visitor: &mut impl FnMut(&Value)) {
        visit_destination_kind(&self.kind, visitor);
    }
}

fn visit_destination_kind(kind: &PreparedDestinationKind, visitor: &mut impl FnMut(&Value)) {
    match kind {
        PreparedDestinationKind::Structural { steps, endpoint } => {
            visit_prepared_steps(steps, visitor);
            endpoint.visit_retained_values(visitor);
        }
        PreparedDestinationKind::ObjectProtocol(object) => {
            visit_prepared_steps(&object.prefix, visitor);
            visit_specs(&object.suffix_steps, visitor);
            object.endpoint.visit_retained_values(visitor);
            visit_subscripts(object.path.steps(), visitor);
        }
    }
}

fn visit_components(components: &[ObjectIndexComponent], visitor: &mut impl FnMut(&Value)) {
    for component in components {
        match component {
            ObjectIndexComponent::Value(value) => visitor(value),
            ObjectIndexComponent::Colon | ObjectIndexComponent::End => {}
        }
    }
}

fn visit_prepared_steps(steps: &[PreparedAssignmentStep], visitor: &mut impl FnMut(&Value)) {
    for step in steps {
        match step {
            PreparedAssignmentStep::Member(_)
            | PreparedAssignmentStep::InitializingMember { .. } => {}
            PreparedAssignmentStep::Parentheses {
                selector_values, ..
            }
            | PreparedAssignmentStep::InitializingParentheses {
                selector_values, ..
            } => visit_components(selector_values, visitor),
            PreparedAssignmentStep::Braces(components) => visit_components(components, visitor),
            PreparedAssignmentStep::InitializingCellContents { .. } => {}
        }
    }
}

fn visit_specs(steps: &[AssignmentStepSpec], visitor: &mut impl FnMut(&Value)) {
    for step in steps {
        match step {
            AssignmentStepSpec::Member(_) => {}
            AssignmentStepSpec::Parentheses { selectors } => visit_components(selectors, visitor),
            AssignmentStepSpec::Braces(components) => visit_components(components, visitor),
        }
    }
}

fn visit_subscripts(steps: &[ObjectSubscript], visitor: &mut impl FnMut(&Value)) {
    for step in steps {
        match step.selector() {
            ObjectIndexSelector::IndexValues { components } => {
                visit_components(components, visitor)
            }
            ObjectIndexSelector::ScalarIndices { .. } | ObjectIndexSelector::Member(_) => {}
        }
    }
}

#[cfg(test)]
mod tests;
