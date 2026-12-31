//! Flat standard class families admitted in object arrays.

use runmat_types::{standard, ClassIdentity, StaticClassIdentity};

use crate::Value;

/// A closed set of framework classes that may share one nominal array class.
/// Source-selected objects and handles keep their ordinary class authority.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BuiltinObjectArrayFamily {
    Layer,
    DiagnosticRecord,
    GraphicsHandle,
    /// `matlab.buildtool.Task` and the built-in task classes, so one plan
    /// `Tasks` array can hold tasks of several classes.
    BuildTask,
    /// `matlab.buildtool.io.FileCollection`: one File or Glob element per
    /// path, so `[File Glob]` is a heterogeneous FileCollection array.
    BuildFileCollection,
}

impl BuiltinObjectArrayFamily {
    pub fn from_root(class: &ClassIdentity) -> Option<Self> {
        [
            Self::Layer,
            Self::DiagnosticRecord,
            Self::GraphicsHandle,
            Self::BuildTask,
            Self::BuildFileCollection,
        ]
        .into_iter()
        .find(|family| class.is(family.root()))
    }

    pub fn root(self) -> StaticClassIdentity {
        match self {
            Self::Layer => standard::LAYER_CLASS,
            Self::DiagnosticRecord => standard::UNIT_TEST_DIAGNOSTIC_RECORD,
            Self::GraphicsHandle => standard::GRAPHICS_HANDLE,
            Self::BuildTask => standard::BUILD_TASK,
            Self::BuildFileCollection => standard::BUILD_FILE_COLLECTION,
        }
    }

    pub fn leaf_class(self, class: &ClassIdentity) -> Option<StaticClassIdentity> {
        match self {
            // A plain Task is concrete, so it is its own leaf.
            Self::BuildTask => [
                standard::BUILD_TASK,
                standard::BUILD_CLEAN_TASK,
                standard::BUILD_CODE_ISSUES_TASK,
                standard::BUILD_TEST_TASK,
                standard::BUILD_PCODE_TASK,
                standard::BUILD_MEX_TASK,
                standard::BUILD_TASK_GROUP,
            ]
            .into_iter()
            .find(|&member| class.is(member)),
            Self::BuildFileCollection => [standard::BUILD_FILE, standard::BUILD_GLOB]
                .into_iter()
                .find(|&member| class.is(member)),
            Self::Layer => standard::layer_array_leaf(class),
            Self::DiagnosticRecord => [
                standard::UNIT_TEST_QUALIFICATION_RECORD,
                standard::UNIT_TEST_LOGGED_RECORD,
                standard::UNIT_TEST_EXCEPTION_RECORD,
            ]
            .into_iter()
            .find(|&member| class.is(member)),
            Self::GraphicsHandle => standard::app_control_graphics_leaf(class).or_else(|| {
                [
                    standard::GRAPHICS_PLACEHOLDER,
                    standard::FIGURE,
                    standard::AXES,
                    standard::UI_AXES,
                    standard::UI_TABLE,
                    standard::UI_MENU,
                    standard::UI_CONTEXT_MENU,
                    standard::GRAPHICS_COLOR_BAR,
                    standard::GRAPHICS_HISTOGRAM,
                    standard::GRAPHICS_HISTOGRAM2,
                    standard::GRAPHICS_LINE,
                    standard::GRAPHICS_ANIMATED_LINE,
                    standard::GRAPHICS_SCATTER,
                    standard::GRAPHICS_BAR,
                    standard::GRAPHICS_STEM,
                    standard::GRAPHICS_ERROR_BAR,
                    standard::GRAPHICS_STAIR,
                    standard::GRAPHICS_QUIVER,
                    standard::GRAPHICS_IMAGE,
                    standard::GRAPHICS_HEATMAP,
                    standard::GRAPHICS_BOX_CHART,
                    standard::GRAPHICS_CONFUSION_MATRIX,
                    standard::GRAPHICS_FUNCTION_SURFACE,
                    standard::GRAPHICS_PARAMETERIZED_FUNCTION_SURFACE,
                    standard::GRAPHICS_FUNCTION_CONTOUR,
                    standard::GRAPHICS_AREA,
                    standard::GRAPHICS_SURFACE,
                    standard::GRAPHICS_RECTANGLE,
                    standard::GRAPHICS_PATCH,
                    standard::GRAPHICS_CONTOUR,
                    standard::GRAPHICS_CONSTANT_LINE,
                    standard::GRAPHICS_CONSTANT_REGION,
                    standard::GRAPHICS_POLAR_COMPASS,
                    standard::GRAPHICS_TEXT,
                    standard::GRAPHICS_LEGEND,
                    standard::GRAPHICS_NUMERIC_RULER,
                    standard::GRAPHICS_WORD_CLOUD,
                    standard::GRAPHICS_STACKED_LINE,
                    standard::GRAPHICS_BINSCATTER,
                    standard::GRAPHICS_PIE,
                    standard::GRAPHICS_TEXT_SCATTER,
                ]
                .into_iter()
                .find(|&member| class.is(member))
            }),
        }
    }

    /// Whether `value` is a custom layer: an object of a source-defined
    /// class derived from `nnet.layer.Layer`.
    pub fn is_custom_layer(value: &Value) -> bool {
        matches!(value, Value::Object(object)
            if object.selected_class().is_some_and(|selected| selected_custom_layer(selected))
                || registered_custom_layer(object.class_name()))
    }

    /// Installs the class-registry test for classes derived from
    /// `nnet.layer.Layer` (classes without selected class facts). The
    /// runtime installs it once.
    pub fn set_custom_layer_class_test(test: fn(&ClassIdentity) -> bool) {
        let _ = CUSTOM_LAYER_CLASS_TEST.set(test);
    }

    pub fn leaf(self, value: &Value) -> Option<StaticClassIdentity> {
        if self == Self::GraphicsHandle {
            // Array membership checks storage class only. Resolving any live
            // operation still requires the originating graphics registry.
            return match value {
                Value::Object(object)
                    if object.selected_class().is_none()
                        && object.class_name().is(standard::GRAPHICS_PLACEHOLDER) =>
                {
                    Some(standard::GRAPHICS_PLACEHOLDER)
                }
                Value::HandleObject(handle) => self
                    .leaf_class(handle.class_name.as_identity())
                    .filter(|&class| class != standard::GRAPHICS_PLACEHOLDER),
                _ => None,
            };
        }
        let Value::Object(value) = value else {
            return None;
        };
        if self == Self::Layer && registered_custom_layer(value.class_name()) {
            return Some(self.root());
        }
        if let Some(selected) = value.selected_class() {
            // A custom layer (a class derived from nnet.layer.Layer) joins a
            // Layer array, whose class is then the family root.
            return (self == Self::Layer && selected_custom_layer(selected)).then(|| self.root());
        }
        self.leaf_class(value.class_name())
    }

    /// A selection with one concrete type uses that class; a mixed or
    /// empty selection of a family-root array uses the root.
    pub fn common_class<'a>(
        self,
        values: impl IntoIterator<Item = Option<&'a Value>>,
    ) -> Option<StaticClassIdentity> {
        let mut class = None;
        for value in values {
            let leaf = self.leaf(value?)?;
            class = Some(match class {
                Some(current) if current != leaf => self.root(),
                _ => leaf,
            });
        }
        Some(class.unwrap_or_else(|| self.root()))
    }
}

static CUSTOM_LAYER_CLASS_TEST: std::sync::OnceLock<fn(&ClassIdentity) -> bool> =
    std::sync::OnceLock::new();

fn registered_custom_layer(class: &ClassIdentity) -> bool {
    standard::layer_array_leaf(class).is_none()
        && !class.is(standard::LAYER_CLASS)
        && CUSTOM_LAYER_CLASS_TEST
            .get()
            .is_some_and(|test| test(class))
}

fn selected_custom_layer(selected: &crate::SelectedObjectClassFacts) -> bool {
    let declarations = selected.declarations();
    selected
        .ancestry()
        .iter()
        .any(|class| class.is(standard::NNET_LAYER))
        || declarations.class_declarations().values().any(|class| {
            class
                .direct_superclasses
                .iter()
                .any(|parent| parent.is(standard::NNET_LAYER))
        })
}
