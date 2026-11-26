//! Class registrations of the fitted models, with the summary properties
//! that MATLAB lists when a model is displayed
//! (https://www.mathworks.com/help/stats/classificationtree.html,
//! classificationlinear.html, regressionlinear.html, regressiontree.html).

use runmat_types::standard;

use crate::class_registry::model_class::{ModelClass, ModelDisplay};

pub(crate) static CLASSIFICATION_TREE: ModelClass = ModelClass {
    class: standard::CLASSIFICATION_TREE,
    hidden: &[],
    settable: false,
    methods: &[],
    display: ModelDisplay::Compact(&[
        "ResponseName",
        "CategoricalPredictors",
        "ClassNames",
        "ScoreTransform",
        "NumObservations",
    ]),
};

pub(crate) static CLASSIFICATION_LINEAR: ModelClass = ModelClass {
    class: standard::CLASSIFICATION_LINEAR,
    hidden: &[],
    settable: false,
    methods: &[],
    display: ModelDisplay::Compact(&[
        "ResponseName",
        "ClassNames",
        "ScoreTransform",
        "Beta",
        "Bias",
        "Lambda",
        "Learner",
    ]),
};

pub(crate) static REGRESSION_LINEAR: ModelClass = ModelClass {
    class: standard::REGRESSION_LINEAR,
    hidden: &[],
    settable: false,
    methods: &[],
    display: ModelDisplay::Compact(&[
        "ResponseName",
        "ResponseTransform",
        "Beta",
        "Bias",
        "Lambda",
        "Learner",
    ]),
};

pub(crate) static REGRESSION_TREE: ModelClass = ModelClass {
    class: standard::REGRESSION_TREE,
    hidden: &[],
    settable: false,
    methods: &[],
    display: ModelDisplay::Compact(&[
        "ResponseName",
        "CategoricalPredictors",
        "ResponseTransform",
        "NumObservations",
    ]),
};
