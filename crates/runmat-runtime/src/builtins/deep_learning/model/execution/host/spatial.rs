//! Common geometry for canonical column-major 2-D image operations.

use runmat_builtins::{DeepLearningAxisLabel as A, DeepLearningAxisLayout};

use crate::builtins::deep_learning::model::plan::axes::{AxisGeometryError, AxisPlan};

#[derive(Clone, Copy)]
pub(in crate::builtins::deep_learning) struct ImageAxes {
    pub spatial: [usize; 2],
    pub channels: usize,
    pub batch: Option<usize>,
    has_channel: bool,
}

impl ImageAxes {
    pub fn from_plan(axes: &AxisPlan) -> Option<Self> {
        let (height, width, channels, batch, has_channel) =
            match (axes.layout().axes(), axes.shape()) {
                ([A::Spatial, A::Spatial], [h, w]) => (*h, *w, 1, None, false),
                ([A::Spatial, A::Spatial, A::Channel], [h, w, c]) => (*h, *w, *c, None, true),
                ([A::Spatial, A::Spatial, A::Channel, A::Batch], [h, w, c, b]) => {
                    (*h, *w, *c, Some(*b), true)
                }
                _ => return None,
            };
        Some(Self {
            spatial: [height, width],
            channels,
            batch,
            has_channel,
        })
    }

    pub fn output(
        self,
        [height, width]: [usize; 2],
        channels: usize,
        explicit_channel: bool,
    ) -> Result<AxisPlan, AxisGeometryError> {
        let mut dims = vec![height, width];
        let mut labels = vec![A::Spatial, A::Spatial];
        if self.has_channel || explicit_channel {
            dims.push(channels);
            labels.push(A::Channel);
        }
        if let Some(batch) = self.batch {
            dims.push(batch);
            labels.push(A::Batch);
        }
        AxisPlan::new(DeepLearningAxisLayout::from_axes(&labels)?, &dims)
    }
}
