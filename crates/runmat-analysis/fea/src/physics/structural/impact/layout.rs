//! Order of nodes and elements inside the solver.
//!
//! Elements are sorted along a space-filling curve and nodes by first use, so an element
//! block and the nodes it reads sit close together in memory. Results are mapped back to the
//! caller's order.
use super::model::{ImpactElements, ImpactModel, SurfaceFace};

pub(super) struct Layout {
    /// Caller's element at each solver position.
    pub element: Vec<u32>,
    /// Caller's node at each solver position.
    pub node: Vec<u32>,
    /// Solver position of each caller node.
    pub position: Vec<u32>,
}

/// Interleaves the low 21 bits of `value` with two zero bits each.
fn spread(value: u64) -> u64 {
    let mut out = 0;
    for bit in 0..21 {
        out |= ((value >> bit) & 1) << (3 * bit);
    }
    out
}

impl Layout {
    pub fn new(model: &ImpactModel) -> Self {
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for point in &model.coordinates {
            for axis in 0..3 {
                low[axis] = low[axis].min(point[axis]);
                high[axis] = high[axis].max(point[axis]);
            }
        }
        let extent = (0..3)
            .map(|axis| high[axis] - low[axis])
            .fold(f64::MIN_POSITIVE, f64::max);
        let scale = ((1u64 << 21) - 1) as f64 / extent;
        let corners = |element: usize| -> &[u32] {
            match &model.elements {
                ImpactElements::Linear(list) => &list[element],
                ImpactElements::Quadratic(list) => &list[element][..4],
            }
        };
        let mut keyed: Vec<(u64, u32)> = (0..model.elements.len())
            .map(|element| {
                let key = (0..3)
                    .map(|axis| {
                        let mean = corners(element)
                            .iter()
                            .map(|&node| model.coordinates[node as usize][axis])
                            .sum::<f64>()
                            / 4.0;
                        spread(((mean - low[axis]) * scale) as u64) << axis
                    })
                    .fold(0, |key, bits| key | bits);
                (key, element as u32)
            })
            .collect();
        keyed.sort_unstable();
        let element: Vec<u32> = keyed.into_iter().map(|(_, element)| element).collect();
        let mut position = vec![u32::MAX; model.coordinates.len()];
        let mut node = Vec::with_capacity(model.coordinates.len());
        let mut visit = |id: u32| {
            if position[id as usize] == u32::MAX {
                position[id as usize] = node.len() as u32;
                node.push(id);
            }
        };
        for &item in &element {
            match &model.elements {
                ImpactElements::Linear(list) => list[item as usize].iter().for_each(|&n| visit(n)),
                ImpactElements::Quadratic(list) => {
                    list[item as usize].iter().for_each(|&n| visit(n))
                }
            }
        }
        for id in 0..model.coordinates.len() as u32 {
            visit(id);
        }
        Self {
            element,
            node,
            position,
        }
    }

    pub fn elements(&self, elements: &ImpactElements) -> ImpactElements {
        let place = |node: u32| self.position[node as usize];
        match elements {
            ImpactElements::Linear(list) => ImpactElements::Linear(
                self.element
                    .iter()
                    .map(|&e| list[e as usize].map(place))
                    .collect(),
            ),
            ImpactElements::Quadratic(list) => ImpactElements::Quadratic(
                self.element
                    .iter()
                    .map(|&e| list[e as usize].map(place))
                    .collect(),
            ),
        }
    }

    pub fn by_element<T: Copy>(&self, values: &[T]) -> Vec<T> {
        self.element.iter().map(|&e| values[e as usize]).collect()
    }

    pub fn by_node<T: Copy>(&self, values: &[T]) -> Vec<T> {
        self.node.iter().map(|&n| values[n as usize]).collect()
    }

    pub fn faces(&self, faces: &[SurfaceFace]) -> Vec<SurfaceFace> {
        faces
            .iter()
            .map(|face| SurfaceFace {
                nodes: face
                    .nodes
                    .iter()
                    .map(|&n| self.position[n as usize])
                    .collect(),
                body: face.body,
            })
            .collect()
    }

    /// Values in the caller's order.
    pub fn restore<T: Copy + Default>(order: &[u32], values: &[T]) -> Vec<T> {
        let mut out = vec![T::default(); values.len()];
        for (value, &index) in values.iter().zip(order) {
            out[index as usize] = *value;
        }
        out
    }
}
