//! Nodal volumes of linear meshes (Bonet and Burton 1998). Each node averages the volume of
//! the elements around it that share its material and body, so a pressure never crosses a
//! material boundary.
use super::block::{ElementBlock, BLOCK_ELEMENTS};
use super::material::{mean_stress, volumetric_energy, ImpactMaterial};

const TASK_GROUPS: usize = 1024;

pub(super) struct NodalVolumes {
    /// Group of each element node, four per element.
    group: Vec<u32>,
    /// Elements of each group, compressed by `start`.
    start: Vec<u32>,
    elements: Vec<u32>,
    bulk: Vec<f64>,
    reference: Vec<f64>,
    ratio: Vec<f64>,
    volumes: Vec<Vec<f64>>,
}

impl NodalVolumes {
    pub fn new(
        elements: &[[u32; 4]],
        element_material: &[u32],
        element_body: &[u32],
        materials: &[ImpactMaterial],
        blocks: &[ElementBlock],
        x: &[[f64; 3]],
    ) -> Self {
        let mut keyed: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(elements.len() * 4);
        for (id, nodes) in elements.iter().enumerate() {
            for (local, &node) in nodes.iter().enumerate() {
                keyed.push((
                    node,
                    element_material[id],
                    element_body[id],
                    (id * 4 + local) as u32,
                ));
            }
        }
        keyed.sort_unstable();
        let mut out = Self {
            group: vec![0; elements.len() * 4],
            start: vec![0],
            elements: Vec::with_capacity(keyed.len()),
            bulk: Vec::new(),
            reference: Vec::new(),
            ratio: Vec::new(),
            volumes: blocks.iter().map(|block| vec![0.0; block.len()]).collect(),
        };
        for group in keyed.chunk_by(|a, b| (a.0, a.1, a.2) == (b.0, b.1, b.2)) {
            let id = out.bulk.len() as u32;
            let mut volume = 0.0;
            for &(_, _, _, entry) in group {
                out.group[entry as usize] = id;
                let element = entry as usize / 4;
                out.elements.push(element as u32);
                volume += 0.25
                    * blocks[element / BLOCK_ELEMENTS]
                        .linear_volume(element % BLOCK_ELEMENTS, x)
                        .0;
            }
            out.start.push(out.elements.len() as u32);
            out.bulk.push(materials[group[0].1 as usize].bulk);
            out.reference.push(volume);
        }
        out.ratio = vec![1.0; out.bulk.len()];
        out
    }

    pub fn update(&mut self, blocks: &[ElementBlock], x: &[[f64; 3]]) {
        runmat_cpu_execution::for_each_mut_indexed(&mut self.volumes, |index, volumes| {
            for (local, volume) in volumes.iter_mut().enumerate() {
                *volume = blocks[index].linear_volume(local, x).1;
            }
        });
        let (start, elements, volumes, reference) =
            (&self.start, &self.elements, &self.volumes, &self.reference);
        let mut tasks: Vec<&mut [f64]> = self.ratio.chunks_mut(TASK_GROUPS).collect();
        runmat_cpu_execution::for_each_mut_indexed(&mut tasks, |task, ratios| {
            for (local, ratio) in ratios.iter_mut().enumerate() {
                let group = task * TASK_GROUPS + local;
                let members = &elements[start[group] as usize..start[group + 1] as usize];
                let sum: f64 = members
                    .iter()
                    .map(|&e| volumes[e as usize / BLOCK_ELEMENTS][e as usize % BLOCK_ELEMENTS])
                    .sum();
                *ratio = 0.25 * sum / reference[group];
            }
        });
    }

    /// Mean Cauchy stress of an element from its four nodal volume ratios.
    #[inline(always)]
    pub fn pressure(&self, element: usize) -> f64 {
        let mut sum = 0.0;
        for &group in &self.group[element * 4..element * 4 + 4] {
            sum += mean_stress(self.bulk[group as usize], self.ratio[group as usize]);
        }
        0.25 * sum
    }

    pub fn energy(&self) -> f64 {
        (0..self.bulk.len())
            .map(|g| self.reference[g] * volumetric_energy(self.bulk[g], self.ratio[g]))
            .sum()
    }
}
