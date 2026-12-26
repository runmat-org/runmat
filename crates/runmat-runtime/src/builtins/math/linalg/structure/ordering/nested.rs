//! Weighted nested dissection. BFS layers are vertex separators because
//! endpoints of an edge differ in distance from the seed by at most one.
use super::*;
use crate::builtins::common::validation::value_text_scalar_string;
use std::collections::HashSet;

struct Options {
    weights: Vec<f64>,
    attempts: usize,
    iterations: usize,
    imbalance: f64,
    threshold: f64,
}

impl Options {
    fn parse(n: usize, args: &[Value]) -> BuiltinResult<Self> {
        let mut options = Self {
            weights: vec![1.; n],
            attempts: 1,
            iterations: 10,
            imbalance: 1.2,
            threshold: 0.,
        };
        if !args.len().is_multiple_of(2) {
            return Err(invalid("dissect", "expected name-value pairs"));
        }
        for pair in args.chunks_exact(2) {
            let key = value_text_scalar_string(&pair[0])
                .ok_or_else(|| invalid("dissect", "expected option name"))?
                .to_ascii_lowercase();
            if key == "vertexweights" {
                let w = vector("dissect", &pair[1])?;
                if w.len() != n || w.iter().any(|&x| x <= 0.) || !w.iter().sum::<f64>().is_finite()
                {
                    return Err(invalid(
                        "dissect",
                        "expected one positive finite weight per vertex",
                    ));
                }
                options.weights = w;
                continue;
            }
            let x = scalar("dissect", &pair[1])?;
            match key.as_str() {
                "numseparators" if x >= 1. && x.fract() == 0. => options.attempts = x as usize,
                "numiterations" if x >= 1. && x.fract() == 0. => options.iterations = x as usize,
                "maximbalance"
                    if (1.001..=1.999).contains(&x)
                        && (x * 1000. - (x * 1000.).round()).abs() < 1e-9 =>
                {
                    options.imbalance = x
                }
                "maxdegreethreshold" if x >= 0. && x.fract() == 0. => options.threshold = x,
                _ => return Err(invalid("dissect", format!("invalid option {key}"))),
            }
        }
        Ok(options)
    }
}

fn levels(graph: &[Vec<usize>], members: &HashSet<usize>, start: usize) -> Vec<Vec<usize>> {
    let mut seen = HashSet::from([start]);
    let mut layers = vec![vec![start]];
    loop {
        let mut next = vec![];
        for &i in layers.last().unwrap() {
            for &j in &graph[i] {
                if members.contains(&j) && seen.insert(j) {
                    next.push(j);
                }
            }
        }
        if next.is_empty() {
            break;
        }
        layers.push(next);
    }
    layers
}

fn separator(graph: &[Vec<usize>], part: &[usize], opt: &Options) -> Vec<usize> {
    let members: HashSet<_> = part.iter().copied().collect();
    let mut best = vec![];
    let mut score = f64::INFINITY;
    let total = part.iter().map(|&i| opt.weights[i]).sum::<f64>();
    for attempt in 0..opt.attempts.min(part.len()) {
        let mut seed = part[attempt * (part.len() / opt.attempts.max(1)).max(1)];
        let mut depth = 0;
        for _ in 0..opt.iterations {
            let layers = levels(graph, &members, seed);
            if layers.len() <= depth {
                break;
            }
            depth = layers.len();
            let mut left = 0.;
            for layer in &layers {
                let cost = layer.iter().map(|&i| opt.weights[i]).sum::<f64>();
                let right = total - left - cost;
                let penalty = (left.max(right) - 0.5 * opt.imbalance * total).max(0.);
                let candidate = cost + 2. * penalty;
                if best.is_empty() || candidate < score {
                    score = candidate;
                    best = layer.clone();
                }
                left += cost;
            }
            seed = *layers
                .last()
                .unwrap()
                .iter()
                .min_by_key(|&&i| graph[i].len())
                .unwrap();
        }
    }
    best
}

pub(super) fn dissect(
    cols: Vec<Vec<usize>>,
    args: &[Value],
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<Vec<usize>> {
    let n = cols.len();
    let opt = Options::parse(n, args)?;
    let mut graph = vec![vec![]; n];
    for (i, col) in cols.into_iter().enumerate() {
        for j in col {
            if i != j {
                graph[i].push(j);
                graph[j].push(i);
            }
        }
    }
    for list in &mut graph {
        list.sort_unstable();
        list.dedup();
    }
    let cutoff =
        opt.threshold * graph.iter().map(Vec::len).sum::<usize>() as f64 / (10. * n.max(1) as f64);
    let (dense, active): (Vec<_>, Vec<_>) =
        (0..n).partition(|&i| opt.threshold > 0. && graph[i].len() as f64 > cutoff);
    let mut stack = vec![(dense, true), (active, false)];
    let mut p = Vec::with_capacity(n);
    while let Some((mut part, emit)) = stack.pop() {
        if runtime.is_some_and(RuntimeContext::is_cancelled) {
            return Err(invalid("dissect", "ordering cancelled"));
        }
        if emit || part.len() <= 2 {
            p.extend(part);
            continue;
        }
        let mut remaining: HashSet<_> = part.iter().copied().collect();
        let mut components = vec![];
        for &start in &part {
            if !remaining.remove(&start) {
                continue;
            }
            let mut group = vec![start];
            let mut at = 0;
            while at < group.len() {
                for &j in &graph[group[at]] {
                    if remaining.remove(&j) {
                        group.push(j);
                    }
                }
                at += 1;
            }
            components.push(group);
        }
        if components.len() > 1 {
            stack.extend(components.into_iter().rev().map(|v| (v, false)));
            continue;
        }
        // A clique has no fill to avoid, regardless of the ordering.
        let nodes: HashSet<_> = part.iter().copied().collect();
        if part
            .iter()
            .all(|&i| graph[i].iter().filter(|j| nodes.contains(*j)).count() == part.len() - 1)
        {
            p.extend(part);
            continue;
        }
        part.sort_by_key(|&i| graph[i].len());
        let cut = separator(&graph, &part, &opt);
        let split: HashSet<_> = cut.iter().copied().collect();
        part.retain(|i| !split.contains(i));
        stack.push((cut, true));
        stack.push((part, false));
    }
    Ok(p)
}
