//! Plan and replay dense tensor-network contractions without tensor values.
//!
//! An index occurs in one input tensor (an open leg) or in two different
//! input tensors (an edge). Every contraction sums all common labels; labels
//! not shared by the two operands remain. Disconnected components are
//! supported. Repeated labels within one tensor and hyperedges are not.

mod sparsity;

pub use sparsity::{
    SparseJoinProductEstimate, SparsePlanStepEstimate, SparsityAwareNetworkPlan,
    SparsityAwarePlanningError, SparsityAwarePlanningLimits, plan_sparsity_aware_network,
    plan_sparsity_aware_network_with_shape_cap,
};

use std::{
    collections::BTreeMap,
    fmt,
    ops::Bound::{Excluded, Unbounded},
};

/// A label and its positive cardinality. Labels need not be consecutive.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NetworkIndex {
    pub label: usize,
    pub cardinality: u64,
}

/// Two live tensor IDs. Inputs have IDs `0..n`; step `i` creates ID `n+i`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NetworkPair {
    pub left: usize,
    pub right: usize,
}

/// Exact counts in the usual dense sum-of-products model, not timings.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NetworkCost {
    pub multiplications: u128,
    pub additions: u128,
    /// Largest number of entries in one input, intermediate, or output tensor.
    /// This is not a bound on simultaneously resident entries or memory.
    pub peak_tensor_entries: u128,
}

/// Shape and scalar counts for one reported contraction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NetworkStep {
    pub pair: NetworkPair,
    pub result_id: usize,
    /// Cartesian size of all summed indices; one if none are shared.
    pub summed_entries: u128,
    pub output_entries: u128,
    pub multiplications: u128,
    pub additions: u128,
}

/// A complete checked schedule and its exact abstract operation counts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NetworkPlan {
    pub steps: Vec<NetworkStep>,
    /// Open labels, in ascending order. Empty denotes a scalar.
    pub output_labels: Vec<usize>,
    pub output_entries: u128,
    pub cost: NetworkCost,
    /// Consumed logical shape and pair-probe credits, not runtime operations.
    pub work_used: usize,
}

/// Input-size and logical work limits shared by planning and replay.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NetworkPlanLimits {
    pub max_tensors: usize,
    pub max_indices: usize,
    /// Charge once per input tensor, index declaration, and label occurrence.
    /// Each pair probe and each committed shape update also cost one plus the
    /// combined number of labels in the operands. Sorting and map bookkeeping
    /// take additional machine work; this counter does not measure CPU time.
    pub max_work: usize,
}

impl Default for NetworkPlanLimits {
    fn default() -> Self {
        Self {
            max_tensors: 128,
            max_indices: 4096,
            max_work: 4_000_000,
        }
    }
}

/// Phase reached when the logical work limit is exhausted.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NetworkWorkStage {
    ValidateInputs,
    ProbeCandidates,
    ReplayStep,
    UpdateShape,
}

/// No partial plan is returned for these errors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NetworkPlanError {
    EmptyNetwork,
    TooManyTensors { count: usize, limit: usize },
    TooManyIndices { count: usize, limit: usize },
    TensorIdOverflow,
    DuplicateIndex { label: usize },
    ZeroCardinality { label: usize },
    UnknownIndex { tensor: usize, label: usize },
    RepeatedIndexInTensor { tensor: usize, label: usize },
    Hyperedge { label: usize },
    UnusedIndex { label: usize },
    InputSizeOverflow { tensor: usize },
    ContractionOverflow { step: usize, pair: NetworkPair },
    IncorrectStepCount { count: usize, expected: usize },
    InvalidPair { step: usize, pair: NetworkPair },
    WorkLimit { stage: NetworkWorkStage },
}

impl fmt::Display for NetworkPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::EmptyNetwork => f.write_str("at least one tensor is required"),
            Self::TooManyTensors { count, limit } => {
                write!(f, "network has {count} tensors, above the limit of {limit}")
            }
            Self::TooManyIndices { count, limit } => {
                write!(f, "network has {count} indices, above the limit of {limit}")
            }
            Self::TensorIdOverflow => f.write_str("intermediate tensor ID exceeds usize"),
            Self::DuplicateIndex { label } => write!(f, "duplicate declaration for label {label}"),
            Self::ZeroCardinality { label } => write!(f, "zero cardinality for label {label}"),
            Self::UnknownIndex { tensor, label } => {
                write!(f, "tensor {tensor} uses undeclared label {label}")
            }
            Self::RepeatedIndexInTensor { tensor, label } => {
                write!(f, "label {label} repeats within tensor {tensor}")
            }
            Self::Hyperedge { label } => write!(f, "label {label} occurs in more than two tensors"),
            Self::UnusedIndex { label } => write!(f, "declared label {label} is unused"),
            Self::InputSizeOverflow { tensor } => write!(f, "size of tensor {tensor} exceeds u128"),
            Self::ContractionOverflow { step, pair } => write!(
                f,
                "shape or counts exceed u128 at step {step}, pair ({}, {})",
                pair.left, pair.right
            ),
            Self::IncorrectStepCount { count, expected } => {
                write!(f, "schedule has {count} steps; expected {expected}")
            }
            Self::InvalidPair { step, pair } => write!(
                f,
                "step {step} does not name two distinct live tensors: ({}, {})",
                pair.left, pair.right
            ),
            Self::WorkLimit { stage } => write!(f, "work limit reached during {stage:?}"),
        }
    }
}

impl std::error::Error for NetworkPlanError {}

struct Shape {
    labels: Vec<usize>,
    entries: u128,
}

struct Network {
    dimensions: BTreeMap<usize, u64>,
    live: BTreeMap<usize, Shape>,
    cost: NetworkCost,
}

struct Work {
    remaining: usize,
}

impl Work {
    fn spend(&mut self, credits: usize, stage: NetworkWorkStage) -> Result<(), NetworkPlanError> {
        self.remaining = self
            .remaining
            .checked_sub(credits)
            .ok_or(NetworkPlanError::WorkLimit { stage })?;
        Ok(())
    }

    fn pair(
        &mut self,
        a: &Shape,
        b: &Shape,
        stage: NetworkWorkStage,
    ) -> Result<(), NetworkPlanError> {
        let credits = a
            .labels
            .len()
            .checked_add(b.labels.len())
            .and_then(|n| n.checked_add(1))
            .ok_or(NetworkPlanError::WorkLimit { stage })?;
        self.spend(credits, stage)
    }
}

impl Network {
    fn prepare(
        indices: &[NetworkIndex],
        tensors: &[&[usize]],
        limits: NetworkPlanLimits,
        work: &mut Work,
    ) -> Result<Self, NetworkPlanError> {
        let n = tensors.len();
        if n == 0 {
            return Err(NetworkPlanError::EmptyNetwork);
        }
        if n > limits.max_tensors {
            return Err(NetworkPlanError::TooManyTensors {
                count: n,
                limit: limits.max_tensors,
            });
        }
        if indices.len() > limits.max_indices {
            return Err(NetworkPlanError::TooManyIndices {
                count: indices.len(),
                limit: limits.max_indices,
            });
        }
        if n > 1 {
            n.checked_add(n - 2)
                .ok_or(NetworkPlanError::TensorIdOverflow)?;
        }
        let stage = NetworkWorkStage::ValidateInputs;
        work.spend(n, stage)?;
        work.spend(indices.len(), stage)?;

        let mut declarations = BTreeMap::new();
        for index in indices {
            if index.cardinality == 0 {
                return Err(NetworkPlanError::ZeroCardinality { label: index.label });
            }
            if declarations
                .insert(index.label, (index.cardinality, 0))
                .is_some()
            {
                return Err(NetworkPlanError::DuplicateIndex { label: index.label });
            }
        }

        let mut live = BTreeMap::new();
        let mut cost = NetworkCost::default();
        for (tensor, labels) in tensors.iter().enumerate() {
            work.spend(labels.len(), stage)?;
            let mut labels = labels.to_vec();
            labels.sort_unstable();
            if let Some(pair) = labels.windows(2).find(|p| p[0] == p[1]) {
                return Err(NetworkPlanError::RepeatedIndexInTensor {
                    tensor,
                    label: pair[0],
                });
            }

            let mut entries = 1u128;
            for &label in &labels {
                let (cardinality, degree) = declarations
                    .get_mut(&label)
                    .ok_or(NetworkPlanError::UnknownIndex { tensor, label })?;
                if *degree == 2 {
                    return Err(NetworkPlanError::Hyperedge { label });
                }
                *degree += 1;
                entries = entries
                    .checked_mul(u128::from(*cardinality))
                    .ok_or(NetworkPlanError::InputSizeOverflow { tensor })?;
            }
            cost.peak_tensor_entries = cost.peak_tensor_entries.max(entries);
            live.insert(tensor, Shape { labels, entries });
        }

        let mut dimensions = BTreeMap::new();
        for (label, (cardinality, degree)) in declarations {
            if degree == 0 {
                return Err(NetworkPlanError::UnusedIndex { label });
            }
            dimensions.insert(label, cardinality);
        }
        Ok(Self {
            dimensions,
            live,
            cost,
        })
    }

    fn summed_size(&self, a: &Shape, b: &Shape) -> (bool, u128) {
        let mut a = a.labels.as_slice();
        let mut b = b.labels.as_slice();
        let mut shared = false;
        let mut size = 1u128;
        while let (Some((&x, rest_a)), Some((&y, rest_b))) = (a.split_first(), b.split_first()) {
            match x.cmp(&y) {
                std::cmp::Ordering::Less => a = rest_a,
                std::cmp::Ordering::Greater => b = rest_b,
                std::cmp::Ordering::Equal => {
                    // Every partial product divides either validated operand size.
                    size = size
                        .checked_mul(u128::from(self.dimensions[&x]))
                        .expect("shared labels are a subset of a validated shape");
                    shared = true;
                    a = rest_a;
                    b = rest_b;
                }
            }
        }
        (shared, size)
    }

    fn estimate(
        &self,
        a: &Shape,
        b: &Shape,
        pair: NetworkPair,
        result_id: usize,
        summed_entries: u128,
    ) -> Option<(NetworkStep, NetworkCost)> {
        // Each operand includes the shared labels exactly once. Divide
        // them out of both operands before multiplying the open sizes.
        let output_entries =
            (a.entries / summed_entries).checked_mul(b.entries / summed_entries)?;
        let multiplications = output_entries.checked_mul(summed_entries)?;
        let additions = multiplications - output_entries;
        let step = NetworkStep {
            pair,
            result_id,
            summed_entries,
            output_entries,
            multiplications,
            additions,
        };
        let cost = NetworkCost {
            multiplications: self.cost.multiplications.checked_add(multiplications)?,
            additions: self.cost.additions.checked_add(additions)?,
            peak_tensor_entries: self.cost.peak_tensor_entries.max(output_entries),
        };
        Some((step, cost))
    }

    fn greedy(
        &self,
        step: usize,
        result_id: usize,
        work: &mut Work,
    ) -> Result<(NetworkStep, NetworkCost), NetworkPlanError> {
        let mut best: [Option<(NetworkStep, NetworkCost)>; 2] = [None, None];
        let mut first = [None, None];
        for (&left, a) in &self.live {
            for (&right, b) in self.live.range((Excluded(left), Unbounded)) {
                work.pair(a, b, NetworkWorkStage::ProbeCandidates)?;
                let pair = NetworkPair { left, right };
                let (shared, summed_entries) = self.summed_size(a, b);
                let kind = usize::from(shared);
                first[kind].get_or_insert(pair);
                if let Some(candidate) = self.estimate(a, b, pair, result_id, summed_entries) {
                    let score = |s: NetworkStep| {
                        (
                            s.output_entries,
                            s.multiplications,
                            s.pair.left,
                            s.pair.right,
                        )
                    };
                    if best[kind].is_none_or(|(old, _)| score(candidate.0) < score(old)) {
                        best[kind] = Some(candidate);
                    }
                }
            }
        }
        let kind = usize::from(first[1].is_some());
        // When this method is called, there are at least two live tensors.
        let pair = first[kind].expect("live tensor pair");
        best[kind].ok_or(NetworkPlanError::ContractionOverflow { step, pair })
    }

    fn replay(
        &self,
        step: usize,
        result_id: usize,
        pair: NetworkPair,
        work: &mut Work,
    ) -> Result<(NetworkStep, NetworkCost), NetworkPlanError> {
        let invalid = NetworkPlanError::InvalidPair { step, pair };
        if pair.left == pair.right {
            return Err(invalid);
        }
        let a = self.live.get(&pair.left).ok_or(invalid)?;
        let b = self.live.get(&pair.right).ok_or(invalid)?;
        work.pair(a, b, NetworkWorkStage::ReplayStep)?;
        let (_, summed_entries) = self.summed_size(a, b);
        self.estimate(a, b, pair, result_id, summed_entries)
            .ok_or(NetworkPlanError::ContractionOverflow { step, pair })
    }

    fn update(
        &mut self,
        step: NetworkStep,
        cost: NetworkCost,
        work: &mut Work,
    ) -> Result<(), NetworkPlanError> {
        // Both keys were selected from this map; only this method mutates it.
        let a = self.live.remove(&step.pair.left).expect("live left tensor");
        let b = self
            .live
            .remove(&step.pair.right)
            .expect("live right tensor");
        work.pair(&a, &b, NetworkWorkStage::UpdateShape)?;
        let labels = symmetric_difference(&a.labels, &b.labels);
        self.live.insert(
            step.result_id,
            Shape {
                labels,
                entries: step.output_entries,
            },
        );
        self.cost = cost;
        Ok(())
    }
}

fn symmetric_difference(mut a: &[usize], mut b: &[usize]) -> Vec<usize> {
    let mut labels = Vec::new();
    while let (Some((&x, rest_a)), Some((&y, rest_b))) = (a.split_first(), b.split_first()) {
        match x.cmp(&y) {
            std::cmp::Ordering::Less => {
                labels.push(x);
                a = rest_a;
            }
            std::cmp::Ordering::Greater => {
                labels.push(y);
                b = rest_b;
            }
            std::cmp::Ordering::Equal => {
                a = rest_a;
                b = rest_b;
            }
        }
    }
    labels.extend_from_slice(a);
    labels.extend_from_slice(b);
    labels
}

/// Proposes a checked, deterministic greedy order. Prefer pairs that share
/// a label to outer products. In that category, minimize the output tensor
/// size, then scalar multiplications, then the pair of tensor IDs. Skip
/// candidates whose shape or accumulated counts do not fit `u128`; if the
/// preferred category has no representable choice, report overflow.
///
/// This is a heuristic, not a proof of minimum work or peak size. Neither
/// the planner nor the replay function allocates entries of a tensor.
pub fn plan_tensor_network(
    indices: &[NetworkIndex],
    tensors: &[&[usize]],
    limits: NetworkPlanLimits,
) -> Result<NetworkPlan, NetworkPlanError> {
    run(indices, tensors, None, limits)
}

/// Checks an arbitrary complete pairwise schedule, independently recomputing
/// every cost from the original declarations and live labels. Pairs may be in
/// either ID order; both IDs must be different and live. Exactly `n - 1`
/// steps are required, and no caller-supplied cost estimates are accepted.
pub fn replay_tensor_network(
    indices: &[NetworkIndex],
    tensors: &[&[usize]],
    schedule: &[NetworkPair],
    limits: NetworkPlanLimits,
) -> Result<NetworkPlan, NetworkPlanError> {
    run(indices, tensors, Some(schedule), limits)
}

fn run(
    indices: &[NetworkIndex],
    tensors: &[&[usize]],
    schedule: Option<&[NetworkPair]>,
    limits: NetworkPlanLimits,
) -> Result<NetworkPlan, NetworkPlanError> {
    let mut work = Work {
        remaining: limits.max_work,
    };
    let mut network = Network::prepare(indices, tensors, limits, &mut work)?;
    let n = tensors.len();
    let expected = n - 1;
    if let Some(count) = schedule
        .map(<[NetworkPair]>::len)
        .filter(|&n| n != expected)
    {
        return Err(NetworkPlanError::IncorrectStepCount { count, expected });
    }
    let mut steps = Vec::new();
    for step in 0..expected {
        let result_id = n + step;
        let (next, cost) = match schedule {
            Some(schedule) => network.replay(step, result_id, schedule[step], &mut work)?,
            None => network.greedy(step, result_id, &mut work)?,
        };
        network.update(next, cost, &mut work)?;
        steps.push(next);
    }
    let (_, output) = network.live.pop_first().expect("final live tensor");
    Ok(NetworkPlan {
        steps,
        output_labels: output.labels,
        output_entries: output.entries,
        cost: network.cost,
        work_used: limits.max_work - work.remaining,
    })
}
