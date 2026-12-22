//! Fixed-order minimal-span trellises and their signed 0/1 network factors.

use crate::{
    explicit::{Error as TensorError, Limits, PrimeField, Resource, SparseTensor},
    network_execute::LabeledSparseTensor,
    network_plan::NetworkIndex,
};

use super::{Budget, CodePrimePower, LinearCode, LinearCodeError, check_word, echelon, inverse};
use crate::explicit::Shape;

/// State and edge enumeration limits for an actual trellis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinearCodeTrellisLimits {
    pub max_states_per_boundary: usize,
    pub max_total_states: usize,
    pub max_total_transitions: usize,
    /// Separate entry, requested byte and logical work limits for scratch and output.
    pub storage: Limits,
}

impl Default for LinearCodeTrellisLimits {
    fn default() -> Self {
        Self {
            max_states_per_boundary: 100_000,
            max_total_states: 1_000_000,
            max_total_transitions: 1_000_000,
            storage: Limits::default(),
        }
    }
}

/// Exact minimal state sizes for a supplied order, with factored edge counts.
#[derive(Debug, Eq, PartialEq)]
pub struct LinearCodeTrellisProfile {
    coordinate_order: Vec<usize>,
    state_sizes: Vec<CodePrimePower>,
    transition_sizes: Vec<CodePrimePower>,
}

impl LinearCodeTrellisProfile {
    /// Original coordinate labels, listed in trellis order.
    pub fn coordinate_order(&self) -> &[usize] {
        &self.coordinate_order
    }

    /// The minimal number of states at each of the boundaries, starting at zero.
    pub fn state_sizes(&self) -> &[CodePrimePower] {
        &self.state_sizes
    }

    /// Number of transitions at each successive coordinate of this realization.
    pub fn transition_sizes(&self) -> &[CodePrimePower] {
        &self.transition_sizes
    }
}

/// One deterministic transition between two successive boundaries.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct LinearCodeTransition {
    pub from_state: usize,
    pub symbol: u64,
    pub to_state: usize,
}

/// A complete deterministic trellis. Initial and final state IDs are zero.
#[derive(Debug, Eq, PartialEq)]
pub struct LinearCodeTrellis {
    field: PrimeField,
    coordinate_order: Vec<usize>,
    state_counts: Vec<usize>,
    layers: Vec<Vec<LinearCodeTransition>>,
}

impl LinearCodeTrellis {
    /// Original coordinate labels, listed in trellis order.
    pub fn coordinate_order(&self) -> &[usize] {
        &self.coordinate_order
    }

    /// Materialized numbering capacity at each boundary, not a dense state table.
    pub fn state_counts(&self) -> &[usize] {
        &self.state_counts
    }

    /// Layers ordered by the supplied coordinates; each is sorted by state and symbol.
    pub fn layers(&self) -> impl ExactSizeIterator<Item = &[LinearCodeTransition]> + '_ {
        self.layers.iter().map(Vec::as_slice)
    }

    /// Find the unique accepting state trace for an exact word, if it belongs.
    ///
    /// The word is supplied in original coordinate order. The returned state
    /// IDs follow the configured trellis order; both endpoints have ID zero.
    /// No nearest-word or error-correction search is performed.
    ///
    /// # Errors
    /// Rejects wrong-length words, noncanonical symbols, or exhausted limits.
    pub fn trace_word(
        &self,
        word: &[u64],
        limits: Limits,
    ) -> Result<Option<Vec<usize>>, LinearCodeError> {
        let mut budget = Budget::new(limits);
        check_word(word, self.coordinate_order.len(), self.field, &mut budget)?;
        budget.entries(self.state_counts.len())?;
        let mut states = budget.reserve(self.state_counts.len())?;
        let mut state = 0;
        states.push(state);
        for (&coordinate, layer) in self.coordinate_order.iter().zip(&self.layers) {
            let lookup = (usize::BITS - layer.len().leading_zeros()) as usize + 1;
            budget.work(lookup)?;
            let wanted = (state, word[coordinate]);
            let found = layer.binary_search_by_key(&wanted, |edge| (edge.from_state, edge.symbol));
            let Ok(edge) = found else {
                return Ok(None);
            };
            state = layer[edge].to_state;
            states.push(state);
        }
        Ok((state == 0).then_some(states))
    }

    /// Encode exact transition indicators as a sparse signed-integer network.
    ///
    /// There is one sparse tensor per coordinate, with the symbol axis open
    /// and adjacent state axes shared. Boundary states are implicit. Open
    /// labels are the original coordinate numbers, so the existing executor
    /// returns axes in original order, independent of the trellis order.
    ///
    /// # Errors
    /// Returns shape, entry, work, byte, or allocation errors. The COO
    /// ambient volume of each factor must fit usize even when few entries exist.
    pub fn to_sparse_network(
        &self,
        limits: Limits,
    ) -> Result<LinearCodeTrellisNetwork, LinearCodeError> {
        let mut budget = Budget::new(limits);
        let width = self.coordinate_order.len();
        let indices_count = width
            .checked_add(width - 1)
            .ok_or(TensorError::LimitExceeded(Resource::Entries))?;
        let alphabet =
            usize::try_from(self.field.modulus()).map_err(|_| TensorError::ShapeOverflow)?;
        budget.work(indices_count)?;
        budget.entries(indices_count)?;
        let mut indices = budget.reserve(indices_count)?;
        for label in 0..width {
            indices.push(NetworkIndex {
                label,
                cardinality: self.field.modulus(),
            });
        }
        for (index, &states) in self.state_counts[1..width].iter().enumerate() {
            let cardinality = u64::try_from(states).map_err(|_| TensorError::ShapeOverflow)?;
            indices.push(NetworkIndex {
                label: width + index,
                cardinality,
            });
        }
        let mut tensors = budget.reserve(width)?;
        let mut labels = budget.reserve(width)?;
        for (position, edges) in self.layers.iter().enumerate() {
            let before = self.state_counts[position];
            let after = self.state_counts[position + 1];
            let dimensions = [before, alphabet, after];
            let axis_ids = [
                width + position - 1,
                self.coordinate_order[position],
                width + position,
            ];
            let start_axis = usize::from(position == 0);
            let stop_axis = 3 - usize::from(position + 1 == width);
            let shape = Shape::checked(&dimensions[start_axis..stop_axis], &mut budget)?;
            budget.entries(edges.len())?;
            budget.loop_work(edges.len(), 3)?;
            let mut entries = budget.reserve(edges.len())?;
            for edge in edges {
                // Both exterior state sizes are one. This formula remains
                // correct when those singleton axes are omitted.
                let offset =
                    (edge.from_state * alphabet + edge.symbol as usize) * after + edge.to_state;
                entries.push((offset, 1));
            }
            labels.push(budget.copy(&axis_ids[start_axis..stop_axis])?);
            tensors.push(SparseTensor::from_sorted_entries(
                shape,
                entries,
                &mut budget,
            )?);
        }
        Ok(LinearCodeTrellisNetwork {
            indices,
            labels,
            tensors,
        })
    }
}

/// Owned factors for replay with the existing sparse signed-integer executor.
#[derive(Debug, Eq, PartialEq)]
pub struct LinearCodeTrellisNetwork {
    indices: Vec<NetworkIndex>,
    labels: Vec<Vec<usize>>,
    tensors: Vec<SparseTensor>,
}

impl LinearCodeTrellisNetwork {
    /// Symbol and state index declarations in the executor's representation.
    pub fn indices(&self) -> &[NetworkIndex] {
        &self.indices
    }

    /// Borrow the tensor inputs with their declared physical axis labels.
    pub fn inputs(&self) -> impl ExactSizeIterator<Item = LabeledSparseTensor<'_>> + '_ {
        self.labels
            .iter()
            .zip(&self.tensors)
            .map(|(labels, tensor)| LabeledSparseTensor { labels, tensor })
    }
}

#[derive(Clone, Copy)]
struct Span {
    start: usize,
    end: usize,
}

impl Span {
    fn covers(self, position: usize) -> bool {
        self.start <= position && position <= self.end
    }
}

struct SpanModel {
    basis: Vec<u64>,
    spans: Vec<Span>,
    profile: LinearCodeTrellisProfile,
}

impl LinearCode {
    /// Compute factored minimal state counts for an explicitly supplied order.
    ///
    /// The order must be a permutation of the original coordinates. This is
    /// a fixed-order result only; it does not search for a smaller order.
    /// No states, transitions, or codewords are enumerated.
    ///
    /// # Errors
    /// Rejects invalid orders or exhausted arithmetic/allocation limits.
    pub fn trellis_profile(
        &self,
        coordinate_order: &[usize],
        limits: Limits,
    ) -> Result<LinearCodeTrellisProfile, LinearCodeError> {
        Ok(self
            .span_model(coordinate_order, &mut Budget::new(limits))?
            .profile)
    }

    /// Construct a deterministic minimal-state trellis in the specified order.
    ///
    /// The method starts from a basis with distinct left and right endpoints.
    /// Active coefficients form the states; only the coefficients covering
    /// each coordinate are enumerated. A full codeword has exactly one path.
    /// No list of codewords is materialized. State minimality is for the
    /// supplied coordinate order (Volume I, Theorem 5.6).
    ///
    /// # Errors
    /// Rejects invalid orders, too many states or transitions, or exhausted
    /// storage limits. The enumeration is admitted before creating transitions.
    pub fn trellis(
        &self,
        coordinate_order: &[usize],
        limits: LinearCodeTrellisLimits,
    ) -> Result<LinearCodeTrellis, LinearCodeError> {
        let mut budget = Budget::new(limits.storage);
        let model = self.span_model(coordinate_order, &mut budget)?;
        let boundaries = model.profile.state_sizes.len();
        let mut state_counts = budget.reserve(boundaries)?;
        budget.work(boundaries)?;
        let mut total_states = 0_usize;
        for (boundary, &required) in model.profile.state_sizes.iter().enumerate() {
            let count = required
                .bounded_count(limits.max_states_per_boundary)
                .ok_or(LinearCodeError::StateLimit {
                    boundary,
                    required,
                    limit: limits.max_states_per_boundary,
                })?;
            total_states = total_states
                .checked_add(count)
                .filter(|&value| value <= limits.max_total_states)
                .ok_or(LinearCodeError::TotalStateLimit {
                    limit: limits.max_total_states,
                })?;
            state_counts.push(count);
        }
        let mut remaining = limits.max_total_transitions;
        let mut transition_counts = budget.reserve(self.coordinates)?;
        budget.work(self.coordinates)?;
        for (position, &required) in model.profile.transition_sizes.iter().enumerate() {
            let count =
                required
                    .bounded_count(remaining)
                    .ok_or(LinearCodeError::TransitionLimit {
                        position,
                        required,
                        remaining,
                    })?;
            remaining -= count;
            budget.entries(count)?;
            budget.loop_work(count, self.dimension.saturating_mul(7).saturating_add(1))?;
            budget.sort_work(count)?;
            transition_counts.push(count);
        }
        let mut layers = budget.reserve(self.coordinates)?;
        // Reserve all per-layer output buffers before enumerating any edges.
        for &count in &transition_counts {
            layers.push(budget.reserve(count)?);
        }
        let alphabet = u128::from(self.field.modulus());
        for (position, (layer, count)) in layers.iter_mut().zip(transition_counts).enumerate() {
            for number in 0..count {
                let mut digits = number as u128;
                let (mut from, mut to, mut symbol) = (0_u128, 0_u128, 0_u64);
                for (row, &span) in model.spans.iter().enumerate() {
                    if !span.covers(position) {
                        continue;
                    }
                    let coefficient = digits % alphabet;
                    digits /= alphabet;
                    if span.start < position {
                        from = from * alphabet + coefficient;
                    }
                    if position < span.end {
                        to = to * alphabet + coefficient;
                    }
                    let value = model.basis[row * self.coordinates + position];
                    symbol = self
                        .field
                        .add(symbol, self.field.multiply(coefficient as u64, value));
                }
                // Boundary radix powers have already been admitted as usize.
                layer.push(LinearCodeTransition {
                    from_state: from as usize,
                    symbol,
                    to_state: to as usize,
                });
            }
            layer.sort_unstable();
            debug_assert!(layer.windows(2).all(|pair| {
                (pair[0].from_state, pair[0].symbol) != (pair[1].from_state, pair[1].symbol)
            }));
        }
        Ok(LinearCodeTrellis {
            field: self.field,
            coordinate_order: model.profile.coordinate_order,
            state_counts,
            layers,
        })
    }

    fn span_model(
        &self,
        order: &[usize],
        budget: &mut Budget,
    ) -> Result<SpanModel, LinearCodeError> {
        self.check_coordinates(order.len())?;
        budget.entries(order.len())?;
        budget.work(order.len())?;
        let mut seen: Vec<bool> = budget.reserve(order.len())?;
        seen.resize(order.len(), false);
        for (position, &coordinate) in order.iter().enumerate() {
            let Some(seen) = seen.get_mut(coordinate) else {
                return Err(LinearCodeError::CoordinateOutOfRange {
                    position,
                    coordinate,
                });
            };
            if *seen {
                return Err(LinearCodeError::DuplicateCoordinate { coordinate });
            }
            *seen = true;
        }

        budget.entries(self.basis.len())?;
        budget.work(self.basis.len())?;
        let mut basis = budget.reserve(self.basis.len())?;
        for row in self.basis.chunks_exact(self.coordinates) {
            basis.extend(order.iter().map(|&index| row[index]));
        }
        let rank = echelon(
            &mut basis,
            self.dimension,
            self.coordinates,
            self.field,
            budget,
        )?;
        debug_assert_eq!(rank, self.dimension);
        let spans = make_minimal_spans(&mut basis, self.coordinates, self.field, budget)?;
        let boundaries = order
            .len()
            .checked_add(1)
            .ok_or(TensorError::LimitExceeded(Resource::Entries))?;
        budget.entries(boundaries)?;
        budget.work(boundaries)?;
        budget.loop_work(order.len(), self.dimension.saturating_mul(2))?;
        let mut state_sizes = budget.reserve(boundaries)?;
        let mut transition_sizes = budget.reserve(order.len())?;
        for position in 0..order.len() {
            let mut state_width = 0;
            let mut edge_width = 0;
            for &span in &spans {
                if span.covers(position) {
                    edge_width += 1;
                    state_width += usize::from(span.start < position);
                }
            }
            state_sizes.push(self.power(state_width));
            transition_sizes.push(self.power(edge_width));
        }
        state_sizes.push(self.power(0));
        let profile = LinearCodeTrellisProfile {
            coordinate_order: budget.copy(order)?,
            state_sizes,
            transition_sizes,
        };
        Ok(SpanModel {
            basis,
            spans,
            profile,
        })
    }
}

// Forward echelon reduction gives increasing distinct span starts. To make
// the ends distinct, process columns from right to left, using the row with
// the latest start among equal endings. Elimination only shortens the other
// rows' right endpoints and never alters their earlier leading positions.
// Thus any nonzero combination starts/ends at the earliest/latest endpoint
// of its participating rows. The prefix- and suffix-supported subcodes are
// generated by the rows wholly on the corresponding side, so the remaining
// active coefficients encode their quotient (and the minimal state size).
fn make_minimal_spans(
    basis: &mut [u64],
    width: usize,
    field: PrimeField,
    budget: &mut Budget,
) -> Result<Vec<Span>, LinearCodeError> {
    let count = basis.len() / width;
    budget.loop_work(basis.len(), 2)?;
    let mut spans = budget.reserve(count)?;
    for row in basis.chunks_exact(width) {
        let start = row
            .iter()
            .position(|&value| value != 0)
            .expect("independent basis row");
        let end = row
            .iter()
            .rposition(|&value| value != 0)
            .expect("independent basis row");
        spans.push(Span { start, end });
    }
    for column in (0..width).rev() {
        budget.work(spans.len())?;
        let Some(pivot) = spans.iter().rposition(|span| span.end == column) else {
            continue;
        };
        let start = spans[pivot].start;
        let mut reciprocal = None;
        budget.work(pivot)?;
        for (row, span) in spans[..pivot].iter_mut().enumerate() {
            if span.end != column {
                continue;
            }
            let reciprocal = match reciprocal {
                Some(value) => value,
                None => {
                    let value = inverse(basis[pivot * width + column], field, budget)?;
                    reciprocal = Some(value);
                    value
                }
            };
            let at = row * width;
            let coefficient = field.multiply(basis[at + column], reciprocal);
            budget.loop_work(column - start + 1, 2)?;
            for offset in start..=column {
                basis[at + offset] = field.subtract(
                    basis[at + offset],
                    field.multiply(coefficient, basis[pivot * width + offset]),
                );
            }
            budget.work(column)?;
            span.end = basis[at..at + column]
                .iter()
                .rposition(|&value| value != 0)
                .expect("its earlier start was unchanged");
        }
    }
    Ok(spans)
}
