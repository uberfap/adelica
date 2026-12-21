use crate::{
    Cut, TensorProduct,
    analysis::{compare_rank_digits, multiply_rank_digits},
};
use std::{cmp::Ordering, fmt, num::NonZeroUsize};

/// Resource limits for one [TensorProduct::minimum_cut] query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MinCutLimits {
    /// Maximum base-2^32 digits of each internal exact score, including
    /// intermediate scores. The returned rank keeps its original factors.
    pub max_limbs: NonZeroUsize,
    /// Credits for scans of sites, supports and incidences, and exact
    /// arithmetic digit operations. Not a time or byte cap; excludes the
    /// already-built tensor and allocator overhead.
    pub max_work: usize,
}

impl Default for MinCutLimits {
    fn default() -> Self {
        Self {
            max_limbs: NonZeroUsize::new(256).expect("positive"),
            max_work: 10_000_000,
        }
    }
}

/// A resource limit prevented exact minimum-cut search. No partial result is returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MinCutError {
    /// A needed exact score would exceed the limb limit.
    LimbLimit,
    /// The work allowance was exhausted.
    WorkLimit,
}

impl fmt::Display for MinCutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::LimbLimit => "minimum-cut score exceeds the exact limb limit",
            Self::WorkLimit => "minimum-cut search exceeds the work limit",
        })
    }
}

impl std::error::Error for MinCutError {}

struct Budget(MinCutLimits);

impl Budget {
    fn charge(&mut self, work: usize) -> Result<(), MinCutError> {
        self.0.max_work = self
            .0
            .max_work
            .checked_sub(work)
            .ok_or(MinCutError::WorkLimit)?;
        Ok(())
    }

    fn multiply(&mut self, digits: &mut Vec<u32>, factor: u32) -> Result<(), MinCutError> {
        self.charge(digits.len())?;
        let carry = multiply_rank_digits(digits, factor);
        if carry != 0 {
            if digits.len() == self.0.max_limbs.get() {
                return Err(MinCutError::LimbLimit);
            }
            digits.push(carry);
        }
        Ok(())
    }

    fn compare(&mut self, a: &[u32], b: &[u32]) -> Result<Ordering, MinCutError> {
        if a.len() == b.len() {
            self.charge(a.len())?;
        }
        Ok(compare_rank_digits(a, b))
    }
}

struct Edge<'a> {
    sites: &'a [usize],
    cardinality: u32,
}

struct Phase<'a> {
    edges: &'a [Edge<'a>],
    /// Deduplicated incidence in the contracted hypergraph; empty at retired IDs.
    incident: Vec<Vec<usize>>,
    /// Number of distinct active blocks incident to each edge.
    total: Vec<usize>,
    /// Number of incident blocks already in the current prefix W.
    inside: Vec<usize>,
}

impl<'a> Phase<'a> {
    fn new(
        edges: &'a [Edge<'a>],
        owner: &[usize],
        budget: &mut Budget,
    ) -> Result<Self, MinCutError> {
        budget.charge(owner.len())?;
        budget.charge(edges.len())?;
        let mut incident = vec![Vec::new(); owner.len()];
        let mut seen = vec![None; owner.len()];
        let mut total = Vec::with_capacity(edges.len());
        for (index, edge) in edges.iter().enumerate() {
            budget.charge(edge.sites.len())?;
            let mut size = 0;
            for &site in edge.sites {
                let block = owner[site];
                if seen[block] != Some(index) {
                    seen[block] = Some(index);
                    size += 1;
                    incident[block].push(index);
                }
            }
            total.push(size);
        }
        Ok(Self {
            edges,
            incident,
            total,
            inside: vec![0; edges.len()],
        })
    }

    fn append(&mut self, block: usize, budget: &mut Budget) -> Result<(), MinCutError> {
        budget.charge(self.incident[block].len())?;
        for &edge in &self.incident[block] {
            self.inside[edge] += 1;
        }
        Ok(())
    }

    // Queyranne minimizes f(W+t)-f(t). Cancel f(W), then change sign:
    // maximize this product. If t is incident to a non-singleton edge,
    // f(t) contributes log₂(d); adding t to W can gain, lose, or keep
    // that edge in f(W), yielding 0, 2, or 1 copies of d respectively.
    fn score(
        &self,
        block: usize,
        digits: &mut Vec<u32>,
        budget: &mut Budget,
    ) -> Result<(), MinCutError> {
        digits.clear();
        digits.push(1);
        budget.charge(self.incident[block].len())?;
        for &edge in &self.incident[block] {
            if self.total[edge] > 1 && self.inside[edge] > 0 {
                budget.multiply(digits, self.edges[edge].cardinality)?;
                if self.inside[edge] == self.total[edge] - 1 {
                    budget.multiply(digits, self.edges[edge].cardinality)?;
                }
            }
        }
        Ok(())
    }

    fn singleton_rank(
        &self,
        block: usize,
        digits: &mut Vec<u32>,
        budget: &mut Budget,
    ) -> Result<(), MinCutError> {
        digits.clear();
        digits.push(1);
        budget.charge(self.incident[block].len())?;
        for &edge in &self.incident[block] {
            if self.total[edge] > 1 {
                budget.multiply(digits, self.edges[edge].cardinality)?;
            }
        }
        Ok(())
    }

    fn pendent_pair(
        &mut self,
        active: &[usize],
        highest_site: &[usize],
        budget: &mut Budget,
    ) -> Result<(usize, usize), MinCutError> {
        budget.charge(self.incident.len())?;
        let mut used = vec![false; self.incident.len()];
        // The block containing site zero is never retired; it anchors every phase.
        let mut last = 0;
        used[last] = true;
        self.append(last, budget)?;
        let mut best_score = Vec::new();
        let mut score = Vec::new();
        for _ in 2..active.len() {
            budget.charge(active.len())?;
            let mut best = None;
            for t in active.iter().copied().filter(|&t| !used[t]) {
                self.score(t, &mut score, budget)?;
                let better = if let Some(old) = best {
                    // In a primary tie, the star perturbation favors the
                    // block with greater canonical mask. Disjoint blocks
                    // compare in the order of their largest original ID.
                    budget
                        .compare(&score, &best_score)?
                        .then_with(|| highest_site[t].cmp(&highest_site[old]))
                        .is_gt()
                } else {
                    true
                };
                if better {
                    best = Some(t);
                    std::mem::swap(&mut score, &mut best_score);
                }
            }
            last = best.expect("the phase has unselected blocks");
            used[last] = true;
            self.append(last, budget)?;
        }
        // No score is needed when selecting the only block left.
        budget.charge(active.len())?;
        let tail = active
            .iter()
            .copied()
            .find(|&t| !used[t])
            .expect("last block");
        Ok((last, tail))
    }
}

impl TensorProduct {
    /// Find a nontrivial minimum-rank cut without exhaustive enumeration.
    ///
    /// The result is identical to [Self::cut_extrema]'s minimum where that
    /// method succeeds: site zero is false, and exact ties keep the smallest
    /// canonical mask (site 1 the least significant bit). The mask need not
    /// fit in a machine word. The rank includes all crossing factors in input
    /// order. Fewer than two sites return `Ok(None)`.
    ///
    /// Queyranne's symmetric submodular minimum-cut algorithm runs a
    /// polynomial number of exact scores in the number of sites. It applies
    /// here because each independent index contributes a fixed weight when
    /// its support is split. Geometry is unused; coincident and isolated
    /// sites remain distinct. This method does not compute a maximum or
    /// optimize cuts of general tensor expressions.
    ///
    /// # Errors
    ///
    /// Returns [MinCutError] if the supplied exact limb or work budget would
    /// be exceeded. There is no floating-point comparison or partial result.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_geometry::{MinCutLimits, Point, TensorProduct};
    /// let mut tensor = TensorProduct::new(vec![Point::new(0.0, 0.0).unwrap(); 3]);
    /// tensor.add_index(&[0, 1], 3)?;
    /// tensor.add_index(&[1, 2], 5)?;
    /// let cut = tensor.minimum_cut(MinCutLimits::default())?.unwrap();
    /// assert_eq!(cut.side, [false, true, true]);
    /// assert_eq!(cut.rank.checked_value(), Some(3));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn minimum_cut(&self, limits: MinCutLimits) -> Result<Option<Cut>, MinCutError> {
        let n = self.site_count();
        if n < 2 {
            return Ok(None);
        }
        let mut budget = Budget(limits);
        budget.charge(n)?;
        let mut edges = Vec::new();
        // Charge the final witness scan up front without unchecked size arithmetic.
        for (sites, cardinality) in self.supports() {
            budget.charge(1)?;
            budget.charge(sites.len())?;
            // Full supports pay the same on every proper cut. The final
            // witness still includes those and crossing cardinality-1 edges.
            if cardinality > 1 && sites.len() > 1 && sites.len() < n {
                edges.push(Edge { sites, cardinality });
            }
        }
        let mut side = vec![false; n];
        if edges.is_empty() {
            side[1] = true;
        } else {
            budget.charge(n)?;
            let mut memberships: Vec<_> = (0..n).collect();
            let mut highest_site = memberships.clone();
            let mut active = memberships.clone();
            let mut best_rank = Vec::new();
            let mut rank = Vec::new();
            while active.len() > 1 {
                let mut phase = Phase::new(&edges, &memberships, &mut budget)?;
                let (s, t) = phase.pendent_pair(&active, &highest_site, &mut budget)?;
                phase.singleton_rank(t, &mut rank, &mut budget)?;
                let by_rank = if best_rank.is_empty() {
                    Ordering::Less
                } else {
                    budget.compare(&rank, &best_rank)?
                };
                let better = match by_rank {
                    Ordering::Less => true,
                    Ordering::Greater => false,
                    Ordering::Equal => {
                        budget.charge(n)?;
                        memberships
                            .iter()
                            .map(|&block| block == t)
                            .rev()
                            .cmp(side.iter().copied().rev())
                            .is_lt()
                    }
                };
                if better {
                    std::mem::swap(&mut rank, &mut best_rank);
                    budget.charge(n)?;
                    for (flag, &block) in side.iter_mut().zip(&memberships) {
                        *flag = block == t;
                    }
                }
                budget.charge(n)?;
                for block in &mut memberships {
                    if *block == t {
                        *block = s;
                    }
                }
                highest_site[s] = highest_site[s].max(highest_site[t]);
                budget.charge(active.len())?;
                active.retain(|&block| block != t);
            }
        }
        let rank = self.cut_rank(&side).expect("one side flag per site");
        Ok(Some(Cut { side, rank }))
    }
}
