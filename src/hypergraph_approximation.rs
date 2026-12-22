//! Finite conditional cut-rank bounds for hypergraph tensors with two errors.
//!
//! The reference tensor is a checked independent shared-index product. No
//! entry of that tensor, or of a proposed approximation, is materialized.

use crate::bigint::{BigInt, BigIntBudget, BigIntError, BigIntLimits};
use crate::{TensorError, TensorProduct};
use std::cmp::Ordering;
use std::fmt;

/// An optional rational upper bound on the binary logarithm, to be checked.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HypergraphLogarithmWitness {
    /// Numerator of the proposed upper bound.
    pub numerator: u32,
    /// Positive denominator of the proposed upper bound.
    pub denominator: u32,
}

/// The exact numerical hypotheses of a conditional two-error bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HypergraphApproximationParameters {
    /// The entries of the hypothetical approximation lie in 2^(-b) times the integers.
    pub binary_places: u64,
    /// The entries of the divisible error lie in 2^q times the integers, with q >= 1.
    pub divisible_error_order: u64,
    /// Numerator of the upper bound on relative Frobenius error.
    pub residual_upper_numerator: u64,
    /// Positive denominator, strictly greater than the numerator.
    pub residual_upper_denominator: u64,
    /// If omitted, compute an upper enclosure without transcendental floating point.
    pub logarithm_upper_witness: Option<HypergraphLogarithmWitness>,
}

/// Cumulative arithmetic admission limits for the proof calculation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HypergraphApproximationLimits {
    /// Shared limb, work, and byte limits, including work for scanning the cut.
    pub arithmetic: BigIntLimits,
    /// Maximum reduced exponent for a power comparison. A zero value permits
    /// the elementary analytic enclosure without an optional grid refinement.
    pub max_logarithm_exponent: u32,
}

impl Default for HypergraphApproximationLimits {
    fn default() -> Self {
        Self {
            arithmetic: BigIntLimits::default(),
            max_logarithm_exponent: 64,
        }
    }
}

/// The exact rational upper endpoint actually used for the binary logarithm.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HypergraphLogarithmUpper {
    numerator: u128,
    denominator: u128,
}

impl HypergraphLogarithmUpper {
    /// Reduced numerator.
    pub const fn numerator(self) -> u128 {
        self.numerator
    }

    /// Positive reduced denominator.
    pub const fn denominator(self) -> u128 {
        self.denominator
    }
}

/// A conditional obstruction, not evidence that an approximation exists.
#[derive(Debug, Eq, PartialEq)]
pub struct HypergraphApproximationBound {
    /// Exact cut rank of the independent reference tensor.
    pub reference_cut_rank: BigInt,
    /// Lower bound on the rank of the norm-controlled identity block after the
    /// small error is removed, namely the ceiling of (1 - epsilon^2)r.
    pub retained_block_rank_lower: BigInt,
    /// Every approximation satisfying the hypotheses has at least this cut rank
    /// over the rationals. No proposed decomposition was checked.
    pub approximation_cut_rank_lower: BigInt,
    /// Checked upper endpoint for log2(1 + epsilon).
    pub logarithm_upper: HypergraphLogarithmUpper,
}

/// A rejected assumption, false proposed proof, or inconclusive computation.
#[derive(Debug)]
#[non_exhaustive]
pub enum HypergraphApproximationError {
    /// The reference tensor must have at least one labeled site.
    EmptyTensor,
    /// The divisible error order must be positive.
    InvalidDivisibleErrorOrder,
    /// The relative residual upper bound must lie in [0, 1).
    InvalidResidualUpper,
    /// The proposed logarithm upper bound must lie in [0, 1].
    InvalidLogarithmWitness,
    /// The exact integer comparison disproved the proposed upper bound.
    FalseLogarithmWitness,
    /// Required logarithm comparison powers exceed the configured exponent cap.
    LogarithmExponentLimit,
    /// The cut does not match the labeled sites.
    Cut(TensorError),
    /// A bounded integer operation could not complete.
    Exact(BigIntError),
}

impl fmt::Display for HypergraphApproximationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyTensor => f.write_str("the reference tensor has no sites"),
            Self::InvalidDivisibleErrorOrder => {
                f.write_str("divisible error order must be positive")
            }
            Self::InvalidResidualUpper => {
                f.write_str("relative residual upper bound must lie in [0, 1)")
            }
            Self::InvalidLogarithmWitness => {
                f.write_str("logarithm upper witness must lie in [0, 1]")
            }
            Self::FalseLogarithmWitness => {
                f.write_str("the proposed logarithm upper bound is false")
            }
            Self::LogarithmExponentLimit => f.write_str("logarithm exponent limit exceeded"),
            Self::Cut(e) => write!(f, "invalid reference cut: {e}"),
            Self::Exact(e) => write!(f, "conditional hypergraph bound: {e}"),
        }
    }
}

impl std::error::Error for HypergraphApproximationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Cut(e) => Some(e),
            Self::Exact(e) => Some(e),
            _ => None,
        }
    }
}

impl From<BigIntError> for HypergraphApproximationError {
    fn from(error: BigIntError) -> Self {
        Self::Exact(error)
    }
}

use HypergraphApproximationError as Error;
type Checked<T> = Result<T, Error>;

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn reduced(n: u128, d: u128) -> HypergraphLogarithmUpper {
    let common = gcd(n, d);
    HypergraphLogarithmUpper {
        numerator: n / common,
        denominator: d / common,
    }
}

fn tighter(a: HypergraphLogarithmUpper, b: HypergraphLogarithmUpper) -> HypergraphLogarithmUpper {
    // At most one endpoint is from the analytic estimate (two u64s added).
    // The other has u32 numerator and denominator, so these products fit u128.
    if a.numerator * b.denominator <= b.numerator * a.denominator {
        a
    } else {
        b
    }
}

fn power(mut base: BigInt, mut exponent: u32, budget: &mut BigIntBudget) -> Checked<BigInt> {
    let mut result = BigInt::from_u64(1, budget)?;
    while exponent != 0 {
        budget.charge_work(1)?;
        if exponent & 1 != 0 {
            result = result.checked_mul(&base, budget)?;
        }
        exponent >>= 1;
        if exponent != 0 {
            base = base.checked_mul(&base, budget)?;
        }
    }
    Ok(result)
}

fn ratio_powers(
    residual_n: u64,
    residual_d: u64,
    exponent: u32,
    budget: &mut BigIntBudget,
) -> Checked<(BigInt, BigInt)> {
    let numerator = BigInt::from_i128(i128::from(residual_n) + i128::from(residual_d), budget)?;
    let denominator = BigInt::from_u64(residual_d, budget)?;
    Ok((
        power(numerator, exponent, budget)?,
        power(denominator, exponent, budget)?,
    ))
}

fn logarithm_upper(
    residual_n: u64,
    residual_d: u64,
    witness: Option<HypergraphLogarithmWitness>,
    exponent_cap: u32,
    budget: &mut BigIntBudget,
) -> Checked<HypergraphLogarithmUpper> {
    if witness.is_some_and(|w| w.denominator == 0 || w.numerator > w.denominator) {
        return Err(Error::InvalidLogarithmWitness);
    }
    if residual_n == 0 {
        return Ok(reduced(0, 1));
    }

    // log2(1 + x) <= 3x/2 because ln(2) >= 2/3.
    // The tangent at x=1 and ln(2) <= 1 also give (1 + x)/2.
    let x = u128::from(residual_n);
    let d = u128::from(residual_d);
    let analytic = reduced((3 * x).min(d + x), 2 * d);
    if let Some(w) = witness {
        let input = reduced(u128::from(w.numerator), u128::from(w.denominator));
        if input.numerator == 0 {
            return Err(Error::FalseLogarithmWitness);
        }
        if input.numerator < input.denominator {
            // Reduction cannot increase either u32 input.
            let p = input.numerator as u32;
            let q = input.denominator as u32;
            if p.max(q) > exponent_cap {
                return Err(Error::LogarithmExponentLimit);
            }
            let (left, denominator) = ratio_powers(residual_n, residual_d, q, budget)?;
            let two = BigInt::from_u64(2, budget)?;
            let right = denominator.checked_mul(&power(two, p, budget)?, budget)?;
            if left.checked_cmp(&right, budget)? == Ordering::Greater {
                return Err(Error::FalseLogarithmWitness);
            }
        }
        return Ok(tighter(analytic, input));
    }

    let grid = exponent_cap.min(16);
    if grid == 0 || analytic.numerator * u128::from(grid) <= analytic.denominator {
        return Ok(analytic);
    }
    let (left, mut right) = ratio_powers(residual_n, residual_d, grid, budget)?;
    for p in 1..=grid {
        right = right.checked_mul_u64(2, budget)?;
        if left.checked_cmp(&right, budget)? != Ordering::Greater {
            return Ok(tighter(analytic, reduced(u128::from(p), u128::from(grid))));
        }
    }
    // Outside normal execution: (1 + epsilon)^grid < 2^grid.
    Ok(analytic)
}

fn reference_rank(
    tensor: &TensorProduct,
    side: &[bool],
    budget: &mut BigIntBudget,
) -> Checked<BigInt> {
    let mut rank = BigInt::from_u64(1, budget)?;
    for (support, d) in tensor.supports() {
        budget.charge_work(1)?;
        if d == 1 {
            continue;
        }
        budget.charge_work(u64::try_from(support.len()).map_err(|_| BigIntError::WorkLimit)?)?;
        let first = side[support[0]];
        if support.iter().any(|&site| side[site] != first) {
            rank = rank.checked_mul_u64(u64::from(d), budget)?;
        }
    }
    Ok(rank)
}

fn ceil_product_ratio(
    rank: &BigInt,
    numerator: &BigInt,
    denominator: &BigInt,
    budget: &mut BigIntBudget,
) -> Checked<BigInt> {
    let dividend = rank.checked_mul(numerator, budget)?;
    let (quotient, remainder) = dividend.checked_div_rem(denominator, budget)?;
    if remainder.is_zero() {
        Ok(quotient)
    } else {
        let one = BigInt::from_u64(1, budget)?;
        Ok(quotient.checked_add(&one, budget)?)
    }
}

fn retained_rank(
    rank: &BigInt,
    residual_n: u64,
    residual_d: u64,
    budget: &mut BigIntBudget,
) -> Checked<BigInt> {
    let n = BigInt::from_u64(residual_n, budget)?;
    let d = BigInt::from_u64(residual_d, budget)?;
    let n_squared = n.checked_mul(&n, budget)?;
    let d_squared = d.checked_mul(&d, budget)?;
    let scale = d_squared.checked_sub(&n_squared, budget)?;
    ceil_product_ratio(rank, &scale, &d_squared, budget)
}

/// Compute a conditional integral lower bound on rational cut rank.
///
/// The claim applies to every decomposition `Y = Z + G + L` in the
/// independent shared-index basis of the checked reference `Y`: `2^b Z`
/// is integral, `G` is entrywise divisible by `2^q`, and
/// `||L||_F <= epsilon * ||Y||_F`. The bound does not check these conditions
/// for an actual decomposition or assert one exists. Geometry is unused.
///
/// The determinant bound uses a certified upper endpoint `u` for
/// `log2(1 + epsilon)`: let `s = ceil((1 - epsilon^2)r)` for the
/// reference cut rank `r`; then the approximation has rank at least
/// `ceil(s * (q - u)/(q + b))`. The parity/support bound is applied when
/// stronger (including full rank when the residual is zero).
pub fn bound_hypergraph_approximation_cut_rank(
    tensor: &TensorProduct,
    side: &[bool],
    parameters: HypergraphApproximationParameters,
    limits: HypergraphApproximationLimits,
) -> Checked<HypergraphApproximationBound> {
    if tensor.site_count() == 0 {
        return Err(Error::EmptyTensor);
    }
    if side.len() != tensor.site_count() {
        return Err(Error::Cut(TensorError::PartitionLength {
            expected: tensor.site_count(),
            actual: side.len(),
        }));
    }
    let b = parameters.binary_places;
    let q = parameters.divisible_error_order;
    if q == 0 {
        return Err(Error::InvalidDivisibleErrorOrder);
    }
    let (n, d) = (
        parameters.residual_upper_numerator,
        parameters.residual_upper_denominator,
    );
    if d == 0 || n >= d {
        return Err(Error::InvalidResidualUpper);
    }
    let mut budget = BigIntBudget::new(limits.arithmetic);
    budget.charge_work(1)?;
    let divisor = gcd(u128::from(n), u128::from(d)) as u64;
    let (n, d) = (n / divisor, d / divisor);
    let log_upper = logarithm_upper(
        n,
        d,
        parameters.logarithm_upper_witness,
        limits.max_logarithm_exponent,
        &mut budget,
    )?;
    let rank = reference_rank(tensor, side, &mut budget)?;
    let retained = if n == 0 {
        rank.checked_clone(&mut budget)?
    } else {
        retained_rank(&rank, n, d, &mut budget)?
    };

    let lower = if n == 0 || b == 0 {
        // For zero residual or an integral approximation, the parity/support
        // argument gives the retained rank itself.
        retained.checked_clone(&mut budget)?
    } else {
        // Generated logarithm endpoints fit well below i128 (two u64
        // residual inputs, or an exact comparison of u32 exponents).
        let log_d = BigInt::from_i128(log_upper.denominator as i128, &mut budget)?;
        let log_n = BigInt::from_i128(log_upper.numerator as i128, &mut budget)?;
        let numerator = log_d
            .checked_mul_u64(q, &mut budget)?
            .checked_sub(&log_n, &mut budget)?;
        let bits = BigInt::from_i128(i128::from(q) + i128::from(b), &mut budget)?;
        let denominator = bits.checked_mul(&log_d, &mut budget)?;
        let mut lower = ceil_product_ratio(&retained, &numerator, &denominator, &mut budget)?;

        // Nonzero n and d <= u64::MAX imply 2^b * n >= d if b >= 64.
        // On the only potentially useful branch the shift fits in u128.
        if b < 64 {
            let scaled = u128::from(n) << b;
            if scaled < u128::from(d) {
                let parity = retained_rank(&rank, scaled as u64, d, &mut budget)?;
                if lower.checked_cmp(&parity, &mut budget)? == Ordering::Less {
                    lower = parity;
                }
            }
        }
        lower
    };
    Ok(HypergraphApproximationBound {
        reference_cut_rank: rank,
        retained_block_rank_lower: retained,
        approximation_cut_rank_lower: lower,
        logarithm_upper: log_upper,
    })
}
