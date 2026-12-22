use super::*;
use crate::expression::ExactInvariant;

const BITS: usize = 60;
const GRID: u128 = 1 << BITS;
const EXACT_SHIFT: u128 = 128;
const TAYLOR_STEPS: u128 = 18;
const LOG_STEPS: u128 = 24;

fn ceil_div(n: u128, d: u128) -> u128 {
    n.div_ceil(d)
}

/// Positive partial series with each operation rounded downward.
fn ln2_lower() -> u128 {
    let v = GRID / 3;
    let w = v * v / GRID;
    let mut power = 2 * v;
    let mut total = power;
    for j in 1..=LOG_STEPS {
        power = power * w / GRID;
        total += power / (2 * j + 1);
    }
    total
}

fn reciprocal_exp_upper(u: u128) -> u128 {
    let mut term = GRID;
    let mut total = term;
    for j in 1..=TAYLOR_STEPS {
        term = term * u / (j * GRID);
        if term == 0 {
            break;
        }
        total += term;
    }
    ceil_div(GRID * GRID, total)
}

fn bit_length(limbs: &[u32]) -> usize {
    limbs
        .last()
        .map_or(0, |last| 32 * limbs.len() - last.leading_zeros() as usize)
}

fn is_power_of_two(limbs: &[u32]) -> bool {
    limbs
        .split_last()
        .is_some_and(|(last, low)| last.is_power_of_two() && low.iter().all(|&x| x == 0))
}

/// Upward normalization to [1,2] on the fixed grid, even when the
/// unnormalized accumulator spans more than 128 bits.
fn normalize_up(limbs: &[u32], head: usize) -> u128 {
    if head <= BITS {
        let n = limbs
            .iter()
            .rev()
            .fold(0u128, |acc, &x| (acc << 32) | u128::from(x));
        return n << (BITS - head);
    }
    let drop = head - BITS;
    let mut mantissa = 0u128;
    for bit in (drop..=head).rev() {
        mantissa = 2 * mantissa + u128::from((limbs[bit / 32] >> (bit % 32)) & 1);
    }
    let low_bits = (1u32 << (drop % 32)) - 1;
    let sticky = limbs[..drop / 32].iter().any(|&x| x != 0) || limbs[drop / 32] & low_bits != 0;
    mantissa + u128::from(sticky)
}

fn dyadic_log_upper(value: &ExactInvariant, grid_bits: usize, work: &mut Work) -> Check<Q> {
    let limbs = value.limbs_le();
    work.charge(limbs.len())?;
    // At least one maximum-cost term contributes a positive integer.
    let head = bit_length(limbs) - 1;
    let integer = Q::integer((head - grid_bits) as i128);
    if is_power_of_two(limbs) {
        return Ok(integer);
    }
    work.charge(BITS + 1 + 2 * LOG_STEPS as usize)?;
    let y = normalize_up(limbs, head);
    if y == 2 * GRID {
        return integer.add(Q::ONE);
    }
    let v = ceil_div((y - GRID) * GRID, y + GRID);
    let w = ceil_div(v * v, GRID);
    let mut power = 2 * v;
    let mut sum = power;
    let mut included = 0;
    for j in 1..=LOG_STEPS {
        let next = ceil_div(power * w, GRID);
        if next == power {
            break;
        }
        power = next;
        sum += ceil_div(power, 2 * j + 1);
        included = j;
    }
    // The next power and ratio independently bound the entire positive tail.
    let next = ceil_div(power * w, GRID);
    sum += ceil_div(next * GRID, (2 * included + 3) * (GRID - w));
    integer.add(Q::new(sum as i128, ln2_lower() as i128)?)
}

fn ratio(diff: Q, scale: Q, cap: u128) -> Check<Option<Q>> {
    // A real overflow in this optional precomparison need not prevent
    // evaluating the ratio: a large cap product can exceed i128 even
    // when the ratio itself is small.
    if matches!(
        scale.mul_count(cap).and_then(|limit| limit.less(diff)),
        Ok(true)
    ) {
        return Ok(None);
    }
    let a = diff.mul(Q::new(scale.denominator(), scale.numerator())?)?;
    let n = a.numerator() as u128;
    let d = a.denominator() as u128;
    let q = n / d;
    // CertificateRational stores its fractions in lowest terms.
    Ok((q < cap || (q == cap && d == 1)).then_some(a))
}

fn shift_add(
    sum: &ExactInvariant,
    multiplicity: u128,
    shift: u128,
    work: &mut Work,
) -> Check<ExactInvariant> {
    let m = work.number(multiplicity)?;
    let two = work.number(2)?;
    let weight = work.pow(&two, shift)?;
    let z = work.mul(&m, &weight)?;
    Ok(work.add(sum, &z)?)
}

pub(super) fn upper(scale: Q, terms: &[(Q, u128)], work: &mut Work) -> Check<Q> {
    let mut maximum = Q::ZERO;
    for &(cost, _) in terms {
        work.charge(1)?;
        if maximum.less(cost)? {
            maximum = cost;
        }
    }
    if scale == Q::ZERO {
        return Ok(maximum);
    }

    // Only attempt the exact transform when every exponent is an integer
    // in the fixed range. The fixed range does not depend on input scale.
    let mut exact_shifts = scratch(terms.len(), 0u128)?;
    let mut exact = true;
    let mut largest_shift = 0;
    for (&(cost, _), shift) in terms.iter().zip(&mut exact_shifts) {
        work.charge(1)?;
        match ratio(maximum.sub(cost)?, scale, EXACT_SHIFT) {
            Ok(Some(a)) if a.denominator() == 1 => {
                *shift = a.numerator() as u128;
                largest_shift = largest_shift.max(*shift);
            }
            _ => {
                exact = false;
                break;
            }
        }
    }
    if exact {
        let mut z = ExactInvariant::default();
        for (&(_, count), shift) in terms.iter().zip(exact_shifts) {
            z = shift_add(&z, count, largest_shift - shift, work)?;
        }
        return maximum.add(scale.mul(dyadic_log_upper(&z, largest_shift as usize, work)?)?);
    }

    grid_upper(scale, maximum, terms, work)
}

fn grid_upper(scale: Q, maximum: Q, terms: &[(Q, u128)], work: &mut Work) -> Check<Q> {
    let mut z = ExactInvariant::default();
    let ln2 = ln2_lower();
    work.charge(LOG_STEPS as usize)?;
    for &(cost, count) in terms {
        work.charge(1)?;
        let units = if let Some(a) = ratio(maximum.sub(cost)?, scale, BITS as u128)? {
            let n = a.numerator() as u128;
            let d = a.denominator() as u128;
            // Checked rational arithmetic handles the potentially full-width
            // input denominator before entering the fixed-grid loops.
            let fraction = Q::new((n % d) as i128, d as i128)?;
            let u = fraction.mul_count(ln2)?;
            work.charge(TAYLOR_STEPS as usize)?;
            ceil_div(
                reciprocal_exp_upper((u.numerator() / u.denominator()) as u128),
                1 << (n / d),
            )
        } else {
            // Do not divide by the tiny scale or construct the large power.
            // Here the cutoff equals BITS, so the tail weight is one grid unit.
            1
        };
        let m = work.number(count)?;
        let weight = work.number(units)?;
        let term = work.mul(&m, &weight)?;
        z = work.add(&z, &term)?;
    }
    maximum.add(scale.mul(dyadic_log_upper(&z, BITS, work)?)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn work() -> Work {
        Work::new(InvariantLimits::default())
    }

    #[test]
    fn ceil_div_and_ratio_cutoff_keep_their_boundary_semantics() {
        assert_eq!(ceil_div(u128::MAX, 2), 1 << 127);
        assert_eq!(ceil_div(u128::MAX, u128::MAX), 1);

        let half = Q::new(1, 2).unwrap();
        assert_eq!(
            ratio(Q::new(255, 4).unwrap(), half, 128).unwrap(),
            Some(Q::new(255, 2).unwrap())
        );
        assert_eq!(
            ratio(Q::integer(64), half, 128).unwrap(),
            Some(Q::integer(128))
        );
        assert_eq!(ratio(Q::new(257, 4).unwrap(), half, 128).unwrap(), None);

        // The precomparison's cap product overflows, but cancellation keeps
        // the actual ratio representable.
        let large = Q::integer(i128::MAX);
        assert_eq!(ratio(large, large, 128).unwrap(), Some(Q::ONE));
    }

    #[test]
    fn exact_dyadic_sum_preserves_101() {
        let terms = [(Q::ZERO, 1 << 100), (Q::integer(100), 1)];
        assert_eq!(upper(Q::ONE, &terms, &mut work()).unwrap(), Q::integer(101));
    }

    #[test]
    fn tiny_positive_scale_never_rounds_to_max() {
        let scale = Q::new(1, 1_000_000_000_000).unwrap();
        let value = upper(scale, &[(Q::ZERO, 1), (Q::ONE, 1)], &mut work()).unwrap();
        assert!(Q::ONE.less(value).unwrap());
        assert!(
            value
                .sub(Q::ONE)
                .unwrap()
                .mul_count(1_000_000_000_000)
                .unwrap()
                .less(Q::ONE)
                .unwrap()
        );
        assert_eq!(
            upper(Q::ZERO, &[(Q::ZERO, 1 << 100)], &mut work()).unwrap(),
            Q::ZERO
        );
    }

    #[test]
    fn fractional_shift_crosses_independent_oracle_lower_endpoint() {
        let terms = [(Q::ZERO, 1), (Q::new(1, 1000).unwrap(), 1)];
        let value = upper(Q::ONE, &terms, &mut work()).unwrap();
        // Certified by tools/oracle_counted_placement.py with integer powers.
        assert!(Q::new(10005, 10000).unwrap().less(value).unwrap());
        assert!(value.less(Q::new(10006, 10000).unwrap()).unwrap());
    }

    #[test]
    fn forced_tail_keeps_large_multiplicity() {
        let terms = [(Q::ZERO, 1 << BITS), (Q::integer(61), 1)];
        // Exact sum is 3/2; capped sum is 2. A u64 accumulator is too small.
        assert_eq!(
            grid_upper(Q::ONE, Q::integer(61), &terms, &mut work()).unwrap(),
            Q::integer(62)
        );
    }

    #[test]
    fn fixed_grid_obeys_work_and_limb_budgets() {
        let terms = [(Q::ZERO, 1 << 100), (Q::integer(100), 1)];
        let mut too_small = Work::new(InvariantLimits {
            max_limbs: std::num::NonZeroUsize::new(1).unwrap(),
            ..InvariantLimits::default()
        });
        assert!(matches!(
            upper(Q::ONE, &terms, &mut too_small),
            Err(AnchoredCertificateError::Exact(InvariantError::LimbLimit))
        ));
        let mut no_work = Work::new(InvariantLimits {
            max_work: 0,
            ..InvariantLimits::default()
        });
        assert!(matches!(
            upper(Q::ONE, &terms, &mut no_work),
            Err(AnchoredCertificateError::Exact(InvariantError::WorkLimit))
        ));
    }
}
