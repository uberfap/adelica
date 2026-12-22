//! Canonical v1 exchange for independently checked linear algebra witnesses.

use std::fmt::{self, Write as _};

use super::{
    Budget, Checked, Claim, Coefficients, DecodedLinearAlgebraCertificate, Error, Field, Limits,
    LinearAlgebraCertificateProblem, LinearAlgebraCertificateTextResource as Text,
    LinearAlgebraCertificateWitness, LinearValue, OwnedCoefficients, Resource, StorageError,
    VerifiedLinearAlgebraCertificate, admit_witness, expected_count,
    verify_linear_algebra_certificate,
};

const FORMAT_NAME: &str = "tensor-geometry-linear-algebra";

/// Per-call interchange limits. Replay uses a fresh copy of the exact limits
/// after parsing; no certificate can supply its own budgets.
#[derive(Clone, Copy, Debug)]
pub struct LinearAlgebraCertificateInterchangeLimits {
    /// Maximum serialized byte length, including whitespace.
    pub max_text_bytes: usize,
    /// Maximum number of nonempty text tokens.
    pub max_tokens: usize,
    /// Maximum bytes in a token.
    pub max_token_bytes: usize,
    /// Entry, work and allocation limits for text binding, decoded data and replay.
    pub exact: Limits,
}

impl Default for LinearAlgebraCertificateInterchangeLimits {
    fn default() -> Self {
        Self {
            max_text_bytes: 4 * 1024 * 1024,
            max_tokens: 300_000,
            max_token_bytes: 40,
            exact: Limits::default(),
        }
    }
}

impl Claim {
    fn token(self) -> &'static str {
        match self {
            Self::Solution => "solution",
            Self::Inverse => "inverse",
            Self::Inconsistency => "inconsistency",
        }
    }
}

fn capped(old: usize, n: usize, cap: usize, resource: Text) -> Checked<usize> {
    old.checked_add(n)
        .filter(|&value| value <= cap)
        .ok_or(Error::TextLimitExceeded(resource))
}

trait Binding {
    fn word(&mut self, value: &str) -> Checked<()>;
    fn unsigned(&mut self, value: u128) -> Checked<()>;
    fn signed(&mut self, value: i128) -> Checked<()>;
    fn budget(&mut self) -> &mut Budget;
}

// Write or compare the same exact matrix/RHS structure. File counts never
// direct a matrix allocation or select the field for arithmetic.
fn bind_problem(
    out: &mut impl Binding,
    problem: LinearAlgebraCertificateProblem<'_>,
) -> Checked<()> {
    out.budget().order(2)?;
    out.word("field")?;
    match problem.field {
        Field::Rational => out.word("rational")?,
        Field::Prime(field) => {
            out.word("prime")?;
            out.unsigned(u128::from(field.modulus()))?;
        }
    }

    let matrix = problem.matrix;
    let (rows, cols) = matrix.dimensions();
    out.word("matrix")?;
    out.unsigned(rows as u128)?;
    out.unsigned(cols as u128)?;
    let nonzero = matrix.nonzero_count(out.budget())?;
    out.unsigned(nonzero as u128)?;
    out.budget().work(matrix.scan_length())?;
    matrix.for_nonzero(|offset, value| {
        out.unsigned(offset as u128)?;
        out.signed(i128::from(value))
    })?;

    out.word("right-hand-side")?;
    if let Some(b) = problem.right_hand_side {
        if b.len() != rows {
            return Err(Error::ProblemShape);
        }
        out.word("present")?;
        out.unsigned(b.len() as u128)?;
        out.budget().work(b.len())?;
        for &value in b {
            out.signed(i128::from(value))?;
        }
    } else {
        out.word("absent")?;
    }
    Ok(())
}

struct Writer {
    limits: LinearAlgebraCertificateInterchangeLimits,
    budget: Budget,
    text: Option<(usize, Vec<u8>)>,
    bytes: usize,
    tokens: usize,
}

impl Writer {
    fn new(limits: LinearAlgebraCertificateInterchangeLimits) -> Self {
        Self {
            limits,
            budget: Budget::new(limits.exact),
            text: None,
            bytes: 0,
            tokens: 0,
        }
    }

    fn append(&mut self, first: &str, second: &str) -> Checked<()> {
        let bytes = first
            .len()
            .checked_add(second.len())
            .ok_or(Error::TextLimitExceeded(Text::Bytes))?;
        let need = capped(self.bytes, bytes, self.limits.max_text_bytes, Text::Bytes)?;
        self.budget.work(bytes)?;
        if let Some((reserved, text)) = &mut self.text {
            if need > *reserved {
                return Err(StorageError::LimitExceeded(Resource::Bytes).into());
            }
            text.extend_from_slice(first.as_bytes());
            text.extend_from_slice(second.as_bytes());
        }
        self.bytes = need;
        Ok(())
    }

    fn token(&mut self, token: &str) -> Checked<()> {
        capped(
            0,
            token.len(),
            self.limits.max_token_bytes,
            Text::TokenBytes,
        )?;
        self.tokens = capped(self.tokens, 1, self.limits.max_tokens, Text::Tokens)?;
        self.budget.work(1)?;
        self.append(if self.bytes == 0 { "" } else { " " }, token)
    }

    fn integer(&mut self, value: impl fmt::Display) -> Checked<()> {
        let mut token = IntegerToken {
            bytes: [0; 40],
            length: 0,
        };
        write!(token, "{value}").map_err(|_| Error::TextLimitExceeded(Text::TokenBytes))?;
        let text = std::str::from_utf8(&token.bytes[..token.length])
            .map_err(|_| Error::Malformed { token: self.tokens })?;
        self.token(text)
    }
}

struct IntegerToken {
    bytes: [u8; 40],
    length: usize,
}

impl fmt::Write for IntegerToken {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let end = self.length.checked_add(s.len()).ok_or(fmt::Error)?;
        self.bytes
            .get_mut(self.length..end)
            .ok_or(fmt::Error)?
            .copy_from_slice(s.as_bytes());
        self.length = end;
        Ok(())
    }
}

impl Binding for Writer {
    fn word(&mut self, value: &str) -> Checked<()> {
        self.token(value)
    }

    fn unsigned(&mut self, value: u128) -> Checked<()> {
        self.integer(value)
    }

    fn signed(&mut self, value: i128) -> Checked<()> {
        self.integer(value)
    }

    fn budget(&mut self) -> &mut Budget {
        &mut self.budget
    }
}

struct Reader<'a> {
    tokens: std::str::SplitAsciiWhitespace<'a>,
    used: usize,
    remaining: usize,
    budget: Budget,
}

impl<'a> Reader<'a> {
    fn new(text: &'a str, limits: LinearAlgebraCertificateInterchangeLimits) -> Checked<Self> {
        capped(0, text.len(), limits.max_text_bytes, Text::Bytes)?;
        let mut budget = Budget::new(limits.exact);
        budget.loop_work(text.len(), 3)?;
        if !text.is_ascii() {
            return Err(Error::Malformed { token: 0 });
        }
        let tokens = text.split_ascii_whitespace();
        let mut remaining = 0;
        for token in tokens.clone() {
            remaining = capped(remaining, 1, limits.max_tokens, Text::Tokens)?;
            capped(0, token.len(), limits.max_token_bytes, Text::TokenBytes)?;
        }
        Ok(Self {
            tokens,
            used: 0,
            remaining,
            budget,
        })
    }

    fn token(&mut self) -> Checked<&'a str> {
        self.budget.work(1)?;
        let token = self
            .tokens
            .next()
            .ok_or(Error::Malformed { token: self.used })?;
        self.remaining -= 1;
        self.used += 1;
        Ok(token)
    }

    fn malformed(&self) -> Error {
        Error::Malformed {
            token: self.used.saturating_sub(1),
        }
    }

    fn natural(&mut self) -> Checked<u128> {
        let token = self.token()?;
        self.budget.loop_work(token.len(), 2)?;
        if !canonical_unsigned(token) {
            return Err(self.malformed());
        }
        token.parse().map_err(|_| self.malformed())
    }

    fn integer(&mut self) -> Checked<i128> {
        let token = self.token()?;
        self.budget.loop_work(token.len(), 2)?;
        let small = match token.strip_prefix('-') {
            Some(abs) => abs != "0" && canonical_unsigned(abs),
            None => canonical_unsigned(token),
        };
        if !small {
            return Err(self.malformed());
        }
        token.parse().map_err(|_| self.malformed())
    }

    fn rational(&mut self) -> Checked<LinearValue> {
        let n = self.integer()?;
        let d = self.integer()?;
        // A fixed-width Euclidean reduction takes at most twice the bit width.
        self.budget.work(256)?;
        let value = LinearValue::from_ratio(n, d).ok_or_else(|| self.malformed())?;
        if value.numerator() != n || value.denominator() != d {
            return Err(self.malformed());
        }
        Ok(value)
    }

    fn require_coefficients(&self, count: usize, width: usize) -> Checked<()> {
        if count.checked_mul(width).is_none_or(|n| n > self.remaining) {
            return Err(Error::Malformed { token: self.used });
        }
        Ok(())
    }
}

fn canonical_unsigned(token: &str) -> bool {
    !token.is_empty()
        && (token == "0" || !token.starts_with('0'))
        && token.bytes().all(|c| c.is_ascii_digit())
}

impl Binding for Reader<'_> {
    fn word(&mut self, value: &str) -> Checked<()> {
        if self.token()? == value {
            Ok(())
        } else {
            Err(Error::ProblemMismatch)
        }
    }

    fn unsigned(&mut self, value: u128) -> Checked<()> {
        if self.natural()? == value {
            Ok(())
        } else {
            Err(Error::ProblemMismatch)
        }
    }

    fn signed(&mut self, value: i128) -> Checked<()> {
        if self.integer()? == value {
            Ok(())
        } else {
            Err(Error::ProblemMismatch)
        }
    }

    fn budget(&mut self) -> &mut Budget {
        &mut self.budget
    }
}

/// Encode a structurally valid witness as canonical v1 ASCII text.
///
/// Encoding validates binding, coefficient representation and length; it does
/// not prove the claimed identity. The exact matrix bound is independent of
/// dense or sparse storage, and no rank or reported arithmetic result is stored.
/// A measuring pass admits the exact output length before allocating; both
/// passes count against the same work budget.
pub fn encode_linear_algebra_certificate(
    problem: LinearAlgebraCertificateProblem<'_>,
    witness: LinearAlgebraCertificateWitness<'_>,
    limits: LinearAlgebraCertificateInterchangeLimits,
) -> Checked<String> {
    let mut out = Writer::new(limits);
    admit_witness(problem, witness, &mut out.budget)?;
    write_certificate(&mut out, problem, witness)?;
    let length = out.bytes;
    // Reserve the one owned output buffer through the same budget as decoded
    // values. String::from_utf8 reuses those bytes instead of allocating again.
    out.budget.work(length)?;
    out.text = Some((length, out.budget.reserve(length)?));
    out.bytes = 0;
    out.tokens = 0;
    write_certificate(&mut out, problem, witness)?;
    let (_, text) = out.text.ok_or(StorageError::AllocationFailed)?;
    String::from_utf8(text).map_err(|_| Error::Malformed { token: out.tokens })
}

fn write_certificate(
    out: &mut Writer,
    problem: LinearAlgebraCertificateProblem<'_>,
    witness: LinearAlgebraCertificateWitness<'_>,
) -> Checked<()> {
    out.word(FORMAT_NAME)?;
    out.unsigned(1)?;
    bind_problem(out, problem)?;
    out.word(witness.claim.token())?;
    match witness.coefficients {
        Coefficients::Rational(values) => {
            out.unsigned(values.len() as u128)?;
            for value in values {
                out.signed(value.numerator())?;
                out.signed(value.denominator())?;
            }
        }
        Coefficients::Prime(values) => {
            out.unsigned(values.len() as u128)?;
            for &value in values {
                out.unsigned(u128::from(value))?;
            }
        }
    }
    out.append("\n", "")
}

/// Bind and parse a v1 document without treating its witness as verified.
pub fn decode_linear_algebra_certificate(
    problem: LinearAlgebraCertificateProblem<'_>,
    text: &str,
    limits: LinearAlgebraCertificateInterchangeLimits,
) -> Checked<DecodedLinearAlgebraCertificate> {
    let mut input = Reader::new(text, limits)?;
    if input.token()? != FORMAT_NAME {
        return Err(input.malformed());
    }
    let version = input.natural()?;
    if version != 1 {
        return Err(Error::UnsupportedVersion(version));
    }
    bind_problem(&mut input, problem)?;
    let claim = match input.token()? {
        "solution" => Claim::Solution,
        "inverse" => Claim::Inverse,
        "inconsistency" => Claim::Inconsistency,
        _ => return Err(input.malformed()),
    };
    let count = expected_count(problem, claim)?;
    if input.natural()? != count as u128 {
        return Err(Error::WitnessShape);
    }
    input.budget.entries(count)?;
    let values = match problem.field {
        Field::Rational => {
            input.require_coefficients(count, 2)?;
            let mut values = input.budget.reserve(count)?;
            for _ in 0..count {
                values.push(input.rational()?);
            }
            OwnedCoefficients::Rational(values)
        }
        Field::Prime(p) => {
            input.require_coefficients(count, 1)?;
            let mut values = input.budget.reserve(count)?;
            for offset in 0..count {
                let v = input.natural()?;
                if v >= u128::from(p.modulus()) {
                    return Err(Error::NoncanonicalResidue { offset });
                }
                values.push(v as u64);
            }
            OwnedCoefficients::Prime(values)
        }
    };
    if input.remaining != 0 {
        return Err(Error::Malformed { token: input.used });
    }
    Ok(DecodedLinearAlgebraCertificate { claim, values })
}

/// Bind and parse a v1 document, then verify its claim independently.
pub fn replay_linear_algebra_certificate(
    problem: LinearAlgebraCertificateProblem<'_>,
    text: &str,
    limits: LinearAlgebraCertificateInterchangeLimits,
) -> Checked<VerifiedLinearAlgebraCertificate> {
    let decoded = decode_linear_algebra_certificate(problem, text, limits)?;
    verify_linear_algebra_certificate(problem, decoded.witness(), limits.exact)
}
