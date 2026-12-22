//! Versioned text interchange for exact anchored-placement witness replay.
//!
//! The input is compared to a checked caller-supplied expression; it is not
//! used to construct an arena or to supply a claimed objective bound.

use super::{
    AnchoredCertificateLimits, AnchoredNodeWitness, AnchoredWitnessComponent, Arena,
    CertificateArc, CertificateGroup, CertificateRational as Q, CircuitError, ExpressionPlan,
    NodeId, Op, PlacementDomain, PlacementReplayError, RationalAnchor, RationalFreeSite, SiteId,
    VerifiedPlacementGap, verify_anchored_placement_gap,
};
use std::fmt::{self, Write as _};

const FORMAT_NAME: &str = "tensor-geometry-placement";
const LEGACY_FORMAT_NAME: &str = "tg-placement";

/// The trusted problem a certificate file must match.
#[derive(Clone, Copy)]
pub struct PlacementInterchangeProblem<'a> {
    /// Checked arena supplying labeled supports and the expression DAG.
    pub arena: &'a Arena,
    /// Root of the expression to verify.
    pub root: NodeId,
    /// Fixed coordinates, which may be supplied in any order.
    pub anchors: &'a [RationalAnchor],
    /// Required feasibility domain for the proposed coordinates.
    pub domain: PlacementDomain,
}

/// A parsed certificate, not a verified bound.
#[derive(Debug)]
pub struct PlacementInterchangeWitness {
    /// Exact lower-bound witness in the caller's scoped plan order.
    pub components: Vec<AnchoredWitnessComponent>,
    /// Proposed exact free-site coordinates, in increasing label order.
    pub free_sites: Vec<RationalFreeSite>,
}

/// Separate limits for the text interchange and the proof replay.
#[derive(Clone, Copy, Debug)]
pub struct PlacementInterchangeLimits {
    /// Maximum serialized byte length, including whitespace.
    pub max_bytes: usize,
    /// Maximum number of nonempty tokens.
    pub max_tokens: usize,
    /// Maximum bytes in one token; fixed-width integers still must fit their type.
    pub max_token_bytes: usize,
    /// Maximum total decoded items: anchors, free sites, components, node
    /// witnesses, groups and arcs. The checked plan has separate graph limits.
    pub max_items: usize,
    /// Logical text, integer and binding work, separate from verification work.
    pub max_work: usize,
    /// Existing graph, site, component and arithmetic verification limits.
    pub certificate: AnchoredCertificateLimits,
}

impl Default for PlacementInterchangeLimits {
    fn default() -> Self {
        Self {
            max_bytes: 4 * 1024 * 1024,
            max_tokens: 300_000,
            max_token_bytes: 40,
            max_items: 65_536,
            max_work: 32_000_000,
            certificate: AnchoredCertificateLimits::default(),
        }
    }
}

/// A resource admitted separately from the anchored verifier's own limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlacementInterchangeResource {
    /// Serialized bytes, including whitespace.
    Bytes,
    /// Total number of tokens.
    Tokens,
    /// Bytes in one token.
    TokenBytes,
    /// Aggregate item count or root site/mixture count.
    Items,
    /// Logical text and binding work.
    Work,
}

/// Error reading, writing or independently replaying an interchange certificate.
#[derive(Debug)]
#[non_exhaustive]
pub enum PlacementInterchangeError {
    /// Invalid syntax, numeric encoding, truncated input or trailing data.
    Malformed { token: usize },
    /// A recognized container with a version other than v1.
    UnsupportedVersion(u128),
    /// The caller's expression is outside v1's replay schema.
    UnsupportedExpression(NodeId),
    /// Structural binding, exact anchors, or feasibility domain differs.
    ProblemMismatch,
    /// Local witness kinds, counts or labels do not match the caller's plan.
    WitnessShape,
    /// A configured text, count or work limit was exceeded.
    LimitExceeded(PlacementInterchangeResource),
    /// A bounded allocation failed.
    AllocationFailed,
    /// The caller's checked graph could not be planned.
    Circuit(CircuitError),
    /// The existing verifier rejected the decoded witness.
    Replay(PlacementReplayError),
}

impl fmt::Display for PlacementInterchangeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed { token } => write!(f, "malformed certificate token {token}"),
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported placement certificate version {v}")
            }
            Self::UnsupportedExpression(id) => {
                write!(
                    f,
                    "placement certificate v1 does not support node {}",
                    id.index()
                )
            }
            Self::ProblemMismatch => {
                f.write_str("certificate is for a different placement problem")
            }
            Self::WitnessShape => {
                f.write_str("certificate witness does not match the placement plan")
            }
            Self::LimitExceeded(r) => write!(f, "placement certificate {r:?} limit exceeded"),
            Self::AllocationFailed => f.write_str("cannot reserve placement certificate storage"),
            Self::Circuit(e) => write!(f, "placement certificate graph: {e}"),
            Self::Replay(e) => write!(f, "placement certificate replay: {e}"),
        }
    }
}

impl std::error::Error for PlacementInterchangeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Circuit(e) => Some(e),
            Self::Replay(e) => Some(e),
            _ => None,
        }
    }
}

impl From<CircuitError> for PlacementInterchangeError {
    fn from(error: CircuitError) -> Self {
        Self::Circuit(error)
    }
}

use PlacementInterchangeError as Error;
use PlacementInterchangeResource as Resource;
type Checked<T> = Result<T, Error>;

struct Meter {
    limits: PlacementInterchangeLimits,
    items: usize,
    work: usize,
}

impl Meter {
    fn new(limits: PlacementInterchangeLimits) -> Self {
        Self {
            limits,
            items: 0,
            work: 0,
        }
    }

    fn items(&mut self, n: usize) -> Checked<()> {
        self.items = admit(self.items, n, self.limits.max_items, Resource::Items)?;
        Ok(())
    }

    fn work(&mut self, n: usize) -> Checked<()> {
        self.work = admit(self.work, n, self.limits.max_work, Resource::Work)?;
        Ok(())
    }

    fn lookups(&mut self, n: usize, keys: usize) -> Checked<()> {
        self.work(
            n.checked_mul((usize::BITS - keys.leading_zeros()) as usize + 1)
                .ok_or(Error::LimitExceeded(Resource::Work))?,
        )
    }
}

fn admit(old: usize, n: usize, cap: usize, resource: Resource) -> Checked<usize> {
    old.checked_add(n)
        .filter(|&value| value <= cap)
        .ok_or(Error::LimitExceeded(resource))
}

fn reserve<T>(count: usize) -> Checked<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| Error::AllocationFailed)?;
    Ok(out)
}

struct Binding<'a> {
    plan: ExpressionPlan<'a>,
    sites: &'a [SiteId],
    anchors: Vec<RationalAnchor>,
    domain: PlacementDomain,
    min_component_tokens: usize,
}

impl<'a> Binding<'a> {
    fn new(problem: PlacementInterchangeProblem<'a>, meter: &mut Meter) -> Checked<Self> {
        let sites = problem
            .arena
            .placement_sites(problem.arena.node(problem.root)?.placement)?;
        if sites.len() > meter.limits.certificate.max_sites {
            return Err(Error::LimitExceeded(Resource::Items));
        }
        if problem.anchors.len() > sites.len() {
            return Err(Error::ProblemMismatch);
        }
        meter.items(problem.anchors.len())?;
        meter.lookups(problem.anchors.len(), sites.len())?;
        meter.lookups(problem.anchors.len(), problem.anchors.len())?;
        let mut anchors = reserve(problem.anchors.len())?;
        anchors.extend_from_slice(problem.anchors);
        anchors.sort_unstable_by_key(|anchor| anchor.site);
        if anchors
            .iter()
            .any(|a| sites.binary_search(&a.site).is_err())
            || anchors.windows(2).any(|s| s[0].site == s[1].site)
        {
            return Err(Error::ProblemMismatch);
        }

        let plan = problem
            .arena
            .plan_with_limits(&[problem.root], meter.limits.certificate.plan)?;
        meter.work(plan.node_ids().len())?;
        let mut counted = false;
        let mut min_component_tokens = 2_usize; // Weight.
        for &id in plan.node_ids() {
            let extra = match problem.arena.node(id)?.op {
                Op::Diagonal { .. } => 3, // Log bound and arc count.
                Op::BlockSum { terms } => {
                    if std::mem::replace(&mut counted, true) {
                        return Err(Error::UnsupportedExpression(id));
                    }
                    terms
                        .len()
                        .checked_mul(4)
                        .and_then(|n| n.checked_add(1))
                        .ok_or(Error::LimitExceeded(Resource::Tokens))?
                }
                _ => 0,
            };
            min_component_tokens = min_component_tokens
                .checked_add(extra)
                .ok_or(Error::LimitExceeded(Resource::Tokens))?;
        }
        Ok(Self {
            plan,
            sites,
            anchors,
            domain: problem.domain,
            min_component_tokens,
        })
    }

    fn free_sites(&self) -> impl Iterator<Item = SiteId> + '_ {
        self.sites
            .iter()
            .copied()
            .filter(|id| self.anchors.binary_search_by_key(id, |a| a.site).is_err())
    }

    fn free_count(&self) -> usize {
        self.sites.len() - self.anchors.len()
    }

    fn slot(&self, id: NodeId) -> Checked<u128> {
        self.plan
            .slot(id)
            .map(|p| p as u128)
            .ok_or(Error::ProblemMismatch)
    }

    fn admit_components(&self, count: usize, meter: &mut Meter) -> Checked<()> {
        if count == 0 {
            return Err(Error::WitnessShape);
        }
        if count > meter.limits.certificate.max_components {
            return Err(Error::LimitExceeded(Resource::Items));
        }
        meter.items(count)?;
        let nodes = self
            .plan
            .node_ids()
            .len()
            .checked_mul(count)
            .ok_or(Error::LimitExceeded(Resource::Items))?;
        meter.items(nodes)?;
        meter.work(nodes)
    }
}

trait BindingTokens {
    fn word(&mut self, value: &'static str) -> Checked<()>;
    fn uint(&mut self, value: u128) -> Checked<()>;
    fn int(&mut self, value: i128) -> Checked<()>;
}

// One writer/matcher for the complete structure, so readers and writers
// cannot omit different binding fields. No file value can select a graph node.
fn bind_graph(binding: &Binding<'_>, out: &mut impl BindingTokens) -> Checked<()> {
    out.word(match binding.domain {
        PlacementDomain::Distinct => "distinct",
        PlacementDomain::CollisionRelaxed => "relaxed",
    })?;
    out.word("sites")?;
    out.uint(binding.sites.len() as u128)?;
    for site in binding.sites {
        out.uint(site.index() as u128)?;
    }
    out.word("anchors")?;
    out.uint(binding.anchors.len() as u128)?;
    for anchor in &binding.anchors {
        out.uint(anchor.site.index() as u128)?;
        for q in anchor.point {
            out.int(q.numerator())?;
            out.int(q.denominator())?;
        }
    }
    out.word("nodes")?;
    out.uint(binding.plan.node_ids().len() as u128)?;
    out.uint(binding.slot(binding.plan.roots()[0])?)?;
    let arena = binding.plan.arena();
    for &id in binding.plan.node_ids() {
        let view = arena.node(id)?;
        let support = arena.placement_sites(view.placement)?;
        out.uint(support.len() as u128)?;
        for site in support {
            out.uint(site.index() as u128)?;
        }
        match view.op {
            Op::Unit => out.word("unit")?,
            Op::Diagonal { cardinality } => {
                out.word("diagonal")?;
                out.uint(u128::from(cardinality.get()))?;
            }
            Op::Lift { child } => {
                out.word("lift")?;
                out.uint(binding.slot(*child)?)?;
            }
            Op::Product { children } => {
                out.word("product")?;
                out.uint(children.len() as u128)?;
                for &child in children {
                    out.uint(binding.slot(child)?)?;
                }
            }
            Op::Power { child, copies } => {
                out.word("power")?;
                out.uint(binding.slot(*child)?)?;
                out.uint(copies.get())?;
            }
            Op::BlockSum { terms } => {
                out.word("block")?;
                out.uint(terms.len() as u128)?;
                for t in terms {
                    out.uint(binding.slot(t.child)?)?;
                    out.uint(t.copies.get())?;
                }
            }
        }
    }
    Ok(())
}

struct IntegerText {
    bytes: [u8; 40],
    len: usize,
}

impl fmt::Write for IntegerText {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let end = self.len.checked_add(s.len()).ok_or(fmt::Error)?;
        self.bytes
            .get_mut(self.len..end)
            .ok_or(fmt::Error)?
            .copy_from_slice(s.as_bytes());
        self.len = end;
        Ok(())
    }
}

struct Writer {
    text: String,
    count: usize,
    meter: Meter,
}

impl Writer {
    fn append(&mut self, first: &str, second: &str) -> Checked<()> {
        let add = first
            .len()
            .checked_add(second.len())
            .ok_or(Error::LimitExceeded(Resource::Bytes))?;
        let cap = self.meter.limits.max_bytes;
        let need = admit(self.text.len(), add, cap, Resource::Bytes)?;
        self.meter.work(add)?;
        if need > self.text.capacity() {
            let reserve = need.max(self.text.capacity().saturating_mul(2)).min(cap);
            self.text
                .try_reserve_exact(reserve - self.text.len())
                .map_err(|_| Error::AllocationFailed)?;
        }
        self.text.push_str(first);
        self.text.push_str(second);
        Ok(())
    }

    fn token(&mut self, s: &str) -> Checked<()> {
        admit(
            0,
            s.len(),
            self.meter.limits.max_token_bytes,
            Resource::TokenBytes,
        )?;
        self.count = admit(
            self.count,
            1,
            self.meter.limits.max_tokens,
            Resource::Tokens,
        )?;
        self.meter.work(1)?;
        self.append(if self.text.is_empty() { "" } else { " " }, s)
    }

    fn decimal(&mut self, number: impl fmt::Display) -> Checked<()> {
        // At most 39 decimal digits plus a minus sign, with no heap allocation.
        let mut buf = IntegerText {
            bytes: [0; 40],
            len: 0,
        };
        write!(buf, "{number}").map_err(|_| Error::LimitExceeded(Resource::TokenBytes))?;
        let token = std::str::from_utf8(&buf.bytes[..buf.len])
            .map_err(|_| Error::Malformed { token: self.count })?;
        self.token(token)
    }

    fn rational(&mut self, q: Q) -> Checked<()> {
        self.int(q.numerator())?;
        self.int(q.denominator())
    }

    fn point(&mut self, p: [Q; 2]) -> Checked<()> {
        self.rational(p[0])?;
        self.rational(p[1])
    }
}

impl BindingTokens for Writer {
    fn word(&mut self, value: &'static str) -> Checked<()> {
        self.token(value)
    }

    fn uint(&mut self, value: u128) -> Checked<()> {
        self.decimal(value)
    }

    fn int(&mut self, value: i128) -> Checked<()> {
        self.decimal(value)
    }
}

struct Reader<'a> {
    tokens: std::str::SplitAsciiWhitespace<'a>,
    remaining: usize,
    read: usize,
    meter: Meter,
}

impl<'a> Reader<'a> {
    fn new(text: &'a str, limits: PlacementInterchangeLimits) -> Checked<Self> {
        admit(0, text.len(), limits.max_bytes, Resource::Bytes)?;
        let mut meter = Meter::new(limits);
        meter.work(text.len())?;
        meter.work(text.len())?;
        meter.work(text.len())?;
        if !text.is_ascii() {
            return Err(Error::Malformed { token: 0 });
        }
        let tokens = text.split_ascii_whitespace();
        let mut remaining = 0;
        for token in tokens.clone() {
            remaining = admit(remaining, 1, limits.max_tokens, Resource::Tokens)?;
            admit(0, token.len(), limits.max_token_bytes, Resource::TokenBytes)?;
        }
        Ok(Self {
            tokens,
            remaining,
            read: 0,
            meter,
        })
    }

    fn token(&mut self) -> Checked<&'a str> {
        self.meter.work(1)?;
        let value = self
            .tokens
            .next()
            .ok_or(Error::Malformed { token: self.read })?;
        self.remaining -= 1;
        self.read += 1;
        Ok(value)
    }

    fn malformed(&self) -> Error {
        Error::Malformed {
            token: self.read.saturating_sub(1),
        }
    }

    fn require(&self, items: usize, tokens_per_item: usize) -> Checked<()> {
        if items
            .checked_mul(tokens_per_item)
            .is_none_or(|n| n > self.remaining)
        {
            return Err(Error::Malformed { token: self.read });
        }
        Ok(())
    }

    fn unsigned(&mut self) -> Checked<u128> {
        let token = self.token()?;
        self.meter.work(token.len())?;
        self.meter.work(token.len())?;
        if !natural(token) {
            return Err(self.malformed());
        }
        token.parse().map_err(|_| self.malformed())
    }

    fn signed(&mut self) -> Checked<i128> {
        let token = self.token()?;
        self.meter.work(token.len())?;
        self.meter.work(token.len())?;
        let valid = match token.strip_prefix('-') {
            Some(abs) => abs != "0" && natural(abs),
            None => natural(token),
        };
        if !valid {
            return Err(self.malformed());
        }
        token.parse().map_err(|_| self.malformed())
    }

    fn count(&mut self) -> Checked<usize> {
        usize::try_from(self.unsigned()?).map_err(|_| Error::LimitExceeded(Resource::Items))
    }

    fn rational(&mut self) -> Checked<Q> {
        let n = self.signed()?;
        let d = self.signed()?;
        // A fixed-width Euclidean reduction takes at most twice the bit width.
        self.meter.work(256)?;
        let q = Q::new(n, d).map_err(|_| self.malformed())?;
        if q.numerator() != n || q.denominator() != d {
            return Err(self.malformed());
        }
        Ok(q)
    }

    fn point(&mut self) -> Checked<[Q; 2]> {
        Ok([self.rational()?, self.rational()?])
    }

    fn body_word(&mut self, expected: &str) -> Checked<()> {
        if self.token()? != expected {
            return Err(self.malformed());
        }
        Ok(())
    }
}

fn natural(token: &str) -> bool {
    !token.is_empty()
        && (token == "0" || !token.starts_with('0'))
        && token.bytes().all(|c| c.is_ascii_digit())
}

impl BindingTokens for Reader<'_> {
    fn word(&mut self, value: &'static str) -> Checked<()> {
        if self.token()? == value {
            Ok(())
        } else {
            Err(Error::ProblemMismatch)
        }
    }

    fn uint(&mut self, value: u128) -> Checked<()> {
        if self.unsigned()? == value {
            Ok(())
        } else {
            Err(Error::ProblemMismatch)
        }
    }

    fn int(&mut self, value: i128) -> Checked<()> {
        if self.signed()? == value {
            Ok(())
        } else {
            Err(Error::ProblemMismatch)
        }
    }
}

fn write_arcs(out: &mut Writer, sites: &[SiteId], arcs: &[CertificateArc]) -> Checked<()> {
    out.meter.items(arcs.len())?;
    out.meter.lookups(arcs.len(), sites.len())?;
    out.meter.lookups(arcs.len(), sites.len())?;
    out.uint(arcs.len() as u128)?;
    for arc in arcs {
        if sites.binary_search(&arc.positive).is_err()
            || sites.binary_search(&arc.negative).is_err()
        {
            return Err(Error::WitnessShape);
        }
        out.uint(arc.positive.index() as u128)?;
        out.uint(arc.negative.index() as u128)?;
        out.point(arc.end)?;
    }
    Ok(())
}

fn read_arcs(input: &mut Reader<'_>, sites: &[SiteId]) -> Checked<Vec<CertificateArc>> {
    let count = input.count()?;
    input.meter.items(count)?;
    input.meter.lookups(count, sites.len())?;
    input.meter.lookups(count, sites.len())?;
    input.require(count, 6)?;
    let mut arcs = reserve(count)?;
    for _ in 0..count {
        let site = |index: u128| -> Checked<SiteId> {
            sites
                .binary_search_by_key(&index, |id| id.index() as u128)
                .map(|i| sites[i])
                .map_err(|_| Error::WitnessShape)
        };
        arcs.push(CertificateArc {
            positive: site(input.unsigned()?)?,
            negative: site(input.unsigned()?)?,
            end: input.point()?,
        });
    }
    Ok(arcs)
}

/// Encode an anchored placement witness as canonical `tensor-geometry-placement 1` text.
///
/// Numeric tokens are minimal decimal integers, rationals are reduced
/// numerator/denominator token pairs, and sites are in increasing label order.
/// Node slots follow the increasing IDs of the reachable plan; no scoped
/// in-process IDs or claimed objective bounds are serialized. Encoding only
/// checks the shape of the problem and witness, not mathematical validity.
pub fn encode_placement_certificate(
    problem: PlacementInterchangeProblem<'_>,
    components: &[AnchoredWitnessComponent],
    free_sites: &[RationalFreeSite],
    limits: PlacementInterchangeLimits,
) -> Checked<String> {
    let mut out = Writer {
        text: String::new(),
        count: 0,
        meter: Meter::new(limits),
    };
    out.word(FORMAT_NAME)?;
    out.uint(1)?;
    let binding = Binding::new(problem, &mut out.meter)?;
    bind_graph(&binding, &mut out)?;
    if free_sites.len() != binding.free_count() {
        return Err(Error::WitnessShape);
    }
    out.meter.items(free_sites.len())?;
    out.meter.lookups(free_sites.len(), free_sites.len())?;
    let mut free = reserve(free_sites.len())?;
    free.extend_from_slice(free_sites);
    free.sort_unstable_by_key(|s| s.site);
    out.word("free")?;
    out.uint(free.len() as u128)?;
    out.meter
        .lookups(binding.sites.len(), binding.anchors.len())?;
    for (id, site) in binding.free_sites().zip(free) {
        if id != site.site {
            return Err(Error::WitnessShape);
        }
        out.uint(id.index() as u128)?;
        out.point(site.point)?;
    }

    binding.admit_components(components.len(), &mut out.meter)?;
    out.word("components")?;
    out.uint(components.len() as u128)?;
    let ids = binding.plan.node_ids();
    for component in components {
        if component.nodes.len() != ids.len() {
            return Err(Error::WitnessShape);
        }
        out.rational(component.weight)?;
        for (&id, witness) in ids.iter().zip(&component.nodes) {
            let view = problem.arena.node(id)?;
            let sites = problem.arena.placement_sites(view.placement)?;
            match (view.op, witness) {
                (
                    Op::Diagonal { .. },
                    AnchoredNodeWitness::Diagonal {
                        node,
                        log2_lower,
                        arcs,
                    },
                ) if *node == id => {
                    out.rational(*log2_lower)?;
                    write_arcs(&mut out, sites, arcs)?;
                }
                (Op::BlockSum { terms }, AnchoredNodeWitness::BlockSum { node, groups, arcs })
                    if *node == id && groups.len() == terms.len() =>
                {
                    out.meter.items(groups.len())?;
                    for group in groups {
                        out.rational(group.probability)?;
                        out.rational(group.log2_lower)?;
                    }
                    write_arcs(&mut out, sites, arcs)?;
                }
                (
                    Op::Unit | Op::Lift { .. } | Op::Product { .. } | Op::Power { .. },
                    AnchoredNodeWitness::Deterministic(node),
                ) if *node == id => {}
                _ => return Err(Error::WitnessShape),
            }
        }
    }
    out.append("\n", "")?;
    Ok(out.text)
}

/// Parse v1 witness data only after binding it to an exact checked problem.
///
/// The legacy `tg-placement 1` header is accepted for reading. Encoding
/// always writes `tensor-geometry-placement 1`.
///
/// Byte/token/shape limits and complete structural comparison do not make a
/// parsed witness mathematically valid. Use [replay_placement_certificate] or
/// the in-process verifier before relying on any placement claim.
pub fn decode_placement_certificate(
    problem: PlacementInterchangeProblem<'_>,
    text: &str,
    limits: PlacementInterchangeLimits,
) -> Checked<PlacementInterchangeWitness> {
    let mut input = Reader::new(text, limits)?;
    if !matches!(input.token()?, FORMAT_NAME | LEGACY_FORMAT_NAME) {
        return Err(input.malformed());
    }
    let version = input.unsigned()?;
    if version != 1 {
        return Err(Error::UnsupportedVersion(version));
    }
    let binding = Binding::new(problem, &mut input.meter)?;
    bind_graph(&binding, &mut input)?;

    input.body_word("free")?;
    let free_count = input.count()?;
    if free_count != binding.free_count() {
        return Err(Error::WitnessShape);
    }
    input.meter.items(free_count)?;
    input.require(free_count, 5)?;
    let mut free_sites = reserve(free_count)?;
    input
        .meter
        .lookups(binding.sites.len(), binding.anchors.len())?;
    for site in binding.free_sites() {
        if input.unsigned()? != site.index() as u128 {
            return Err(Error::WitnessShape);
        }
        free_sites.push(RationalFreeSite {
            site,
            point: input.point()?,
        });
    }

    input.body_word("components")?;
    let count = input.count()?;
    binding.admit_components(count, &mut input.meter)?;
    input.require(count, binding.min_component_tokens)?;
    let mut components = reserve(count)?;
    let ids = binding.plan.node_ids();
    for _ in 0..count {
        let weight = input.rational()?;
        let mut nodes = reserve(ids.len())?;
        for &node in ids {
            let view = problem.arena.node(node)?;
            let sites = problem.arena.placement_sites(view.placement)?;
            let witness = match view.op {
                Op::Diagonal { .. } => AnchoredNodeWitness::Diagonal {
                    node,
                    log2_lower: input.rational()?,
                    arcs: read_arcs(&mut input, sites)?,
                },
                Op::BlockSum { terms } => {
                    input.meter.items(terms.len())?;
                    input.require(terms.len(), 4)?;
                    let mut groups = reserve(terms.len())?;
                    for _ in terms {
                        groups.push(CertificateGroup {
                            probability: input.rational()?,
                            log2_lower: input.rational()?,
                        });
                    }
                    AnchoredNodeWitness::BlockSum {
                        node,
                        groups,
                        arcs: read_arcs(&mut input, sites)?,
                    }
                }
                _ => AnchoredNodeWitness::Deterministic(node),
            };
            nodes.push(witness);
        }
        components.push(AnchoredWitnessComponent { weight, nodes });
    }
    if input.remaining != 0 {
        return Err(Error::Malformed { token: input.read });
    }
    Ok(PlacementInterchangeWitness {
        components,
        free_sites,
    })
}

/// Bind and parse a v1 document, then run the independent anchored verifier.
///
/// The exact anchors and feasibility domain come from the caller. The file
/// carries no lower/upper/gap fields; the verifier recomputes all three.
pub fn replay_placement_certificate(
    problem: PlacementInterchangeProblem<'_>,
    text: &str,
    limits: PlacementInterchangeLimits,
) -> Checked<VerifiedPlacementGap> {
    let witness = decode_placement_certificate(problem, text, limits)?;
    verify_anchored_placement_gap(
        problem.arena,
        problem.root,
        problem.anchors,
        &witness.components,
        &witness.free_sites,
        problem.domain,
        limits.certificate,
    )
    .map_err(Error::Replay)
}
