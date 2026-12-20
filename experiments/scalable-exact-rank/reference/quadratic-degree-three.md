# A quadratic schedule of β-safe degree-three pivots

Experimental sparse-rank theory, refs #120 and #125. This proves a worst case over prescribed admissible schedules, not for every pivot heuristic, and changes no alpha.1 code.

Fix m≥1 and h≥3. Work over ℚ. Use chain columns c_0,…,c_m and two separate anchors v,w.

- Connector row r_i, for 0≤i<m, has coefficient 1 at c_i, c_{i+1}, v.
- Add h payload rows with coefficients (1,3,1) at (c_0,v,w).
- Add one guard row with coefficients (1,3,1) at (c_j,v,w) for each 1≤j<m, and two such guards at c_m.

All initial active rows and columns have degree at least 3. There are exactly E_0=6m+3h+3 live edges. In order, pivot on (r_i,c_i) for i=0,…,m−1.

## Induction

Immediately before pivot i, the non-connector rows on c_i are the initial h payloads and the i guards that originated at c_1,…,c_i. Thus k_i=h+i. Future connector rows never touch c_i and have not been changed; the preceding connector is already gone. Each of these k_i rows has a coefficient x=±1 on c_i, coefficient 3 on v when x=1 and 2 when x=−1, and coefficient 1 on w. None of these rows has an entry at c_{i+1}.

The pivot moves every such row to c_{i+1} with coefficient −x and updates its coefficient on v by subtracting x, switching 3 to 2 or 2 to 3. No cancellation occurs. The next guard starts in the same invariant state. This proves the claimed support and coefficients at every step. Each future interior column keeps its two connectors and its guard until reached. The last column has two guards and the final connector until reached. Every surviving non-connector row retains degree three, and both anchors retain at least three incident rows. Thus leaf-first or degree-two-first preprocessing does not obstruct this prescribed schedule.

## Exact count and safety

Each pivot touches 2k_i targets. Exactly k_i are overlaps (all at v) and none cancels. Therefore O=k_i≥k_i−1. By the support criterion this pivot is β-safe for any values on this support. On the specified values ΔE=−3 and Δβ=−1 at every step. Total target updates:

    2 Σ_{i=0}^{m−1} (h+i) = 2mh + m(m−1).

Take h=m≥3: E_0=9m+3 and the total is 3m²−m=Θ(E_0²). This matches the upper bound for the uncapped rule, since each admitted pivot removes at least two edges and touches O(E_0) targets. The lower bound does not cover bounded-degree pivot columns or prove a lower bound for all choices made by a deterministic scheduler.

Independent exact-value smoke traces:

| m | h | E_0 | Target updates | Minimum live degree before any designated pivot |
|---:|---:|---:|---:|---:|
| 1 | 3 | 18 | 6 | 3 |
| 6 | 3 | 48 | 66 | 3 |
| 10 | 10 | 93 | 290 | 3 |
| 50 | 50 | 453 | 7,450 | 3 |

The traces checked every overlap count, absence of cancellation, and the per-step edge drop. These are counts, not timings or a novelty claim.
