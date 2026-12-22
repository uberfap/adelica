# Sparsity-aware tensor-network planning

`tensor_geometry::network_plan::plan_sparsity_aware_network` proposes an optional sequence for labeled sparse signed-integer inputs. It returns an ordinary checked `NetworkPlan` with additional, separately typed support estimates. Pass `SparseNetworkOrder::Plan(&report.plan)` to `execute_sparse_network` for checked replay and actual sparse execution. The dimension-only planner, greedy executor default, and sparse contraction kernel are not changed.

```sh
cargo run --locked --example sparsity_aware_network
```

The example compares the original dimension-first heuristic and the support-first heuristic on 96 deterministically seeded three-matrix chains. It checks that both plans return identical canonical sparse results and reports exact matched-product totals, peak stored entries of any single tensor (inputs and observed intermediates), and total output support. Peak is measured by replaying the chosen pairwise steps through the sparse kernel, not by inspecting a dense estimate. No timing or peak resident-memory claim is made.

## Exact input counts and conservative intermediate bounds

For two original input tensors, group their stored coordinates by the shared labels, always in common label order. If a key has multiplicities l and r, it contributes l·r matched products. The planner sorts and merges keys without forming those products. With no shared label, the exact count is the product of the two stored input counts. Scalar inputs carry no labels.

Any nonzero output coordinate must receive at least one matched product. Thus the new support bound is the minimum of the matched-product bound and the ambient output volume. For any join with an unevaluated intermediate, the product of the two support bounds is a conservative upper bound on the number of matches. It can overstate both shared-coordinate overlap and cancellations. The report labels these counts `UpperBound`, never as exact. Actual `joined_products` and output coefficients are only known after execution.

Among representable choices, the heuristic prefers a shared-label pair to an outer product. It minimizes the exact count or upper bound, then the output support bound, ambient volume, and finally the IDs. The result is deterministic, not an optimality certificate. The regression fixtures include a support-guided gain (16 versus 0 matched products when some supports do not meet), and a loss (8 versus 20 when the other order cancels early).

Topology caps still bound the inherited shape planner. Separate support caps bound operand rank, projection buffers, the original-pair cache, cumulative requested support-allocation bytes, and logical support work. The planner cannot promise a returned schedule fits a caller’s separate execution cap or that its intermediate values fit `i64`. If an estimate or budget cannot be verified it returns a typed error, not a partial or substituted order. No dense tensor or intermediate coefficient is materialized during planning.
