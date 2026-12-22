# Checked einsum notation for dense and sparse tensor networks

Use `tensor_geometry::einsum::EinsumNetwork` to define a network by text and operand shapes, then plan without tensor entries or execute with checked `DenseTensor` or `SparseTensor` values.

```sh
cargo run --locked --example einsum_network
```

| Expression | Meaning |
| --- | --- |
| `ij,jk->ik` | Matrix multiplication, with usual axis order |
| `ij,jk->ki` | Transposed product, with `k` first |
| `ab,bc,cd->da` | Three-factor chain with the result transposed |
| `i,i->` | Inner product |
| `,i->i` | Multiply a scalar and a vector |
| `->` | A single scalar input, returned unchanged |

An explicit `->` is mandatory. Each letter (`A`–`Z` or `a`–`z`, case-sensitive) occurs in one operand for an open index or in two different operands for a summed index. The output lists exactly the open letters, once each, in physical axis order. A blank comma-separated term is an order-zero scalar. For example, `,->` multiplies two scalars. ASCII whitespace is allowed around and in terms, but the arrow must be contiguous.

Operands must be supplied in the written order. Shapes give positive extents in each operand’s physical axis order; they must agree on every shared index. Traces and diagonals (repeated labels in one operand), labels shared by more than two operands, ellipses, broadcasting, single-operand reductions, and retained shared labels are outside this subset.

`parse` can run before any operand entries exist and has its own notation length, operand count, label count and work limits. A parsed definition can be reused with new tensors of the same shapes. `plan` uses the deterministic greedy planner, which is not an optimality certificate. `execute` accepts greedy order, an explicit pair sequence, or a saved plan, rechecking the schedule, shapes, scalar operations and storage caps. Its storage/work diagnostics include the adapter’s temporary input bindings. Coefficient overflow is reported by the exact dense kernel and never substituted with an approximate result.

An output like `ki` does not silently become `ik`: numeric open IDs are assigned in the order written, then passed to the existing executor’s numeric-order contract. `output_labels()` recovers the user-facing axis names. Use `indices()`, `operand_ids()` and `label_name()` to inspect this definition’s numeric planner inputs. Numeric names are local to the parsed definition.

## Execute directly on sparse inputs

Call `execute_sparse` with the same parsed definition, a slice of borrowed `SparseTensor` values, a `SparseNetworkOrder`, and `SparseNetworkLimits`. The method supports greedy order, an explicit sequence, or a saved plan. It returns sparse canonical row-major entries in the written output axis order without allocating the ambient dense tensor.

```sh
cargo run --locked --example sparse_einsum_network
```

The example uses `ij,jk->ki` for a transposed sparse matrix product with only two matched products. The shape can be much larger than its stored support. The planner still reports shape-based **dense** estimates and its greedy order is not a sparsity optimizer. The sparse result reports actual `joined_products` separately, including products that subsequently cancel. Sparse execution budgets count actual stored inputs, join buffers, work, bytes, and the adapter’s temporary bindings, not the ambient entry count. Ambient COO offsets and every materialized coefficient must still be representable.

This method only accepts sparse signed integral tensors. It does not densify, mix dense and sparse operands, or change the notation and validation rules above. Errors return no partial tensor. See [the sparse network executor guide](sparse-network-executor.md) for the execution model.
