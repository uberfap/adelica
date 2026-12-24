# Linear-code indicator tensors and fixed-order trellises

Run the example from this checkout:

```sh
cargo run --locked --example linear_code_trellis
```

`tensor_geometry::explicit::linear_codes::LinearCode` takes a validated `PrimeField`, a positive coordinate count, and rows of canonical `u64` residues. It retains an exact echelon basis for the row space, allowing repeated or zero generators, and also the zero subspace, whose only word is zero. Its indicator on alphabet-valued coordinates has ordinary coefficients 0 and 1.

## Implicit ranks and support

Let G have row-space dimension k and let A and B be a complementary cut. The exact support size is p^k and the cut rank is p^(rank(G_A) + rank(G_B) − k), where the projection ranks are over the alphabet field and p is its prime cardinality. The nonzero part of the flattening separates into disjoint all-one blocks indexed by the quotient by the two side-supported subcodes. Every nonzero block has rank one in every coefficient field. Thus the binary even-parity code has four nonzero entries and rank two on all nontrivial cuts, over coefficient fields F₂ and F₃ alike. Empty and full cuts give rank one. The API returns exact factors instead of allocating the indicator or expanding large powers.

## Minimal trellis for a supplied order

The implementation permutes the generator columns to the requested order, makes successive leading positions distinct by elimination, and then shortens equal right endpoints using the row with the latest leading position. Such reductions preserve the row space. In this basis, a nonzero combination starts at the least leading endpoint and ends at the greatest trailing endpoint among its nonzero coefficients; neither endpoint can cancel.

The rows wholly on either side generate the corresponding supported subcode. The remaining active row coefficients are therefore quotient-state coordinates. At each symbol only one row can start, and its coefficient is fixed by the symbol and the preceding state. This makes transitions deterministic: the word has exactly one accepted path if it belongs, and none otherwise. A factored profile shows the minimal state sizes for this fixed order without enumerating states or words. The actual trellis enumerates only the coefficients covering each coordinate and checks state/transition limits and storage admission before filling layers.

`trace_word` takes words in original coordinate order and returns state IDs along the supplied order. `to_sparse_network` produces ordinary signed 0/1 COO factors with shared state labels. Replay them with `execute_sparse_network`; the output axes are in original coordinate order. Factor and result ambient sizes still have to fit the executor, even if they store few nonzeros. A large implicit code can have a small trellis, but other orders can require exponentially many states; limits return typed errors, not partial results. The feature makes no decoding, mixed-field contraction, or optimal-coordinate-order claim.

Mathematical references: *Arithmetic Tensor Geometry*, Volume I, Proposition 5.2 (p. 111) and Theorem 5.6 (p. 113). Independent test oracles enumerate small generator images, explicit indicator ranks and trellis paths; they do not depend on the build algorithm.


The [coding-theory weight-enumerator case study](research/code-weight-enumerator.md)
demonstrates exact path counting, sparse weighted-state transfer matrices,
independent MacWilliams and projection-rank checks, and why coordinate
ordering matters even for direct sums of small codes.
