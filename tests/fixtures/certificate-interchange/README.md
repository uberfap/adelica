# Released certificate text fixtures

Keep these small v1 texts unchanged when adjusting the writers or readers.
Add a new fixture for a new emitted format. Replay tests reconstruct the
trusted problems separately and check the verdict and canonical output. A
field, version, problem-binding or proof mutation must not pass as the
original certificate.

| Fixture | Source and independently checkable result |
| --- | --- |
| `placement-0.10.0.txt` | `placement_interchange --emit` from [v0.10.0](https://github.com/uberfap/tensor-geometry/tree/f4db5ce2024d9d62d7883d2a8684e22eafb2edfe). Two binary wires through B, A=(0,0), C=(4,0), B=(2,3/2). Triangle inequality yields lower 4; two distances 5/2 give upper 5. |
| `placement-0.11.0.txt` | Same witness in the canonical [v0.11.0](https://github.com/uberfap/tensor-geometry/tree/3d4e06e0c713e883f571ea094b8f17e6f9aa174c) spelling, changing only the header token. |
| `linear-algebra-solution-0.11.0.txt` | Published v0.11.0 example: diag(2,3) applied to (1/2,2/3) gives (1,2) over the rationals. |
| `linear-algebra-inverse-0.11.0.txt` | Authored from the v0.11.0 grammar: [[2,1],[-1,2]] times [[2,-1],[1,2]]/5 is the identity. |
| `linear-algebra-inconsistency-0.11.0.txt` | Authored from the v0.11.0 grammar: over F₅, y=(1,1) gives yᵀA=(0,0) for A=[[1,2],[-1,-2]], while yᵀ(2,2)=4. |

The old placement spelling is a reader alias. The v0.10.0 reader is not
expected to know the new spelling or the linear algebra format. The files
are ASCII with a single final line feed; replay also accepts Windows checkout
line endings. Neither a writer round trip nor syntactic decoding alone is
a proof verdict.
