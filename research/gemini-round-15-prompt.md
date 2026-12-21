# Gemini round 15 prompt

Research sprint, three related tasks. Assume 1-separated planar sites; a good vertex has six neighbors within 1+ε. A rooted graph ball of good vertices gives a triangular mesh; affine interpolation plus Lᵖ geometric rigidity (p>2) and Morrey suggest O(Kε) positional error for graph radius K when Kε is small.

1. Audit that linear bound, including the induction that completes all mesh edges. Try a short elementary proof, or prove a lower-bound example showing the order is sharp.
2. For n sites in a disk of radius R, let D=π(R+1/√3)²−(√3/2)n. The Voronoi cap penalty gives O(D/ε) bad sites. A union bound and the linear estimate give triangular patches of radius K=o((n/D)^(1/3)) around almost all sites. Can you improve this exponent or construct packings that obstruct a larger radius? Distinguish changes of orientation from positional error.
3. As a secondary track, test whether the same methods imply quantitative microscopic rigidity for near-minimizers of κ (the Crofton integral of inverse shortest crossing distance), where neither a lattice nor a common spacing is given initially. Give one precise lemma rather than broad speculation.

No code. Prioritize a correct proof or explicit construction over covering every item.
