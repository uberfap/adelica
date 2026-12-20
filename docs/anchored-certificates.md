# Anchored lower-bound certificates

Refs #95 and #98. This branch is separate from the 0.4.0-alpha.1 release.

The checker will bind a rational witness to a checked planar expression, propagate exact reach weights, verify entropy coefficients and width integrals without a numerical logarithm, and check free-site forces after taking a convex mixture. A successful result is a lower bound for the specified fixed rational anchors, not a primal solution or an attainment claim.
