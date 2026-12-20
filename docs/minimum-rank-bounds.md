# Minimum rank bounds for checked expressions

This research track asks for an exact lower bound and an explicit upper
witness on the minimum **over all nontrivial cuts** of one checked
expression placement. It does not optimize the maximum, restrict to
geometric cuts, or search for a globally canonical optimizer.

For a pair of sites `u,v`, evaluate a value `w(u,v)` through the
unweighted expression grammar. A node not containing both sites contributes
one. Otherwise use the exact scalar rank recurrences: unit and diagonal are
one and their cardinality; lift passes through; independent products and
powers multiply; full block sums add with their positive copy counts.
Every actual cut separating `u,v` induces a proper cut on the nodes
containing both sites. On the other nodes rank is at least one, and all
proper-cut recurrences are monotone. Thus `w(u,v)` is a lower bound on
each rank separating the pair, by induction.

Give `{u,v}` this weight in the complete graph of root sites. Every
nontrivial cut meets any spanning tree, so the minimum weight in the tree
is a lower bound on every cut rank. A maximum spanning tree maximizes
its smallest edge: removing a lightest tree edge leaves a partition
whose crossing edges have no larger weight (otherwise swap and increase
the tree's total). Hence a maximum spanning tree gives the best such
tree bound. This lower estimate, `L3`, uses exact integer comparisons.

Removing each selected edge in turn produces a fundamental tree cut.
Evaluate the actual tensor rank on that cut and take the smallest
of those ranks for an upper witness. Equality between the lower and
upper endpoints certifies the optimum **value**, not the globally first
canonical mask. There is no need to evaluate the exponentially many
other cuts to report this interval.
