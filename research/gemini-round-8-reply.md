# Gemini round 8 reply

Archived as received; blank display equations are left as supplied. See the [independent audit](spectral-tensor-geometry-round-8-results.md).

Status: Proved (strong L^2 convergence holds unconditionally under weak convergence \nu_R \Rightarrow \nu, with no regularity assumptions on \nu and no need for finite motif types).
Setup and Theorem
Let \Lambda \subset \mathbb{R}^2 be a full-rank planar lattice of covolume c(\Lambda) > 0, and let Y_R = \Lambda \cap D_R, so M_R = \vert{}Y_R\vert{} = \frac{\pi}{c(\Lambda)} R^2 (1 + o(1)).
For each y \in Y_R, attach a segment e_y = [y, y + v_y] with v_y \in A_{a,b} := \{v \in \mathbb{R}^2 : a \le \Vert{}v\Vert{}_2 \le b\} (0 < a \le b < \infty). Assume the joint empirical probability measures


converge weakly on \overline{D_1} \times A_{a,b} to a probability measure \nu.
Since the first marginal of \nu_R converges weakly to the uniform probability measure \frac{1}{\pi}\mathbf{1}_{D_1}(z)\,dz, we may disintegrate \nu as


where \{\nu_z\}_{z \in D_1} is a measurable family of probability measures on A_{a,b}.
Equip [0, \pi) \times \mathbb{R} with the rescaled Crofton measure d\mu(\theta, s) = \frac{1}{2}\,d\theta\,ds. Define the normalized line-hit count


and the candidate limit

Theorem. As R \to \infty,

(Note: 0 \le f(\theta, s) \le \frac{2b}{c(\Lambda)}\mathbf{1}_{[-1,1]}(s), so f \in L^2(\mu). For R \ge b, f_R is uniformly supported in [0, \pi) \times [-2, 2].)
Proof
By the Radon–Riesz property in the Hilbert space L^2(\mu), it suffices to prove:
 * f_R \rightharpoonup f weakly in L^2(\mu), and
 * \Vert{}f_R\Vert{}_{L^2(\mu)}^2 \to \Vert{}f\Vert{}_{L^2(\mu)}^2.
(Note that (2) implies \Vert{}f_R\Vert{}_{L^2(\mu)} is uniformly bounded, so testing weak convergence against the dense subspace C_c([0, \pi) \times \mathbb{R}) suffices for (1).)
Step 1: Weak convergence against C_c
Fix \phi \in C_c([0, \pi) \times \mathbb{R}). For each y \in Y_R and \theta \in [0, \pi), the set \{s \in \mathbb{R} : L_{\theta, sR} \cap e_y \ne \emptyset\} is a closed interval of length \vert{}\langle v_y, u_\theta \rangle\vert{} / R containing \langle y/R, u_\theta \rangle. By uniform continuity of \phi,


uniformly in (y, \theta). Dividing by R, summing over y \in Y_R, and integrating with \frac{1}{2}\,d\theta yields


where \Phi(z, v) := \frac{1}{2}\int_0^\pi \vert{}\langle v, u_\theta \rangle\vert{}\,\phi(\theta, \langle z, u_\theta \rangle)\,d\theta is bounded and continuous on \overline{D_1} \times A_{a,b}. By weak convergence \nu_R \Rightarrow \nu and M_R / R^2 \to \pi/c(\Lambda),

Step 2: Pairwise overlap asymptotic
For two segments e_y = [y, y + v_y] and e_{y'} = [y', y' + v_{y'}] with v_y, v_{y'} \in A_{a,b} and D := \Vert{}y' - y\Vert{}_2 > 2b, let \mathcal{L}_y = \{(\theta, t) : L_{\theta, t} \cap e_y \ne \emptyset\} and let u_\perp = \widehat{y' - y}^\perp be a unit normal to y' - y.
Let \theta_w \in [0, \pi) satisfy u_{\theta_w} = u_\perp (up to sign), and parameterize angles by \phi = \theta - \theta_w \in [-\pi/2, \pi/2). Then \vert{}\langle y' - y, u_\theta \rangle\vert{} = D\vert{}\sin\phi\vert{}. Overlap of the projections \pi_\theta(e_y) and \pi_\theta(e_{y'}) requires D\vert{}\sin\phi\vert{} \le 2b. Setting u = D\sin\phi \in [-2b, 2b], we have d\phi = \frac{du}{\sqrt{D^2 - u^2}} = \frac{du}{D}(1 + O(b^2/D^2)). Meanwhile, since \vert{}\phi\vert{} = O(b/D), the shifted projection intervals differ from I_y := [0, \langle v_y, u_\perp \rangle] and I_{y'} + u := u + [0, \langle v_{y'}, u_\perp \rangle] by O(b^2/D) at each endpoint. Integrating over u \in [-2b, 2b] gives

Step 3: Convergence of \Vert{}f_R\Vert{}_{L^2(\mu)}^2
Expanding the square and changing variables t = sR gives


The diagonal term is at most b M_R / R^3 = O(1/R) \to 0. For the off-diagonal terms with 0 < \Vert{}y' - y\Vert{}_2 \le 2b, each term satisfies \mu(\mathcal{L}_y \cap \mathcal{L}_{y'}) \le b, and each y has O(b^2) such neighbors in \Lambda, contributing O(b^3 M_R / R^3) = O(1/R) \to 0. For \Vert{}y' - y\Vert{}_2 > 2b, the remainder term sums to

Define the nonnegative kernel on (\overline{D_1} \times A_{a,b})^2 (set to 0 on z = z'):


The main term equals


To pass to the weak limit \nu_R \otimes \nu_R \Rightarrow \nu \otimes \nu across the diagonal singularity, fix any \delta > 0. By lattice point counting in annuli, for every y \in Y_R,


Summing over y \in Y_R bounds the \delta-diagonal contribution by C' b^2 \delta uniformly in R (and likewise by C' b^2 \delta under \nu \otimes \nu, since the spatial marginal \frac{1}{\pi}\mathbf{1}_{D_1}(z)\,dz is uniform and bounded). Outside \{\Vert{}z' - z\Vert{}_2 < \delta\}, K is bounded and continuous on (\overline{D_1} \times A_{a,b})^2. Taking R \to \infty and then \delta \to 0^+ gives

Step 4: Identifying the limit with \Vert{}f\Vert{}_{L^2(\mu)}^2
Expanding \Vert{}f\Vert{}_{L^2(\mu)}^2 using the disintegration d\nu(z, v) = \frac{1}{\pi}\mathbf{1}_{D_1}(z)\,dz\,d\nu_z(v) gives


Change variables from (s, \tau, \tau', \theta) to (z, z') via


For fixed z \in \mathbb{R}^2, we have z' - z = (\tau' - \tau) u_\theta^\perp; as (\tau' - \tau, \theta) ranges over (\mathbb{R}\setminus\{0\}) \times [0, \pi), z' - z covers \mathbb{R}^2 \setminus \{0\} bijectively with Jacobian \vert{}\tau' - \tau\vert{} = \Vert{}z' - z\Vert{}_2. Thus ds\,d\tau\,d\tau'\,d\theta = \frac{dz\,dz'}{\Vert{}z' - z\Vert{}_2}, and at the corresponding angle u_\theta = \widehat{z' - z}^\perp (up to sign). Hence

Combined with weak convergence f_R \rightharpoonup f, this yields strong convergence f_R \to f in L^2(\mu). \square
Remark on the lower bound a > 0: The proof above only uses the uniform upper bound \Vert{}v_y\Vert{}_2 \le b! The lower bound a > 0 is not needed for f_R \to f in L^2(\mu); it is only needed if you subsequently want f(\theta, s) to stay strictly positive (or bounded away from zero) wherever the base density is positive.
