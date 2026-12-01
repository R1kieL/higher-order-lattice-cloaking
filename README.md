# The first correlation that reveals a randomly displaced lattice

Independent random displacements can erase every ordinary Bragg peak. How many particles must a correlation measurement then involve to reveal the lattice? Here a lattice signal is a periodic dependence on the separation between two groups of particles that persists as the groups move arbitrarily far apart.

**The first visible order is exactly $2m$.** Let $A$ be the set of wave vectors where the displacement characteristic function is nonzero. Then $m$ is the smallest number of vectors from $A$ that sum to a nonzero reciprocal lattice vector. At lower orders, the full factorial moment measures depend on the parent lattice only through its density. The proof constructs local measurement windows that detect the first surviving harmonic.

[Read the manuscript (PDF)](output/pdf/lattice_cloaking.pdf) · [LaTeX source](paper/lattice_cloaking.tex) · [Numerical verification](verify.py) · [Six-point correlation figure](figures/six_point_signal.pdf)

## Model and examples

Each site of a full-rank Bravais lattice carries one particle. Its displacement is independent of all other displacements and has the same probability density. A uniform shift of the lattice origin makes the point process stationary. Its orientation is fixed. Ordinary diffraction probes two-point correlations.

| Parent lattice and displacement law | First observation | What the measurement sees |
|---|---|---|
| Unit chain, uniform displacement within one cell | Four points | Two distant particle pairs share the same lattice origin. |
| Unit chain, triangular characteristic function with cutoff $\pi$ | Six points | The covariance of two local triplet densities has a persistent cosine of amplitude $1/28800$ in the manuscript's normalization. |
| Unit chain, triangular characteristic function with cutoff $1$ | Fourteen points | Seven active wave numbers are needed to reach $2\pi$. |
| Equal-density square and triangular lattices with the same radial displacement law | Six points distinguish the parents | With cutoff $0.35$ times the square lattice's shortest reciprocal length, the two processes have identical correlations through order five. The square parent first appears at order six and the triangular parent at order eight. |

Klatt, Kim and Torquato exhibited the uniform-cell four-point signal and gave the unit-bandwidth triangular characteristic function as an example of two-point cloaking. The manuscript determines the minimum visible order for general displacement laws, when the full low-order correlations of different lattices agree, and the displacement required to hide them. [Klatt, Kim and Torquato, Section III and Appendix D](https://arxiv.org/pdf/2001.08161)

## How much displacement is needed?

For a chain of spacing $a$, the smallest displacement standard deviation that erases ordinary Bragg peaks is $a/\sqrt{12}$. For any integer $s\ge2$, hiding all persistent periodic signals through order $2s+1$ costs at least $sa/2$ in standard deviation. A probability density attains each minimum. A finite-variance model that first appears at order fourteen therefore requires at least three lattice spacings of displacement standard deviation.

On a triangular lattice, let $a$ be the nearest-neighbor spacing and divide the mean squared centered displacement by $s^2a^2$. For $s\ge2$, the minimum within the isotropic class is $0.4394694\ldots$. Allowing invertible linear transformations of isotropic laws gives the same minimum. A sixfold-symmetric construction from the lowest Dirichlet mode of a reciprocal hexagon attains approximately $0.40780543$, about 7.2% lower.

For general displacement densities, projection onto the three shortest reciprocal axes gives $C_s\ge3/8$, and the hexagon construction gives $C_s<0.4078055$. The exact unrestricted minimum $C_s$ remains open. The lower inequality is strict for $s=2$ and for every even $s$. The manuscript also characterizes the limiting optimization problem as $s$ tends to infinity. The decimal upper bound uses a certified interval for the regular hexagon's first eigenvalue. [Dahne, Gómez-Serrano and Pech-Alberich, Section 3](https://arxiv.org/html/2601.16285v1#S3)

## Reproduce the results

From the repository root, using Python 3.12 in a virtual environment, run

~~~sh
python -m pip install -r requirements.txt
python verify.py
~~~

The checks include the four-point uniform-cell benchmark, exact site-assignment counts on finite rings, a comparison of two parent lattices on a common two-dimensional torus, a 55-digit position-space integral for the fourteen-point amplitude, and tests of the displacement bounds. A successful run ends with `All checks passed.`

The PDF and its vector figure are included. To regenerate both with Python and Tectonic, run

~~~sh
python verify.py --figure
tectonic --outdir output/pdf paper/lattice_cloaking.tex
~~~

This is an AI-assisted working manuscript. The derivations, manuscript and verification code were developed with OpenAI Codex. The analytical and numerical checks are internal. The work has yet to undergo external peer review.
