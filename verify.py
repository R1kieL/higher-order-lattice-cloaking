"""Real-space checks for the first visible correlation of a displaced lattice."""

from __future__ import annotations

import argparse
from fractions import Fraction
from itertools import product
from math import comb, factorial, pi, sqrt
from pathlib import Path

import numpy as np
import mpmath as mp


def wrapped_density(x, size):
    """Periodize p(x) = sinc(x/2)^2/2 on a ring of even integer length."""
    if size < 2 or size % 2:
        raise ValueError("the ring must contain an even number of unit cells")
    d = (x + size / 2) % size - size / 2
    return 0.5 * (np.sinc(d / 2) / np.sinc(d / size)) ** 2


def tuple_densities(size, phases, separation, order=3):
    """Ordered factorial densities at two centers, integrating out site jitter.

    Each site can supply at most one particle to either group. The coefficient
    of z^j w^k in the product of (1 + a_i*z + b_i*w) therefore counts each
    admissible assignment once before ordering the two groups.
    """
    centers = np.arange(size)[:, None] + phases[None, :]
    left = wrapped_density(centers, size)
    right = wrapped_density(centers - separation, size)
    coeff = np.zeros((order + 1, order + 1, len(phases)))
    coeff[0, 0] = 1
    for a, b in zip(left, right):
        previous = coeff.copy()
        coeff[1:, :] += previous[:-1, :] * a
        coeff[:, 1:] += previous[:, :-1] * b
    orders = np.array([factorial(j) for j in range(order + 1)])
    return coeff * orders[:, None, None] * orders[None, :, None]


def cardinal_spline(n, x):
    """Density of a sum of n independent uniforms on [-1/2,1/2]."""
    z = Fraction(x) + Fraction(n, 2)
    return sum((-1) ** j * comb(n, j) * max(z - j, 0) ** (n - 1)
               for j in range(n + 1)) / factorial(n - 1)


def rational_checks():
    # p^m in real space transforms to an m-fold triangular convolution.
    power2_dc = cardinal_spline(4, 0) / 2
    power3_dc = cardinal_spline(6, 0) / 4
    power3_first = cardinal_spline(6, 2) / 4
    mean3 = 1 - 3 * power2_dc + 2 * power3_dc
    mode3 = 2 * power3_first
    assert (power2_dc, power3_dc) == (Fraction(1, 3), Fraction(11, 80))
    assert (mean3, mode3) == (Fraction(11, 40), Fraction(1, 240))
    assert 2 * mode3**2 == Fraction(1, 28800)
    print("Exact sixth-order cosine amplitude =", 2 * mode3**2)


def high_order_check():
    # Integrate the original real-space density, before raising the Fourier
    # coefficient to the second power. Double precision loses digits here.
    with mp.workdps(55):
        step, cutoff = mp.mpf("0.25"), 128
        def integrand(x):
            p = mp.sinc(x / 2) ** 2 / (2 * mp.pi)
            return p**7 * mp.cos(2 * mp.pi * x)
        integral = step * (integrand(0) + 2 * mp.fsum(
            integrand(i * step) for i in range(1, int(cutoff / step) + 1)))
        expected = (7 - 2 * mp.pi) ** 13 / ((2 * mp.pi) ** 6 * factorial(13))
        # The infinite trapezoidal rule is exact by Poisson summation:
        # 2*pi/step is larger than the integrand's bandwidth 7+2*pi.
        omitted = 2 * (2 / mp.pi) ** 7 / (13 * mp.mpf(cutoff) ** 13)
        assert abs(integral - expected) < omitted
        strength = 2 * (factorial(6) * integral) ** 2
        print("Fourteen-point diagonal cosine amplitude =", mp.nstr(strength, 12))


def modulated_density_check():
    x = np.linspace(-512, 512, 32769)
    p = np.sinc(x / (2 * pi)) ** 2 / (2 * pi)
    for eta in (0.2, 0.5, 1.0):
        tilted = p * (1 + eta * np.cos(pi * x))
        pair_mode = -np.trapezoid(tilted**2 * np.cos(2 * pi * x), x)
        assert abs(pair_mode + eta**2 / (12 * pi)) < 1e-8
    print("Sideband perturbation: fourth-order amplitude scales as eta^4")


def benchmark_uniform_cell():
    # Two points a distance h<1 apart can occur only if a cell boundary
    # separates them. The two allowed sets of phases are arcs of length h.
    h = 0.3
    phases = (np.arange(10000) + 0.5) / 10000
    seam = (phases < h).astype(float)
    for separation in (4.0, 4.1, 4.3, 4.5, 4.8):
        shifted = ((phases - separation) % 1 < h).astype(float)
        shift = separation % 1
        overlap = max(h - shift, 0) + max(h - (1 - shift), 0)
        assert abs(np.mean(seam * shifted) - overlap) < 2e-12
    print("Uniform-cell fourth-order benchmark passed")


def reciprocal_checks():
    # Use the actual direct bases, not the analytical shortest-vector ratio.
    a = sqrt(2 / sqrt(3))
    bases = [np.eye(2), np.array([[a, a / 2], [0, a * sqrt(3) / 2]])]
    indices = np.array([i for i in product(range(-3, 4), repeat=2) if any(i)])
    bandwidth = 0.35 * 2 * pi
    orders = []
    for basis in bases:
        assert abs(np.linalg.det(basis) - 1) < 1e-14
        reciprocal = 2 * pi * np.linalg.inv(basis).T
        shortest = np.min(np.linalg.norm(indices @ reciprocal.T, axis=1))
        orders.append(2 * (int(np.floor(shortest / bandwidth)) + 1))
    assert orders == [6, 8]
    # At the parent paper's bandwidth B=1 the seventh local harmonic can
    # occur. At equal momenta its single-site multiplier is strictly positive.
    assert 6 < 2 * pi < 7
    print("Square / triangular first orders =", orders,
          "| unit-bandwidth chain first order = 14")


def triangular_cost_check():
    """Frame lower bound, external eigenvalue enclosure, independent polynomial trial."""
    angles = np.arange(3)*pi/3
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    np.testing.assert_allclose(normals.T @ normals, 1.5 * np.eye(2), atol=1e-14)
    plane_spacing = sqrt(3)/2
    lower = 2 * (plane_spacing/2)**2
    isotropic = float(3*mp.besseljzero(0, 1)**2/(4*mp.pi**2))
    hex_upper = sqrt(3)*(5.917418 + 3.53e-7)/(8*pi)
    assert abs(lower - 3/8) < 1e-14 and hex_upper < 0.4078055

    # Six sectors cancel from the quotient. Use v=sqrt(3)*y on one sector
    # and v=x*t to integrate a polynomial on a rectangle. Twelve Gauss nodes
    # integrate the numerator and denominator polynomials exactly before rounding.
    nodes, weights = np.polynomial.legendre.leggauss(12)
    x = (nodes[:, None]+1)/2
    v = x*nodes[None, :]
    area = (weights[:, None]/2)*weights[None, :]*x
    a, b, c = 1-x*x, 1-(x+v)**2/4, 1-(x-v)**2/4
    grad_x = -2*x*b*c - a*(x+v)*c/2 - a*b*(x-v)/2
    grad_v = -a*(x+v)*c/2 + a*b*(x-v)/2
    energy = np.sum(area*(grad_x**2 + 3*grad_v**2))
    mass = np.sum(area*(a*b*c)**2)
    assert abs(energy-24641/18900) < 1e-13 and abs(mass-3167/13230) < 1e-13
    trial = 3*energy/(4*pi**2*mass)
    assert lower < hex_upper < trial < isotropic
    print(f"Triangular cost: lower={lower:.6f}, hex certified upper={hex_upper:.9f} (rounded),"
          f" polynomial trial={trial:.8f}, isotropic optimum={isotropic:.8f}")


def triangular_endpoint_check():
    # At a hypothesized saturated endpoint the four nearest lifts have these
    # mass, mean and cross-moment coefficients through first order in (h1,h2).
    def four_lifts(k1, k2, h1, h2):
        d1, d2 = h1, h1+h2
        total = 0
        for i, j in product((-1, 1), repeat=2):
            mass = (1-2*i*d1-2*j*d2+i*j*(mp.mpf("0.5")+4*d1*d2))/4
            z1 = d1 + mp.mpf(i)/2
            z2 = d2 + mp.mpf(j)/2 - z1
            total += mass * mp.exp(mp.j*(k1*z1+k2*z2))
        return total
    with mp.workdps(45):
        t = mp.mpf("0.2")
        w = t*mp.cos(t/2)-2*mp.sin(t/2)+t*(3+mp.cos(t))/4-mp.sin(t)
        for k1, k2 in ((t, 0), (0, t)):
            def both(h1, h2):
                return four_lifts(k1, k2, h1, h2) + four_lifts(k2, k1, h2, h1)
            gradient = (mp.diff(lambda h: both(h, 0), 0)/mp.j,
                        mp.diff(lambda h: both(0, h), 0)/mp.j)
            target = (w, 0) if k1 else (0, w)
            assert all(abs(a-b) < mp.mpf("1e-37") for a,b in zip(gradient, target))
        assert abs(w/t**3 + mp.mpf(1)/24) < mp.mpf(".0003")
    print("Lower-endpoint test: the two forced gradients point in different directions")


def torus_correlations(spacing):
    """Noncoincident tuple densities on a common 12-by-12 square torus."""
    size = 12
    dx, dy = spacing
    sites = np.array(list(product(np.arange(0, size, dx), np.arange(0, size, dy))))
    mesh = np.arange(12) / 12
    phases = np.array(list(product(mesh * dx, mesh * dy)))
    probes = np.array([[0, 0], [.12, .05], [-.25, .03],
                       [.08, -.15], [-.06, .18], [.21, .09]])
    order = len(probes)
    coeff = np.zeros((1 << order, len(phases)))
    coeff[0] = 1
    masks = np.arange(1 << order)
    available = [masks[(masks & (1 << j)) == 0] for j in range(order)]
    for site in sites:
        d = (probes[:, None, :] - phases - site + size / 2) % size - size / 2
        # A normalized Fejer kernel in each direction, with nonzero Fourier
        # modes -2,-1,0,1,2. Both parents share exactly this displacement law.
        kernel = (3 / size) * (np.sinc(3 * d / size) / np.sinc(d / size)) ** 2
        weights = np.prod(kernel, axis=-1)
        previous = coeff.copy()
        for j, unused in enumerate(available):
            coeff[unused | (1 << j)] += previous[unused] * weights[j]
    return np.array([np.mean(coeff[(1 << j) - 1]) for j in range(1, order + 1)])


def torus_check():
    square = torus_correlations((1, 1))
    rectangle = torus_correlations((2, 0.5))
    differences = np.abs(square - rectangle)
    assert np.max(differences[:5]) < 1e-13
    assert differences[5] > 1e-10
    print(f"Common torus: max difference through order five={max(differences[:5]):.3e},"
          f" order-six difference={differences[5]:.6e}")


def displacement_cost_check():
    # In units y=x/(pi/B), the squared inverse transform of the cosine
    # amplitude has this normalized density. Test its variance in real space.
    cutoff = 400
    y = np.linspace(-cutoff, cutoff, 160001)
    density = 0.25 * (np.sinc((y + 1) / 2) + np.sinc((y - 1) / 2)) ** 2
    mass = np.trapezoid(density, y)
    second = np.trapezoid(y**2 * density, y)
    tail_bound = 8 / (pi**2 * cutoff * (1 - cutoff**-2) ** 2)
    assert abs(1 - mass) < 1e-8
    assert 0 < 1 - second < tail_bound
    print(f"Cosine-amplitude construction: truncated variance={second:.9f}"
          f", omitted second moment below {tail_bound:.6f}")
    # The cost lower bound uses the conditional variance on a circle of
    # circumference 2 in these units. Recompute it from the actual density.
    residues = np.linspace(-1, 1, 17)
    lifts = residues + 2 * np.arange(-8192, 8193)[:, None]
    weights = 0.25 * (np.sinc((lifts + 1) / 2) + np.sinc((lifts - 1) / 2)) ** 2
    masses = weights.sum(axis=0)
    conditional_second = (weights * lifts**2).sum(axis=0) / masses
    assert np.max(np.abs(2 * masses - 1)) < 2e-12
    assert np.max(np.abs(conditional_second - 1)) < 6e-5
    assert abs(conditional_second[-1] - 1) < 1e-11
    print("Wrapped second moment agrees with the extremal cost at every tested residue")


def ring_checks():
    phases = np.arange(16) / 16
    errors = []
    for size in (64, 128, 256, 512, 1024):
        dens = tuple_densities(size, phases, 0, order=3)
        wave = np.cos(2 * pi * phases)
        assert np.max(np.abs(dens[1, 0] - 1)) < 2e-13
        assert np.ptp(dens[2, 0]) < 2e-13
        amplitude = 2 * np.mean(dens[3, 0] * wave)
        prediction = 11 / 40 + wave / 120
        errors.append(np.max(np.abs(dens[3, 0] - prediction)))
        print(f"L={size:4d}  mean triple={np.mean(dens[3, 0]):.10f}"
              f"  cosine amplitude={amplitude:.10f}")
    assert all(x > 3.9 * y for x, y in zip(errors, errors[1:]))
    assert errors[-1] < 4e-6

    # The two groups are drawn from the same process, with a single common
    # phase. The recursion excludes all shared-site assignments across groups.
    errors = []
    for size in (256, 512, 1024, 2048, 4096, 8192):
        contrasts = []
        for offset in (0.0, 0.5):
            values = tuple_densities(size, phases, size / 4 + offset)
            connected = (np.mean(values[3, 3])
                         - np.mean(values[3, 0]) * np.mean(values[0, 3]))
            contrasts.append(connected)
        error = max(abs(contrasts[0] - 1 / 28800),
                    abs(contrasts[1] + 1 / 28800))
        errors.append(error)
        print(f"L={size:4d}  C33(integer)={contrasts[0]:+.10e}"
              f"  C33(half-integer)={contrasts[1]:+.10e}")
    assert all(x > 3.8 * y for x, y in zip(errors, errors[1:]))
    assert errors[-1] < 0.004 / 28800


def make_figure(destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    phases = np.arange(16) / 16
    size = 8192
    left = tuple_densities(size, phases, 0)
    offsets = np.linspace(0, 2, 25)
    fourth, sixth = [], []
    for offset in offsets:
        values = tuple_densities(size, phases, size / 4 + offset)
        for degree, result in ((2, fourth), (3, sixth)):
            baseline = np.mean(values[degree, 0]) * np.mean(values[0, degree])
            result.append(28800 * (np.mean(values[degree, degree]) - baseline))

    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.7), layout="constrained")
    blue, orange, gray = "#145B77", "#A4441F", "#505862"
    u = np.linspace(0, 1, 250)
    axes[0].plot(u, np.cos(2*pi*u) * (100 / 33), color=blue, lw=1.5)
    for degree, label, marker, color in ((2, "two points", "s", gray),
                                          (3, "three points", "o", blue)):
        data = left[degree, 0]
        axes[0].plot(phases, 100 * (data / np.mean(data) - 1), marker,
                     ms=3.1, color=color, label=label)
    axes[0].axhline(0, color=gray, lw=0.65, zorder=0)
    axes[0].set(xlabel="Lattice phase $u/a$", ylabel="Modulation about mean (%)",
                xticks=[0, .25, .5, .75, 1], xlim=(-.02, 1.02),
                ylim=(-4.4, 4.4), yticks=[-4, -2, 0, 2, 4])
    axes[0].set_title("(a)  One local group", loc="left", fontsize=10)
    fine = np.linspace(0, 2, 300)
    axes[1].plot(fine, np.cos(2*pi*fine), color=orange, lw=1.5)
    axes[1].axhline(0, color=gray, lw=0.65)
    axes[1].plot(offsets, fourth, "s", color=gray, ms=3, label="four points")
    axes[1].plot(offsets, sixth, "o", color=orange, ms=3, label="six points")
    axes[1].set(xlabel="Separation $R/a-2048$", ylabel=r"$28800\,C_{j,j}(R)$",
                xticks=[0, .5, 1, 1.5, 2], yticks=[-1, -.5, 0, .5, 1],
                ylim=(-1.22, 1.22), xlim=(-.04, 2.04))
    axes[1].set_title("(b)  Two distant groups", loc="left", fontsize=10)
    for ax in axes:
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.24), frameon=False,
                  ncol=2, handlelength=1, columnspacing=1.3, fontsize=8)
        ax.tick_params(labelsize=8, length=3)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("Wrote", destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", action="store_true", help="regenerate the paper figure")
    args = parser.parse_args()
    rational_checks()
    high_order_check()
    modulated_density_check()
    benchmark_uniform_cell()
    reciprocal_checks()
    triangular_cost_check()
    triangular_endpoint_check()
    torus_check()
    displacement_cost_check()
    ring_checks()
    if args.figure:
        make_figure(Path(__file__).resolve().parent / "figures" / "six_point_signal.pdf")
    print("All checks passed.")
