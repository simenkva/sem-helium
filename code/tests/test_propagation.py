"""Checks of the Crank-Nicolson propagation (helium_sem.propagation, @sec-laser)."""

import numpy as np
import pytest

from helium_sem import Line
from helium_sem.body import BodyProblem, _mul, dipole_form
from helium_sem.operators import distance_polynomials, weight_and_potential
from helium_sem.propagation import Absorber, CrankNicolson, LaserProblem, Pulse, kappa
from helium_sem.solver import AdditiveSchwarz, BlockLU, Patches, fgmres, vw_patches


def tiny():
    return (Line((0, 0.2, 1, 3, 8), (3,) * 4),
            Line((0, 0.04, 0.2, 1, 3, 7, 14, 25), (3,) * 7))


def test_block_lu_complex_shift():
    lu, lv = tiny()
    problem = BodyProblem(lu, lv, J=2)
    a, b = 0.025j, 1.0
    rng = np.random.default_rng(0)
    rhs = rng.normal(size=problem.size) + 1j * rng.normal(size=problem.size)
    x = BlockLU(problem, a, b).solve(rhs)
    residual = a * (problem.A @ x) + b * (problem.M @ x) - rhs
    assert np.linalg.norm(residual) < 1e-8 * np.linalg.norm(rhs)


def test_field_free_step_is_the_cayley_transform():
    """Without field an eigenstate only acquires (1 - i dt E/2) / (1 + i dt E/2)."""
    lu, lv = tiny()
    lp = LaserProblem(lu, lv, J_max=1)
    c0, E = lp.ground_state(shift=-2.95)
    dt = 0.1
    c1 = CrankNicolson(lp, dt).step(c0, 0.0, Pulse(0.0, 1.0, 1.0))
    phase = (1 - 0.5j * dt * E) / (1 + 0.5j * dt * E)
    assert np.linalg.norm(c1 - phase * c0) < 1e-9 * np.linalg.norm(c0)


@pytest.mark.parametrize("gauge", ["length", "velocity"])
def test_weak_pulse_against_first_order(gauge):
    """A weak pulse near 1 1S -> 2 1P: population of 2 1P from first-order theory,
    with the same discrete states and the matrix element of the same gauge."""
    lu, lv = tiny()
    lp = LaserProblem(lu, lv, J_max=1, gauge=gauge)
    c0, E0 = lp.ground_state(shift=-2.95)
    EP, VP = lp.eigenstates(1, k=1, shift=-2.2)
    omega = EP[0] - E0
    pulse = Pulse(A0=1e-3 / omega, omega=omega, T=12.0)
    c, _ = CrankNicolson(lp, 0.04).run(c0, pulse, pulse.T)
    assert np.vdot(c, lp.M(c)).real == pytest.approx(1, abs=1e-9)
    population = abs(np.vdot(VP[:, 0], lp.M(c))) ** 2
    K = dipole_form(lp.blocks[1], lp.blocks[0], gauge)
    X = VP[lp.offsets[1]:, 0].real @ (K @ c0[: lp.offsets[1]].real)
    if gauge == "velocity":
        X *= -lp.system.inv_mu_r / omega  # <f|r|i> = -<f|grad_r|i> / (mu_r dE)
    first_order = kappa(lp.system) ** 2 * X**2 / 3 * abs(pulse.spectrum(omega)) ** 2
    assert population == pytest.approx(first_order, rel=2e-2)


@pytest.mark.parametrize("J", [0, 2])
def test_absorber_is_integrated_exactly(J):
    """With q0 = 0 the profile is a polynomial everywhere: g(v) + g(w) = r12 / L for
    n = 1, and g = 1 for n = 0, so Gamma reduces to known scalar forms."""
    lu, lv = tiny()
    p = BodyProblem(lu, lv, J=J)
    W = weight_and_potential(2)[0]
    r12 = distance_polynomials()[0]
    G = p.absorber(0.0, power=1).toarray()
    ref = p.scalar_form(_mul(W, r12) / lv.cutoff).toarray()
    assert abs(G - ref).max() < 1e-13 * abs(ref).max()
    G = p.absorber(0.0, power=0, start_u=0.0).toarray()
    M = p.M.toarray()
    assert abs(G - 3 * M).max() < 1e-13 * abs(M).max()


def test_absorber_is_positive_and_starts_on_a_boundary():
    lu, lv = tiny()
    p = BodyProblem(lu, lv, J=1)
    G = p.absorber(7.0, power=2, start_u=3.0).toarray()
    assert abs(G - G.T).max() < 1e-14 * abs(G).max()
    assert np.linalg.eigvalsh(G).min() > -1e-12 * abs(G).max()
    with pytest.raises(ValueError):
        p.absorber(8.0)


@pytest.mark.parametrize("gauge", ["length", "velocity"])
def test_absorbed_norm_balance(gauge):
    """|c(t+dt)|^2 - |c(t)|^2 = -2 dt eta cbar^H Gamma cbar for every step, with
    and without field (@eq-cap-norm); the ground state hardly feels Gamma."""
    lu, lv = tiny()
    lp = LaserProblem(lu, lv, J_max=1, gauge=gauge, absorber=Absorber(7.0, 0.5))
    c, _ = lp.ground_state(shift=-2.95)
    assert np.vdot(c, lp.Gamma(c)).real < 1e-7
    dt = 0.1
    cn = CrankNicolson(lp, dt, tol=1e-13)
    pulse = Pulse(A0=0.3 / 1.2, omega=1.2, T=3.0)
    n = lp.norm2(c)
    for i in range(40):
        c1 = cn.step(c, i * dt, pulse)
        cbar = (c + c1) / 2
        n1 = lp.norm2(c1)
        assert n1 - n == pytest.approx(-2 * dt * 0.5 * np.vdot(cbar, lp.Gamma(cbar)).real,
                                       abs=1e-12)
        c, n = c1, n1
    assert n < 1


@pytest.mark.parametrize("J, exchange", [(0, 1), (1, 1), (2, -1)])
def test_patch_cores_partition_the_vw_functions(J, exchange):
    lu, lv = tiny()
    problem = BodyProblem(lu, lv, exchange=exchange, J=J)
    n = problem.A.block_shape[1]
    count = np.zeros(n, int)
    for core, ext in vw_patches(problem, cells=2, overlap=1):
        count[core] += 1
        assert np.isin(core, ext).all()
    assert (count == 1).all()


def test_one_patch_is_the_block_lu():
    lu, lv = tiny()
    problem = BodyProblem(lu, lv, J=1)
    args = (problem, 0.05j, 1.0)
    rhs = np.random.default_rng(1).normal(size=problem.size) + 0j
    whole = AdditiveSchwarz(*args, cells=lv.n_cells, overlap=0)
    assert len(whole.parts) == 1
    assert np.allclose(whole.solve(rhs), BlockLU(*args).solve(rhs), rtol=0, atol=1e-10)


def test_schwarz_propagation_agrees_with_block_lu():
    """The preconditioner changes the GMRES iterations, not the step."""
    lu, lv = tiny()
    lp = LaserProblem(lu, lv, J_max=1, absorber=Absorber(7.0, 0.5))
    c0, _ = lp.ground_state(shift=-2.95)
    pulse = Pulse(A0=0.3 / 1.2, omega=1.2, T=3.0)
    exact = CrankNicolson(lp, 0.1, tol=1e-12)
    patches = CrankNicolson(lp, 0.1, tol=1e-12,
                            factor=lambda *a: AdditiveSchwarz(*a, cells=2, overlap=1))
    single = CrankNicolson(lp, 0.1, tol=1e-12,
                           factor=lambda *a: AdditiveSchwarz(*a, cells=2, single=True))
    a, _ = exact.run(c0, pulse, 4.0)
    b, _ = patches.run(c0, pulse, 4.0)
    c, _ = single.run(c0, pulse, 4.0)
    assert np.sqrt(lp.norm2(a - b)) < 1e-10  # the M norm, in which |c| = 1
    assert np.sqrt(lp.norm2(a - c)) < 1e-10  # single-precision factors, same step
    assert max(patches.iterations) < 30
    assert single.iterations == patches.iterations


def test_single_precision_block_lu():
    """Half the memory; a solve accurate to single precision."""
    p = BodyProblem(*tiny(), J=1)
    double, single = BlockLU(p, 0.05j, 1.0), BlockLU(p, 0.05j, 1.0, single=True)
    b = np.random.default_rng(0).standard_normal(p.size) + 0j
    x, y = double.solve(b), single.solve(b)
    assert single.memory < 0.51 * double.memory
    assert 1e-12 < np.linalg.norm(x - y) / np.linalg.norm(x) < 1e-5


def test_fgmres_with_an_inexact_preconditioner():
    """The answer is as accurate as tol, not as the preconditioner."""
    rng = np.random.default_rng(1)
    n = 300
    S = np.eye(n) + 0.3 * rng.standard_normal((n, n)) / np.sqrt(n) + 0.2j * np.diag(rng.random(n))
    P = np.linalg.inv(S + 0.05 * rng.standard_normal((n, n)) / np.sqrt(n)).astype(np.complex64)
    b = rng.standard_normal(n) + 0j
    x, steps = fgmres(lambda x: S @ x, lambda r: (P @ r.astype(np.complex64)).astype(complex),
                      b, tol=1e-13, restart=10)
    assert np.linalg.norm(S @ x - b) <= 1e-13 * np.linalg.norm(b)
    assert steps < 40


def test_threads_give_the_same_products():
    """The products of the problem on threads: the same numbers as on one thread."""
    lu, lv = tiny()
    serial = LaserProblem(lu, lv, J_max=2, absorber=Absorber(7.0, 0.5))
    threaded = LaserProblem(lu, lv, J_max=2, absorber=Absorber(7.0, 0.5), threads=4)
    c = np.random.default_rng(2).standard_normal(serial.size) + 0j
    for name in ("M", "H0", "interaction"):
        assert np.allclose(getattr(serial, name)(c), getattr(threaded, name)(c), rtol=0, atol=1e-13)


def test_checkpoint_resume_and_signal(tmp_path):
    """Interrupted, resumed or extended: the same state and records as one run."""
    import os
    import signal

    lu, lv = tiny()
    lp = LaserProblem(lu, lv, J_max=1, absorber=Absorber(7.0, 0.5))
    c0, _ = lp.ground_state(shift=-2.95)
    pulse = Pulse(A0=0.3 / 1.2, omega=1.2, T=3.0)

    def observe(t, c):
        return dict(t=t, norm=lp.norm2(c))

    full, rec = CrankNicolson(lp, 0.1).run(c0, pulse, 4.0, observe, 5)
    # Extended: first to t = 2, then on to t = 4 from the checkpoint.
    path = tmp_path / "run.npz"
    CrankNicolson(lp, 0.1).run(c0, pulse, 2.0, observe, 5, checkpoint=path)
    later, rec2 = CrankNicolson(lp, 0.1).run(c0, pulse, 4.0, observe, 5, checkpoint=path)
    assert np.array_equal(full, later) and rec == rec2
    # Stopped by a signal, as Slurm does before the time limit, then resumed.
    path = tmp_path / "signal.npz"

    def kill_at_2(t, c):
        if abs(t - 2.0) < 1e-9:
            os.kill(os.getpid(), signal.SIGUSR1)
        return observe(t, c)

    with pytest.raises(SystemExit):
        CrankNicolson(lp, 0.1).run(c0, pulse, 4.0, kill_at_2, 5, checkpoint=path)
    cn = CrankNicolson(lp, 0.1)
    resumed, rec3 = cn.run(c0, pulse, 4.0, observe, 5, checkpoint=path)
    assert np.array_equal(full, resumed) and rec == rec3
    assert len(cn.iterations) == 40
    with pytest.raises(ValueError):
        CrankNicolson(lp, 0.05).run(c0, pulse, 4.0, checkpoint=path)


def test_patch_workers_agree_with_one_process():
    """Patches spread over worker processes: the same preconditioner and step."""
    lu, lv = tiny()
    lp = LaserProblem(lu, lv, J_max=2, absorber=Absorber(7.0, 0.5))
    c0, _ = lp.ground_state(shift=-2.95)
    pulse = Pulse(A0=0.3 / 1.2, omega=1.2, T=3.0)
    one = CrankNicolson(lp, 0.1, factor=Patches(cells=1, single=True))
    three = CrankNicolson(lp, 0.1, factor=Patches(cells=1, single=True, workers=3))
    try:
        r = np.random.default_rng(3).standard_normal(lp.size) + 0j
        x, y = one._precondition(r), three._precondition(r)
        assert np.linalg.norm(x - y) < 1e-5 * np.linalg.norm(x)  # single precision
        assert abs(one.memory - three.memory) == 0
        a, _ = one.run(c0, pulse, 2.0)
        b, _ = three.run(c0, pulse, 2.0)
        assert np.sqrt(lp.norm2(a - b)) < 1e-10
        assert one.iterations == three.iterations
    finally:
        three.close()


@pytest.mark.parametrize("gauge", ["length", "velocity"])
def test_worker_products_are_the_step_matrix(gauge):
    """The products of the workers: the step matrix and right-hand side, in a field."""
    lu, lv = tiny()
    lp = LaserProblem(lu, lv, J_max=2, gauge=gauge, absorber=Absorber(7.0, 0.5))
    serial = CrankNicolson(lp, 0.1, factor=Patches(cells=1))
    workers = CrankNicolson(lp, 0.1, factor=Patches(cells=1, workers=3))
    try:
        x = np.random.default_rng(4).standard_normal((2, lp.size)).T @ [1, 1j]
        for E, A in ((0.0, 0.0), (0.07, 0.4)):
            for f, g in zip(serial.operators(E, A), workers.operators(E, A)):
                y = f(x)
                assert np.linalg.norm(g(x) - y) < 1e-13 * np.linalg.norm(y)
        assert np.allclose(serial.mass(x), workers.mass(x), rtol=0, atol=1e-13 * np.abs(x).max())
        z1, g1 = serial.dipoles(x)
        z2, g2 = workers.dipoles(x)
        assert abs(z1 - z2) < 1e-12 * abs(z1) and abs(g1 - g2) < 1e-12 * abs(g1)
        assert abs(g1.real) < 1e-12 * abs(g1)  # G is antisymmetric
    finally:
        workers.close()
