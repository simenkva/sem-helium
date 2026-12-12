"""High-harmonic generation in helium: the driver for long runs (@sec-phenomena-hhg).

A sin^2 pulse of A(t), Crank-Nicolson with the patch preconditioner of
@sec-laser-schwarz on worker processes, records of the dipole, field and norm,
snapshots of the probability in the (v, w) plane, and checkpoints for restarts.

Usage:
    python scripts/hhg.py run [--config test|small|production] [options]
    python scripts/hhg.py spectrum OUTDIR
    python scripts/hhg.py density OUTDIR [--spacing 0.1] [--radius 10] [--plot]

``run`` writes into OUTDIR (default runs/hhg-CONFIG-GAUGE):
    run.json          parameters, sizes, timings and the records
    checkpoint.npz    the state for a restart (rerun the same command to continue)
    snapshots/        stepNNNNNNN.npz: t, the nodal (v, w) map per J, the population
                      of every J, the v nodes, and the full state (not with --no-states)
``spectrum`` writes OUTDIR/spectrum.json: the harmonic spectrum from the dipole
<z>, as the acceleration omega^4 |d(omega)|^2, and from its velocity form.
``density`` evaluates the densities of every snapshot with a state
(``helium_sem.density``): rho(r1, r2), D(r), the intracule and the (v, w) density
per J, and the probabilities within and beyond --radius; it writes
stepNNNNNNN.density.npz, and with --plot stepNNNNNNN.png.

Records (every --record atomic units of time): t, E(t), A(t), the norm, the
population of every J, <z_r> (gauge invariant), the velocity d<z_r>/dt from the
momentum form, GMRES iterations, and wall time.

On a Slurm node: run with ``exec`` and ``#SBATCH --signal=B:USR1@600``. The run
saves a checkpoint at the signal, and with --requeue asks Slurm to requeue the job,
which then continues from the checkpoint.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from helium_sem import Line  # noqa: E402
from helium_sem.operators import HELIUM  # noqa: E402
from helium_sem.propagation import Absorber, CrankNicolson, LaserProblem, Pulse, kappa  # noqa: E402
from helium_sem.density import densities  # noqa: E402
from helium_sem.solver import Patches  # noqa: E402

AU_TIME_NM = 45.5634  # omega in hartree = AU_TIME_NM / (wavelength in nm)
AU_INTENSITY = 3.50945e16  # W/cm^2 for a peak field of one atomic unit

CONFIGS = {
    # Minutes on a laptop: a check of the whole chain, not of the physics.
    "test": dict(u=(0, 0.5, 2, 5, 10), pu=3, v=(0, 0.3, 1.5, 4, 8, 12, 16, 20, 24, 28, 32),
                 pv=4, absorber_cells=2, J_max=4, K_max=2, cycles=2, dt=0.05),
    # The mesh of @tbl-laser-strong: 48 bohr, three quiver amplitudes at 1e14 W/cm^2.
    "small": dict(u=(0, 0.5, 2, 5, 10), pu=3,
                  v=(0, 0.3, 1.5) + tuple(range(4, 49, 4)), pv=5, absorber_cells=2,
                  J_max=8, K_max=2, cycles=4, dt=0.05),
    # The estimate of @sec-laser-grid: 20 nodes in u, 91 in v and w to 70 bohr,
    # 40 values of J with |K| <= 2, ten cycles; about 1e7 unknowns, 300 GB of patches.
    "production": dict(u=(0, 1, 3, 6, 10), pu=5,
                       v=(0, 0.3, 1.5) + tuple(np.round(np.linspace(4, 70, 11), 10)), pv=7,
                       absorber_cells=2, J_max=40, K_max=2, cycles=10, dt=0.05),
}


def default_workers():
    n = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 2))
    return max(1, n - 1)


def build(cfg, gauge):
    lu = Line(tuple(cfg["u"]), (cfg["pu"],) * (len(cfg["u"]) - 1))
    lv = Line(tuple(cfg["v"]), (cfg["pv"],) * (len(cfg["v"]) - 1))
    start = float(cfg["v"][-1 - cfg["absorber_cells"]])
    return LaserProblem(lu, lv, J_max=cfg["J_max"], K_max=cfg["K_max"], gauge=gauge,
                        absorber=Absorber(start, cfg["eta"]))


def vw_map(block, c, Mc):
    """Probability per (v_i, w_j) node pair, summed over u and K: c-bar (M c), split
    evenly between (i, j) and (j, i). It sums to the norm of the block; where M is
    not diagonal a node can carry a small negative share."""
    n = block.line_v.size
    nu, nvw = block.A.block_shape
    w = (np.conj(c) * Mc).real.reshape(nu, nvw).sum(axis=0)
    out = np.zeros((n, n))
    for S, off in zip(block.symmetrizers, block.channel_offsets):
        i, j = np.triu_indices(n, k=0 if S.shape[1] == n * (n + 1) // 2 else 1)
        vals = w[off : off + i.size] / 2
        np.add.at(out, (i, j), vals)
        np.add.at(out, (j, i), vals)
    return out


def run(args):
    cfg = dict(CONFIGS[args.config])
    for key in ("J_max", "K_max", "cycles", "dt"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    cfg["eta"] = args.eta
    out = Path(args.out or ROOT / "runs" / f"hhg-{args.config}-{args.gauge}")
    (out / "snapshots").mkdir(parents=True, exist_ok=True)
    checkpoint = Path(args.checkpoint) if args.checkpoint else out / "checkpoint.npz"

    omega = AU_TIME_NM / args.wavelength
    E0 = np.sqrt(args.intensity / AU_INTENSITY)
    period = 2 * np.pi / omega
    pulse = Pulse(A0=E0 / omega, omega=omega, T=cfg["cycles"] * period)
    t_end = pulse.T + args.after * period
    dt = cfg["dt"]
    every = max(1, round(args.record / dt))
    snap_every = every * max(1, round(period / args.snapshots / (every * dt)))

    t0 = time.time()
    lp = build(cfg, args.gauge)
    lp.blocks, lp.absorbers, lp.couplings
    meta = dict(config=args.config, mesh=cfg, gauge=args.gauge, wavelength_nm=args.wavelength,
                intensity=args.intensity, omega=omega, E0=E0, A0=pulse.A0, T=pulse.T,
                t_end=t_end, Up=E0**2 / (4 * omega**2), quiver=E0 / omega**2,
                size=lp.size, sizes=[int(p.size) for p in lp.blocks], dt=dt,
                record_every=every, snapshot_every=snap_every, cells=args.cells,
                single=not args.double, workers=args.workers,
                assemble_seconds=time.time() - t0)
    print(f"{lp.size} unknowns, J = 0..{cfg['J_max']}, |K| <= {cfg['K_max']}; "
          f"{t_end:.0f} a.u. in {round(t_end / dt)} steps; assembled in "
          f"{meta['assemble_seconds']:.0f} s", flush=True)

    c0 = None
    if not checkpoint.exists():
        t = time.time()
        c0, E_ground = lp.ground_state(shift=args.shift)
        meta.update(E_ground=float(E_ground), ground_seconds=time.time() - t)
        print(f"ground state {E_ground:.8f} in {meta['ground_seconds']:.0f} s", flush=True)
    elif (out / "run.json").exists():
        meta["E_ground"] = json.loads((out / "run.json").read_text()).get("E_ground")

    t = time.time()
    cn = CrankNicolson(lp, dt, factor=Patches(cells=args.cells, overlap=1, single=not args.double,
                                              workers=args.workers))
    meta.update(factor_seconds=time.time() - t, preconditioner_GB=cn.memory / 1e9)
    print(f"preconditioner {cn.memory / 1e9:.1f} GB in {meta['factor_seconds']:.0f} s", flush=True)

    k, mu = kappa(lp.system), 1 / lp.system.inv_mu_r
    nodes_v = lp.line_v.nodes()
    clock = dict(wall=time.time())

    def snapshot(step, t, c, Mc, pops):
        maps = np.array([vw_map(b, lp.part(c, J), lp.part(Mc, J)) for J, b in enumerate(lp.blocks)])
        data = dict(t=t, maps=maps, populations=np.array(pops), nodes_v=nodes_v)
        if args.states:
            data["c"] = c
        tmp = out / "snapshots" / f"step{step:07d}.tmp.npz"
        np.savez(tmp, **data)
        os.replace(tmp, out / "snapshots" / f"step{step:07d}.npz")

    if c0 is not None:  # the initial state, as the reference for the maps
        Mc = cn.mass(c0)
        snapshot(0, 0.0, c0, Mc, [float(np.vdot(lp.part(c0, J), lp.part(Mc, J)).real)
                                  for J in range(len(lp.blocks))])

    def observe(t, c):
        Mc = cn.mass(c)
        pops = [float(np.vdot(lp.part(c, J), lp.part(Mc, J)).real) for J in range(len(lp.blocks))]
        z, g = cn.dipoles(c)
        A = pulse.A(t)
        velocity = g.imag / mu + (k * A / mu if args.gauge == "velocity" else 0.0)
        its = cn.iterations[-every:]  # the steps since the last record
        now = time.time()
        rec = dict(t=t, E=pulse.E(t), A=A, norm=sum(pops), populations=pops, z=z,
                   velocity=velocity, iterations=float(np.mean(its)) if its else 0.0,
                   seconds_per_step=(now - clock["wall"]) / max(len(its), 1))
        clock["wall"] = now
        step = round(t / dt)
        if step % snap_every == 0 or step == round(t_end / dt):
            snapshot(step, t, c, Mc, pops)
        print(f"t {t:8.2f}  E {rec['E']:+.4f}  norm {rec['norm']:.10f}  z {z:+.4e}  "
              f"its {rec['iterations']:4.1f}  {rec['seconds_per_step']:.2f} s/step", flush=True)
        return rec

    def write(records, status):
        meta.update(status=status, records=records, iterations=dict(
            mean=float(np.mean(cn.iterations)) if cn.iterations else 0.0,
            max=int(max(cn.iterations, default=0))))
        tmp = out / "run.json.tmp"
        tmp.write_text(json.dumps(meta, indent=1, default=lambda o: o.item()))
        os.replace(tmp, out / "run.json")

    try:
        c, records = cn.run(c0, pulse, t_end, observe, every, checkpoint=checkpoint,
                            interval=args.interval)
        write(records, "done")
        print(f"done: norm {records[-1]['norm']:.10f}, mean {np.mean(cn.iterations):.1f} "
              f"iterations per step", flush=True)
    except SystemExit:
        with np.load(checkpoint) as d:
            write(json.loads(str(d["records"])), "stopped")
        if args.requeue and "SLURM_JOB_ID" in os.environ:
            subprocess.run(["scontrol", "requeue", os.environ["SLURM_JOB_ID"]], check=False)
        raise
    finally:
        cn.close()


def spectrum(args):
    """|FT|^2 of the dipole acceleration, from <z> and from the velocity, with a Hann window."""
    out = Path(args.outdir)
    meta = json.loads((out / "run.json").read_text())
    rec = meta["records"]
    t = np.array([r["t"] for r in rec])
    k = kappa(HELIUM)  # the records hold <z_r>; the dipole is kappa z_r
    d = k * np.array([r["z"] for r in rec])
    v = k * np.array([r["velocity"] for r in rec])
    h = t[1] - t[0]
    window = np.hanning(t.size)
    n = 4 * 2 ** int(np.ceil(np.log2(t.size)))
    w = 2 * np.pi * np.fft.rfftfreq(n, h)
    D = np.fft.rfft((d - d.mean()) * window, n) * h
    V = np.fft.rfft(v * window, n) * h
    order = w / meta["omega"]
    keep = order <= args.max_order
    Ip = 0.9037  # helium, hartree
    result = dict(order=order[keep], length=(w**4 * abs(D) ** 2)[keep],
                  velocity=(w**2 * abs(V) ** 2)[keep],
                  cutoff_order=(Ip + 3.17 * meta["Up"]) / meta["omega"])
    (out / "spectrum.json").write_text(json.dumps(
        {key: value.tolist() if isinstance(value, np.ndarray) else value
         for key, value in result.items()}))
    print(f"spectrum to harmonic {args.max_order}; cutoff Ip + 3.17 Up at harmonic "
          f"{result['cutoff_order']:.1f}; written to {out / 'spectrum.json'}")


def density(args):
    """Densities of the snapshots that hold a state; see ``helium_sem.density``."""
    out = Path(args.outdir)
    meta = json.loads((out / "run.json").read_text())
    cfg = dict(meta["mesh"])
    lp = build(cfg, meta["gauge"])
    for path in sorted((out / "snapshots").glob("step???????.npz")):
        target = path.with_suffix(".density.npz")
        if target.exists() and not args.force:
            continue
        with np.load(path) as snap:
            if "c" not in snap.files:
                continue
            c, t, pops = snap["c"], float(snap["t"]), snap["populations"]
        start = time.time()
        d = densities(lp.blocks, c, spacing=args.spacing, radius=args.radius, offsets=lp.offsets)
        np.savez(target, t=t, populations=pops, spacing=args.spacing, radius=args.radius,
                 **{k: (v.astype(np.float32) if k in ("rho12", "vw") else v) for k, v in d.items()})
        inside, single, double = d["regions"].sum(axis=0)
        print(f"{path.name}: t {t:7.2f}  norm {d['norm'].sum():.6f} (populations {pops.sum():.6f})  "
              f"within {args.radius:g}: {inside:.6f}, one beyond: {single:.3e}, "
              f"both beyond: {double:.3e}  [{time.time() - start:.0f} s]", flush=True)
        if args.plot:
            plot_density(d, t, pops, args.radius, path.with_suffix(".png"), meta)


def plot_density(d, t, pops, radius, target, meta):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rho = d["rho12"].sum(axis=0)
    r = d["r"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1.2, 1, 0.8]))
    top = rho.max()
    img = ax[0].pcolormesh(r, r, np.log10(np.maximum(rho.T, top * 1e-12)), shading="auto",
                           cmap="magma", vmin=np.log10(top) - 12, vmax=np.log10(top))
    ax[0].plot([radius, radius, 0], [0, radius, radius], "w--", lw=0.8)
    ax[0].set(xlabel="$r_1$ (bohr)", ylabel="$r_2$ (bohr)", aspect="equal",
              title=r"$\log_{10}\rho(r_1,r_2)$")
    fig.colorbar(img, ax=ax[0])
    ax[1].semilogy(r, np.maximum(d["radial"].sum(axis=0), 1e-16))
    ax[1].set(xlabel="$r$ (bohr)", ylabel="$D(r)$", title="radial density", ylim=(1e-12, None))
    ax[2].semilogy(np.arange(len(pops)), np.maximum(pops, 1e-16), "o-")
    ax[2].set(xlabel="$J$", ylabel="population", title="populations", ylim=(1e-14, 2))
    fig.suptitle(f"t = {t:.1f} a.u. ({t / (2 * np.pi / meta['omega']):.2f} cycles), "
                 f"{meta['intensity']:.1e} W/cm$^2$, {meta['wavelength_nm']:g} nm, {meta['gauge']} gauge")
    fig.tight_layout()
    fig.savefig(target, dpi=110)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="propagate (or continue from the checkpoint)")
    r.add_argument("--config", choices=list(CONFIGS), default="test")
    r.add_argument("--gauge", choices=("velocity", "length"), default="velocity")
    r.add_argument("--wavelength", type=float, default=800.0, help="nm")
    r.add_argument("--intensity", type=float, default=1e14, help="W/cm^2")
    r.add_argument("--cycles", type=int, help="optical cycles of the sin^2 pulse")
    r.add_argument("--after", type=float, default=0.0, help="cycles to propagate after the pulse")
    r.add_argument("--dt", type=float)
    r.add_argument("--J-max", dest="J_max", type=int)
    r.add_argument("--K-max", dest="K_max", type=int)
    r.add_argument("--eta", type=float, default=1.0, help="absorber strength")
    r.add_argument("--shift", type=float, default=-2.95, help="for the ground state")
    r.add_argument("--cells", type=int, default=1, help="cells per patch group")
    r.add_argument("--double", action="store_true", help="patches in double precision")
    r.add_argument("--workers", type=int, default=default_workers())
    r.add_argument("--record", type=float, default=0.5, help="a.u. of time between records")
    r.add_argument("--snapshots", type=float, default=4, help="snapshots per optical cycle")
    r.add_argument("--no-states", dest="states", action="store_false",
                   help="do not save the full state in snapshots (no densities then)")
    r.add_argument("--interval", type=float, default=3600.0, help="seconds between checkpoints")
    r.add_argument("--out", help="output directory")
    r.add_argument("--checkpoint", help="checkpoint file (default OUT/checkpoint.npz)")
    r.add_argument("--requeue", action="store_true", help="scontrol requeue after a signal")
    s = sub.add_parser("spectrum", help="harmonic spectrum of a finished run")
    s.add_argument("outdir")
    s.add_argument("--max-order", type=float, default=60)
    d = sub.add_parser("density", help="densities of the snapshots with a state")
    d.add_argument("outdir")
    d.add_argument("--spacing", type=float, default=0.1, help="lattice spacing (bohr)")
    d.add_argument("--radius", type=float, default=10.0, help="for the region probabilities")
    d.add_argument("--plot", action="store_true", help="also a PNG per snapshot")
    d.add_argument("--force", action="store_true", help="recompute existing densities")
    args = parser.parse_args(argv)
    dict(run=run, spectrum=spectrum, density=density)[args.command](args)


if __name__ == "__main__":
    main()
