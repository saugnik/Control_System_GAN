"""
Run the full experimental pipeline and write results.tex.

    python run_experiments.py            # full run, every seed
    python run_experiments.py --quick    # reduced scale, for checking wiring

Everything the manuscript reports through \\Rv{} is produced here. A key that
this script does not write stays a red TBD in the compiled paper, so a partial
run degrades honestly instead of silently leaving a stale number in place.
"""

import argparse
import platform
import sys
import time

import numpy as np
import torch

from experiments import config as cfg
from experiments import baselines as bl
from experiments import closedloop as cl
from experiments import correct as cor
from experiments import data as dat
from experiments import detect as det
from experiments import figures as figs
from experiments import gan
from experiments import plant
from experiments.resultstex import Results

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


SCALE = None


# ─── Dataset assembly ────────────────────────────────────────────────────────
def build_fault_windows(K, episode_seeds, fault_name, severity=None,
                        max_windows=None, scale=None):
    """Windows drawn strictly from the post-onset portion of faulty episodes,
    plus the healthy twin of each window for correction scoring.

    Windows entirely before the onset are excluded rather than labelled healthy,
    so a window labelled faulty always contains the fault.
    """
    faulty, healthy = [], []
    scale = scale if scale is not None else SCALE

    for seed in episode_seeds:
        f = dat.simulate_episode(seed, K, fault_name, severity=severity, scale=scale)
        h = dat.simulate_episode(seed, K, "healthy")
        t_f = f["t_f"]

        for start in range(t_f, len(f["record"]) - cfg.SEQ_LEN + 1, cfg.STRIDE):
            faulty.append(f["record"][start:start + cfg.SEQ_LEN])
            healthy.append(h["record"][start:start + cfg.SEQ_LEN])

    if not faulty:
        empty = np.empty((0, cfg.SEQ_LEN, cfg.N_FEATURES))
        return empty, empty

    faulty = np.stack(faulty)
    healthy = np.stack(healthy)

    if max_windows and len(faulty) > max_windows:
        idx = np.random.default_rng(0).choice(len(faulty), max_windows, replace=False)
        faulty, healthy = faulty[idx], healthy[idx]

    return faulty, healthy


def subsample(arr, n, seed=0):
    if n and len(arr) > n:
        idx = np.random.default_rng(seed).choice(len(arr), n, replace=False)
        return arr[idx]
    return arr


# ─── Main ────────────────────────────────────────────────────────────────────
def main(quick=False):
    global SCALE
    t_start = time.time()
    R = Results()

    seeds = [cfg.SEEDS[0]] if quick else cfg.SEEDS
    n_episodes = 120 if quick else cfg.N_EPISODES
    epochs = 3 if quick else cfg.EPOCHS
    max_eval = 120 if quick else cfg.MAX_EVAL_WINDOWS
    max_sweep = 60 if quick else cfg.MAX_SWEEP_WINDOWS
    max_corr = 24 if quick else cfg.MAX_CORRECT_WINDOWS
    latent_steps = 40 if quick else cfg.LATENT_STEPS

    search_kw = {"steps": latent_steps, "restarts": cfg.LATENT_RESTARTS}

    print(f"device={DEVICE}  quick={quick}  seeds={seeds}")

    # ── Plant and controller ──
    K = plant.lqr_gain()
    print(f"LQR gain K = {np.round(K, 4)}")

    # ── Healthy data ──
    print(f"collecting {n_episodes} healthy closed-loop episodes...")
    episodes = dat.collect_healthy(K, n_episodes)
    splits = dat.split_episodes(episodes)

    train_w = dat.make_windows(splits["train"])
    val_h = dat.make_windows(splits["val"])
    test_h = dat.make_windows(splits["test"])

    norm = dat.Normaliser().fit(train_w)
    train_n = norm.transform(train_w)

    # Fault severities are multiples of these healthy standard deviations.
    SCALE = train_w.reshape(-1, cfg.N_FEATURES).std(axis=0)

    print(f"windows: train {len(train_w)}  val {len(val_h)}  test {len(test_h)}")
    print("healthy channel std:", np.round(SCALE, 4))

    # Episode seeds reserved for fault injection, disjoint from the healthy set.
    n_val_ep = max(4, int(cfg.SPLIT[1] * n_episodes))
    n_test_ep = max(4, int(cfg.SPLIT[2] * n_episodes))
    val_seeds = list(range(100_000, 100_000 + n_val_ep))
    test_seeds = list(range(200_000, 200_000 + n_test_ep))

    # ── Setup keys (Table 1) ──
    R.set("setup.Ts", f"{cfg.TS}\\,s")
    R.set("setup.K", "$[" + ",\\;".join(f"{k:.2f}" for k in K) + "]$")
    R.set("setup.ref", "$[" + ",\\;".join(f"{v:.1f}" for v in cfg.REFERENCE) + "]^{\\top}$")
    R.set("setup.episodes", f"{n_episodes}")
    R.set("setup.eplen", f"{cfg.EPISODE_LEN} steps ({cfg.EPISODE_LEN * cfg.TS:.1f}\\,s)")
    R.set("setup.stride", f"{cfg.STRIDE}")
    R.set("setup.split", "/".join(f"{int(s * 100)}\\,\\%" for s in cfg.SPLIT))
    R.set("setup.trainwindows", f"{len(train_w)}")
    R.set("setup.hardware", f"{platform.processor() or platform.machine()}, {DEVICE.upper()}")
    R.set("setup.software", f"Python {platform.python_version()}, PyTorch {torch.__version__}")

    R.set("hyper.actG", cfg.ACT_G)
    R.set("hyper.actD", cfg.ACT_D)
    R.set("hyper.init", cfg.WEIGHT_INIT)
    R.set("hyper.clip", f"$\\ell_2$ norm {cfg.GRAD_CLIP}")
    R.set("hyper.zinit", cfg.LATENT_INIT)
    R.set("hyper.tol", f"${cfg.LATENT_TOL:g}$ relative")
    R.set("hyper.lamp", f"{cfg.LAMBDA_PHYS:g}")
    R.set("hyper.seeds", f"{len(seeds)}")

    # Severity is already expressed in channel-std units (Section 4.2).
    R.num("fault.sigmarel", cfg.NOMINAL_SIGMA, 2)
    R.set("fault.channels", "$x_c$ and $\\theta$")
    R.set("fault.scale", "$[" + ",\\;".join(f"{s:.3f}" for s in SCALE) + "]$")

    # ── Per-seed detection ──
    per_seed = {m: {k: [] for k in ("auc", "accuracy", "precision", "recall", "f1", "far")}
                for m in ("gan", "disc")}
    keep = {}

    for si, seed in enumerate(seeds):
        print(f"\n--- seed {seed} ---")
        G, D, hist = gan.train(train_n, DEVICE, epochs=epochs, seed=seed)

        val_f, _ = build_fault_windows(K, val_seeds, "sensor_noise", max_windows=max_eval)
        for extra in ("sensor_drift", "stuck_actuator"):
            more, _ = build_fault_windows(K, val_seeds, extra, max_windows=max_eval // 2)
            val_f = np.concatenate([val_f, more]) if len(more) else val_f

        test_f = np.empty((0, cfg.SEQ_LEN, cfg.N_FEATURES))
        for ft in cfg.KNOWN_FAULTS:
            more, _ = build_fault_windows(K, test_seeds, ft, max_windows=max_eval // 3)
            test_f = np.concatenate([test_f, more]) if len(more) else test_f

        vh = norm.transform(subsample(val_h, max_eval, seed))
        vf = norm.transform(subsample(val_f, max_eval, seed))
        th = norm.transform(subsample(test_h, max_eval, seed))
        tf_ = norm.transform(subsample(test_f, max_eval, seed))

        y_val = np.r_[np.zeros(len(vh)), np.ones(len(vf))]
        y_test = np.r_[np.zeros(len(th)), np.ones(len(tf_))]

        print("  scoring validation split (latent search)...")
        s_val = det.reconstruction_scores(G, np.concatenate([vh, vf]),
                                          device=DEVICE, **search_kw)
        tau = det.youden_threshold(y_val, s_val)

        print("  scoring test split (latent search)...")
        s_test = det.reconstruction_scores(G, np.concatenate([th, tf_]),
                                           device=DEVICE, **search_kw)
        m_gan = det.classification_metrics(y_test, s_test, tau)

        d_val = det.discriminator_scores(D, np.concatenate([vh, vf]), DEVICE)
        d_tau = det.youden_threshold(y_val, d_val)
        d_test = det.discriminator_scores(D, np.concatenate([th, tf_]), DEVICE)
        m_disc = det.classification_metrics(y_test, d_test, d_tau)

        print(f"  GAN  AUC {m_gan['auc']:.3f}  F1 {m_gan['f1']:.1f}%")
        print(f"  disc AUC {m_disc['auc']:.3f}  F1 {m_disc['f1']:.1f}%")

        for k in per_seed["gan"]:
            per_seed["gan"][k].append(m_gan[k])
            per_seed["disc"][k].append(m_disc[k])

        if si == 0:
            keep = dict(G=G, D=D, hist=hist, tau=tau, y_test=y_test,
                        s_test=s_test, d_test=d_test, th=th, tf_=tf_,
                        test_f_raw=test_f)

    for name, key in (("gan", "det.gan"), ("disc", "det.disc")):
        R.mean_std(f"{key}.auc", per_seed[name]["auc"], 3)
        R.mean_std(f"{key}.acc", per_seed[name]["accuracy"], 1)
        R.mean_std(f"{key}.prec", per_seed[name]["precision"], 1)
        R.mean_std(f"{key}.rec", per_seed[name]["recall"], 1)
        R.mean_std(f"{key}.f1", per_seed[name]["f1"], 1)
        R.mean_std(f"{key}.far", per_seed[name]["far"], 1)

    G, D = keep["G"], keep["D"]
    tau = keep["tau"]

    # ── Baselines (Table 3) ──
    print("\nfitting baselines...")
    roc_curves = [("GAN reconstruction (ours)", keep["y_test"], keep["s_test"]),
                  ("GAN discriminator $1-D$", keep["y_test"], keep["d_test"])]

    val_all = np.concatenate([norm.transform(subsample(val_h, max_eval)),
                              norm.transform(subsample(val_f, max_eval))])
    y_val_b = np.r_[np.zeros(len(subsample(val_h, max_eval))),
                    np.ones(len(subsample(val_f, max_eval)))]
    test_all = np.concatenate([keep["th"], keep["tf_"]])

    for cls in bl.ALL_BASELINES:
        b = cls()
        if isinstance(b, bl._TorchBaseline):
            b.device, b.epochs = DEVICE, epochs
        print(f"  {b.name}...")
        b.fit(train_n)

        b_tau = det.youden_threshold(y_val_b, b.score(val_all))
        m = det.classification_metrics(keep["y_test"], b.score(test_all), b_tau)

        R.num(f"det.{b.name}.auc", m["auc"], 3)
        for short, full in (("acc", "accuracy"), ("prec", "precision"),
                            ("rec", "recall"), ("f1", "f1"), ("far", "far")):
            R.pct(f"det.{b.name}.{short}", m[full])
        roc_curves.append((b.name.upper(), keep["y_test"], b.score(test_all)))

    figs.roc(roc_curves)
    figs.score_distributions(keep["s_test"], keep["y_test"], tau)
    figs.training_losses(keep["hist"])

    # ── Detection delay and FAR (Table 4) ──
    print("\nmeasuring detection delay...")
    for fault in cfg.KNOWN_FAULTS:
        ep = dat.simulate_episode(300_001, K, fault, scale=SCALE)
        t_f = ep["t_f"]

        starts = list(range(0, len(ep["record"]) - cfg.SEQ_LEN + 1, 2))
        wins = norm.transform(np.stack([ep["record"][s:s + cfg.SEQ_LEN] for s in starts]))
        sc = det.reconstruction_scores(G, wins, device=DEVICE, **search_kw)

        ends = np.array(starts) + cfg.SEQ_LEN
        fired = np.where((sc >= tau) & (ends > t_f))[0]
        t_d = int(ends[fired[0]]) if len(fired) else None

        R.set(f"delay.{fault.replace('sensor_', '').replace('_actuator', '')}.tf",
              f"{t_f} ({t_f * cfg.TS:.2f}\\,s)")
        if t_d is not None:
            delay = t_d - t_f
            key = fault.replace("sensor_", "").replace("_actuator", "")
            R.set(f"delay.{key}.td", f"{t_d} ({t_d * cfg.TS:.2f}\\,s)")
            R.set(f"delay.{key}.delay", f"{delay} / {delay * cfg.TS * 1000:.0f}\\,ms")

        if fault == "sensor_noise":
            figs.detection_delay(ends * cfg.TS, sc, tau, t_f * cfg.TS,
                                 t_d * cfg.TS if t_d else None)

    # ── Severity sweep (Figure 8) ──
    print("\nseverity sweep...")
    sweeps = {}
    for fault, levels in cfg.SEVERITY_SWEEP.items():
        aucs = []
        for lv in levels:
            fw, _ = build_fault_windows(K, test_seeds[:6], fault, severity=lv,
                                        max_windows=max_sweep)
            if not len(fw):
                aucs.append(float("nan"))
                continue
            hw = subsample(test_h, max_sweep, 1)
            X = np.concatenate([norm.transform(hw), norm.transform(fw)])
            y = np.r_[np.zeros(len(hw)), np.ones(len(fw))]
            s = det.reconstruction_scores(G, X, device=DEVICE, **search_kw)
            aucs.append(det.classification_metrics(y, s, tau)["auc"])
            print(f"  {fault} {lv}: AUC {aucs[-1]:.3f}")
        sweeps[fault] = (levels, aucs)
    figs.severity(sweeps)

    # ── Unseen faults (Table 5) ──
    print("\nunseen faults...")
    hw = subsample(test_h, max_sweep, 2)
    known_key = {"known": cfg.KNOWN_FAULTS}
    for group, faults in list(known_key.items()) + [(f, [f]) for f in cfg.UNSEEN_FAULTS]:
        fw = np.empty((0, cfg.SEQ_LEN, cfg.N_FEATURES))
        for ft in faults:
            more, _ = build_fault_windows(K, test_seeds[:6], ft,
                                          max_windows=max_sweep // len(faults))
            fw = np.concatenate([fw, more]) if len(more) else fw
        if not len(fw):
            continue

        X = np.concatenate([norm.transform(hw), norm.transform(fw)])
        y = np.r_[np.zeros(len(hw)), np.ones(len(fw))]
        s = det.reconstruction_scores(G, X, device=DEVICE, **search_kw)
        m = det.classification_metrics(y, s, tau)

        key = {"known": "known", "actuator_bias": "abias", "sensor_dropout": "dropout",
               "sensor_scaling": "scale", "abrupt_sensor_bias": "absbias",
               "partial_actuator_loss": "ploss", "compound_drift_noise": "cnd",
               "compound_sensor_actuator": "csa"}[group]
        R.num(f"unseen.{key}.auc", m["auc"], 3)
        R.pct(f"unseen.{key}.f1", m["f1"])
        print(f"  {group}: AUC {m['auc']:.3f}  F1 {m['f1']:.1f}%")

    # ── Correction (Table 6, Figure 9) ──
    print("\ntrajectory correction...")
    for fault in cfg.KNOWN_FAULTS:
        fw, hwin = build_fault_windows(K, test_seeds[:6], fault, max_windows=max_corr)
        if not len(fw):
            continue
        cw = cor.correct_windows(G, D, norm.transform(fw), norm,
                                 device=DEVICE, **search_kw)
        m = cor.correction_metrics(hwin, fw, cw)

        key = fault.replace("sensor_", "").replace("_actuator", "")
        R.num(f"corr.{key}.rmsef", m["rmse_faulty"], 4)
        R.num(f"corr.{key}.rmsec", m["rmse_corrected"], 4)
        R.num(f"corr.{key}.nrmse", m["nrmse"], 4)
        R.num(f"corr.{key}.mae", m["mae"], 4)
        R.pct(f"corr.{key}.ic", m["improvement"])
        print(f"  {fault}: RMSE {m['rmse_faulty']:.4f} -> {m['rmse_corrected']:.4f} "
              f"(I_C {m['improvement']:.1f}%)")

        if fault == "sensor_noise":
            figs.correction(hwin[0], fw[0], cw[0])

    # ── Ablation (Table 7) ──
    print("\nablation...")
    fw, hwin = build_fault_windows(K, test_seeds[:6], "sensor_noise", max_windows=max_corr)
    hw_ab = subsample(test_h, max_corr, 3)
    configs = [
        ("rec", {"rec": 1.0, "adv": 0.0, "smooth": 0.0, "phys": 0.0}),
        ("adv", {"rec": 1.0, "adv": cfg.LAMBDA_ADV, "smooth": 0.0, "phys": 0.0}),
        ("smooth", {"rec": 1.0, "adv": cfg.LAMBDA_ADV, "smooth": cfg.LAMBDA_SMOOTH,
                    "phys": 0.0}),
        ("full", {"rec": 1.0, "adv": cfg.LAMBDA_ADV, "smooth": cfg.LAMBDA_SMOOTH,
                  "phys": cfg.LAMBDA_PHYS}),
    ]
    for key, w in configs:
        cw = cor.correct_windows(G, D, norm.transform(fw), norm, device=DEVICE,
                                 weights=w, use_physics=w["phys"] > 0, **search_kw)
        R.num(f"abl.{key}.rmse", cor.correction_metrics(hwin, fw, cw)["rmse_corrected"], 4)
        R.num(f"abl.{key}.smooth", cor.smoothness(cw), 5)
        R.num(f"abl.{key}.phys", cor.physics_residual_numpy(cw), 3)

        X = np.concatenate([norm.transform(hw_ab), norm.transform(fw)])
        y = np.r_[np.zeros(len(hw_ab)), np.ones(len(fw))]
        phys_fn = cor.PhysicsResidual(norm, DEVICE) if w["phys"] > 0 else None
        s = det.reconstruction_scores(G, X, device=DEVICE, D=D, weights=w,
                                      phys_fn=phys_fn, **search_kw)
        R.num(f"abl.{key}.auc", det.classification_metrics(y, s, tau)["auc"], 3)
        print(f"  {key}: done")

    # ── Closed loop (Table 8, Figure 10) ──
    print("\nclosed-loop evaluation...")
    # The observer threshold is calibrated on a healthy run, mirroring how the
    # GAN threshold is selected on the healthy validation split.
    observer = cl.ObserverDetector(K)
    cal = cl.run_loop(K, 900, "healthy", scale=SCALE)
    rng_cal = np.random.default_rng(0)
    obs_res = [observer.step(s + rng_cal.normal(0, cfg.SENSOR_NOISE_STD, 4), u)
               for s, u in zip(cal["states"][:200], cal["u"][:200])]
    obs_tau = float(np.percentile(obs_res, 99))

    cl_runs = {}
    for mode in ("healthy", "fault", "gan", "model"):
        agg = {}
        n_cl = 1 if quick else cfg.N_CLOSEDLOOP_SEEDS
        for s in range(n_cl):
            res = cl.run_loop(K, 900 + s, mode, "sensor_noise", G=G, D=D,
                              normaliser=norm, threshold=tau if mode == "gan" else obs_tau,
                              device=DEVICE, observer=observer if mode == "model" else None,
                              scale=SCALE)
            for k, v in cl.control_metrics(res).items():
                agg.setdefault(k, []).append(v)
            if s == 0:
                cl_runs[mode] = res

        key = {"healthy": "healthy", "fault": "fault", "gan": "gan", "model": "model"}[mode]
        R.mean_std(f"cl.{key}.iae", agg["iae"], 3)
        R.mean_std(f"cl.{key}.ise", agg["ise"], 3)
        R.mean_std(f"cl.{key}.itae", agg["itae"], 2)
        R.mean_std(f"cl.{key}.settle", agg["settling"], 2)
        R.mean_std(f"cl.{key}.over", agg["overshoot"], 1)
        R.mean_std(f"cl.{key}.eu", agg["effort"], 1)
        print(f"  {mode}: IAE {np.mean(agg['iae']):.3f}")

    figs.closed_loop(cl_runs)

    # ── Compute cost (Table 9) ──
    print("\ntiming...")
    import tracemalloc

    probe = keep["th"][:32]

    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    tracemalloc.start()

    t0 = time.perf_counter()
    det.reconstruction_scores(G, probe, device=DEVICE, **search_kw)
    t_detect = (time.perf_counter() - t0) / len(probe)

    t0 = time.perf_counter()
    cor.correct_windows(G, D, probe, norm, device=DEVICE, **search_kw)
    t_correct = (time.perf_counter() - t0) / len(probe)

    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    if DEVICE == "cuda":
        mem = f"{torch.cuda.max_memory_allocated() / 1e6:.0f}\\,MB (GPU)"
    else:
        mem = f"{peak / 1e6:.0f}\\,MB (host, inference peak)"

    total = t_detect + t_correct
    R.set("comp.train", f"{keep['hist']['train_time']:.0f}\\,s")
    R.set("comp.detect", f"{t_detect * 1000:.1f}\\,ms")
    R.set("comp.correct", f"{t_correct * 1000:.1f}\\,ms")
    R.set("comp.mem", mem)
    R.set("comp.ts", f"{cfg.TS * 1000:.0f}\\,ms")
    R.set("comp.maxrate", f"{1.0 / total:.1f}\\,Hz")
    R.set("comp.realtime", "yes" if total < cfg.TS else
          f"no ($\\times{total / cfg.TS:.0f}$ slower than $T_s$)")
    print(f"  detect {t_detect*1000:.1f} ms | correct {t_correct*1000:.1f} ms | Ts {cfg.TS*1000:.0f} ms")

    # ── Emit ──
    path, n = R.write(provisional=quick, provenance={
        "mode": "quick (reduced scale)" if quick else "full",
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seeds": seeds,
        "episodes": n_episodes,
        "epochs": epochs,
        "latent steps": latent_steps,
    })
    print(f"\nwrote {n} measured values to {path}")
    if quick:
        print("*** PROVISIONAL run -- the paper will print a warning banner. ***")
    print(f"figures in {cfg.FIG_DIR}")
    print(f"total wall clock: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="reduced scale, for checking the wiring end to end")
    args = ap.parse_args()
    sys.exit(main(quick=args.quick))
