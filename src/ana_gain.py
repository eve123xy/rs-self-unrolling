"""Bias gain b: residual RS e = alpha*omega_true left in the input (unwarp with (1-alpha)*omega) shifts the model's omega
estimate by d = omega_hat(alpha) - omega_hat(0) ~ b*e. Least-squares slope over all clips/frames/axes, alpha in (0,1].
Bootstrap over clips for a 95% CI."""
import json, sys, numpy as np
for f in sys.argv[1:]:
    R = [json.loads(l) for l in open(f)]; al = [k for k in R[0] if k.startswith('a') and k != 'a0']
    D, E = [], []
    for r in R:
        w = np.array(r['omega_true']); w0 = np.array(r['a0'])
        D.append(np.concatenate([(np.array(r[k]) - w0).ravel() for k in al])); E.append(np.concatenate([(float(k[1:]) * w).ravel() for k in al]))
    b = lambda ix: sum(D[i] @ E[i] for i in ix) / sum(E[i] @ E[i] for i in ix)
    rng = np.random.default_rng(0); bs = [b(rng.integers(0, len(R), len(R))) for _ in range(2000)]
    # also: fraction of omega recovered by the model from fully RS input vs GS input (inter-frame motion robustness)
    rel = np.mean([np.linalg.norm(np.array(r['a1']) - np.array(r['gs'])) / np.linalg.norm(np.array(r['omega_true'])) for r in R])
    print(f"{f}: n={len(R)} b={b(range(len(R))):+.3f} CI[{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}] |w_rs-w_gs|/|w|={rel:.3f}")
