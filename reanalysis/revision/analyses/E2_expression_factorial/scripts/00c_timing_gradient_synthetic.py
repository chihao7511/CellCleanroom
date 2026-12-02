"""Third synthetic timing step: cost of one loss+gradient evaluation of the multinomial logistic
regression (the unit of work of one lbfgs iteration; lbfgs needs about 1.0-1.1 evaluations per
iteration). SYNTHETIC Gaussian data only; one thread, one pinned core. Worst-case fit time =
seconds per evaluation x 1.1 x 1,000 (max_iter)."""
import os, sys, time, json
os.sched_setaffinity(0, {int(sys.argv[1])})
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
from sklearn._loss.loss import HalfMultinomialLoss
from sklearn.linear_model._linear_loss import LinearModelLoss
rng = np.random.default_rng(2)
rows = []
for cohort, n, ks in (("blood", 48000, (71, 29, 9)), ("skin", 25500, (86, 16)), ("lung", 20250, (57, 27))):
    for p in (1000, 5000, 50):
        x = rng.normal(size=(n, p))
        for K in ks:
            y = rng.integers(0, K, size=n).astype(np.float64)
            loss = LinearModelLoss(base_loss=HalfMultinomialLoss(n_classes=K), fit_intercept=True)
            w = rng.normal(scale=0.01, size=(K, p + 1)).ravel(order="F")
            sw = np.ones(n)
            loss.loss_gradient(w, x, y, sample_weight=sw, l2_reg_strength=1.0 / n, n_threads=1)
            t = time.monotonic()
            for _ in range(3):
                loss.loss_gradient(w, x, y, sample_weight=sw, l2_reg_strength=1.0 / n, n_threads=1)
            s = (time.monotonic() - t) / 3
            rows.append(dict(cohort=cohort, n_train=n, p=p, K=K, s_per_eval=s, worst_case_fit_min=s * 1.1 * 1000 / 60))
            print(json.dumps(rows[-1]), flush=True)
print("FINAL", json.dumps(rows))
