r"""
E13 実験A（`実験指示E13.md` 3.3節）：seed ごとの定数と，集計で使う量を計算して保存するスクリプト．

seed $ c $ ごとに，次を求めて `outputs/ex018_e13_mushroom_per_seed_constants/constants.json` に保存する．

- $ L_{0,c} $，$ \lambda_{c} = \mu_{c} = 0.03 L_{0,c} $，$ L_{c} = L_{0,c} + \lambda_{c} $ と，各 $ \rho $ の $ \eta_{c} $
  （`train.build_hyperparameters` と同じ値）と，$ \eta_{c} $ から計算し直した $ \rho $．
- $ f({\mathbf w}_{c}^{*}) $：目的関数誤差の基準．ex006 と同じ `compute_optimal_solution`（L-BFGS-B）で求める．
- $ \sigma_{c}^{2} = \frac{1}{N}\sum_{n}\|\nabla f_{n}({\mathbf w}_{c}^{*}) - \nabla f({\mathbf w}_{c}^{*})\|^{2} $ と $ \sigma_{c}^{2}/K $：
  論文の作業用リポジトリの `programs/analyze_e1_gradient_variance.py` と同じ方法（`logaddexp` の目的関数を
  L-BFGS-B（`gtol=1e-14`，`ftol=1e-16`）で最小化した ${\mathbf w}_{c}^{*}$ で評価）で求める．正則化項は $ f_{n} $ と $ f $ で
  共通なので打ち消し合う．

学習は行わない．

実行例（`programs_review/programs` から）:
    python ex018_e13_mushroom_per_seed_constants/constants.py
"""

import argparse
import json
import os
import sys

import numpy as np
import scipy.optimize as scipy_opt

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)

import train  # noqa: E402

DEFAULT_OUTPUT = os.path.join(train.OUTPUT_ROOT, "constants.json")
SEEDS = [0, 1, 2, 3, 4]


def load_augmented_train_data(seed: int):
    r"""
    概要: seed の学習用データ（標準化後）を読み込み，末尾に切片用の1の列を加える．
    引数: seed (int)．データ分割のシード．
    戻り値:
        X (numpy.ndarray)，形状 (N, d+1)．float64．
        y (numpy.ndarray)，形状 (N,)．float64．
    """
    train_loader, _ = train.load_dataloader(seed=seed, batch_size=train.BATCH_SIZE)
    X_t, y_t = train_loader.dataset.tensors[:2]
    X = X_t.double().numpy()
    y = y_t.double().numpy().reshape(-1)
    return np.hstack([X, np.ones((X.shape[0], 1))]), y


def objective_and_grad(theta: np.ndarray, X: np.ndarray, y: np.ndarray, lam: float):
    r"""
    概要: L2 正則化付きの二値交差エントロピー損失と勾配（`analyze_e1_gradient_variance.py` と同じ定義）．
    引数:
        theta (numpy.ndarray)，形状 (d+1,)．
        X (numpy.ndarray)，形状 (N, d+1)．y (numpy.ndarray)，形状 (N,)．lam (float)．
    戻り値: (f, grad)．f は float，grad は形状 (d+1,) の numpy.ndarray．
    """
    z = X @ theta
    f = np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * lam * theta @ theta
    p = 1.0 / (1.0 + np.exp(-z))
    return f, X.T @ (p - y) / X.shape[0] + lam * theta


def per_sample_grad_variance(theta: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    r"""
    概要: $ \sigma^{2} = \frac{1}{N}\sum_{n}\|\nabla f_{n}(\theta) - \nabla f(\theta)\|^{2} $ を計算する．
    引数: theta (numpy.ndarray)，形状 (d+1,)．X (numpy.ndarray)，形状 (N, d+1)．y (numpy.ndarray)，形状 (N,)．
    戻り値: sigma2 (float)．
    """
    p = 1.0 / (1.0 + np.exp(-(X @ theta)))
    G = X * (p - y)[:, None]
    return float(np.mean(np.sum((G - G.mean(axis=0)) ** 2, axis=1)))


def variance_at_optimum(seed: int, lam: float) -> dict:
    r"""
    概要: seed の学習用データと正則化係数 `lam` で ${\mathbf w}^{*}$ を L-BFGS-B で求め，$ \sigma^{2} $ を計算する
        （`analyze_e1_gradient_variance.py` と同じ方法）．
    引数: seed (int)．lam (float)．
    戻り値: result (dict)．`sigma2`，`sigma2_over_K`，`grad_norm_sq`（${\mathbf w}^{*}$ での全勾配のノルムの2乗），`N_train`．
    """
    X, y = load_augmented_train_data(seed)
    res = scipy_opt.minimize(objective_and_grad, np.zeros(X.shape[1]), args=(X, y, lam), jac=True,
                             method="L-BFGS-B", options={"maxiter": 10000, "gtol": 1e-14, "ftol": 1e-16})
    _, g = objective_and_grad(res.x, X, y, lam)
    sigma2 = per_sample_grad_variance(res.x, X, y)
    return {"sigma2": sigma2, "sigma2_over_K": sigma2 / X.shape[0], "grad_norm_sq": float(g @ g),
            "N_train": X.shape[0]}


def seed_constants(seed: int, rhos: list, lambda_seed0: float) -> dict:
    r"""
    概要: 1つの seed の定数，学習率，$ f({\mathbf w}^{*}) $，$ \sigma^{2} $ をまとめる．比較のため，ex006 の定数
        （seed 0 の $ \lambda $ を全ての seed に使う）での $ \sigma^{2} $ も求める．
    引数: seed (int)．rhos (list of float)．lambda_seed0 (float)．seed 0 の $ \lambda $．
    戻り値: row (dict)．
    """
    hp = train.build_hyperparameters(rhos, seed)
    first = hp[rhos[0]]
    lam, L = first["reg_lambda"], first["L"]
    X, y = load_augmented_train_data(seed)
    _, f_star = train.compute_optimal_solution(X[:, :-1], y, lam)
    var_new, var_old = variance_at_optimum(seed, lam), variance_at_optimum(seed, lambda_seed0)
    return {
        "seed": seed, "N_train": X.shape[0], "K": X.shape[0], "L0": first["L0"], "L": L, "reg_lambda": lam, "mu": lam,
        "eta": {str(r): hp[r]["eta"] for r in rhos},
        "rho": {str(r): hp[r]["rho"] for r in rhos},
        "rho_relative_error": {str(r): abs(hp[r]["rho"] - r) / r for r in rhos},
        "three_eta_L": {str(r): 3.0 * hp[r]["eta"] * L for r in rhos},
        "f_star": f_star,
        "sigma2": var_new["sigma2"], "sigma2_over_K": var_new["sigma2_over_K"],
        "grad_norm_sq_at_w_star_variance_program": var_new["grad_norm_sq"],
        "sigma2_over_K_seed0_lambda": var_old["sigma2_over_K"],
    }


def main() -> None:
    r"""
    概要: 全ての seed の定数を計算し，JSON に保存して表示する．
    引数: なし
    戻り値: なし
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    lambda_seed0 = train.compute_seed_constants(0)["reg_lambda"]
    rows = [seed_constants(seed, train.RHO_CONDITIONS, lambda_seed0) for seed in args.seeds]
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"rhos": train.RHO_CONDITIONS, "seeds": rows}, f, indent=4)
    for r in rows:
        print(f"seed {r['seed']}: L0 = {r['L0']:.4f}, L = {r['L']:.4f}, lambda = {r['reg_lambda']:.4f}, "
              f"f* = {r['f_star']:.12f}, sigma2/K = {r['sigma2_over_K']:.4e} (seed 0 の lambda: {r['sigma2_over_K_seed0_lambda']:.4e})", flush=True)


if __name__ == "__main__":
    main()
