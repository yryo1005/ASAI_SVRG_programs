"""
E12（`実験指示E12.md`，ex017）のプログラムのテスト．

- `SnapshotCandidateRecorder` の平均点・平均勾配が，同じ軌跡で `ASAISVRG` の `running_avg_params`・`running_avg_grad`
  と `NFGSVRG` の `running_avg_grad` にビット単位で一致すること．
- 2次関数 $ f({\\mathbf w}) = \\frac{1}{2N}\\sum_{n}\\|{\\mathbf A}_{n}{\\mathbf w} - {\\mathbf b}_{n}\\|^{2} $ で，average の
  `snapshot_term` が丸め誤差の水準になり，$ E = $ `noise_term` $ + $ `snapshot_term` $ + $ `cross_term` が成り立つこと．
- random の候補の添字が評価用の生成器から選ばれ，記録した点がその添字の更新前の点であること．
- ex017 の Mushroom の学習（評価を入れた SVRG）が，ex006 の学習と同じ軌跡（全ての既存の項目が完全一致）になること．
- 記録の項目名が重複しないこと．
"""

import importlib
import os
import sys

import numpy as np
import pytest
import torch

_REVIEW_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROGRAMS = os.path.join(_REVIEW_ROOT, "programs")
_EX006_DIR = os.path.join(_PROGRAMS, "ex006_e1_mushroom_rho_sampling")
_EX017_DIR = os.path.join(_PROGRAMS, "ex017_e12_snapshot_error_fixed_trajectory")
sys.path.insert(0, os.path.join(_PROGRAMS, "common"))
sys.path.insert(0, _EX017_DIR)

from machine_learning_utils import ResultLogger  # noqa: E402
from optimizers import ASAISVRG, NFGSVRG, SVRG  # noqa: E402
from snapshot_recorder import SnapshotCandidateRecorder, decomposition, flat64, gradient_statistics  # noqa: E402


def _import_train(directory: str):
    """
    概要: 指定したディレクトリの `train` を読み込む．同じ名前のモジュール（`data`，`model`，`train`）を一時的に退避する．
    引数: directory (str)．
    戻り値: train (module)．
    """
    names = ("data", "model", "train")
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    sys.path.insert(0, directory)
    try:
        module = importlib.import_module("train")
    finally:
        sys.path.remove(directory)
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
    return module


e1_train = _import_train(_EX006_DIR)
e12_train = _import_train(os.path.join(_EX017_DIR, "mushroom"))


def _quadratic_problem(n=6, d=3, m=2, seed=0):
    """
    概要: 2次関数の問題 $ f_{n}({\\mathbf w}) = \\frac{1}{2}\\|{\\mathbf A}_{n}{\\mathbf w} - {\\mathbf b}_{n}\\|^{2} $ を作る．
    引数: n (int)．d (int)．m (int)．seed (int)．
    戻り値: (A, b) の組．A は形状 (n, m, d)，b は形状 (n, m) の float64 テンソル．
    """
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, m, d, generator=g, dtype=torch.float64), torch.randn(n, m, generator=g, dtype=torch.float64)


def _grad_n(A, b, w, idx):
    """
    概要: サンプル idx の勾配 $ {\\mathbf A}_{n}^{\\top}({\\mathbf A}_{n}{\\mathbf w} - {\\mathbf b}_{n}) $ を返す．
    引数: A, b (torch.Tensor)．w (torch.Tensor)，形状 (d,)．idx (int)．
    戻り値: grad (torch.Tensor)，形状 (d,)．
    """
    return A[idx].T @ (A[idx] @ w - b[idx])


def _full_grad(A, b, w):
    """
    概要: 全勾配 $ \\frac{1}{N}\\sum_{n}{\\mathbf A}_{n}^{\\top}({\\mathbf A}_{n}{\\mathbf w} - {\\mathbf b}_{n}) $ を返す．
    引数: A, b (torch.Tensor)．w (torch.Tensor)，形状 (d,)．
    戻り値: grad (torch.Tensor)，形状 (d,)．
    """
    return torch.einsum("nmd,nm->d", A, torch.einsum("nmd,d->nm", A, w) - b) / A.shape[0]


def _run_inner_loop(optimizer_class, A, b, K, recorder, seed=0, eta=0.05):
    """
    概要: 2次関数で1回の内側ループ（ミニバッチ1，random reshuffling）を実行し，各ステップの直前に記録器を呼ぶ．
    引数: optimizer_class (type)．A, b (torch.Tensor)．K (int)．recorder (SnapshotCandidateRecorder)．seed (int)．eta (float)．
    戻り値: (w, optimizer, iterates) の組．iterates は更新前のパラメータの列（list of torch.Tensor）．
    """
    w = torch.nn.Parameter(torch.zeros(A.shape[2], dtype=torch.float64))
    optimizer = optimizer_class([w], lr=eta, K=K)
    z = w.detach().clone()
    if optimizer_class is SVRG:
        optimizer.set_snapshot_gradient([_full_grad(A, b, z)])
    rng = np.random.default_rng(seed)
    optimizer.begin_epoch(rng)
    recorder.begin_epoch()
    iterates = []
    for idx in rng.permutation(A.shape[0])[:K]:
        iterates.append(w.detach().clone())
        w.grad = _grad_n(A, b, w.detach(), int(idx))
        recorder.record([w])
        optimizer.step([_grad_n(A, b, z, int(idx))])
    return w, optimizer, iterates


def test_recorder_matches_asa_and_nfg_running_averages():
    """記録器の平均点と平均勾配が，同じ軌跡で ASAISVRG・NFGSVRG の逐次平均とビット単位で一致する．"""
    A, b = _quadratic_problem()
    K = A.shape[0]
    for optimizer_class in (ASAISVRG, NFGSVRG):
        recorder = SnapshotCandidateRecorder(K, np.random.default_rng(1), n_random=2)
        w, optimizer, _ = _run_inner_loop(optimizer_class, A, b, K, recorder)
        state = optimizer.state[w]
        assert torch.equal(recorder.average_gradient()[0], state["running_avg_grad"])
        if optimizer_class is ASAISVRG:
            assert torch.equal(recorder.average_params()[0], state["running_avg_params"])


def test_random_candidates_use_eval_rng_and_pre_update_points():
    """random の候補の添字は評価用の生成器から選ばれ，記録した点はその添字の更新前の点である．"""
    A, b = _quadratic_problem(n=8)
    K = A.shape[0]
    recorder = SnapshotCandidateRecorder(K, np.random.default_rng(123), n_random=3)
    _, _, iterates = _run_inner_loop(SVRG, A, b, K, recorder)
    expected_rng = np.random.default_rng(123)
    expected_k = [int(expected_rng.integers(0, K)) for _ in range(3)]
    for (k_star, params), k_expected in zip(recorder.random_candidates(), expected_k):
        assert k_star == k_expected
        assert torch.equal(params[0], iterates[k_star])


def test_quadratic_decomposition_and_average_snapshot_term():
    """2次関数では average の snapshot_term が丸め誤差の水準で，E = noise + snapshot + cross が成り立つ．"""
    A, b = _quadratic_problem(n=10, d=4)
    K = A.shape[0]
    recorder = SnapshotCandidateRecorder(K, np.random.default_rng(5), n_random=1,
                                         full_gradient_fn=lambda params: [_full_grad(A, b, params[0])])
    w, _, iterates = _run_inner_loop(SVRG, A, b, K, recorder)
    g_bar = recorder.average_gradient()
    summary = recorder.full_gradient_summary(g_bar)
    candidates = {"random": recorder.random_candidates()[0][1], "final": [w.detach()], "average": recorder.average_params()}
    scale = float(np.sum(summary["m"] ** 2))
    for name, params in candidates.items():
        grad_z = [_full_grad(A, b, params[0])]
        terms = decomposition(flat64(g_bar), summary["m"], flat64(grad_z))
        E = gradient_statistics(g_bar, grad_z)["E"]
        assert terms["E_from_terms"] == pytest.approx(E, rel=1e-12, abs=1e-15)
        if name == "average":
            assert terms["snapshot_term"] <= 1e-28 * max(scale, 1.0)
        else:
            assert terms["snapshot_term"] > 1e-12
    # random の期待値は全ての k の E の平均に等しい
    expected = np.mean([gradient_statistics(g_bar, [_full_grad(A, b, it)])["E"] for it in iterates])
    assert summary["expected_E"] == pytest.approx(expected, rel=1e-12)


def _small_data(n=12, d=3, seed=0):
    """
    概要: テスト用の小さな二値分類データ（`test_e11_programs.py` と同じ）を作る．
    引数: n (int)．d (int)．seed (int)．
    戻り値: (X_train, y_train, X_test, y_test) の組．
    """
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g, dtype=torch.float64)
    y = (X[:, 0] > 0).double()
    return X, y, X[:4], y[:4]


@pytest.mark.parametrize("sampling", ["random_reshuffle", "uniform_with_replacement"])
def test_mushroom_trajectory_is_unchanged_by_evaluation(sampling):
    """評価を入れた ex017 の学習の既存の項目が，ex006 の学習（SVRG_random，reset）と完全一致する．"""
    data = _small_data()
    logs = []
    for module in (e1_train, e12_train):
        logger = ResultLogger()
        logger.set_names(*module.METRIC_NAMES)
        module.run_variance_reduced("SVRG_random", "snapshot", sampling, 0, data, eta=1e-2, reg_lambda=1e-3,
                                    f_star=0.0, epochs=4, logger=logger)
        logs.append(logger)
    for name in e1_train.METRIC_NAMES:
        if name == "elapsed_time":
            continue
        assert np.array_equal(np.asarray(logs[0][name], dtype=float), np.asarray(logs[1][name], dtype=float),
                              equal_nan=True), name
    log = logs[1]
    for s in range(1, 5):
        # SVRG が実際に選んだ点の E は，学習のループの全勾配で別に計算した値と一致する
        assert log["e12_E_random_actual"][s] == log["e12_approx_error_check"][s]
        # ω は average で最小になる
        omegas = {c: log[f"e12_omega_{c}"][s] for c in ("random", "final", "average")}
        assert omegas["average"] <= min(omegas["random"], omegas["final"]) + 1e-12
        for c in ("random", "random_actual", "final", "average"):
            total = log["e12_noise_term"][s] + log[f"e12_snapshot_term_{c}"][s] + log[f"e12_cross_term_{c}"][s]
            assert total == pytest.approx(log[f"e12_E_{c}"][s], rel=1e-9, abs=1e-18)


def test_metric_names_are_unique():
    """Mushroom と CIFAR-10 の記録の項目名が重複しない（既存の omega_average などと衝突しない）．"""
    assert len(set(e12_train.METRIC_NAMES)) == len(e12_train.METRIC_NAMES)
    names = ("data", "model", "e2_training")
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    sys.path.insert(0, os.path.join(_EX017_DIR, "cifar10"))
    try:
        training = importlib.import_module("e2_training")
        assert len(set(training.METRIC_NAMES)) == len(training.METRIC_NAMES)
        assert "omega_average" in training.METRIC_NAMES and "e12_omega_average" in training.METRIC_NAMES
    finally:
        sys.path.remove(os.path.join(_EX017_DIR, "cifar10"))
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


sys.path.insert(0, _PROGRAMS)
import analysis_e12  # noqa: E402


def _summary_run(E_random, E_final, E_average, w_random, w_final, w_average):
    """
    概要: 集計のテスト用の合成の試行を作る（外側ループ0を先頭に加える）．
    引数: E_*, w_* (list of float)．外側ループ1以降の値．
    戻り値: run (dict)．
    """
    n = len(E_random)
    log = {"epoch": list(range(n + 1))}
    for c, E, w in (("random", E_random, w_random), ("final", E_final, w_final), ("average", E_average, w_average)):
        log[f"e12_E_{c}"] = [None] + list(E)
        log[f"e12_omega_{c}"] = [None] + list(w)
    return {"log": log, "config": {}, "condition": "c", "seed": 0}


def test_analysis_interval_and_rank():
    """区間の分け方（s ≤ 10 と s > 10），シードごとの中央値，average の最小と ω の順との一致を数える．"""
    mask = analysis_e12.interval_mask(12, "early")
    assert mask.sum() == 10 and not mask[10] and analysis_e12.interval_mask(12, "late").sum() == 2
    run = _summary_run([3.0, 1.0, 2.0], [2.0, 3.0, 3.0], [1.0, 2.0, 1.0], [3.0, 2.0, 3.0], [2.0, 3.0, 2.0],
                       [1.0, 1.0, 1.0])
    assert analysis_e12.seed_medians([run], lambda r: analysis_e12.series(r, "e12_E_average"), "all") == [1.0]
    E = analysis_e12.three("mushroom", "E", run)
    assert E.shape == (3, 3) and list(E[:, 2]) == [1.0, 2.0, 1.0]
    line = analysis_e12.table_rank("mushroom", {"c": [run]})[2]
    # average が最小：s = 1, 3（2/3）．順が一致：s = 1 のみ（s = 2 は E と ω で average と random の順が逆，s = 3 は final と random が逆）
    assert "| 0.667 |" in line and "| 0.333 |" in line
    mean, se, n = analysis_e12.mean_se([1.0, 3.0, float("nan")])
    assert (mean, n) == (2.0, 2) and se == pytest.approx(1.0)


def test_analysis_pre_floor_mask():
    """収束しきる前の外側ループ（random と final の snapshot_term がともに閾値を超える）だけを選ぶ．"""
    run = {"log": {"e12_snapshot_term_random": [float("nan"), 1e-5, 1e-25, 1e-10],
                   "e12_snapshot_term_final": [float("nan"), 1e-6, 1e-8, 1e-30]}}
    assert list(analysis_e12.pre_floor_mask(run)) == [True, False, False]
