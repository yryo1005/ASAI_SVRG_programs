r"""
E13（`実験指示E13.md`，ex018・ex019）のプログラムのテスト．

- ex018：seed 0 の定数と学習率が ex006 と完全に一致すること，seed 1〜4 の定数が指示書2節の表と一致し，
  二分法で解く $ \rho $ が目標の値と相対誤差 $ 10^{-6} $ 以内で一致すること，構成とディレクトリ名，学習ループが ex006 と同じこと．
- ex019：`RecordingOptimizer` で包んでも軌跡が変わらず（ビット単位），記録した修正勾配のノルムが実際の更新量と合うこと，
  `evaluate_epoch_with_histogram` が `evaluate_epoch` と同じ値を返すこと．
- `analysis_e13`：$ s_{\mathrm{end}} = 2 $ の $ r_{c} $ が $ \Delta_{2}/\Delta_{1} $ になること，横軸の換算，末尾の統計量．
"""

import importlib
import inspect
import os
import sys

import numpy as np
import pytest
import torch

_REVIEW_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROGRAMS = os.path.join(_REVIEW_ROOT, "programs")
_EX006_DIR = os.path.join(_PROGRAMS, "ex006_e1_mushroom_rho_sampling")
_EX018_DIR = os.path.join(_PROGRAMS, "ex018_e13_mushroom_per_seed_constants")
_EX019_DIR = os.path.join(_PROGRAMS, "ex019_e13_collapse_grad_norm")
sys.path.insert(0, os.path.join(_PROGRAMS, "common"))
sys.path.insert(0, _PROGRAMS)
sys.path.insert(0, _EX019_DIR)

import analysis_e13  # noqa: E402
import collapse_training  # noqa: E402
import vr_image_training  # noqa: E402
from optimizers import NFGSVRG, SVRG  # noqa: E402

# 指示書2節の表（L_0，L，λ）
TABLE_CONSTANTS = {0: (30.5199, 31.4355, 0.9156), 1: (31.9360, 32.8941, 0.9581), 2: (31.5184, 32.4639, 0.9456),
                   3: (30.7927, 31.7165, 0.9238), 4: (31.3631, 32.3039, 0.9409)}


def _import_train(directory: str):
    r"""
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
e13_train = _import_train(_EX018_DIR)


# ---------------------------------------------------------------- ex018

def test_seed0_constants_equal_ex006():
    r"""seed 0 の $ \eta $，$ \lambda $，$ L $，$ \rho $ が ex006 と完全に一致する．"""
    old = e1_train.build_hyperparameters(e1_train.RHO_CONDITIONS)
    new = e13_train.build_hyperparameters(e13_train.RHO_CONDITIONS, 0)
    for rho in e1_train.RHO_CONDITIONS:
        for key in ("eta", "rho", "reg_lambda", "L"):
            assert new[rho][key] == old[rho][key]


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_per_seed_constants_match_table_and_rho(seed):
    r"""seed ごとの定数が指示書2節の表と一致し，二分法で解く $ \rho $ が目標の値と一致する．"""
    hp = e13_train.build_hyperparameters(e13_train.RHO_CONDITIONS, seed)
    L0, L, lam = TABLE_CONSTANTS[seed]
    first = hp[0.5]
    assert round(first["L0"], 4) == L0 and round(first["L"], 4) == L and round(first["reg_lambda"], 4) == lam
    for rho in (0.5, 0.8, 1.0, 2.0, 10.0):
        assert abs(hp[rho]["rho"] - rho) / rho < 1e-6
    ref = e13_train.build_hyperparameters(e13_train.RHO_CONDITIONS, 0)
    for rho in (0.64, 298.4):
        assert hp[rho]["rho"] == pytest.approx(ref[rho]["rho"], rel=1e-10)
    assert 3.0 * hp[298.4]["eta"] * hp[298.4]["L"] == pytest.approx(0.99, rel=1e-12)


def test_tasks_configs_and_directory_names():
    r"""1 seed あたり 10構成 × 10条件 + SGD 10条件 = 110 試行で，ディレクトリ名に η，λ を含まない．"""
    tasks = e13_train.build_tasks(e13_train.ALL_METHODS, list(e13_train.ALL_SAMPLINGS), e13_train.RHO_CONDITIONS,
                                  e13_train.DEFAULT_INNER_STARTS, [1], 100, "/tmp/out")
    assert len(tasks) == 110
    configs = {(t["method"], t["inner_start"]) for t in tasks if t["method"] != "SGD"}
    assert configs == set(e13_train.CONFIGS)
    names = {os.path.basename(os.path.dirname(t["target_dir"])) for t in tasks}
    assert "inner_snapshot_random_reshuffle_rho298.4_K7311_epochs100" in names
    assert all("eta" not in n and "lambda" not in n for n in names)


@pytest.mark.parametrize("name", ["run_inner_loop", "run_variance_reduced", "run_sgd", "compute_optimal_solution",
                                  "evaluate_point", "compute_approx_statistics", "get_epoch_indices",
                                  "solve_eta_for_rho_condition", "compute_contraction_rate"])
def test_training_functions_unchanged_from_ex006(name):
    r"""学習ループと定数の規則の関数が ex006 と同じソースである．"""
    assert inspect.getsource(getattr(e13_train, name)) == inspect.getsource(getattr(e1_train, name))


# ---------------------------------------------------------------- ex019

class _TinyNet(torch.nn.Module):
    r"""
    概要: テスト用の小さな分類器（全結合層と LayerNorm）．
    """

    def __init__(self):
        r"""
        概要: 初期化する．
        引数: なし
        戻り値: なし
        """
        super().__init__()
        self.fc1 = torch.nn.Linear(5, 8)
        self.norm = torch.nn.LayerNorm(8)
        self.fc2 = torch.nn.Linear(8, 10)

    def forward(self, x):
        r"""
        概要: 順伝播．
        引数: x (torch.Tensor)，形状 (B, 5)．
        戻り値: logits (torch.Tensor)，形状 (B, 10)．
        """
        return self.fc2(torch.tanh(self.norm(self.fc1(x))))


def _loss(outputs, targets, model, reg_lambda):
    r"""
    概要: 交差エントロピーと L2 正則化．
    引数: outputs (torch.Tensor)．targets (torch.Tensor)．model (torch.nn.Module)．reg_lambda (float)．
    戻り値: loss (torch.Tensor)．
    """
    reg = sum(torch.sum(p ** 2) for p in model.parameters())
    return torch.nn.functional.cross_entropy(outputs, targets) + 0.5 * reg_lambda * reg


def _metrics(outputs, targets):
    r"""
    概要: 分類精度．
    引数: outputs (torch.Tensor)．targets (torch.Tensor)．
    戻り値: metrics (dict)．
    """
    return {"accuracy": float((outputs.argmax(dim=-1) == targets).float().mean().item())}


def _batches(seed=0, n_batches=6, size=4):
    r"""
    概要: テスト用のミニバッチの列を作る．
    引数: seed (int)．n_batches (int)．size (int)．
    戻り値: batches (list of tuple)．
    """
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(size, 5, generator=g), torch.randint(0, 10, (size,), generator=g)) for _ in range(n_batches)]


def _run(optimizer_class, wrap: bool, epochs=2):
    r"""
    概要: 小さな問題で内側ループを `epochs` 回実行し，最後のパラメータと記録を返す．
    引数: optimizer_class (type)．wrap (bool)．`RecordingOptimizer` で包むか．epochs (int)．
    戻り値: (params, records) の組．
    """
    torch.manual_seed(0)
    model, snapshot = _TinyNet(), _TinyNet()
    snapshot.load_state_dict(model.state_dict())
    batches = _batches()
    opt = optimizer_class(model.parameters(), lr=0.05, K=len(batches))
    if optimizer_class is SVRG:
        opt.set_snapshot_gradient([torch.full_like(p, 0.1) for p in model.parameters()])
    runner = collapse_training.RecordingOptimizer(opt) if wrap else opt
    rng = np.random.default_rng(0)
    records = []
    for _ in range(epochs):
        opt.begin_epoch(rng)
        if wrap:
            runner.reset()
        before = [p.detach().clone() for p in model.parameters()]
        vr_image_training.train_epoch(model, batches, _loss, 1e-3, runner, snapshot, desc="t")
        opt.end_epoch()
        vr_image_training.set_model_params(snapshot, opt.get_snapshot_params())
        if wrap:
            records.append((runner.means(), before))
    return [p.detach().clone() for p in model.parameters()], records


@pytest.mark.parametrize("optimizer_class", [NFGSVRG, SVRG])
def test_recording_optimizer_keeps_trajectory(optimizer_class):
    r"""`RecordingOptimizer` で包んでも，パラメータの軌跡がビット単位で同じである．"""
    plain, _ = _run(optimizer_class, wrap=False)
    wrapped, records = _run(optimizer_class, wrap=True)
    assert all(torch.equal(a, b) for a, b in zip(plain, wrapped))
    # NFG-SVRG の最初の外側ループは g_0 = 0，w = z_0 のまま動かないので修正勾配は0になる．2回目の外側ループで確かめる．
    stoch, corrected = records[1][0]
    assert np.isfinite(stoch) and np.isfinite(corrected) and stoch > 0.0 and corrected > 0.0


def test_recording_optimizer_corrected_norm_matches_update():
    r"""1ステップの修正勾配のノルムの2乗が，実際の更新量 $ \|{\mathbf w}^{1} - {\mathbf w}^{0}\|^{2}/\eta^{2} $ と一致する．"""
    torch.manual_seed(0)
    model, snapshot = _TinyNet(), _TinyNet()
    snapshot.load_state_dict(model.state_dict())
    batches = _batches(n_batches=1)
    opt = NFGSVRG(model.parameters(), lr=0.05, K=1)
    rec = collapse_training.RecordingOptimizer(opt)
    opt.begin_epoch(np.random.default_rng(0))
    rec.reset()
    before = [p.detach().clone().double() for p in model.parameters()]
    vr_image_training.train_epoch(model, batches, _loss, 1e-3, rec, snapshot, desc="t")
    moved = sum(torch.sum((p.detach().double() - b) ** 2).item() for p, b in zip(model.parameters(), before)) / 0.05 ** 2
    assert rec.means()[1] == pytest.approx(moved, rel=1e-5)


def test_evaluate_with_histogram_matches_evaluate_epoch():
    r"""`evaluate_epoch_with_histogram` の損失・精度・正解数が `evaluate_epoch` と一致し，度数の和がデータ数になる．"""
    torch.manual_seed(0)
    model = _TinyNet()
    batches = _batches(n_batches=3)
    a = vr_image_training.evaluate_epoch(model, batches, _loss, _metrics, 1e-3)
    b = collapse_training.evaluate_epoch_with_histogram(model, batches, _loss, _metrics, 1e-3)
    assert a["loss"] == b["loss"] and a["accuracy"] == b["accuracy"] and a["correct"] == b["correct"]
    assert sum(b["hist"]) == 12 and len(b["hist"]) == 10


def test_metric_names_unique():
    r"""記録の項目名が重複しない．"""
    names = collapse_training.ALL_METRIC_NAMES
    assert len(set(names)) == len(names)
    assert set(vr_image_training.METRIC_NAMES) <= set(names)


# ---------------------------------------------------------------- analysis_e13

def _run_with_gap(gap):
    r"""
    概要: 目的関数誤差の列から，集計の関数に渡す試行の辞書を作る．
    引数: gap (list of float)．
    戻り値: run (dict)．
    """
    return {"log": {"objective_gap": gap, "approx_error": gap}, "x": np.arange(len(gap), dtype=float) * 2.0}


def test_hat_r_two_points_and_lsq():
    r"""$ s_{\mathrm{end}} = 2 $ では $ r_{c} = \Delta_{2}/\Delta_{1} $，等比数列では公比になり，$ s_{\mathrm{end}} < 2 $ では None．"""
    assert analysis_e13.hat_r_seed(_run_with_gap([1.0, 1e-3, 1.4e-7, 1e-13])) == pytest.approx(1.4e-4, rel=1e-10)
    geo = [1.0] + [0.5 ** s for s in range(1, 10)]
    assert analysis_e13.hat_r_seed(_run_with_gap(geo)) == pytest.approx(0.5, rel=1e-12)
    assert analysis_e13.hat_r_seed(_run_with_gap([1.0, 1e-3, 1e-13])) is None
    assert analysis_e13.reach_grad_n(_run_with_gap([1.0, 1e-3, 1e-13])) == 4.0


def test_grad_per_n_and_tail_stats():
    r"""SVRG 系の横軸を $ 1 + 3s $ から $ 3s $ に換算し，他はそのままにする．末尾の中央値と平均．"""
    n = 10.0
    assert list(analysis_e13.grad_per_n([0, 40, 70, 100], n)) == [0.0, 3.0, 6.0, 9.0]
    assert list(analysis_e13.grad_per_n([0, 20, 40], n)) == [0.0, 2.0, 4.0]
    run = {"log": {"v": [float("nan")] + list(range(30))}}
    assert analysis_e13.tail_stat(run, "v", "median") == 19.5
    assert analysis_e13.tail_stat(run, "v", "mean") == 19.5
    mean, se, k = analysis_e13.mean_se([1.0, 3.0, None])
    assert (mean, k) == (2.0, 2) and se == pytest.approx(1.0)
