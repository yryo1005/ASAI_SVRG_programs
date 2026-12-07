r"""
ex024（制御変数の係数を近似誤差で調整する ASA-SVRG）のテスト．

- タスクの構成と $ \kappa $ の値．
- 係数の式（境界・非有限の扱い）．
- online の推定：最後のステップで誤差の推定が厳密な $ \|{\mathbf g}_{s} - \nabla f({\mathbf z}_{s})\|^{2} $ に，分散の推定が定義どおりの値に一致すること．
- 更新式：$ c = 0 $ で SGD，$ \kappa = 0 $（$ c = 1 $）で ex021 の受理だけの学習と同じ記録になること．
- lag：外側ループ内で $ c $ が一定で，最初の外側ループは $ c = 1 $ であること．
"""

import importlib
import os
import sys

import numpy as np
import pytest
import torch

_REVIEW_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROGRAMS = os.path.join(_REVIEW_ROOT, "programs")
_EX021_DIR = os.path.join(_PROGRAMS, "ex021_cifar10_alexnet_guarded_asa_svrg")
_EX024_DIR = os.path.join(_PROGRAMS, "ex024_cifar10_alexnet_cv_coefficient")
sys.path.insert(0, os.path.join(_PROGRAMS, "common"))

from cached_loader import CachedTensorLoader  # noqa: E402

_LOCAL_NAMES = ("data", "model", "train", "asa_svrg_guarded", "asa_svrg_cv")


def _import_from(directory: str, extra: tuple):
    r"""
    概要: 実験ディレクトリの `train.py` と追加のモジュールを読み込む．同じ名前のモジュールを一時的に退避する．
    引数: directory (str)．extra (tuple of str)．追加で読み込むモジュール名．
    戻り値: (train_module, modules (dict))．
    """
    saved = {n: sys.modules.pop(n) for n in _LOCAL_NAMES if n in sys.modules}
    sys.path.insert(0, directory)
    try:
        train = importlib.import_module("train")
        modules = {n: importlib.import_module(n) for n in extra}
    finally:
        sys.path.remove(directory)
        for n in _LOCAL_NAMES:
            sys.modules.pop(n, None)
        sys.modules.update(saved)
    return train, modules


cv_train, _cv_mods = _import_from(_EX024_DIR, ("asa_svrg_guarded", "asa_svrg_cv"))
asa_svrg_cv = _cv_mods["asa_svrg_cv"]
guarded_train, _guard_mods = _import_from(_EX021_DIR, ("asa_svrg_guarded",))


class _TinyNet(torch.nn.Module):
    r"""
    概要: 学習ループのテスト用の小さなネットワーク（CIFAR-10 と同じ入力形状）．
    """

    def __init__(self):
        r"""
        概要: 初期化する．
        引数: なし
        戻り値: なし
        """
        super().__init__()
        self.fc = torch.nn.Linear(3 * 32 * 32, 10)

    def forward(self, x):
        r"""
        概要: 順伝播．
        引数: x (torch.Tensor)，形状 (B, 3, 32, 32)．
        戻り値: logits (torch.Tensor)，形状 (B, 10)．
        """
        return self.fc(x.reshape(x.shape[0], -1))


def _tiny_problem():
    r"""
    概要: 学習ループのテスト用の問題（70件，ミニバッチ32 で最後は6件）を作る．
    引数: なし
    戻り値: problem (dict)．
    """
    g = torch.Generator().manual_seed(0)
    inputs = torch.randn(70, 3, 32, 32, generator=g)
    targets = torch.randint(0, 10, (70,), generator=g)

    def load_dataloader(seed, batch_size, device):
        gen = torch.Generator().manual_seed(seed)
        return (CachedTensorLoader(inputs, targets, batch_size, shuffle=True, generator=gen),
                CachedTensorLoader(inputs[:20], targets[:20], batch_size, shuffle=False))

    def loss_func(outputs, teacher, model, reg_lambda):
        reg = sum(torch.sum(p ** 2) for p in model.parameters())
        return torch.nn.functional.cross_entropy(outputs, teacher) + 0.5 * reg_lambda * reg

    def metrics_func(outputs, teacher):
        return {"accuracy": (outputs.argmax(-1) == teacher).float().mean().item()}

    return {"load_dataloader": load_dataloader, "loss_func": loss_func, "metrics_func": metrics_func,
            "reg_lambda": 5e-4}


def _run(module, runner_name: str, task: dict, monkeypatch, local_modules: dict):
    r"""
    概要: 学習ループを小さな問題で実行し，記録を返す．
    引数: module．`train.py` のモジュール．runner_name (str)．task (dict)．monkeypatch．
        local_modules (dict)．学習ループ内の遅延 import で使うモジュール．
    戻り値: (logger (ResultLogger), summary (dict))．
    """
    from machine_learning_utils import ResultLogger
    monkeypatch.setattr(module, "_build_model", lambda seed: (torch.manual_seed(seed), _TinyNet())[1])
    for name, mod in local_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    logger = ResultLogger()
    logger.set_names(*module.METRIC_NAMES)
    summary = getattr(module, runner_name)(task, _tiny_problem(), torch.device("cpu"), logger)
    return logger, summary


def _cv_modules():
    r"""
    概要: ex024 の学習ループが遅延 import するモジュールを返す．
    引数: なし
    戻り値: modules (dict)．
    """
    return dict(_cv_mods)


def test_build_tasks_and_kappa():
    r"""
    概要: 全条件のタスク数・保存先の名前と，κ の値を確認する．
    引数: なし
    戻り値: なし
    """
    tasks = cv_train.build_tasks(["bs32", "bs128"], None, cv_train.KAPPAS, cv_train.SEEDS, None, "/out")
    assert len(tasks) == (2 * 2 + 1 * 2) * 5
    assert {t["rule"] for t in tasks if t["target"] == "bs128"} == {"online"}
    assert {t["run_config"]["epochs"] for t in tasks if t["target"] == "bs32"} == {18}
    names = {os.path.relpath(t["target_dir"], "/out") for t in tasks}
    assert ("ASA_SVRG_cv_coefficient/inner_snapshot_lr0.001_bs32_lambda0.0005_lag_kappapass_epochs18/3" in names)
    assert cv_train.kappa_value("step", 1563) == 1.0
    assert cv_train.kappa_value("pass", 1563) == 1563.0


def test_optimal_coefficient():
    r"""
    概要: 係数の式・分母0・非有限の扱いを確認する．
    引数: なし
    戻り値: なし
    """
    t = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    assert asa_svrg_cv.optimal_coefficient(t(3.0), t(1.0), 1.0).item() == pytest.approx(0.75)
    assert asa_svrg_cv.optimal_coefficient(t(3.0), t(1.0), 3.0).item() == pytest.approx(0.5)
    assert asa_svrg_cv.optimal_coefficient(t(0.0), t(0.0), 1.0).item() == 1.0
    assert asa_svrg_cv.optimal_coefficient(t(2.0), t(0.0), 1.0).item() == 1.0
    assert asa_svrg_cv.optimal_coefficient(t(2.0), t(float("inf")), 1.0).item() == 0.0
    assert asa_svrg_cv.optimal_coefficient(t(float("nan")), t(1.0), 1.0).item() == 0.0


def test_online_estimates_exact_at_end():
    r"""
    概要: 学習率0で決まった勾配を与え，online の推定が最後のステップで厳密な誤差と定義どおりの分散に一致することを確認する．
    引数: なし
    戻り値: なし
    """
    rng = np.random.default_rng(0)
    sizes = [4, 4, 4, 2]
    dim = 5
    p = torch.nn.Parameter(torch.zeros(dim, dtype=torch.float64))
    opt = asa_svrg_cv.ASASVRGCoefficient([p], lr=0.0, K=len(sizes), n_train=sum(sizes), batch_size=4,
                                         rule="online", kappa=1.0, warmup=1)
    g = rng.normal(size=dim)
    opt.state[p]["snapshot_gradient"] = torch.tensor(g)
    opt.begin_epoch()
    bs = [rng.normal(size=dim) for _ in sizes]
    for b in bs:
        p.grad = torch.tensor(rng.normal(size=dim))
        opt.step([torch.tensor(b)])
    n = sum(sizes)
    h = sum(s * b for s, b in zip(sizes, bs)) / n
    m2 = sum(s * np.sum(b ** 2) for s, b in zip(sizes, bs)) / n
    k = len(sizes)
    assert opt._last_error_est.item() == pytest.approx(np.sum((g - h) ** 2))
    assert opt._last_noise_est.item() == pytest.approx((m2 - np.sum(h ** 2)) * k / (k - 1))
    stats = opt.epoch_statistics()
    assert stats["error_sq"] == pytest.approx(np.sum((g - h) ** 2))
    assert stats["noise_var"] == pytest.approx(opt._last_noise_est.item())
    expected_c = stats["noise_var"] / (stats["noise_var"] + stats["error_sq"])
    assert opt.get_coefficient() == pytest.approx(expected_c)
    # 1ステップ目は c = 1（初期値），2ステップ目以降は直前の推定から求めた値を使う．
    assert stats["coef_min"] <= stats["coef_mean"] <= 1.0


def test_zero_coefficient_is_sgd():
    r"""
    概要: $ c = 0 $ の更新が SGD（$ {\mathbf w} \leftarrow {\mathbf w} - \eta\nabla f_{\mathcal B}({\mathbf w}) $）と一致することを確認する．
    引数: なし
    戻り値: なし
    """
    p = torch.nn.Parameter(torch.ones(3, dtype=torch.float64))
    opt = asa_svrg_cv.ASASVRGCoefficient([p], lr=0.1, K=2, n_train=8, batch_size=4, rule="lag", kappa=1.0)
    opt._c = torch.zeros((), dtype=torch.float64)
    opt.state[p]["snapshot_gradient"] = torch.full((3,), 5.0, dtype=torch.float64)
    opt.begin_epoch()
    p.grad = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    opt.step([torch.tensor([7.0, 7.0, 7.0], dtype=torch.float64)])
    np.testing.assert_allclose(p.detach().numpy(), [0.9, 0.8, 0.7])


def test_lag_coefficient_constant_within_pass(tmp_path, monkeypatch):
    r"""
    概要: lag では最初の外側ループが $ c = 1 $，以後は外側ループ内で一定（平均 = 最小 = 最後）であることを確認する．
    引数: tmp_path，monkeypatch．
    戻り値: なし
    """
    task = {"method": cv_train.METHOD, "rule": "lag", "kappa": "pass", "seed": 0, "target_dir": str(tmp_path),
            "run_config": {"learning_rate": 0.05, "batch_size": 32, "epochs": 4}}
    logger, summary = _run(cv_train, "run_cv_coefficient", task, monkeypatch, _cv_modules())
    assert summary["kappa_value"] == 3.0
    assert logger["coef_mean"][1] == 1.0
    for i in range(1, 5):
        assert logger["coef_mean"][i] == pytest.approx(logger["coef_min"][i])
        assert logger["coef_last"][i] == pytest.approx(logger["coef_min"][i])
    assert logger["oracle_calls"] == [2 * 70 * i for i in range(5)]
    assert np.isnan(logger["monitor_ratio"][0])
    assert all(0.0 <= c <= 1.0 for c in logger["coef_min"][1:])


def test_kappa_zero_matches_ex021_accept_only(tmp_path, monkeypatch):
    r"""
    概要: $ \kappa = 0 $（常に $ c = 1 $）の場合，ex021 の学習ループ（棄却なし）と同じ記録になること（丸め誤差の範囲）．
    引数: tmp_path，monkeypatch．
    戻り値: なし
    """
    monkeypatch.setattr(cv_train, "kappa_value", lambda kappa, num_steps: 0.0)
    base = {"seed": 0, "target_dir": str(tmp_path), "run_config": {"learning_rate": 0.05, "batch_size": 32, "epochs": 4}}
    cv_log, _ = _run(cv_train, "run_cv_coefficient", {**base, "method": cv_train.METHOD, "rule": "online",
                                                      "kappa": "step"}, monkeypatch, _cv_modules())
    guard_log, _ = _run(guarded_train, "run_guarded", {**base, "method": "ASA_SVRG_guard_restart", "tau": 1e9},
                        monkeypatch, {"asa_svrg_guarded": _guard_mods["asa_svrg_guarded"]})
    assert cv_log["coef_min"][1:] == [1.0] * 4
    for key in ("oracle_calls", "train_loss", "test_accuracy", "monitor_ratio"):
        np.testing.assert_allclose(cv_log[key], guard_log[key], rtol=1e-5, atol=1e-7, equal_nan=True)
