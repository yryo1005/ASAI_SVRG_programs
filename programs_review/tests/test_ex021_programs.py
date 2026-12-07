r"""
ex021（近似誤差を監視して厳密な全勾配に切り替える ASA-SVRG，`ASASVRGGuarded`）のテスト．

- 受理だけを続けると，ex020 の重み付き ASA-SVRG（`ASASVRGBatchWeighted`）と同じ軌跡になること．
- 外側ループの終わりの $ \bar{\mathbf h}_{s} $ がスナップショット点での全勾配と一致し（float64 で $ 10^{-12} $ 以内），
  監視の比 $ r_{s} $ が定義どおりであること．
- 棄却するとスナップショットは変わらず，$ {\mathbf g}_{s} $ が全勾配になること．
- 判定（最初の外側ループは判定しない，非有限は棄却）とタスクの構成．
- 小さな偽のデータで学習ループを通し，棄却・やり直し・学習率の半減・勾配の計算回数が記録どおりであること．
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
sys.path.insert(0, os.path.join(_PROGRAMS, "common"))
sys.path.insert(0, os.path.join(_PROGRAMS, "ex020_batch_weighted_asa_svrg"))
sys.path.insert(0, _EX021_DIR)

from asa_svrg_batch_weighted import ASASVRGBatchWeighted  # noqa: E402
from asa_svrg_guarded import ASASVRGGuarded  # noqa: E402
from cached_loader import CachedTensorLoader  # noqa: E402


def _import_train():
    r"""
    概要: ex021 の `train.py` を読み込む．同じ名前のモジュール（`data`，`model`，`train`）を一時的に退避する．
    引数: なし
    戻り値: module．
    """
    names = ("data", "model", "train")
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, _EX021_DIR)
    try:
        module = importlib.import_module("train")
    finally:
        sys.path.remove(_EX021_DIR)
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)
    return module


guarded_train = _import_train()


def _problem(n: int = 23, d: int = 4, seed: int = 0):
    r"""
    概要: テスト用の小さなロジスティック回帰（float64）のデータとモデル（同じ初期値）を作る．
    引数: n (int)．d (int)．seed (int)．
    戻り値: (X (torch.Tensor，形状 (n, d)), y (torch.Tensor，形状 (n,)), make_model (callable))．
    """
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g, dtype=torch.float64)
    y = (torch.rand(n, generator=g, dtype=torch.float64) > 0.5).to(torch.float64)

    def make_model():
        torch.manual_seed(seed)
        return torch.nn.Linear(d, 1, dtype=torch.float64)

    return X, y, make_model


def _grads(model, X, y):
    r"""
    概要: 平均の BCE 損失＋L2 の勾配を `.grad` に設定し，その複製を返す．
    引数: model (torch.nn.Module)．X (torch.Tensor)．y (torch.Tensor)．
    戻り値: grads (list of torch.Tensor)．
    """
    model.zero_grad(set_to_none=True)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(X).squeeze(-1), y)
    loss = loss + 0.05 * sum(torch.sum(p ** 2) for p in model.parameters())
    loss.backward()
    return [p.grad.detach().clone() for p in model.parameters()]


def _snapshot_model(make_model, params):
    r"""
    概要: 指定したパラメータを持つモデルを作る．
    引数: make_model (callable)．params (list of torch.Tensor)．
    戻り値: model (torch.nn.Module)．
    """
    m = make_model()
    with torch.no_grad():
        for p, v in zip(m.parameters(), params):
            p.copy_(v)
    return m


def _run_epoch(opt, model, make_model, X, y, bs, perm):
    r"""
    概要: 1つの外側ループ（内側ループ全体）を実行する．
    引数: opt．model．make_model．X，y (torch.Tensor)．bs (int)．perm (torch.Tensor)．データの並び．
    戻り値: なし
    """
    snap = _snapshot_model(make_model, opt.get_snapshot_params())
    opt.begin_epoch()
    for start in range(0, len(perm), bs):
        idx = perm[start:start + bs]
        g_snap = _grads(snap, X[idx], y[idx])
        _grads(model, X[idx], y[idx])
        opt.step(g_snap, batch_size=len(idx))


def test_accept_only_matches_batch_weighted():
    X, y, make_model = _problem()
    model_a, model_b = make_model(), make_model()
    opt_a = ASASVRGGuarded(model_a.parameters(), lr=0.1, K=3)
    opt_b = ASASVRGBatchWeighted(model_b.parameters(), lr=0.1, K=3)
    rng = torch.Generator().manual_seed(1)
    for _ in range(4):
        perm = torch.randperm(len(y), generator=rng)
        _run_epoch(opt_a, model_a, make_model, X, y, 10, perm)
        _run_epoch(opt_b, model_b, make_model, X, y, 10, perm)
        opt_a.accept()
        opt_b.end_epoch()
        for pa, pb in zip(model_a.parameters(), model_b.parameters()):
            assert torch.allclose(pa, pb, atol=1e-12, rtol=0)
        for ga, gb in zip(opt_a.get_snapshot_gradient(), opt_b.get_snapshot_gradient()):
            assert torch.allclose(ga, gb, atol=1e-12, rtol=0)


def test_monitor_matches_full_gradient_at_snapshot():
    X, y, make_model = _problem()
    model = make_model()
    opt = ASASVRGGuarded(model.parameters(), lr=0.2, K=3)
    rng = torch.Generator().manual_seed(2)
    for epoch in range(3):
        z = opt.get_snapshot_params()
        g = opt.get_snapshot_gradient()
        _run_epoch(opt, model, make_model, X, y, 10, torch.randperm(len(y), generator=rng))
        full = _grads(_snapshot_model(make_model, z), X, y)
        stats = opt.epoch_statistics()
        err = sum(torch.sum((a - b) ** 2).item() for a, b in zip(g, full))
        norm = sum(torch.sum(b ** 2).item() for b in full)
        assert stats["error_sq"] == pytest.approx(err, rel=1e-10, abs=1e-14)
        assert stats["full_grad_norm_sq"] == pytest.approx(norm, rel=1e-10)
        assert stats["ratio"] == pytest.approx(err / norm, rel=1e-10, abs=1e-14)
        if epoch == 0:
            assert stats["ratio"] == pytest.approx(1.0, abs=1e-12)  # g_0 = 0
        opt.accept()


def test_reject_keeps_snapshot_and_sets_full_gradient():
    X, y, make_model = _problem()
    model = make_model()
    opt = ASASVRGGuarded(model.parameters(), lr=0.2, K=3)
    _run_epoch(opt, model, make_model, X, y, 10, torch.arange(len(y)))
    opt.accept()
    z_before = opt.get_snapshot_params()
    _run_epoch(opt, model, make_model, X, y, 10, torch.arange(len(y)).flip(0))
    opt.reject()
    for a, b in zip(opt.get_snapshot_params(), z_before):
        assert torch.equal(a, b)
    full = _grads(_snapshot_model(make_model, z_before), X, y)
    for a, b in zip(opt.get_snapshot_gradient(), full):
        assert torch.allclose(a, b, atol=1e-12, rtol=0)


def test_should_reject():
    f = guarded_train.should_reject
    assert not f({"ratio": 5.0}, 0.5, check_enabled=False)
    assert f({"ratio": 0.6}, 0.5, check_enabled=True)
    assert not f({"ratio": 0.4}, 0.5, check_enabled=True)
    assert f({"ratio": float("nan")}, 0.5, check_enabled=True)
    assert f({"ratio": float("inf")}, 0.5, check_enabled=True)


def test_build_tasks():
    tasks = guarded_train.build_tasks(["bs32", "bs128"], guarded_train.METHODS, [0.3, 0.5], [0, 1, 2, 3, 4], None, "/o")
    assert len(tasks) == 30
    bs128 = [t for t in tasks if t["target"] == "bs128"]
    assert len(bs128) == 10 and all(t["method"] == "ASA_SVRG_guard_restart" for t in bs128)
    assert all(t["run_config"]["epochs"] == 48 for t in bs128)
    t = tasks[0]
    assert t["target_dir"] == ("/o/ASA_SVRG_guard_restart/inner_snapshot_lr0.001_bs32_lambda0.0005_tau0.3_passes18/0")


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


@pytest.mark.parametrize("method", ["ASA_SVRG_guard_restart", "ASA_SVRG_guard_restart_halve"])
def test_run_guarded_rejects_and_restarts(tmp_path, monkeypatch, method):
    from machine_learning_utils import ResultLogger
    monkeypatch.setattr(guarded_train, "_build_model", lambda seed: (torch.manual_seed(seed), _TinyNet())[1])
    task = {"method": method, "tau": 0.0, "seed": 0, "target_dir": str(tmp_path),
            "run_config": {"learning_rate": 0.05, "batch_size": 32, "epochs": 5}}
    logger = ResultLogger()
    logger.set_names(*guarded_train.METRIC_NAMES)
    summary = guarded_train.run_guarded(task, _tiny_problem(), torch.device("cpu"), logger)
    rejected = logger["rejected"]
    # 1回目は判定しない．tau = 0 では，やり直し（g が厳密な全勾配）の後は受理され得るが，その次は棄却される．
    assert rejected[0] is False and rejected[1] is False
    assert any(rejected[2:])
    assert summary["num_rejected"] == sum(rejected)
    assert logger["oracle_calls"] == [2 * 70 * i for i in range(6)]
    for i in range(1, 6):
        if rejected[i]:
            # スナップショットは変わらないので，学習損失とテスト精度は直前と同じ．新しい g は厳密な全勾配．
            assert logger["train_loss"][i] == logger["train_loss"][i - 1]
            assert logger["test_accuracy"][i] == logger["test_accuracy"][i - 1]
            assert logger["approx_error"][i] < 1e-10
    lrs = logger["learning_rate"]
    if method == "ASA_SVRG_guard_restart":
        assert all(lr == 0.05 for lr in lrs)
    else:
        assert lrs[-1] == pytest.approx(0.05 / 2 ** summary["num_rejected"])
    assert np.isnan(logger["monitor_ratio"][0])
    assert logger["monitor_ratio"][1] == pytest.approx(1.0, abs=1e-6)  # g_0 = 0
