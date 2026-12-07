r"""
ex025（平均勾配と平均パラメータを移動平均で更新し続ける分散削減法）のテスト．

- タスクの構成と減衰率 $ \beta = 1 - 1/(WK) $．
- 更新式：決まった勾配を与えたとき，NumPy で書いた定義どおりの $ {\mathbf w} $，$ \bar{\mathbf z} $，$ \bar{\mathbf g} $ になること．
- 診断用の全勾配の計算が既存の関数と一致し，分散の推定が定義どおりであること．
- 小さな問題で学習ループを通し，記録の形と勾配の計算回数を確認すること．
"""

import importlib
import os
import sys

import numpy as np
import pytest
import torch

_REVIEW_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROGRAMS = os.path.join(_REVIEW_ROOT, "programs")
_EX025_DIR = os.path.join(_PROGRAMS, "ex025_cifar10_alexnet_ema_vr")
sys.path.insert(0, os.path.join(_PROGRAMS, "common"))

from cached_loader import CachedTensorLoader  # noqa: E402

_LOCAL_NAMES = ("data", "model", "train", "ema_vr")


def _import_ex025():
    r"""
    概要: ex025 の `train.py` と `ema_vr.py` を読み込む．同じ名前のモジュールを一時的に退避する．
    引数: なし
    戻り値: (train_module, ema_vr_module)．
    """
    saved = {n: sys.modules.pop(n) for n in _LOCAL_NAMES if n in sys.modules}
    sys.path.insert(0, _EX025_DIR)
    try:
        train = importlib.import_module("train")
        ema = importlib.import_module("ema_vr")
    finally:
        sys.path.remove(_EX025_DIR)
        for n in _LOCAL_NAMES:
            sys.modules.pop(n, None)
        sys.modules.update(saved)
    return train, ema


ema_train, ema_vr = _import_ex025()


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


def test_build_tasks_and_beta():
    r"""
    概要: タスク数・保存先の名前と減衰率を確認する．
    引数: なし
    戻り値: なし
    """
    tasks = ema_train.build_tasks(ema_train.WINDOWS, ema_train.SEEDS, ema_train.EPOCHS, "/out")
    assert len(tasks) == 3 * 5
    names = {os.path.relpath(t["target_dir"], "/out") for t in tasks}
    assert "EMA_VR/ema_lr0.001_bs128_lambda0.0005_window0.25_epochs48/2" in names
    assert ema_vr.beta_from_window(1.0, 391) == pytest.approx(1.0 - 1.0 / 391)
    assert ema_vr.beta_from_window(4.0, 391) == pytest.approx(1.0 - 1.0 / 1564)


def test_update_matches_definition():
    r"""
    概要: 決まった勾配を与えて，$ {\mathbf w} $，$ \bar{\mathbf z} $，$ \bar{\mathbf g} $ が定義どおりに更新されることを確認する．
    引数: なし
    戻り値: なし
    """
    rng = np.random.default_rng(0)
    dim, steps, lr, beta = 4, 6, 0.1, 0.7
    w0 = rng.normal(size=dim)
    p = torch.nn.Parameter(torch.tensor(w0))
    q = torch.nn.Parameter(torch.tensor(w0))
    opt = ema_vr.EMAVarianceReduced([p], [q], lr=lr, beta=beta)
    w, z_t, g_t = w0.copy(), np.zeros(dim), np.zeros(dim)
    for t in range(1, steps + 1):
        a, b = rng.normal(size=dim), rng.normal(size=dim)
        g_bar_prev = g_t / (1 - beta ** (t - 1)) if t > 1 else np.zeros(dim)
        z_t = beta * z_t + (1 - beta) * w
        w = w - lr * (a - b + g_bar_prev)
        g_t = beta * g_t + (1 - beta) * a
        p.grad = torch.tensor(a)
        opt.step([torch.tensor(b)])
        np.testing.assert_allclose(p.detach().numpy(), w, rtol=1e-12)
        np.testing.assert_allclose(q.detach().numpy(), z_t / (1 - beta ** t), rtol=1e-12)
        np.testing.assert_allclose(opt.get_average_gradient()[0].numpy(), g_t / (1 - beta ** t), rtol=1e-12)
    assert opt.num_steps == steps


def test_first_step_uses_initial_point():
    r"""
    概要: 最初のステップの後，$ \bar{\mathbf z}_{1} = {\mathbf w}_{0} $，$ \bar{\mathbf g}_{1} = \nabla f_{{\mathcal B}_{0}}({\mathbf w}_{0}) $ になることを確認する．
    引数: なし
    戻り値: なし
    """
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float64))
    q = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float64))
    opt = ema_vr.EMAVarianceReduced([p], [q], lr=0.5, beta=0.99)
    p.grad = torch.tensor([3.0, -1.0], dtype=torch.float64)
    opt.step([torch.tensor([3.0, -1.0], dtype=torch.float64)])  # w_0 = z̄_0 なので a = b，ḡ_0 = 0 で動かない
    np.testing.assert_allclose(p.detach().numpy(), [1.0, 2.0])
    np.testing.assert_allclose(q.detach().numpy(), [1.0, 2.0])
    np.testing.assert_allclose(opt.get_average_gradient()[0].numpy(), [3.0, -1.0])


def test_full_gradient_with_second_moment():
    r"""
    概要: 診断用の全勾配と損失が既存の関数と一致し，分散の推定が定義どおりであることを確認する．
    引数: なし
    戻り値: なし
    """
    from vr_image_training import compute_full_gradient_and_metrics
    problem = _tiny_problem()
    shuffled, _ = problem["load_dataloader"](seed=0, batch_size=32, device=torch.device("cpu"))
    # 2次モーメントはミニバッチの分け方で変わるので，並べ替えないローダーで同じ分け方にする．
    loader = CachedTensorLoader(shuffled.inputs, shuffled.targets, 32, shuffle=False)
    torch.manual_seed(0)
    model = _TinyNet()
    args = (model, loader, problem["loss_func"], problem["metrics_func"], problem["reg_lambda"])
    grads, metrics, noise_var = ema_train.full_gradient_with_second_moment(*args)
    ref_grads, ref_metrics = compute_full_gradient_and_metrics(*args)
    for g, r in zip(grads, ref_grads):
        torch.testing.assert_close(g, r, rtol=1e-5, atol=1e-7)
    assert metrics["loss"] == pytest.approx(ref_metrics["loss"], rel=1e-6)
    # 分散の定義：K/(K-1) (Σ|B|‖∇f_B‖²/N - ‖∇f‖²)
    second, sizes = 0.0, []
    for inputs, teacher in loader:
        model.zero_grad()
        problem["loss_func"](model(inputs), teacher, model, problem["reg_lambda"]).backward()
        second += inputs.shape[0] * sum(float(torch.sum(p.grad.double() ** 2)) for p in model.parameters())
        sizes.append(inputs.shape[0])
    full_sq = sum(float(torch.sum(g.double() ** 2)) for g in ref_grads)
    k = len(sizes)
    assert noise_var == pytest.approx((second / sum(sizes) - full_sq) * k / (k - 1), rel=1e-4)


def test_training_loop_records(tmp_path, monkeypatch):
    r"""
    概要: 小さな問題で学習ループを通し，記録の長さ・勾配の計算回数・最初の誤差の比（$ \bar{\mathbf g}_{0} = {\mathbf 0} $ なので1）を確認する．
    引数: tmp_path，monkeypatch．
    戻り値: なし
    """
    from machine_learning_utils import ResultLogger
    monkeypatch.setattr(ema_train, "_build_model", lambda seed: (torch.manual_seed(seed), _TinyNet())[1])
    monkeypatch.setitem(sys.modules, "ema_vr", ema_vr)
    logger = ResultLogger()
    logger.set_names(*ema_train.METRIC_NAMES)
    task = {"window": 1.0, "seed": 0, "target_dir": str(tmp_path),
            "run_config": {"learning_rate": 0.05, "batch_size": 32, "epochs": 3}}
    summary = ema_train.run_ema_vr(task, _tiny_problem(), torch.device("cpu"), logger)
    assert summary["steps_per_epoch"] == 3
    assert summary["beta"] == pytest.approx(1.0 - 1.0 / 3)
    assert logger["oracle_calls"] == [2 * 70 * i for i in range(4)]
    assert logger["monitor_ratio"][0] == pytest.approx(1.0)
    assert all(np.isfinite(logger["monitor_ratio"]))
    assert all(np.isfinite(logger["w_train_loss"]))
    assert os.path.exists(os.path.join(str(tmp_path), "best_model.pth"))
