r"""
ex020（ミニバッチの大きさで重み付けした ASA-SVRG，`ASASVRGBatchWeighted`）のテスト．

- ミニバッチの大きさの並び（`scheduled_batch_sizes`）が `DataLoader(drop_last=False)`・`CachedTensorLoader`・Mushroom の分割と一致すること．
- 全てのミニバッチが同じ大きさなら，既存の ASA-SVRG（`ASAISVRG`）と同じ軌跡（float64 で $ 10^{-12} $ 以内）になること．
- パラメータを動かさない場合（$ \eta = 0 $），$ {\mathbf g}_{s+1} $ が全勾配と一致すること（既存の ASA-SVRG は一致しない）．
- `batch_size` の省略時と指定時で同じ結果になること，ステップ数が $ K $ を超えると止まること．
- CIFAR-10 のスクリプトの手法の登録とタスクの構成．
"""

import importlib
import os
import sys

import numpy as np
import pytest
import torch

_REVIEW_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROGRAMS = os.path.join(_REVIEW_ROOT, "programs")
_EX020_DIR = os.path.join(_PROGRAMS, "ex020_batch_weighted_asa_svrg")
sys.path.insert(0, os.path.join(_PROGRAMS, "common"))
sys.path.insert(0, _EX020_DIR)

from asa_svrg_batch_weighted import ASASVRGBatchWeighted, scheduled_batch_sizes  # noqa: E402
from cached_loader import CachedTensorLoader  # noqa: E402
from optimizers import ASAISVRG  # noqa: E402


def _import_from(directory: str, name: str):
    r"""
    概要: 指定したディレクトリのモジュールを読み込む．同じ名前のモジュール（`data`，`model`，`train`）を一時的に退避する．
    引数: directory (str)．name (str)．
    戻り値: module．
    """
    names = ("data", "model", "train")
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, directory)
    try:
        module = importlib.import_module(name)
    finally:
        sys.path.remove(directory)
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)
    return module


mushroom_train = _import_from(os.path.join(_EX020_DIR, "mushroom"), "train")
cifar_train = _import_from(os.path.join(_EX020_DIR, "cifar10"), "train")


def _problem(n: int = 23, d: int = 4, seed: int = 0):
    r"""
    概要: テスト用の小さなロジスティック回帰（float64）のデータとモデル2つ（同じ初期値）を作る．
    引数: n (int)．d (int)．seed (int)．
    戻り値: (X (torch.Tensor，形状 (n, d)), y (torch.Tensor，形状 (n,)), model_a, model_b)．
    """
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g, dtype=torch.float64)
    y = (torch.rand(n, generator=g, dtype=torch.float64) > 0.5).to(torch.float64)
    models = []
    for _ in range(2):
        torch.manual_seed(seed)
        models.append(torch.nn.Linear(d, 1, dtype=torch.float64))
    return X, y, models[0], models[1]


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


def _run(optimizer_cls, X, y, model, snap, bs, lr, epochs, pass_size, perm_seed=0, **kwargs):
    r"""
    概要: random reshuffling の内側ループ（reset）を `epochs` 回実行し，最後のスナップショットと $ {\mathbf g} $ を返す．
    引数: optimizer_cls．X, y (torch.Tensor)．model, snap (torch.nn.Module)．bs (int)．ミニバッチサイズ．lr (float)．epochs (int)．
        pass_size (bool)．`step` に `batch_size` を渡すか．perm_seed (int)．kwargs：Optimizer の追加の引数．
    戻り値: (snapshot_params (list of torch.Tensor), snapshot_gradient (list of torch.Tensor))．
    """
    n = len(y)
    K = len(scheduled_batch_sizes(n, bs))
    opt = optimizer_cls(model.parameters(), lr=lr, K=K, **kwargs)
    rng = np.random.default_rng(perm_seed)
    for _ in range(epochs):
        opt.begin_epoch(rng)
        for batch in mushroom_train.split_into_batches(rng.permutation(n), bs):
            idx = torch.from_numpy(batch)
            _grads(model, X[idx], y[idx])
            g_snap = _grads(snap, X[idx], y[idx])
            if pass_size:
                opt.step(g_snap, batch_size=len(batch))
            else:
                opt.step(g_snap)
        opt.end_epoch()
        with torch.no_grad():
            for p, v in zip(snap.parameters(), opt.get_snapshot_params()):
                p.copy_(v)
            for p, v in zip(model.parameters(), opt.get_snapshot_params()):
                p.copy_(v)
    return opt.get_snapshot_params(), opt.get_snapshot_gradient()


def test_scheduled_batch_sizes():
    r"""並びの長さ，最後の大きさ，総和．"""
    sizes = scheduled_batch_sizes(7311, 32)
    assert len(sizes) == 229 and sizes[-1] == 15 and sum(sizes) == 7311 and set(sizes[:-1]) == {32}
    assert scheduled_batch_sizes(50000, 128)[-1] == 80 and len(scheduled_batch_sizes(50000, 128)) == 391
    assert scheduled_batch_sizes(50000, 512)[-1] == 336
    assert scheduled_batch_sizes(12, 4) == [4, 4, 4]


@pytest.mark.parametrize("n,b", [(10, 4), (23, 5), (8, 8), (7, 10)])
def test_schedule_matches_loaders(n, b):
    r"""`CachedTensorLoader`（共通の学習ループのローダー）と Mushroom の分割が返す大きさの並びと一致する．"""
    loader = CachedTensorLoader(torch.zeros(n, 3), torch.zeros(n, dtype=torch.long), b, shuffle=True,
                                generator=torch.Generator().manual_seed(0))
    assert [len(t) for _, t in loader] == scheduled_batch_sizes(n, b)
    assert [len(c) for c in mushroom_train.split_into_batches(np.arange(n), b)] == scheduled_batch_sizes(n, b)


def test_equal_batches_match_asaisvrg():
    r"""全てのミニバッチが同じ大きさ（$ N = 24 $，$ B = 6 $）なら，既存の ASA-SVRG と同じ軌跡になる．"""
    X, y, m1, s1 = _problem(n=24)
    _, _, m2, s2 = _problem(n=24)
    z_a, g_a = _run(ASAISVRG, X, y, m1, s1, 6, 0.3, 4, pass_size=False)
    z_b, g_b = _run(ASASVRGBatchWeighted, X, y, m2, s2, 6, 0.3, 4, pass_size=True)
    for a, b in zip(z_a + g_a, z_b + g_b):
        assert torch.allclose(a, b, rtol=0, atol=1e-12)


def test_unequal_batches_give_full_gradient_when_fixed():
    r"""$ \eta = 0 $（パラメータを動かさない）では，重み付きの $ {\mathbf g} $ は全勾配に一致し，既存の ASA-SVRG は一致しない．"""
    X, y, m1, s1 = _problem(n=23)
    full = _grads(m1, X, y)
    _, g_w = _run(ASASVRGBatchWeighted, X, y, m1, s1, 10, 0.0, 1, pass_size=True)
    assert all(torch.allclose(a, b, rtol=0, atol=1e-14) for a, b in zip(g_w, full))
    _, _, m2, s2 = _problem(n=23)
    _, g_u = _run(ASAISVRG, X, y, m2, s2, 10, 0.0, 1, pass_size=False)
    assert max(float(torch.max(torch.abs(a - b))) for a, b in zip(g_u, full)) > 1e-6


def test_slide_example_weights():
    r"""スライドの例（データ4件，大きさ3と1）：重み付きでは各データの割合が 1/4，既存では最後の1件が 1/2．"""
    model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    per_sample = [1.0, 2.0, 3.0, 10.0]
    for cls, expected in ((ASASVRGBatchWeighted, np.mean(per_sample)),
                          (ASAISVRG, 0.5 * np.mean(per_sample[:3]) + 0.5 * per_sample[3])):
        opt = cls(model.parameters(), lr=0.0, K=2, **({"n_train": 4, "batch_size": 3} if cls is ASASVRGBatchWeighted else {}))
        opt.begin_epoch()
        for grads in (per_sample[:3], per_sample[3:]):
            model.weight.grad = torch.full_like(model.weight, float(np.mean(grads)))
            opt.step([torch.zeros_like(model.weight)])
        opt.end_epoch()
        assert opt.get_snapshot_gradient()[0].item() == pytest.approx(expected, abs=1e-15)


def test_schedule_default_equals_explicit_and_guards():
    r"""`batch_size` の省略時（並びを使う）と指定時が同じ結果になり，$ K $ を超えるステップと $ K $ の不一致は止まる．"""
    X, y, m1, s1 = _problem(n=23)
    _, _, m2, s2 = _problem(n=23)
    z_a, g_a = _run(ASASVRGBatchWeighted, X, y, m1, s1, 5, 0.2, 3, pass_size=True)
    z_b, g_b = _run(ASASVRGBatchWeighted, X, y, m2, s2, 5, 0.2, 3, pass_size=False, n_train=23, batch_size=5)
    for a, b in zip(z_a + g_a, z_b + g_b):
        assert torch.equal(a, b)
    model = torch.nn.Linear(1, 1, dtype=torch.float64)
    with pytest.raises(AssertionError):
        ASASVRGBatchWeighted(model.parameters(), lr=0.1, K=3, n_train=23, batch_size=5)
    opt = ASASVRGBatchWeighted(model.parameters(), lr=0.1, K=1, n_train=4, batch_size=4)
    opt.begin_epoch()
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    opt.step([torch.zeros_like(p) for p in model.parameters()])
    with pytest.raises(AssertionError):
        opt.step([torch.zeros_like(p) for p in model.parameters()])


def test_cifar_registration_and_tasks():
    r"""CIFAR-10 のスクリプト：手法の登録（$ N = 50000 $，$ B $ の並び）と，既存の試行の対応．"""
    import vr_image_training
    cifar_train.register_batch_weighted(128)
    factory = vr_image_training.VARIANCE_REDUCED_OPTIMIZER_CLASSES["ASA_SVRG_batch_weighted"]
    model = torch.nn.Linear(2, 1)
    opt = factory(model.parameters(), lr=0.001, K=391)
    assert opt._schedule[-1] == 80 and sum(opt._schedule) == 50000
    assert "ASA_SVRG_batch_weighted" not in vr_image_training.FULL_GRADIENT_METHODS
    tasks = cifar_train.build_tasks([t[0] for t in cifar_train.TARGETS], cifar_train.DEFAULT_METHODS,
                                    cifar_train.SEEDS, None, "/tmp/x")
    assert len(tasks) == 20
    names = {t["existing_run"] for t in tasks}
    assert "ex004_appb_cifar10_alexnet_layernorm/ASAI_SVRG/inner_snapshot_lr0.001_bs512_lambda0.0005_epochs192" in names
    for t in tasks:
        assert os.path.isdir(os.path.join(_REVIEW_ROOT, "outputs", t["existing_run"], str(t["seed"])))


def test_mushroom_tasks():
    r"""Mushroom のタスクの数とディレクトリ名．"""
    tasks = mushroom_train.build_tasks(mushroom_train.METHODS, mushroom_train.INNER_STARTS,
                                       mushroom_train.BATCH_SIZES, mushroom_train.ETA_FACTORS,
                                       mushroom_train.SEEDS, 100, "/tmp/x")
    assert len(tasks) == 2 * 2 * 4 * 2 * 5
    assert tasks[0]["target_dir"].endswith("ASA_SVRG/inner_snapshot_bs32_eta0.99_3L_epochs100/0")
