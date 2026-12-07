r"""
ex023（近似誤差の比が大きくなったら学習率を下げる ASA-SVRG）のテスト．

- タスクの構成（対象ごとの τ，γ，外側ループ数）と判定（最初の外側ループは判定しない，非有限は下げる）．
- 小さな偽のデータで学習ループを通し，学習率の下げ方と勾配の計算回数が記録どおりであること．
- 学習率を一度も下げない場合，ex021 の受理だけの学習（棄却なし）と同じ記録になること．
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
_EX023_DIR = os.path.join(_PROGRAMS, "ex023_cifar10_alexnet_monitored_lr_decay")
sys.path.insert(0, os.path.join(_PROGRAMS, "common"))

from cached_loader import CachedTensorLoader  # noqa: E402


def _import_train(directory: str):
    r"""
    概要: 実験ディレクトリの `train.py` を読み込む．同じ名前のモジュールを一時的に退避する．
    引数: directory (str)．
    戻り値: module．
    """
    names = ("data", "model", "train", "asa_svrg_guarded")
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, directory)
    try:
        module = importlib.import_module("train")
        # 学習ループ内の遅延 import が同じディレクトリのモジュールを使うよう，読み込んだものを保持する
        module._LOCAL_OPTIMIZER = importlib.import_module("asa_svrg_guarded")
    finally:
        sys.path.remove(directory)
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)
    return module


decay_train = _import_train(_EX023_DIR)
guarded_train = _import_train(_EX021_DIR)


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


def _run(module, runner_name: str, task: dict, monkeypatch):
    r"""
    概要: 学習ループを小さな問題で実行し，記録を返す．
    引数: module．`train.py` のモジュール．runner_name (str)．学習ループの関数名．task (dict)．monkeypatch．
    戻り値: (logger (ResultLogger), summary (dict))．
    """
    from machine_learning_utils import ResultLogger
    monkeypatch.setattr(module, "_build_model", lambda seed: (torch.manual_seed(seed), _TinyNet())[1])
    monkeypatch.setitem(sys.modules, "asa_svrg_guarded", module._LOCAL_OPTIMIZER)
    logger = ResultLogger()
    logger.set_names(*module.METRIC_NAMES)
    summary = getattr(module, runner_name)(task, _tiny_problem(), torch.device("cpu"), logger)
    return logger, summary


def test_build_tasks():
    r"""
    概要: 全条件のタスク数と保存先の名前を確認する．
    引数: なし
    戻り値: なし
    """
    tasks = decay_train.build_tasks(["bs32", "bs128"], None, decay_train.GAMMAS, decay_train.SEEDS, None, "/out")
    assert len(tasks) == (2 * 2 + 1 * 2) * 5
    bs32 = [t for t in tasks if t["target"] == "bs32"]
    bs128 = [t for t in tasks if t["target"] == "bs128"]
    assert {t["run_config"]["epochs"] for t in bs32} == {18}
    assert {t["run_config"]["epochs"] for t in bs128} == {48}
    assert {t["tau"] for t in bs128} == {0.3}
    names = {os.path.relpath(t["target_dir"], "/out") for t in tasks}
    assert ("ASA_SVRG_monitored_decay/inner_snapshot_lr0.001_bs32_lambda0.0005_tau0.5_gamma0.7_epochs18/4"
            in names)


def test_should_decay():
    r"""
    概要: 判定の境界・最初の外側ループ・非有限の扱いを確認する．
    引数: なし
    戻り値: なし
    """
    assert not decay_train.should_decay({"ratio": 0.9}, 0.3, check_enabled=False)
    assert not decay_train.should_decay({"ratio": 0.3}, 0.3, check_enabled=True)
    assert decay_train.should_decay({"ratio": 0.31}, 0.3, check_enabled=True)
    assert decay_train.should_decay({"ratio": float("nan")}, 0.3, check_enabled=True)


@pytest.mark.parametrize("gamma", [0.5, 0.7])
def test_decays_every_pass_with_zero_tau(tmp_path, monkeypatch, gamma):
    r"""
    概要: τ = 0 では2回目以降の外側ループの後に毎回学習率が γ 倍になり，外側ループは捨てずに進むこと．
    引数: tmp_path，monkeypatch．gamma (float)．
    戻り値: なし
    """
    task = {"method": decay_train.METHOD, "tau": 0.0, "gamma": gamma, "seed": 0, "target_dir": str(tmp_path),
            "run_config": {"learning_rate": 0.05, "batch_size": 32, "epochs": 5}}
    logger, summary = _run(decay_train, "run_monitored_decay", task, monkeypatch)
    decayed = logger["decayed"]
    assert decayed == [False, False, True, True, True, True]
    assert summary["num_decays"] == 4
    assert logger["oracle_calls"] == [2 * 70 * i for i in range(6)]
    # 記録の学習率はその外側ループで使った値である．
    expected = [0.05, 0.05, 0.05] + [0.05 * gamma ** k for k in range(1, 4)]
    assert logger["learning_rate"] == pytest.approx(expected)
    assert summary["final_lr"] == pytest.approx(0.05 * gamma ** 4)
    # 捨てないので，スナップショットは毎回変わる（学習損失が全て異なる）．
    assert len(set(logger["train_loss"])) == 6
    assert np.isnan(logger["monitor_ratio"][0])
    assert logger["monitor_ratio"][1] == pytest.approx(1.0, abs=1e-6)


def test_no_decay_matches_ex021_accept_only(tmp_path, monkeypatch):
    r"""
    概要: τ が十分大きく学習率を一度も下げない場合，ex021 の学習ループ（棄却なし）と同じ記録になること．
    引数: tmp_path，monkeypatch．
    戻り値: なし
    """
    base = {"seed": 0, "target_dir": str(tmp_path), "run_config": {"learning_rate": 0.05, "batch_size": 32, "epochs": 4}}
    decay_log, decay_summary = _run(decay_train, "run_monitored_decay",
                                    {**base, "method": decay_train.METHOD, "tau": 1e9, "gamma": 0.5}, monkeypatch)
    guard_log, _ = _run(guarded_train, "run_guarded", {**base, "method": "ASA_SVRG_guard_restart", "tau": 1e9},
                        monkeypatch)
    assert decay_summary["num_decays"] == 0
    for key in ("oracle_calls", "train_loss", "test_accuracy", "approx_error", "monitor_ratio"):
        np.testing.assert_allclose(decay_log[key], guard_log[key], rtol=0, atol=0, equal_nan=True)
