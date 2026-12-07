r"""
ex022（ミニバッチ32 での学習率の掃引）のタスク構築のテスト．
"""

import importlib.util
import os
import sys

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REVIEW_ROOT = os.path.dirname(_TESTS_DIR)
_EX_DIR = os.path.join(_REVIEW_ROOT, "programs", "ex022_cifar10_alexnet_bs32_lr_sweep")


def _load_train():
    r"""
    概要: ex022 の `train.py` をモジュールとして読み込む．
    引数: なし
    戻り値: module (module)．
    """
    sys.path.insert(0, os.path.join(_REVIEW_ROOT, "programs", "common"))
    spec = importlib.util.spec_from_file_location("ex022_train", os.path.join(_EX_DIR, "train.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_tasks_budget_and_dirs():
    r"""
    概要: 全条件のタスク数，#grad/N = 36 に揃えた外側ループ数，保存先の名前を確認する．
    引数: なし
    戻り値: なし
    """
    train = _load_train()
    tasks = train.build_tasks(train.LEARNING_RATES, train.METHODS, train.SEEDS, "/out")
    assert len(tasks) == 3 * 2 * 5
    for task in tasks:
        epochs = task["run_config"]["epochs"]
        cost_per_epoch = 3 if task["method"] == "SVRG" else 2
        assert epochs * cost_per_epoch == 36
        assert task["run_config"]["batch_size"] == 32
        assert task["inner_start"] == "snapshot"
    names = {os.path.relpath(t["target_dir"], "/out") for t in tasks}
    assert "SVRG/inner_snapshot_lr0.0005_bs32_lambda0.0005_epochs12/0" in names
    assert "ASAI_SVRG/inner_snapshot_lr0.000125_bs32_lambda0.0005_epochs18/4" in names


def test_dir_name_matches_ex004_naming():
    r"""
    概要: 学習率 0.001 の SVRG の条件名が ex004 の既存の条件名と一致すること（集計で同じ規則を使うため）．
    引数: なし
    戻り値: なし
    """
    train = _load_train()
    task = train.build_tasks([0.001], ["SVRG"], [0], "/out")[0]
    name = os.path.basename(os.path.dirname(task["target_dir"]))
    assert name == "inner_snapshot_lr0.001_bs32_lambda0.0005_epochs12"
    ex004_dir = os.path.join(_REVIEW_ROOT, "outputs", "ex004_appb_cifar10_alexnet_layernorm", "SVRG", name)
    if os.path.isdir(os.path.join(_REVIEW_ROOT, "outputs", "ex004_appb_cifar10_alexnet_layernorm")):
        assert os.path.isdir(ex004_dir)
