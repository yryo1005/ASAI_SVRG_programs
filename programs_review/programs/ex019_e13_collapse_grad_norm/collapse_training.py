r"""
E13 実験B（`実験指示E13.md` 4節）：学習が崩れた NFG-SVRG の勾配のノルムを記録する学習ループ．

学習の計算は `common/vr_image_training.py` の関数（`train_epoch`，`iteration`，`compute_full_gradient_and_metrics`，
`compute_approx_error`，`compute_gradient_statistics`，`_initial_snapshot_gradient`，`_end_outer_loop`）をそのまま使い，
`run_variance_reduced` と同じ順序で呼ぶ．次の記録だけを加える（外側ループごと）．

| キー | 量 |
|---|---|
| `avg_grad_norm_sq` | $ \|\bar{\mathbf g}_{s}\|^{2} $（次の外側ループで使うスナップショットの勾配．SVRG では全勾配） |
| `inner_stoch_grad_norm_sq_mean` | 内側ループの確率的勾配 $ \|\nabla f_{B}({\mathbf w}^{k})\|^{2} $ の $ k $ にわたる平均 |
| `inner_corrected_grad_norm_sq_mean` | 内側ループの修正勾配 $ {\mathbf v}^{k} = \nabla f_{B}({\mathbf w}^{k}) - \nabla f_{B}({\mathbf z}_{s}) + {\mathbf g}_{s} $（実際の更新方向）の $ \|{\mathbf v}^{k}\|^{2} $ の平均 |
| `param_norm_sq` | $ \|{\mathbf z}_{s}\|^{2} $ |
| `train_accuracy` | 学習用データの精度（全勾配と同じ走査で求める） |
| `test_pred_hist` | テスト用データの予測クラスの度数（10クラス．テストの評価と同じ走査で求める） |

既存の項目（`full_grad_norm_sq`，`approx_error`，`approx_cos` など）は名前も計算も変えない．

軌跡を変えないための実装：

- 内側ループの量は，`optimizer` を包む `RecordingOptimizer` の `step` で，元の `step` を呼ぶ直前に `.grad`，
  スナップショットでの勾配，`optimizer.state[p]["snapshot_gradient"]` を読み出して計算する（書き換えない）．
  $ {\mathbf v}^{k} $ は `NFGSVRG.step`・`SVRG.step` と同じ式 `p.grad - g_snap + g_s` で求める．
- 学習用・テスト用のデータを追加で走査しない（ローダーのシャッフルの乱数を消費しない）．`train_accuracy` は全勾配の計算の走査，
  予測クラスの度数はテストの評価の走査で，同じ順序で同じ演算を行って求める．
- モデルの `train()`／`eval()` は切り替えない（既存の学習ループと同じく，常に学習の状態のまま）．AlexNet（LayerNorm）は
  Dropout を持たないため，順伝播は乱数を消費しない．
"""

import os
import time

import numpy as np
import torch
from tqdm import tqdm

from vr_image_training import (FULL_GRADIENT_METHODS, INNER_STARTS, METRIC_NAMES, VARIANCE_REDUCED_OPTIMIZER_CLASSES,
                               OmegaAccumulator, _initial_snapshot_gradient, _save_if_best, compute_approx_error,
                               compute_gradient_statistics, set_model_params, train_epoch)
import vr_image_training

NUM_CLASSES = 10
EXTRA_METRIC_NAMES = (
    "avg_grad_norm_sq",
    "inner_stoch_grad_norm_sq_mean",
    "inner_corrected_grad_norm_sq_mean",
    "param_norm_sq",
    "train_accuracy",
    "test_pred_hist",
)
ALL_METRIC_NAMES = METRIC_NAMES + EXTRA_METRIC_NAMES
assert len(set(ALL_METRIC_NAMES)) == len(ALL_METRIC_NAMES)


def norm_sq64(tensors) -> float:
    r"""
    概要: テンソル列のノルムの2乗を float64 で計算する．
    引数: tensors (iterable of torch.Tensor)．
    戻り値: value (float)．
    """
    return float(sum(torch.sum(t.detach().double() ** 2).item() for t in tensors))


class RecordingOptimizer:
    r"""
    概要: SVRG 系の Optimizer を包み，`step` の直前に内側ループの確率的勾配と修正勾配のノルムの2乗を記録する．
        `zero_grad` と `step` 以外の属性は元の Optimizer に委ねる．パラメータと状態は読み出すだけである．
    """

    def __init__(self, optimizer):
        r"""
        概要: 初期化する．
        引数: optimizer (torch.optim.Optimizer)．`SVRG`，`NFGSVRG` など（`state[p]["snapshot_gradient"]` を持つ）．
        戻り値: なし
        """
        self.optimizer = optimizer
        self.reset()

    def __getattr__(self, name):
        r"""
        概要: 未定義の属性を元の Optimizer から取り出す．
        引数: name (str)．
        戻り値: 属性の値．
        """
        return getattr(self.optimizer, name)

    def reset(self) -> None:
        r"""
        概要: 外側ループの開始時に加算の状態を空にする．
        引数: なし
        戻り値: なし
        """
        self.stoch_sum = 0.0
        self.corrected_sum = 0.0
        self.count = 0

    def zero_grad(self, *args, **kwargs) -> None:
        r"""
        概要: 元の Optimizer の `zero_grad` を呼ぶ．
        引数: 元の `zero_grad` と同じ．
        戻り値: なし
        """
        self.optimizer.zero_grad(*args, **kwargs)

    @torch.no_grad()
    def step(self, grad_at_snapshot) -> None:
        r"""
        概要: 確率的勾配 $ \nabla f_{B}({\mathbf w}^{k}) $（各パラメータの `.grad`）と修正勾配
            $ {\mathbf v}^{k} = \nabla f_{B}({\mathbf w}^{k}) - \nabla f_{B}({\mathbf z}_{s}) + {\mathbf g}_{s} $ の
            ノルムの2乗を加えてから，元の `step` を呼ぶ．
        引数: grad_at_snapshot (list of torch.Tensor)．スナップショットでの同じミニバッチの確率的勾配．
        戻り値: なし
        """
        stoch, corrected, idx = 0.0, 0.0, 0
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                g_s = self.optimizer.state[p]["snapshot_gradient"]
                v = p.grad - grad_at_snapshot[idx] + g_s
                stoch += torch.sum(p.grad.double() ** 2).item()
                corrected += torch.sum(v.double() ** 2).item()
                idx += 1
        self.stoch_sum += stoch
        self.corrected_sum += corrected
        self.count += 1
        self.optimizer.step(grad_at_snapshot)

    def means(self) -> tuple:
        r"""
        概要: 外側ループの内側ループにわたる平均を返す．
        引数: なし
        戻り値: (stoch_mean, corrected_mean) (tuple of float)．加算した点が無い場合は NaN．
        """
        if self.count == 0:
            return float("nan"), float("nan")
        return self.stoch_sum / self.count, self.corrected_sum / self.count


def evaluate_epoch_with_histogram(model, dataloader, loss_func, metrics_func, reg_lambda) -> dict:
    r"""
    概要: `vr_image_training.evaluate_epoch` と同じ走査・同じ演算で損失・精度・正解数を求め，同じ出力から予測クラスの
        度数も数える．
    引数: `vr_image_training.evaluate_epoch` と同じ．
    戻り値: metrics (dict)．`evaluate_epoch` の値に `hist`（list of int，長さ `NUM_CLASSES`）を加えたもの．
    """
    total_metrics, total_count, total_correct = {}, 0, 0
    hist = torch.zeros(NUM_CLASSES, dtype=torch.long)
    with torch.no_grad():
        for inputs, teacher_signals in dataloader:
            outputs = model(inputs)
            loss = loss_func(outputs, teacher_signals, model, reg_lambda)
            batch_metrics = metrics_func(outputs, teacher_signals)
            batch_metrics["loss"] = loss.item()
            pred = torch.argmax(outputs, dim=-1)
            total_correct += int((pred == teacher_signals).sum().item())
            hist += torch.bincount(pred.cpu(), minlength=NUM_CLASSES)[:NUM_CLASSES]
            batch_size = inputs.shape[0]
            for key, value in batch_metrics.items():
                total_metrics[key] = total_metrics.get(key, 0.0) + value * batch_size
            total_count += batch_size
    metrics = {key: value / total_count for key, value in total_metrics.items()}
    metrics["correct"] = total_correct
    metrics["hist"] = [int(v) for v in hist]
    return metrics


def end_outer_loop_with_norms(method, optimizer, snapshot_model, train_loader, problem):
    r"""
    概要: `vr_image_training._end_outer_loop` と同じ計算を行い，次の外側ループで使うスナップショットの勾配のノルムの2乗も返す．
    引数: `vr_image_training._end_outer_loop` と同じ．
    戻り値: (train_metrics, approx_error, full_norm_sq, approx_cos, avg_grad_norm_sq) (tuple)．
    """
    train_metrics, approx_error, full_norm_sq, approx_cos = vr_image_training._end_outer_loop(
        method, optimizer, snapshot_model, train_loader, problem)
    return train_metrics, approx_error, full_norm_sq, approx_cos, norm_sq64(optimizer.get_snapshot_gradient())


def run_variance_reduced_with_norms(method, inner_start, target_dir, problem, run_config, device, seed, logger) -> None:
    r"""
    概要: `vr_image_training.run_variance_reduced` と同じ順序で同じ計算を行い，`EXTRA_METRIC_NAMES` の量も記録する．
    引数: `vr_image_training.run_variance_reduced` と同じ．`logger` には `ALL_METRIC_NAMES` を登録しておく．
    戻り値: なし
    """
    assert method in VARIANCE_REDUCED_OPTIMIZER_CLASSES
    assert inner_start in INNER_STARTS
    eta, batch_size, epochs = run_config["learning_rate"], run_config["batch_size"], run_config["epochs"]
    loss_func, metrics_func, reg_lambda = problem["loss_func"], problem["metrics_func"], problem["reg_lambda"]

    train_loader, test_loader = problem["load_dataloader"](seed=seed, batch_size=batch_size, device=device)
    N_train = len(train_loader.dataset)
    K = len(train_loader)
    model = problem["build_model"](seed).to(device)
    snapshot_model = problem["build_model"](seed).to(device)
    optimizer = VARIANCE_REDUCED_OPTIMIZER_CLASSES[method](model.parameters(), lr=eta, K=K)
    recorder = RecordingOptimizer(optimizer)
    rng = np.random.default_rng(seed)
    oracle_calls = 0

    snapshot_grad, true_full_grad_0, train_metrics_0 = _initial_snapshot_gradient(
        method, optimizer, snapshot_model, train_loader, problem)
    approx_error_0 = compute_approx_error(snapshot_grad, true_full_grad_0)
    full_norm_sq_0, approx_cos_0 = compute_gradient_statistics(snapshot_grad, true_full_grad_0)
    test_metrics = evaluate_epoch_with_histogram(snapshot_model, test_loader, loss_func, metrics_func, reg_lambda)
    logger(0, oracle_calls, 0.0, train_metrics_0["loss"], test_metrics["accuracy"], approx_error_0,
           test_metrics["correct"], full_norm_sq_0, approx_cos_0, False, float("nan"), float("nan"),
           norm_sq64(snapshot_grad), float("nan"), float("nan"), norm_sq64(snapshot_model.parameters()),
           train_metrics_0["accuracy"], test_metrics["hist"])
    best_accuracy = _save_if_best(snapshot_model, test_metrics["accuracy"], -1.0, target_dir)

    if method in FULL_GRADIENT_METHODS:
        optimizer.set_snapshot_gradient(snapshot_grad)
        oracle_calls += N_train

    elapsed_time = 0.0
    desc_prefix = f"{method} {inner_start} bs={batch_size} seed={seed}"
    for epoch_index in tqdm(range(1, epochs + 1), desc=desc_prefix, leave=False):
        start_time = time.time()
        optimizer.begin_epoch(rng)
        recorder.reset()
        omega = OmegaAccumulator() if run_config.get("record_omega", True) else None
        train_epoch(model, train_loader, loss_func, reg_lambda, recorder, snapshot_model,
                    desc=f"{desc_prefix} ep{epoch_index}", omega=omega)
        oracle_calls += 2 * N_train

        optimizer.end_epoch()
        set_model_params(snapshot_model, optimizer.get_snapshot_params())
        omega_snapshot, omega_average = (omega.omega(optimizer.get_snapshot_params()) if omega is not None
                                         else (float("nan"), float("nan")))
        if inner_start == "snapshot":
            set_model_params(model, optimizer.get_snapshot_params())
        elapsed_time += time.time() - start_time

        start_time = time.time()
        train_metrics, approx_error, full_norm_sq, approx_cos, avg_norm_sq = end_outer_loop_with_norms(
            method, optimizer, snapshot_model, train_loader, problem)
        if method in FULL_GRADIENT_METHODS:
            oracle_calls += N_train
            elapsed_time += time.time() - start_time

        start_time = time.time()
        test_metrics = evaluate_epoch_with_histogram(snapshot_model, test_loader, loss_func, metrics_func, reg_lambda)
        elapsed_time += time.time() - start_time

        terminated = not np.isfinite(train_metrics["loss"])
        stoch_mean, corrected_mean = recorder.means()
        logger(epoch_index, oracle_calls, elapsed_time, train_metrics["loss"], test_metrics["accuracy"],
               approx_error, test_metrics["correct"], full_norm_sq, approx_cos, terminated,
               omega_snapshot, omega_average,
               avg_norm_sq, stoch_mean, corrected_mean, norm_sq64(snapshot_model.parameters()),
               train_metrics["accuracy"], test_metrics["hist"])
        best_accuracy = _save_if_best(snapshot_model, test_metrics["accuracy"], best_accuracy, target_dir)
        if terminated:
            break


def run_single_experiment(task: dict, problem: dict) -> None:
    r"""
    概要: `vr_image_training.run_single_experiment` と同じ手順で，`run_variance_reduced_with_norms` を用いて1つの試行を行う．
    引数: `vr_image_training.run_single_experiment` と同じ．
    戻り値: なし
    """
    import json

    from machine_learning_utils import ResultLogger, set_seed

    target_dir, run_config = task["target_dir"], task["run_config"]
    if vr_image_training.is_run_completed(target_dir, run_config["epochs"]):
        print(f"[skip] {target_dir}", flush=True)
        return
    os.makedirs(target_dir, exist_ok=True)
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(task["seed"])
    logger = ResultLogger()
    logger.set_names(*ALL_METRIC_NAMES)
    run_variance_reduced_with_norms(task["method"], task["inner_start"], target_dir, problem, run_config,
                                    device, task["seed"], logger)
    logger.save(os.path.join(target_dir, "log.json"))
    config = {
        "experiment": task["experiment"], "method": task["method"], "inner_start": task["inner_start"],
        "seed": task["seed"], **run_config, "reg_lambda": problem["reg_lambda"],
        "evaluation_point": "snapshot z_s", "sampling": "random_reshuffle",
        "terminated": bool(logger["terminated"][-1]), "recorded_epochs": len(logger["epoch"]) - 1,
        "target": task.get("target"), "existing_run": task.get("existing_run"),
        "extra_metrics": list(EXTRA_METRIC_NAMES),
        "environment": vr_image_training.environment_info(), **problem.get("config_extra", {}),
    }
    with open(os.path.join(target_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)
    print(f"[done] {target_dir}", flush=True)
