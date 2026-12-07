r"""
ex025（CIFAR-10）：平均勾配と平均パラメータを移動平均で更新し続ける分散削減法の学習．

内側・外側ループの区切りを持たず，毎ステップ
$ {\mathbf v}_{t} = \nabla f_{\mathcal B}({\mathbf w}_{t}) - \nabla f_{\mathcal B}(\bar{\mathbf z}_{t-1}) + \bar{\mathbf g}_{t-1} $ で更新し，
$ \bar{\mathbf z} $（パラメータの移動平均）と $ \bar{\mathbf g} $（勾配の移動平均）を同じ減衰率 $ \beta $ で更新する（`ema_vr.EMAVarianceReduced`）．
$ \beta $ は窓の長さ $ W $ エポックから $ 1-\beta = 1/(WK) $（$ K $ は1エポックのステップ数）で決める．

| ミニバッチ | 窓の長さ $ W $（エポック） | エポック |
|---:|---|---:|
| 128 | 0.25，1，4 | 48（#grad/N = 96） |

CIFAR-10（学習 50000 枚）・AlexNet（LayerNorm），学習率 0.001，`reg_lambda = 5e-4`，シード0〜4．
`data.py`，`model.py` は ex024 の複製である．1エポック（$ K $ ステップ，1ステップに勾配2回）を勾配の計算回数 $ 2N $ と数える．
1エポックごとに，$ \bar{\mathbf z} $ で学習損失・テスト精度と診断用の全勾配（勾配の計算回数には数えない）を，
$ {\mathbf w} $ で学習損失・テスト精度を記録する．

結果は `outputs/ex025_cifar10_alexnet_ema_vr/EMA_VR/ema_lr0.001_bs128_lambda0.0005_window{W}_epochs48/{seed}/` に保存する．

実行例（`programs_review/programs` から）:
    python ex025_cifar10_alexnet_ema_vr/train.py --workers 15
    python ex025_cifar10_alexnet_ema_vr/train.py --windows 1 --seeds 0 --epochs 2 --output-root ../outputs/_verify/ex025
"""

import argparse
import itertools
import json
import multiprocessing
import os
import sys
import time
import traceback

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROGRAMS_DIR = os.path.dirname(_THIS_DIR)
_REVIEW_ROOT = os.path.dirname(_PROGRAMS_DIR)
sys.path.insert(0, os.path.join(_PROGRAMS_DIR, "common"))
sys.path.insert(0, _THIS_DIR)

EXPERIMENT_NAME = "ex025_cifar10_alexnet_ema_vr"
OUTPUT_ROOT = os.path.join(_REVIEW_ROOT, "outputs", EXPERIMENT_NAME)
METHOD = "EMA_VR"
LEARNING_RATE = 0.001
REG_LAMBDA = 5e-4
BATCH_SIZE = 128
EPOCHS = 48
SEEDS = [0, 1, 2, 3, 4]
WINDOWS = [0.25, 1.0, 4.0]
NORM_TYPE = "layernorm"
MAX_ROUNDS = 3

METRIC_NAMES = (
    "epoch",
    "oracle_calls",
    "elapsed_time",
    "train_loss",
    "test_accuracy",
    "approx_error",
    "test_correct",
    "full_grad_norm_sq",
    "approx_cos",
    "terminated",
    "monitor_ratio",
    "noise_ratio",
    "predicted_ratio",
    "w_train_loss",
    "w_test_accuracy",
)


def condition_name(window: float, batch_size: int, epochs: int) -> str:
    r"""
    概要: 条件のディレクトリ名を返す．
    引数: window (float)．窓の長さ（エポック）．batch_size (int)．epochs (int)．
    戻り値: name (str)．
    """
    return f"ema_lr{LEARNING_RATE}_bs{batch_size}_lambda{REG_LAMBDA}_window{window}_epochs{epochs}"


def build_tasks(windows: list, seeds: list, epochs: int, output_root: str) -> list:
    r"""
    概要: 全ての (窓の長さ, シード) のタスクを作る．
    引数: windows (list of float)．seeds (list of int)．epochs (int)．output_root (str)．
    戻り値: tasks (list of dict)．
    """
    tasks = []
    for window, seed in itertools.product(windows, seeds):
        tasks.append({
            "experiment": EXPERIMENT_NAME, "method": METHOD, "window": float(window), "seed": seed,
            "run_config": {"learning_rate": LEARNING_RATE, "batch_size": BATCH_SIZE, "epochs": epochs},
            "target_dir": os.path.join(output_root, METHOD, condition_name(float(window), BATCH_SIZE, epochs), str(seed)),
        })
    return tasks


def _build_model(seed: int):
    r"""
    概要: 指定したシードでモデルを初期化する．
    引数: seed (int)．
    戻り値: model (torch.nn.Module)．
    """
    from model import AlexNetCIFARNorm, load_model
    return load_model(AlexNetCIFARNorm, seed=seed, norm_type=NORM_TYPE)


def full_gradient_with_second_moment(model, dataloader, loss_func, metrics_func, reg_lambda) -> tuple:
    r"""
    概要: 学習データ全体の勾配 $ \nabla f({\mathbf z}) $，損失・精度の平均と，ミニバッチ勾配の分散のトレース
        $ \hat\sigma_{B}^{2} = \frac{K}{K-1}\bigl(\frac{1}{N}\sum_{k}|{\mathcal B}^{k}|\,\|\nabla f_{{\mathcal B}^{k}}({\mathbf z})\|^{2} - \|\nabla f({\mathbf z})\|^{2}\bigr) $ を求める．
    引数: model (torch.nn.Module)．dataloader (CachedTensorLoader)．loss_func，metrics_func (callable)．reg_lambda (float)．
    戻り値: (grads (list of torch.Tensor)，metrics (dict，`loss`・`accuracy`)，noise_var (float))．
    """
    import torch
    sums = [torch.zeros_like(p) for p in model.parameters()]
    second, totals, count, num_batches = 0.0, {}, 0, 0
    for inputs, teacher in dataloader:
        size = inputs.shape[0]
        model.zero_grad()
        outputs = model(inputs)
        loss = loss_func(outputs, teacher, model, reg_lambda)
        loss.backward()
        batch_grads = [p.grad.detach() for p in model.parameters()]
        torch._foreach_add_(sums, batch_grads, alpha=size)
        second += size * float(torch.sum(torch.stack(torch._foreach_norm(batch_grads)).double() ** 2).item())
        metrics = metrics_func(outputs, teacher)
        metrics["loss"] = loss.item()
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value * size
        count += size
        num_batches += 1
    grads = [s / count for s in sums]
    full_sq = float(torch.sum(torch.stack(torch._foreach_norm(grads)).double() ** 2).item())
    noise_var = max(second / count - full_sq, 0.0) * num_batches / max(num_batches - 1, 1)
    return grads, {k: v / count for k, v in totals.items()}, noise_var


def _evaluate(optimizer, model, snapshot_model, train_loader, test_loader, problem) -> dict:
    r"""
    概要: 平均パラメータ $ \bar{\mathbf z} $ での学習損失・テスト精度・全勾配の診断と，現在のパラメータ $ {\mathbf w} $ での学習損失・テスト精度を求める．
    引数: optimizer (EMAVarianceReduced)．model，snapshot_model (torch.nn.Module)．$ {\mathbf w} $ と $ \bar{\mathbf z} $ を保持する．
        train_loader，test_loader (CachedTensorLoader)．problem (dict)．
    戻り値: result (dict)．
    """
    from vr_image_training import compute_approx_error, compute_gradient_statistics, evaluate_epoch
    loss_func, metrics_func, reg_lambda = problem["loss_func"], problem["metrics_func"], problem["reg_lambda"]
    true_grad, train_metrics, noise_var = full_gradient_with_second_moment(snapshot_model, train_loader, loss_func,
                                                                          metrics_func, reg_lambda)
    avg_grad = optimizer.get_average_gradient()
    full_sq, cos = compute_gradient_statistics(avg_grad, true_grad)
    error = compute_approx_error(avg_grad, true_grad)
    test_z = evaluate_epoch(snapshot_model, test_loader, loss_func, metrics_func, reg_lambda)
    train_w = evaluate_epoch(model, train_loader, loss_func, metrics_func, reg_lambda)
    test_w = evaluate_epoch(model, test_loader, loss_func, metrics_func, reg_lambda)
    noise_ratio = noise_var / full_sq if full_sq > 0 else float("nan")
    beta = optimizer.beta
    return {"train_loss": train_metrics["loss"], "test_accuracy": test_z["accuracy"], "test_correct": test_z["correct"],
            "approx_error": error, "full_grad_norm_sq": full_sq, "approx_cos": cos,
            "monitor_ratio": error / full_sq if full_sq > 0 else float("nan"), "noise_ratio": noise_ratio,
            "predicted_ratio": noise_ratio * (1.0 - beta) / (1.0 + beta),
            "w_train_loss": train_w["loss"], "w_test_accuracy": test_w["accuracy"]}


def _log_row(logger, epoch: int, oracle_calls: int, elapsed: float, ev: dict, terminated: bool) -> None:
    r"""
    概要: 1エポックの記録を `logger` に加える．
    引数: logger (ResultLogger)．epoch (int)．oracle_calls (int)．elapsed (float)．ev (dict)．`_evaluate` の戻り値．terminated (bool)．
    戻り値: なし
    """
    logger(epoch, oracle_calls, elapsed, ev["train_loss"], ev["test_accuracy"], ev["approx_error"], ev["test_correct"],
           ev["full_grad_norm_sq"], ev["approx_cos"], terminated, ev["monitor_ratio"], ev["noise_ratio"],
           ev["predicted_ratio"], ev["w_train_loss"], ev["w_test_accuracy"])


def _save_if_best(model, accuracy: float, best: float, target_dir: str) -> float:
    r"""
    概要: テスト精度が過去最高を更新した場合，モデルの重みを保存する．
    引数: model (torch.nn.Module)．accuracy (float)．best (float)．target_dir (str)．
    戻り値: best (float)．更新後の最高精度．
    """
    import torch
    if accuracy > best:
        torch.save(model.state_dict(), os.path.join(target_dir, "best_model.pth"))
        return accuracy
    return best


def run_ema_vr(task: dict, problem: dict, device, logger) -> dict:
    r"""
    概要: 移動平均版の分散削減法で学習し，1エポックごとの記録を `logger` に加える．保存する重みは $ \bar{\mathbf z} $ である．
    引数: task (dict)．`window`，`seed`，`target_dir`，`run_config` を含む．problem (dict)．`load_dataloader`，
        `loss_func`，`metrics_func`，`reg_lambda` を含む．device (torch.device)．logger (ResultLogger)．
    戻り値: summary (dict)．`beta`，`steps_per_epoch`（$ K $），`N_train`（データ数）．
    """
    from ema_vr import EMAVarianceReduced, beta_from_window
    from tqdm import tqdm
    from vr_image_training import train_epoch

    eta, batch_size, epochs = (task["run_config"][k] for k in ("learning_rate", "batch_size", "epochs"))
    seed, window, target_dir = task["seed"], task["window"], task["target_dir"]
    train_loader, test_loader = problem["load_dataloader"](seed=seed, batch_size=batch_size, device=device)
    N_train, K = len(train_loader.dataset), len(train_loader)
    beta = beta_from_window(window, K)
    model = _build_model(seed).to(device)
    snapshot_model = _build_model(seed).to(device)
    optimizer = EMAVarianceReduced(model.parameters(), snapshot_model.parameters(), lr=eta, beta=beta)

    ev = _evaluate(optimizer, model, snapshot_model, train_loader, test_loader, problem)
    _log_row(logger, 0, 0, 0.0, ev, False)
    best = _save_if_best(snapshot_model, ev["test_accuracy"], -1.0, target_dir)
    oracle_calls, elapsed = 0, 0.0
    desc = f"ema W={window} bs={batch_size} seed={seed}"
    for index in tqdm(range(1, epochs + 1), desc=desc, leave=False):
        start = time.time()
        train_epoch(model, train_loader, problem["loss_func"], problem["reg_lambda"], optimizer, snapshot_model,
                    desc=f"{desc} epoch{index}")
        oracle_calls += 2 * N_train
        elapsed += time.time() - start
        ev = _evaluate(optimizer, model, snapshot_model, train_loader, test_loader, problem)
        terminated = not (np.isfinite(ev["train_loss"]) and np.isfinite(ev["w_train_loss"]))
        _log_row(logger, index, oracle_calls, elapsed, ev, terminated)
        best = _save_if_best(snapshot_model, ev["test_accuracy"], best, target_dir)
        if terminated:
            break
    return {"beta": beta, "steps_per_epoch": K, "N_train": N_train}


def run_single_experiment(task: dict) -> None:
    r"""
    概要: 1つのタスクを学習し，`log.json` と `config.json` を保存する．正常に終了した結果があれば何もしない．
    引数: task (dict)．
    戻り値: なし
    """
    import torch
    from data import load_dataloader
    from machine_learning_utils import ResultLogger, set_seed
    from model import loss_func, metrics_func
    from vr_image_training import environment_info, is_run_completed

    target_dir = task["target_dir"]
    if is_run_completed(target_dir, task["run_config"]["epochs"]):
        print(f"[skip] {target_dir}", flush=True)
        return
    os.makedirs(target_dir, exist_ok=True)
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(task["seed"])
    problem = {"load_dataloader": load_dataloader, "loss_func": loss_func, "metrics_func": metrics_func,
               "reg_lambda": REG_LAMBDA}
    logger = ResultLogger()
    logger.set_names(*METRIC_NAMES)
    summary = run_ema_vr(task, problem, device, logger)
    logger.save(os.path.join(target_dir, "log.json"))
    config = {
        "experiment": EXPERIMENT_NAME, "method": task["method"], "window_epochs": task["window"], "seed": task["seed"],
        **task["run_config"], "reg_lambda": REG_LAMBDA, "dataset": "CIFAR-10", "model": "AlexNetCIFARNorm",
        "norm_type": NORM_TYPE, "evaluation_point": "EMA params z_bar（w も w_ の項目で記録）",
        "sampling": "random_reshuffle", "update": "v = grad_B(w) - grad_B(z_bar_prev) + g_bar_prev，Adam と同じ 1-beta^t の補正",
        "terminated": bool(logger["terminated"][-1]), "recorded_epochs": len(logger["epoch"]) - 1,
        **summary, "environment": environment_info(),
    }
    with open(os.path.join(target_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)
    print(f"[done] {target_dir}", flush=True)


def run_task(task: dict) -> bool:
    r"""
    概要: 1つのタスクを実行する（各プロセスで呼ぶ）．例外は表示して False を返す．
    引数: task (dict)．
    戻り値: success (bool)．
    """
    try:
        from e0_runner import _init_cuda
        _init_cuda()
        run_single_experiment(task)
        return True
    except Exception:  # noqa: BLE001
        print(f"[failed] {task['target_dir']}\n{traceback.format_exc()}", flush=True)
        return False


def parse_args() -> argparse.Namespace:
    r"""
    概要: コマンドライン引数を解釈する．
    引数: なし
    戻り値: args (argparse.Namespace)．
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--windows", nargs="+", type=float, default=WINDOWS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--output-root", default=OUTPUT_ROOT)
    parser.add_argument("--workers", type=int, default=15)
    return parser.parse_args()


def main() -> None:
    r"""
    概要: データのキャッシュを準備し，全てのタスクを1タスクごとに新しいプロセスで並列に実行する（未完了は最大3回まで再実行）．
    引数: なし
    戻り値: なし
    """
    from data import prepare_cache
    from vr_image_training import is_run_completed

    args = parse_args()
    prepare_cache()
    tasks = build_tasks(args.windows, args.seeds, args.epochs, os.path.abspath(args.output_root))
    num_workers = max(1, min(args.workers, len(tasks)))
    print(f"タスク数: {len(tasks)}，並列プロセス数: {num_workers}", flush=True)
    remaining = tasks
    for _ in range(MAX_ROUNDS):
        with multiprocessing.get_context("spawn").Pool(processes=min(num_workers, len(remaining)),
                                                       maxtasksperchild=1) as pool:
            pool.map(run_task, remaining, chunksize=1)
        remaining = [t for t in remaining if not is_run_completed(t["target_dir"], t["run_config"]["epochs"])]
        if not remaining:
            break
        print(f"未完了のタスク {len(remaining)} 件を再実行します．", flush=True)
    print("全ての学習が終了しました．" if not remaining else f"完了しなかったタスク: {[t['target_dir'] for t in remaining]}",
          flush=True)


if __name__ == "__main__":
    main()
