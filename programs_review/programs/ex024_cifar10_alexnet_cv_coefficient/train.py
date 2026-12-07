r"""
ex024（CIFAR-10）：制御変数の係数を近似誤差で調整する ASA-SVRG の学習．

内側ループの更新方向を $ {\mathbf v} = \nabla f_{\mathcal B}({\mathbf w}) - c(\nabla f_{\mathcal B}({\mathbf z}_{s}) - {\mathbf g}_{s}) $ とし，
係数を $ c = \sigma_{B}^{2}/(\sigma_{B}^{2} + \kappa\|{\mathbf e}_{s}\|^{2}) $ で決める（`asa_svrg_cv.ASASVRGCoefficient`）．
$ \sigma_{B}^{2} $ と $ \|{\mathbf e}_{s}\|^{2} $ は内側ループで計算済みのスナップショット点での勾配から求める（勾配の追加計算なし）．
求め方は lag（前の外側ループの厳密な値）と online（外側ループ途中の部分和による推定）の2通り，
$ \kappa $ は step（$ \kappa = 1 $）と pass（$ \kappa = K $，$ K $ は1外側ループのステップ数）の2通りである．
外側ループは常に受理し（$ {\mathbf z}_{s+1} = \bar{\mathbf z} $，$ {\mathbf g}_{s+1} = \bar{\mathbf g}^{K}/n^{K} $），学習率は変えない．

| 対象 | ミニバッチ | 求め方 | $ \kappa $ | 外側ループ |
|---|---:|---|---|---:|
| bs32 | 32 | lag，online | step，pass | 18（#grad/N = 36） |
| bs128 | 128 | online | step，pass | 48（#grad/N = 96） |

CIFAR-10（学習 50000 枚）・AlexNet（LayerNorm），学習率 0.001，`reg_lambda = 5e-4`，内側ループの開始点は snapshot，シード0〜4．
`asa_svrg_guarded.py`，`data.py`，`model.py` は ex023（元は ex021）の複製である．1つの外側ループを勾配の計算回数 $ 2N $ と数える．
診断のため，スナップショットでは既存の実験と同じく全勾配を別に計算する（勾配の計算回数には数えない）．

結果は `outputs/ex024_cifar10_alexnet_cv_coefficient/ASA_SVRG_cv_coefficient/inner_snapshot_lr0.001_bs{B}_lambda0.0005_{求め方}_kappa{step|pass}_epochs{外側ループ}/{seed}/` に保存する．

実行例（`programs_review/programs` から）:
    python ex024_cifar10_alexnet_cv_coefficient/train.py --workers 10
    python ex024_cifar10_alexnet_cv_coefficient/train.py --targets bs32 --rules online --kappas pass --seeds 0 \
        --epochs 3 --output-root ../outputs/_verify/ex024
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

EXPERIMENT_NAME = "ex024_cifar10_alexnet_cv_coefficient"
OUTPUT_ROOT = os.path.join(_REVIEW_ROOT, "outputs", EXPERIMENT_NAME)
METHOD = "ASA_SVRG_cv_coefficient"
LEARNING_RATE = 0.001
REG_LAMBDA = 5e-4
SEEDS = [0, 1, 2, 3, 4]
NORM_TYPE = "layernorm"
INNER_START = "snapshot"
KAPPAS = ["step", "pass"]
WARMUP = 10
# (対象, ミニバッチサイズ, 外側ループ数, 求め方の候補)
TARGETS = [
    ("bs32", 32, 18, ["lag", "online"]),
    ("bs128", 128, 48, ["online"]),
]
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
    "monitor_error_sq",
    "noise_ratio",
    "coef_mean",
    "coef_min",
    "coef_last",
)


def condition_name(batch_size: int, rule: str, kappa: str, epochs: int) -> str:
    r"""
    概要: 条件のディレクトリ名を返す．
    引数: batch_size (int)．rule (str)．"lag" または "online"．kappa (str)．"step" または "pass"．epochs (int)．外側ループ数．
    戻り値: name (str)．
    """
    return f"inner_{INNER_START}_lr{LEARNING_RATE}_bs{batch_size}_lambda{REG_LAMBDA}_{rule}_kappa{kappa}_epochs{epochs}"


def kappa_value(kappa: str, num_steps: int) -> float:
    r"""
    概要: $ \kappa $ の名前を値に直す．
    引数: kappa (str)．"step"（$ \kappa = 1 $）または "pass"（$ \kappa = K $）．num_steps (int)．1外側ループのステップ数 $ K $．
    戻り値: value (float)．
    """
    values = {"step": 1.0, "pass": float(num_steps)}
    assert kappa in values, f"kappa は {list(values)} のいずれか: {kappa}"
    return values[kappa]


def build_tasks(targets: list, rules, kappas: list, seeds: list, epochs, output_root: str) -> list:
    r"""
    概要: 全ての (対象, 求め方, κ, シード) のタスクを作る．
    引数: targets (list of str)．rules (list of str または None，None なら対象ごとの既定値)．kappas (list of str)．
        seeds (list of int)．epochs (int または None，None なら対象ごとの既定値)．output_root (str)．
    戻り値: tasks (list of dict)．
    """
    tasks = []
    for name, batch_size, default_epochs, default_rules in TARGETS:
        if name not in targets:
            continue
        n_epochs = default_epochs if epochs is None else epochs
        chosen_rules = default_rules if rules is None else rules
        for rule, kappa, seed in itertools.product(chosen_rules, kappas, seeds):
            tasks.append({
                "experiment": EXPERIMENT_NAME, "target": name, "method": METHOD, "rule": rule, "kappa": kappa,
                "seed": seed,
                "run_config": {"learning_rate": LEARNING_RATE, "batch_size": batch_size, "epochs": n_epochs},
                "target_dir": os.path.join(output_root, METHOD, condition_name(batch_size, rule, kappa, n_epochs),
                                           str(seed)),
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


def _evaluate_snapshot(optimizer, snapshot_model, train_loader, test_loader, problem) -> dict:
    r"""
    概要: スナップショットでの学習損失・テスト精度と，診断用の全勾配による近似誤差を計算する．
    引数: optimizer (ASASVRGCoefficient)．snapshot_model (torch.nn.Module)．train_loader，test_loader (CachedTensorLoader)．
        problem (dict)．`loss_func`，`metrics_func`，`reg_lambda`．
    戻り値: result (dict)．`train_loss`，`test_accuracy`，`test_correct`，`approx_error`，`full_grad_norm_sq`，`approx_cos`．
    """
    from vr_image_training import (compute_approx_error, compute_full_gradient_and_metrics,
                                   compute_gradient_statistics, evaluate_epoch)
    loss_func, metrics_func, reg_lambda = problem["loss_func"], problem["metrics_func"], problem["reg_lambda"]
    true_full_grad, train_metrics = compute_full_gradient_and_metrics(snapshot_model, train_loader, loss_func,
                                                                      metrics_func, reg_lambda)
    snapshot_grad = optimizer.get_snapshot_gradient()
    full_norm_sq, approx_cos = compute_gradient_statistics(snapshot_grad, true_full_grad)
    test_metrics = evaluate_epoch(snapshot_model, test_loader, loss_func, metrics_func, reg_lambda)
    return {"train_loss": train_metrics["loss"], "test_accuracy": test_metrics["accuracy"],
            "test_correct": test_metrics["correct"],
            "approx_error": compute_approx_error(snapshot_grad, true_full_grad),
            "full_grad_norm_sq": full_norm_sq, "approx_cos": approx_cos}


def _log_row(logger, epoch, oracle_calls, elapsed, ev, terminated, stats) -> None:
    r"""
    概要: 1つの外側ループの記録を `logger` に加える．
    引数: logger (ResultLogger)．epoch (int)．oracle_calls (int)．elapsed (float)．ev (dict)．`_evaluate_snapshot` の戻り値．
        terminated (bool)．stats (dict または None)．`ASASVRGCoefficient.epoch_statistics` の戻り値（0外側ループ目は None）．
    戻り値: なし
    """
    keys = ("ratio", "error_sq", "noise_ratio", "coef_mean", "coef_min", "coef_last")
    values = [stats[k] if stats is not None else float("nan") for k in keys]
    logger(epoch, oracle_calls, elapsed, ev["train_loss"], ev["test_accuracy"], ev["approx_error"], ev["test_correct"],
           ev["full_grad_norm_sq"], ev["approx_cos"], terminated, *values)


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


def run_cv_coefficient(task: dict, problem: dict, device, logger) -> dict:
    r"""
    概要: 制御変数の係数を調整する ASA-SVRG で学習し，外側ループごとの記録を `logger` に加える．
    引数: task (dict)．`rule`，`kappa`，`seed`，`target_dir`，`run_config` を含む．problem (dict)．`load_dataloader`，
        `loss_func`，`metrics_func`，`reg_lambda` を含む．device (torch.device)．logger (ResultLogger)．
    戻り値: summary (dict)．`kappa_value`（$ \kappa $ の値），`num_steps`（$ K $），`N_train`（データ数）．
    """
    from asa_svrg_cv import ASASVRGCoefficient
    from tqdm import tqdm
    from vr_image_training import set_model_params, train_epoch

    eta, batch_size, epochs = (task["run_config"][k] for k in ("learning_rate", "batch_size", "epochs"))
    seed, rule, kappa, target_dir = task["seed"], task["rule"], task["kappa"], task["target_dir"]
    train_loader, test_loader = problem["load_dataloader"](seed=seed, batch_size=batch_size, device=device)
    N_train, K = len(train_loader.dataset), len(train_loader)
    kappa_val = kappa_value(kappa, K)
    model = _build_model(seed).to(device)
    snapshot_model = _build_model(seed).to(device)
    optimizer = ASASVRGCoefficient(model.parameters(), lr=eta, K=K, n_train=N_train, batch_size=batch_size,
                                   rule=rule, kappa=kappa_val, warmup=WARMUP)

    ev = _evaluate_snapshot(optimizer, snapshot_model, train_loader, test_loader, problem)
    _log_row(logger, 0, 0, 0.0, ev, False, None)
    best = _save_if_best(snapshot_model, ev["test_accuracy"], -1.0, target_dir)
    oracle_calls, elapsed = 0, 0.0
    desc = f"cv {rule} kappa={kappa} bs={batch_size} seed={seed}"
    for index in tqdm(range(1, epochs + 1), desc=desc, leave=False):
        start = time.time()
        optimizer.begin_epoch()
        train_epoch(model, train_loader, problem["loss_func"], problem["reg_lambda"], optimizer, snapshot_model,
                    desc=f"{desc} pass{index}")
        oracle_calls += 2 * N_train
        stats = optimizer.epoch_statistics()
        optimizer.end_pass(stats)
        optimizer.accept()
        set_model_params(snapshot_model, optimizer.get_snapshot_params())
        set_model_params(model, optimizer.get_snapshot_params())  # 内側ループの開始点は snapshot
        elapsed += time.time() - start
        ev = _evaluate_snapshot(optimizer, snapshot_model, train_loader, test_loader, problem)
        terminated = not np.isfinite(ev["train_loss"])
        _log_row(logger, index, oracle_calls, elapsed, ev, terminated, stats)
        best = _save_if_best(snapshot_model, ev["test_accuracy"], best, target_dir)
        if terminated:
            break
    return {"kappa_value": kappa_val, "num_steps": K, "N_train": N_train}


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
    summary = run_cv_coefficient(task, problem, device, logger)
    logger.save(os.path.join(target_dir, "log.json"))
    config = {
        "experiment": EXPERIMENT_NAME, "target": task["target"], "method": task["method"], "rule": task["rule"],
        "kappa": task["kappa"], "warmup": WARMUP, "seed": task["seed"], "inner_start": INNER_START, **task["run_config"],
        "reg_lambda": REG_LAMBDA, "dataset": "CIFAR-10", "model": "AlexNetCIFARNorm", "norm_type": NORM_TYPE,
        "evaluation_point": "snapshot z_s", "sampling": "random_reshuffle",
        "coefficient": "c = sigma_B^2 / (sigma_B^2 + kappa * ||g_s - grad f(z_s)||^2)",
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
    names = [t[0] for t in TARGETS]
    parser.add_argument("--targets", nargs="+", default=names, choices=names)
    parser.add_argument("--rules", nargs="+", default=None, choices=["lag", "online"], help="既定は対象ごとの値")
    parser.add_argument("--kappas", nargs="+", default=KAPPAS, choices=KAPPAS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=None, help="既定は対象ごとの外側ループ数")
    parser.add_argument("--output-root", default=OUTPUT_ROOT)
    parser.add_argument("--workers", type=int, default=10)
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
    tasks = build_tasks(args.targets, args.rules, args.kappas, args.seeds, args.epochs,
                        os.path.abspath(args.output_root))
    # 反復回数（外側ループ数 × ミニバッチ数）の多いタスクから始める．
    tasks.sort(key=lambda t: -t["run_config"]["epochs"] * (-(-50000 // t["run_config"]["batch_size"])))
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
