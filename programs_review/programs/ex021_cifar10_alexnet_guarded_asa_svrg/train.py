r"""
ex021（CIFAR-10）：近似誤差を監視して厳密な全勾配に切り替える ASA-SVRG（`ASASVRGGuarded`）の学習．

外側ループ $ s $ の終わりに，内側ループで計算済みのスナップショット点での勾配から $ \bar{\mathbf h}_{s} = \nabla f({\mathbf z}_{s}) $ を
追加コストなしで求め，$ r_{s} = \|{\mathbf g}_{s} - \bar{\mathbf h}_{s}\|^{2}/\|\bar{\mathbf h}_{s}\|^{2} $ を計算する．
$ r_{s} > \tau $ なら外側ループを棄却し，パラメータを外側ループの開始点に戻して $ {\mathbf g}_{s} \leftarrow \bar{\mathbf h}_{s} $ でやり直す．
最初の外側ループ（$ {\mathbf g}_{0} = {\mathbf 0} $）では判定しない．

| 手法 | 棄却したときの学習率 |
|---|---|
| `ASA_SVRG_guard_restart` | 変えない |
| `ASA_SVRG_guard_restart_halve` | 半分にし，以後もその値を使う |

| 対象 | ミニバッチ | $ \tau $ | 手法 | 外側ループ（棄却を含む） |
|---|---:|---|---|---:|
| bs32 | 32 | 0.3，0.5 | restart，restart_halve | 18（#grad/N = 36） |
| bs128 | 128 | 0.3，0.5 | restart | 48（#grad/N = 96） |

CIFAR-10（学習 50000 枚）・AlexNet（LayerNorm），学習率 0.001，`reg_lambda = 5e-4`，内側ループの開始点は snapshot，シード0〜4．
`data.py` と `model.py` は ex019（＝ex002）の複製である．1つの外側ループ（棄却したものを含む）を勾配の計算回数 $ 2N $ と数える．
診断のため，受理したスナップショットでは既存の実験と同じく全勾配を別に計算する（勾配の計算回数には数えない）．

結果は `outputs/ex021_cifar10_alexnet_guarded_asa_svrg/{手法}/inner_snapshot_lr0.001_bs{B}_lambda0.0005_tau{τ}_passes{外側ループ}/{seed}/` に保存する．

実行例（`programs_review/programs` から）:
    python ex021_cifar10_alexnet_guarded_asa_svrg/train.py --workers 10
    python ex021_cifar10_alexnet_guarded_asa_svrg/train.py --targets bs32 --taus 0.5 --seeds 0 --passes 3 \
        --methods ASA_SVRG_guard_restart --output-root ../outputs/_verify/ex021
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

EXPERIMENT_NAME = "ex021_cifar10_alexnet_guarded_asa_svrg"
OUTPUT_ROOT = os.path.join(_REVIEW_ROOT, "outputs", EXPERIMENT_NAME)
LEARNING_RATE = 0.001
REG_LAMBDA = 5e-4
SEEDS = [0, 1, 2, 3, 4]
NORM_TYPE = "layernorm"
INNER_START = "snapshot"
METHODS = ["ASA_SVRG_guard_restart", "ASA_SVRG_guard_restart_halve"]
TAUS = [0.3, 0.5]
# (対象, ミニバッチサイズ, 外側ループ数, 実行する手法)
TARGETS = [
    ("bs32", 32, 18, ["ASA_SVRG_guard_restart", "ASA_SVRG_guard_restart_halve"]),
    ("bs128", 128, 48, ["ASA_SVRG_guard_restart"]),
]
HALVE_METHODS = ("ASA_SVRG_guard_restart_halve",)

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
    "rejected",
    "learning_rate",
)


def condition_name(batch_size: int, tau: float, passes: int) -> str:
    r"""
    概要: 条件のディレクトリ名を返す．
    引数: batch_size (int)．tau (float)．passes (int)．外側ループ数（棄却を含む）．
    戻り値: name (str)．
    """
    return f"inner_{INNER_START}_lr{LEARNING_RATE}_bs{batch_size}_lambda{REG_LAMBDA}_tau{tau}_passes{passes}"


def build_tasks(targets: list, methods: list, taus: list, seeds: list, passes, output_root: str) -> list:
    r"""
    概要: 全ての (対象, 手法, τ, シード) のタスクを作る．対象ごとに決めた手法のうち `methods` に含まれるものだけを作る．
    引数: targets (list of str)．methods (list of str)．taus (list of float)．seeds (list of int)．
        passes (int または None，None なら対象ごとの既定値)．output_root (str)．
    戻り値: tasks (list of dict)．
    """
    tasks = []
    for name, batch_size, default_passes, target_methods in TARGETS:
        if name not in targets:
            continue
        n_passes = default_passes if passes is None else passes
        chosen = [m for m in target_methods if m in methods]
        for method, tau, seed in itertools.product(chosen, taus, seeds):
            tasks.append({
                "experiment": EXPERIMENT_NAME, "target": name, "method": method, "tau": tau, "seed": seed,
                "run_config": {"learning_rate": LEARNING_RATE, "batch_size": batch_size, "epochs": n_passes},
                "target_dir": os.path.join(output_root, method, condition_name(batch_size, tau, n_passes), str(seed)),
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


def should_reject(stats: dict, tau: float, check_enabled: bool) -> bool:
    r"""
    概要: 外側ループを棄却するかを判定する．比が非有限（発散）の場合も棄却する．
    引数: stats (dict)．`ASASVRGGuarded.epoch_statistics` の戻り値．tau (float)．しきい値．
        check_enabled (bool)．False（最初の外側ループ）なら判定しない．
    戻り値: reject (bool)．
    """
    if not check_enabled:
        return False
    ratio = stats["ratio"]
    return (not np.isfinite(ratio)) or ratio > tau


def _evaluate_snapshot(optimizer, snapshot_model, train_loader, test_loader, problem) -> dict:
    r"""
    概要: スナップショットでの学習損失・テスト精度と，診断用の全勾配による近似誤差を計算する．
    引数: optimizer (ASASVRGGuarded)．snapshot_model (torch.nn.Module)．train_loader，test_loader (CachedTensorLoader)．
        problem (dict)．`loss_func`，`metrics_func`，`reg_lambda`．
    戻り値: result (dict)．`train_loss`，`test_accuracy`，`test_correct`，`approx_error`，`full_grad_norm_sq`，`approx_cos`，`true_full_grad`．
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
            "full_grad_norm_sq": full_norm_sq, "approx_cos": approx_cos, "true_full_grad": true_full_grad}


def _log_row(logger, epoch, oracle_calls, elapsed, ev, terminated, stats, rejected, lr) -> None:
    r"""
    概要: 1つの外側ループの記録を `logger` に加える．
    引数: logger (ResultLogger)．epoch (int)．oracle_calls (int)．elapsed (float)．ev (dict)．`_evaluate_snapshot` の戻り値．
        terminated (bool)．stats (dict または None)．監視の統計量．rejected (bool)．lr (float)．
    戻り値: なし
    """
    ratio = stats["ratio"] if stats is not None else float("nan")
    error_sq = stats["error_sq"] if stats is not None else float("nan")
    logger(epoch, oracle_calls, elapsed, ev["train_loss"], ev["test_accuracy"], ev["approx_error"], ev["test_correct"],
           ev["full_grad_norm_sq"], ev["approx_cos"], terminated, ratio, error_sq, rejected, lr)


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


def run_guarded(task: dict, problem: dict, device, logger) -> dict:
    r"""
    概要: 監視つき ASA-SVRG で学習し，外側ループ（棄却したものを含む）ごとの記録を `logger` に加える．
    引数: task (dict)．`method`，`tau`，`seed`，`target_dir`，`run_config` を含む．problem (dict)．`load_dataloader`，
        `loss_func`，`metrics_func`，`reg_lambda` を含む．device (torch.device)．logger (ResultLogger)．
    戻り値: summary (dict)．`num_rejected`（棄却した回数），`final_lr`（最後の学習率），`N_train`（データ数）．
    """
    from asa_svrg_guarded import ASASVRGGuarded
    from tqdm import tqdm
    from vr_image_training import set_model_params, train_epoch

    eta, batch_size, passes = (task["run_config"][k] for k in ("learning_rate", "batch_size", "epochs"))
    seed, tau, target_dir = task["seed"], task["tau"], task["target_dir"]
    train_loader, test_loader = problem["load_dataloader"](seed=seed, batch_size=batch_size, device=device)
    N_train, K = len(train_loader.dataset), len(train_loader)
    model = _build_model(seed).to(device)
    snapshot_model = _build_model(seed).to(device)
    optimizer = ASASVRGGuarded(model.parameters(), lr=eta, K=K, n_train=N_train, batch_size=batch_size)

    ev = _evaluate_snapshot(optimizer, snapshot_model, train_loader, test_loader, problem)
    _log_row(logger, 0, 0, 0.0, ev, False, None, False, optimizer.get_lr())
    best = _save_if_best(snapshot_model, ev["test_accuracy"], -1.0, target_dir)
    oracle_calls, elapsed, num_rejected = 0, 0.0, 0
    desc = f"{task['method']} tau={tau} bs={batch_size} seed={seed}"
    for index in tqdm(range(1, passes + 1), desc=desc, leave=False):
        start = time.time()
        start_params = [p.detach().clone() for p in model.parameters()]
        optimizer.begin_epoch()
        train_epoch(model, train_loader, problem["loss_func"], problem["reg_lambda"], optimizer, snapshot_model,
                    desc=f"{desc} pass{index}")
        oracle_calls += 2 * N_train
        stats = optimizer.epoch_statistics()
        rejected = should_reject(stats, tau, check_enabled=index > 1)
        if rejected:
            num_rejected += 1
            optimizer.reject()
            set_model_params(model, start_params)
            if task["method"] in HALVE_METHODS:
                optimizer.set_lr(optimizer.get_lr() / 2.0)
            elapsed += time.time() - start
            # スナップショットは変わらないため，学習損失とテスト精度は直前の値と同じである．近似誤差だけを新しい g_s で計算し直す．
            from vr_image_training import compute_approx_error
            ev = {**ev, "approx_error": compute_approx_error(optimizer.get_snapshot_gradient(), ev["true_full_grad"])}
            _log_row(logger, index, oracle_calls, elapsed, ev, False, stats, True, optimizer.get_lr())
            continue
        optimizer.accept()
        set_model_params(snapshot_model, optimizer.get_snapshot_params())
        set_model_params(model, optimizer.get_snapshot_params())  # 内側ループの開始点は snapshot
        elapsed += time.time() - start
        ev = _evaluate_snapshot(optimizer, snapshot_model, train_loader, test_loader, problem)
        terminated = not np.isfinite(ev["train_loss"])
        _log_row(logger, index, oracle_calls, elapsed, ev, terminated, stats, False, optimizer.get_lr())
        best = _save_if_best(snapshot_model, ev["test_accuracy"], best, target_dir)
        if terminated:
            break
    return {"num_rejected": num_rejected, "final_lr": optimizer.get_lr(), "N_train": N_train}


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
    summary = run_guarded(task, problem, device, logger)
    logger.save(os.path.join(target_dir, "log.json"))
    config = {
        "experiment": EXPERIMENT_NAME, "target": task["target"], "method": task["method"], "tau": task["tau"],
        "seed": task["seed"], "inner_start": INNER_START, **task["run_config"], "reg_lambda": REG_LAMBDA,
        "dataset": "CIFAR-10", "model": "AlexNetCIFARNorm", "norm_type": NORM_TYPE,
        "evaluation_point": "snapshot z_s", "sampling": "random_reshuffle",
        "epochs_meaning": "外側ループ数（棄却してやり直したものを含む）．1つあたり勾配の計算回数 2N",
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
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--taus", nargs="+", type=float, default=TAUS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--passes", type=int, default=None, help="既定は対象ごとの外側ループ数")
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
    tasks = build_tasks(args.targets, args.methods, args.taus, args.seeds, args.passes,
                        os.path.abspath(args.output_root))
    # 反復回数（外側ループ数 × ミニバッチ数）の多いタスクから始める．
    tasks.sort(key=lambda t: -t["run_config"]["epochs"] * (-(-50000 // t["run_config"]["batch_size"])))
    num_workers = max(1, min(args.workers, len(tasks)))
    print(f"タスク数: {len(tasks)}，並列プロセス数: {num_workers}", flush=True)
    remaining = tasks
    for _ in range(3):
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
