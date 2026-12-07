r"""
CIFAR-10・AlexNet（LayerNorm），ミニバッチ32 で学習率を掃引し，SVRG と ASA-SVRG を比べるスクリプト（ex022）．

ex004 では学習率 $ \eta = 10^{-3} $ で SVRG は発散せず，ASA-SVRG は全シードで発散した．本実験は学習率を
下げた ASA-SVRG が発散しないか，同じ #grad/N で SVRG より精度が高いかを調べる．

| 項目 | 設定 |
|---|---|
| モデル | `AlexNetCIFARNorm(norm_type="layernorm")` |
| 目的関数 | 交差エントロピー + 重みのL2正則化（$ \lambda = 5\times10^{-4} $） |
| ミニバッチサイズ | 32（$ K = 1563 $） |
| 学習率 | $ 5\times10^{-4} $，$ 2.5\times10^{-4} $，$ 1.25\times10^{-4} $（$ 10^{-3} $ は ex004 の結果を使う） |
| 手法と外側ループ数 | SVRG：12エポック（1エポック $ 3N $），ASA-SVRG：18外側ループ（1外側ループ $ 2N $）．どちらも #grad/N = 36 |
| 内側ループの開始点 | `snapshot` |
| シード | 0〜4 |

学習1回の処理は ex004 と同じ共通の `vr_image_training.run_single_experiment` を使う．学習損失が非有限と
なった場合はその外側ループで打ち切る．結果は
`outputs/ex022_cifar10_alexnet_bs32_lr_sweep/{手法}/inner_snapshot_lr{η}_bs32_lambda0.0005_epochs{E}/{seed}/` に保存する．

実行例:
    python train.py                                      # 全条件（3学習率 × 2手法 × 5シード）
    python train.py --lrs 0.0005 --methods ASAI_SVRG     # 一部の条件
    python train.py --lrs 0.0005 --seeds 0 --epochs 2 --workers 2 \
        --output-root ../../outputs/_verify/ex022        # 動作確認
"""

import argparse
import itertools
import multiprocessing
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROGRAMS_DIR = os.path.dirname(_THIS_DIR)
_REVIEW_ROOT = os.path.dirname(_PROGRAMS_DIR)
sys.path.insert(0, os.path.join(_PROGRAMS_DIR, "common"))
sys.path.insert(0, _THIS_DIR)

from e0_runner import MAX_ROUNDS, _Worker, hp_name  # noqa: E402
from vr_image_training import is_run_completed  # noqa: E402

EXPERIMENT_NAME = "ex022_cifar10_alexnet_bs32_lr_sweep"
NORM_TYPE = "layernorm"
BATCH_SIZE = 32
REG_LAMBDA = 5e-4
INNER_START = "snapshot"
LEARNING_RATES = [0.0005, 0.00025, 0.000125]
METHODS = ["SVRG", "ASAI_SVRG"]
# #grad/N = 36 に揃える外側ループ数（SVRG は1エポック 3N，ASA-SVRG は 2N）
EPOCHS_BY_METHOD = {"SVRG": 12, "ASAI_SVRG": 18}
SEEDS = [0, 1, 2, 3, 4]
OUTPUT_ROOT = os.path.join(_REVIEW_ROOT, "outputs", EXPERIMENT_NAME)
WORKERS = 10


def _build_model(seed: int):
    r"""
    概要: 指定したシードでモデルを初期化する．
    引数: seed (int)．
    戻り値: model (torch.nn.Module)．
    """
    from model import AlexNetCIFARNorm, load_model

    return load_model(AlexNetCIFARNorm, seed=seed, norm_type=NORM_TYPE)


def build_problem() -> dict:
    r"""
    概要: 問題の定義（データ，モデル，損失，評価指標）を辞書にまとめる．並列実行の各プロセスで呼ぶ．
    引数: なし
    戻り値: problem (dict)．`vr_image_training.run_single_experiment` の引数 `problem`．
    """
    from data import load_dataloader
    from model import loss_func, metrics_func

    return {
        "load_dataloader": load_dataloader,
        "build_model": _build_model,
        "loss_func": loss_func,
        "metrics_func": metrics_func,
        "reg_lambda": REG_LAMBDA,
        "config_extra": {"dataset": "CIFAR-10", "model": "AlexNetCIFARNorm", "norm_type": NORM_TYPE,
                         "budget_grad_per_n": 36},
    }


def build_tasks(lrs, methods, seeds, output_root: str, epochs: int = None) -> list:
    r"""
    概要: 全ての (学習率, 手法, シード) の組のタスクを構築する．
    引数:
        lrs (list of float)．学習率．
        methods (list of str)．手法名（`EPOCHS_BY_METHOD` のキー）．
        seeds (list of int)．シード．
        output_root (str)．結果の保存先のルート．
        epochs (int) = None．外側ループ数．`None` の場合は `EPOCHS_BY_METHOD` の値．
    戻り値: tasks (list of dict)．`vr_image_training.run_single_experiment` の引数 `task`．
    """
    tasks = []
    for lr, method, seed in itertools.product(lrs, methods, seeds):
        n_epochs = EPOCHS_BY_METHOD[method] if epochs is None else epochs
        spec = {"learning_rate": lr, "reg_lambda": REG_LAMBDA, "batch_size": BATCH_SIZE}
        tasks.append({
            "experiment": EXPERIMENT_NAME,
            "method": method,
            "inner_start": INNER_START,
            "seed": seed,
            "run_config": {"learning_rate": lr, "batch_size": BATCH_SIZE, "epochs": n_epochs},
            "target_dir": os.path.join(output_root, method, hp_name(spec, INNER_START, n_epochs), str(seed)),
        })
    return tasks


def parse_args() -> argparse.Namespace:
    r"""
    概要: コマンドライン引数を解釈する．
    引数: なし
    戻り値: args (argparse.Namespace)．
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lrs", nargs="+", type=float, default=LEARNING_RATES)
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=None, help="既定は手法ごとの値（#grad/N = 36）")
    parser.add_argument("--output-root", default=OUTPUT_ROOT)
    parser.add_argument("--workers", type=int, default=WORKERS)
    return parser.parse_args()


def run_tasks(tasks: list, num_workers: int) -> list:
    r"""
    概要: タスクを1タスク1プロセスで並列に実行し，未完了のタスクは最大 `MAX_ROUNDS` 回まで再実行する．
        既に正常終了したタスクは `run_single_experiment` が読み飛ばす．
    引数:
        tasks (list of dict)．`build_tasks` が返すタスク．
        num_workers (int)．並列プロセス数．
    戻り値: remaining (list of dict)．最後まで完了しなかったタスク．
    """
    worker = _Worker(build_problem)
    remaining = tasks
    for round_index in range(MAX_ROUNDS):
        with multiprocessing.get_context("spawn").Pool(processes=min(num_workers, len(remaining)),
                                                       maxtasksperchild=1) as pool:
            pool.map(worker, remaining, chunksize=1)
        remaining = [t for t in remaining if not is_run_completed(t["target_dir"], t["run_config"]["epochs"])]
        if not remaining:
            break
        print(f"未完了のタスク {len(remaining)} 件を再実行します（{round_index + 2}回目）．", flush=True)
    return remaining


def main() -> None:
    r"""
    概要: データのキャッシュを準備し，全タスクを並列に実行する．
    引数: なし
    戻り値: なし
    """
    from data import prepare_cache

    args = parse_args()
    prepare_cache()
    tasks = build_tasks(args.lrs, args.methods, args.seeds, os.path.abspath(args.output_root), args.epochs)
    # 学習率が小さいほど発散しにくく最後まで走るため，時間のかかる ASA-SVRG（18外側ループ）を先に並べる
    tasks.sort(key=lambda t: -t["run_config"]["epochs"])
    num_workers = max(1, min(args.workers, len(tasks)))
    print(f"タスク数: {len(tasks)}，並列プロセス数: {num_workers}", flush=True)
    remaining = run_tasks(tasks, num_workers)
    if remaining:
        print(f"完了しなかったタスク: {[t['target_dir'] for t in remaining]}", flush=True)
    else:
        print("全ての学習が終了しました．", flush=True)


if __name__ == "__main__":
    main()
