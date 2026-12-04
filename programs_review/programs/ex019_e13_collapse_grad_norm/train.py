r"""
E13 実験B（`実験指示E13.md` 4節）：学習が崩れた NFG-SVRG の勾配のノルムを記録するため，既存の試行を同じ条件で再実行するスクリプト．

| 対象 | 既存の試行 | 手法・構成 | ミニバッチ | 外側ループ |
|---|---|---|---:|---:|
| B1 | ex002 `NFG_SVRG/inner_last_iterate_lr0.001_bs128_lambda0.0005_epochs48` | NFG-SVRG（random，continue） | 128 | 48 |
| B1 の参考 | ex002 `SVRG/inner_last_iterate_lr0.001_bs128_lambda0.0005_epochs48` | SVRG（random，continue） | 128 | 48 |
| B2 | ex004 `NFG_SVRG/inner_snapshot_lr0.001_bs32_lambda0.0005_epochs12` | NFG-SVRG（random，reset） | 32 | 12 |
| B2 の参考 | ex004 `SVRG/inner_snapshot_lr0.001_bs32_lambda0.0005_epochs12` | SVRG（random，reset） | 32 | 12 |

CIFAR-10・AlexNet（LayerNorm），学習率 0.001，`reg_lambda = 5e-4`，シード0〜4．`data.py` と `model.py` は ex002 の複製である
（ex002 と ex004 の両ファイルは同一）．学習ループは `collapse_training.py`（`common/vr_image_training.py` の関数に記録を加えたもの）．

結果は `outputs/ex019_e13_collapse_grad_norm/{手法}/inner_{開始点}_lr0.001_bs{ミニバッチ}_lambda0.0005_epochs{外側ループ}/{seed}/`
に保存する（既存の試行と同じディレクトリ名）．

実行例（`programs_review/programs` から）:
    python ex019_e13_collapse_grad_norm/train.py --workers 10
    python ex019_e13_collapse_grad_norm/train.py --seeds 0 --epochs 3 --workers 4 --output-root ../outputs/_verify/ex019
"""

import argparse
import multiprocessing
import os
import sys
import traceback

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROGRAMS_DIR = os.path.dirname(_THIS_DIR)
_REVIEW_ROOT = os.path.dirname(_PROGRAMS_DIR)
sys.path.insert(0, os.path.join(_PROGRAMS_DIR, "common"))
sys.path.insert(0, _THIS_DIR)

EXPERIMENT_NAME = "ex019_e13_collapse_grad_norm"
OUTPUT_ROOT = os.path.join(_REVIEW_ROOT, "outputs", EXPERIMENT_NAME)
LEARNING_RATE = 0.001
REG_LAMBDA = 5e-4
SEEDS = [0, 1, 2, 3, 4]
NORM_TYPE = "layernorm"
# (対象, 手法, 内側ループの開始点, ミニバッチサイズ, 外側ループ数, 既存の実験)
TARGETS = [
    ("B1", "NFG_SVRG", "last_iterate", 128, 48, "ex002_e0_cifar10_alexnet_layernorm"),
    ("B1_reference", "SVRG", "last_iterate", 128, 48, "ex002_e0_cifar10_alexnet_layernorm"),
    ("B2", "NFG_SVRG", "snapshot", 32, 12, "ex004_appb_cifar10_alexnet_layernorm"),
    ("B2_reference", "SVRG", "snapshot", 32, 12, "ex004_appb_cifar10_alexnet_layernorm"),
]


def condition_name(inner_start: str, batch_size: int, epochs: int) -> str:
    r"""
    概要: 条件のディレクトリ名（`e0_runner.hp_name` と同じ形）を返す．
    引数: inner_start (str)．batch_size (int)．epochs (int)．
    戻り値: name (str)．
    """
    return f"inner_{inner_start}_lr{LEARNING_RATE}_bs{batch_size}_lambda{REG_LAMBDA}_epochs{epochs}"


def build_tasks(targets: list, seeds: list, epochs, output_root: str) -> list:
    r"""
    概要: 全ての (対象, シード) のタスクを作る．
    引数: targets (list of str)．対象の名前（`TARGETS` の1列目）．seeds (list of int)．epochs (int または None)．
        None の場合は既存の試行と同じ外側ループ数．output_root (str)．
    戻り値: tasks (list of dict)．`collapse_training.run_single_experiment` の引数 `task`．
    """
    tasks = []
    for name, method, inner_start, batch_size, default_epochs, existing in TARGETS:
        if name not in targets:
            continue
        n_epochs = default_epochs if epochs is None else epochs
        for seed in seeds:
            tasks.append({
                "experiment": EXPERIMENT_NAME, "target": name, "method": method, "inner_start": inner_start,
                "seed": seed,
                "run_config": {"learning_rate": LEARNING_RATE, "batch_size": batch_size, "epochs": n_epochs},
                "existing_run": os.path.join(existing, method, condition_name(inner_start, batch_size, default_epochs)),
                "target_dir": os.path.join(output_root, method, condition_name(inner_start, batch_size, n_epochs),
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


def build_problem() -> dict:
    r"""
    概要: 問題の定義（データ，モデル，損失，評価指標）を辞書にまとめる．並列実行の各プロセスで呼ぶ．
    引数: なし
    戻り値: problem (dict)．
    """
    from data import load_dataloader
    from model import loss_func, metrics_func
    return {"load_dataloader": load_dataloader, "build_model": _build_model, "loss_func": loss_func,
            "metrics_func": metrics_func, "reg_lambda": REG_LAMBDA,
            "config_extra": {"dataset": "CIFAR-10", "model": "AlexNetCIFARNorm", "norm_type": NORM_TYPE}}


def run_task(task: dict) -> bool:
    r"""
    概要: 1つのタスクを実行する（並列実行の各プロセスで呼ぶ）．例外は表示して False を返す．
    引数: task (dict)．
    戻り値: success (bool)．
    """
    try:
        from e0_runner import _init_cuda
        from collapse_training import run_single_experiment
        _init_cuda()
        run_single_experiment(task, build_problem())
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
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=None, help="既定は既存の試行と同じ外側ループ数")
    parser.add_argument("--output-root", default=OUTPUT_ROOT)
    parser.add_argument("--workers", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    r"""
    概要: データのキャッシュを準備し，全てのタスクを1タスクごとに新しいプロセスで並列に実行する．
    引数: なし
    戻り値: なし
    """
    from data import prepare_cache
    from vr_image_training import is_run_completed

    args = parse_args()
    prepare_cache()
    tasks = build_tasks(args.targets, args.seeds, args.epochs, os.path.abspath(args.output_root))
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
