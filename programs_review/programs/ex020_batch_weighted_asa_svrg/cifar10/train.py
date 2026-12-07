r"""
ex020（CIFAR-10）：ミニバッチの大きさで重み付けした ASA-SVRG（`ASASVRGBatchWeighted`）を，論文の ASA-SVRG と同じ条件で学習するスクリプト．

| 対象 | 比べる既存の試行（ASA-SVRG） | ミニバッチ | 内側ループの開始点 | 外側ループ | 最後のミニバッチ |
|---|---|---:|---|---:|---:|
| bs128 | ex002 `ASAI_SVRG/inner_{開始点}_lr0.001_bs128_lambda0.0005_epochs48` | 128 | last_iterate，snapshot | 48 | 80 |
| bs32 | ex004 `ASAI_SVRG/inner_snapshot_lr0.001_bs32_lambda0.0005_epochs12` | 32 | snapshot | 12 | 16 |
| bs512 | ex004 `ASAI_SVRG/inner_snapshot_lr0.001_bs512_lambda0.0005_epochs192` | 512 | snapshot | 192 | 336 |

CIFAR-10（学習 50000 枚）・AlexNet（LayerNorm），学習率 0.001，`reg_lambda = 5e-4`，シード0〜4．
`data.py` と `model.py` は ex019（＝ex002）の複製である（パスの深さだけ変更）．学習ループは共通の
`common/vr_image_training.py` をそのまま使い，各プロセスで手法の表 `VARIANCE_REDUCED_OPTIMIZER_CLASSES` に
`ASA_SVRG_batch_weighted` を加える．共通の学習ループは `step(grad_at_snapshot)` だけを呼ぶため，
ミニバッチの大きさは `DataLoader(drop_last=False)` と同じ並び（$ N = 50000 $，$ B $）から決める．

`--methods ASAI_SVRG` を指定すると既存の ASA-SVRG を同じスクリプトで実行できる（既存の試行との一致の確認用）．

結果は `outputs/ex020_batch_weighted_asa_svrg/cifar10/{手法}/inner_{開始点}_lr0.001_bs{B}_lambda0.0005_epochs{外側ループ}/{seed}/` に保存する．

実行例（`programs_review/programs` から）:
    python ex020_batch_weighted_asa_svrg/cifar10/train.py --workers 10
    python ex020_batch_weighted_asa_svrg/cifar10/train.py --targets bs128_last_iterate --seeds 0 --epochs 3 \
        --methods ASAI_SVRG ASA_SVRG_batch_weighted --output-root ../outputs/_verify/ex020/cifar10
"""

import argparse
import functools
import multiprocessing
import os
import sys
import traceback

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_EXPERIMENT_DIR = os.path.dirname(_THIS_DIR)
_PROGRAMS_DIR = os.path.dirname(_EXPERIMENT_DIR)
_REVIEW_ROOT = os.path.dirname(_PROGRAMS_DIR)
sys.path.insert(0, os.path.join(_PROGRAMS_DIR, "common"))
sys.path.insert(0, _EXPERIMENT_DIR)
sys.path.insert(0, _THIS_DIR)

EXPERIMENT_NAME = "ex020_batch_weighted_asa_svrg"
OUTPUT_ROOT = os.path.join(_REVIEW_ROOT, "outputs", EXPERIMENT_NAME, "cifar10")
N_TRAIN = 50000
LEARNING_RATE = 0.001
REG_LAMBDA = 5e-4
SEEDS = [0, 1, 2, 3, 4]
NORM_TYPE = "layernorm"
METHODS = ["ASA_SVRG_batch_weighted", "ASAI_SVRG"]
DEFAULT_METHODS = ["ASA_SVRG_batch_weighted"]
# (対象, 内側ループの開始点, ミニバッチサイズ, 外側ループ数, 既存の実験)
TARGETS = [
    ("bs128_last_iterate", "last_iterate", 128, 48, "ex002_e0_cifar10_alexnet_layernorm"),
    ("bs128_snapshot", "snapshot", 128, 48, "ex002_e0_cifar10_alexnet_layernorm"),
    ("bs32_snapshot", "snapshot", 32, 12, "ex004_appb_cifar10_alexnet_layernorm"),
    ("bs512_snapshot", "snapshot", 512, 192, "ex004_appb_cifar10_alexnet_layernorm"),
]


def condition_name(inner_start: str, batch_size: int, epochs: int) -> str:
    r"""
    概要: 条件のディレクトリ名（`e0_runner.hp_name` と同じ形）を返す．
    引数: inner_start (str)．batch_size (int)．epochs (int)．
    戻り値: name (str)．
    """
    return f"inner_{inner_start}_lr{LEARNING_RATE}_bs{batch_size}_lambda{REG_LAMBDA}_epochs{epochs}"


def build_tasks(targets: list, methods: list, seeds: list, epochs, output_root: str) -> list:
    r"""
    概要: 全ての (対象, 手法, シード) のタスクを作る．
    引数: targets (list of str)．methods (list of str)．seeds (list of int)．epochs (int または None，None なら既定の外側ループ数)．output_root (str)．
    戻り値: tasks (list of dict)．`vr_image_training.run_single_experiment` の引数 `task`（`target` と `existing_run` を追加）．
    """
    tasks = []
    for name, inner_start, batch_size, default_epochs, existing in TARGETS:
        if name not in targets:
            continue
        n_epochs = default_epochs if epochs is None else epochs
        for method in methods:
            for seed in seeds:
                tasks.append({
                    "experiment": EXPERIMENT_NAME, "target": name, "method": method, "inner_start": inner_start,
                    "seed": seed,
                    "run_config": {"learning_rate": LEARNING_RATE, "batch_size": batch_size, "epochs": n_epochs},
                    "existing_run": os.path.join(existing, "ASAI_SVRG",
                                                 condition_name(inner_start, batch_size, default_epochs)),
                    "target_dir": os.path.join(output_root, method, condition_name(inner_start, batch_size, n_epochs),
                                               str(seed)),
                })
    return tasks


def register_batch_weighted(batch_size: int) -> None:
    r"""
    概要: 共通の学習ループの手法の表に `ASA_SVRG_batch_weighted` を加える（このプロセスの中だけ）．
    引数: batch_size (int)．このタスクのミニバッチサイズ．
    戻り値: なし
    """
    import vr_image_training
    from asa_svrg_batch_weighted import ASASVRGBatchWeighted
    vr_image_training.VARIANCE_REDUCED_OPTIMIZER_CLASSES["ASA_SVRG_batch_weighted"] = functools.partial(
        ASASVRGBatchWeighted, n_train=N_TRAIN, batch_size=batch_size)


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
    概要: 問題の定義（データ，モデル，損失，評価指標）を辞書にまとめる．
    引数: なし
    戻り値: problem (dict)．
    """
    from data import load_dataloader
    from model import loss_func, metrics_func
    return {"load_dataloader": load_dataloader, "build_model": _build_model, "loss_func": loss_func,
            "metrics_func": metrics_func, "reg_lambda": REG_LAMBDA,
            "config_extra": {"dataset": "CIFAR-10", "model": "AlexNetCIFARNorm", "norm_type": NORM_TYPE,
                             "N_train": N_TRAIN}}


def run_task(task: dict) -> bool:
    r"""
    概要: 1つのタスクを実行する（各プロセスで呼ぶ）．例外は表示して False を返す．
    引数: task (dict)．
    戻り値: success (bool)．
    """
    try:
        from e0_runner import _init_cuda
        from vr_image_training import run_single_experiment
        _init_cuda()
        register_batch_weighted(task["run_config"]["batch_size"])
        problem = build_problem()
        problem["config_extra"] = {**problem["config_extra"], "target": task["target"],
                                   "existing_run": task["existing_run"]}
        run_single_experiment(task, problem)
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
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=None, help="既定は既存の試行と同じ外側ループ数")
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
    tasks = build_tasks(args.targets, args.methods, args.seeds, args.epochs, os.path.abspath(args.output_root))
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
