"""
E12 実験B（`実験指示E12.md` 3.2節）：CIFAR-10・AlexNet（LayerNorm）で軌跡を SVRG（random，reset）に固定し，
各外側ループの内側ループのパラメータ列から作るスナップショットの候補（random，final，average）の近似誤差を比べる．

条件は ex007（`ex007_e2_cifar10_snapshot_gradient_factorial`）の `SVRG` と同じである（学習率 0.001，ミニバッチ128（$ K = 391 $），
`reg_lambda = 5e-4`，48外側ループ，シード0〜4，random reshuffling）．48外側ループは $ \\#\\mathrm{grad}/N = 3s $ で144にあたり，
論文の予算（90，$ s = 30 $）を含む．学習と評価は `e2_training.py`，並列実行は `e2_runner.py` で行う．

結果は `outputs/ex017_e12_snapshot_error_fixed_trajectory/cifar10/SVRG/{条件}/{シード}/` に保存する．

実行例（`programs_review/programs` から）:
    python ex017_e12_snapshot_error_fixed_trajectory/cifar10/train.py --workers 5
    python ex017_e12_snapshot_error_fixed_trajectory/cifar10/train.py --seeds 0 --epochs 3 --workers 1 \\
        --output-root ../outputs/_verify/ex017/cifar10
"""

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROGRAMS_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
_REVIEW_ROOT = os.path.dirname(_PROGRAMS_DIR)
sys.path.insert(0, os.path.join(_PROGRAMS_DIR, "common"))
sys.path.insert(0, _THIS_DIR)

from e2_runner import run_main  # noqa: E402

EXPERIMENT_NAME = "ex017_e12_snapshot_error_fixed_trajectory"
NORM_TYPE = "layernorm"
SPEC = {
    "experiment": EXPERIMENT_NAME,
    "methods": ["SVRG"],
    "seeds": [0, 1, 2, 3, 4],
    "learning_rate": 0.001,
    "batch_size": 128,
    "epochs": 48,
    "reg_lambda": 5e-4,
    "output_root": os.path.join(_REVIEW_ROOT, "outputs", EXPERIMENT_NAME, "cifar10"),
    "workers": 5,
}


def _build_model(seed: int):
    """
    概要: 指定したシードでモデルを初期化する．
    引数: seed (int)．
    戻り値: model (torch.nn.Module)．
    """
    from model import AlexNetCIFARNorm, load_model
    return load_model(AlexNetCIFARNorm, seed=seed, norm_type=NORM_TYPE)


def build_problem() -> dict:
    """
    概要: 問題の定義（データ，モデル，損失，評価指標）を辞書にまとめる．並列実行の各プロセスで呼ぶ．
    引数: なし
    戻り値: problem (dict)．`e2_training.run_variance_reduced` の引数 `problem`．
    """
    from data import load_dataloader
    from model import loss_func, metrics_func
    return {
        "load_dataloader": load_dataloader,
        "build_model": _build_model,
        "loss_func": loss_func,
        "metrics_func": metrics_func,
        "reg_lambda": SPEC["reg_lambda"],
        "config_extra": {"dataset": "CIFAR-10", "model": "AlexNetCIFARNorm", "norm_type": NORM_TYPE},
    }


if __name__ == "__main__":
    from data import prepare_cache
    run_main(SPEC, build_problem, prepare_cache, __doc__)
