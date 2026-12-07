r"""
ex020（Mushroom）：ミニバッチの大きさで重み付けした ASA-SVRG（`ASASVRGBatchWeighted`）と，既存の ASA-SVRG（`ASAISVRG`）を，
ミニバッチ学習で比べるスクリプト．

| 項目 | 設定 |
|---|---|
| データ | Mushroom（ex006 と同じ前処理．seed ごとに 9:1 に分割，$ N_{\mathrm{train}} = 7311 $） |
| 目的関数 | L2正則化付きロジスティック回帰（ex006 と同じ） |
| 定数 | seed ごと（E13・ex018 と同じ）：$ L_{0} = \frac{1}{4}\max_{n}\|\tilde{\mathbf x}_{n}\|^{2} $，$ \lambda = 0.03L_{0} $，$ L = L_{0} + \lambda $ |
| 学習率 | $ \eta = c/(3L) $，$ c \in \{0.99, 0.099\} $ |
| ミニバッチサイズ | 32，128，512，2048（余りはそれぞれ 15，15，143，1167．`drop_last=False` と同じく最後のミニバッチだけが小さい） |
| サンプリング | random reshuffling（外側ループごとに `rng.permutation(N)` を作り，先頭から $ B $ 件ずつに分ける） |
| 手法 | `ASA_SVRG`（既存，$ \bar{\mathbf g} $ はイテレーションごとに等しい重み），`ASA_SVRG_batch_weighted`（提案，ミニバッチの大きさの重み） |
| 内側ループの開始点 | `snapshot`（reset），`last_iterate`（continue） |
| 外側ループ | 100 |
| シード | 0〜4 |

2つの手法は同じ seed で同じ添字の列を使う（`rng = default_rng(seed)`，乱数を消費するのは添字の列の生成だけ）．
評価はスナップショット $ {\mathbf z}_{s} $ で行い，目的関数誤差 $ f({\mathbf z}_{s}) - f({\mathbf w}^{*}) $，
近似誤差 $ \|{\mathbf g}_{s} - \nabla f({\mathbf z}_{s})\|^{2} $，全勾配のノルムの2乗，テスト精度を記録する．

結果は `outputs/ex020_batch_weighted_asa_svrg/mushroom/{手法}/inner_{開始点}_bs{B}_eta{c}_3L_epochs{外側ループ}/{seed}/` に保存する．

実行例（`programs_review/programs` から）:
    python ex020_batch_weighted_asa_svrg/mushroom/train.py --workers 30
    python ex020_batch_weighted_asa_svrg/mushroom/train.py --seeds 0 --epochs 3 --output-root ../outputs/_verify/ex020/mushroom
"""

import argparse
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

for _thread_env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_thread_env, "1")

import numpy as np  # noqa: E402
import scipy.optimize as scipy_opt  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_EXPERIMENT_DIR = os.path.dirname(_THIS_DIR)
_PROGRAMS_DIR = os.path.dirname(_EXPERIMENT_DIR)
_REVIEW_ROOT = os.path.dirname(_PROGRAMS_DIR)
sys.path.insert(0, os.path.join(_PROGRAMS_DIR, "common"))
sys.path.insert(0, _EXPERIMENT_DIR)
sys.path.insert(0, _THIS_DIR)

from machine_learning_utils import ResultLogger, set_seed  # noqa: E402
from optimizers import ASAISVRG  # noqa: E402
from asa_svrg_batch_weighted import ASASVRGBatchWeighted, scheduled_batch_sizes  # noqa: E402
from data import load_dataloader  # noqa: E402
from model import compute_accuracy, compute_gradient, compute_loss, load_model, set_model_params  # noqa: E402

EXPERIMENT_NAME = "ex020_batch_weighted_asa_svrg"
OUTPUT_ROOT = os.path.join(_REVIEW_ROOT, "outputs", EXPERIMENT_NAME, "mushroom")
METHODS = ["ASA_SVRG", "ASA_SVRG_batch_weighted"]
INNER_STARTS = ["snapshot", "last_iterate"]
BATCH_SIZES = [32, 128, 512, 2048]
ETA_FACTORS = [0.99, 0.099]
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 100
LAMBDA_RATIO = 0.03

METRIC_NAMES = (
    "epoch",
    "oracle_calls",
    "grad_per_n",
    "elapsed_time",
    "objective_gap",
    "grad_norm_sq",
    "accuracy",
    "approx_error",
    "test_correct",
    "approx_cos",
    "terminated",
)


def compute_smoothness_constant(X: np.ndarray, reg_lambda: float) -> float:
    r"""
    概要: $ L = \frac{1}{4}\max_{n}\|\tilde{\mathbf x}_{n}\|^{2} + \lambda $ を計算する（ex006 と同じ）．
    引数:
        X (numpy.ndarray)，形状 (N, d)．標準化済みの特徴量．
        reg_lambda (float)．L2正則化係数．
    戻り値: L (float)．
    """
    X_augmented = np.hstack([X, np.ones((X.shape[0], 1))])
    return 0.25 * float((X_augmented ** 2).sum(axis=1).max()) + reg_lambda


def compute_optimal_solution(X_train: np.ndarray, y_train: np.ndarray, reg_lambda: float) -> float:
    r"""
    概要: 最適値 $ f({\mathbf w}^{*}) $ を L-BFGS-B で求める（ex006 と同じ設定）．
    引数:
        X_train (numpy.ndarray)，形状 (N, d)．y_train (numpy.ndarray)，形状 (N,)．reg_lambda (float)．
    戻り値: f_star (float)．
    """
    N, d = X_train.shape

    def objective_and_grad(wb):
        w, b = wb[:-1], wb[-1]
        p = 1.0 / (1.0 + np.exp(-(X_train @ w + b)))
        p_clipped = np.clip(p, 1e-12, 1.0 - 1e-12)
        bce = np.mean(-(y_train * np.log(p_clipped) + (1.0 - y_train) * np.log(1.0 - p_clipped)))
        reg = 0.5 * reg_lambda * (w @ w + b * b)
        grad_w = (X_train.T @ (p - y_train)) / N + reg_lambda * w
        grad_b = np.mean(p - y_train) + reg_lambda * b
        return bce + reg, np.concatenate([grad_w, [grad_b]])

    result = scipy_opt.minimize(objective_and_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B",
                                options={"maxiter": 20000, "ftol": 1e-18, "gtol": 1e-14})
    return float(result.fun)


def load_problem(seed: int) -> dict:
    r"""
    概要: seed のデータ（学習・テスト）と定数（$ L_{0} $，$ \lambda $，$ L $，$ f({\mathbf w}^{*}) $）を用意する．
    引数: seed (int)．
    戻り値: problem (dict)．`X_train`，`y_train`，`X_test`，`y_test`（torch.Tensor，float64），`L0`，`reg_lambda`，`L`，`f_star`，`N_train`．
    """
    train_dataloader, test_dataloader = load_dataloader(seed=seed, batch_size=1)
    X_train, y_train = train_dataloader.dataset.tensors
    X_test, y_test = test_dataloader.dataset.tensors
    L0 = compute_smoothness_constant(X_train.numpy(), reg_lambda=0.0)
    reg_lambda = LAMBDA_RATIO * L0
    f_star = compute_optimal_solution(X_train.numpy(), y_train.numpy(), reg_lambda)
    return {"X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test, "L0": L0,
            "reg_lambda": reg_lambda, "L": L0 + reg_lambda, "f_star": f_star, "N_train": X_train.shape[0]}


def evaluate_point(model, problem: dict) -> tuple:
    r"""
    概要: パラメータにおける全勾配，そのノルムの2乗，目的関数誤差，テスト精度，テストの正解数を求める．
    引数: model (torch.nn.Module)．problem (dict)．`load_problem` の戻り値．
    戻り値: (true_full_grad (list of torch.Tensor), grad_norm_sq (float), objective_gap (float), accuracy (float), test_correct (int))．
    """
    reg_lambda = problem["reg_lambda"]
    true_full_grad = compute_gradient(model, problem["X_train"], problem["y_train"], reg_lambda)
    grad_norm_sq = sum(torch.sum(g ** 2).item() for g in true_full_grad)
    objective_gap = compute_loss(model, problem["X_train"], problem["y_train"], reg_lambda) - problem["f_star"]
    accuracy = compute_accuracy(model, problem["X_test"], problem["y_test"])
    with torch.no_grad():
        pred = (torch.sigmoid(model(problem["X_test"])) >= 0.5).to(problem["y_test"].dtype)
        test_correct = int((pred == problem["y_test"]).sum().item())
    return true_full_grad, grad_norm_sq, objective_gap, accuracy, test_correct


def compute_approx_statistics(snapshot_grad: list, true_full_grad: list) -> tuple:
    r"""
    概要: 近似誤差 $ \|{\mathbf g}_{s} - \nabla f({\mathbf z}_{s})\|^{2} $ とコサイン類似度を求める（ex006 と同じ）．
    引数: snapshot_grad (list of torch.Tensor)．true_full_grad (list of torch.Tensor)．
    戻り値: (approx_error (float), approx_cos (float，どちらかのノルムが0なら NaN))．
    """
    approx_error = sum(torch.sum((a - b) ** 2).item() for a, b in zip(snapshot_grad, true_full_grad))
    inner = sum(torch.sum(a * b).item() for a, b in zip(snapshot_grad, true_full_grad))
    g_norm = np.sqrt(sum(torch.sum(g ** 2).item() for g in snapshot_grad))
    t_norm = np.sqrt(sum(torch.sum(g ** 2).item() for g in true_full_grad))
    return approx_error, (float(inner / (g_norm * t_norm)) if g_norm * t_norm > 0.0 else float("nan"))


def split_into_batches(indices: np.ndarray, batch_size: int) -> list:
    r"""
    概要: 添字の列を先頭から `batch_size` 件ずつに分ける（最後だけ余り．`DataLoader(drop_last=False)` と同じ）．
    引数: indices (numpy.ndarray)，形状 (N,)．batch_size (int)．
    戻り値: batches (list of numpy.ndarray)．
    """
    return [indices[start:start + batch_size] for start in range(0, len(indices), batch_size)]


def build_optimizer(method: str, model, eta: float, n_train: int, batch_size: int):
    r"""
    概要: 手法名に対応する Optimizer を作る．
    引数: method (str)．`METHODS` のいずれか．model (torch.nn.Module)．eta (float)．n_train (int)．batch_size (int)．
    戻り値: optimizer (torch.optim.Optimizer)．
    """
    K = len(scheduled_batch_sizes(n_train, batch_size))
    if method == "ASA_SVRG":
        return ASAISVRG(model.parameters(), lr=eta, K=K)
    if method == "ASA_SVRG_batch_weighted":
        return ASASVRGBatchWeighted(model.parameters(), lr=eta, K=K, n_train=n_train, batch_size=batch_size)
    raise ValueError(f"未知の手法: {method}")


def run_inner_loop(model, snapshot_model, optimizer, problem: dict, batches: list) -> None:
    r"""
    概要: 1回の内側ループ（ミニバッチの列を1回ずつ使う）を実行する．
    引数:
        model (torch.nn.Module)．$ {\mathbf w}_{s}^{k} $．snapshot_model (torch.nn.Module)．$ {\mathbf z}_{s} $．
        optimizer (torch.optim.Optimizer)．problem (dict)．batches (list of numpy.ndarray)．
    戻り値: なし
    """
    X, y, reg_lambda = problem["X_train"], problem["y_train"], problem["reg_lambda"]
    weighted = isinstance(optimizer, ASASVRGBatchWeighted)
    for batch in batches:
        index = torch.from_numpy(batch)
        X_b, y_b = X[index], y[index]
        compute_gradient(model, X_b, y_b, reg_lambda)
        grad_at_snapshot = compute_gradient(snapshot_model, X_b, y_b, reg_lambda)
        if weighted:
            optimizer.step(grad_at_snapshot, batch_size=len(batch))
        else:
            optimizer.step(grad_at_snapshot)


def run_training(task: dict, problem: dict, logger: ResultLogger) -> None:
    r"""
    概要: 1つの試行を学習し，外側ループごとの評価を `logger` に記録する．目的関数誤差が非有限になった外側ループで打ち切る．
    引数: task (dict)．`method`，`inner_start`，`batch_size`，`eta_factor`，`seed`，`epochs`．problem (dict)．logger (ResultLogger)．
    戻り値: なし
    """
    seed, batch_size, epochs = task["seed"], task["batch_size"], task["epochs"]
    N = problem["N_train"]
    eta = task["eta_factor"] / (3.0 * problem["L"])
    input_dim = problem["X_train"].shape[1]
    model = load_model(seed=seed, input_dim=input_dim)
    snapshot_model = load_model(seed=seed, input_dim=input_dim)
    optimizer = build_optimizer(task["method"], model, eta, N, batch_size)
    rng = np.random.default_rng(seed)

    true_full_grad, grad_norm_sq, objective_gap, accuracy, test_correct = evaluate_point(snapshot_model, problem)
    approx_error, approx_cos = compute_approx_statistics(optimizer.get_snapshot_gradient(), true_full_grad)
    logger(0, 0, 0.0, 0.0, objective_gap, grad_norm_sq, accuracy, approx_error, test_correct, approx_cos, False)
    oracle_calls, elapsed_time = 0, 0.0
    desc = f"{task['method']} {task['inner_start']} bs={batch_size} c={task['eta_factor']} seed={seed}"
    for epoch in tqdm(range(1, epochs + 1), desc=desc, leave=False):
        batches = split_into_batches(rng.permutation(N), batch_size)
        start_time = time.perf_counter()
        optimizer.begin_epoch(rng)
        run_inner_loop(model, snapshot_model, optimizer, problem, batches)
        optimizer.end_epoch()
        set_model_params(snapshot_model, optimizer.get_snapshot_params())
        if task["inner_start"] == "snapshot":
            set_model_params(model, optimizer.get_snapshot_params())
        elapsed_time += time.perf_counter() - start_time
        oracle_calls += 2 * N

        true_full_grad, grad_norm_sq, objective_gap, accuracy, test_correct = evaluate_point(snapshot_model, problem)
        approx_error, approx_cos = compute_approx_statistics(optimizer.get_snapshot_gradient(), true_full_grad)
        terminated = not np.isfinite(objective_gap)
        logger(epoch, oracle_calls, oracle_calls / N, elapsed_time, objective_gap, grad_norm_sq, accuracy,
               approx_error, test_correct, approx_cos, terminated)
        if terminated:
            break


def is_run_completed(target_dir: str, epochs: int) -> bool:
    r"""
    概要: 正常に終了した結果（`log.json` と `config.json`，記録した外側ループ数が `epochs` または打ち切り）があるかを調べる．
    引数: target_dir (str)．epochs (int)．
    戻り値: completed (bool)．
    """
    config_path = os.path.join(target_dir, "config.json")
    if not (os.path.exists(config_path) and os.path.exists(os.path.join(target_dir, "log.json"))):
        return False
    with open(config_path) as f:
        config = json.load(f)
    return config.get("recorded_epochs") == epochs or bool(config.get("terminated"))


def run_single_experiment(task: dict) -> None:
    r"""
    概要: 1つの試行を実行し，`log.json` と `config.json` を保存する．完了済みなら何もしない．
    引数: task (dict)．`build_tasks` の要素．
    戻り値: なし
    """
    target_dir = task["target_dir"]
    if is_run_completed(target_dir, task["epochs"]):
        print(f"[skip] {target_dir}", flush=True)
        return
    os.makedirs(target_dir, exist_ok=True)
    torch.set_num_threads(1)
    set_seed(task["seed"])
    problem = load_problem(task["seed"])
    logger = ResultLogger()
    logger.set_names(*METRIC_NAMES)
    run_training(task, problem, logger)
    logger.save(os.path.join(target_dir, "log.json"))
    sizes = scheduled_batch_sizes(problem["N_train"], task["batch_size"])
    config = {
        "experiment": EXPERIMENT_NAME, "dataset": "Mushroom", "method": task["method"],
        "inner_start": task["inner_start"], "seed": task["seed"], "batch_size": task["batch_size"],
        "eta_factor": task["eta_factor"], "learning_rate": task["eta_factor"] / (3.0 * problem["L"]),
        "epochs": task["epochs"], "N_train": problem["N_train"], "K": len(sizes), "last_batch_size": sizes[-1],
        "L0": problem["L0"], "L": problem["L"], "reg_lambda": problem["reg_lambda"], "f_star": problem["f_star"],
        "sampling": "random_reshuffle", "evaluation_point": "snapshot z_s",
        "terminated": bool(logger["terminated"][-1]), "recorded_epochs": len(logger["epoch"]) - 1,
    }
    with open(os.path.join(target_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)
    print(f"[done] {target_dir}", flush=True)


def condition_name(inner_start: str, batch_size: int, eta_factor: float, epochs: int) -> str:
    r"""
    概要: 条件のディレクトリ名を返す．
    引数: inner_start (str)．batch_size (int)．eta_factor (float)．epochs (int)．
    戻り値: name (str)．
    """
    return f"inner_{inner_start}_bs{batch_size}_eta{eta_factor}_3L_epochs{epochs}"


def build_tasks(methods, inner_starts, batch_sizes, eta_factors, seeds, epochs, output_root) -> list:
    r"""
    概要: 全ての条件の組（`itertools.product`）のタスクを作る．
    引数: methods, inner_starts, batch_sizes, eta_factors, seeds (list)．epochs (int)．output_root (str)．
    戻り値: tasks (list of dict)．
    """
    tasks = []
    for method, inner_start, batch_size, eta_factor, seed in itertools.product(
            methods, inner_starts, batch_sizes, eta_factors, seeds):
        tasks.append({
            "method": method, "inner_start": inner_start, "batch_size": batch_size, "eta_factor": eta_factor,
            "seed": seed, "epochs": epochs,
            "target_dir": os.path.join(output_root, method, condition_name(inner_start, batch_size, eta_factor, epochs),
                                       str(seed)),
        })
    return tasks


def parse_args() -> argparse.Namespace:
    r"""
    概要: コマンドライン引数を解釈する．
    引数: なし
    戻り値: args (argparse.Namespace)．
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--inner-starts", nargs="+", default=INNER_STARTS, choices=INNER_STARTS)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=BATCH_SIZES)
    parser.add_argument("--eta-factors", nargs="+", type=float, default=ETA_FACTORS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--output-root", default=OUTPUT_ROOT)
    parser.add_argument("--workers", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    r"""
    概要: 全てのタスクを並列に実行する．
    引数: なし
    戻り値: なし
    """
    args = parse_args()
    tasks = build_tasks(args.methods, args.inner_starts, args.batch_sizes, args.eta_factors, args.seeds,
                        args.epochs, os.path.abspath(args.output_root))
    num_workers = max(1, min(args.workers, len(tasks)))
    print(f"タスク数: {len(tasks)}，並列プロセス数: {num_workers}", flush=True)
    with Pool(processes=num_workers, maxtasksperchild=1) as pool:
        pool.map(run_single_experiment, tasks, chunksize=1)
    print("全ての学習が終了しました．", flush=True)


if __name__ == "__main__":
    main()
