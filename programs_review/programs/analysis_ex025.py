r"""
ex025（平均勾配と平均パラメータを移動平均で更新し続ける分散削減法）の集計と図．

比べる既存の試行（CIFAR-10・AlexNet（LayerNorm），ミニバッチ128，学習率 0.001，$ \lambda = 5\times10^{-4} $）は
ex002 の SVRG・ASA-SVRG と ex020 の重み付き ASA-SVRG である（ASA-SVRG は内側ループの開始点 snapshot と last_iterate の両方）．
`programs_review/` の外にある SGD の既存のログは，引数 `--sgd` でディレクトリ（seed ごとのサブディレクトリを持つ）を渡した場合だけ加える．
近似誤差の比 $ r = \|{\mathbf g} - \nabla f({\mathbf z})\|^{2}/\|\nabla f({\mathbf z})\|^{2} $ は，どの手法も記録の `approx_error / full_grad_norm_sq` から求める．
横軸は #grad/N である．出力: `outputs/ex025_cifar10_alexnet_ema_vr/ex025_summary.md` と `figures/`．

実行例（`programs_review/programs` から）:
    python analysis_ex025.py
    python analysis_ex025.py --sgd <既存のoutputs>/ex0024_cifar10_alexnet_layernorm_longrun/SGD/lr0.001_bs128_normlayernorm_lambda0.0005_epochs96
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis_ex021 import OUTPUTS, grad_per_n, is_diverged, load_logs, mean_se, value_at_budget  # noqa: E402
from analysis_ex023 import _plot_condition  # noqa: E402

EX025 = os.path.join(OUTPUTS, "ex025_cifar10_alexnet_ema_vr")
FIGURE_DIR = os.path.join(EX025, "figures")
METHOD = "EMA_VR"
WINDOWS = [0.25, 1.0, 4.0]
EPOCHS = 48
BUDGETS = [24, 48, 96]
# 比べる既存の試行：(表示名, 図の凡例, ディレクトリ, 色, 線種)
BASELINES = [
    ("SVRG（ex002）", "SVRG", "ex002_e0_cifar10_alexnet_layernorm/SVRG/inner_snapshot_lr0.001_bs128_lambda0.0005_epochs48",
     "black", "--"),
    ("ASA-SVRG（ex002）", "ASA-SVRG",
     "ex002_e0_cifar10_alexnet_layernorm/ASAI_SVRG/inner_snapshot_lr0.001_bs128_lambda0.0005_epochs48", "tab:blue", "--"),
    ("ASA-SVRG 重み付き（ex020）", "ASA-SVRG weighted",
     "ex020_batch_weighted_asa_svrg/cifar10/ASA_SVRG_batch_weighted/inner_snapshot_lr0.001_bs128_lambda0.0005_epochs48",
     "tab:cyan", ":"),
    # 移動平均版は w を平均点に戻さないので，内側ループを最後の点から続ける last_iterate も比べる．
    ("ASA-SVRG，last_iterate（ex002）", "ASA-SVRG last_iterate",
     "ex002_e0_cifar10_alexnet_layernorm/ASAI_SVRG/inner_last_iterate_lr0.001_bs128_lambda0.0005_epochs48",
     "tab:green", "--"),
    ("ASA-SVRG 重み付き，last_iterate（ex020）", "ASA-SVRG weighted last_iterate",
     "ex020_batch_weighted_asa_svrg/cifar10/ASA_SVRG_batch_weighted/inner_last_iterate_lr0.001_bs128_lambda0.0005_epochs48",
     "tab:olive", ":"),
]
# `programs_review/` の外にある SGD のログのディレクトリ（None なら比較しない）
SGD_DIR = None
WINDOW_STYLE = {0.25: "tab:orange", 1.0: "tab:red", 4.0: "tab:purple"}


def ema_dir(window: float) -> str:
    r"""
    概要: ex025 の条件のディレクトリを返す．
    引数: window (float)．窓の長さ（エポック）．
    戻り値: path (str)．
    """
    return os.path.join(EX025, METHOD, f"ema_lr0.001_bs128_lambda0.0005_window{window}_epochs{EPOCHS}")


def _with_ratio(logs: list) -> list:
    r"""
    概要: 各ログに近似誤差の比 `ratio` を加え，`terminated` が無ければ False で補う．
    引数: logs (list of dict)．
    戻り値: logs (list of dict)．同じオブジェクト．
    """
    for log in logs:
        n = len(log["test_accuracy"])
        log.setdefault("terminated", [False] * n)
        if "approx_error" in log and "full_grad_norm_sq" in log:
            err = np.asarray(log["approx_error"], dtype=np.float64)
            full = np.asarray(log["full_grad_norm_sq"], dtype=np.float64)
            log["ratio"] = list(np.where(full > 0, err / np.where(full > 0, full, 1.0), np.nan))
    return logs


def conditions() -> list:
    r"""
    概要: 全ての条件（既存の試行，SGD（指定時），ex025 の各窓の長さ）を返す．
    引数: なし
    戻り値: conds (list of dict)．`label`，`plot_label`，`logs`，`color`，`linestyle`，`ema`（ex025 なら True）．
    """
    conds = [{"label": label, "plot_label": plot, "logs": _with_ratio(load_logs(os.path.join(OUTPUTS, rel))),
              "color": color, "linestyle": ls, "ema": False} for label, plot, rel, color, ls in BASELINES]
    if SGD_DIR:
        conds.append({"label": "SGD（既存のログ）", "plot_label": "SGD", "logs": _with_ratio(load_logs(SGD_DIR)),
                      "color": "tab:gray", "linestyle": "-.", "ema": False})
    for window in WINDOWS:
        conds.append({"label": f"移動平均版，W = {window:g} エポック", "plot_label": f"EMA W={window:g}",
                      "logs": _with_ratio(load_logs(ema_dir(window))), "color": WINDOW_STYLE[window], "linestyle": "-",
                      "ema": True})
    return conds


def _median_ratio(log: dict, first: int, last: int) -> float:
    r"""
    概要: 記録点 `first`〜`last`（エポック）の近似誤差の比の中央値を返す．
    引数: log (dict)．first，last (int)．
    戻り値: value (float)．比の記録が無ければ NaN．
    """
    if "ratio" not in log:
        return float("nan")
    values = np.asarray(log["ratio"][first:last + 1], dtype=np.float64)
    return float(np.nanmedian(values)) if np.any(np.isfinite(values)) else float("nan")


def summary_table() -> str:
    r"""
    概要: 比較表（Markdown）を作る．ex025 は平均点 $ \bar{\mathbf z} $ と現在の点 $ {\mathbf w} $ の両方のテスト精度を示す．
    引数: なし
    戻り値: table (str)．
    """
    header = ("| 条件 | seed 数 | " + " | ".join(f"テスト精度（#grad/N = {b}）" for b in BUDGETS)
              + " | w のテスト精度（#grad/N = 96） | 発散 | r の中央値（エポック 1〜5） | r の中央値（エポック 6〜48） |")
    lines = [header, "|" + "---|" * (len(BUDGETS) + 6)]
    for cond in conditions():
        logs = cond["logs"]
        if not logs:
            lines.append(f"| {cond['label']} | 0 |" + " — |" * (len(BUDGETS) + 4))
            continue
        accs = []
        for b in BUDGETS:
            if all(grad_per_n(log)[-1] >= b - 1e-9 or log["terminated"][-1] for log in logs):
                accs.append(mean_se([value_at_budget(log, "test_accuracy", b) for log in logs]))
            else:
                accs.append("記録なし")
        w_acc = mean_se([value_at_budget({**log, "test_accuracy": log["w_test_accuracy"]}, "test_accuracy", 96)
                         for log in logs]) if cond["ema"] else "—"
        diverged = sum(is_diverged(log, BUDGETS[-1]) for log in logs)
        early = mean_se([_median_ratio(log, 1, 5) for log in logs]) if "ratio" in logs[0] else "—"
        late = mean_se([_median_ratio(log, 6, 48) for log in logs]) if "ratio" in logs[0] else "—"
        lines.append(f"| {cond['label']} | {len(logs)} | {' | '.join(accs)} | {w_acc} | {diverged}/{len(logs)} | "
                     f"{early} | {late} |")
    return "\n".join(lines)


def ratio_table() -> str:
    r"""
    概要: ex025 の条件ごとに，エポック 1，5，10，24，48 の近似誤差の比 r と，標本誤差からの予想値・分散の比の seed 平均を表にする．
    引数: なし
    戻り値: table (str)．
    """
    epochs = [1, 5, 10, 24, 48]
    lines = ["| 条件 | 項目 | " + " | ".join(f"エポック {e}" for e in epochs) + " |", "|---|---|" + "---:|" * len(epochs)]
    keys = [("ratio", "r（実測）"), ("predicted_ratio", "r の予想（標本誤差のみ）"), ("noise_ratio", "σ_B²/‖∇f‖²")]
    for cond in conditions():
        if not cond["ema"] or not cond["logs"]:
            continue
        for key, name in keys:
            cells = []
            for e in epochs:
                vals = [log[key][e] for log in cond["logs"] if e < len(log[key])]
                cells.append(f"{np.nanmean(vals):.3g}" if vals else "—")
            lines.append(f"| {cond['label']} | {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_all() -> list:
    r"""
    概要: テスト精度（$ \bar{\mathbf z} $ と $ {\mathbf w} $），学習損失，近似誤差の比，分散の比の図を保存する．
    引数: なし
    戻り値: paths (list of str)．
    """
    os.makedirs(FIGURE_DIR, exist_ok=True)
    conds = conditions()
    specs = [("test_accuracy", "test accuracy (z_bar / snapshot)", False, False),
             ("w_test_accuracy", "test accuracy (current w)", False, True),
             ("train_loss", "train loss (z_bar / snapshot)", True, False),
             ("ratio", "approx. error ratio r", True, False),
             ("noise_ratio", "sigma_B^2 / ||grad f||^2", True, True)]
    paths = []
    for key, ylabel, log_y, ema_only in specs:
        fig, ax = plt.subplots(figsize=(5, 5))
        for cond in conds:
            if ema_only and not cond["ema"]:
                continue
            _plot_condition(ax, cond, key)
        if "accuracy" in key:
            ax.set_ylim(0.0, 0.8)
        if key == "train_loss":
            ax.set_ylim(0.2, 3.0)
        if log_y:
            ax.set_yscale("log")
        ax.set(xlabel="#grad / N", ylabel=ylabel, title="CIFAR-10 AlexNet-LN, bs128")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
        path = os.path.join(FIGURE_DIR, f"bs128_{key}.png")
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        paths.append(path)
    return paths


def write_summary() -> str:
    r"""
    概要: 集計表と図を Markdown にまとめて保存し，その内容を返す．
    引数: なし
    戻り値: text (str)．
    """
    paths = plot_all()
    lines = ["# ex025：平均勾配と平均パラメータを移動平均で更新し続ける分散削減法の集計", "",
             "CIFAR-10・AlexNet（LayerNorm），ミニバッチ128，学習率 0.001，λ = 5×10⁻⁴．"
             "値は5 seed の平均 ± 標準誤差である．テスト精度は，ex025 は平均点 z̄，ASA-SVRG・SVRG はスナップショット，SGD は最後の反復点で評価した．"
             "発散はテスト精度が 0.2 以下，または打ち切りとした．r は全勾配の推定の近似誤差の比である．", "",
             summary_table(), "", "## 近似誤差の比の推移（seed 平均）", "", ratio_table(), ""]
    lines += [f"![{os.path.basename(p)}](figures/{os.path.basename(p)})" for p in paths] + [""]
    text = "\n".join(lines)
    os.makedirs(EX025, exist_ok=True)
    path = os.path.join(EX025, "ex025_summary.md")
    with open(path, "w") as f:
        f.write(text)
    print(f"保存しました: {path}")
    return text


def parse_args() -> argparse.Namespace:
    r"""
    概要: コマンドライン引数を解釈する．
    引数: なし
    戻り値: args (argparse.Namespace)．
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sgd", default=None, help="ミニバッチ128 の SGD のログのディレクトリ")
    return parser.parse_args()


if __name__ == "__main__":
    SGD_DIR = parse_args().sgd
    write_summary()
