r"""
ex024（制御変数の係数を近似誤差で調整する ASA-SVRG）の集計と図．

比べる既存の試行は ex023 の集計（`analysis_ex023.BASELINES`）と同じで，bs32 には ex023（$ \tau = 0.3 $，$ \gamma = 0.7 $）を加える．
`programs_review/` の外にある SGD の既存のログ（同じ CIFAR-10・AlexNet（LayerNorm），学習率 0.001，$ \lambda = 5\times10^{-4} $）は
引数 `--sgd-bs32`，`--sgd-bs128` でディレクトリ（seed ごとのサブディレクトリを持つ）を渡した場合だけ比較に加える．
横軸は #grad/N である（SGD は1エポックを $ N $ と数える）．出力: `outputs/ex024_cifar10_alexnet_cv_coefficient/ex024_summary.md` と `figures/`．

実行例（`programs_review/programs` から）:
    python analysis_ex024.py
    python analysis_ex024.py \
        --sgd-bs32 <既存のoutputs>/ex0024_cifar10_alexnet_layernorm_longrun/SGD/lr0.001_bs32_normlayernorm_lambda0.0005_epochs24 \
        --sgd-bs128 <既存のoutputs>/ex0024_cifar10_alexnet_layernorm_longrun/SGD/lr0.001_bs128_normlayernorm_lambda0.0005_epochs96
"""

import argparse

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis_ex021 import OUTPUTS, grad_per_n, is_diverged, load_logs, mean_se, value_at_budget  # noqa: E402
from analysis_ex023 import BASELINES as EX023_BASELINES  # noqa: E402
from analysis_ex023 import _plot_condition  # noqa: E402

EX024 = os.path.join(OUTPUTS, "ex024_cifar10_alexnet_cv_coefficient")
FIGURE_DIR = os.path.join(EX024, "figures")
METHOD = "ASA_SVRG_cv_coefficient"
KAPPAS = ["step", "pass"]
BASELINES = {
    "bs32": EX023_BASELINES["bs32"] + [
        ("学習率を下げる版，τ = 0.3，γ = 0.7（ex023）", "lr decay tau=0.3 gamma=0.7",
         "ex023_cifar10_alexnet_monitored_lr_decay/ASA_SVRG_monitored_decay/"
         "inner_snapshot_lr0.001_bs32_lambda0.0005_tau0.3_gamma0.7_epochs18", "tab:olive", ":"),
    ],
    "bs128": EX023_BASELINES["bs128"],
}
# 対象ごとの (ミニバッチサイズ, 外側ループ数, 求め方の候補, テスト精度を示す #grad/N)
TARGET_SETTINGS = {"bs32": (32, 18, ["lag", "online"], [12, 18, 24, 36]), "bs128": (128, 48, ["online"], [48, 96])}
# `programs_review/` の外にある SGD のログのディレクトリ（対象ごと．None なら比較しない）
SGD_DIRS = {"bs32": None, "bs128": None}
CV_STYLE = {("lag", "step"): "tab:orange", ("lag", "pass"): "tab:red", ("online", "step"): "tab:green",
            ("online", "pass"): "tab:purple"}


def cv_dir(batch_size: int, rule: str, kappa: str, epochs: int) -> str:
    r"""
    概要: ex024 の条件のディレクトリを返す．
    引数: batch_size (int)．rule (str)．kappa (str)．epochs (int)．
    戻り値: path (str)．
    """
    return os.path.join(EX024, METHOD, f"inner_snapshot_lr0.001_bs{batch_size}_lambda0.0005_{rule}_kappa{kappa}"
                                       f"_epochs{epochs}")


def conditions(target: str) -> list:
    r"""
    概要: 対象の全ての条件（既存の試行と ex024 の各条件）を返す．
    引数: target (str)．"bs32" または "bs128"．
    戻り値: conds (list of dict)．`label`，`plot_label`，`logs`，`color`，`linestyle`，`cv`（ex024 なら True）．
    """
    batch_size, epochs, rules, _ = TARGET_SETTINGS[target]
    conds = [{"label": label, "plot_label": plot_label, "logs": load_logs(os.path.join(OUTPUTS, rel)),
              "color": color, "linestyle": ls, "cv": False}
             for label, plot_label, rel, color, ls in BASELINES[target]]
    if SGD_DIRS.get(target):
        sgd_logs = load_logs(SGD_DIRS[target])
        for log in sgd_logs:  # 既存の SGD のログは打ち切りの項目を持たない（発散した試行はない）
            log.setdefault("terminated", [False] * len(log["test_accuracy"]))
        conds.append({"label": "SGD，η = 0.001（既存のログ）", "plot_label": "SGD lr=1e-3", "logs": sgd_logs,
                      "color": "tab:gray", "linestyle": "-.", "cv": False})
    for rule in rules:
        for kappa in KAPPAS:
            kappa_text = "κ = 1" if kappa == "step" else "κ = K"
            conds.append({"label": f"係数調整，{rule}，{kappa_text}", "plot_label": f"cv {rule} kappa={kappa}",
                          "logs": load_logs(cv_dir(batch_size, rule, kappa, epochs)),
                          "color": CV_STYLE[(rule, kappa)], "linestyle": "-", "cv": True})
    return conds


def _finite(values) -> np.ndarray:
    r"""
    概要: 記録の列を float64 の配列にする（None は NaN）．
    引数: values (list)．
    戻り値: array (numpy.ndarray)．形状 (len(values),)．
    """
    return np.asarray([np.nan if v is None else v for v in values], dtype=np.float64)


def summary_table(target: str) -> str:
    r"""
    概要: 対象の比較表（Markdown）を作る．
    引数: target (str)．
    戻り値: table (str)．
    """
    budgets = TARGET_SETTINGS[target][3]
    header = ("| 条件 | seed 数 | 記録の終わり（#grad/N） | " + " | ".join(f"テスト精度（#grad/N = {b}）" for b in budgets)
              + f" | 最良のテスト精度 | 発散（#grad/N = {budgets[-1]}） | c の平均（全外側ループ） |")
    lines = [header, "|" + "---|" * (len(budgets) + 6)]
    for cond in conditions(target):
        logs = cond["logs"]
        if not logs:
            lines.append(f"| {cond['label']} | 0 |" + " — |" * (len(budgets) + 4))
            continue
        if all(grad_per_n(log)[-1] < b - 1e-9 and not log["terminated"][-1] for log in logs for b in budgets[-1:]):
            reached = [b for b in budgets if all(grad_per_n(log)[-1] >= b - 1e-9 for log in logs)]
        else:
            reached = budgets
        accs = [mean_se([value_at_budget(log, "test_accuracy", b) for log in logs]) if b in reached else "記録なし"
                for b in budgets]
        best = mean_se([np.nanmax(_finite(log["test_accuracy"])) for log in logs])
        diverged = sum(is_diverged(log, budgets[-1]) for log in logs)
        ends = sorted({f"{grad_per_n(log)[-1]:.0f}" for log in logs}, key=float)
        coef = mean_se([np.nanmean(_finite(log["coef_mean"])[1:]) for log in logs]) if cond["cv"] else "—"
        lines.append(f"| {cond['label']} | {len(logs)} | {'，'.join(ends)} | {' | '.join(accs)} | {best} | "
                     f"{diverged}/{len(logs)} | {coef} |")
    return "\n".join(lines)


def coefficient_table(target: str) -> str:
    r"""
    概要: ex024 の条件ごと・seed ごとに，外側ループごとの c の平均の推移，r_s の最大値，σ_B²/‖∇f‖² の中央値，発散の有無を表にする．
    引数: target (str)．
    戻り値: table (str)．
    """
    budgets = TARGET_SETTINGS[target][3]
    lines = ["| 条件 | seed | c の平均（外側ループ 1，2，3，最後） | c の最小値 | r_s の最大値 | σ_B²/‖∇f‖² の中央値 | "
             "最大のテスト精度（外側ループ） | 発散 |", "|---|---:|---|---:|---:|---:|---|---|"]
    for cond in conditions(target):
        if not cond["cv"]:
            continue
        for log in cond["logs"]:
            coef = _finite(log["coef_mean"])
            picks = [coef[i] for i in (1, 2, 3) if i < len(coef)] + [coef[-1]]
            acc = _finite(log["test_accuracy"])
            peak = int(np.nanargmax(acc))
            diverged = "あり" if is_diverged(log, budgets[-1]) else "なし"
            lines.append(f"| {cond['label']} | {log['seed']} | {'，'.join(f'{c:.3f}' for c in picks)} | "
                         f"{np.nanmin(_finite(log['coef_min'])[1:]):.3g} | {np.nanmax(_finite(log['monitor_ratio'])):.3g} | "
                         f"{np.nanmedian(_finite(log['noise_ratio'])):.3g} | {acc[peak]:.4f}（{peak}） | {diverged} |")
    return "\n".join(lines)


def plot_target(target: str) -> list:
    r"""
    概要: 対象のテスト精度・学習損失（全条件），監視の比・係数・ノイズの比（ex024 のみ）の図を保存する．
    引数: target (str)．
    戻り値: paths (list of str)．
    """
    os.makedirs(FIGURE_DIR, exist_ok=True)
    conds = conditions(target)
    specs = [("test_accuracy", "test accuracy", False, False), ("train_loss", "train loss", True, False),
             ("monitor_ratio", "monitored ratio r_s", True, True), ("coef_mean", "mean coefficient c in pass", False, True),
             ("noise_ratio", "sigma_B^2 / ||grad f||^2", True, True)]
    paths = []
    for key, ylabel, log_y, cv_only in specs:
        fig, ax = plt.subplots(figsize=(5, 5))
        for cond in conds:
            if cv_only and not cond["cv"]:
                continue
            _plot_condition(ax, cond, key)
        if key == "test_accuracy":
            ax.set_ylim(0.0, 0.8)
        if key == "train_loss":
            ax.set_ylim(0.3, 10.0)
        if key == "coef_mean":
            ax.set_ylim(-0.02, 1.02)
        if log_y:
            ax.set_yscale("log")
        ax.set(xlabel="#grad / N", ylabel=ylabel, title=f"CIFAR-10 AlexNet-LN, {target}, snapshot")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
        path = os.path.join(FIGURE_DIR, f"{target}_{key}.png")
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        paths.append(path)
    return paths


def write_summary(targets=("bs32", "bs128")) -> str:
    r"""
    概要: 集計表と図を Markdown にまとめて保存し，その内容を返す．
    引数: targets (tuple of str)．
    戻り値: text (str)．
    """
    lines = ["# ex024：制御変数の係数を近似誤差で調整する ASA-SVRG の集計", "",
             "CIFAR-10・AlexNet（LayerNorm），学習率 0.001，λ = 5×10⁻⁴，内側ループの開始点 snapshot．"
             "値は5 seed の平均 ± 標準誤差（打ち切りで予算に届かない seed は除く）である．"
             "発散はテスト精度が 0.2 以下，または打ち切りとした．"
             "係数は c = σ_B²/(σ_B² + κ‖e_s‖²) で，lag は前の外側ループの厳密な値，online は外側ループ途中の部分和から求める．", ""]
    for target in targets:
        paths = plot_target(target)
        lines += [f"## {target}", "", summary_table(target), "", "### 係数の記録", "", coefficient_table(target), ""]
        lines += [f"![{os.path.basename(p)}](figures/{os.path.basename(p)})" for p in paths] + [""]
    text = "\n".join(lines)
    path = os.path.join(EX024, "ex024_summary.md")
    os.makedirs(EX024, exist_ok=True)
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
    parser.add_argument("--sgd-bs32", default=None, help="ミニバッチ32 の SGD のログのディレクトリ")
    parser.add_argument("--sgd-bs128", default=None, help="ミニバッチ128 の SGD のログのディレクトリ")
    return parser.parse_args()


if __name__ == "__main__":
    _args = parse_args()
    SGD_DIRS.update({"bs32": _args.sgd_bs32, "bs128": _args.sgd_bs128})
    write_summary()
