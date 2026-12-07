r"""
ex023（近似誤差の比が大きくなったら学習率を下げる ASA-SVRG）の集計と図．

比べる既存の試行（CIFAR-10・AlexNet（LayerNorm），内側ループの開始点 snapshot）:

| 対象 | 既存の試行 |
|---|---|
| bs32 | ex004 の SVRG・ASA-SVRG（$ \eta = 10^{-3} $），ex022 の ASA-SVRG（$ \eta = 2.5\times10^{-4} $），ex021 の監視 restart（$ \tau = 0.5 $）・restart_halve（$ \tau = 0.3, 0.5 $） |
| bs128 | ex002 の SVRG・ASA-SVRG，ex020 の重み付き ASA-SVRG，ex021 の監視 restart（$ \tau = 0.3 $） |

横軸は #grad/N である．出力: `outputs/ex023_cifar10_alexnet_monitored_lr_decay/ex023_summary.md` と `figures/`．

実行例（`programs_review/programs` から）:
    python analysis_ex023.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis_ex021 import OUTPUTS, grad_per_n, is_diverged, load_logs, mean_se, value_at_budget  # noqa: E402

EX023 = os.path.join(OUTPUTS, "ex023_cifar10_alexnet_monitored_lr_decay")
FIGURE_DIR = os.path.join(EX023, "figures")
METHOD = "ASA_SVRG_monitored_decay"
GAMMAS = [0.5, 0.7]
_EX021 = "ex021_cifar10_alexnet_guarded_asa_svrg"

# 対象ごとの (表示名, 図の凡例, ディレクトリ, 色, 線種)．
BASELINES = {
    "bs32": [
        ("SVRG，η = 0.001（ex004）", "SVRG lr=1e-3",
         "ex004_appb_cifar10_alexnet_layernorm/SVRG/inner_snapshot_lr0.001_bs32_lambda0.0005_epochs12", "black", "--"),
        ("ASA-SVRG，η = 0.001（ex004）", "ASA-SVRG lr=1e-3",
         "ex004_appb_cifar10_alexnet_layernorm/ASAI_SVRG/inner_snapshot_lr0.001_bs32_lambda0.0005_epochs12",
         "tab:blue", "--"),
        ("ASA-SVRG，η = 2.5×10⁻⁴（ex022）", "ASA-SVRG lr=2.5e-4",
         "ex022_cifar10_alexnet_bs32_lr_sweep/ASAI_SVRG/inner_snapshot_lr0.00025_bs32_lambda0.0005_epochs18",
         "tab:cyan", ":"),
        ("監視 restart，τ = 0.5（ex021）", "guard restart tau=0.5",
         f"{_EX021}/ASA_SVRG_guard_restart/inner_snapshot_lr0.001_bs32_lambda0.0005_tau0.5_passes18", "gray", ":"),
        ("監視 restart_halve，τ = 0.3（ex021）", "guard restart+halve tau=0.3",
         f"{_EX021}/ASA_SVRG_guard_restart_halve/inner_snapshot_lr0.001_bs32_lambda0.0005_tau0.3_passes18",
         "tab:brown", ":"),
        ("監視 restart_halve，τ = 0.5（ex021）", "guard restart+halve tau=0.5",
         f"{_EX021}/ASA_SVRG_guard_restart_halve/inner_snapshot_lr0.001_bs32_lambda0.0005_tau0.5_passes18",
         "tab:pink", ":"),
    ],
    "bs128": [
        ("SVRG（ex002）", "SVRG",
         "ex002_e0_cifar10_alexnet_layernorm/SVRG/inner_snapshot_lr0.001_bs128_lambda0.0005_epochs48", "black", "--"),
        ("ASA-SVRG（ex002）", "ASA-SVRG",
         "ex002_e0_cifar10_alexnet_layernorm/ASAI_SVRG/inner_snapshot_lr0.001_bs128_lambda0.0005_epochs48",
         "tab:blue", "--"),
        ("ASA-SVRG 重み付き（ex020）", "ASA-SVRG weighted",
         "ex020_batch_weighted_asa_svrg/cifar10/ASA_SVRG_batch_weighted/inner_snapshot_lr0.001_bs128_lambda0.0005_epochs48",
         "tab:cyan", ":"),
        ("監視 restart，τ = 0.3（ex021）", "guard restart tau=0.3",
         f"{_EX021}/ASA_SVRG_guard_restart/inner_snapshot_lr0.001_bs128_lambda0.0005_tau0.3_passes48", "gray", ":"),
    ],
}
# 対象ごとの (ミニバッチサイズ, 外側ループ数, τ の候補, テスト精度を示す #grad/N)
TARGET_SETTINGS = {"bs32": (32, 18, [0.3, 0.5], [12, 24, 36]), "bs128": (128, 48, [0.3], [48, 96])}
DECAY_STYLE = {(0.3, 0.5): "tab:red", (0.3, 0.7): "tab:orange", (0.5, 0.5): "tab:purple", (0.5, 0.7): "tab:green"}


def decay_dir(batch_size: int, tau: float, gamma: float, epochs: int) -> str:
    r"""
    概要: ex023 の条件のディレクトリを返す．
    引数: batch_size (int)．tau (float)．gamma (float)．epochs (int)．
    戻り値: path (str)．
    """
    return os.path.join(EX023, METHOD, f"inner_snapshot_lr0.001_bs{batch_size}_lambda0.0005_tau{tau}_gamma{gamma}"
                                       f"_epochs{epochs}")


def conditions(target: str) -> list:
    r"""
    概要: 対象の全ての条件（既存の試行と ex023 の各条件）を返す．
    引数: target (str)．"bs32" または "bs128"．
    戻り値: conds (list of dict)．`label`，`plot_label`，`logs`，`color`，`linestyle`，`decay`（ex023 なら True）．
    """
    batch_size, epochs, taus, _ = TARGET_SETTINGS[target]
    conds = [{"label": label, "plot_label": plot_label, "logs": load_logs(os.path.join(OUTPUTS, rel)),
              "color": color, "linestyle": ls, "decay": False}
             for label, plot_label, rel, color, ls in BASELINES[target]]
    for tau in taus:
        for gamma in GAMMAS:
            conds.append({"label": f"学習率を下げる版，τ = {tau}，γ = {gamma}",
                          "plot_label": f"decay tau={tau} gamma={gamma}",
                          "logs": load_logs(decay_dir(batch_size, tau, gamma, epochs)),
                          "color": DECAY_STYLE[(tau, gamma)], "linestyle": "-", "decay": True})
    return conds


def _final_lr(log: dict, gamma_hint=None) -> float:
    r"""
    概要: 最後の外側ループの後の学習率を返す（記録はその外側ループで使った値なので，最後に下げていればさらに掛ける）．
    引数: log (dict)．gamma_hint (float) = None．γ．
    戻り値: lr (float)．
    """
    lr = float(log["learning_rate"][-1])
    if gamma_hint is not None and bool(log["decayed"][-1]):
        lr *= gamma_hint
    return lr


def summary_table(target: str) -> str:
    r"""
    概要: 対象の比較表（Markdown）を作る．
    引数: target (str)．
    戻り値: table (str)．
    """
    budgets = TARGET_SETTINGS[target][3]
    header = ("| 条件 | seed 数 | 記録の終わり（#grad/N） | " + " | ".join(f"テスト精度（#grad/N = {b}）" for b in budgets)
              + f" | 最良のテスト精度 | 発散（#grad/N = {budgets[-1]}） | 学習率を下げた回数（seed ごと） | 最後の学習率（seed ごと） |")
    lines = [header, "|" + "---|" * (len(budgets) + 7)]
    for cond in conditions(target):
        logs = cond["logs"]
        if not logs:
            lines.append(f"| {cond['label']} | 0 |" + " — |" * (len(budgets) + 5))
            continue
        accs = [mean_se([value_at_budget(log, "test_accuracy", b) for log in logs]) for b in budgets]
        best = mean_se([np.nanmax(np.asarray(log["test_accuracy"], dtype=np.float64)) for log in logs])
        diverged = sum(is_diverged(log, budgets[-1]) for log in logs)
        ends = sorted({f"{grad_per_n(log)[-1]:.0f}" for log in logs}, key=float)
        if cond["decay"]:
            gamma = float(cond["plot_label"].split("gamma=")[1])
            decays = ", ".join(str(int(sum(log["decayed"]))) for log in logs)
            lrs = ", ".join(f"{_final_lr(log, gamma):.2g}" for log in logs)
        else:
            decays, lrs = "—", "—"
        lines.append(f"| {cond['label']} | {len(logs)} | {'，'.join(ends)} | {' | '.join(accs)} | {best} | "
                     f"{diverged}/{len(logs)} | {decays} | {lrs} |")
    return "\n".join(lines)


def decay_table(target: str) -> str:
    r"""
    概要: ex023 の条件ごと・seed ごとに，学習率を下げた外側ループとそのときの $ r_{s} $，発散の有無を表にする．
    引数: target (str)．
    戻り値: table (str)．
    """
    budgets = TARGET_SETTINGS[target][3]
    lines = ["| 条件 | seed | 学習率を下げた外側ループ（r_s） | 最大のテスト精度（外側ループ） | 発散 |", "|---|---:|---|---|---|"]
    for cond in conditions(target):
        if not cond["decay"]:
            continue
        for log in cond["logs"]:
            events = [f"{i}（{log['monitor_ratio'][i]:.2f}）" for i, d in enumerate(log["decayed"]) if d]
            acc = np.asarray(log["test_accuracy"], dtype=np.float64)
            peak = int(np.nanargmax(acc))
            diverged = "あり" if is_diverged(log, budgets[-1]) else "なし"
            lines.append(f"| {cond['label']} | {log['seed']} | {'，'.join(events) or 'なし'} | "
                         f"{acc[peak]:.4f}（{peak}） | {diverged} |")
    return "\n".join(lines)


def _plot_condition(ax, cond: dict, key: str) -> None:
    r"""
    概要: 1つの条件について，seed ごとの細線と記録のある seed の平均の太線を描く．
    引数: ax (matplotlib.axes.Axes)．cond (dict)．key (str)．
    戻り値: なし
    """
    logs = cond["logs"]
    if not logs or key not in logs[0]:
        return
    length = max(len(log[key]) for log in logs)
    values = np.full((len(logs), length), np.nan)
    x = None
    for i, log in enumerate(logs):
        y = np.asarray([np.nan if v is None else v for v in log[key]], dtype=np.float64)
        values[i, :len(y)] = y
        ax.plot(grad_per_n(log), y, color=cond["color"], linestyle=cond["linestyle"], alpha=0.25, linewidth=0.8)
        if len(y) == length:
            x = grad_per_n(log)
    counts = np.sum(np.isfinite(values), axis=0)
    mean = np.where(counts > 0, np.nansum(values, axis=0) / np.maximum(counts, 1), np.nan)
    ax.plot(x, mean, color=cond["color"], linestyle=cond["linestyle"], linewidth=2.0, label=cond["plot_label"])


def plot_target(target: str) -> list:
    r"""
    概要: 対象のテスト精度・学習損失（全条件），監視の比・学習率（ex023 のみ）の図を保存する．
    引数: target (str)．
    戻り値: paths (list of str)．
    """
    os.makedirs(FIGURE_DIR, exist_ok=True)
    conds = conditions(target)
    specs = [("test_accuracy", "test accuracy", False, False), ("train_loss", "train loss", True, False),
             ("monitor_ratio", "monitored ratio r_s", True, True), ("learning_rate", "learning rate", True, True)]
    paths = []
    for key, ylabel, log_y, decay_only in specs:
        fig, ax = plt.subplots(figsize=(5, 5))
        for cond in conds:
            if decay_only and not cond["decay"]:
                continue
            _plot_condition(ax, cond, key)
        if key == "test_accuracy":
            ax.set_ylim(0.0, 0.8)
        if key == "train_loss":
            ax.set_ylim(0.3, 10.0)
        if log_y:
            ax.set_yscale("log")
        if key == "monitor_ratio":
            for tau in TARGET_SETTINGS[target][2]:
                ax.axhline(tau, color="gray", linestyle="--", linewidth=0.8)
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
    lines = ["# ex023：近似誤差の比が大きくなったら学習率を下げる ASA-SVRG の集計", "",
             "CIFAR-10・AlexNet（LayerNorm），初期学習率 0.001，λ = 5×10⁻⁴，内側ループの開始点 snapshot．"
             "値は5 seed の平均 ± 標準誤差（打ち切りで予算に届かない seed は除く）である．"
             "発散はテスト精度が 0.2 以下，または打ち切りとした．"
             "ex023 の外側ループ s の記録の学習率はその外側ループで使った値であり，学習率は r_s > τ の外側ループの後に γ 倍する．", ""]
    for target in targets:
        paths = plot_target(target)
        lines += [f"## {target}", "", summary_table(target), "", "### 学習率を下げた記録", "", decay_table(target), ""]
        lines += [f"![{os.path.basename(p)}](figures/{os.path.basename(p)})" for p in paths] + [""]
    text = "\n".join(lines)
    path = os.path.join(EX023, "ex023_summary.md")
    os.makedirs(EX023, exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    print(f"保存しました: {path}")
    return text


if __name__ == "__main__":
    write_summary()
