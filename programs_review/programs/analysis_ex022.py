r"""
ex022（CIFAR-10・AlexNet（LayerNorm），ミニバッチ32 での学習率の掃引）の集計と図．

| 学習率 | SVRG | ASA-SVRG |
|---|---|---|
| $ 10^{-3} $ | ex004（12エポック） | ex004（12外側ループ，#grad/N = 24 まで） |
| $ 5\times10^{-4} $，$ 2.5\times10^{-4} $，$ 1.25\times10^{-4} $ | ex022（12エポック） | ex022（18外側ループ） |

参考として ex021 の監視 restart（$ \tau = 0.5 $，学習率 $ 10^{-3} $）も示す．横軸は #grad/N である．
近似誤差の比は診断用の記録から $ \|{\mathbf g}_{s} - \nabla f({\mathbf z}_{s})\|^{2}/\|\nabla f({\mathbf z}_{s})\|^{2} $ として求める．

出力: `outputs/ex022_cifar10_alexnet_bs32_lr_sweep/ex022_summary.md` と `figures/`．

実行例（`programs_review/programs` から）:
    python analysis_ex022.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis_ex021 import (DIVERGED_ACCURACY, OUTPUTS, grad_per_n, is_diverged, load_logs, mean_se,  # noqa: E402
                            value_at_budget)

EX022 = os.path.join(OUTPUTS, "ex022_cifar10_alexnet_bs32_lr_sweep")
EX004 = os.path.join(OUTPUTS, "ex004_appb_cifar10_alexnet_layernorm")
EX021_GUARD = os.path.join(OUTPUTS, "ex021_cifar10_alexnet_guarded_asa_svrg", "ASA_SVRG_guard_restart",
                           "inner_snapshot_lr0.001_bs32_lambda0.0005_tau0.5_passes18")
FIGURE_DIR = os.path.join(EX022, "figures")
LEARNING_RATES = [0.001, 0.0005, 0.00025, 0.000125]
METHODS = ["SVRG", "ASAI_SVRG"]
METHOD_LABEL = {"SVRG": "SVRG", "ASAI_SVRG": "ASA-SVRG"}
METHOD_STYLE = {"SVRG": "--", "ASAI_SVRG": "-"}
LR_COLOR = {0.001: "tab:red", 0.0005: "tab:orange", 0.00025: "tab:green", 0.000125: "tab:blue"}
BUDGETS = [12, 24, 36]


def condition_dir(method: str, lr: float) -> str:
    r"""
    概要: (手法, 学習率) の条件のディレクトリを返す．学習率 0.001 は ex004 の既存の試行である．
    引数: method (str)．lr (float)．
    戻り値: path (str)．
    """
    if lr == 0.001:
        return os.path.join(EX004, method, "inner_snapshot_lr0.001_bs32_lambda0.0005_epochs12")
    epochs = 12 if method == "SVRG" else 18
    return os.path.join(EX022, method, f"inner_snapshot_lr{lr}_bs32_lambda0.0005_epochs{epochs}")


def approx_ratio(log: dict) -> np.ndarray:
    r"""
    概要: 各記録点の近似誤差の比 $ \|{\mathbf e}_{s}\|^{2}/\|\nabla f({\mathbf z}_{s})\|^{2} $ を返す（記録が無い点は NaN）．
    引数: log (dict)．
    戻り値: ratio (numpy.ndarray，形状 (記録点数,))．
    """
    err = np.asarray([np.nan if v is None else v for v in log["approx_error"]], dtype=np.float64)
    full = np.asarray([np.nan if v is None else v for v in log["full_grad_norm_sq"]], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return err / full


def ratio_stats(logs: list) -> tuple:
    r"""
    概要: $ s \ge 2 $ の有限な近似誤差の比の中央値と最大値を全 seed について返す．発散後の値で統計が
        支配されないよう，テスト精度が 0.2 を超える記録点だけを使う．
    引数: logs (list of dict)．
    戻り値: (median, maximum) (tuple of float)．値が無ければ NaN．
    """
    values = []
    for log in logs:
        r = approx_ratio(log)[2:]
        acc = np.asarray(log["test_accuracy"], dtype=np.float64)[2:]
        values.extend(v for v, a in zip(r, acc) if np.isfinite(v) and a > DIVERGED_ACCURACY)
    if not values:
        return float("nan"), float("nan")
    return float(np.median(values)), float(np.max(values))


def _row(label: str, logs: list, show_ratio: bool) -> str:
    r"""
    概要: 集計表の1行を作る．
    引数: label (str)．logs (list of dict)．show_ratio (bool)．近似誤差の比を示すか．
    戻り値: row (str)．
    """
    accs = [mean_se([value_at_budget(log, "test_accuracy", b) for log in logs]) for b in BUDGETS]
    losses = mean_se([value_at_budget(log, "train_loss", BUDGETS[-1]) for log in logs
                      if not is_diverged(log, BUDGETS[-1])])
    best = mean_se([np.nanmax(np.asarray(log["test_accuracy"], dtype=np.float64)) for log in logs])
    diverged = sum(is_diverged(log, BUDGETS[-1]) for log in logs)
    ends = sorted({f"{grad_per_n(log)[-1]:.0f}" for log in logs})
    med, mx = ratio_stats(logs) if show_ratio else (float("nan"), float("nan"))
    ratio = f"{med:.2f} / {mx:.2f}" if np.isfinite(med) else "—"
    return (f"| {label} | {len(logs)} | {'，'.join(ends)} | {' | '.join(accs)} | {best} | {losses} | "
            f"{diverged}/{len(logs)} | {ratio} |")


def summary_table() -> str:
    r"""
    概要: 学習率と手法ごとの比較表（Markdown）を作る．
    引数: なし
    戻り値: table (str)．
    """
    header = ("| 条件 | seed 数 | 記録の終わり（#grad/N） | "
              + " | ".join(f"テスト精度（#grad/N = {b}）" for b in BUDGETS)
              + " | 最良のテスト精度 | 学習損失（#grad/N = 36） | 発散（#grad/N = 36） | 近似誤差の比 $ s\\ge2 $，発散前（中央値 / 最大） |")
    lines = [header, "|" + "---|" * (len(BUDGETS) + 7)]
    for method in METHODS:
        for lr in LEARNING_RATES:
            source = "ex004" if lr == 0.001 else "ex022"
            label = f"{METHOD_LABEL[method]}，η = {lr}（{source}）"
            lines.append(_row(label, load_logs(condition_dir(method, lr)), method != "SVRG"))
    lines.append(_row("監視 restart，τ = 0.5，η = 0.001（ex021）", load_logs(EX021_GUARD), False))
    return "\n".join(lines)


def _plot_logs(ax, logs: list, key: str, color: str, linestyle: str, label: str, transform=None) -> None:
    r"""
    概要: seed ごとの細線と，記録のある seed の平均の太線を描く．
    引数: ax (matplotlib.axes.Axes)．logs (list of dict)．key (str)．color (str)．linestyle (str)．label (str)．
        transform (callable) = None．log を受け取り y の配列を返す関数（`key` の代わりに使う）．
    戻り値: なし
    """
    if not logs:
        return
    length = max(len(log["oracle_calls"]) for log in logs)
    values = np.full((len(logs), length), np.nan)
    x = None
    for i, log in enumerate(logs):
        y = transform(log) if transform else np.asarray([np.nan if v is None else v for v in log[key]], dtype=float)
        values[i, :len(y)] = y
        ax.plot(grad_per_n(log), y, color=color, linestyle=linestyle, alpha=0.25, linewidth=0.8)
        if len(log["oracle_calls"]) == length:
            x = grad_per_n(log)
    with np.errstate(invalid="ignore"):
        counts = np.sum(np.isfinite(values), axis=0)
        mean = np.where(counts > 0, np.nansum(values, axis=0) / np.maximum(counts, 1), np.nan)
    ax.plot(x, mean, color=color, linestyle=linestyle, linewidth=2.0, label=label)


def plot_per_lr(lr: float) -> str:
    r"""
    概要: 1つの学習率について SVRG と ASA-SVRG のテスト精度を描き，参考に学習率 0.001 の SVRG を重ねる．
    引数: lr (float)．
    戻り値: path (str)．保存した図のパス．
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    if lr != 0.001:
        _plot_logs(ax, load_logs(condition_dir("SVRG", 0.001)), "test_accuracy", "gray", ":", "SVRG, lr=0.001")
    for method in METHODS:
        _plot_logs(ax, load_logs(condition_dir(method, lr)), "test_accuracy", LR_COLOR[lr], METHOD_STYLE[method],
                   f"{METHOD_LABEL[method]}, lr={lr}")
    ax.set(xlabel="#grad / N", ylabel="test accuracy", ylim=(0.0, 0.8), title=f"CIFAR-10 AlexNet-LN, bs32, lr={lr}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    path = os.path.join(FIGURE_DIR, f"test_accuracy_lr{lr}.png")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_all(key: str, ylabel: str, filename: str, methods=METHODS, transform=None, log_y=False) -> str:
    r"""
    概要: 全ての学習率・手法の指標を1つの図に描く（色が学習率，線種が手法）．
    引数: key (str)．ylabel (str)．filename (str)．methods (list of str)．transform (callable) = None．
        log_y (bool) = False．縦軸を対数にするか．
    戻り値: path (str)．
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    for method in methods:
        for lr in LEARNING_RATES:
            _plot_logs(ax, load_logs(condition_dir(method, lr)), key, LR_COLOR[lr], METHOD_STYLE[method],
                       f"{METHOD_LABEL[method]}, lr={lr}", transform)
    if log_y:
        ax.set_yscale("log")
    ax.set(xlabel="#grad / N", ylabel=ylabel, title="CIFAR-10 AlexNet-LN, bs32")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    path = os.path.join(FIGURE_DIR, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_accuracy_vs_lr() -> str:
    r"""
    概要: #grad/N = 36（ASA-SVRG の学習率 0.001 は発散のため 0.1 扱い）のテスト精度を学習率に対して描く．
        発散した seed はテスト精度 0.1 として平均に含める．
    引数: なし
    戻り値: path (str)．
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    for method in METHODS:
        means, ses = [], []
        for lr in LEARNING_RATES:
            accs = []
            for log in load_logs(condition_dir(method, lr)):
                acc = value_at_budget(log, "test_accuracy", BUDGETS[-1])
                if not np.isfinite(acc):
                    acc = value_at_budget(log, "test_accuracy", grad_per_n(log)[-1])
                if not np.isfinite(acc) or is_diverged(log, BUDGETS[-1]):
                    acc = 0.1
                accs.append(acc)
            a = np.asarray(accs)
            means.append(a.mean() if len(a) else np.nan)
            ses.append(a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0.0)
        ax.errorbar(LEARNING_RATES, means, yerr=ses, marker="o", capsize=3, linestyle=METHOD_STYLE[method],
                    label=METHOD_LABEL[method], color="black" if method == "SVRG" else "tab:blue")
    ax.set_xscale("log")
    ax.set(xlabel="learning rate", ylabel="test accuracy at #grad/N = 36", ylim=(0.0, 0.8),
           title="CIFAR-10 AlexNet-LN, bs32")
    ax.grid(alpha=0.3)
    ax.legend()
    path = os.path.join(FIGURE_DIR, "accuracy_vs_lr.png")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def make_figures() -> list:
    r"""
    概要: 全ての図を作る．
    引数: なし
    戻り値: paths (list of str)．
    """
    os.makedirs(FIGURE_DIR, exist_ok=True)
    paths = [plot_accuracy_vs_lr()]
    paths += [plot_per_lr(lr) for lr in LEARNING_RATES]
    paths.append(plot_all("train_loss", "train loss", "train_loss_all.png", log_y=True))
    paths.append(plot_all("approx_error", "||e_s||^2 / ||grad f(z_s)||^2", "asa_approx_ratio.png",
                          methods=["ASAI_SVRG"], transform=approx_ratio, log_y=True))
    return paths


def write_summary() -> str:
    r"""
    概要: 集計表と図を Markdown にまとめて保存する．
    引数: なし
    戻り値: path (str)．
    """
    paths = make_figures()
    lines = ["# ex022：ミニバッチ32 での学習率の掃引（SVRG と ASA-SVRG）の集計", "",
             "CIFAR-10・AlexNet（LayerNorm），λ = 5×10⁻⁴，内側ループの開始点 snapshot．値は5 seed の平均 ± 標準誤差"
             "（打ち切りで予算に届かない seed は除く）である．発散はテスト精度が 0.2 以下，または打ち切りとした．"
             "学習損失は発散していない seed の平均である．η = 0.001 の ASA-SVRG（ex004）は12外側ループ（#grad/N = 24）までである．", "",
             summary_table(), ""]
    lines += [f"![{os.path.basename(p)}](figures/{os.path.basename(p)})" for p in paths]
    path = os.path.join(EX022, "ex022_summary.md")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"保存しました: {path}")
    return path


if __name__ == "__main__":
    write_summary()
