r"""
ex021（近似誤差を監視して厳密な全勾配に切り替える ASA-SVRG）の集計と図．

比べる既存の試行（いずれも CIFAR-10・AlexNet（LayerNorm），学習率 0.001，内側ループの開始点 snapshot）:

| 対象 | 既存の試行 |
|---|---|
| bs32 | ex004 の SVRG・NFG-SVRG・ASA-SVRG（12エポック），ex020 の重み付き ASA-SVRG（12外側ループ） |
| bs128 | ex002 の SVRG・NFG-SVRG・ASA-SVRG（48エポック），ex020 の重み付き ASA-SVRG（48外側ループ） |

横軸は #grad/N（記録 `oracle_calls` をデータ数 50000 で割った値）である．SVRG は初期の全勾配 $ N $ と1エポックあたり $ 3N $，
ASA-SVRG 系は1外側ループあたり $ 2N $（ex021 では棄却した外側ループも含む）を数える．

出力: `outputs/ex021_cifar10_alexnet_guarded_asa_svrg/ex021_summary.md` と `figures/`．

実行例（`programs_review/programs` から）:
    python analysis_ex021.py
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_REVIEW_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS = os.path.join(_REVIEW_ROOT, "outputs")
EX021 = os.path.join(OUTPUTS, "ex021_cifar10_alexnet_guarded_asa_svrg")
N_TRAIN = 50000
SEEDS = [0, 1, 2, 3, 4]
DIVERGED_ACCURACY = 0.2
TAUS = [0.3, 0.5]

# 対象ごとの (表示名, ディレクトリ, 色, 線種) の一覧．
BASELINES = {
    "bs32": [
        ("SVRG（ex004）", "ex004_appb_cifar10_alexnet_layernorm/SVRG/inner_snapshot_lr0.001_bs32_lambda0.0005_epochs12",
         "black", "--"),
        ("NFG-SVRG（ex004）",
         "ex004_appb_cifar10_alexnet_layernorm/NFG_SVRG/inner_snapshot_lr0.001_bs32_lambda0.0005_epochs12", "gray", ":"),
        ("ASA-SVRG（ex004）",
         "ex004_appb_cifar10_alexnet_layernorm/ASAI_SVRG/inner_snapshot_lr0.001_bs32_lambda0.0005_epochs12",
         "tab:blue", "--"),
        ("ASA-SVRG 重み付き（ex020）", "ex020_batch_weighted_asa_svrg/cifar10/ASA_SVRG_batch_weighted/"
         "inner_snapshot_lr0.001_bs32_lambda0.0005_epochs12", "tab:cyan", ":"),
    ],
    "bs128": [
        ("SVRG（ex002）", "ex002_e0_cifar10_alexnet_layernorm/SVRG/inner_snapshot_lr0.001_bs128_lambda0.0005_epochs48",
         "black", "--"),
        ("NFG-SVRG（ex002）",
         "ex002_e0_cifar10_alexnet_layernorm/NFG_SVRG/inner_snapshot_lr0.001_bs128_lambda0.0005_epochs48", "gray", ":"),
        ("ASA-SVRG（ex002）",
         "ex002_e0_cifar10_alexnet_layernorm/ASAI_SVRG/inner_snapshot_lr0.001_bs128_lambda0.0005_epochs48",
         "tab:blue", "--"),
        ("ASA-SVRG 重み付き（ex020）", "ex020_batch_weighted_asa_svrg/cifar10/ASA_SVRG_batch_weighted/"
         "inner_snapshot_lr0.001_bs128_lambda0.0005_epochs48", "tab:cyan", ":"),
    ],
}
TARGET_SETTINGS = {"bs32": (32, 18, ["ASA_SVRG_guard_restart", "ASA_SVRG_guard_restart_halve"]),
                   "bs128": (128, 48, ["ASA_SVRG_guard_restart"])}
GUARD_STYLE = {("ASA_SVRG_guard_restart", 0.3): ("tab:red", "-"), ("ASA_SVRG_guard_restart", 0.5): ("tab:orange", "-"),
               ("ASA_SVRG_guard_restart_halve", 0.3): ("tab:purple", "-"),
               ("ASA_SVRG_guard_restart_halve", 0.5): ("tab:green", "-")}
GUARD_LABEL = {"ASA_SVRG_guard_restart": "監視 restart", "ASA_SVRG_guard_restart_halve": "監視 restart_halve"}
PLOT_LABEL = {"ASA_SVRG_guard_restart": "guard restart", "ASA_SVRG_guard_restart_halve": "guard restart+halve"}
BASELINE_PLOT_LABEL = {"SVRG": "SVRG", "NFG-SVRG": "NFG-SVRG", "ASA-SVRG（": "ASA-SVRG", "ASA-SVRG 重み付き": "ASA-SVRG weighted"}


def guard_dir(method: str, batch_size: int, tau: float, passes: int) -> str:
    r"""
    概要: ex021 の条件のディレクトリを返す．
    引数: method (str)．batch_size (int)．tau (float)．passes (int)．
    戻り値: path (str)．
    """
    return os.path.join(EX021, method, f"inner_snapshot_lr0.001_bs{batch_size}_lambda0.0005_tau{tau}_passes{passes}")


def load_logs(directory: str) -> list:
    r"""
    概要: 条件のディレクトリから全 seed の `log.json` を読む（無い seed は飛ばす）．
    引数: directory (str)．
    戻り値: logs (list of dict)．seed の昇順．各要素に `seed` を加える．
    """
    logs = []
    for seed in SEEDS:
        path = os.path.join(directory, str(seed), "log.json")
        if os.path.exists(path):
            with open(path) as f:
                log = json.load(f)
            log["seed"] = seed
            logs.append(log)
    return logs


def grad_per_n(log: dict) -> np.ndarray:
    r"""
    概要: 各記録点の #grad/N を返す．
    引数: log (dict)．
    戻り値: x (numpy.ndarray，形状 (記録点数,))．
    """
    return np.asarray(log["oracle_calls"], dtype=np.float64) / N_TRAIN


def value_at_budget(log: dict, key: str, budget: float) -> float:
    r"""
    概要: #grad/N が `budget` 以下の最後の記録点の値を返す．打ち切られた試行で記録が予算に届かない場合は NaN．
    引数: log (dict)．key (str)．budget (float)．
    戻り値: value (float)．
    """
    x = grad_per_n(log)
    idx = np.where(x <= budget + 1e-9)[0]
    if len(idx) == 0:
        return float("nan")
    if bool(log["terminated"][-1]) and x[-1] < budget - 1e-9:
        return float("nan")
    value = log[key][idx[-1]]
    return float("nan") if value is None else float(value)


def is_diverged(log: dict, budget: float) -> bool:
    r"""
    概要: 予算の時点で発散しているか（打ち切り，またはテスト精度が 0.2 以下）を返す．
    引数: log (dict)．budget (float)．
    戻り値: diverged (bool)．
    """
    acc = value_at_budget(log, "test_accuracy", budget)
    return (not np.isfinite(acc)) or acc <= DIVERGED_ACCURACY


def mean_se(values) -> str:
    r"""
    概要: 有限な値の平均 ± 標準誤差を文字列で返す．
    引数: values (list of float)．
    戻り値: text (str)．
    """
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=np.float64)
    if len(v) == 0:
        return "—"
    if len(v) == 1:
        return f"{v[0]:.4f}"
    return f"{v.mean():.4f} ± {v.std(ddof=1) / np.sqrt(len(v)):.4f}"


def _conditions(target: str) -> list:
    r"""
    概要: 対象の全ての条件（既存の試行と ex021 の各条件）を返す．
    引数: target (str)．"bs32" または "bs128"．
    戻り値: conditions (list of dict)．`label`，`plot_label`，`logs`，`color`，`linestyle`，`guard`（ex021 なら True）．
    """
    batch_size, passes, methods = TARGET_SETTINGS[target]
    conditions = []
    for label, rel, color, ls in BASELINES[target]:
        plot_label = next(v for k, v in BASELINE_PLOT_LABEL.items() if label.startswith(k))
        conditions.append({"label": label, "plot_label": plot_label, "logs": load_logs(os.path.join(OUTPUTS, rel)),
                           "color": color, "linestyle": ls, "guard": False})
    for method in methods:
        for tau in TAUS:
            color, ls = GUARD_STYLE[(method, tau)]
            conditions.append({"label": f"{GUARD_LABEL[method]}，τ = {tau}",
                               "plot_label": f"{PLOT_LABEL[method]}, tau={tau}",
                               "logs": load_logs(guard_dir(method, batch_size, tau, passes)),
                               "color": color, "linestyle": ls, "guard": True})
    return conditions


def summary_table(target: str, budgets: list) -> str:
    r"""
    概要: 対象の比較表（Markdown）を作る．
    引数: target (str)．budgets (list of float)．テスト精度を示す #grad/N．
    戻り値: table (str)．
    """
    head = ["条件", "seed 数", "記録の終わり（#grad/N）"] + [f"テスト精度（#grad/N = {b:g}）" for b in budgets]
    head += ["最良のテスト精度", f"発散（#grad/N = {budgets[-1]:g}）", "棄却の回数（seed ごと）", "最後の学習率"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for cond in _conditions(target):
        logs = cond["logs"]
        if not logs:
            continue
        ends = sorted({round(float(grad_per_n(lg)[-1]), 1) for lg in logs})
        accs = [mean_se([value_at_budget(lg, "test_accuracy", b) for lg in logs]) for b in budgets]
        best = mean_se([float(np.nanmax(np.asarray(lg["test_accuracy"], dtype=np.float64))) for lg in logs])
        diverged = sum(is_diverged(lg, budgets[-1]) for lg in logs)
        rejects = ", ".join(str(int(sum(lg["rejected"]))) for lg in logs) if cond["guard"] else "—"
        lr = (", ".join(f"{lg['learning_rate'][-1]:.2g}" for lg in logs) if cond["guard"] else "0.001")
        row = [cond["label"], str(len(logs)), "，".join(f"{e:g}" for e in ends)] + accs + [best, f"{diverged}/{len(logs)}",
                                                                                     rejects, lr]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def rejection_table(target: str) -> str:
    r"""
    概要: ex021 の各試行で棄却した外側ループ（記録の番号）と，そのときの比 $ r_{s} $ を表にする．
    引数: target (str)．
    戻り値: table (str)．
    """
    lines = ["| 条件 | seed | 棄却した外側ループ（r_s） | 受理した外側ループの r_s の中央値 | 最大の r_s（受理） |", "|---|---:|---|---:|---:|"]
    for cond in _conditions(target):
        if not cond["guard"]:
            continue
        for lg in cond["logs"]:
            ratio = np.asarray(lg["monitor_ratio"], dtype=np.float64)
            rej = np.asarray(lg["rejected"], dtype=bool)
            items = [f"{i}（{ratio[i]:.2f}）" for i in np.where(rej)[0]]
            accepted = ratio[(~rej) & np.isfinite(ratio)][1:]  # 判定しない最初の外側ループ（r = 1）を除く
            med = f"{np.median(accepted):.3f}" if len(accepted) else "—"
            mx = f"{np.max(accepted):.3f}" if len(accepted) else "—"
            lines.append(f"| {cond['label']} | {lg['seed']} | {'，'.join(items) if items else 'なし'} | {med} | {mx} |")
    return "\n".join(lines)


def _plot_condition(ax, cond: dict, key: str, transform=None) -> None:
    r"""
    概要: 1つの条件の seed ごとの推移（細線）と，記録のある seed の平均（太線）を描く．
    引数: ax (matplotlib.axes.Axes)．cond (dict)．key (str)．transform (callable) = None．値の変換．
    戻り値: なし
    """
    logs = cond["logs"]
    if not logs:
        return
    length = max(len(lg[key]) for lg in logs)
    x_ref = grad_per_n(max(logs, key=lambda lg: len(lg[key])))
    values = np.full((len(logs), length), np.nan)
    for i, lg in enumerate(logs):
        v = np.asarray([np.nan if x is None else x for x in lg[key]], dtype=np.float64)
        if transform is not None:
            v = transform(v)
        values[i, :len(v)] = v
        ax.plot(grad_per_n(lg), v, color=cond["color"], linestyle=cond["linestyle"], alpha=0.25, linewidth=0.8)
    with np.errstate(all="ignore"):
        mean = np.nanmean(values, axis=0)
    ax.plot(x_ref, mean, color=cond["color"], linestyle=cond["linestyle"], linewidth=1.8, label=cond["plot_label"])


def plot_target(target: str, figure_dir: str) -> list:
    r"""
    概要: 対象のテスト精度・学習損失・近似誤差（診断）・監視の比の図を保存する．
    引数: target (str)．figure_dir (str)．
    戻り値: paths (list of str)．保存した図のファイル名．
    """
    conditions = _conditions(target)
    specs = [("test_accuracy", "test accuracy", False, None), ("train_loss", "training loss", True, None),
             ("approx_error", "approx. error (diagnostic)", True, None),
             ("monitor_ratio", "monitored ratio r_s", True, None)]
    paths = []
    for key, ylabel, logy, _ in specs:
        fig, ax = plt.subplots(figsize=(6, 6))
        for cond in conditions:
            if key == "monitor_ratio" and not cond["guard"]:
                continue
            _plot_condition(ax, cond, key)
        if key == "monitor_ratio":
            for tau in TAUS:
                ax.axhline(tau, color="gray", linewidth=0.8, linestyle="--")
        if key == "test_accuracy":
            ax.set_ylim(0.0, 0.8)
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("#grad / N")
        ax.set_ylabel(ylabel)
        ax.set_title(f"CIFAR-10 AlexNet-LN, {target}, snapshot")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        name = f"{target}_{key}.png"
        fig.savefig(os.path.join(figure_dir, name), dpi=130)
        plt.close(fig)
        paths.append(name)
    return paths


def target_section(target: str, figure_dir: str) -> str:
    r"""
    概要: 対象の節（表と図）を Markdown で作る．
    引数: target (str)．figure_dir (str)．
    戻り値: text (str)．
    """
    budgets = [24.0, 36.0] if target == "bs32" else [48.0, 96.0]
    names = plot_target(target, figure_dir)
    parts = [f"## {target}", "", summary_table(target, budgets), "", "### 棄却の記録", "", rejection_table(target), ""]
    parts += [f"![{n}](figures/{n})" for n in names]
    return "\n".join(parts) + "\n"


FIGURE_DIR = os.path.join(EX021, "figures")


def write_summary(targets=("bs32", "bs128")) -> str:
    r"""
    概要: 集計表と図を作り，`ex021_summary.md` に保存する．
    引数: targets (tuple of str)．集計する対象（"bs32"，"bs128"）．
    戻り値: text (str)．保存した Markdown．
    """
    os.makedirs(FIGURE_DIR, exist_ok=True)
    header = ("# ex021：近似誤差を監視して厳密な全勾配に切り替える ASA-SVRG の集計\n\n"
              "CIFAR-10・AlexNet（LayerNorm），学習率 0.001（restart_halve は棄却ごとに半分），λ = 5×10⁻⁴，内側ループの開始点 snapshot．"
              "値は5 seed の平均 ± 標準誤差（打ち切りで予算に届かない seed は除く）である．"
              f"発散はテスト精度が {DIVERGED_ACCURACY} 以下，または打ち切りとした．図の細線は seed ごと，太線は記録のある seed の平均である．\n")
    text = "\n".join([header] + [target_section(t, FIGURE_DIR) for t in targets])
    output = os.path.join(EX021, "ex021_summary.md")
    with open(output, "w") as f:
        f.write(text)
    print(f"保存しました: {output}")
    return text


def main() -> None:
    r"""
    概要: コマンドライン引数を解釈し，`write_summary` を実行する．
    引数: なし
    戻り値: なし
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--targets", nargs="+", default=["bs32", "bs128"], choices=["bs32", "bs128"])
    write_summary(tuple(parser.parse_args().targets))


if __name__ == "__main__":
    main()
