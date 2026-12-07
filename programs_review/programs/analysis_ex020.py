r"""
ex020（ミニバッチの大きさで重み付けした ASA-SVRG）の集計と図．

- Mushroom：既存の ASA-SVRG（`ASA_SVRG`）と重み付き（`ASA_SVRG_batch_weighted`）の，目的関数誤差と近似誤差の末尾20外側ループの
  中央値（seed ごとに求めて5 seed で平均），$ 10^{-12} $ への到達の #grad/N，推移の図．
- CIFAR-10：重み付き（ex020）と既存の ASA-SVRG（ex002，ex004 の試行）の，最後と最良のテスト精度，学習損失，近似誤差，推移の図．

出力：`outputs/ex020_batch_weighted_asa_svrg/ex020_summary.md`，`outputs/ex020_batch_weighted_asa_svrg/figures/*.png`．

実行例（`programs_review/programs` から）:
    python analysis_ex020.py
"""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_PROGRAMS_DIR = os.path.dirname(os.path.abspath(__file__))
_REVIEW_ROOT = os.path.dirname(_PROGRAMS_DIR)
OUTPUTS_DIR = os.path.join(_REVIEW_ROOT, "outputs")
EX_DIR = os.path.join(OUTPUTS_DIR, "ex020_batch_weighted_asa_svrg")
FIGURE_DIR = os.path.join(EX_DIR, "figures")
SUMMARY_PATH = os.path.join(EX_DIR, "ex020_summary.md")

METHOD_LABELS = {"ASA_SVRG": "ASA-SVRG（既存）", "ASAI_SVRG": "ASA-SVRG（既存）",
                 "ASA_SVRG_batch_weighted": "ASA-SVRG（重み付き）"}
METHOD_LABELS_EN = {"ASA_SVRG": "ASA-SVRG (original)", "ASAI_SVRG": "ASA-SVRG (original)",
                    "ASA_SVRG_batch_weighted": "ASA-SVRG (batch-weighted)"}
MUSHROOM_METHODS = ["ASA_SVRG", "ASA_SVRG_batch_weighted"]
MUSHROOM_BATCH_SIZES = [32, 128, 512, 2048]
MUSHROOM_INNER_STARTS = ["snapshot", "last_iterate"]
MUSHROOM_ETA_FACTORS = [0.99, 0.099]
MUSHROOM_EPOCHS = 100
MUSHROOM_N = 7311
REACH_THRESHOLD = 1e-12
TAIL = 20
# (対象, 内側ループの開始点, ミニバッチ, 外側ループ, 既存の実験)
CIFAR_TARGETS = [
    ("bs128_last_iterate", "last_iterate", 128, 48, "ex002_e0_cifar10_alexnet_layernorm"),
    ("bs128_snapshot", "snapshot", 128, 48, "ex002_e0_cifar10_alexnet_layernorm"),
    ("bs32_snapshot", "snapshot", 32, 12, "ex004_appb_cifar10_alexnet_layernorm"),
    ("bs512_snapshot", "snapshot", 512, 192, "ex004_appb_cifar10_alexnet_layernorm"),
]
SEEDS = [0, 1, 2, 3, 4]
COLORS = {32: "tab:blue", 128: "tab:orange", 512: "tab:green", 2048: "tab:red"}
LINESTYLES = {"ASA_SVRG": "--", "ASAI_SVRG": "--", "ASA_SVRG_batch_weighted": "-"}


# ---------------------------------------------------------------- 共通

def mean_se(values) -> tuple:
    r"""
    概要: 有限の値の平均と標準誤差（ddof = 1）を返す．
    引数: values (list of float)．
    戻り値: (mean (float), se (float), n (int))．値が無ければ (nan, nan, 0)．
    """
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=np.float64)
    if len(v) == 0:
        return float("nan"), float("nan"), 0
    se = float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
    return float(np.mean(v)), se, len(v)


def fmt_e(values) -> str:
    r"""
    概要: 平均 ± 標準誤差を指数表記で返す．
    引数: values (list of float)．
    戻り値: text (str)．
    """
    m, se, n = mean_se(values)
    if n == 0:
        return "—"
    return f"{m:.2e} ± {se:.1e}" if np.isfinite(se) else f"{m:.2e}"


def fmt_f(values, digits: int = 4) -> str:
    r"""
    概要: 平均 ± 標準誤差を固定小数点で返す．
    引数: values (list of float)．digits (int)．
    戻り値: text (str)．
    """
    m, se, n = mean_se(values)
    if n == 0:
        return "—"
    return f"{m:.{digits}f} ± {se:.{digits}f}" if np.isfinite(se) else f"{m:.{digits}f}"


def load_logs(condition_dir: str, seeds=SEEDS) -> dict:
    r"""
    概要: 条件のディレクトリから seed ごとの `log.json` を読む．
    引数: condition_dir (str)．seeds (list of int)．
    戻り値: logs (dict)．キーが seed，値が log の辞書．無い seed は含めない．
    """
    logs = {}
    for seed in seeds:
        path = os.path.join(condition_dir, str(seed), "log.json")
        if os.path.exists(path):
            with open(path) as f:
                logs[seed] = json.load(f)
    return logs


def tail_median(series, tail: int = TAIL) -> float:
    r"""
    概要: 末尾 `tail` 点の中央値．
    引数: series (list of float)．tail (int)．
    戻り値: median (float)．
    """
    return float(np.median(np.asarray(series[-tail:], dtype=np.float64)))


# ---------------------------------------------------------------- Mushroom

def mushroom_dir(method: str, inner_start: str, batch_size: int, eta_factor: float) -> str:
    r"""
    概要: Mushroom の条件のディレクトリを返す．
    引数: method (str)．inner_start (str)．batch_size (int)．eta_factor (float)．
    戻り値: path (str)．
    """
    return os.path.join(EX_DIR, "mushroom", method,
                        f"inner_{inner_start}_bs{batch_size}_eta{eta_factor}_3L_epochs{MUSHROOM_EPOCHS}")


def reach_grad_n(log: dict, threshold: float = REACH_THRESHOLD) -> float:
    r"""
    概要: 目的関数誤差が初めて `threshold` 以下になった #grad/N．到達しなければ NaN．
    引数: log (dict)．threshold (float)．
    戻り値: grad_n (float)．
    """
    for g, gap in zip(log["grad_per_n"], log["objective_gap"]):
        if gap <= threshold:
            return float(g)
    return float("nan")


def mushroom_table(inner_start: str, eta_factor: float) -> list:
    r"""
    概要: 1つの (開始点, $ \eta $) について，ミニバッチサイズごとに2つの手法の末尾の誤差と到達を表にする．
    引数: inner_start (str)．eta_factor (float)．
    戻り値: lines (list of str)．
    """
    lines = ["| B | 最後のミニバッチ | 手法 | 目的関数誤差（末尾20の中央値） | 近似誤差（末尾20の中央値） | 10⁻¹² への到達 #grad/N（到達 seed 数） |",
             "|---:|---:|---|---:|---:|---:|"]
    for batch_size in MUSHROOM_BATCH_SIZES:
        last = MUSHROOM_N - (-(-MUSHROOM_N // batch_size) - 1) * batch_size
        for method in MUSHROOM_METHODS:
            logs = load_logs(mushroom_dir(method, inner_start, batch_size, eta_factor))
            if not logs:
                continue
            gaps = [tail_median(l["objective_gap"]) for l in logs.values()]
            errs = [tail_median(l["approx_error"]) for l in logs.values()]
            reach = [reach_grad_n(l) for l in logs.values()]
            m, se, n = mean_se(reach)
            reach_text = (f"{m:.1f} ± {se:.1f}" if np.isfinite(se) else f"{m:.1f}") if n else "—"
            lines.append(f"| {batch_size} | {last} | {METHOD_LABELS[method]} | {fmt_e(gaps)} | {fmt_e(errs)} | "
                         f"{reach_text}（{n}/{len(logs)}） |")
    return lines


def plot_mushroom(inner_start: str, eta_factor: float, key: str) -> str:
    r"""
    概要: Mushroom の推移（横軸 #grad/N，縦軸 `key` の5 seed の平均，塗りつぶしは平均 ± 標準偏差）を描いて保存する．
        対数軸のため，値は下から切る（目的関数誤差は $ 10^{-17} $（$ f \approx 0.55 $ の計算機精度より小さい値），近似誤差は $ 10^{-32} $）．
    引数: inner_start (str)．eta_factor (float)．key (str)．"objective_gap" または "approx_error"．
    戻り値: path (str)．保存した図のパス．
    """
    floor = 1e-17 if key == "objective_gap" else 1e-32
    fig, ax = plt.subplots(figsize=(5, 5))
    for batch_size in MUSHROOM_BATCH_SIZES:
        for method in MUSHROOM_METHODS:
            logs = load_logs(mushroom_dir(method, inner_start, batch_size, eta_factor))
            if not logs:
                continue
            length = min(len(l[key]) for l in logs.values())
            values = np.maximum(np.array([l[key][:length] for l in logs.values()], dtype=np.float64), floor)
            x = np.asarray(next(iter(logs.values()))["grad_per_n"][:length])
            mean, std = values.mean(axis=0), values.std(axis=0)
            ax.plot(x, mean, color=COLORS[batch_size], linestyle=LINESTYLES[method], linewidth=1.2,
                    label=f"B={batch_size}, {METHOD_LABELS_EN[method]}")
            ax.fill_between(x, np.maximum(mean - std, floor), mean + std, color=COLORS[batch_size], alpha=0.12)
    ax.set_yscale("log")
    ax.set_xlabel("#grad / N")
    ax.set_ylabel({"objective_gap": "f(z_s) - f(w*)", "approx_error": "||g_s - grad f(z_s)||^2"}[key])
    ax.set_title(f"Mushroom, inner={inner_start}, eta={eta_factor}/(3L)", fontsize=10)
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(fontsize=6.5, loc="upper right")
    fig.tight_layout()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    path = os.path.join(FIGURE_DIR, f"mushroom_{key}_{inner_start}_eta{eta_factor}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def mushroom_sections() -> list:
    r"""
    概要: Mushroom の節（表と図）を作る．
    引数: なし
    戻り値: lines (list of str)．
    """
    lines = ["## Mushroom（凸，random reshuffling，100外側ループ，seed 0〜4）", "",
             "値は seed ごとに末尾20外側ループの中央値を求め，5 seed で平均した値（± 標準誤差）である．"
             "到達は目的関数誤差が初めて 10⁻¹² 以下になった #grad/N（1外側ループ = 2）の，到達した seed の平均である．", ""]
    for inner_start in MUSHROOM_INNER_STARTS:
        for eta_factor in MUSHROOM_ETA_FACTORS:
            lines += [f"### 開始点 {inner_start}，η = {eta_factor}/(3L)", ""]
            lines += mushroom_table(inner_start, eta_factor) + [""]
            for key in ("objective_gap", "approx_error"):
                path = plot_mushroom(inner_start, eta_factor, key)
                lines.append(f"![{key}](figures/{os.path.basename(path)})")
            lines.append("")
    return lines


# ---------------------------------------------------------------- CIFAR-10

def cifar_condition(inner_start: str, batch_size: int, epochs: int) -> str:
    r"""
    概要: CIFAR-10 の条件のディレクトリ名を返す．
    引数: inner_start (str)．batch_size (int)．epochs (int)．
    戻り値: name (str)．
    """
    return f"inner_{inner_start}_lr0.001_bs{batch_size}_lambda0.0005_epochs{epochs}"


def cifar_logs(target: tuple) -> dict:
    r"""
    概要: 1つの対象の，既存の ASA-SVRG と重み付きの試行のログを読む．
    引数: target (tuple)．`CIFAR_TARGETS` の要素．
    戻り値: logs (dict)．キーが手法名（"ASAI_SVRG"，"ASA_SVRG_batch_weighted"），値が `load_logs` の戻り値．
    """
    _, inner_start, batch_size, epochs, existing = target
    cond = cifar_condition(inner_start, batch_size, epochs)
    return {"ASAI_SVRG": load_logs(os.path.join(OUTPUTS_DIR, existing, "ASAI_SVRG", cond)),
            "ASA_SVRG_batch_weighted": load_logs(os.path.join(EX_DIR, "cifar10", "ASA_SVRG_batch_weighted", cond))}


def _finite_last(series) -> float:
    r"""
    概要: 最後の有限の値を返す（無ければ NaN）．
    引数: series (list of float)．
    戻り値: value (float)．
    """
    finite = [x for x in series if x is not None and np.isfinite(x)]
    return float(finite[-1]) if finite else float("nan")


def cifar_table() -> list:
    r"""
    概要: CIFAR-10 の対象ごとに2つの手法の最後・最良のテスト精度，最後の学習損失，近似誤差（後半の中央値），s = 1 の近似誤差を表にする．
    引数: なし
    戻り値: lines (list of str)．
    """
    lines = ["| 対象 | 手法 | seed 数 | 打ち切り | 最後のテスト精度 | 最良のテスト精度 | 最後の学習損失 | 近似誤差（後半の中央値） | 近似誤差（s = 1） |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for target in CIFAR_TARGETS:
        for method, logs in cifar_logs(target).items():
            if not logs:
                continue
            last_acc = [l["test_accuracy"][-1] for l in logs.values()]
            best_acc = [max(l["test_accuracy"]) for l in logs.values()]
            last_loss = [_finite_last(l["train_loss"]) for l in logs.values()]
            half = target[3] // 2
            err = [float(np.nanmedian(np.asarray(l["approx_error"][half + 1:], dtype=np.float64)))
                   if len(l["approx_error"]) > half + 1 else float("nan") for l in logs.values()]
            err1 = [l["approx_error"][1] for l in logs.values()]
            terminated = sum(bool(l["terminated"][-1]) for l in logs.values())
            lines.append(f"| {target[0]} | {METHOD_LABELS[method]} | {len(logs)} | {terminated} | {fmt_f(last_acc)} | "
                         f"{fmt_f(best_acc)} | {fmt_f(last_loss)} | {fmt_e(err)} | {fmt_e(err1)} |")
    return lines


def cifar_per_seed_table() -> list:
    r"""
    概要: CIFAR-10 の対象・seed ごとに最後のテスト精度を2つの手法で並べる（学習が崩れた seed を見るため）．
    引数: なし
    戻り値: lines (list of str)．
    """
    lines = ["| 対象 | 手法 | " + " | ".join(f"seed {s}" for s in SEEDS) + " |", "|---|---|" + "---:|" * len(SEEDS)]
    for target in CIFAR_TARGETS:
        for method, logs in cifar_logs(target).items():
            cells = [f"{logs[s]['test_accuracy'][-1]:.4f}" + ("（打切）" if logs[s]["terminated"][-1] else "")
                     if s in logs else "—" for s in SEEDS]
            lines.append(f"| {target[0]} | {METHOD_LABELS[method]} | " + " | ".join(cells) + " |")
    return lines


def plot_cifar(target: tuple, key: str) -> str:
    r"""
    概要: CIFAR-10 の1つの対象の推移（横軸 外側ループ，5 seed の平均 ± 標準偏差．NaN は除く）を2つの手法で描いて保存する．
    引数: target (tuple)．key (str)．"test_accuracy"，"train_loss"，"approx_error" のいずれか．
    戻り値: path (str)．
    """
    fig, ax = plt.subplots(figsize=(5, 5))
    for method, logs in cifar_logs(target).items():
        if not logs:
            continue
        length = max(len(l[key]) for l in logs.values())
        values = np.full((len(logs), length), np.nan)
        for i, l in enumerate(logs.values()):
            values[i, :len(l[key])] = np.asarray(l[key], dtype=np.float64)
        mean, std = np.nanmean(values, axis=0), np.nanstd(values, axis=0)
        x = np.arange(length)
        color = "tab:gray" if method == "ASAI_SVRG" else "tab:red"
        ax.plot(x, mean, color=color, linestyle=LINESTYLES[method], label=METHOD_LABELS_EN[method])
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15)
    if key == "approx_error":
        ax.set_yscale("log")
    ax.set_xlabel("outer loop s")
    ax.set_ylabel(key)
    ax.set_title(f"CIFAR-10 AlexNet-LN, {target[0]}", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(FIGURE_DIR, exist_ok=True)
    path = os.path.join(FIGURE_DIR, f"cifar10_{target[0]}_{key}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def cifar_sections() -> list:
    r"""
    概要: CIFAR-10 の節（表と図）を作る．
    引数: なし
    戻り値: lines (list of str)．
    """
    lines = ["## CIFAR-10（AlexNet，LayerNorm，学習率 0.001，λ = 5×10⁻⁴）", "",
             "既存の ASA-SVRG は ex002・ex004 の保存済みの試行（本PCで計算）である．値は5 seed の平均 ± 標準誤差である．"
             "近似誤差の後半は s > S/2 の外側ループ（NaN を除く）の中央値である．", ""]
    lines += cifar_table() + ["", "### seed ごとの最後のテスト精度", ""] + cifar_per_seed_table() + [""]
    for target in CIFAR_TARGETS:
        lines += [f"### {target[0]}", ""]
        for key in ("test_accuracy", "train_loss", "approx_error"):
            lines.append(f"![{key}](figures/{os.path.basename(plot_cifar(target, key))})")
        lines.append("")
    return lines


def write_summary(output: str = SUMMARY_PATH, parts=("mushroom", "cifar10")) -> str:
    r"""
    概要: 集計を Markdown にまとめて保存する．
    引数: output (str)．parts (tuple of str)．集計する部分（"mushroom"，"cifar10"）．
    戻り値: text (str)．
    """
    lines = ["# ex020：ミニバッチの大きさで重み付けした ASA-SVRG の集計", ""]
    if "mushroom" in parts:
        lines += mushroom_sections()
    if "cifar10" in parts:
        lines += cifar_sections()
    text = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        f.write(text)
    return text


def main() -> None:
    r"""
    概要: コマンドライン引数を解釈して集計する．
    引数: なし
    戻り値: なし
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=SUMMARY_PATH)
    parser.add_argument("--parts", nargs="+", default=["mushroom", "cifar10"], choices=["mushroom", "cifar10"])
    args = parser.parse_args()
    write_summary(args.output, tuple(args.parts))
    print(f"保存しました: {args.output}")


if __name__ == "__main__":
    main()
