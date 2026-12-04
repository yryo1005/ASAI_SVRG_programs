r"""
E13（`実験指示E13.md` 6・7節）の集計．`outputs/e13_summary.md` を作る（図は作らない）．

- 実験A（ex018）：seed ごとの定数でやり直した Mushroom の結果（seed 0 は ex006 の既存の試行，seed 1〜4 は ex018）を，
  ex006 の結果（旧：seed 0 の定数を全ての seed に使った結果）と並べる．
  - 定数の表，表V（$ \hat{r} $），表VI（$ 10^{-12} $ への到達の $ \#\mathrm{grad}/N $），表VII（独立一様サンプリングの誤差の床），
    図1（$ \rho = 298.4 $）の値，本文の数値の新旧．
  - $ \hat{r} $ は，seed $ c $ ごとに $ \Delta_{s} > 10^{-12} $ が $ s = 1 $ から続く外側ループ（$ s_{\mathrm{end}} $ まで）で
    $ \log\Delta_{s} $ を $ s $ に最小二乗で当てはめた傾き $ a_{c} $ から $ r_{c} = \exp(a_{c}) $ を求め，5 seed で平均する．
    $ s_{\mathrm{end}} = 2 $ の場合は2点の $ \Delta_{2}/\Delta_{1} $ になる（論文の ¶）．
- 実験B（ex019）：学習が崩れた NFG-SVRG の勾配のノルム（`outputs/ex019_e13_collapse_grad_norm/` があれば集計する）．
- 既存のログで済む集計（7節）：SGD の評価間隔を2にした精度の揺らぎ（表X），ex002・ex004 の $ \|\nabla f({\mathbf z}_{s})\|^{2} $ の推移．

平均 ± 標準誤差の標準誤差は，標本標準偏差（`ddof=1`）を $ \sqrt{n} $ で割った値である（論文の表と同じ）．

使い方（`programs_review/programs` から）:
    python analysis_e13.py
    python analysis_e13.py --legacy-outputs ../../outputs
"""

import argparse
import csv
import glob
import json
import math
import os

import numpy as np

_PROGRAMS_DIR = os.path.dirname(os.path.abspath(__file__))
REVIEW_ROOT = os.path.dirname(_PROGRAMS_DIR)
OUTPUTS_DIR = os.path.join(REVIEW_ROOT, "outputs")
EX006_DIR = os.path.join(OUTPUTS_DIR, "ex006_e1_mushroom_rho_sampling")
EX018_DIR = os.path.join(OUTPUTS_DIR, "ex018_e13_mushroom_per_seed_constants")
EX019_DIR = os.path.join(OUTPUTS_DIR, "ex019_e13_collapse_grad_norm")
SUMMARY_PATH = os.path.join(OUTPUTS_DIR, "e13_summary.md")
# 表X の SGD の既存のログ（論文の集計 `aggregate_existing_results.py` と同じ場所）．programs_review の外にある．
DEFAULT_LEGACY_OUTPUTS = os.path.join(os.path.dirname(REVIEW_ROOT), "outputs")

# 論文の表V〜VII の行の順（手法のディレクトリ名，inner_start，表示名）
CONFIGS = [
    ("SVRG_random", "snapshot", "SVRG（random，reset）"),
    ("SVRG_random", "last_iterate", "SVRG（random，continue）"),
    ("SVRG", "snapshot", "SVRG（final）"),
    ("SVRG_average", "snapshot", "SVRG（average，reset）"),
    ("SVRG_average", "last_iterate", "SVRG（average，continue）"),
    ("NFG_SVRG_random", "snapshot", "NFG-SVRG（random，reset）"),
    ("NFG_SVRG_random", "last_iterate", "NFG-SVRG（random，continue）"),
    ("NFG_SVRG", "snapshot", "NFG-SVRG（final）"),
    ("ASAI_SVRG", "snapshot", "ASA-SVRG（reset）"),
    ("ASAI_SVRG", "last_iterate", "ASA-SVRG（continue）"),
]
SGD_CONFIG = ("SGD", None, "SGD")
# 表VII の行（SVRG は近似誤差が0で目的関数誤差も丸め誤差まで下がるので論文では省く）
FLOOR_CONFIGS = [SGD_CONFIG] + [c for c in CONFIGS if c[0].startswith(("NFG", "ASAI"))]
# 図1 の系列（論文の `make_report090_e1.FIG_METHODS`）
FIG1_CONFIGS = [("ASAI_SVRG", "snapshot"), ("NFG_SVRG_random", "snapshot"), ("SVRG_random", "snapshot"), ("SGD", None)]
FIG1_KEYS = ("objective_gap", "accuracy", "approx_error")
FIG1_X_MAX = 31.0
RHO_CONDITIONS = [0.5, 0.64, 0.8, 1.0, 2.0, 10.0, 298.4]
UNIFORM_RHOS = [0.5, 1.0, 298.4]
SAMPLINGS = ("random_reshuffle", "uniform_with_replacement")
SEEDS = [0, 1, 2, 3, 4]
HAT_R_THRESHOLD = 1e-12
TAIL_WINDOW = 20

# 表X（精度の揺らぎ）の設定：(データセット, 実験ディレクトリ, N_train, ミニバッチサイズ, SGD の条件, 予算)
FLUCTUATION_SETTINGS = [
    ("CIFAR-10", "ex0024_cifar10_alexnet_layernorm_longrun", 50000, 32,
     "lr0.001_bs32_normlayernorm_lambda0.0005_epochs24", 20),
    ("CIFAR-10", "ex0024_cifar10_alexnet_layernorm_longrun", 50000, 128,
     "lr0.001_bs128_normlayernorm_lambda0.0005_epochs96", 90),
    ("CIFAR-10", "ex0024_cifar10_alexnet_layernorm_longrun", 50000, 512,
     "lr0.001_bs512_normlayernorm_lambda0.0005_epochs384", 350),
    ("ImageWoof", "ex0051_imagewoof_resnet18_bs128_longrun", 9025, 32, "lr0.001_bs32_lambda0.0005_epochs33", 30),
    ("ImageWoof", "ex0051_imagewoof_resnet18_bs128_longrun", 9025, 128, "lr0.001_bs128_lambda0.0005_epochs384", 200),
    ("ImageWoof", "ex0051_imagewoof_resnet18_bs128_longrun", 9025, 512, "lr0.001_bs512_lambda0.0005_epochs1010", 1000),
]
# 7.2：ex002・ex004 の全勾配のノルムの推移（実験ディレクトリ，表示名）
GRAD_NORM_EXPERIMENTS = [("ex002_e0_cifar10_alexnet_layernorm", "CIFAR-10（ex002）"),
                         ("ex004_appb_cifar10_alexnet_layernorm", "CIFAR-10（ex004）")]


# ---------------------------------------------------------------- 読み込み

def grad_per_n(oracle_calls, n_train: float) -> np.ndarray:
    r"""
    概要: ログの `oracle_calls` から論文の横軸 $ \#\mathrm{grad}/N $ を求める（論文の作業用リポジトリの `grad_count.grad_per_n`
        と同じ）．全勾配を用いる SVRG 系の手法のログは外側ループ $ s $ の評価点が $ (1 + 3s) $ なので，$ 3s $ に換算する
        （外側ループ1の評価点が4であることで判定する）．SGD（$ s $），NFG-SVRG・ASA-SVRG（$ 2s $）はそのままである．
    引数: oracle_calls (array-like)，形状 (T,)．n_train (float)．
    戻り値: x (numpy.ndarray)，形状 (T,)．
    """
    x = np.asarray(oracle_calls, dtype=np.float64) / n_train
    if x.size >= 2 and np.isclose(x[0], 0.0) and np.isclose(x[1], 4.0):
        x = x.copy()
        x[1:] -= 1.0
    return x


def load_run(run_dir: str, method: str):
    r"""
    概要: 1つの試行の `log.json` と `config.json` を読み込む．
    引数: run_dir (str)．method (str)．手法のディレクトリ名．
    戻り値: run (dict または None)．`method`，`inner_start`，`sampling`，`target_rho`，`seed`，`config`，`log`，
        `x`（$ \#\mathrm{grad}/N $，numpy.ndarray，形状 (T,)）を持つ．ファイルが揃っていない場合は None．
    """
    log_path, config_path = os.path.join(run_dir, "log.json"), os.path.join(run_dir, "config.json")
    if not (os.path.exists(log_path) and os.path.exists(config_path)):
        return None
    with open(config_path) as f:
        config = json.load(f)
    with open(log_path) as f:
        log = json.load(f)
    return {"method": method, "inner_start": config.get("inner_start"), "sampling": config["sampling"],
            "target_rho": float(config["target_rho"]), "seed": int(config["seed"]), "config": config, "log": log,
            "x": grad_per_n(log["oracle_calls"], float(config["N_train"]))}


def load_mushroom_runs(experiment_dir: str, seeds: list) -> list:
    r"""
    概要: Mushroom の実験ディレクトリから，指定した seed の全ての試行を読み込む．
    引数: experiment_dir (str)．seeds (list of int)．
    戻り値: runs (list of dict)．
    """
    runs = []
    for run_dir in sorted(glob.glob(os.path.join(experiment_dir, "*", "inner_*", "*"))):
        method, seed = run_dir.split(os.sep)[-3], os.path.basename(run_dir)
        if not seed.isdigit() or int(seed) not in seeds:
            continue
        run = load_run(run_dir, method)
        if run is not None:
            runs.append(run)
    return runs


def select(runs: list, method: str, inner_start, sampling: str, rho: float) -> list:
    r"""
    概要: 構成・サンプリング・$ \rho $ で試行を選び，seed の順に並べる．
    引数: runs (list of dict)．method (str)．inner_start (str または None．SGD は None)．sampling (str)．rho (float)．
    戻り値: selected (list of dict)．
    """
    out = [r for r in runs if r["method"] == method and r["sampling"] == sampling
           and abs(r["target_rho"] - rho) < 1e-9 and (inner_start is None or r["inner_start"] == inner_start)]
    return sorted(out, key=lambda r: r["seed"])


# ---------------------------------------------------------------- 統計量

def mean_se(values) -> tuple:
    r"""
    概要: None と非有限の値を除いた平均と標準誤差（`ddof=1`）を返す．
    引数: values (iterable of float または None)．
    戻り値: (mean, se, n) (tuple)．値が無い場合は (nan, nan, 0)．
    """
    v = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return float("nan"), float("nan"), 0
    se = float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0
    return float(v.mean()), se, int(v.size)


def fmt_mse(values, scale: float = 1.0, digits: int = 2) -> str:
    r"""
    概要: 「平均 ± 標準誤差」の文字列（`scale` で割った値）を返す．値の数が5未満なら数を添える．
    引数: values (iterable)．scale (float)．digits (int)．
    戻り値: text (str)．
    """
    m, se, n = mean_se(values)
    if n == 0:
        return "—"
    text = f"{m / scale:.{digits}f} ± {se / scale:.{digits}f}"
    return text + (f"（n={n}）" if n < len(SEEDS) else "")


def s_end_of(run: dict) -> int:
    r"""
    概要: $ \Delta_{s} > 10^{-12} $ が $ s = 1 $ から続く最後の外側ループ $ s_{\mathrm{end}} $ を返す．
    引数: run (dict)．
    戻り値: s_end (int)．
    """
    delta = np.asarray(run["log"]["objective_gap"], dtype=np.float64)
    s_end = 0
    for s in range(1, len(delta)):
        if not (np.isfinite(delta[s]) and delta[s] > HAT_R_THRESHOLD):
            break
        s_end = s
    return s_end


def hat_r_seed(run: dict):
    r"""
    概要: 1 seed の $ r_{c} = \exp(a_{c}) $ を返す（$ s = 1,\dots,s_{\mathrm{end}} $ の最小二乗．$ s_{\mathrm{end}} = 2 $ では
        $ \Delta_{2}/\Delta_{1} $ と同じ値）．
    引数: run (dict)．
    戻り値: r_c (float) または None（$ s_{\mathrm{end}} < 2 $）．
    """
    s_end = s_end_of(run)
    if s_end < 2:
        return None
    delta = np.asarray(run["log"]["objective_gap"], dtype=np.float64)
    s = np.arange(1, s_end + 1)
    return float(np.exp(np.polyfit(s, np.log(delta[1:s_end + 1]), 1)[0]))


def reach_grad_n(run: dict, threshold: float = HAT_R_THRESHOLD):
    r"""
    概要: 目的関数誤差が初めて `threshold` 以下になる評価点の $ \#\mathrm{grad}/N $ を返す．
    引数: run (dict)．threshold (float)．
    戻り値: value (float) または None（到達しない場合）．
    """
    gap = np.asarray(run["log"]["objective_gap"], dtype=np.float64)
    hit = np.nonzero(np.isfinite(gap) & (gap <= threshold))[0]
    return float(run["x"][hit[0]]) if hit.size else None


def tail_stat(run: dict, key: str, stat: str) -> float:
    r"""
    概要: 最後の20外側ループ（有限の値）の中央値（`stat="median"`）または算術平均（`stat="mean"`）を返す．
    引数: run (dict)．key (str)．stat (str)．
    戻り値: value (float)．
    """
    v = np.asarray(run["log"][key], dtype=np.float64)
    v = v[np.isfinite(v)][-TAIL_WINDOW:]
    if v.size == 0:
        return float("nan")
    return float(np.median(v)) if stat == "median" else float(np.mean(v))


# ---------------------------------------------------------------- 実験A の表

def constants_table(constants: dict) -> list:
    r"""
    概要: seed ごとの $ L_{c} $，$ \lambda_{c} $，各 $ \rho $ の $ \eta_{c} $，$ \sigma_{c}^{2}/K $ の表を作る．
    引数: constants (dict)．`constants.json` の内容．
    戻り値: lines (list of str)．
    """
    rhos = constants["rhos"]
    head = "| seed | $L_{0,c}$ | $L_c$ | $\\lambda_c = \\mu_c$ | " + " | ".join(f"η（ρ = {r:g}）" for r in rhos) + \
        " | $f(\\mathbf w_c^*)$ | $\\sigma_c^2/K$ | $\\sigma^2/K$（旧：seed 0 の λ） |"
    lines = [head, "|---:|" + "---:|" * (len(rhos) + 6)]
    for row in constants["seeds"]:
        etas = " | ".join(f"{row['eta'][str(r)]:.6e}" for r in rhos)
        lines.append(f"| {row['seed']} | {row['L0']:.4f} | {row['L']:.4f} | {row['reg_lambda']:.4f} | {etas} | "
                     f"{row['f_star']:.10f} | {row['sigma2_over_K']:.4e} | {row['sigma2_over_K_seed0_lambda']:.4e} |")
    new = np.mean([r["sigma2_over_K"] for r in constants["seeds"]])
    old = np.mean([r["sigma2_over_K_seed0_lambda"] for r in constants["seeds"]])
    lines += ["", f"$\\sigma^2/K$ の5 seed の平均：新 {new:.4e}，旧 {old:.4e}（論文の 4.10×10⁻⁴ は旧の値）．"]
    rel = max(max(r["rho_relative_error"].values()) for r in constants["seeds"])
    rel_bisect = max(r["rho_relative_error"][str(x)] for r in constants["seeds"] for x in rhos if x not in (0.64, 298.4))
    rho_064 = [r["rho"]["0.64"] for r in constants["seeds"]]
    rho_298 = [r["rho"]["298.4"] for r in constants["seeds"]]
    three = max(r["three_eta_L"]["298.4"] for r in constants["seeds"])
    lines += [f"η_c から計算し直した ρ と目標の値の相対誤差：二分法で解く ρ（0.5，0.8，1，2，10）では最大 {rel_bisect:.1e}．"
              f"ρ = 0.64（η = 1/(20L)）は {min(rho_064):.6f}〜{max(rho_064):.6f}，ρ = 298.4（η = 0.99/(3L)）は "
              f"{min(rho_298):.4f}〜{max(rho_298):.4f}（相対誤差は全体で最大 {rel:.1e}．どの seed でも同じ値）．"
              f"ρ = 298.4 の 3η_c L_c は全ての seed で {three:.4f}．"]
    return lines


def hat_r_cell(selected: list, scale: float = 1e-2) -> str:
    r"""
    概要: 表V の1つのセル（$ r_{c} $ の平均 ± 標準誤差，$ \times 10^{-2} $）．$ s_{\mathrm{end}} = 2 $ の seed がある場合は ¶ を付ける．
    引数: selected (list of dict)．scale (float)．
    戻り値: text (str)．
    """
    if not selected:
        return "—"
    text = fmt_mse([hat_r_seed(r) for r in selected], scale)
    n_two = sum(s_end_of(r) == 2 for r in selected)
    n_none = sum(hat_r_seed(r) is None for r in selected)
    return text + ("¶" if n_two else "") + (f"（s_end<2：{n_none}）" if n_none else "")


def table_v(old: list, new: list) -> list:
    r"""
    概要: 表V（random reshuffling の $ \hat{r} $，$ \times 10^{-2} $）の新旧を並べる．
    引数: old (list of dict)．new (list of dict)．
    戻り値: lines (list of str)．
    """
    lines = ["| 構成 | 版 | " + " | ".join(f"ρ = {r:g}" for r in RHO_CONDITIONS) + " |",
             "|---|---|" + "---:|" * len(RHO_CONDITIONS)]
    for method, start, label in CONFIGS:
        for tag, runs in (("旧", old), ("新", new)):
            cells = [hat_r_cell(select(runs, method, start, "random_reshuffle", r)) for r in RHO_CONDITIONS]
            lines.append(f"| {label} | {tag} | " + " | ".join(cells) + " |")
    eta_old = [fmt_mse([r["config"]["eta"] for r in select(old, "SVRG_random", "snapshot", "random_reshuffle", x)], 1e-3)
               for x in RHO_CONDITIONS]
    eta_new = [fmt_mse([r["config"]["eta"] for r in select(new, "SVRG_random", "snapshot", "random_reshuffle", x)], 1e-3)
               for x in RHO_CONDITIONS]
    lines.append("| η［×10⁻³］ | 旧 | " + " | ".join(eta_old) + " |")
    lines.append("| η［×10⁻³］ | 新（5 seed の平均 ± 標準誤差） | " + " | ".join(eta_new) + " |")
    return lines


def rc_check_table(runs: list) -> list:
    r"""
    概要: 個々の試行の $ r_{c} $ の最大値と $ r_{c}/\rho $ の最大値，$ r_{c} < \rho $ を満たす試行の数を示す．
    引数: runs (list of dict)．
    戻り値: lines (list of str)．
    """
    lines = ["| ρ | 試行の数 | r_c の最大 | r_c/ρ の最大 | r_c < ρ の試行 | 最大の構成・seed |", "|---:|---:|---:|---:|---:|---|"]
    total, below = 0, 0
    for rho in RHO_CONDITIONS:
        items = []
        for method, start, label in CONFIGS:
            for r in select(runs, method, start, "random_reshuffle", rho):
                rc = hat_r_seed(r)
                if rc is not None:
                    items.append((rc, label, r["seed"]))
        if not items:
            continue
        rc_max, label, seed = max(items)
        n_below = sum(rc < rho for rc, _, _ in items)
        total, below = total + len(items), below + n_below
        lines.append(f"| {rho:g} | {len(items)} | {rc_max:.4e} | {rc_max / rho:.4e} | {n_below}/{len(items)} | "
                     f"{label}，seed {seed} |")
    lines += ["", f"全体：r_c < ρ は {below}/{total} 試行．"]
    return lines


def reach_cell(selected: list) -> str:
    r"""
    概要: 表VI の1つのセル（$ 10^{-12} $ への到達の $ \#\mathrm{grad}/N $ の平均 ± 標準誤差，未到達の数）．
    引数: selected (list of dict)．
    戻り値: text (str)．
    """
    values = [reach_grad_n(r) for r in selected]
    n_miss = sum(v is None for v in values)
    if not values:
        return "—"
    return fmt_mse(values, 1.0, 1) + (f"（未到達 {n_miss}）" if n_miss else "")


def table_vi(old: list, new: list) -> list:
    r"""
    概要: 表VI（random reshuffling で目的関数誤差が $ 10^{-12} $ 以下になる $ \#\mathrm{grad}/N $）の新旧を並べる．
    引数: old (list of dict)．new (list of dict)．
    戻り値: lines (list of str)．
    """
    lines = ["| 構成 | 版 | " + " | ".join(f"ρ = {r:g}" for r in RHO_CONDITIONS) + " |",
             "|---|---|" + "---:|" * len(RHO_CONDITIONS)]
    reached = {"旧": [0, 0], "新": [0, 0]}
    for method, start, label in CONFIGS:
        for tag, runs in (("旧", old), ("新", new)):
            cells = []
            for rho in RHO_CONDITIONS:
                sel = select(runs, method, start, "random_reshuffle", rho)
                cells.append(reach_cell(sel))
                reached[tag][0] += sum(reach_grad_n(r) is not None for r in sel)
                reached[tag][1] += len(sel)
            lines.append(f"| {label} | {tag} | " + " | ".join(cells) + " |")
    lines += ["", f"到達した試行：旧 {reached['旧'][0]}/{reached['旧'][1]}，新 {reached['新'][0]}/{reached['新'][1]}．"]
    return lines


def floor_ratio(runs: list, sigma2_over_k: dict) -> float:
    r"""
    概要: 近似誤差の床（中央値）と $ \sigma_{c}^{2}/K $ の比を seed ごとに取り，平均する．
    引数: runs (list of dict)．同じ構成・ρ の試行．sigma2_over_k (dict)．seed → $ \sigma_{c}^{2}/K $．
    戻り値: ratio (float)．
    """
    values = [tail_stat(r, "approx_error", "median") / sigma2_over_k[r["seed"]] for r in runs]
    return float(np.mean(values)) if values else float("nan")


def table_vii(old: list, new: list, constants: dict) -> list:
    r"""
    概要: 表VII（独立一様サンプリングの誤差の床，$ \times 10^{-4} $）を，末尾20外側ループの中央値と算術平均で示し，
        近似誤差の床と $ \sigma_{c}^{2}/K $ の比（seed ごとの比の平均）を添える．
    引数: old (list of dict)．new (list of dict)．constants (dict)．
    戻り値: lines (list of str)．
    """
    s2_new = {r["seed"]: r["sigma2_over_K"] for r in constants["seeds"]}
    s2_old = {r["seed"]: r["sigma2_over_K_seed0_lambda"] for r in constants["seeds"]}
    lines = ["| 構成 | 版 | ρ | 目的関数誤差（中央値） | 目的関数誤差（平均） | 近似誤差（中央値） | 近似誤差（平均） | "
             "近似誤差の床（中央値）/(σ_c²/K) |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for method, start, label in FLOOR_CONFIGS:
        for tag, runs, s2 in (("旧", old, s2_old), ("新", new, s2_new)):
            for rho in UNIFORM_RHOS:
                sel = select(runs, method, start, "uniform_with_replacement", rho)
                if not sel:
                    continue
                cells = [fmt_mse([tail_stat(r, "objective_gap", st) for r in sel], 1e-4) for st in ("median", "mean")]
                if method == "SGD":
                    cells += ["—", "—", "—"]
                else:
                    cells += [fmt_mse([tail_stat(r, "approx_error", st) for r in sel], 1e-4) for st in ("median", "mean")]
                    cells.append(f"{floor_ratio(sel, s2):.3f}")
                lines.append(f"| {label} | {tag} | {rho:g} | " + " | ".join(cells) + " |")
    return lines


def figure1_rows(runs: list, rho: float = 298.4) -> list:
    r"""
    概要: 図1（$ \rho = 298.4 $）の系列（4つの構成 × 2つのサンプリング × 3つの指標）の，評価点ごとの算術平均と標準誤差．
    引数: runs (list of dict)．rho (float)．
    戻り値: rows (list of dict)．`method`，`inner_start`，`sampling`，`key`，`x`，`mean`，`se`，`n`．
    """
    rows = []
    for (method, start), sampling, key in [(c, s, k) for c in FIG1_CONFIGS for s in SAMPLINGS for k in FIG1_KEYS]:
        if key == "approx_error" and method in ("SGD", "SVRG_random"):
            continue
        sel = select(runs, method, start, sampling, rho)
        if not sel:
            continue
        length = min(len(r["log"][key]) for r in sel)
        values = np.array([np.asarray(r["log"][key][:length], dtype=np.float64) for r in sel])
        x = sel[0]["x"][:length]
        mean, se = values.mean(axis=0), values.std(axis=0, ddof=1) / np.sqrt(len(sel))
        for i in np.nonzero(x <= FIG1_X_MAX + 1e-9)[0]:
            rows.append({"method": method, "inner_start": start or "none", "sampling": sampling, "key": key,
                         "x": float(x[i]), "mean": float(mean[i]), "se": float(se[i]), "n": len(sel)})
    return rows


def write_figure1_csv(rows: list, path: str) -> None:
    r"""
    概要: 図1 の値を CSV に保存する．
    引数: rows (list of dict)．path (str)．
    戻り値: なし
    """
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def figure1_lines(old: list, new: list) -> list:
    r"""
    概要: 図1 の値の要点（$ \#\mathrm{grad}/N = 31 $ 付近の最後の評価点の平均）を新旧で示す．
    引数: old (list of dict)．new (list of dict)．
    戻り値: lines (list of str)．
    """
    lines = ["| 構成 | サンプリング | 指標 | 旧（最後の点） | 新（最後の点） |", "|---|---|---|---:|---:|"]
    last = {}
    for tag, runs in (("旧", old), ("新", new)):
        for row in figure1_rows(runs):
            last[(tag, row["method"], row["sampling"], row["key"])] = row
    for (method, start), sampling, key in [(c, s, k) for c in FIG1_CONFIGS for s in SAMPLINGS for k in FIG1_KEYS]:
        a, b = last.get(("旧", method, sampling, key)), last.get(("新", method, sampling, key))
        if a is None or b is None:
            continue
        lines.append(f"| {method} {start or ''} | {sampling} | {key} | {a['mean']:.4e}（x = {a['x']:g}） | "
                     f"{b['mean']:.4e}（x = {b['x']:g}） |")
    return lines


def accuracy_coincidence(runs: list, sampling: str, rho: float = 298.4) -> tuple:
    r"""
    概要: NFG-SVRG（random，reset）と ASA-SVRG（reset）のテストの正解数が一致した評価点の数を数える（4.1節の 493/505）．
    引数: runs (list of dict)．sampling (str)．rho (float)．
    戻り値: (一致した点の数, 全ての点の数, 不一致の点の #grad/N の範囲) (tuple)．
    """
    nfg = {r["seed"]: r for r in select(runs, "NFG_SVRG_random", "snapshot", sampling, rho)}
    same, total, xs = 0, 0, []
    for asa in select(runs, "ASAI_SVRG", "snapshot", sampling, rho):
        a, b = asa["log"]["test_correct"], nfg[asa["seed"]]["log"]["test_correct"]
        n = min(len(a), len(b))
        same += sum(a[i] == b[i] for i in range(n))
        total += n
        xs += [asa["x"][i] for i in range(n) if a[i] != b[i]]
    rng = f"{min(xs):g}〜{max(xs):g}" if xs else "—"
    return same, total, rng


def final_accuracies(runs: list) -> set:
    r"""
    概要: random reshuffling，ρ = 298.4 の10構成の最後の外側ループのテスト精度（5 seed の平均）の集合を返す．
    引数: runs (list of dict)．
    戻り値: values (set of str)．百分率の文字列．
    """
    values = set()
    for method, start, _ in CONFIGS:
        sel = select(runs, method, start, "random_reshuffle", 298.4)
        if sel:
            values.add(f"{100 * np.mean([r['log']['accuracy'][-1] for r in sel]):.2f}")
    return values


def text_numbers(old: list, new: list, constants: dict) -> list:
    r"""
    概要: 4.1節の本文の数値の新旧を並べる．
    引数: old (list of dict)．new (list of dict)．constants (dict)．
    戻り値: lines (list of str)．
    """
    seeds = constants["seeds"]

    def reach_mean(runs, method, start):
        return mean_se([reach_grad_n(r) for r in select(runs, method, start, "random_reshuffle", 298.4)])[0]

    def floor_range(runs, key):
        vals = []
        for method, start, _ in FLOOR_CONFIGS[1:]:
            for rho in UNIFORM_RHOS:
                vals.append(mean_se([tail_stat(r, key, "median")
                                     for r in select(runs, method, start, "uniform_with_replacement", rho)])[0])
        return min(vals), max(vals)

    def ratio_range(runs, s2):
        vals = [floor_ratio(select(runs, m, st, "uniform_with_replacement", rho), s2)
                for m, st, _ in FLOOR_CONFIGS[1:] for rho in UNIFORM_RHOS]
        return min(vals), max(vals)

    def sgd_range(runs):
        vals = [mean_se([tail_stat(r, "objective_gap", "median")
                         for r in select(runs, "SGD", None, "uniform_with_replacement", rho)])[0] for rho in UNIFORM_RHOS]
        return min(vals), max(vals)

    def pilcrow(runs):
        sel = select(runs, "SVRG_average", "snapshot", "random_reshuffle", 298.4)
        return mean_se([hat_r_seed(r) for r in sel])[0], sorted({s_end_of(r) for r in sel})

    rows = []
    rows.append(("L，λ（4.1節）", "L = 31.4355，λ = 0.9156（seed 0 の値を全 seed に使用）",
                 f"seed ごと：L = {min(r['L'] for r in seeds):.4f}〜{max(r['L'] for r in seeds):.4f}，"
                 f"λ = {min(r['reg_lambda'] for r in seeds):.4f}〜{max(r['reg_lambda'] for r in seeds):.4f}"))
    etas = [r["eta"]["298.4"] for r in seeds]
    rows.append(("η = 0.99/(3L)（ρ = 298.4）", "1.0498×10⁻²",
                 f"{min(etas) * 1e2:.4f}〜{max(etas) * 1e2:.4f}×10⁻²（平均 {np.mean(etas) * 1e2:.4f}）"))
    po, so = pilcrow(old)
    pn, sn = pilcrow(new)
    rows.append(("¶ SVRG（average，reset），ρ = 298.4 の r̂", f"{po:.3e}（s_end = {so}）", f"{pn:.3e}（s_end = {sn}）"))
    for method, start, label in (("ASAI_SVRG", "snapshot", "ASA-SVRG"), ("SVRG_random", "snapshot", "SVRG"),
                                 ("NFG_SVRG_random", "snapshot", "NFG-SVRG")):
        rows.append((f"ρ = 298.4 の 10⁻¹² への到達（{label}）", f"{reach_mean(old, method, start):.1f}",
                     f"{reach_mean(new, method, start):.1f}"))
    for tag, runs in (("旧", old), ("新", new)):
        n = sum(reach_grad_n(r) is not None for m, st, _ in CONFIGS for rho in RHO_CONDITIONS
                for r in select(runs, m, st, "random_reshuffle", rho))
        tot = sum(len(select(runs, m, st, "random_reshuffle", rho)) for m, st, _ in CONFIGS for rho in RHO_CONDITIONS)
        rows.append((f"到達した試行（{tag}）", "350 試行の全て" if tag == "旧" else "", f"{n}/{tot}"))
    rows = _merge_reached(rows)
    for sampling, paper in (("random_reshuffle", "493/505（不一致は 4 ≤ #grad/N ≤ 10）"),
                            ("uniform_with_replacement", "351/505")):
        so_, to_, ro_ = accuracy_coincidence(old, sampling)
        sn_, tn_, rn_ = accuracy_coincidence(new, sampling)
        rows.append((f"NFG-SVRG と ASA-SVRG の正解数の一致（{sampling}）", f"{paper}（再計算 {so_}/{to_}，{ro_}）",
                     f"{sn_}/{tn_}（不一致の #grad/N：{rn_}）"))
    rows.append(("最後の外側ループのテスト精度（RR，ρ = 298.4，10構成）", "88.66%（全構成）" + f"（再計算 {sorted(final_accuracies(old))}）",
                 f"{sorted(final_accuracies(new))}"))
    fo, fn = floor_range(old, "objective_gap"), floor_range(new, "objective_gap")
    rows.append(("NFG-SVRG・ASA-SVRG の目的関数誤差の床", f"1.4〜1.8×10⁻⁴（再計算 {fo[0]:.3e}〜{fo[1]:.3e}）",
                 f"{fn[0]:.3e}〜{fn[1]:.3e}"))
    s2o = {r["seed"]: r["sigma2_over_K_seed0_lambda"] for r in seeds}
    s2n = {r["seed"]: r["sigma2_over_K"] for r in seeds}
    ro, rn = ratio_range(old, s2o), ratio_range(new, s2n)
    rows.append(("近似誤差の床 / (σ²/K)", f"0.98〜1.02（再計算 {ro[0]:.3f}〜{ro[1]:.3f}）", f"{rn[0]:.3f}〜{rn[1]:.3f}"))
    rows.append(("σ²/K（5 seed の平均）", f"4.10×10⁻⁴（再計算 {np.mean(list(s2o.values())):.4e}）",
                 f"{np.mean(list(s2n.values())):.4e}"))
    go, gn = sgd_range(old), sgd_range(new)
    rows.append(("SGD の目的関数誤差の床", f"7.8〜82.4×10⁻⁴（再計算 {go[0] * 1e4:.1f}〜{go[1] * 1e4:.1f}）",
                 f"{gn[0] * 1e4:.1f}〜{gn[1] * 1e4:.1f}×10⁻⁴"))
    rows.append(("SGD の床 / NFG・ASA の床", f"約5〜50倍（再計算 {go[0] / fo[1]:.1f}〜{go[1] / fo[0]:.1f}）",
                 f"{gn[0] / fn[1]:.1f}〜{gn[1] / fn[0]:.1f}"))
    lines = ["| 本文の数値 | 旧（論文 v5．括弧内は ex006 からの再計算） | 新 |", "|---|---|---|"]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    return lines


def derived_numbers(runs: list) -> list:
    r"""
    概要: 4.1節の本文で表V・VI から導いている数値（r̂ の最大，範囲，到達の差など）を計算する．
    引数: runs (list of dict)．
    戻り値: items (list of tuple)．(項目, 値の文字列)．
    """
    def hr(method, start, rho, sampling="random_reshuffle"):
        return mean_se([hat_r_seed(r) for r in select(runs, method, start, sampling, rho)])

    def reach(method, start, rho):
        return mean_se([reach_grad_n(r) for r in select(runs, method, start, "random_reshuffle", rho)])[0]

    items = []
    trials = [(hat_r_seed(r), rho) for m, st, _ in CONFIGS for rho in RHO_CONDITIONS
              for r in select(runs, m, st, "random_reshuffle", rho)]
    trials = [(v, rho) for v, rho in trials if v is not None]
    means = [(hr(m, st, rho)[0], rho) for m, st, _ in CONFIGS for rho in RHO_CONDITIONS]
    items.append(("r̂ < ρ の試行", f"{sum(v < rho for v, rho in trials)}/{len(trials)}"))
    items.append(("個々の試行の r̂ の最大，r̂/ρ の最大", f"{max(v for v, _ in trials):.3f}，{max(v / rho for v, rho in trials):.3f}"))
    items.append(("5 seed の平均の r̂ の最大，r̂/ρ の最大", f"{max(v for v, _ in means):.2f}，{max(v / rho for v, rho in means):.2f}"))
    for rho in (1.0, 298.4):
        m, se, _ = hr("SVRG_random", "snapshot", rho, "uniform_with_replacement")
        items.append((f"一様サンプリングの SVRG（random，reset）の r̂（ρ = {rho:g}）", f"({m / 1e-2:.2f} ± {se / 1e-2:.2f})×10⁻²"))
    asa = {rho: hr("ASAI_SVRG", "snapshot", rho)[0] for rho in RHO_CONDITIONS}
    svrg = {rho: hr("SVRG_random", "snapshot", rho)[0] for rho in RHO_CONDITIONS}
    nfg = {rho: hr("NFG_SVRG_random", "snapshot", rho)[0] for rho in RHO_CONDITIONS}
    items.append(("ASA-SVRG（reset）の r̂：ρ = 0.5，ρ ≥ 2 の範囲［×10⁻²］",
                  f"{asa[0.5] / 1e-2:.2f}，{min(asa[r] for r in (2.0, 10.0, 298.4)) / 1e-2:.2f}〜"
                  f"{max(asa[r] for r in (2.0, 10.0, 298.4)) / 1e-2:.2f}"))
    items.append(("SVRG（random，reset）の r̂：ρ ≤ 1 の範囲，ρ = 298.4［×10⁻²］",
                  f"{min(svrg[r] for r in (0.5, 0.64, 0.8, 1.0)) / 1e-2:.2f}〜{max(svrg[r] for r in (0.5, 0.64, 0.8, 1.0)) / 1e-2:.2f}，"
                  f"{svrg[298.4] / 1e-2:.2f}"))
    items.append(("NFG-SVRG（random，reset）の r̂ の範囲［×10⁻²］", f"{min(nfg.values()) / 1e-2:.1f}〜{max(nfg.values()) / 1e-2:.1f}"))
    best = {rho: min((("ASA", asa[rho]), ("SVRG", svrg[rho]), ("NFG", nfg[rho])), key=lambda t: t[1])[0] for rho in RHO_CONDITIONS}
    items.append(("3つの Algorithm の構成で r̂ が最小の手法（ρ の順）", "，".join(f"{r:g}:{best[r]}" for r in RHO_CONDITIONS)))
    items.append(("ρ = 0.8：SVRG と ASA-SVRG の r̂［×10⁻²］，到達", f"{svrg[0.8] / 1e-2:.2f} と {asa[0.8] / 1e-2:.2f}，"
                  f"{reach('SVRG_random', 'snapshot', 0.8):.1f} と {reach('ASAI_SVRG', 'snapshot', 0.8):.1f}"))
    asa_all = [hr("ASAI_SVRG", st, rho)[0] for st in ("snapshot", "last_iterate") for rho in RHO_CONDITIONS]
    nfg_all = [hr(m, st, rho)[0] for m, st in (("NFG_SVRG_random", "snapshot"), ("NFG_SVRG_random", "last_iterate"),
                                              ("NFG_SVRG", "snapshot")) for rho in RHO_CONDITIONS]
    items.append(("ASA-SVRG 2構成の r̂ の最大，NFG-SVRG 3構成の r̂ の最小［×10⁻²］", f"{max(asa_all) / 1e-2:.2f}，{min(nfg_all) / 1e-2:.2f}"))
    asa_reach = [reach("ASAI_SVRG", st, rho) for st in ("snapshot", "last_iterate") for rho in RHO_CONDITIONS]
    nfg_reach = [reach(m, st, rho) for m, st in (("NFG_SVRG_random", "snapshot"), ("NFG_SVRG_random", "last_iterate"),
                                                ("NFG_SVRG", "snapshot")) for rho in RHO_CONDITIONS]
    items.append(("到達の範囲：ASA-SVRG，NFG-SVRG", f"{min(asa_reach):.1f}〜{max(asa_reach):.1f}，{min(nfg_reach):.1f}〜{max(nfg_reach):.1f}"))
    svrg5 = [("SVRG_random", "snapshot"), ("SVRG_random", "last_iterate"), ("SVRG", "snapshot"),
             ("SVRG_average", "snapshot"), ("SVRG_average", "last_iterate")]
    avg_best = [rho for rho in RHO_CONDITIONS
                if min(svrg5, key=lambda c: hr(c[0], c[1], rho)[0])[0] == "SVRG_average"]
    items.append(("SVRG の5構成で average が r̂ 最小の ρ", "，".join(f"{r:g}" for r in avg_best)))
    items.append(("ρ = 0.5 の SVRG（average reset，average continue，final）の r̂［×10⁻²］",
                  f"{hr('SVRG_average', 'snapshot', 0.5)[0] / 1e-2:.2f}，{hr('SVRG_average', 'last_iterate', 0.5)[0] / 1e-2:.2f}，"
                  f"{hr('SVRG', 'snapshot', 0.5)[0] / 1e-2:.2f}"))
    d_avg = [reach("ASAI_SVRG", st, rho) - reach("SVRG_average", st, rho)
             for st in ("snapshot", "last_iterate") for rho in RHO_CONDITIONS]
    items.append(("average：全勾配→平均勾配の到達の差（ASA − SVRG average）の範囲", f"{min(d_avg):+.1f}〜{max(d_avg):+.1f}"))
    items.append(("ρ = 298.4 の到達：SVRG average reset，ASA reset，SVRG average continue，ASA continue",
                  f"{reach('SVRG_average', 'snapshot', 298.4):.1f}，{reach('ASAI_SVRG', 'snapshot', 298.4):.1f}，"
                  f"{reach('SVRG_average', 'last_iterate', 298.4):.1f}，{reach('ASAI_SVRG', 'last_iterate', 298.4):.1f}"))
    pairs = [(("NFG_SVRG_random", "snapshot"), ("SVRG_random", "snapshot")),
             (("NFG_SVRG_random", "last_iterate"), ("SVRG_random", "last_iterate")), (("NFG_SVRG", "snapshot"), ("SVRG", "snapshot"))]
    d_rf = [reach(*a, rho) - reach(*b, rho) for a, b in pairs for rho in RHO_CONDITIONS]
    d_298 = [reach(*a, 298.4) - reach(*b, 298.4) for a, b in pairs]
    items.append(("random・final：全勾配→平均勾配の到達の遅れ（NFG − SVRG）の範囲，ρ = 298.4 の範囲",
                  f"{min(d_rf):.1f}〜{max(d_rf):.1f}，{min(d_298):.1f}〜{max(d_298):.1f}"))
    s298 = [reach(*b, 298.4) for _, b in pairs]
    n298 = [reach(*a, 298.4) for a, _ in pairs]
    items.append(("ρ = 298.4 の到達の範囲：SVRG（random・final），NFG-SVRG（random・final）",
                  f"{min(s298):.1f}〜{max(s298):.1f}，{min(n298):.1f}〜{max(n298):.1f}"))
    return items


def derived_table(old: list, new: list) -> list:
    r"""
    概要: `derived_numbers` の新旧を並べた表を作る．
    引数: old (list of dict)．new (list of dict)．
    戻り値: lines (list of str)．
    """
    a, b = derived_numbers(old), derived_numbers(new)
    lines = ["| 本文の数値（表V・VI から導くもの） | 旧（ex006 からの再計算） | 新 | 変化 |", "|---|---|---|---|"]
    for (name, vo), (_, vn) in zip(a, b):
        lines.append(f"| {name} | {vo} | {vn} | {'' if vo == vn else '変わる'} |")
    return lines


def _merge_reached(rows: list) -> list:
    r"""
    概要: 「到達した試行」の旧と新の2行を1行にまとめる．
    引数: rows (list of tuple)．
    戻り値: rows (list of tuple)．
    """
    old = [r for r in rows if r[0] == "到達した試行（旧）"][0]
    new = [r for r in rows if r[0] == "到達した試行（新）"][0]
    rest = [r for r in rows if not r[0].startswith("到達した試行")]
    return rest + [("RR で 10⁻¹² に到達した試行", f"350 試行の全て（再計算 {old[2]}）", new[2])]


def changed_cells(old: list, new: list) -> list:
    r"""
    概要: 表V・VI・VII のセルのうち，論文の表示の桁（表V：×10⁻² の小数2桁，表VI：小数1桁，表VII：×10⁻⁴ の小数2桁）で
        平均が変わったものの数を数える．
    引数: old (list of dict)．new (list of dict)．
    戻り値: lines (list of str)．
    """
    def count(cells):
        changed = [c for c in cells if c[1] != c[2]]
        return len(changed), len(cells), changed

    cells_v, cells_vi, cells_vii = [], [], []
    for method, start, label in CONFIGS:
        for rho in RHO_CONDITIONS:
            o = mean_se([hat_r_seed(r) for r in select(old, method, start, "random_reshuffle", rho)])[0]
            n = mean_se([hat_r_seed(r) for r in select(new, method, start, "random_reshuffle", rho)])[0]
            cells_v.append((f"{label} ρ={rho:g}", f"{o / 1e-2:.2f}", f"{n / 1e-2:.2f}"))
            o = mean_se([reach_grad_n(r) for r in select(old, method, start, "random_reshuffle", rho)])[0]
            n = mean_se([reach_grad_n(r) for r in select(new, method, start, "random_reshuffle", rho)])[0]
            cells_vi.append((f"{label} ρ={rho:g}", f"{o:.1f}", f"{n:.1f}"))
    for method, start, label in FLOOR_CONFIGS:
        for rho in UNIFORM_RHOS:
            for key in ("objective_gap", "approx_error"):
                if method == "SGD" and key == "approx_error":
                    continue
                o = mean_se([tail_stat(r, key, "median") for r in select(old, method, start, "uniform_with_replacement", rho)])[0]
                n = mean_se([tail_stat(r, key, "median") for r in select(new, method, start, "uniform_with_replacement", rho)])[0]
                digits = 1 if method == "SGD" else 2
                cells_vii.append((f"{label} ρ={rho:g} {key}", f"{o / 1e-4:.{digits}f}", f"{n / 1e-4:.{digits}f}"))
    lines = []
    for name, cells in (("表V（r̂）", cells_v), ("表VI（到達）", cells_vi), ("表VII（床，中央値）", cells_vii)):
        n_changed, n_all, changed = count(cells)
        lines.append(f"- {name}：平均の表示が変わったセル {n_changed}/{n_all}．")
        for label, o, n in changed:
            lines.append(f"  - {label}：{o} → {n}")
    return lines


# ---------------------------------------------------------------- 7節：既存のログで済む集計

def mean_abs_accuracy_change(oracle_calls: list, accuracy: list, n_train: int, budget: float) -> float:
    r"""
    概要: 予算の後半（#grad/N が予算の 1/2 以上，予算以下）における，隣り合う評価点の間のテスト精度の変化
        $ |a_{s} - a_{s-1}| $ の平均（論文の `aggregate_existing_results.mean_abs_accuracy_change` と同じ）．
    引数: oracle_calls (list)．accuracy (list)．n_train (int)．budget (float)．
    戻り値: value (float)．
    """
    g = [o / n_train for o in oracle_calls]
    pairs = [abs(accuracy[i] - accuracy[i - 1]) for i in range(1, len(accuracy))
             if budget / 2 <= g[i - 1] and g[i] <= budget + 1e-9]
    pairs = [p for p in pairs if math.isfinite(p)]
    return sum(pairs) / len(pairs) if pairs else float("nan")


def sgd_fluctuation_table(legacy_outputs: str) -> list:
    r"""
    概要: 表X の SGD の揺らぎを，評価点を1つおきにした場合（偶数番目・奇数番目）と並べて示す（百分率の点）．
    引数: legacy_outputs (str)．既存のログの `outputs/`．
    戻り値: lines (list of str)．
    """
    lines = ["| データセット | ミニバッチサイズ | 間隔1（表X） | 間隔2・偶数番目 | 間隔2・奇数番目 |", "|---|---:|---:|---:|---:|"]
    for name, exp, n_train, bs, cond, budget in FLUCTUATION_SETTINGS:
        cond_dir = os.path.join(legacy_outputs, exp, "SGD", cond)
        if not os.path.isdir(cond_dir):
            lines.append(f"| {name} | {bs} | （ログが無い：{cond_dir}） | | |")
            continue
        logs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(cond_dir, "*", "log.json")))]
        cells = []
        for step, offset in ((1, 0), (2, 0), (2, 1)):
            vals = [mean_abs_accuracy_change(l["oracle_calls"][offset::step], l["test_accuracy"][offset::step],
                                             n_train, budget) for l in logs]
            m, se, _ = mean_se(vals)
            cells.append(f"{100 * m:.2f} ± {100 * se:.2f}")
        lines.append(f"| {name} | {bs} | " + " | ".join(cells) + " |")
    return lines


def grad_norm_trend_table(outputs_dir: str) -> list:
    r"""
    概要: ex002・ex004 の全ての手法・条件で，$ \|\nabla f({\mathbf z}_{s})\| $（`full_grad_norm_sq` の平方根）の推移の要点
        （最初，中間，最後の外側ループ）を示す（5 seed の平均）．
    引数: outputs_dir (str)．
    戻り値: lines (list of str)．
    """
    lines = ["| 実験 | 手法 | 条件 | seed 数 | s = 1 | 中間 | 最後 | 最後の最小 | NaN になった seed（NaN の外側ループ） |",
             "|---|---|---|---:|---:|---:|---:|---:|---|"]
    for exp, label in GRAD_NORM_EXPERIMENTS:
        for cond_dir in sorted(glob.glob(os.path.join(outputs_dir, exp, "*", "*"))):
            if not os.path.isdir(cond_dir):
                continue
            pairs = [(p, json.load(open(p))) for p in sorted(glob.glob(os.path.join(cond_dir, "*", "log.json")))]
            pairs = [(p, l) for p, l in pairs if l.get("full_grad_norm_sq")]
            logs = [l for _, l in pairs]
            if not logs:
                continue
            length = min(len(l["full_grad_norm_sq"]) for l in logs)
            g = np.sqrt(np.array([np.asarray(l["full_grad_norm_sq"][:length], dtype=np.float64) for l in logs]))
            mean = np.nanmean(g, axis=0)
            mid = length // 2
            method, cond = cond_dir.split(os.sep)[-2:]
            nan_seeds = "，".join(
                f"{os.path.basename(os.path.dirname(p))}（s = {next(i for i, v in enumerate(l['full_grad_norm_sq']) if v != v)}）"
                for p, l in pairs if any(v != v for v in l["full_grad_norm_sq"]))
            lines.append(f"| {label} | {method} | {cond} | {len(logs)} | {mean[min(1, length - 1)]:.3e} | "
                         f"{mean[mid]:.3e}（s = {mid}） | {mean[-1]:.3e}（s = {length - 1}） | {np.nanmin(g[:, -1]):.3e} | "
                         f"{nan_seeds or '—'} |")
    lines += ["", "平均は NaN を除いて求めた．seed のログの長さが異なる場合（NaN で学習が止まった場合），最も短いログの長さまでを使った．"]
    return lines


# ---------------------------------------------------------------- 実験B（ex019）

# (対象, 手法, 開始点, ミニバッチ, 外側ループ, 参考の SVRG の対象, 予算)
COLLAPSE_TARGETS = [("B1", "NFG_SVRG", "last_iterate", 128, 48, "B1_reference", 90.0),
                    ("B2", "NFG_SVRG", "snapshot", 32, 12, "B2_reference", 20.0)]
COLLAPSE_REFERENCES = {"B1_reference": ("SVRG", "last_iterate", 128, 48), "B2_reference": ("SVRG", "snapshot", 32, 12)}
COLLAPSE_N_TRAIN = 50000


def collapse_condition(method: str, start: str, bs: int, epochs: int) -> str:
    r"""
    概要: ex019 の条件のディレクトリ名を返す．
    引数: method (str)．start (str)．bs (int)．epochs (int)．
    戻り値: path (str)．`{手法}/inner_{開始点}_lr0.001_bs{bs}_lambda0.0005_epochs{epochs}`．
    """
    return os.path.join(method, f"inner_{start}_lr0.001_bs{bs}_lambda0.0005_epochs{epochs}")


def load_collapse_logs(root: str, method: str, start: str, bs: int, epochs: int) -> dict:
    r"""
    概要: ex019 の1つの条件の全ての seed の `log.json` を読み込む．
    引数: root (str)．method, start, bs, epochs：`collapse_condition` を参照．
    戻り値: logs (dict)．seed → log．
    """
    out = {}
    for path in sorted(glob.glob(os.path.join(root, collapse_condition(method, start, bs, epochs), "*", "log.json"))):
        with open(path) as f:
            out[int(os.path.basename(os.path.dirname(path)))] = json.load(f)
    return out


def collapse_rows(nfg: dict, ref: dict) -> list:
    r"""
    概要: 外側ループごと・seed ごとの勾配のノルム，近似誤差，相対誤差，損失，精度，SVRG との比，最多クラスの割合をまとめる．
    引数: nfg (dict)．seed → NFG-SVRG のログ．ref (dict)．seed → 同じ条件の SVRG のログ．
    戻り値: rows (list of dict)．
    """
    rows = []
    for seed, log in sorted(nfg.items()):
        for s in range(len(log["epoch"])):
            full = log["full_grad_norm_sq"][s]
            ref_full = ref[seed]["full_grad_norm_sq"][s] if seed in ref and s < len(ref[seed]["full_grad_norm_sq"]) else float("nan")
            hist = log["test_pred_hist"][s]
            rows.append({
                "seed": seed, "s": s, "grad_n": log["oracle_calls"][s] / COLLAPSE_N_TRAIN,
                "avg_grad_norm": math.sqrt(log["avg_grad_norm_sq"][s]), "full_grad_norm": math.sqrt(full),
                "approx_error": log["approx_error"][s],
                "rel_approx_error": log["approx_error"][s] / full if full > 0 else float("nan"),
                "train_loss": log["train_loss"][s], "train_accuracy": log["train_accuracy"][s],
                "test_accuracy": log["test_accuracy"][s],
                "inner_stoch_grad_norm": math.sqrt(log["inner_stoch_grad_norm_sq_mean"][s])
                if np.isfinite(log["inner_stoch_grad_norm_sq_mean"][s]) else float("nan"),
                "inner_corrected_grad_norm": math.sqrt(log["inner_corrected_grad_norm_sq_mean"][s])
                if np.isfinite(log["inner_corrected_grad_norm_sq_mean"][s]) else float("nan"),
                "param_norm": math.sqrt(log["param_norm_sq"][s]),
                "svrg_full_grad_norm": math.sqrt(ref_full) if np.isfinite(ref_full) else float("nan"),
                "ratio_to_svrg": math.sqrt(full / ref_full) if np.isfinite(ref_full) and ref_full > 0 else float("nan"),
                "top_class_fraction": max(hist) / sum(hist), "top_class": int(np.argmax(hist)),
            })
    return rows


def write_collapse_csv(rows: list, path: str) -> None:
    r"""
    概要: 実験B の外側ループごとの値を CSV に保存する．
    引数: rows (list of dict)．path (str)．
    戻り値: なし
    """
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def collapse_table(rows: list, every: int) -> list:
    r"""
    概要: 実験B の外側ループごとの値を，`every` 外側ループおきと最後の外側ループについて seed ごとに示す．
    引数: rows (list of dict)．every (int)．
    戻り値: lines (list of str)．
    """
    lines = ["| seed | s | ‖ḡ_s‖ | ‖∇f(z_s)‖ | 近似誤差 | 近似誤差/‖∇f(z_s)‖² | 学習損失 | 学習精度 | テスト精度 | "
             "‖∇f(z_s)‖/SVRG | 最多クラスの割合（クラス） | 内側の ‖∇f_B‖ | 内側の ‖v‖ | ‖z_s‖ |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    last = {}
    for r in rows:
        last[r["seed"]] = r["s"]
    for r in rows:
        if r["s"] % every and r["s"] != last[r["seed"]]:
            continue
        lines.append(f"| {r['seed']} | {r['s']} | {r['avg_grad_norm']:.3e} | {r['full_grad_norm']:.3e} | {r['approx_error']:.3e} | "
                     f"{r['rel_approx_error']:.3e} | {r['train_loss']:.4f} | {r['train_accuracy']:.4f} | {r['test_accuracy']:.4f} | "
                     f"{r['ratio_to_svrg']:.3e} | {r['top_class_fraction']:.3f}（{r['top_class']}） | "
                     f"{r['inner_stoch_grad_norm']:.3e} | {r['inner_corrected_grad_norm']:.3e} | {r['param_norm']:.3e} |")
    return lines


def table_viii_source(log_dir: str, budget: float) -> list:
    r"""
    概要: 表VIII の近似誤差（予算の後半 $ 45 < \#\mathrm{grad}/N \le 90 $ の中央値の5 seed の平均，論文の
        `make_report091_e2.row_values` と同じ）が，どの seed のどの値から来ているかを示す．
    引数: log_dir (str)．条件のディレクトリ．budget (float)．
    戻り値: lines (list of str)．
    """
    lines = ["| seed | 後半の中央値 | 後半の最後の値 | 後半の点の数 |", "|---:|---:|---:|---:|"]
    values = []
    for path in sorted(glob.glob(os.path.join(log_dir, "*", "log.json"))):
        with open(path) as f:
            log = json.load(f)
        x = np.asarray(log["oracle_calls"], dtype=np.float64) / COLLAPSE_N_TRAIN
        e = np.asarray(log["approx_error"], dtype=np.float64)
        mask = (x > budget / 2) & (x <= budget + 1e-9)
        values.append(float(np.median(e[mask])))
        lines.append(f"| {os.path.basename(os.path.dirname(path))} | {values[-1]:.3e} | {e[mask][-1]:.3e} | {int(mask.sum())} |")
    m, se, _ = mean_se(values)
    lines += ["", f"5 seed の平均 ± 標準誤差：({m / 1e-3:.2f} ± {se / 1e-3:.2f})×10⁻³．"]
    return lines


def experiment_b_sections() -> list:
    r"""
    概要: 実験B の全ての節を作る（`outputs/ex019_e13_collapse_grad_norm/` が無ければ空）．外側ループごとの値は CSV にも保存する．
    引数: なし
    戻り値: lines (list of str)．
    """
    lines = ["## 実験B：学習が崩れた NFG-SVRG の勾配のノルム（ex019）", ""]
    if not os.path.isdir(EX019_DIR):
        return lines + ["（まだ結果が無い）"]
    for name, method, start, bs, epochs, ref_name, budget in COLLAPSE_TARGETS:
        nfg = load_collapse_logs(EX019_DIR, method, start, bs, epochs)
        ref = load_collapse_logs(EX019_DIR, *COLLAPSE_REFERENCES[ref_name])
        if not nfg:
            continue
        rows = collapse_rows(nfg, ref)
        csv_path = os.path.join(EX019_DIR, f"{name}_per_outer_loop.csv")
        write_collapse_csv(rows, csv_path)
        label = {"B1": "B1：NFG-SVRG（random，continue），ミニバッチ128，48外側ループ",
                 "B2": "B2：NFG-SVRG（random，reset），ミニバッチ32，12外側ループ"}[name]
        lines += [f"### {label}", "",
                  f"全ての外側ループの値は `{os.path.relpath(csv_path, REVIEW_ROOT)}` に保存した．"
                  f"「‖∇f(z_s)‖/SVRG」は同じ seed・同じ外側ループの SVRG（random，同じ開始点）の ‖∇f(z_s)‖ との比である．", ""]
        lines += collapse_table(rows, 6 if epochs > 12 else 1)
        lines += ["", "#### 同じ条件の SVRG（参考，最後の外側ループ）", "",
                  "| seed | s | ‖∇f(z_s)‖ | 学習損失 | 学習精度 | テスト精度 | 最多クラスの割合 |", "|---:|---:|---:|---:|---:|---:|---:|"]
        for seed, log in sorted(ref.items()):
            hist = log["test_pred_hist"][-1]
            lines.append(f"| {seed} | {len(log['epoch']) - 1} | {math.sqrt(log['full_grad_norm_sq'][-1]):.3e} | "
                         f"{log['train_loss'][-1]:.4f} | {log['train_accuracy'][-1]:.4f} | {log['test_accuracy'][-1]:.4f} | "
                         f"{max(hist) / sum(hist):.3f} |")
        if name == "B1":
            lines += ["", "#### 表VIII の近似誤差 2.88×10⁻³ の内訳", "",
                      "表VIII の値は，予算の後半（45 < #grad/N ≤ 90）の近似誤差の中央値を seed ごとに求め，5 seed で平均したものである．", "",
                      "ex002 の保存済みのログ（論文の集計が使う試行）：", ""]
            lines += table_viii_source(os.path.join(OUTPUTS_DIR, "ex002_e0_cifar10_alexnet_layernorm",
                                                    collapse_condition(method, start, bs, epochs)), budget)
            lines += ["", "ex019 の再実行：", ""]
            lines += table_viii_source(os.path.join(EX019_DIR, collapse_condition(method, start, bs, epochs)), budget)
        lines.append("")
    return lines


# ---------------------------------------------------------------- まとめ

def experiment_a_sections(constants_path: str) -> list:
    r"""
    概要: 実験A の全ての節（定数，表V〜VII，図1，本文の数値の新旧）の行を作り，図1 の値を CSV に保存する．
    引数: constants_path (str)．`constants.json` のパス．
    戻り値: lines (list of str)．
    """
    with open(constants_path) as f:
        constants = json.load(f)
    old = load_mushroom_runs(EX006_DIR, SEEDS)
    new = load_mushroom_runs(EX006_DIR, [0]) + load_mushroom_runs(EX018_DIR, [1, 2, 3, 4])
    n_new_ex018 = len(load_mushroom_runs(EX018_DIR, [1, 2, 3, 4]))
    csv_path = os.path.join(EX018_DIR, "figure1_rho298.4.csv")
    write_figure1_csv(figure1_rows(new), csv_path)
    lines = ["## 実験A：Mushroom の定数の seed ごとの推定（ex018）", "",
             f"旧：ex006（seed 0 の定数を全 seed に使用）の {len(old)} 試行．新：seed 0 は ex006 の既存の試行，seed 1〜4 は ex018 の "
             f"{n_new_ex018} 試行（計 {len(new)} 試行）．", "",
             "### 1. seed ごとの定数", ""] + constants_table(constants)
    lines += ["", "### 2. 表V：random reshuffling の r̂［×10⁻²］（5 seed の平均 ± 標準誤差）", "",
              "¶：s_end = 2 の seed を含む（その seed の r_c は Δ₂/Δ₁）．", ""] + table_v(old, new)
    lines += ["", "#### 個々の試行の r_c（新）", ""] + rc_check_table(new)
    lines += ["", "#### 個々の試行の r_c（旧，参考）", ""] + rc_check_table(old)
    lines += ["", "### 3. 表VI：random reshuffling で目的関数誤差が 10⁻¹² 以下になる #grad/N", ""] + table_vi(old, new)
    lines += ["", "### 4. 表VII：独立一様サンプリングの誤差の床［×10⁻⁴］（末尾20外側ループ）", "",
              "比は seed ごとに（近似誤差の床の中央値）/(σ_c²/K) を求めて5 seed で平均した値．旧の σ_c²/K は seed 0 の λ で求めた．", ""]
    lines += table_vii(old, new, constants)
    lines += ["", "### 5. 図1（ρ = 298.4）の値", "",
              f"全ての評価点（#grad/N ≤ {FIG1_X_MAX:g}）の平均と標準誤差を `{os.path.relpath(csv_path, REVIEW_ROOT)}` に保存した"
              "（論文の `make_report090_e1.make_final_figure` と同じ系列と量）．最後の点だけを示す．", ""] + figure1_lines(old, new)
    lines += ["", "### 6. 本文の数値の新旧", ""] + text_numbers(old, new, constants)
    lines += ["", "#### 表V・VI から導く本文の数値", ""] + derived_table(old, new)
    lines += ["", "#### 表の表示の桁で変わったセル", ""] + changed_cells(old, new)
    return lines


def write_summary(path: str, constants_path: str, legacy_outputs: str, part_b_lines=None) -> None:
    r"""
    概要: 全ての集計をまとめて Markdown に保存する．
    引数: path (str)．constants_path (str)．legacy_outputs (str)．part_b_lines (list of str または None)．実験B の節．
    戻り値: なし
    """
    lines = ["# E13 の集計結果（ex018・ex019）", ""]
    lines += experiment_a_sections(constants_path)
    lines += [""] + experiment_b_sections()
    lines += ["", "## 既存のログで済む集計（指示書7節）", "",
              "### 7.1 SGD の評価間隔を2にした精度の揺らぎ［百分率の点］（表X と同じ定義）", "",
              f"既存のログ：`{legacy_outputs}`（論文の表X の集計と同じ試行）．ImageWoof のミニバッチ128は ex0051 の SGD である．", ""]
    lines += sgd_fluctuation_table(legacy_outputs)
    lines += ["", "### 7.2 ex002・ex004 の ‖∇f(z_s)‖ の推移（5 seed の平均）", ""] + grad_norm_trend_table(OUTPUTS_DIR)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    r"""
    概要: コマンドライン引数を読み，集計を保存する．
    引数: なし
    戻り値: なし
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=SUMMARY_PATH)
    parser.add_argument("--constants", default=os.path.join(EX018_DIR, "constants.json"))
    parser.add_argument("--legacy-outputs", default=DEFAULT_LEGACY_OUTPUTS)
    args = parser.parse_args()
    write_summary(args.output, args.constants, os.path.abspath(args.legacy_outputs))


if __name__ == "__main__":
    main()
