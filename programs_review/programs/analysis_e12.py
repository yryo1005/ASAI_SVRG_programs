"""
E12（`実験指示E12.md` 6節，ex017）の集計．`outputs/e12_summary.md` を作る（図は作らない）．

軌跡を SVRG（random，reset）に固定し，各外側ループ $ s $ の内側ループから作ったスナップショットの候補
（random，final，average）の近似誤差 $ E({\\mathbf z}) = \\|\\bar{\\mathbf g} - \\nabla f({\\mathbf z})\\|^{2} $ を比べる．

- random は，Mushroom では評価の乱数で選んだ1点（`random`）と，全ての $ k $ での平均（期待値，`approx_error_random_expected`），
  CIFAR-10 では SVRG が実際に選んだ点（`random_actual`）と評価の乱数で選んだ4点（`random1`〜`random4`）の計5点である．
  比と順位の「random（1点）」は，Mushroom では `random`，CIFAR-10 では `random_actual` とする．
- 各値は，シードごとに外側ループの区間（序盤 $ 1 \\le s \\le 10 $，それ以降 $ s > 10 $）で中央値をとり，5シードの平均 ± 標準誤差
  （`ddof=1`）を示す．比は外側ループごとに求め，全シード・全外側ループにわたる中央値と範囲（最小〜最大）を示す．
- 外側ループ0（学習の前）は内側ループが無いので除く．値が NaN の外側ループは除く．

使い方（`programs_review/programs` から）:
    python analysis_e12.py
"""

import argparse
import glob
import json
import os
import platform
import subprocess

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(os.path.dirname(_THIS_DIR), "outputs")
EXPERIMENT_DIR = os.path.join(OUTPUTS_DIR, "ex017_e12_snapshot_error_fixed_trajectory")
SUMMARY_PATH = os.path.join(OUTPUTS_DIR, "e12_summary.md")
EARLY_LAST = 10
MUSHROOM_RANDOM = "random"
CIFAR_RANDOM = "random_actual"
CIFAR_RANDOMS = ("random_actual", "random1", "random2", "random3", "random4")
PRE_FLOOR_THRESHOLD = 1e-20


def load_runs(dataset: str, root: str = EXPERIMENT_DIR) -> list:
    """
    概要: 1つの実験（mushroom または cifar10）の全試行を読み込む．
    引数: dataset (str)．"mushroom" または "cifar10"．root (str)．ex017 の出力ディレクトリ．
    戻り値: runs (list of dict)．各要素は `config`，`log`，`condition`（条件の表示名），`seed` を持つ．
    """
    runs = []
    for path in sorted(glob.glob(os.path.join(root, dataset, "*", "*", "*", "log.json"))):
        run_dir = os.path.dirname(path)
        with open(path) as f:
            log = json.load(f)
        with open(os.path.join(run_dir, "config.json")) as f:
            config = json.load(f)
        if dataset == "mushroom":
            condition = f"ρ = {config['target_rho']:g}，{config['sampling']}"
        else:
            condition = f"ミニバッチ {config['batch_size']}，{config['sampling']}"
        runs.append({"config": config, "log": log, "condition": condition, "seed": int(config["seed"])})
    return runs


def series(run: dict, key: str) -> np.ndarray:
    """
    概要: ログの項目を外側ループ1以降の float の配列にする（None は NaN）．
    引数: run (dict)．key (str)．
    戻り値: values (numpy.ndarray)，形状 (S,)．
    """
    return np.array([np.nan if v is None else v for v in run["log"][key][1:]], dtype=np.float64)


def interval_mask(n: int, interval: str) -> np.ndarray:
    """
    概要: 外側ループ1〜n のうち，区間（"early"：$ s \\le 10 $，"late"：$ s > 10 $，"all"）に入るものを示す．
    引数: n (int)．interval (str)．
    戻り値: mask (numpy.ndarray of bool)，形状 (n,)．
    """
    s = np.arange(1, n + 1)
    return {"early": s <= EARLY_LAST, "late": s > EARLY_LAST, "all": np.ones(n, dtype=bool)}[interval]


def seed_medians(runs: list, values_fn, interval: str) -> list:
    """
    概要: シードごとに，区間の中で値の中央値をとる．
    引数: runs (list of dict)．values_fn (callable)．run -> numpy.ndarray（外側ループ1以降）．interval (str)．
    戻り値: medians (list of float)．
    """
    out = []
    for run in runs:
        v = values_fn(run)
        v = v[interval_mask(v.size, interval)]
        v = v[np.isfinite(v)]
        out.append(float(np.median(v)) if v.size else float("nan"))
    return out


def mean_se(values) -> tuple:
    """
    概要: 平均と標準誤差（ddof=1）を返す（NaN は除く）．
    引数: values (iterable of float)．
    戻り値: (mean, se, n) の組．
    """
    arr = np.array([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan"), 0
    se = float(arr.std(ddof=1) / np.sqrt(arr.size)) if arr.size > 1 else float("nan")
    return float(arr.mean()), se, int(arr.size)


def fmt(values, sci: bool = True) -> str:
    """
    概要: 平均 ± 標準誤差の文字列にする．
    引数: values (iterable of float)．sci (bool)．指数表記にするか．
    戻り値: text (str)．
    """
    mean, se, n = mean_se(values)
    if n == 0:
        return "—"
    if sci:
        return f"{mean:.2e} ± {se:.1e}"
    return f"{mean:.4f} ± {se:.4f}"


def group(runs: list) -> dict:
    """
    概要: 条件ごとに試行をまとめる（シードの順）．
    引数: runs (list of dict)．
    戻り値: groups (dict)．{条件: [run, ...]}．
    """
    out = {}
    for run in sorted(runs, key=lambda r: (r["condition"], r["seed"])):
        out.setdefault(run["condition"], []).append(run)
    return out


def candidate_E(dataset: str) -> list:
    """
    概要: 近似誤差の表に載せる候補と，その値を返す関数の組を返す．
    引数: dataset (str)．
    戻り値: items (list of tuple)．(表示名, run -> numpy.ndarray)．
    """
    if dataset == "mushroom":
        return [("random（1点）", lambda r: series(r, "e12_E_random")),
                ("random（期待値）", lambda r: series(r, "e12_approx_error_random_expected")),
                ("random（SVRG が選んだ点）", lambda r: series(r, "e12_E_random_actual")),
                ("final", lambda r: series(r, "e12_E_final")),
                ("average", lambda r: series(r, "e12_E_average"))]
    return [("random（SVRG が選んだ点）", lambda r: series(r, "e12_E_random_actual")),
            ("random（5点の平均）", lambda r: np.mean([series(r, f"e12_E_{c}") for c in CIFAR_RANDOMS], axis=0)),
            ("final", lambda r: series(r, "e12_E_final")),
            ("average", lambda r: series(r, "e12_E_average"))]


def three(dataset: str, metric: str, run: dict) -> np.ndarray:
    """
    概要: 3つの候補（random（1点），final，average）の値を並べた配列を返す．
    引数: dataset (str)．metric (str)．"E" または "omega"．run (dict)．
    戻り値: values (numpy.ndarray)，形状 (S, 3)．
    """
    rand = MUSHROOM_RANDOM if dataset == "mushroom" else CIFAR_RANDOM
    return np.stack([series(run, f"e12_{metric}_{c}") for c in (rand, "final", "average")], axis=1)


def table_E(dataset: str, groups: dict) -> list:
    """
    概要: 1. 候補ごとの近似誤差の表（区間ごとの中央値の5シードの平均 ± 標準誤差）を作る．
    引数: dataset (str)．groups (dict)．
    戻り値: lines (list of str)．
    """
    items = candidate_E(dataset)
    lines = ["| 条件 | 区間 | " + " | ".join(name for name, _ in items) + " |", "|---|---|" + "---:|" * len(items)]
    for cond, runs in groups.items():
        for interval, label in (("early", "s ≤ 10"), ("late", "s > 10")):
            cells = [fmt(seed_medians(runs, fn, interval)) for _, fn in items]
            lines.append(f"| {cond} | {label} | " + " | ".join(cells) + " |")
    return lines


def ratio_stats(values: np.ndarray) -> str:
    """
    概要: 比の配列の中央値と範囲の文字列を返す（有限の値だけを使う）．
    引数: values (numpy.ndarray)．
    戻り値: text (str)．
    """
    v = values[np.isfinite(values)]
    if v.size == 0:
        return "—"
    return f"{np.median(v):.3g}（{v.min():.2g}〜{v.max():.2g}）"


def table_ratio(dataset: str, groups: dict) -> list:
    """
    概要: 2. 比 $ E({\\mathbf z}^{\\mathrm{avg}})/E({\\mathbf z}^{\\mathrm{fin}}) $，$ E({\\mathbf z}^{\\mathrm{avg}})/E({\\mathbf z}^{\\mathrm{rand}}) $ の表を作る．
    引数: dataset (str)．groups (dict)．
    戻り値: lines (list of str)．
    """
    lines = ["| 条件 | 区間 | E(avg)/E(final) | E(avg)/E(random，1点) |" +
             (" E(avg)/E(random，期待値) |" if dataset == "mushroom" else " E(avg)/E(random，5点の平均) |"),
             "|---|---|---:|---:|---:|"]
    for cond, runs in groups.items():
        for interval, label in (("early", "s ≤ 10"), ("late", "s > 10"), ("all", "全体")):
            r_fin, r_rand, r_exp = [], [], []
            for run in runs:
                E = three(dataset, "E", run)
                mask = interval_mask(E.shape[0], interval)
                with np.errstate(divide="ignore", invalid="ignore"):
                    r_rand.append((E[:, 2] / E[:, 0])[mask])
                    r_fin.append((E[:, 2] / E[:, 1])[mask])
                    ref = series(run, "e12_approx_error_random_expected") if dataset == "mushroom" else \
                        np.mean([series(run, f"e12_E_{c}") for c in CIFAR_RANDOMS], axis=0)
                    r_exp.append((E[:, 2] / ref)[mask])
            lines.append(f"| {cond} | {label} | {ratio_stats(np.concatenate(r_fin))} | {ratio_stats(np.concatenate(r_rand))} "
                         f"| {ratio_stats(np.concatenate(r_exp))} |")
    return lines


def pre_floor_mask(run: dict) -> np.ndarray:
    """
    概要: Mushroom で，解に収束しきる前（random（1点）と final の `snapshot_term` がともに `PRE_FLOOR_THRESHOLD` を超える）の
        外側ループを示す．収束した後は全ての候補の勾配が丸め誤差の大きさになり，E の大小は丸め誤差で決まるため除く．
    引数: run (dict)．
    戻り値: mask (numpy.ndarray of bool)，形状 (S,)．
    """
    a = series(run, f"e12_snapshot_term_{MUSHROOM_RANDOM}")
    b = series(run, "e12_snapshot_term_final")
    with np.errstate(invalid="ignore"):
        return (a > PRE_FLOOR_THRESHOLD) & (b > PRE_FLOOR_THRESHOLD)


def table_pre_floor(groups: dict) -> list:
    """
    概要: 2'. Mushroom で，解に収束しきる前の外側ループだけを使った比較（外側ループ数，比，average が最小の割合，
        ω の順と E の順の一致の割合）の表を作る．
    引数: groups (dict)．
    戻り値: lines (list of str)．
    """
    lines = ["| 条件 | 外側ループ数（シード0〜4） | E(avg)/E(final) | E(avg)/E(random，1点) | E(avg)/E(random，期待値) "
             "| average が最小（E） | ω の順と E の順が一致 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for cond, runs in groups.items():
        counts, r_fin, r_rand, r_exp, mins, sames = [], [], [], [], [], []
        for run in runs:
            mask = pre_floor_mask(run)
            E, W = three("mushroom", "E", run)[mask], three("mushroom", "omega", run)[mask]
            counts.append(str(int(mask.sum())))
            r_fin.append(E[:, 2] / E[:, 1])
            r_rand.append(E[:, 2] / E[:, 0])
            r_exp.append(E[:, 2] / series(run, "e12_approx_error_random_expected")[mask])
            mins.append(np.argmin(E, axis=1) == 2)
            sames.append(np.all(np.argsort(E, axis=1) == np.argsort(W, axis=1), axis=1))
        mins, sames = np.concatenate(mins), np.concatenate(sames)
        lines.append(f"| {cond} | {', '.join(counts)} | {ratio_stats(np.concatenate(r_fin))} | "
                     f"{ratio_stats(np.concatenate(r_rand))} | {ratio_stats(np.concatenate(r_exp))} | "
                     f"{mins.mean():.3f} | {sames.mean():.3f} |")
    return lines


def table_rank(dataset: str, groups: dict) -> list:
    """
    概要: 3. average が3つの候補（random（1点），final，average）で最小になった外側ループの割合と，
        5. 3つの候補の $ \\omega $ の順と $ E $ の順が一致した外側ループの割合を，シードごとと全体で示す．
    引数: dataset (str)．groups (dict)．
    戻り値: lines (list of str)．
    """
    lines = ["| 条件 | average が最小（E）：シード0〜4 | 全体 | ω の順と E の順が一致：シード0〜4 | 全体 | ω で average が最小 |",
             "|---|---|---:|---|---:|---:|"]
    for cond, runs in groups.items():
        min_seed, order_seed, tot_min, tot_order, tot_n, omega_min = [], [], 0, 0, 0, 0
        for run in runs:
            E, W = three(dataset, "E", run), three(dataset, "omega", run)
            ok = np.all(np.isfinite(E), axis=1) & np.all(np.isfinite(W), axis=1)
            E, W = E[ok], W[ok]
            is_min = np.argmin(E, axis=1) == 2
            same = np.all(np.argsort(E, axis=1) == np.argsort(W, axis=1), axis=1)
            min_seed.append(f"{is_min.mean():.2f}")
            order_seed.append(f"{same.mean():.2f}")
            tot_min, tot_order, tot_n = tot_min + is_min.sum(), tot_order + same.sum(), tot_n + len(E)
            omega_min += int((np.argmin(W, axis=1) == 2).sum())
        lines.append(f"| {cond} | {', '.join(min_seed)} | {tot_min / tot_n:.3f} | {', '.join(order_seed)} | "
                     f"{tot_order / tot_n:.3f} | {omega_min / tot_n:.3f} |")
    return lines


def table_decomposition(groups: dict) -> list:
    """
    概要: 4. 分解（Mushroom）：`noise_term` と候補ごとの `snapshot_term` の大きさ（区間ごとの中央値の5シードの平均）と，
        $ E $ に占める割合（外側ループごとの比の，全シードにわたる中央値）を示す．
    引数: groups (dict)．
    戻り値: lines (list of str)．
    """
    lines = ["| 条件 | 区間 | noise_term | snapshot_term（random） | snapshot_term（final） | snapshot_term（average） | "
             "noise / E(average) | snapshot / E(random) | snapshot / E(final) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for cond, runs in groups.items():
        for interval, label in (("early", "s ≤ 10"), ("late", "s > 10")):
            cells = [fmt(seed_medians(runs, lambda r: series(r, "e12_noise_term"), interval))]
            cells += [fmt(seed_medians(runs, lambda r, c=c: series(r, f"e12_snapshot_term_{c}"), interval))
                      for c in ("random", "final", "average")]
            for num, den in (("e12_noise_term", "e12_E_average"), ("e12_snapshot_term_random", "e12_E_random"),
                             ("e12_snapshot_term_final", "e12_E_final")):
                vals = []
                for run in runs:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        v = series(run, num) / series(run, den)
                    vals.append(v[interval_mask(v.size, interval)])
                v = np.concatenate(vals)
                v = v[np.isfinite(v)]
                cells.append(f"{np.median(v):.3g}" if v.size else "—")
            lines.append(f"| {cond} | {label} | " + " | ".join(cells) + " |")
    return lines


def table_performance(dataset: str, groups: dict) -> list:
    """
    概要: 6. 候補ごとの学習用データの損失（Mushroom は目的関数誤差）とテスト精度を，最後の外側ループで示す
        （5シードの平均 ± 標準誤差）．
    引数: dataset (str)．groups (dict)．
    戻り値: lines (list of str)．
    """
    cands = ("random", "random_actual", "final", "average") if dataset == "mushroom" else \
        ("random_actual", "random1", "final", "average")
    loss_key = "objective_gap" if dataset == "mushroom" else "train_loss"
    acc_key = "test_accuracy"
    head = "目的関数誤差" if dataset == "mushroom" else "学習損失"
    lines = ["| 条件 | 指標 | " + " | ".join(cands) + " |", "|---|---|" + "---:|" * len(cands)]
    for cond, runs in groups.items():
        for key, label, sci in ((loss_key, head, True), (acc_key, "テスト精度", False)):
            cells = []
            for c in cands:
                vals = []
                for run in runs:
                    v = series(run, f"e12_{key}_{c}")
                    v = v[np.isfinite(v)]
                    vals.append(v[-1] if v.size else float("nan"))
                cells.append(fmt(vals, sci=sci))
            lines.append(f"| {cond} | {label}（最後の外側ループ） | " + " | ".join(cells) + " |")
    return lines


def execution_lines(runs_by_dataset: dict, root: str, workers: dict, started: str) -> list:
    """
    概要: 7. 実行の記録（試行の数，打ち切り，所要時間，並列数，PC の構成）を作る．終了時刻は最後に書かれた `log.json` の時刻である．
    引数: runs_by_dataset (dict)．root (str)．workers (dict)．{実験: 並列数}．started (str)．本実行の開始時刻．
    戻り値: lines (list of str)．
    """
    import datetime
    lines = [f"- 本実行の開始：{started}（2つの実験を同時に実行した）．"]
    for dataset, runs in runs_by_dataset.items():
        terminated = sum(bool(r["config"].get("terminated")) for r in runs)
        epochs = sorted({len(r["log"]["epoch"]) - 1 for r in runs})
        mtimes = [os.path.getmtime(p) for p in glob.glob(os.path.join(root, dataset, "*", "*", "*", "log.json"))]
        end = datetime.datetime.fromtimestamp(max(mtimes)).strftime("%Y-%m-%d %H:%M") if mtimes else "—"
        lines.append(f"- {dataset}：{len(runs)} 試行，記録した外側ループ数 {epochs}，打ち切り {terminated}，並列数 {workers[dataset]}，"
                     f"最後の試行の終了 {end}．実行ログ `outputs/_run_logs/ex017_{dataset}.log`．")
    lines.append(f"- PC：{_cpu_name()}（{os.cpu_count()} 論理コア），メモリ {_mem_gb():.0f} GB，GPU {_gpu_name()}，{platform.platform()}．")
    return lines


def _cpu_name() -> str:
    """
    概要: CPU の名前を返す．
    引数: なし
    戻り値: name (str)．
    """
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _mem_gb() -> float:
    """
    概要: 物理メモリの量［GB］を返す．
    引数: なし
    戻り値: value (float)．
    """
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return float("nan")


def _gpu_name() -> str:
    """
    概要: GPU の名前を返す．
    引数: なし
    戻り値: name (str)．
    """
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "不明"


def write_summary(root: str, output: str, workers: dict, started: str) -> None:
    """
    概要: 全ての表をまとめて Markdown に保存する．
    引数: root (str)．output (str)．workers (dict)．started (str)．本実行の開始時刻．
    戻り値: なし
    """
    runs = {d: load_runs(d, root) for d in ("mushroom", "cifar10")}
    groups = {d: group(r) for d, r in runs.items()}
    lines = ["# E12 の集計結果（共通の軌跡でのスナップショットによる近似誤差の比較，ex017）", "",
             "軌跡は SVRG（random，reset）に固定した．各外側ループ $s$ の終わりに，同じ内側ループのパラメータ列から作った候補で "
             "$E(\\mathbf z) = \\|\\bar{\\mathbf g} - \\nabla f(\\mathbf z)\\|^2$ を求めた（$\\bar{\\mathbf g}$ は同じ点・同じミニバッチの確率的勾配の平均）．",
             "各値はシードごとに区間（序盤 $s \\le 10$，それ以降 $s > 10$）の中央値をとり，5シードの平均 ± 標準誤差（`ddof=1`）を示す．",
             "比は外側ループごとに求め，全シード・全外側ループにわたる中央値と範囲（最小〜最大）を示す．random（1点）は，"
             "Mushroom では評価の乱数で選んだ点，CIFAR-10 では SVRG が実際に選んだ点である．", ""]
    titles = {"mushroom": "実験A：Mushroom（ρ = 0.5，1.0，298.4 × random reshuffling・一様サンプリング，100外側ループ）",
              "cifar10": "実験B：CIFAR-10（AlexNet（LayerNorm），ミニバッチ128，48外側ループ）"}
    for d in ("mushroom", "cifar10"):
        if not groups[d]:
            continue
        lines += [f"## {titles[d]}", "", "### 1. 候補ごとの近似誤差 E", ""] + table_E(d, groups[d])
        lines += ["", "### 2. 比", ""] + table_ratio(d, groups[d])
        if d == "mushroom":
            lines += ["", "### 2'. 解に収束しきる前の外側ループだけでの比較", "",
                      f"Mushroom では10〜15外側ループほどで解に収束し，その後は全ての候補の E が丸め誤差の大きさ（約 1e-30）になる．"
                      f"そこで，random（1点）と final の snapshot_term がともに {PRE_FLOOR_THRESHOLD:g} を超える外側ループだけを使った．"
                      "比は全シードにわたる中央値と範囲，割合は全シードの合計である．", ""] + table_pre_floor(groups[d])
        lines += ["", "### 3・5. average が最小になった割合と，ω の順との一致", "",
                  "3つの候補（random（1点），final，average）について，外側ループごとに E の最小と，E の大小の順（3つの順位の全て）が "
                  "ω の大小の順と一致したかを数えた．", ""] + table_rank(d, groups[d])
        if d == "mushroom":
            lines += ["", "### 4. 分解（noise_term と snapshot_term）", "",
                      "$E = $ noise_term $+$ snapshot_term $+$ cross_term．noise_term $= \\|\\bar{\\mathbf g} - \\mathbf m\\|^2$（候補によらない），"
                      "snapshot_term $= \\|\\mathbf m - \\nabla f(\\mathbf z)\\|^2$，$\\mathbf m = \\frac{1}{K}\\sum_k \\nabla f(\\mathbf w^k)$．"
                      "割合は外側ループごとの比の，全シードにわたる中央値である．", ""] + table_decomposition(groups[d])
        lines += ["", "### 6. 候補の点そのものの性能（参考）", ""] + table_performance(d, groups[d]) + [""]
    lines += ["## 7. 実行の記録", ""] + execution_lines(runs, root, workers, started)
    with open(output, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    """
    概要: コマンドライン引数を読み，集計を保存する．
    引数: なし
    戻り値: なし
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=EXPERIMENT_DIR)
    parser.add_argument("--output", default=SUMMARY_PATH)
    parser.add_argument("--mushroom-workers", type=int, default=26)
    parser.add_argument("--cifar10-workers", type=int, default=5)
    parser.add_argument("--started", default="2026-12-02 14:15")
    args = parser.parse_args()
    write_summary(args.root, args.output, {"mushroom": args.mushroom_workers, "cifar10": args.cifar10_workers},
                  args.started)


if __name__ == "__main__":
    main()
