# report_096：公開版の計算のプログラムを論文の作業時の集計に合わせて作り直す

指示：`.orders/order_096.md`．対象は公開版リポジトリ `/home/user/workspace/ASA-SVRG`（作業前のコミット 30f7bcf．commit はしていない）．元の集計は読み取りのみで，変更していない．

## 0. 要点

- 論文と回答書の数値を実際に求めた集計を特定し，公開版の計算をそれと同じ定義に直した．
  - 論文リポジトリの `programs/*.py`
  - 開発用リポジトリの `analysis_*.py`（特に E13 の集計 `analysis_e13.py`）
  - 論文リポジトリの報告書に書かれた確認の計算
- 表V〜XI の値は，作り直す前と全く同じだった．変わったのは表VII の題名だけで，論文に合わせて "Observed error floors" にした．
- 本文と回答書の数値は，元の定義で計算し直すと，report_095 で「一致しない」とした4項目のうち2項目が一致した．残る2項目は，論文の値の出どころが分かった．

| 項目 | report_095 | 元の定義で計算し直した値 | 元の定義と出どころ |
|---|---|---|---|
| 付録B.2：勾配のノルムの比（論文：約1/400〜1/700） | 1/324〜1/774 | **1/405〜1/717**（一致） | NFG-SVRG は記録の最後の評価点（ログの #grad/N = 24），SVRG はログの #grad/N がそれ以下の最後の評価点（22）（論文の報告書 206） |
| 4.4節：繰り返し測った時間の差（論文：10%以内） | 10.02% | **10%**（10.02%．一致） | 表XI の集計（`make_report095_time_table.py`）は，3回ずつ計測した24組の (最大−最小)/平均 の最大を整数に丸めて「10%」と書いていた |
| 回答書 B-2.2：reset と continue の差（論文：約30%） | 32% | 32% | 定義は \|reset − continue\|/reset の外側ループごとの最大（論文の報告書 145）．論文の 0.31 は，全 seed に seed 0 の定数を使っていた時のデータの値である．同じ定義で，今のデータでは 32% になる |
| 回答書 A-3.2：評価間隔2の SGD の揺らぎ（論文：0.19〜2.83） | 0.19〜2.86 | 0.19〜2.86 | E13 の集計（`sgd_fluctuation_table`）は，ImageWoof・ミニバッチ128 に以前の SGD の試行（ex0051）を使っていた．公開版は図3 の試行（ex016）を使うので 2.86 になる．ユーザーの判断で ex0051 の試行は加えず，脚注で説明する |

## 1. 元の集計の特定

| 公開版の計算 | 論文の数値を求めた集計 | 定義の比較 |
|---|---|---|
| 表V〜VII（`make_tables.py`，`mushroom_configs.py`） | E13 の集計 `analysis_e13.py`（`hat_r_seed`，`hat_r_cell`，`reach_grad_n`，`tail_stat`，`mean_se`）．論文の表は E13 の集計の値を写したもの（論文の報告書 188・193） | r_c の定義が違っていた．元は s_end ≥ 2 の最小二乗（s_end = 2 で Δ₂/Δ₁）で全 seed を平均し，1つでも s_end = 2 の seed があれば ¶ を付ける．公開版は s_end ≥ 3 だけを平均し，全 seed が2点のときだけ Δ₂/Δ₁ にしていた．今のデータでは表の値は同じだが，元の定義に揃えた |
| 表VIII〜XI | `make_report091_e2.py`，`make_report100_e6_e7.py`，`aggregate_existing_results.py`，`make_report095_time_table.py`，`make_report114_e11.py` | order_085 で元から移したもので，定義は同じ（確認のみ） |
| 本文の 4.1節の数値 | `analysis_e13.py` の `text_numbers`，`derived_numbers`，`rc_check_table`，`accuracy_coincidence`，`final_accuracies` | 同じ定義で書き直し，項目を論文の本文の数値の全てに広げた（38項目．範囲，最小の手法，ρ = 0.8 の比較，到達の差，ρ = 0.5 の SVRG など） |
| SGD の床との比（論文：約5〜50倍） | `analysis_e13.text_numbers` | 元の定義（SGD の床の最小・最大を，5構成 × 3 ρ の床の最大・最小で割る）では 4.7〜61.1 になる．元の定義で中央値を使った値も 4.5〜59.8 であり，論文の「約5〜50倍」はこれを丸めたものである．ρ ごとに比べると 4.8〜50.6 になる．両方を示した |
| σ²/K（`mushroom_gradient_variance.py`） | ex018 の `constants.py`，`analyze_e1_gradient_variance.py` | 同じ方法．上の SGD の比（元の定義）の行を加えた |
| a9a の床（`a9a_uniform_floor.py`） | `analysis_e10.py`（中央値）を，論文の報告書 192・193 で算術平均に変更 | 同じ定義（変更なし） |
| 4.2節の崩れた NFG-SVRG の勾配のノルム | `analysis_e13.collapse_rows`（同じ seed，同じ外側ループの比） | 同じ（最後の外側ループで 1/97〜1/195．論文の報告書 185 の表と一致） |
| 4.3節の実時間の数値 | `make_report114.summarize_walltime`，`analysis_ex016.py` | 同じ（5シードの平均の曲線．1エポックの時間は増分の中央値） |
| 付録B.1 の停止と停滞 | 論文の報告書 174 の確認 | 停止を「最後の勾配のノルムの2乗が 10⁻¹² 未満」で判定するように直した（seed 0：7×10⁻²⁷，seed 4：3×10⁻¹⁸）．停滞は「#grad/N = 30 の精度から1ポイント以内の連続する区間」で，#grad/N = 8〜42 になった（論文：約76% で #grad/N ≈ 42 まで） |
| 付録B.2・B.3 の近似誤差の最大 | 論文の報告書 210 の確認 | seed ごとの最大の範囲を示すように直した（CIFAR-10 の reset は 8.1×10⁵〜2.5×10⁹．4つの seed が 10⁸〜10⁹） |

## 2. 変更したファイル（公開版）

| ファイル | 変更 |
|---|---|
| `paper/mushroom_configs.py` | E13 の集計の関数をそのまま移した（`load_runs`（SGD を含む全試行．横軸は `grad_per_n`），`select`，`mean_se`，`fmt_mse`，`s_end_of`，`hat_r_seed`，`reach_grad_n`，`tail_stat`，`hat_r_cell`，`reach_cell`，`FLOOR_CONFIGS`）．旧い `hat_r_lsq`，`tail_mean`，`tail_median`，`select_runs` は削除 |
| `paper/make_tables.py` | 表V〜VII を上の関数で作るようにした（行の定義を手法名と開始点で持つ）．表VII の題名を "Observed error floors" にした |
| `paper/text_values.py` | 4.1節を作り直した．付録B.2 の比，4.4節の計測の差，a9a の停止・停滞，B.2・B.3 の近似誤差の最大を元の定義に直した．表X から導く 4.4節の揺らぎの範囲（2行）を加えた．脚注²（約30%），³（約5〜50倍）を加えた．docstring に各数値の元の集計を書いた |
| `paper/mushroom_gradient_variance.py` | SGD の床の比を元の定義でも出力するようにした |
| `paper/tables/*.md` | 作り直した |

`text_values.md` は65項目から74項目になった．論文の値と比べると，次のとおりである．

- 一致（丸めと書き方の違いを除く）：70項目．
- 元の定義で計算した値が論文の書き方とずれる項目：4項目．
  - 約30%（32%）
  - 約5〜50倍（4.7〜61.1．ρ ごとでは 4.8〜50.6）
  - 2.83（2.86）
  - 付録B.2 の近似誤差の最大 10⁸〜10⁹：reset は1つの seed が 8.1×10⁵，continue は1つの seed が 8.8×10⁴ で，この範囲に入らない．
- 4つとも，脚注か本報告で説明した．

## 3. 検証

- 表V〜XI：作り直す前の `tables.md` と，表VII の題名を除いて全く同じ．
- テスト：`.venv_pytorch` で `9 passed`．
- 図：描画のプログラムは変更していない．

## 4. 備考

- 開発用リポジトリの `build_public_repo.py` には，ex0051 の ImageWoof・ミニバッチ128 の SGD を「論文で使っていない別の実行」と書いたコメントがある．実際には回答書 A-3.2 の 2.83 に使われている．除外する扱いはユーザーの判断で変えない．
- 公開版のコメントには，論文の作業時の集計のファイル名（`analysis_e13.py` など）を出どころとして書いた（以前からの書き方と同じ）．報告書の番号は書いていない．

## 5. 作り直しのコマンド（公開版の直下）

```bash
python paper/make_tables.py
python paper/text_values.py
python -I paper/mushroom_gradient_variance.py experiments/mushroom/rho_sampling results/mushroom paper/tables/mushroom_gradient_variance.md
python -m pytest -q tests
```
