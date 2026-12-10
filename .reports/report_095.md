# report_095：最終版の論文と回答書の実験結果を公開版リポジトリで網羅する

指示：`.orders/order_095.md`．対象は公開版リポジトリ `/home/user/workspace/ASA-SVRG`（作業前のコミット bb342ae．commit はしていない）．照合した資料は `ASA-SVRG_revised_marked.pdf`（論文の最終版，30ページ）と `reply_to_reviewers.pdf`（回答書，38ページ）である．

## 0. 要点

- 論文の全ての図（図1〜3，図B-1〜B-6）と全ての表（表V〜XI）は，公開版の `results/` から作り直せる．図は論文の図とピクセル単位で一致し，表の値も全て一致した．作業前に一致していなかったのは図1と表V〜VII（Mushroom）であり，今回直した．
- 本文と回答書にある実験の数値のうち，表に無いもの（65項目）を計算する `paper/text_values.py` を新しく作った．計算した値を論文の丸めた値と並べて `paper/tables/text_values.md` に保存する．61項目は一致した．一致しない4項目は5節にまとめた（いずれも結論は変わらない）．
- Mushroom の結果を最終版の計算に差し替えた．seed 0 は ex006，seed 1〜4 は ex018（E13：seed ごとに $ L $，$ \lambda $，$ \eta $ を求める）の試行である．$ \eta $ が seed ごとに違うため，保存先の条件名から $ \eta $ を除いた（`random_reshuffle_rho298.4` など）．
- 公開版の `train.py` も seed ごとに定数を求める形に直した．seed 1 と seed 3 を再実行し，保存済みの結果と完全に一致した（atol = 0）．
- テストは `9 passed` である（`.venv_pytorch`）．

## 1. 作業前の照合結果

| 対象 | 作業前の状態 |
|---|---|
| 図2，図3，図B-1〜B-6 | 論文の図とピクセル単位で一致 |
| 表VIII〜XI | 全ての値が一致 |
| 図1，表V〜VII（Mushroom） | 不一致．最終版は seed ごとに定数を求めた結果（ex018）と，表VII の床に算術平均を使う．公開版は seed 0 の定数を全 seed に使った ex006 と中央値のままだった |
| 4.1節の $ \sigma^{2}/K $ と床の比，付録B.1 の a9a の床 | 集計はあったが，中央値と seed 0 の定数による古い値だった |
| 本文と回答書の，表に無い数値 | 計算するスクリプトが無かった |

## 2. 変更内容

### 2.1 開発用リポジトリ

`programs_review/programs/build_public_repo.py`（公開版の `results/` を組み立てるスクリプト）だけを変更した．

- `EXPERIMENTS` に ex018 を加えた（公開版での場所は `mushroom/rho_sampling`）．
- `EXCLUDED_RUNS` に「ex006 の seed 1〜4 を除く」規則を加えた．ex018 の seed 0 は ex006 と同じ計算なので，ex006 の seed 0 を使う．
- Mushroom の条件名を `f"{sampling}_rho{target_rho}"` にした．

再生成の結果は959試行で，作業前と同じ数である．Mushroom は550試行（ex006 の seed 0 が110，ex018 が440）．`--code` は使っていない．実験のプログラムと出力，既存のテストは変更していない．

### 2.2 公開版リポジトリ

| ファイル | 変更 |
|---|---|
| `results/mushroom/` | 作り直した．条件は `random_reshuffle_rho{0.5,…,298.4}` と `uniform_with_replacement_rho{0.5,1.0,298.4}` |
| `experiments/common/result_layout.py` | `mushroom_condition(sampling, target_rho)` から $ \eta $ を除いた |
| `experiments/mushroom/rho_sampling/train.py` | `compute_seed_constants(seed)` を加えた．$ L_{0} = \frac14\max\|\tilde{\mathbf x}\|^{2} $，$ \lambda = 0.03L_{0} $，$ L = L_{0}+\lambda $ から $ \eta $ を seed ごとに求める．`config.json` に `L0` と `"constants": "per_seed"` を記録する |
| `paper/mushroom_configs.py` | `tail_mean`（最後の20外側ループの算術平均）を加えた |
| `paper/make_tables.py` | 表V の $ \eta $ の行を5 seed の平均（mean η）にした．表VII を算術平均にし，SVRG の行を除いた（論文と同じ） |
| `paper/figures/fig1_mushroom_rho298p4.{pdf,png}` | 作り直した（matplotlib 3.11.2） |
| `paper/mushroom_gradient_variance.py` | seed ごとの $ \lambda $，算術平均の床，平均勾配の5構成×3つの $ \rho $ に直した |
| `paper/a9a_uniform_floor.py` | 中央値を算術平均に直した |
| `paper/text_values.py`（新規） | 本文と回答書の数値を計算し，`paper/tables/text_values.md` に保存する（英語） |
| `tests/test_reproduction.py` | `text_values.md` を作り直すテストを加えた．Mushroom の再実行のテストに seed 1 を加え，`config.json` の η，λ，L，f* も確かめる |
| `README.md`，`README_ja.md` | 保存先の規則，論文との対応表（本文と回答書の数値の行），作り直しのコマンド，再実行の例，テストの説明を更新した．Mushroom の seed 0 と seed 1〜4 の `experiment` の記録が異なることも書いた |

## 3. 検証

| 項目 | 結果 |
|---|---|
| 図1 | 論文の図（`ASAI_SVRG_Paper/papers/ASAI_SVRG_v6/figures/`）と，`pdftoppm -r 150` でピクセルの差0 |
| 他の8つの図 | 再描画しても描画は変わらない（PDF のメタデータだけが変わるため，元に戻した） |
| 表V〜XI | `tables.md` の全ての値が論文と一致 |
| Mushroom の定数 | $ L = 31.44 $〜$ 32.89 $，$ \lambda = 0.916 $〜$ 0.958 $，$ \eta(\rho=298.4) = 1.003 $〜$ 1.050\times10^{-2} $ は論文と一致 |
| $ \sigma^{2}/K $ | $ 4.13\times10^{-4} $，床の比 1.07〜1.18 は論文と一致 |
| a9a の床 | NFG-SVRG $ 7.06\times10^{-5} $，ASA-SVRG $ 5.92\times10^{-5} $ は論文と一致 |
| 公開版 `train.py` の再実行 | seed 1 と seed 3（20試行，220項目の比較）が保存済みの結果と atol = 0 で一致．`config.json` の η，λ，L，f*，ρ も一致 |
| テスト | `.venv_pytorch` で `9 passed` |

図は matplotlib のバージョンで描画が変わる．`.venv_pytorch` の matplotlib は 3.9.2 であり，論文とピクセル単位で一致させるには 3.11.2 が必要である（README に記載済み）．

## 4. 対象外としたもの

- E12（ex017）：最終版の論文と回答書に使われていないため，加えていない．
- ex019（学習が崩れた試行の勾配のノルムの再実行）：保存済みのログの `full_grad_norm_sq` とビット単位で一致したため，プログラムは加えず，保存済みのログから値を求めた．

## 5. 論文の値と一致しない項目

論文と回答書は変更していない．いずれも結論は変わらないが，最終確認のときに直すかどうかの判断が要る．

| 箇所 | 論文 | `results/` から計算した値 | 原因 |
|---|---|---|---|
| 付録B.2，CIFAR-10・ミニバッチ32：予算の終わりの $ \|\nabla f(\mathbf z_{s})\| $ の比 NFG-SVRG / SVRG | 約 1/400〜1/700 | seed ごとに 1/324〜1/774（seed の平均の比は 1/642） | 論文の値をどう計算したかは特定できなかった．範囲の下端が 1/324 である |
| 4.4節：繰り返し測った時間の差（最大−最小）の平均に対する比 | 10%以内 | 最大 10.02%（CIFAR-10，ミニバッチ128，NFG-SVRG） | 丸めの差．「約10%以内」とすれば正しい |
| 4.4節・回答 A-3.2：評価間隔2の SGD の揺らぎ | 0.19〜2.83 | 0.19〜2.86 | ImageWoof・ミニバッチ128 の 2.83 は，以前の同じ設定の SGD の実行（ex0051）による．公開版は図3 に使った実行（ex016）を使うため 2.76 と 2.86 になる．表X の値（3.05 ± 0.17）は両者で同じ．`text_values.md` の脚注に記載した |
| 回答 B-2.2：同じ seed の reset と continue の目的関数の誤差の相対差の最大 | 約30%まで | 32% | 丸めの差 |

## 6. 未決事項

- GitHub のリポジトリ名と論文に書いた URL（github.com/yryo1005/ASA-SVRG）の整合．
- LICENSE．

## 7. 作り直しのコマンド（公開版の直下で実行）

```bash
# results/ の再生成（開発用リポジトリから）
python programs_review/programs/build_public_repo.py
# 表と本文の数値
python paper/make_tables.py
python paper/text_values.py
python -I paper/mushroom_gradient_variance.py experiments/mushroom/rho_sampling results/mushroom paper/tables/mushroom_gradient_variance.md
python paper/a9a_uniform_floor.py --output paper/tables/a9a_uniform_floor.md
# 図（matplotlib 3.11.2）
python paper/make_figures.py
# テスト
python -m pytest -q tests
```
