# `.orders/order_095.md`

## 1. ユーザーからの指示（原文）

> @ASA-SVRG_revised_marked.pdf @reply_to_reviewers.pdf 最終版の論文とその回答書です これらに掲載された実験結果が網羅できるように ../ASA-SVRG のリポジトリを修正してください

## 2. 指示の解釈

- 対象は公開版リポジトリ `../ASA-SVRG`（コミット bb342ae）である．最終版の論文（`ASA-SVRG_revised_marked.pdf`，30ページ）と回答書（`reply_to_reviewers.pdf`，38ページ）に載っている全ての実験結果（図，表，本文と回答書の数値）が，`results/` のログと `paper/` のスクリプトから再現できる状態にする．
- 論文と公開版を照合した結果，次の差があった．
  - 図2，図3，図B-1〜B-6 は論文の図とピクセル単位で一致し，表VIII〜XI の値も一致した．
  - 図1 と表V〜VII（Mushroom）は一致しない．最終版は seed ごとに学習用データから $ L $，$ \lambda $，$ \eta $ を求めた結果（E13 の ex018．seed 0 は ex006 と同じ計算）と，表VII の床の算術平均を用いているが，公開版は seed 0 の定数を全 seed に使った ex006 と中央値のままである．
  - 付録B.1 の a9a の床（算術平均．$ 7.06\times10^{-5} $，$ 5.92\times10^{-5} $）と，4.1節の $ \sigma^{2}/K = 4.13\times10^{-4} $ と床の比 1.07〜1.18 を再現するスクリプトが公開版に無い（既存の2つの集計は中央値と seed 0 の定数による）．
  - 本文と回答書の数値のうち，表に無いもの（正解数の一致 492/505・345/505，崩れた NFG-SVRG の勾配のノルムの比，表VII の reset と continue の差，SGD の評価間隔2の揺らぎ，1勾配あたりの時間の比，図3 の実時間の値など）を計算するスクリプトが無い．
- 修正の内容：
  - Mushroom の結果を，seed 0 は ex006，seed 1〜4 は ex018 の試行に差し替える（`build_public_repo.py` で並べ替え．`--code` は使わない）．$ \eta $ が seed ごとに異なるため，保存先の条件名から $ \eta $ を除き `{サンプリング方式}_rho{ρ}` とする（`result_layout.py`，README）．
  - 公開版の `experiments/mushroom/rho_sampling/train.py` を，seed ごとに定数を求める形（ex018 と同じ）に直接編集する．学習の計算は変えない．
  - `paper/` の表V（$ \eta $ の行を5 seed の平均にする），表VII（算術平均），$ \sigma^{2}/K $ の集計，a9a の床の集計を最終版に合わせる．図1 を作り直し，論文の図とピクセル単位で比べる．
  - 本文と回答書の表以外の数値を計算する `paper/text_values.py` を新しく作り，`paper/tables/text_values.md` に保存する．論文の値と一致しないものは報告する（論文は変更しない）．
  - テスト（`tests/test_reproduction.py`）と README（英語・日本語）を更新する．
- 開発用リポジトリでは `programs_review/programs/build_public_repo.py`（公開版を組み立てるスクリプト）だけを変更する．実験のプログラムと出力は変更しない．E12（ex017）は最終版に使われていないため対象外とする．ex019（勾配のノルムの再実行）は保存済みのログの `full_grad_norm_sq` とビット単位で一致したため，プログラムは加えず，保存済みのログから値を求める．
- 公開版のコメントは日本語，README は英語（README_ja は日本語）とし，計算機の機種や複数の PC を示す記述は書かない．git の commit・push は行わない．
