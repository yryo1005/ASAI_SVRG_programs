# `.orders/order_087.md`

## 1. ユーザーからの指示（原文）

> @実験指示E13.md
> この実験を実施してください

指示書：`実験指示E13.md`（E13：Mushroom の定数の seed ごとの推定（ex018）と，学習が崩れた試行の勾配ノルムの記録（ex019））．

## 2. 指示の解釈

- 実験A（ex018）を優先する．指示書9節のとおり，実験A の結果を 2026年12月6日までに届けることを目標とし，実験B（ex019）はその後に行う．
- 実験A：ex006 の `data.py`，`model.py`，`train.py` を `programs_review/programs/ex018_e13_mushroom_per_seed_constants/` に複製する．`build_hyperparameters(rhos, seed)` が seed ごとの学習用データから $ L_c $，$ \lambda_c $，$ \eta_c $ を求めるように変え，学習ループは変更しない．
  - ディレクトリ名は `{構成}_{サンプリング}_rho{ρ}_K7311_epochs100/{seed}` とする（η，λ を外す）．
  - seed 0 は ex006 と同じ結果になるため，本実行は seed 1〜4 とし，seed 0 は一致の確認と集計（既存の ex006 の結果）に使う．
  - $ \sigma_c^{2}/K $ と $ f({\mathbf w}_c^{*}) $ を seed ごとに求める．
- 実験B：`programs_review/programs/ex019_e13_collapse_grad_norm/` に，`common/vr_image_training.py` の学習ループに記録のフックを加えたプログラムを作る．対象は ex002 の NFG-SVRG（random，continue，ミニバッチ128），ex004 の NFG-SVRG（random，reset，ミニバッチ32）と，同じ条件の SVRG である．軌跡を変えないことを本実行の前にビット単位で確かめる．
- 本実行の前の確認（5節）の結果は，各実験のディレクトリの `consistency.md` にまとめる．確認の出力は `outputs/_verify/ex018/`，`outputs/_verify/ex019/`（Git 管理外）．
- 集計は `programs_review/programs/analysis_e13.py` で `outputs/e13_summary.md` を作る（図は作らない）．既存のログで済む集計（7節）も含める．
- テストは `programs_review/tests/test_e13_programs.py`．
- 番号は本PCの次の空き番号 `order_087`／`report_087`，実験の通し番号は指示書の指定どおり ex018，ex019．既存のプログラムと結果は変更しない．git の commit・push は行わない．公開版リポジトリ `../ASA-SVRG` には反映しない（指示が無いため）．
