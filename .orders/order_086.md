# `.orders/order_086.md`

## 1. ユーザーからの指示（原文）

> 実験指示E12.md
> 新たな実験指示です
> これを実施してください
> ASA-SVRGのリポジトリには反映しなくて良いです

指示書：`実験指示E12.md`（E12：共通の軌跡でのスナップショットによる近似誤差の比較，ex017）．

## 2. 指示の解釈

- SVRG（random，reset）の軌跡を固定し，各外側ループの内側ループのパラメータ列から3つのスナップショット（random，final，average）を作って，同じ平均勾配 $ \bar{\mathbf g} $ に対する近似誤差 $ E({\mathbf z}) = \|\bar{\mathbf g} - \nabla f({\mathbf z})\|^{2} $ を比べる．
- 実験A（Mushroom，ex006 と同じ条件．ρ = 0.5，1.0，298.4 × random reshuffling・一様サンプリング × 5シード，100外側ループ）と実験B（CIFAR-10，ex007 と同じ条件．ミニバッチ128，5シード，外側ループ数は ex007 の SVRG と同じ）を行う．
- 第2段階（3.3節：NFG-SVRG，ASA-SVRG，SVRG continue の軌跡）は，指示書のとおり実験A・B の結果を見てから行うものとし，本指示では行わない（報告で結果と判断の材料を示す）．
- プログラムは `programs_review/programs/ex017_e12_snapshot_error_fixed_trajectory/`（`mushroom/`，`cifar10/`）に作る．評価のフック `SnapshotCandidateRecorder` を新設し，軌跡（学習の乱数，モデルのパラメータと状態）を変えないことを本実行の前にビット単位で確かめる．
- テストは `programs_review/tests/test_e12_programs.py`．集計は `programs_review/programs/analysis_e12.py` で `outputs/e12_summary.md` を作る（図は作らない）．
- 本実行の前の確認（5節）の結果は `outputs/ex017_e12_snapshot_error_fixed_trajectory/consistency.md`．
- 公開版リポジトリ `../ASA-SVRG` には反映しない．
- 番号は本PCの次の空き番号 `order_086`／`report_086`，実験の通し番号は指示書の指定どおり ex017．既存の結果は変更しない．git の commit・push は行わない．
