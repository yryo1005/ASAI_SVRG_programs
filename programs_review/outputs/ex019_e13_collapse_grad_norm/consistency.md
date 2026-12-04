# E13 実験B（ex019）の本実行の前の確認（`実験指示E13.md` 5節の3・4）

実施日：2026-12-04．結果：`outputs/_verify/ex019/`（Git 管理外）．実行ログ：`outputs/_run_logs/ex019_verify.log`．
PC：Intel Xeon w7-3565X，メモリ 125 GB，NVIDIA RTX PRO 6000 Blackwell Max-Q（約 96 GB），WSL2．torch 2.11.0+cu128．

```bash
cd programs_review/programs
python ex019_e13_collapse_grad_norm/train.py --targets B1 --seeds 0 --epochs 3 --workers 1 \
    --output-root ../outputs/_verify/ex019/single
python ex019_e13_collapse_grad_norm/train.py --targets B1_reference B2 B2_reference --seeds 0 --epochs 3 --workers 3 \
    --output-root ../outputs/_verify/ex019/seed0
```

## 1. 軌跡が変わらないこと

4つの対象の seed 0 を3外側ループ実行し，既存の試行（ex002，ex004）の保存済みのログの先頭4点（外側ループ0〜3）と比べた．
既存の試行は全て本PC（同じ GPU，同じ torch）で計算したものである．

| 対象 | 既存の試行 | `oracle_calls` | `train_loss` | `test_accuracy` | `test_correct` | `approx_error` | `full_grad_norm_sq` | `approx_cos` |
|---|---|---|---|---|---|---|---|---|
| B1：NFG-SVRG（random，continue），ミニバッチ128 | ex002 `NFG_SVRG/inner_last_iterate_…_epochs48` | 一致 | 一致 | 一致 | 一致 | 一致 | 一致 | 一致 |
| B1 の参考：SVRG（random，continue） | ex002 `SVRG/inner_last_iterate_…_epochs48` | 一致 | 一致 | 一致 | 一致 | 一致 | 一致 | 一致 |
| B2：NFG-SVRG（random，reset），ミニバッチ32 | ex004 `NFG_SVRG/inner_snapshot_…_epochs12` | 一致 | 一致 | 一致 | 一致 | 一致 | 一致 | 一致 |
| B2 の参考：SVRG（random，reset） | ex004 `SVRG/inner_snapshot_…_epochs12` | 一致 | 一致 | 一致 | 一致 | 一致 | 一致 | 一致 |

「一致」は全ての点でビット単位で一致したことを表す．記録を加えても学習の軌跡は変わらない．

軌跡を変えないための実装（`collapse_training.py`）：

- 内側ループの量は，Optimizer を包む `RecordingOptimizer` の `step` で，元の `step` の直前に `.grad` と状態を読み出して計算する．
  修正勾配は `NFGSVRG.step`・`SVRG.step` と同じ式で求める．小さな問題で，包んだ場合と包まない場合のパラメータがビット単位で同じであることをテストで確かめた（`tests/test_e13_programs.py`）．
- データを追加で走査しない．学習用データの精度は全勾配の計算の走査，予測クラスの度数はテストの評価の走査で求める．そのため，ローダーのシャッフルの乱数を消費しない．
- モデルの `train()`／`eval()` は切り替えない．AlexNet（LayerNorm）は Dropout を持たない．

追加の量の確認：SVRG では $ \bar{\mathbf g}_{s} $ が全勾配なので，`avg_grad_norm_sq` と `full_grad_norm_sq` の相対差は $ 1.6\times10^{-16} $ 以下であった（和の順序の違い）．
NFG-SVRG の最初の外側ループでは $ {\mathbf g}_{0} = {\mathbf 0} $ のため，修正勾配は0になる（`inner_corrected_grad_norm_sq_mean` が0）．これは論文の記述と一致する．

## 2. 並列数

| 項目 | 値 |
|---|---|
| B1 の1試行（並列数1，3外側ループ） | 77.5 s（1外側ループ約 20.8 s） |
| 1プロセスの最大常駐メモリ | 約 1.5 GB |
| ミニバッチ32（並列数3で同時に実行） | 1外側ループ約 100 s |
| 本実行の並列数 | 10（20試行） |

GPU のメモリはプロセスごとには測れなかった（WSL2 では `nvidia-smi --query-compute-apps` が値を返さない）．
そこで，本実行の間に GPU 全体の使用量を15秒ごとに記録した（`outputs/_run_logs/ex019_gpu_usage.log`）．
E12 の CIFAR-10 の1プロセスは約 2.6 GB であり，10並列でも 96 GB に十分に収まる．
本実行は実験A（ex018，CPU 30並列）と同時に行った．

## 3. 本実行の後の確認

本実行（2026-12-04 09:32〜12:25，10並列）の20試行は全て完了した（`outputs/_run_logs/ex019_main.log`，Traceback 無し）．
全20試行の全ての外側ループ（B1・B1 の参考は0〜48，B2・B2 の参考は0〜12）で，1節と同じ7項目が既存の試行（ex002，ex004）とビット単位で一致した．
GPU 全体の使用量の最大は 24.7 GB であった（別のプロジェクトの学習を含む．`outputs/_run_logs/ex019_gpu_usage.log`）．
