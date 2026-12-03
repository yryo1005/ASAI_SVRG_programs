# E12（ex017）の本実行の前の確認（`実験指示E12.md` 5節）

実施日：2026-12-02．結果：`outputs/_verify/ex017/`（Git 管理外）．実行ログ：`outputs/_run_logs/ex017_verify.log`．
PC：Intel Xeon w7-3565X（32コア・64論理コア），メモリ 125 GB，NVIDIA RTX PRO 6000 Blackwell Max-Q（約 96 GB），WSL2．torch 2.11.0+cu128．

```bash
cd programs_review/programs
python ex017_e12_snapshot_error_fixed_trajectory/mushroom/train.py --rhos 298.4 \
    --samplings random_reshuffle uniform_with_replacement --seeds 0 --epochs 3 --workers 2 \
    --output-root ../outputs/_verify/ex017/mushroom
python ex017_e12_snapshot_error_fixed_trajectory/cifar10/train.py --seeds 0 --epochs 3 --workers 1 \
    --output-root ../outputs/_verify/ex017/cifar10
# 比較用：元の ex007 のプログラムを本PCで同じ条件で実行する
python ex007_e2_cifar10_snapshot_gradient_factorial/train.py --methods SVRG --seeds 0 --epochs 3 --workers 1 \
    --output-root ../outputs/_verify/ex017/orig_ex007
python compare_with_existing_logs.py --new-root ../outputs/_verify/ex017/mushroom \
    --existing-root ../outputs/ex006_e1_mushroom_rho_sampling --hp-map ${H}_epochs3=${H}_epochs100
```

## 1. 軌跡が変わらないこと（最重要）

評価を入れた SVRG（random，reset）を3外側ループ実行し，既存のログと比べた（先頭4点．`compare_with_existing_logs.py`）．

| 比較 | 比べた項目 | 結果 |
|---|---|---|
| Mushroom，ρ = 298.4，random reshuffling，シード0 と ex006 の `SVRG_random`・`snapshot` のログ | `oracle_calls`，`objective_gap`，`accuracy`，`approx_error`，`grad_norm_sq` | 全てビット単位で一致 |
| Mushroom，ρ = 298.4，一様サンプリング，シード0 と同上 | 同上 | 全てビット単位で一致 |
| CIFAR-10，シード0 と，元の ex007 のプログラム（`SVRG`）を本PCで同じ条件で実行したログ | `oracle_calls`，`train_loss`，`test_accuracy`，`approx_error` | 全てビット単位で一致 |
| CIFAR-10，シード0 と ex002 の保存済みのログ（同じ構成 SVRG（random，reset）．本PCで実行） | 同上 | 全てビット単位で一致 |
| CIFAR-10，シード0 と ex007 の保存済みのログ | 同上 | 不一致 |

ex007 の保存済みのログは別の GPU（RTX 3090）で計算したものであり，GPU の機種が違うと学習の最初の外側ループから値が異なる（report_085 の6節と同じ）．
そのため，評価の有無だけが異なる比較として，元の ex007 のプログラムを本PCで実行したログと比べ，ビット単位で一致することを確かめた．
同じ構成を本PCで実行した ex002 の保存済みのログとも一致した．

軌跡を変えないための実装：

- 評価の random の候補は，学習の生成器（`default_rng(seed)`，Mushroom ではさらに `default_rng([seed, 1])`）とは別の `default_rng(seed + 1000003)` で選ぶ．
- 評価の全勾配は，学習のモデルとは別のモデル（`eval_model`）にパラメータを写して計算する．学習のモデル，スナップショットのモデル，最適化手法の状態は読み出すだけである．最終点 $ {\mathbf w}^{K} $ は reset の前に複製する．
- CIFAR-10 では，学習のローダーを評価で走査するとシャッフルの乱数を消費するため，シャッフルしない評価用のローダー（固有の乱数生成器を持つ）を学習用・テスト用ともに別に作る．
- 記録器の平均点・平均勾配は `ASAISVRG`・`NFGSVRG` と同じ逐次平均の式で求め，同じ軌跡でビット単位で一致することをテスト（`tests/test_e12_programs.py`）で確かめた．

## 2. random の候補（SVRG が実際に選んだ点）

SVRG 自身の `approx_error` は0なので，SVRG が実際に選んだ点 $ {\mathbf z}_{s+1} $ での $ E = \|\bar{\mathbf g} - \nabla f({\mathbf z}_{s+1})\|^{2} $ を2通りに計算して比べた（`e12_E_random_actual` と `e12_approx_error_check`）．

| 実験 | `e12_E_random_actual` の全勾配 | `e12_approx_error_check` の全勾配 | 結果 |
|---|---|---|---|
| Mushroom | 評価用のモデルで計算 | 学習のループが `snapshot_model` で計算した $ \nabla f({\mathbf z}_{s+1}) $ と，既存の `compute_approx_statistics` | 全ての外側ループで完全一致 |
| CIFAR-10 | SVRG が次の外側ループのために計算した全勾配（学習のローダーの順序） | 評価用のローダー（シャッフルなし）で別に計算した全勾配 | 相対差 1.7e-7〜4.6e-7（float32 の和の順序の違い） |

SVRG が選んだ添字（`e12_random_actual_k`）は，シード0で Mushroom 3817，6504，7259，CIFAR-10 332，249，199 であった．

## 3. 並列数

| 実験 | 1外側ループの時間（並列数1，評価を含む） | 1試行（予定の外側ループ数） | 1プロセスのメモリ | 並列数 |
|---|---:|---:|---|---:|
| Mushroom | 約 10.4 s（評価の無い ex006 の SVRG は約 4.6 s） | 100外側ループで約 17 分 | 最大常駐 約 0.9 GB | 26（30試行） |
| CIFAR-10 | 約 52.5 s | 48外側ループで約 42 分 | 最大常駐 約 1.5 GB，GPU 約 2.6 GB | 5（5試行） |

Mushroom の評価では，各外側ループで $ K = 7311 $ 回の全勾配（各 $ {\mathbf w}^{k} $）を計算する．CIFAR-10 の評価では，各外側ループで6回（random 4点，final，average）の全勾配と7回のテストの評価が増える．
2つの実験を同時に実行するため，CPU の物理コア32のうち Mushroom に26，CIFAR-10 に5を割り当てた．メモリは Mushroom $ 26 \times 0.9 \approx 23 $ GB，CIFAR-10 の GPU は $ 5 \times 2.6 = 13 $ GB で十分に収まる．

## 4. その他

- 記録の項目名の衝突：最初の確認の実行では，CIFAR-10 の E12 の項目 `omega_average`（average の候補の $ \omega $）が ex007 の既存の項目 `omega_average` と同じ名前になり，1つのリストに2回ずつ値が加わっていた．E12 の項目は全て `e12_` で始まる名前に改め，項目名が重複しないことをプログラム（`assert`）とテストで確かめてから確認をやり直した．上の結果はやり直した後のものである．
- CIFAR-10 の外側ループ数は ex007 の `SVRG` と同じ48である（$ \#\mathrm{grad}/N = 3s $ で144．論文の予算90は $ s = 30 $ にあたる）．
