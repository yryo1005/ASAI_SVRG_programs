# E13 実験A（ex018）の本実行の前の確認（`実験指示E13.md` 5節の1・2・4）

実施日：2026-12-04．結果：`outputs/_verify/ex018/`（Git 管理外）．実行ログ：`outputs/_run_logs/ex018_verify.log`．
PC：Intel Xeon w7-3565X（32コア・64論理コア），メモリ 125 GB，NVIDIA RTX PRO 6000 Blackwell Max-Q，WSL2．torch 2.11.0+cu128（Mushroom は CPU で計算）．

```bash
cd programs_review/programs
# seed 0 を新しいプログラムで実行（全10構成と SGD，ρ = 0.5，298.4，両サンプリング，3外側ループ）
python ex018_e13_mushroom_per_seed_constants/train.py --seeds 0 --rhos 0.5 298.4 --epochs 3 --workers 30 \
    --output-root ../outputs/_verify/ex018/seed0
# 比較用：元の ex006 のプログラムを本PCで同じ条件で実行（保存済みのログが別の PC で計算された構成）
python ex006_e1_mushroom_rho_sampling/train.py --seeds 0 --rhos 0.5 298.4 --epochs 3 --workers 12 \
    --methods SVRG NFG_SVRG ASAI_SVRG SGD --inner-starts snapshot --output-root ../outputs/_verify/ex018/orig_ex006
```

## 1. seed 0 が ex006 と一致すること

新しいプログラムの seed 0 の44試行（10構成 × 2サンプリング × 2 ρ ＋ SGD 4試行）の先頭4点（外側ループ0〜3）を，
ex006 の保存済みのログと比べた．比べた項目は `oracle_calls`，`objective_gap`，`accuracy`，`approx_error`，`grad_norm_sq` である．

| 構成 | 保存済みのログ（ex006）との比較 | 元の ex006 のプログラムを本PCで実行したログとの比較 |
|---|---|---|
| SVRG（random，reset・continue），SVRG（average，reset・continue），NFG-SVRG（random，reset・continue），ASA-SVRG（continue） | 28試行の全てでビット単位で一致 | （比較不要） |
| SVRG（final），NFG-SVRG（final），ASA-SVRG（reset），SGD | 16試行が不一致．差は `objective_gap` で最大 2.2e-16，`approx_error` で最大 6.9e-18，`grad_norm_sq` で最大 1.4e-17．`oracle_calls` と `accuracy` は一致 | 16試行の全てでビット単位で一致 |

不一致の16試行の構成は，保存済みのログを別の PC で計算した構成である（`ex006_e1_mushroom_rho_sampling/consistency_final_this_pc.md`，
`consistency_with_existing_sgd.md`）．これらの PC では $ f({\mathbf w}^{*}) $ の最後の桁が異なり，差は $ 2.2\times10^{-16} $ 以下である．
元の ex006 のプログラムを本PCで実行したログとは，全てビット単位で一致した．
したがって，新しいプログラムの seed 0 は ex006 と同じ計算をしている．

seed 0 の $ \eta $，$ \lambda $，$ L $，$ \rho $ も，ex006 の値と完全に一致する（`tests/test_e13_programs.py`）．
集計では，seed 0 に ex006 の保存済みの試行を使う．そのため，上の16試行の構成では，seed 0 だけ別の PC で計算した値になる（差は丸め誤差の大きさ）．

## 2. seed ごとの定数

`constants.py` で計算した値（`outputs/ex018_e13_mushroom_per_seed_constants/constants.json`）．

| seed | $ L_{0,c} $ | $ L_{c} $ | $ \lambda_{c} = \mu_{c} $ | 指示書2節の表 |
|---:|---:|---:|---:|---|
| 0 | 30.5199 | 31.4355 | 0.9156 | 一致 |
| 1 | 31.9360 | 32.8941 | 0.9581 | 一致 |
| 2 | 31.5184 | 32.4639 | 0.9456 | 一致 |
| 3 | 30.7927 | 31.7165 | 0.9238 | 一致 |
| 4 | 31.3631 | 32.3039 | 0.9409 | 一致 |

$ \eta_{c} $ から計算し直した $ \rho $ と目標の値の相対誤差：

- 二分法で解く $ \rho $（0.5，0.8，1，2，10）では，どの seed でも最大 $ 1.7\times10^{-12} $ であり，$ 10^{-6} $ 以内で一致した．
- $ \rho = 0.64 $（$ \eta = 1/(20L) $）と $ \rho = 298.4 $（$ \eta = 0.99/(3L) $）は，ex006 と同じく $ \eta $ を式で直接決める．
  - 計算し直した $ \rho $ は 0.639909 と 298.423 である．目標の値との相対誤差は $ 1.4\times10^{-4} $ と $ 7.7\times10^{-5} $ であり，$ 10^{-6} $ を超える．
  - この差は名目の値（0.64，298.4）の丸めによるもので，seed 0（ex006，論文）でも同じである．
  - $ \rho $ は $ \eta L $ と $ \mu/L $ だけで決まるので，5つの seed で同じ値になる（seed 0 との相対差は $ 10^{-10} $ 以下）．
  - $ \rho = 298.4 $ では，全ての seed で $ 3\eta_{c}L_{c} = 0.99 < 1 $ であり，補題の条件 $ \eta < 1/(3L) $ を満たす．

## 3. 並列数

| 項目 | 値 |
|---|---|
| 1試行（SVRG（random，reset），ρ = 298.4，3外側ループ，並列数1） | 17.7 s（$ f({\mathbf w}^{*}) $ の計算を含む．1外側ループ約 4.6 s） |
| 1プロセスの最大常駐メモリ | 約 0.9 GB |
| 本実行の並列数 | 30（440試行）．メモリは $ 30 \times 0.9 \approx 27 $ GB で十分に収まる |

本実行の間，別のプロジェクトの学習（GPU を使用，CPU 約2コア）が同じ PC で動いていた．CPU の物理コア32のうち30を本実験に使った．

## 4. 本実行

本実行（2026-12-04 09:15〜11:31，30並列）の seed 1〜4 の440試行は全て完了した（`outputs/_run_logs/ex018_main.log`，Traceback・失敗の表示無し）．
本実行の1外側ループは約 4.2 s であった．
