# ex020：ミニバッチの大きさで重み付けした ASA-SVRG の集計

## Mushroom（凸，random reshuffling，100外側ループ，seed 0〜4）

値は seed ごとに末尾20外側ループの中央値を求め，5 seed で平均した値（± 標準誤差）である．到達は目的関数誤差が初めて 10⁻¹² 以下になった #grad/N（1外側ループ = 2）の，到達した seed の平均である．

### 開始点 snapshot，η = 0.99/(3L)

| B | 最後のミニバッチ | 手法 | 目的関数誤差（末尾20の中央値） | 近似誤差（末尾20の中央値） | 10⁻¹² への到達 #grad/N（到達 seed 数） |
|---:|---:|---|---:|---:|---:|
| 32 | 15 | ASA-SVRG（既存） | 2.11e-07 ± 1.5e-08 | 1.08e-06 ± 5.7e-08 | —（0/5） |
| 32 | 15 | ASA-SVRG（重み付き） | 0.00e+00 ± 3.5e-17 | 9.97e-31 ± 2.1e-31 | 30.0 ± 0.0（5/5） |
| 128 | 15 | ASA-SVRG（既存） | 3.35e-06 ± 3.0e-07 | 4.64e-05 ± 2.5e-06 | —（0/5） |
| 128 | 15 | ASA-SVRG（重み付き） | 0.00e+00 ± 3.5e-17 | 1.83e-27 ± 2.6e-28 | 94.4 ± 0.4（5/5） |
| 512 | 143 | ASA-SVRG（既存） | 1.17e-06 ± 1.2e-07 | 4.41e-05 ± 2.0e-06 | —（0/5） |
| 512 | 143 | ASA-SVRG（重み付き） | 2.95e-07 ± 2.2e-08 | 7.56e-12 ± 5.1e-13 | —（0/5） |
| 2048 | 1167 | ASA-SVRG（既存） | 9.78e-03 ± 5.4e-04 | 2.48e-05 ± 1.9e-06 | —（0/5） |
| 2048 | 1167 | ASA-SVRG（重み付き） | 9.71e-03 ± 5.4e-04 | 1.11e-07 ± 7.7e-09 | —（0/5） |

![objective_gap](figures/mushroom_objective_gap_snapshot_eta0.99.png)
![approx_error](figures/mushroom_approx_error_snapshot_eta0.99.png)

### 開始点 snapshot，η = 0.099/(3L)

| B | 最後のミニバッチ | 手法 | 目的関数誤差（末尾20の中央値） | 近似誤差（末尾20の中央値） | 10⁻¹² への到達 #grad/N（到達 seed 数） |
|---:|---:|---|---:|---:|---:|
| 32 | 15 | ASA-SVRG（既存） | 3.76e-08 ± 3.5e-09 | 1.08e-06 ± 5.7e-08 | —（0/5） |
| 32 | 15 | ASA-SVRG（重み付き） | 1.44e-10 ± 1.3e-11 | 7.11e-17 ± 6.3e-18 | —（0/5） |
| 128 | 15 | ASA-SVRG（既存） | 6.70e-04 ± 3.8e-05 | 4.70e-05 ± 2.5e-06 | —（0/5） |
| 128 | 15 | ASA-SVRG（重み付き） | 6.69e-04 ± 3.9e-05 | 3.63e-10 ± 2.4e-11 | —（0/5） |
| 512 | 143 | ASA-SVRG（既存） | 5.56e-02 ± 3.5e-03 | 5.37e-05 ± 2.4e-06 | —（0/5） |
| 512 | 143 | ASA-SVRG（重み付き） | 5.56e-02 ± 3.5e-03 | 3.18e-08 ± 3.4e-09 | —（0/5） |
| 2048 | 1167 | ASA-SVRG（既存） | 2.02e-01 ± 1.7e-02 | 3.59e-05 ± 2.3e-06 | —（0/5） |
| 2048 | 1167 | ASA-SVRG（重み付き） | 2.02e-01 ± 1.7e-02 | 3.85e-08 ± 5.7e-09 | —（0/5） |

![objective_gap](figures/mushroom_objective_gap_snapshot_eta0.099.png)
![approx_error](figures/mushroom_approx_error_snapshot_eta0.099.png)

### 開始点 last_iterate，η = 0.99/(3L)

| B | 最後のミニバッチ | 手法 | 目的関数誤差（末尾20の中央値） | 近似誤差（末尾20の中央値） | 10⁻¹² への到達 #grad/N（到達 seed 数） |
|---:|---:|---|---:|---:|---:|
| 32 | 15 | ASA-SVRG（既存） | 2.22e-07 ± 1.2e-08 | 1.08e-06 ± 5.7e-08 | —（0/5） |
| 32 | 15 | ASA-SVRG（重み付き） | 0.00e+00 ± 3.5e-17 | 9.76e-31 ± 2.0e-31 | 14.8 ± 0.5（5/5） |
| 128 | 15 | ASA-SVRG（既存） | 4.77e-06 ± 3.3e-07 | 4.64e-05 ± 2.5e-06 | —（0/5） |
| 128 | 15 | ASA-SVRG（重み付き） | 0.00e+00 ± 3.5e-17 | 8.58e-31 ± 1.2e-31 | 46.4 ± 0.4（5/5） |
| 512 | 143 | ASA-SVRG（既存） | 1.48e-06 ± 1.8e-07 | 4.41e-05 ± 2.0e-06 | —（0/5） |
| 512 | 143 | ASA-SVRG（重み付き） | 1.53e-13 ± 1.6e-14 | 3.53e-18 ± 3.3e-19 | 169.2 ± 0.8（5/5） |
| 2048 | 1167 | ASA-SVRG（既存） | 7.27e-05 ± 4.4e-06 | 2.33e-05 ± 1.4e-06 | —（0/5） |
| 2048 | 1167 | ASA-SVRG（重み付き） | 7.18e-05 ± 4.5e-06 | 5.61e-10 ± 3.2e-11 | —（0/5） |

![objective_gap](figures/mushroom_objective_gap_last_iterate_eta0.99.png)
![approx_error](figures/mushroom_approx_error_last_iterate_eta0.99.png)

### 開始点 last_iterate，η = 0.099/(3L)

| B | 最後のミニバッチ | 手法 | 目的関数誤差（末尾20の中央値） | 近似誤差（末尾20の中央値） | 10⁻¹² への到達 #grad/N（到達 seed 数） |
|---:|---:|---|---:|---:|---:|
| 32 | 15 | ASA-SVRG（既存） | 6.04e-08 ± 5.9e-09 | 1.08e-06 ± 5.7e-08 | —（0/5） |
| 32 | 15 | ASA-SVRG（重み付き） | 1.11e-17 ± 2.7e-17 | 6.23e-26 ± 5.8e-27 | 112.8 ± 0.5（5/5） |
| 128 | 15 | ASA-SVRG（既存） | 3.50e-06 ± 1.8e-07 | 4.64e-05 ± 2.5e-06 | —（0/5） |
| 128 | 15 | ASA-SVRG（重み付き） | 2.63e-06 ± 1.8e-07 | 1.17e-12 ± 7.0e-14 | —（0/5） |
| 512 | 143 | ASA-SVRG（既存） | 9.97e-03 ± 5.6e-04 | 4.70e-05 ± 2.0e-06 | —（0/5） |
| 512 | 143 | ASA-SVRG（重み付き） | 9.96e-03 ± 5.5e-04 | 4.30e-09 ± 3.0e-10 | —（0/5） |
| 2048 | 1167 | ASA-SVRG（既存） | 1.12e-01 ± 8.0e-03 | 3.15e-05 ± 2.6e-06 | —（0/5） |
| 2048 | 1167 | ASA-SVRG（重み付き） | 1.12e-01 ± 8.0e-03 | 1.91e-08 ± 2.5e-09 | —（0/5） |

![objective_gap](figures/mushroom_objective_gap_last_iterate_eta0.099.png)
![approx_error](figures/mushroom_approx_error_last_iterate_eta0.099.png)

## CIFAR-10（AlexNet，LayerNorm，学習率 0.001，λ = 5×10⁻⁴）

既存の ASA-SVRG は ex002・ex004 の保存済みの試行（本PCで計算）である．値は5 seed の平均 ± 標準誤差である．近似誤差の後半は s > S/2 の外側ループ（NaN を除く）の中央値である．

| 対象 | 手法 | seed 数 | 打ち切り | 最後のテスト精度 | 最良のテスト精度 | 最後の学習損失 | 近似誤差（後半の中央値） | 近似誤差（s = 1） |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bs128_last_iterate | ASA-SVRG（既存） | 5 | 0 | 0.7530 ± 0.0013 | 0.7536 ± 0.0014 | 0.3423 ± 0.0015 | 1.09e-01 ± 3.3e-03 | 6.30e-06 ± 4.8e-07 |
| bs128_last_iterate | ASA-SVRG（重み付き） | 5 | 0 | 0.7520 ± 0.0014 | 0.7526 ± 0.0013 | 0.3458 ± 0.0030 | 1.18e-01 ± 3.9e-03 | 3.47e-06 ± 2.1e-07 |
| bs128_snapshot | ASA-SVRG（既存） | 5 | 0 | 0.7189 ± 0.0013 | 0.7189 ± 0.0013 | 0.8448 ± 0.0026 | 8.98e-02 ± 2.8e-03 | 6.30e-06 ± 4.8e-07 |
| bs128_snapshot | ASA-SVRG（重み付き） | 5 | 0 | 0.7184 ± 0.0017 | 0.7184 ± 0.0017 | 0.8452 ± 0.0024 | 8.57e-02 ± 2.9e-03 | 3.47e-06 ± 2.1e-07 |
| bs32_snapshot | ASA-SVRG（既存） | 5 | 2 | 0.1000 ± 0.0000 | 0.4191 ± 0.0148 | 430366.9235 ± 390260.1232 | 5.95e+07 ± 5.1e+07 | 5.30e-06 ± 4.3e-07 |
| bs32_snapshot | ASA-SVRG（重み付き） | 5 | 4 | 0.1000 ± 0.0000 | 0.4195 ± 0.0149 | 11860.1928 ± 7316.8900 | 7.23e+06 ± 4.8e+06 | 3.78e-06 ± 2.4e-07 |
| bs512_snapshot | ASA-SVRG（既存） | 5 | 0 | 0.7200 ± 0.0013 | 0.7200 ± 0.0013 | 0.8379 ± 0.0021 | 1.43e-01 ± 5.2e-03 | 1.52e-05 ± 1.3e-06 |
| bs512_snapshot | ASA-SVRG（重み付き） | 5 | 0 | 0.7200 ± 0.0016 | 0.7200 ± 0.0016 | 0.8381 ± 0.0022 | 1.37e-01 ± 5.1e-03 | 3.10e-06 ± 2.1e-07 |

### seed ごとの最後のテスト精度

| 対象 | 手法 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |
|---|---|---:|---:|---:|---:|---:|
| bs128_last_iterate | ASA-SVRG（既存） | 0.7521 | 0.7561 | 0.7485 | 0.7553 | 0.7531 |
| bs128_last_iterate | ASA-SVRG（重み付き） | 0.7525 | 0.7555 | 0.7473 | 0.7507 | 0.7542 |
| bs128_snapshot | ASA-SVRG（既存） | 0.7168 | 0.7230 | 0.7158 | 0.7206 | 0.7182 |
| bs128_snapshot | ASA-SVRG（重み付き） | 0.7141 | 0.7229 | 0.7148 | 0.7213 | 0.7190 |
| bs32_snapshot | ASA-SVRG（既存） | 0.1000（打切） | 0.1000（打切） | 0.1000 | 0.1000 | 0.1000 |
| bs32_snapshot | ASA-SVRG（重み付き） | 0.1000（打切） | 0.1000（打切） | 0.1000 | 0.1000（打切） | 0.1000（打切） |
| bs512_snapshot | ASA-SVRG（既存） | 0.7170 | 0.7244 | 0.7181 | 0.7213 | 0.7191 |
| bs512_snapshot | ASA-SVRG（重み付き） | 0.7162 | 0.7252 | 0.7175 | 0.7211 | 0.7199 |

### bs128_last_iterate

![test_accuracy](figures/cifar10_bs128_last_iterate_test_accuracy.png)
![train_loss](figures/cifar10_bs128_last_iterate_train_loss.png)
![approx_error](figures/cifar10_bs128_last_iterate_approx_error.png)

### bs128_snapshot

![test_accuracy](figures/cifar10_bs128_snapshot_test_accuracy.png)
![train_loss](figures/cifar10_bs128_snapshot_train_loss.png)
![approx_error](figures/cifar10_bs128_snapshot_approx_error.png)

### bs32_snapshot

![test_accuracy](figures/cifar10_bs32_snapshot_test_accuracy.png)
![train_loss](figures/cifar10_bs32_snapshot_train_loss.png)
![approx_error](figures/cifar10_bs32_snapshot_approx_error.png)

### bs512_snapshot

![test_accuracy](figures/cifar10_bs512_snapshot_test_accuracy.png)
![train_loss](figures/cifar10_bs512_snapshot_train_loss.png)
![approx_error](figures/cifar10_bs512_snapshot_approx_error.png)

