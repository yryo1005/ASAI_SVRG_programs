# programs_review：査読対応の追加実験

NOLTA投稿論文（Manuscript ID: 2027NPP0002，ASA-SVRG）の条件付き採録に対する追加実験のプログラムである．
実験の内容は親リポジトリの `実験計画.md` に定められている．本ディレクトリは独立したリポジトリとして
切り出すことを想定しており，本ディレクトリの外のファイルを import・参照しない（既存の結果との比較に
用いる `programs/compare_with_existing_logs.py` は，既存の結果のパスをコマンドライン引数で受け取る）．

現在実装している実験は次の10個である（E2は2つの実験からなる）．

- E0（内側ループの開始点の影響確認）．
- 付録B（バッチサイズ32・512）の再実施．
  - 著者の判断により，以降の実験は内側ループの開始点を論文のAlgorithm通りとする．
    すなわち `inner_start="snapshot"`（$ {\mathbf w}_{s}^{0} \leftarrow {\mathbf z}_{s} $）である（`.reports/report_044.md`）．
  - 付録Bは `snapshot` で再実施する．`last_iterate` とSGDの結果には既存のログを用いる．
- E1（Mushroomにおける $ \rho $ の異なる学習率での収束挙動とサンプリング方式の影響，`snapshot`，SGDを含む4手法と，ランダム点の SVRG・NFG-SVRG（`SVRG_random`，`NFG_SVRG_random`，実験計画 3.4節））．
- E2（CIFAR-10における，平均勾配を用いる手法のスナップショットと初期値のアブレーション）．E0の6条件に，NFG-final（`NFGSVRGFinalPoint`）とSVRG-average（`SVRGAverage`，`last_iterate`）を加える．
- E2（旧版の `実験指示E2.md`，別のPCで実施）：スナップショットの選択方法（最終点，ランダム点，平均点）と $ {\mathbf g}_{s} $ の推定方法（全勾配，平均勾配）の2×3の要因配置の6手法．全て `snapshot`（`ex007_e2_cifar10_snapshot_gradient_factorial`，`.reports/report_060.md`）．最終点の手法と SVRG-average（`snapshot`）は，上の E2 のアブレーションの集計（`analysis_e2.py`）にも用いる．
- E4（付録B.1，a9a の MSE・BCE の再実施．`snapshot`，SGD を含む4手法．CPUのみ．別のPCで実施，`.reports/report_070.md`）．
- E3（ImageWoofにおける実時間の比較．SGD，SVRG，NFG-SVRG，ASA-SVRG．SVRG・ASA-SVRG は `last_iterate`，NFG-SVRG は E2 の選択規則で最良であった `snapshot`（restart，`実験計画.md` 5.6節．当初の `last_iterate` の計測は確認用に残す）．全試行を逐次に実行し，4区間の時間を計測する）．
- E5（4.4節の参考，`実験計画.md` 8章）：エポック内の反復の平均点 $ \bar{\mathbf w} = \frac{1}{K}\sum_{k=0}^{K-1}{\mathbf w}^{k} $ でも評価する SGD．ImageWoof・CIFAR-10，バッチサイズ128・512．SGD の更新と最終点の記録は既存の SGD と同一であり，平均点の評価は学習の軌跡に影響しない．ASA-SVRG の比較対象には表IVの元の既存ログ（`reference/` に複写）を用いる．
- E6（付録の CIFAR-10 の図，バッチサイズ32・512）：最終点のスナップショットの SVRG・NFG-SVRG（`SVRG_final`，`NFG_SVRG_final`）．2手法 × 2バッチサイズ × 5シード（`ex011_e6_cifar10_final_bs32_512`．別のPC（NVIDIA GeForce RTX 4090）で実施，`.reports/report_080.md`．統合は `.reports/report_077.md`）．
- E7（ImageWoof）：A は最終点の SVRG・NFG-SVRG のバッチサイズ32・128・512（`ex012_e7_imagewoof_final`，30試行）．B は ImageWoof・CIFAR-10 × バッチサイズ32・128・512 × 4手法（ASA-SVRG（continue），NFG-SVRG（最終点），SVRG（最終点），SGD）の1エポックの時間の計測（`ex013_e7_epoch_time`，組ごとに手法を交互に3周，各4エポック，72試行）．`.reports/report_075.md`．
- E8（付録B.1，a9a の追加実験．CPUのみ）：A は BCE のランダム点の SVRG・NFG-SVRG（`SVRG_random`，`NFG_SVRG_random`，`snapshot`），B は MSE の ASA-SVRG（`last_iterate`）．各5シード（`ex014_e8_a9a_supplement`，`.reports/report_076.md`）．SGD 等の残りの手法は E4 の結果を用いる．

2026-11-19の実験計画の改訂により，内側ループの初期値は実験ごとに定める（`実験計画.md` 0.1節）．実験1（E1）と付録B.1（E4）は `snapshot`，実験3（E3）は SVRG・ASA-SVRG が `last_iterate`，NFG-SVRG が `snapshot`（2026-11-20改訂），付録B.2・B.3は `last_iterate`，実験2（E2）は両方を要因とする．付録Bの `snapshot` での再実施（`ex004`，`ex005`）は論文には用いない（`ex005` のバッチサイズ512は途中で中止した）．最終点の手法（E6，E7）では開始点の値は結果に影響しないため，`snapshot` とした．

## 1. ディレクトリ構成

```text
programs_review/
├── programs/
│   ├── common/                          # 全実験で共通のモジュール
│   │   ├── machine_learning_utils.py    # set_seed，ResultLogger（ai-dev-kit からのコピー）
│   │   ├── optimizers/                  # SGD，SVRG，NFG-SVRG，ASA-SVRG 等（既存の実装のコピー）と SVRGAverage（E2で追加）
│   │   ├── cached_loader.py             # 前処理済みテンソルからミニバッチを読み出すローダー
│   │   ├── vr_image_training.py         # 画像分類のSVRG系手法の学習ループ（inner_start，ω の記録，E2の手法を追加）
│   │   └── e0_runner.py                 # 画像分類のタスク構築と並列実行（E0，付録B）
│   ├── ex001_e0_mushroom_logistic/      # E0 (i) Mushroom（data.py，model.py，train.py）
│   ├── ex002_e0_cifar10_alexnet_layernorm/   # E0 (ii) CIFAR-10（data.py，model.py，train.py）
│   ├── ex003_e0_imagewoof_resnet18_layernorm/ # E0 (iii) ImageWoof（data.py，model.py，train.py）
│   ├── ex004_appb_cifar10_alexnet_layernorm/  # 付録B.2 CIFAR-10 バッチサイズ32・512（snapshot）
│   ├── ex005_appb_imagewoof_resnet18_layernorm/ # 付録B.3 ImageWoof バッチサイズ32・512（snapshot）
│   ├── ex006_e1_mushroom_rho_sampling/  # E1 Mushroom（data.py，model.py，train.py，README.md）
│   ├── ex007_e2_cifar10_ablation/       # E2 CIFAR-10 のアブレーションの新規条件（data.py，model.py，train.py）
│   ├── ex007_e2_cifar10_snapshot_gradient_factorial/  # E2（旧版，6手法の要因配置．data.py，model.py，svrg_average.py，e2_training.py，e2_runner.py，train.py，check_consistency.py，README.md）
│   ├── ex008_e4_a9a/                    # E4 a9a の MSE・BCE（data.py，model.py，train.py，compare_e4.py，README.md）
│   ├── ex009_e3_imagewoof_walltime/     # E3 ImageWoof の実時間の計測（data.py，model.py，timed_training.py，train.py）
│   ├── ex010_e5_sgd_epoch_average/      # E5 平均点でも評価する SGD（problems.py，e5_training.py，train.py，compare_e5.py，import_reference_logs.py，README.md．データ・モデルは ex009・ex002 のものを読み込む）
│   ├── ex011_e6_cifar10_final_bs32_512/ # E6 CIFAR-10 の最終点の SVRG・NFG-SVRG（data.py，model.py，e2_training.py，svrg_average.py は ex007 factorial のコピー．e2_runner.py，train.py，README.md）
│   ├── ex012_e7_imagewoof_final/        # E7 A ImageWoof の最終点の SVRG・NFG-SVRG（data.py，model.py は ex003 のコピー．train.py，README.md）
│   ├── ex013_e7_epoch_time/             # E7 B 1エポックの時間の計測（data.py，model.py，timed_training.py は ex009，data_cifar10.py，model_cifar10.py は ex007 factorial のコピー．train.py，README.md）
│   ├── ex014_e8_a9a_supplement/         # E8 a9a の追加実験（data.py，model.py，compare_e4.py は ex008 のコピー．train.py，README.md）
│   ├── ex018_e13_mushroom_per_seed_constants/ # E13 実験A：seed ごとの L，λ，η で E1 をやり直す（data.py，model.py は ex006 のコピー．train.py，constants.py）
│   ├── ex019_e13_collapse_grad_norm/    # E13 実験B：学習が崩れた NFG-SVRG の勾配のノルムの記録（data.py，model.py は ex002 のコピー．collapse_training.py，train.py）
│   ├── ex020_batch_weighted_asa_svrg/   # ミニバッチの大きさで重み付けした ASA-SVRG（asa_svrg_batch_weighted.py．mushroom/：ex006 のコピーの data.py，model.py と
│   │                                    #   ミニバッチ学習の train.py．cifar10/：ex002 のコピーの data.py，model.py と，共通の学習ループを使う train.py）
│   ├── ex021_cifar10_alexnet_guarded_asa_svrg/ # 近似誤差を監視して厳密な全勾配に切り替える ASA-SVRG（asa_svrg_guarded.py，棄却とやり直しを行う train.py．
│   │                                    #   data.py，model.py は ex002 のコピー．共通の vr_image_training.py の関数を使う）
│   ├── ex022_cifar10_alexnet_bs32_lr_sweep/ # ミニバッチ32 での学習率の掃引（SVRG と ASA-SVRG，#grad/N = 36 に揃える train.py．
│   │                                    #   data.py，model.py は ex004 のコピー．共通の e0_runner.py と vr_image_training.py の関数を使う）
│   ├── ex023_cifar10_alexnet_monitored_lr_decay/ # 近似誤差の比が大きくなったら学習率を下げる ASA-SVRG（外側ループは捨てない train.py．
│   │                                    #   asa_svrg_guarded.py，data.py，model.py は ex021 のコピー．共通の vr_image_training.py の関数を使う）
│   ├── ex024_cifar10_alexnet_cv_coefficient/ # 制御変数の係数 c を近似誤差で調整する ASA-SVRG（asa_svrg_cv.py に最適化器，train.py．
│   │                                    #   asa_svrg_guarded.py，data.py，model.py は ex023 のコピー．共通の vr_image_training.py の関数を使う）
│   ├── ex025_cifar10_alexnet_ema_vr/    # 平均勾配と平均パラメータを移動平均で更新し続ける分散削減法（ループなし．ema_vr.py に最適化器，train.py．
│   │                                    #   data.py，model.py は ex024 のコピー．共通の vr_image_training.py の関数を使う）
│   ├── compare_with_existing_logs.py    # 既存の結果との一致の確認
│   ├── analysis_e0.py                   # E0の図と表の作成
│   ├── analysis_e0_with_sgd.py          # E0の結果とSGD（既存のログ）の比較
│   ├── analysis_appb.py                 # 付録Bの図と表（既存の last_iterate・SGD と比較）
│   ├── analysis_e1.py                   # E1の図と表
│   ├── analysis_e2.py                   # E2の図と表（E0の6条件，旧版のE2の最終点の条件と合わせて集計）
│   ├── analysis_e2_factorial.py         # 旧版のE2（要因配置）の図と表
│   ├── analysis_e4.py                   # E4の図と表（既存の a9a のログとの比較を含む）
│   ├── analysis_e3.py                   # E3の時間の表と，実時間を横軸とした図
│   ├── analysis_e5.py                   # E5の揺らぎ（表IVと同じ定義）と予算での精度の表，推移の図
│   ├── analysis_e6.py                   # E6の表と確認用の図（付録B ex004 と比較）
│   ├── analysis_e7.py                   # E7の表（A：予算での精度，B：1エポックの時間と実行の順序）と A の確認用の図
│   ├── analysis_e8.py                   # E8の表と確認用の図（E4 の結果と合わせる）
│   ├── analysis_e13.py                  # E13の集計（outputs/e13_summary.md．実験A の表V〜VII の新旧，実験B，SGD の評価間隔2の揺らぎ）
│   ├── analysis_ex020.py                # ex020 の集計と図（outputs/ex020_batch_weighted_asa_svrg/ex020_summary.md，figures/）．visualize_result_ex020.ipynb から呼ぶ
│   ├── analysis_ex021.py                # ex021 の集計と図（outputs/ex021_cifar10_alexnet_guarded_asa_svrg/ex021_summary.md，figures/）．visualize_result_ex021.ipynb から呼ぶ
│   ├── analysis_ex022.py                # ex022 の集計と図（outputs/ex022_cifar10_alexnet_bs32_lr_sweep/ex022_summary.md，figures/）．visualize_result_ex022.ipynb から呼ぶ
│   ├── analysis_ex023.py                # ex023 の集計と図（outputs/ex023_cifar10_alexnet_monitored_lr_decay/ex023_summary.md，figures/）．visualize_result_ex023.ipynb から呼ぶ
│   ├── analysis_ex024.py                # ex024 の集計と図（outputs/ex024_cifar10_alexnet_cv_coefficient/ex024_summary.md，figures/）．visualize_result_ex024.ipynb から呼ぶ
│   └── analysis_ex025.py                # ex025 の集計と図（outputs/ex025_cifar10_alexnet_ema_vr/ex025_summary.md，figures/）．visualize_result_ex025.ipynb から呼ぶ
├── tests/test_e0_programs.py            # pytest（E0，付録B）
├── tests/test_e1_programs.py            # pytest（E1）
├── tests/test_e2_programs.py            # pytest（E2：SVRGAverage，ω，新しい手法）
├── tests/test_e2_factorial_programs.py  # pytest（旧版のE2）
├── tests/test_e4_programs.py            # pytest（E4．a9a のデータが無い場合は一部を skip）
├── tests/test_e3_programs.py            # pytest（E3：計測が学習の演算を変えないこと，区間の割り当て，--inner-start）
├── tests/test_e5_programs.py            # pytest（E5：平均の添字が ASA-SVRG と同じこと，平均点の評価が学習の状態を変えないこと，最終点が E3 の SGD と一致すること）
├── tests/test_e6_programs.py            # pytest（E6：タスク，コピーしたファイルの同一性）
├── tests/test_e7_programs.py            # pytest（E7：A・B のタスクと順序，1エポックの時間の定義，集計）
├── tests/test_e8_programs.py            # pytest（E8：部の選択，ランダム点の規則，E4 との一致）
├── tests/test_ex020_programs.py         # pytest（ex020：重み付きの平均勾配，既存の ASA-SVRG との一致（同じ大きさのミニバッチ），ローダーの並び）
├── tests/test_ex021_programs.py         # pytest（ex021：監視の比と全勾配の一致，受理だけなら ex020 と一致，棄却・やり直し・学習率の半減）
├── tests/test_ex022_programs.py         # pytest（ex022：#grad/N = 36 に揃えた外側ループ数と保存先の名前）
├── tests/test_ex023_programs.py         # pytest（ex023：判定，学習率の下げ方と勾配の計算回数，下げなければ ex021 の受理だけの学習と一致）
├── tests/test_ex024_programs.py         # pytest（ex024：係数の式，online の推定が最後に厳密値と一致，c = 0 で SGD，c = 1 で ex021 の受理だけの学習と一致）
├── tests/test_ex025_programs.py         # pytest（ex025：β の決め方，更新式が定義どおり，診断の全勾配と分散，学習ループの記録）
├── visualize_result_E3.ipynb            # E3の可視化（analysis_e3.py を呼ぶ）
├── visualize_result_E5.ipynb            # E5の可視化（analysis_e5.py を呼ぶ）
├── visualize_result_ex020.ipynb         # ex020 の可視化（analysis_ex020.py を呼ぶ）
├── visualize_result_ex021.ipynb         # ex021 の可視化（analysis_ex021.py を呼ぶ）
├── visualize_result_ex022.ipynb         # ex022 の可視化（analysis_ex022.py を呼ぶ）
├── visualize_result_ex023.ipynb         # ex023 の可視化（analysis_ex023.py を呼ぶ）
├── visualize_result_ex024.ipynb         # ex024 の可視化（analysis_ex024.py を呼ぶ）
├── visualize_result_ex025.ipynb         # ex025 の可視化（analysis_ex025.py を呼ぶ）
├── visualize_result.ipynb               # 可視化（analysis_e0.py を呼ぶ）
├── visualize_result_E1.ipynb            # E1の可視化（analysis_e1.py を呼ぶ）
├── visualize_result_E2.ipynb            # E2の可視化（analysis_e2.py を呼ぶ）
├── visualize_result_E2_factorial.ipynb  # 旧版のE2の可視化（analysis_e2_factorial.py を呼ぶ）
├── visualize_result_E4.ipynb            # E4の可視化（analysis_e4.py を呼ぶ）
├── datasets/                            # データ（Git管理外．a9a は datasets/a9a/raw/a9a に自動でダウンロードする）
├── outputs/                             # 結果
│   ├── ex00{1,2,3}_e0_*/{手法}/{条件}/{seed}/{config.json,log.json,best_model.pth}
│   ├── ex00{4,5}_appb_*/{手法}/{条件}/{seed}/...   # 付録Bの再実施
│   ├── ex006_e1_mushroom_rho_sampling/{手法}/{条件}/{seed}/...  # E1（figures/，consistency_with_*.md を含む）
│   ├── ex00{1,2,3}_e0_*/figures/        # 図
│   ├── ex00{1,2,3}_e0_*/consistency_with_existing.md  # 既存の結果との一致の確認
│   ├── e0_summary.md                    # 集計表（E0）
│   ├── e0_with_sgd_summary.md           # 集計表（E0とSGDの比較）
│   ├── appb_summary.md                  # 集計表（付録B）
│   ├── e1_summary.md                    # 集計表（E1）
│   ├── ex007_e2_cifar10_ablation/{手法}/{条件}/{seed}/...  # E2（figures/，consistency_with_e0.md を含む）
│   ├── e2_summary.md                    # 集計表（E2）
│   ├── ex007_e2_cifar10_snapshot_gradient_factorial/{手法}/{条件}/{seed}/...  # 旧版のE2（figures/，consistency_*.md を含む）
│   ├── e2_factorial_summary.md          # 集計表（旧版のE2）
│   ├── ex008_e4_a9a/{mse,bce}/{手法}/{条件}/{seed}/...  # E4（figures/，consistency_with_existing.md を含む）
│   ├── e4_summary.md                    # 集計表（E4）
│   ├── ex009_e3_imagewoof_walltime/{手法}/{条件}/{seed}/...  # E3（figures/，consistency_with_e0.md を含む）
│   ├── e3_summary.md                    # 集計表（E3）
│   ├── ex010_e5_sgd_epoch_average/{imagewoof,cifar10}/SGD/lr0.001_bs{B}_lambda0.0005_epochs{E}/{seed}/...  # E5（figures/，reference/（表IVの既存ログの複写），consistency_*.md を含む）
│   ├── e5_summary.md                    # 集計表（E5）
│   ├── ex011_e6_cifar10_final_bs32_512/{手法}/{条件}/{seed}/...  # E6（figures/，consistency*.md（統合時の本PCでの確認 consistency_this_pc.md を含む））
│   ├── e6_summary.md                    # 集計表（E6）
│   ├── ex012_e7_imagewoof_final/{手法}/{条件}/{seed}/...  # E7 A（figures/，consistency.md を含む）
│   ├── ex013_e7_epoch_time/{imagewoof,cifar10}/bs{B}/{手法}/rep{周回}/...  # E7 B（consistency.md を含む）
│   ├── e7_summary.md                    # 集計表（E7）
│   ├── ex014_e8_a9a_supplement/{bce,mse}/{手法}/{条件}/{seed}/...  # E8（figures/，consistency*.md を含む）
│   ├── e8_summary.md                    # 集計表（E8）
│   └── _run_logs/                       # 実行時の標準出力
├── requirements_pytorch_gpu.txt
└── document.md
```

条件のディレクトリ名は `inner_{inner_start}_...` の形式で，内側ループの開始点を含む．
E4では `{loss}/{手法}/inner_{inner_start}_eta{η}[_lambda{λ}]_K29304_epochs100` とし，`config.json` に `loss` を追加している．
旧版のE2の名前は E0 と同じ形式である．同じ実験番号 `ex007` を本PCのE2と旧版のE2が用いているが，ディレクトリ名で区別する．
E1では `inner_{inner_start}_{sampling}_rho{目標のρ}_eta{η}_lambda{λ}_K{K}_epochs{エポック数}` とし，内側ループの開始点を持たないSGDは `inner_none_...` とする．E1の `config.json` には，`rho`（$ \eta $ から計算し直した実際の縮小率の上界），`target_rho`（目標とした $ \rho $），`sampling`（`random_reshuffle` または `uniform_with_replacement`），`L`，`mu` を追加している．ランダム点の手法（`SVRG_random`，`NFG_SVRG_random`）の `config.json` には，さらに `snapshot_rule`（`"uniform_random"`）と `snapshot_rng_seed`（`[seed, 1]`．スナップショットの選択用の乱数生成器のシード）を加えている．

## 2. 依存関係

```mermaid
graph TD
    subgraph common
        U[machine_learning_utils.py]
        O[optimizers/]
        C[cached_loader.py]
        V[vr_image_training.py]
        R[e0_runner.py]
    end
    T1[ex001 train.py] --> O
    T1 --> U
    T1 --> D1[ex001 data.py]
    T1 --> M1[ex001 model.py]
    T2[ex002 train.py] --> R
    T3[ex003 train.py] --> R
    R --> V
    V --> O
    V --> U
    T2 --> D2[ex002 data.py] --> C
    T3 --> D3[ex003 data.py] --> C
    T2 --> M2[ex002 model.py]
    T3 --> M3[ex003 model.py]
    T4[ex004/ex005 train.py] --> R
    T7[ex007 train.py] --> R
    T9[ex009 train.py] --> TT[ex009 timed_training.py] --> V
    E3A[analysis_e3.py] --> OUT
    E2A[analysis_e2.py] --> OUT
    E2A --> A
    AB[analysis_appb.py] --> AS
    A[analysis_e0.py] --> OUT[(outputs/)]
    NB[visualize_result.ipynb] --> A
    CMP[compare_with_existing_logs.py] --> OUT
    AS[analysis_e0_with_sgd.py] --> A
    T6[ex006 train.py] --> O
    T6 --> U
    T6 --> D6[ex006 data.py]
    T6 --> M6[ex006 model.py]
    E1A[analysis_e1.py] --> OUT
    NB1[visualize_result_E1.ipynb] --> E1A
    NB3[visualize_result_E3.ipynb] --> E3A
    T10[ex010 train.py] --> P10[ex010 problems.py]
    P10 --> D9[ex009 data.py・model.py]
    P10 --> D2
    P10 --> M2
    T10 --> TR10[ex010 e5_training.py] --> V
    E5A[analysis_e5.py] --> OUT
    NB5[visualize_result_E5.ipynb] --> E5A
    NB2[visualize_result_E2.ipynb] --> E2A
    T7F[ex007 factorial train.py] --> R7F[ex007 factorial e2_runner.py]
    R7F --> R
    R7F --> V7F[ex007 factorial e2_training.py]
    V7F --> V
    V7F --> SA7[ex007 factorial svrg_average.py]
    CC7[ex007 factorial check_consistency.py] --> CMP
    E2F[analysis_e2_factorial.py] --> A
    E2F --> AS
    NB2F[visualize_result_E2_factorial.ipynb] --> E2F
    T8[ex008 train.py] --> O
    T8 --> U
    T8 --> D8[ex008 data.py]
    T8 --> M8[ex008 model.py]
    CMP8[ex008 compare_e4.py] --> OUT
    E4A[analysis_e4.py] --> OUT
    NB4[visualize_result_E4.ipynb] --> E4A
    T11[ex011 train.py] --> R11[ex011 e2_runner.py]
    R11 --> R
    R11 --> V11[ex011 e2_training.py]
    V11 --> V
    V11 --> SA11[ex011 svrg_average.py]
    E6A[analysis_e6.py] --> A
    T12[ex012 train.py] --> R
    T13[ex013 train.py] --> R
    T13 --> TT13[ex013 timed_training.py] --> V
    T13 --> D13[ex013 data.py・model.py・data_cifar10.py・model_cifar10.py] --> C
    E7A[analysis_e7.py] --> OUT
    T14[ex014 train.py] --> O
    T14 --> U
    T14 --> D14[ex014 data.py・model.py]
    E8A[analysis_e8.py] --> E4A
```

### 学習ループ（SVRG系手法，1つの外側ループ）

```mermaid
graph LR
    B[begin_epoch] --> I[内側ループ K ステップ<br/>model と snapshot_model の勾配]
    I --> E[end_epoch]
    E --> S[snapshot_model ← z_s]
    S --> Q{inner_start}
    Q -- snapshot --> W[model ← z_s]
    Q -- last_iterate --> F
    W --> F[全勾配 ∇f（z_s）<br/>SVRG：g_s に設定<br/>他：近似誤差の診断]
    F --> T[テスト精度の評価・記録]
```

## 3. 内側ループの開始点（`inner_start`）

| 値 | 内容 |
|---|---|
| `last_iterate` | 既存の実装と同じ．次の内側ループを前の内側ループの最終点 $ {\mathbf w}_{s-1}^{K} $ から開始する |
| `snapshot` | 論文のAlgorithmと同じ．外側ループの終了時に `model` のパラメータを $ {\mathbf z}_{s} $ で上書きする |

最終点をスナップショットとする手法（`SVRGFinalPoint`，`NFGSVRGFinalPoint`）では，2つの値は同じ結果になる．

## 4. データの前処理とキャッシュ

CIFAR-10とImageWoofの前処理は既存の実験と同一（決定論的）である．前処理後のテンソルを
`datasets/*/cache/` に1回だけ保存し，`CachedTensorLoader` で読み出す．`CachedTensorLoader` は
長さ $ N $ の添字に対する `DataLoader(shuffle=True, generator=...)` で添字を生成するため，
ミニバッチの順序と乱数生成器の消費は既存の実装と一致する（`tests/test_e0_programs.py`）．
ImageWoofのキャッシュ（float32，約7.8GB）は `numpy.memmap` で読み出す．

## 5. 環境構築

```bash
uv venv .venv_pytorch --python 3.12
VIRTUAL_ENV=.venv_pytorch uv pip install -r requirements_pytorch_gpu.txt --index-strategy unsafe-best-match
```

実行に用いた環境：Python 3.12.15，torch 2.11.0+cu128，torchvision 0.26.0+cu128，cuDNN 9.19，Pillow 13.0.0，
NVIDIA RTX PRO 6000 Blackwell Max-Q（96GB）．ただし，E4 は別のPC（Intel Core Ultra 9 285K，CPUのみ），E6 は別のPC（NVIDIA GeForce RTX 4090），旧版のE2 は RTX 3090 で実行した．GPU が異なると，同じプログラムでも1エポック目以降の値は丸め誤差の水準で異なる．親リポジトリでは `.venv_pytorch` を親リポジトリのルートに置いている．

## 6. 実行方法

```bash
cd programs
# E0 (i) Mushroom（既定はASA-SVRGのみ．最終点の手法の確認のため3手法とも実行した）
python ex001_e0_mushroom_logistic/train.py --methods SVRG NFG_SVRG ASAI_SVRG --workers 30
# E0 (ii) CIFAR-10，(iii) ImageWoof（3手法 × 2条件 × 5シード）
python ex002_e0_cifar10_alexnet_layernorm/train.py --workers 8
python ex003_e0_imagewoof_resnet18_layernorm/train.py --workers 8
# 既存の結果との一致の確認（短い実行の例）
python ex002_e0_cifar10_alexnet_layernorm/train.py --inner-starts last_iterate --seeds 0 --epochs 3 \
    --output-root ../outputs/_verify/ex002
python compare_with_existing_logs.py --new-root ../outputs/_verify/ex002 \
    --existing-root <既存の outputs>/ex0024_cifar10_alexnet_layernorm_longrun \
    --hp-map inner_last_iterate_lr0.001_bs128_lambda0.0005_epochs3=lr0.001_bs128_normlayernorm_lambda0.0005_epochs48
# 付録B（バッチサイズ32・512，snapshot）．ImageWoofのバッチサイズ512は1プロセスで約22GBのGPUメモリを使う
python ex004_appb_cifar10_alexnet_layernorm/train.py --workers 6
python ex005_appb_imagewoof_resnet18_layernorm/train.py --batch-sizes 32 --workers 8
python ex005_appb_imagewoof_resnet18_layernorm/train.py --batch-sizes 512 --workers 3
python analysis_appb.py --existing ex004_appb_cifar10_alexnet_layernorm=<既存の outputs>/ex0024_cifar10_alexnet_layernorm_longrun \
    ex005_appb_imagewoof_resnet18_layernorm=<既存の outputs>/ex0051_imagewoof_resnet18_bs128_longrun
# E1（Mushroom，CPUのみ．最終点・ASA-SVRG・SGD の200試行と，ランダム点の SVRG・NFG-SVRG の100試行）
python ex006_e1_mushroom_rho_sampling/train.py --methods SGD SVRG NFG_SVRG ASAI_SVRG --workers 20
python ex006_e1_mushroom_rho_sampling/train.py --methods SVRG_random NFG_SVRG_random --workers 32
python analysis_e1.py   # --this-pc-root ../outputs/_verify/ex006_final_this_pc で PC 間の差も集計する
# E2（CIFAR-10．既定は NFG_SVRG_final と SVRG_average の last_iterate，各5シード）
python ex007_e2_cifar10_ablation/train.py --workers 10
# 任意の条件の例：python ex007_e2_cifar10_ablation/train.py --methods SVRG_average --inner-starts snapshot
python analysis_e2.py
# 旧版のE2（6手法 × 5シード，snapshot．別のPCで実施）
python ex007_e2_cifar10_snapshot_gradient_factorial/train.py --workers 6
python analysis_e2_factorial.py
# E4（a9a，CPUのみ．2損失 × 4手法 × 5シード = 40試行）
python ex008_e4_a9a/train.py --loss mse bce --workers 20
python analysis_e4.py --existing mse=<既存の outputs>/ex000_a9a_least_squares bce=<既存の outputs>/ex0001_a9a_logistic
# E3（逐次に実行．各試行の前に GPU のメモリ使用量が --idle-mib 以下になるまで待つ．他の学習と同時に実行しない）
python ex009_e3_imagewoof_walltime/train.py            # 5シード × 4手法（完了済みの試行は飛ばす．既定は --inner-start last_iterate）
python ex009_e3_imagewoof_walltime/train.py --methods NFG_SVRG --inner-start snapshot   # NFG-SVRG の restart（5.6節）
python analysis_e3.py   # 論文用の条件は analysis_e3.PAPER_CONDITIONS（NFG-SVRG は inner_snapshot_...）
# E5（並列に実行してよい．ImageWoof のバッチサイズ512は1プロセスで約23GBの GPU メモリを使うため並列数4とする）
python ex010_e5_sgd_epoch_average/import_reference_logs.py --existing-outputs <既存の outputs>   # 表IVの既存ログを reference/ に複写
python ex010_e5_sgd_epoch_average/train.py --settings imagewoof:128 cifar10:128 cifar10:512 --workers 10
python ex010_e5_sgd_epoch_average/train.py --settings imagewoof:512 --workers 4
python ex010_e5_sgd_epoch_average/compare_e5.py --output ../outputs/ex010_e5_sgd_epoch_average/consistency_full_runs.md
python analysis_e5.py
# E6（CIFAR-10，バッチサイズ32・512．20試行．別のPCで実施）
python ex011_e6_cifar10_final_bs32_512/train.py --workers 4
python analysis_e6.py
# E7 B（1エポックの時間．逐次に実行し，他の GPU のジョブと同時に実行しない．72試行）
python ex013_e7_epoch_time/train.py > ../outputs/_run_logs/ex013.log 2>&1
# E7 A（ImageWoof，30試行．バッチサイズ512は1プロセスで約22GBの GPU メモリを使うため並列数4とする）
python ex012_e7_imagewoof_final/train.py --workers 4
python analysis_e7.py
# E8（a9a，CPUのみ．15試行）
python ex014_e8_a9a_supplement/train.py --part all --workers 15 > ../outputs/_run_logs/ex014.log 2>&1
python analysis_e8.py
# E13 実験A（Mushroom，CPUのみ．seed 1〜4 の440試行．seed 0 は ex006 の結果を使う）と実験B（CIFAR-10，20試行）
python ex018_e13_mushroom_per_seed_constants/constants.py
python ex018_e13_mushroom_per_seed_constants/train.py --workers 30 > ../outputs/_run_logs/ex018_main.log 2>&1
python ex019_e13_collapse_grad_norm/train.py --workers 10 > ../outputs/_run_logs/ex019_main.log 2>&1
python analysis_e13.py
# ex020：ミニバッチの大きさで重み付けした ASA-SVRG（Mushroom は CPU のみで160試行，CIFAR-10 は20試行で ex002・ex004 の ASA-SVRG と比べる）
python ex020_batch_weighted_asa_svrg/mushroom/train.py --workers 20 > ../outputs/_run_logs/ex020_mushroom_main.log 2>&1
python ex020_batch_weighted_asa_svrg/cifar10/train.py --workers 10 > ../outputs/_run_logs/ex020_cifar10_main.log 2>&1
python analysis_ex020.py   # または visualize_result_ex020.ipynb を実行する
# ex021：近似誤差を監視して厳密な全勾配に切り替える ASA-SVRG（CIFAR-10，bs32 は τ ∈ {0.3, 0.5} × {restart, restart_halve}，bs128 は restart．計30試行）
python ex021_cifar10_alexnet_guarded_asa_svrg/train.py --workers 10 > ../outputs/_run_logs/ex021_main.log 2>&1
python analysis_ex021.py   # または visualize_result_ex021.ipynb を実行する
# ex022：ミニバッチ32 での学習率の掃引（CIFAR-10，η ∈ {5e-4, 2.5e-4, 1.25e-4} × {SVRG（12エポック），ASA-SVRG（18外側ループ）}．計30試行）
python ex022_cifar10_alexnet_bs32_lr_sweep/train.py --workers 10 > ../outputs/_run_logs/ex022_main.log 2>&1
python analysis_ex022.py   # または visualize_result_ex022.ipynb を実行する
# ex023：近似誤差の比が大きくなったら学習率を下げる ASA-SVRG（CIFAR-10，bs32 は τ ∈ {0.3, 0.5} × γ ∈ {0.5, 0.7}，bs128 は τ = 0.3 × γ ∈ {0.5, 0.7}．計30試行）
python ex023_cifar10_alexnet_monitored_lr_decay/train.py --workers 10 > ../outputs/_run_logs/ex023_main.log 2>&1
python analysis_ex023.py   # または visualize_result_ex023.ipynb を実行する
# ex024：制御変数の係数を近似誤差で調整する ASA-SVRG（CIFAR-10，bs32 は {lag, online} × κ ∈ {1, K}，bs128 は online × κ ∈ {1, K}．計30試行）
python ex024_cifar10_alexnet_cv_coefficient/train.py --workers 10 > ../outputs/_run_logs/ex024_main.log 2>&1
python analysis_ex024.py --sgd-bs32 <既存のoutputs>/ex0024_cifar10_alexnet_layernorm_longrun/SGD/lr0.001_bs32_normlayernorm_lambda0.0005_epochs24 \
    --sgd-bs128 <既存のoutputs>/ex0024_cifar10_alexnet_layernorm_longrun/SGD/lr0.001_bs128_normlayernorm_lambda0.0005_epochs96   # SGD の引数は省略可．または visualize_result_ex024.ipynb を実行する
# ex025：平均勾配と平均パラメータを移動平均で更新し続ける分散削減法（CIFAR-10，ミニバッチ128，窓の長さ W ∈ {0.25, 1, 4} エポック．計15試行）
python ex025_cifar10_alexnet_ema_vr/train.py --workers 15 > ../outputs/_run_logs/ex025_main.log 2>&1
python analysis_ex025.py --sgd <既存のoutputs>/ex0024_cifar10_alexnet_layernorm_longrun/SGD/lr0.001_bs128_normlayernorm_lambda0.0005_epochs96   # --sgd は省略可．または visualize_result_ex025.ipynb を実行する
# 集計と図
python analysis_e0.py
# SGD（既存のログ．パスは引数で渡す）との比較
python analysis_e0_with_sgd.py --sgd ex002_e0_cifar10_alexnet_layernorm=<既存の outputs>/ex0024_.../SGD/lr0.001_bs128_normlayernorm_lambda0.0005_epochs96 ...
# テスト
cd .. && python -m pytest -q tests
```

完了済みの条件（`log.json` と `config.json` があり，全エポックの記録があるか打ち切りで終了したもの）は
自動的にスキップされる．

## 7. ログの項目（`log.json`）

既存の項目（`epoch`，`oracle_calls`，`elapsed_time`，`train_loss`／`objective_gap`，`test_accuracy`／`accuracy`，
`approx_error`，Mushroomでは `full_grad_computations`，`grad_norm_sq`）は名前と計算方法を変えていない．
追加した項目は `test_correct`（テストデータの正解数），`omega_snapshot`・`omega_average`（画像分類のみ．$ \omega({\mathbf z}_{s}) = \sum_{k}\|{\mathbf w}_{s-1}^{k} - {\mathbf z}_{s}\|^{2} $ とその最小値．`run_config["record_omega"]=False` で無効にでき，実時間の計測ではそうする），`full_grad_norm_sq`（$ \|\nabla f({\mathbf z}_{s})\|^{2} $），
`approx_cos`（$ {\mathbf g}_{s} $ と $ \nabla f({\mathbf z}_{s}) $ のコサイン類似度），`terminated`（学習損失が
非有限となり打ち切った外側ループで `true`）である．a9a の MSE（E4）では，目的関数の項目は `objective_value`（$ f({\mathbf z}_{s}) $ の値）である．評価点はスナップショット $ {\mathbf z}_{s} $ である．
`elapsed_time` は複数の試行を並列に実行した状態での計測であり，実時間の比較には用いない．E3の `log.json` は `time_optimizer`，`time_svrg_full_grad`，`time_diagnostic`，`time_evaluation`（累積［s］）を持ち，`elapsed_time` には実時間 $ t = \mathrm{time\_optimizer} + \mathrm{time\_svrg\_full\_grad} $ を記録する．
E7 B の `log.json` は E3 と同じ時間の項目を持ち，1エポックの時間は2〜4エポック目の $ \mathrm{time\_optimizer} + \mathrm{time\_svrg\_full\_grad} $ の増分の平均とする（`ex013_e7_epoch_time/README.md`）．
E5の `log.json` は，最終点の `train_loss`，`train_accuracy`，`test_loss`，`test_accuracy`，`test_correct` と，平均点の同じ項目（接頭辞 `avg_`）を持つ．$ s = 0 $ の平均点は初期パラメータの値である．
ex024 の `log.json` は，`monitor_ratio`（$ r_{s} = \|{\mathbf g}_{s} - \nabla f({\mathbf z}_{s})\|^{2}/\|\nabla f({\mathbf z}_{s})\|^{2} $），`monitor_error_sq`，`noise_ratio`（$ \sigma_{B}^{2}/\|\nabla f({\mathbf z}_{s})\|^{2} $），`coef_mean`・`coef_min`・`coef_last`（その外側ループで使った制御変数の係数 $ c $ の平均・最小・最後）を持つ．
ex025 の `log.json` は1エポックごとの記録で，`train_loss`・`test_accuracy`・`approx_error`・`full_grad_norm_sq`・`approx_cos` は平均点 $ \bar{\mathbf z} $ と平均勾配 $ \bar{\mathbf g} $ について求め，`monitor_ratio`（$ r $），`noise_ratio`（$ \sigma_{B}^{2}/\|\nabla f(\bar{\mathbf z})\|^{2} $），`predicted_ratio`（標本誤差だけからの $ r $ の予想 $ \mathrm{noise\_ratio}\cdot(1-\beta)/(1+\beta) $），`w_train_loss`・`w_test_accuracy`（現在のパラメータ $ {\mathbf w} $ での値）を持つ．


## 8. Git管理上の注意

`datasets/`，`outputs/_verify/`，`*.pth` はGit管理外とする（`.gitignore`）．
