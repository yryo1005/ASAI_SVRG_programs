# report_086：E12 共通の軌跡でのスナップショットによる近似誤差の比較（ex017）

指示書：`実験指示E12.md`．指示：`.orders/order_086.md`．
指示書の実験A（3.1）・実験B（3.2）を実施した．第2段階（3.3）は，指示書のとおり本報告の結果を見てから決めるため，実施していない．公開版リポジトリ（`../ASA-SVRG`）には反映していない．

## 0. 要点

- Mushroom 30試行（3 ρ × 2サンプリング × 5シード，100外側ループ）と CIFAR-10 5試行（48外側ループ）の **35試行が全て完了した**．打ち切り・失敗は無い．
- 評価を加えても **SVRG の軌跡はビット単位で変わらない**ことを，本実行の前に確かめた（Mushroom：ex006 のログ，CIFAR-10：同じPCで実行した ex007・ex002 のログ）．
- **CIFAR-10**：average の E は random・final の約 1/400 であった（比の中央値 0.0027，0.0028）．average は 240 外側ループ中 238 で3つの候補の最小であった．
- **Mushroom，random reshuffling**：解に収束しきる前の外側ループでは，average は**全て**で最小であった．比の中央値は約 5e-4〜1e-3 である．
- **Mushroom，一様サンプリング**：E は雑音の部分（noise_term，約 4e-4）で決まる．このため3つの候補の E はほぼ等しく，比の中央値は1であった．
- **注意**：Mushroom は 10〜15 外側ループで解に収束し，その後の E は丸め誤差の大きさ（約 1e-30）になる．指示書の区間「$ s > 10 $」の値と，全外側ループで数えた順位の割合は，この丸め誤差で決まる．そのため，収束しきる前の外側ループだけの表を集計に加えた（`e12_summary.md` の 2'．指示書に無い追加）．
- 集計：`programs_review/outputs/e12_summary.md`．図は指示書のとおり作っていない．

## 1. 実行環境と並列数

| 項目 | 内容 |
|---|---|
| PC | Intel Xeon w7-3565X（32コア・64論理コア），メモリ 126 GB，NVIDIA RTX PRO 6000 Blackwell Max-Q（約 96 GB），WSL2 |
| ソフトウェア | torch 2.11.0+cu128（`.venv_pytorch`） |
| 並列数 | Mushroom 26，CIFAR-10 5．2つの実験を同時に実行した（2026-12-02 14:15 開始） |
| 所要時間 | Mushroom 約 38 分（14:53 終了），CIFAR-10 約 2 時間 7 分（16:22 終了） |

並列数の根拠は `consistency.md` の3節に記した．評価の分だけ1外側ループが遅くなる．Mushroom は約 10.4 s（評価の無い SVRG は約 4.6 s），CIFAR-10 は約 52.5 s であった．
本実行では同時に実行したため，Mushroom は約 11〜12 s／外側ループ，CIFAR-10 は約 2.6 分／外側ループであった．

## 2. 作ったプログラム（指示書4節）

既存のプログラムは変更していない．ex006・ex007 のプログラムを `ex017_e12_snapshot_error_fixed_trajectory/` に複製し，評価を加えた．

| ファイル | 内容 |
|---|---|
| `programs/ex017_e12_snapshot_error_fixed_trajectory/snapshot_recorder.py` | 記録器．内側ループの各ステップ（`optimizer.step` の直前）で，$ {\mathbf w}^{k} $ と確率的勾配から平均点・平均勾配 $ \bar{\mathbf g} $・random の候補・$ \omega $ の加算を保持する．任意で各 $ {\mathbf w}^{k} $ の全勾配も保持する．近似誤差と分解を計算する関数も持つ |
| `…/mushroom/{data,model,train}.py` | ex006 の複製．`train.py` に評価を加えた．random（評価の乱数で選んだ1点），random_actual（SVRG が選んだ点），final，average と，random の期待値，分解 |
| `…/cifar10/{data,model,svrg_average,e2_training,e2_runner,train}.py` | ex007 の複製．`e2_training.py` に評価を加えた．random_actual と評価の乱数で選んだ4点，final，average |
| `programs/analysis_e12.py` | 集計（`outputs/e12_summary.md`） |
| `tests/test_e12_programs.py` | テスト8件 |

軌跡を変えないための実装：

- random の候補は，学習とは別の乱数生成器 `default_rng(seed + 1000003)` で選ぶ．
- 全勾配は学習とは別のモデル（`eval_model`）で計算する．
- CIFAR-10 では，シャッフルしない評価用のローダーを別に作る．
- 記録の項目名は全て `e12_` で始める．ex007 の項目との衝突を避けるためで，重複が無いことを `assert` で確かめる．

平均点・平均勾配の逐次平均は `ASAISVRG`・`NFGSVRG` と同じ式であり，同じ軌跡で値がビット単位で一致することをテストで確かめた．
テストは全体で **248件が全て通った**（`pytest tests`，3分36秒）．

## 3. 本実行の前の確認（指示書5節）

詳細は `programs_review/outputs/ex017_e12_snapshot_error_fixed_trajectory/consistency.md` に記した．

- **軌跡**：3外側ループの比較で，次の全ての項目がビット単位で一致した．
  - Mushroom（ρ = 298.4，両サンプリング）と ex006 の保存済みのログ．
  - CIFAR-10 と，元の ex007 のプログラムを本PCで実行したログ．
  - CIFAR-10 と，ex002 の保存済みのログ（本PCで実行したもの）．
  - ex007 の保存済みのログは別の GPU で計算したため一致しない．これは report_085 と同じ理由である．
- **SVRG が選んだ点での E（`e12_E_random_actual`）を2通りに計算した結果**：
  - Mushroom：全ての外側ループで完全に一致した．
  - CIFAR-10：float32 の和の順序が違うため，相対差は確認の実行で 1.7e-7〜4.6e-7，本実行の全外側ループで最大 3.1e-6 であった．
- 最初の確認で，CIFAR-10 の項目名が ex007 の項目名と衝突していた（`omega_average`）．名前を改めてから確認をやり直した．

## 4. 本実行（指示書3.1・3.2節）

| 実験 | 条件 | 試行 | 結果 |
|---|---|---:|---|
| A：Mushroom | SVRG（random，reset），ρ = 0.5，1.0，298.4 × random reshuffling・一様サンプリング，シード0〜4，100外側ループ | 30 | 全て完了 |
| B：CIFAR-10 | AlexNet（LayerNorm），ミニバッチ128，学習率 0.001，48外側ループ，シード0〜4 | 5 | 全て完了 |

結果は `programs_review/outputs/ex017_e12_snapshot_error_fixed_trajectory/{mushroom,cifar10}/…/{シード}/{log.json,config.json}`（計 142 MB）にある．
実行ログは `programs_review/outputs/_run_logs/ex017_mushroom.log` と `ex017_cifar10.log` である．どちらにも Traceback は無い．

## 5. 結果（`programs_review/outputs/e12_summary.md`）

### 5.1 実験B：CIFAR-10

E は，シードごとの区間の中央値の5シードの平均 ± 標準誤差である．

| 区間 | random（SVRG が選んだ点） | random（5点の平均） | final | average |
|---|---:|---:|---:|---:|
| $ s \le 10 $ | 3.85e+01 ± 2.5e+01 | 3.56e+01 ± 1.4e+01 | 4.59e+01 ± 2.2e+01 | 1.82e-01 ± 5.5e-02 |
| $ s > 10 $ | 1.18e+02 ± 3.5e+00 | 1.32e+02 ± 4.2e+00 | 1.13e+02 ± 1.0e+01 | 2.90e-01 ± 1.3e-02 |

比（全外側ループ・全シードの中央値と範囲）：

| | E(avg)/E(final) | E(avg)/E(random，1点) | E(avg)/E(random，5点の平均) |
|---|---:|---:|---:|
| 全体 | 0.00266（0.00018〜0.67） | 0.00279（0.0002〜2.8） | 0.0024（0.00058〜1.1） |

- **順位**：average が最小になった外側ループは 238/240（0.992）であった．例外の2つはシード1の $ s = 1, 2 $ で，random の E が average より小さかった．
- **$ \omega $**：$ \omega $ では average が全ての外側ループで最小であった．3つの候補の順位が全て一致した割合は 0.567 であった．average が両方で最小なので，不一致は random と final の順の違いである．
- **性能（最後の外側ループ）**：average はテスト精度 0.7194 ± 0.0045 であった．これは final の 0.7124 と random_actual の 0.7102 より高い．学習損失も average が最も小さかった．

### 5.2 実験A：Mushroom

**収束しきる前の外側ループだけでの比較**（`e12_summary.md` の 2'）．random（1点）と final の snapshot_term がともに 1e-20 を超える外側ループだけを使った．

| 条件 | 外側ループ数（シード0〜4） | E(avg)/E(final) | E(avg)/E(random，1点) | E(avg)/E(random，期待値) | average が最小 | ω の順と一致 |
|---|---|---:|---:|---:|---:|---:|
| ρ = 0.5，RR | 6, 6, 8, 6, 7 | 0.00051 | 0.00048 | 0.00014 | 1.000 | 0.727 |
| ρ = 1，RR | 7, 6, 7, 7, 7 | 0.00102 | 0.00103 | 0.00014 | 1.000 | 0.824 |
| ρ = 298.4，RR | 9, 9, 9, 9, 11 | 0.00051 | 0.00047 | 0.00020 | 1.000 | 0.809 |
| ρ = 0.5，一様 | 6, 6, 8, 8, 8 | 1 | 1 | 1 | 0.389 | 0.250 |
| ρ = 1，一様 | 6, 6, 7, 7, 8 | 1 | 1 | 1 | 0.382 | 0.294 |
| ρ = 298.4，一様 | 8, 9, 9, 9, 10 | 1 | 1 | 1 | 0.400 | 0.311 |

（比は中央値．範囲は `e12_summary.md` に記した．RR は random reshuffling である．）

**分解（$ s \le 10 $，5シードの平均）**：

| 条件 | noise_term | snapshot_term（random） | snapshot_term（final） | snapshot_term（average） |
|---|---:|---:|---:|---:|
| ρ = 298.4，RR | 5.19e-13 | 1.36e-09 | 3.10e-10 | 9.45e-18 |
| ρ = 298.4，一様 | 3.67e-04 | 8.20e-11 | 2.64e-11 | 3.00e-21 |

- random reshuffling では，random・final の E のほぼ全てが snapshot_term である（$ s \le 10 $ の中央値で割合 1.0）．average の E のほぼ全ては noise_term である．
- 一様サンプリングでは，noise_term（約 4e-4）が snapshot_term より8桁以上大きい．そのため E は候補によらずほぼ等しく，最小になる候補は外側ループごとに変わる．
- $ s > 10 $ の E は，全ての候補で 1e-30 の水準である（丸め誤差）．random reshuffling では，この区間の average の E は random・final の約 3.7 倍である．全外側ループで数えた「average が最小」の割合（0.11〜0.15）は，この区間の値で決まっている．
- 候補の点そのものの目的関数誤差とテスト精度は，最後の外側ループで全ての候補が同じであった（解に収束しているため）．

## 6. 所見

### 6.1 事実

- **CIFAR-10**：同じ軌跡・同じ $ \bar{\mathbf g} $ で，average の E は random・final より2〜3桁小さい．これは 240 外側ループ中 238 で成り立った．$ s > 10 $ の区間では，最大の比でも 0.042 であった．
- **Mushroom，random reshuffling**：収束しきる前は，average が全ての外側ループで最小である．E(avg) は noise_term とほぼ等しい．
- **Mushroom，一様サンプリング**：E は noise_term で決まり，スナップショットの選び方はほぼ影響しない（比 1）．
- **$ \omega $ との対応**：$ \omega $ の順で average が最小になることと，E で average が最小になることは，CIFAR-10 と Mushroom の random reshuffling（収束前）でよく合う．3つの順位の全てが一致する割合は 0.57〜0.82 である．random と final の間の順は，$ \omega $ ではあまり当てられない．

### 6.2 推測

- 指示書8節の見込みどおり，Mushroom の average の snapshot_term は，random・final より 8〜14 桁小さい．凸で最適解に近い領域では，average の効果は「snapshot_term がほぼ0」という形で現れていると考える．
- 非凸の CIFAR-10 でも E(avg) が2〜3桁小さいことから，average の利点は2次関数に近い局所的な振る舞いだけでは説明しきれない可能性がある．ただし，CIFAR-10 では分解（各 $ {\mathbf w}^{k} $ の全勾配）を計算していない．そのため，E(avg) の内訳（雑音と snapshot_term）は分からない．
- 一様サンプリングで average が利点を持たないのは，同じ点・同じミニバッチでも $ \bar{\mathbf g} $ 自体が ${\mathbf m}$ から雑音でずれるためと考える．random reshuffling では1外側ループで全ての標本を1回ずつ使うため，この雑音が小さい．

## 7. 第2段階（指示書3.3）について：判断を依頼する点

第2段階は実施していない．判断の材料として次を挙げる．

- 第2段階の目的は，NFG-SVRG（random，reset）・ASA-SVRG（average，reset）・SVRG（random，continue）の軌跡でも同じ結果になるかを確かめることである．CIFAR-10 で average の優位がほぼ全ての外側ループで2〜3桁と大きいため，軌跡を変えても順位が変わる可能性は低いと推測する．
- 実施する場合は，Mushroom の random reshuffling は収束前の外側ループが6〜11個しかない．比較の材料を増やすには，CIFAR-10 か，Mushroom の収束前の区間に絞った集計が有効と考える．
- 実施の費用の目安（本PC）：CIFAR-10 は1軌跡あたり5試行で約2時間（5並列），Mushroom は1軌跡あたり30試行で約40分（26並列）である．

## 8. 成果物

| ファイル | 内容 |
|---|---|
| `programs_review/outputs/e12_summary.md` | 集計（指示書6節．2' は追加） |
| `programs_review/outputs/ex017_e12_snapshot_error_fixed_trajectory/consistency.md` | 本実行の前の確認 |
| `programs_review/outputs/ex017_e12_snapshot_error_fixed_trajectory/{mushroom,cifar10}/` | 試行のログ（35試行．`log.json`，`config.json`） |
| `programs_review/outputs/_run_logs/ex017_mushroom.log`，`ex017_cifar10.log`，`ex017_verify.log` | 実行ログ |
| `programs_review/programs/ex017_e12_snapshot_error_fixed_trajectory/`，`programs/analysis_e12.py`，`tests/test_e12_programs.py` | 作ったプログラム |

`outputs/_verify/ex017/` は確認用であり，Git の管理外である（zip にも入れていない）．

## 9. 統合時の注意・未解決の論点

- **区間の定義**：Mushroom では，指示書の区間「$ s > 10 $」は丸め誤差の区間にほぼ等しい．図を作るときは，収束前の外側ループに絞ることを勧める．縦軸を対数にすると，1e-30 の水準が見える．
- **閾値 1e-20**：2' の閾値は本報告で決めた値である．
- **CIFAR-10 の軌跡**：本実行は本PCの GPU で計算した．ex007 の保存済みのログ（RTX 3090）とは軌跡が一致しない（`consistency.md`）．
- `programs_review/document.md` には，E9 以降をまだ反映していない．
- 公開版リポジトリ（`../ASA-SVRG`）には反映していない（指示のとおり）．

## 10. 成果物の zip

`E12_results.zip`（リポジトリのルート，約 1.4 MB）．展開先はリポジトリのルートである．
学習済みの重み（`best_model.pth`，Git の管理外）は入れていない．

`unzip -l E12_results.zip` の一覧（試行ごとの `log.json`・`config.json` とディレクトリの項目は，下の数にまとめた）：

```text
.orders/order_086.md
.reports/report_086.md
実験指示E12.md
programs_review/programs/ex017_e12_snapshot_error_fixed_trajectory/snapshot_recorder.py
programs_review/programs/ex017_e12_snapshot_error_fixed_trajectory/cifar10/{model,data,e2_training,e2_runner,svrg_average,train}.py
programs_review/programs/ex017_e12_snapshot_error_fixed_trajectory/mushroom/{model,data,train}.py
programs_review/programs/analysis_e12.py
programs_review/tests/test_e12_programs.py
programs_review/outputs/e12_summary.md
programs_review/outputs/ex017_e12_snapshot_error_fixed_trajectory/consistency.md
programs_review/outputs/_run_logs/ex017_cifar10.log，ex017_mushroom.log，ex017_verify.log
（このほか log.json 35 件，config.json 35 件，ディレクトリの項目 50 件．計 140 項目）
```
