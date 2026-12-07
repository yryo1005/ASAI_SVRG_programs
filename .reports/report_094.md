# report_094：STORM 型の分散削減法の形（設計の整理）

指示：`.orders/order_094.md`．本報告は手法の形と実験計画をまとめたものであり，実験は行っていない．数値のうち ex024・ex025 の測定値は事実である．それ以外の見積もりは推論として示す．

## 0. 要点

- Stochastic Recursive Momentum（STORM，Cutkosky & Orabona，NeurIPS 2019）は，次の再帰式で勾配の推定 $ {\mathbf d}_{t} $ を更新し，$ {\mathbf w}_{t+1} = {\mathbf w}_{t} - \eta\,{\mathbf d}_{t} $ とする．

$$
{\mathbf d}_{t} = \nabla f_{{\mathcal B}_{t}}({\mathbf w}_{t}) + (1-\alpha)\bigl({\mathbf d}_{t-1} - \nabla f_{{\mathcal B}_{t}}({\mathbf w}_{t-1})\bigr)
$$

- 制御点は**1ステップ前の点** $ {\mathbf w}_{t-1} $，全勾配の推定は**直前の推定 $ {\mathbf d}_{t-1} $ そのもの**である．スナップショットも内側・外側ループもなく，全勾配を計算することもない．1ステップの勾配の計算は2回（同じミニバッチで $ {\mathbf w}_{t} $ と $ {\mathbf w}_{t-1} $）で，ASA-SVRG と同じである．
- ex025 の移動平均版は，窓が長いと古い点の勾配による誤差が，短いと標本誤差が大きくなり，ミニバッチ128 でも全試行が発散した．STORM 型は制御点が1ステップ前なので，差 $ \nabla f_{\mathcal B}({\mathbf w}_{t}) - \nabla f_{\mathcal B}({\mathbf w}_{t-1}) $ は1ステップ分の移動だけで決まり，古い点の勾配による誤差が積み重ならない．残るのは $ \alpha $ による標本誤差と，1ステップの移動による誤差の取り合いで，$ \alpha $ で調整する．
- 既存の実装では，`vr_image_training.iteration` の `snapshot_model` に $ {\mathbf w}_{t-1} $ を持たせれば，学習ループを変えずに実現できる．
- 実験計画の案（ex026）：CIFAR-10・AlexNet（LayerNorm），ミニバッチ128 と 32，$ \alpha $ の掃引．$ \alpha = 1 $（SGD と同じ更新で勾配の計算が2倍）を基準とし，誤差の比を毎エポック記録する．

## 1. 更新式と導き方

### 1.1 SARAH・SPIDER から STORM へ

SARAH（Nguyen ら，2017）と SPIDER（Fang ら，2018）は，同じ再帰式で $ \alpha = 0 $ としたものである．

$$
{\mathbf d}_{t} = \nabla f_{{\mathcal B}_{t}}({\mathbf w}_{t}) - \nabla f_{{\mathcal B}_{t}}({\mathbf w}_{t-1}) + {\mathbf d}_{t-1}
$$

$ \alpha = 0 $ では誤差が減衰せず積み重なる．そのため一定のステップごとに全勾配（または大きなバッチ）で $ {\mathbf d} $ をリセットする必要があり，ループが残る．STORM は $ {\mathbf d}_{t-1} $ の項に $ (1-\alpha) $ をかけ，誤差を毎ステップ減衰させることでリセットをなくした．式を整理すると次のようになる．

$$
{\mathbf d}_{t} = \underbrace{(1-\alpha){\mathbf d}_{t-1} + \alpha\,\nabla f_{{\mathcal B}_{t}}({\mathbf w}_{t})}_{\text{モーメンタム（勾配の移動平均）}} + \underbrace{(1-\alpha)\bigl(\nabla f_{{\mathcal B}_{t}}({\mathbf w}_{t}) - \nabla f_{{\mathcal B}_{t}}({\mathbf w}_{t-1})\bigr)}_{\text{補正項}}
$$

- 補正項がなければ，勾配の移動平均（モーメンタム）である．補正項は，同じミニバッチで測った「1ステップで勾配がどれだけ変わったか」を足し，移動平均が古い点の勾配を含むことによる遅れを打ち消す．
- $ \alpha = 1 $ では $ {\mathbf d}_{t} = \nabla f_{{\mathcal B}_{t}}({\mathbf w}_{t}) $ となり，SGD と同じ更新になる（ただし $ {\mathbf w}_{t-1} $ での勾配を無駄に計算する）．$ \alpha = 0 $ では SARAH・SPIDER である．

### 1.2 原論文の学習率

原論文では，学習率と $ \alpha $ を勾配のノルムの累積から決める適応的な形（$ \eta_{t} \propto (w + \sum_{i \le t}\|\nabla f_{{\mathcal B}_{i}}({\mathbf w}_{i})\|^{2})^{-1/3} $，$ \alpha_{t} = c\,\eta_{t-1}^{2} $）を用いている．確率的勾配の分散と勾配の変化の滑らかさについての仮定のもとで，$ \|\nabla f\| \le \epsilon $ に達するまでの勾配の計算回数が $ \tilde O(\epsilon^{-3}) $ になる．大きなバッチやループを使う SPIDER と同じ次数を，ループなしで達成するのが主な主張である．本プロジェクトの比較では，既存の実験と揃えるため，**学習率 $ \eta $ と $ \alpha $ は定数**とする．

### 1.3 深層学習での例

MARS（Yuan ら，2024）は，同じ形の補正項をつけた勾配を AdamW などの前処理付きの更新に入れ，大規模な言語モデルの学習で用いている．補正項の大きさを係数で調整し，補正後の勾配のノルムをクリップしている．式の細部（係数の定義，クリップの位置）は実装の前に原論文で確認する．

## 2. 既存の手法との対応

表1：各手法の制御点と全勾配の推定（$ {\mathbf a} = \nabla f_{\mathcal B}({\mathbf w}_{t}) $，$ {\mathbf b} = \nabla f_{\mathcal B}(\text{制御点}) $．更新方向は $ {\mathbf a} - {\mathbf b} + (\text{全勾配の推定}) $ の形）

| 手法 | 制御点 | 全勾配の推定 | 1ステップの勾配の計算 | ループ | 追加のメモリ |
|---|---|---|---|---|---|
| SGD | なし | なし | 1回 | なし | なし |
| SVRG | スナップショット $ {\mathbf z}_{s} $ | 厳密な $ \nabla f({\mathbf z}_{s}) $（外側ループごとに $ N $ 回） | 2回 | あり | $ {\mathbf z} $，$ \nabla f({\mathbf z}) $ |
| ASA-SVRG | 前の外側ループの平均点 $ \bar{\mathbf z}_{s} $ | 前の外側ループの勾配の平均 $ {\mathbf g}_{s} $ | 2回 | あり | $ {\mathbf z} $，$ {\mathbf g} $ ほか |
| 移動平均版（ex025） | パラメータの移動平均 $ \bar{\mathbf z}_{t-1} $ | 勾配の移動平均 $ \bar{\mathbf g}_{t-1} $ | 2回 | なし | $ \tilde{\mathbf z} $，$ \tilde{\mathbf g} $ |
| STORM 型 | 1ステップ前の点 $ {\mathbf w}_{t-1} $ | 直前の推定 $ (1-\alpha){\mathbf d}_{t-1} $ と $ \alpha\,{\mathbf a} $ | 2回 | なし | $ {\mathbf w}_{t-1} $，$ {\mathbf d} $ |

STORM 型の更新方向は，表1の形に合わせると $ {\mathbf a} - (1-\alpha){\mathbf b} + (1-\alpha){\mathbf d}_{t-1} $ である．制御変数に係数 $ c = 1-\alpha $ をかけた形であり，ex024 の係数付きの更新と同じ構造である．

## 3. 誤差の再帰式と $ \alpha $ の目安

### 3.1 誤差の再帰式

推定の誤差を $ {\mathbf e}_{t} = {\mathbf d}_{t} - \nabla f({\mathbf w}_{t}) $ とする．ミニバッチ勾配の雑音を $ \boldsymbol\xi_{t}({\mathbf w}) = \nabla f_{{\mathcal B}_{t}}({\mathbf w}) - \nabla f({\mathbf w}) $ と書くと，次が成り立つ．

$$
{\mathbf e}_{t} = (1-\alpha){\mathbf e}_{t-1} + \alpha\,\boldsymbol\xi_{t}({\mathbf w}_{t}) + (1-\alpha)\bigl(\boldsymbol\xi_{t}({\mathbf w}_{t}) - \boldsymbol\xi_{t}({\mathbf w}_{t-1})\bigr)
$$

- 第1項：前の誤差は毎ステップ $ (1-\alpha) $ 倍に減衰する．ループやリセットがいらない理由である．
- 第2項：標本誤差．大きさは $ \alpha^{2}\sigma_{B}^{2} $（$ \sigma_{B}^{2} $ はミニバッチ勾配の分散のトレース）．
- 第3項：1ステップの移動による誤差．同じミニバッチで2点の勾配の差をとるので，大きさはおおよそ1ステップの移動量 $ \eta\|{\mathbf d}_{t-1}\| $ の2乗に比例する．これを $ \delta^{2} $ と書く．

ミニバッチが独立と近似すると，定常状態の誤差は次のようになる（推論）．

$$
{\mathbb E}\|{\mathbf e}\|^{2} \approx \frac{\alpha^{2}\sigma_{B}^{2} + (1-\alpha)^{2}\delta^{2}}{1-(1-\alpha)^{2}} \approx \frac{\alpha}{2}\sigma_{B}^{2} + \frac{\delta^{2}}{2\alpha}\quad(\alpha \ll 1)
$$

標本誤差は $ \alpha $ に比例して減り，移動による誤差は $ 1/\alpha $ に比例して増える．両者が釣り合うのは $ \alpha^{*} \approx \delta/\sigma_{B} $ で，このとき $ {\mathbb E}\|{\mathbf e}\|^{2} \approx \sigma_{B}\delta $ である．

### 3.2 移動平均版（ex025）との違い

- 移動平均版の古い点の勾配による誤差は，平均する点の広がり（窓の長さ程度の移動量）の2乗で決まる．窓を長くするほど大きくなった（report_093 の 4 節）．
- STORM 型の移動による誤差は1ステップの移動量で決まる．$ 1/\alpha $ ステップ分の補正の和が残るが，各補正は同じミニバッチの2点の差で測るので，移動平均のように古い点の勾配が補正されずに混ざることはない．
- 標本誤差の大きさは両者で同じ形（$ \alpha/2 $ と $ (1-\beta)/(1+\beta) $）である．STORM 型の利点は，標本誤差を減らすために $ \alpha $ を小さくしても，移動平均版ほど古い点の勾配による誤差が増えない点にある．

### 3.3 測定値からの $ \alpha $ の目安（推論）

ex025 の測定では，誤差の比の分母に当たる $ \sigma_{B}^{2}/\|\nabla f\|^{2} $ が，ミニバッチ128 で訓練の初めに約5，エポック24で約350であった（ex024 のミニバッチ32 では 250〜320）．標本誤差だけで誤差の比 $ r = \|{\mathbf e}\|^{2}/\|\nabla f\|^{2} $ を 0.2 以下にするには，次が必要になる．

$$
\frac{\alpha}{2}\cdot\frac{\sigma_{B}^{2}}{\|\nabla f\|^{2}} \le 0.2 \quad\Rightarrow\quad \alpha \le \frac{0.4}{350} \approx 10^{-3}
$$

$ \alpha = 10^{-3} $ は，誤差の減衰に約1000ステップかかることを意味する（ミニバッチ128 の約2.5エポック）．このとき移動による誤差 $ \delta^{2}/(2\alpha) $ が十分小さいかは，$ \delta $ を測らないと分からない．$ \delta^{2} $ に当たる $ \|\nabla f_{\mathcal B}({\mathbf w}_{t}) - \nabla f_{\mathcal B}({\mathbf w}_{t-1})\|^{2} $ は，STORM 型が毎ステップ計算する量から追加コストなしで記録できる．

- 訓練の初め（分散の比が約5）なら，$ \alpha \approx 0.1 $ でも標本誤差だけの比は 0.25 程度である．訓練の後半には $ \alpha $ を小さくする必要がある．ex025 と同じく，定数の $ \alpha $ では訓練の全体で釣り合わない可能性がある．
- そのため，$ \alpha $ を訓練の進行に合わせて下げる（原論文のように $ \eta $ と結びつける，または分散の比から決める）変種も候補になる．

## 4. 既存の実装での実現方法

`programs_review/programs/common/vr_image_training.py` の `iteration` は，同じミニバッチで `model` と `snapshot_model` の勾配を計算して `optimizer.step(grad_at_snapshot)` を呼ぶ．STORM 型では次の対応で実現できる．

| 既存の実装 | STORM 型 |
|---|---|
| `model` | 現在の点 $ {\mathbf w}_{t} $ |
| `snapshot_model` | 1ステップ前の点 $ {\mathbf w}_{t-1} $（ステップの最後に $ {\mathbf w}_{t} $ を書き込む） |
| `grad_at_snapshot` | $ \nabla f_{{\mathcal B}_{t}}({\mathbf w}_{t-1}) $ |
| 最適化器の状態 | $ {\mathbf d} $ |

最適化器の1ステップの処理は次のとおりである．ex025 の `EMAVarianceReduced` と同じく `torch._foreach_*` でまとめて行う．

1. $ {\mathbf d} \leftarrow (1-\alpha)({\mathbf d} - {\mathbf b}) + {\mathbf a} $（$ {\mathbf a} $ は `.grad`，$ {\mathbf b} $ は `grad_at_snapshot`）．
2. `snapshot_model` に現在の $ {\mathbf w}_{t} $ を書き込む．
3. $ {\mathbf w} \leftarrow {\mathbf w} - \eta\,{\mathbf d} $．

初期値は $ {\mathbf w}_{-1} = {\mathbf w}_{0} $（このとき $ {\mathbf a} = {\mathbf b} $），$ {\mathbf d}_{-1} = {\mathbf 0} $ とする．すると $ {\mathbf d}_{0} = {\mathbf a}_{0} $ となり，最初のステップは SGD と同じになる．

記録は ex025 と同じく1エポックごとに行う．項目は次のとおりである．

- 現在の点 $ {\mathbf w} $ での学習損失・テスト精度．
- 診断用の全勾配 $ \nabla f({\mathbf w}) $ と誤差の比 $ r = \|{\mathbf d} - \nabla f({\mathbf w})\|^{2}/\|\nabla f({\mathbf w})\|^{2} $．
- 分散の比 $ \sigma_{B}^{2}/\|\nabla f\|^{2} $．
- そのエポックの $ \|{\mathbf a} - {\mathbf b}\|^{2} $ の平均（$ \delta^{2} $ の測定値）．

## 5. 実験計画の案（ex026）

- 条件：CIFAR-10・AlexNet（LayerNorm），学習率 $ 10^{-3} $（一定），$ \lambda = 5\times10^{-4} $，seed 0〜4．
- ミニバッチ128（48エポック，#grad/N = 96）と32（18エポック，#grad/N = 36）．
- $ \alpha \in \{1, 0.1, 0.01, 0.001\} $．$ \alpha = 1 $ は SGD と同じ更新を勾配2倍のコストで行うもので，実装の確認と基準を兼ねる．
- 比較：既存の SGD（`programs_review/` の外のログ），ASA-SVRG（snapshot と last_iterate），ex025 の移動平均版．
- 検証すべき点：
  - 発散しないか．特にミニバッチ32 で，ASA-SVRG の系統の手法がこれまで崩れた条件である．
  - 誤差の比 $ r $ が 3.1 節の見積もり $ \frac{\alpha}{2}\cdot\frac{\sigma_{B}^{2}}{\|\nabla f\|^{2}} + \frac{\delta^{2}}{2\alpha\|\nabla f\|^{2}} $ と合うか．
  - #grad/N をそろえたときに SGD を上回るか．ex024 の結論では，ASA-SVRG の系統はミニバッチ32 で全勾配の推定が分散の削減に使えるほど正確でなく，SGD に近づくことで安定した．STORM 型も $ \alpha $ が大きいときは SGD に近く，勾配の計算が2倍の分だけ不利である．分散の削減で上回れるかが最大の論点である．

## 6. 位置づけと注意

- STORM 型は ASA-SVRG の改良ではなく，別の手法である．ASA-SVRG の核である「1エポックで全データをちょうど1回使い，全勾配をタダで得る」構造を使わない．論文の主張に入れる場合は，関連手法との比較として扱うのが自然である．
- 1ステップ前の点での勾配を同じミニバッチで計算するので，Batch Normalization のようにミニバッチの統計に依存する層があると2点の勾配の差に余分な揺らぎが入る．今回のモデルは LayerNorm なので問題にならない．
- 本報告の誤差の見積もり（3 節）は独立性などの近似に基づく推論であり，実験で確かめていない．

## 7. 未確認の点・今後

- 1.3 節の MARS の式の細部は原論文で確認していない．
- 3.3 節の $ \delta^{2} $ の大きさは未測定である．ex026 で記録すれば，$ \alpha $ の最適値の見積もり $ \alpha^{*} \approx \delta/\sigma_{B} $ を確かめられる．
- $ \alpha $ を訓練の進行に合わせて下げる変種と，原論文の適応的な学習率は，定数の $ \alpha $ の結果を見てから検討する．
- ex026 を実施する場合，番号は order_095・ex026・report_095 とする．
