# order_093：平均勾配と平均パラメータを移動平均で更新し続ける分散削減（ex025）

## ユーザーの指示（チャット）

「これまでの議論を一旦忘れて，平均勾配と平均パラメータを移動平均で常に更新し続けるのはどう？インナーループとアウターループの考えを無くのが目的」

（案の検討の後）「一旦1でASAがうまくいってる条件でやりましょう．2はメモリに入れておいてください」

「1」は移動平均版，「2」は STORM 型の再帰的推定である．2 はメモリ（`idea-storm-loopless.md`）に記録し，本 order では実施しない．

## 解釈

### 手法

内側・外側ループの区切りをなくし，毎ステップ $ t $ で次を行う．$ {\mathbf w}_{t} $ は現在のパラメータ，$ {\mathcal B}_{t} $ はミニバッチ，$ \eta $ は学習率，$ \beta \in (0, 1) $ は移動平均の減衰率である．

$$
{\mathbf v}_{t} = \nabla f_{{\mathcal B}_{t}}({\mathbf w}_{t}) - \nabla f_{{\mathcal B}_{t}}(\bar{\mathbf z}_{t-1}) + \bar{\mathbf g}_{t-1},\quad
{\mathbf w}_{t+1} = {\mathbf w}_{t} - \eta\,{\mathbf v}_{t}
$$

$$
\tilde{\mathbf z}_{t} = \beta\tilde{\mathbf z}_{t-1} + (1-\beta){\mathbf w}_{t},\quad
\tilde{\mathbf g}_{t} = \beta\tilde{\mathbf g}_{t-1} + (1-\beta)\nabla f_{{\mathcal B}_{t}}({\mathbf w}_{t}),\quad
\bar{\mathbf z}_{t} = \frac{\tilde{\mathbf z}_{t}}{1-\beta^{t}},\quad \bar{\mathbf g}_{t} = \frac{\tilde{\mathbf g}_{t}}{1-\beta^{t}}
$$

- $ \bar{\mathbf z} $ と $ \bar{\mathbf g} $ は同じ重みの移動平均なので，線形近似で $ \bar{\mathbf g} \approx \nabla f(\bar{\mathbf z}) $ となる（ASA-SVRG が平均点をスナップショットにするのと同じ理屈）．
- 制御点 $ \bar{\mathbf z}_{t-1} $ と $ \bar{\mathbf g}_{t-1} $ は現在のミニバッチを含まない．初期値は $ \tilde{\mathbf z}_{0} = \tilde{\mathbf g}_{0} = {\mathbf 0} $ とし，最初のステップは $ \bar{\mathbf z}_{0} = {\mathbf w}_{0} $，$ \bar{\mathbf g}_{0} = {\mathbf 0} $ とする（$ 1-\beta^{t} $ による補正は Adam と同じ）．
- 1ステップに勾配を2回計算する．ASA-SVRG と同じく，1エポック（$ K = \lceil N/B \rceil $ ステップ）を $ 2N $ と数える．
- $ \beta $ は移動平均の窓の長さ（$ 1/(1-\beta) $ ステップ）をエポック数 $ W $ で指定して決める：$ 1-\beta = 1/(WK) $．

### 予想（検証する）

ASA-SVRG の全勾配の推定は，1エポックで全データをちょうど1回ずつ使うので標本誤差がない．移動平均版はこれを失う．ミニバッチ勾配の分散 $ \sigma_{B}^{2} $ が全勾配のノルムの2乗の約 250〜320 倍（ex024）なので，標本誤差だけで誤差の比は $ r \approx (\sigma_{B}^{2}/\|\nabla f\|^{2})(1-\beta)/(1+\beta) $ 程度と見積もられる．$ W = 1 $ で 0.3〜0.4 程度になり，ASA-SVRG（0.1〜0.3）より大きいと予想する．窓を長くすると，古い点の勾配が混ざる誤差が増える．

### 実験

- CIFAR-10・AlexNet（LayerNorm），ミニバッチ128，学習率 $ 10^{-3} $，$ \lambda = 5\times10^{-4} $，seed 0〜4．ASA-SVRG がうまくいく条件（ex002）である．
- 窓の長さ $ W \in \{0.25, 1, 4\} $ エポック，48エポック（#grad/N = 96）．計15試行．
- 1エポックごとに評価する．$ \bar{\mathbf z} $ で学習損失・テスト精度・全勾配（誤差の比 $ r = \|\bar{\mathbf g} - \nabla f(\bar{\mathbf z})\|^{2}/\|\nabla f(\bar{\mathbf z})\|^{2} $，コサイン類似度）・$ \sigma_{B}^{2}/\|\nabla f(\bar{\mathbf z})\|^{2} $ と上の予想値を記録し，$ {\mathbf w} $ で学習損失・テスト精度を記録する．
- 比較：ex002 の SVRG・ASA-SVRG，ex020 の重み付き ASA-SVRG（ASA-SVRG は内側ループの開始点 snapshot と last_iterate．移動平均版は w を平均点に戻さないので last_iterate に近い），既存の SGD のログ（`programs_review/` の外，引数で指定）．

### 番号と制約

- 番号は order_093・ex025・report_093 とする．
- 既存のプログラム・出力・テストは変更しない．`data.py`，`model.py` は ex024 から複製する．
- 公開版リポジトリには反映しない．git の操作はしない．
