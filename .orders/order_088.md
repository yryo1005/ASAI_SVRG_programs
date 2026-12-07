# order_088：ミニバッチの大きさで重み付けした ASA-SVRG の実装と実験（ex020）

## ユーザーの指示

> @"3fcb184c-_____2026B.pdf" 別件としてこの手法を実装して実験してみてください

添付の資料（スライド227〜229）の内容：

- スライド227：ASA-SVRG（Algorithm）．$ \bar{\mathbf g}_{s}^{k+1} \leftarrow \frac{k}{k+1}\bar{\mathbf g}_{s}^{k} + \frac{1}{k+1}\nabla f_{n_{s}^{k}}({\mathbf w}_{s}^{k}) $ はイテレーションごとに1件のデータを学習する（オンライン学習を前提とする）．
- スライド228：ASA-SVRG の問題点．ミニバッチ学習で $ {\mathbf g}_{s+1} $ が平均勾配にならない．データ数4，ミニバッチサイズ3 の例では，2イテレーション目（1件）の勾配が $ {\mathbf g}_{s+1} $ の 1/2 を占める．
- スライド229：改良した Algorithm．$ n^{k+1} \leftarrow n^{k} + |{\mathcal B}_{s}^{k}| $，$ \bar{\mathbf g}_{s}^{k+1} \leftarrow \bar{\mathbf g}_{s}^{k} + |{\mathcal B}_{s}^{k}| \nabla f_{{\mathcal B}_{s}^{k}}({\mathbf w}_{s}^{k}) $，$ {\mathbf g}_{s+1} \leftarrow \bar{\mathbf g}_{s}^{K}/n^{K} $．$ \bar{\mathbf z} $ の更新と修正勾配は変えない．

## 解釈

- 「別件」：論文の改訂（E13 まで）とは別の検討として扱う．既存のプログラム・出力・論文の数値は変更しない．公開版リポジトリ（`../ASA-SVRG`）にも反映しない．
- 実装：スライド229 の Algorithm を新しい Optimizer（`ASASVRGBatchWeighted`）として実装する．$ \bar{\mathbf z} $ の更新は既存の ASA-SVRG と同じく等しい重みとする（スライドのとおり）．
- 既存の実装は `drop_last=False` のため，最後のミニバッチだけがデータ数の余りの大きさになる．この場合に元の ASA-SVRG と改良版の差が出る．全てのミニバッチが同じ大きさなら，両者は数学的に一致する．
- 実験（番号 ex020，順序は本PCの次の空き番号）：
  1. **Mushroom（凸，CPU）**：ミニバッチ学習の内側ループを新しく書き，ミニバッチサイズ 32，128，512，2048（$ N = 7311 $ の余りはそれぞれ 15，15，143，1167）で，元の ASA-SVRG と改良版を比べる．random reshuffling，seed 0〜4，100外側ループ，seed ごとの定数（E13 と同じ），$ \eta = 0.99/(3L) $．内側ループの開始点は snapshot（reset）と last_iterate（continue）．評価は目的関数誤差，近似誤差 $ \|{\mathbf g}_{s} - \nabla f({\mathbf z}_{s})\|^{2} $，テスト精度．
  2. **CIFAR-10（AlexNet，LayerNorm，GPU）**：論文と同じ条件（学習率 0.001，$ \lambda = 5\times10^{-4} $，ミニバッチ128 は48外側ループ・両開始点，ミニバッチ32 は12外側ループ，512 は192外側ループ・snapshot）で改良版を実行し，既存の ASA-SVRG の試行（ex002，ex004，本PCで計算）と比べる．
- 集計：`programs/analysis_ex020.py`，`visualize_result_ex020.ipynb`，図は `outputs/ex020_…/figures/`．
- 報告：`.reports/report_088.md`．Git のコミットはしない．
