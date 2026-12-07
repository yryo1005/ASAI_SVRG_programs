r"""
近似誤差を監視して厳密な全勾配に切り替える ASA-SVRG（`ASASVRGGuarded`）の実装．

ASA-SVRG は内側ループの各ステップで，同じミニバッチについてスナップショット点 $ {\mathbf z}_{s} $ での勾配
$ \nabla f_{{\mathcal B}_{s}^{k}}({\mathbf z}_{s}) $ を計算している．本実装はこれをミニバッチの大きさで重み付けして足し合わせ，

$$
\bar{\mathbf h}_{s} = \frac{1}{n^{K}}\sum_{k=0}^{K-1}|{\mathcal B}_{s}^{k}|\,\nabla f_{{\mathcal B}_{s}^{k}}({\mathbf z}_{s}) = \nabla f({\mathbf z}_{s})
$$

を追加の勾配計算なしに得る（1エポックで全データを1回ずつ使うため，右辺は厳密な全勾配である）．
外側ループの終わりに，その外側ループで使った $ {\mathbf g}_{s} $ の誤差 $ {\mathbf e}_{s} = {\mathbf g}_{s} - \bar{\mathbf h}_{s} $ と
比 $ r_{s} = \|{\mathbf e}_{s}\|^{2}/\|\bar{\mathbf h}_{s}\|^{2} $ を求める．

- $ r_{s} \le \tau $ なら受理する（`accept`）．ex020 の重み付き ASA-SVRG と同じく
  $ {\mathbf z}_{s+1} = \bar{\mathbf z}_{s}^{K} $，$ {\mathbf g}_{s+1} = \bar{\mathbf g}_{s}^{K}/n^{K} $ とする．
- $ r_{s} > \tau $ なら棄却する（`reject`）．スナップショット $ {\mathbf z}_{s} $ はそのままにし，
  $ {\mathbf g}_{s} \leftarrow \bar{\mathbf h}_{s} $（厳密な全勾配）とする．学習ループはパラメータを外側ループの開始点に戻し，
  同じ外側ループをやり直す．やり直しの補正勾配は SVRG と同じ $ \nabla f_{\mathcal B}({\mathbf w}) - \nabla f_{\mathcal B}({\mathbf z}_{s}) + \nabla f({\mathbf z}_{s}) $ になる．

判定（$ \tau $ との比較）と学習率の変更は学習ループが行い，本クラスは統計量の計算と状態の更新だけを行う．
ミニバッチの大きさの扱いは ex020 の `ASASVRGBatchWeighted` と同じである（`step` の `batch_size`，
省略時は `DataLoader(drop_last=False)` と同じ並び）．
"""

from typing import List, Sequence

import numpy as np
import torch


def scheduled_batch_sizes(n_train: int, batch_size: int) -> List[int]:
    r"""
    概要: `DataLoader(drop_last=False)` が1エポックで返すミニバッチの大きさの列を返す．
    引数:
        n_train (int)．データ数 $ N $．
        batch_size (int)．ミニバッチサイズ $ B $．
    戻り値: sizes (list of int)．長さ $ \lceil N/B \rceil $．
    """
    num_batches = -(-n_train // batch_size)
    return [min(batch_size, n_train - k * batch_size) for k in range(num_batches)]


class ASASVRGGuarded(torch.optim.Optimizer):
    r"""
    近似誤差を監視する ASA-SVRG．
    状態：`snapshot_gradient`（$ {\mathbf g}_{s} $），`snapshot_params`（$ {\mathbf z}_{s} $），
    `grad_sum`（$ \sum_{k}|{\mathcal B}^{k}|\nabla f_{{\mathcal B}^{k}}({\mathbf w}^{k}) $），
    `snapshot_grad_sum`（$ \sum_{k}|{\mathcal B}^{k}|\nabla f_{{\mathcal B}^{k}}({\mathbf z}_{s}) $），
    `running_avg_params`（$ \bar{\mathbf z}_{s}^{k} $）．
    """

    def __init__(self, params, lr: float, K: int, n_train: int = None, batch_size: int = None):
        r"""
        概要: 初期化する．初期スナップショットは $ {\mathbf z}_{0} = {\mathbf w}_{0} $，$ {\mathbf g}_{0} = {\mathbf 0} $ とする．
        引数:
            params (iterable of torch.nn.Parameter)．更新対象のパラメータ．
            lr (float)．学習率 $ \eta $．
            K (int)．内側ループ長（1エポックのミニバッチ数）．
            n_train (int) = None．データ数 $ N $．`step` で `batch_size` を省略する場合に必要．
            batch_size (int) = None．ミニバッチサイズ $ B $．`step` で `batch_size` を省略する場合に必要．
        戻り値: なし
        """
        super().__init__(params, dict(lr=lr))
        self.K = K
        self._schedule = None
        if n_train is not None and batch_size is not None:
            self._schedule = scheduled_batch_sizes(n_train, batch_size)
            assert len(self._schedule) == K, f"K={K} とミニバッチ数 {len(self._schedule)} が一致しない"
        self._step_count = 0
        self._num_samples = 0
        for p in self._params():
            state = self.state[p]
            state["snapshot_gradient"] = torch.zeros_like(p)
            state["snapshot_params"] = p.detach().clone()
            state["grad_sum"] = torch.zeros_like(p)
            state["snapshot_grad_sum"] = torch.zeros_like(p)
            state["running_avg_params"] = torch.zeros_like(p)

    def _params(self) -> list:
        r"""
        概要: 全てのパラメータを `param_groups` の順に返す．
        引数: なし
        戻り値: params (list of torch.nn.Parameter)．
        """
        return [p for group in self.param_groups for p in group["params"]]

    def begin_epoch(self, rng: np.random.Generator = None):
        r"""
        概要: 外側ループの開始時（やり直しを含む）に呼ぶ．総和と平均点とデータ数を0にする．
        引数: rng (numpy.random.Generator) = None．使用しない（他の手法と呼び出し方を揃えるため）．
        戻り値: なし
        """
        self._step_count = 0
        self._num_samples = 0
        for p in self._params():
            state = self.state[p]
            state["grad_sum"] = torch.zeros_like(p)
            state["snapshot_grad_sum"] = torch.zeros_like(p)
            state["running_avg_params"] = torch.zeros_like(p)

    def _current_batch_size(self, batch_size) -> int:
        r"""
        概要: このステップのミニバッチの大きさを返す．
        引数: batch_size (int または None)．None の場合は構築時の並びから求める．
        戻り値: size (int)．
        """
        if batch_size is not None:
            return int(batch_size)
        assert self._schedule is not None, "batch_size を省略する場合は n_train と batch_size を指定して構築する"
        assert self._step_count < len(self._schedule), "1エポックのステップ数が K を超えた"
        return self._schedule[self._step_count]

    @torch.no_grad()
    def step(self, grad_at_snapshot: Sequence[torch.Tensor], closure=None, batch_size: int = None):
        r"""
        概要: 内側ループの1ステップ．$ \bar{\mathbf z} $ を等しい重みで，$ \bar{\mathbf g} $ と $ \bar{\mathbf h} $ をミニバッチの大きさの重みで
            更新し，$ {\mathbf v} = \nabla f_{{\mathcal B}}({\mathbf w}) - \nabla f_{{\mathcal B}}({\mathbf z}_{s}) + {\mathbf g}_{s} $ でパラメータを更新する．
            各パラメータの `.grad` には $ \nabla f_{{\mathcal B}}({\mathbf w}_{s}^{k}) $（ミニバッチの平均）を設定しておく．
        引数:
            grad_at_snapshot (Sequence[torch.Tensor])．$ \nabla f_{{\mathcal B}}({\mathbf z}_{s}) $．パラメータと同じ順序・形状．
            closure (callable) = None．使用しない．
            batch_size (int) = None．$ |{\mathcal B}_{s}^{k}| $．省略時は構築時の並びを使う．
        戻り値: なし
        """
        k = self._step_count
        size = float(self._current_batch_size(batch_size))
        idx = 0
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                state = self.state[p]
                state["running_avg_params"].mul_(k / (k + 1)).add_(p, alpha=1.0 / (k + 1))
                state["grad_sum"].add_(p.grad, alpha=size)
                state["snapshot_grad_sum"].add_(grad_at_snapshot[idx], alpha=size)
                v = p.grad - grad_at_snapshot[idx] + state["snapshot_gradient"]
                p.add_(v, alpha=-lr)
                idx += 1
        self._num_samples += int(size)
        self._step_count += 1

    @torch.no_grad()
    def epoch_statistics(self) -> dict:
        r"""
        概要: 外側ループの終了時に，監視の統計量を float64 で計算する（状態は変えない）．
        引数: なし
        戻り値: stats (dict)．
            `error_sq` (float)：$ \|{\mathbf g}_{s} - \bar{\mathbf h}_{s}\|^{2} $．
            `full_grad_norm_sq` (float)：$ \|\bar{\mathbf h}_{s}\|^{2} $．
            `ratio` (float)：$ r_{s} $（$ \|\bar{\mathbf h}_{s}\| = 0 $ なら NaN）．
        """
        assert self._num_samples > 0, "ステップを1回も実行していない"
        error_sq = 0.0
        full_sq = 0.0
        for p in self._params():
            state = self.state[p]
            h = state["snapshot_grad_sum"].double() / self._num_samples
            error_sq += torch.sum((state["snapshot_gradient"].double() - h) ** 2).item()
            full_sq += torch.sum(h ** 2).item()
        ratio = error_sq / full_sq if full_sq > 0.0 else float("nan")
        return {"error_sq": error_sq, "full_grad_norm_sq": full_sq, "ratio": ratio}

    @torch.no_grad()
    def accept(self):
        r"""
        概要: 外側ループを受理する．$ {\mathbf z}_{s+1} \leftarrow \bar{\mathbf z}_{s}^{K} $，$ {\mathbf g}_{s+1} \leftarrow \bar{\mathbf g}_{s}^{K}/n^{K} $ とする．
        引数: なし
        戻り値: なし
        """
        assert self._num_samples > 0, "ステップを1回も実行していない"
        for p in self._params():
            state = self.state[p]
            state["snapshot_params"] = state["running_avg_params"].clone()
            state["snapshot_gradient"] = state["grad_sum"] / self._num_samples

    @torch.no_grad()
    def reject(self):
        r"""
        概要: 外側ループを棄却する．$ {\mathbf z}_{s} $ はそのままにし，$ {\mathbf g}_{s} \leftarrow \bar{\mathbf h}_{s} $（厳密な全勾配）とする．
            パラメータを外側ループの開始点に戻すのは学習ループが行う．
        引数: なし
        戻り値: なし
        """
        assert self._num_samples > 0, "ステップを1回も実行していない"
        for p in self._params():
            state = self.state[p]
            state["snapshot_gradient"] = state["snapshot_grad_sum"] / self._num_samples

    def set_lr(self, lr: float) -> None:
        r"""
        概要: 学習率を変更する．
        引数: lr (float)．新しい学習率．
        戻り値: なし
        """
        for group in self.param_groups:
            group["lr"] = lr

    def get_lr(self) -> float:
        r"""
        概要: 現在の学習率を返す．
        引数: なし
        戻り値: lr (float)．
        """
        return float(self.param_groups[0]["lr"])

    @property
    def num_samples(self) -> int:
        r"""
        概要: 現在の外側ループで加えたデータの総数 $ n^{k} $ を返す．
        引数: なし
        戻り値: n (int)．
        """
        return self._num_samples

    def get_snapshot_params(self) -> List[torch.Tensor]:
        r"""
        概要: スナップショット点を返す．
        引数: なし
        戻り値: params (list of torch.Tensor)．
        """
        return [self.state[p]["snapshot_params"].clone() for p in self._params()]

    def get_snapshot_gradient(self) -> List[torch.Tensor]:
        r"""
        概要: スナップショット勾配 $ {\mathbf g}_{s} $ を返す．
        引数: なし
        戻り値: grads (list of torch.Tensor)．
        """
        return [self.state[p]["snapshot_gradient"].clone() for p in self._params()]
