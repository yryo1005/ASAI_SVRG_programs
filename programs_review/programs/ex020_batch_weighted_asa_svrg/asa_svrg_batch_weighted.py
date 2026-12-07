r"""
ミニバッチの大きさで重み付けした ASA-SVRG（`ASASVRGBatchWeighted`）の実装．

既存の ASA-SVRG（`common/optimizers/asai_svrg.py` の `ASAISVRG`）は，平均勾配を
$ \bar{\mathbf g}_{s}^{k+1} = \frac{k}{k+1}\bar{\mathbf g}_{s}^{k} + \frac{1}{k+1}\nabla f_{{\mathcal B}_{s}^{k}}({\mathbf w}_{s}^{k}) $
で更新する．各イテレーションの重みは等しいため，ミニバッチの大きさが揃わない場合（データ数がミニバッチサイズで
割り切れず，最後のミニバッチが小さい場合），小さいミニバッチの各データが $ {\mathbf g}_{s+1} $ に占める割合が大きくなる．

本実装では，ミニバッチの大きさ $ |{\mathcal B}_{s}^{k}| $ を掛けた勾配の総和とデータの総数を保持し，

$$
n^{k+1} = n^{k} + |{\mathcal B}_{s}^{k}|, \quad
\bar{\mathbf g}_{s}^{k+1} = \bar{\mathbf g}_{s}^{k} + |{\mathcal B}_{s}^{k}|\nabla f_{{\mathcal B}_{s}^{k}}({\mathbf w}_{s}^{k}), \quad
{\mathbf g}_{s+1} = \frac{1}{n^{K}}\bar{\mathbf g}_{s}^{K}
$$

とする．これにより，1つのデータが $ {\mathbf g}_{s+1} $ に占める割合は全てのデータで $ 1/n^{K} $ になる．
平均点 $ \bar{\mathbf z} $ の更新と修正勾配 $ {\mathbf v}_{s}^{k} = \nabla f_{{\mathcal B}}({\mathbf w}_{s}^{k}) - \nabla f_{{\mathcal B}}({\mathbf z}_{s}) + {\mathbf g}_{s} $
は既存の ASA-SVRG と同じである．全てのミニバッチが同じ大きさであれば，既存の ASA-SVRG と数学的に一致する．

ミニバッチの大きさは `step` の引数 `batch_size` で与える．省略した場合は，構築時の `n_train` と `batch_size` から
`torch.utils.data.DataLoader(drop_last=False)` と同じ並び（先頭から `batch_size` 件ずつ，最後だけ余り）とみなす．
共通の学習ループ（`common/vr_image_training.py`）は `step(grad_at_snapshot)` だけを呼ぶため，この並びを使う．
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
    戻り値: sizes (list of int)．長さ $ \lceil N/B \rceil $．最後の要素だけが $ N - (\lceil N/B \rceil - 1)B $ になり得る．
    """
    num_batches = -(-n_train // batch_size)
    return [min(batch_size, n_train - k * batch_size) for k in range(num_batches)]


class ASASVRGBatchWeighted(torch.optim.Optimizer):
    r"""
    ミニバッチの大きさで重み付けした平均勾配を用いる ASA-SVRG．
    状態：`snapshot_gradient`（$ {\mathbf g}_{s} $），`snapshot_params`（$ {\mathbf z}_{s} $），
    `grad_sum`（$ \bar{\mathbf g}_{s}^{k} $，重み付きの総和），`running_avg_params`（$ \bar{\mathbf z}_{s}^{k} $）．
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
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                state["snapshot_gradient"] = torch.zeros_like(p)
                state["snapshot_params"] = p.detach().clone()
                state["grad_sum"] = torch.zeros_like(p)
                state["running_avg_params"] = torch.zeros_like(p)

    def begin_epoch(self, rng: np.random.Generator = None):
        r"""
        概要: 外側ループの開始時に呼ぶ．$ \bar{\mathbf z}^{0} \leftarrow {\mathbf 0} $，$ \bar{\mathbf g}^{0} \leftarrow {\mathbf 0} $，$ n^{0} \leftarrow 0 $ とする．
        引数: rng (numpy.random.Generator) = None．使用しない（他の手法と呼び出し方を揃えるため）．
        戻り値: なし
        """
        self._step_count = 0
        self._num_samples = 0
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                state["grad_sum"] = torch.zeros_like(p)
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
        概要: 内側ループの1ステップ．$ \bar{\mathbf z} $ を等しい重みで，$ \bar{\mathbf g} $ をミニバッチの大きさの重みで
            更新し，$ {\mathbf v}_{s}^{k} = \nabla f_{{\mathcal B}}({\mathbf w}_{s}^{k}) - \nabla f_{{\mathcal B}}({\mathbf z}_{s}) + {\mathbf g}_{s} $
            でパラメータを更新する．各パラメータの `.grad` には $ \nabla f_{{\mathcal B}}({\mathbf w}_{s}^{k}) $（ミニバッチの平均）を設定しておく．
        引数:
            grad_at_snapshot (Sequence[torch.Tensor])．$ \nabla f_{{\mathcal B}}({\mathbf z}_{s}) $．パラメータと同じ順序・形状．
            closure (callable) = None．使用しない．
            batch_size (int) = None．$ |{\mathcal B}_{s}^{k}| $．省略時は構築時の並びを使う．
        戻り値: なし
        """
        k = self._step_count
        size = self._current_batch_size(batch_size)
        idx = 0
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                state = self.state[p]
                state["running_avg_params"].mul_(k / (k + 1)).add_(p, alpha=1.0 / (k + 1))
                state["grad_sum"].add_(p.grad, alpha=float(size))
                v = p.grad - grad_at_snapshot[idx] + state["snapshot_gradient"]
                p.add_(v, alpha=-lr)
                idx += 1
        self._num_samples += size
        self._step_count += 1

    def end_epoch(self):
        r"""
        概要: 外側ループの終了時に呼ぶ．$ {\mathbf z}_{s+1} \leftarrow \bar{\mathbf z}_{s}^{K} $，$ {\mathbf g}_{s+1} \leftarrow \bar{\mathbf g}_{s}^{K}/n^{K} $ とする．
        引数: なし
        戻り値: なし
        """
        assert self._num_samples > 0, "ステップを1回も実行していない"
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                state["snapshot_params"] = state["running_avg_params"].clone()
                state["snapshot_gradient"] = state["grad_sum"] / self._num_samples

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
        概要: スナップショット点 $ {\mathbf z}_{s+1} $ を返す．
        引数: なし
        戻り値: params (list of torch.Tensor)．
        """
        return [self.state[p]["snapshot_params"].clone() for g in self.param_groups for p in g["params"]]

    def get_snapshot_gradient(self) -> List[torch.Tensor]:
        r"""
        概要: スナップショット勾配 $ {\mathbf g}_{s} $ を返す．
        引数: なし
        戻り値: grads (list of torch.Tensor)．
        """
        return [self.state[p]["snapshot_gradient"].clone() for g in self.param_groups for p in g["params"]]
