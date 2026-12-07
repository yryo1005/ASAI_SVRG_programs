r"""
平均勾配と平均パラメータを移動平均で更新し続ける分散削減法（`EMAVarianceReduced`）の実装．

内側・外側ループの区切りを持たず，毎ステップ $ t $ で次を行う．

$$
{\mathbf v}_{t} = \nabla f_{{\mathcal B}_{t}}({\mathbf w}_{t}) - \nabla f_{{\mathcal B}_{t}}(\bar{\mathbf z}_{t-1}) + \bar{\mathbf g}_{t-1},\quad
{\mathbf w}_{t+1} = {\mathbf w}_{t} - \eta\,{\mathbf v}_{t}
$$

$$
\tilde{\mathbf z}_{t} = \beta\tilde{\mathbf z}_{t-1} + (1-\beta){\mathbf w}_{t},\quad
\tilde{\mathbf g}_{t} = \beta\tilde{\mathbf g}_{t-1} + (1-\beta)\nabla f_{{\mathcal B}_{t}}({\mathbf w}_{t}),\quad
\bar{\mathbf z}_{t} = \frac{\tilde{\mathbf z}_{t}}{1-\beta^{t}},\quad \bar{\mathbf g}_{t} = \frac{\tilde{\mathbf g}_{t}}{1-\beta^{t}}
$$

$ \tilde{\mathbf z}_{0} = \tilde{\mathbf g}_{0} = {\mathbf 0} $ とし，最初のステップは $ \bar{\mathbf z}_{0} = {\mathbf w}_{0} $，$ \bar{\mathbf g}_{0} = {\mathbf 0} $ とする．
制御点 $ \bar{\mathbf z} $ は別のモデル（`snapshot_params`）に毎ステップ書き込み，学習ループはそのモデルで
$ \nabla f_{{\mathcal B}_{t}}(\bar{\mathbf z}_{t-1}) $ を計算して `step` に渡す（`vr_image_training.iteration` と同じ呼び出し方）．
カーネルの起動回数を減らすため，全パラメータを `torch._foreach_*` でまとめて更新する．
"""

from typing import List, Sequence

import torch


def beta_from_window(window_epochs: float, steps_per_epoch: int) -> float:
    r"""
    概要: 移動平均の窓の長さ（エポック数 $ W $）から減衰率 $ \beta = 1 - 1/(WK) $ を返す．
    引数: window_epochs (float)．$ W > 0 $．steps_per_epoch (int)．1エポックのステップ数 $ K $．
    戻り値: beta (float)．
    """
    assert window_epochs > 0 and steps_per_epoch > 0
    return 1.0 - 1.0 / (window_epochs * steps_per_epoch)


class EMAVarianceReduced(torch.optim.Optimizer):
    r"""
    移動平均の制御点を使う分散削減法．状態：`z_tilde`（$ \tilde{\mathbf z} $），`g_tilde`（$ \tilde{\mathbf g} $）．
    """

    def __init__(self, params, snapshot_params, lr: float, beta: float):
        r"""
        概要: 初期化する．`snapshot_params` には $ {\mathbf w}_{0} $ と同じ値が入っている必要がある（$ \bar{\mathbf z}_{0} = {\mathbf w}_{0} $）．
        引数:
            params (iterable of torch.nn.Parameter)．更新対象のパラメータ $ {\mathbf w} $．
            snapshot_params (iterable of torch.nn.Parameter)．制御点 $ \bar{\mathbf z} $ を書き込むパラメータ．同じ順序・形状．
            lr (float)．学習率 $ \eta $．
            beta (float)．減衰率 $ \beta \in (0, 1) $．
        戻り値: なし
        """
        assert 0.0 < beta < 1.0, f"beta は (0, 1) の値: {beta}"
        super().__init__(params, dict(lr=lr))
        assert len(self.param_groups) == 1, "パラメータグループは1つとする"
        self.beta = float(beta)
        self._snapshot = list(snapshot_params)
        params_list = self._params()
        assert len(self._snapshot) == len(params_list)
        with torch.no_grad():
            for p, q in zip(params_list, self._snapshot):
                assert p.shape == q.shape
                assert torch.equal(p, q), "snapshot_params は w_0 と同じ値で始める"
        self._t = 0
        for p in params_list:
            self.state[p]["z_tilde"] = torch.zeros_like(p)
            self.state[p]["g_tilde"] = torch.zeros_like(p)

    def _params(self) -> list:
        r"""
        概要: 全てのパラメータを返す．
        引数: なし
        戻り値: params (list of torch.nn.Parameter)．
        """
        return list(self.param_groups[0]["params"])

    def _correction(self) -> float:
        r"""
        概要: 現在の補正係数 $ 1/(1-\beta^{t}) $ を返す（$ t = 0 $ では0：$ \bar{\mathbf g}_{0} = {\mathbf 0} $）．
        引数: なし
        戻り値: scale (float)．
        """
        return 0.0 if self._t == 0 else 1.0 / (1.0 - self.beta ** self._t)

    @torch.no_grad()
    def step(self, grad_at_snapshot: Sequence[torch.Tensor], closure=None):
        r"""
        概要: 1ステップ．$ {\mathbf v}_{t} $ で $ {\mathbf w} $ を更新し，移動平均を更新して $ \bar{\mathbf z}_{t} $ を `snapshot_params` に書き込む．
            各パラメータの `.grad` には $ \nabla f_{{\mathcal B}_{t}}({\mathbf w}_{t}) $ を設定しておく．
        引数: grad_at_snapshot (Sequence[torch.Tensor])．$ \nabla f_{{\mathcal B}_{t}}(\bar{\mathbf z}_{t-1}) $．パラメータと同じ順序・形状．
            closure．使用しない．
        戻り値: なし
        """
        params = self._params()
        grads = [p.grad for p in params]
        snaps = list(grad_at_snapshot)
        z_tilde = [self.state[p]["z_tilde"] for p in params]
        g_tilde = [self.state[p]["g_tilde"] for p in params]
        lr, beta = self.param_groups[0]["lr"], self.beta
        # 移動平均のパラメータは更新前の w_t で更新する．
        torch._foreach_mul_(z_tilde, beta)
        torch._foreach_add_(z_tilde, params, alpha=1.0 - beta)
        # w_{t+1} = w_t - η (a - b + ḡ_{t-1})．ḡ_{t-1} は現在のミニバッチを含まない．
        scale = self._correction()
        if scale > 0.0:
            torch._foreach_add_(params, g_tilde, alpha=-lr * scale)
        torch._foreach_add_(params, grads, alpha=-lr)
        torch._foreach_add_(params, snaps, alpha=lr)
        torch._foreach_mul_(g_tilde, beta)
        torch._foreach_add_(g_tilde, grads, alpha=1.0 - beta)
        self._t += 1
        torch._foreach_copy_(self._snapshot, torch._foreach_mul(z_tilde, self._correction()))

    @property
    def num_steps(self) -> int:
        r"""
        概要: これまでのステップ数 $ t $ を返す．
        引数: なし
        戻り値: t (int)．
        """
        return self._t

    @torch.no_grad()
    def get_average_gradient(self) -> List[torch.Tensor]:
        r"""
        概要: 現在の平均勾配 $ \bar{\mathbf g}_{t} $ を返す．
        引数: なし
        戻り値: grads (list of torch.Tensor)．パラメータと同じ順序・形状．
        """
        scale = self._correction()
        return [self.state[p]["g_tilde"] * scale for p in self._params()]

    @torch.no_grad()
    def get_average_params(self) -> List[torch.Tensor]:
        r"""
        概要: 現在の平均パラメータ $ \bar{\mathbf z}_{t} $ を返す（$ t = 0 $ では $ {\mathbf w}_{0} $）．
        引数: なし
        戻り値: params (list of torch.Tensor)．
        """
        return [q.detach().clone() for q in self._snapshot]
