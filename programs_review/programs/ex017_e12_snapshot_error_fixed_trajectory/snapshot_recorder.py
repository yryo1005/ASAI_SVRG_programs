r"""
E12（`実験指示E12.md`）：軌跡を固定したまま，同じ内側ループのパラメータ列から作る3つのスナップショット
（random，final，average）の近似誤差を比べるための記録器．

外側ループ $ s $ の内側ループの各ステップで，`optimizer.step` の直前（更新前のパラメータ $ {\mathbf w}^{k} $ と，
そのミニバッチの確率的勾配 $ \nabla f_{B^{k}}({\mathbf w}^{k}) $ が各パラメータの `.grad` にある状態）に `record` を呼ぶ．

- 平均勾配 $ \bar{\mathbf g} = \frac{1}{K}\sum_{k}\nabla f_{B^{k}}({\mathbf w}^{k}) $ と平均点
  $ {\mathbf z}^{\mathrm{avg}} = \frac{1}{K}\sum_{k}{\mathbf w}^{k} $ を，`NFGSVRG`・`ASAISVRG` と同じ式
  （`mul_(k/(k+1)).add_(x, alpha=1/(k+1))`）で逐次平均する．そのため同じ軌跡では両者の値とビット単位で一致する．
- random の候補は，学習の乱数とは別の生成器で $ \{0,\dots,K-1\} $ から一様に選んだ $ k^{*} $ の点（複数可）である．
- $ \omega({\mathbf z}) = \sum_{k}\|{\mathbf w}^{k} - {\mathbf z}\|^{2} $ は ex007 の `OmegaAccumulator` と同じ方法で計算する．
- `full_gradient_fn` を与えた場合（Mushroom）は，各 $ {\mathbf w}^{k} $ での全勾配 $ \nabla f({\mathbf w}^{k}) $ を保持し，
  $ {\mathbf m} = \frac{1}{K}\sum_{k}\nabla f({\mathbf w}^{k}) $ と random の期待値 $ \frac{1}{K}\sum_{k}E({\mathbf w}^{k}) $ を求める．

記録器はパラメータと勾配を読み出すだけで，書き換えない（`detach().clone()` と `.double()` で新しいテンソルを作る）．
"""

import numpy as np
import torch


class OmegaAccumulator:
    r"""
    概要: $ {\mathbf S}_{1} = \sum_{k}{\mathbf w}^{k} $ と $ S_{2} = \sum_{k}\|{\mathbf w}^{k}\|^{2} $ を float64 で逐次加算し，
        $ \omega({\mathbf z}) = S_{2} - 2\langle {\mathbf z}, {\mathbf S}_{1}\rangle + K\|{\mathbf z}\|^{2} $ を求める
        （ex007 の `e2_training.OmegaAccumulator` と同じ計算）．
    """

    def __init__(self):
        """
        概要: 空の状態で初期化する．
        引数: なし
        戻り値: なし
        """
        self.reset()

    def reset(self) -> None:
        """
        概要: 加算の状態を空に戻す．
        引数: なし
        戻り値: なし
        """
        self.S1 = None
        self.S2 = None
        self.count = 0

    @torch.no_grad()
    def add(self, params) -> None:
        """
        概要: 1つの点 $ {\\mathbf w}^{k} $ を加算する．
        引数: params (iterable of torch.Tensor)．`model.parameters()` と同じ順序・形状．
        戻り値: なし
        """
        values = [p.detach().double() for p in params]
        if self.S1 is None:
            self.S1 = [torch.zeros_like(v) for v in values]
            self.S2 = torch.zeros((), dtype=torch.float64, device=values[0].device)
        for acc, v in zip(self.S1, values):
            acc.add_(v)
            self.S2.add_(torch.sum(v * v))
        self.count += 1

    @torch.no_grad()
    def omega(self, z_params) -> float:
        """
        概要: $ \\omega({\\mathbf z}) $ を float64 で計算する．
        引数: z_params (list of torch.Tensor)．$ {\\mathbf z} $．
        戻り値: value (float)．加算した点がない場合は NaN．
        """
        if self.count == 0:
            return float("nan")
        inner = torch.zeros((), dtype=torch.float64, device=self.S2.device)
        norm_sq = torch.zeros((), dtype=torch.float64, device=self.S2.device)
        for z, s1 in zip(z_params, self.S1):
            z64 = z.detach().to(device=s1.device, dtype=torch.float64)
            inner += torch.sum(z64 * s1)
            norm_sq += torch.sum(z64 * z64)
        return float((self.S2 - 2.0 * inner + self.count * norm_sq).item())


def flat64(tensors) -> np.ndarray:
    """
    概要: テンソル列を1本の float64 の numpy 配列にする．
    引数: tensors (list of torch.Tensor)．
    戻り値: vector (numpy.ndarray)，形状 (パラメータ数,)．
    """
    return np.concatenate([t.detach().double().cpu().reshape(-1).numpy() for t in tensors])


def gradient_statistics(g_bar, grad_z) -> dict:
    """
    概要: 平均勾配 $ \\bar{\\mathbf g} $ と全勾配 $ \\nabla f({\\mathbf z}) $ から，近似誤差 $ E({\\mathbf z}) $，
        $ \\|\\nabla f({\\mathbf z})\\|^{2} $，コサイン類似度を求める．$ E $ は既存の `approx_error` と同じく，
        テンソルごとの和を Python の float で足し合わせる．
    引数: g_bar (list of torch.Tensor)．grad_z (list of torch.Tensor)．
    戻り値: stats (dict)．`E`，`grad_norm_sq`，`cos`．
    """
    E = sum(torch.sum((a - b) ** 2).item() for a, b in zip(g_bar, grad_z))
    inner = sum(torch.sum(a * b).item() for a, b in zip(g_bar, grad_z))
    g_norm = float(np.sqrt(sum(torch.sum(a ** 2).item() for a in g_bar)))
    t_norm_sq = sum(torch.sum(b ** 2).item() for b in grad_z)
    t_norm = float(np.sqrt(t_norm_sq))
    cos = float(inner / (g_norm * t_norm)) if g_norm * t_norm > 0.0 else float("nan")
    return {"E": E, "grad_norm_sq": t_norm_sq, "cos": cos}


def decomposition(g_bar: np.ndarray, m: np.ndarray, grad_z: np.ndarray) -> dict:
    """
    概要: 近似誤差を，雑音の部分 $ \\|\\bar{\\mathbf g} - {\\mathbf m}\\|^{2} $，スナップショットに依存する部分
        $ \\|{\\mathbf m} - \\nabla f({\\mathbf z})\\|^{2} $，交差項 $ 2\\langle \\bar{\\mathbf g} - {\\mathbf m}, {\\mathbf m} - \\nabla f({\\mathbf z})\\rangle $
        に分ける（3つの和が $ E({\\mathbf z}) $ になる）．float64 で計算する．
    引数: g_bar, m, grad_z (numpy.ndarray)，形状 (パラメータ数,)．
    戻り値: terms (dict)．`noise_term`，`snapshot_term`，`cross_term`，`E_from_terms`．
    """
    a, b = g_bar - m, m - grad_z
    noise, snap, cross = float(a @ a), float(b @ b), float(2.0 * (a @ b))
    return {"noise_term": noise, "snapshot_term": snap, "cross_term": cross, "E_from_terms": noise + snap + cross}


class SnapshotCandidateRecorder:
    """
    概要: 内側ループのパラメータ列から，平均勾配，平均点，random の候補，$ \\omega $ の加算と，
        （任意で）各点の全勾配を保持する記録器．
    """

    def __init__(self, K: int, eval_rng: np.random.Generator, n_random: int = 1, full_gradient_fn=None):
        """
        概要: 初期化する．
        引数:
            K (int)．内側ループの長さ（ステップ数）．
            eval_rng (numpy.random.Generator)．random の候補を選ぶ生成器（学習の乱数とは別のもの）．
            n_random (int) = 1．random の候補の数．
            full_gradient_fn (callable) = None．パラメータ列（list of torch.Tensor）を受け取り，その点での全勾配
                （list of torch.Tensor）を返す関数．与えた場合は各 $ {\\mathbf w}^{k} $ の全勾配を保持する．
        戻り値: なし
        """
        self.K = K
        self.eval_rng = eval_rng
        self.n_random = n_random
        self.full_gradient_fn = full_gradient_fn
        self.omega_acc = OmegaAccumulator()
        self.k = 0
        self.random_k = []
        self.avg_params = None
        self.avg_grad = None
        self.random_params = {}
        self.full_grads = None

    def begin_epoch(self) -> None:
        """
        概要: 外側ループの開始時に状態を空にし，random の候補の添字 $ k^{*} $ を `n_random` 個選ぶ．
        引数: なし
        戻り値: なし
        """
        self.k = 0
        self.random_k = [int(self.eval_rng.integers(0, self.K)) for _ in range(self.n_random)]
        self.avg_params = None
        self.avg_grad = None
        self.random_params = {}
        self.omega_acc.reset()
        self.full_grads = [] if self.full_gradient_fn is not None else None

    @torch.no_grad()
    def record(self, params) -> None:
        """
        概要: `optimizer.step` の直前に呼び，更新前のパラメータ $ {\\mathbf w}^{k} $ と，`.grad` の確率的勾配を記録する．
        引数: params (list of torch.nn.Parameter)．`model.parameters()` と同じ順序．
        戻り値: なし
        """
        k = self.k
        if self.avg_params is None:
            self.avg_params = [torch.zeros_like(p) for p in params]
            self.avg_grad = [torch.zeros_like(p) for p in params]
        for acc_p, acc_g, p in zip(self.avg_params, self.avg_grad, params):
            # ASAISVRG（式(13)）と NFGSVRG・ASAISVRG（式(8)，(14)）と同じ逐次平均
            acc_p.mul_(k / (k + 1)).add_(p, alpha=1.0 / (k + 1))
            acc_g.mul_(k / (k + 1)).add_(p.grad, alpha=1.0 / (k + 1))
        for i, k_star in enumerate(self.random_k):
            if k == k_star:
                self.random_params[i] = [p.detach().clone() for p in params]
        self.omega_acc.add(params)
        if self.full_grads is not None:
            # 全勾配は自動微分で求めるため，この呼び出しだけ勾配の計算を有効にする（params は複製を渡す）
            with torch.enable_grad():
                grads = self.full_gradient_fn([p.detach().clone() for p in params])
            self.full_grads.append(flat64(grads))
        self.k += 1

    def average_gradient(self) -> list:
        """
        概要: 平均勾配 $ \\bar{\\mathbf g} $ を返す．
        引数: なし
        戻り値: g_bar (list of torch.Tensor)．
        """
        return [g.clone() for g in self.avg_grad]

    def average_params(self) -> list:
        """
        概要: 平均点 $ {\\mathbf z}^{\\mathrm{avg}} $ を返す．
        引数: なし
        戻り値: params (list of torch.Tensor)．
        """
        return [p.clone() for p in self.avg_params]

    def random_candidates(self) -> list:
        """
        概要: random の候補を，選んだ順に (k*, パラメータ列) の組で返す．
        引数: なし
        戻り値: candidates (list of tuple)．
        """
        return [(self.random_k[i], self.random_params[i]) for i in range(self.n_random)]

    def full_gradient_summary(self, g_bar) -> dict:
        """
        概要: 各点の全勾配から $ {\\mathbf m} $ と，random の期待値 $ \\frac{1}{K}\\sum_{k}E({\\mathbf w}^{k}) $ を求める
            （`full_gradient_fn` を与えた場合のみ）．
        引数: g_bar (list of torch.Tensor)．平均勾配．
        戻り値: summary (dict)．`m`（numpy.ndarray），`expected_E`（float），`full_grads`（numpy.ndarray，形状 (K, パラメータ数)）．
        """
        grads = np.stack(self.full_grads)
        g = flat64(g_bar)
        diff = grads - g[None, :]
        return {"m": grads.mean(axis=0), "expected_E": float(np.mean(np.sum(diff * diff, axis=1))), "full_grads": grads}
