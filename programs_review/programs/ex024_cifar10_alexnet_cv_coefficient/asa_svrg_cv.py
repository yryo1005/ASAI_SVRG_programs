r"""
制御変数の係数を近似誤差で調整する ASA-SVRG（`ASASVRGCoefficient`）の実装．

内側ループの更新方向を

$$
{\mathbf v} = \nabla f_{\mathcal B}({\mathbf w}) - c\,\bigl(\nabla f_{\mathcal B}({\mathbf z}_{s}) - {\mathbf g}_{s}\bigr)
$$

とする．$ c = 1 $ なら従来の ASA-SVRG，$ c = 0 $ なら SGD である．$ {\mathbf w} \approx {\mathbf z}_{s} $ と近似したときの平均2乗誤差
$ c^{2}\|{\mathbf e}_{s}\|^{2} + (1-c)^{2}\sigma_{B}^{2} $（$ {\mathbf e}_{s} = {\mathbf g}_{s} - \nabla f({\mathbf z}_{s}) $，
$ \sigma_{B}^{2} $ はミニバッチ勾配 $ \nabla f_{\mathcal B}({\mathbf z}_{s}) $ の分散のトレース）から，係数を

$$
c = \frac{\sigma_{B}^{2}}{\sigma_{B}^{2} + \kappa\,\|{\mathbf e}_{s}\|^{2}}
$$

とする．$ \kappa = 1 $ は1ステップの誤差，$ \kappa = K $ は外側ループ全体で偏りが積み重なることを考えた値である．
$ \sigma_{B}^{2} $ と $ \|{\mathbf e}_{s}\|^{2} $ は内側ループで計算済みの $ \nabla f_{\mathcal B}({\mathbf z}_{s}) $ から求める（勾配の追加計算なし）．

- `rule="lag"`：外側ループ $ s $ の終わりに，厳密な $ \bar{\mathbf h}_{s} = \nabla f({\mathbf z}_{s}) $ から求めた
  $ \|{\mathbf e}_{s}\|^{2} $ と $ \hat\sigma_{B}^{2} $ で次の外側ループの $ c $ を決める（外側ループ内では一定）．
- `rule="online"`：$ k $ ステップ目までの部分和 $ \hat{\mathbf h}^{k} = \frac{1}{n^{k}}\sum_{j \le k}|{\mathcal B}^{j}|\nabla f_{{\mathcal B}^{j}}({\mathbf z}_{s}) $ から

  $$
  \hat\sigma_{B}^{2} = \frac{k}{k-1}\Bigl(\frac{1}{n^{k}}\sum_{j \le k}|{\mathcal B}^{j}|\,\|\nabla f_{{\mathcal B}^{j}}({\mathbf z}_{s})\|^{2} - \|\hat{\mathbf h}^{k}\|^{2}\Bigr),\quad
  \widehat{\|{\mathbf e}_{s}\|^{2}} = \|{\mathbf g}_{s} - \hat{\mathbf h}^{k}\|^{2} - \hat\sigma_{B}^{2}\Bigl(\frac{1}{k} - \frac{1}{K}\Bigr)
  $$

  （右辺の第2項は非復元抽出による部分和の標本誤差，負の値は0にする）を求め，`update_every` ステップごとに $ c $ を更新する．
  最初の `warmup` ステップは前の外側ループの最後の $ c $ を使う．$ k = K $ では $ \hat{\mathbf h}^{K} = \nabla f({\mathbf z}_{s}) $ となり，誤差の推定は厳密な値に一致する．

最初の外側ループの $ c $ の初期値は1とする．係数の計算は GPU 上のテンソルのまま行い，ステップごとの同期を避ける．
外側ループの受理（$ {\mathbf z}_{s+1} = \bar{\mathbf z} $，$ {\mathbf g}_{s+1} = \bar{\mathbf g}^{K}/n^{K} $）と監視の統計量は `ASASVRGGuarded` と同じである．
"""

import torch

from asa_svrg_guarded import ASASVRGGuarded

RULES = ("lag", "online")


def optimal_coefficient(noise_var: torch.Tensor, error_sq: torch.Tensor, kappa: float) -> torch.Tensor:
    r"""
    概要: 係数 $ c = \sigma_{B}^{2}/(\sigma_{B}^{2} + \kappa\|{\mathbf e}\|^{2}) $ を $ [0, 1] $ で返す．
        分母が0なら1，非有限（発散など）なら0とする．
    引数: noise_var (torch.Tensor)．0次元，$ \sigma_{B}^{2} $．error_sq (torch.Tensor)．0次元，$ \|{\mathbf e}\|^{2} $．
        kappa (float)．$ \kappa \ge 0 $．
    戻り値: c (torch.Tensor)．0次元．
    """
    finite = torch.isfinite(noise_var) & torch.isfinite(error_sq)
    noise_var = torch.clamp(torch.nan_to_num(noise_var, nan=0.0, posinf=0.0), min=0.0)
    error_sq = torch.clamp(torch.nan_to_num(error_sq, nan=0.0, posinf=0.0), min=0.0)
    denom = noise_var + kappa * error_sq
    c = torch.where(denom > 0, noise_var / torch.where(denom > 0, denom, torch.ones_like(denom)),
                    torch.ones_like(denom))
    c = torch.where(finite, c, torch.zeros_like(c))
    return torch.clamp(c, 0.0, 1.0)


class ASASVRGCoefficient(ASASVRGGuarded):
    r"""
    制御変数の係数 $ c $ を近似誤差で調整する ASA-SVRG．
    `ASASVRGGuarded` の状態に加え，$ \sum_{j}|{\mathcal B}^{j}|\,\|\nabla f_{{\mathcal B}^{j}}({\mathbf z}_{s})\|^{2} $ と，
    外側ループで使った $ c $ の和・最小値を持つ．
    """

    def __init__(self, params, lr: float, K: int, n_train: int = None, batch_size: int = None,
                 rule: str = "online", kappa: float = 1.0, warmup: int = 10, update_every: int = 10):
        r"""
        概要: 初期化する．
        引数:
            params，lr，K，n_train，batch_size：`ASASVRGGuarded` と同じ．
            rule (str) = "online"．"lag" または "online"．
            kappa (float) = 1.0．$ \kappa $．
            warmup (int) = 10．online で前の外側ループの $ c $ を使うステップ数．
            update_every (int) = 10．online で推定と $ c $ の更新を行う間隔（ステップ数）．最後のステップでも行う．
        戻り値: なし
        """
        assert rule in RULES, f"rule は {RULES} のいずれか: {rule}"
        super().__init__(params, lr=lr, K=K, n_train=n_train, batch_size=batch_size)
        self.rule = rule
        self.kappa = float(kappa)
        self.warmup = int(warmup)
        self.update_every = int(update_every)
        device = self._params()[0].device
        self._c = torch.ones((), dtype=torch.float64, device=device)
        self._last_noise_est = torch.full((), float("nan"), dtype=torch.float64, device=device)
        self._last_error_est = torch.full((), float("nan"), dtype=torch.float64, device=device)
        self._reset_pass_sums()

    def _reset_pass_sums(self) -> None:
        r"""
        概要: 外側ループごとの和（2次モーメント，係数の和・最小値）を0にする．
        引数: なし
        戻り値: なし
        """
        device = self._c.device
        self._m2_sum = torch.zeros((), dtype=torch.float64, device=device)
        self._c_sum = torch.zeros((), dtype=torch.float64, device=device)
        self._c_min = torch.ones((), dtype=torch.float64, device=device)
        self._c_last_used = self._c

    def begin_epoch(self, rng=None):
        r"""
        概要: 外側ループの開始時に呼ぶ．`ASASVRGGuarded.begin_epoch` に加えて係数の和を0にする．$ c $ は引き継ぐ．
        引数: rng．使用しない．
        戻り値: なし
        """
        super().begin_epoch(rng)
        self._reset_pass_sums()

    @torch.no_grad()
    def step(self, grad_at_snapshot, closure=None, batch_size: int = None):
        r"""
        概要: 内側ループの1ステップ．$ {\mathbf v} = \nabla f_{\mathcal B}({\mathbf w}) - c(\nabla f_{\mathcal B}({\mathbf z}_{s}) - {\mathbf g}_{s}) $ で更新し，
            online なら次のステップの $ c $ を更新する．各パラメータの `.grad` には $ \nabla f_{\mathcal B}({\mathbf w}) $ を設定しておく．
        引数: grad_at_snapshot (Sequence[torch.Tensor])．$ \nabla f_{\mathcal B}({\mathbf z}_{s}) $．closure．使用しない．
            batch_size (int) = None．$ |{\mathcal B}| $．省略時は構築時の並びを使う．
        戻り値: なし
        """
        # カーネルの起動回数を減らすため，全パラメータを `torch._foreach_*` でまとめて更新する．
        assert len(self.param_groups) == 1, "パラメータグループは1つとする"
        k = self._step_count
        size = float(self._current_batch_size(batch_size))
        c = self._c
        params = self._params()
        states = [self.state[p] for p in params]
        grads = [p.grad for p in params]
        snaps = list(grad_at_snapshot)
        lr = self.param_groups[0]["lr"]
        avg = [st["running_avg_params"] for st in states]
        torch._foreach_mul_(avg, k / (k + 1))
        torch._foreach_add_(avg, params, alpha=1.0 / (k + 1))
        torch._foreach_add_([st["grad_sum"] for st in states], grads, alpha=size)
        torch._foreach_add_([st["snapshot_grad_sum"] for st in states], snaps, alpha=size)
        b_sq = torch.sum(torch.stack(torch._foreach_norm(snaps)).double() ** 2)
        correction = torch._foreach_sub(snaps, [st["snapshot_gradient"] for st in states])
        torch._foreach_mul_(correction, c.to(params[0].dtype))
        torch._foreach_add_(params, grads, alpha=-lr)
        torch._foreach_add_(params, correction, alpha=lr)
        self._num_samples += int(size)
        self._step_count += 1
        self._m2_sum += size * b_sq
        self._c_sum += c
        self._c_min = torch.minimum(self._c_min, c)
        self._c_last_used = c
        if self.rule == "online":
            self._update_online()

    @torch.no_grad()
    def _partial_estimates(self):
        r"""
        概要: 現在までの部分和から $ \hat\sigma_{B}^{2} $ と $ \widehat{\|{\mathbf e}_{s}\|^{2}} $ を求める（2ステップ目以降）．
            複製を作らないよう，$ \|{\mathbf g} - {\mathbf S}/n\|^{2} = \|{\mathbf g}\|^{2} - 2\langle{\mathbf g}, {\mathbf S}\rangle/n + \|{\mathbf S}\|^{2}/n^{2} $
            （$ {\mathbf S} $ は部分和）をパラメータの型の内積で求め，float64 で足し合わせる．
        引数: なし
        戻り値: (noise_var, error_sq) (torch.Tensor, torch.Tensor)．いずれも0次元．
        """
        k, n = self._step_count, float(self._num_samples)
        h_sq = torch.zeros((), dtype=torch.float64, device=self._c.device)
        diff_sq = torch.zeros((), dtype=torch.float64, device=self._c.device)
        for p in self._params():
            state = self.state[p]
            s_flat = state["snapshot_grad_sum"].reshape(-1)
            g_flat = state["snapshot_gradient"].reshape(-1)
            ss = torch.dot(s_flat, s_flat).double()
            h_sq += ss / n ** 2
            diff_sq += torch.dot(g_flat, g_flat).double() - 2.0 * torch.dot(g_flat, s_flat).double() / n + ss / n ** 2
        noise_var = torch.clamp(self._m2_sum / n - h_sq, min=0.0) * (k / (k - 1))
        error_sq = torch.clamp(diff_sq - noise_var * (1.0 / k - 1.0 / self.K), min=0.0)
        return noise_var, error_sq

    @torch.no_grad()
    def _update_online(self) -> None:
        r"""
        概要: online の規則で次のステップの $ c $ を更新する．`update_every` ステップごとと最後のステップで推定し，
            `warmup` ステップ未満では推定だけ行い $ c $ は変えない．
        引数: なし
        戻り値: なし
        """
        k = self._step_count
        if k < 2 or (k % self.update_every != 0 and k != self.K):
            return
        noise_var, error_sq = self._partial_estimates()
        self._last_noise_est, self._last_error_est = noise_var, error_sq
        if self._step_count >= self.warmup:
            self._c = optimal_coefficient(noise_var, error_sq, self.kappa)

    @torch.no_grad()
    def epoch_statistics(self) -> dict:
        r"""
        概要: 外側ループの終了時の統計量を返す（状態は変えない）．`ASASVRGGuarded.epoch_statistics` に加え，
            ミニバッチ勾配の分散と係数の要約を返す．
        引数: なし
        戻り値: stats (dict)．`error_sq`，`full_grad_norm_sq`，`ratio` に加え，
            `noise_var` (float)：$ \hat\sigma_{B}^{2} $（外側ループ全体から求めた値）．
            `noise_ratio` (float)：$ \hat\sigma_{B}^{2}/\|\nabla f({\mathbf z}_{s})\|^{2} $．
            `coef_mean`，`coef_min` (float)：この外側ループで使った $ c $ の平均と最小値．
            `coef_last` (float)：この外側ループの最後のステップで使った $ c $．
        """
        stats = super().epoch_statistics()
        k, n = self._step_count, float(self._num_samples)
        full_sq = stats["full_grad_norm_sq"]
        noise_var = max(self._m2_sum.item() / n - full_sq, 0.0) * (k / (k - 1)) if k > 1 else float("nan")
        stats.update({
            "noise_var": noise_var,
            "noise_ratio": noise_var / full_sq if full_sq > 0.0 else float("nan"),
            "coef_mean": self._c_sum.item() / k,
            "coef_min": self._c_min.item(),
            "coef_last": self._c_last_used.item(),
        })
        return stats

    @torch.no_grad()
    def end_pass(self, stats: dict) -> None:
        r"""
        概要: 外側ループの終了時（`epoch_statistics` の後）に呼ぶ．lag なら厳密な誤差から次の外側ループの $ c $ を決める．
            online では最後のステップで更新した $ c $ をそのまま引き継ぐ．
        引数: stats (dict)．`epoch_statistics` の戻り値．
        戻り値: なし
        """
        if self.rule != "lag":
            return
        device = self._c.device
        noise_var = torch.tensor(stats["noise_var"], dtype=torch.float64, device=device)
        error_sq = torch.tensor(stats["error_sq"], dtype=torch.float64, device=device)
        self._c = optimal_coefficient(noise_var, error_sq, self.kappa)

    def get_coefficient(self) -> float:
        r"""
        概要: 次のステップで使う $ c $ を返す．
        引数: なし
        戻り値: c (float)．
        """
        return float(self._c.item())
