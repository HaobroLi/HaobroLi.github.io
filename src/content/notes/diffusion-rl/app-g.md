---
book: "diffusion-rl"
order: 17
title: "第 G 章 读懂 Itô 公式所需的三个计算"
group: "appendix"
prevSlug: "app-f"
prevTitle: "第 F 章 两步采样的完整反传与截断反传"
nextSlug: "app-h"
nextTitle: "第 H 章 正文省略的推导"
---

<a id="app-F"></a>

为什么随机链式法则保留二阶项？因为一步布朗增量的平方与时间步长同阶。先计算这个量级，再计算随机积分的均值与方差。

本附录用一维标准布朗运动 $w_t$ 说明，随机源只有它的增量，因此期望简写为不带下标的 $\mathbb E$。布朗增量满足 $\Delta w\sim\mathcal N(0,h)$，所以 $\mathbb E\Delta w=0$、$\mathbb E(\Delta w)^2=h$。将增量写成 $\sqrt h\xi$，便得到 Euler–Maruyama 的随机项。与确定性位移 $bh$ 相比，单步噪声的绝对尺度较大，但其方向随机，长期累积按方差相加。

这里用一维状态说明，$b$ 为当前漂移，$g$ 为噪声系数，$f$ 为光滑标量函数，$\frac{df}{dy}$ 与 $\frac{d^2f}{dy^2}$ 分别为它对状态的一阶和二阶导数。对 $f(y_t)$ 展开，若 $\Delta y=bh+g\Delta w$，则
$$
f(y+\Delta y)-f(y)
=\frac{df}{dy}(y)(bh+g\Delta w)+\frac12\frac{d^2f}{dy^2}(y)(bh+g\Delta w)^2+\cdots.
$$
平方中的 $b^2h^2$ 为 $h^2$ 量级，$2bgh\Delta w$ 为 $h^{3/2}$ 量级，而 $g^2(\Delta w)^2$ 为 $h$ 量级。最后一项与漂移同阶，所以留下 $\frac12g^2\frac{d^2f}{dy^2}h$。

更精确地，把长度为 1 的区间分成 $N$ 个独立增量，$h=1/N$，则
$$
\mathbb E\sum_k(\Delta w_k)^2=1,
$$
$$
\operatorname{Var}\left(\sum_k(\Delta w_k)^2\right)
=N\cdot2h^2=2/N\to0.
$$
因此平方增量和趋于时间长度，这就是二次变差 $d[w]_t=dt$ 的来源。它使随机链式法则比普通链式法则多一个二阶项。

随机积分的系数只依赖已经观察到的状态，下一步布朗增量的条件均值为零。因此可以逐步计算积分的均值。

离散近似为 $\sum_k f_k\Delta w_k$，其中 $f_k$ 是第 $k$ 步的积分系数，$\mathcal F_{t_k}$ 表示截至该步开始前已知的全部路径信息，$f_k$ 只依赖这些信息。条件化到该时刻：
$$
\mathbb E[f_k\Delta w_k\mid\mathcal F_{t_k}]
=f_k\mathbb E[\Delta w_k\mid\mathcal F_{t_k}]=0.
$$
对各步相加，均值仍为零。方差由对角项保留：
$$
\mathbb E\left(\sum_kf_k\Delta w_k\right)^2
=\mathbb E\sum_kf_k^2h_k.
$$
极限中得到 $\mathbb E(\int f\,dW)^2=\mathbb E\int f^2dt$。正文式 [(8.10)](/notes/diffusion-rl/ch-08/#eq-7-9)将它用于两个随机积分的交叉形式，以连接 score-function gradient 与 value gradient。
