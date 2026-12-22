---
book: "diffusion-theory"
order: 16
title: "附录：原论文配方与离散时间实现（选读）"
group: "appendix"
prevSlug: "appendix-code"
prevTitle: "附录：PyTorch 实现与运行方式"
nextSlug: "appendix-brownian"
nextTitle: "附录：布朗运动、Itô 积分与 Fokker–Planck 方程"
---

正文只推导各方法共用的数学结构。本附录收录原论文的离散噪声序列、损失权重与采样循环，以及对应的离散时间实现，供复算与对照原文时查阅。各节的时间方向与记号沿用对应正文：$P$ 是概率分布，$p$ 是密度，$p_{\boldsymbol\theta,t}(\boldsymbol z)=p_{\boldsymbol\theta}(t,\boldsymbol z)$ 是[模型密度的时间切片](/notes/diffusion-theory/03-ode-and-density/#eq-cnf-model-definition)。第 14 节的离散相邻步 EMA consistency 只作对照，正文采用的连续时间实现见[代码附录的 FACM](/notes/diffusion-theory/appendix-code/#code-facm)。

## 1. CNF 的 likelihood 训练实现

<a id="legacy-03-code-cnf"></a>

连续归一化流（Continuous Normalizing Flow，CNF）通过沿 ODE 轨迹积分对数密度的瞬时变化率，可以直接对训练样本计算对数似然（log-likelihood）并更新网络参数，无需预先构造速度匹配标签。给定观测样本 $\boldsymbol x\in\mathbb R^d$，我们从终点时刻 $t=1$ 沿速度场 $\boldsymbol v_{\boldsymbol\theta}$ 反向求解 ODE 至起点 $t=0$ 得到噪声编码 $\boldsymbol e_{\boldsymbol\theta}(\boldsymbol x)$，沿途的反向轨迹记为 $\boldsymbol y_t^{\boldsymbol x}$（记号同[第 3 章 §3.3](/notes/diffusion-theory/03-ode-and-density/#sec-cnf-likelihood-training)），并由连续性方程的对数密度积分公式计算对数似然与最大似然训练损失：

<a id="legacy-03-eq-code-cnf"></a>
$$

\log p_{\boldsymbol\theta,1}(\boldsymbol x)
=\log p_0(\boldsymbol e_{\boldsymbol\theta}(\boldsymbol x))
-\int_0^1\nabla\cdot\boldsymbol v_{\boldsymbol\theta}(\boldsymbol y_t^{\boldsymbol x},t)\,dt,\qquad \widehat{\mathcal L}_{\mathrm{CNF}}
=-\frac1B\sum_{i=1}^B\log p_{\boldsymbol\theta,1}(\boldsymbol x_i).
$$

在下面的二维代码中，数据记为 `y`，状态 `x` 与速度 `v` 的张量形状均为 `[B, 2]`，对数密度与散度（divergence）的形状为 `[B]`。由于样本维数 $d=2$ 较小且网络对各个 batch 样本独立前向计算，代码通过循环对 `v[:, j].sum()` 关于输入 `x` 求自动微分梯度，精确提取出每个样本雅可比矩阵的第 `j` 个对角元 $\frac{\partial v_{\boldsymbol\theta,j}}{\partial x_j}$ 并累加得到散度 $\nabla\cdot\boldsymbol v_{\boldsymbol\theta}$；设置 `create_graph=True` 可将散度项以及反向 Euler 积分路径纳入计算图，使 `loss.backward()` 能够计算对数似然关于网络参数 $\boldsymbol\theta$ 的梯度。训练完成后，生成新样本与编码重建均调用[公共求解器](/notes/diffusion-theory/appendix-code/#code-samplers) `ode`（二阶 Heun 法）完成积分，基础网络 `Model` 定义见[公共实现](/notes/diffusion-theory/appendix-code/#common)。

<!-- code: experiments/torch_models.py#cnf -->

```python
def cnf_logp(model, y, steps=16):
    x = y.clone().requires_grad_(True)              # inverse solve: 1 -> 0
    divergence_integral = torch.zeros(len(y), dtype=y.dtype)
    h = 1. / steps
    for k in range(steps):
        t = torch.full((len(y), 1), 1 - k * h, dtype=y.dtype)
        v = model(x, t)
        div = torch.zeros(len(y), dtype=y.dtype)
        for j in range(y.shape[-1]):              # exact trace in 2D
            dv = torch.autograd.grad(v[:, j].sum(), x, create_graph=True)[0]
            div = div + dv[:, j]
        divergence_integral = divergence_integral + h * div
        x = x - h * v                             # keep graph through solver
    logp0 = -.5 * (x.square() + math.log(2 * math.pi)).sum(-1)
    return logp0 - divergence_integral

def train_cnf(updates=40, batch=32, integration_steps=16, lr=1e-3):
    model = Model()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(updates):
        y = sample_data(batch)
        loss = -cnf_logp(model, y, integration_steps).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                           # includes derivative of div
        optimizer.step()
    generated = ode(model, torch.randn(batch, 2), steps=64)
    encoded = ode(model, y, steps=64, start=1., end=0.)
    reconstruction = ode(model, encoded, steps=64)
    return model, reconstruction, generated
```

## 2. 用分部积分消去未知 score

在未知数据真实密度 $p(\boldsymbol z)$ 的表达式时，直接最小化网络输出 $\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z)\in\mathbb R^d$ 与真实边缘 score $\boldsymbol s(\boldsymbol z)=\nabla_{\boldsymbol z}\log p(\boldsymbol z)\in\mathbb R^d$ 之间的均方误差（显式分数匹配，Explicit Score Matching）会面临 $\boldsymbol s(\boldsymbol z)$ 无法直接求值的问题。经典分数匹配（Implicit Score Matching）通过分部积分消去这一未知项。设目标密度 $p(\boldsymbol z)>0$ 处处光滑且在无穷远处迅速衰减使得边界积分为零，考察显式分数匹配目标函数：

<a id="legacy-04-eq-142"></a>

$$

J(\boldsymbol{\theta})=\frac12\mathbb E_{\boldsymbol z\sim p(\boldsymbol z)}\|\boldsymbol{s}_{\boldsymbol{\theta}}-\boldsymbol{s}\|^2.
$$

将欧氏范数平方展开为三项：

<a id="legacy-04-eq-143"></a>

$$

J(\boldsymbol{\theta})=\frac12\mathbb E_{\boldsymbol z\sim p(\boldsymbol z)}\|\boldsymbol{s}_{\boldsymbol{\theta}}\|^2
-\mathbb E_{\boldsymbol z\sim p(\boldsymbol z)}[\boldsymbol{s}_{\boldsymbol{\theta}}^\top \boldsymbol{s}]+\frac12\mathbb E_{\boldsymbol z\sim p(\boldsymbol z)}\|\boldsymbol{s}\|^2.
$$

对于中间的交叉内积项，利用恒等式 $p(\boldsymbol z)\boldsymbol{s}(\boldsymbol z)=p(\boldsymbol z)\nabla_{\boldsymbol z}\log p(\boldsymbol z)=\nabla_{\boldsymbol z} p(\boldsymbol z)$，并对每个空间坐标 $z_i$ 执行分部积分：

<a id="legacy-04-eq-144"></a>

$$

\begin{aligned}
\mathbb E_{\boldsymbol z\sim p(\boldsymbol z)}[\boldsymbol{s}_{\boldsymbol{\theta}}^\top \boldsymbol{s}]
&=\int \boldsymbol{s}_{\boldsymbol{\theta}}^\top\nabla p\,d\boldsymbol{z} =\sum_i\int \boldsymbol{s}_{\boldsymbol{\theta},i}\partial_i p\,d\boldsymbol{z}\\&=-\sum_i\int p\partial_i \boldsymbol{s}_{\boldsymbol{\theta},i}\,d\boldsymbol{z} =-\mathbb E_{\boldsymbol z\sim p(\boldsymbol z)}[\nabla\cdot \boldsymbol{s}_{\boldsymbol{\theta}}].
\end{aligned}
$$

将其代回式 [(143)](#legacy-04-eq-143)，并将不含参数 $\boldsymbol\theta$ 的常数项记为 $C=\frac12\mathbb E_{\boldsymbol z\sim p(\boldsymbol z)}\|\boldsymbol s\|^2$，即得无需知道真实 score $\boldsymbol s$ 的隐式分数匹配目标：

<a id="legacy-04-eq-145"></a>

$$

J(\boldsymbol{\theta})=\mathbb E_{\boldsymbol z\sim p(\boldsymbol z)}\left[\frac12\|\boldsymbol{s}_{\boldsymbol{\theta}}\|^2+\nabla\cdot \boldsymbol{s}_{\boldsymbol{\theta}}\right]+C.
$$

尽管上式消去了未知的 $\boldsymbol s(\boldsymbol z)$，但在高维空间中每次训练更新仍需计算网络输出关于输入的雅可比迹（散度 $\nabla\cdot\boldsymbol s_{\boldsymbol\theta}$）；为此，[第 4 章正文的去噪分数匹配（DSM）推导](/notes/diffusion-theory/04-learning-the-flow/#eq-146)改用已知高斯扰动核的条件 score 作为直接回归标签，从而避免了计算空间散度。

## 3. SMLD 的离散噪声层与 annealed Langevin 实现

<a id="legacy-05-sec-smld-ncsn"></a>

### 3.1. 条件标签与多层采样

除了像 DDPM 那样从马尔可夫转移链与 ELBO 导出噪声回归外，另一种代表性路线是先在一系列不同方差的高斯平滑分布上估计边缘 score，再借助朗之万动力学（Langevin dynamics）从高噪声向低噪声逐层采样。Song 与 Ermon 的工作（汇总于 [Score SDE](https://arxiv.org/abs/2011.13456v2) §2.1）将这一框架称为基于朗之万动力学的分数匹配（Score Matching with Langevin Dynamics，SMLD），并将接收噪声水平作为输入的分数网络称为噪声条件分数网络（Noise Conditional Score Network，NCSN）。之所以需要引入多个噪声水平，是因为真实高维数据往往集中在低维流形附近，在远离数据流形的低密度空白区域既缺乏训练样本来准确估计 score，也难以为朗之万采样提供指向数据区的梯度；通过施加不同尺度的高斯扰动，先在较宽的平滑密度上引导样本向数据高密度区聚集，再逐步降低噪声尺度还原细节，即可稳定地完成采样。

设共有 $L\ge2$ 个递增的预设噪声标准差 $0<\sigma_1<\cdots<\sigma_L$，用离散索引 $i\in\{1,\ldots,L\}$ 表示第 $i$ 个噪声层。固定干净数据样本 $\boldsymbol x\in\mathbb R^d$，第 $i$ 层带噪状态 $\boldsymbol z_i$ 的条件分布、边缘密度 $q_i(\boldsymbol z)$ 以及条件 score 分别为：

<a id="legacy-05-eq-smld-kernel"></a>

$$

\begin{gathered}
\boldsymbol z_i=\boldsymbol x+\sigma_i\boldsymbol e,\qquad
\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d),\quad \boldsymbol e\perp\boldsymbol x,\\
q_i(\boldsymbol z\mid\boldsymbol x)
=\mathcal N(\boldsymbol z;\boldsymbol x,\sigma_i^2\boldsymbol I_d),\qquad q_i(\boldsymbol z)=\int q_i(\boldsymbol z\mid\boldsymbol x)\,P_{\mathrm{data}}(d\boldsymbol x),\\
\nabla_{\boldsymbol z}\log q_i(\boldsymbol z\mid\boldsymbol x)
=-\frac{\boldsymbol z-\boldsymbol x}{\sigma_i^2}
=-\frac{\boldsymbol e}{\sigma_i}\quad\text{在采到的 }\boldsymbol z\text{ 处}.
\end{gathered}
$$

注意此处的 $q_i(\boldsymbol z\mid\boldsymbol x)$ 是从干净数据 $\boldsymbol x$ 直接加噪到第 $i$ 层的累积扰动核；若将其写成相邻层之间的马尔可夫转移链（如[正文 VE 离散链](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-ve-telescoping)），则从第 $i-1$ 层到第 $i$ 层的单步新增方差为 $\sigma_i^2-\sigma_{i-1}^2$（正如[DDPM](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-1)中需区分单步方差 $\beta_i$ 与累积方差 $1-\bar\alpha_i$）。记分数网络为 $\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z,i)\in\mathbb R^d$，在训练时均匀抽取层索引 $i$、数据样本 $\boldsymbol x\sim p_{\mathrm{data}}$ 与标准正态噪声 $\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$，并以 $\sigma_i^2$ 作为各层的损失权重，可得 SMLD 的去噪分数匹配目标：

<a id="legacy-05-eq-smld-objective"></a>

$$

\begin{aligned}
\mathcal L_{\mathrm{SMLD}}(\boldsymbol\theta)
&=\mathbb E_{i\sim\mathrm{Unif}\{1,\ldots,L\}}
\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}
\mathbb E_{\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}
\left[\sigma_i^2\left\|\boldsymbol s_{\boldsymbol\theta}(\boldsymbol x+\sigma_i\boldsymbol e,i)
+\frac{\boldsymbol e}{\sigma_i}\right\|^2\right]\\
&=\mathbb E_{i\sim\mathrm{Unif}\{1,\ldots,L\}}
\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}
\mathbb E_{\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}
\left[\|\sigma_i\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z_i,i)+\boldsymbol e\|^2\right].
\end{aligned}
$$

由[第 4 章条件 score 的后验期望性质](/notes/diffusion-theory/04-learning-the-flow/#sec-8-2)与[DSM 平方展开恒等式](/notes/diffusion-theory/04-learning-the-flow/#eq-147)可知，最小化上式得到的理论最优预测函数即为第 $i$ 层的边缘 score $\nabla_{\boldsymbol z}\log q_i(\boldsymbol z)$。选择与方差成正比的自然权重 $\sigma_i^2$（对应 DDPM 中的 $1-\bar\alpha_i$），是因为条件 score 标签本身的二阶矩与方差成反比：

<a id="legacy-05-eq-score-weight-scale"></a>

$$

\mathbb E_{\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}
\left[\left\|-\frac{\boldsymbol e}{\sigma_i}\right\|^2\right]=\frac d{\sigma_i^2},\qquad \mathbb E_{\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}
\left[\left\|-\frac{\boldsymbol e}{\sqrt{1-\bar\alpha_i}}\right\|^2\right]
=\frac d{1-\bar\alpha_i}.
$$

乘以 $\sigma_i^2$ 或 $1-\bar\alpha_i$ 恰好将不同噪声尺度下的回归目标归一化为单位方差尺度 $\mathbb E\|\boldsymbol e\|^2=d$。

<a id="legacy-05-sec-annealed-langevin"></a>

训练得到各噪声层的分数网络 $\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z,i)$ 后，SMLD 采用退火朗之万动力学（Annealed Langevin Dynamics）从最高噪声层 $i=L$ 向最低噪声层 $i=1$ 逐层采样。在固定的第 $i$ 层内部，设朗之万迭代步数为 $M$（内层步索引 $j=0,\ldots,M-1$），步长为 $\Delta\varsigma_i>0$，每步抽取独立的标准正态噪声 $\boldsymbol\xi_{i,j}\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$，迭代公式为：

<a id="legacy-05-eq-annealed-langevin"></a>

$$

\begin{gathered}
\boldsymbol y_i^{j+1}
=\boldsymbol y_i^j+\Delta\varsigma_i\boldsymbol s_{\boldsymbol\theta}(\boldsymbol y_i^j,i)
+\sqrt{2\Delta\varsigma_i}\,\boldsymbol\xi_{i,j},\qquad
\boldsymbol\xi_{i,j}\sim\mathcal N(\boldsymbol0,\boldsymbol I_d),\\
\boldsymbol y_L^0\sim\mathcal N(\boldsymbol0,\sigma_L^2\boldsymbol I_d),\qquad
\boldsymbol y_{i-1}^0=\boldsymbol y_i^M,\qquad i=L,L-1,\ldots,2.
\end{gathered}
$$

即在第 $i$ 层连续运行 $M$ 步朗之万更新后，将所得状态 $\boldsymbol y_i^M$ 作为下一层 $i-1$ 的初值 $\boldsymbol y_{i-1}^0$，整个采样过程共调用分数网络 $LM$ 次（在固定层内使用 $\Delta\varsigma_i\boldsymbol s_{\boldsymbol\theta}+\sqrt{2\Delta\varsigma_i}\boldsymbol\xi$ 保持边缘密度 $q_i$ 不变的平稳分布证明见[第 6 章朗之万校正器分析](/notes/diffusion-theory/06-sampling-and-error/#sec-langevin-corrector)）。<span style="color: #B52B2B;">SMLD 在训练阶段利用干净数据与已知高斯噪声直接构造各层的条件 score 标签；在采样阶段则固定网络参数，在每个噪声层内部沿网络输出的 score 方向叠加强度为 $\sqrt{2\Delta\varsigma_i}$ 的布朗噪声迭代 $M$ 步，再逐层降低噪声尺度直至逼近数据分布。</span>

<a id="legacy-05-code-smld-md"></a>

下面给出 SMLD 训练与退火朗之万采样的 PyTorch 实现（复用[公共模块](/notes/diffusion-theory/appendix-code/#model-common)中的 `Model` 与 `sample_data`）。为了直接采用单位尺度的噪声均方误差，代码中令 `model(z, time)` 输出无量纲的噪声预测 $\hat{\boldsymbol e}_{\boldsymbol\theta}$，在采样时通过 `-model(z, time) / sigma` 换算为边缘 score $\boldsymbol s_{\boldsymbol\theta}$。代码在 $[0.1,3.0]$ 区间上按等比数列设置 $L=16$ 个噪声水平，采样时从最高噪声层 $\mathcal N(\boldsymbol0,\sigma_L^2\boldsymbol I_2)$ 出发逐层迭代（末端若需进一步消除最低噪声层的残余方差，可接上[Tweedie 后验均值去噪步](/notes/diffusion-theory/06-sampling-and-error/#sec-pc-denoising)）。

```python
import math
import torch
from experiments.torch_course import Model, sample_data

def train_smld_md(updates=100, batch=64, levels=16, lr=2e-3):
    model = Model()                                  # epsilon prediction: [B, 2]
    sigmas = torch.logspace(-1., math.log10(3.), levels)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(updates):
        x0 = sample_data(batch)                      # [B, 2], refreshed data
        index = torch.randint(levels, (batch,))
        time = index[:, None].to(x0.dtype) / (levels - 1)
        sigma = sigmas[index, None]                  # [B, 1]
        eps = torch.randn_like(x0)
        z = x0 + sigma * eps
        loss = (model(z, time) - eps).square().sum(-1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                             # x0, index and eps stay fixed
        optimizer.step()
    return model, sigmas

@torch.no_grad()
def sample_smld_md(model, sigmas, batch=64, inner_steps=4, base_step=5e-4):
    model.eval()
    z = sigmas[-1] * torch.randn(batch, 2)
    for index in range(len(sigmas) - 1, -1, -1):
        sigma = sigmas[index]
        time = torch.full((batch, 1), index / (len(sigmas) - 1))
        eta = base_step * (sigma / sigmas[0]).square()
        for _ in range(inner_steps):
            score = -model(z, time) / sigma
            z = z + eta * score + (2 * eta).sqrt() * torch.randn_like(z)
    return z
```

SMLD 的多层高斯训练与 DDPM 的噪声回归训练已在[第 5 章的一般高斯扰动核框架](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-unified-score-training)中统一；退火朗之万采样与反向时间 SDE 的结合则构成了[第 6 章的 Predictor–Corrector 采样器](/notes/diffusion-theory/06-sampling-and-error/#sec-langevin-corrector)。

## 4. sub-VP 方差的积分因子计算

<a id="legacy-05-sec-subvp-kernel"></a>

### 4.1. 条件均值与噪声方差

在 VP SDE 中，线性漂移系数 $-\frac12\beta(\tau)$ 确定了干净信号随时间的指数衰减率。如果在保持这一线性漂移项不变的同时减小瞬时注入的扩散噪声幅度，则可以在保留相同条件均值系数的前提下获得更小的条件噪声方差。[Score SDE](https://arxiv.org/abs/2011.13456v2) §3.4 与 Appendix B（原论文公式 (27)–(29)）据此提出了 sub-VP SDE。下面我们利用积分因子法推导 sub-VP SDE 的精确高斯扰动核。

记累积噪声率积分为 $B_\tau=\int_0^\tau\beta(r)\,dr$（其中 $\beta(\tau)>0$），信号衰减系数为 $a_\tau=e^{-B_\tau/2}$。sub-VP 的前向随机微分方程定义为：

<a id="legacy-05-eq-subvp-sde"></a>

$$

d\boldsymbol z_\tau=-\frac12\beta(\tau)\boldsymbol z_\tau d\tau
+\sqrt{\beta(\tau)(1-e^{-2B_\tau})}\,d\boldsymbol w_\tau.
$$

当固定初始干净数据 $\boldsymbol z_0=\boldsymbol x$ 时，由于漂移项与 VP SDE 完全相同，其条件均值保持为 $a_\tau\boldsymbol x=e^{-B_\tau/2}\boldsymbol x$。为了求解条件协方差 $b_\tau^2\boldsymbol I_d$ 中的标量方差 $b_\tau^2$，我们将线性漂移系数 $2\kappa(\tau)=-\beta(\tau)$ 与扩散平方 $g(\tau)^2=\beta(\tau)(1-e^{-2B_\tau})$ 代入[第 5 章线性 SDE 的方差常微分方程](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-linear-moment-odes)，并乘以[积分因子](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-covariance-integrating-factor) $e^{B_\tau}$：

<a id="legacy-05-eq-subvp-variance-ode"></a>

$$

\begin{gathered}
\frac{db_\tau^2}{d\tau}+\beta(\tau)b_\tau^2
=\beta(\tau)(1-e^{-2B_\tau}),\qquad b_0=0,\\
\frac{d}{d\tau}(e^{B_\tau}b_\tau^2)
=e^{B_\tau}\beta(\tau)(1-e^{-2B_\tau}),\qquad b_\tau^2=e^{-B_\tau}\int_0^\tau
\beta(r)(e^{B_r}-e^{-B_r})dr.
\end{gathered}
$$

在右端积分中作换元 $u=B_r$，利用 $du=\beta(r)\,dr$ 将积分区间从 $r\in[0,\tau]$ 变换为 $u\in[0,B_\tau]$：

<a id="legacy-05-eq-subvp-variance-integral"></a>

$$

\begin{aligned}
b_\tau^2
&=e^{-B_\tau}\int_0^{B_\tau}(e^u-e^{-u})du =e^{-B_\tau}[e^u+e^{-u}]_{0}^{B_\tau}\\&=e^{-B_\tau}(e^{B_\tau}+e^{-B_\tau}-2) =1+e^{-2B_\tau}-2e^{-B_\tau}\\&=(1-e^{-B_\tau})^2.
\end{aligned}
$$

由此得到 sub-VP SDE 在时刻 $\tau$ 的高斯扰动核密度为：

<a id="legacy-05-eq-subvp-kernel"></a>

$$

q_\tau^{\mathrm{subVP}}(\boldsymbol z\mid\boldsymbol x)
=\mathcal N\!\left(\boldsymbol z;
 e^{-B_\tau/2}\boldsymbol x,(1-e^{-B_\tau})^2\boldsymbol I_d\right).
$$

对比 VP 与 sub-VP 的扰动核可以看到：VP 的条件方差为 $1-e^{-B_\tau}$、条件标准差为 $\sqrt{1-e^{-B_\tau}}$，而 sub-VP 的条件标准差为 $1-e^{-B_\tau}$、条件方差为 $(1-e^{-B_\tau})^2$。进一步，设初始数据分布的协方差矩阵为 $\boldsymbol\Sigma_0$，则 VP 与 sub-VP 在时刻 $\tau$ 的无条件总协方差矩阵满足半正定序关系：

<a id="legacy-05-eq-subvp-covariance-bound"></a>

$$

\begin{gathered}
\boldsymbol\Sigma_\tau^{\mathrm{VP}}
=e^{-B_\tau}\boldsymbol\Sigma_0+(1-e^{-B_\tau})\boldsymbol I_d,\qquad \boldsymbol\Sigma_\tau^{\mathrm{subVP}}
=e^{-B_\tau}\boldsymbol\Sigma_0+(1-e^{-B_\tau})^2\boldsymbol I_d,\\
\boldsymbol\Sigma_\tau^{\mathrm{VP}}-\boldsymbol\Sigma_\tau^{\mathrm{subVP}}
=e^{-B_\tau}(1-e^{-B_\tau})\boldsymbol I_d\succeq\boldsymbol0.
\end{gathered}
$$

上式表明在任意时刻 $\tau>0$，sub-VP 的协方差矩阵均小于或等于 VP 的协方差矩阵，且当 $B_\tau\to\infty$ 时两者的边缘分布均收敛于标准正态先验 $\mathcal N(\boldsymbol0,\boldsymbol I_d)$。<span style="color: #B52B2B;">sub-VP 保持了与 VP 相同的信号衰减均值 $e^{-B_\tau/2}\boldsymbol x$，同时将条件噪声标准差缩小为 $1-e^{-B_\tau}$；训练阶段依然直接通过高斯重参数化抽样计算噪声回归损失，仅需在构造输入与换算 score 时代入对应的标准差 $b_\tau$。</span>

## 5. 从 Fokker–Planck 方程复算 VE/VP 的条件速度

还有一条检查路线：从条件 SDE 出发，写 Fokker–Planck 方程，再改写成连续性方程，最后反转时间。[Flow Matching](https://arxiv.org/abs/2210.02747v2) Appendix D 用这条路线验证 VE/VP 的表达。我们先在加噪方向计算，避免把反向 SDE 的 drift 与 ODE 速度混在一起。

固定 $\boldsymbol x$，设条件过程满足 $d\boldsymbol z_\tau=\boldsymbol f(\boldsymbol z_\tau,\tau)d\tau+g(\tau)d\boldsymbol w_\tau$，其光滑正密度为 $q_\tau(\boldsymbol z\mid\boldsymbol x)$。扩散系数只依赖时间，且密度与系数满足[Fokker–Planck 推导](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-6-2)所用的可积性和边界条件，则

<a id="eq-conditional-fpe-pf"></a>

$$

\begin{gathered}
\partial_\tau q_\tau
=-\nabla_{\boldsymbol z}\cdot(q_\tau\boldsymbol f)
+\frac12g(\tau)^2\Delta_{\boldsymbol z}q_\tau =-\nabla_{\boldsymbol z}\cdot\left[
q_\tau\left(\boldsymbol f-\frac12g(\tau)^2
\nabla_{\boldsymbol z}\log q_\tau\right)\right],\\
\begin{aligned}
\boldsymbol v_\tau(\boldsymbol z\mid\boldsymbol x)
&=\boldsymbol f(\boldsymbol z,\tau)-\frac12g(\tau)^2
\nabla_{\boldsymbol z}\log q_\tau(\boldsymbol z\mid\boldsymbol x),
\end{aligned}\\
\begin{aligned}
\boldsymbol u_t(\boldsymbol z\mid\boldsymbol x)
&=-\boldsymbol v_{1-t}(\boldsymbol z\mid\boldsymbol x).
\end{aligned}
\end{gathered}
$$

这里 $\nabla$ 作用于 $d$ 维状态，$\Delta q=\sum_i\partial_{z_i}^2q$ 是标量 Laplacian。改写使用 $\nabla q=q\nabla\log q$；反转时钟使用 $\partial_t p_t=-\partial_\tau q_\tau$，所以速度整体变号。Brownian 增量不需要、也不能在这一步当作普通数除以 $d\tau$；随机扩散的作用已经进入密度的二阶导数，详见[Brownian 微分记号](/notes/diffusion-theory/appendix-brownian/#sec-differentials)。

对 VE 条件 Gaussian，先对查询位置求 score，再代入 $\boldsymbol f=\boldsymbol0$、$g^2=db_\tau^2/d\tau=2b_\tau\frac{db_\tau}{d\tau}$：

<a id="eq-ve-fpe-crosscheck"></a>

$$

\begin{gathered}
\nabla_{\boldsymbol z}\log q_\tau(\boldsymbol z\mid\boldsymbol x)
=-\frac{\boldsymbol z-\boldsymbol x}{b_\tau^2},\\
\boldsymbol v_\tau^{\mathrm{VE}}(\boldsymbol z\mid\boldsymbol x)
=-\frac12[2b_\tau\frac{db_\tau}{d\tau}]
\left[-\frac{\boldsymbol z-\boldsymbol x}{b_\tau^2}\right]
=\frac{1}{b_\tau}\frac{db_\tau}{d\tau}(\boldsymbol z-\boldsymbol x),\\
\boldsymbol u_t^{\mathrm{VE}}(\boldsymbol z\mid\boldsymbol x)
=-\frac{1}{b_\tau}\frac{db_\tau}{d\tau}(\boldsymbol z-\boldsymbol x),\qquad\tau=1-t.
\end{gathered}
$$

对 VP，条件 score 以 $a_\tau\boldsymbol x$ 为中心；代入收缩 drift 和扩散系数后，把两个 $\boldsymbol z$ 项通分：

<a id="eq-vp-fpe-crosscheck"></a>

$$

\begin{gathered}
\nabla_{\boldsymbol z}\log q_\tau(\boldsymbol z\mid\boldsymbol x)
=-\frac{\boldsymbol z-a_\tau\boldsymbol x}{1-a_\tau^2},
\end{gathered}
$$

<a id="eq-vp-fpe-algebra"></a>

$$

\begin{gathered}
\begin{aligned}
\boldsymbol v_\tau^{\mathrm{VP}}(\boldsymbol z\mid\boldsymbol x)
&=-\frac{\beta(\tau)}2\boldsymbol z
+\frac{\beta(\tau)}{2(1-a_\tau^2)}(\boldsymbol z-a_\tau\boldsymbol x)\\&=\frac{\beta(\tau)}{2(1-a_\tau^2)}
[-(1-a_\tau^2)\boldsymbol z+\boldsymbol z-a_\tau\boldsymbol x]\\&=\frac{\beta(\tau)a_\tau}{2(1-a_\tau^2)}(a_\tau\boldsymbol z-\boldsymbol x),
\end{aligned}\\
\begin{aligned}
\boldsymbol u_t^{\mathrm{VP}}(\boldsymbol z\mid\boldsymbol x)
&=\frac{\beta(\tau)a_\tau}{2(1-a_\tau^2)}(\boldsymbol x-a_\tau\boldsymbol z),\qquad\tau=1-t.
\end{aligned}
\end{gathered}
$$

它们分别与[VE 仿射求导](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-ve-conditional-flow)、[VP 仿射求导](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-vp-conditional-velocity)一致。这证明这两种具体构造选到了同一个速度；[密度允许旋转分量](/notes/diffusion-theory/03-ode-and-density/#sec-density-rotation)仍说明密度族本身不唯一确定所有可能的速度。

最后去掉数据端点条件时，必须对端点后验平均。可在积分下对状态求导时，边缘 score 满足

<a id="eq-conditional-marginal-score"></a>

$$

\begin{aligned}
q_\tau(\boldsymbol z)
&=\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}[q_\tau(\boldsymbol z\mid\boldsymbol x)],\\
\nabla_{\boldsymbol z}\log q_\tau(\boldsymbol z)
&=\frac{\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}[\nabla_{\boldsymbol z}q_\tau(\boldsymbol z\mid\boldsymbol x)]}{q_\tau(\boldsymbol z)}\\
&=\frac{\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}[q_\tau(\boldsymbol z\mid\boldsymbol x)\nabla_{\boldsymbol z}\log q_\tau(\boldsymbol z\mid\boldsymbol x)]}{q_\tau(\boldsymbol z)}\\
&=\mathbb E_{\boldsymbol x\sim q_\tau(\boldsymbol x\mid\boldsymbol z)}[\nabla_{\boldsymbol z}\log q_\tau(\boldsymbol z\mid\boldsymbol x)].
\end{aligned}
$$

外层平均先抽 $\boldsymbol x\sim p_{\mathrm{data}}$，再由前向 Gaussian 转移抽带噪状态 $\boldsymbol z_\tau$。若数据有密度，第一个期望就是 $\int q_\tau(\boldsymbol z\mid\boldsymbol x)p_{\mathrm{data}}(\boldsymbol x)d\boldsymbol x$；若只有 $M$ 个训练点，则用 $M^{-1}\sum_iq_\tau(\boldsymbol z\mid\boldsymbol x_i)$。最后一个等号是 Bayes 加权：在固定带噪状态后，按每个数据端点产生这个状态的可能性平均条件 score。VE/VP 的 $\boldsymbol f$ 和 $g$ 不依赖端点，故条件 probability flow 速度平均后得到[边缘 probability flow 速度](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-185)。接下来的代码学习这个边缘 score，并在生成方向分别使用 SDE 和 ODE。

<span style="color: #B52B2B;">前向 SDE drift 是 $\boldsymbol f$，前向 probability flow ODE 速度是 $\boldsymbol f-g^2\boldsymbol s/2$。反转时钟后，ODE 速度整体取负；反向 SDE 则保留随机噪声，score 系数为完整的 $g^2$。直接删掉 SDE 的噪声会漏掉密度补偿。</span>

<a id="code-score_sde"></a>

VP/VE 代码使用加噪时间 tau，训练输入为 $\boldsymbol z_\tau=a_\tau\boldsymbol x+b_\tau\boldsymbol e$。网络输出噪声预测，由 $\boldsymbol s_{\boldsymbol\theta}=-\boldsymbol\epsilon_{\boldsymbol\theta}/b_\tau$ 得到 score；噪声 MSE 等于以 $b_\tau^2$ 加权的 conditional score MSE。VP 取 $\beta(\tau)=0.1+19.9\tau$ 并积分得到 a；VE 取 $b_\tau=0.01(50/0.01)^\tau$，两种 g 都按前面推导计算。训练每轮刷新数据、tau 与噪声，loss 对坐标求和、对样本平均。采样用正反演步长 h，让 tau 逐步减少：SDE drift 是 $-\boldsymbol f(\boldsymbol z,\tau)+g_\tau^2\boldsymbol s_\tau(\boldsymbol z)$，ODE drift 是 $-\boldsymbol f(\boldsymbol z,\tau)+\tfrac12g_\tau^2\boldsymbol s_\tau(\boldsymbol z)$。同一个已训练 score 可以送入两种 sampler。VE 的最低噪声为 0.01，两个分支都只积分到 delta；最后利用 $(\boldsymbol z-b\hat{\boldsymbol e})/a$ 返回去噪均值。有限末端 Gaussian 近似、delta 截断和 Euler 误差均保留在这个数值实现中。

<!-- code: experiments/torch_models.py#score_sde -->

```python
def noise_schedule(tau, kind):
    if kind == 'vp':
        beta = .1 + 19.9 * tau
        a = (-.5 * (.1 * tau + 9.95 * tau.square())).exp()
        b = (1 - a.square()).sqrt()
        g = beta.sqrt()
        return a, b, g, -.5 * beta               # f(x,tau) = last * x
    log_ratio = math.log(50. / .01)
    b = .01 * (log_ratio * tau).exp()
    return torch.ones_like(b), b, b * math.sqrt(2 * log_ratio), torch.zeros_like(b)

def train_score_sde(kind='vp', updates=100, batch=64, lr=2e-3, delta=.01):
    model = Model()                              # stores epsilon prediction
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(updates):
        y = sample_data(batch)
        tau = delta + (1 - delta) * torch.rand(batch, 1)
        a, b, _, _ = noise_schedule(tau, kind)
        eps = torch.randn_like(y)
        x = a * y + b * eps
        loss = mse(model(x, tau), eps)           # b^2 weighted score MSE
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model

@torch.no_grad()
def sample_score_sde(model, kind='vp', stochastic=True, batch=64,
                     steps=128, delta=.01):
    _, terminal_std, _, _ = noise_schedule(torch.ones(batch, 1), kind)
    x = terminal_std * torch.randn(batch, 2)      # terminal Gaussian approximation
    h = (1 - delta) / steps                      # positive reverse-time step
    for k in range(steps):
        tau = torch.full((batch, 1), 1 - k * h)
        a, b, g, drift_coefficient = noise_schedule(tau, kind)
        score = -model(x, tau) / b
        factor = 1. if stochastic else .5
        reverse_drift = -drift_coefficient * x + factor * g.square() * score
        x = x + h * reverse_drift
        if stochastic:
            x = x + g * math.sqrt(h) * torch.randn_like(x)
    tau = torch.full((batch, 1), delta)
    a, b, _, _ = noise_schedule(tau, kind)
    return (x - b * model(x, tau)) / a            # final denoising mean
```

## 6. 离散 schedule、端点约定与三种扰动核的统一代码

<a id="legacy-05-sec-noise-schedule-details"></a>

### 6.1. 等比噪声尺度与线性噪声率

[Score SDE](https://arxiv.org/abs/2011.13456v2) Appendix C 具体规定了 VE SDE 与 VP SDE 所采用的噪声调度函数（noise schedule）。其中，VE 的参数 $\sigma(\tau)$ 直接表示截至时刻 $\tau$ 累积注入的噪声标准差，通常在区间 $[\sigma_{\min},\sigma_{\max}]$（记比值 $R=\sigma_{\max}/\sigma_{\min}>1$）上按等比数列（指数函数）增长；对 $\sigma(\tau)^2$ 求导并开方即可得到瞬时扩散系数 $g_{\mathrm{VE}}(\tau)$：本附录沿用原论文的 $\sigma(\tau)$ 记 VE 的噪声标准差，它就是[第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-linear-sde-kernel)的 $b_\tau$。

<a id="legacy-05-eq-ve-geometric-schedule"></a>

$$

\begin{gathered}
\sigma_i=\sigma_{\min}R^{(i-1)/(L-1)},\quad i=1,\ldots,L,\qquad
\sigma(\tau)=\sigma_{\min}R^\tau,\quad 0\le\tau\le1,\\
\frac{d\sigma}{d\tau}=\sigma(\tau)\log R,\qquad
\frac{d\sigma^2}{d\tau}=2\sigma(\tau)^2\log R,\qquad g_{\mathrm{VE}}(\tau)=\sigma(\tau)\sqrt{2\log R}.
\end{gathered}
$$

在使用指数调度 $\sigma(\tau)=\sigma_{\min}R^\tau$ 时，由于 $\sigma(0)=\sigma_{\min}>0$，若从确定的干净数据 $\boldsymbol z_0=\boldsymbol x$ 出发积分到 $\tau$，按[线性 SDE 方差积分公式](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-linear-sde-kernel)累积的条件方差为 $\sigma(\tau)^2-\sigma_{\min}^2$；若在初始时刻预先施加方差为 $\sigma_{\min}^2$ 的高斯平滑 $\boldsymbol z_0\mid\boldsymbol x\sim\mathcal N(\boldsymbol x,\sigma_{\min}^2\boldsymbol I_d)$，则任意正时刻 $\tau\in(0,1]$ 的扰动核恰好与 SMLD 的 $\mathcal N(\boldsymbol x,\sigma(\tau)^2\boldsymbol I_d)$ 完全一致。在实际训练与采样中，计算均限制在截断区间 $\tau\in[\delta,1]$（$\delta>0$）上进行。

相比之下，VP SDE 采用随时间 $\tau\in[0,1]$ 线性增长的瞬时噪声率函数 $\beta(\tau)$。设离散加噪总步数为 $N$（时间步长 $h=1/N$），则连续噪声率 $\beta(\tau)$、离散单步方差 $\beta_k^{(N)}$、累积积分 $B_\tau=\int_0^\tau\beta(r)\,dr$ 与信号系数 $a_\tau=e^{-B_\tau/2}$ 分别为：

<a id="legacy-05-eq-vp-linear-rate"></a>

$$

\begin{gathered}
\beta(\tau)=\beta_{\min}+(\beta_{\max}-\beta_{\min})\tau,\\
\beta_k^{(N)}=\frac1N\left[\beta_{\min}
+\frac{k-1}{N-1}(\beta_{\max}-\beta_{\min})\right],\qquad k=1,\ldots,N,\\
B_\tau=\int_0^\tau[\beta_{\min}+(\beta_{\max}-\beta_{\min})r]dr
=\beta_{\min}\tau+\frac12(\beta_{\max}-\beta_{\min})\tau^2,\\
a_\tau=\exp\!\left[-\frac12\beta_{\min}\tau
-\frac14(\beta_{\max}-\beta_{\min})\tau^2\right].
\end{gathered}
$$

上式清晰地展示了[第 5 章 DDPM 连续时间极限](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-ddpm-increment)中的尺度关系 $\beta_k^{(N)}=\beta(\tau_k)h$：当总步数 $N$ 增大时，单步方差 $\beta_k^{(N)}$ 按 $1/N$ 比例缩小，从而使单位时间内的噪声率 $\beta(\tau)$ 保持固定（例如 Score SDE 原论文取 $\beta_{\min}=0.1$、$\beta_{\max}=20$，在 $N=1000$ 步下对应单步方差 $\beta_k^{(N)}$ 从 $10^{-4}$ 线性增至 $0.02$）。将 $B_\tau$ 代入[VP 扰动核](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-182)或[sub-VP 扰动核](#legacy-05-eq-subvp-kernel)，即可写出任意时刻 $\tau$ 的显式高斯参数。进一步，当 $\beta_j=O(h)$ 时，固定物理时刻 $\tau=kh$ 并对离散累积保留系数 $\bar\alpha_k=\prod_{j=1}^k(1-\beta_j)$ 取对数作 Taylor 展开：

<a id="legacy-05-eq-discrete-continuous-alpha"></a>

$$

\begin{gathered}
\log\bar\alpha_k
=\sum_{j=1}^k\log(1-\beta_j) =-\sum_{j=1}^k\beta_j+O\!\left(\sum_{j=1}^k\beta_j^2\right) \longrightarrow-\int_0^\tau\beta(r)dr=-B_\tau,\\
\begin{aligned}
\sqrt{\bar\alpha_k}&\longrightarrow e^{-B_\tau/2},\qquad
1-\bar\alpha_k\longrightarrow1-e^{-B_\tau}.
\end{aligned}
\end{gathered}
$$

由于二阶余项 $\sum_{j=1}^k\beta_j^2=O(h)\to0$，离散 DDPM 的信号系数 $\sqrt{\bar\alpha_k}$ 与噪声方差 $1-\bar\alpha_k$ 在 $h\to0$ 时精确收敛于连续 VP SDE 的 $e^{-B_\tau/2}$ 与 $1-e^{-B_\tau}$。

<a id="legacy-05-sec-small-time-cutoff"></a>

虽然 VP 与 sub-VP 在起点 $\tau=0$ 处满足连续边界条件 $B_0=0$，但当 $\tau\to0^+$ 且 $\beta(0)>0$ 时，两者的条件方差分别按 $\tau$ 的一阶与二阶趋于零：

<a id="legacy-05-eq-small-time-variances"></a>

$$

\begin{gathered}
B_\tau=\beta(0)\tau+o(\tau),\qquad (b_\tau^{\mathrm{VP}})^2=1-e^{-B_\tau}=\beta(0)\tau+o(\tau),\\
(b_\tau^{\mathrm{subVP}})^2=(1-e^{-B_\tau})^2=\beta(0)^2\tau^2+o(\tau^2).
\end{gathered}
$$

为了避免在 $\tau\to0^+$ 时计算条件 score $-\boldsymbol e/b_\tau$ 出现除零数值溢出，训练与反向采样均在截断区间 $\tau\in[\delta,1]$（$\delta>0$）上进行。

<a id="legacy-05-code-three-sde-kernels-md"></a>

下面的 PyTorch 代码将 VE、VP 与 sub-VP 三种高斯扰动核封装为统一的调度函数 `kernel_schedule_md`，并提供通用的训练与反向采样接口。函数返回的四个张量 `a, b, g, kappa` 分别代表信号衰减系数 $a_\tau$、条件噪声**标准差** $b_\tau$、瞬时扩散系数 $g(\tau)$ 以及线性漂移系数 $\kappa(\tau)$（形状均为 `[B, 1]`）。网络 `model(z, tau)` 直接预测标准正态噪声 $\boldsymbol e$，训练损失为无权重的噪声均方误差（等价于以 $b_\tau^2$ 加权的条件 score 均方误差）。在采样函数 `sample_kernel_md` 中，当 `stochastic=True` 时运行反向时间 Euler–Maruyama SDE 采样；当 `stochastic=False` 时则将 score 项系数减半为 `0.5 * g.square()` 并关闭随机噪声，运行共享同一边缘密度的概率流 ODE（Probability Flow ODE）。

```python
import math
import torch
from experiments.torch_course import Model, sample_data

def kernel_schedule_md(tau, kind):
    if kind == 've':
        b = .01 * torch.exp(math.log(50. / .01) * tau)
        g = b * math.sqrt(2 * math.log(50. / .01))
        return torch.ones_like(b), b, g, torch.zeros_like(b)
    beta = .1 + 19.9 * tau
    B = .1 * tau + 9.95 * tau.square()
    a = torch.exp(-.5 * B)
    vp_variance = -torch.expm1(-B)
    if kind == 'vp':
        b, g = vp_variance.sqrt(), beta.sqrt()
    elif kind == 'subvp':
        b = vp_variance                            # std, not variance
        g = (beta * -torch.expm1(-2 * B)).sqrt()
    else:
        raise ValueError(kind)
    return a, b, g, -.5 * beta

def train_kernel_md(kind, updates=100, batch=64, delta=.01, lr=2e-3):
    model = Model()                               # epsilon prediction: [B, 2]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(updates):
        x0 = sample_data(batch)
        tau = delta + (1 - delta) * torch.rand(batch, 1)
        a, b, _, _ = kernel_schedule_md(tau, kind)
        eps = torch.randn_like(x0)
        z = a * x0 + b * eps
        loss = (model(z, tau) - eps).square().sum(-1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                          # no gradient through sampled data
        optimizer.step()
    return model

@torch.no_grad()
def sample_kernel_md(model, kind, batch=64, steps=64, delta=.01, stochastic=True):
    model.eval()
    z = torch.randn(batch, 2)
    if kind == 've':
        z = 50. * z
    times = torch.linspace(1., delta, steps + 1)
    for index in range(steps):
        tau = times[index].expand(batch, 1)
        h = times[index] - times[index + 1]       # positive generation step
        _, b, g, kappa = kernel_schedule_md(tau, kind)
        score = -model(z, tau) / b
        factor = 1. if stochastic else .5
        z = z + h * (-kappa * z + factor * g.square() * score)
        if stochastic:
            z = z + g * h.sqrt() * torch.randn_like(z)
    return z
```

<span style="color: #B52B2B;">在训练阶段，三种 SDE 均利用各自的解析高斯扰动核 $\boldsymbol z_\tau=a_\tau\boldsymbol x+b_\tau\boldsymbol e$ 一步生成任意时刻 $\tau$ 的带噪输入；在采样阶段，同一个噪声预测网络通过 $\boldsymbol s_{\boldsymbol\theta}=-\hat{\boldsymbol e}_{\boldsymbol\theta}/b_\tau$ 换算为边缘 score，并可自由切换反向 SDE 或概率流 ODE 完成逐步去噪。</span>

## 7. DDIM 子序列采样代码与原论文配图

<a id="legacy-05-code-ddim"></a>

去噪扩散隐式模型（DDIM）直接复用由[DDPM 训练循环](/notes/diffusion-theory/appendix-code/#code-ddpm)学到的噪声预测网络 `model` 及其保存的序列 `model.beta`，无需重新训练网络。在采样时，DDIM 从完整的离散时间步序列中选取一个包含 `steps` 个节点的递减子序列 `grid`：在每个节点 `k` 处，先由当前状态 `x` 与噪声预测 `eps_pred` 解出干净数据估计 `y_pred`，再与下一目标节点的累积系数 `previous` 重新组合。下面的实现取随机性系数 $\Delta\varsigma=0$（即确定性 DDIM 采样），并在最后一步令 `previous = 1.0` 直接输出干净数据预测 `y_pred`。

<!-- code: experiments/torch_models.py#ddim -->

```python
@torch.no_grad()
def sample_ddim(model, noise, steps=32):
    abar = (1 - model.beta).cumprod(0)
    grid = torch.linspace(len(abar)-1, 0, steps).long()
    x = noise.clone()
    for j, k in enumerate(grid):
        tau = torch.full((len(x), 1), (int(k) + 1) / len(abar))
        eps_pred = model(x, tau)
        y_pred = (x - (1 - abar[k]).sqrt() * eps_pred) / abar[k].sqrt()
        previous = abar[grid[j+1]] if j+1 < len(grid) else torch.tensor(1.)
        x = previous.sqrt() * y_pred + (1 - previous).sqrt() * eps_pred
    return x                                     # eta=0, fixed input -> fixed output
```

<a id="legacy-05-fig-ddim-1"></a>

![DDIM 对照 Markov 与非 Markov 的前向推断模型。 [ref](https://arxiv.org/pdf/2010.02502v1)](/notes-assets/diff_theory/figures/papers/ddim-fig1.png)

[DDIM 概率图模型对照](#legacy-05-fig-ddim-1)展示了保持边缘分布 $q(\boldsymbol x_t\mid\boldsymbol x_0)$ 不变的非马尔可夫前向构造；生成耗时随子序列的采样步数线性缩放。

## 8. reverse diffusion 的离散增量记法与实现

[Score SDE](https://arxiv.org/abs/2011.13456v2) Appendix D.3 与 Appendix E（原论文公式 (41)–(46)）在构造反向预测器（predictor）时，采用了一种直接将时间步长吸收进离散增量的记法。设前向离散马尔可夫链从第 $i$ 步到第 $i+1$ 步的更新写为：

<a id="legacy-06-eq-forward-discrete-increments"></a>

$$

\boldsymbol z_{i+1}=\boldsymbol z_i+\boldsymbol F_{i+1}(\boldsymbol z_i)
+G_{i+1}\boldsymbol\xi_i,\qquad
\boldsymbol\xi_i\sim\mathcal N(\boldsymbol0,\boldsymbol I_d).
$$

其中 $\boldsymbol F_{i+1}(\boldsymbol z_i)\in\mathbb R^d$ 表示单步确定性位移，$G_{i+1}\ge0$ 表示单步注入噪声的标准差（两者均已包含时间步长 $h_i$：若由连续 SDE 作 Euler 离散化，则对应 $\boldsymbol F_{i+1}=h_i\boldsymbol f(\cdot,\tau_{i+1})$ 与 $G_{i+1}=\sqrt{h_i}\,g(\tau_{i+1})$）。在这一离散记法下，论文定义的 reverse diffusion 采样器从 $\boldsymbol z_{i+1}$ 到 $\boldsymbol z_i$ 的一步更新写为：

<a id="legacy-06-eq-reverse-diffusion-increments"></a>

$$

\begin{gathered}
\boldsymbol z_i'
=\boldsymbol z_{i+1}-\boldsymbol F_{i+1}(\boldsymbol z_{i+1})
+G_{i+1}^2\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z_{i+1},i+1),\\
\boldsymbol z_i=\boldsymbol z_i'+G_{i+1}\boldsymbol\xi_i,
\qquad\boldsymbol\xi_i\sim\mathcal N(\boldsymbol0,\boldsymbol I_d).
\end{gathered}
$$

上式先计算出单步反向转移的条件均值 $\boldsymbol z_i'$（对应代码中的 `mean`），再叠加标准差为 $G_{i+1}$ 的独立高斯噪声；若对应确定性概率流 ODE，则将 $G_{i+1}^2$ 前的系数减半为 $1/2$ 并略去高斯噪声项。具体而言，对于离散 VE（SMLD）前向链，有 $\boldsymbol F_{i+1}=\boldsymbol0$ 与 $G_{i+1}=\sqrt{\Delta\sigma_i^2}$（其中 $\Delta\sigma_i^2=\sigma_{i+1}^2-\sigma_i^2>0$）；对于离散 VP（DDPM）前向链 $\boldsymbol z_{i+1}=\sqrt{1-\beta_{i+1}}\,\boldsymbol z_i+\sqrt{\beta_{i+1}}\,\boldsymbol\xi_i$，有 $\boldsymbol F_{i+1}(\boldsymbol z)=(\sqrt{1-\beta_{i+1}}-1)\boldsymbol z$ 与 $G_{i+1}=\sqrt{\beta_{i+1}}$。将两者分别代入式 [(14004)](#legacy-06-eq-reverse-diffusion-increments)，可得 VE 与 VP 的 reverse diffusion 单步更新公式：

<a id="legacy-06-eq-ve-vp-reverse-diffusion"></a>

$$

\begin{gathered}
\boldsymbol z_i^{\mathrm{VE}}
=\boldsymbol z_{i+1}
+\Delta\sigma_i^2\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z_{i+1},i+1)
+\sqrt{\Delta\sigma_i^2}\,\boldsymbol\xi_i,\\
\boldsymbol z_i^{\mathrm{VP}}
=(2-\sqrt{1-\beta_{i+1}})\boldsymbol z_{i+1}
+\beta_{i+1}\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z_{i+1},i+1)
+\sqrt{\beta_{i+1}}\,\boldsymbol\xi_i.
\end{gathered}
$$

其中 VP 更新式第一项系数 $2-\sqrt{1-\beta_{i+1}}$ 来自 $\boldsymbol z_{i+1}-(\sqrt{1-\beta_{i+1}}-1)\boldsymbol z_{i+1}$。由于 $2-\sqrt{1-\beta_{i+1}}=1+\frac12\beta_{i+1}+O(\beta_{i+1}^2)$，该公式与直接对连续反向 VP SDE 应用 Euler–Maruyama 法得到的系数 $1+\frac12\beta(\tau)h$ 在一阶步长上完全一致。

<a id="legacy-06-code-reverse-diffusion-md"></a>

下面的函数实现了上述 VE 与 VP 的单步 reverse diffusion 更新，供第 11 节的[完整 PC 采样循环](#legacy-06-code-pc-md)调用。输入参数 `variance` 表示单步噪声方差 $G_{i+1}^2$（在 VE 中为 $\Delta\sigma_i^2$，在 VP 中为 $\beta_{i+1}$），函数同时返回采样后的新状态与未加噪声的单步条件均值 `mean`。

```python
@torch.no_grad()
def reverse_diffusion_step_md(z, score, kind, variance, stochastic=True):
    factor = 1. if stochastic else .5
    if kind == 've':
        mean = z + factor * variance * score
    elif kind == 'vp':
        mean = (2 - (1 - variance).sqrt()) * z + factor * variance * score
    else:
        raise ValueError(kind)
    if stochastic:
        return mean + variance.sqrt() * torch.randn_like(z), mean
    return mean, mean
```

## 9. DDPM 与反向 VP SDE 的小步核对

<a id="legacy-06-sec-ddpm-reverse-sde-limit"></a>

### 9.1. 均值展开与方差约定

为了将[第 5 章的 DDPM 反向高斯采样公式](/notes/diffusion-theory/appendix-code/#code-ddpm_sampling)与上一节的 VP reverse diffusion 更新公式 [(14005)](#legacy-06-eq-ve-vp-reverse-diffusion) 进行逐项对比，我们按照 [Score SDE](https://arxiv.org/abs/2011.13456v2) Appendix E 的设定，取反向转移方差为 $\beta_{i+1}\boldsymbol I_d$。记当前状态为 $\boldsymbol z=\boldsymbol z_{i+1}$，分数网络输出为 $\boldsymbol s=\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z_{i+1},i+1)=-\hat{\boldsymbol e}_{\boldsymbol\theta}/\sqrt{1-\bar\alpha_{i+1}}$，并将单步方差 $\beta_{i+1}\in(0,1)$ 简记为 $b$（注意仅在本节中 $b$ 表示单步方差 $\beta_{i+1}$），则 DDPM 的单步反向采样公式可写为：

<a id="legacy-06-eq-ddpm-score-sampling"></a>

$$

\boldsymbol z_i=\frac{\boldsymbol z+b\boldsymbol s}{\sqrt{1-b}}
+\sqrt b\,\boldsymbol\xi_i,\qquad
\boldsymbol\xi_i\sim\mathcal N(\boldsymbol0,\boldsymbol I_d).
$$

对分母因子 $(1-b)^{-1/2}$ 与式 [(14005)](#legacy-06-eq-ve-vp-reverse-diffusion) 中的系数 $2-\sqrt{1-b}$ 分别关于小量 $b$ 作一阶 Taylor 展开：

<a id="legacy-06-eq-ddpm-reverse-step-expansion"></a>

$$

\begin{gathered}
\frac1{\sqrt{1-b}}=1+\frac12b+O(b^2),\\
\begin{aligned}
\frac{\boldsymbol z+b\boldsymbol s}{\sqrt{1-b}}
&=\left(1+\frac12b+O(b^2)\right)(\boldsymbol z+b\boldsymbol s)\\
&=\left(1+\frac12b\right)\boldsymbol z+b\boldsymbol s
+O\!\left(b^2(\|\boldsymbol z\|+\|\boldsymbol s\|)\right),
\end{aligned}\\
2-\sqrt{1-b}=1+\frac12b+O(b^2).
\end{gathered}
$$

对比两式可见，在相同的状态 $\boldsymbol z$、相同的 score 估计 $\boldsymbol s$ 与相同的随机噪声 $\boldsymbol\xi_i$ 下，DDPM 反向步与 VP reverse diffusion 反向步的条件均值仅相差 $O(b^2)$ 阶的高阶小量，而随机噪声项同为 $\sqrt{b}\,\boldsymbol\xi_i$；代入 $b=\beta(\tau)h$ 并令 $h\to0$，两者均收敛于反向时间 VP SDE。此外，若 DDPM 采样采用[前向后验方差](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-1) $\tilde\beta_i$，则在任意固定的内部正时刻 $\tau>0$（此时累积方差 $1-\bar\alpha_i$ 不趋于零），当网格加密使 $\beta_i\to0$ 时，$\tilde\beta_i$ 与 $\beta_i$ 的比值同样收敛于 $1$：

<a id="legacy-06-eq-ddpm-posterior-variance-limit"></a>

$$

\tilde\beta_i=\beta_i\frac{1-\bar\alpha_{i-1}}{1-\bar\alpha_i},\qquad
\frac{\tilde\beta_i}{\beta_i}\longrightarrow1
\quad\text{在固定正加噪时间、网格加密时}.
$$

## 10. 原版 PC 的 SNR 步长与 batch 范数

<a id="legacy-06-sec-pc-snr"></a>

在 Predictor–Corrector（PC）采样器的朗之万校正步（corrector）中，[Score SDE](https://arxiv.org/abs/2011.13456v2) Algorithm 4 通过指定单步梯度位移 $\Delta\varsigma\boldsymbol g$ 与单步随机噪声位移 $\sqrt{2\Delta\varsigma}\boldsymbol\xi$ 的欧氏范数之比 $r>0$ 来自动设置朗之万步长 $\Delta\varsigma$。原论文将该位移范数比 $r$ 称为校正器的信噪比超参数（注意与加噪路径的信号噪声方差比 $a_t^2/b_t^2$ 及反向时钟变量区分）。固定当前 score 向量 $\boldsymbol g=\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z,\tau_i)\ne\boldsymbol0$ 与标准正态向量 $\boldsymbol\xi$，由范数比等于 $r$ 可解出步长 $\Delta\varsigma$：

<a id="legacy-06-eq-pc-snr-step"></a>

$$

r=\frac{\|\Delta\varsigma\boldsymbol g\|}{\|\sqrt{2\Delta\varsigma}\boldsymbol\xi\|}
=\sqrt{\frac{\Delta\varsigma}2}\frac{\|\boldsymbol g\|}{\|\boldsymbol\xi\|},\qquad \Delta\varsigma=2\left(r\frac{\|\boldsymbol\xi\|}{\|\boldsymbol g\|}\right)^2.
$$

在对包含 $n_B$ 个样本的 mini-batch 并行采样时，[作者的开源实现](https://github.com/yang-song/score_sde/blob/main/sampling.py)（`LangevinCorrector`）先分别计算每个样本的 score 范数与噪声范数，再对 $n_B$ 个样本的范数求算术平均（记为 $\bar G$ 与 $\bar N$），并在 VP 分支中额外乘以当前步的信号保留系数 $\alpha_i=1-\beta_i$：

<a id="legacy-06-eq-pc-batch-norms"></a>

$$

\begin{gathered}
\bar G=\frac1{n_B}\sum_{m=1}^{n_B}
\|\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z^{(m)},\tau_i)\|,
\qquad
\bar N=\frac1{n_B}\sum_{m=1}^{n_B}\|\boldsymbol\xi^{(m)}\|,\\
\Delta\varsigma_{\mathrm{VE}}=2(r\bar N/\bar G)^2,\qquad
\Delta\varsigma_{\mathrm{VP}}=2\alpha_i(r\bar N/\bar G)^2.
\end{gathered}
$$

当样本维数 $d$ 很高而 batch size 较小时，也可以利用高维标准高斯向量范数集中在 $\sqrt{d}$ 附近的性质（$\mathbb E_{\boldsymbol\xi\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}\|\boldsymbol\xi\|^2=d$），用常数 $\sqrt{d}$ 近似替代随机范数均值 $\bar N$。

## 11. 原版 PC 的完整采样循环

<a id="legacy-06-code-pc-md"></a>

下面的 PyTorch 代码将第 6 节的[扰动核调度函数](#legacy-05-code-three-sde-kernels-md)、第 8 节的[单步 reverse diffusion 预测器](#legacy-06-code-reverse-diffusion-md)与第 10 节的自适应步长朗之万校正器组合为完整的 PC 采样循环（支持 `kind='ve'` 与 `kind='vp'`）。在每个时间步中，代码先调用 `reverse_diffusion_step_md` 将状态从时刻 `hi` 推进到下一时刻 `lo`（predictor 步），随后在固定时刻 `lo` 处连续执行 `corrector_steps` 次朗之万更新（corrector 步）；当所有时间步走完到达截断时刻 `delta` 后，最后调用一次分数网络执行[末端 Tweedie 后验均值去噪](/notes/diffusion-theory/06-sampling-and-error/#sec-pc-denoising)返回干净样本估计。若设置 `stochastic=False` 且 `corrector_steps=0`，则该函数退化为确定性概率流 ODE 采样。

```python
@torch.no_grad()
def sample_pc_md(model, kind, batch=64, steps=64, corrector_steps=1,
                 delta=.01, snr=.05, stochastic=True):
    model.eval()
    z = torch.randn(batch, 2)
    if kind == 've':
        z = 50. * z
    times = torch.linspace(1., delta, steps + 1)
    for index in range(steps):
        hi, lo = times[index], times[index + 1]
        a_hi, b_hi, _, _ = kernel_schedule_md(hi, kind)
        a_lo, b_lo, _, _ = kernel_schedule_md(lo, kind)
        if kind == 've':
            variance = b_hi.square() - b_lo.square()
            alpha = 1.
        else:                                      # VP branch
            variance = 1 - (a_hi / a_lo).square()
            previous = times[index + 2] if index + 2 < len(times) else times.new_tensor(0.)
            a_previous, _, _, _ = kernel_schedule_md(previous, kind)
            alpha = (a_lo / a_previous).square()    # retention at the corrector's level
        time_hi = hi.expand(batch, 1)
        score = -model(z, time_hi) / b_hi
        z, _ = reverse_diffusion_step_md(z, score, kind, variance, stochastic)
        time_lo = lo.expand(batch, 1)
        for _ in range(corrector_steps):
            score = -model(z, time_lo) / b_lo
            noise = torch.randn_like(z)
            grad_norm = score.norm(dim=-1).mean()   # mean of per-sample norms
            noise_norm = noise.norm(dim=-1).mean()
            eta = 2 * alpha * (snr * noise_norm / grad_norm).square()
            z = z + eta * score + (2 * eta).sqrt() * noise
    time = times[-1].expand(batch, 1)
    a, b, _, _ = kernel_schedule_md(time, kind)
    score = -model(z, time) / b
    return (z + b.square() * score) / a
```

在计算成本方面，设外层预测步数为 $N=\texttt{steps}$，每步内嵌的校正步数为 $M=\texttt{corrector\_steps}$，加上最后一步 Tweedie 去噪所需的 $1$ 次评估，整个 `sample_pc_md` 过程共调用分数网络 $N(1+M)+1$ 次（NFE）。

## 12. Progressive Distillation 的原论文配图

<a id="legacy-08-fig-distillation-1"></a>

![Progressive Distillation 将教师的多步确定性采样逐轮压缩。 [ref](https://arxiv.org/pdf/2202.00512v1)](/notes-assets/diff_theory/figures/papers/distillation-fig1.png)

[Progressive Distillation 原理图](#legacy-08-fig-distillation-1)展示了如何将教师模型的两步确定性更新合并蒸馏为学生模型的一步更新，并在每一轮结束后令学生成为下一轮的教师以逐轮将采样步数减半（两步离散教师目标与连续区间平均速度的联系见[第 9 章正文推导](/notes/diffusion-theory/08-finite-step-generation/#sec-5)）。

## 13. Euler 教师逐轮减步的实现

<a id="legacy-08-code-progressive"></a>

下面的代码实现了[第 9 章两步合一蒸馏](/notes/diffusion-theory/08-finite-step-generation/#sec-5)的 Euler 版本：从 `teacher_steps = 8` 步的初始教师模型开始，共进行 `rounds = 2` 轮减半蒸馏（依次学习 $4$ 步与 $2$ 步生成器）。在每一轮开始时，代码先通过 `old = freeze(model)` 将当前模型复制并冻结为本轮的教师网络；每隔 `refresh = 20` 次更新，从标准正态分布抽取 `pool = 128` 个初始噪声并沿教师 `old` 完整运行 $8$ 步（或 $4$ 步）Euler 轨迹，将每隔两步的起点状态 `x`、起始时间 `t` 以及两步合并后的区间平均速度 `(x_next - x) / (2 * h)` 存入缓存池。学生网络 `model` 在该轮的 $40$ 次更新中通过均方误差回归这一区间平均速度目标，轮次结束时再将 `teacher_steps` 减半并进入下一轮（公共辅助函数见[公共实现](/notes/diffusion-theory/appendix-code/#common)）。<span style="color: #B52B2B;">两步合一蒸馏的目标向量由冻结教师 `old` 连续执行两次 Euler 步后的总位移除以合并步长 $2h$ 得到；学生网络通过回归该区间平均速度学会用一步跨过教师的两步，并在整轮训练结束后才替换教师，从而保证训练目标在单轮优化内稳定不变。</span>

<!-- code: experiments/torch_course.py#progressive -->

```python
def train_progressive(teacher, rounds=2, teacher_steps=8, updates=40,
                      batch=64, pool=128, refresh=20, lr=1e-3):
    model = deepcopy(teacher).requires_grad_(True)
    for round_index in range(rounds):
        old = freeze(model)                       # fixed throughout this round
        snapshot = [p.clone() for p in old.parameters()]
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        h = 1 / teacher_steps
        for step in range(updates):
            if step % refresh == 0:
                with torch.no_grad():
                    x = torch.randn(pool, 2)
                    xs, ts, targets = [], [], []
                    for j in range(0, teacher_steps, 2):
                        t = torch.full((pool, 1), j * h)
                        x_mid = x + h * old(x, t)
                        x_next = x_mid + h * old(x_mid, t + h)
                        xs.append(x)
                        ts.append(t)
                        targets.append((x_next - x) / (2 * h))
                        x = x_next
                    x_pool = torch.cat(xs)         # [pool * steps/2, 2]
                    t_pool = torch.cat(ts)         # [pool * steps/2, 1]
                    target_pool = torch.cat(targets)
            index = torch.randint(len(x_pool), (batch,))
            loss = mse(model(x_pool[index], t_pool[index]), target_pool[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        assert all(torch.equal(a, b) for a, b in zip(snapshot, old.parameters()))
        assert all(p.grad is None for p in old.parameters())
        teacher_steps //= 2                        # student becomes next teacher
    return model
```

## 14. 相邻时刻 EMA consistency 的离散时间实现

在离散时间步一致性蒸馏（Consistency Distillation，CD）中，为了将“同一条教师 ODE 轨迹上相邻两个时刻的状态输出相同终点预测”转化为可微的训练目标，通常引入当前学生参数 $\boldsymbol\theta$ 的指数移动平均（EMA）副本 $\boldsymbol\theta_{\mathrm{old}}$ 来计算下一时刻 $t+h$ 的目标值，并对该目标分支施加停止梯度算子 $\operatorname{sg}[\cdot]$。具体而言，每次更新先抽取初始噪声 $\boldsymbol e\sim p_0$ 与采样时刻 $t\sim\rho(t)$（支撑在 $[0,1-h]$ 上），沿冻结教师 ODE 从 $\boldsymbol e$ 演化至时刻 $t$ 得到状态 $\boldsymbol x_t$，再由教师向前推进一小步 $h$ 得到相邻状态 $\boldsymbol x_{t+h}$，然后最小化如下一致性损失并按衰减率 $\beta\in[0,1)$ 更新 EMA 参数：

$$

\begin{gathered}
\mathcal L_{\mathrm{CD}}(\boldsymbol{\theta})
=\mathbb E_{\boldsymbol e\sim p_0,\ t\sim\rho(t)}\left\|\boldsymbol{C}_{\boldsymbol{\theta}}(\boldsymbol{x}_t,t)
-\operatorname{sg}\!\left[\boldsymbol{C}_{\boldsymbol{\theta}_{\mathrm{old}}}(\boldsymbol{x}_{t+h},t+h)\right]\right\|^2,\\
\boldsymbol{\theta}_{\mathrm{old}}\leftarrow
\beta\boldsymbol{\theta}_{\mathrm{old}}+(1-\beta)\boldsymbol{\theta}.
\end{gathered}
$$

<a id="legacy-08-code-distillation"></a>

下面的代码给出了[第 9 章少步生成](/notes/diffusion-theory/08-finite-step-generation/#sec-3)所对照的两个基础蒸馏函数：直接终点蒸馏 `train_endpoint` 与离散步 EMA 一致性蒸馏 `train_consistency`。其中 `endpoint(model, x, t)` 采用[边界跳连参数化](/notes/diffusion-theory/08-finite-step-generation/#eq-30) $\boldsymbol C_{\boldsymbol\theta}(\boldsymbol x,t)=\boldsymbol x+(1-t)\boldsymbol F_{\boldsymbol\theta}(\boldsymbol x,t)$，使网络在 $t=1$ 处恒等满足边界条件 $\boldsymbol C_{\boldsymbol\theta}(\boldsymbol x,1)=\boldsymbol x$。在 `train_consistency` 中，相邻状态 `x_next` 由冻结教师 `ref` 经一步二阶 Heun 更新算出，目标值由冻结的 EMA 网络 `old` 在 `(x_next, t + h)` 处给出，每次梯度更新后在 `torch.no_grad()` 下按 `ema_rate = 0.95` 更新 `old` 的参数（公共辅助函数定义见[公共实现](/notes/diffusion-theory/appendix-code/#common)）。

<!-- code: experiments/torch_course.py#distill -->

```python
def train_endpoint(teacher, steps=100, batch=64, pool_size=256,
                   refresh=20, teacher_steps=32, lr=2e-3):
    ref = freeze(teacher)                       # fixed throughout distillation
    student = Model()
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)
    for step in range(steps):
        if step % refresh == 0:
            eps_pool = torch.randn(pool_size, 2)
            y_pool = ode(ref, eps_pool, teacher_steps).detach()
        index = torch.randint(pool_size, (batch,))
        eps, target = eps_pool[index], y_pool[index]
        t = torch.zeros(batch, 1)
        loss = mse(student(eps, t), target)     # student directly predicts y
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    assert all(p.grad is None for p in ref.parameters())
    return student

def endpoint(model, x, t):
    return x + (1 - t) * model(x, t)            # exactly C(x, 1) = x

def train_consistency(teacher, steps=100, batch=64, h=.05,
                      ema_rate=.95, lr=2e-3):
    ref = freeze(teacher)
    model = Model()
    old = freeze(model)                        # EMA target, no gradient
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        # All examples in this small batch share t, simplifying teacher rollout.
        time = float(torch.rand(())) * (1 - h)
        t = torch.full((batch, 1), time)
        eps = torch.randn(batch, 2)
        x = ode(ref, eps, steps=24, end=time)
        with torch.no_grad():
            v = ref(x, t)
            x_next = x + .5 * h * (v + ref(x + h * v, t + h))
            target = endpoint(old, x_next, t + h)
        loss = mse(endpoint(model, x, t), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for p_old, p in zip(old.parameters(), model.parameters()):
                p_old.mul_(ema_rate).add_(p, alpha=1 - ema_rate)
    assert all(p.grad is None for p in ref.parameters())
    assert all(p.grad is None for p in old.parameters())
    return model
```

<a id="sec-fpe-crosscheck-moved"></a>
