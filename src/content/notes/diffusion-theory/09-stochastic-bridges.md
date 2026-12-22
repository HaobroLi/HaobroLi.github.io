---
book: "diffusion-theory"
order: 10
title: "第10章：统一视角与延伸：stochastic interpolants 与 Schrödinger Bridge"
group: "chapter"
prevSlug: "08-finite-step-generation"
prevTitle: "第9章：怎样把多步生成压缩成少步"
nextSlug: "10-gaussian-mixture-experiments"
nextTitle: "第11章：高斯混合算例与实验对照"
---

[上一章末尾](/notes/diffusion-theory/08-finite-step-generation/#sec-ch9-open-problems)留下两个问题：CFM、DDPM、score SDE、reflow、minibatch OT 与少步蒸馏之间是什么关系；随机性能否也当作设计对象。本章不再引入新的训练技巧，而是把这些方法放进同一个框架里，看清各自改了什么，再简要介绍两个把框架推到更一般情形的方向：stochastic interpolants 与 Schrödinger Bridge。两者都只讲直觉和与前文的关系，细节请看原论文。最后（§4）从生成元的角度说明，为什么生成同一条路径的不同过程可以自由组合；这也为[第 12 章](/notes/diffusion-theory/11-discrete-diffusion/)的离散状态空间做准备。

参考扩散的噪声幅度统一取 $\sqrt{2\nu}$，$\nu>0$。为避免与对数信噪比 $\eta$ 冲突，本章插值中的额外 Gaussian 向量记为 $\boldsymbol\zeta\sim\mathcal N(\boldsymbol 0,\boldsymbol I_d)$。

<a id="sec-unified-knobs"></a>

## 1. 四个旋钮：前面每种方法改了什么

前面每种方法都可以拆成四个选择：

1. <strong>端点 coupling</strong> $\pi\in\Pi(P_0,P_1)$：噪声 $\boldsymbol e$ 与数据 $\boldsymbol x$ 怎样配对。
2. <strong>插值</strong> $\boldsymbol\psi_t(\boldsymbol e,\boldsymbol x)$：给定一对端点，中间状态的"骨架"走哪条路。
3. <strong>额外噪声</strong> $\gamma_t\ge0$：在骨架上再叠加多少独立 Gaussian 扰动。
4. <strong>采样器</strong>：用学到的速度解 ODE，还是加上 score 修正后解 SDE。

前三个旋钮决定每个时刻的边缘 $p_t$，从而决定回归标签；第四个只决定怎样沿 $p_t$ 走。对照如下：

| 方法 | coupling | 插值 $\boldsymbol\psi_t$ | $\gamma_t$ | 采样器 |
|---|---|---|---|---|
| CFM / rectified flow（第 4 章） | 独立 | $(1-t)\boldsymbol e+t\boldsymbol x$ | 0 | ODE |
| DDPM / VP（第 5 章） | 独立 | $b_t\boldsymbol e+a_t\boldsymbol x$，$a_t^2+b_t^2=1$ | 0 | SDE 或 probability flow ODE |
| VE（第 5 章） | 独立 | $\boldsymbol x+\sigma\boldsymbol e$，$\sigma$ 随时间减小 | 0 | SDE 或 probability flow ODE |
| minibatch OT（第 8 章） | batch 内 OT | 直线 | 0 | ODE |
| reflow（第 8 章） | 上一轮 ODE 的端点对 | 直线 | 0 | ODE |
| stochastic interpolants（§2） | 任意 | 任意 | 任意 | ODE 或任意 $\lambda$ 的 SDE |
| Schrödinger Bridge（§3） | 熵正则 OT | 直线 | $\sqrt{2\nu t(1-t)}$ | Markov SDE |

DDPM 与 VE 的噪声在 [Gaussian 路径](/notes/diffusion-theory/04-learning-the-flow/)里已经写进 $b_t\boldsymbol e$，所以 $\gamma_t=0$；$\gamma_t$ 指的是端点之外的第三个随机源。<span style="color: #B52B2B;">全书大部分改进只动了一个旋钮：reflow 和 OT 改 coupling，VP/VE 改插值系数，采样器章节只改第四个旋钮。</span>

<a id="sec-conditioning-thread"></a>

<strong>贯穿全书的条件化技巧。</strong> 四个旋钮描述的是"选什么路径"；在"怎样把路径变成可训练的回归"这一层，全书反复使用的是同一个技巧（[Principles of Diffusion Models](https://arxiv.org/abs/2510.21890) §6.1）：真正想拟合的边缘量要对未知的数据分布积分，算不出来；对一个干净样本（或端点对）条件化之后，条件量有闭式；再证明回归条件量与回归边缘量的梯度相同，或只差一个与参数无关的常数。

这个技巧在全书出现了五次：[第 2 章 VAE](/notes/diffusion-theory/02-likelihood-and-elbo/) 用 encoder $q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)$ 代替算不出的后验 $p_{\boldsymbol\theta}(\boldsymbol z\mid\boldsymbol x)$，再用 ELBO 绕开两者的差；[第 4 章 CFM](/notes/diffusion-theory/04-learning-the-flow/#sec-cfm-gradient) 用条件速度 $\boldsymbol u_t(\boldsymbol z\mid\boldsymbol x)$ 代替边缘速度；[第 5 章 DSM](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-dsm-identity) 用条件 score $-\boldsymbol e/b$ 代替边缘 score；[第 5 章 DDPM](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-ddpm-hvae) 用后验 $q(\boldsymbol x_{k-1}\mid\boldsymbol x_k,\boldsymbol x_0)$ 代替反向核；[第 12 章离散 FM](/notes/diffusion-theory/11-discrete-diffusion/#sec-dfm-loss) 用条件跳转速率代替边缘跳转速率。

<a id="fig-fp-unification"></a>



![变分、score 与 flow 三条路线在连续时间下由同一个密度方程联系：前向的离散核是前向 SDE 的离散化，生成时的反向核、反向 SDE 与 probability flow ODE 共享同一条边缘路径。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/redraw/fp_unification.png)

三条路线在连续时间下都落到同一个密度方程上：变分视角的离散核是前向 SDE 的离散化，score 视角的反向 SDE 与 flow 视角的 ODE 是同一条边缘路径的两种实现（[第 5 章 §4](/notes/diffusion-theory/05-ddpm-to-continuous/#fig-flow-density-bridge)）。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：条件化加上密度方程，是全书方法的共同骨架</div>

每种方法都由两部分组成：用条件化把边缘目标变成可算的回归，用连续性方程或 Fokker–Planck 方程保证学到的场确实生成指定的边缘路径。四个旋钮改变的是路径本身，这两部分不变。

</div>

<a id="sec-interpolant-framework"></a>
<a id="sec-1"></a>

## 2. Stochastic interpolants

<a id="sec-2"></a>

### 2.1. 定义与两种标签

[Stochastic Interpolants](https://arxiv.org/abs/2303.08797v1)（Albergo, Boffi & Vanden-Eijnden, 2023；早期版本见 [Building Normalizing Flows with Stochastic Interpolants](https://arxiv.org/abs/2209.15571v3)）把四个旋钮全部放开。从任意 coupling $\pi$ 抽 $(\boldsymbol e,\boldsymbol x)$，再独立抽 $\boldsymbol\zeta$，定义

<a id="eq-1"></a>

$$
\boldsymbol{z}_t=\boldsymbol\psi_t(\boldsymbol e,\boldsymbol x)+\gamma_t\boldsymbol{\zeta},
$$
其中 $\boldsymbol\psi:[0,1]\times\mathbb R^d\times\mathbb R^d\to\mathbb R^d$ 满足 $\boldsymbol\psi_0=\boldsymbol e,\ \boldsymbol\psi_1=\boldsymbol x$，$\gamma:[0,1]\to[0,\infty)$ 满足 $\gamma_0=\gamma_1=0$。

<strong>速度标签。</strong> 固定 $(\boldsymbol e,\boldsymbol x,\boldsymbol\zeta)$ 对 $t$ 求导得单样本速度 $\partial_t\boldsymbol\psi_t+\frac{d\gamma_t}{dt}\boldsymbol\zeta$。与[第 4 章的条件速度定理](/notes/diffusion-theory/04-learning-the-flow/#eq-conditional-posterior)同理，使 $p_t$ 满足连续性方程的边缘速度是它的条件均值：

<a id="eq-7"></a>

$$
\boxed{\boldsymbol{v}_t(\boldsymbol{z})=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi,\,\boldsymbol\zeta\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}[\partial_t\boldsymbol\psi_t+\frac{d\gamma_t}{dt}\boldsymbol{\zeta}\mid \boldsymbol{z}_t=\boldsymbol{z}].}
$$
<strong>score 标签。</strong> $\gamma_t>0$ 时，给定端点的条件密度是 $\mathcal N(\boldsymbol\psi_t,\gamma_t^2\boldsymbol I_d)$，条件 score 为 $-(\boldsymbol z-\boldsymbol\psi_t)/\gamma_t^2=-\boldsymbol\zeta/\gamma_t$。按[第 4 章推 Tweedie 的同一步骤](/notes/diffusion-theory/04-learning-the-flow/#eq-128)对端点求后验平均：

<a id="eq-4"></a>

$$
\boldsymbol s_t(\boldsymbol z)=\nabla_{\boldsymbol z}\log p_t(\boldsymbol z)=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi,\,\boldsymbol\zeta\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}\Bigl[-\frac{\boldsymbol\zeta}{\gamma_t}\Bigm|\boldsymbol z_t=\boldsymbol z\Bigr].
$$
两者都是条件均值，所以都能用 MSE 回归学出来。注意 score 标签只需要 $\gamma_t>0$，不需要 coupling 是独立的，也不需要 $\boldsymbol\psi_t$ 是 Gaussian 路径：<span style="color: #B52B2B;">额外噪声 $\gamma_t\boldsymbol\zeta$ 的作用就是让任意 coupling、任意插值下的 score 都有一个可计算的回归标签。</span>

<strong>一族共享边缘的采样器。</strong> 有了 $\boldsymbol v_t$ 与 $\boldsymbol s_t$，对任意 $\lambda\ge0$，

<a id="eq-8"></a>

$$
d\boldsymbol{y}_t=[\boldsymbol{v}_t(\boldsymbol{y}_t)+\lambda\boldsymbol{s}_t(\boldsymbol{y}_t)]dt+\sqrt{2\lambda}\,d\boldsymbol{w}_t
$$
与 ODE（$\lambda=0$）有相同的单时刻边缘：Fokker–Planck 方程里扩散项 $\lambda\Delta p_t$ 与 $\lambda\boldsymbol s_t$ 产生的通量 $\lambda\nabla p_t$ 相消，总通量仍是 $p_t\boldsymbol v_t$（[第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-8-2)已推导过同一结论）。$\lambda$ 是采样阶段的旋钮，与训练阶段的 $\gamma_t$ 相互独立。

<a id="fig-interpolants-1"></a>



![随机插值构造的 ODE 与 SDE 生成过程，两者的单时刻边缘 $p_t$ 相同。图中密度的符号已改为 $p$。 [ref](https://arxiv.org/pdf/2303.08797v1)](/notes-assets/diff_theory/figures/papers/interpolants-fig1-relabel.png)

<a id="sec-3"></a>

### 2.2. 边缘相同，路径不同

单时刻边缘只决定训练标签，不决定整条轨迹长什么样。取直线插值，比较两种额外噪声：

<a id="eq-15"></a>

$$
\boldsymbol{z}_t=(1-t)\boldsymbol{e}+t\boldsymbol{x}+\sqrt{2\nu t(1-t)}\,\boldsymbol{\zeta},\qquad
\boldsymbol{y}_t=(1-t)\boldsymbol{e}+t\boldsymbol{x}+\sqrt{2\nu}\,\boldsymbol w^{\mathrm{br}}_t ,
$$
其中 $\boldsymbol w^{\mathrm{br}}_t=\boldsymbol w_t-t\boldsymbol w_1$ 是两端固定为零的标准 Brownian bridge。由 $\operatorname{Cov}(\boldsymbol w_s,\boldsymbol w_t)=\min(s,t)\boldsymbol I_d$，

<a id="eq-12"></a>

$$
\operatorname{Cov}(\boldsymbol w^{\mathrm{br}}_s,\boldsymbol w^{\mathrm{br}}_t)
=\min(s,t)\boldsymbol{I}_d-ts\boldsymbol{I}_d-st\boldsymbol{I}_d+st\boldsymbol{I}_d =[\min(s,t)-st]\boldsymbol{I}_d .
$$
取 $s=t$ 得 $\operatorname{Var}(\boldsymbol w^{\mathrm{br}}_t)=t(1-t)\boldsymbol I_d$，所以给定端点后 $\boldsymbol z_t$ 与 $\boldsymbol y_t$ 在每个时刻都服从 $\mathcal N((1-t)\boldsymbol e+t\boldsymbol x,\,2\nu t(1-t)\boldsymbol I_d)$，提供完全相同的速度与 score 标签。跨时间结构却完全不同：$\boldsymbol z_t$ 整条路径复用同一个 $\boldsymbol\zeta$，任意两时刻（单坐标）相关系数恒为 1；Brownian bridge 的相关系数为 $[\min(s,t)-st]/\sqrt{s(1-s)t(1-t)}$。取 $s=0.5$：

| $t$ | 0.55 | 0.6 | 0.75 | 0.9 |
|---|---|---|---|---|
| 固定 $\boldsymbol\zeta$ 插值的相关系数 | 1 | 1 | 1 | 1 |
| Brownian bridge 的相关系数 | 0.905 | 0.816 | 0.577 | 0.333 |

局部也不一样：取 $\nu=0.25$，从 $t=0.5$ 走 $h=0.01$，固定 $\boldsymbol\zeta$ 插值单坐标增量的标准差为 $|\gamma_{0.51}-\gamma_{0.5}|\approx7.1\times10^{-5}$，Brownian bridge 为 $0.070$，相差约 1000 倍：前者是可微的光滑曲线，后者处处粗糙。插值框架只规定边缘，路径由采样器决定；要谈"最好的路径"，就必须给路径分布本身一个目标。这就是 Schrödinger Bridge。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：插值框架只规定边缘，路径由采样器决定</div>

Stochastic interpolants 同时放开 coupling、插值、额外噪声与采样器。速度与 score 都是条件均值，可以用 MSE 回归；有了两者，任意 $\lambda\ge0$ 的 SDE 都与 ODE 共享单时刻边缘，但样本路径的形状完全不同。

</div>

<a id="sec-4"></a>

## 3. Schrödinger Bridge：在所有路径中选一条

<a id="sec-sb-attempts"></a>

### 3.1. 选哪条路径：三次尝试

两端分布 $P_0,P_1$ 固定后，连接它们的过程有无穷多个。怎样选？

<strong>尝试一：独立 coupling。</strong> 最便宜，但正如[第 8 章的三次尝试](/notes/diffusion-theory/07-coupling-ot-reflow/#sec-coupling-attempts)所示，轨迹交叉使同一位置的标签方差大、边缘速度弯曲，采样需要更多步。

<strong>尝试二：精确 OT。</strong> 让 $\pi$ 最小化 $\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\|\boldsymbol x-\boldsymbol e\|^2$，轨迹不交叉、最直。但 OT coupling 是确定性映射：每个噪声只配一个数据点。它在高维要么算不起（精确 OT 随样本数超线性增长），要么只能在 minibatch 内近似而产生偏差（第 8 章的维数实验）；而且当数据有多个 mode 时，OT 映射在 mode 之间变化极陡（目标支撑不连通时甚至不连续），网络难以拟合。

<strong>尝试三：允许一点随机。</strong> 在 OT 和独立之间插值：配对仍偏向近的点，但保留一定的随机性。量化这种折中的自然办法，是把候选过程与一个"什么都不做"的参考过程比较。

<div class="note-env note-env-objective">
<div class="note-env-title">目标：Schrödinger Bridge</div>

参考过程 $R$：$d\boldsymbol z_t=\sqrt{2\nu}\,d\boldsymbol w_t$，$\boldsymbol z_0\sim P_0$。在两端边缘为 $P_0,P_1$ 的所有过程 $P$ 中，选路径 KL 最小的一个：

<a id="eq-19"></a>

$$
\min_P D_{\mathrm{KL}}(P\|R)\quad\text{s.t.}\quad P_{t=0}=P_0,\ P_{t=1}=P_1 .
$$
<strong>难点。</strong> 这是路径空间上的优化，既不能直接写出 $P$，也不能直接回归。§3.2 把它化为端点上的静态问题，§3.3 给出最优配对的形状，§3.4 推出生成时用的 drift，§3.5 给出控制能量的等价形式，§3.6 讨论高维求解。

</div>

<a id="sec-5"></a>

### 3.2. 路径 KL 分解：动态问题化为静态问题

在时间网格上把轨迹拆成端点 $(\boldsymbol e,\boldsymbol x)$ 与中间状态 $\boldsymbol m$，联合密度按"端点 × 给定端点的中间段"分解，对数比随之分成两项，再对候选分布取期望：

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：路径 KL 分解</div>

<strong>定理。</strong> 记 $\pi$、$R_{01}$ 为 $P$、$R$ 的端点联合分布，则

<a id="eq-23"></a>

$$
D_{\mathrm{KL}}(P\|R)=D_{\mathrm{KL}}(\pi\|R_{01})+\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}D_{\mathrm{KL}}\bigl(P(\cdot\mid\boldsymbol e,\boldsymbol x)\,\|\,R(\cdot\mid\boldsymbol e,\boldsymbol x)\bigr).
$$
</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 与 §3.5 一样先在时间网格 $0=t_0<t_1<\cdots<t_n=1$ 上看有限维分布，再令网格加密。记 $\boldsymbol z_{0:n}=(\boldsymbol z_{t_0},\ldots,\boldsymbol z_{t_n})$，端点 $(\boldsymbol z_{t_0},\boldsymbol z_{t_n})=(\boldsymbol e,\boldsymbol x)$，中间状态为 $\boldsymbol z_{1:n-1}$。把两个过程的有限维密度都按"先端点、再给定端点的中间状态"分解：

<a id="eq-path-kl-chain"></a>

$$
\begin{aligned}
P(\boldsymbol z_{0:n})&=\pi(\boldsymbol e,\boldsymbol x)\,P(\boldsymbol z_{1:n-1}\mid\boldsymbol e,\boldsymbol x),\qquad
R(\boldsymbol z_{0:n})=R_{01}(\boldsymbol e,\boldsymbol x)\,R(\boldsymbol z_{1:n-1}\mid\boldsymbol e,\boldsymbol x),\\
D_{\mathrm{KL}}(P\|R)
&=\mathbb E_{\boldsymbol z_{0:n}\sim P}\left[\log\frac{\pi(\boldsymbol e,\boldsymbol x)}{R_{01}(\boldsymbol e,\boldsymbol x)}\right]
+\mathbb E_{\boldsymbol z_{0:n}\sim P}\left[\log\frac{P(\boldsymbol z_{1:n-1}\mid\boldsymbol e,\boldsymbol x)}{R(\boldsymbol z_{1:n-1}\mid\boldsymbol e,\boldsymbol x)}\right]\\
&=D_{\mathrm{KL}}(\pi\|R_{01})
+\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}D_{\mathrm{KL}}\bigl(P(\cdot\mid\boldsymbol e,\boldsymbol x)\,\|\,R(\cdot\mid\boldsymbol e,\boldsymbol x)\bigr).
\end{aligned}
$$
最后一步：$P$ 下端点 $(\boldsymbol e,\boldsymbol x)$ 的分布是 $\pi$，第一项因此是 $D_{\mathrm{KL}}(\pi\|R_{01})$；第二项先固定端点对中间状态求期望（全期望公式），得到条件 KL 再对 $\pi$ 平均。

等式对每个网格都成立，网格加密后两边同时取极限即得结论。

</div>

边缘约束只限制 $\pi$，第二项可以独立地取到零：给定端点后直接用参考过程的 Brownian bridge 连接。于是 SB 化为静态问题

<a id="eq-24"></a>

$$
\min_{\pi\in\Pi(P_0,P_1)}D_{\mathrm{KL}}(\pi\|R_{01}).
$$
参考过程的单位时间转移核为 $k_1(\boldsymbol x\mid\boldsymbol e)=(4\pi\nu)^{-d/2}\exp[-\|\boldsymbol x-\boldsymbol e\|^2/(4\nu)]$，$R_{01}$ 的密度为 $p_0(\boldsymbol e)k_1(\boldsymbol x\mid\boldsymbol e)$。代入 KL 定义，乘上 $p_1(\boldsymbol x)/p_1(\boldsymbol x)$，丢掉只依赖 $p_1$ 与 $\nu$ 的常数：

<a id="eq-27"></a>

$$
\boxed{\min_{\pi\in\Pi(P_0,P_1)}
\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\|\boldsymbol{x}-\boldsymbol{e}\|^2
+4\nu D_{\mathrm{KL}}(\pi\|p_0p_1).}
$$
这正是熵正则 OT：第一项要配对近，第二项要配对接近独立。$\nu\to0$ 回到尝试二的 OT，$\nu\to\infty$ 回到尝试一的独立 coupling。

<a id="fig-bridge-1"></a>



![有限扩散时间下，一轮反向建模与迭代 Schrödinger bridge 的区别。 [ref](https://arxiv.org/pdf/2106.01357v1)](/notes-assets/diff_theory/figures/papers/bridge-fig1.png)

<a id="sec-6"></a>

### 3.3. 最优 coupling 的形状与一维算例

对静态问题的两侧边缘约束各引入一个乘子函数，令变分为零后取指数，最优 coupling 是参考核两侧各乘一个正函数：

<a id="eq-29"></a>

$$
\boxed{\pi^\star(\boldsymbol{e},\boldsymbol{x})=\Phi_0(\boldsymbol{e})\Phi_1(\boldsymbol{x})p_0(\boldsymbol e)k_1(\boldsymbol x\mid\boldsymbol e),}
$$
$\Phi_0,\Phi_1:\mathbb R^d\to(0,\infty)$ 由两侧边缘约束决定：

<a id="eq-30"></a>

$$
\Phi_0(\boldsymbol e)\int k_1(\boldsymbol x\mid\boldsymbol e)\Phi_1(\boldsymbol x)\,d\boldsymbol x=1,\qquad
\Phi_1(\boldsymbol x)\int \Phi_0(\boldsymbol e)p_0(\boldsymbol e)k_1(\boldsymbol x\mid\boldsymbol e)\,d\boldsymbol e=p_1(\boldsymbol x).
$$
这对方程称为 Schrödinger 系统，其解（相差常数因子）唯一，它就是[第 8 章 Sinkhorn 算法](/notes/diffusion-theory/07-coupling-ot-reflow/#sec-ot-sinkhorn)行列交替缩放的连续版本。

<strong>一维 Gaussian 算例。</strong> 取 $P_0=\mathcal N(0,1)$，$P_1=\mathcal N(m,\sigma^2)$。$\Phi_0,\Phi_1$ 取 $\exp(\text{二次函数})$ 的形式就能满足 Schrödinger 系统，由唯一性，最优 coupling 是二维 Gaussian，只剩相关系数 $\rho$ 待定。对相关系数为 $\rho$ 的 Gaussian coupling（前者展开 $\mathbb E_{(e,x)\sim\pi}(x-e)^2=\operatorname{Var}x+\operatorname{Var}e-2\operatorname{Cov}(e,x)+m^2$；后者是二维 Gaussian 与其边缘乘积的 KL，两者协方差行列式之比为 $1-\rho^2$），
$$
\mathbb E_{(e,x)\sim\pi}(x-e)^2=1+\sigma^2+m^2-2\rho\sigma,\qquad
D_{\mathrm{KL}}(\pi\|p_0p_1)=-\tfrac12\log(1-\rho^2),
$$
[静态目标](#eq-27)关于 $\rho$ 求导置零，

<a id="eq-sb-gauss-rho"></a>

$$
-2\sigma+\frac{4\nu\rho}{1-\rho^2}=0
\;\Longrightarrow\;\sigma\rho^2+2\nu\rho-\sigma=0
\;\Longrightarrow\;\rho^\star=\frac{\sqrt{\nu^2+\sigma^2}-\nu}{\sigma}.
$$
取 $m=2,\ \sigma=0.5$，给定 $e$ 后 $x$ 的条件标准差为 $\sigma\sqrt{1-\rho^{*2}}$：

| $\nu$ | 0（OT） | 0.01 | 0.1 | 0.25 | 1 | 10 | $\infty$（独立） |
|---|---|---|---|---|---|---|---|
| $\rho^\star$ | 1 | 0.980 | 0.820 | 0.618 | 0.236 | 0.025 | 0 |
| $\mathbb E_{(e,x)\sim\pi^\star}(x-e)^2$ | 4.25 | 4.27 | 4.43 | 4.63 | 5.01 | 5.23 | 5.25 |
| 条件标准差 | 0 | 0.099 | 0.286 | 0.393 | 0.486 | 0.500 | 0.500 |

$\nu$ 小时 coupling 几乎是 OT，搬运代价接近最小，但每个噪声几乎只对应一个数据点；$\nu$ 增大后配对变随机，代价随之上升。$\nu$ 就是尝试二与尝试一之间的连续旋钮。

<a id="fig-principles-7-5"></a>



![熵正则强度 $\nu$ 从小到大（左到右）：按一维闭式相关系数 $\rho^\star$ 抽取的配对从接近 OT 的单调映射变为接近独立配对，以 $\sqrt{2\nu}$ 为噪声幅度的 Brownian bridge 轨迹也越来越分散。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/redraw/sb_nu_sweep.png)

<a id="fig-principles-7-4"></a>



![SB、熵正则 OT 与 OT 的关系：SB 的随机控制形式与路径空间形式等价，投影到端点得到熵正则 OT；$\nu\to0$ 时分别收敛到动态与静态 OT，两者由位移插值联系。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/redraw/sb_relations.png)

<a id="sec-sb-drift"></a>

### 3.4. 生成时用的 drift

最优 coupling 规定了端点怎样配对，但生成时只看得到当前状态 $\boldsymbol z_t$，看不到终点。把终点权重 $\Phi_1$ 沿参考热核向后传播：

<a id="eq-32"></a>

$$
h_t(\boldsymbol{z})=\int k_{1-t}(\boldsymbol{x}\mid \boldsymbol{z})\Phi_1(\boldsymbol{x})\,d\boldsymbol{x}
=\mathbb E_{\boldsymbol z_{[0,1]}\sim R}[\Phi_1(\boldsymbol{z}_1)\mid \boldsymbol{z}_t=\boldsymbol{z}],
$$
它满足后向热方程

<a id="eq-33"></a>

$$
\partial_th_t+\nu\Delta h_t=0 .
$$
最优过程的转移核是参考转移核乘以 $h_{t+h}(\boldsymbol z')/h_t(\boldsymbol z)$（Doob $h$-变换）。对测试函数作一阶展开，用后向热方程消去 $\varphi\,\partial_th_t$ 与 $\nu\varphi\Delta h_t$，生成元变为 $2\nu\nabla\log h_t^\top\nabla\varphi+\nu\Delta\varphi$，读出

<a id="eq-38"></a>

$$
\boxed{d\boldsymbol{z}_t=2\nu\nabla\log h_t(\boldsymbol{z}_t)\,dt+\sqrt{2\nu}\,d\boldsymbol{w}_t.}
$$
$h_t$ 是从终点向后传播的 Schrödinger 势，不是边缘密度 $p_t$，所以 $2\nu\nabla\log h_t$ 不是边缘 score。

<strong>与 interpolant 的关系。</strong> 在[随机插值](#eq-1)中取直线插值与桥包络 $\gamma_t=\sqrt{2\nu t(1-t)}$，[共享边缘的 SDE](#eq-8) 取 $\lambda=\nu$，其 drift $\boldsymbol v_t+\nu\boldsymbol s_t$ 中 $\boldsymbol\zeta$ 的系数为 $\frac{d\gamma_t}{dt}-\nu/\gamma_t=-\gamma_t/(1-t)$（由 $\gamma_t\frac{d\gamma_t}{dt}=\nu(1-2t)$ 化简），再用 $\boldsymbol x-\boldsymbol z_t=(1-t)(\boldsymbol x-\boldsymbol e)-\gamma_t\boldsymbol\zeta$ 合并：

<a id="eq-43"></a>

$$
\boxed{\boldsymbol f_t(\boldsymbol{z})=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\Bigl[\frac{\boldsymbol{x}-\boldsymbol{z}_t}{1-t}\Bigm|\boldsymbol{z}_t=\boldsymbol{z}\Bigr].}
$$
被平均的 $(\boldsymbol x-\boldsymbol z)/(1-t)$ 正是单条 Brownian bridge 把状态拉向终点的 drift。若 coupling 取 SB 最优的 $\pi^\star$，按 $\pi^\star$ 混合的 Brownian bridges 就是 SB 过程本身，此时 $\boldsymbol f_t=2\nu\nabla\log h_t$；若 coupling 是独立的，$\boldsymbol f_t$ 只保证单时刻边缘正确。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：SB = 熵 OT 配对 + Brownian bridge</div>

SB = 熵 OT coupling + Brownian bridge 插值：只要先在 batch 内用 Sinkhorn 配对，再按 interpolant 的方式回归 $\boldsymbol f_t$，就得到近似的 SB。

</div>

<a id="sec-7"></a>
<a id="sec-8"></a>

### 3.5. 路径 KL 等于控制能量

[路径 KL](#eq-19) 还有一个直观的等价形式。设候选过程为 $d\boldsymbol z_t=\boldsymbol u_t(\boldsymbol z_t)dt+\sqrt{2\nu}\,d\boldsymbol w_t$，与参考过程同起点。在步长 $h$ 的网格上，两者的单步转移都是协方差 $2\nu h\boldsymbol I_d$ 的 Gaussian，只差均值 $h\boldsymbol u$，所以

<a id="eq-bridge-one-step-kl"></a>

$$
D_{\mathrm{KL}}\bigl(\mathcal N(\boldsymbol z+h\boldsymbol u,2\nu h\boldsymbol I_d)\,\|\,\mathcal N(\boldsymbol z,2\nu h\boldsymbol I_d)\bigr)=\frac{\|h\boldsymbol u\|^2}{2\cdot2\nu h}=\frac{h\|\boldsymbol u\|^2}{4\nu}.
$$
全轨迹密度是逐步转移密度之积，KL 逐步相加，令 $h\to0$（Girsanov 定理）：

<a id="eq-47"></a>

$$
\boxed{D_{\mathrm{KL}}(P\|R)=\frac{1}{4\nu}\mathbb E_{\boldsymbol z_{[0,1]}\sim P}\int_0^1\|\boldsymbol u_t(\boldsymbol z_t)\|^2dt.}
$$
所以 SB 也是一个随机最优控制问题：在满足两端分布的前提下，用平均能量最小的 drift 把 $P_0$ 推到 $P_1$。 同一推导推广到两个共享扩散系数的 SDE，就得到 score 误差控制生成 KL 的界，见[附录：共享扩散系数时的路径 KL](/notes/diffusion-theory/appendix-brownian/#sec-drift-path-kl)。

<a id="fig-principles-7-3"></a>



![一维 Schrödinger Bridge，端点分布与[动态 OT 的示意图](/notes/diffusion-theory/07-coupling-ot-reflow/#fig-principles-7-2)相同（$\nu=0.25$）：在连接两端分布的所有随机过程中，它与参考 Brownian 运动最接近，即控制能量最小。样本路径是随机的，$p_t^{\mathrm{SB}}$ 比 OT 的位移插值更分散（图中画出 $t=\tfrac12$ 的密度）。参照原图重绘。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/redraw/sb_bridge.png)

<a id="sec-sb-ipf"></a>

### 3.6. 怎样在高维求解：IPF 与 DSB

Sinkhorn 只能在有限样本上解静态问题。Diffusion Schrödinger Bridge（[De Bortoli et al., 2021](https://arxiv.org/abs/2106.01357v1)）在过程层面做同样的交替缩放，即迭代比例拟合（IPF）：第一轮从 $P_1$ 出发跑参考的加噪过程，训练一个反向 drift 让终点匹配 $P_0$——这就是普通的 diffusion 模型，只是有限加噪时间下 $P_0$ 不精确匹配。只约束一侧边缘的问题称为 Schrödinger half-bridge，diffusion 模型正是它的解（[Principles of Diffusion Models](https://arxiv.org/abs/2510.21890) §7.4.2）；第二轮固定这个反向过程，再训练一个正向 drift 让终点匹配 $P_1$；如此交替。每一轮只修正一侧边缘，就像 Sinkhorn 交替修正行和与列和。[DSB 原理图](#fig-bridge-1)对比了单轮反向建模与迭代桥的区别。批内 Sinkhorn 配对加 bridge drift 回归的二维实现见[附录：stochastic bridge](/notes/diffusion-theory/appendix-code/#code-stochastic_bridge)。代价是每轮都要完整训练一个 drift 网络，并沿当前过程生成整条轨迹作训练数据，这是 SB 至今没有取代标准 diffusion 的主要原因。

<a id="sec-9"></a>

<a id="sec-generator-view"></a>

## 4. 生成元视角：为什么不同过程可以组合

第 5 章在同一条边缘路径上自由加噪声，第 6 章的 predictor–corrector 采样器交替使用两类更新，第 12 章还会遇到离散状态上的跳跃过程。这些做法都不改变边缘，背后是同一个线性结构（[FM Guide](https://arxiv.org/abs/2412.06264) §8–9；[Generator Matching](https://arxiv.org/abs/2410.20587)）。

<div class="note-env note-env-definition">
<div class="note-env-title">定义：Markov 过程的生成元</div>

<strong>定义。</strong> 设 $\{\boldsymbol z_t\}_{t\in[0,1]}$ 是 Markov 过程，$\mathcal T$ 是一族光滑、有界且导数有界的测试函数 $\varphi:\mathbb R^d\to\mathbb R$。时刻 $t$ 的生成元 $\mathcal G_t$ 把 $\varphi$ 映成函数

<a id="eq-generator"></a>

$$
(\mathcal G_t\varphi)(\boldsymbol z)=\lim_{h\downarrow0}\frac{\mathbb E_{\boldsymbol z_{t+h}}[\varphi(\boldsymbol z_{t+h})\mid\boldsymbol z_t=\boldsymbol z]-\varphi(\boldsymbol z)}{h},
$$
即测试函数沿过程的平均瞬时变化率。

</div>

由第 5 章的 Itô 公式与短时矩，三类过程的生成元分别是

<a id="eq-generator-examples"></a>

$$
\begin{aligned}
\text{ODE } d\boldsymbol z=\boldsymbol v_t\,dt:&\quad \mathcal G_t\varphi=\nabla \varphi^\top\boldsymbol v_t,\\
\text{SDE } d\boldsymbol z=\boldsymbol f_t\,dt+g_t\,d\boldsymbol w:&\quad \mathcal G_t\varphi=\nabla \varphi^\top\boldsymbol f_t+\tfrac12g_t^2\Delta \varphi,\\
\text{跳跃过程（速率 }\omega_t\text{，跳到 }\boldsymbol z'\sim J_t(\cdot\mid\boldsymbol z)\text{）}:&\quad (\mathcal G_t\varphi)(\boldsymbol z)=\omega_t(\boldsymbol z)\,\mathbb E_{\boldsymbol z'\sim J_t(\cdot\mid\boldsymbol z)}\bigl[\varphi(\boldsymbol z')-\varphi(\boldsymbol z)\bigr].
\end{aligned}
$$
对 $\mathbb E_{\boldsymbol z_t\sim p_t}[\varphi(\boldsymbol z_t)]$ 关于 $t$ 求导，再按全期望公式对 $\boldsymbol z_t\sim p_t$ 平均，得到 Kolmogorov 前向方程的弱形式：

<a id="eq-kfe-weak"></a>

$$
\frac{d}{dt}\mathbb E_{\boldsymbol z\sim p_t}[\varphi(\boldsymbol z)]=\mathbb E_{\boldsymbol z\sim p_t}[(\mathcal G_t\varphi)(\boldsymbol z)]\qquad\text{对所有 }\varphi\in\mathcal T .
$$
对 ODE 生成元把右端分部积分，就回到连续性方程；对 SDE 生成元则回到 Fokker–Planck 方程。称 $\mathcal G_t$ 生成路径 $p_t$，若上式成立。关键在于：给定 $p_t$ 时，上式对 $\mathcal G_t$ 是线性的。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：生成元的组合</div>

<strong>定理。</strong> 设 $\mathcal G_t,\mathcal G_t'$ 都生成同一条路径 $p_t$。

1. <strong>Markov 叠加</strong>：对 $\alpha_t\in[0,1]$，$\alpha_t\mathcal G_t+(1-\alpha_t)\mathcal G_t'$ 也生成 $p_t$。
2. <strong>加入零通量分量</strong>：若生成元 $\mathcal G_t^{0}$ 满足 $\mathbb E_{\boldsymbol z\sim p_t}[(\mathcal G_t^{0}\varphi)(\boldsymbol z)]=0$ 对所有 $\varphi\in\mathcal T$ 成立，则对 $\beta_t\ge0$，$\mathcal G_t+\beta_t\mathcal G_t^{0}$ 也生成 $p_t$。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 第一条：两边对 $p_t$ 取期望，$\mathbb E_{p_t}[\alpha_t\mathcal G_t\varphi+(1-\alpha_t)\mathcal G_t'\varphi]=\alpha_t\frac{d}{dt}\mathbb E_{p_t}\varphi+(1-\alpha_t)\frac{d}{dt}\mathbb E_{p_t}\varphi=\frac{d}{dt}\mathbb E_{p_t}\varphi$。系数非负保证组合仍是某个 Markov 过程的生成元（扩散系数与跳跃速率不能为负）。第二条：$\mathbb E_{p_t}[\mathcal G_t\varphi+\beta_t\mathcal G^0_t\varphi]=\frac{d}{dt}\mathbb E_{p_t}\varphi+0$。

</div>

最重要的零通量分量是以 $p_t$ 为平稳分布的 Langevin 动力学（$t$ 固定，$s$ 是 Langevin 自身的时间）$d\boldsymbol z_s=\nabla\log p_t(\boldsymbol z_s)\,ds+\sqrt2\,d\boldsymbol w_s$，生成元 $\mathcal G^{\mathrm{L}}_t\varphi=\nabla \varphi^\top\nabla\log p_t+\Delta \varphi$。验证：

<a id="eq-langevin-zero-flux"></a>

$$
\mathbb E_{\boldsymbol z\sim p_t}[\mathcal G^{\mathrm{L}}_t\varphi]
=\int\bigl(\nabla \varphi^\top\nabla p_t+p_t\Delta \varphi\bigr)d\boldsymbol z
=\int\nabla\cdot(p_t\nabla \varphi)\,d\boldsymbol z=0 .
$$
最后一步是散度定理：$p_t\nabla\varphi$ 在无穷远处衰减，散度的全空间积分为零。

把 $\tfrac12g_t^2\mathcal G^{\mathrm{L}}_t$ 加到 ODE 生成元上，得到 $\nabla \varphi^\top(\boldsymbol v_t+\tfrac12g_t^2\nabla\log p_t)+\tfrac12g_t^2\Delta \varphi$，正是[第 5 章 §4 的补偿 drift SDE](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-156)。第 6 章的 predictor–corrector 则是在生成元层面交替使用"沿路径前进"与"在当前时刻做 Langevin 校正"。Markov 叠加还允许把 flow 与跳跃过程组合成分段确定性过程，或在多模态数据上对连续部分用 flow、对离散部分用跳跃（[第 12 章](/notes/diffusion-theory/11-discrete-diffusion/)）。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：训练的是生成元，组合在生成元层面进行</div>

FM 学速度、diffusion 学 score、离散模型学跳跃速率，都可以看作在用网络参数化生成元，并用条件化技巧回归条件生成元（Generator Matching）。只要每个分量生成同一条边缘路径，它们的非负组合仍然生成这条路径；采样时加多少噪声、是否交替校正，都是在这个线性空间里选点。

</div>

<a id="sec-ch10-open-problems"></a>

## 5. 留给下一章的问题

本章把全书方法放进同一个框架：四个旋钮（coupling、插值、额外噪声、采样器）描述选哪条路径，条件化加密度方程把路径变成可训练的回归；stochastic interpolants 把旋钮全部放开，Schrödinger Bridge 给路径分布本身一个目标，等价于熵正则 OT 加 Brownian bridge；生成元视角说明生成同一条路径的过程可以非负组合。这些结论都是在精确场、精确积分的假设下推出的，留下两个问题：

1. <strong>推导能否被数值复现？</strong> 例如 Euler 一步塌缩到均值、指数积分器在 Gaussian 上精确、CFG 的倾斜与多样性损失、ODE 与 SDE 对初始偏差的不同反应。
2. <strong>实际误差来自哪里？</strong> 训练好的模型出错时，是网络没学对场，是求解器积分不准，还是参数化本身放大了误差？需要一个能写出解析场的任务把三者分开。

<a id="sec-15"></a>

[第 11 章](/notes/diffusion-theory/10-gaussian-mixture-experiments/)在可解析的二维高斯混合任务上逐项核验这些推导。
