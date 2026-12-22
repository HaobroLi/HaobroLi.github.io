---
book: "diffusion-rl"
order: 11
title: "第 A 章 Flow Matching 与采样公式的补充推导"
group: "appendix"
prevSlug: "ch-09"
prevTitle: "第 9 章 几个反复出现的研究问题"
nextSlug: "app-b"
nextTitle: "第 B 章 高斯条件均值与条件方差"
---

<a id="app-J"></a>

从这里开始是附录。时间仍为 $t=0$ 噪声、$t=1$ 数据。本附录保留生成基础的完整推导，供查阅条件均值、score、DDPM 后验与随机采样公式时使用。正文所需的基本约定集中在第[1](/notes/diffusion-rl/ch-01/#ch-1)章。

## A.1 从一次网络预测到 Flow Matching 训练

<a id="sec-1-1"></a>

先看采用 $v$-pred 的 flow 模型。网络根据当前带噪状态和时间预测速度，Euler 采样器将速度乘以步长，得到状态增量，再加到当前状态上。模型训练需要确定每个带噪输入对应的速度 target；模型采样则反复调用同一个网络完成这些状态更新。

先看一次一维 Euler 更新。若当前位置是 $y=0.2$，网络给出速度 $v=3$，步长为 $0.1$，Euler 更新后的状态就是 $0.5$。这里的 $3$ 是速度，$0.3$ 是这一步的状态增量。下面从数据与噪声构造速度 target，再说明按所学速度解 ODE 时，状态分布怎样变成数据分布。

与 RL 中由网络输出分布参数的策略相比，diffusion 策略还要指定采样器。网络给出的速度或噪声预测先用于更新带噪状态，多步更新才得到最终样本。因此，我们分别写出网络输出、单步状态更新和最终样本分布；后续构造随机策略时，单步更新中加入的噪声决定 action distribution 的方差。

第一层是网络输出 ${\boldsymbol{v}}_{\boldsymbol{\theta}}({\boldsymbol{z}},t,c)$：它接收 $d$ 维状态 ${\boldsymbol{z}}$、时间 $t$ 和 condition $c$，输出同为 $d$ 维的速度。第二层是数值采样器，例如

<a id="eq-1-1"></a>
$$
{\boldsymbol{y}}_{k+1}={\boldsymbol{y}}_k+h_k{\boldsymbol{v}}_{\boldsymbol{\theta}}({\boldsymbol{y}}_k,t_k,c).
\qquad(A.1)
$$
把这一步映射记为 $\boldsymbol{F}_{{\boldsymbol{\theta}},k}({\boldsymbol{z}},c)={\boldsymbol{z}}+h_k{\boldsymbol{v}}_{\boldsymbol{\theta}}({\boldsymbol{z}},t_k,c)$，它把当前状态变成下一状态。第三层是整次采样得到的样本 ${\boldsymbol{x}}={\boldsymbol{y}}_N$。如果 ${\boldsymbol{y}}_0\sim\mathcal N(\boldsymbol{0},\boldsymbol{I}_d)$，最终生成的样本服从分布 $p_{\boldsymbol{\theta}}({\boldsymbol{x}}\mid c)$。于是
$$
\text{网络速度}\quad {\boldsymbol{v}}_{\boldsymbol{\theta}}
\quad\longrightarrow\quad
\text{一步更新}\quad \boldsymbol{F}_{{\boldsymbol{\theta}},k}
\quad\longrightarrow\quad
\text{最终样本分布}\quad p_{\boldsymbol{\theta}}.
$$
给定初始噪声后，式 [(A.1)](#eq-1-1) 的整条路径确定；跨不同初始噪声，最终样本仍然随机。确定性网络的输入是随机噪声，输出因此也有一个分布。初始噪声为 $\boldsymbol{y}_0$，完整生成器记为 $\boldsymbol{G}_{\boldsymbol{\theta}}$，符号 $\circ$ 表示依次执行右侧到左侧的各步映射，且每步使用同一个 $c$：

<a id="eq-1-2"></a>
$$
{\boldsymbol{x}}=\boldsymbol{G}_{\boldsymbol{\theta}}(\boldsymbol{y}_0,c)
=\boldsymbol{F}_{{\boldsymbol{\theta}},N-1}\circ\cdots\circ \boldsymbol{F}_{{\boldsymbol{\theta}},0}(\boldsymbol{y}_0,c).
\qquad(A.2)
$$
我们接下来要回答：为什么通过一个简单的回归损失训练 ${\boldsymbol{v}}_{\boldsymbol{\theta}}$，这个复合映射就能生成数据？

训练时，我们对干净样本和独立噪声做线性插值。给定这对端点，每个时刻的带噪状态及其时间导数都可以直接计算；时间导数就是这份训练数据的速度 target。[Flow Matching](https://arxiv.org/abs/2210.02747v2) 就把生成训练组织为这种向量回归。

从数据中抽取 ${\boldsymbol{x}}\sim p_{\mathrm{data}}$，独立抽取 ${\boldsymbol{e}}\sim\mathcal N(\boldsymbol{0},\boldsymbol{I}_d)$。${\boldsymbol{e}}$ 是为这个 training pair 新采样的噪声；把固定端点之间的速度 target 记为 ${\boldsymbol{u}}$。定义插值状态

<a id="eq-1-3"></a>
$$
{\boldsymbol{z}}_t=(1-t){\boldsymbol{e}}+t{\boldsymbol{x}}.
\qquad(A.3)
$$
把一维端点取为 $e=-1$、$x=3$，在 $t=1/4$ 时我们得到 $z_t=0$，对应速度为 $u=4$。这个速度描述已知端点之间的连接，构造它时无需调用生成采样器。网络接收的输入只有 $z_t=0$ 和 $t=1/4$，因此，同样的输入可能对应不同的训练 target；网络需要学习这些 target 的条件均值。

这条路径的两个端点都已知。在 $t=0$，它等于 ${\boldsymbol{e}}$；在 $t=1$，它等于 ${\boldsymbol{x}}$。固定这一对端点，对时间求导：
$$
\frac{d{\boldsymbol{z}}_t}{dt}
=\frac d{dt}[(1-t){\boldsymbol{e}}]+\frac d{dt}[t{\boldsymbol{x}}]
=-{\boldsymbol{e}}+{\boldsymbol{x}}.
$$
因此每个训练样本都自带一个已知速度

<a id="eq-1-4"></a>
$$
{\boldsymbol{u}}={\boldsymbol{x}}-{\boldsymbol{e}}.
\qquad(A.4)
$$
网络只看到 $({\boldsymbol{z}}_t,t,c)$。下面固定 $c$，令 ${\boldsymbol{x}}\sim p_{\mathrm{data}}(\cdot\mid c)$、${\boldsymbol{e}}\sim\mathcal N(\boldsymbol{0},\boldsymbol{I}_d)$，并独立均匀采样 $t\in[0,1]$。损失中的期望对这三个随机量取平均；训练多个 condition 时再对 $c$ 平均： <a id="eq-1-5"></a>
$$
\mathcal L_{\mathrm{FM}}({\boldsymbol{\theta}})
=\mathbb E_{t,{\boldsymbol{x}},{\boldsymbol{e}}}\|{\boldsymbol{v}}_{\boldsymbol{\theta}}({\boldsymbol{z}}_t,t,c)-{\boldsymbol{u}}\|^2.
\qquad(A.5)
$$
抽一次数据、噪声和时间，就可以得到一次监督训练样本。训练这个损失时，无须先用模型生成整条路径。[Flow-GRPO](https://arxiv.org/abs/2505.05470v5)（§3） 的预训练部分沿用这一 Flow Matching loss。

一份训练样本给出一个 target，同一个局部位置却可能对应许多端点组合。若网络看到的输入完全相同，它只能输出一个向量，平方损失会让这个向量取条件平均。例如，两类可能的 target 分别为 $2$ 和 $-1$，出现概率为 $3/4$ 与 $1/4$，最优预测就是 $1.25$。下面的展开把这一平均原则推广到向量情形。

同一个 ${\boldsymbol{z}}_t$ 可以由不同的 $({\boldsymbol{x}},{\boldsymbol{e}})$ 组合产生。例如在例[1](/notes/diffusion-rl/ch-00/#ex-three-modes)的早期阶段，三个 mode 的样本都可能与某个高斯噪声混合成相近的状态。因此，即使固定网络输入，target 仍是一个随机变量。

固定 $t,{\boldsymbol{z}},c$，将当前网络输出简写为 ${\boldsymbol{v}}={\boldsymbol{v}}_{\boldsymbol{\theta}}({\boldsymbol{z}},t,c)$，把 target 的条件均值记为 ${\boldsymbol{m}}$。后面的 $\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[\cdot]$ 都在这个固定的 $t,c$ 下计算：
$$
{\boldsymbol{m}}=\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z},c)}[{\boldsymbol{u}}].
$$
将残差分解为
$$
{\boldsymbol{v}}-{\boldsymbol{u}}=({\boldsymbol{v}}-{\boldsymbol{m}})+({\boldsymbol{m}}-{\boldsymbol{u}}).
$$
平方展开后：
$$
\|{\boldsymbol{v}}-{\boldsymbol{u}}\|^2
=\|{\boldsymbol{v}}-{\boldsymbol{m}}\|^2+2({\boldsymbol{v}}-{\boldsymbol{m}})^\top({\boldsymbol{m}}-{\boldsymbol{u}})+\|{\boldsymbol{m}}-{\boldsymbol{u}}\|^2.
$$
在给定状态的条件下，${\boldsymbol{v}}$ 和 ${\boldsymbol{m}}$ 是确定量。对 ${\boldsymbol{u}}$ 取期望，中间项变成
$$
2({\boldsymbol{v}}-{\boldsymbol{m}})^\top\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[{\boldsymbol{m}}-{\boldsymbol{u}}]
=2({\boldsymbol{v}}-{\boldsymbol{m}})^\top({\boldsymbol{m}}-{\boldsymbol{m}})=0.
$$
所以

<a id="eq-1-6"></a>
$$
\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[\|{\boldsymbol{v}}-{\boldsymbol{u}}\|^2]
=\|{\boldsymbol{v}}-{\boldsymbol{m}}\|^2+\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[\|{\boldsymbol{m}}-{\boldsymbol{u}}\|^2].
\qquad(A.6)
$$
最后一项是各坐标条件方差之和，与预测 ${\boldsymbol{v}}$ 无关。对 ${\boldsymbol{v}}$ 求导，得到 $2({\boldsymbol{v}}-{\boldsymbol{m}})$，令其为零。用上标 $\star$ 表示平方回归在该状态上的最优预测：

<a id="eq-1-7"></a>
$$
{\boldsymbol{v}}^\star({\boldsymbol{z}},t,c)=\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z},c)}[{\boldsymbol{x}}-{\boldsymbol{e}}].
\qquad(A.7)
$$
平方 loss 将同一输入可能对应的 target 平均起来。即使预测已经等于条件均值，target 的条件方差仍会贡献回归误差。

因此，每条插值路径提供一个速度 target，模型学习给定当前状态时 target 的条件均值。附录[A.3](#sec-1-3)的 score matching、第[5.5](/notes/diffusion-rl/ch-05/#sec-4-6)节的 Adjoint Matching 和第[6.2](/notes/diffusion-rl/ch-06/#sec-5-4)节的 NFT 也会用到平方 loss 的这一性质。

## A.2 为什么沿速度场采样能得到数据分布

<a id="sec-1-2"></a>

条件均值给出了每个状态上的速度。接下来验证：沿这个速度解 ODE，是否会得到训练时指定的插值分布？我们用连续性方程比较两者的密度演化。

设 $p_t$ 为指定插值在时间 $t$ 的密度。取任意光滑标量函数 $\phi(\boldsymbol{z})$，计算它在该分布下的平均值怎样变化。$\nabla\phi$ 对状态求导，$\partial_t$ 固定状态对时间求导；向量场的散度为 $\nabla\cdot f=\sum_{j=1}^d\partial f_j/\partial z_j$。以下固定 condition，空间积分均在 $\mathbb R^d$ 上进行。

沿一条固定训练路径，链式法则给出
$$
\frac d{dt}\phi(\boldsymbol{z}_t)=\nabla\phi(\boldsymbol{z}_t)^\top\boldsymbol{u}.
$$
对所有端点组合求平均：

<a id="eq-1-8"></a>
$$
\begin{aligned}
\frac d{dt}\mathbb E_{\boldsymbol{x},\boldsymbol{e}}[\phi(\boldsymbol{z}_t)]
&=\mathbb E_{\boldsymbol{x},\boldsymbol{e}}[\nabla\phi(\boldsymbol{z}_t)^\top\boldsymbol{u}]\\
&=\mathbb E_{\boldsymbol{z}_t\sim p_t}\left[\mathbb E_{\boldsymbol{x},\boldsymbol{e}}[\nabla\phi(\boldsymbol{z}_t)^\top\boldsymbol{u}\mid\boldsymbol{z}_t]\right]\\
&=\mathbb E_{\boldsymbol{z}_t\sim p_t}\left[\nabla\phi(\boldsymbol{z}_t)^\top\mathbb E_{\boldsymbol{x},\boldsymbol{e}}[\boldsymbol{u}\mid\boldsymbol{z}_t]\right]\\
&=\int \nabla\phi({\boldsymbol{z}})^\top {\boldsymbol{v}}^\star({\boldsymbol{z}},t)p_t({\boldsymbol{z}})d{\boldsymbol{z}}.
\end{aligned}
\qquad(A.8)
$$
第二行使用全期望公式，第三行把已知的 $\boldsymbol{z}_t$ 对应的 $\nabla\phi({\boldsymbol{z}}_t)$ 提出条件期望。另一方面，左侧可写成
$$
\frac d{dt}\int\phi({\boldsymbol{z}})p_t({\boldsymbol{z}})d{\boldsymbol{z}}=\int\phi({\boldsymbol{z}})\partial_tp_t({\boldsymbol{z}})d{\boldsymbol{z}}.
$$
对式 [(A.8)](#eq-1-8) 的右侧分部积分，边界项消失：
$$
\int\nabla\phi({\boldsymbol{z}})^\top[p_t({\boldsymbol{z}}){\boldsymbol{v}}^\star({\boldsymbol{z}},t)]d{\boldsymbol{z}}
=-\int\phi({\boldsymbol{z}})\nabla\cdot[p_t{\boldsymbol{v}}^\star]({\boldsymbol{z}})d{\boldsymbol{z}}.
$$
于是对所有 $\phi$ 都有
$$
\int\phi({\boldsymbol{z}})\left[\partial_tp_t+\nabla\cdot(p_t{\boldsymbol{v}}^\star)\right]d{\boldsymbol{z}}=0,
$$
进而得到

<a id="eq-1-9"></a>
$$
\partial_tp_t=-\nabla\cdot(p_t{\boldsymbol{v}}^\star).
\qquad(A.9)
$$
这个方程表达概率质量的守恒。一个区域内的概率变化，等于穿过区域边界的概率流入减流出；$p_t{\boldsymbol{v}}^\star$ 就是概率流。实际解 ODE $d\boldsymbol{y}_t=\boldsymbol{v}^\star(\boldsymbol{y}_t,t)\,dt$ 时，状态密度也满足同一个方程。从同一个高斯初始分布出发，在连续性方程的解唯一时，两者的 $p_t$ 一致，所以 ${\boldsymbol{z}}_1$ 服从数据分布。

式 [(A.3)](#eq-1-3) 对固定端点是直线。但在实际生成过程中，当前状态不断变化，能解释它的端点组合及其后验权重也不断变化。网络会在每个新位置重新计算平均方向。因此沿着平均方向走出来的轨迹可以弯曲。

把这个过程代入例[1](/notes/diffusion-rl/ch-00/#ex-three-modes)会更具体。在低噪声时刻 $t\approx1$，若当前状态靠近 $t{\boldsymbol{m}}_2$，干净样本属于 mode 2 的后验概率通常较大；在高噪声时刻 $t\approx0$，三个分量的带噪密度重叠更多，同一个状态可能来自多个 mode。下面先计算每个 mode 在当前状态附近产生的密度，再用这些密度形成后验权重。

先条件于 mode $j$。写 $\boldsymbol{x}=\boldsymbol{m}_j+s\boldsymbol{e}'$，其中 $\boldsymbol{e}',\boldsymbol{e}$ 独立标准高斯，则
$$
\boldsymbol{z}_t=t\boldsymbol{m}_j+ts\boldsymbol{e}'+(1-t)\boldsymbol{e}.
$$
均值为 $t{\boldsymbol{m}}_j$。把每个坐标的方差记为标量 $C_t$，于是整个协方差矩阵为 $C_t\boldsymbol{I}_d$，等于两个独立噪声协方差之和：

<a id="eq-1-10"></a>
$$
C_tI=[t^2s^2+(1-t)^2]\boldsymbol{I}_d.
\qquad(A.10)
$$
因此
$$
p_t({\boldsymbol{z}}\mid j)=\frac1{2\pi C_t}\exp\left[-\frac{\|{\boldsymbol{z}}-t{\boldsymbol{m}}_j\|^2}{2C_t}\right].
$$
通过 Bayes 法则，$\gamma_j({\boldsymbol{z}},t)$ 表示看到状态 ${\boldsymbol{z}}$ 后，干净样本属于 mode $j$ 的概率。分母对全部三个 mode 求和，$l$ 是求和索引：

<a id="eq-1-11"></a>
$$
\gamma_j({\boldsymbol{z}},t)=\frac{\pi_jp_t({\boldsymbol{z}}\mid j)}{\sum_l\pi_lp_t({\boldsymbol{z}}\mid l)}.
\qquad(A.11)
$$
再计算 ${\boldsymbol{x}}$ 在 mode 内部的后验。$\operatorname{Cov}$ 对向量表示协方差矩阵：对角元是各坐标的方差，非对角元是两坐标偏离均值的乘积的期望。$\begin{bmatrix}\boldsymbol{x}\\\boldsymbol{z}_t\end{bmatrix}$ 表示将两个向量上下拼接；联合高斯的均值和协方差是
$$
\mathbb E\begin{bmatrix}\boldsymbol{x}\\\boldsymbol{z}_t\end{bmatrix}
=\begin{bmatrix}\boldsymbol{m}_j\\t\boldsymbol{m}_j\end{bmatrix},\qquad
\operatorname{Cov}\begin{bmatrix}\boldsymbol{x}\\\boldsymbol{z}_t\end{bmatrix}
=\begin{bmatrix}s^2\boldsymbol{I}_d&ts^2\boldsymbol{I}_d\\ts^2\boldsymbol{I}_d&C_t\boldsymbol{I}_d\end{bmatrix}.
$$
记 ${\boldsymbol{\mu}}_{j,t}({\boldsymbol{z}})=\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z},j)}[{\boldsymbol{x}}]$，即已知当前状态和 mode 后，对干净样本位置的条件均值：

<a id="eq-1-12"></a>
$$
{\boldsymbol{\mu}}_{j,t}({\boldsymbol{z}})={\boldsymbol{m}}_j+ts^2C_t^{-1}({\boldsymbol{z}}-t{\boldsymbol{m}}_j),
\qquad(A.12)
$$
将该条件分布每个坐标的方差记为 $\nu_t$，条件协方差为

<a id="eq-1-13"></a>
$$
\nu_tI=\left[s^2-\frac{t^2s^4}{C_t}\right]\boldsymbol{I}_d
=\frac{s^2(1-t)^2}{C_t}\boldsymbol{I}_d.
\qquad(A.13)
$$
对 mode 再平均，得到 $\bar {\boldsymbol{x}}({\boldsymbol{z}},t)=\sum_j\gamma_j{\boldsymbol{\mu}}_{j,t}=\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[{\boldsymbol{x}}]$；它是尚未确定具体 mode 时的干净样本条件均值。最后由 ${\boldsymbol{z}}_t=(1-t){\boldsymbol{e}}+t{\boldsymbol{x}}$ 解出 ${\boldsymbol{e}}=({\boldsymbol{z}}_t-t{\boldsymbol{x}})/(1-t)$，可得
$$
{\boldsymbol{u}}={\boldsymbol{x}}-{\boldsymbol{e}}=\frac{{\boldsymbol{x}}-{\boldsymbol{z}}_t}{1-t}.
$$
取条件平均：

<a id="eq-1-14"></a>
$$
{\boldsymbol{v}}^\star({\boldsymbol{z}},t)=\frac{\bar {\boldsymbol{x}}({\boldsymbol{z}},t)-{\boldsymbol{z}}}{1-t}.
\qquad(A.14)
$$
现在完全不用训练网络就能计算理想速度，并检验数值采样。网络预训练的作用，是在高维图像空间近似这种通常无法解析计算的条件平均。

## A.3 $v$-pred、$x$-pred、$\epsilon$-pred 与 DDPM

<a id="sec-1-3"></a>

附录[A.1](#sec-1-1)训练的是 $v$-pred，即预测插值路径的速度。$\epsilon$-pred 预测加到样本上的噪声，$x$-pred 预测干净样本；score 则是带噪状态的 log density 对状态的梯度。给定同一条加噪路径，我们可以根据定义在这些参数化之间换算。这里的 $v$-pred 专指 flow matching 的速度预测，具体公式由所选插值路径决定。

给定同一加噪路径，这些预测可以相互换算。比较 RL loss 时，先统一网络参数化，再检查换元产生的时间系数。

生成文献中的 score 定义为 ${\boldsymbol{s}}_t({\boldsymbol{z}})=\nabla_{\boldsymbol{z}}\log p_t({\boldsymbol{z}})$。它是 $d$ 维向量，指向当前状态密度增加最快的方向。下面 $p({\boldsymbol{x}})$ 是干净样本的密度，$q_t({\boldsymbol{z}}\mid {\boldsymbol{x}})$ 是给定干净样本后加噪得到 ${\boldsymbol{z}}$ 的条件密度；将干净样本积分掉，就得到带噪状态的边缘密度：
$$
p_t({\boldsymbol{z}})=\int p({\boldsymbol{x}})q_t({\boldsymbol{z}}\mid {\boldsymbol{x}})d{\boldsymbol{x}},
\qquad q_t({\boldsymbol{z}}\mid {\boldsymbol{x}})=\mathcal N({\boldsymbol{z}};t{\boldsymbol{x}},(1-t)^2\boldsymbol{I}_d).
$$
对 ${\boldsymbol{z}}$ 求导并除以 $p_t({\boldsymbol{z}})$：

<a id="eq-1-15"></a>
$$
\begin{aligned}
\nabla_{\boldsymbol{z}}\log p_t({\boldsymbol{z}})
&=\frac{\int p({\boldsymbol{x}})\nabla_{\boldsymbol{z}}q_t({\boldsymbol{z}}\mid {\boldsymbol{x}})d{\boldsymbol{x}}}{p_t({\boldsymbol{z}})}\\
&=\int\frac{p({\boldsymbol{x}})q_t({\boldsymbol{z}}\mid {\boldsymbol{x}})}{p_t({\boldsymbol{z}})}\nabla_{\boldsymbol{z}}\log q_t({\boldsymbol{z}}\mid {\boldsymbol{x}})d{\boldsymbol{x}}\\
&=\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[\nabla_{\boldsymbol{z}}\log q_t({\boldsymbol{z}}\mid {\boldsymbol{x}})].
\end{aligned}
\qquad(A.15)
$$
这称为条件 score 的平均恒等式。高斯核的 score 容易求出：
$$
\nabla_{\boldsymbol{z}}\log q_t({\boldsymbol{z}}\mid {\boldsymbol{x}})
=-\frac{{\boldsymbol{z}}-t{\boldsymbol{x}}}{(1-t)^2}=-\frac{{\boldsymbol{e}}}{1-t}.
$$
因此

<a id="eq-1-16"></a>
$$
{\boldsymbol{s}}_t({\boldsymbol{z}})=-\frac{\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[{\boldsymbol{e}}]}{1-t}.
\qquad(A.16)
$$
再由 ${\boldsymbol{z}}_t={\boldsymbol{e}}+t{\boldsymbol{u}}$ 得到 $\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[{\boldsymbol{e}}]={\boldsymbol{z}}-t{\boldsymbol{v}}^\star({\boldsymbol{z}},t)$，代入：

<a id="eq-1-17"></a>
$$
{\boldsymbol{s}}_t({\boldsymbol{z}})=\frac{t{\boldsymbol{v}}^\star({\boldsymbol{z}},t)-{\boldsymbol{z}}}{1-t}.
\qquad(A.17)
$$
将网络速度简写为 ${\boldsymbol{v}}_{\boldsymbol{\theta}}={\boldsymbol{v}}_{\boldsymbol{\theta}}({\boldsymbol{z}},t,c)$，用 $\hat {\boldsymbol{x}}$ 表示干净样本预测、$\hat{\boldsymbol{e}}$ 表示噪声预测、${\boldsymbol{s}}_{\boldsymbol{\theta}}$ 表示 score 预测。三者由同一次网络输出换算：

<a id="eq-1-18"></a>
$$
\hat {\boldsymbol{x}}={\boldsymbol{z}}+(1-t){\boldsymbol{v}}_{\boldsymbol{\theta}},\qquad
\hat{\boldsymbol{e}}={\boldsymbol{z}}-t{\boldsymbol{v}}_{\boldsymbol{\theta}},\qquad
{\boldsymbol{s}}_{\boldsymbol{\theta}}=\frac{t{\boldsymbol{v}}_{\boldsymbol{\theta}}-{\boldsymbol{z}}}{1-t}.
\qquad(A.18)
$$
$\hat{\boldsymbol{x}}$ 估计当前带噪状态所对应的干净样本条件均值。采样器更新状态后，下一次的干净预测也随之重算。

损失中的条件 score target 记为 $s_{\mathrm{cond}}=\nabla_{\boldsymbol{z}}\log q_t({\boldsymbol{z}}\mid {\boldsymbol{x}})=-{\boldsymbol{e}}/(1-t)$。它由这次 training pair 的干净样本和噪声直接计算；${\boldsymbol{s}}_{\boldsymbol{\theta}}$ 则由网络输出得到。比较两者的平方误差，可以算出不同参数化的损失尺度：

<a id="eq-1-19"></a>
$$
\|\hat{\boldsymbol{e}}-{\boldsymbol{e}}\|^2=t^2\|{\boldsymbol{v}}_{\boldsymbol{\theta}}-{\boldsymbol{u}}\|^2,\qquad
\|{\boldsymbol{s}}_{\boldsymbol{\theta}}-s_{\mathrm{cond}}\|^2=\frac{t^2}{(1-t)^2}\|{\boldsymbol{v}}_{\boldsymbol{\theta}}-{\boldsymbol{u}}\|^2.
\qquad(A.19)
$$
所以在不同参数化之间切换时，时间权重跟着变化。这个系数会在 AWM 和统一理论中再次出现。

<a id="sec-wan-time"></a><strong>与 Wan scheduler 对照。</strong>Wan 技术报告[↗](https://arxiv.org/abs/2503.20314v1)（§4.2.2，式 (1)–(3)）的式 (1)–(3) 与式 [(A.3)](#eq-1-3)–[(A.5)](#eq-1-5)采用相同的生成时间：从噪声开始，回归 ${\boldsymbol{x}}-{\boldsymbol{e}}$。而官方采样代码的 `get_sampling_sigmas` 从 1 向 0 设置噪声系数，`flow_prediction` 分支用 `sample - sigma * model_output` 还原干净样本。论文时间与实现中的 timestep 因此需要换算。[^1]

本地 Wan pipeline 调用的 `FlowMatchScheduler` 同样用 `add_noise` 构造 $(1-\sigma){\boldsymbol{x}}+\sigma{\boldsymbol{e}}$，用 `training_target` 返回 `noise - sample`。这里 $\sigma\in[0,1]$ 专指该线性路径的噪声系数，$z_\sigma$ 是以它为索引的带噪状态；$\sigma=0$ 对应 clean，$\sigma=1$ 对应 noise。它与正文生成时间的关系为 <a id="eq-wan-clock"></a>
$$
\sigma=1-t,\qquad \boldsymbol{z}_\sigma=(1-\sigma){\boldsymbol{x}}+\sigma{\boldsymbol{e}}={\boldsymbol{z}}_{1-\sigma}.
\qquad(A.19a)
$$
 固定同一对 ${\boldsymbol{x}},{\boldsymbol{e}}$，对两个时间坐标分别求导：$d\boldsymbol{z}_\sigma/d\sigma={\boldsymbol{e}}-{\boldsymbol{x}}$，$d{\boldsymbol{z}}_t/dt={\boldsymbol{x}}-{\boldsymbol{e}}$。用 $f_{\boldsymbol{\theta}}(z,\sigma,c)$ 表示 Wan 代码的网络输出，第二个参数已写成归一化的噪声系数；本地代码实际传入的 timestep 是 $1000\sigma$，其中 $1000$ 来自 `num_train_timesteps`。对应到正文的生成速度，需要同时转换时间输入和输出符号： <a id="eq-wan-velocity"></a>
$$
f_{\boldsymbol{\theta}}(z,\sigma,c)=-{\boldsymbol{v}}_{\boldsymbol{\theta}}(z,1-\sigma,c),\qquad
 \hat {\boldsymbol{x}}=z-\sigma f_{\boldsymbol{\theta}},\qquad
 \hat{\boldsymbol{e}}=z+(1-\sigma)f_{\boldsymbol{\theta}}.
\qquad(A.19b)
$$
 这里的 $f_{\boldsymbol{\theta}}$ 与 ${\boldsymbol{v}}_{\boldsymbol{\theta}}$ 是同一个预测在两种时间约定下的表示，$\hat {\boldsymbol{x}},\hat{\boldsymbol{e}}$ 分别是干净样本和噪声预测。Wan pipeline 中变量名 `noise_pred` 在这条训练路径下存放的是 $f_{\boldsymbol{\theta}}$，其 target 为 ${\boldsymbol{e}}-{\boldsymbol{x}}$，不是单独的 ${\boldsymbol{e}}$。

本地 Euler scheduler 按实际采样顺序使用 $\sigma_{k+1}<\sigma_k$。以下 ${\boldsymbol{y}}_k$ 表示模型实际 rollout 的第 $k$ 个状态。令 $h_k=\sigma_k-\sigma_{k+1}=t_{k+1}-t_k>0$，同一次状态更新可以写成 <a id="eq-wan-step"></a>
$$
\begin{aligned}
 {\boldsymbol{y}}_{k+1}
 &={\boldsymbol{y}}_k+(\sigma_{k+1}-\sigma_k)f_{\boldsymbol{\theta}}({\boldsymbol{y}}_k,\sigma_k,c)\\
 &={\boldsymbol{y}}_k+h_k{\boldsymbol{v}}_{\boldsymbol{\theta}}({\boldsymbol{y}}_k,t_k,c).
\end{aligned}
\qquad(A.19c)
$$
 例如 $x=3,e=-1,\sigma=0.75$ 时，$z_\sigma=0$，对应 $t=0.25$。条件速度在代码约定下为 $-4$，在正文约定下为 $4$；将 $\sigma$ 减到 $0.65$，或将 $t$ 增到 $0.35$，都得到新状态 $0.4$。这与式 [(A.1)](#eq-1-1)是同一次 Euler 更新。

scheduler 的 shift 会改变实际 $\sigma_k$ 及步长，因此 $t_k=1-\sigma_k$ 应使用 shift 后的值。网络输入的 timestep、循环索引 $k$ 和连续时间 $t$ 分别表示噪声水平、采样次序和生成进度。时间相关的 loss 权重也按同一换元计算：正文权重 $w(t)$ 在代码中写成 $w(1-\sigma)$。例如式 [(A.19)](#eq-1-19)中的 $t^2$ 变为 $(1-\sigma)^2$。后文的生成 SDE 使用正步长 $h_k$，随机增量的协方差为 $h_k\boldsymbol{I}_d$；速度项的换号已由式 [(A.19c)](#eq-wan-step)处理。

我们再从 [DDPM](https://arxiv.org/abs/2006.11239v2) 的离散加噪链推导 $\epsilon$-pred 与 $x$-pred 的关系。这里的学习任务是根据较噪状态预测稍干净一步的分布。由于前向过程是高斯，在同时给定干净样本与当前噪声状态时，中间一步的条件分布可以通过配方得到；神经网络再用预测的干净样本或噪声替换其中未知的量。

DDPM 常从干净数据开始定义离散加噪。为了清楚地区分方向，本节用 ${\boldsymbol{z}}_0={\boldsymbol{x}}$，这里 $k$ 按加噪顺序编号，增大时噪声增加；生成时按 $k\to k-1$ 采样。它与生成轨迹中按采样顺序递增的 ${\boldsymbol{y}}_k$ 使用相反的编号方向。令 $0<\beta_k<1$ 为第 $k$ 步新加入噪声的方差系数，$\alpha_k=1-\beta_k$ 为保留信号的平方系数。各步 ${\boldsymbol{\xi}}_k$ 是相互独立、也独立于 ${\boldsymbol{x}}$ 的标准高斯噪声，一步加噪为
$$
{\boldsymbol{z}}_k=\sqrt{\alpha_k}{\boldsymbol{z}}_{k-1}+\sqrt{\beta_k}{\boldsymbol{\xi}}_k,
\qquad{\boldsymbol{\xi}}_k\sim\mathcal N(\boldsymbol{0},\boldsymbol{I}_d).
$$
展开前两步：
$$
{\boldsymbol{z}}_1=\sqrt{\alpha_1}{\boldsymbol{x}}+\sqrt{\beta_1}{\boldsymbol{\xi}}_1,
$$
$$
{\boldsymbol{z}}_2=\sqrt{\alpha_2\alpha_1}{\boldsymbol{x}}+\sqrt{\alpha_2\beta_1}{\boldsymbol{\xi}}_1+\sqrt{\beta_2}{\boldsymbol{\xi}}_2.
$$
因为噪声独立，第二行噪声方差为 $\alpha_2\beta_1+\beta_2=\alpha_2(1-\alpha_1)+(1-\alpha_2)=1-\alpha_1\alpha_2$。归纳得到
$$
{\boldsymbol{z}}_k=\sqrt{\bar\alpha_k}{\boldsymbol{x}}+\sqrt{1-\bar\alpha_k}{\boldsymbol{e}},
\qquad\bar\alpha_k=\prod_{j=1}^k\alpha_j.
$$
这里 $\bar\alpha_k$ 是前 $k$ 步的信号系数乘积，$\bar\alpha_0=1$；${\boldsymbol{e}}\sim\mathcal N(\boldsymbol{0},\boldsymbol{I}_d)$ 表示将各步噪声合并并标准化后的噪声。因此任意噪声时间的训练样本都能直接构造，无需真的跑完前 $k$ 步。这与 flow matching 随机抽一个 $t$ 的训练效率来源相同。

现在推一次反向去噪。用 $q$ 表示上述已知加噪链的条件密度。给定干净 ${\boldsymbol{x}}$ 和带噪 ${\boldsymbol{z}}_k$，Bayes 公式为
$$
q({\boldsymbol{z}}_{k-1}\mid {\boldsymbol{z}}_k,{\boldsymbol{x}})\propto q({\boldsymbol{z}}_k\mid {\boldsymbol{z}}_{k-1})q({\boldsymbol{z}}_{k-1}\mid {\boldsymbol{x}}).
$$
把两项高斯的负 log density 中与 ${\boldsymbol{z}}={\boldsymbol{z}}_{k-1}$ 有关的部分写出：
$$
\frac1{2\beta_k}\|{\boldsymbol{z}}_k-\sqrt{\alpha_k}{\boldsymbol{z}}\|^2
+\frac1{2(1-\bar\alpha_{k-1})}\|{\boldsymbol{z}}-\sqrt{\bar\alpha_{k-1}}{\boldsymbol{x}}\|^2.
$$
$\|{\boldsymbol{z}}\|^2/2$ 的系数是
$$
\frac{\alpha_k}{\beta_k}+\frac1{1-\bar\alpha_{k-1}}
=\frac{\alpha_k(1-\bar\alpha_{k-1})+\beta_k}{\beta_k(1-\bar\alpha_{k-1})}
=\frac{1-\bar\alpha_k}{\beta_k(1-\bar\alpha_{k-1})}.
$$
因此条件方差为其倒数：
$$
\widetilde\beta_k=\frac{\beta_k(1-\bar\alpha_{k-1})}{1-\bar\alpha_k}.
$$
线性项是 $-{\boldsymbol{z}}^\top[\sqrt{\alpha_k}{\boldsymbol{z}}_k/\beta_k+\sqrt{\bar\alpha_{k-1}}{\boldsymbol{x}}/(1-\bar\alpha_{k-1})]$。将括号乘以 $\widetilde\beta_k$，得到条件均值
$$
\widetilde{\boldsymbol{\mu}}_k({\boldsymbol{z}}_k,{\boldsymbol{x}})
=\frac{\sqrt{\alpha_k}(1-\bar\alpha_{k-1})}{1-\bar\alpha_k}{\boldsymbol{z}}_k
+\frac{\sqrt{\bar\alpha_{k-1}}\beta_k}{1-\bar\alpha_k}{\boldsymbol{x}}.
$$
生成时没有 ${\boldsymbol{x}}$，但有噪声预测网络 ${\boldsymbol{\epsilon}}_{\boldsymbol{\theta}}({\boldsymbol{z}}_k,k)$。由加噪公式解出其对应的干净预测
$$
\widehat {\boldsymbol{x}}_{\boldsymbol{\theta}}=\frac{{\boldsymbol{z}}_k-\sqrt{1-\bar\alpha_k}{\boldsymbol{\epsilon}}_{\boldsymbol{\theta}}({\boldsymbol{z}}_k,k)}{\sqrt{\bar\alpha_k}}.
$$
代入 $\widetilde{\boldsymbol{\mu}}_k$ 并合并 ${\boldsymbol{z}}_k$ 系数，得到常见的反向均值
$$
{\boldsymbol{\mu}}_{\boldsymbol{\theta}}({\boldsymbol{z}}_k,k)=\frac1{\sqrt{\alpha_k}}
\left[{\boldsymbol{z}}_k-\frac{\beta_k}{\sqrt{1-\bar\alpha_k}}{\boldsymbol{\epsilon}}_{\boldsymbol{\theta}}({\boldsymbol{z}}_k,k)\right].
$$
配上指定的反向方差，就定义了 $p_{\boldsymbol{\theta}}({\boldsymbol{z}}_{k-1}\mid {\boldsymbol{z}}_k)$。[DDPO](https://arxiv.org/abs/2305.13301v4)（§3–4） 将这个去噪高斯直接当作策略；DRaFT 则选择可微采样器，把这些均值计算与状态更新连接起来反传。

Flow matching 则从插值路径直接给出速度 target。一般写作 $\boldsymbol{z}_t=a_t\boldsymbol{x}+b_t\boldsymbol{e}$，其中 $a_t,b_t$ 为信号和噪声系数。固定两个端点求导，得到 $\boldsymbol{u}_t=\frac{da_t}{dt}\boldsymbol{x}+\frac{db_t}{dt}\boldsymbol{e}$；本文取 $a_t=t,b_t=1-t$，因此 target 为 $\boldsymbol{x}-\boldsymbol{e}$。

## A.4 从确定性采样到随机策略

<a id="sec-1-4"></a>

确定性 ODE 在给定当前状态后只有一个下一状态。为了计算逐步 policy gradient，我们加入高斯噪声，使下一状态具有显式密度；同时调整漂移，让时间边缘密度保持不变。

单独加噪会改变密度演化。下面用 Fokker–Planck 方程计算新增的扩散项，再求出抵消它的 score 漂移。

把状态的确定性瞬时速度记为漂移 ${\boldsymbol{b}}({\boldsymbol{z}},t)\in\mathbb R^d$，把噪声强度记为标量 $g_t\ge0$。${\boldsymbol{w}}_t$ 是 $d$ 维标准布朗运动，其长度为 $h$ 的增量均值为零、协方差为 $h\boldsymbol{I}_d$。生成时间下的 SDE 写成
$$
d{\boldsymbol{y}}_t={\boldsymbol{b}}({\boldsymbol{y}}_t,t)dt+g_t\,d{\boldsymbol{w}}_t.
$$
先用一个小步理解它：$\Delta {\boldsymbol{y}}={\boldsymbol{y}}_{t+h}-{\boldsymbol{y}}_t\approx {\boldsymbol{b}}h+g_t\sqrt h{\boldsymbol{\xi}}$，其中 ${\boldsymbol{y}}_t={\boldsymbol{z}}$、${\boldsymbol{b}}={\boldsymbol{b}}({\boldsymbol{z}},t)$，${\boldsymbol{\xi}}\sim\mathcal N(\boldsymbol{0},\boldsymbol{I}_d)$ 独立于当前状态。均值位移是 ${\boldsymbol{b}}h$，随机位移的协方差是 $g_t^2h\boldsymbol{I}_d$。对光滑函数做二阶 Taylor 展开，再对 ${\boldsymbol{\xi}}$ 求平均。下面 $\Delta\phi=\sum_{j=1}^d\partial^2\phi/\partial y_j^2$ 是 Laplacian；$o(h)$ 是除以 $h$ 后随 $h\to0$ 趋于零的余项：

<a id="eq-1-20"></a>
$$
\mathbb E_{\boldsymbol{\xi}\sim\mathcal N(\boldsymbol{0},\boldsymbol{I}_d)}[\phi({\boldsymbol{y}}_{t+h})-\phi({\boldsymbol{z}})\mid {\boldsymbol{y}}_t={\boldsymbol{z}}]
=h\,{\boldsymbol{b}}^\top\nabla\phi+\frac h2g_t^2\Delta\phi+o(h).
\qquad(A.20)
$$
一阶随机项均值为零，二阶随机项留下 Laplacian。对状态分布再平均，并像式 [(A.8)](#eq-1-8) 那样分部积分，就得到 Fokker–Planck 方程

<a id="eq-1-21"></a>
$$
\partial_tp=-\nabla\cdot(p{\boldsymbol{b}})+\frac{g_t^2}{2}\Delta p.
\qquad(A.21)
$$
目标是保留原来的 $\partial_tp=-\nabla\cdot(p{\boldsymbol{v}}^\star)$。取

<a id="eq-1-22"></a>
$$
{\boldsymbol{b}}={\boldsymbol{v}}^\star+\frac{g_t^2}{2}\nabla\log p_t.
\qquad(A.22)
$$
代回右侧，利用 $p\nabla\log p=\nabla p$：

<a id="eq-1-23"></a>
$$
\begin{aligned}
-\nabla\cdot(p{\boldsymbol{b}})+\tfrac12g_t^2\Delta p
&=-\nabla\cdot(p{\boldsymbol{v}}^\star)-\tfrac12g_t^2\nabla\cdot(p\nabla\log p)+\tfrac12g_t^2\Delta p\\
&=-\nabla\cdot(p{\boldsymbol{v}}^\star)-\tfrac12g_t^2\Delta p+\tfrac12g_t^2\Delta p\\
&=-\nabla\cdot(p{\boldsymbol{v}}^\star).
\end{aligned}
\qquad(A.23)
$$
添加的扩散把密度摊开，添加的 score 漂移补偿这种摊开，两者共同保持指定的边缘密度。实际训练中用 ${\boldsymbol{v}}_{\boldsymbol{\theta}}$ 和式 [(A.18)](#eq-1-18) 得到的 ${\boldsymbol{s}}_{\boldsymbol{\theta}}$ 实现这个构造。

ODE 与 SDE 的采样轨迹不同，但可以在每个时间得到相同的边缘分布。SDE 的每一步都有可计算的转移概率，因此可以用于 policy gradient。

## A.5 基础论文原图对照

<a id="appsec-J-figures"></a>

这些原图用于回查 Preliminary 与参数化附录中的基础工作。图中文字和实验任务沿用各论文。

##### Flow Matching。

以下图[A.1](#fig-paper-flowmatching-method)、图[A.2](#fig-paper-flowmatching-result)将本节计算与论文中的设计和结果对照。

<figure>
<img src="/notes-assets/diff_RL/papers/flowmatching-method.png" alt="" loading="lazy" />
<p><a id="fig-paper-flowmatching-method"></a></p>
<figcaption><a href="https://arxiv.org/abs/2210.02747v2" target="_blank" rel="noopener">Flow Matching</a>（原图 2）：diffusion path 的 conditional score 与 OT path 的 conditional vector field 对照。原图摘自 2210.02747v2，PDF 第 6 页。</figcaption>
</figure>

<figure>
<img src="/notes-assets/diff_RL/papers/flowmatching-result.png" alt="" loading="lazy" />
<p><a id="fig-paper-flowmatching-result"></a></p>
<figcaption><a href="https://arxiv.org/abs/2210.02747v2" target="_blank" rel="noopener">Flow Matching</a>（原图 1）：使用 Flow Matching 训练的模型生成的 ImageNet-128 样本。原图摘自 2210.02747v2，PDF 第 1 页。</figcaption>
</figure>

##### DDPM。

以下图[A.3](#fig-paper-ddpm-method)、图[A.4](#fig-paper-ddpm-result)将本节计算与论文中的设计和结果对照。

<figure>
<img src="/notes-assets/diff_RL/papers/ddpm-method.png" alt="" loading="lazy" />
<p><a id="fig-paper-ddpm-method"></a></p>
<figcaption><a href="https://arxiv.org/abs/2006.11239v2" target="_blank" rel="noopener">DDPM</a>（原图 2）：forward noising 与 reverse generation 的 Markov chain。原图摘自 2006.11239v2，PDF 第 2 页。</figcaption>
</figure>

<figure>
<img src="/notes-assets/diff_RL/papers/ddpm-result.png" alt="" loading="lazy" />
<p><a id="fig-paper-ddpm-result"></a></p>
<figcaption><a href="https://arxiv.org/abs/2006.11239v2" target="_blank" rel="noopener">DDPM</a>（原图 1）：DDPM 生成的 CelebA-HQ 与 CIFAR-10 样本。原图摘自 2006.11239v2，PDF 第 1 页。</figcaption>
</figure>

##### PPO。

以下图[A.5](#fig-paper-ppo-method)、图[A.6](#fig-paper-ppo-result)将本节计算与论文中的设计和结果对照。

<figure>
<img src="/notes-assets/diff_RL/papers/ppo-method.png" alt="" loading="lazy" />
<p><a id="fig-paper-ppo-method"></a></p>
<figcaption><a href="https://arxiv.org/abs/1707.06347v2" target="_blank" rel="noopener">PPO</a>（原图 1）：正负 advantage 下 clipped objective 随 probability ratio 的变化。原图摘自 1707.06347v2，PDF 第 3 页。</figcaption>
</figure>

<figure>
<img src="/notes-assets/diff_RL/papers/ppo-result.png" alt="" loading="lazy" />
<p><a id="fig-paper-ppo-result"></a></p>
<figcaption><a href="https://arxiv.org/abs/1707.06347v2" target="_blank" rel="noopener">PPO</a>（原图 3）：不同连续控制任务上的学习曲线。原图摘自 1707.06347v2，PDF 第 7 页。</figcaption>
</figure>

##### DeepSeekMath / GRPO。

以下图[A.7](#fig-paper-deepseekmath-method)、图[A.8](#fig-paper-deepseekmath-result)将本节计算与论文中的设计和结果对照。

<figure>
<img src="/notes-assets/diff_RL/papers/deepseekmath-method.png" alt="" loading="lazy" />
<p><a id="fig-paper-deepseekmath-method"></a></p>
<figcaption>DeepSeekMath / <a href="https://arxiv.org/abs/2402.03300v3" target="_blank" rel="noopener">GRPO</a>（原图 4）：PPO 与 GRPO 的流程对照；GRPO 用组内 reward 计算 advantage。原图摘自 2402.03300v3，PDF 第 13 页。</figcaption>
</figure>

<figure>
<img src="/notes-assets/diff_RL/papers/deepseekmath-result.png" alt="" loading="lazy" />
<p><a id="fig-paper-deepseekmath-result"></a></p>
<figcaption>DeepSeekMath / <a href="https://arxiv.org/abs/2402.03300v3" target="_blank" rel="noopener">GRPO</a>（原图 5）：数学任务中 RFT、online RFT、PPO 与 GRPO 的训练结果对比。原图摘自 2402.03300v3，PDF 第 19 页。</figcaption>
</figure>

##### Wan。

以下图[A.9](#fig-paper-wan-method)、图[A.10](#fig-paper-wan-result)将本节计算与论文中的设计和结果对照。

<figure>
<img src="/notes-assets/diff_RL/papers/wan-method.png" alt="" loading="lazy" />
<p><a id="fig-paper-wan-method"></a></p>
<figcaption><a href="https://arxiv.org/abs/2503.20314v1" target="_blank" rel="noopener">Wan</a>（原图 9）：Wan 的视频 VAE、condition 编码与 diffusion transformer 之间的数据流。原图摘自 2503.20314v1，PDF 第 13 页。</figcaption>
</figure>

<figure>
<img src="/notes-assets/diff_RL/papers/wan-result.png" alt="" loading="lazy" />
<p><a id="fig-paper-wan-result"></a></p>
<figcaption><a href="https://arxiv.org/abs/2503.20314v1" target="_blank" rel="noopener">Wan</a>（原图 1）：Wan 的 benchmark 与 human evaluation 对比。原图摘自 2503.20314v1，PDF 第 1 页。</figcaption>
</figure>

[^1]: 官方实现：<https://github.com/Wan-Video/Wan2.1/blob/main/wan/utils/fm_solvers.py>，核对 `get_sampling_sigmas` 与 `convert_model_output`，2026 年 10 月 16 日。
