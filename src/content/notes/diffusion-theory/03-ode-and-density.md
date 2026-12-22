---
book: "diffusion-theory"
order: 3
title: "第3章：确定性 flow、密度演化与可逆重建"
group: "chapter"
prevSlug: "02-likelihood-and-elbo"
prevTitle: "第2章：latent 模型：likelihood、ELBO 与 VAE"
nextSlug: "04-learning-the-flow"
nextTitle: "第4章：Flow Matching：正确性与参数化"
---

[上一章末尾](/notes/diffusion-theory/02-likelihood-and-elbo/#sec-ch2-open-problems)留下两条路，本章走第一条：从 likelihood 入手。上一章的 VAE 从低维 latent 生成图像，likelihood 里有一个对 latent 的积分；我们只能借 encoder 构造它的下界 ELBO，而 encoder 只能近似后验，生成图像也因此偏糊（[第 2 章 §11](/notes/diffusion-theory/02-likelihood-and-elbo/#sec-vae-limits)）。本章从一个更直接的问题出发：如果生成映射可逆，likelihood 能不能精确算出来？

记号上要注意一点：上一章的 $\boldsymbol z\in\mathbb R^m$ 是低维 latent；从本章起不再有低维 latent，$\boldsymbol z$ 改指与数据同维的位置或状态变量（第 4、5 章的插值状态 $\boldsymbol z_t$、带噪状态 $\boldsymbol z_\tau$ 也沿用它）。

§1 沿这个问题做四次尝试。让噪声与图像同维并要求映射可逆，换元公式就给出精确密度，但它要求能求逆、能算行列式；直接拿普通网络当生成映射，这两件事都做不到；三角 Jacobian 与分块三角 Jacobian 用受限的结构换来了这两件事，Glow 是它在图像上的实现；残差层 $\boldsymbol z+h\boldsymbol v(\boldsymbol z)$ 放开了网络结构，步长趋于零的极限就是常微分方程（ODE）。§2 正式定义这个极限对象：flow、速度场与连续归一化流（CNF），并说明它为什么自动可逆。§3 推导 NF 的 log determinant 在连续时间下怎样变成速度场的 divergence，以及直接用 likelihood 训练 CNF 的代价；§2 末尾还对照 VAE 说明可逆模型的"零重建误差"意味着什么。§4 反过来先指定密度路径、再求速度场，在 Gaussian 算例中给出绕开 likelihood 的线索；§5 汇总留给第 4 章 Flow Matching 的问题。连续性方程的完整推导见[数学附录](/notes/diffusion-theory/appendix-continuity/#sec-continuity-role)。

<a id="sec-invertible-attempts"></a>

## 1. 让生成映射可逆：从换元公式到残差层

<a id="sec-5"></a>

### 1.1. 第一次尝试：噪声与图像同维，生成映射可逆

VAE 的困难来自 $m<d$：同一张图像可以由许多 latent 生成，求它的密度就要对 latent 积分。最直接的改法是取 $m=d$，并要求生成映射 $\boldsymbol T:\mathbb R^d\to\mathbb R^d$ 是双射。这样每个输出 $\boldsymbol y$ 唯一对应一个输入 $\boldsymbol x=\boldsymbol T^{-1}(\boldsymbol y)$，积分退化为一个点；但 $\boldsymbol y$ 处的密度并不等于 $p_{\boldsymbol x}(\boldsymbol x)$，因为 $\boldsymbol T$ 会把 $\boldsymbol x$ 附近的小区域拉宽或压窄：同样多的概率质量摊到更大的体积上，密度就变低。下面用局部概率质量守恒推导换元公式（本小节中 $x,y$ 与 $\boldsymbol x,\boldsymbol y$ 表示一般的输入与输出随机变量）。

先看一维单调可微变换 $y=T(x)$，$\frac{dT(x)}{dx}\ne 0$，逆映射为 $x=T^{-1}(y)$。$x$ 附近长度为 $|dx|$ 的小区间，经 $T$ 映成 $y$ 附近长度为 $|dy|=\left|\frac{dT(x)}{dx}\right||dx|$ 的小区间。两个区间的概率质量相等，$p_y(y)|dy|=p_x(x)|dx|$；两边除以 $|dy|$，得到一维换元公式及其对数形式：

<a id="eq-53"></a>

$$
\begin{gathered}
p_y(y)=p_x(x)\left|\frac{dT(x)}{dx}\right|^{-1},\qquad x=T^{-1}(y),\\
\log p_y(y)=\log p_x(x)-\log\left|\frac{dT(x)}{dx}\right|.
\end{gathered}
$$
例如线性缩放 $T(x)=\sigma x$（$\sigma>0$）把 $x\sim\mathcal N(0,1)$ 的每个小区间拉宽 $\sigma$ 倍，密度相应缩小为 $1/\sigma$，得到方差为 $\sigma^2$ 的正态密度。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：换元公式</div>

<strong>定理。</strong> 设随机向量 $\boldsymbol x$ 在 $\mathbb R^d$ 上有密度 $p_{\boldsymbol x}$，$\boldsymbol T:\mathbb R^d\to\mathbb R^d$ 是双射，正、逆映射连续可微，Jacobian 行列式处处非零。则 $\boldsymbol y=\boldsymbol T(\boldsymbol x)$ 的密度满足

<a id="eq-34"></a>

$$
p_{\boldsymbol y}(\boldsymbol T(\boldsymbol x))=\frac{p_{\boldsymbol x}(\boldsymbol x)}{|\det\boldsymbol J_{\boldsymbol T}(\boldsymbol x)|},\qquad
\log p_{\boldsymbol y}(\boldsymbol T(\boldsymbol x))=\log p_{\boldsymbol x}(\boldsymbol x)-\log|\det\boldsymbol J_{\boldsymbol T}(\boldsymbol x)|.
$$
</div>

<a id="sec-5-1"></a>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 推广到 $d$ 维时，$\left|\frac{dT(x)}{dx}\right|$ 换成 Jacobian 矩阵行列式的绝对值。设 $\boldsymbol T:\mathbb R^d\to\mathbb R^d$ 可逆且连续可微，$\boldsymbol y=\boldsymbol T(\boldsymbol x)$。Jacobian 矩阵 $\boldsymbol J_{\boldsymbol T}(\boldsymbol x)\in\mathbb R^{d\times d}$ 的第 $(i,j)$ 个元素是 $\frac{\partial T_i(\boldsymbol x)}{\partial x_j}$，即输入第 $j$ 个坐标的微小变化对输出第 $i$ 个坐标的线性影响。对微小位移 $\boldsymbol\delta\in\mathbb R^d$，一阶 Taylor 展开给出

<a id="eq-32"></a>

$$
\boldsymbol{T}(\boldsymbol{x}+\boldsymbol{\delta})=\boldsymbol{T}(\boldsymbol{x})+\boldsymbol{J}_{\boldsymbol{T}}(\boldsymbol{x})\boldsymbol{\delta}+o(\|\boldsymbol{\delta}\|).
$$
线性变换 $\boldsymbol\delta\mapsto\boldsymbol J_{\boldsymbol T}(\boldsymbol x)\boldsymbol\delta$ 把体积缩放 $|\det\boldsymbol J_{\boldsymbol T}(\boldsymbol x)|$ 倍，所以体积微元满足

<a id="eq-33"></a>

$$
d\boldsymbol{y}=|\det \boldsymbol{J}_{\boldsymbol{T}}(\boldsymbol{x})|\,d\boldsymbol{x}.
$$
对应微元的概率质量守恒，$p_{\boldsymbol y}(\boldsymbol T(\boldsymbol x))\,d\boldsymbol y=p_{\boldsymbol x}(\boldsymbol x)\,d\boldsymbol x$；代入[体积微元关系](#eq-33)，两边约去 $d\boldsymbol x$ 再取对数即得结论。

</div>

换元公式本身没有任何近似：只要 $\boldsymbol T$ 可逆且可微，对数密度就精确等于 $\log p_{\boldsymbol x}(\boldsymbol T^{-1}(\boldsymbol y))-\log|\det\boldsymbol J_{\boldsymbol T}|$，ELBO 的间隙不复存在。代价是每算一次 likelihood 都要做两件事：反解出 $\boldsymbol T^{-1}(\boldsymbol y)$，以及求一个 $d\times d$ 矩阵的行列式；而最大似然训练恰恰要对每张训练图像算 likelihood（[§1.2](#sec-nf-training-objective)）。后面几次尝试都在回答：什么样的 $\boldsymbol T$ 能让这两件事都便宜，同时表达力足够。

<a id="sec-normalizing-flow"></a>

### 1.2. 把生成映射拆成多层：有限层 NF

一个可逆映射很难一步就把 Gaussian 噪声变成图像分布。自然的做法是把它拆成许多简单的可逆层，逐层套用换元公式。有限层 NF（如 [Glow](https://arxiv.org/abs/1807.03039v2)）选一个容易采样、密度容易求值的先验 $p_0$，抽初始向量 $\boldsymbol e\sim p_0$（$\boldsymbol e\in\mathbb R^d$），再串联 $K$ 个同维可逆变换得到样本。

<div class="note-env note-env-definition">
<div class="note-env-title">定义：有限层 Normalizing Flow</div>

<strong>定义。</strong> 设模型有 $K$ 层，每一层 $\boldsymbol T_k:\mathbb R^d\to\mathbb R^d$（$k=1,\ldots,K$）都是同维双射，且在计算密度的位置正、逆映射连续可微、Jacobian 行列式非零。初始噪声 $\boldsymbol h_0=\boldsymbol e$ 依次通过这 $K$ 层，得到中间状态 $\boldsymbol h_k$ 与输出 $\boldsymbol y$：

<a id="eq-nf-composition"></a>

$$
\begin{gathered}
\boldsymbol h_0=\boldsymbol e,\qquad \boldsymbol h_k=\boldsymbol T_k(\boldsymbol h_{k-1}),\quad k=1,\ldots,K,\\
\boldsymbol y=\boldsymbol h_K=\boldsymbol T(\boldsymbol e),\qquad
\boldsymbol T=\boldsymbol T_K\circ\cdots\circ\boldsymbol T_1,\\
\boldsymbol T^{-1}=\boldsymbol T_1^{-1}\circ\cdots\circ\boldsymbol T_K^{-1}.
\end{gathered}
$$
由先验 $p_0$ 与可逆层 $\boldsymbol T_1,\ldots,\boldsymbol T_K$ 共同定义的生成模型称为有限层 Normalizing Flow（NF）。复合从右向左作用：生成时从 $\boldsymbol T_1$ 运行到 $\boldsymbol T_K$；给定样本求逆编码时顺序相反，从 $\boldsymbol T_K^{-1}$ 运行到 $\boldsymbol T_1^{-1}$。

</div>

单层换元公式对 $K$ 层复合同样适用，只需逐层套用。第 $k$ 层 $\boldsymbol h_k=\boldsymbol T_k(\boldsymbol h_{k-1})$ 对输入的 Jacobian 记为 $\boldsymbol J_k(\boldsymbol h_{k-1})=\frac{\partial\boldsymbol T_k(\boldsymbol h_{k-1})}{\partial\boldsymbol h_{k-1}}\in\mathbb R^{d\times d}$，$\boldsymbol h_k$ 的密度记为 $p^{(k)}$（$p^{(0)}=p_0$，上标 $(k)$ 只是层索引）。对每层用[单层换元公式](#eq-34)，再把 $k=1,\ldots,K$ 的对数密度差相加，就得到输出 $\boldsymbol y=\boldsymbol h_K$ 的对数密度：

<a id="eq-nf-density"></a>

$$
\begin{aligned}
p^{(k)}(\boldsymbol h_k)\,|\det\boldsymbol J_k(\boldsymbol h_{k-1})|
&=p^{(k-1)}(\boldsymbol h_{k-1}),\\
\log p^{(k)}(\boldsymbol h_k)
&=\log p^{(k-1)}(\boldsymbol h_{k-1})-\log|\det\boldsymbol J_k(\boldsymbol h_{k-1})|,\\
\log p^{(K)}(\boldsymbol y)
&=\log p_0(\boldsymbol e)-\sum_{k=1}^K\log|\det\boldsymbol J_k(\boldsymbol h_{k-1})|,
\quad \boldsymbol e=\boldsymbol T^{-1}(\boldsymbol y).
\end{aligned}
$$
<a id="sec-nf-training-objective"></a>

有了精确的对数密度，NF 就可以像[第 2 章](/notes/diffusion-theory/02-likelihood-and-elbo/#eq-mle-objective)那样直接做最大似然。

<div class="note-env note-env-objective">
<div class="note-env-title">目标：NF 的最大似然</div>

调整所有层的参数 $\boldsymbol\theta$，让训练图像的平均对数密度尽量大。把训练图像 $\boldsymbol x^{(i)}$（$i=1,\ldots,N$）代入[多层换元公式](#eq-nf-density)中的 $\boldsymbol y$：

<a id="eq-nf-mle"></a>

$$
\begin{gathered}
\ell_N(\boldsymbol\theta)=\frac1N\sum_{i=1}^N\Bigl[\log p_0\bigl(\boldsymbol e^{(i)}\bigr)-\sum_{k=1}^K\log\bigl|\det\boldsymbol J_k\bigl(\boldsymbol h_{k-1}^{(i)}\bigr)\bigr|\Bigr],\\
\boldsymbol h_K^{(i)}=\boldsymbol x^{(i)},\qquad
\boldsymbol h_{k-1}^{(i)}=\boldsymbol T_k^{-1}\bigl(\boldsymbol h_k^{(i)}\bigr),\quad k=K,\ldots,1,\qquad
\boldsymbol e^{(i)}=\boldsymbol h_0^{(i)}.
\end{gathered}
$$
<strong>难点。</strong> 与第 2 章不同，这里没有对 latent 的积分：每张图像只对应一个噪声 $\boldsymbol e^{(i)}$，对数密度可以精确算出。代价落在每张训练图像都要做的两件事上：逐层求逆 $\boldsymbol T_k^{-1}$，从 $\boldsymbol x^{(i)}$ 反解出 $\boldsymbol e^{(i)}$；以及计算每层的 $\log|\det\boldsymbol J_k|$。§1.3 说明普通网络两件都做不到，§1.4–§1.5 用三角与分块三角结构让两者都变便宜。

</div>

<strong>训练与生成走相反的方向。</strong> 训练时手里只有数据，没有生成它的噪声，所以每一步参数更新都要对 batch 中的每张图像先反解：从 $\boldsymbol x^{(i)}$ 出发依次运行 $\boldsymbol T_K^{-1},\ldots,\boldsymbol T_1^{-1}$，得到中间状态与噪声 $\boldsymbol e^{(i)}$，再在这些中间状态上算各层的 log determinant；梯度也要穿过整个反解过程。生成时方向相反：抽 $\boldsymbol e\sim p_0$，依次运行 $\boldsymbol T_1,\ldots,\boldsymbol T_K$，既不求逆，也不算行列式。所以求逆与行列式是训练的代价，正向计算是生成的代价。这对每一层提出了明确的要求：

<a id="sec-nf-layer-requirements"></a>
要用[多层换元公式](#eq-nf-density)精确计算 likelihood，NF 的每一层 $\boldsymbol T_k$ 都必须是同维双射，正、逆映射连续可微，Jacobian 行列式非零。训练时每一步、每张图像都要计算逆映射 $\boldsymbol T_k^{-1}$ 和 $\log|\det\boldsymbol J_k|$，生成时要计算正向 $\boldsymbol T_k$；处理高维图像时三者都必须便宜，所以网络层的结构必须专门设计。

### 1.3. 第二次尝试：直接拿普通网络当生成映射

<a id="sec-why-not-any-network"></a>

换元公式看上去对任何可逆映射都适用。最自然的尝试是：直接拿一个普通的图像网络（例如 U-Net）当生成映射 $\boldsymbol T$，训练时对每张训练图像计算[多层换元公式](#eq-nf-density)。逐项检查这个公式需要什么，会发现两处卡住。

<strong>第一处：反解噪声。</strong> 训练图像没有对应的噪声，公式要求先算 $\boldsymbol e=\boldsymbol T^{-1}(\boldsymbol y)$。普通网络一般不可逆：ReLU 把负值全部压成零，下采样层降低维数，不同输入可以得到同一个输出，这时输出密度根本没有定义。即便网络碰巧可逆，逆映射也没有闭式，每张训练图像都要迭代求解一个 $d$ 维非线性方程组（例如 Newton 法，每一步又要用到 Jacobian）。

<strong>第二处：行列式。</strong> 公式中的 $\log|\det\boldsymbol J|$ 需要完整的 $d\times d$ Jacobian。用自动微分构造它需要 $d$ 次反向传播，再做 LU 分解求行列式约需 $\tfrac23d^3$ 次浮点运算。对 $64\times64$ 的 RGB 图像，$d=12288$：

| 量 | 数值 |
|---|---|
| Jacobian 元素个数 $d^2$ | $\approx1.5\times10^8$，float32 约 600 MB / 样本 |
| 构造 Jacobian 的反向传播次数 | $d=12288$ / 样本 |
| LU 分解运算量 $\tfrac23d^3$ | $\approx1.2\times10^{12}$ / 样本 / 层 |

而这样一个网络的一次前向传播通常只需 $10^{9}\sim10^{10}$ 次运算：仅行列式一项就贵了两到三个数量级，并且每一步训练都要对整个 batch 重复。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：NF 每层要满足的条件，普通网络为何做不到</div>

精确计算 likelihood 要求每一层都是同维双射，并且逆映射与 $\log|\det\boldsymbol J|$ 都便宜。普通网络当生成映射，换元公式的两项计算都做不到：逆映射一般不存在，即便存在也没有闭式；$\log|\det\boldsymbol J|$ 需要稠密 Jacobian 与 $O(d^3)$ 的分解，比一次前向贵两到三个数量级。两处都卡在网络结构不受限上。

</div>

下一次尝试先限制结构，换取可逆性与好算的行列式。

<a id="sec-coupling-layers"></a>

### 1.4. 第三次尝试：三角 Jacobian 与分块三角 Jacobian

<strong>三角 Jacobian。</strong> 行列式贵是因为 Jacobian 稠密。若规定输出的第 $i$ 个坐标只依赖输入的前 $i$ 个坐标，Jacobian 就成了下三角矩阵。最常用的形式是逐坐标的仿射变换：对 $i=1,\ldots,d$，用网络从前面的坐标 $(x_1,\ldots,x_{i-1})$ 输出平移 $\mu_i(x_1,\ldots,x_{i-1})$ 与对数缩放 $\alpha_i(x_1,\ldots,x_{i-1})$（$i=1$ 时为常数），再作用到第 $i$ 个坐标上。本小节中 $\boldsymbol x,\boldsymbol y\in\mathbb R^d$ 表示某一层的输入与输出，即 §1.2 中的 $\boldsymbol h_{k-1},\boldsymbol h_k$；$\mu_i,\alpha_i$ 是网络输出的平移与对数缩放：

<a id="eq-nf-autoregressive"></a>

$$
\begin{gathered}
y_i = \mu_i(x_1,\ldots,x_{i-1}) + e^{\alpha_i(x_1,\ldots,x_{i-1})} x_i,\qquad i=1,\ldots,d,\\[8pt]
\boldsymbol J = \frac{\partial\boldsymbol y}{\partial\boldsymbol x} =
\begin{array}{rcl}
& \begin{matrix} \hspace{0.5em}x_1\hspace{1.2em} & \hspace{1.2em}x_2\hspace{1.2em} & \hspace{1.2em}x_3\hspace{1.2em} & \cdots & \hspace{0.8em}x_d\hspace{0.5em} \end{matrix} & \\[4pt]
\begin{matrix} y_1 \\[11pt] y_2 \\[11pt] y_3 \\[11pt] \vdots \\[11pt] y_d \end{matrix} &
\begin{pmatrix}
e^{\alpha_1} & 0 & 0 & \cdots & 0 \\[5pt]
\dfrac{\partial y_2}{\partial x_1} & e^{\alpha_2} & 0 & \cdots & 0 \\[5pt]
\dfrac{\partial y_3}{\partial x_1} & \dfrac{\partial y_3}{\partial x_2} & e^{\alpha_3} & \cdots & 0 \\[5pt]
\vdots & \vdots & \vdots & \ddots & \vdots \\[5pt]
\dfrac{\partial y_d}{\partial x_1} & \dfrac{\partial y_d}{\partial x_2} & \dfrac{\partial y_d}{\partial x_3} & \cdots & e^{\alpha_d}
\end{pmatrix} &
\begin{array}{l}
\longleftarrow y_1 = \mu_1 + e^{\alpha_1} x_1 \\[6pt]
\longleftarrow y_2 = \mu_2(x_1) + e^{\alpha_2(x_1)} x_2 \\[6pt]
\longleftarrow y_3 = \mu_3(x_1,x_2) + e^{\alpha_3(x_1,x_2)} x_3 \\[6pt]
\quad\vdots \\[6pt]
\longleftarrow y_d = \mu_d(x_{<d}) + e^{\alpha_d(x_{<d})} x_d
\end{array}
\end{array},\\[10pt]
\log |\det \boldsymbol J| = \sum_{i=1}^d \alpha_i.
\end{gathered}
$$
大矩阵上方横标为输入自变量坐标 $x_1,\ldots,x_d$，左侧竖标为输出因变量坐标 $y_1,\ldots,y_d$，右侧直观标出每一行对应的原标量方程。由右侧方程可清楚看出每项的由来：对角线以上全为零，因为因变量 $y_i$ 仅由前 $i$ 个输入 $(x_1,\ldots,x_i)$ 决定，不包含后续坐标 $x_{i+1},\ldots,x_d$；主对角线是对自身求导，由于 $\mu_i$ 与 $\alpha_i$ 仅依赖前 $i-1$ 个坐标，对 $x_i$ 求导时视作常数，直接求导即得对角元 $\frac{\partial y_i}{\partial x_i}=e^{\alpha_i}$。对角线下方虽然包含网络对前序坐标的复杂链式导数，但三角矩阵的行列式只等于对角元之积，非对角项根本不需要计算，计算量因而从 $O(d^3)$ 降到 $O(d)$。

<strong>为什么逐坐标变换取 $\mu_i+e^{\alpha_i}x_i$。</strong> 固定前序坐标 $x_{<i}$ 后，$\mu_i,\alpha_i$ 是常数，$y_i$ 是 $x_i$ 的一元函数。这一层要可逆，这个一元函数必须是双射；行列式要好算，它的导数必须能直接读出。满足这两点的最简单函数是仿射函数 $y_i=b+a\,x_i$，它可逆当且仅当 $a\neq0$。若让网络直接输出 $a$，网络输出可能取到零，可逆性就要靠额外约束来维持。我们把缩放写成 $a=e^{\alpha_i}$，由此得到三点：对网络的任意输出 $\alpha_i\in\mathbb R$ 都有 $e^{\alpha_i}>0$，每层自动可逆，不需要对网络加任何约束；$\log|\partial y_i/\partial x_i|=\alpha_i$，对角元的对数就是网络输出本身，$\log|\det\boldsymbol J|=\sum_i\alpha_i$ 无需再取对数；逆映射有闭式 $x_i=(y_i-\mu_i)e^{-\alpha_i}$。$\mu_i$ 决定位置，$e^{\alpha_i}$ 决定尺度：若 $x_i\sim\mathcal N(0,1)$，则给定前序坐标时 $y_i\sim\mathcal N(\mu_i,e^{2\alpha_i})$，下文的 MAF 正是利用这一点。仿射并不是唯一选择，任何关于 $x_i$ 严格单调的一元函数（如单调样条）都满足可逆要求。<span style="color: #B52B2B;">逐坐标变换本身保持极简，表达能力来自条件网络 $\mu_i,\alpha_i$ 对前序坐标的任意依赖，以及多层堆叠。</span>

上式中 $\mu_i,\alpha_i$ 的条件变量取的是这一层的输入 $x_{<i}$（记 $x_{<i}=(x_1,\ldots,x_{i-1})$）。三角结构的另一种做法是取输出 $y_{<i}$ 作条件。两种做法都是"逐坐标仿射、条件只看前面的坐标"，差别只在条件变量 $\boldsymbol c$ 取输入还是输出。以 $d=3$ 为例，逐式写出：

<a id="eq-nf-ar-two-conditions"></a>

$$
\begin{aligned}
&\text{条件取输入 }(\boldsymbol c=\boldsymbol x):&
y_1&=\mu_1+e^{\alpha_1}x_1,&
y_2&=\mu_2(x_1)+e^{\alpha_2(x_1)}x_2,&
y_3&=\mu_3(x_1,x_2)+e^{\alpha_3(x_1,x_2)}x_3,\\[4pt]
&\text{条件取输出 }(\boldsymbol c=\boldsymbol y):&
y_1&=\mu_1+e^{\alpha_1}x_1,&
y_2&=\mu_2(y_1)+e^{\alpha_2(y_1)}x_2,&
y_3&=\mu_3(y_1,y_2)+e^{\alpha_3(y_1,y_2)}x_3.
\end{aligned}
$$
取输出时 Jacobian 仍是下三角：$y_{<i}$ 只依赖 $x_{<i}$，所以 $y_i$ 只依赖 $x_1,\ldots,x_i$，且对 $x_i$ 求导时 $\mu_i,\alpha_i$ 视作常数，对角元仍是 $e^{\alpha_i}$，$\log|\det\boldsymbol J|=\sum_i\alpha_i$ 不变。两种做法的区别在计算顺序：

| 条件变量 | 由 $\boldsymbol x$ 算 $\boldsymbol y$（生成方向，采样时用） | 由 $\boldsymbol y$ 反解 $\boldsymbol x$（求逆方向，训练时用） |
|---|---|---|
| 输出 $y_{<i}$ | $d$ 步串行：算 $y_i$ 要先有 $y_{<i}$ | 一次并行：$\boldsymbol y$ 全部已知，$x_i=(y_i-\mu_i(y_{<i}))e^{-\alpha_i(y_{<i})}$ 对所有 $i$ 同时算 |
| 输入 $x_{<i}$ | 一次并行：$\boldsymbol x$ 全部已知，所有 $y_i$ 同时算 | $d$ 步串行：解 $x_i$ 要先有 $x_{<i}$ |

现在说名字。条件取输出的做法叫 <strong>MAF</strong>（Masked Autoregressive Flow，[Papamakarios 等](https://arxiv.org/abs/1705.07057)）。名字的来由是：把 $\boldsymbol y$ 的联合密度按链式法则拆成条件密度的乘积，每个条件取 Gaussian，均值 $\mu_i(y_{<i})$、标准差 $e^{\alpha_i(y_{<i})}$，这就是自回归模型；用 $x_i=(y_i-\mu_i)e^{-\alpha_i}$ 把每个坐标标准化，$x_i$ 就是服从 $\mathcal N(0,1)$ 的噪声，MAF 只是把这个自回归模型改写成一个 flow。代入 $K=1$ 的[多层换元公式](#eq-nf-density)，对数似然为

<a id="eq-maf-loglik"></a>

$$
\log p(\boldsymbol y)=\sum_{i=1}^d\Bigl[\log\mathcal N\bigl(x_i;0,1\bigr)-\alpha_i(y_{<i})\Bigr],\qquad
x_i=\bigl(y_i-\mu_i(y_{<i})\bigr)e^{-\alpha_i(y_{<i})}.
$$
训练时我们对每张数据图像 $\boldsymbol y$ 最小化负对数似然。代入 $\log\mathcal N(x_i;0,1)=-\tfrac12x_i^2-\tfrac12\log(2\pi)$，单个数据点的负对数似然为

<a id="eq-maf-nll"></a>

$$
-\log p(\boldsymbol y)=\sum_{i=1}^d\Bigl[\tfrac12x_i^2+\alpha_i(y_{<i})\Bigr]+\frac d2\log(2\pi),\qquad
x_i=\bigl(y_i-\mu_i(y_{<i})\bigr)e^{-\alpha_i(y_{<i})},
$$
其中 $\mu_i,\alpha_i$ 依赖网络参数 $\boldsymbol\theta$。Jacobian 的非对角元 $\partial y_i/\partial x_j$ 在上式中完全不出现：$\log|\det\boldsymbol J|$ 已化简为网络输出 $\alpha_i$ 之和。这里的 $\boldsymbol J$ 是输出对输入坐标的导数，是换元公式中的一个量；训练时不需要对它求导，只需对网络输出 $\mu_i,\alpha_i$ 求偏导，再用通常的反向传播传到 $\boldsymbol\theta$。由 $\partial x_i/\partial\mu_i=-e^{-\alpha_i}$、$\partial x_i/\partial\alpha_i=-x_i$，

<a id="eq-maf-grad"></a>

$$
\frac{\partial(-\log p(\boldsymbol y))}{\partial\mu_i}=-x_i\,e^{-\alpha_i},\qquad
\frac{\partial(-\log p(\boldsymbol y))}{\partial\alpha_i}=1-x_i^2.
$$
上面是单个数据点的损失与梯度。训练目标是数据分布下的平均 $\mathbb E_{\boldsymbol y\sim p_{\mathrm{data}}}[-\log p(\boldsymbol y)]$（$N\to\infty$ 时 $-\ell_N$ 由大数定律趋于它），我们来看它的最小点满足什么条件。设网络足够灵活，$\mu_i(y_{<i}),\alpha_i(y_{<i})$ 可以是 $y_{<i}$ 的任意函数。$p_{\mathrm{data}}$ 的边缘密度与条件密度仍记为 $p_{\mathrm{data}}$，按坐标拆开：

<a id="eq-maf-risk-split"></a>

$$
\mathbb E_{\boldsymbol y\sim p_{\mathrm{data}}}\bigl[-\log p(\boldsymbol y)\bigr]
=\sum_{i=1}^d\mathbb E_{y_{<i}\sim p_{\mathrm{data}}}\Bigl[\,\mathbb E_{y_i\sim p_{\mathrm{data}}(\cdot\mid y_{<i})}\bigl[\tfrac12x_i^2+\alpha_i(y_{<i})\bigr]\Bigr]+\frac d2\log(2\pi).
$$
外层对 $y_{<i}$ 取平均；在每个固定的 $y_{<i}$ 处，内层期望只含 $\mu_i,\alpha_i$ 两个数，可以各自独立地选取。因此最小点处，对每个 $y_{<i}$，内层条件期望对 $\mu_i,\alpha_i$ 的偏导都为零。求导与期望交换，代入上面的梯度，得

<a id="eq-maf-stationary"></a>

$$
\mathbb E_{y_i\sim p_{\mathrm{data}}(\cdot\mid y_{<i})}\bigl[-x_i\,e^{-\alpha_i}\bigr]=0,\qquad
\mathbb E_{y_i\sim p_{\mathrm{data}}(\cdot\mid y_{<i})}\bigl[1-x_i^2\bigr]=0.
$$
$e^{-\alpha_i}$ 给定 $y_{<i}$ 时是非零常数，可从第一式的期望中提出。代入 $x_i=(y_i-\mu_i)e^{-\alpha_i}$ 解出：

<a id="eq-maf-optimum"></a>

$$
\begin{gathered}
\mathbb E_{y_i\sim p_{\mathrm{data}}(\cdot\mid y_{<i})}[x_i]=0,\qquad \mathbb E_{y_i\sim p_{\mathrm{data}}(\cdot\mid y_{<i})}[x_i^2]=1\\[6pt]
\Longleftrightarrow\quad
\mu_i(y_{<i})=\mathbb E_{y_i\sim p_{\mathrm{data}}(\cdot\mid y_{<i})}[y_i],\qquad
e^{2\alpha_i(y_{<i})}=\mathbb E_{y_i\sim p_{\mathrm{data}}(\cdot\mid y_{<i})}\bigl[(y_i-\mu_i)^2\bigr].
\end{gathered}
$$
<span style="color: #B52B2B;">最大似然训练就是让 $\mu_i$ 取条件均值、$e^{2\alpha_i}$ 取条件方差，也就是对每个 $y_{<i}$ 拟合一个 Gaussian，使由数据反解出的噪声 $x_i$ 逐坐标均值为 0、方差为 1，尽量像标准 Gaussian。</span>

条件取输入的做法叫 <strong>IAF</strong>（Inverse Autoregressive Flow，[Kingma 等](https://arxiv.org/abs/1606.04934)）：它的逆向是自回归的（解 $x_i$ 要等 $x_{<i}$），故名。原论文把它用作 VAE 的后验：先抽噪声 $\boldsymbol x$，一次并行得到样本 $\boldsymbol y$，而且对自己抽出的样本算密度时 $\boldsymbol x$ 已知，不需要求逆。

本书里噪声在输入一侧、数据在输出一侧。训练要对每张数据图像算 likelihood，即由数据 $\boldsymbol y$ 反解噪声 $\boldsymbol x$；生成则由噪声算数据。所以 MAF 训练快、采样慢，IAF 采样快、对外部数据算 likelihood 慢。慢的那一侧都是 $d$ 次串行网络调用，又回到了[自回归模型](/notes/diffusion-theory/01-generative-objects/#sec-model-families)的串行瓶颈。

<strong>分块三角 Jacobian。</strong> 串行来自"每个坐标都以前面所有坐标为条件"。折中的办法是不把 $d$ 个坐标逐个排成三角，而是只分成两块：把坐标分成两半 $\boldsymbol x=(\boldsymbol x_A,\boldsymbol x_B)$，$\boldsymbol x_A,\boldsymbol x_B\in\mathbb R^{d/2}$，前一块原样保留，后一块只做以前一块为条件的逐元素仿射变换。平移与对数缩放由普通网络 $\boldsymbol\mu,\boldsymbol\alpha:\mathbb R^{d/2}\to\mathbb R^{d/2}$ 输出：

<a id="eq-nf-coupling"></a>

$$
\begin{gathered}
\boldsymbol y_A=\boldsymbol x_A,\qquad
\boldsymbol y_B=\boldsymbol\mu(\boldsymbol x_A)+e^{\boldsymbol\alpha(\boldsymbol x_A)}\odot\boldsymbol x_B,\\[8pt]
\boldsymbol J=\frac{\partial\boldsymbol y}{\partial\boldsymbol x}=
\begin{array}{rcl}
& \begin{matrix} \hspace{1.6em}\boldsymbol x_A\hspace{3.2em} & \boldsymbol x_B\hspace{1.4em} \end{matrix} & \\[4pt]
\begin{matrix} \boldsymbol y_A \\[10pt] \vphantom{\dfrac{\partial\boldsymbol y_B}{\partial\boldsymbol x_A}}\boldsymbol y_B \end{matrix} &
\begin{pmatrix}
\boldsymbol I_{d/2} & \boldsymbol 0 \\[10pt]
\dfrac{\partial\boldsymbol y_B}{\partial\boldsymbol x_A} & \operatorname{diag}\bigl(e^{\boldsymbol\alpha(\boldsymbol x_A)}\bigr)
\end{pmatrix} &
\begin{array}{l}
\longleftarrow \boldsymbol y_A=\boldsymbol x_A \\[10pt]
\longleftarrow \boldsymbol y_B=\boldsymbol\mu(\boldsymbol x_A)+e^{\boldsymbol\alpha(\boldsymbol x_A)}\odot\boldsymbol x_B\vphantom{\dfrac{\partial\boldsymbol y_B}{\partial\boldsymbol x_A}}
\end{array}
\end{array}\\[10pt]
=\begin{array}{rcl}
& \begin{array}{c} \hspace{0.2em}x_{A,1}\hspace{1.2em}\cdots\hspace{1.1em}x_{A,d/2}\hspace{1.5em}x_{B,1}\hspace{1.2em}\cdots\hspace{1.1em}x_{B,d/2}\hspace{0.1em} \end{array} & \\[2pt]
\begin{array}{c} y_{A,1}\vphantom{\dfrac{\partial y_{B,1}}{\partial x_{A,1}}} \\ \vdots\vphantom{\dfrac{\partial y_{B,1}}{\partial x_{A,1}}} \\ y_{A,d/2}\vphantom{\dfrac{\partial y_{B,1}}{\partial x_{A,1}}} \\ y_{B,1}\vphantom{\dfrac{\partial y_{B,1}}{\partial x_{A,1}}} \\ \vdots\vphantom{\dfrac{\partial y_{B,1}}{\partial x_{A,1}}} \\ y_{B,d/2}\vphantom{\dfrac{\partial y_{B,1}}{\partial x_{A,1}}} \end{array} &
\left(\begin{array}{ccc|ccc}
1 & \cdots & 0 & 0 & \cdots & 0\vphantom{\dfrac{\partial y_{B,1}}{\partial x_{A,1}}} \\
\vdots & \ddots & \vdots & \vdots & \ddots & \vdots\vphantom{\dfrac{\partial y_{B,1}}{\partial x_{A,1}}} \\
0 & \cdots & 1 & 0 & \cdots & 0\vphantom{\dfrac{\partial y_{B,1}}{\partial x_{A,1}}} \\ \hline
\dfrac{\partial y_{B,1}}{\partial x_{A,1}} & \cdots & \dfrac{\partial y_{B,1}}{\partial x_{A,d/2}} & e^{\alpha_1} & \cdots & 0\vphantom{\dfrac{\partial y_{B,1}}{\partial x_{A,1}}} \\
\vdots & \ddots & \vdots & \vdots & \ddots & \vdots\vphantom{\dfrac{\partial y_{B,1}}{\partial x_{A,1}}} \\
\dfrac{\partial y_{B,d/2}}{\partial x_{A,1}} & \cdots & \dfrac{\partial y_{B,d/2}}{\partial x_{A,d/2}} & 0 & \cdots & e^{\alpha_{d/2}}\vphantom{\dfrac{\partial y_{B,1}}{\partial x_{A,1}}}
\end{array}\right) &
\begin{array}{l}
\longleftarrow y_{A,1}=x_{A,1}\vphantom{\dfrac{\partial y_{B,1}}{\partial x_{A,1}}} \\
\quad\vdots\vphantom{\dfrac{\partial y_{B,1}}{\partial x_{A,1}}} \\
\longleftarrow y_{A,d/2}=x_{A,d/2}\vphantom{\dfrac{\partial y_{B,1}}{\partial x_{A,1}}} \\
\longleftarrow y_{B,1}=\mu_1+e^{\alpha_1}x_{B,1}\vphantom{\dfrac{\partial y_{B,1}}{\partial x_{A,1}}} \\
\quad\vdots\vphantom{\dfrac{\partial y_{B,1}}{\partial x_{A,1}}} \\
\longleftarrow y_{B,d/2}=\mu_{d/2}+e^{\alpha_{d/2}}x_{B,d/2}\vphantom{\dfrac{\partial y_{B,1}}{\partial x_{A,1}}}
\end{array}
\end{array},\\[10pt]
\log|\det\boldsymbol J|=\sum_{j=1}^{d/2}\alpha_j(\boldsymbol x_A).
\end{gathered}
$$
其中 $\odot$ 是逐元素乘法，$e^{\boldsymbol\alpha(\boldsymbol x_A)}$ 逐元素取指数。第二个等号把分块矩阵按坐标展开：$x_{A,i},x_{B,j},y_{A,i},y_{B,j}$ 是各块的第 $i$、$j$ 个坐标，$\mu_j,\alpha_j$ 是 $\boldsymbol\mu(\boldsymbol x_A),\boldsymbol\alpha(\boldsymbol x_A)$ 的第 $j$ 个分量（省略了自变量 $\boldsymbol x_A$），竖线与横线标出四个块的分界。大矩阵上方横标为输入的两块 $\boldsymbol x_A,\boldsymbol x_B$，左侧竖标为输出的两块 $\boldsymbol y_A,\boldsymbol y_B$，右侧标出每一块行对应的方程，每块都是 $\tfrac d2\times\tfrac d2$ 的矩阵。由右侧方程可看出每块的由来：右上块为零，因为 $\boldsymbol y_A=\boldsymbol x_A$ 不包含 $\boldsymbol x_B$；左上块是单位阵，因为 $\boldsymbol y_A$ 就是 $\boldsymbol x_A$ 本身；右下块是对角阵，因为 $\boldsymbol\mu$ 与 $\boldsymbol\alpha$ 只依赖 $\boldsymbol x_A$，对 $\boldsymbol x_B$ 求导时视作常数，而 $\boldsymbol y_B$ 的第 $j$ 个分量只缩放 $\boldsymbol x_B$ 的第 $j$ 个分量，对角元为 $e^{\alpha_j(\boldsymbol x_A)}$。左下块包含网络 $\boldsymbol\mu,\boldsymbol\alpha$ 对 $\boldsymbol x_A$ 的导数，是稠密矩阵，但分块下三角矩阵的行列式只等于对角块行列式之积，左下块根本不需要计算。这正是三角 Jacobian 的结构，只是把 $d$ 个 $1\times1$ 的对角元换成了两个对角块。

<a id="fig-coupling-layer"></a>

![仿射耦合层：$\boldsymbol x_A$ 原样输出，同时作为任意网络 $\boldsymbol\alpha,\boldsymbol\mu$ 的输入；$\boldsymbol x_B$ 只做逐元素缩放与平移。求逆时在 $\boldsymbol y_A$ 上重新运行同一对网络即可。](/notes-assets/diff_theory/figures/redraw/coupling_layer.png)

求逆时 $\boldsymbol x_A=\boldsymbol y_A$ 直接可得，再用同一对网络算出 $\boldsymbol\mu(\boldsymbol y_A),\boldsymbol\alpha(\boldsymbol y_A)$，一步解出后一块：

<a id="eq-nf-coupling-inverse"></a>

$$
\boldsymbol x_A=\boldsymbol y_A,\qquad
\boldsymbol x_B=\bigl(\boldsymbol y_B-\boldsymbol\mu(\boldsymbol y_A)\bigr)\odot e^{-\boldsymbol\alpha(\boldsymbol y_A)}.
$$
与三角 Jacobian 对照：逐坐标的三角结构里，第 $i$ 个坐标要等前 $i-1$ 个坐标，某个方向必须串行 $d$ 步；分块三角结构只有两块，第一块不变换，第二块的条件 $\boldsymbol x_A=\boldsymbol y_A$ 在两个方向上都已知，所以正向和求逆都只需一次网络前向。文献中把这种层称为仿射耦合层（affine coupling layer）；本书称其为分块三角结构，以免与第 8 章端点配对的"耦合"（coupling）混淆。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：分块三角 Jacobian 用结构保证可逆与好算的行列式</div>

分块三角结构把"可逆"与"行列式好算"都交给结构保证，网络 $\boldsymbol\mu,\boldsymbol\alpha$ 本身仍可以是任意不可逆的网络。

</div>

代价是每层只变换一半坐标，需要堆很多层并在层间打乱坐标顺序。另一个负担来自目标分布本身：可逆映射要表示分得很开的多个 mode，就需要极端的局部拉伸。用一维情形算一下。设 $T$ 是把标准正态 $p_0$ 送到 $p_{\mathrm{data}}$ 的单调递增映射，[一维换元公式](#eq-53)给出它的导数：

<a id="eq-flow-quantile-map"></a>

$$
p_{\mathrm{data}}(T(e))\frac{dT(e)}{de}=p_0(e),\qquad \frac{dT(e)}{de}=\frac{p_0(e)}{p_{\mathrm{data}}(T(e))}.
$$
mode 中心 $p_{\mathrm{data}}$ 大，$dT/de$ 小（区间被压缩）；mode 之间的谷底 $p_{\mathrm{data}}$ 小，$dT/de$ 大（区间被拉伸）。取对称的双 Gaussian 混合 $p_{\mathrm{data}}(x)=\tfrac12\mathcal N(x;-\mu,\sigma^2)+\tfrac12\mathcal N(x;\mu,\sigma^2)$，由对称性 $T(0)=0$，谷底处的拉伸倍数为

<a id="eq-flow-quantile-stretch"></a>

$$
\frac{dT}{de}(0)
=\frac{p_0(0)}{p_{\mathrm{data}}(0)}
=\frac{(2\pi)^{-1/2}}{(2\pi\sigma^2)^{-1/2}\exp(-\mu^2/(2\sigma^2))}
=\sigma\exp\Bigl(\frac{\mu^2}{2\sigma^2}\Bigr).
$$
取 $\mu=3,\ \sigma=0.5$，谷底处的拉伸倍数约为 $0.5\,e^{18}\approx3.3\times10^7$；而在 mode 中心 $x=\mu$ 附近（对应 $e\approx0.67$），$dT/de\approx p_0(0.67)/p_{\mathrm{data}}(3)\approx0.32/0.40\approx0.8$。<span style="color: #B52B2B;">同一个光滑映射的局部拉伸倍数，要在不到一个单位的输入区间内变化七个数量级；对数拉伸 $\mu^2/(2\sigma^2)$ 还随 mode 间距的平方增长。</span>有限深度的网络很难精确表示这样的映射，训练出的 NF 常在 mode 之间留下一条不该有的"概率桥"。§1.6 之后的连续时间模型可以把这次拉伸分摊到整个时间区间，但只要生成映射是确定性双射，总拉伸量本身省不掉。

<a id="fig-quantile-stretch"></a>

![把标准正态送到双峰分布（$\mu=3,\ \sigma=0.5$）的单调映射。(a) 映射 $T$ 在 $e=0$ 附近几乎竖直；(b) 局部拉伸倍数 $dT/de$ 从 mode 中心的约 $0.8$ 升到谷底的约 $3.3\times10^7$。](/notes-assets/diff_theory/figures/redraw/quantile_stretch.png)

[§1.5](#sec-glow-example) 看 Glow 怎样在图像上实现分块三角结构。

<a id="sec-glow-example"></a>

### 1.5. Glow：有限层 NF 怎样满足可逆与密度计算要求

§1.4 用分块三角 Jacobian 说明了怎样同时保证可逆与行列式好算。本节看 [Glow](https://arxiv.org/abs/1807.03039v2) 怎样把它扩展到多通道图像：每一步 flow 由 ActNorm、可逆 $1\times1$ 卷积和仿射耦合层组成，三者的逆映射都有闭式，行列式的计算量都远小于稠密 Jacobian 的 $O(d^3)$。

<a id="sec-glow-architecture"></a>

[Glow 结构图](#fig-glow-architecture)左侧是单步 flow（step of flow），依次由 ActNorm、可逆 $1\times 1$ 卷积（invertible $1\times 1$ convolution）和仿射耦合层（affine coupling layer）组成；右侧把多个 step 与空间重排（squeeze）、通道分流（split）组合成多尺度结构。原图按从图像编码到 latent 的方向绘制，而本书的 $\boldsymbol T$ 是从噪声生成图像，所以生成时按相反顺序执行各组件的逆变换（图中 $K$ 是每个尺度内 step 的重复次数，$L$ 是尺度个数）。

<a id="fig-glow-architecture"></a>

![Glow 的单步可逆变换与多尺度结构。 [ref](https://arxiv.org/pdf/1807.03039v2)](/notes-assets/diff_theory/figures/papers/glow-fig2.png)

设当前特征张量的高、宽、通道数为 $H,W,C$，位置 $(i,j)$ 处的通道向量记为 $\boldsymbol h_{ij}\in\mathbb R^C$，展平后总维数 $d=HWC$。下面逐个写出三个组件的正向、逆向与 log determinant（Jacobian 均指固定层参数、对输入特征求导）。

<strong>ActNorm</strong> 对每个通道施加可学习的缩放 $\boldsymbol a\in\mathbb R^C$（各分量 $a_\ell\ne 0$）与平移 $\boldsymbol b\in\mathbb R^C$，所有 $HW$ 个位置共享这组参数。正向、逆向以及整张特征图上 $HWC\times HWC$ 的 Jacobian $\boldsymbol J_{\mathrm{act}}$ 的 log determinant 为

<a id="eq-glow-actnorm"></a>

$$
\begin{gathered}
\boldsymbol y_{ij}=\boldsymbol a\odot\boldsymbol h_{ij}+\boldsymbol b,\qquad
\boldsymbol h_{ij}=(\boldsymbol y_{ij}-\boldsymbol b)\oslash\boldsymbol a,\\
\log|\det\boldsymbol J_{\mathrm{act}}|=HW\sum_{\ell=1}^{C}\log|a_\ell|.
\end{gathered}
$$
其中 $\odot,\oslash$ 是逐通道的乘、除。Jacobian 是对角阵，每个 $a_\ell$ 在 $HW$ 个位置上各出现一次，所以 log determinant 是 $HW$ 乘以各通道对数缩放之和（实现时通常直接参数化 $\alpha_\ell=\log|a_\ell|$）。ActNorm 用第一个 batch 的统计量初始化 $(\boldsymbol a,\boldsymbol b)$，使初始激活在各通道上均值为 $0$、标准差为 $1$；此后 $(\boldsymbol a,\boldsymbol b)$ 就是不依赖当前 batch 的普通参数，所以对单个样本的映射严格可逆。

<strong>可逆 $1\times 1$ 卷积</strong>用一个满秩矩阵 $\boldsymbol W\in\mathbb R^{C\times C}$（$\det\boldsymbol W\ne 0$）在每个位置混合 $C$ 个通道，取代固定的通道置换。所有位置共享同一个 $\boldsymbol W$，所以整张特征图的 Jacobian $\boldsymbol J_{\mathrm{conv}}$ 是由 $HW$ 个对角块 $\boldsymbol W$ 组成的分块对角阵：

<a id="eq-glow-invertible-convolution"></a>

$$
\begin{gathered}
\boldsymbol y_{ij}=\boldsymbol W\boldsymbol h_{ij},\qquad
\boldsymbol h_{ij}=\boldsymbol W^{-1}\boldsymbol y_{ij},\\
\log|\det\boldsymbol J_{\mathrm{conv}}|
=\log|\det\boldsymbol W|^{HW}=HW\log|\det\boldsymbol W|.
\end{gathered}
$$
行列式的规模从 $HWC\times HWC$ 降到了 $C\times C$。为了再把计算 $\log|\det\boldsymbol W|$ 的代价从 $O(C^3)$ 降到 $O(C)$，Glow 采用 LU 参数化 $\boldsymbol W=\boldsymbol P\boldsymbol L(\boldsymbol U+\operatorname{diag}(\boldsymbol\rho))$：$\boldsymbol P\in\mathbb R^{C\times C}$ 是初始化后固定的置换矩阵，$\boldsymbol L\in\mathbb R^{C\times C}$ 是对角元全为 $1$ 的下三角阵，$\boldsymbol U\in\mathbb R^{C\times C}$ 是对角元全为 $0$ 的上三角阵，$\boldsymbol\rho\in\mathbb R^C$ 的各分量 $\rho_\ell\ne 0$。三角阵的行列式是对角元之积，且 $\det\boldsymbol P=\pm 1$，所以

<a id="eq-glow-lu-logdet"></a>

$$
|\det\boldsymbol W|=\prod_{\ell=1}^{C}|\rho_\ell|,\qquad
\log|\det\boldsymbol J_{\mathrm{conv}}|=HW\sum_{\ell=1}^{C}\log|\rho_\ell|.
$$
实现时固定符号 $\eta_\ell=\operatorname{sgn}(\rho_\ell)\in\{-1,1\}$，训练实数参数 $\gamma_\ell=\log|\rho_\ell|$，令 $\rho_\ell=\eta_\ell\exp(\gamma_\ell)$。这样 $\boldsymbol W$ 在训练中始终可逆，且 $\log|\det\boldsymbol J_{\mathrm{conv}}|=HW\sum_{\ell=1}^C\gamma_\ell$。

<strong>仿射耦合层</strong>即 §1.4 的分块三角结构：沿通道把 $\boldsymbol h_{ij}\in\mathbb R^C$ 对半拆开，完全按[分块三角公式](#eq-nf-coupling)保持前一半不变，用卷积子网络从前一半预测后一半的逐元素缩放与平移；log determinant 是所有被缩放坐标的对数尺度之和。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：Glow 的每个组件都可逆且行列式便宜</div>

Glow 的每个组件都有显式的逆映射和便宜的 log determinant；把它们串起来，同一组参数既能从噪声生成图像，也能把图像编码回 latent、算出精确的对数似然。

</div>

[Glow 结构图](#fig-glow-architecture)右侧的多尺度操作只重排坐标。$H,W$ 为偶数时，<strong>squeeze</strong> 把每个 $2\times 2\times C$ 的邻域重排成 $1\times 1\times 4C$ 的通道向量，形状从 $H\times W\times C$ 变为 $(H/2)\times(W/2)\times 4C$；<strong>split</strong> 在每个尺度末尾把一半通道直接作为 latent 输出，只让另一半进入下一尺度。两者都不改变总维数 $HWC$；生成时把各尺度的 latent 按逆序拼接并逐步求逆，就还原出完整尺寸的图像（生成结果见[样本图](#fig-glow-samples)）。

<a id="fig-glow-samples"></a>

![Glow 从 latent 生成的人脸样本。 [ref](https://arxiv.org/pdf/1807.03039v2)](/notes-assets/diff_theory/figures/papers/glow-fig1.png)

二维交替耦合 NF 的完整 PyTorch 实现（正向生成、逆变换与 log likelihood）见[附录代码](/notes/diffusion-theory/appendix-code/#code-normalizing-flow)。

<a id="sec-nf-dequantization"></a>

还有一个细节：NF 给出的是连续密度，而数字图像的像素取整数 $\boldsymbol x\in\{0,\ldots,255\}^d$。Glow 用均匀去量化（uniform dequantization）衔接两者：对整数图像加独立的均匀噪声 $\boldsymbol u\sim\mathrm{Unif}([0,1)^d)$，再归一化为 $\boldsymbol y=(\boldsymbol x+\boldsymbol u)/256-\frac{1}{2}\boldsymbol 1$。这样每个整数图像对应 $[-1/2,1/2)^d$ 中一个体积为 $256^{-d}$ 的小立方体；把连续密度 $p_{\boldsymbol\theta}$ 在小立方体上积分，就得到离散图像的概率质量 $P_{\boldsymbol\theta}(\boldsymbol x)$，再用 Jensen 不等式得到实际训练用的下界：

<a id="eq-nf-dequantization"></a>

$$
\begin{aligned}
P_{\boldsymbol\theta}(\boldsymbol x)
&=256^{-d}\int_{[0,1)^d}
p_{\boldsymbol\theta}\!\left(\frac{\boldsymbol x+\boldsymbol u}{256}-\frac12\boldsymbol 1\right)d\boldsymbol u\\
&=256^{-d}\,\mathbb E_{\boldsymbol u\sim\mathrm{Unif}([0,1)^d)}
\left[p_{\boldsymbol\theta}\!\left(\frac{\boldsymbol x+\boldsymbol u}{256}-\frac12\boldsymbol 1\right)\right],\\
\log P_{\boldsymbol\theta}(\boldsymbol x)
&\geq \mathbb E_{\boldsymbol u\sim\mathrm{Unif}([0,1)^d)}
\left[\log p_{\boldsymbol\theta}\!\left(\frac{\boldsymbol x+\boldsymbol u}{256}-\frac12\boldsymbol 1\right)\right]-d\log256
\qquad(\text{Jensen 不等式}).
\end{aligned}
$$
所以连续对数似然为离散图像给出了一个有效下界。前面的二维代码示例中，训练数据本身就是连续实数向量，不需要去量化。

<a id="sec-residual-limit"></a>

### 1.6. 第四次尝试：残差层与步长趋于零的极限

Glow 能精确算 likelihood，代价落在结构上：每层只变换一半坐标，子网络的输出只能以逐元素缩放与平移的方式起作用，可逆性与行列式全靠这些约束保证，表达复杂分布要堆很多层。能不能让每一层直接使用一个不受限的网络？

取残差形式的层：把 $[0,1]$ 均匀分成 $N$ 段，步长 $h=1/N$，网格点 $t_k=kh$；速度网络 $\boldsymbol v:\mathbb R^d\times[0,1]\to\mathbb R^d$ 以当前状态与层的位置 $t_{k-1}$ 为输入（记 $\boldsymbol v_t(\boldsymbol z):=\boldsymbol v(\boldsymbol z,t)$），第 $k$ 层把状态沿网络输出移动一小步：

<a id="eq-nf-small-step"></a>

$$
\boldsymbol T_k^{(h)}(\boldsymbol z)
=\boldsymbol z+h\boldsymbol v_{t_{k-1}}(\boldsymbol z),\qquad
k=1,\ldots,N.
$$
这一层什么时候可逆？给定输出 $\boldsymbol y$，求逆就是解方程 $\boldsymbol z=\boldsymbol y-h\boldsymbol v_{t_{k-1}}(\boldsymbol z)$。只要右端对 $\boldsymbol z$ 的变化率小于 $1$，反复代入就会收敛到唯一的解（[i-ResNet](https://arxiv.org/abs/1811.00995) 就用这种层构造 NF）。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：残差层的可逆性</div>

<strong>定理。</strong> 设 $\boldsymbol v_{t_{k-1}}:\mathbb R^d\to\mathbb R^d$ 全局 Lipschitz，常数为 $L$，步长满足 $hL<1$。则残差层 $\boldsymbol T_k^{(h)}$ 是 $\mathbb R^d$ 上的双射，逆映射的 Lipschitz 常数不超过 $1/(1-hL)$；对任意初值，迭代 $\boldsymbol z\leftarrow\boldsymbol y-h\boldsymbol v_{t_{k-1}}(\boldsymbol z)$ 收敛到 $(\boldsymbol T_k^{(h)})^{-1}(\boldsymbol y)$，误差每步至少乘以 $hL$。证明用到压缩映射原理，见[附录 F](/notes/diffusion-theory/appendix-continuity/#sec-residual-invertibility)。

</div>

<span style="color: #B52B2B;">可逆性只要求步长足够小，不要求网络 $\boldsymbol v$ 有任何特殊结构。</span>

§1.1 指出，精确 likelihood 每算一次都要做两件事：反解出噪声 $\boldsymbol T^{-1}(\boldsymbol y)$，以及求 $d\times d$ 矩阵的行列式。残差层放开了网络结构，但这两件事并没有变便宜，只是换了形式：

1. <strong>求逆要迭代。</strong> 逆映射没有闭式，要做不动点迭代 $\boldsymbol z\leftarrow\boldsymbol y-h\boldsymbol v_{t_{k-1}}(\boldsymbol z)$，误差每步乘以 $hL$。把误差缩小到 $10^{-6}$，$hL=0.1,\ 0.5,\ 0.9$ 分别需要 6、20、132 次迭代，每次都是一次网络前向。
2. <strong>行列式仍然稠密。</strong> 第 $k$ 层的 Jacobian 是 $\boldsymbol I_d+h\boldsymbol J_{\boldsymbol v}$，其中 $\boldsymbol J_{\boldsymbol v}$ 是普通网络的 Jacobian，没有三角或分块结构，精确求行列式仍是 §1.3 的 $O(d^3)$。

好在 $h$ 小时 $\boldsymbol I_d+h\boldsymbol J_{\boldsymbol v}$ 接近单位阵，$\log\det(\boldsymbol I_d+h\boldsymbol J_{\boldsymbol v})=h\operatorname{tr}\boldsymbol J_{\boldsymbol v}+O(h^2)$（§3.1 推导），只剩对角元：层越薄，"每层只算迹"越准确，迭代求逆也越快；代价只是层数 $N=1/h$ 越来越多。把 $N$ 推到无穷，所有层共享同一个速度网络，复合收敛到一个常微分方程（ODE）的解映射：

<a id="eq-cnf-infinite-layer-limit"></a>

$$
\begin{gathered}
\boldsymbol\phi_{1\leftarrow0}(\boldsymbol e)
=\lim_{N\to\infty}
\left(\boldsymbol T_N^{(1/N)}\circ\cdots\circ
\boldsymbol T_1^{(1/N)}\right)(\boldsymbol e),\\
\boldsymbol T_k^{(1/N)}(\boldsymbol z)
=\boldsymbol z+\frac1N\boldsymbol v_{(k-1)/N}(\boldsymbol z).
\end{gathered}
$$
其中 $\boldsymbol\phi_{1\leftarrow0}$ 表示沿 $\boldsymbol v$ 从 $t=0$ 积分到 $t=1$ 的映射，§2 给出正式定义。这就是"CNF 是无限层 flow"的确切含义：每层是残差形式 $\boldsymbol z+\frac1N\boldsymbol v_{(k-1)/N}(\boldsymbol z)$，步长与层数成反比，所有层共享同一个速度场。

在这个极限下，可逆性对任意光滑的 $\boldsymbol v$ 自动成立，log determinant 之和变成迹沿时间的积分（§3 严格推导）。

<a id="fig-principles-5-4"></a>
<a id="fig-principles-5-5"></a>

![正文二维线性场 $\boldsymbol v(\boldsymbol z)=\boldsymbol A\boldsymbol z$ 下，$N$ 个残差层的复合。橙色网格是复合映射对正方形网格的变形，彩色折线是三个初值逐层跳跃的轨迹；$N$ 增大时折线收敛到光滑的 ODE 轨迹，各层 log determinant 之和收敛到 $\operatorname{tr}\boldsymbol A=0.6$。](/notes-assets/diff_theory/figures/redraw/residual_limit.png)

下一节把这个极限对象本身定义清楚。

<a id="sec-flow-meaning"></a>

## 2. 取极限：flow、速度场与 CNF

§1.6 的极限把生成映射变成了一个 ODE 的解。要讨论它，我们先得有一个对象记录“每个初值在每个时刻到了哪里”。第 1 章的[生成映射](/notes/diffusion-theory/01-generative-objects/#sec-generator) $\boldsymbol T(\boldsymbol e)$ 只给出终点；现在把它扩展成同时以时间 $t$ 和初始噪声 $\boldsymbol e$ 为输入的函数，这就是 flow（[Flow Matching](https://arxiv.org/abs/2210.02747v2) 也用这个解映射定义连续生成过程）。

<a id="sec-flow-definition"></a>

<div class="note-env note-env-definition">
<div class="note-env-title">定义：连续时间 flow</div>

<strong>定义。</strong> 我们用连续函数 $\boldsymbol\phi:[0,1]\times\mathbb R^d\to\mathbb R^d$ 记录从零时刻出发的连续确定性运动，称为 flow（流）。它以时间 $t\in[0,1]$ 与初始位置 $\boldsymbol e\in\mathbb R^d$ 为输入，输出时刻 $t$ 的位置 $\boldsymbol\phi(t,\boldsymbol e)$。它满足初始条件 $\boldsymbol\phi(0,\boldsymbol e)=\boldsymbol e$，且对每个固定的 $\boldsymbol e$，轨迹 $t\mapsto\boldsymbol\phi(t,\boldsymbol e)$ 关于 $t$ 可微。

固定时刻 $t\in[0,1]$，得到空间映射 $\boldsymbol\phi_t:\mathbb R^d\to\mathbb R^d$，$\boldsymbol\phi_t(\boldsymbol e):=\boldsymbol\phi(t,\boldsymbol e)$；固定初值 $\boldsymbol e\in\mathbb R^d$，得到单条样本轨迹 $t\mapsto\boldsymbol\phi(t,\boldsymbol e)$。给定[初始噪声分布](/notes/diffusion-theory/01-generative-objects/#convention-law-density) $\boldsymbol e\sim p_0$，把随机初值代入 flow，就得到时刻 $t$ 的随机状态 $\boldsymbol y_t\in\mathbb R^d$，其分布记为 $P_t$：

<a id="eq-flow-map-family"></a>

$$
\begin{gathered}
\boldsymbol\phi:[0,1]\times\mathbb R^d\to\mathbb R^d,\qquad
\boldsymbol\phi(0,\boldsymbol e)=\boldsymbol e,\\
\boldsymbol e\sim p_0,\qquad \boldsymbol y_t=\boldsymbol\phi(t,\boldsymbol e),\qquad
\boldsymbol T=\boldsymbol\phi_1.
\end{gathered}
$$
$\boldsymbol y_t$ 的随机性全部来自 $\boldsymbol e$：反复抽 $\boldsymbol e\sim p_0$ 并计算 $\boldsymbol\phi(t,\boldsymbol e)$，得到的样本就服从 $P_t$。当 $P_t$ 有连续密度时，我们把它写成时间与位置的函数 $p$，对区域 $A\subseteq\mathbb R^d$ 积分即得状态落入 $A$ 的概率：

<a id="eq-flow-density-function"></a>

$$
\begin{gathered}
p:[0,1]\times\mathbb R^d\to[0,\infty),\qquad
p_t(\boldsymbol z):=p(t,\boldsymbol z),\\
P_t(A)=\int_Ap(t,\boldsymbol z)\,d\boldsymbol z.
\end{gathered}
$$
其中 $p_t$ 是时刻 $t$ 在 $\mathbb R^d$ 上的密度函数，$p(t,\boldsymbol z)$ 是它在 $\boldsymbol z$ 处的值。后文对密度求导时默认它足够光滑；用到 $\log p_t(\boldsymbol z)$ 或 score 时要求 $p_t(\boldsymbol z)>0$。若 $p_0$ 处处为正，且每个 $\boldsymbol\phi_t$ 都是正逆连续可微、Jacobian 行列式非零的双射，则由换元公式（§1.1）可知 $p$ 处处为正，即 $p:[0,1]\times\mathbb R^d\to(0,\infty)$。

本章用 $P_t$ 和 $p(t,\cdot)$ 表示模型在时刻 $t$ 实际产生的分布与密度，用 $P_{\mathrm{data}}$ 与 $p_{\mathrm{data}}$ 表示数据分布与密度。生成的目标是 $\boldsymbol y_1\sim p_{\mathrm{data}}$，有密度时即 $p(1,\boldsymbol z)=p_{\mathrm{data}}(\boldsymbol z)$。

</div>

<a id="sec-flow-three-levels"></a>

同一套连续运动可以从三个层面看。固定初值 $\boldsymbol e$，曲线 $t\mapsto\boldsymbol\phi(t,\boldsymbol e)$ 是单个样本的轨迹（trajectory），这是<strong>微观</strong>描述；在每个位置和时刻规定运动方向与速率的速度场，是<strong>介观</strong>描述；初值服从 $P_0$ 时，整批样本在时刻 $t$ 形成的分布 $P_t$ 及其密度 $p(t,\cdot)$，是<strong>宏观</strong>描述。目前我们只定义了微观的 $\boldsymbol\phi$，下面用速度场与 ODE 把三层连起来。

<a id="sec-ode-construction"></a>

### 2.1. 用速度场描述每个位置怎样运动

直接参数化 $\boldsymbol\phi(t,\boldsymbol e)$ 并保证它在每个时刻都可逆并不容易；[§1.6 的残差层](#eq-nf-small-step)给出了另一条路：规定样本在每个位置的瞬时位移。把极短时间 $h>0$ 内的位移除以 $h$，就得到局部速度。为此我们定义速度场（vector field）$\boldsymbol v:\mathbb R^d\times[0,1]\to\mathbb R^d$：它以当前位置 $\boldsymbol z\in\mathbb R^d$ 和时间 $t\in[0,1]$ 为输入，输出单位时间内的位置变化率。时间切片记作 $\boldsymbol v_t(\boldsymbol z):=\boldsymbol v(\boldsymbol z,t)$。注意速度场采用状态在前的记法 $\boldsymbol v(\boldsymbol z,t)$，而 $\boldsymbol\phi(t,\boldsymbol e)$ 与 $p(t,\boldsymbol z)$ 是时间在前，各按定义的顺序代入。设状态为 $\boldsymbol y_t$，在满足 $0\le t<t+h\le1$ 的小时间步内，状态沿当前位置的速度前进：

<a id="eq-intro-local-update"></a>

$$
\boldsymbol y_{t+h}\approx\boldsymbol y_t+h\boldsymbol v_t(\boldsymbol y_t).
$$
每走一小步，都在新位置重新查询速度。把位移 $\boldsymbol y_{t+h}-\boldsymbol y_t$ 除以 $h$ 并令 $h\to 0$，得到轨迹满足的 ODE；从 $\boldsymbol y_0=\boldsymbol e$ 解到 $t=1$，就得到生成样本：

<a id="eq-intro-3"></a>

$$
\frac{d}{dt}\boldsymbol y_t=\boldsymbol v_t(\boldsymbol y_t),\qquad \boldsymbol y_0=\boldsymbol e,\qquad \boldsymbol T(\boldsymbol e)=\boldsymbol y_1.
$$
对每个初值 $\boldsymbol e\in\mathbb R^d$，把它的轨迹 $\boldsymbol y_t=\boldsymbol\phi(t,\boldsymbol e)$ 代入上式，就得到 flow 与速度场的关系：

<a id="eq-flow-joint-ode"></a>

$$
\frac{\partial\boldsymbol\phi(t,\boldsymbol e)}{\partial t}
=\boldsymbol v\bigl(\boldsymbol\phi(t,\boldsymbol e),t\bigr),\qquad
\boldsymbol\phi(0,\boldsymbol e)=\boldsymbol e.
$$
左端固定初值 $\boldsymbol e$ 对 $t$ 求偏导；右端先用 $\boldsymbol\phi(t,\boldsymbol e)$ 算出该初值在时刻 $t$ 的位置，再把这个位置代入 $\boldsymbol v(\cdot,t)$。

解 ODE 就是把局部速度沿时间积成完整的 flow，再配上 $P_0$ 便决定了各时刻的分布。

文献中的命名不完全统一，例如 [Step-by-Step Diffusion](https://arxiv.org/abs/2406.08929v1) 把速度场族称为 flow，时间也从 $t=1$ 走向 $t=0$；本书统一采用从 $t=0$（噪声）到 $t=1$（数据）的生成方向。

<a id="convention-time"></a>

<div class="note-env note-env-convention">
<div class="note-env-title">Convention：时间记号</div>

本书的生成时间 $t\in[0,1]$ 从噪声（$t=0$）走向数据（$t=1$）。连续时间 diffusion 的正向加噪时间另记为 $\tau\in[0,T]$：$\tau=0$ 对应干净数据，$\tau=T$ 对应加噪终点（有限的 $T$ 下，终点分布与标准 Gaussian 先验之间可能有微小误差）。反向生成时钟记为 $r=T-\tau$，随去噪递增；离散 DDPM 的时间步用整数 $k$ 表示。drift、score 与积分都按所在公式的时间变量读取；生成方向的时间导数写作 $\frac{d}{dt}$，加噪方向写作 $\frac{d}{d\tau}$。

</div>

<a id="sec-flow-invertibility"></a>

### 2.2. 什么条件保证 flow 可逆

有了速度场定义的 flow，我们来兑现 §1.6 的说法：什么条件下能从时刻 $t$ 的位置唯一还原初始噪声 $\boldsymbol e$。答案来自 ODE 初值问题解的存在唯一性。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：ODE 解映射的可逆性</div>

<strong>定理。</strong> 设速度场 $\boldsymbol v(\boldsymbol z,t)$ 及其空间 Jacobian $\nabla_{\boldsymbol z}\boldsymbol v(\boldsymbol z,t)$ 连续，且对任意起始时刻 $s\in[0,1]$ 和起始位置 $\boldsymbol z\in\mathbb R^d$，ODE 在整个 $[0,1]$ 上都存在唯一解（例如 $\boldsymbol v$ 关于 $\boldsymbol z$ 对时间一致地满足全局 Lipschitz 条件与线性增长条件）。在此条件下，每个 $\boldsymbol\phi_t:\mathbb R^d\to\mathbb R^d$ 都是双射，且 $\boldsymbol\phi_t$ 与 $\boldsymbol\phi_t^{-1}$ 对空间变量都连续可微。求逆时 $t$ 固定：$\boldsymbol\phi_t^{-1}(\boldsymbol z)$ 把时刻 $t$ 的位置 $\boldsymbol z$ 还原成 $t=0$ 的初值 $\boldsymbol e$。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 若两个不同初值 $\boldsymbol e_1\ne\boldsymbol e_2$ 在时刻 $t$ 到达同一位置 $\boldsymbol z$，则从 $(t,\boldsymbol z)$ 反向解 ODE 会得到两条不同的历史，与解的唯一性矛盾，所以 $\boldsymbol\phi_t$ 是单射。反过来，对任意 $\boldsymbol z\in\mathbb R^d$，从 $(t,\boldsymbol z)$ 沿同一速度场反向积分到 $t=0$，就得到对应的初值，所以 $\boldsymbol\phi_t$ 是满射。反向还原要在整段 $[0,1]$ 上积分，因此我们需要全局解，而不只是局部解；全局 Lipschitz 条件下全局解的存在唯一性，以及 $\boldsymbol\phi_t$、$\boldsymbol\phi_t^{-1}$ 对空间变量的连续可微性，见[附录 F 的引理](/notes/diffusion-theory/appendix-continuity/#lem-ode-existence)。

</div>

可逆的是 $\boldsymbol\phi_t$，并不要求函数 $\boldsymbol z\mapsto\boldsymbol v_t(\boldsymbol z)$ 本身可逆。例如取连续函数 $\boldsymbol a:[0,1]\to\mathbb R^d$，令所有位置共享同一个速度 $\boldsymbol v_t(\boldsymbol z)=\boldsymbol a(t)$。这个速度函数把整个 $\mathbb R^d$ 映成一个向量，显然不可逆；但积分得到的 $\boldsymbol\phi_t$ 只是平移，显式可逆：

<a id="eq-flow-constant-field"></a>

$$
\boldsymbol\phi_t(\boldsymbol e)=\boldsymbol e+\int_0^t\boldsymbol a(u)\,du,\qquad
\boldsymbol\phi_t^{-1}(\boldsymbol z)=\boldsymbol z-\int_0^t\boldsymbol a(u)\,du.
$$
<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：速度场与 flow：分工不同，可逆的是 flow</div>

速度场输入"当前位置与时间"、输出瞬时速度；flow 输入"时间与初始位置"、输出当前位置，解 ODE 就是把前者积成后者。可逆的是沿速度场积分一段时间得到的变换 $\boldsymbol\phi_t$，而不是输出瞬时速度的 $\boldsymbol v_t$。所以速度网络可以是普通的、不受限的神经网络，可逆性由解 ODE 自动得到。

</div>

这正是 CNF 与逐层可逆的 NF 在结构上的区别，[§2.5](#sec-nf-cnf-relationship)会具体比较。

<a id="sec-flow-field-relations"></a>

### 2.3. flow、速度场和分布分别确定了什么

有了可逆性，我们可以写出[三个层次](#sec-flow-three-levels)之间的换算。从速度场到轨迹，解 ODE 即可。反过来，已知一族光滑可逆的 $\boldsymbol\phi_t$，要求时刻 $t$、位置 $\boldsymbol z$ 处的速度，就先固定初值 $\boldsymbol e$ 对 $\boldsymbol\phi(t,\boldsymbol e)$ 求时间偏导，再代入经过 $\boldsymbol z$ 的那个初值 $\boldsymbol e=\boldsymbol\phi_t^{-1}(\boldsymbol z)$：

<a id="eq-flow-field-inverse"></a>

$$
\boldsymbol v_t(\boldsymbol z)
=\left.\frac{\partial\boldsymbol\phi(t,\boldsymbol e)}{\partial t}
\right|_{\boldsymbol e=\boldsymbol\phi_t^{-1}(\boldsymbol z)}.
$$
顺序不能颠倒：若先代入 $\boldsymbol e=\boldsymbol\phi_t^{-1}(\boldsymbol z)$ 得到恒等式 $\boldsymbol\phi_t(\boldsymbol\phi_t^{-1}(\boldsymbol z))=\boldsymbol z$，再固定 $\boldsymbol z$ 对 $t$ 求导，就把逆映射随时间的变化也算了进去，结果恒为零。

所以，满足可解性条件的速度场 $\boldsymbol v$ 与光滑可逆的 flow $\boldsymbol\phi$ 一一对应；再指定 $P_0$，就唯一确定了各时刻的分布 $P_t$ 与密度 $p_t(\boldsymbol z)=p(t,\boldsymbol z)$。反方向却不成立：只给密度路径 $p_t$，一般不能唯一反推速度场或轨迹，因为不同的微观运动可以维持同一条宏观密度路径（[§4.2 的 Gaussian 旋转算例](#sec-density-rotation)会具体验证）。密度怎样随速度场演化，由[附录推导的连续性方程](/notes/diffusion-theory/appendix-continuity/#eq-11)描述；固定位置的时间偏导与沿轨迹的全导数之间的换算见[附录的链式法则](/notes/diffusion-theory/appendix-continuity/#eq-15)。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：速度场、flow 与分布的换算</div>

满足可解性条件的速度场 $\boldsymbol v$ 与光滑可逆的 flow $\boldsymbol\phi$ 一一对应；再配上 $P_0$，就唯一确定了各时刻的分布 $P_t$。反方向不成立：同一条密度路径 $p_t$ 可以由不同的速度场维持。

</div>

<a id="fig-fmguide-7"></a>



![速度场（蓝色箭头）推动网格形成 flow，同时把初始密度推成各时刻的密度：这时称速度场生成了这条概率路径。 [ref](https://arxiv.org/abs/2412.06264)](/notes-assets/diff_theory/figures/papers/fmguide-fig7.png)

下面先把 flow 切成有限段，确认它在任意时间网格上都是 [§1.2](#sec-normalizing-flow) 意义下的有限层 NF，再比较两类模型。

### 2.4. 精确 flow 是任意网格上的有限层 NF

§1.6 用残差层的极限得到了 ODE；反过来，精确的 flow 也可以切回有限层。我们把时间区间 $[0,1]$ 切成若干小段，把每段上的连续演化看成一层可逆变换。为此先要有从任意时刻 $s$ 到时刻 $t$ 的映射：$\boldsymbol\phi_t$ 只从时刻 $0$ 出发，所以先用 $\boldsymbol\phi_s^{-1}$ 把时刻 $s$ 的位置还原成初值，再用 $\boldsymbol\phi_t$ 推到时刻 $t$（以下暂略去固定的参数下标 $\boldsymbol\theta$）。

<a id="sec-flow-interval-map"></a>

<div class="note-env note-env-definition">
<div class="note-env-title">定义：从已有 flow 得到区间映射</div>

<strong>定义。</strong> 在[可逆性条件](#sec-flow-invertibility)下，对任意起始时刻 $s\in[0,1]$ 与目标时刻 $t\in[0,1]$，定义区间映射 $\boldsymbol\phi_{t\leftarrow s}:\mathbb R^d\to\mathbb R^d$ 为 $\boldsymbol\phi_s^{-1}$ 与 $\boldsymbol\phi_t$ 的复合：

<a id="eq-flow-definition"></a>

$$
\begin{gathered}
\boxed{\boldsymbol\phi_{t\leftarrow s}(\boldsymbol z)
:=\boldsymbol\phi_t\!\left(\boldsymbol\phi_s^{-1}(\boldsymbol z)\right)},\\
\frac{d}{dt}\boldsymbol\phi_{t\leftarrow s}(\boldsymbol z)
=\boldsymbol v_t\!\left(\boldsymbol\phi_{t\leftarrow s}(\boldsymbol z)\right),\qquad
\boldsymbol\phi_{s\leftarrow s}(\boldsymbol z)=\boldsymbol z,\\
\boldsymbol\phi_{t\leftarrow r}\circ\boldsymbol\phi_{r\leftarrow s}
=\boldsymbol\phi_{t\leftarrow s},\qquad
(\boldsymbol\phi_{t\leftarrow s})^{-1}=\boldsymbol\phi_{s\leftarrow t}.
\end{gathered}
$$
第二行：固定 $s$ 与 $\boldsymbol z$ 对 $t$ 求导时，$\boldsymbol e=\boldsymbol\phi_s^{-1}(\boldsymbol z)$ 是固定的初值，直接套用 [$\boldsymbol\phi$ 满足的 ODE](#eq-flow-joint-ode)。第三行：对任意中间时刻 $r\in[0,1]$，复合 $\boldsymbol\phi_{t\leftarrow r}\circ\boldsymbol\phi_{r\leftarrow s}$ 中的 $\boldsymbol\phi_r^{-1}$ 与 $\boldsymbol\phi_r$ 相消；在衔接性质中取 $r=t$ 并把终点也取为 $s$，得 $\boldsymbol\phi_{s\leftarrow t}\circ\boldsymbol\phi_{t\leftarrow s}=\boldsymbol\phi_{s\leftarrow s}=\mathrm{id}$，即逆映射。特别地，$\boldsymbol\phi_{t\leftarrow 0}=\boldsymbol\phi_t$。时变速度场依赖当前时刻，所以复合时相邻区间的起止时刻必须首尾相接。

</div>

现在任取时间网格 $0=t_0<t_1<\cdots<t_N=1$，把第 $k$ 段 $[t_{k-1},t_k]$ 上的精确区间映射记作 $\boldsymbol T_k$，完整的生成映射 $\boldsymbol T=\boldsymbol\phi_{1\leftarrow 0}$ 就分解成 $N$ 个同维可逆映射的复合：

<a id="eq-cnf-finite-composition"></a>

$$
\boldsymbol T_k=\boldsymbol\phi_{t_k\leftarrow t_{k-1}},\qquad
\boldsymbol T=\boldsymbol\phi_{1\leftarrow0}
=\boldsymbol T_N\circ\cdots\circ\boldsymbol T_1.
$$
每个 $\boldsymbol T_k$ 都可逆，所以 CNF 在任意网格上都满足与有限层 NF 相同的复合规则与换元公式；区别只在于 $\boldsymbol T_1,\ldots,\boldsymbol T_N$ 都由同一个速度场 $\boldsymbol v_t$ 积分产生。

实际计算时，$\boldsymbol\phi_{t_k\leftarrow t_{k-1}}$ 一般没有闭式，只能用小步数值更新近似，[§1.6 的残差层](#eq-nf-small-step)就是它的显式 Euler 近似。两者要分清：[分段复合式](#eq-cnf-finite-composition)中的 $\boldsymbol T_k$ 是精确解映射，换一种网格只是换一种切法，模型不变；Euler 步 $\boldsymbol T_k^{(h)}$ 是有限步长下的近似，步长越小越接近精确映射。

<a id="sec-nf-cnf-relationship"></a>

### 2.5. 有限层 NF、连续时间 CNF 与 Flow Matching

到这里，可逆生成映射的两种构造都已出现。Normalizing Flow（NF，归一化流）是用可逆变换构造密度模型的一类方法，按状态变换的方式分为两种。有限层 NF 直接串联 $K$ 个显式设计的可逆层（$K$ 是模型结构中的层数）；连续时间模型则用速度场定义 flow，配上先验 $P_0$，称为连续归一化流（Continuous Normalizing Flow，CNF）。两者的建模原理相同：可逆地变换样本，并跟踪体积的缩放。CNF 把层索引换成了连续的时间 $t$，“连续”指的是时间，不是状态取值。本章用 $K$ 表示有限层 NF 的层数，用 $N$ 表示时间区间的划分段数或数值积分步数。

下图汇总了本章与后续各章中 flow 与 diffusion 模型的关系，按"模型怎样定义状态变换 → 训练目标 → 中间概率路径 → 生成时解什么方程"的顺序阅读：结构上区分有限层 NF 与 CNF，训练上区分最大似然（MLE）与速度回归，路径上区分直线插值与 diffusion 的 VP/VE 路径，采样上区分 ODE 与 SDE；虚线表示等价换算或随机扩展。

<a id="fig-flow-framework"></a>



![Flow 模型与训练方式的关系。树状部分区分有限层 NF、CNF 和两类训练计算；底部说明 VP/VE 路径与 score 换算怎样连接 diffusion，以及 Stochastic Interpolants 对 SDE 的扩展。虚线表示扩展关系。](/notes-assets/diff_theory/figures/flow_framework.png)

<a id="sec-framework-roadmap"></a>

图中三条分支对应三种做法。左侧的有限层 NF（§1.4 的三角与分块三角结构，即 MAF、IAF 与仿射耦合层，以及 §1.5 的 [Glow](https://arxiv.org/abs/1807.03039v2)）直接设计可逆层，用逐层换元公式精确计算 likelihood 并做 MLE。中间的 CNF 用速度网络定义 ODE，同样可以做 MLE（[FFJORD](https://arxiv.org/abs/1810.01367v3)），但每次更新都要解 ODE 并积分 divergence，[§3.4](#sec-cnf-mle-cost) 会算出这有多贵。右侧保留 CNF 的 ODE 生成，但训练改为免模拟（simulation-free）的速度回归：只在单个时刻抽取状态与速度标签做回归，训练循环里不解 ODE。Flow Matching、Rectified Flow 与 Stochastic Interpolants 都属于这一支，区别在于插值路径、端点配对与采样方程；取 diffusion 的 VP/VE 路径时，diffusion 学到的 score 可以换算成同一密度路径下的速度场（[第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-diffusion-flow-map)）。

<a id="tab-finite-continuous-flow"></a>

两者的层数含义不同。NF 的层数 $K$ 属于模型结构，改变它就换了一个模型；CNF 的求解步数 $N$ 只决定数值精度，不改变参数与 ODE 本身。说 CNF 是"无限层"，指它是无穷多个微小残差变换的[极限](#eq-cnf-infinite-layer-limit)，速度网络本身仍只有有限个参数。

<a id="tab-cnf-training-methods"></a>

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：同一个 CNF 的两种训练方式</div>

训练方式只决定怎样更新 $\boldsymbol\theta$，不改变模型：两种方式训练出的都是同一类 CNF，生成时都从 prior 出发解 ODE。最大似然直接优化数据的对数密度，每次更新都要反向解整条 ODE 并积分 divergence（§3.3–§3.4）；Flow Matching 只回归速度，每次更新只需抽一个时刻、一个状态及其速度标签，训练循环里不解 ODE（第 4 章）。

</div>

下面写出 CNF 的参数化定义，它的密度公式留到 §3；MLE 与 FM 的具体目标分别见[§3.3](#sec-cnf-likelihood-training)与[第 4 章](/notes/diffusion-theory/04-learning-the-flow/#sec-ideal-fm)。

要训练 CNF，我们把[满足可逆与光滑条件](#sec-flow-invertibility)的速度场参数化为神经网络（[Neural ODE](https://arxiv.org/abs/1806.07366v1)）。设参数 $\boldsymbol\theta\in\Theta\subseteq\mathbb R^{n_\theta}$，速度网络是函数 $\boldsymbol v:\mathbb R^d\times[0,1]\times\Theta\to\mathbb R^d$；固定 $\boldsymbol\theta$ 时简记 $\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t):=\boldsymbol v(\boldsymbol z,t,\boldsymbol\theta)$。它对应的 ODE 解映射记为 $\boldsymbol\phi_{\boldsymbol\theta}:[0,1]\times\mathbb R^d\to\mathbb R^d$，时间切片为 $\boldsymbol\phi_{\boldsymbol\theta,t}(\boldsymbol e):=\boldsymbol\phi_{\boldsymbol\theta}(t,\boldsymbol e)$。从先验 $P_0$（密度 $p_0$）抽初始噪声 $\boldsymbol e$，沿 $\boldsymbol v_{\boldsymbol\theta}$ 解 ODE，就得到时刻 $t$ 的状态 $\boldsymbol y_t$ 及其分布 $P_{\boldsymbol\theta,t}$：

<a id="eq-cnf-model-definition"></a>

$$
\frac{d}{dt}\boldsymbol y_t
=\boldsymbol v_{\boldsymbol\theta}(\boldsymbol y_t,t),\qquad
\boldsymbol y_0\sim p_0,\qquad
\boldsymbol e\sim p_0,\qquad \boldsymbol y_t=\boldsymbol\phi_{\boldsymbol\theta}(t,\boldsymbol e),\qquad \boldsymbol y_t\sim p_{\boldsymbol\theta,t}.
$$
$\boldsymbol\theta$ 与 $\boldsymbol e$ 固定时，轨迹 $t\mapsto\boldsymbol y_t$ 完全确定；换一个初始噪声就是另一条轨迹。$\boldsymbol y_t$ 的密度记为 $p_{\boldsymbol\theta}(t,\boldsymbol z)$，时间切片 $p_{\boldsymbol\theta,t}(\boldsymbol z):=p_{\boldsymbol\theta}(t,\boldsymbol z)$；下标 $\boldsymbol\theta$ 提醒我们，更新参数会改变每个时刻的模型密度。训练的目标是调整 $\boldsymbol\theta$，使终点密度 $p_{\boldsymbol\theta}(1,\boldsymbol z)$ 逼近 $p_{\mathrm{data}}(\boldsymbol z)$。

<a id="sec-vae-10"></a>

### 2.6. 可逆重建意味着什么：与 VAE 对照

到这里，有限层 NF 与 CNF 都给出了可逆的生成映射。在推导 CNF 的密度之前，先把它们与[上一章 VAE 的编码重建](/notes/diffusion-theory/02-likelihood-and-elbo/#sec-vae-9)对照，看“可逆”对重建意味着什么，又没有解决什么。设满足[正反向解存在唯一性](#sec-flow-invertibility)的 ODE 定义了同维可逆映射 $\boldsymbol T=\boldsymbol\phi_{1\leftarrow0}:\mathbb R^d\to\mathbb R^d$，噪声仍记为 $\boldsymbol e\sim p_0$。VAE 的 latent $\boldsymbol z$ 在这里对应噪声 $\boldsymbol e$：它同样是生成器的输入，不同之处是维数等于 $d$，且由 $\boldsymbol T^{-1}$ 确定性地给出。生成、对给定图像 $\boldsymbol x$ 编码、由编码重建分别为

<a id="eq-vae-046"></a>

$$
\begin{gathered}
\text{生成：}\quad \boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d),\qquad
\boldsymbol x=\boldsymbol T(\boldsymbol e),\qquad \text{编码：}\quad \boldsymbol e(\boldsymbol x):=\boldsymbol T^{-1}(\boldsymbol x),\\
\text{重建：}\quad \hat{\boldsymbol x}=\boldsymbol T(\boldsymbol e(\boldsymbol x))
=\boldsymbol T(\boldsymbol T^{-1}(\boldsymbol x))=\boldsymbol x.
\end{gathered}
$$
生成时从标准正态抽 $\boldsymbol e$ 并计算 $\boldsymbol T(\boldsymbol e)$；重建时先沿 ODE 反向积分得到唯一的编码 $\boldsymbol e(\boldsymbol x)=\boldsymbol T^{-1}(\boldsymbol x)$，再正向积分回到 $\hat{\boldsymbol x}=\boldsymbol x$。若 $\boldsymbol T$ 已经把 $p_0$ 精确推送成 $P_{\mathrm{data}}$，那么全体数据经 $\boldsymbol T^{-1}$ 得到的编码也精确服从 $p_0$。

为了和 VAE 的 Gaussian encoder $q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)$ 在形式上对照，也可以在确定性编码 $\boldsymbol T^{-1}(\boldsymbol x)$ 附近放一个标准差为 $\bar\sigma>0$ 的各向同性 Gaussian：

<a id="eq-vae-047"></a>

$$
q_{\bar\sigma}(\boldsymbol e\mid\boldsymbol x)
=\mathcal N\!\left(\boldsymbol e;\boldsymbol T^{-1}(\boldsymbol x),\bar\sigma^2\boldsymbol I_d\right),\qquad \bar\sigma>0.
$$
$\boldsymbol T^{-1}$ 是双射，不同图像的编码中心互不相同，所以不会像[后验坍缩（posterior collapse）](/notes/diffusion-theory/02-likelihood-and-elbo/#sec-vae-9)那样退化成与输入无关的分布。代价是 latent 维数必须等于观测维数 $d$，不能像低维 VAE 那样压缩。

<a id="sec-7"></a>

<a id="sec-flow-training-vs-reconstruction"></a>

<span style="color: #B52B2B;">对任何可逆映射 $\boldsymbol T$，不论参数是否训练过，$\boldsymbol T(\boldsymbol T^{-1}(\boldsymbol x))=\boldsymbol x$ 都成立；零重建误差只是可逆结构的代数性质，并不说明模型学好了。</span>训练真正要做的，是让 $p_0$ 经 $\boldsymbol T$ 推出的整体分布匹配 $P_{\mathrm{data}}$。

怎样衡量 $p_0$ 经 $\boldsymbol T$ 推出的分布是否匹配数据？最直接的办法是 likelihood，这需要先知道 CNF 的密度怎样计算，这是下一节的问题。

<a id="sec-cnf-density"></a>

## 3. NF 的 log determinant 怎样变成 CNF 的 divergence

### 3.1. 先计算一小段 flow 改变了多少体积

§2.4 把 CNF 写成了许多小区间映射的复合。有限层 NF 每过一层，对数密度就减去该层的 $\log|\det\boldsymbol J_k|$；CNF 在极短时间 $[t,t+h]$ 内的移动同样是一个可逆映射 $\boldsymbol T_h:=\boldsymbol\phi_{t+h\leftarrow t}$。$h$ 很小时 $\boldsymbol T_h$ 接近恒等映射，所以我们把 $\log|\det\boldsymbol J_{\boldsymbol T_h}|$ 对 $h$ 作一阶展开，就能得到对数密度的瞬时变化率。结论如下。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：瞬时换元公式</div>

<strong>定理。</strong> 设速度场 $\boldsymbol v_t$ 与密度 $p_t$ 足够光滑，且所考察轨迹上的密度处处为正。对 flow 的任一条轨迹 $\boldsymbol y_t=\boldsymbol\phi(t,\boldsymbol e)$，对数密度沿轨迹的变化率为

<a id="eq-44"></a>

$$
\frac{d}{dt}\log p_t(\boldsymbol y_t)=-\nabla\cdot\boldsymbol v_t(\boldsymbol y_t),\qquad
\nabla\cdot\boldsymbol v_t(\boldsymbol x):=\operatorname{tr}\bigl(\nabla_{\boldsymbol x}\boldsymbol v_t(\boldsymbol x)\bigr)=\sum_{i=1}^d\frac{\partial v_{t,i}(\boldsymbol x)}{\partial x_i}.
$$
</div>

<a id="sec-5-2"></a>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 固定时刻 $t$ 与位置 $\boldsymbol x\in\mathbb R^d$，$\boldsymbol I_d$ 表示 $d\times d$ 单位矩阵。先把 $\boldsymbol T_h(\boldsymbol x)=\boldsymbol\phi_{t+h\leftarrow t}(\boldsymbol x)$ 关于 $h$ 作一阶 Taylor 展开（$h=0$ 处的导数由[区间映射的 ODE](#eq-flow-definition) 给出，等于 $\boldsymbol v_t(\boldsymbol x)$），再对 $\boldsymbol x$ 求 Jacobian：

<a id="eq-35"></a>

<a id="eq-36"></a>

$$
\begin{gathered}
\boldsymbol T_h(\boldsymbol x)=\boldsymbol x+h\boldsymbol v_t(\boldsymbol x)+o(h),\\
\boldsymbol J_{\boldsymbol T_h}(\boldsymbol x)
=\boldsymbol I_d+h\nabla_{\boldsymbol x}\boldsymbol v_t(\boldsymbol x)+o(h).
\end{gathered}
$$
其中 $\nabla_{\boldsymbol x}\boldsymbol v_t(\boldsymbol x)\in\mathbb R^{d\times d}$ 的第 $(i,j)$ 项为 $\frac{\partial v_{t,i}(\boldsymbol x)}{\partial x_j}$。要算 $\boldsymbol I_d+h\nabla_{\boldsymbol x}\boldsymbol v_t(\boldsymbol x)$ 的行列式，先对任意固定矩阵 $\boldsymbol A\in\mathbb R^{d\times d}$ 按置换 $\pi$ 展开 $\det(\boldsymbol I_d+h\boldsymbol A)$：恒等置换给出对角元之积 $\prod_{i=1}^d(1+hA_{ii})$；任何非恒等置换至少移动两个下标，乘积里至少有两个非对角因子 $hA_{i,\pi(i)}$，贡献为 $O(h^2)$：

<a id="eq-37"></a>

<a id="eq-38"></a>

<a id="eq-39"></a>

$$
\begin{aligned}
\det(\boldsymbol I_d+h\boldsymbol A)
&=\sum_\pi\operatorname{sgn}(\pi)
  \prod_i(\delta_{i,\pi(i)}+hA_{i,\pi(i)})\\
&=\underbrace{\prod_i(1+hA_{ii})}_{\text{恒等置换}}+O(h^2)\\
&=1+h\sum_i A_{ii}+O(h^2)\\
&=1+h\operatorname{tr}(\boldsymbol A)+O(h^2).
\end{aligned}
$$
$h$ 足够小时 $\det(\boldsymbol I_d+h\boldsymbol A)$ 接近 $1$，严格为正。取对数并用 $\log(1+u)=u+O(u^2)$，再代入 $\boldsymbol A=\nabla_{\boldsymbol x}\boldsymbol v_t(\boldsymbol x)$（Jacobian 展开中的 $o(h)$ 余项只贡献 $o(h)$），得到

<a id="eq-40"></a>

<a id="eq-41"></a>

$$
\begin{gathered}
\log\det(\boldsymbol I_d+h\boldsymbol A)
=h\operatorname{tr}(\boldsymbol A)+O(h^2),\\
\begin{aligned}
\log|\det\boldsymbol J_{\boldsymbol T_h}(\boldsymbol x)|
&=h\operatorname{tr}(\nabla_{\boldsymbol x}\boldsymbol v_t(\boldsymbol x))+o(h)\\
&=h\sum_i\partial_{x_i}v_{t,i}(\boldsymbol x)+o(h)\\
&=h\nabla\cdot\boldsymbol v_t(\boldsymbol x)+o(h).
\end{aligned}
\end{gathered}
$$
<a id="sec-5-3"></a>

把这个体积变化代回轨迹 $\boldsymbol y_{t+h}=\boldsymbol T_h(\boldsymbol y_t)$。由[多维换元公式](#eq-34)写出 $t$ 到 $t+h$ 的对数密度增量，两边除以 $h$ 并令 $h\to 0$：

<a id="eq-42"></a>

<a id="eq-43"></a>

$$
\begin{gathered}
\log p_{t+h}(\boldsymbol y_{t+h})-\log p_t(\boldsymbol y_t)
=-\underbrace{\log|\det\boldsymbol J_{\boldsymbol T_h}(\boldsymbol y_t)|}_{\text{换元公式中的体积修正}},\\
\begin{aligned}
\frac{\log p_{t+h}(\boldsymbol y_{t+h})-\log p_t(\boldsymbol y_t)}{h}
&=-\frac{\log|\det\boldsymbol J_{\boldsymbol T_h}(\boldsymbol y_t)|}{h}\\
&=-\nabla\cdot\boldsymbol v_t(\boldsymbol y_t)+o(1).
\end{aligned}
\end{gathered}
$$
令 $h\to0$ 即得结论。

</div>

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：divergence 是体积的相对膨胀率</div>

Jacobian 的迹 $\operatorname{tr}(\nabla_{\boldsymbol x}\boldsymbol v_t(\boldsymbol x))=\sum_{i=1}^d\frac{\partial v_{t,i}(\boldsymbol x)}{\partial x_i}$ 就是速度场的 divergence $\nabla\cdot\boldsymbol v_t(\boldsymbol x)$，即 $\boldsymbol x$ 附近单位时间内体积的相对膨胀率。NF 每层要算一个完整的行列式，CNF 每个瞬间只需要 Jacobian 的对角元之和。

</div>

[瞬时换元公式](#eq-44)（instantaneous change of variables）是有限层换元公式的连续版本：有限层 NF 用每层的 $\log|\det\boldsymbol J_k|$ 修正对数密度，CNF 则用 $-\nabla\cdot\boldsymbol v_t(\boldsymbol y_t)$ 给出对数密度沿轨迹的时间导数。它与[附录从连续性方程导出的轨迹导数](/notes/diffusion-theory/appendix-continuity/#eq-31)一致。

<a id="sec-6"></a>

### 3.2. 从逐层求和到沿时间积分

瞬时变化率有了，沿整条轨迹积分就得到总的对数密度变化。为了看清它与 NF 的逐层求和是同一件事，取时间网格 $0=t_0<t_1<\cdots<t_N=1$，记 $\Delta t_k=t_k-t_{k-1}$、最大步长 $|\pi|=\max_k\Delta t_k$，令 $\boldsymbol J_k^\pi\in\mathbb R^{d\times d}$ 为精确区间映射 $\boldsymbol\phi_{t_k\leftarrow t_{k-1}}$ 在 $\boldsymbol y_{t_{k-1}}$ 处的 Jacobian。由[短时展开](#eq-41)，网格加细时，$N$ 段的 log determinant 之和是一个 Riemann 和，收敛到 divergence 的时间积分：

<a id="eq-cnf-logdet-riemann"></a>

$$
\begin{aligned}
\sum_{k=1}^N\log|\det\boldsymbol J_k^\pi|
&=\sum_{k=1}^N\Delta t_k\,
\nabla\cdot\boldsymbol v_{t_{k-1}}(\boldsymbol y_{t_{k-1}})+o(1)\\
&\longrightarrow\int_0^1\nabla\cdot\boldsymbol v_t(\boldsymbol y_t)\,dt,
\qquad |\pi|\to0.
\end{aligned}
$$
左端是 NF 在 $N$ 层复合下的 log determinant 之和，右端是 CNF 沿轨迹的 divergence 积分。对[瞬时公式](#eq-44)从 $t=0$ 积分到 $t=1$，就得到终点与起点对数密度之间的关系：

<a id="eq-45"></a>

$$
\log p(1,\boldsymbol{y}_1)-\log p_0(\boldsymbol{y}_0)
=-\int_0^1\nabla\cdot \boldsymbol{v}_t(\boldsymbol{y}_t)\,dt.
$$
这里的 $\boldsymbol y_t$ 可以是任何一条轨迹，所以同一结论也可以直接对完整 flow 的 Jacobian $D_{\boldsymbol e}\boldsymbol\phi_t(\boldsymbol e)$ 求时间导数得到（Liouville 公式），这条路线还说明了体积缩放倍数恒为正，推导见[附录 F §6](/notes/diffusion-theory/appendix-continuity/#sec-flow-jacobian-volume)。

[换算关系图](#fig-logdet-bridge)把这一节的几个量放在一起：左列是有限层 NF 的逐层求和，右列是 CNF 的时间积分，底部箭头是 §3.1 的短时展开，顶部两条箭头分别对应[多层换元公式](#eq-nf-density)与上面的积分公式。

<a id="fig-logdet-bridge"></a>




![log determinant 与 divergence 的换算关系。左列：一小段区间映射的 log determinant 为 $h\,\nabla\cdot\boldsymbol v_t+o(h)$，沿网格求和得到 $N$ 段复合的 log determinant 之和。右列：同一展开除以 $h$ 并令 $h\to0$ 得到对数密度的瞬时变化率，从 $t=0$ 积分到 $1$ 得到 divergence 的时间积分。网格加细时左上的 Riemann 和收敛到右上的积分；两者分别代入换元公式，给出同一个终点对数密度。右上框的青色等式是 Liouville 公式（附录 F §6）：该积分等于完整 flow 的 Jacobian 行列式的对数。](/notes-assets/diff_theory/figures/logdet_bridge.png)

两种模型算的都是初始噪声附近无穷小体积经过生成映射后的累计缩放倍数：有限层 NF 把各层体积比相乘（取对数后求和），CNF 把单位时间的体积膨胀率 $\nabla\cdot\boldsymbol v_t(\boldsymbol y_t)$ 沿时间积分；密度按体积缩放倍数的倒数变化。

下一节用这一公式计算一份数据在 CNF 下的对数似然。

<a id="sec-cnf-likelihood-training"></a>

### 3.3. 给定一份数据，怎样算 likelihood 和更新参数

§3.2 给出了沿一条轨迹的对数密度变化；训练时我们面对的是反方向的问题：给定一份数据 $\boldsymbol x\in\mathbb R^d$，模型在 $t=1$ 给它多大的对数密度 $\log p_{\boldsymbol\theta}(1,\boldsymbol x)$？做法是以 $\boldsymbol y_1^{\boldsymbol x}=\boldsymbol x$ 为终点条件，沿当前速度网络 $\boldsymbol v_{\boldsymbol\theta}$ 从 $t=1$ 反向解 ODE 到 $t=0$，得到反向轨迹 $\boldsymbol y_t^{\boldsymbol x}:=\boldsymbol\phi_{\boldsymbol\theta,t\leftarrow 1}(\boldsymbol x)$ 和噪声编码 $\boldsymbol e_{\boldsymbol\theta}(\boldsymbol x):=\boldsymbol y_0^{\boldsymbol x}$。把这条轨迹代入[对数密度积分公式](#eq-45)，就得到精确的对数似然：

<a id="eq-cnf-observed-likelihood"></a>

$$
\begin{gathered}
\boldsymbol e_{\boldsymbol\theta}(\boldsymbol x)
=\boldsymbol y_0^{\boldsymbol x}
=\boldsymbol\phi_{\boldsymbol\theta,0\leftarrow1}(\boldsymbol x),\\
\log p_{\boldsymbol\theta}(1,\boldsymbol x)
=\log p_0\!\left(\boldsymbol e_{\boldsymbol\theta}(\boldsymbol x)\right)
-\int_0^1\nabla\cdot\boldsymbol v_{\boldsymbol\theta}(\boldsymbol y_t^{\boldsymbol x},t)\,dt.
\end{gathered}
$$
积分仍按 $0$ 到 $1$ 的方向书写；实现中从 $1$ 积分到 $0$ 时，上下限反转与微元变号相互抵消，符号不变。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：CNF 怎样计算一份数据的 likelihood</div>

1. 以数据 $\boldsymbol x$ 为终点，沿 $\boldsymbol v_{\boldsymbol\theta}$ 从 $t=1$ 反向解 ODE 到 $t=0$，得到噪声编码 $\boldsymbol e_{\boldsymbol\theta}(\boldsymbol x)$；
2. 沿这条反向轨迹积分 divergence $\int_0^1\nabla\cdot\boldsymbol v_{\boldsymbol\theta}\,dt$；
3. $\log p_{\boldsymbol\theta}(1,\boldsymbol x)=\log p_0(\boldsymbol e_{\boldsymbol\theta}(\boldsymbol x))-\int_0^1\nabla\cdot\boldsymbol v_{\boldsymbol\theta}\,dt$。

</div>

<div class="note-env note-env-objective">
<div class="note-env-title">目标：CNF 的最大似然</div>

对数据分布取负对数似然的期望，就是 CNF 的最大似然（MLE）目标 $\mathcal L_{\mathrm{ML}}:\Theta\to\mathbb R$：

<a id="eq-cnf-maximum-likelihood"></a>

$$
\mathcal L_{\mathrm{ML}}(\boldsymbol\theta)
=-\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}
\left[\log p_{\boldsymbol\theta}(1,\boldsymbol x)\right].
$$
<strong>难点。</strong> 上面三步都依赖 $\boldsymbol\theta$：每次参数更新都要对 batch 中每份数据反向解整条 ODE、沿途积分 divergence，梯度还要穿过整个求解器（完整代码见[选读实现](/notes/diffusion-theory/appendix-method-recipes/#legacy-03-code-cnf)）。§3.4 逐项计算这有多贵；第 4 章的 Flow Matching 保留同一个 CNF，只把这个目标换成单时刻的速度回归。

</div>

<a id="sec-cnf-mle-cost"></a>

### 3.4. 直接用 likelihood 训练 CNF 要付出什么代价

<a id="sec-6-1"></a>

§3.3 的计算里最直接的瓶颈是 divergence $\nabla\cdot\boldsymbol v_t(\boldsymbol x)=\operatorname{tr}\boldsymbol J_{\boldsymbol v_t}(\boldsymbol x)$。用自动微分逐列求出完整的 $d\times d$ Jacobian 再取迹，需要 $d$ 次反向传播，代价随维数线性增长。[FFJORD](https://arxiv.org/abs/1810.01367v3) 改用 Hutchinson 迹估计：抽辅助随机向量 $\boldsymbol\xi\sim\mathcal N(\boldsymbol 0,\boldsymbol I_d)$（或各坐标独立取 $\pm 1$ 的 Rademacher 向量），在固定的 $\boldsymbol x$ 与 $t$ 计算二次型 $\boldsymbol\xi^\top\boldsymbol J_{\boldsymbol v_t}(\boldsymbol x)\boldsymbol\xi$ 的期望：

<a id="eq-47"></a>

$$
\begin{aligned}
\mathbb E_{\boldsymbol\xi\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}[\boldsymbol{\xi}^\top \boldsymbol{J}_{\boldsymbol{v}_t}\boldsymbol{\xi}]
&=\sum_{i,j}(\boldsymbol{J}_{\boldsymbol{v}_t})_{ij}\mathbb E_{\boldsymbol\xi\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}[\xi_i\xi_j]\\&=\sum_{i,j}(\boldsymbol{J}_{\boldsymbol{v}_t})_{ij}\delta_{ij} =\sum_i(\boldsymbol{J}_{\boldsymbol{v}_t})_{ii}=\operatorname{tr}\boldsymbol{J}_{\boldsymbol{v}_t}=\nabla\cdot \boldsymbol{v}_t.
\end{aligned}
$$
利用这一恒等式，每次只需一次向量—Jacobian 乘积 $\boldsymbol\xi^\top\boldsymbol J_{\boldsymbol v_t}(\boldsymbol x)$，再与 $\boldsymbol\xi$ 作内积，就得到散度的无偏估计，不必构造完整的 Jacobian。代价是引入了随机误差。对任意 $\boldsymbol A\in\mathbb R^{d\times d}$，记其对称部分 $\boldsymbol A_{\mathrm s}:=\tfrac12(\boldsymbol A+\boldsymbol A^\top)$，并正交对角化 $\boldsymbol A_{\mathrm s}=\boldsymbol Q\operatorname{diag}(\lambda_1,\ldots,\lambda_d)\boldsymbol Q^\top$：

<a id="eq-hutchinson-var"></a>

$$
\begin{aligned}
\boldsymbol\xi^\top\boldsymbol A\boldsymbol\xi
&=\boldsymbol\xi^\top\boldsymbol A_{\mathrm s}\boldsymbol\xi
=\sum_{i=1}^d\lambda_i\zeta_i^2,\qquad \boldsymbol\zeta:=\boldsymbol Q^\top\boldsymbol\xi,\\
\operatorname{Var}[\boldsymbol\xi^\top\boldsymbol A\boldsymbol\xi]
&=\sum_{i=1}^d\lambda_i^2\operatorname{Var}[\zeta_i^2]
=2\sum_{i=1}^d\lambda_i^2=2\|\boldsymbol A_{\mathrm s}\|_F^2.
\end{aligned}
$$
第一行：二次型只看对称部分，因为反对称部分满足 $\boldsymbol\xi^\top\boldsymbol A_{\mathrm a}\boldsymbol\xi=-\boldsymbol\xi^\top\boldsymbol A_{\mathrm a}\boldsymbol\xi=0$；再代入正交对角化。第二行：$\boldsymbol Q$ 正交，所以 $\boldsymbol\zeta=\boldsymbol Q^\top\boldsymbol\xi$ 仍是标准 Gaussian，各 $\zeta_i$ 独立，和的方差等于方差之和；对 $\zeta\sim\mathcal N(0,1)$，$\operatorname{Var}[\zeta^2]=\mathbb E\zeta^4-(\mathbb E\zeta^2)^2=3-1=2$。最后用对称阵的 Frobenius 范数平方等于特征值平方和。

单次估计的相对误差为 $\sqrt2\,\|\boldsymbol A_{\mathrm s}\|_F/|\operatorname{tr}\boldsymbol A|$。若 Jacobian 接近单位阵的倍数，它约为 $\sqrt{2/d}$，很小；但生成轨迹上常常一些方向在膨胀、另一些方向在收缩，迹因正负抵消而接近零，Frobenius 范数却不小，相对误差可以远大于 $1$。

现在可以把用 likelihood 直接训练 CNF 的账算清楚。每个训练样本、每次参数更新需要：

1. <strong>一次完整的反向 ODE 求解</strong>：用 $N$ 步求解器从 $\boldsymbol x$ 积分到 $t=0$，每步调用一次速度网络；
2. <strong>每一步的 divergence</strong>：精确计算要 $d$ 次反向传播，$N=100,\ d=12288$ 时每个样本约 $1.2\times10^6$ 次；改用 Hutchinson 估计只需 $N$ 次，但 log likelihood 带上了上面的随机误差；
3. <strong>穿过求解器的梯度</strong>：直接对求解器反向传播，要存下 $N$ 步的全部中间激活，显存随 $N$ 线性增长；改用 adjoint 方法（[FFJORD](https://arxiv.org/abs/1810.01367v3) 的做法）反向再解一个增广 ODE，显存与 $N$ 无关，但计算量约翻倍，且反向重新积分出的轨迹与正向轨迹之间存在数值误差。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：CNF 直接做 MLE 的瓶颈</div>

用 likelihood 训练 CNF，每一步参数更新都要在训练循环里解整条 ODE、沿途估计 divergence，并让梯度穿过整个求解器；网络调用次数与求解步数成正比。第 4 章的 Flow Matching 保留同一个 CNF 生成模型，只把训练改成在随机抽取的单个时刻做速度回归，上面三项开销都不再需要。

</div>

随机迹估计与有限步数值积分带来的离散误差在[第 6 章](/notes/diffusion-theory/06-sampling-and-error/)讨论。

<a id="sec-gaussian-flow-example"></a>

## 4. 绕开 likelihood 的线索：先指定密度路径，再求速度场

### 4.1. Gaussian 算例：从指定的密度路径求出速度场

<a id="sec-3"></a>

<a id="intro-sec-4"></a>

§3.4 的代价来自计算的方向：先有速度场，再沿轨迹积分 divergence 得到密度，每次更新都要解整条 ODE。能不能反过来，先指定一条从 $p_0$ 到 $p_{\mathrm{data}}$ 的密度路径，再找产生它的速度场，然后直接回归这个速度场？下面在一个全程可解析求值的 $d$ 维 Gaussian 算例里试一试，逐项核对三件事：线性插值给出的分布路径、产生这条路径的速度场、固定位置偏导与沿轨迹全导数之间的关系。设噪声分布为 $P_0=\mathcal N(\boldsymbol 0,\boldsymbol I_d)$，数据分布为均值 $\boldsymbol m\in\mathbb R^d$、各坐标标准差 $\sigma>0$ 的各向同性 Gaussian $P_{\mathrm{data}}=\mathcal N(\boldsymbol m,\sigma^2\boldsymbol I_d)$。我们独立抽取噪声端点 $\boldsymbol e$ 与数据端点 $\boldsymbol x$：

<a id="eq-intro-15"></a>

$$
\boldsymbol e\sim\mathcal N(\boldsymbol 0,\boldsymbol I_d),\qquad \boldsymbol x\sim\mathcal N(\boldsymbol m,\sigma^2\boldsymbol I_d),\qquad \boldsymbol e\perp\boldsymbol x,\quad\sigma>0.
$$
$\perp$ 表示独立，即联合密度为 $p_0(\boldsymbol e)p_{\mathrm{data}}(\boldsymbol x)$。对这对端点定义线性插值 $\boldsymbol z_t=(1-t)\boldsymbol e+t\boldsymbol x$，$t\in[0,1]$，记其分布为 $P_t$、密度为 $p_t(\boldsymbol z)$（不改变两端边缘分布、只改变端点配对 coupling 的情形见[第 8 章](/notes/diffusion-theory/07-coupling-ot-reflow/)）。$\boldsymbol z_t$ 的均值为

<a id="eq-intro-16"></a>

$$
\mathbb E_{\boldsymbol z_t\sim p_t(\boldsymbol z)}[\boldsymbol z_t]
=(1-t)\mathbb E_{\boldsymbol e\sim p_0(\boldsymbol e)}[\boldsymbol e]
 +t\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}(\boldsymbol x)}[\boldsymbol x] =(1-t)\boldsymbol0+t\boldsymbol m =t\boldsymbol m.
$$
协方差按定义展开；$\boldsymbol e$ 与 $\boldsymbol x$ 独立，交叉项为零。记每个坐标的方差为 $V_t$：

<a id="eq-intro-17"></a>

$$
\begin{aligned}
\operatorname{Cov}(\boldsymbol z_t)
&=\mathbb E_{\boldsymbol z_t\sim p_t(\boldsymbol z)}
  \left[(\boldsymbol z_t-t\boldsymbol m)(\boldsymbol z_t-t\boldsymbol m)^\top\right]\\&=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0(\boldsymbol e)p_{\mathrm{data}}(\boldsymbol x)}
  \left[\big((1-t)\boldsymbol e+t(\boldsymbol x-\boldsymbol m)\big)
  \big((1-t)\boldsymbol e+t(\boldsymbol x-\boldsymbol m)\big)^\top\right]\\&=(1-t)^2\mathbb E_{\boldsymbol e\sim p_0(\boldsymbol e)}[\boldsymbol e\boldsymbol e^\top]
  +t^2\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}(\boldsymbol x)}
  [(\boldsymbol x-\boldsymbol m)(\boldsymbol x-\boldsymbol m)^\top]\\&\quad+t(1-t)\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0(\boldsymbol e)p_{\mathrm{data}}(\boldsymbol x)}
  [\boldsymbol e(\boldsymbol x-\boldsymbol m)^\top
  +(\boldsymbol x-\boldsymbol m)\boldsymbol e^\top]\\&=(1-t)^2\operatorname{Cov}(\boldsymbol e)+t^2\operatorname{Cov}(\boldsymbol x)\\&\quad+t(1-t)\bigl[\operatorname{Cov}(\boldsymbol e,\boldsymbol x)
  +\operatorname{Cov}(\boldsymbol x,\boldsymbol e)\bigr]\\&=(1-t)^2\boldsymbol I_d+t^2\sigma^2\boldsymbol I_d =\big((1-t)^2+t^2\sigma^2\big)\boldsymbol I_d
  =:V_t\boldsymbol I_d.
\end{aligned}
$$
独立 Gaussian 的线性组合仍是 Gaussian，所以 $p_t$ 有闭式：

<a id="eq-intro-18"></a>

$$
\boxed{p_t(\boldsymbol z)=\mathcal N(\boldsymbol z;t\boldsymbol m,V_t\boldsymbol I_d),\qquad V_t=(1-t)^2+t^2\sigma^2.}
$$
核对两端：$t=0$ 时 $V_0=1$、均值为 $\boldsymbol 0$，即 $p_0$；$t=1$ 时 $V_1=\sigma^2$、均值为 $\boldsymbol m$，即 $p_{\mathrm{data}}$。用端点配对和插值公式构造中间分布的做法，在[第 4 章训练配对](/notes/diffusion-theory/04-learning-the-flow/#intro-sec-3)与[第 11 章实验](/notes/diffusion-theory/10-gaussian-mixture-experiments/)中会反复使用。

插值 $\boldsymbol z_t$ 同时依赖 $\boldsymbol e$ 和 $\boldsymbol x$，但生成时的 ODE 轨迹只能从一个初始噪声 $\boldsymbol y_0\sim\mathcal N(\boldsymbol 0,\boldsymbol I_d)$ 出发。所以我们要找一条只依赖 $\boldsymbol y_0$、且每个时刻的分布都是 $p_t=\mathcal N(t\boldsymbol m,V_t\boldsymbol I_d)$ 的确定性轨迹。最简单的选择是对 $\boldsymbol y_0$ 作仿射变换：

<a id="eq-16"></a>

$$
\boldsymbol{y}_t=t\boldsymbol{m}+\sqrt{V_t}\boldsymbol{y}_0,\qquad \boldsymbol{y}_0\sim\mathcal N(\boldsymbol0,\boldsymbol{I}_d).
$$
$\boldsymbol y_t$ 的均值为 $t\boldsymbol m$、协方差为 $V_t\boldsymbol I_d$，与 $\boldsymbol z_t$ 的分布相同。固定 $\boldsymbol y_0$ 对 $t$ 求导，再用 $\boldsymbol y_0=(\boldsymbol y_t-t\boldsymbol m)/\sqrt{V_t}$ 换成当前位置：

<a id="eq-17"></a>

$$
\begin{gathered}
\boldsymbol y_0=\frac{\boldsymbol y_t-t\boldsymbol m}{\sqrt{V_t}},\\
\begin{aligned}
\frac{d\boldsymbol y_t}{dt}
&=\boldsymbol m+\frac{1}{2\sqrt{V_t}}\frac{dV_t}{dt}\boldsymbol y_0\\
&=\boldsymbol m+\frac{1}{2V_t}\frac{dV_t}{dt}(\boldsymbol y_t-t\boldsymbol m).
\end{aligned}
\end{gathered}
$$
于是产生这条 Gaussian 路径的速度场，以及其中的 $\frac{dV_t}{dt}$，分别为

<a id="eq-18"></a>

$$
\boxed{\boldsymbol{v}_t(\boldsymbol{z})=\boldsymbol{m}+\frac{1}{2V_t}\frac{dV_t}{dt}(\boldsymbol{z}-t\boldsymbol{m}).}
$$
<a id="eq-19"></a>

$$
\frac{dV_t}{dt}=-2(1-t)+2t\sigma^2,\qquad V_t>0.
$$
对一般的数据分布，我们写不出 $p_t$ 的闭式，也就无法这样反推速度场；[第 4 章](/notes/diffusion-theory/04-learning-the-flow/#sec-1)会证明，可以直接从插值样本的条件速度学出它。这里有了显式公式，我们来逐项核对对数密度 $\ell(t,\boldsymbol z):=\log p_t(\boldsymbol z)$ 的固定位置偏导与沿轨迹全导数。Gaussian 对数密度为

<a id="eq-20"></a>

$$
\ell(t,\boldsymbol{z})=\log p_t(\boldsymbol{z})
=-\frac d2\log(2\pi V_t)-\frac{\|\boldsymbol{z}-t\boldsymbol{m}\|^2}{2V_t}.
$$
先固定位置 $\boldsymbol z$ 对 $t$ 求偏导。记 $\boldsymbol r=\boldsymbol z-t\boldsymbol m$，固定 $\boldsymbol z$ 时 $\partial_t\boldsymbol r=-\boldsymbol m$。依次求 $\|\boldsymbol r\|^2$、二次型项与归一化项的偏导：

<a id="eq-21"></a>

<a id="eq-22"></a>

<a id="eq-23"></a>

$$
\begin{gathered}
\partial_t\|\boldsymbol r\|^2
=2\boldsymbol r^\top(-\boldsymbol m)=-2\boldsymbol m^\top\boldsymbol r,\\
\partial_t\left[-\frac12V_t^{-1}\|\boldsymbol r\|^2\right]
=\frac{\|\boldsymbol r\|^2}{2V_t^2}\frac{dV_t}{dt}
 +\frac{\boldsymbol m^\top\boldsymbol r}{V_t},\\
\partial_t\ell(t,\boldsymbol z)
=-\frac d{2V_t}\frac{dV_t}{dt}
 +\underbrace{\frac{\boldsymbol m^\top\boldsymbol r}{V_t}
 +\frac{\|\boldsymbol r\|^2}{2V_t^2}\frac{dV_t}{dt}}_{\text{随后与位置移动带来的两项抵消}}.
\end{gathered}
$$
再算查询位置随速度场移动带来的空间项：固定 $t$ 对 $\boldsymbol z$ 求梯度，与[速度场](#eq-18)作内积：

<a id="eq-24"></a>

<a id="eq-25"></a>

$$
\begin{gathered}
\nabla_{\boldsymbol z}\ell(t,\boldsymbol z)=-\frac{\boldsymbol r}{V_t},\\
\begin{aligned}
\boldsymbol v_t(\boldsymbol z)^\top\nabla_{\boldsymbol z}\ell(t,\boldsymbol z)
&=\left(\boldsymbol m+\frac1{2V_t}\frac{dV_t}{dt}\boldsymbol r\right)^\top
 \left(-\frac{\boldsymbol r}{V_t}\right)\\
&=-\frac{\boldsymbol m^\top\boldsymbol r}{V_t}
  -\frac{\|\boldsymbol r\|^2}{2V_t^2}\frac{dV_t}{dt}.
\end{aligned}
\end{gathered}
$$
由[沿轨迹求导的链式法则](/notes/diffusion-theory/appendix-continuity/#eq-15)，在 $\boldsymbol z=\boldsymbol y_t$ 处把两式相加，含 $\boldsymbol r$ 的两项正负抵消：

<a id="eq-26"></a>

$$
\begin{aligned}
\frac d{dt}\ell(t,\boldsymbol y_t)
&=\partial_t\ell(t,\boldsymbol y_t)
 +\boldsymbol v_t(\boldsymbol y_t)^\top\nabla_{\boldsymbol z}\ell(t,\boldsymbol y_t)\\
&=\boxed{-\frac d{2V_t}\frac{dV_t}{dt}}.
\end{aligned}
$$
另一方面，对[速度场](#eq-18)求 divergence，每个坐标贡献 $\frac{1}{2V_t}\frac{dV_t}{dt}$，得 $\nabla\cdot\boldsymbol v_t(\boldsymbol z)=\frac{d}{2V_t}\frac{dV_t}{dt}$；所以上式右端正是 $-\nabla\cdot\boldsymbol v_t(\boldsymbol y_t)$，验证了[瞬时换元公式](#eq-44)。也可以把 $\boldsymbol y_t=t\boldsymbol m+\sqrt{V_t}\boldsymbol y_0$ 直接代入 $\ell$ 复核：

<a id="eq-27"></a>

$$
\ell(t,\boldsymbol y_t)
=-\frac d2\log(2\pi V_t)
 -\frac{\|\sqrt{V_t}\boldsymbol y_0\|^2}{2V_t}
=-\frac d2\log(2\pi V_t)-\frac{\|\boldsymbol y_0\|^2}{2}.
$$
固定 $\boldsymbol y_0$ 对 $t$ 求导，第二项与 $t$ 无关，导数同样是 $-\frac{d}{2V_t}\frac{dV_t}{dt}$。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：固定位置与沿轨迹的密度变化</div>

$\partial_t\ell(t,\boldsymbol z)$ 看的是空间中固定一点的密度怎样涨落；$\frac{d}{dt}\ell(t,\boldsymbol y_t)$ 跟着同一个样本走，只反映它周围体积的缩放。

</div>

### 4.2. 同一条密度路径能否对应不同运动

§4.1 从一条密度路径反推出了一个速度场。这个速度场唯一吗？§2.3 说过一般不唯一，现在给出具体原因。给定 $p_t$，满足[连续性方程](/notes/diffusion-theory/appendix-continuity/#eq-11) $\partial_t p_t=-\nabla\cdot(p_t\boldsymbol v_t)$ 的速度场不唯一：在 $\boldsymbol v_t$ 上叠加任何满足 $\nabla\cdot(p_t\boldsymbol w_t)=0$ 的向量场 $\boldsymbol w_t$，概率通量的 divergence 不变：

<a id="eq-46"></a>

$$
-\nabla\cdot[p_t(\boldsymbol{v}_t+\boldsymbol{w}_t)]=-\nabla\cdot(p_t\boldsymbol{v}_t).
$$
也就是说，只要附加运动 $\boldsymbol w_t$ 不在任何区域的边界上产生净概率通量，叠加它就会改变每条样本轨迹，而各时刻的密度 $p_t$ 完全不变。

<a id="sec-density-rotation"></a>

二维标准正态 $p(\boldsymbol z)=(2\pi)^{-1}\exp(-\|\boldsymbol z\|^2/2)$（$\boldsymbol z\in\mathbb R^2$）给出最简单的例子。取角速度 $\omega\in\mathbb R$ 与反对称矩阵 $\boldsymbol A$，定义绕原点旋转的速度场 $\boldsymbol w(\boldsymbol z)=\boldsymbol A\boldsymbol z$：

<a id="eq-gaussian-rotation"></a>

$$
\begin{gathered}
\boldsymbol A=\begin{pmatrix}0&-\omega\\\omega&0\end{pmatrix},\qquad
\boldsymbol w(\boldsymbol z)=\boldsymbol A\boldsymbol z,\qquad
\boldsymbol\phi_t(\boldsymbol e)=\exp(t\boldsymbol A)\boldsymbol e,\\
\nabla p(\boldsymbol z)=-p(\boldsymbol z)\boldsymbol z,\qquad
\nabla\cdot\boldsymbol w=\operatorname{tr}\boldsymbol A=0,\\
\nabla\cdot(p\boldsymbol w)
=-p(\boldsymbol z)\boldsymbol z^\top\boldsymbol A\boldsymbol z
+p(\boldsymbol z)\operatorname{tr}\boldsymbol A=0.
\end{gathered}
$$
反对称矩阵满足 $\boldsymbol z^\top\boldsymbol A\boldsymbol z=0$ 与 $\operatorname{tr}\boldsymbol A=0$，所以 $\nabla\cdot(p\boldsymbol w)\equiv0$。于是，静止速度场 $\boldsymbol v(\boldsymbol z)=\boldsymbol 0$（每个样本停在原地，$\boldsymbol\phi_t(\boldsymbol e)=\boldsymbol e$）与旋转速度场 $\boldsymbol w(\boldsymbol z)=\boldsymbol A\boldsymbol z$（每个样本绕原点匀速转圈，$\boldsymbol\phi_t(\boldsymbol e)=\exp(t\boldsymbol A)\boldsymbol e$）在任意时刻给出同一个二维标准正态分布。

<a id="fig-rotation-density"></a>

![两个不同的速度场维持同一条密度路径。(a) 静止场下每个样本停在原地；(b) 旋转场下每个样本沿圆弧运动（空心点为起点，实心点为 $t=1$ 的位置），但任意时刻的分布都仍是二维标准正态。](/notes-assets/diff_theory/figures/redraw/rotation_density.png)

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：密度路径不能确定 flow</div>

密度路径只规定每个时刻样本整体的分布，不规定每个样本怎么走；要确定 flow，必须再加约束。

</div>

既然速度场不唯一，能不能在所有候选里挑出"最省力"的一个？用平均动能 $\mathbb E_{\boldsymbol z\sim p_t}\|\boldsymbol v_t(\boldsymbol z)\|^2$ 衡量。旋转例子里，静止场的动能为 $0$；叠加旋转后变为 $\mathbb E_{\boldsymbol z\sim p}\|\boldsymbol A\boldsymbol z\|^2=\omega^2\,\mathbb E_{\boldsymbol z\sim p}\|\boldsymbol z\|^2=2\omega^2$，多出来的动能全部来自不改变密度的那部分运动。这个现象是一般的：

<a id="thm-gradient-min-energy"></a>

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：梯度部分的动能最小</div>

<strong>定理。</strong> 固定时刻 $t$ 与光滑的正密度 $p_t$。设速度场 $\boldsymbol v_t$ 满足连续性方程 $\partial_tp_t=-\nabla\cdot(p_t\boldsymbol v_t)$，并分解为梯度部分与不改变密度的部分：

<a id="eq-gradient-decomposition"></a>

$$
\boldsymbol v_t=\nabla\varphi_t+\boldsymbol w_t,\qquad \nabla\cdot(p_t\boldsymbol w_t)=0,
$$
其中 $\varphi_t:\mathbb R^d\to\mathbb R$ 光滑，且 $p_t\varphi_t\boldsymbol w_t$ 在无穷远处衰减得足够快。则

<a id="eq-gradient-energy"></a>

$$
\mathbb E_{\boldsymbol z\sim p_t}\|\boldsymbol v_t(\boldsymbol z)\|^2
=\mathbb E_{\boldsymbol z\sim p_t}\|\nabla\varphi_t(\boldsymbol z)\|^2+\mathbb E_{\boldsymbol z\sim p_t}\|\boldsymbol w_t(\boldsymbol z)\|^2
\ \ge\ \mathbb E_{\boldsymbol z\sim p_t}\|\nabla\varphi_t(\boldsymbol z)\|^2,
$$
等号当且仅当 $p_t$ 几乎处处 $\boldsymbol w_t=\boldsymbol 0$。在生成同一条密度路径的速度场中，梯度部分 $\nabla\varphi_t$ 只由 $p_t$ 与 $\partial_tp_t$ 决定，满足 $\nabla\cdot(p_t\nabla\varphi_t)=-\partial_tp_t$。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 展开平方，只需证明交叉项为零。分部积分，边界项按假设为零：
$$
\mathbb E_{\boldsymbol z\sim p_t}\bigl[\nabla\varphi_t\cdot\boldsymbol w_t\bigr]
=\int p_t\,\nabla\varphi_t\cdot\boldsymbol w_t\,d\boldsymbol z
=-\int\varphi_t\,\nabla\cdot(p_t\boldsymbol w_t)\,d\boldsymbol z=0 .
$$
代入连续性方程，$\nabla\cdot(p_t\boldsymbol w_t)=0$ 给出 $\nabla\cdot(p_t\nabla\varphi_t)=\nabla\cdot(p_t\boldsymbol v_t)=-\partial_tp_t$。若两个梯度场 $\nabla\varphi,\nabla\varphi'$ 都满足这个方程，差 $\psi=\varphi-\varphi'$ 满足 $\nabla\cdot(p_t\nabla\psi)=0$；乘以 $\psi$ 再分部积分得 $\mathbb E_{\boldsymbol z\sim p_t}\|\nabla\psi\|^2=0$，所以梯度部分唯一。

</div>

后面几章用到的速度场恰好都是梯度场。对 Gaussian 路径 $\boldsymbol z_t=a_t\boldsymbol x+b_t\boldsymbol e$（$\boldsymbol e\sim\mathcal N(\boldsymbol 0,\boldsymbol I_d)$ 与 $\boldsymbol x$ 独立），边缘速度是 $\frac{da_t}{dt}\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}[\boldsymbol x\mid\boldsymbol z_t=\boldsymbol z]+\frac{db_t}{dt}\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}[\boldsymbol e\mid\boldsymbol z_t=\boldsymbol z]$。用 $\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}[\boldsymbol x\mid\boldsymbol z_t=\boldsymbol z]=(\boldsymbol z-b_t\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}[\boldsymbol e\mid\boldsymbol z_t=\boldsymbol z])/a_t$ 与[第 4 章的 Tweedie 恒等式](/notes/diffusion-theory/04-learning-the-flow/#thm-tweedie) $\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}[\boldsymbol e\mid\boldsymbol z_t=\boldsymbol z]=-b_t\nabla\log p_t(\boldsymbol z)$ 代入：

<a id="eq-gaussian-path-gradient"></a>

$$
\boldsymbol v_t(\boldsymbol z)
=\frac{1}{a_t}\frac{da_t}{dt}\,\boldsymbol z-b_t\Bigl(\frac{db_t}{dt}-\frac{b_t}{a_t}\frac{da_t}{dt}\Bigr)\nabla\log p_t(\boldsymbol z)
=\nabla\Bigl[\frac{1}{2a_t}\frac{da_t}{dt}\|\boldsymbol z\|^2-b_t\Bigl(\frac{db_t}{dt}-\frac{b_t}{a_t}\frac{da_t}{dt}\Bigr)\log p_t(\boldsymbol z)\Bigr].
$$
<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：梯度场是同一路径下最省力的速度</div>

维持同一条密度路径的速度场有无穷多个，它们只差一个不改变密度的部分；去掉这部分，剩下的梯度场唯一、平均动能最小。Gaussian 路径下，Flow Matching 与 diffusion 学到的边缘速度正是这个梯度场。[第 8 章](/notes/diffusion-theory/07-coupling-ot-reflow/#sec-ot-straight-not-optimal)会看到，这还不等于 OT：OT 另外要求每条轨迹是匀速直线。

</div>

所以"再加约束"至少有两种办法：一是在所有候选中取动能最小的梯度场；二是直接规定每个样本怎样从初值走到当前状态，由映射求出速度。第 4 章采用第二种，[规定仿射映射](/notes/diffusion-theory/04-learning-the-flow/#sec-gaussian-affine-flow)；由上面的计算，独立 Gaussian 噪声下两种办法得到同一个边缘速度场。

<a id="sec-ch3-open-problems"></a>

## 5. 留给下一章的问题

本章最后把通往 Flow Matching 的几条线索放在一起。

1. <strong>likelihood 训练太贵。</strong> 用最大似然训练 CNF，每次参数更新都要对每份数据解整条 ODE、积分 divergence，并让梯度穿过求解器（[§3.4](#sec-cnf-mle-cost)）。
2. <strong>反过来可以算。</strong> 若先指定一条从 $p_0$ 到 $p_{\mathrm{data}}$ 的密度路径，就能求出产生它的速度场；Gaussian 情形下这个速度场有闭式（[§4.1](#eq-18)）。有了速度场，训练就只是在单个时刻做回归，不必解 ODE。
3. <strong>只给路径还不够。</strong> 同一条密度路径可以由不同的速度场产生（[§4.2](#sec-density-rotation)），要确定回归哪一个，必须再加约束：取动能最小的梯度场，或规定每个样本从初值到当前状态的映射形式。
4. <strong>真实数据没有闭式。</strong> Gaussian 算例能写出 $p_t$ 和速度场，是因为数据分布本身是 Gaussian；真实数据只有样本，$p_t$ 与它的速度场都写不出来。

[第 4 章](/notes/diffusion-theory/04-learning-the-flow/)正是沿这几条线索构造 Flow Matching：用固定数据端点的条件路径（例如 Gaussian 条件路径）混合出 $p_t$，第 3 点的约束由条件路径的仿射形式给出；再证明回归可算的条件速度，与回归写不出的边缘速度有相同的梯度，从而解决第 4 点。
