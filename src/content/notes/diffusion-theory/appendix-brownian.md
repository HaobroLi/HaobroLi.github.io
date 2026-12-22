---
book: "diffusion-theory"
order: 17
title: "附录：布朗运动、Itô 积分与 Fokker–Planck 方程"
group: "appendix"
prevSlug: "appendix-method-recipes"
prevTitle: "附录：原论文配方与离散时间实现（选读）"
nextSlug: "appendix-continuity"
nextTitle: "附录：连续性方程与沿轨迹求导"
---

本附录从标准 Wiener 过程的定义出发，说明随机轨迹为什么需要不同于普通微积分的积分与链式法则。顺序是：先算离散网格上的平方增量和，引出二次变差与左端点 Itô 积分；再用二阶 Taylor 展开得到 Itô 公式与 Fokker–Planck 方程。每一步都先写有限分割上的求和与均方极限，再给出对应的微分简记。多维公式与[第 5 章连续 diffusion](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-4-2)一一对应。

<a id="sec-brownian"></a>
## 1. Wiener 过程

<a id="sec-definition"></a>
### 1.1. 定义

一维标准 Wiener 过程记作 $w(t)$，由下面三条性质刻画。

<div class="note-env note-env-definition">
<div class="note-env-title">定义：Wiener 过程</div>

<strong>定义。</strong> 设 $w(t)\in\mathbb R$ 表示随时间 $t\ge0$ 变化的随机位置。若随机过程 $w(t)$ 满足以下三条性质，则称其为标准 Wiener 过程（或标准 Brownian motion）：

1. $w(0)=0$ 以概率 $1$ 成立。
2. 样本路径 $t\mapsto w(t)$ 以概率 $1$ 连续。
3. 过程 $w$ 具有独立增量，且对任意 $0\le s<t$，增量服从正态分布 $w(t)-w(s)\sim\mathcal N(0,t-s)$。

其中“独立增量”是指在任意有限个互不重叠的时间区间上，过程产生的增量彼此相互独立。给定任意有限时间网格 $0=t_0<t_1<\cdots<t_N$，我们可以独立抽取各段高斯增量 $d_k\sim\mathcal N(0,t_{k+1}-t_k)$ 并依次累加，从而得到各网格时刻的位置 $w(t_k)$。在本附录后续推导中，固定时间划分 $\pi$ 后，期望符号 $\mathbb E[\cdot]$ 均表示对这些独立高斯增量 $d_k\sim\mathcal N(0,\delta_k)$ 求数学期望（当涉及一般随机微分方程时，则同时对独立抽取的初始状态与各步高斯增量求期望）。

</div>

<a id="sec-properties"></a>
### 1.2. 由定义推出的性质

在定义第 3 条的增量分布中取起点 $s=0$，并结合第 1 条 $w(0)=0$，可得任意时刻 $t$ 的边缘分布、均值与方差：

<a id="eq-77"></a>

$$
\begin{gathered}
w(t)=w(t)-w(0)\sim\mathcal N(0,t),\\
\mathbb E_{w(t)\sim\mathcal N(0,t)}[w(t)]=0,\qquad
\mathbb E_{w(t)\sim\mathcal N(0,t)}[w(t)^2]=\operatorname{Var}(w(t))=t.
\end{gathered}
$$
接下来计算两个时刻 $0\le s<t$ 之间状态的协方差。我们将 $w(t)$ 拆写为 $w(s)+[w(t)-w(s)]$，由于区间 $[0,s]$ 与 $[s,t]$ 互不重叠，增量 $w(t)-w(s)$ 与 $w(s)=w(s)-w(0)$ 相互独立，因此：

<a id="eq-covariance"></a>
<a id="eq-3"></a>

$$
\begin{aligned}
\operatorname{Cov}(w(t),w(s))
&=\mathbb E\big[(w(t)-\mathbb E[w(t)])(w(s)-\mathbb E[w(s)])\big]\\
&=\mathbb E[w(t)w(s)]-\mathbb E[w(t)]\mathbb E[w(s)]=\mathbb E[w(t)w(s)]\\
&=\mathbb E\big[(w(s)+w(t)-w(s))w(s)\big]\\
&=\mathbb E[w(s)^2]+\mathbb E[(w(t)-w(s))w(s)]\\
&=\mathbb E[w(s)^2]+\mathbb E[w(t)-w(s)]\mathbb E[w(s)]=s+0\cdot0=s.
\end{aligned}
$$
交换 $s$ 与 $t$ 的大小顺序，并合并 $s=t$ 的情形，即可得到任意两个时刻 $s,t\ge0$ 的协方差公式 $\operatorname{Cov}(w(t),w(s))=\min(t,s)$。

<a id="sec-smooth"></a>
## 2. 光滑函数的二次变差为零

为了看清二阶 Taylor 展开中的平方项在网格加密取极限时是否会留下非零贡献，我们需要先考察将许多小区间上的平方增量累加起来会得到什么极限。本节先对一阶连续可微的普通光滑函数计算这一平方增量和，以此作为后续对比 Brownian 路径的参照基准。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：光滑函数的二次变差</div>

<strong>定理一。</strong> 取闭区间 $[0,T]$ 的确定性划分 $\pi$，记第 $k$ 段子区间的步长为 $\delta_k=t_{k+1}-t_k$，最大步长为 $\Delta=\max_k\delta_k$：

<a id="eq-partition"></a>
<a id="eq-46"></a>

$$
\begin{gathered}
\pi:\quad 0=t_0<t_1<\cdots<t_N=T,\\
\delta_k=t_{k+1}-t_k,\qquad
\Delta=\max_{0\le k\le N-1}\delta_k,\qquad
\sum_{k=0}^{N-1}\delta_k=T.
\end{gathered}
$$
若确定性函数 $f\in C^1[0,T]$（即 $f$ 在 $[0,T]$ 上具有连续的一阶导数），则其平方增量和随最大步长 $\Delta\to0$ 趋于零，即光滑函数的二次变差为零：

<a id="eq-smooth-sum"></a>
<a id="eq-47"></a>

$$
Q_\pi(f)=\sum_{k=0}^{N-1}[f(t_{k+1})-f(t_k)]^2
\longrightarrow0,\qquad \Delta\to0.
$$
</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 对每个子区间 $[t_k,t_{k+1}]$ 应用微分中值定理，存在内部点 $\xi_k\in(t_k,t_{k+1})$ 使得：

<a id="eq-48"></a>

$$
f(t_{k+1})-f(t_k)=\left.\frac{df(t)}{dt}\right|_{t=\xi_k}(t_{k+1}-t_k)=\left.\frac{df(t)}{dt}\right|_{t=\xi_k}\delta_k.
$$
由于导函数 $\frac{df}{dt}$ 在有界闭区间 $[0,T]$ 上连续，其绝对值存在有限最大值 $M=\max_{0\le t\le T}\left|\frac{df(t)}{dt}\right|<\infty$。将上式代入 $Q_\pi(f)$ 并逐项放缩：

<a id="eq-smooth-bound"></a>
<a id="eq-49"></a>

$$
\begin{aligned}
0\le Q_\pi(f)
&=\sum_{k=0}^{N-1}[\left.\frac{df(t)}{dt}\right|_{t=\xi_k}\delta_k]^2
=\sum_{k=0}^{N-1}[\left.\frac{df(t)}{dt}\right|_{t=\xi_k}]^2\delta_k^2\\
&\le M^2\sum_{k=0}^{N-1}\delta_k^2
\le M^2\Delta\sum_{k=0}^{N-1}\delta_k=M^2T\Delta\longrightarrow0.
\end{aligned}
$$
由此证得当 $\Delta\to0$ 时 $Q_\pi(f)\to0$，即连续可微函数的二次变差为零。

</div>

<a id="sec-qv"></a>
## 3. Brownian 的二次变差为 $T$

对于光滑路径，单步增量 $f(t_{k+1})-f(t_k)$ 与步长 $\delta_k$ 同阶，平方后变为 $\delta_k^2$ 阶，因此累加后随 $\Delta\to0$ 趋于零。而在 Brownian 运动中，单步增量 $d_k$ 的标准差为 $\sqrt{\delta_k}$，其平方 $d_k^2$ 的期望恰好等于一阶步长 $\delta_k$，因此整条区间上的平方增量和会累积成有限非零量。下面我们通过计算平方增量和 $Q_\pi$ 偏离区间总长度 $T$ 的均方误差，严格证明 $Q_\pi$ 在均方意义下收敛于确定常数 $T$。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：Brownian 的二次变差</div>

<strong>定理二。</strong> 取闭区间 $[0,T]$ 的确定性划分 $\pi$，记步长为 $\delta_k=t_{k+1}-t_k$，最大步长为 $\Delta=\max_k\delta_k$，并记第 $k$ 段子区间上的 Brownian 增量为：

<a id="eq-increment"></a>
<a id="eq-78"></a>

$$
d_k=w(t_{k+1})-w(t_k),\qquad d_k\sim\mathcal N(0,\delta_k).
$$
由 Wiener 过程的独立增量性质，各段增量 $d_0,\ldots,d_{N-1}$ 相互独立。定义 Brownian 运动在划分 $\pi$ 上的平方增量和为：

<a id="eq-q-sum"></a>
<a id="eq-8"></a>

$$
Q_\pi=\sum_{k=0}^{N-1}[w(t_{k+1})-w(t_k)]^2
=\sum_{k=0}^{N-1}d_k^2
$$
当最大步长 $\Delta\to0$ 时，随机变量 $Q_\pi$ 均方收敛于确定常数 $T$，即：

<a id="eq-79"></a>

$$
\lim_{\Delta\to0}\mathbb E[(Q_\pi-T)^2]=0.
$$
这表明随着时间网格不断加密，平方增量的总和稳定在区间长度 $T$ 上。

</div>

<span style="color: #B52B2B;">这里我们先对单条随机路径累加各段的平方增量得到 $Q_\pi$，再对所有随机路径计算偏差平方的数学期望 $\mathbb E[(Q_\pi-T)^2]$；证明 $\mathbb E[(Q_\pi-T)^2]\to0$ 意味着当网格足够细时，不仅 $Q_\pi$ 的平均值等于 $T$，而且 $Q_\pi$ 围绕 $T$ 的随机波动方差也趋于零。</span>这一收敛性质称为均方收敛（或 $L^2$ 收敛，记作 $Q_\pi\xrightarrow{L^2}T$）；确定性划分下的对应证明可参见 [MIT Quadratic Variation，Theorem 2](https://ocw.mit.edu/courses/15-070j-advanced-stochastic-processes-fall-2013/ead1ddea0e6f0454a87c0d88e2553fee_MIT15_070JF13_Lec8.pdf)。

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 首先由 $d_k\sim\mathcal N(0,\delta_k)$ 可知 $\mathbb E[d_k^2]=\delta_k$，因此偏差 $Q_\pi-T$ 的一阶期望为零：

<a id="eq-80"></a>

$$
\begin{aligned}
\mathbb E[Q_\pi-T]
&=\mathbb E\left[\sum_{k=0}^{N-1}d_k^2-\sum_{k=0}^{N-1}\delta_k\right]\\
&=\sum_{k=0}^{N-1}(\mathbb E[d_k^2]-\delta_k)
=\sum_{k=0}^{N-1}(\delta_k-\delta_k)=0.
\end{aligned}
$$
接下来计算偏差的二阶矩 $\mathbb E[(Q_\pi-T)^2]$。将 $\sum_{k=0}^{N-1}(d_k^2-\delta_k)$ 的平方展开为双重求和，并分离对角项与非对角交叉项：

<a id="eq-qv-double-sum"></a>
<a id="eq-50"></a>

$$
\begin{aligned}
\mathbb E[(Q_\pi-T)^2]
&=\mathbb E\left[\left(\sum_{k=0}^{N-1}(d_k^2-\delta_k)\right)^2\right]\\
&=\mathbb E\left[\left(\sum_{i=0}^{N-1}(d_i^2-\delta_i)\right)
\left(\sum_{j=0}^{N-1}(d_j^2-\delta_j)\right)\right]\\
&=\sum_{i=0}^{N-1}\sum_{j=0}^{N-1}
\mathbb E[(d_i^2-\delta_i)(d_j^2-\delta_j)]\\
&=\sum_{k=0}^{N-1}\mathbb E[(d_k^2-\delta_k)^2]
+2\sum_{0\le i<j\le N-1}\mathbb E[(d_i^2-\delta_i)(d_j^2-\delta_j)].
\end{aligned}
$$
当 $i\ne j$ 时，由于 $d_i$ 与 $d_j$ 相互独立，$d_i^2-\delta_i$ 与 $d_j^2-\delta_j$ 也相互独立，故交叉项的期望等于各自期望的乘积：

<a id="eq-51"></a>

$$
\mathbb E[(d_i^2-\delta_i)(d_j^2-\delta_j)]
=\mathbb E[d_i^2-\delta_i]\,\mathbb E[d_j^2-\delta_j] =(\delta_i-\delta_i)(\delta_j-\delta_j)=0.
$$
对于剩下的对角项，将平方展开可得：

<a id="eq-81"></a>

$$
\mathbb E[(d_k^2-\delta_k)^2]
=\mathbb E[d_k^4]-2\delta_k\mathbb E[d_k^2]+\delta_k^2.
$$
为了求出高斯随机变量 $d_k\sim\mathcal N(0,\delta_k)$ 的四阶矩 $\mathbb E[d_k^4]$，记其概率密度函数为 $p_k(x)$，并对 $p_k(x)$ 求关于 $x$ 的一阶导数：

<a id="eq-82"></a>

$$
p_k(x)=\frac{1}{\sqrt{2\pi\delta_k}}e^{-x^2/(2\delta_k)},\qquad \frac{dp_k(x)}{dx}=-\frac{x}{\delta_k}p_k(x),\qquad
xp_k(x)=-\delta_k\frac{dp_k(x)}{dx}.
$$
将四阶矩积分 $\int_{-\infty}^{\infty}x^4p_k(x)\,dx$ 中的因子 $xp_k(x)$ 替换为 $-\delta_k\frac{dp_k(x)}{dx}$，再执行分部积分：

<a id="eq-gaussian-fourth"></a>
<a id="eq-52"></a>

$$
\begin{aligned}
\mathbb E[d_k^4]
&=\int_{-\infty}^{\infty}x^4p_k(x)\,dx
=-\delta_k\int_{-\infty}^{\infty}x^3\frac{dp_k(x)}{dx}\,dx\\
&=-\delta_k[x^3p_k(x)]_{-\infty}^{\infty}
+3\delta_k\int_{-\infty}^{\infty}x^2p_k(x)\,dx\\
&=0+3\delta_k\mathbb E[d_k^2]=3\delta_k^2.
\end{aligned}
$$
上式中边界项因指数衰减 $x^3e^{-x^2/(2\delta_k)}\to0$（当 $x\to\pm\infty$ 时）而等于零，积分项则由 $\mathbb E[d_k^2]=\delta_k$ 给出 $3\delta_k^2$。将其代回式 [(81)](#eq-81)，可得单步平方增量的方差为：

<a id="eq-10"></a>

$$
\mathbb E[(d_k^2-\delta_k)^2]
=3\delta_k^2-2\delta_k\cdot\delta_k+\delta_k^2=2\delta_k^2.
$$
将所有对角项相加并用最大步长 $\Delta=\max_{0\le k\le N-1}\delta_k$ 放缩：

<a id="eq-qv-mse"></a>
<a id="eq-11"></a>

$$
\begin{aligned}
\mathbb E[(Q_\pi-T)^2]
&=\sum_{k=0}^{N-1}\mathbb E[(d_k^2-\delta_k)^2]
=2\sum_{k=0}^{N-1}\delta_k^2\\
&\le2\left(\max_{0\le k\le N-1}\delta_k\right)
\sum_{k=0}^{N-1}\delta_k=2T\Delta\longrightarrow0.
\end{aligned}
$$
由此证得当 $\Delta\to0$ 时 $Q_\pi\xrightarrow{L^2}T$。

</div>

<span style="color: #B52B2B;">光滑函数的平方增量和随网格加密趋于零，而 Brownian 运动的平方增量和在均方意义下收敛于时间长度 $T$；因此在后续推导随机积分与二阶 Taylor 展开时，二阶平方项 $(dw_t)^2$ 会保留下来成为一阶时间项 $dt$。</span>这也解释了为何 Brownian 样本路径虽然以概率 $1$ 处处连续，却以概率 $1$ 处处不可微（处处不可微的完整证明可参见 [MIT Quadratic Variation，Proposition 1](https://ocw.mit.edu/courses/15-070j-advanced-stochastic-processes-fall-2013/ead1ddea0e6f0454a87c0d88e2553fee_MIT15_070JF13_Lec8.pdf)）。

<a id="sec-differentials"></a>
## 4. 怎样理解微分记号

得到平方增量和的均方极限后，我们进一步说明微分简记式 $(dw_t)^2=dt$ 所对应的精确求和运算。在正文与本附录中，$dw_t$ 表示无穷小 Brownian 增量，$w_t$ 与 $w(t)$ 表示同一个随机过程。在有限时间划分 $\pi$ 中，单步 Brownian 增量为 $d_k=w(t_{k+1})-w(t_k)$，单步时间步长为 $\delta_k=t_{k+1}-t_k$。由上一节的计算可知，单步平方增量 $d_k^2$ 的均值与方差分别为：

<a id="eq-83"></a>

$$
\mathbb E[d_k^2]=\delta_k,\qquad \operatorname{Var}(d_k^2)
=\mathbb E[d_k^4]-(\mathbb E[d_k^2])^2
=3\delta_k^2-\delta_k^2=2\delta_k^2.
$$
为了看清每一步的随机波动，令标准化随机变量 $z_k=d_k/\sqrt{\delta_k}$。由 $d_k\sim\mathcal N(0,\delta_k)$ 及独立增量性质可知，$z_0,\ldots,z_{N-1}$ 是相互独立的标准正态随机变量，且每一步的增量与平方增量可精确写为：

<a id="eq-increment-random-factor"></a>

$$
d_k=\sqrt{\delta_k}\,z_k,\qquad z_k\sim\mathcal N(0,1),\qquad d_k^2=\delta_k+\delta_k(z_k^2-1).
$$
其中 $\sqrt{\delta_k}$ 给出增量的时间尺度，$z_k$ 给出单步跳跃的随机方向与倍数；平方后，$\delta_k(z_k^2-1)$ 即为单步 $d_k^2$ 偏离确定步长 $\delta_k$ 的零均值随机涨落。在单个子区间上，该涨落相对于步长 $\delta_k$ 的均方比例保持为常数 $2$：

<a id="eq-single-step"></a>
<a id="eq-15"></a>

$$
\mathbb E\left[\left(\frac{d_k^2-\delta_k}{\delta_k}\right)^2\right]
=\mathbb E[(z_k^2-1)^2]=\frac{2\delta_k^2}{\delta_k^2}=2.
$$
然而，当我们把整条时间区间上的所有小步累加起来时，由于不同步的零均值涨落 $\delta_k(z_k^2-1)$ 彼此独立，正负偏差在求和中相互抵消。根据[二次变差定理的均方误差公式](#eq-qv-mse)，累加后的总涨落均方值随 $\Delta\to0$ 趋于零：

<a id="eq-accumulated-square-error"></a>

$$
Q_\pi=\sum_{k=0}^{N-1}d_k^2
=T+\sum_{k=0}^{N-1}\delta_k(z_k^2-1),\qquad \mathbb E[(Q_\pi-T)^2]
=2\sum_{k=0}^{N-1}\delta_k^2\le2T\Delta\longrightarrow0.
$$
也就是说，在积分求和并取网格加密极限的过程中，将每一段的 $d_k^2$ 替换为确定步长 $\delta_k$ 所产生的累积均方误差收敛于零。我们将这一求和极限规则简记为微分乘法公式：

<a id="eq-ito-products"></a>
<a id="eq-84"></a>

$$
(dw_t)^2=dt.
$$
<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：能替换的是累加后的极限</div>

<span style="color: #B52B2B;">在随机积分或二阶 Taylor 展开中，我们将所有小时间步的项累加后再令最大步长 $\Delta\to0$；由于用时间步长 $\delta_k$ 替换平方增量 $d_k^2$ 后的累加误差在均方意义下趋于零，$(dw_t)^2$ 在积分求和中可直接替换为 $dt$，而单步增量 $d_k=\sqrt{\delta_k}z_k$ 本身仍保持正负对称的高斯随机性。</span>

</div>

更一般地，将区间 $[0,t]$ 上平方增量和的均方极限记为 $[w]_t$（称为 Brownian 运动的二次变差过程），将[定理二](#sec-qv)中的终点 $T$ 替换为任意时刻 $t$，即有：

<a id="eq-quadratic-variation-process"></a>

$$
[w]_t=t,\qquad d[w]_t=dt.
$$
注意区分二次变差的微分 $d[w]_t=(dw_t)^2=dt$ 与平方过程 $w_t^2$ 的随机微分 $d(w_t^2)$（后者还包含随机积分项 $2w_t\,dw_t$，见下文[式 (60)](#eq-w-square)）。同样需要注意，对[单步平方增量](#eq-increment-random-factor)开平方得到的是带绝对值的随机模长：

<a id="eq-square-root-increment"></a>

$$
\sqrt{d_k^2}=|d_k|=\sqrt{\delta_k}\,|z_k|.
$$
若忽略正负号与随机因子 $z_k$ 而将单步增量替换为正数 $\sqrt{\delta_k}$，则在均匀网格 $\delta_k=T/N$ 上求和会发散到无穷大，而真实的 Brownian 增量求和则首尾相消为有限终点 $w(T)$：

<a id="eq-square-root-sum"></a>

$$
\sum_{k=0}^{N-1}\sqrt{\delta_k}
=N\sqrt{T/N}=\sqrt{NT}\longrightarrow\infty,\qquad \sum_{k=0}^{N-1}d_k=w(T)-w(0)=w(T).
$$
因此，简记式 $(dw_t)^2=dt$ 专门表示二阶平方增量和的极限替换规则（其在积分中的具体作用见下文 [Intuition 框](#intuition-qv-limit)）。至于更高阶的时间平方和 $\sum_k\delta_k^2$ 以及时间步长与 Brownian 增量的交叉乘积和 $\sum_k\delta_k d_k$，由 Cauchy–Schwarz 不等式可知它们在 $\Delta\to0$ 时均收敛于零：

<a id="eq-54"></a>

$$
\sum_{k=0}^{N-1}\delta_k^2\le T\Delta\longrightarrow0,\qquad \left|\sum_{k=0}^{N-1}\delta_kd_k\right|^2
\le\left(\sum_{k=0}^{N-1}\delta_k^2\right)
\left(\sum_{k=0}^{N-1}d_k^2\right)
\le T\Delta Q_\pi\xrightarrow{\mathbb P}0.
$$
其中 $\xrightarrow{\mathbb P}$ 表示依概率收敛。我们将这两条高阶项消失的求和极限简记为：

<a id="eq-85"></a>

$$
(dt)^2=0,\qquad dt\,dw_t=0.
$$
（同样注意 $(dt)^2$ 表示单步时间增量的平方 $\delta_k^2$，而确定性函数 $t^2$ 的普通微分为 $d(t^2)=2t\,dt$。）

<a id="sec-integral"></a>
## 5. Itô 积分

分析完二阶平方项的求和极限后，我们来定义 Taylor 展开中的一阶随机积分项 $\int_0^T f(t)\,dw_t$。在每个小区间 $[t_k,t_{k+1}]$ 上，被积过程取左端点 $t_k$ 处的值 $f(t_k)$ 与该区间的 Brownian 增量 $d_k=w(t_{k+1})-w(t_k)$ 相乘；由于 $f(t_k)$ 仅依赖截至 $t_k$ 的历史信息，它与未来增量 $d_k$ 相互独立，从而保证每一小步乘积的期望为零。

<div class="note-env note-env-definition">
<div class="note-env-title">定义：Itô 积分</div>

<strong>定义。</strong> 设随机过程 $f(t)$ 关于 Brownian 运动的历史信息是非预见的（non-anticipating / adapted），即对任意时刻 $t$，$f(t)$ 仅由截至时刻 $t$ 的 Brownian 路径决定，且满足均方连续与平方可积条件 $\mathbb E\int_0^T f(t)^2\,dt<\infty$。定义 $f(t)$ 在 $[0,T]$ 上的 Itô 随机积分为左端点黎曼和的均方极限：

<a id="eq-integral-definition"></a>
<a id="eq-56"></a>

$$
\int_0^T f(t)\,dw_t
=\lim_{\Delta\to0}^{L^2}\sum_{k=0}^{N-1}
f(t_k)[w(t_{k+1})-w(t_k)].
$$
</div>

<span style="color: #B52B2B;">非预见性要求第 $k$ 步的被积系数 $f(t_k)$ 只能使用截至左端点 $t_k$ 已观测到的路径信息，而不能依赖尚未发生的未来增量 $d_k=w(t_{k+1})-w(t_k)$；正是由于在左端点 $t_k$ 取值，$f(t_k)$ 与 $d_k$ 的乘积才具有零均值性质，若改取右端点 $f(t_{k+1})$ 则会因二次变差非零而改变积分结果。</span>

我们以典型积分 $\int_0^T w_t\,dw_t$ 为例进行具体计算。利用代数恒等式 $w(t_{k+1})=w(t_k)+d_k$，将相邻两个网格时刻的平方差展开：

<a id="eq-22"></a>

$$
w(t_{k+1})^2-w(t_k)^2
=[w(t_k)+d_k]^2-w(t_k)^2=2w(t_k)d_k+d_k^2.
$$
将 $2w(t_k)d_k$ 移至等式左端，并对 $k=0,\ldots,N-1$ 求和：

<a id="eq-left-sum"></a>
<a id="eq-23"></a>

$$
\begin{aligned}
\sum_{k=0}^{N-1}w(t_k)d_k
&=\frac12\sum_{k=0}^{N-1}
[w(t_{k+1})^2-w(t_k)^2-d_k^2]\\
&=\frac12\sum_{k=0}^{N-1}[w(t_{k+1})^2-w(t_k)^2]
-\frac12\sum_{k=0}^{N-1}d_k^2\\
&=\frac12[w(T)^2-w(0)^2]-\frac12Q_\pi
=\frac12w(T)^2-\frac12Q_\pi.
\end{aligned}
$$
上式右端第一项通过裂项相消并代入 $w(0)=0$ 直接化为 $\frac12w(T)^2$；第二项中的 $Q_\pi=\sum_{k=0}^{N-1}d_k^2$ 在 $\Delta\to0$ 时由[定理二](#sec-qv)均方收敛于 $T$。因此，对两端取 $L^2$ 极限即可精确求出该 Itô 积分：

<a id="eq-ito-integral"></a>
<a id="eq-24"></a>

$$
\int_0^T w_t\,dw_t
=\lim_{\Delta\to0}^{L^2}\sum_{k=0}^{N-1}w(t_k)d_k
=\frac12w(T)^2-\frac12T.
$$
<span style="color: #B52B2B;">普通微积分中 $\int_0^T x\,dx=\frac12x(T)^2$，而 Itô 积分 $\int_0^T w_t\,dw_t=\frac12w(T)^2-\frac12T$ 额外多出了修正项 $-\frac12T$，这一项恰好来自平方增量和 $Q_\pi\to T$。</span>将式 [(24)](#eq-24) 移项整理，即可写出 $w_t^2$ 的积分形式与随机微分形式：

<a id="eq-w-square"></a>
<a id="eq-60"></a>

$$
w(T)^2=2\int_0^T w_t\,dw_t+T,\qquad d(w_t^2)=2w_t\,dw_t+dt.
$$
<a id="intuition-qv-limit"></a>

<div class="note-env note-env-intuition">
<div class="note-env-title">Intuition：平方项为什么留下一个时间项</div>

<strong>Intuition：平方项为什么留下一个时间项。</strong> 上述计算清晰地展示了平方增量如何在积分极限中转化为时间项。在每个子区间 $[t_k,t_{k+1}]$ 上，展开平方差可得精确代数恒等式：

<a id="eq-intuition-increment"></a>

$$
w(t_{k+1})^2-w(t_k)^2=2w(t_k)d_k+d_k^2.
$$
对所有子区间求和后，左端裂项相消为终点平方 $w(T)^2$：

<a id="eq-intuition-finite"></a>

$$
w(T)^2=2\sum_kw(t_k)d_k+Q_\pi,\qquad Q_\pi=\sum_kd_k^2.
$$
当最大步长 $\Delta\to0$ 时，右端第一项左端点和收敛为 Itô 积分 $2\int_0^T w_t\,dw_t$，第二项平方增量和 $Q_\pi$ 由[二次变差定理](#eq-qv-mse)均方收敛为区间长度 $T$，从而得到积分恒等式：

<a id="eq-intuition-integral"></a>

$$
w(T)^2=2\int_0^T w_t\,dw_t+T.
$$
将该积分恒等式缩写为无穷小微分记号，即为：

<a id="eq-intuition-differential"></a>

$$
d(w_t^2)=2w_t\,dw_t+dt.
$$
<span style="color: #B52B2B;">单个小步的平方增量 $d_k^2$ 依然是随机变量；但在整段区间上累加并取网格加密极限后，所有平方增量之和收敛于确定性的时间长度 $T$，从而在随机链式法则中留下了 $dt$ 修正项。</span>

</div>

<a id="sec-ito-isometry"></a>
### 5.1. 均值、等距与 Gaussian 性

[第 5 章正文](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-ito-isometry)陈述了 Itô 积分的三条性质：均值为零、二阶矩等于 $\mathbb E\int_0^Th_t^2\,dt$、确定性被积函数给出 Gaussian。这里沿用本节记号：被积过程记作 $f(t)$，记 $f_k=f(t_k)$、$d_k=w(t_{k+1})-w(t_k)$、$\delta_k=t_{k+1}-t_k$，左端点和记作 $S_\pi=\sum_{k=0}^{N-1}f_kd_k$。

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 先算有限和的前两阶矩。$f_k$ 只依赖截至 $t_k$ 的路径，$d_k$ 是此后的增量，两者独立，所以

<a id="eq-ito-isometry-mean"></a>

$$
\mathbb E[f_kd_k]=\mathbb E[f_k]\,\mathbb E[d_k]=0,\qquad
\mathbb E[S_\pi]=\sum_{k=0}^{N-1}\mathbb E[f_kd_k]=0 .
$$
再展开平方：

<a id="eq-ito-isometry-square"></a>

$$
\mathbb E[S_\pi^2]
=\sum_{k=0}^{N-1}\mathbb E[f_k^2d_k^2]
+2\sum_{0\le j<k\le N-1}\mathbb E[f_jd_jf_kd_k].
$$
交叉项中 $j<k$，乘积 $f_jd_jf_k$ 只依赖截至 $t_k$ 的路径，与 $d_k$ 独立，所以 $\mathbb E[f_jd_jf_kd_k]=\mathbb E[f_jd_jf_k]\,\mathbb E[d_k]=0$。对角项同理分解为 $\mathbb E[f_k^2]\,\mathbb E[d_k^2]=\mathbb E[f_k^2]\,\delta_k$。于是

<a id="eq-ito-isometry-finite"></a>

$$
\mathbb E[S_\pi^2]=\mathbb E\left[\sum_{k=0}^{N-1}f_k^2\,\delta_k\right].
$$
网格加密时右端是 $\mathbb E\int_0^Tf(t)^2\,dt$ 的 Riemann 和。均方收敛保持一阶矩与二阶矩：若 $S_\pi\to S$ 在 $L^2$ 中成立，则 $|\mathbb E[S_\pi]-\mathbb E[S]|\le(\mathbb E[(S_\pi-S)^2])^{1/2}\to0$，且 $(\mathbb E[S_\pi^2])^{1/2}\to(\mathbb E[S^2])^{1/2}$。取极限即得均值为零与等距式。

若 $f$ 是确定性函数，$S_\pi$ 是独立 Gaussian $f_kd_k\sim\mathcal N(0,f_k^2\delta_k)$ 之和，因此 $S_\pi\sim\mathcal N(0,\sum_kf_k^2\delta_k)$。它的特征函数为 $\mathbb E[e^{\mathrm iuS_\pi}]=\exp(-\tfrac12u^2\sum_kf_k^2\delta_k)$。$L^2$ 收敛蕴含依分布收敛，特征函数逐点收敛到 $\exp(-\tfrac12u^2\int_0^Tf(t)^2dt)$，所以极限 $S\sim\mathcal N(0,\int_0^Tf(t)^2dt)$。$d$ 维情形对每个坐标分别使用这一结论：各坐标的积分只用到各自独立的 Brownian 坐标，因而相互独立，协方差为 $\int_0^Tf(t)^2dt\,\boldsymbol I_d$。

</div>

<a id="sec-ito"></a>
## 6. Itô 公式

[第 5 章正文的 Itô 公式](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-4-2)讨论了扩散系数 $g_t$ 仅依赖时间的情形。本节将漂移系数与扩散系数同时推广为状态与时间的函数，给出一般一维 Itô 公式的完整定理与证明。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：一般 Itô 公式</div>

<strong>定理。</strong> 固定有限时间 $T>0$，设 $w_t$ 为一维标准 Brownian 运动，标量随机过程 $y_t$ 是非预见的且满足随机微分方程：

<a id="eq-general-sde"></a>
<a id="eq-61"></a>

$$
dy_t=f(y_t,t)\,dt+g(y_t,t)\,dw_t,
$$
其中漂移系数 $f:\mathbb R\times[0,T]\to\mathbb R$ 与扩散系数 $g:\mathbb R\times[0,T]\to\mathbb R$ 均为确定性函数（输入顺序为状态在前、时间在后），且该 SDE 具有唯一连续解，相应的漂移积分与 Itô 积分均存在。设确定性函数 $\varphi:\mathbb R\times[0,T]\to\mathbb R$ 关于时间变量 $t$ 一阶连续可微、关于状态变量 $y$ 二阶连续可微，记复合过程为 $\varphi_t:=\varphi(y_t,t)$。下式中的偏导数均先关于独立自变量 $(y,t)$ 求导，再代入随机状态 $y=y_t$。则复合过程 $\varphi_t$ 的随机微分在普通一阶链式法则之外额外包含一项来自二次变差的二阶空间导数项：

<a id="eq-general-ito"></a>
<a id="eq-73"></a>

$$
d\varphi_t=\left(\frac{\partial \varphi}{\partial t}
+f\frac{\partial \varphi}{\partial y}
+\frac12g^2\frac{\partial^2\varphi}{\partial y^2}\right)dt
+g\frac{\partial \varphi}{\partial y}\,dw_t.
$$
</div>

计算偏导数时，$\frac{\partial\varphi}{\partial t}$ 固定 $y$，$\frac{\partial\varphi}{\partial y}$ 固定 $t$，求导完成后再代入 $(y_t,t)$。正文的公式是它在 $g$ 只依赖时间时的特例。

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

我们对光滑函数 $\varphi(y,t)$ 在每个小时间步上作二阶 Taylor 展开并累加取极限。按照[随机微分乘积的求和极限规则](#eq-ito-products)，将展开式至二阶微分项写出为：

<a id="eq-ito-taylor"></a>
<a id="eq-86"></a>

$$
d\varphi_t
=\frac{\partial \varphi}{\partial y}\,dy_t
+\frac{\partial \varphi}{\partial t}\,dt \quad+\frac12\frac{\partial^2\varphi}{\partial y^2}(dy_t)^2
+\frac{\partial^2\varphi}{\partial y\partial t}\,dy_t\,dt
+\frac12\frac{\partial^2\varphi}{\partial t^2}(dt)^2.
$$
上式是逐段 Taylor 展开求和后的简写。为了说明哪些项在网格极限下留下，把它落到有限网格上：记 $y_k=y_{t_k}$、$\Delta y_k=y_{t_{k+1}}-y_k$。对 $\varphi$ 在 $(y_k,t_k)$ 处作带余项的 Taylor 展开：

<a id="eq-ito-taylor-finite"></a>

$$
\begin{gathered}
\varphi(y_{t_{k+1}},t_{k+1})-\varphi(y_k,t_k)
=\frac{\partial \varphi}{\partial t}\delta_k+\frac{\partial \varphi}{\partial y}\Delta y_k
+\frac12\frac{\partial^2\varphi}{\partial y^2}(\Delta y_k)^2+R_k,\\
|R_k|\le\varepsilon_k\bigl(\delta_k+(\Delta y_k)^2\bigr).
\end{gathered}
$$
导数都在 $(y_k,t_k)$ 处取值；$\varepsilon_k$ 是 $\partial_t\varphi$ 与 $\partial_y^2\varphi$ 在 $(y_k,t_k)$ 与 $(y_{t_{k+1}},t_{k+1})$ 之间的最大变化量。对 $k$ 求和，左端相消为 $\varphi_T-\varphi_0$。右端前两项是左端点和，分别收敛到 $\int_0^T\partial_t\varphi\,dt$ 与 $\int_0^T\partial_y\varphi\,f\,dt+\int_0^T\partial_y\varphi\,g\,dw_t$；第三项的极限由下面的带权二次变差计算给出。余项满足

<a id="eq-ito-remainder"></a>

$$
\sum_{k=0}^{N-1}|R_k|\le\Bigl(\max_k\varepsilon_k\Bigr)\Bigl(T+\sum_{k=0}^{N-1}(\Delta y_k)^2\Bigr).
$$
路径 $t\mapsto y_t$ 连续，$\varphi$ 的二阶导数在路径所在的紧集上一致连续，所以 $\max_k\varepsilon_k\to0$；括号内的平方增量和收敛到有限的 $\int_0^Tg^2dt$。因此余项之和依概率趋于零。这里为使各期望有限，假设 $f,g$ 与 $\varphi$ 的相关导数有界；一般情形先用停时把过程截断在有界区域内，再令截断半径趋于无穷。

当扩散系数 $g(y,t)$ 与二阶偏导数随状态变化时，我们在每个子区间左端点 $t_k$ 冻结系数：记 $f_k=f(y_{t_k},t_k)$、$g_k=g(y_{t_k},t_k)$，则单步状态增量的一阶近似为 $f_k\delta_k+g_k d_k$。为了验证带有随机左端点系数的平方增量和 $\sum_{k=0}^{N-1}h_k d_k^2$ 仍可用 $\sum_{k=0}^{N-1}h_k\delta_k$ 替换，设 $h_k$ 为仅依赖截至 $t_k$ 历史信息的有界随机系数（满足 $|h_k|\le C$）。将 $h_k d_k^2$ 替换为 $h_k\delta_k$ 的单步误差为 $h_k(d_k^2-\delta_k)$。对于任意 $i<j$，先对截至 $t_j$ 的历史信息取条件期望：此时 $h_i(d_i^2-\delta_i)h_j$ 为已知量，而未来增量满足 $\mathbb E[d_j^2-\delta_j\mid\mathcal F_{t_j}]=0$，因此不同步之间的交叉项期望依然为零。沿用[定理二的双重求和展开](#eq-qv-double-sum)，可得带权平方误差的均方上界：

<a id="eq-weighted-square-error"></a>

$$
\mathbb E\left[\left(\sum_{k=0}^{N-1}h_k(d_k^2-\delta_k)\right)^2\right]
=2\sum_{k=0}^{N-1}\mathbb E[h_k^2]\,\delta_k^2 \le2C^2\sum_{k=0}^{N-1}\delta_k^2\le2C^2T\Delta\longrightarrow0.
$$
这说明即使二阶项的系数随已走过的随机路径变化，只要在每步左端点取值，将 $d_k^2$ 替换为 $\delta_k$ 的累积误差仍在均方意义下收敛于零。记 $f,g$ 为在 $(y_t,t)$ 处的取值，代入 $(dw_t)^2=dt$、$dt\,dw_t=0$ 与 $(dt)^2=0$ 展开 $(dy_t)^2$：

<a id="eq-general-sde-qv"></a>
<a id="eq-87"></a>

$$
\begin{aligned}
(dy_t)^2&=(f\,dt+g\,dw_t)^2
=f^2(dt)^2+2fg\,dt\,dw_t+g^2(dw_t)^2\\
&=f^2\cdot0+2fg\cdot0+g^2dt=g^2dt.
\end{aligned}
$$
同理，计算状态与时间的交叉微分项可得：

<a id="eq-88"></a>

$$
dy_t\,dt=(f\,dt+g\,dw_t)dt
=f(dt)^2+g\,dw_t\,dt=0.
$$
将 $dy_t=f\,dt+g\,dw_t$、$(dy_t)^2=g^2\,dt$、$dy_t\,dt=0$ 以及 $(dt)^2=0$ 一并代回 [Taylor 展开式](#eq-ito-taylor)并合并 $dt$ 项，即证得定理中的一般 Itô 公式。

</div>

<span style="color: #B52B2B;">由于 Brownian 运动的平方增量累加后保留了时间步长 $(dw_t)^2=dt$，Taylor 展开中的空间二阶导数项留下了 $\frac12g^2\frac{\partial^2\varphi}{\partial y^2}\,dt$，从而构成了随机微积分链式法则区别于普通微积分的核心修正项。</span>

我们可以将 $y_t=w_t$ 与 $\varphi(y,t)=y^2$ 代入定理进行验证。此时各系数与偏导数分别为：

<a id="eq-74"></a>

$$
dy_t=dw_t,\qquad f=0,\qquad g=1,\qquad \frac{\partial \varphi}{\partial y}=2y,\qquad
\frac{\partial^2\varphi}{\partial y^2}=2,\qquad
\frac{\partial \varphi}{\partial t}=0.
$$
代入式 [(73)](#eq-general-ito) 可得：

<a id="eq-75"></a>

$$
\begin{aligned}
d(w_t^2)=d\varphi_t
&=\left(0+0\cdot2y_t+\frac12\cdot1^2\cdot2\right)dt+1\cdot2y_t\,dw_t\\
&=dt+2y_t\,dw_t=dt+2w_t\,dw_t.
\end{aligned}
$$
所得结果与第 5 节[直接由黎曼和求出的积分恒等式](#eq-w-square)完全一致。

<a id="sec-general-integrand"></a>
### 6.1. 从特定积分到一般被积函数

利用一般 Itô 公式，我们可以将第 5 节的积分算例推广到任意连续可微函数 $h(w_t)$，给出通过原函数计算一维 Itô 积分的通用公式。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：一维 Itô 积分的计算式</div>

<strong>定理。</strong> 设确定性函数 $h:\mathbb R\to\mathbb R$ 一阶连续可微，$H:\mathbb R\to\mathbb R$ 为其原函数（即满足 $\frac{dH}{dx}=h$ 与 $\frac{d^2H}{dx^2}=\frac{dh}{dx}$），且满足平方可积条件 $\mathbb E\int_0^T h(w_t)^2\,dt<\infty$。则 $h(w_t)$ 的 Itô 积分等于原函数在两端点的差值减去二阶导数对应的半个时间积分：

<a id="eq-general-primitive"></a>

$$
\int_0^T h(w_t)\,dw_t
=H(w(T))-H(0)-\frac12\int_0^T \left.\frac{dh(x)}{dx}\right|_{x=w_t}\,dt.
$$
</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

在[一般 Itô 公式](#eq-general-ito)中取 $y_t=w_t$（即 $f=0,g=1$）与 $\varphi(y,t)=H(y)$，可得复合过程 $H(w_t)$ 的随机微分为：

<a id="eq-general-primitive-differential"></a>

$$
dH(w_t)=\left.\frac{dH(x)}{dx}\right|_{x=w_t}\,dw_t+\frac12\left.\frac{d^2H(x)}{dx^2}\right|_{x=w_t}\,dt
=h(w_t)\,dw_t+\frac12\left.\frac{dh(x)}{dx}\right|_{x=w_t}\,dt.
$$
将上式在区间 $[0,T]$ 上积分并代入 $w(0)=0$，可得：

<a id="eq-general-primitive-integral"></a>

$$
H(w(T))-H(0)=\int_0^T h(w_t)\,dw_t+\frac12\int_0^T \left.\frac{dh(x)}{dx}\right|_{x=w_t}\,dt.
$$
移项即证得定理中的积分计算式。

</div>

<span style="color: #B52B2B;">对 $h(w_t)$ 计算 Itô 积分时，除了牛顿—莱布尼茨公式中的原函数差 $H(w(T))-H(0)$ 外，还需减去修正积分 $\frac12\int_0^T \left.\frac{dh(x)}{dx}\right|_{x=w_t}\,dt$；这一项直接源于原函数 $H$ 二阶 Taylor 展开中的平方增量和。</span>特别地，取 $h(x)=x$、$H(x)=\frac12x^2$，即回到第 5 节的[式 (24)](#eq-ito-integral)。

<a id="sec-experiment"></a>
<a id="sec-ito-multid"></a>
### 6.2. 多维 Itô 公式

[第 5 章正文的多维 Itô 公式](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-140)取标量扩散系数：正文写作 $d\boldsymbol z_\tau=\boldsymbol f(\boldsymbol z_\tau,\tau)\,d\tau+g_\tau\,d\boldsymbol w_\tau$。本附录用 $t$ 表示过程时间、$\boldsymbol y_t$ 表示状态，即 $d\boldsymbol y_t=\boldsymbol f(\boldsymbol y_t,t)\,dt+g_t\,d\boldsymbol w_t$，$\boldsymbol w_t$ 的 $d$ 个坐标为相互独立的一维标准 Brownian 运动。

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 与一维证明相同，在网格 $0=t_0<\cdots<t_N=T$ 上对 $\varphi$ 作带余项的二阶 Taylor 展开并求和。时间一阶项、空间一阶项与余项的处理与一维完全相同，只需检查空间二阶项

<a id="eq-139"></a>

$$
\frac12\sum_{i,j=1}^d\partial_{z_iz_j}\varphi\,\Delta y_{k,i}\Delta y_{k,j},\qquad
\Delta y_{k,i}=f_i\,\delta_k+g_{t_k}\,d_{k,i}+(\text{高阶项}),
$$
其中 $d_{k,i}=w_{t_{k+1},i}-w_{t_k,i}$。展开乘积后，含 $\delta_k^2$ 与 $\delta_kd_{k,i}$ 的项与一维情形一样在求和后趋于零，剩下 $g_{t_k}^2\,d_{k,i}d_{k,j}$。

对角项 $i=j$：由一维的[带权二次变差](#eq-weighted-square-error)，$\sum_kh_kd_{k,i}^2$ 与 $\sum_kh_k\delta_k$ 的均方差趋于零，其中 $h_k=\frac12g_{t_k}^2\partial_{z_iz_i}\varphi$ 在左端点取值。

非对角项 $i\ne j$：$d_{k,i}$ 与 $d_{k,j}$ 独立且都与左端点系数 $h_k$ 独立，所以 $\mathbb E[h_kd_{k,i}d_{k,j}]=0$，$\mathbb E[(d_{k,i}d_{k,j})^2]=\delta_k^2$。不同步之间的交叉项按一维相同的方式先对较晚一步的增量取条件期望而为零，于是

<a id="eq-ito-offdiag"></a>

$$
\mathbb E\left[\left(\sum_{k=0}^{N-1}h_kd_{k,i}d_{k,j}\right)^2\right]
=\sum_{k=0}^{N-1}\mathbb E[h_k^2]\,\delta_k^2\le C^2T\max_k\delta_k\longrightarrow0 .
$$
所以二阶项的极限是 $\frac12\sum_i\int_0^Tg_t^2\partial_{x_ix_i}\varphi\,dt=\frac12\int_0^Tg_t^2\Delta\varphi\,dt$，即正文的多维 Itô 公式。

</div>

## 7. 用代码和数值图检查平方增量和

为了直观观察二次变差的收敛过程，我们在 [网格加密实验脚本](experiments/brownian_variation.py) 中对同一批 Brownian 样本路径在不同粗细的嵌套网格上计算平方增量和 $Q_\pi$。脚本先在最细网格（$N=4096$）上独立抽取高斯增量，再将相邻增量分组合并，从而构造出同一条连续路径在粗网格上的观测值，保证不同网格下的路径共享完全相同的随机走势与终点 $w(T)$。

对于步数 $N$ 的均匀网格，每步步长为 $\delta_k=T/N$。将其代入[定理二的均方误差精确公式](#eq-qv-mse)，可得任意步数 $N$ 下的理论均方误差（MSE）与均方根误差（RMSE）：

<a id="eq-grid-mse"></a>

$$
\begin{gathered}
\mathbb E[(Q_\pi-T)^2]=2\sum_{k=0}^{N-1}\left(\frac TN\right)^2
=2N\frac{T^2}{N^2}=\frac{2T^2}{N},\\
\mathrm{RMSE}=\sqrt{\mathbb E[(Q_\pi-T)^2]}=T\sqrt{\frac2N}.
\end{gathered}
$$
对独立采样的 $B$ 条样本路径，记第 $b$ 条路径在当前网格上的平方增量和为 $Q_\pi^{(b)}$，实验代码通过样本平均 $\frac1B\sum_{b=1}^B(Q_\pi^{(b)}-T)^2$ 估计均方误差，开平方后与理论曲线 $T\sqrt{2/N}$ 对照。实验中取总时长 $T=1$、路径条数 $B=2048$，并固定随机种子为 `20261023`。

<a id="fig-brownian"></a>

![Brownian 网格加密实验。(a) 同一条路径在两种网格上的显示，折线只连接已采样的点。(b) 三条固定路径的平方增量和 $Q_\pi$，虚线为 $T=1$；不同网格的结果可以从两侧接近 $T$，不要求单调。(c) 多条路径的实测均方根误差与理论值 $\sqrt{2/N}$ 比较。](/notes-assets/diff_theory/figures/brownian_variation.png)

<span style="color: #B52B2B;">评估均方收敛时，我们先在每条样本路径内部累加得到各自的 $Q_\pi^{(b)}$ 并计算偏差平方 $(Q_\pi^{(b)}-T)^2$，再跨路径求平均；随着网格步数 $N$ 增大，实测 RMSE 严格沿着理论曲线 $\sqrt{2/N}$ 衰减趋零。</span>下面给出该实验的核心 NumPy 代码：其中 `batch` 对应路径条数 $B$，`n` 对应网格区间数 $N$，`increments` 与 `values` 的形状分别为 `(B, N)` 与 `(B, N + 1)`，每行存储一条样本路径的离散增量 $d_k$ 与网格位置 $w(t_k)$。代码同时用 `assert_allclose` 检验了离散恒等式 $2\sum_k w(t_k)d_k+Q_\pi=w(T)^2$（对应[左端点求和式](#eq-left-sum)）以及右端点黎曼和与左端点黎曼和之差 $\sum_k w(t_{k+1})d_k-\sum_k w(t_k)d_k=Q_\pi$。

<a id="code-brownian"></a>

```python
import numpy as np

seed, batch, finest, T = 20261023, 2048, 4096, 1.0
rng = np.random.default_rng(seed)
# Each row is one path; all coarse grids sum these same fine increments.
dw = rng.normal(size=(batch, finest)) * np.sqrt(T / finest)
terminal = dw.sum(axis=1)
for n in [32, 128, 512, 2048, 4096]:
    h = T / n
    increments = dw.reshape(batch, n, finest // n).sum(axis=2)
    qv = (increments**2).sum(axis=1)
    values = np.concatenate([np.zeros((batch, 1)),
                             increments.cumsum(axis=1)], axis=1)
    left = (values[:, :-1] * increments).sum(axis=1)
    right = (values[:, 1:] * increments).sum(axis=1)
    np.testing.assert_allclose(values[:, -1], terminal, atol=1e-12)
    np.testing.assert_allclose(2 * left + qv, terminal**2, atol=1e-12)
    np.testing.assert_allclose(right - left, qv, atol=1e-12)

    mse = np.mean((qv - T)**2)
    expected_mse = 2 * T**2 / n
    print(f"N={n:4d}: MSE={mse:.6f}, theory={expected_mse:.6f}")
```

在仓库根目录下运行 `python experiments/brownian_variation.py --plot`，即可重新生成[数值核验报告](experiments/brownian_checks.json)及对应的矢量 PDF 与 PNG 配图。

<a id="sec-fpe"></a>
## 8. Fokker–Planck 方程

[第 5 章正文的推导](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-148)通过将测试函数代入 Itô 公式并分部积分，导出了扩散系数 $g_t$ 仅依赖时间时的 Fokker–Planck 密度演化方程，此时空间二阶项可直接提取出常数因子写成 $\frac12g_t^2\Delta p_t$。本节将扩散系数推广为同时依赖状态与时间的函数 $g(x,t)$，完整推导一般形式下的 Fokker–Planck 方程、概率通量与多维形式。

<a id="sec-fpe-general"></a>
### 8.1. 噪声依赖状态

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：状态依赖噪声的 Fokker–Planck 方程</div>

<strong>定理。</strong> 设一维随机过程 $y_t$ 满足随机微分方程：

<a id="eq-fpe-sde"></a>

$$
dy_t=f(y_t,t)\,dt+g(y_t,t)\,dw_t,
$$
其中漂移系数 $f:\mathbb R\times[0,T]\to\mathbb R$ 与扩散系数 $g:\mathbb R\times[0,T]\to\mathbb R$ 为确定性函数，$w_t$ 为一维标准 Brownian 运动。假设该 SDE 具有唯一连续的非预见解 $y_t$，且在每个时刻 $t$ 状态分布具有光滑概率密度 $p:[0,T]\times\mathbb R\to[0,\infty)$（记 $p_t(x):=p(t,x)$）。若 $p$、$fp$ 与 $g^2p$ 具有连续偏导数，积分与求导可交换顺序，且紧支光滑测试函数对应的随机积分平方可积（从而期望为零），则边缘密度 $p_t(x)$ 满足如下 Fokker–Planck 方程（其中二阶空间导数作用于乘积 $g(x,t)^2p_t(x)$ 整体）：

<a id="eq-fpe-generic"></a>

$$
\partial_tp_t=-\partial_x\big(fp_t\big)+\frac12\partial_{xx}\big(g^2p_t\big).
$$
</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

任取不显式依赖时间、二阶连续可微且具有紧支集（即仅在某有界区间内非零）的确定性测试函数 $\varphi:\mathbb R\to\mathbb R$。在[一般 Itô 公式](#eq-general-ito)中取 $s_t=y_t$、$\mu=f$、$\sigma=g$，可得 $\varphi(y_t)$ 的随机微分为：

<a id="eq-fpe-ito"></a>

$$
d\varphi(y_t)=\Big[f(x,t)\frac{d\varphi(x)}{dx}+\frac12g^2(x,t)\frac{d^2\varphi(x)}{dx^2}\Big]_{x=y_t}dt
+g(y_t,t)\left.\frac{d\varphi(r)}{dr}\right|_{r=y_t}\,dw_t.
$$
将上式从 $0$ 积分到 $t$ 并对两端取数学期望。由于 Itô 随机积分项的期望为零，交换积分与期望顺序后可得：

<a id="eq-fpe-expect"></a>

$$
\mathbb E[\varphi(y_t)]-\mathbb E[\varphi(y_0)]
=\int_0^t\mathbb E\Big[f(y_s,s)\left.\frac{d\varphi(r)}{dr}\right|_{r=y_s}+\frac12g^2(y_s,s)\left.\frac{d^2\varphi(x)}{dx^2}\right|_{x=y_s}\Big]ds.
$$
用边缘密度 $p_t(x)$ 写出期望的积分表达式，并对两端关于时间 $t$ 求导：

<a id="eq-fpe-timederiv"></a>

$$
\frac{d}{dt}\int\varphi(x)p_t(x)\,dx
=\int\Big[f(x,t)\frac{d\varphi(x)}{dx}+\frac12g^2(x,t)\frac{d^2\varphi(x)}{dx^2}\Big]p_t(x)\,dx.
$$
利用 $\varphi(x)$ 在有界区间外恒为零的性质（边界项消失），对右端第一项关于 $x$ 作一次分部积分，对右端第二项关于 $x$ 连续作两次分部积分：

<a id="eq-fpe-ibp"></a>

$$
\int f\frac{d\varphi}{dx}p_t\,dx=-\int\varphi\,\partial_x(fp_t)\,dx,\qquad \frac12\int g^2\frac{d^2\varphi}{dx^2}p_t\,dx=\frac12\int\varphi\,\partial_{xx}(g^2p_t)\,dx.
$$
注意第二个等式中，两次分部积分将 $\frac{d^2}{dx^2}$ 转移到了乘积 $g^2(x,t)p_t(x)$ 整体上。将上式代回式 [(114)](#eq-fpe-timederiv) 并移至等式左端，可得：

<a id="eq-fpe-weak"></a>

$$
\int\varphi\Big[\partial_tp_t+\partial_x(fp_t)-\frac12\partial_{xx}(g^2p_t)\Big]dx=0.
$$
由于该积分恒等式对任意紧支光滑测试函数 $\varphi$ 均成立，且方括号内的函数连续，由变分法基本引理可知方括号内的表达式在每个位置 $x$ 处恒等于零，即得定理中的 Fokker–Planck 方程。

</div>

为了与正文[扩散系数与状态无关的写法](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-148)对照，我们按莱布尼茨乘积求导法则展开二阶导数项 $\frac12\partial_{xx}(g^2p)$：

<a id="eq-fpe-expand"></a>

$$
\frac12\partial_{xx}(g^2p)
=\frac12g^2\frac{d^2p}{dx^2}+\frac{d(g^2)}{dx}\frac{dp}{dx}+\frac12\frac{d^2(g^2)}{dx^2}p.
$$
当扩散系数 $g$ 不依赖空间状态 $x$ 时，右端后两项导数为零，二阶项即简化为 $\frac12g^2\frac{d^2p}{dx^2}$；而当 $g(x,t)$ 随状态 $x$ 变化时，则必须完整保留对 $g^2p_t$ 整体的二阶导数。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：噪声依赖状态时</div>

当扩散系数 $g(x,t)$ 依赖空间状态 $x$ 时，Fokker–Planck 方程中的二阶空间导数作用于乘积 $g^2(x,t)p_t(x)$ 整体，包含 $\frac{d(g^2)}{dx}$ 的一阶与二阶导数项；正文第 5 章能够将扩散项直接写为 $\frac12g_t^2\Delta p_t$，是因为所讨论的前向扩散过程满足 $g_t$ 与空间状态 $\boldsymbol x$ 无关。

</div>

<a id="sec-fpe-flux"></a>
### 8.2. 通量与边界条件

我们将 Fokker–Planck 方程右端的两项提取出一个公共的一阶空间导数 $-\partial_x$，即可将其改写为概率守恒（连续性方程）的形式：

<a id="eq-fpe-flux"></a>

$$
\partial_tp_t=-\partial_xJ(x,t),\qquad
J(x,t)=f(x,t)p_t(x)-\frac12\partial_x\big(g^2(x,t)p_t(x)\big).
$$
其中 $J(x,t)$ 称为概率通量（probability flux）：第一项 $f(x,t)p_t(x)$ 表示由确定性漂移场引起的定向搬运通量；第二项 $-\frac12\partial_x(g^2p_t)$ 表示由随机布朗扰动引起的扩散通量（特别地，当 $g$ 为常数且令扩散系数为 $D=g^2/2>0$ 时，扩散通量为 $-D\partial_xp_t$，即物理学中指向低密度区域的菲克扩散定律）。在全实轴 $\mathbb R$ 上对密度积分并对时间求导，当 $p_t(x)$ 与通量 $J(x,t)$ 在 $x\to\pm\infty$ 时衰减为零时，总概率保持守恒：

<a id="eq-fpe-mass"></a>

$$
\frac{d}{dt}\int p_t(x)\,dx=-J(+\infty,t)+J(-\infty,t)=0,
$$
若过程限制在有界闭区间 $[0,L]$ 上演化，则需要额外给定端点边界条件以确定唯一解：例如反射边界（无通量边界）要求两端满足 $J(0,t)=J(L,t)=0$，使得总概率在区间内部守恒。

<a id="sec-fpe-steady"></a>
### 8.3. 稳态与细致平衡

当漂移系数 $f(x)$ 与扩散系数 $g(x)>0$ 均不随时间变化（时间齐次）时，我们可以求解使 $\partial_tp_t=0$ 的平稳分布（稳态密度）$p_{\mathrm{eq}}(x)$。由 $\partial_tp_{\mathrm{eq}}=-\partial_x J(x)=0$ 可知稳态概率通量 $J(x)\equiv c$ 为空间常数。在一维全空间 $\mathbb R$ 上，由于无穷远处密度与通量衰减为零，必有常数 $c=0$，即稳态下任意位置处的净概率通量恒为零（细致平衡条件，detailed balance）。令 $J(x)=0$，可得关于 $p(x)$ 的一阶常微分方程：

<a id="eq-fpe-detailbalance"></a>

$$
fp=\frac12\frac{d(g^2p)}{dx}
\quad\Longrightarrow\quad
\frac{1}{g^2p}\frac{d(g^2p)}{dx}=\frac{2f}{g^2}.
$$
对上式两端关于 $x$ 积分，即可求得一维稳态密度的显式解析形式：

<a id="eq-fpe-stationary"></a>

$$
p_{\mathrm{eq}}(x)=\frac{C}{g^2(x)}
\exp\Big(\int_{x_0}^{x}\frac{2f(y)}{g^2(y)}\,dy\Big),
$$
当右端函数在全实轴上可积时，选取归一化常数 $C>0$ 使 $\int_{-\infty}^{\infty}p_{\mathrm{eq}}(x)\,dx=1$，即得到唯一的平稳概率密度。特别地，若扩散系数为常数 $g^2=2\nu$（$\nu>0$），且漂移场是某个标量势函数 $U(x)$ 的负导数 $f(x)=-\frac{dU(x)}{dx}$，则式 [(121)](#eq-fpe-stationary) 简化为统计物理中的玻尔兹曼—吉布斯（Boltzmann–Gibbs）分布：

<a id="eq-fpe-gibbs"></a>

$$
p_{\mathrm{eq}}(x)\propto e^{-U(x)/\nu}.
$$
可见稳态密度集中在势能 $U(x)$ 较低的区域，且噪声强度 $\nu$ 越大，稳态分布越平坦。作为具体算例，考察一维 Ornstein–Uhlenbeck（OU）过程（即正文第 5 章 VP SDE 的常系数形式）：取线性回复漂移 $f(x)=-\kappa x$（$\kappa>0$）与常值扩散 $g^2=2\nu$（$\nu>0$），代入零通量方程 $J=0$：

<a id="eq-fpe-ou"></a>

$$
-\kappa xp-\nu\frac{dp}{dx}=0
\quad\Longrightarrow\quad
\frac{1}{p}\frac{dp}{dx}=-\frac{\kappa x}{\nu}
\quad\Longrightarrow\quad
p_{\mathrm{eq}}(x)=\sqrt{\frac{\kappa}{2\pi \nu}}\,e^{-\kappa x^2/(2\nu)}.
$$
这表明一维 OU 过程的平稳分布是均值为 $0$、方差为 $\nu/\kappa$ 的高斯分布（当取 $\kappa=1/2$、$\nu=1/2$ 时，方差 $\nu/\kappa=1$，即对应标准正态平稳分布 $\mathcal N(0,1)$）。在高维空间 $\mathbb R^d$（$d\ge2$）中，若漂移场包含非保守的旋度分量，稳态通量向量 $\boldsymbol J(\boldsymbol x)$ 可以在满足无散条件 $\nabla\cdot\boldsymbol J=0$ 的同时形成非零的概率环流（$\boldsymbol J\ne\boldsymbol0$）。

<a id="sec-fpe-multid"></a>
<a id="sec-fpe-multidimensional"></a>

### 8.4. 多维形式

下面我们将一维 Fokker–Planck 方程推广到 $d$ 维状态空间 $\mathbb R^d$。由于多维过程在不同坐标方向上的随机增量可能通过扩散矩阵相互耦合，我们需要用协方差矩阵记录二阶扩散系数，并对各个坐标分别执行分部积分。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：多维 Fokker–Planck 方程</div>

<strong>定理。</strong> 固定有限时间 $T>0$，设 $\boldsymbol w_t\in\mathbb R^d$ 为 $d$ 维标准 Brownian 运动（其 $d$ 个坐标为相互独立的一维标准 Wiener 过程），非预见状态过程 $\boldsymbol y_t\in\mathbb R^d$ 满足多维随机微分方程 $d\boldsymbol y_t=\boldsymbol f(\boldsymbol y_t,t)\,dt+\boldsymbol\sigma(\boldsymbol y_t,t)\,d\boldsymbol w_t$，其中漂移向量场为 $\boldsymbol f:\mathbb R^d\times[0,T]\to\mathbb R^d$，扩散矩阵函数为 $\boldsymbol\sigma:\mathbb R^d\times[0,T]\to\mathbb R^{d\times d}$。定义对称半正定的扩散协方差矩阵函数 $\boldsymbol a:\mathbb R^d\times[0,T]\to\mathbb R^{d\times d}$ 为：

<a id="eq-fpe-a"></a>

$$
\boldsymbol a(\boldsymbol{x},t)=\boldsymbol\sigma(\boldsymbol{x},t)\boldsymbol\sigma(\boldsymbol{x},t)^\top,
\qquad
a_{ij}=\sum_k\sigma_{ik}\sigma_{jk},
$$
假设该 SDE 具有唯一连续解，各时刻状态分布具有光滑密度 $p:[0,T]\times\mathbb R^d\to[0,\infty)$（记 $p_t(\boldsymbol x):=p(t,\boldsymbol x)$），且 $p$、$p\boldsymbol f$ 与各 $a_{ij}p$ 具有连续偏导数，紧支光滑测试函数对应的随机积分期望为零并允许交换积分与求导顺序。则多维边缘密度 $p_t(\boldsymbol x)$ 满足多维 Fokker–Planck 方程：

<a id="eq-fpe-multid"></a>

$$
\partial_tp_t=-\nabla\cdot\big(p_t\boldsymbol{f}(\boldsymbol{x},t)\big)
+\frac12\sum_{i,j=1}^{d}\partial_{x_i}\partial_{x_j}\big(a_{ij}(\boldsymbol{x},t)p_t(\boldsymbol{x})\big).
$$
</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

任取紧支光滑标量测试函数 $\varphi:\mathbb R^d\to\mathbb R$，对其应用多维 Itô 公式并取期望，再对一阶梯度项关于各坐标 $x_i$ 作一次分部积分，对二阶海森矩阵项关于坐标 $(x_i,x_j)$ 作两次分部积分（步骤与[8.1 节一维证明](#sec-fpe-general)完全相同），即可由测试函数的任意性证得式 [(125)](#eq-fpe-multid)。

</div>

与一维情形对应，多维 Fokker–Planck 方程同样可以写成概率通量向量 $\boldsymbol J(\boldsymbol x,t)=(J_1,\ldots,J_d)^\top\in\mathbb R^d$ 的散度形式 $\partial_tp_t=-\nabla\cdot\boldsymbol J$，其中第 $i$ 个坐标分量为：

<a id="eq-fpe-multiflux"></a>

$$
J_i(\boldsymbol{x},t)=f_i(\boldsymbol{x},t)p_t
-\frac12\sum_{j=1}^{d}\partial_{x_j}\big(a_{ij}(\boldsymbol{x},t)p_t\big).
$$
为了考察二阶扩散项何时可以写为散度形式 $\frac12\nabla\cdot(\boldsymbol a\nabla p_t)$，我们将 $\frac12\sum_{i,j}\partial_{x_i}\partial_{x_j}(a_{ij}p)$ 按乘积求导展开：

<a id="eq-fpe-multiexpand"></a>

$$
\frac12\sum_{i,j}\partial_{x_i}\partial_{x_j}(a_{ij}p)
=\frac12\sum_{i,j}a_{ij}\partial_{x_i}\partial_{x_j}p
+\sum_{i,j}(\partial_{x_i}a_{ij})(\partial_{x_j}p)
+\frac12\sum_{i,j}(\partial_{x_i}\partial_{x_j}a_{ij})p.
$$
记向量 $\boldsymbol b=(b_1,\ldots,b_d)^\top\in\mathbb R^d$ 的第 $i$ 个分量为扩散矩阵第 $i$ 行的散度 $b_i=\sum_{j=1}^d\partial_{x_j}a_{ij}$，则上述整体二阶导数与散度形式 $\frac12\sum_{i,j}\partial_{x_i}(a_{ij}\partial_{x_j}p)$ 之差为：

<a id="eq-fpe-divergence-difference"></a>

$$
\frac12\sum_{i,j}\partial_{x_i}\partial_{x_j}(a_{ij}p)
-\frac12\sum_{i,j}\partial_{x_i}(a_{ij}\partial_{x_j}p)
=\frac12\sum_i\partial_{x_i}(b_i p).
$$
因此，当扩散矩阵满足无散条件 $\boldsymbol b=\boldsymbol0$（特别地，当 $\boldsymbol a$ 与空间位置 $\boldsymbol x$ 无关时自然成立）时，两种写法恒等；正文第 5 章取各向同性扩散矩阵 $\boldsymbol a(t)=g_t^2\boldsymbol I_d$，故二阶项直接简化为 $\frac12g_t^2\Delta p_t$。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：密度只记住 $\boldsymbol a$</div>

在漂移场 $\boldsymbol f(\boldsymbol x,t)$ 固定的前提下，Fokker–Planck 方程完全由对称乘积矩阵 $\boldsymbol a=\boldsymbol\sigma\boldsymbol\sigma^\top$ 决定：例如一维中的 $g$ 与 $-g$、或多维中的 $\boldsymbol\sigma$ 与 $\boldsymbol\sigma\boldsymbol Q$（其中 $\boldsymbol Q\in\mathbb R^{d\times d}$ 为任意正交矩阵），都会生成同一个协方差矩阵 $\boldsymbol a$ 并导出完全相同的边缘密度演化方程。若要进一步构造具有相同边缘密度 $p_t$ 的无噪声确定性 ODE，则需按[正文的概率流补偿公式](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-151)将扩散通量吸收到确定性速度场中。

</div>

<a id="sec-fpe-backward"></a>
### 8.5. 后向方程

同一个扩散过程除了决定前向边缘密度 $p_t(\boldsymbol x)$ 的演化外，还决定了给定当前状态时终端函数条件期望的后向演化。任取有界光滑终端函数 $h:\mathbb R^d\to\mathbb R$，定义时刻 $t\in[0,T]$、位置 $\boldsymbol x\in\mathbb R^d$ 处的条件期望函数为：

<a id="eq-fpe-u"></a>

$$
u(\boldsymbol{x},t)=\mathbb E\big[h(\boldsymbol{y}_T)\,\big|\,\boldsymbol{y}_t=\boldsymbol{x}\big],
\qquad
u(\boldsymbol{x},T)=h(\boldsymbol{x}).
$$
当 $u(\boldsymbol x,t)$ 在 $t<T$ 上关于时间一阶连续可微、关于空间二阶连续可微时，由 Markov 过程的迭代期望性质可知，过程 $t\mapsto u(\boldsymbol y_t,t)$ 的条件期望增量为零（即构成鞅，martingale）。对 $u(\boldsymbol y_t,t)$ 应用多维 Itô 公式并令 $dt$ 漂移项等于零，即可得到 $u(\boldsymbol x,t)$ 满足的 Kolmogorov 后向方程（backward equation）：

<a id="eq-fpe-backward"></a>

$$
\partial_tu+\boldsymbol{f}(\boldsymbol{x},t)\cdot\nabla u
+\frac12\sum_{i,j=1}^{d}a_{ij}(\boldsymbol{x},t)\partial_{x_i}\partial_{x_j}u=0.
$$
若定义二阶微分算子（无穷小生成元）为 $L=\boldsymbol{f}\cdot\nabla+\frac12\sum_{i,j}a_{ij}\partial_{x_i}\partial_{x_j}$，则 Kolmogorov 后向方程可简写为 $\partial_tu=-Lu$，而 Fokker–Planck 前向方程可简写为 $\partial_tp_t=L^*p_t$。由分部积分可知，算子 $L$ 与 $L^*$ 满足 $L^2(\mathbb R^d)$ 内积下的伴随对偶关系：

<a id="eq-fpe-adjoint"></a>

$$
\int u\,L^*p\,d\boldsymbol{x}=\int p\,Lu\,d\boldsymbol{x},
$$
因此前向算子 $L^*$ 驱动概率密度的正向演化，而后向算子 $L$ 则驱动条件期望函数的逆向传播（如第 10 章 Schrödinger Bridge 中的[后向势函数方程](/notes/diffusion-theory/09-stochastic-bridges/#eq-33)）。

<a id="sec-fpe-reading"></a>
### 8.6. 读这个方程时容易出错的地方

阅读和使用 Fokker–Planck 方程时，我们可以把握以下三点数学性质：

第一，当漂移场 $\boldsymbol f(\boldsymbol x,t)$ 与扩散矩阵 $\boldsymbol a(\boldsymbol x,t)$ 为预先给定的外部函数（不依赖密度 $p_t$ 自身）时，即使 $\boldsymbol f(\boldsymbol x,t)$ 关于状态坐标 $\boldsymbol x$ 是非线性的，Fokker–Planck 方程关于未知密度函数 $p_t$ 依然是线性偏微分方程，满足解的线性叠加原理。

第二，从 SDE 到边缘密度演化的映射是多对一的：不仅正交旋转扩散矩阵 $\boldsymbol\sigma\boldsymbol Q$ 不改变 $\boldsymbol a=\boldsymbol\sigma\boldsymbol\sigma^\top$，而且在给定密度演化 $p_t$ 时，所有使概率通量 $\boldsymbol J_t$ 散度相同的 $(\boldsymbol f_t,\boldsymbol a_t)$ 组合都会产生同一族单时刻边缘密度。

第三，当扩散矩阵 $\boldsymbol a(\boldsymbol x,t)$ 一致正定时，Fokker–Planck 方程是关于正向时间的二阶抛物型方程，具有与热方程类似的瞬时平滑效应；若直接将时间方向倒置来求解抛物型方程则属于病态反问题，因此扩散生成模型不直接逆向求解前向热方程，而是通过学习边缘 score $\nabla_{\boldsymbol x}\log p_t(\boldsymbol x)$ 构造适定的[反向时间 SDE 或概率流 ODE](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-10)。

<a id="sec-fpe-names"></a>
### 8.7. 名字与常见读法

Fokker–Planck 方程及其特例在概率论、统计物理与化学动力学中常采用不同的名称，下表列出这些常见名称与本节公式的对应关系：

| 名字 | 出现的场合 | 与本节写法的关系 |
| --- | --- | --- |
| Fokker–Planck 方程 | 物理、随机动力学 | 本节推导的方程 |
| Kolmogorov 前向方程 | 概率论 | 同一个方程，作用在转移密度上 |
| Smoluchowski 方程 | 过阻尼朗之万，惯性可忽略 | 位置边缘密度的 Fokker–Planck 方程 |
| 热方程 | $f=0$、$g$ 为常数 | $\frac12g^2\Delta p$ |
| 主方程的二阶截断 | 跳跃过程的扩散极限 | Kramers–Moyal 展开保留到二阶导数 |

[第 5 章正文](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-6-0)沿用本附录完全相同的推导脉络：先对测试函数应用 Itô 公式，再取期望并分部积分导出 Fokker–Planck 方程，最后通过[共享边缘分布的 ODE 与 SDE 通量对照](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-8-2)给出连续扩散模型与流匹配之间的转换公式。

<a id="sec-drift-path-kl"></a>

## 9. 共享扩散系数时的路径 KL

[第 10 章 §3.5](/notes/diffusion-theory/09-stochastic-bridges/#sec-8)利用逐步高斯 KL 累加计算了带漂移过程相对于零漂移 Brownian 运动的控制能量。同样的推导可以直接推广到具有相同正扩散系数的任意两个 SDE：将其中一个视为具有精确漂移项的真实生成过程 $P$，另一个视为由神经网络近似漂移项驱动的模型过程 $\hat P$，即可把网络对漂移项或 score 的学习误差转化为两条随机轨迹分布之间的 KL 散度。

设两个随机过程具有相同的初始分布 $P_0$ 与相同的正扩散系数函数 $g:[0,1]\to(0,\infty)$（简记 $g_t:=g(t)$），真实漂移与近似漂移分别为函数 $\boldsymbol f,\hat{\boldsymbol f}:\mathbb R^d\times[0,1]\to\mathbb R^d$。用 $\boldsymbol z_t$ 表示真实过程 $P$ 的状态，下文期望 $\mathbb E_P$ 均表示对真实过程 $P$ 的轨迹求平均。在均匀时间网格上，固定当前时刻 $t$ 与状态 $\boldsymbol x$，比较两过程在步长 $h$ 下的 Euler–Maruyama 单步高斯转移分布：两者的单步协方差矩阵同为 $g_t^2h\boldsymbol I_d$，单步条件均值之差为 $[\boldsymbol f(\boldsymbol x,t)-\hat{\boldsymbol f}(\boldsymbol x,t)]h$，因此单步条件高斯分布的 KL 散度为：

<a id="eq-69"></a>

$$
\frac{h}{2g_t^2}\|\boldsymbol{f}(\boldsymbol{x},t)-\hat{\boldsymbol{f}}(\boldsymbol{x},t)\|^2.
$$
将所有时间步的单步条件 KL 相加并对真实过程状态取期望，再按照与[控制能量公式](/notes/diffusion-theory/09-stochastic-bridges/#eq-47)相同的连续极限条件令步长 $h\to 0$，即可得到整条轨迹分布的 KL 散度：

<a id="eq-70"></a>

$$
D_{\mathrm{KL}}(P\|\hat P)
=\frac12\mathbb E_P\int_0^1
\frac{\|\boldsymbol{f}(\boldsymbol{z}_t,t)-\hat{\boldsymbol{f}}(\boldsymbol{z}_t,t)\|^2}{g_t^2}dt.
$$
特别地，在反向扩散生成过程（如[第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/)的反向 SDE）中，真实过程与模型过程共享线性漂移部分，两者的漂移差完全来自精确边缘 score $\boldsymbol s_t(\boldsymbol z)=\boldsymbol s(\boldsymbol z,t)$ 与网络近似 score $\hat{\boldsymbol s}_t(\boldsymbol z)=\hat{\boldsymbol s}(\boldsymbol z,t)$ 的差异：对任意查询位置 $(\boldsymbol z,t)$，有 $\boldsymbol f(\boldsymbol z,t)-\hat{\boldsymbol f}(\boldsymbol z,t)=g_t^2[\boldsymbol s_t(\boldsymbol z)-\hat{\boldsymbol s}_t(\boldsymbol z)]$。将该关系代入式 [(70)](#eq-70)，可得：

<a id="eq-71"></a>

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|\hat P)
&=\frac12\int_0^1\mathbb E_P
\frac{g_t^4\|\boldsymbol{s}_t(\boldsymbol z_t)-\hat{\boldsymbol{s}}_t(\boldsymbol z_t)\|^2}{g_t^2}dt\\
&=\frac12\int_0^1g_t^2\mathbb E_P
\|\boldsymbol{s}_t(\boldsymbol z_t)-\hat{\boldsymbol{s}}_t(\boldsymbol z_t)\|^2dt.
\end{aligned}
$$
记 $\boldsymbol z_t$ 在真实过程 $P$ 与近似过程 $\hat P$ 下的单时刻边缘分布分别为 $P_t$ 与 $\hat P_t$，则上式内层期望即为对 $\boldsymbol z_t\sim P_t$ 的单时刻期望。进一步，在[联合 KL 散度的条件分解](/notes/diffusion-theory/09-stochastic-bridges/#eq-23)中将全轨迹拆分为“终点状态 $\boldsymbol z_1$”与“给定 $\boldsymbol z_1$ 后的其余时刻状态”，由于条件 KL 散度非负，丢掉历史状态后的终点边缘分布 KL 散度不超过整条路径的 KL 散度（即数据处理不等式）：

<a id="eq-72"></a>

$$
D_{\mathrm{KL}}(P_1\|\hat P_1)\le D_{\mathrm{KL}}(P\|\hat P).
$$
联立式 [(71)](#eq-71) 与式 [(72)](#eq-72) 可知，当两过程初始分布一致且 $g_t>0$ 时，生成终点分布的 KL 误差 $D_{\mathrm{KL}}(P_1\|\hat P_1)$ 受控于以 $g_t^2/2$ 加权的各时刻 score 均方误差积分（若采样起点分布 $\hat P_0$ 与真实 $P_0$ 存在差异，则上界还需加上初始分布的 $D_{\mathrm{KL}}(P_0\|\hat P_0)$）。由于式 [(70)](#eq-70) 的分母包含 $g_t^2$，该路径 KL 上界仅适用于正噪声的随机 SDE；对于 $g_t=0$ 的确定性 ODE 生成过程，我们转而在[第 6 章 §5](/notes/diffusion-theory/06-sampling-and-error/#sec-ode-distribution-error)使用 Wasserstein 距离建立端点分布误差界。
