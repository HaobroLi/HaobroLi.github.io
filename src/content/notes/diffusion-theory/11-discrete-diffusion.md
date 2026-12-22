---
book: "diffusion-theory"
order: 12
title: "第12章：离散状态空间：离散 diffusion 与离散 Flow Matching"
group: "chapter"
prevSlug: "10-gaussian-mixture-experiments"
prevTitle: "第11章：高斯混合算例与实验对照"
nextSlug: "12-recurring-ideas"
nextTitle: "第13章：几种反复用到的方法"
---

[上一章末尾](/notes/diffusion-theory/10-gaussian-mixture-experiments/#sec-ch11-open-problems)留下两个问题：在有限状态空间上，路径怎样定义；没有速度，连续性方程换成什么。前面各章的数据都在 $\mathbb R^d$ 中：状态沿速度场连续移动，score 是密度的梯度，加噪是加 Gaussian 增量。文本、代码与蛋白质序列不是这样的数据。一段文本是 $d$ 个 token 组成的序列，每个 token 取自大小为 $K$ 的词表；两个 token 之间没有"中间值"，也没有梯度可言。[第 10 章 §4](/notes/diffusion-theory/09-stochastic-bridges/#sec-generator-view)指出，FM 与 diffusion 真正依赖的是"生成元生成一条指定的边缘路径"这一结构，而不是连续空间本身。本章把这套结构搬到有限状态空间上：样本沿跳跃过程运动，连续性方程换成 Kolmogorov 前向方程，条件化技巧与 Bregman loss 原样保留（[FM Guide](https://arxiv.org/abs/2412.06264) §6–7；[Discrete Flow Matching](https://arxiv.org/abs/2407.15595)；[Principles of Diffusion Models](https://arxiv.org/abs/2510.21890) §12.2）。

<a id="sec-discrete-attempt"></a>

<strong>一次不划算的尝试：把 one-hot 向量当作连续数据。</strong> 最直接的做法是把每个 token 写成 $\mathbb R^K$ 中的 one-hot 向量，整段序列拼成 $\mathbb R^{dK}$ 中的点，再照搬第 4 章的直线 FM。以 $d=1024$、GPT-2 词表 $K=50257$ 为例，状态维数是 $dK=51{,}463{,}168$，而数据只落在其中 $K^d$ 个 one-hot 顶点上。生成的终点一般不是 one-hot 向量，只能逐位置取 argmax 舍入；速度场在顶点之间学到的大部分内容都被这一步舍入丢掉，而舍入本身又不在训练目标里。改用低维 embedding 空间做连续 diffusion 可以缓解维数问题，但舍入回词表的误差依旧存在。这说明我们需要一个状态本身就在词表里、随时间跳跃而不是滑动的过程。

<a id="sec-ctmc"></a>

## 1. 离散状态与连续时间 Markov 链

<div class="note-env note-env-definition">
<div class="note-env-title">定义：离散状态空间与 CTMC</div>

<strong>定义。</strong> 记词表 $\mathcal V=\{1,\ldots,K\}$，状态空间 $\mathcal S=\mathcal V^d$，状态 $\boldsymbol z=(z^1,\ldots,z^d)\in\mathcal S$，其中 $z^i\in\mathcal V$ 是第 $i$ 个位置的 token。$\mathcal S$ 上的分布用概率质量函数 $p:\mathcal S\to[0,1]$（$\sum_{\boldsymbol z}p(\boldsymbol z)=1$）描述，$\delta(\boldsymbol y,\boldsymbol z)$ 在 $\boldsymbol y=\boldsymbol z$ 时为 $1$，否则为 $0$。

连续时间 Markov 链（CTMC）$\{\boldsymbol z_t\}_{t\in[0,1]}$ 由初始分布 $p_0$ 与速率 $u:\mathcal S\times\mathcal S\times[0,1]\to\mathbb R$（时间切片 $u_t(\boldsymbol y,\boldsymbol z)$ 表示从 $\boldsymbol z$ 跳到 $\boldsymbol y$ 的速率）确定：

<a id="eq-ctmc-kernel"></a>

$$
\Pr(\boldsymbol z_{t+h}=\boldsymbol y\mid\boldsymbol z_t=\boldsymbol z)=\delta(\boldsymbol y,\boldsymbol z)+h\,u_t(\boldsymbol y,\boldsymbol z)+o(h).
$$
为使右端对所有小的 $h>0$ 都是概率分布，速率必须满足

<a id="eq-rate-conditions"></a>

$$
u_t(\boldsymbol y,\boldsymbol z)\ge0\quad(\boldsymbol y\ne\boldsymbol z),\qquad
\sum_{\boldsymbol y\in\mathcal S}u_t(\boldsymbol y,\boldsymbol z)=0,
$$
即离开当前状态的总速率 $-u_t(\boldsymbol z,\boldsymbol z)=\sum_{\boldsymbol y\ne\boldsymbol z}u_t(\boldsymbol y,\boldsymbol z)$。

</div>

速率在这里扮演速度场的角色：速度场说明样本往哪个方向、以多快的速度滑动，速率说明样本以多大的强度跳到哪个状态。单条样本路径在一个状态上停留一段随机时间，然后突然跳到另一个状态，所以样本路径是分段常数的；随时间光滑变化的是概率质量函数 $p_t$。

<a id="fig-principles-12-2"></a>



![长度为 $d$ 的序列，每个位置 $z^i$ 取词表 $\mathcal V=\{1,\ldots,K\}$ 中的一个 token；token $k$ 也可以写成第 $k$ 个分量为 1 的 one-hot 向量。参照原图重绘。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/redraw/token_onehot.png)

<a id="fig-principles-12-3"></a>



![CTMC 的一条样本路径（单个位置、三个状态）：状态在随机时刻跳跃，两次跳跃之间保持不变。参照原图重绘。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/redraw/ctmc_path.png)

<strong>怎样模拟。</strong> 直接按[转移核](#eq-ctmc-kernel)走一步 Euler，$\Pr(\boldsymbol z_{t+h}=\boldsymbol y\mid\boldsymbol z_t=\boldsymbol z)=\delta(\boldsymbol y,\boldsymbol z)+hu_t(\boldsymbol y,\boldsymbol z)$，要求 $h$ 小到留在原状态的概率 $1+hu_t(\boldsymbol z,\boldsymbol z)$ 不为负。一个对任意 $h$ 都合法、局部误差仍为 $o(h)$ 的写法是用指数函数处理"是否离开"（[FM Guide](https://arxiv.org/abs/2412.06264) §6.2）：

<a id="eq-ctmc-euler-exp"></a>

$$
\Pr(\boldsymbol z_{t+h}=\boldsymbol y\mid\boldsymbol z_t=\boldsymbol z)=
\begin{cases}
\exp\bigl(h\,u_t(\boldsymbol z,\boldsymbol z)\bigr), & \boldsymbol y=\boldsymbol z,\\[2pt]
\dfrac{u_t(\boldsymbol y,\boldsymbol z)}{-u_t(\boldsymbol z,\boldsymbol z)}\Bigl(1-\exp\bigl(h\,u_t(\boldsymbol z,\boldsymbol z)\bigr)\Bigr), & \boldsymbol y\ne\boldsymbol z .
\end{cases}
$$
先以概率 $1-e^{hu_t(\boldsymbol z,\boldsymbol z)}$ 决定是否跳，再按速率的比例选择跳到哪里。下一节写出 $p_t$ 满足的方程，它对应连续情形的连续性方程。

<a id="sec-kolmogorov"></a>

## 2. Kolmogorov 前向方程：离散的连续性方程

由全概率公式把[转移核](#eq-ctmc-kernel)对 $\boldsymbol z_t\sim p_t$ 求和，

<a id="eq-kolmogorov-derivation"></a>

$$
\begin{aligned}
p_{t+h}(\boldsymbol y)
&=\sum_{\boldsymbol z\in\mathcal S}\bigl[\delta(\boldsymbol y,\boldsymbol z)+hu_t(\boldsymbol y,\boldsymbol z)+o(h)\bigr]p_t(\boldsymbol z)\\
&=p_t(\boldsymbol y)+h\sum_{\boldsymbol z\in\mathcal S}u_t(\boldsymbol y,\boldsymbol z)p_t(\boldsymbol z)+o(h)
&&(\mathcal S\text{ 有限，}o(h)\text{ 项求和仍为 }o(h)).
\end{aligned}
$$
两边减去 $p_t(\boldsymbol y)$，除以 $h$ 并令 $h\to0$，得到 Kolmogorov 前向方程。再用速率条件把对角项改写成流出量：

<a id="eq-kolmogorov"></a>

$$
\begin{aligned}
\frac{d}{dt}p_t(\boldsymbol y)
&=\sum_{\boldsymbol z\in\mathcal S}u_t(\boldsymbol y,\boldsymbol z)p_t(\boldsymbol z)\\
&=\sum_{\boldsymbol z\ne\boldsymbol y}u_t(\boldsymbol y,\boldsymbol z)p_t(\boldsymbol z)-\sum_{\boldsymbol z\ne\boldsymbol y}u_t(\boldsymbol z,\boldsymbol y)p_t(\boldsymbol y)\\
&=-\sum_{\boldsymbol z\ne\boldsymbol y}\bigl[j_t(\boldsymbol z,\boldsymbol y)-j_t(\boldsymbol y,\boldsymbol z)\bigr],\qquad j_t(\boldsymbol y,\boldsymbol z):=u_t(\boldsymbol y,\boldsymbol z)p_t(\boldsymbol z).
\end{aligned}
$$
$j_t(\boldsymbol y,\boldsymbol z)$ 是单位时间内从 $\boldsymbol z$ 流到 $\boldsymbol y$ 的概率。最后一行说：某状态概率的变化率等于流入减流出，与连续性方程 $\partial_tp_t=-\nabla\cdot(p_t\boldsymbol v_t)$ 中"散度等于净流出"是同一个守恒律。和连续情形一样，我们称速率 $u_t$ 生成路径 $p_t$，若二者满足 Kolmogorov 方程且 $u_t$ 满足速率条件。方程对 $p_t$ 是线性常微分方程组，只要速率对时间连续，解在 $[0,1]$ 上存在且唯一，不需要连续情形中的 Lipschitz 条件。

<a id="fig-fmguide-13"></a>



![离散网格上的 CTMC：速率 $u_t(\boldsymbol y,\boldsymbol z)$ 给出从当前状态 $\boldsymbol z$ 跳到各个状态 $\boldsymbol y$ 的强度，颜色越深概率 $p_t$ 越大。参照原图重绘。 [ref](https://arxiv.org/abs/2412.06264)](/notes-assets/diff_theory/figures/redraw/ctmc_rates.png)

用[第 10 章的生成元](/notes/diffusion-theory/09-stochastic-bridges/#eq-generator)来看，CTMC 的生成元是 $(\mathcal G_t\varphi)(\boldsymbol z)=\sum_{\boldsymbol y}u_t(\boldsymbol y,\boldsymbol z)\bigl(\varphi(\boldsymbol y)-\varphi(\boldsymbol z)\bigr)$，取 $\varphi=\delta(\cdot,\boldsymbol y)$ 代入[弱形式](/notes/diffusion-theory/09-stochastic-bridges/#eq-kfe-weak)就得到上面的方程。两种情形的对应关系如下：

| 对象 | 连续状态 $\mathbb R^d$ | 离散状态 $\mathcal V^d$ |
|---|---|---|
| 分布 | 密度 $p_t(\boldsymbol z)$ | 概率质量函数 $p_t(\boldsymbol z)$ |
| 驱动过程的场 | 速度 $\boldsymbol v_t(\boldsymbol z)\in\mathbb R^d$ | 速率 $u_t(\cdot,\boldsymbol z)\in\mathbb R^{\mathcal S}$ |
| 守恒方程 | 连续性方程 | Kolmogorov 前向方程 |
| 单条样本路径 | 光滑 ODE 轨迹 | 分段常数的跳跃路径 |
| 采样 | 数值解 ODE | 模拟跳跃 |

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：离散情形把"速度生成路径"换成"速率生成路径"</div>

连续性方程描述的是概率守恒，不依赖空间是否连续。在有限状态空间上，同一个守恒律写成 Kolmogorov 前向方程，速率代替速度。下面两节沿用第 4 章的思路：先构造可计算的条件路径与条件速率，再证明边缘速率是条件速率的后验平均。

</div>

<a id="sec-mixture-path"></a>

## 3. 条件路径：mask 与 uniform

<a id="sec-discrete-training-goal"></a>

生成时，我们从源分布抽 $\boldsymbol z_0$，再按速率 $u_t$ 跳到 $t=1$。

<div class="note-env note-env-objective">
<div class="note-env-title">目标：离散 Flow Matching</div>

和第 4 章一样，学一个速率，使它生成的路径 $p_t$ 从源分布出发，在 $t=1$ 到达 $p_{\mathrm{data}}$。

<strong>难点。</strong> 第一，和连续情形相同，我们只有数据样本，既不知道中间路径 $p_t$，也不知道生成它的边缘速率，没有现成的标签。第二，速率 $u_t(\cdot,\boldsymbol z)$ 是 $\mathcal S$ 上的向量，有 $K^d$ 个分量，网络无法逐一输出。本节先像第 4 章那样指定条件路径，求出它的条件速率；§4 用条件混合解决第一处困难，用因子化解决第二处，再给出训练 loss。

</div>

沿用全书的时间约定：$t=0$ 是源分布，$t=1$ 是数据。源分布有两种常见选择（[D3PM](https://arxiv.org/abs/2107.03006)）。一种是在词表里加一个特殊的 mask 记号 $\mathrm m$，源样本是全 mask 序列 $\boldsymbol e=(\mathrm m,\ldots,\mathrm m)$；另一种是每个位置独立均匀地取一个 token。两者都可以写成同一族条件路径：固定一对端点 $(\boldsymbol e,\boldsymbol x)$，每个位置独立地以概率 $\chi_t$ 取数据 token、以概率 $1-\chi_t$ 取源 token（[FM Guide](https://arxiv.org/abs/2412.06264) §7.5.4）：

<a id="eq-mixture-path"></a>

$$
p_t(\boldsymbol z\mid\boldsymbol e,\boldsymbol x)=\prod_{i=1}^dp^i_t(z^i\mid\boldsymbol e,\boldsymbol x),\qquad
p^i_t(z^i\mid\boldsymbol e,\boldsymbol x)=\chi_t\,\delta(z^i,x^i)+(1-\chi_t)\,\delta(z^i,e^i),
$$
其中调度 $\chi:[0,1]\to[0,1]$ 连续可微、单调不减，$\chi_0=0$，$\chi_1=1$，例如 $\chi_t=t$。对端点 $(\boldsymbol e,\boldsymbol x)\sim\pi$ 求平均得到的边缘 $p_t$ 满足 $p_0=$ 源分布、$p_1=p_{\mathrm{data}}$。

<a id="fig-mask-uniform"></a>



![mask 路径与 uniform 路径：随生成时间增加，越来越多的位置取到数据 token。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/redraw/mask_uniform.png)

接下来求生成这条条件路径的条件速率。对单个位置的条件概率求时间导数，再用 $p^i_t$ 本身消去 $\delta(y,e^i)$：

<a id="eq-mixture-rate-derivation"></a>

$$
\begin{aligned}
\frac{d}{dt}p^i_t(y\mid\boldsymbol e,\boldsymbol x)
&=\frac{d\chi_t}{dt}\bigl[\delta(y,x^i)-\delta(y,e^i)\bigr]\\
&=\frac{d\chi_t}{dt}\left[\delta(y,x^i)-\frac{p^i_t(y\mid\boldsymbol e,\boldsymbol x)-\chi_t\delta(y,x^i)}{1-\chi_t}\right]\\
&=\frac{1}{1-\chi_t}\frac{d\chi_t}{dt}\bigl[\delta(y,x^i)-p^i_t(y\mid\boldsymbol e,\boldsymbol x)\bigr]\\
&=\sum_{z\in\mathcal V}\frac{1}{1-\chi_t}\frac{d\chi_t}{dt}\bigl[\delta(y,x^i)-\delta(y,z)\bigr]p^i_t(z\mid\boldsymbol e,\boldsymbol x)
&&(\textstyle\sum_zp^i_t(z\mid\cdot)=1).
\end{aligned}
$$
最后一行正是单个位置上的 Kolmogorov 方程，所以条件速率可以取

<a id="eq-mixture-rate"></a>

$$
u^i_t(y,z^i\mid\boldsymbol e,\boldsymbol x)=\frac{1}{1-\chi_t}\frac{d\chi_t}{dt}\bigl[\delta(y,x^i)-\delta(y,z^i)\bigr],\qquad t\in[0,1).
$$
它满足速率条件：$y\ne z^i$ 时右端为 $\frac{1}{1-\chi_t}\frac{d\chi_t}{dt}\delta(y,x^i)\ge0$，对 $y$ 求和为 $1-1=0$。含义很直接：尚未取到数据 token 的位置以速率 $\omega_t:=\frac{1}{1-\chi_t}\frac{d\chi_t}{dt}$ 直接跳到 $x^i$；已经等于 $x^i$ 的位置速率为零，不再改变。可以核对它与路径一致：某位置到时刻 $t$ 仍停在源 token 的概率是 $\exp(-\int_0^t\omega_s\,ds)=\exp\bigl(\log(1-\chi_t)-\log(1-\chi_0)\bigr)=1-\chi_t$，正是[条件路径](#eq-mixture-path)中取源 token 的概率。对 mask 路径，这就是"每个 mask 位置在随机时刻被揭开一次，之后不再改变"。

两种源分布用的是同一个条件速率公式，区别在于带噪序列能透露多少信息：

| | mask 路径 | uniform 路径 |
|---|---|---|
| 源分布 | 全 mask 序列 | 每个位置独立均匀地取 token |
| 时刻 $t$ 的一个位置 | 以概率 $\chi_t$ 已是数据 token，否则仍是 $\mathrm m$ | 以概率 $\chi_t$ 已是数据 token，否则是随机 token |
| 能否看出哪些位置已确定 | 能：不是 $\mathrm m$ 就是数据 token | 不能：随机 token 与数据 token 外观相同 |
| 生成时一个位置怎样变化 | 只从 $\mathrm m$ 跳一次，揭开后不再改变 | 可能被多次改写 |
| 训练的交叉熵 | 只需在 mask 位置计算 | 所有位置都要计算 |

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：条件速率相同，信息量不同</div>

mask 与 uniform 的条件速率相同：尚未取到数据 token 的位置以速率 $\omega_t$ 直接跳到 $x^i$。区别在源分布：mask 让"哪些位置已经确定"一目了然；uniform 则要网络同时判断当前每个 token 是否可信，生成时一个位置可能被反复改写。

</div>

<a id="sec-discrete-marginal"></a>

## 4. 边缘速率、因子化与训练

<strong>条件化技巧照搬过来。</strong> 和第 4 章一样，用后验对条件速率求平均得到边缘速率。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：离散情形的条件混合</div>

<strong>定理。</strong> 设索引 $c$ 服从 $\pi(c)$，条件路径 $p_t(\boldsymbol z\mid c)$ 对 $t$ 连续可微，条件速率 $u_t(\boldsymbol y,\boldsymbol z\mid c)$ 对 $t$ 连续、满足速率条件并生成 $p_t(\cdot\mid c)$；边缘 $p_t(\boldsymbol z)=\sum_cp_t(\boldsymbol z\mid c)\pi(c)>0$。定义后验 $r_t(c\mid\boldsymbol z)=p_t(\boldsymbol z\mid c)\pi(c)/p_t(\boldsymbol z)$ 与边缘速率

<a id="eq-discrete-marginal-rate"></a>

$$
u_t(\boldsymbol y,\boldsymbol z)=\sum_cu_t(\boldsymbol y,\boldsymbol z\mid c)\,r_t(c\mid\boldsymbol z),
$$
则 $u_t$ 满足速率条件并生成边缘路径 $p_t$。（$c$ 取连续值时把求和换成积分。）

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 对边缘求导并代入条件 Kolmogorov 方程：

<a id="eq-discrete-marginal-proof"></a>

$$
\begin{aligned}
\frac{d}{dt}p_t(\boldsymbol y)
&=\sum_c\sum_{\boldsymbol z}u_t(\boldsymbol y,\boldsymbol z\mid c)p_t(\boldsymbol z\mid c)\pi(c)\\
&=\sum_{\boldsymbol z}\Bigl[\sum_cu_t(\boldsymbol y,\boldsymbol z\mid c)\frac{p_t(\boldsymbol z\mid c)\pi(c)}{p_t(\boldsymbol z)}\Bigr]p_t(\boldsymbol z)
=\sum_{\boldsymbol z}u_t(\boldsymbol y,\boldsymbol z)p_t(\boldsymbol z).
\end{aligned}
$$
后验权重非负且和为 $1$，所以条件速率的非负性与"和为零"在平均后保持。

</div>

<strong>状态太多：因子化速率。</strong> 边缘速率 $u_t(\cdot,\boldsymbol z)$ 是 $\mathcal S$ 上的向量，有 $K^d$ 个分量；$d=1024$、$K=50257$ 时约为 $10^{4814}$，网络不可能逐一输出。解决办法是只允许一次改变一个位置（[Campbell et al., 2022](https://arxiv.org/abs/2205.14987)）。记 $\boldsymbol y^{\bar i}$ 为去掉第 $i$ 个位置后的子序列，因子化速率写成

<a id="eq-factorized-rate"></a>

$$
u_t(\boldsymbol y,\boldsymbol z)=\sum_{i=1}^d\delta(\boldsymbol y^{\bar i},\boldsymbol z^{\bar i})\,u^i_t(y^i,\boldsymbol z),
$$
每个 $u^i_t(\cdot,\boldsymbol z)\in\mathbb R^K$ 满足单位置的速率条件，网络只需输出 $d\times K$ 个数。

<a id="fig-fmguide-14"></a>



![因子化速率 $u^i_t(y^i,\boldsymbol z)$ 只连接最多相差一个坐标的状态。参照原图重绘。 [ref](https://arxiv.org/abs/2412.06264)](/notes-assets/diff_theory/figures/redraw/ctmc_rates_factorized.png)

[混合路径](#eq-mixture-path)的条件路径在各位置之间独立，每个位置的条件速率 $u^i_t(y,z^i\mid\boldsymbol e,\boldsymbol x)$ 只看自己的 token；对乘积求导时每次只有一个因子被求导，所以条件速率天然是因子化的。把它代入[离散条件混合](#eq-discrete-marginal-rate)，求和次序可以交换，边缘速率也是因子化的，第 $i$ 个分量为

<a id="eq-mixture-marginal-rate"></a>

$$
\begin{aligned}
u^i_t(y,\boldsymbol z)
&=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim r_t(\cdot\mid\boldsymbol z)}\Bigl[\omega_t\bigl(\delta(y,x^i)-\delta(y,z^i)\bigr)\Bigr]
=\omega_t\bigl[p^i_{1\mid t}(y\mid\boldsymbol z)-\delta(y,z^i)\bigr],\\
p^i_{1\mid t}(y\mid\boldsymbol z)&:=\Pr(x^i=y\mid\boldsymbol z_t=\boldsymbol z).
\end{aligned}
$$
$p^i_{1\mid t}(\cdot\mid\boldsymbol z)$ 是看到整段带噪序列后，第 $i$ 个位置的干净 token 的后验分布，相当于离散版的 $x$-pred。网络因此只需对每个位置输出一个 $K$ 维 softmax $p^{\boldsymbol\theta,i}_{1\mid t}(\cdot\mid\boldsymbol z)$，再按上式换算成速率。

<a id="sec-dfm-loss"></a>

<strong>训练：交叉熵是 Bregman loss。</strong> 要学的是条件期望 $\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\delta(\cdot,x^i)\mid\boldsymbol z_t]$，标签是 one-hot 向量 $\delta(\cdot,x^i)$。[第 4 章的 Bregman 梯度等价](/notes/diffusion-theory/04-learning-the-flow/#sec-bregman-loss)对任意 Bregman 散度成立；在概率单纯形上取负熵得到 KL 散度，而 $D_{\mathrm{KL}}(\delta(\cdot,x^i)\,\|\,q)=-\log q(x^i)$。于是条件离散 FM 的损失就是逐位置交叉熵：

<a id="eq-dfm-loss"></a>

$$
\mathcal L_{\mathrm{DFM}}(\boldsymbol\theta)=\mathbb E_{t\sim\rho(t)}\,\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\,\mathbb E_{\boldsymbol z_t\sim p_t(\cdot\mid\boldsymbol e,\boldsymbol x)}
\Bigl[-\sum_{i=1}^d\log p^{\boldsymbol\theta,i}_{1\mid t}(x^i\mid\boldsymbol z_t)\Bigr],
$$
总体最优解是真实后验 $p^i_{1\mid t}$。对 mask 路径，未被 mask 的位置 $z^i=x^i$ 已经确定，交叉熵只需在 mask 位置上计算。若把时间权重取为 $\omega_t$ 并只对 mask 位置求和，这个损失给出数据对数似然的一个上界（[MDLM](https://arxiv.org/abs/2406.07524)），与连续情形中"所有 diffusion loss 都是 ELBO 换了权重"（[第 5 章 §6.5](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-snr-elbo)）对应。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：离散 FM 的训练就是带噪序列上的逐位置分类</div>

抽一对端点，按 $\chi_t$ 随机把部分位置换成源 token，让网络从整段带噪序列预测每个位置的干净 token，用交叉熵训练。条件化技巧保证它学到的是后验 $p^i_{1\mid t}$，再按[边缘速率公式](#eq-mixture-marginal-rate)换算成生成所需的速率。

</div>

<a id="sec-discrete-sampling"></a>

## 5. 采样：逐位置独立跳跃

因子化速率还让采样可以逐位置独立进行。把[因子化速率](#eq-factorized-rate)代入[转移核](#eq-ctmc-kernel)，并利用 $\prod_i(a_i+hb_i)=\prod_ia_i+h\sum_ib_i\prod_{j\ne i}a_j+O(h^2)$，

<a id="eq-factorized-step"></a>

$$
\Pr(\boldsymbol z_{t+h}=\boldsymbol y\mid\boldsymbol z_t=\boldsymbol z)
=\prod_{i=1}^d\Bigl[\delta(y^i,z^i)+h\,u^i_t(y^i,\boldsymbol z)\Bigr]+o(h),
$$
所以在 $o(h)$ 误差内，一步更新可以让每个位置独立地按 $\delta(y^i,z^i)+hu^i_t(y^i,\boldsymbol z)$ 抽新 token，整段序列只需调用一次网络。代入混合路径的[边缘速率](#eq-mixture-marginal-rate)，对 $y\ne z^i$ 有 $hu^i_t(y,\boldsymbol z)=h\omega_t\,p^i_{1\mid t}(y\mid\boldsymbol z)$，一步更新等价于：

1. 以概率 $h\omega_t$ 决定第 $i$ 个位置是否更新（要求 $h\omega_t\le1$）；
2. 若更新，从网络给出的后验 $p^{\boldsymbol\theta,i}_{1\mid t}(\cdot\mid\boldsymbol z)$ 中抽一个 token 写入该位置。

对 mask 路径，已揭开的位置不再更新，每一步只是把一部分 mask 位置按网络预测揭开。取 $\chi_t=t$ 时 $\omega_t=1/(1-t)$，最后一步 $t=1-h$ 处 $h\omega_t=1$，所有剩余 mask 位置同时揭开，序列恰好在 $t=1$ 完整。[LLaDA](https://arxiv.org/abs/2502.09992) 把这种 mask diffusion 扩展到大规模语言模型。

和连续情形一样，采样时还可以加入不改变边缘的分量。若速率 $u^0_t$ 满足速率条件且 $\sum_{\boldsymbol z}u^0_t(\boldsymbol y,\boldsymbol z)p_t(\boldsymbol z)=0$ 对所有 $\boldsymbol y$ 成立，则 $u_t+u^0_t$ 仍生成 $p_t$。这是[第 10 章生成元组合定理](/notes/diffusion-theory/09-stochastic-bridges/#sec-generator-view)中"零通量分量"的离散形式：例如可以构造让已揭开的位置以一定速率重新被 mask、再由网络重新预测的校正速率（[Discrete Flow Matching](https://arxiv.org/abs/2407.15595)），起到连续情形中 Langevin 校正的作用。

<a id="sec-discrete-differences"></a>

## 6. 与连续情形真正不同的地方

前面几节的结构几乎逐项照搬了连续情形，但有几处差别不是换个记号就能消除的（[Principles of Diffusion Models](https://arxiv.org/abs/2510.21890) §12.2.4）：

- <strong>没有逆映射。</strong> 连续 flow 的反向就是正向映射的逆；离散过程会把多个状态的概率并到一个状态上（例如很多句子都会被 mask 成全 mask 序列），反向只能靠后验构造，速率里因此出现 $p_t(\boldsymbol y)/p_t(\boldsymbol z)$ 这样的概率比。
- <strong>样本路径是跳跃的。</strong> 连续情形里单个样本沿光滑或连续的轨迹运动，速度、score、divergence 都有意义；离散情形里单个样本只是停留和跳跃，光滑变化的只有概率向量 $p_t$。所以第 9 章那种"把整条轨迹压成一步"的少步方法不能直接照搬。
- <strong>加噪方式本身是建模选择。</strong> Gaussian 情形改变调度只改变时间刻度与尺度（[第 5 章 §5.7](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-schedule-equivalence)）；离散情形中 mask、uniform 或按词表结构设计的转移是不同的过程，会把不同的归纳偏置带进反向生成。
- <strong>参数化之间不是仿射换算。</strong> 连续 Gaussian 路径上 $x$-pred、ε-pred、score、速度之间只差依赖 $t$ 的线性系数；离散情形中后验、概率比与速率通过归一化和 Bayes 公式相联系，各种参数化在有限网络下的表现差别更大。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：守恒律相同，实现对象不同</div>

无论状态空间连续还是离散，方法的骨架都是：定义一条从源分布到数据的边缘路径，用条件化技巧回归生成这条路径的场，再模拟对应的过程。连续情形的场是速度或 score，守恒律是连续性方程或 Fokker–Planck 方程；离散情形的场是跳跃速率，守恒律是 Kolmogorov 前向方程。

</div>

<a id="sec-discrete-summary"></a>

<a id="sec-ch12-open-problems"></a>

## 7. 留下的问题

本章把连续情形的骨架搬到有限状态空间：CTMC 的速率代替速度，Kolmogorov 前向方程代替连续性方程；mask 与 uniform 路径的条件速率有闭式；条件化技巧给出边缘速率，因子化后训练就是逐位置交叉熵；采样逐位置独立跳跃。到这里，全书的主线已经完整：定义一条从源到数据的边缘路径，用条件化回归生成它的场，再模拟对应的过程。仍有几个问题没有定论：

1. <strong>离散的少步生成。</strong> 第 9 章的少步方法依赖确定性的连续轨迹；离散样本路径是跳跃的，没有"区间映射"可学。怎样在离散状态上做到一两步生成，仍是开放问题。
2. <strong>离散路径的设计。</strong> mask、uniform 与按词表结构设计的转移各带不同的归纳偏置，目前还没有像连续情形中 SNR 那样统一的刻画。
3. <strong>连续与离散的混合。</strong> 生成元可以非负组合（[第 10 章 §4](/notes/diffusion-theory/09-stochastic-bridges/#sec-generator-view)），所以同一个模型可以对连续部分用 flow、对离散部分用跳跃；怎样为这类多模态数据选路径与参数化，仍在探索中。

这几个问题都不能直接套用前面的公式。[第 13 章](/notes/diffusion-theory/12-recurring-ideas/)把前面推导中反复用到的几种方法放在小问题上重新计算，并用它们分析其中的第一个问题。
