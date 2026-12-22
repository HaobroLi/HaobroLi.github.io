---
book: "diffusion-theory"
order: 5
title: "第5章：SDE、时间反演与 diffusion 模型"
group: "chapter"
prevSlug: "04-learning-the-flow"
prevTitle: "第4章：Flow Matching：正确性与参数化"
nextSlug: "06-sampling-and-error"
nextTitle: "第6章：为什么场学对了，采样仍然不准"
---

[上一章末尾](/notes/diffusion-theory/04-learning-the-flow/#sec-ch4-open-problems)留下四个问题：生成能否带随机性；只学 score 能否生成；中间路径能否由"从数据出发逐步加噪"的前向过程决定；多步加噪能否给出 ELBO。这四个问题合起来就是 diffusion 模型。diffusion 一词有两层含义：在随机过程理论中，diffusion process 指路径连续的 Markov 过程，常由带 Brownian 运动的随机微分方程（SDE）刻画；在生成建模中，diffusion model 由前向加噪过程、score 或去噪训练目标、反向采样算法三部分组成。

<a id="sec-diffusion-overview"></a>

与 FM 相比，diffusion 不直接指定条件概率路径，而是先指定从数据出发的前向加噪过程，由它决定各时刻的边缘分布 $p_\tau$（$\tau$ 是加噪时间，$\tau=0$ 为数据），再学习反向生成所需的 score。模型和训练目标如下。

<div class="note-env note-env-objective">
<div class="note-env-title">目标：score 回归</div>

训练一个 score 网络 $\boldsymbol s_{\boldsymbol\theta}:\mathbb R^d\times[0,T]\to\mathbb R^d$，让它在每个加噪时刻逼近前向过程边缘密度的 score，例如最小化加权均方误差

<a id="eq-score-training-goal"></a>

$$
J(\boldsymbol\theta)=\int_0^T\lambda(\tau)\,
\mathbb E_{\boldsymbol z_\tau\sim p_\tau}
\bigl\|\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z_\tau,\tau)-\nabla_{\boldsymbol z}\log p_\tau(\boldsymbol z_\tau)\bigr\|^2\,d\tau,
$$
其中 $\lambda(\tau)>0$ 是时间权重。生成时把学到的 score 代入反向 SDE 或 probability flow ODE。

<strong>难点。</strong> 有三件事要先弄清楚。第一，为什么学 score 就能从噪声走回数据：§1–§4 用 SDE、Fokker–Planck 方程与时间反演回答。第二，这个目标算不动：$p_\tau$ 难采样，标签 $\nabla_{\boldsymbol z}\log p_\tau$ 未知，§5 解决。第三，离散有限步的模型与 likelihood 是什么关系：§6 把 DDPM 写成编码器固定的层次化 VAE，由 ELBO 推出同一个去噪回归，并在 §6.6–§6.7 说明不重新训练也能少走几步（DDIM）。

</div>

本章只讨论仅依赖时间的标量扩散系数，矩阵扩散与状态依赖扩散见[附录 D](/notes/diffusion-theory/appendix-brownian/#sec-fpe-multidimensional)；连续时间的统一表述取自 [Score SDE](https://arxiv.org/abs/2011.13456v2)。下图概括了本章的结论：同一条 Gaussian 边缘路径上，速度回归与去噪回归可以互相换算；学到的 score 既可用于 probability flow ODE，也可用于反向 SDE。

<a id="fig-diffusion-flow-bridge"></a>



![同一 Gaussian 边缘路径下的训练与采样关系。速度回归与去噪回归通过已知系数及相应 loss 权重联系；score 可用于 probability flow ODE 或反向 SDE，后两者在精确场和正确起始分布下匹配单时刻边缘。](/notes-assets/diff_theory/figures/diffusion_flow_bridge.png)

<a id="sec-4-2"></a>

## 1. 从确定性轨迹到随机转移

### 1.1. SDE 怎样规定短时平均位移与噪声

<a id="sec-sde-process-meaning"></a>

我们先从一次具体的采样轨迹理解前向加噪过程：先从数据分布抽取初始样本，再在每个微小时间段内独立抽取 Gaussian 噪声增量，逐步更新状态。用 $\boldsymbol z_\tau\in\mathbb R^d$ 表示加噪时刻 $\tau\in[0,T]$ 的 $d$ 维随机状态向量；固定时刻 $\tau$ 观察整批样本得到该时刻的边缘分布，固定一次试验观察 $\tau\mapsto\boldsymbol z_\tau$ 则得到一条连续的状态轨迹。SDE 通过两个函数规定每一步的局部更新：漂移函数（drift）决定短时条件平均位移，扩散系数（diffusion coefficient）决定随机增量的协方差尺度。下面先针对一般漂移与扩散系数推导密度演化与时间反演，随后再代入 VE、VP 与 DDPM 的具体系数；这也是 [Score SDE](https://arxiv.org/abs/2011.13456v2) §3.1–3.3 采用的统一表述。

SDE 中的随机性由 Brownian 运动提供。直观上，它是"每个小时间段独立加一份方差等于时长的 Gaussian 噪声"在步长趋于零时的极限，正式定义如下。

<a id="def-brownian"></a>

<div class="note-env note-env-definition">
<div class="note-env-title">定义：标准 Brownian 运动（Wiener 过程）</div>

<strong>定义。</strong> 称随机过程 $\boldsymbol w:[0,\infty)\to\mathbb R^d$（时刻 $\tau$ 的值记为 $\boldsymbol w_\tau$）为 $d$ 维标准 Brownian 运动，也称标准 Wiener 过程，若它满足：

1. 从原点出发：$\boldsymbol w_0=\boldsymbol0$。
2. 路径连续：样本路径 $\tau\mapsto\boldsymbol w_\tau$ 以概率 $1$ 连续。
3. 独立的 Gaussian 增量：对任意 $0\le\tau_0<\tau_1<\cdots<\tau_n$，增量 $\boldsymbol w_{\tau_1}-\boldsymbol w_{\tau_0},\ldots,\boldsymbol w_{\tau_n}-\boldsymbol w_{\tau_{n-1}}$ 相互独立；对任意 $\tau\ge0$、$h>0$，$\boldsymbol w_{\tau+h}-\boldsymbol w_\tau\sim\mathcal N(\boldsymbol0,h\boldsymbol I_d)$。

等价地，$\boldsymbol w_\tau$ 的 $d$ 个坐标是相互独立的一维标准 Wiener 过程。

</div>

在第 3 条中取 $\tau=0$，得到 $\boldsymbol w_h\sim\mathcal N(\boldsymbol0,h\boldsymbol I_d)$：方差随时间线性增长，标准差只按 $\sqrt h$ 增长。由定义推出的协方差 $\operatorname{Cov}(w_s,w_\tau)=\min(s,\tau)$ 等性质见[附录 D §1](/notes/diffusion-theory/appendix-brownian/#sec-definition)。

前向加噪过程写成随机微分方程 $d\boldsymbol z_\tau=\boldsymbol f(\boldsymbol z_\tau,\tau)\,d\tau+g(\tau)\,d\boldsymbol w_\tau$。其中漂移函数 $\boldsymbol f:\mathbb R^d\times[0,T]\to\mathbb R^d$ 决定短时平均位移，标量扩散系数 $g:[0,T]\to[0,\infty)$ 决定噪声尺度，$\boldsymbol w_\tau$ 是上面定义的 $d$ 维标准 Brownian 运动。过程从初始数据 $\boldsymbol z_0\sim p_{\mathrm{data}}$ 出发，初值与未来的 Brownian 增量相互独立，所以 $\boldsymbol z_\tau$ 只依赖初值与 $[0,\tau]$ 内的噪声。

为保证解在 $[0,T]$ 上存在唯一且路径连续，通常要求 $\boldsymbol f$ 对时间连续、对状态满足全局 Lipschitz 条件与线性增长界，$g$ 对时间连续。下文默认这些条件成立。

这个微分记号的含义由短时行为给出。固定时刻 $\tau\in[0,T)$ 与当前状态 $\boldsymbol z_\tau=\boldsymbol z$，取小步长 $0<h\le T-\tau$，局部离散近似与短时条件矩为

<a id="eq-sde-local-moments"></a>

$$
\begin{gathered}
\boldsymbol z_{\tau+h}\approx\boldsymbol z+h\boldsymbol f(\boldsymbol z,\tau)
+g(\tau)\,\Delta\boldsymbol w,\qquad
\Delta\boldsymbol w=\boldsymbol w_{\tau+h}-\boldsymbol w_\tau\sim\mathcal N(\boldsymbol0,h\boldsymbol I_d),\\
\mathbb E_{\boldsymbol w}[\boldsymbol z_{\tau+h}-\boldsymbol z\mid\boldsymbol z_\tau=\boldsymbol z]
=h\boldsymbol f(\boldsymbol z,\tau)+o(h),\\
\operatorname{Cov}(\boldsymbol z_{\tau+h}-\boldsymbol z\mid\boldsymbol z_\tau=\boldsymbol z)
=h\,g(\tau)^2\boldsymbol I_d+o(h).
\end{gathered}
$$
$\mathbb E_{\boldsymbol w}$ 表示对 Brownian 路径取平均，这里固定了当前状态 $\boldsymbol z_\tau=\boldsymbol z$。第一行给出了离散化求解 SDE 的 Euler–Maruyama 格式：当 $g(\tau)>0$ 时，单步近似转移服从均值为 $\boldsymbol z+h\boldsymbol f(\boldsymbol z,\tau)$、协方差为 $h\,g(\tau)^2\boldsymbol I_d$ 的 Gaussian 分布；当 $g(\tau)=0$ 时则退化为常微分方程的显式 Euler 步。一般非线性 SDE 在有限时长上的精确转移分布未必仍是 Gaussian，而线性 SDE 的有限时间转移分布则可通过积分因子精确求解。

由于单步随机增量的标准差与 $\sqrt h$ 同阶，随机状态轨迹在局部剧烈震荡，对时间不再满足普通可微曲线的链式法则。下面我们先在一维情形下说明 $\sqrt h$ 尺度的增量经过光滑函数映射后如何产生二阶导数修正项，再将其推广到多维状态空间。

<a id="fig-principles-4-3"></a>



![一维前向 SDE（以 $dz_\tau=-z_\tau\,d\tau+\sqrt2\,dw_\tau$ 为例）：左侧的双峰数据分布在加噪时间 $\tau$ 中被逐渐抹平为右侧的标准 Gaussian。蓝色细线是前向 SDE 的随机轨迹，紫色粗线是 probability flow ODE 的确定性轨迹，背景是解析的边缘密度 $p_\tau$。](/notes-assets/diff_theory/figures/redraw/sde_forward.png)

<a id="sec-ito-formula"></a>

### 1.2. 为什么随机轨迹需要 Itô 公式

为了看清 Brownian 增量对复合函数微分的影响，本小节先讨论一维随机过程 $z_\tau\in\mathbb R$，用 $\tau\in[0,T]$ 表示递增的过程时间，$w_\tau\in\mathbb R$ 表示一维标准 Brownian 运动，$f:\mathbb R\times[0,T]\to\mathbb R$ 表示标量漂移函数，$g_\tau:=g(\tau)\ge 0$ 表示仅依赖时间的标量扩散系数。

在[确定性流模型](/notes/diffusion-theory/03-ode-and-density/)中，光滑函数沿可微轨迹的变化直接遵循一阶链式法则。现在考虑一维随机微分方程

<a id="eq-101"></a>

$$
dz_\tau=f(z_\tau,\tau)\,d\tau+g_\tau\,dw_\tau.
$$
该微分记号表示如下积分方程：

<a id="eq-102"></a>

$$
z_\tau=z_0+\int_0^\tau f(z_u,u)\,du+\int_0^\tau g_u\,dw_u.
$$
其中第一项积分是关于时间的普通 Riemann 积分。第二项是对 Brownian 运动的积分：Brownian 路径以概率 $1$ 处处不可微，不能写成 $\int_0^\tau g_u\frac{dw_u}{du}du$，需要单独定义。

<a id="def-ito-integral"></a>

<div class="note-env note-env-definition">
<div class="note-env-title">定义：Itô 积分</div>

<strong>定义。</strong> 设标量过程 $h_\tau$ 是非预见的（每个 $h_\tau$ 只依赖初值与截至时刻 $\tau$ 的 Brownian 路径），且 $\mathbb E_w\int_0^Th_\tau^2\,d\tau<\infty$。取 $[0,T]$ 的划分 $0=\tau_0<\tau_1<\cdots<\tau_n=T$，记 $\Delta w_k=w_{\tau_{k+1}}-w_{\tau_k}$。$h$ 对 Brownian 运动的 Itô 积分定义为左端点和在网格加密时的均方极限：

<a id="eq-ito-integral-def"></a>

$$
\int_0^Th_\tau\,dw_\tau=\lim_{\max_k(\tau_{k+1}-\tau_k)\to0}\ \sum_{k=0}^{n-1}h_{\tau_k}\,\Delta w_k .
$$
</div>

被积函数取在左端点，所以 $h_{\tau_k}$ 与这一段的增量 $\Delta w_k$ 独立。下面两条性质在本章反复用到。

Itô 积分的均值为零，二阶矩等于被积函数平方的时间积分；被积函数是确定性函数时，积分服从 Gaussian。设 $h_\tau$ 满足[上面定义](#def-ito-integral)的条件，则

<a id="eq-ito-isometry"></a>

$$
\mathbb E_w\left[\int_0^Th_\tau\,dw_\tau\right]=0,\qquad
\mathbb E_w\left[\left(\int_0^Th_\tau\,dw_\tau\right)^2\right]=\mathbb E_w\left[\int_0^Th_\tau^2\,d\tau\right].
$$
若 $h:[0,T]\to\mathbb R$ 是平方可积的确定性函数，$\boldsymbol w_\tau\in\mathbb R^d$ 是 $d$ 维标准 Brownian 运动，则

<a id="eq-ito-gaussian"></a>

$$
\int_0^Th_\tau\,d\boldsymbol w_\tau\sim\mathcal N\!\left(\boldsymbol0,\left(\int_0^Th_\tau^2\,d\tau\right)\boldsymbol I_d\right).
$$
证明见[附录 D §5.1](/notes/diffusion-theory/appendix-brownian/#sec-ito-isometry)。

有了积分，再看光滑函数沿随机轨迹怎样变化。由 Brownian 运动的[定义](#def-brownian)，区间 $[\tau,\tau+h]$ 上的增量 $\Delta w:=w_{\tau+h}-w_\tau$ 服从正态分布

<a id="eq-103"></a>

$$
w_{\tau+h}-w_\tau\sim\mathcal N(0,h).
$$
即 $\Delta w$ 与 $\sqrt h\,\xi$（其中 $\xi\sim\mathcal N(0,1)$）同分布，其一阶矩、二阶矩与标准差分别为

<a id="eq-104"></a>

$$
\mathbb E_{\Delta w\sim\mathcal N(0,h)}[\Delta w]=0,\qquad \mathbb E_{\Delta w\sim\mathcal N(0,h)}[(\Delta w)^2]=h,\qquad \sqrt{\mathbb E_{\Delta w\sim\mathcal N(0,h)}[(\Delta w)^2]}=\sqrt h.
$$
在常微分方程中，状态增量满足 $\Delta z=O(h)$，二阶 Taylor 项 $(\Delta z)^2=O(h^2)$ 在网格加密求和后趋于零。Brownian 增量的平方却与步长同阶：在 $[0,T]$ 的任意划分上，平方增量和 $\sum_k(\Delta w_k)^2$ 的期望恒为 $T$，方差不超过 $2T\max_kh_k$，网格加密时均方收敛到 $T$（[附录 D 定理二](/notes/diffusion-theory/appendix-brownian/#sec-qv)）。因此 $\varphi(\tau,z_\tau)$ 的二阶 Taylor 项不会在求和后消失，而是累积成一个时间积分，链式法则多出一项。

<a id="sec-5-2-2"></a>
<a id="eq-105"></a>
<a id="eq-106"></a>
<a id="eq-107"></a>
<a id="eq-108"></a>
<a id="eq-109"></a>
<a id="eq-110"></a>
<a id="eq-111"></a>
<a id="sec-5-3"></a>
<a id="eq-112"></a>
<a id="eq-113"></a>
<a id="eq-114"></a>
<a id="eq-115"></a>
<a id="eq-116"></a>
<a id="sec-5-4"></a>
<a id="eq-117"></a>
<a id="eq-118"></a>
<a id="eq-119"></a>
<a id="eq-120"></a>
<a id="eq-121"></a>
<a id="eq-122"></a>
<a id="eq-123"></a>
<a id="eq-124"></a>
<a id="sec-5-5"></a>
<a id="eq-125"></a>
<a id="eq-126"></a>
<a id="eq-127"></a>
<a id="eq-128"></a>
<a id="sec-5-6"></a>
<a id="eq-129"></a>
<a id="eq-130"></a>
<a id="eq-132"></a>
<a id="sec-5-7"></a>
<a id="eq-133"></a>
<a id="eq-134"></a>
<a id="eq-135"></a>

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：一维 Itô 公式</div>

<strong>定理。</strong> 光滑函数沿随机轨迹的微分，比普通链式法则多一个来自二次变差的二阶项。固定有限时间 $T>0$，设 $w_\tau$ 为一维标准 Brownian 运动，连续随机过程 $z_\tau$ 满足 $dz_\tau=f(z_\tau,\tau)\,d\tau+g_\tau\,dw_\tau$，其中初值 $z_0$ 与未来的 Brownian 增量独立，漂移函数 $f:\mathbb R\times[0,T]\to\mathbb R$ 与扩散系数 $g:[0,T]\to[0,\infty)$（记 $g_\tau:=g(\tau)$）满足使该 SDE 存在唯一解及所需积分存在的正则条件。对时间一阶连续可微、对状态二阶连续可微的标量函数 $\varphi:[0,T]\times\mathbb R\to\mathbb R$，$\varphi(\tau,z_\tau)$ 沿随机轨迹的微分为

<a id="eq-ito"></a>

$$
d\varphi(\tau,z_\tau)=
\left[\partial_\tau\varphi+f(z,\tau)\partial_z\varphi+\frac12g_\tau^2\partial_{zz}\varphi\right]_{z=z_\tau}d\tau
+g_\tau\partial_z\varphi(\tau,z_\tau)dw_\tau.
$$
</div>

证明见[附录 D §6](/notes/diffusion-theory/appendix-brownian/#sec-ito)，那里还处理了扩散系数依赖状态的一般情形。

<div class="note-env note-env-convention">
<div class="note-env-title">Convention：偏导与参数顺序</div>

上式方括号内先在固定自变量 $(\tau,z)$ 处计算函数 $\varphi(\tau,z)$ 的偏导数（$\partial_\tau\varphi$ 固定 $z$，$\partial_z\varphi$ 与 $\partial_{zz}\varphi$ 固定 $\tau$），求导后再将状态变量代入为 $z=z_\tau$。文中测试函数记作 $\varphi(\tau,z)$，漂移函数记作 $f(z,\tau)$，代入时按各自的自变量位置对应。

</div>

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：平方增量累积成时间项</div>

单步 Brownian 增量是 $O(\sqrt h)$ 的随机量，但整条网格上的平方增量和收敛到确定的区间长度。因此 Taylor 展开的二阶项不会消失，而是累积成 $\frac12\int g_\tau^2\partial_{zz}\varphi\,d\tau$，这就是 Itô 公式比普通链式法则多出的一项。

</div>

<a id="sec-5-8"></a>
<a id="eq-136"></a>
<a id="eq-137"></a>

下一节推导 Fokker–Planck 方程要用 $d$ 维版本。设 $\boldsymbol w_\tau$ 的各坐标为相互独立的一维标准 Brownian 运动。空间二阶 Taylor 项 $\frac12\sum_{i,j}\partial_{z_iz_j}\varphi\,\Delta z_{\tau,i}\Delta z_{\tau,j}$ 中，对角项与一维情形相同，累积为时间长度；$i\ne j$ 时两个增量独立，乘积之和均值为零、方差趋于零，在网格极限下消失。这可以简写为

<a id="eq-138"></a>

$$
dw_i\,dw_j=\delta_{ij}d\tau.
$$
其中 $\delta_{ij}$ 为 Kronecker 记号。于是二阶项只剩对角线上的二阶偏导数之和，即 Laplacian $\Delta\varphi:=\sum_{i=1}^d\partial_{z_i}^2\varphi$。

光滑函数沿 $d$ 维随机轨迹的微分，比普通链式法则多一项 $\frac12g_\tau^2\Delta\varphi\,d\tau$。固定有限时间 $T>0$，设 $\boldsymbol w_\tau\in\mathbb R^d$ 为 $d$ 维标准 Brownian 运动，连续随机过程 $\boldsymbol z_\tau\in\mathbb R^d$ 满足 $d\boldsymbol z_\tau=\boldsymbol f(\boldsymbol z_\tau,\tau)\,d\tau+g_\tau\,d\boldsymbol w_\tau$，其中初值 $\boldsymbol z_0$ 与未来的 Brownian 增量独立，漂移函数 $\boldsymbol f:\mathbb R^d\times[0,T]\to\mathbb R^d$ 与扩散系数 $g:[0,T]\to[0,\infty)$（记 $g_\tau:=g(\tau)$）满足使该 SDE 存在唯一解的正则条件。对时间一阶连续可微、对状态二阶连续可微的标量函数 $\varphi:[0,T]\times\mathbb R^d\to\mathbb R$，

<a id="eq-140"></a>

$$
d\varphi(\tau,\boldsymbol z_\tau)
=\left[\partial_\tau\varphi+\boldsymbol{f}(\boldsymbol{z},\tau)\cdot\nabla\varphi+\frac12g_\tau^2\Delta\varphi\right]_{\boldsymbol{z}=\boldsymbol z_\tau}d\tau
+g_\tau\nabla\varphi(\tau,\boldsymbol z_\tau)^\top d\boldsymbol{w}_\tau.
$$
偏导的取值顺序与一维情形的[约定](#eq-ito)相同。

证明见[附录 D §6.2](/notes/diffusion-theory/appendix-brownian/#sec-ito-multid)。

<a id="sec-6-2"></a>

## 2. 从随机轨迹到密度演化与 probability flow ODE

[多维 Itô 公式](#eq-140)刻画了光滑函数 $\varphi(\tau,\boldsymbol z_\tau)$ 在单条随机轨迹上的变化。为了求得整批样本在时刻 $\tau$ 的边缘密度 $p_\tau(\boldsymbol z)$ 所满足的偏微分方程，我们对 Itô 公式两端取数学期望：零均值的 Itô 随机积分项在取期望后消去，剩下的漂移项与 Laplacian 扩散项则可通过空间分部积分转移到密度函数 $p_\tau(\boldsymbol z)$ 上，从而导出与[确定性流模型的连续性方程](/notes/diffusion-theory/appendix-continuity/#sec-1)对应的密度演化方程。

在 $d$ 维状态空间 $\mathbb R^d$ 中，设随机过程 $\boldsymbol z_\tau$ 满足 $d\boldsymbol z_\tau=\boldsymbol f(\boldsymbol z_\tau,\tau)\,d\tau+g_\tau\,d\boldsymbol w_\tau$，其中 $\boldsymbol f(\boldsymbol z,\tau)\in\mathbb R^d$ 为漂移向量场，$g_\tau\ge 0$ 为仅依赖时间的标量扩散系数，$\boldsymbol w_\tau\in\mathbb R^d$ 为标准 Brownian 运动。记时刻 $\tau\in[0,T]$ 状态 $\boldsymbol z_\tau$ 的边缘密度函数为 $p_\tau(\boldsymbol z):=p(\tau,\boldsymbol z)$。任取一个不显式依赖时间、二阶连续可微且仅在有界区域内非零的标量测试函数 $\varphi:\mathbb R^d\to\mathbb R$（有界支撑条件保证后续空间分部积分时无穷远处的边界项为零）。

<a id="sec-6-1"></a>

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：Fokker–Planck 方程</div>

<strong>定理。</strong> SDE 的单时刻密度按"漂移输运 + 扩散抹平"演化。固定 $T>0$，设 $\boldsymbol w_\tau\in\mathbb R^d$ 为标准 Brownian 运动，$\boldsymbol z_\tau$ 满足 $d\boldsymbol z_\tau=\boldsymbol f(\boldsymbol z_\tau,\tau)\,d\tau+g_\tau\,d\boldsymbol w_\tau$，漂移 $\boldsymbol f:\mathbb R^d\times[0,T]\to\mathbb R^d$ 与扩散系数 $g:[0,T]\to[0,\infty)$ 使解存在唯一。若每个时刻 $\boldsymbol z_\tau$ 的分布有对时间一阶、对空间二阶连续可微的密度 $p_\tau$，则

<a id="eq-148"></a>

$$
\partial_\tau p_\tau=-\nabla\cdot(p_\tau\boldsymbol{f}(\boldsymbol{z},\tau))+\frac12g_\tau^2\Delta p_\tau.
$$
</div>

证明的思路与[连续性方程](/notes/diffusion-theory/appendix-continuity/#sec-1)相同：对测试函数取期望，再把导数用分部积分转移到密度上。区别只在 Itô 公式多出的二阶项。

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 对不依赖时间的测试函数 $\varphi(\boldsymbol z)$ 应用[多维 Itô 公式](#eq-140)，消去 $\partial_\tau\varphi=0$ 后可得

<a id="eq-141"></a>

$$
d\varphi(\boldsymbol z_\tau)
=\left[\boldsymbol{f}(\boldsymbol{z},\tau)\cdot\nabla\varphi+\frac12g_\tau^2\Delta\varphi\right]_{\boldsymbol{z}=\boldsymbol z_\tau}d\tau
+g_\tau\nabla\varphi(\boldsymbol z_\tau)^\top d\boldsymbol{w}_\tau.
$$
将上式从 $0$ 到 $\tau$ 积分并对过程分布取数学期望，由于随机积分 $\int_0^\tau g_u\nabla\varphi(\boldsymbol z_u)^\top d\boldsymbol w_u$ 的期望为零，可得

<a id="eq-142"></a>

$$
\mathbb E_{\boldsymbol z_\tau\sim p_\tau}[\varphi(\boldsymbol z_\tau)]-\mathbb E_{\boldsymbol z_0\sim p_{\mathrm{data}}}[\varphi(\boldsymbol z_0)]
=\int_0^\tau\mathbb E_{\boldsymbol z_u\sim p_u}\left[\boldsymbol{f}(\boldsymbol z_u,u)\cdot\nabla\varphi(\boldsymbol z_{u})
+\frac12g_{u}^2\Delta\varphi(\boldsymbol z_{u})\right]du.
$$
对时间 $\tau$ 求导，并将单时刻状态的期望写为关于边缘密度 $p_\tau(\boldsymbol z)$ 的空间积分：

<a id="eq-143"></a>

$$
\begin{gathered}
\frac{d}{d\tau}\int\varphi(\boldsymbol{z})p_\tau(\boldsymbol{z})\,d\boldsymbol{z}
=\int\left(\boldsymbol{f}(\boldsymbol{z},\tau)\cdot\nabla\varphi(\boldsymbol{z})
+\frac12g_\tau^2\Delta\varphi(\boldsymbol{z})\right)p_\tau(\boldsymbol{z})\,d\boldsymbol{z},\\
\int\varphi\,\partial_\tau p_\tau\,d\boldsymbol{z}
=\int p_\tau\boldsymbol{f}(\boldsymbol{z},\tau)\cdot\nabla\varphi\,d\boldsymbol{z}
+\frac12g_\tau^2\int p_\tau\Delta\varphi\,d\boldsymbol{z}.
\end{gathered}
$$
<a id="sec-6-2-2"></a>

上式右端空间积分中的 $p_\tau$、$\varphi$ 及其导数均在位置 $\boldsymbol z$ 处求值。记 $f_i(\boldsymbol z,\tau)$ 为漂移向量 $\boldsymbol f(\boldsymbol z,\tau)$ 的第 $i$ 个坐标，固定时刻 $\tau$，对右端第一项逐坐标进行一次分部积分，将作用在测试函数 $\varphi$ 上的空间一阶导数转移到 $p_\tau\boldsymbol f$ 上：

<a id="eq-144"></a>

$$
\begin{aligned}
\int p_\tau\boldsymbol{f}(\boldsymbol{z},\tau)\cdot\nabla\varphi\,d\boldsymbol{z}
&=\sum_i\int p_\tau f_i(\boldsymbol{z},\tau)\partial_{z_i}\varphi\,d\boldsymbol{z}\\
&=-\sum_i\int\varphi\,\partial_{z_i}(p_\tau f_i(\boldsymbol{z},\tau))\,d\boldsymbol{z}\\
&=-\int\varphi\,\nabla\cdot(p_\tau\boldsymbol{f}(\boldsymbol{z},\tau))\,d\boldsymbol{z}.
\end{aligned}
$$
这里一次分部积分产生一个负号，无穷远处的边界项因 $\varphi$ 具有有界支撑而为零。

<a id="sec-6-3"></a>

接着对右端第二项中的 Laplacian $\Delta\varphi=\sum_i\partial_{z_i}^2\varphi$ 逐坐标连续进行两次分部积分：

<a id="eq-145"></a>

$$
\begin{aligned}
\int p_\tau\Delta\varphi\,d\boldsymbol{z}
&=\sum_i\int p_\tau\partial_{z_i}^2\varphi\,d\boldsymbol{z}\\&=-\sum_i\int(\partial_{z_i}p_\tau)(\partial_{z_i}\varphi)\,d\boldsymbol{z} =\sum_i\int\varphi\,\partial_{z_i}^2p_\tau\,d\boldsymbol{z}\\&=\int\varphi\,\Delta p_\tau\,d\boldsymbol{z}.
\end{aligned}
$$
两次分部积分产生的负号相互抵消，且由于 $g_\tau^2$ 不依赖状态坐标 $\boldsymbol z$，可直接提出空间积分之外。

<a id="sec-6-4"></a>

将上面两项代回：

<a id="eq-146"></a>

$$
\int\varphi\,\partial_\tau p_\tau\,d\boldsymbol{z}
=\int\varphi\left[-\nabla\cdot(p_\tau\boldsymbol{f}(\boldsymbol{z},\tau))+\frac12g_\tau^2\Delta p_\tau\right]d\boldsymbol{z}.
$$
移到同一边：

<a id="eq-147"></a>

$$
\int\varphi\left[\partial_\tau p_\tau+\nabla\cdot(p_\tau\boldsymbol{f}(\boldsymbol{z},\tau))
-\frac12g_\tau^2\Delta p_\tau\right]d\boldsymbol{z}=0.
$$
上式对所有只在有界区域内非零的光滑测试函数都成立，所以方括号中的量在分布意义下为零；密度足够光滑时逐点为零，这就是定理中的方程。

</div>

前一项对应确定性的概率输运，后一项来自 Brownian 增量的二次变差。

<a id="sec-6-0"></a>

SDE 描述轨迹，Fokker–Planck 方程描述密度，矩方程描述均值和协方差：

| 层次 | 描述对象 | 演化方程 | 性质 |
| --- | --- | --- | --- |
| 样本 | 单条轨道 $\boldsymbol z_\tau$ | SDE | 非零扩散下轨迹随机、通常不可微 |
| 密度 | 密度 $p_\tau(\boldsymbol{z})$ | Fokker–Planck 方程 | 对时间确定，对 $p_\tau$ 线性 |
| 矩 | 均值 $\mathbb E_{\boldsymbol z_\tau\sim p_\tau}[\boldsymbol z_\tau]$ 与二阶矩 | 矩方程 | 关于时间常微分 |

[密度方程](#eq-148)里只出现 drift、$g_\tau$ 与 $p_\tau$ 的空间导数，不出现 Brownian 的具体取值：它描述整批样本的分布，不描述某条轨道此刻走到哪里。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：样本、密度与矩</div>

对样本函数使用 Itô 公式后取期望，Brownian 增量就转为密度方程中的二阶扩散项，初始分布则保留在 $p_\tau$ 中。继续对状态的一次、二次函数取期望，可以得到均值和方差的方程。

</div>

$g_\tau$ 在本章只依赖时间。若噪声也依赖状态，二阶项要作用在 $g^2p_\tau$ 上，不能拆成 $g^2$ 乘 $\frac{\partial^2p_\tau}{\partial z^2}$；这个推广、稳态分布与后向方程的推导见[附录：布朗运动、Itô 积分与 Fokker–Planck 方程](/notes/diffusion-theory/appendix-brownian/#sec-fpe)。

<a id="sec-7-3"></a>

我们现在有了 SDE 的密度方程。下面找一个确定性 ODE，使它在每个时刻与 SDE 有相同的边缘。思路是把二阶扩散项改写成一阶概率通量，这一步正好用到 score。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：probability flow ODE</div>

<strong>定理。</strong> 每个 SDE 都有一个确定性 ODE 与它共享全部单时刻边缘，速度等于 drift 减去半个噪声方差乘 score。在 [Fokker–Planck 定理](#eq-148)的条件下，设 $p_\tau>0$，score 为 $\boldsymbol s_\tau=\nabla_{\boldsymbol z}\log p_\tau$。定义

<a id="eq-152"></a>

$$
\boldsymbol{v}_\tau(\boldsymbol{z})=\boldsymbol{f}(\boldsymbol{z},\tau)-\frac12g_\tau^2\boldsymbol{s}_\tau(\boldsymbol{z}).
$$
若 ODE $\frac{d\boldsymbol z_\tau}{d\tau}=\boldsymbol v_\tau(\boldsymbol z_\tau)$ 与 SDE 从同一个初始分布出发，且相应的连续性方程解唯一，则它在每个时刻 $\tau$ 的边缘密度都是 $p_\tau$。这个 ODE 称为 probability flow ODE。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 在 $p_\tau>0$ 处，由 score 定义得到

<a id="eq-149"></a>

$$
\boldsymbol{s}_\tau=\frac{\nabla p_\tau}{p_\tau}
\quad\Longrightarrow\quad
p_\tau\boldsymbol{s}_\tau=\nabla p_\tau.
$$
两边取散度：

<a id="eq-150"></a>

$$
\nabla\cdot(p_\tau\boldsymbol{s}_\tau)=\nabla\cdot(\nabla p_\tau)=\Delta p_\tau.
$$
将它代入 Fokker–Planck 方程，并使用散度的线性：

<a id="eq-151"></a>

$$
\begin{aligned}
\partial_\tau p_\tau
&=-\nabla\cdot(p_\tau\boldsymbol{f}(\boldsymbol{z},\tau))+\frac12g_\tau^2\Delta p_\tau\\
&=-\nabla\cdot(p_\tau\boldsymbol{f}(\boldsymbol{z},\tau))+\frac12g_\tau^2\nabla\cdot(p_\tau\boldsymbol{s}_\tau)\\
&=-\nabla\cdot(p_\tau\boldsymbol{f}(\boldsymbol{z},\tau))+\nabla\cdot\left(\frac12g_\tau^2p_\tau\boldsymbol{s}_\tau\right)\\
&=-\nabla\cdot\left(p_\tau\boldsymbol{f}(\boldsymbol{z},\tau)-\frac12g_\tau^2p_\tau\boldsymbol{s}_\tau\right)\\
&=-\nabla\cdot\left[p_\tau\left(\boldsymbol{f}(\boldsymbol{z},\tau)-\frac12g_\tau^2\boldsymbol{s}_\tau\right)\right].
\end{aligned}
$$
第三行再次使用 $g_\tau$ 只依赖时间。最后一行就是速度场 $\boldsymbol v_\tau$ 的连续性方程。[确定性 flow](/notes/diffusion-theory/03-ode-and-density/) 的边缘密度满足同一个方程；初始分布相同、方程解唯一时，两者各时刻的边缘相同。

</div>

产生同一条密度路径的速度场不唯一（[第 3 章 §4.2](/notes/diffusion-theory/03-ode-and-density/#sec-density-rotation)），probability flow 是由 drift 与 score 直接写出的一个。[前向 SDE 图](#fig-principles-4-3)同时画出了两种轨迹：它们的单时刻密度相同，跨时间的相关性不同，§4 会算出这个差别。

<a id="sec-10"></a>

## 3. 怎样把加噪过程反转成生成过程

<a id="sec-reverse-time-sde"></a>

<strong>一次错误的尝试：只把时间反过来。</strong> 最直接的想法是：前向 SDE 从数据走向噪声，那么把 drift 的符号翻过来、继续加同样的噪声，不就从噪声走回数据了吗？用一维 OU 过程检验。设前向过程为 $dz_\tau=-\tfrac12z_\tau\,d\tau+dw_\tau$，数据为 $z_0\sim\mathcal N(0,\sigma^2)$。记前向过程在 $\tau$ 时刻的方差为 $V_\tau$，反向过程在 $r$ 时刻的方差为 $\tilde V_r$。由线性 SDE 的方差方程 $\frac{dV_\tau}{d\tau}=-V_\tau+1$，前向方差为 $V_\tau=\sigma^2e^{-\tau}+1-e^{-\tau}$，$\tau$ 很大时趋于 $1$。"翻转"后的过程 $dy_r=+\tfrac12y_r\,dr+dw_r$ 从 $y_0\sim\mathcal N(0,1)$ 出发，其方差满足 $\frac{d}{dr}\tilde V_r=\tilde V_r+1$，解为 $\tilde V_r=2e^r-1$：走完 $r=T=5$ 时方差约为 $296$，与数据方差 $\sigma^2$ 毫无关系。即便去掉噪声项，方差 $e^r$ 同样只由 $T$ 决定。

问题在于，前向过程把不同的数据抹成了同一个 Gaussian，信息已经丢失；反向过程必须知道"当前位置更可能来自哪里"才能把它找回来，而这正是 score 提供的信息。下面将推导，正确的反向过程是 $dy_r=\bigl[\tfrac12y_r+\partial_y\log p_{T-r}(y_r)\bigr]dr+dw_r$。在这个例子里 $\partial_y\log p_\tau(y)=-y/V_\tau$，代入后方差满足

<a id="eq-ou-reverse-variance"></a>

$$
\frac{d}{dr}\tilde V_r=2\Bigl(\frac12-\frac1{V_{T-r}}\Bigr)\tilde V_r+1,
\qquad \tilde V_r=V_{T-r}\ \text{是解}:\quad
\frac{d}{dr}V_{T-r}=(\sigma^2-1)e^{-(T-r)}=V_{T-r}-1 .
$$
<span style="color: #B52B2B;">score 项 $-\tilde V_r/V_{T-r}$ 正好抵消了噪声带来的方差增长，并按数据方差 $\sigma^2$ 把分布逐步收回；它依赖每个时刻的边缘密度，没有它就无法反转。</span>

下面推导一般情形。前向过程为 $d\boldsymbol{z}_\tau=\boldsymbol{f}(\boldsymbol{z}_\tau,\tau)d\tau+g_\tau d\boldsymbol{w}_\tau$，边缘密度为 $p_\tau$。令 $r=T-\tau$ 为反向时钟，$\boldsymbol{y}_r=\boldsymbol{z}_{T-r}$。反向走一步要回答的是：已知现在的状态，前一个状态怎样分布？这是一个条件分布，由 Bayes 公式从前向转移求出。

<a id="sec-reverse-gaussian-intuition"></a>

先用短时 Gaussian 看 score 项从哪里来。记 $k_h(\boldsymbol z\mid\boldsymbol y)$ 为从时刻 $\tau-h$ 的 $\boldsymbol y$ 出发、在时刻 $\tau$ 到达 $\boldsymbol z$ 的前向转移密度，$q_{\mathrm{rev},h}(\boldsymbol y\mid\boldsymbol z)$ 为已知 $\boldsymbol z_\tau=\boldsymbol z$ 时 $\boldsymbol z_{\tau-h}$ 的条件密度。Bayes 公式给出

<a id="eq-reverse-bayes-local"></a>

$$
q_{\mathrm{rev},h}(\boldsymbol y\mid\boldsymbol z)
=\frac{k_h(\boldsymbol z\mid\boldsymbol y)\,p_{\tau-h}(\boldsymbol y)}{p_\tau(\boldsymbol z)}.
$$
现在的状态 $\boldsymbol z$ 固定，分母是常数，只需看分子的两个因子怎样随 $\boldsymbol y$ 变化。前向转移用 Euler 步的 Gaussian 核近似：

<a id="eq-reverse-euler-density"></a>

$$
\widetilde k_h(\boldsymbol z\mid\boldsymbol y)
=\frac{1}{[2\pi h g(\tau-h)^2]^{d/2}}
\exp\!\left[-\frac{\|\boldsymbol z-\boldsymbol y-h\boldsymbol f(\boldsymbol y,\tau-h)\|^2}{2h g(\tau-h)^2}\right].
$$
前一时刻的密度在 $(\tau,\boldsymbol z)$ 处作 Taylor 展开。令位移 $\boldsymbol\delta=\boldsymbol y-\boldsymbol z$，记 $\boldsymbol s=\nabla_{\boldsymbol z}\log p_\tau(\boldsymbol z)$，$\boldsymbol H$ 为 $\log p_\tau$ 在 $\boldsymbol z$ 处的 Hessian：

<a id="eq-reverse-density-taylor"></a>

$$
\log p_{\tau-h}(\boldsymbol z+\boldsymbol\delta)
=\log p_\tau(\boldsymbol z)-h\,\partial_\tau\log p_\tau(\boldsymbol z)
+\boldsymbol s^\top\boldsymbol\delta
+\frac12\boldsymbol\delta^\top\boldsymbol H\boldsymbol\delta+\text{高阶项}.
$$
两个因子相乘即对数相加。只保留 Gaussian 指数与 score 的线性项，记 $\boldsymbol f=\boldsymbol f(\boldsymbol z,\tau)$、$g=g(\tau)>0$，对 $\boldsymbol\delta$ 配方：

<a id="eq-reverse-gaussian-completion"></a>

$$
\begin{aligned}
\log q_{\mathrm{rev},h}(\boldsymbol z+\boldsymbol\delta\mid\boldsymbol z)
&\approx-\frac{\|\boldsymbol\delta+h\boldsymbol f\|^2}{2g^2h}
+\boldsymbol s^\top\boldsymbol\delta+C\\
&=-\frac{\|\boldsymbol\delta\|^2}{2g^2h}
+\left(\boldsymbol s-\frac{\boldsymbol f}{g^2}\right)^\top\boldsymbol\delta
+C_1\\
&=-\frac{\|\boldsymbol\delta-h(-\boldsymbol f+g^2\boldsymbol s)\|^2}{2g^2h}
+C_2 .
\end{aligned}
$$
$C,C_1,C_2$ 不依赖 $\boldsymbol\delta$。读出 Gaussian 的均值与协方差，反向一步满足

<a id="eq-reverse-local-moments"></a>

$$
\begin{gathered}
\mathbb E_{\boldsymbol z_{\tau-h}\sim q_{\mathrm{rev},h}(\cdot\mid\boldsymbol z)}
[\boldsymbol z_{\tau-h}-\boldsymbol z]
=h[-\boldsymbol f(\boldsymbol z,\tau)+g(\tau)^2\boldsymbol s_\tau(\boldsymbol z)]+o(h),\\
\operatorname{Cov}(\boldsymbol z_{\tau-h}\mid\boldsymbol z_\tau=\boldsymbol z)
=h\,g(\tau)^2\boldsymbol I_d+o(h).
\end{gathered}
$$
平均位移有两个来源：先退回前向 drift，再按 score 移向更可能的前一状态。略去的 Hessian 项与 $\boldsymbol f$ 的空间变化只影响均值和协方差的 $o(h)$ 部分；不借助这一近似的推导见下面定理的证明。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：反向时间 SDE</div>

<strong>定理。</strong> 加噪过程的时间反演仍是 SDE：扩散系数不变，drift 先反号，再加上 $g^2$ 乘 score。设前向过程 $d\boldsymbol z_\tau=\boldsymbol f(\boldsymbol z_\tau,\tau)\,d\tau+g_\tau\,d\boldsymbol w_\tau$，$\tau\in[0,T]$，边缘密度 $p_\tau$ 处处为正且足够光滑，score 为 $\boldsymbol s_\tau=\nabla_{\boldsymbol z}\log p_\tau$。令反向时钟 $r=T-\tau$、$\boldsymbol y_r=\boldsymbol z_{T-r}$。在时间反演的正则条件下，$\boldsymbol y_r$ 满足

<a id="eq-173"></a>

$$
d\boldsymbol{y}_r=[-\boldsymbol{f}(\boldsymbol{y}_r,T-r)+g_{T-r}^2\boldsymbol{s}_{T-r}(\boldsymbol{y}_r)]dr
+g_{T-r}d\bar{\boldsymbol{w}}_r.
$$
其中 $\boldsymbol y_0\sim p_T$，$\bar{\boldsymbol w}_r$ 是沿反向时钟的标准 Brownian 运动，它在时刻 $r$ 之后的增量与 $\boldsymbol y_0,\ldots,\boldsymbol y_r$ 独立。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 沿用上面的 $k_h$ 与 $q_{\mathrm{rev},h}$，固定时刻 $\tau$ 与现在的状态 $\boldsymbol z$。任取光滑测试函数 $\varphi$，由 Bayes 公式，前一状态的条件期望为

<a id="eq-165"></a>

$$
\mathbb E_{\boldsymbol z_{\tau-h}\sim q_{\mathrm{rev},h}(\cdot\mid\boldsymbol z)}[\varphi(\boldsymbol{z}_{\tau-h})\mid \boldsymbol{z}_\tau=\boldsymbol{z}]
=\frac{\int\varphi(\boldsymbol{y})p_{\tau-h}(\boldsymbol{y})k_h(\boldsymbol{z}\mid \boldsymbol{y})d\boldsymbol{y}}{p_\tau(\boldsymbol{z})}.
$$
由前向 Fokker–Planck 方程，把密度向前推进 $h$ 的算子是 $\mathrm{Id}+hL_\tau^*+o(h)$，$\mathrm{Id}$ 为恒等算子，

<a id="eq-166"></a>

$$
L_\tau^*a=-\nabla\cdot(\boldsymbol{f}(\boldsymbol{z},\tau)a)+\frac12g_\tau^2\Delta a.
$$
特别地，

<a id="eq-167"></a>

$$
p_{\tau-h}=p_\tau-hL_\tau^*p_\tau+o(h).
$$
记 $p=p_\tau$。分子是函数 $\varphi p_{\tau-h}$ 向前推进 $h$ 的结果，展开为

<a id="eq-168"></a>

$$
\begin{aligned}
\int\varphi(\boldsymbol{y})p_{\tau-h}(\boldsymbol{y})k_h(\boldsymbol{z}\mid \boldsymbol{y})d\boldsymbol{y}
&=[\mathrm{Id}+hL_\tau^*][\varphi(p-hL_\tau^*p)]+o(h)\\
&=\varphi p+h[L_\tau^*(\varphi p)-\varphi L_\tau^*p]+o(h).
\end{aligned}
$$
下面各项都在 $(\boldsymbol z,\tau)$ 处取值。先算漂移部分的差：

<a id="eq-169"></a>

$$
-\nabla\cdot(\boldsymbol{f}\varphi p)+\varphi\nabla\cdot(\boldsymbol{f}p)
=-\boldsymbol{f}p\cdot\nabla\varphi.
$$
再用 Laplacian 的乘积法则算扩散部分：

<a id="eq-170"></a>

$$
\Delta(\varphi p)=p\Delta\varphi+2\nabla\varphi\cdot\nabla p+\varphi\Delta p,
$$
<a id="eq-171"></a>

$$
\frac12g^2[\Delta(\varphi p)-\varphi\Delta p]
=\frac12g^2p\Delta\varphi+g^2\nabla\varphi\cdot\nabla p.
$$
除以 $p$ 并用 $\nabla p/p=\boldsymbol{s}$，得到

<a id="eq-172"></a>

$$
\begin{aligned}
\mathbb E_{\boldsymbol z_{\tau-h}\sim q_{\mathrm{rev},h}(\cdot\mid\boldsymbol z)}[\varphi(\boldsymbol{z}_{\tau-h})\mid \boldsymbol{z}_\tau=\boldsymbol{z}]
&=\varphi(\boldsymbol{z})\\
&\quad+h\left[(-\boldsymbol{f}(\boldsymbol{z},\tau)+g_\tau^2\boldsymbol{s}_\tau(\boldsymbol{z}))\cdot\nabla\varphi(\boldsymbol{z})
+\frac12g_\tau^2\Delta\varphi(\boldsymbol{z})\right]+o(h).
\end{aligned}
$$
这就是一个 drift 为 $-\boldsymbol f+g^2\boldsymbol s$、扩散系数为 $g$ 的 SDE 在反向时钟下的短时生成元，即定理中的方程。把"生成元一致"提升为"过程分布一致"需要时间反演的正则性理论（Anderson, *Stochastic Processes and their Applications*, 1982；[Haussmann 与 Pardoux](https://doi.org/10.1214/aop/1176992362), 1986），这里不展开。

</div>

反向 probability flow ODE 则是将前向 ODE 的时间反转：

<a id="eq-174"></a>

$$
\frac{d\boldsymbol{y}_r}{dr}=-\boldsymbol{f}(\boldsymbol{y}_r,T-r)+\frac12g_{T-r}^2\boldsymbol{s}_{T-r}(\boldsymbol{y}_r).
$$
反向 SDE 的 score 系数大一倍，多出的部分抵消它自己注入的噪声；只删掉噪声而保留原来的 drift，边缘密度就不再是 $p_{T-r}$。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：反向 drift 的两部分</div>

反向一步的平均位移由两部分组成：先退回前向 drift，再沿 score 向更可能的前一状态移动。score 项的系数是 $g^2$，是 probability flow ODE 的两倍。

</div>

<a id="fig-principles-4-4"></a>



![一维反向 SDE：从右侧的 Gaussian 出发，沿加噪时间 $\tau$ 反向运行，轨迹汇集到左侧的双峰数据分布；背景与[前向 SDE 图](#fig-principles-4-3)是同一组边缘密度。](/notes-assets/diff_theory/figures/redraw/sde_reverse.png)

<a id="sec-8-2"></a>

## 4. 同一条分布路径可以怎样选择 ODE 与 SDE

<a id="fig-flow-density-bridge"></a>




![ODE 与 SDE 可以产生相同的单时刻密度，两条路线使用相同的初始密度 $p_0$。(a) 先抽 $\boldsymbol e\sim p_0$，再计算 $\boldsymbol z_t=\boldsymbol\phi(t,\boldsymbol e)$，得到密度 $p_t$；速度场通过 ODE 决定 flow，连续性方程计算密度变化。(b) 从同一初始分布出发，按 SDE drift 与 Gaussian 增量生成 $\boldsymbol y_t$，其密度由 Fokker–Planck 方程描述。图中 $\boldsymbol f_t(\boldsymbol z)=\boldsymbol f(\boldsymbol z,t)$、$g_t=g(t)$，扩散幅度只依赖时间。右侧竖直虚线旁的 probability flow 公式表示 $\boldsymbol v_t=\boldsymbol f_t-\frac12g_t^2\nabla_{\boldsymbol z}\log p_t$：给定 $\boldsymbol v_t,p_t$ 并选择满足 SDE 适用条件的 $g_t\ge0$，就能确定相应 drift。该关系在密度为正且足够光滑的区间使用，两个过程的轨迹和跨时间相关性仍可不同。](/notes-assets/diff_theory/figures/flow_density_diagram.png)

[图中的两条路线](#fig-flow-density-bridge)分别从样本与密度两方面描述运动。§2 从 SDE 得到了共享边缘的 ODE。反过来，已经学到一个 FM 速度场时，能否在它上面加噪声、得到随机的生成过程，而不改变每个时刻的分布？可以，但 drift 要同时修正。以下时间取生成方向 $t$，$p_0$ 是噪声分布。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：在 ODE 上加噪声并补偿 drift</div>

<strong>定理。</strong> 同一条边缘路径可以由任意噪声强度的 SDE 生成，只要在 drift 里加上半个噪声方差乘 score。设密度路径 $p_t>0$ 满足连续性方程 $\partial_tp_t=-\nabla\cdot(p_t\boldsymbol v_t)$，score 为 $\boldsymbol s_t=\nabla_{\boldsymbol z}\log p_t$，$g:[0,1]\to[0,\infty)$ 是任意连续函数。则 SDE

<a id="eq-153"></a>

$$
d\boldsymbol{y}_t=\left[\boldsymbol{v}_t(\boldsymbol{y}_t)+\frac12g_t^2\boldsymbol{s}_t(\boldsymbol{y}_t)\right]dt+g_t d\boldsymbol{w}_t.
$$
的 Fokker–Planck 方程与上述连续性方程相同；从 $\boldsymbol y_0\sim p_0$ 出发且方程解唯一时，$\boldsymbol y_t$ 的边缘密度在每个时刻都是 $p_t$。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 由 [Fokker–Planck 定理](#eq-148)，这个 SDE 的 Fokker–Planck 右侧为

<a id="eq-154"></a>

$$
\begin{aligned}
&-\nabla\cdot\left[p_t\left(\boldsymbol{v}_t+\frac12g_t^2\boldsymbol{s}_t\right)\right]
+\frac12g_t^2\Delta p_t\\&=-\nabla\cdot(p_t\boldsymbol{v}_t)-\frac12g_t^2\nabla\cdot(p_t\boldsymbol{s}_t)
+\frac12g_t^2\Delta p_t =-\nabla\cdot(p_t\boldsymbol{v}_t).
\end{aligned}
$$
第二个等号用了 $p_t\boldsymbol s_t=\nabla p_t$，所以 $\nabla\cdot(p_t\boldsymbol s_t)=\Delta p_t$。

</div>

<span style="color: #B52B2B;">注入噪声会让密度额外扩散，drift 里补的半个噪声方差乘 score 正好抵消这项扩散。</span>

<a id="sec-9"></a>

用[单高斯算例](/notes/diffusion-theory/03-ode-and-density/#sec-3)检验这一点：数据为 $\mathcal N(\boldsymbol m,\sigma^2\boldsymbol I_d)$、直线路径下，$p_t=\mathcal N(t\boldsymbol m,V_t\boldsymbol I_d)$。[Gaussian 的速度与 score](/notes/diffusion-theory/04-learning-the-flow/#sec-independent-gaussian-score)已算得

<a id="eq-155"></a>

$$
\boldsymbol{v}_t(\boldsymbol{z})=\boldsymbol{m}+\frac{1}{2V_t}\frac{dV_t}{dt}(\boldsymbol{z}-t\boldsymbol{m}),\qquad \boldsymbol{s}_t(\boldsymbol{z})=-\frac{\boldsymbol{z}-t\boldsymbol{m}}{V_t}.
$$
在生成方向选择一个连续有界的噪声幅度 $g_t$，使用补偿 drift：

<a id="eq-156"></a>

$$
\boldsymbol{f}(\boldsymbol{z},t)=\boldsymbol{v}_t(\boldsymbol{z})+\frac{g_t^2}{2}\boldsymbol{s}_t(\boldsymbol{z})
=\boldsymbol{m}+\left(\frac{1}{2V_t}\frac{dV_t}{dt}-\frac{g_t^2}{2V_t}\right)(\boldsymbol{z}-t\boldsymbol{m}).
$$
记线性 drift 系数 $\kappa_t=(\frac{dV_t}{dt}-g_t^2)/(2V_t)$（与 [§5.2 线性 SDE](#sec-linear-sde-kernel) 的 $\kappa$ 同一角色）。中心化过程 $\tilde{\boldsymbol y}_t=\boldsymbol{y}_t-t\boldsymbol{m}$ 满足

<a id="eq-157"></a>

$$
d\tilde{\boldsymbol y}_t=\kappa_t\tilde{\boldsymbol y}_t\,dt+g_t\,d\boldsymbol{w}_t,\qquad \tilde{\boldsymbol y}_0\sim\mathcal N(\boldsymbol0,\boldsymbol{I}_d).
$$
对每个坐标取期望，均值满足 $\frac{d}{dt}\mathbb E_{\tilde{\boldsymbol y}_t}[\tilde y_{t,i}]=\kappa_t\mathbb E_{\tilde{\boldsymbol y}_t}[\tilde y_{t,i}]$，初值为零，所以均值始终为零。用 Itô 计算一个坐标的平方：

<a id="eq-158"></a>

$$
d(\tilde y_{t,i}^2)=2\tilde y_{t,i}\,d\tilde y_{t,i}+g_t^2dt
=(2\kappa_t\tilde y_{t,i}^2+g_t^2)dt+2g_t\tilde y_{t,i}dw_{t,i}.
$$
取期望，坐标方差 $\tilde V_t$ 满足

<a id="eq-159"></a>

$$
\frac{d\tilde V_t}{dt}=2\kappa_t\tilde V_t+g_t^2,\qquad \tilde V_0=1.
$$
把候选 $\tilde V_t=V_t$ 代入：

<a id="eq-160"></a>

$$
2\kappa_tV_t+g_t^2
=2\frac{\frac{dV_t}{dt}-g_t^2}{2V_t}V_t+g_t^2=\frac{dV_t}{dt}.
$$
由初值问题解的唯一性，$\tilde V_t=V_t$。线性 SDE 的解是 Gaussian 初值与确定性被积函数的 Itô 积分之和，仍是 Gaussian，各坐标独立，所以 $\boldsymbol{y}_t\sim\mathcal N(t\boldsymbol{m},V_t\boldsymbol{I}_d)$，与[单高斯 ODE](/notes/diffusion-theory/03-ode-and-density/#sec-3)的边缘完全相同。

再比较两个时刻 $0\le t_1<t_2$。由线性 SDE 的积分因子，

<a id="eq-161"></a>

$$
\tilde{\boldsymbol y}_{t_2}=e^{\int_{t_1}^{t_2}\kappa_u\,du}\tilde{\boldsymbol y}_{t_1}+
\int_{t_1}^{t_2} e^{\int_{u}^{t_2}\kappa_{u'}\,du'}g_{u}\,d\boldsymbol{w}_{u}.
$$
第二项独立于时刻 $t_1$ 的信息、均值为零，所以

<a id="eq-162"></a>

$$
\operatorname{Cov}(\tilde{\boldsymbol y}_{t_1},\tilde{\boldsymbol y}_{t_2})=V_{t_1} e^{\int_{t_1}^{t_2}\kappa_u\,du}\boldsymbol{I}_d.
$$
而

<a id="eq-163"></a>

$$
\int_{t_1}^{t_2}\kappa_u\,du
=\frac12\int_{t_1}^{t_2}\frac{1}{V_u}\frac{dV_u}{du}du
-\frac12\int_{t_1}^{t_2}\frac{g_u^2}{V_u}du =\frac12\log\frac{V_{t_2}}{V_{t_1}}
-\frac12\int_{t_1}^{t_2}\frac{g_u^2}{V_u}du,
$$
于是

<a id="eq-164"></a>

$$
\boxed{\operatorname{Cov}(\tilde{\boldsymbol y}_{t_1},\tilde{\boldsymbol y}_{t_2})=
\sqrt{V_{t_1}V_{t_2}}\exp\left[-\frac12\int_{t_1}^{t_2}\frac{g_u^2}{V_u}du\right]\boldsymbol{I}_d.}
$$
原 ODE 的中心化变量为 $\sqrt{V_t}\boldsymbol{y}_0$，跨时间协方差则是 $\sqrt{V_{t_1}V_{t_2}}\boldsymbol{I}_d$。只要区间内 $g_u$ 不恒为零，两者就不同：单时刻分布相同，跨时间的联合分布不同。

<strong>三个等价的问题。</strong> 上面的算例说明，ODE 与补偿 drift 的 SDE 只在每个时刻的单时刻分布上一致。生成任务只使用终点样本，而终点分布只取决于单时刻边缘，所以下面三个问题对生成来说是同一个问题（[FM Guide](https://arxiv.org/abs/2412.06264) §10.5）：

1. 找一个反向过程，使它在每个时刻的边缘与前向加噪过程在对应时刻的边缘相同；
2. 找一个 ODE 或 SDE，生成这条边缘密度路径；
3. 找满足连续性方程（ODE）或 Fokker–Planck 方程（SDE）的 drift 与扩散系数。

[§3 的时间反演](#sec-reverse-time-sde)回答的是更强的问题：反向 SDE 不仅单时刻边缘与前向过程一致，任意多个时刻的联合分布也一致，即对任意 $0\le r_1<\cdots<r_n\le T$ 与可测集 $A_1,\ldots,A_n$，$\Pr(\boldsymbol y_{r_1}\in A_1,\ldots,\boldsymbol y_{r_n}\in A_n)=\Pr(\boldsymbol z_{T-r_1}\in A_1,\ldots,\boldsymbol z_{T-r_n}\in A_n)$。上面的协方差计算表明 probability flow ODE 不满足这个更强的条件，却仍然给出正确的终点分布。

<a id="fig-principles-4-5"></a>



![前向 SDE、反向 SDE 与 probability flow ODE 共享同一组单时刻边缘：每格是 20000 个模拟样本在该时刻的直方图，橙色曲线是解析边缘 $p_\tau$。三者的样本轨迹不同，边缘相同。](/notes-assets/diff_theory/figures/redraw/sde_shared_marginals.png)

三种生成过程的异同可以并排看：

| | probability flow ODE | 补偿 drift 的 SDE（任意 $g_t$） | 反向 SDE（$g_t$ 取前向的扩散系数） |
|---|---|---|---|
| drift | $\boldsymbol v_t$ | $\boldsymbol v_t+\frac12g_t^2\boldsymbol s_t$ | $\boldsymbol v_t+\frac12g_t^2\boldsymbol s_t$，即反向时钟下的 $-\boldsymbol f+g^2\boldsymbol s$ |
| 需要学的场 | 速度（或由 score 换算） | 速度与 score | score |
| 每个时刻的边缘 | $p_t$ | $p_t$ | $p_t$ |
| 多个时刻的联合分布 | 由确定性映射决定 | 随 $g_t$ 改变 | 与前向加噪过程一致 |
| 同一个初值 | 总到达同一个终点 | 终点随机 | 终点随机 |

反向 SDE 只是补偿 drift 的 SDE 取了一个特定的 $g_t$；它多出来的"联合分布也一致"，生成任务用不到。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：生成只要求单时刻边缘一致</div>

生成只需要一个与目标边缘路径一致的过程，不需要与前向过程的整条轨迹分布一致。这就是我们可以在同一条路径上自由选择 ODE 或任意噪声强度的 SDE、而不改变采样分布的原因；不同选择的差别只体现在有限步长下的数值误差（[第 6 章](/notes/diffusion-theory/06-sampling-and-error/#sec-sde-error-contraction)）。

</div>

<a id="sec-11"></a>

## 5. 选择可计算的过程：Gaussian 扰动、VE/VP 与 score 训练

<a id="sec-score-training-goal"></a>

§3 与 §4 的结论是：无论用反向 SDE 还是 probability flow ODE 生成，都要在每个时刻 $\tau$ 查询 score $\nabla_{\boldsymbol z}\log p_\tau$，所以只学 score 就够了。回到[本章开头的目标](#eq-score-training-goal)。这个目标有两处不能直接计算。第一，要抽 $\boldsymbol z_\tau\sim p_\tau$：按定义 $\boldsymbol z_\tau$ 是从数据出发把前向 SDE 模拟到 $\tau$ 的结果，每个训练样本都模拟一遍太贵。第二，标签 $\nabla_{\boldsymbol z}\log p_\tau$ 本身未知，我们只有数据样本。[§5.1](#sec-score-matching-attempts) 先处理第二处：只凭样本学 score 的几次尝试最后落到"先加噪、再用已知的条件 score 作标签"，并说明为什么需要一整族噪声尺度；§5.2–§5.3 选对状态线性的 SDE，使任意噪声尺度下的 $\boldsymbol z_\tau$ 都能由数据一步采出，解决第一处；§5.4 把两者合成统一的训练式。

<a id="sec-score-matching-attempts"></a>

### 5.1. 标签未知：为什么要先加噪再匹配 score

先处理目标里的第二处困难：标签 $\nabla_{\boldsymbol z}\log p_\tau$ 未知。暂时只看一个固定分布 $p$，按 [第 2 章 §2](/notes/diffusion-theory/02-likelihood-and-elbo/#sec-vae-2) 的方式看清楚：只凭样本，怎样学一个 score 网络 $\boldsymbol s_{\boldsymbol\theta}:\mathbb R^d\to\mathbb R^d$。

<strong>第一次尝试：直接回归 score。</strong> 最自然的目标是显式 score matching $J_{\mathrm{ESM}}(\boldsymbol\theta)=\tfrac12\mathbb E_{\boldsymbol x\sim p}\|\boldsymbol s_{\boldsymbol\theta}(\boldsymbol x)-\nabla_{\boldsymbol x}\log p(\boldsymbol x)\|^2$。可是标签 $\nabla_{\boldsymbol z}\log p$ 正是我们不知道的东西。

<strong>第二次尝试：分部积分消去未知 score（Hyvärinen）。</strong> 展开平方后，只有交叉项含未知 score，而它可以用分部积分转移到网络上：

<a id="eq-implicit-score-matching"></a>

$$
\begin{aligned}
J_{\mathrm{ESM}}(\boldsymbol\theta)
&=\mathbb E_{\boldsymbol x\sim p}\Bigl[\tfrac12\|\boldsymbol s_{\boldsymbol\theta}(\boldsymbol x)\|^2\Bigr]
-\mathbb E_{\boldsymbol x\sim p}\bigl[\boldsymbol s_{\boldsymbol\theta}(\boldsymbol x)^\top\nabla_{\boldsymbol x}\log p(\boldsymbol x)\bigr]\\
&\quad+\tfrac12\mathbb E_{\boldsymbol x\sim p}\|\nabla_{\boldsymbol x}\log p(\boldsymbol x)\|^2,\\
\mathbb E_{\boldsymbol x\sim p}\bigl[\boldsymbol s_{\boldsymbol\theta}(\boldsymbol x)^\top\nabla_{\boldsymbol x}\log p(\boldsymbol x)\bigr]
&=\int\boldsymbol s_{\boldsymbol\theta}(\boldsymbol x)^\top\nabla p(\boldsymbol x)\,d\boldsymbol x
=-\int p(\boldsymbol x)\,\nabla\cdot\boldsymbol s_{\boldsymbol\theta}(\boldsymbol x)\,d\boldsymbol x \\
&\qquad(\text{分部积分；}p\boldsymbol s_{\boldsymbol\theta}\text{ 在无穷远处趋于零}),\\
J_{\mathrm{ESM}}(\boldsymbol\theta)
&=\mathbb E_{\boldsymbol x\sim p}\Bigl[\tfrac12\|\boldsymbol s_{\boldsymbol\theta}(\boldsymbol x)\|^2+\nabla\cdot\boldsymbol s_{\boldsymbol\theta}(\boldsymbol x)\Bigr]+C .
\end{aligned}
$$
现在目标只含网络与样本（完整步骤见[附录](/notes/diffusion-theory/appendix-method-recipes/#legacy-04-eq-142)），却有两个新问题。其一是代价：$\nabla\cdot\boldsymbol s_{\boldsymbol\theta}$ 是 $d\times d$ Jacobian 的迹，与[第 3 章 CNF 的 divergence](/notes/diffusion-theory/03-ode-and-density/#sec-cnf-mle-cost) 完全相同：精确计算要 $d$ 次反向传播，用随机投影估计（sliced score matching）则引入方差。其二更根本：图像集中在低维流形附近，$p_{\mathrm{data}}$ 在流形外几乎为零甚至没有密度，$\nabla_{\boldsymbol x}\log p_{\mathrm{data}}$ 无定义；即便有定义，低密度区域几乎没有训练样本，网络在那里学不准——而生成恰恰要从远离数据的地方出发。

<strong>第三次尝试：先加噪声再匹配（denoising score matching）。</strong> 把数据换成加噪后的版本 $\boldsymbol z=a\boldsymbol x+b\boldsymbol e$，其中 $a>0$、$b>0$ 是固定的标量，$\boldsymbol e\sim\mathcal N(\boldsymbol 0,\boldsymbol I_d)$ 与数据独立。加噪后的密度 $p_b$ 处处为正且光滑，前面两个问题同时消失；剩下的是标签，它由下面的定理给出。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：去噪 score matching</div>

<strong>定理。</strong> 对加噪数据回归 score，可以用抽样时已知的噪声作标签，目标只差一个与参数无关的常数。设 $\boldsymbol x\sim p_{\mathrm{data}}$，$\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$ 与之独立，$\boldsymbol z=a\boldsymbol x+b\boldsymbol e$ 的密度为 $p_b$，给定 $\boldsymbol x$ 的条件密度为 $q(\boldsymbol z\mid\boldsymbol x)=\mathcal N(\boldsymbol z;a\boldsymbol x,b^2\boldsymbol I_d)$。对任意使下式有限的 $\boldsymbol s_{\boldsymbol\theta}$，

<a id="eq-dsm-identity"></a>

$$
\mathbb E_{\boldsymbol z\sim p_b}\bigl\|\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z)-\nabla_{\boldsymbol z}\log p_b(\boldsymbol z)\bigr\|^2
=\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}},\,\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}\Bigl\|\boldsymbol s_{\boldsymbol\theta}(a\boldsymbol x+b\boldsymbol e)+\frac{\boldsymbol e}{b}\Bigr\|^2+C,
$$
其中 $C$ 不依赖 $\boldsymbol\theta$。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 两边展开平方后，$\|\boldsymbol s_{\boldsymbol\theta}\|^2$ 项相同（$\boldsymbol z$ 的分布都是 $p_b$），不含 $\boldsymbol\theta$ 的项并入常数，只需比较交叉项。条件 score 为 $\nabla_{\boldsymbol z}\log q(\boldsymbol z\mid\boldsymbol x)=-(\boldsymbol z-a\boldsymbol x)/b^2=-\boldsymbol e/b$。由 $p_b(\boldsymbol z)=\int q(\boldsymbol z\mid\boldsymbol x)p_{\mathrm{data}}(\boldsymbol x)\,d\boldsymbol x$，在积分号下求梯度：

<a id="eq-dsm-cross-term"></a>

$$
\begin{aligned}
\mathbb E_{\boldsymbol z\sim p_b}\bigl[\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z)^\top\nabla_{\boldsymbol z}\log p_b(\boldsymbol z)\bigr]
&=\int\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z)^\top\nabla p_b(\boldsymbol z)\,d\boldsymbol z\\
&=\iint\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z)^\top\nabla_{\boldsymbol z}q(\boldsymbol z\mid\boldsymbol x)\,p_{\mathrm{data}}(\boldsymbol x)\,d\boldsymbol x\,d\boldsymbol z\\
&=\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}},\,\boldsymbol z\sim q(\boldsymbol z\mid\boldsymbol x)}\bigl[\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z)^\top\nabla_{\boldsymbol z}\log q(\boldsymbol z\mid\boldsymbol x)\bigr]\\
&=\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}},\,\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}\Bigl[\boldsymbol s_{\boldsymbol\theta}(a\boldsymbol x+b\boldsymbol e)^\top\Bigl(-\frac{\boldsymbol e}{b}\Bigr)\Bigr].
\end{aligned}
$$
四个等号依次用了：$p_b\nabla\log p_b=\nabla p_b$；代入 $p_b$ 的积分式并交换求导与积分；$\nabla_{\boldsymbol z}q=q\nabla_{\boldsymbol z}\log q$；重参数化 $\boldsymbol z=a\boldsymbol x+b\boldsymbol e$。

两边交叉项相等，定理得证。这和[第 4 章条件流匹配](/notes/diffusion-theory/04-learning-the-flow/#sec-cfm-gradient)的论证相同：边缘量是条件量的后验平均，回归条件量与回归边缘量只差常数。

</div>

<span style="color: #B52B2B;">标签 $-\boldsymbol e/b$ 是抽样时就知道的噪声，不需要任何 Jacobian；代价是学到的是加噪数据的 score，而不是数据本身的 score。</span>

这里的条件化技巧与[第 4 章的条件速度](/notes/diffusion-theory/04-learning-the-flow/#fig-principles-5-8)完全相同：边缘 score 是对所有可能干净样本按后验加权的平均，无法直接计算；固定一个训练样本后，条件 score 是指向它的闭式向量。

噪声越小越接近数据，但低密度区覆盖越差；噪声越大覆盖越好，但离数据越远。

<strong>为什么一个噪声尺度不够：Langevin 的混合问题。</strong> 假设我们真的拿到了精确的数据 score，能否只靠它采样？Langevin 动力学 $d\boldsymbol x_u=\nabla_{\boldsymbol x}\log p(\boldsymbol x_u)\,du+\sqrt2\,d\boldsymbol w_u$ 的平稳分布正是 $p$，但到达平稳的速度取决于 mode 之间的势垒。取一维对称混合 $p=\tfrac12\mathcal N(-\mu,\sigma^2)+\tfrac12\mathcal N(\mu,\sigma^2)$，势函数 $U=-\log p$ 在 mode 中心与谷底之间的势垒为

<a id="eq-langevin-barrier"></a>

$$
\Delta U=\log p(\mu)-\log p(0)
\approx\log\Bigl[\tfrac12(2\pi\sigma^2)^{-1/2}\Bigr]-\log\Bigl[(2\pi\sigma^2)^{-1/2}e^{-\mu^2/(2\sigma^2)}\Bigr]
=\frac{\mu^2}{2\sigma^2}-\log2 ,
$$
由 Arrhenius–Kramers 公式，跨越一次势垒的平均时间按 $e^{\Delta U}$ 增长。取 $\mu=3,\ \sigma=0.5$（与[第 3 章的拉伸算例](/notes/diffusion-theory/03-ode-and-density/#eq-flow-quantile-stretch)相同），$\Delta U\approx17.3$，跨越时间约为 $3\times10^7$ 个单位时间量级。后果是：从噪声初始化的粒子按"最近的盆地"落入某个 mode 后几乎不再离开，各 mode 的比例由初始化决定，而不是由数据中的权重决定。噪声尺度很大时两个 mode 融为一个、势垒消失，Langevin 混合很快，但分布离数据很远。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：从多个噪声尺度到 diffusion</div>

单一噪声尺度要么覆盖差，要么离数据远。解决办法是同时学一族噪声尺度 $b_1>b_2>\cdots$ 上的 score，从大噪声开始采样、逐级减小噪声（annealed Langevin，NCSN/SMLD，见[附录](/notes/diffusion-theory/appendix-method-recipes/#legacy-05-sec-annealed-langevin)）。把离散的噪声尺度连续化，就得到前向 SDE 的边缘族 $p_\tau$；这正是 [§5.4 统一训练式](#sec-unified-score-training)要学的对象。

</div>

<a id="fig-principles-4-1"></a>



![加噪程度增加时，score 场（箭头）从指向三个数据 mode 逐渐变成指向单个中心；大噪声处 score 平滑、易学，小噪声处 score 精细。](/notes-assets/diff_theory/figures/redraw/score_field_noise.png)

<a id="sec-linear-sde-kernel"></a>

### 5.2. 为什么线性 SDE 的扰动核可以精确求出

[§5.1](#sec-score-matching-attempts) 的结论是：要在一整族噪声尺度上做去噪 score matching。剩下目标里的第一处困难：训练时要直接采到任意时刻的带噪状态，而不是每次先模拟整条 SDE。这需要条件密度 $q_\tau(\boldsymbol z\mid\boldsymbol x)$ 的闭式，称为<strong>扰动核</strong>。只要 drift 对状态线性、扩散系数只依赖时间，扰动核就是 Gaussian，均值与方差可以写成积分；VE、VP 与 sub-VP 都属于这一类（[Score SDE](https://arxiv.org/abs/2011.13456v2) Appendix B）。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：线性 SDE 的解与 Gaussian 扰动核</div>

<strong>定理。</strong> 设 $\kappa:[0,T]\to\mathbb R$ 连续，$g:[0,T]\to[0,\infty)$ 平方可积，$\boldsymbol w_\tau\in\mathbb R^d$ 是标准 Brownian 运动，初值 $\boldsymbol z_0$ 与它独立且二阶矩有限。线性 SDE 的解及其系数为

<a id="eq-linear-sde-kernel"></a>

$$
\begin{gathered}
d\boldsymbol z_\tau=\kappa(\tau)\boldsymbol z_\tau d\tau+g(\tau)d\boldsymbol w_\tau,\qquad
a_\tau=\exp\!\left(\int_0^\tau\kappa(u)du\right),\\
\boldsymbol z_\tau=a_\tau\boldsymbol z_0+
 a_\tau\int_0^\tau a_u^{-1}g(u)d\boldsymbol w_u,\qquad
b_\tau^2=a_\tau^2\int_0^\tau a_u^{-2}g(u)^2du,
\end{gathered}
$$
其中 $a_\tau$ 是信号系数，$b_\tau$ 是每个坐标新增噪声的标准差（与[第 4 章的路径系数](/notes/diffusion-theory/04-learning-the-flow/#eq-101) $a_t,b_t$ 是同一对系数，只是按加噪时间书写，见 [§5.5 的约定](#conv-two-clocks)）。固定 $\boldsymbol z_0=\boldsymbol x$，在 $b_\tau>0$ 的时刻，扰动核为

<a id="eq-linear-gaussian-kernel"></a>

$$
q_\tau(\boldsymbol z\mid\boldsymbol x)
=\mathcal N(\boldsymbol z;a_\tau\boldsymbol x,b_\tau^2\boldsymbol I_d).
$$
不固定初值时，若 $\boldsymbol z_0$ 的均值为 $\boldsymbol\mu_0$、协方差为 $\boldsymbol\Sigma_0$，则 $\boldsymbol z_\tau$ 的均值为 $a_\tau\boldsymbol\mu_0$，协方差为 $a_\tau^2\boldsymbol\Sigma_0+b_\tau^2\boldsymbol I_d$。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> $a_\tau^{-1}$ 是确定性函数，满足 $\frac{d}{d\tau}a_\tau^{-1}=-\kappa(\tau)a_\tau^{-1}$。用它作积分因子，两个 drift 项相消：

<a id="eq-linear-sde-integrating-factor"></a>
<a id="eq-covariance-integrating-factor"></a>

$$
\begin{gathered}
d(a_\tau^{-1}\boldsymbol z_\tau)
=a_\tau^{-1}d\boldsymbol z_\tau
-\kappa(\tau)a_\tau^{-1}\boldsymbol z_\tau d\tau =a_\tau^{-1}g(\tau)d\boldsymbol w_\tau,\\
a_\tau^{-1}\boldsymbol z_\tau-\boldsymbol z_0
=\int_0^\tau a_u^{-1}g(u)d\boldsymbol w_u.
\end{gathered}
$$
右侧是确定性被积函数的 Itô 积分，由[它的 Gaussian 性](#eq-ito-gaussian)，服从 $\mathcal N\bigl(\boldsymbol0,\int_0^\tau a_u^{-2}g(u)^2du\,\boldsymbol I_d\bigr)$。两边乘以 $a_\tau$ 即得扰动核。初值与这项独立，协方差相加，得到不固定初值时的结果。

</div>

<a id="sec-sde-moment-equations"></a>
<a id="eq-sde-moment-equations"></a>
<a id="eq-covariance-moment-proof"></a>

实际设计过程时，往往已知 $a_\tau,b_\tau$ 而要反求 $\kappa,g$。对定理中两个系数的定义式求导即可：

<a id="eq-linear-moment-odes"></a>

$$
\frac{da_\tau}{d\tau}=\kappa(\tau)a_\tau,\qquad
\frac{db_\tau^2}{d\tau}=2\kappa(\tau)b_\tau^2+g(\tau)^2,\qquad a_0=1,\ b_0=0 .
$$
第二式右端第一项来自对 $a_\tau^2$ 求导，第二项来自对积分上限求导。它就是 [§4 算例](#eq-159)中的方差方程：drift 按 $2\kappa$ 缩放已有的方差，噪声每单位时间新增 $g^2$。

<a id="sec-vp-ve-kernel-details"></a>

### 5.3. 代入 VP 与 VE，区分条件方差和总方差

<strong>VP。</strong> drift 让状态线性收缩，同时注入噪声；它是[后面 DDPM 小步加噪](#eq-ddpm-sde-limit)的连续极限。取连续的正函数 $\beta(\tau)$ 作噪声率，

<a id="eq-175"></a>

$$
d\boldsymbol{z}_\tau=-\frac12\beta(\tau)\boldsymbol{z}_\tau d\tau
+\sqrt{\beta(\tau)}d\boldsymbol{w}_\tau.
$$
这是 $\kappa=-\beta/2$、$g^2=\beta$ 的线性 SDE。代入[定理](#eq-linear-sde-kernel)，并注意 $\frac{d}{du}a_u^{-2}=\beta(u)a_u^{-2}$，积分可以直接算出：

<a id="eq-176"></a>
<a id="eq-177"></a>
<a id="eq-178"></a>
<a id="eq-179"></a>
<a id="eq-180"></a>
<a id="eq-181"></a>

$$
\begin{gathered}
a_\tau=\exp\left[-\frac12\int_0^\tau\beta(u)du\right],\\
b_\tau^2=a_\tau^2\int_0^\tau a_u^{-2}\beta(u)\,du
=a_\tau^2\bigl(a_\tau^{-2}-a_0^{-2}\bigr)=1-a_\tau^2 .
\end{gathered}
$$
所以给定数据后

<a id="eq-182"></a>

$$
\boldsymbol{z}_\tau\mid \boldsymbol{x}\sim\mathcal N(a_\tau \boldsymbol{x},(1-a_\tau^2)\boldsymbol I_d).
$$
<a id="eq-183"></a>
<a id="eq-184"></a>

<strong>VE（variance exploding，方差增大）。</strong> 去掉收缩，取 $\kappa=0$，过程为 $d\boldsymbol z_\tau=g(\tau)\,d\boldsymbol w_\tau$，于是 $a_\tau=1$、$b_\tau^2=\int_0^\tau g(u)^2du$。实际使用时先选定噪声尺度 $b_\tau$，再由 $g(\tau)^2=\frac{d}{d\tau}b_\tau^2$ 求扩散系数。

<a id="sec-ve-discrete-origin"></a>

VE 来自 §5.1 末尾的多噪声层做法。[Score SDE](https://arxiv.org/abs/2011.13456v2) §2.1 与 §3 把 SMLD（score matching with Langevin dynamics，其网络称为 NCSN）的离散噪声层写成一条链：设噪声标准差 $b_k$ 递增，$b_0=0$、$\boldsymbol z_0=\boldsymbol x$，每步加一份独立噪声 $\boldsymbol\xi_k\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$，增加的方差是相邻两层方差之差：

<a id="eq-ve-telescoping"></a>

$$
\begin{gathered}
\boldsymbol z_k=\boldsymbol z_{k-1}+\sqrt{b_k^2-b_{k-1}^2}\,\boldsymbol\xi_k,\qquad \boldsymbol z_k=\boldsymbol x+\sum_{j=1}^k\sqrt{b_j^2-b_{j-1}^2}\,\boldsymbol\xi_j,\\
\operatorname{Cov}(\boldsymbol z_k\mid\boldsymbol x)
=\sum_{j=1}^k(b_j^2-b_{j-1}^2)\boldsymbol I_d=b_k^2\boldsymbol I_d.
\end{gathered}
$$
各步方差相加，中间项逐项消去，第 $k$ 层的总方差恰为 $b_k^2$。网格加密时 $b_{\tau+h}^2-b_\tau^2\approx\frac{db_\tau^2}{d\tau}h$，而 Brownian 增量的方差是 $h$，所以极限的扩散系数正是 $g(\tau)^2=\frac{db_\tau^2}{d\tau}$。若最低一层噪声 $b_0>0$，起点先加一份标准差为 $b_0$ 的噪声，上面的方差仍为 $b_k^2$。

<a id="sec-vp-variance-meaning"></a>

<strong>名称指的是总方差。</strong> 上面的 $1-a_\tau^2$ 是给定数据后的条件方差，它从零增长到接近 $1$。VP（variance preserving，方差保持）说的是整批样本的总协方差。设数据协方差为 $\boldsymbol\Sigma_x$，由[定理](#eq-linear-gaussian-kernel)，VP 过程的总协方差为

<a id="eq-vp-total-variance"></a>

$$
\operatorname{Cov}(\boldsymbol z_\tau)
=a_\tau^2\boldsymbol\Sigma_x+(1-a_\tau^2)\boldsymbol I_d =\boldsymbol I_d+a_\tau^2(\boldsymbol\Sigma_x-\boldsymbol I_d).
$$
数据已标准化（$\boldsymbol\Sigma_x=\boldsymbol I_d$）时总协方差始终是 $\boldsymbol I_d$；一般数据的总协方差随 $a_\tau^2\to0$ 趋于 $\boldsymbol I_d$。VE 没有收缩项，总协方差 $\boldsymbol\Sigma_x+b_\tau^2\boldsymbol I_d$ 随噪声尺度一直增大。

加噪时长有限，终点只是近似 Gaussian：VP 的 $a_T$ 很小但不为零，VE 的终点仍以数据为中心。生成时从标准 prior 出发会带来一份起始误差，[第 6 章](/notes/diffusion-theory/06-sampling-and-error/)把它与离散误差分开计算。

<a id="sec-terminal-snr"></a>

<strong>$a_T$ 要多小才够？</strong> 由[总协方差公式](#eq-vp-total-variance)，数据在某个协方差特征方向上的方差为 $\lambda$ 时，该方向的终点方差是 $V_T=1+a_T^2(\lambda-1)$。所以需要的是 $a_T^2\lambda\ll1$，而不只是 $a_T^2\ll1$。图像中 $\lambda$ 最大的方向之一是整幅图的平均亮度：一个通道有 $d$ 个位置、各图像的通道均值标准差为 $s$ 时，单位方向 $\frac{1}{\sqrt d}(1,\ldots,1)^\top$ 上的方差是 $\lambda=ds^2$，随位置数成正比增大。

以 Stable Diffusion 的调度为例：$\sqrt{\beta_k}$ 从 $\sqrt{0.00085}$ 线性增加到 $\sqrt{0.012}$，共 1000 步，终点 $\bar\alpha_{1000}=a_T^2\approx0.0047$，$a_T\approx0.068$，看起来已经很小。但 latent 每个通道有 $d=64\times64=4096$ 个位置，取 $s=1$：

<a id="eq-terminal-snr"></a>

$$
a_T\sqrt\lambda\approx0.0683\times64\approx4.4,\qquad
V_T\approx1+0.0047\times4095\approx20 .
$$
加噪到最后一步，亮度信号仍是噪声标准差的 4 倍多，几乎可以直接读出。生成时却从 $\mathcal N(\boldsymbol0,\boldsymbol I_d)$ 出发，这个方向的方差是 $1$ 而不是 $20$。Gaussian 数据的 probability flow ODE 只对各方向作线性缩放，起点标准差只有应有值的 $1/\sqrt{V_T}\approx0.22$，终点也就缩小到同样的比例：生成图像平均亮度的标准差只有真实值的约 $22\%$，都挤在中间亮度附近，很难画出全黑或全白的图。$s$ 取 $0.5$ 时也只恢复到约 $42\%$。

[Lin 等人](https://arxiv.org/abs/2305.08891)指出了这一训练与采样的不一致，并给出修正：重新缩放调度，使 $a_T=0$；改用 $v$-pred，因为 $a_T=0$ 时 $\boldsymbol z_T$ 就是噪声，噪声预测只需照抄输入，也无法由它除以 $a_T$ 还原数据；采样必须从最后一步 $k=N$ 开始。第 4 章的直线插值在噪声端本来就有 $a_0=0$，没有这个问题。

<a id="sec-smld-ncsn"></a>
<a id="sec-noise-schedule-details"></a>
<a id="sec-unified-score-training"></a>

### 5.4. 同一个 Gaussian 扰动怎样统一 score 训练

现在把两部分合起来。§5.1 给出了标签，§5.2–§5.3 给出了任意时刻的 $a_\tau$ 与 $b_\tau>0$。固定 $\tau$，直接抽数据 $\boldsymbol x\sim p_{\mathrm{data}}$ 与独立噪声 $\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$，组合出带噪状态，不必模拟 SDE。令 $\boldsymbol s_{\boldsymbol\theta}:\mathbb R^d\times(0,T]\to\mathbb R^d$ 为 score 网络，$\rho$ 为时间采样密度，权重取 $b_\tau^2$，则

<a id="eq-unified-score-training"></a>

$$
\begin{gathered}
\boldsymbol z_\tau=a_\tau\boldsymbol x+b_\tau\boldsymbol e,\\
\boldsymbol\epsilon_{\boldsymbol\theta}(\boldsymbol z,\tau)
=-b_\tau\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z,\tau),\\
\begin{aligned}
\mathcal L(\boldsymbol\theta)
&=\mathbb E_{\tau\sim\rho,\,\boldsymbol x\sim p_{\mathrm{data}},\,\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}
\left[b_\tau^2\left\|\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z_\tau,\tau)
+\frac{\boldsymbol e}{b_\tau}\right\|^2\right]\\
&=\mathbb E_{\tau\sim\rho,\,\boldsymbol x\sim p_{\mathrm{data}},\,\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}
\left\|\boldsymbol\epsilon_{\boldsymbol\theta}(\boldsymbol z_\tau,\tau)-\boldsymbol e\right\|^2.
\end{aligned}
\end{gathered}
$$
由[去噪 score matching 定理](#eq-dsm-identity)，每个时刻的最优解都是边缘 score；权重 $b_\tau^2$ 使 loss 变成噪声的 MSE，标签的尺度不随 $\tau$ 变化。VE 与 VP 只在 $a_\tau,b_\tau$ 上不同，SMLD/NCSN 与 DDPM 因此是同一个回归问题（[Score SDE](https://arxiv.org/abs/2011.13456v2) §2–3）。SMLD 在各噪声层内用 Langevin 采样，见[第 6 章的校正器](/notes/diffusion-theory/06-sampling-and-error/#sec-langevin-corrector)；原始的离散配方见[附录](/notes/diffusion-theory/appendix-method-recipes/#legacy-05-sec-smld-ncsn)。

<a id="sec-subvp-kernel"></a>

常用的三种扰动核汇总如下，其中 $B_\tau=\int_0^\tau\beta(u)du$。sub-VP 与 VP 的 drift 相同，但注入的噪声更小：

| 扰动 | drift 系数 $\kappa(\tau)$ | 扩散系数平方 $g(\tau)^2$ | 信号系数 $a_\tau$ | 条件方差 $b_\tau^2$ |
|---|---|---|---|---|
| VE，干净起点且 $b_0=0$ | $0$ | $db_\tau^2/d\tau$ | $1$ | $b_\tau^2$ |
| VP | $-\beta(\tau)/2$ | $\beta(\tau)$ | $e^{-B_\tau/2}$ | $1-e^{-B_\tau}$ |
| sub-VP | $-\beta(\tau)/2$ | $\beta(\tau)(1-e^{-2B_\tau})$ | $e^{-B_\tau/2}$ | $(1-e^{-B_\tau})^2$ |

各行的 $a_\tau,b_\tau^2$ 都由[系数方程](#eq-linear-moment-odes)得到，sub-VP 的积分见[附录](/notes/diffusion-theory/appendix-method-recipes/#legacy-05-sec-subvp-kernel)，具体的噪声调度与端点取值见[附录](/notes/diffusion-theory/appendix-method-recipes/#legacy-05-sec-noise-schedule-details)。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：换扰动核不换回归原理</div>

训练时先由 $a_\tau,b_\tau$ 组合数据与噪声，再让网络回归这份噪声；采样时把预测除以 $-b_\tau$ 得到 score，代入相应 SDE 或 ODE。换扰动核只换这两个系数，回归目标不变。

</div>

<a id="sec-ve-vp-conditional"></a>

### 5.5. 从 Gaussian 条件 flow 求 VE 与 VP 的生成速度

VE 与 VP 的扰动核都是 Gaussian，所以 diffusion 的条件路径也是[仿射 Gaussian flow](/notes/diffusion-theory/04-learning-the-flow/#sec-gaussian-affine-flow)，可以求出相应的条件速度，像 FM 那样直接回归（[Flow Matching](https://arxiv.org/abs/2210.02747v2) §4.1）。两种写法的时间方向相反，先约定记号。

<a id="conv-two-clocks"></a>

<div class="note-env note-env-convention">
<div class="note-env-title">Convention：两个方向的时间与固定端点</div>

本节其余部分取总时长 $T=1$，加噪时间为 $\tau$，生成时间为 $t=1-\tau$。

路径系数用下标字母区分时钟：$a_\tau,b_\tau$ 按加噪时间书写，$a_t,b_t$ 按生成时间书写（即[第 4 章的路径系数](/notes/diffusion-theory/04-learning-the-flow/#eq-101)）。两者描述同一条路径，在对应时刻相等：$a_t=a_\tau\big|_{\tau=1-t}$，$b_t=b_\tau\big|_{\tau=1-t}$，求导时多一个负号：$\frac{da_t}{dt}=-\frac{da_\tau}{d\tau}\big|_{\tau=1-t}$。不写 $a_{1-t}$ 这类复合下标。用圆括号书写的函数 $\beta(\tau)$、$\kappa(\tau)$、$g(\tau)$ 可以直接代入 $1-t$。条件密度在两个时钟下的关系是 $p_t(\boldsymbol z\mid\boldsymbol x)=q_\tau(\boldsymbol z\mid\boldsymbol x)\big|_{\tau=1-t}$。

</div>

<strong>VE。</strong> 条件路径的均值恒为 $\boldsymbol x$，标准差 $b_t$ 随生成时间减小。代入仿射 flow 的速度公式 $\boldsymbol u_t(\boldsymbol z\mid\boldsymbol x)=\partial_t\boldsymbol\mu_t+\frac{1}{\sigma_t}\frac{d\sigma_t}{dt}(\boldsymbol z-\boldsymbol\mu_t)$：

<a id="eq-ve-conditional-flow"></a>

$$
\begin{gathered}
\boldsymbol\mu_t(\boldsymbol x)=\boldsymbol x,\qquad
\sigma_t=b_t,\\
\partial_t\boldsymbol\mu_t(\boldsymbol x)=\boldsymbol0,\qquad
\frac{d\sigma_t}{dt}=\frac{db_t}{dt}=-\frac{db_\tau}{d\tau},\quad\tau=1-t,\\
\boldsymbol u_t^{\mathrm{VE}}(\boldsymbol z\mid\boldsymbol x)
=-\frac{1}{b_\tau}\frac{db_\tau}{d\tau}(\boldsymbol z-\boldsymbol x).
\end{gathered}
$$
条件速度把当前位置拉向数据端点。例如取 $b_\tau=b_{\min}(b_{\max}/b_{\min})^\tau$，拉力系数 $\frac{1}{b_\tau}\frac{db_\tau}{d\tau}=\log(b_{\max}/b_{\min})$ 是常数。

<strong>VP。</strong> 均值为 $a_t\boldsymbol x$，标准差为 $\sqrt{1-a_t^2}$，两者对生成时间的导数为

<a id="eq-vp-conditional-schedule"></a>

$$
\begin{gathered}
\boldsymbol\mu_t(\boldsymbol x)=a_t\boldsymbol x,\qquad
\sigma_t=b_t=\sqrt{1-a_t^2},\qquad \tau=1-t,\\
\frac{da_\tau}{d\tau}=-\frac12\beta(\tau)a_\tau,\qquad
\partial_t\boldsymbol\mu_t=\frac{da_t}{dt}\boldsymbol x=-\frac{da_\tau}{d\tau}\boldsymbol x,\\
\frac{d\sigma_t}{dt}
=\frac{1}{2\sqrt{1-a_t^2}}\frac{d}{dt}(1-a_t^2)
=-\frac{a_t}{\sqrt{1-a_t^2}}\frac{da_t}{dt}
=\frac{a_\tau}{\sqrt{1-a_\tau^2}}\frac{da_\tau}{d\tau}.
\end{gathered}
$$
最后一个等号中两个负号相消。代入同一个速度公式：

<a id="eq-vp-conditional-velocity"></a>

$$
\begin{aligned}
\boldsymbol u_t^{\mathrm{VP}}(\boldsymbol z\mid\boldsymbol x)
&=\frac{a_\tau}{1-a_\tau^2}\frac{da_\tau}{d\tau}(\boldsymbol z-a_\tau\boldsymbol x)-\frac{da_\tau}{d\tau}\boldsymbol x\\&=\frac{1}{1-a_\tau^2}\frac{da_\tau}{d\tau}
[a_\tau\boldsymbol z-a_\tau^2\boldsymbol x-(1-a_\tau^2)\boldsymbol x] =\frac{1}{1-a_\tau^2}\frac{da_\tau}{d\tau}(a_\tau\boldsymbol z-\boldsymbol x)\\&=\frac{\beta(\tau)a_\tau}{2(1-a_\tau^2)}(\boldsymbol x-a_\tau\boldsymbol z).
\end{aligned}
$$
干净端点 $\tau=0$ 处 $a_0=1$、分母为零，实际训练把时间截断在它之外。有了这两个标签，就可以按[条件流匹配](/notes/diffusion-theory/04-learning-the-flow/#eq-general-cfm-loss)训练 VE 或 VP 路径上的速度网络，全程不需要模拟 SDE。

<a id="sec-ve-vp-fpe-crosscheck"></a>

也可以从条件 Fokker–Planck 方程推出同样的条件速度，推导与 VE/VP 的训练、采样代码见[附录](/notes/diffusion-theory/appendix-method-recipes/#sec-fpe-crosscheck-moved)。

<a id="sec-diffusion-flow-map"></a>

### 5.6. 把 diffusion 的路径、回归目标与 sampler 接起来

常说"diffusion 是特定概率路径下的 FM"。这句话包含三件事：同一条 Gaussian 路径上 score 与速度可以互相换算；两种回归只差时间权重；换算出的速度就是 probability flow ODE 的速度。下面逐一核对。时间取生成方向 $t=1-\tau$，$\boldsymbol z_t=a_t\boldsymbol x+b_t\boldsymbol e$，$\boldsymbol x\sim p_{\mathrm{data}}$ 与 $\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$ 独立。

<strong>场的换算。</strong> 在 $a_t,b_t$ 都不为零的内部时刻，[Tweedie 定理](/notes/diffusion-theory/04-learning-the-flow/#thm-tweedie)给出

<a id="eq-185"></a>
<a id="eq-186"></a>
<a id="eq-187"></a>
<a id="eq-diffusion-fm-dictionary"></a>

$$
\boldsymbol v_t(\boldsymbol z)=A_t\boldsymbol z+B_t\boldsymbol s_t(\boldsymbol z),\qquad
A_t=\frac{1}{a_t}\frac{da_t}{dt},\qquad
B_t=\frac{b_t^2}{a_t}\frac{da_t}{dt}-b_t\frac{db_t}{dt}.
$$
所以网络可以预测 score 再换算成 $\boldsymbol v_{\boldsymbol\theta}=A_t\boldsymbol z+B_t\boldsymbol s_{\boldsymbol\theta}$，也可以直接回归速度标签 $\boldsymbol u_t=\frac{da_t}{dt}\boldsymbol x+\frac{db_t}{dt}\boldsymbol e$。

<strong>loss 的换算。</strong> 对同一个训练样本，score 标签 $-\boldsymbol e/b_t$ 按同样的系数换算后正是速度标签，因此三种误差成比例：

<a id="eq-diffusion-fm-weight"></a>

$$
\begin{aligned}
A_t\boldsymbol z_t+B_t(-\boldsymbol e/b_t)
&=\frac{da_t}{dt}\boldsymbol x
+\left[\frac{b_t}{a_t}\frac{da_t}{dt}-\frac{B_t}{b_t}\right]\boldsymbol e\\
&=\frac{da_t}{dt}\boldsymbol x+\frac{db_t}{dt}\boldsymbol e
=\boldsymbol u_t,\\
\|\boldsymbol v_{\boldsymbol\theta}-\boldsymbol u_t\|^2
&=B_t^2\|\boldsymbol s_{\boldsymbol\theta}+\boldsymbol e/b_t\|^2,\\
\|\boldsymbol\epsilon_{\boldsymbol\theta}-\boldsymbol e\|^2
&=b_t^2\|\boldsymbol s_{\boldsymbol\theta}+\boldsymbol e/b_t\|^2,
\qquad\boldsymbol\epsilon_{\boldsymbol\theta}=-b_t\boldsymbol s_{\boldsymbol\theta}.
\end{aligned}
$$
三种 MSE 只差 $B_t^2$、$b_t^2$ 这样的时间权重。按权重换算后梯度相同；都不加权时，它们对各时刻的侧重不同，这一影响已在[第 4 章 §8](/notes/diffusion-theory/04-learning-the-flow/#sec-loss-weights)分析。

<strong>采样的换算。</strong> 对线性前向 drift $\boldsymbol f(\boldsymbol z,\tau)=\kappa(\tau)\boldsymbol z$，把[系数方程](#eq-linear-moment-odes)反转时钟后代入 $A_t,B_t$：

<a id="eq-diffusion-fm-sampler"></a>

$$
\begin{aligned}
A_t&=-\kappa(1-t),\\
b_t\frac{db_t}{dt}
&=-\frac12\left.\frac{db_\tau^2}{d\tau}\right|_{\tau=1-t}
=-\kappa(1-t)b_t^2-\frac12g(1-t)^2,\\
B_t&=-\kappa(1-t)b_t^2
+\kappa(1-t)b_t^2+\frac12g(1-t)^2
=\frac12g(1-t)^2,\\
\boldsymbol v_t(\boldsymbol z)
&=-\boldsymbol f(\boldsymbol z,1-t)+\frac12g(1-t)^2\boldsymbol s_t(\boldsymbol z).
\end{aligned}
$$
最后一行正是[反向 probability flow ODE](#eq-174) 的速度，对 VE、VP 与任何线性 SDE 都成立。同一个 score 若用于[反向 SDE](#sec-reverse-time-sde)，系数由 $\frac12g^2$ 变为 $g^2$，并加入幅度为 $g$ 的噪声。

所以在总体最优处，diffusion 的 score 回归与同一条路径上的速度回归学的是同一个场。有限网络训练出的结果仍会不同，差别来自网络直接输出哪个量，以及各时刻的权重。

<a id="sec-schedule-equivalence"></a>

### 5.7. 换一个调度，只是换时间和尺度

§5.5 求出了 VE、VP 与直线插值各自的速度，三者的公式看起来差别很大。一个自然的问题是：用 VP 路径训练好的速度场，能否不重新训练，直接按直线路径的时间网格采样？如果能，三种路径的差别就只在数值求解上，而不在生成的分布上。答案是肯定的（[FM Guide](https://arxiv.org/abs/2412.06264) §4.8.2）。

先看两条路径的状态之间是什么关系。设两组调度 $(a_t,b_t)$ 与 $(\bar a_{\bar t},\bar b_{\bar t})$ 使用同一对端点 $(\boldsymbol e,\boldsymbol x)\sim\pi$，状态分别为 $\boldsymbol z_t=a_t\boldsymbol x+b_t\boldsymbol e$ 与 $\bar{\boldsymbol z}_{\bar t}=\bar a_{\bar t}\boldsymbol x+\bar b_{\bar t}\boldsymbol e$。两者的比例 $a/b$ 都是信噪比的平方根，所以只要在两条路径上找到对数信噪比 $\eta=\log(a^2/b^2)$ 相同的时刻，两个状态就只差一个正的缩放。设 $\eta(t)=\log(a_t^2/b_t^2)$ 在 $(0,1]$ 上严格递增，定义时间映射与缩放 $t_\cdot,c_\cdot:[0,1]\to[0,\infty)$：

<a id="eq-schedule-time-scale"></a>

$$
\eta(t_{\bar t})=\bar\eta(\bar t),\qquad c_{\bar t}=\frac{\bar b_{\bar t}}{b_{t_{\bar t}}}=\frac{\bar a_{\bar t}}{a_{t_{\bar t}}},\qquad
\bar{\boldsymbol z}_{\bar t}=c_{\bar t}\bigl(a_{t_{\bar t}}\boldsymbol x+b_{t_{\bar t}}\boldsymbol e\bigr)=c_{\bar t}\boldsymbol z_{t_{\bar t}}.
$$
第二个等号来自 $\bar a_{\bar t}/\bar b_{\bar t}=a_{t_{\bar t}}/b_{t_{\bar t}}$。状态只差缩放，边缘速度也就可以互相换算。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：调度变换下的边缘速度与终点</div>

<strong>定理。</strong> 设两组调度 $a,b,\bar a,\bar b:[0,1]\to[0,\infty)$ 连续可微，在 $(0,1]$ 上 $a,\bar a>0$，在 $[0,1]$ 上 $b,\bar b>0$（末端噪声 $b_1,\bar b_1$ 取小的正数，避免无穷大信噪比），对数信噪比 $\eta,\bar\eta$ 在 $(0,1]$ 上严格递增，且端点值相同：$a_0=\bar a_0=0$，$b_0=\bar b_0$，$a_1=\bar a_1$，$b_1=\bar b_1$。记 $\boldsymbol v_t(\boldsymbol z)$ 为路径 $\boldsymbol z_t$ 的边缘速度，$t_{\bar t},c_{\bar t}$ 由[时间–尺度映射](#eq-schedule-time-scale)定义。那么路径 $\bar{\boldsymbol z}_{\bar t}$ 的边缘速度为

<a id="eq-schedule-theorem"></a>

$$
\bar{\boldsymbol v}_{\bar t}(\boldsymbol z)=\frac{1}{c_{\bar t}}\frac{dc_{\bar t}}{d\bar t}\,\boldsymbol z+c_{\bar t}\frac{dt_{\bar t}}{d\bar t}\,\boldsymbol v_{t_{\bar t}}\!\left(\frac{\boldsymbol z}{c_{\bar t}}\right);
$$
并且两个速度场的 ODE flow 满足 $\bar{\boldsymbol\phi}_{\bar t\leftarrow0}(\boldsymbol e)=c_{\bar t}\,\boldsymbol\phi_{t_{\bar t}\leftarrow0}(\boldsymbol e)$，特别地 $\bar{\boldsymbol\phi}_{1\leftarrow0}=\boldsymbol\phi_{1\leftarrow0}$：从同一个初始噪声出发，两条路径生成同一个样本。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 对 $\bar{\boldsymbol z}_{\bar t}=c_{\bar t}\boldsymbol z_{t_{\bar t}}$ 求导，再对 $\bar{\boldsymbol z}_{\bar t}=\boldsymbol z$ 取条件期望；$c_{\bar t}>0$，所以条件 $\bar{\boldsymbol z}_{\bar t}=\boldsymbol z$ 与 $\boldsymbol z_{t_{\bar t}}=\boldsymbol z/c_{\bar t}$ 相同：

<a id="eq-schedule-velocity"></a>

$$
\begin{aligned}
\bar{\boldsymbol v}_{\bar t}(\boldsymbol z)
&=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\left[\frac{d\bar{\boldsymbol z}_{\bar t}}{d\bar t}\,\middle|\,\bar{\boldsymbol z}_{\bar t}=\boldsymbol z\right]\\
&=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\left[\frac{dc_{\bar t}}{d\bar t}\boldsymbol z_{t_{\bar t}}+c_{\bar t}\frac{dt_{\bar t}}{d\bar t}\left.\frac{d\boldsymbol z_t}{dt}\right|_{t=t_{\bar t}}\,\middle|\,\boldsymbol z_{t_{\bar t}}=\frac{\boldsymbol z}{c_{\bar t}}\right]\\
&=\frac{dc_{\bar t}}{d\bar t}\frac{\boldsymbol z}{c_{\bar t}}+c_{\bar t}\frac{dt_{\bar t}}{d\bar t}\,\boldsymbol v_{t_{\bar t}}\!\left(\frac{\boldsymbol z}{c_{\bar t}}\right).
\end{aligned}
$$
最后一步用到边缘速度是条件速度标签的条件期望（[第 4 章 §2](/notes/diffusion-theory/04-learning-the-flow/#sec-conditional-mixture)）。再令 $\tilde{\boldsymbol z}_{\bar t}=c_{\bar t}\boldsymbol\phi_{t_{\bar t}\leftarrow0}(\boldsymbol e)$，对 $\bar t$ 求导并代入 $\boldsymbol\phi_{t_{\bar t}\leftarrow0}(\boldsymbol e)=\tilde{\boldsymbol z}_{\bar t}/c_{\bar t}$：

<a id="eq-schedule-flow"></a>

$$
\frac{d\tilde{\boldsymbol z}_{\bar t}}{d\bar t}
=\frac{dc_{\bar t}}{d\bar t}\boldsymbol\phi_{t_{\bar t}\leftarrow0}(\boldsymbol e)+c_{\bar t}\frac{dt_{\bar t}}{d\bar t}\,\boldsymbol v_{t_{\bar t}}\bigl(\boldsymbol\phi_{t_{\bar t}\leftarrow0}(\boldsymbol e)\bigr)
=\bar{\boldsymbol v}_{\bar t}(\tilde{\boldsymbol z}_{\bar t}).
$$
$\tilde{\boldsymbol z}_{\bar t}$ 与 $\bar{\boldsymbol\phi}_{\bar t\leftarrow0}(\boldsymbol e)$ 满足同一个 ODE。端点值相同给出 $\eta(1)=\bar\eta(1)$，即 $t_1=1$、$c_1=\bar b_1/b_1=1$；$\bar t\to0$ 时 $\bar\eta(\bar t)\to-\infty$，即 $t_{\bar t}\to0$、$c_0=\bar b_0/b_0=1$。两者初值都是 $\boldsymbol e$，由 ODE 解的唯一性（[第 3 章](/notes/diffusion-theory/03-ode-and-density/#sec-flow-invertibility)）二者相等，代入 $\bar t=1$ 即得结论。

</div>

<strong>算例：从三角调度换到直线调度。</strong> 取三角调度 $a_t=\sin(\pi t/2)$、$b_t=\cos(\pi t/2)$ 与直线调度 $\bar a_{\bar t}=\bar t$、$\bar b_{\bar t}=1-\bar t$（只看内部时刻，端点的无穷大信噪比按上面的小噪声处理）。令两者信噪比相等：

<a id="eq-schedule-example"></a>

$$
\begin{gathered}
\tan\frac{\pi t_{\bar t}}{2}=\frac{\bar t}{1-\bar t},\qquad t_{\bar t}=\frac{2}{\pi}\arctan\frac{\bar t}{1-\bar t},\\
c_{\bar t}=\frac{1-\bar t}{\cos(\pi t_{\bar t}/2)}=(1-\bar t)\sqrt{1+\tan^2\frac{\pi t_{\bar t}}{2}}=(1-\bar t)\sqrt{1+\frac{\bar t^2}{(1-\bar t)^2}}=\sqrt{\bar t^2+(1-\bar t)^2}.
\end{gathered}
$$
第二行用到 $\cos(\arctan y)=1/\sqrt{1+y^2}$。所以直线路径的状态是三角路径在 $t_{\bar t}$ 处的状态乘以 $\sqrt{\bar t^2+(1-\bar t)^2}$：中点 $\bar t=\tfrac12$ 处 $t_{\bar t}=\tfrac12$，缩放为 $1/\sqrt2\approx0.71$，对应直线路径在中段的总方差 $\bar t^2+(1-\bar t)^2$ 小于三角路径的 $1$。反过来，任意满足 $a_t+b_t\ne0$ 的仿射路径都可以写成直线路径的缩放：$a_t\boldsymbol x+b_t\boldsymbol e=(a_t+b_t)\bigl[\bar t\,\boldsymbol x+(1-\bar t)\boldsymbol e\bigr]$，其中 $\bar t=a_t/(a_t+b_t)$（[Principles of Diffusion Models](https://arxiv.org/abs/2510.21890) §6.3.3）。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：调度不改变生成分布，只改变数值难度</div>

在精确速度场与精确求解下，VE、VP、三角与直线调度生成同一个分布，甚至从同一个噪声生成同一个样本；它们只是同一族路径换了时间刻度和整体尺度。因此训练所用的调度与采样所用的时间网格可以分开选择：用一种调度训练，再按[调度变换公式](#eq-schedule-velocity)换到轨迹更直、离散误差更小的调度上采样。实际差别来自有限网络的拟合误差在不同时刻的分配，以及数值求解的离散误差（[第 6 章 §3](/notes/diffusion-theory/06-sampling-and-error/#sec-8)）。

</div>

<a id="sec-ddpm-hvae"></a>

## 6. DDPM：固定加噪编码的层次 latent 模型

连续框架说明了 score 怎样训练、怎样用来生成。回到有限步，还有一个问题没有回答：这些去噪步骤能否直接组成一个概率模型，并从 likelihood 推出训练目标？[层次化 VAE](/notes/diffusion-theory/02-likelihood-and-elbo/#sec-hvae)已经提供了多层 latent 的生成链与 ELBO。[DDPM](https://arxiv.org/abs/2006.11239v2) 在它的基础上做了两个选择：各层 latent 与数据同维；逐层的 encoder 不再学习，固定为 Gaussian 加噪。于是要学的只剩反方向的生成转移。

取层数 $L=N$，观测记为 $\boldsymbol x_0$，第 $k$ 层 latent 记为 $\boldsymbol x_k\in\mathbb R^d$。$q$ 表示固定的前向链，$p_{\boldsymbol\theta}$ 表示要学的反向链。

<strong>前向链（固定的编码器）。</strong> 每一步保留一部分当前状态，再加一份独立的 Gaussian 噪声。先选定每步的噪声方差 $\beta_k$，再定义相应的信号保留系数：

<a id="eq-1"></a>

$$
\beta_k\in(0,1),\qquad \alpha_k=1-\beta_k,\qquad \bar\alpha_k=\prod_{j=1}^k\alpha_j,\qquad \bar\alpha_0=1.
$$
$\alpha_k$ 与 $\bar\alpha_k$ 是信号幅度的平方：乘在状态上的是 $\sqrt{\alpha_k}$，与路径系数 $a_\tau$ 对应的是 $\sqrt{\bar\alpha_k}$。前向转移为

<a id="eq-2"></a>

$$
q(\boldsymbol{x}_k\mid \boldsymbol{x}_{k-1})
=\mathcal N(\boldsymbol{x}_k;\sqrt{\alpha_k}\boldsymbol{x}_{k-1},\beta_k\boldsymbol I_d),
$$
等价于 $\boldsymbol{x}_k=\sqrt{\alpha_k}\boldsymbol{x}_{k-1}+\sqrt{\beta_k}\boldsymbol\xi_k$，其中 $\boldsymbol\xi_k$ 为相互独立且独立于数据的标准高斯。

<strong>反向链（生成模型）。</strong> 从末端 prior 出发逐步采样，各步条件密度相乘得到整条路径的联合密度：

<a id="eq-17"></a>

$$
p_{\boldsymbol{\theta}}(\boldsymbol{x}_{0:N})=p(\boldsymbol{x}_N)\prod_{k=1}^Np_{\boldsymbol{\theta}}(\boldsymbol{x}_{k-1}\mid \boldsymbol{x}_k),\qquad p(\boldsymbol{x}_N)=\mathcal N(\boldsymbol{x}_N;\boldsymbol0,\boldsymbol{I}_d).
$$
每步取 Gaussian $p_{\boldsymbol{\theta}}(\boldsymbol{x}_{k-1}\mid \boldsymbol{x}_k)=\mathcal N(\boldsymbol x_{k-1};\boldsymbol{\mu}_{\boldsymbol{\theta}}(\boldsymbol{x}_k,k),\sigma_k^2\boldsymbol I_d)$，均值由网络给出，方差 $\sigma_k^2>0$ 先固定。对中间状态积分，得到观测数据的 likelihood：

<a id="eq-18"></a>

$$
p_{\boldsymbol{\theta}}(\boldsymbol{x}_0)=\int p_{\boldsymbol{\theta}}(\boldsymbol{x}_{0:N})d\boldsymbol{x}_{1:N}.
$$
<div class="note-env note-env-objective">
<div class="note-env-title">目标：DDPM 的负 ELBO</div>

最大化数据的 log likelihood $\mathbb E_{\boldsymbol x_0\sim p_{\mathrm{data}}}\log p_{\boldsymbol\theta}(\boldsymbol x_0)$。按[层次化 VAE](/notes/diffusion-theory/02-likelihood-and-elbo/#sec-hvae)的做法，以前向链为编码器，改为最小化负 ELBO 的数据平均 $\mathbb E_{\boldsymbol x_0\sim p_{\mathrm{data}}}\mathcal L_{\mathrm{VLB}}(\boldsymbol\theta;\boldsymbol x_0)$，其中

<a id="eq-20"></a>

$$
\mathcal L_{\mathrm{VLB}}=
\mathbb E_{\boldsymbol x_{1:N}\sim q(\boldsymbol x_{1:N}\mid\boldsymbol x_0)}[\log q(\boldsymbol{x}_{1:N}\mid \boldsymbol{x}_0)-\log p_{\boldsymbol{\theta}}(\boldsymbol{x}_0,\boldsymbol{x}_{1:N})].
$$
[§6.2 的定理](#ddpm-stepwise-kl)说明 $\mathcal L_{\mathrm{VLB}}\ge-\log p_{\boldsymbol\theta}(\boldsymbol x_0)$。

<strong>难点。</strong> 这个目标按原样算不动。第一，它是整条 $N$ 步路径上的期望，按路径采样估计方差大，也看不出每一步网络该拟合什么；§6.2 把它拆成逐步 KL。第二，逐步 KL 要比较的真实反向转移 $q(\boldsymbol x_{k-1}\mid\boldsymbol x_k)$ 是 Gaussian 混合，没有闭式；§6.1 改用额外给定干净端点的条件后验，它是单个 Gaussian。第三，训练要抽第 $k$ 步的带噪状态，逐步模拟太贵；§6.1 给出一步采样的闭式。§6.3 再把均值回归改写成噪声回归。

</div>

<a id="fig-ddpm-2"></a>



![DDPM 的两条 Markov 链：橙色是生成方向的反向核 $p_{\boldsymbol\theta}(\boldsymbol x_{k-1}\mid\boldsymbol x_k)$，蓝色虚线是加噪方向的前向核 $q(\boldsymbol x_k\mid\boldsymbol x_{k-1})$；上方小图是同一张图像在各步的加噪结果。 [ref](https://arxiv.org/pdf/2006.11239v2)](/notes-assets/diff_theory/figures/redraw/ddpm_chain.png)

<a id="sec-1"></a>

### 6.1. 固定前向加噪，求可计算的条件反向后验

先解决第三处与第二处困难。前向链的每一步都是线性 Gaussian，所以给定干净数据后，任意一步的状态和相邻两步之间的反向条件分布都有闭式。

<strong>一步加噪。</strong> 给定干净数据，第 $k$ 步的带噪状态仍是 Gaussian，信号按 $\sqrt{\bar\alpha_k}$ 衰减，方差为 $1-\bar\alpha_k$：

<a id="eq-5"></a>

$$
q(\boldsymbol{x}_k\mid \boldsymbol{x}_0)=\mathcal N(\boldsymbol{x}_k;\sqrt{\bar\alpha_k}\boldsymbol{x}_0,(1-\bar\alpha_k)\boldsymbol I_d).
$$
这可以对 $k$ 归纳得到。$k=1$ 时就是前向转移本身。假设第 $k-1$ 步的均值与协方差为 $\sqrt{\bar\alpha_{k-1}}\boldsymbol{x}_0$、$(1-\bar\alpha_{k-1})\boldsymbol I_d$，则第 $k$ 步

<a id="eq-3"></a>

$$
\mathbb E_{\boldsymbol x_k\sim q(\boldsymbol x_k\mid\boldsymbol x_0)}[\boldsymbol{x}_k]
=\sqrt{\alpha_k}\sqrt{\bar\alpha_{k-1}}\boldsymbol{x}_0
=\sqrt{\bar\alpha_k}\boldsymbol{x}_0,
$$
<a id="eq-4"></a>

$$
\operatorname{Cov}(\boldsymbol{x}_k\mid \boldsymbol{x}_0)
=\alpha_k(1-\bar\alpha_{k-1})\boldsymbol I_d+\beta_k\boldsymbol I_d =(\alpha_k+\beta_k-\alpha_k\bar\alpha_{k-1})\boldsymbol I_d =(1-\bar\alpha_k)\boldsymbol I_d.
$$
所以训练时可以直接采样任意一步：

<a id="eq-6"></a>

$$
\boldsymbol{x}_k=\sqrt{\bar\alpha_k}\boldsymbol{x}_0+\sqrt{1-\bar\alpha_k}\boldsymbol{e},\qquad \boldsymbol{e}\sim\mathcal N(\boldsymbol0,\boldsymbol I_d).
$$
其中 $\boldsymbol{e}$ 是前 $k$ 步噪声合成的一份标准 Gaussian，与单步噪声 $\boldsymbol\xi_k$ 不同。

<a id="sec-2"></a>

<strong>条件反向后验。</strong> 训练时知道干净端点 $\boldsymbol x_0$，所以可以计算同时给定 $\boldsymbol x_k$ 与 $\boldsymbol x_0$ 的反向条件分布，它有闭式。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：给定干净端点的反向后验</div>

<strong>定理。</strong> 同时给定当前带噪状态和干净端点时，前一步状态服从单个 Gaussian，均值是两者的线性组合。对 $k\ge2$，$q(\boldsymbol x_{k-1}\mid\boldsymbol x_k,\boldsymbol x_0)=\mathcal N(\boldsymbol x_{k-1};\tilde{\boldsymbol\mu}_k(\boldsymbol x_k,\boldsymbol x_0),\tilde\beta_k\boldsymbol I_d)$，其中

<a id="eq-15"></a>

$$
\begin{gathered}
\tilde\beta_k=\frac{\beta_k(1-\bar\alpha_{k-1})}{1-\bar\alpha_k},\\
\tilde{\boldsymbol\mu}_k(\boldsymbol x_k,\boldsymbol x_0)
=\frac{\sqrt{\bar\alpha_{k-1}}\beta_k}{1-\bar\alpha_k}\boldsymbol x_0
 +\frac{\sqrt{\alpha_k}(1-\bar\alpha_{k-1})}{1-\bar\alpha_k}\boldsymbol x_k.
\end{gathered}
$$
</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 令 $\boldsymbol y=\boldsymbol x_{k-1}$；下面反复用到 $\alpha_k+\beta_k=1$ 与 $\alpha_k\bar\alpha_{k-1}=\bar\alpha_k$。我们固定 $\boldsymbol x_k,\boldsymbol x_0$，先用 Bayes 与 Markov 性分解密度，再代入两个 Gaussian 并取 log：

<a id="eq-7"></a>

<a id="eq-8"></a>

$$
\begin{gathered}
q(\boldsymbol y\mid\boldsymbol x_k,\boldsymbol x_0)
=\frac{q(\boldsymbol x_k\mid\boldsymbol y)q(\boldsymbol y\mid\boldsymbol x_0)}
 {q(\boldsymbol x_k\mid\boldsymbol x_0)},\\
\log q(\boldsymbol y\mid\boldsymbol x_k,\boldsymbol x_0)
=-\frac12\left[\frac{\|\boldsymbol x_k-\sqrt{\alpha_k}\boldsymbol y\|^2}{\beta_k}
 +\frac{\|\boldsymbol y-\sqrt{\bar\alpha_{k-1}}\boldsymbol x_0\|^2}{1-\bar\alpha_{k-1}}\right]+C.
\end{gathered}
$$
这里及下面的 $C$ 收集不依赖 $\boldsymbol y$ 的标量项，每次整理时可以改变。为读出 Gaussian 参数，我们先展开两个平方，再收集二次项与一次项。将标量二次系数记为 $A>0$，线性项系数记为 $\boldsymbol B\in\mathbb R^d$，最后配方：

<a id="eq-9"></a>

<a id="eq-10"></a>

<a id="eq-11"></a>

<a id="eq-12"></a>

$$
\begin{gathered}
\|\boldsymbol x_k-\sqrt{\alpha_k}\boldsymbol y\|^2
=\|\boldsymbol x_k\|^2-2\sqrt{\alpha_k}\boldsymbol x_k^\top\boldsymbol y+\alpha_k\|\boldsymbol y\|^2,\\
\|\boldsymbol y-\sqrt{\bar\alpha_{k-1}}\boldsymbol x_0\|^2
=\|\boldsymbol y\|^2-2\sqrt{\bar\alpha_{k-1}}\boldsymbol x_0^\top\boldsymbol y+\bar\alpha_{k-1}\|\boldsymbol x_0\|^2,\\
A=\underbrace{\frac{\alpha_k}{\beta_k}+\frac1{1-\bar\alpha_{k-1}}}_{\text{二次项系数}},\qquad
\boldsymbol B=\underbrace{\frac{\sqrt{\alpha_k}}{\beta_k}\boldsymbol x_k
 +\frac{\sqrt{\bar\alpha_{k-1}}}{1-\bar\alpha_{k-1}}\boldsymbol x_0}_{\text{一次项系数}},\\
\begin{aligned}
\log q(\boldsymbol y\mid\boldsymbol x_k,\boldsymbol x_0)
&=-\frac12[A\|\boldsymbol y\|^2-2\boldsymbol B^\top\boldsymbol y]+C\\
&=-\frac A2\|\boldsymbol y-\boldsymbol B/A\|^2
 +\underbrace{\frac{\|\boldsymbol B\|^2}{2A}+C}_{\text{与}\,\boldsymbol y\,\text{无关}}.
\end{aligned}
\end{gathered}
$$
因此均值为 $\boldsymbol B/A$，协方差为 $A^{-1}\boldsymbol I_d$。分子用 $\alpha_k+\beta_k=1$ 与 $\alpha_k\bar\alpha_{k-1}=\bar\alpha_k$ 化简：

<a id="eq-13"></a>

<a id="eq-14"></a>

$$
\begin{gathered}
A=\frac{\alpha_k(1-\bar\alpha_{k-1})+\beta_k}{\beta_k(1-\bar\alpha_{k-1})}=\frac{1-\bar\alpha_k}{\beta_k(1-\bar\alpha_{k-1})},
\qquad A^{-1}=\frac{\beta_k(1-\bar\alpha_{k-1})}{1-\bar\alpha_k},\\
\begin{aligned}
\frac{\boldsymbol B}{A}
&=\frac{\beta_k(1-\bar\alpha_{k-1})}{1-\bar\alpha_k}
 \left(\frac{\sqrt{\alpha_k}}{\beta_k}\boldsymbol x_k+\frac{\sqrt{\bar\alpha_{k-1}}}{1-\bar\alpha_{k-1}}\boldsymbol x_0\right)\\
&=\frac{\sqrt{\alpha_k}(1-\bar\alpha_{k-1})}{1-\bar\alpha_k}\boldsymbol x_k
 +\frac{\beta_k\sqrt{\bar\alpha_{k-1}}}{1-\bar\alpha_k}\boldsymbol x_0,
\end{aligned}
\end{gathered}
$$
即定理中的 $\tilde\beta_k=A^{-1}$ 与 $\tilde{\boldsymbol\mu}_k=\boldsymbol B/A$。

</div>

而真正不含 $\boldsymbol{x}_0$ 的反向转移为

<a id="eq-16"></a>

$$
q(\boldsymbol{x}_{k-1}\mid \boldsymbol{x}_k)
=\int q(\boldsymbol{x}_{k-1}\mid \boldsymbol{x}_k,\boldsymbol{x}_0)q(\boldsymbol{x}_0\mid \boldsymbol{x}_k)d\boldsymbol{x}_0,
$$
把不同干净端点对应的 Gaussian 按后验概率混合，结果一般是 Gaussian mixture。训练时知道干净端点，可以用较容易计算的条件后验构造标签；生成时看不到这个端点，要近似的是混合后的反向转移。

<a id="sec-ddpm-small-step"></a>

<strong>为什么每一步必须小？</strong> 生成链把真实反向转移 $q(\boldsymbol x_{k-1}\mid\boldsymbol x_k)$ 近似为单个 Gaussian。上面看到它其实是以后验 $q(\boldsymbol x_0\mid\boldsymbol x_k)$ 为权重的 Gaussian 混合，各分量的均值与方差为[条件后验](#eq-15)：
$$
\tilde{\boldsymbol\mu}_k(\boldsymbol x_k,\boldsymbol x_0)
=\frac{\sqrt{\bar\alpha_{k-1}}\beta_k}{1-\bar\alpha_k}\boldsymbol x_0+\frac{\sqrt{\alpha_k}(1-\bar\alpha_{k-1})}{1-\bar\alpha_k}\boldsymbol x_k,\qquad
\tilde\beta_k=\frac{1-\bar\alpha_{k-1}}{1-\bar\alpha_k}\beta_k .
$$
以两点数据 $x_0\in\{-1,+1\}$（一维）为例，两个分量的均值相差 $2\sqrt{\bar\alpha_{k-1}}\beta_k/(1-\bar\alpha_k)$，以分量标准差为单位：

<a id="eq-ddpm-step-separation"></a>

$$
\Delta_k
=\frac{2\sqrt{\bar\alpha_{k-1}}\beta_k}{1-\bar\alpha_k}\sqrt{\frac{1-\bar\alpha_k}{\beta_k(1-\bar\alpha_{k-1})}}
=\frac{2\sqrt{\bar\alpha_{k-1}\beta_k}}{\sqrt{(1-\bar\alpha_k)(1-\bar\alpha_{k-1})}} .
$$
等权的两个同方差 Gaussian 在 $\Delta\le2$ 时合成单峰，$\Delta>2$ 时出现两个峰。在链的中段 $\bar\alpha\approx0.5$ 处，$\Delta_k\approx2\sqrt2\sqrt{\beta_k}$：$N=1000$ 步、$\beta_k\sim0.01$ 时 $\Delta_k\approx0.3$，真实反向转移几乎就是一个 Gaussian；$N=10$ 步、$\beta_k\sim0.5$ 时 $\Delta_k\approx2$，已到双峰边缘；一步从纯噪声跳回数据（$\bar\alpha_{k-1}=1$）时，真实反向分布就是 $\pm1$ 两点。<span style="color: #B52B2B;">单个 Gaussian 只能放在两个峰的中间，这正是 [第 2 章 §11](/notes/diffusion-theory/02-likelihood-and-elbo/#sec-vae-limits) 中 VAE 模糊的原因；DDPM 用很多小步，让每一步的真实反向转移都接近单峰，Gaussian 近似的损失随步长一起变小。</span>代价是生成需要很多步，[§6.6](#sec-ddim-family) 的 DDIM 与[第 9 章](/notes/diffusion-theory/08-finite-step-generation/)讨论怎样减少步数。

条件化技巧在这里第三次出现（前两次是[条件速度](/notes/diffusion-theory/04-learning-the-flow/#fig-principles-5-8)与条件 score）：边缘反向核 $p(\boldsymbol x_{k-1}\mid\boldsymbol x_k)$ 是对整个数据分布的混合，无法计算；再固定 $\boldsymbol x_0$ 后，$q(\boldsymbol x_{k-1}\mid\boldsymbol x_k,\boldsymbol x_0)$ 是单个 Gaussian。

<a id="sec-3"></a>

### 6.2. 从层次生成模型展开 ELBO 与 Gaussian KL

现在处理第一处困难：把整条路径上的负 ELBO 拆成逐步的项。

<a id="ddpm-stepwise-kl"></a>

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：负 ELBO 的上界与逐步分解</div>

<strong>定理。</strong> 负 ELBO 是负 log likelihood 的上界，并且可以拆成末端 prior KL、逐步反向 KL 与第一步重建三项。固定观测 $\boldsymbol x_0$，有 $\mathcal L_{\mathrm{VLB}}=-\log p_{\boldsymbol\theta}(\boldsymbol x_0)+D_{\mathrm{KL}}(q(\boldsymbol x_{1:N}\mid\boldsymbol x_0)\|p_{\boldsymbol\theta}(\boldsymbol x_{1:N}\mid\boldsymbol x_0))\ge-\log p_{\boldsymbol\theta}(\boldsymbol x_0)$，且

<a id="eq-25"></a>

$$
\begin{aligned}
\mathcal L_{\mathrm{VLB}}
={}&D_{\mathrm{KL}}(q(\boldsymbol{x}_N\mid \boldsymbol{x}_0)\|p(\boldsymbol{x}_N))\\
&+\sum_{k=2}^N\mathbb E_{\boldsymbol{x}_k\sim q(\cdot\mid\boldsymbol{x}_0)}
D_{\mathrm{KL}}(q(\boldsymbol{x}_{k-1}\mid\boldsymbol{x}_k,\boldsymbol{x}_0)\|p_{\boldsymbol{\theta}}(\boldsymbol{x}_{k-1}\mid\boldsymbol{x}_k))\\
&+\mathbb E_{\boldsymbol{x}_1\sim q(\cdot\mid\boldsymbol{x}_0)}[-\log p_{\boldsymbol{\theta}}(\boldsymbol{x}_0\mid\boldsymbol{x}_1)].
\end{aligned}
$$
</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 固定观测 $\boldsymbol{x}_0$，令随机路径 $\boldsymbol{x}_{1:N}\sim q(\cdot\mid\boldsymbol{x}_0)$。下面的期望对这条路径取平均。乘除前向路径密度：

<a id="eq-19"></a>

$$
\begin{aligned}
\log p_{\boldsymbol{\theta}}(\boldsymbol{x}_0)
&=\log\int q(\boldsymbol{x}_{1:N}\mid \boldsymbol{x}_0)
\frac{p_{\boldsymbol{\theta}}(\boldsymbol{x}_{0:N})}{q(\boldsymbol{x}_{1:N}\mid \boldsymbol{x}_0)}d\boldsymbol{x}_{1:N}\\
&=\log\mathbb E_{\boldsymbol x_{1:N}\sim q(\boldsymbol x_{1:N}\mid\boldsymbol x_0)}\left[\frac{p_{\boldsymbol{\theta}}(\boldsymbol{x}_0,\boldsymbol{x}_{1:N})}{q(\boldsymbol{x}_{1:N}\mid \boldsymbol{x}_0)}\right]\\
&\ge\mathbb E_{\boldsymbol x_{1:N}\sim q(\boldsymbol x_{1:N}\mid\boldsymbol x_0)}[\log p_{\boldsymbol{\theta}}(\boldsymbol{x}_0,\boldsymbol{x}_{1:N})-\log q(\boldsymbol{x}_{1:N}\mid \boldsymbol{x}_0)].
\end{aligned}
$$
这正是[单个 latent 的 Jensen 推导](/notes/diffusion-theory/02-likelihood-and-elbo/#eq-vae-008)，现在把积分变量换成整条路径；右边就是目标框中负 ELBO $\mathcal L_{\mathrm{VLB}}$ 的相反数。

沿用[posterior KL 给出下界间隙](/notes/diffusion-theory/02-likelihood-and-elbo/#eq-vae-009)的计算，它上界负对数似然，间隙为：

<a id="eq-21"></a>

$$
\begin{aligned}
D_{\mathrm{KL}}(q(\boldsymbol{x}_{1:N}\mid \boldsymbol{x}_0)\|p_{\boldsymbol{\theta}}(\boldsymbol{x}_{1:N}\mid \boldsymbol{x}_0))
&=\mathbb E_{\boldsymbol x_{1:N}\sim q(\boldsymbol x_{1:N}\mid\boldsymbol x_0)}\left[\log q-\log\frac{p_{\boldsymbol{\theta}}(\boldsymbol{x}_0,\boldsymbol{x}_{1:N})}{p_{\boldsymbol{\theta}}(\boldsymbol{x}_0)}\right]\\
&=\mathcal L_{\mathrm{VLB}}+\log p_{\boldsymbol{\theta}}(\boldsymbol{x}_0).
\end{aligned}
$$
这个 KL 就是负 ELBO 与负 log likelihood 之间的差。整条路径的模型 posterior 越接近前向编码分布，上界就越紧；实际优化时，我们使用能计算的 ELBO。

<a id="sec-4"></a>

要把路径 loss 拆成逐步 KL，我们需要把前向链改写成给定干净端点的反向条件链。对每个 $k\ge2$，有（Bayes）

<a id="eq-22"></a>

$$
q(\boldsymbol{x}_k\mid \boldsymbol{x}_{k-1})
=q(\boldsymbol{x}_{k-1}\mid \boldsymbol{x}_k,\boldsymbol{x}_0)
\frac{q(\boldsymbol{x}_k\mid \boldsymbol{x}_0)}{q(\boldsymbol{x}_{k-1}\mid \boldsymbol{x}_0)}.
$$
从 $k=2$ 连乘，并乘上 $q(\boldsymbol{x}_1\mid \boldsymbol{x}_0)$：

<a id="eq-23"></a>

$$
\begin{aligned}
q(\boldsymbol{x}_{1:N}\mid \boldsymbol{x}_0)
&=q(\boldsymbol{x}_1\mid \boldsymbol{x}_0)\prod_{k=2}^N
\left[q(\boldsymbol{x}_{k-1}\mid \boldsymbol{x}_k,\boldsymbol{x}_0)
\frac{q(\boldsymbol{x}_k\mid \boldsymbol{x}_0)}{q(\boldsymbol{x}_{k-1}\mid \boldsymbol{x}_0)}\right]\\
&=q(\boldsymbol{x}_N\mid \boldsymbol{x}_0)\prod_{k=2}^Nq(\boldsymbol{x}_{k-1}\mid \boldsymbol{x}_k,\boldsymbol{x}_0).
\end{aligned}
$$
分数中间项逐项消去。代入负 ELBO 并合并对数：

<a id="eq-24"></a>

$$
\begin{aligned}
\mathcal L_{\mathrm{VLB}}
=\mathbb E_{\boldsymbol x_{1:N}\sim q(\boldsymbol x_{1:N}\mid\boldsymbol x_0)}\bigg[
&\log\frac{q(\boldsymbol{x}_N\mid \boldsymbol{x}_0)}{p(\boldsymbol{x}_N)}\\&+\sum_{k=2}^N\log\frac{q(\boldsymbol{x}_{k-1}\mid \boldsymbol{x}_k,\boldsymbol{x}_0)}{p_{\boldsymbol{\theta}}(\boldsymbol{x}_{k-1}\mid \boldsymbol{x}_k)} -\log p_{\boldsymbol{\theta}}(\boldsymbol{x}_0\mid \boldsymbol{x}_1)\bigg].
\end{aligned}
$$
先固定 $\boldsymbol x_k$，对 $\boldsymbol x_{k-1}\sim q(\cdot\mid\boldsymbol x_k,\boldsymbol x_0)$ 的 log 密度比取期望，就得到该位置的反向条件 KL；再对 $\boldsymbol x_k\sim q(\cdot\mid\boldsymbol x_0)$ 求平均。末端项只含 $\boldsymbol x_N$，重建项只含 $\boldsymbol x_1$，这就是定理中的分解。

</div>

三项各有分工：prior 项比较加噪终点与生成起点，调度固定时与 $\boldsymbol\theta$ 无关；中间的 KL 逐步匹配反向转移；最后一项是[重建项](#reconstruction-intuition)，对应 $k=1$，此时 $\tilde\beta_1=0$，要单独处理。

<a id="sec-5"></a>

固定反向方差后，逐步 KL 可以化成两个均值之间的平方误差。

<a id="eq-ddpm-gaussian-densities"></a>
<a id="eq-26"></a>
<a id="eq-27"></a>
<a id="eq-28"></a>
由[第 2 章的对角 Gaussian KL](/notes/diffusion-theory/02-likelihood-and-elbo/#eq-gauss-kl)，取 $q(\boldsymbol y)=\mathcal N(\boldsymbol y;\tilde{\boldsymbol\mu},\tilde\beta\boldsymbol I_d)$、$p(\boldsymbol y)=\mathcal N(\boldsymbol y;\boldsymbol\mu,\sigma^2\boldsymbol I_d)$：

<a id="eq-29"></a>

$$
D_{\mathrm{KL}}(q\|p)
=\frac d2\log\frac{\sigma^2}{\tilde\beta}
-\frac d2+\frac{d\tilde\beta+\|\tilde{\boldsymbol{\mu}}-\boldsymbol{\mu}\|^2}{2\sigma^2} =\frac{\|\tilde{\boldsymbol{\mu}}-\boldsymbol{\mu}\|^2}{2\sigma^2}
+\frac d2\left[\frac{\tilde\beta}{\sigma^2}-1+\log\frac{\sigma^2}{\tilde\beta}\right].
$$
固定方差时第二项与网络无关，训练只需优化加权的均值 MSE。再看网络怎样给出均值：DDPM 后验均值是已知系数的线性组合 $\tilde{\boldsymbol\mu}_k=A_k\boldsymbol x_0+B_k\boldsymbol x_k$，其中 $A_k=\sqrt{\bar\alpha_{k-1}}\beta_k/(1-\bar\alpha_k)$，$B_k=\sqrt{\alpha_k}(1-\bar\alpha_{k-1})/(1-\bar\alpha_k)$。系数来自[反向后验定理](#eq-15)。若网络预测原图 $\boldsymbol D_{\boldsymbol\theta}$，并使用同样组合定义模型均值，则

<a id="eq-vae-066"></a>

$$
\begin{gathered}
\boldsymbol\mu_{\boldsymbol\theta}-\tilde{\boldsymbol\mu}_k
=A_k\boldsymbol D_{\boldsymbol\theta}+B_k\boldsymbol x_k
-(A_k\boldsymbol x_0+B_k\boldsymbol x_k) =A_k(\boldsymbol D_{\boldsymbol\theta}-\boldsymbol x_0),\\
\begin{aligned}
D_{\mathrm{KL}}(q\|p_{\boldsymbol\theta})
&=\frac{A_k^2}{2\sigma_k^2}
\|\boldsymbol D_{\boldsymbol\theta}-\boldsymbol x_0\|^2.
\end{aligned}
\end{gathered}
$$
所以预测干净数据就等价于拟合反向均值。DDPM 实际选择预测噪声，下一小节求出对应的系数。

<a id="sec-6"></a>

### 6.3. 为什么后验均值回归可以改写成噪声预测

$\boldsymbol x_0$ 与 $\boldsymbol e$ 在给定 $\boldsymbol x_k$ 时只差线性换算，所以后验均值也能用噪声表示。由[一步加噪](#eq-6)解出

<a id="eq-30"></a>

$$
\boldsymbol{x}_0=\frac{\boldsymbol{x}_k-\sqrt{1-\bar\alpha_k}\boldsymbol{e}}{\sqrt{\bar\alpha_k}},
$$
代入[条件反向后验均值](#eq-15)，用 $\sqrt{\bar\alpha_{k-1}/\bar\alpha_k}=1/\sqrt{\alpha_k}$ 与 $\beta_k+\alpha_k(1-\bar\alpha_{k-1})=1-\bar\alpha_k$ 合并 $\boldsymbol x_k$ 的系数：

<a id="eq-31"></a>
<a id="eq-32"></a>
<a id="eq-33"></a>

$$
\begin{aligned}
\tilde{\boldsymbol{\mu}}_k
&=\frac{\beta_k}{\sqrt{\alpha_k}(1-\bar\alpha_k)}
\bigl[\boldsymbol{x}_k-\sqrt{1-\bar\alpha_k}\boldsymbol{e}\bigr] +\frac{\sqrt{\alpha_k}(1-\bar\alpha_{k-1})}{1-\bar\alpha_k}\boldsymbol{x}_k\\
&=\frac{\beta_k+\alpha_k(1-\bar\alpha_{k-1})}{\sqrt{\alpha_k}(1-\bar\alpha_k)}\boldsymbol x_k
-\frac{\beta_k}{\sqrt{\alpha_k}\sqrt{1-\bar\alpha_k}}\boldsymbol e
=\frac1{\sqrt{\alpha_k}}
\left[\boldsymbol{x}_k-\frac{\beta_k}{\sqrt{1-\bar\alpha_k}}\boldsymbol{e}\right].
\end{aligned}
$$
$\boldsymbol x_k$ 是网络的输入，唯一未知的是 $\boldsymbol e$。于是让网络 $\boldsymbol\epsilon_{\boldsymbol\theta}(\boldsymbol x_k,k)$ 预测它，并按同样的形状构造模型均值：

<a id="eq-34"></a>

$$
\boldsymbol{\mu}_{\boldsymbol{\theta}}(\boldsymbol{x}_k,k)
=\frac1{\sqrt{\alpha_k}}
\left[\boldsymbol{x}_k-\frac{\beta_k}{\sqrt{1-\bar\alpha_k}}\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\boldsymbol{x}_k,k)\right].
$$
两个均值相减，只剩噪声的误差；代回 [Gaussian KL](#eq-29)，对 $k\ge2$ 得到

<a id="eq-35"></a>
<a id="eq-36"></a>
<a id="eq-37"></a>

$$
\begin{gathered}
\tilde{\boldsymbol{\mu}}_k-\boldsymbol{\mu}_{\boldsymbol{\theta}}
=\frac{\beta_k}{\sqrt{\alpha_k}\sqrt{1-\bar\alpha_k}}(\boldsymbol{\epsilon}_{\boldsymbol{\theta}}-\boldsymbol{e}),\\
D_{\mathrm{KL}}\bigl(q(\boldsymbol x_{k-1}\mid\boldsymbol x_k,\boldsymbol x_0)\,\|\,p_{\boldsymbol\theta}(\boldsymbol x_{k-1}\mid\boldsymbol x_k)\bigr)
=\underbrace{\frac{\beta_k^2}{2\sigma_k^2\alpha_k(1-\bar\alpha_k)}}_{w_k}
\|\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\boldsymbol x_k,k)-\boldsymbol{e}\|^2+C_k .
\end{gathered}
$$
其中 $C_k$ 只含两个方差之差，不依赖 $\boldsymbol\theta$。权重 $w_k$ 的 $1/(2\sigma_k^2)$ 来自 KL，其余来自均值到噪声的换算。反向方差常用的两种取法给出

<a id="eq-46"></a>
<a id="eq-47"></a>

$$
\sigma_k^2=\beta_k:\ w_k=\frac{\beta_k}{2\alpha_k(1-\bar\alpha_k)},\qquad
\sigma_k^2=\tilde\beta_k:\ w_k=\frac{\beta_k}{2\alpha_k(1-\bar\alpha_{k-1})}.
$$
<a id="sec-7"></a>

<a id="reconstruction-intuition"></a>

<a id="sec-7-1"></a>

<strong>第一步的重建项。</strong> $k=1$ 的一项与 [VAE 的重建项](/notes/diffusion-theory/02-likelihood-and-elbo/#eq-vae-011)相同：先给原图加一步噪声，再计算反向转移给原图的 log 密度，

<a id="eq-43"></a>

$$
\mathcal R_\mathrm{DDPM}(\boldsymbol{\theta};\boldsymbol{x}_0)
=\mathbb E_{\boldsymbol{x}_1\sim q(\cdot\mid \boldsymbol{x}_0)}
[\log p_{\boldsymbol{\theta}}(\boldsymbol{x}_0\mid \boldsymbol{x}_1)].
$$
<a id="sec-7-2"></a>

取方差为 $\sigma_1^2$ 的 Gaussian，负 log 密度是 $\|\boldsymbol x_0-\boldsymbol\mu_{\boldsymbol\theta}(\boldsymbol x_1,1)\|^2/(2\sigma_1^2)$ 加常数。由 $\bar\alpha_1=\alpha_1$、$1-\bar\alpha_1=\beta_1$，

<a id="eq-44"></a>

$$
\boldsymbol{\mu}_{\boldsymbol{\theta}}(\boldsymbol{x}_1,1)
=\frac{\boldsymbol{x}_1-\sqrt{\beta_1}\boldsymbol{\epsilon}_{\boldsymbol{\theta}}}{\sqrt{\alpha_1}},\qquad \boldsymbol{x}_0=\frac{\boldsymbol{x}_1-\sqrt{\beta_1}\boldsymbol{e}}{\sqrt{\alpha_1}}.
$$
重建项也化为噪声误差：

<a id="eq-45"></a>

$$
-\log p_{\boldsymbol\theta}(\boldsymbol x_0\mid\boldsymbol x_1)
=\frac{\beta_1}{2\sigma_1^2\alpha_1}\|\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\boldsymbol x_1,1)-\boldsymbol{e}\|^2+C.
$$
所以全部 $N$ 项都是带权的噪声 MSE。（原始 DDPM 对这一步使用离散化的像素 likelihood，与上式略有差别；生成时最后一步直接输出均值，不再加噪。）

DDPM 实际训练时把权重全部换成 $1$，得到 simplified loss

<a id="eq-48"></a>

$$
\mathcal L_{\mathrm{simple}}
=\mathbb E_{k\sim\mathrm{Uniform}\{1,\ldots,N\}}\mathbb E_{\boldsymbol x_0\sim p_{\mathrm{data}}}\mathbb E_{\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}
\|\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\boldsymbol{x}_k,k)-\boldsymbol{e}\|^2.
$$
其中 $\boldsymbol x_k=\sqrt{\bar\alpha_k}\boldsymbol x_0+\sqrt{1-\bar\alpha_k}\boldsymbol e$。它改变了各噪声水平的相对权重，不再是 ELBO；但每个 $k$ 处的最优预测仍是条件均值，与权重无关。[§6.5](#sec-snr-elbo) 会算出它对应怎样的权重。

<a id="sec-8"></a>

<strong>网络学到的是什么。</strong> 训练标签用到了干净数据，网络却只看得见 $(\boldsymbol x_k,k)$。记完整采样过程为 $q(\boldsymbol x_{0:N})=p_{\mathrm{data}}(\boldsymbol x_0)\prod_{j=1}^N q(\boldsymbol x_j\mid\boldsymbol x_{j-1})$，由 MSE 的最优解是条件均值与全期望公式，

<a id="eq-49"></a>

$$
\begin{aligned}
\boldsymbol{\mu}_{\boldsymbol{\theta}}^\star(\boldsymbol{x}_k,k)
&=\mathbb E_{\boldsymbol x_{0:N}\sim q(\boldsymbol x_{0:N})}[\tilde{\boldsymbol{\mu}}_k(\boldsymbol{x}_k,\boldsymbol{x}_0)\mid \boldsymbol{x}_k]\\
&=\mathbb E_{\boldsymbol x_{0:N}\sim q(\boldsymbol x_{0:N})}[\mathbb E_{\boldsymbol x_{0:N}\sim q(\boldsymbol x_{0:N})}[\boldsymbol{x}_{k-1}\mid \boldsymbol{x}_k,\boldsymbol{x}_0]\mid \boldsymbol{x}_k]\\
&=\mathbb E_{\boldsymbol x_{0:N}\sim q(\boldsymbol x_{0:N})}[\boldsymbol{x}_{k-1}\mid \boldsymbol{x}_k].
\end{aligned}
$$
最优输出正是真实反向转移的均值；反向分布的形状则由 Gaussian 假设补上，这要求每一步足够小（[§6.1](#sec-ddpm-small-step)）。训练与采样代码见[代码附录](/notes/diffusion-theory/appendix-code/#code-ddpm)。

<a id="fig-ddpm-1"></a>



![DDPM 在 CelebA-HQ 与 CIFAR-10 上生成的样本。 [ref](https://arxiv.org/pdf/2006.11239v2)](/notes-assets/diff_theory/figures/papers/ddpm-fig1.png)

<a id="sec-ddpm-continuous-limit"></a>

### 6.4. DDPM 的局部增量怎样对应 VP SDE

步长趋于零时，DDPM 的单步加噪与 VP SDE 的 Euler–Maruyama 步只差高阶项。设第 $k$ 步对应加噪时间区间 $[\tau_k-h,\tau_k]$，噪声方差取 $\beta_k=\beta(\tau_k)h$，$\beta(\tau)>0$ 连续，单步噪声 $\boldsymbol\xi_k\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$，记 $\Delta\boldsymbol w_k=\sqrt h\,\boldsymbol\xi_k$。则

<a id="eq-ddpm-sde-limit"></a>

$$
\boldsymbol x_k-\boldsymbol x_{k-1}
=-\tfrac12\beta(\tau_k)\boldsymbol x_{k-1}h
+\sqrt{\beta(\tau_k)}\,\Delta\boldsymbol w_k
+O(h^2\|\boldsymbol x_{k-1}\|).
$$
右端前两项正是 [VP SDE](#eq-175) $d\boldsymbol z_\tau=-\frac12\beta(\tau)\boldsymbol z_\tau\,d\tau+\sqrt{\beta(\tau)}\,d\boldsymbol w_\tau$ 的 Euler–Maruyama 步。推导只需把前向转移写成增量，

<a id="eq-ddpm-increment"></a>

$$
\boldsymbol x_k-\boldsymbol x_{k-1}
=\bigl(\sqrt{1-\beta(\tau_k)h}-1\bigr)\boldsymbol x_{k-1}
+\sqrt{\beta(\tau_k)}\sqrt h\,\boldsymbol\xi_k.
$$
代入 $\sqrt{1-\beta h}=1-\beta h/2+O(h^2)$ 与 $\sqrt h\,\boldsymbol\xi_k=\Delta\boldsymbol w_k$ 即得。

所以[§3 的反向 SDE](#sec-reverse-time-sde)与 probability flow ODE 可以直接用在 DDPM 训练出的网络上。

<a id="sec-snr-elbo"></a>

### 6.5. 所有 diffusion loss 都是同一个 ELBO 换了权重

第 4 章看到，ε-loss、$x$-loss 与 $v$-loss 之间只差一个随时间变化的系数；§6.2 又从 ELBO 推出了带特定系数的去噪 loss。两件事放在一起，自然要问：常用的各种 loss 与 ELBO 到底差在哪里？变分扩散模型（[Variational Diffusion Models](https://arxiv.org/abs/2107.00630)，VDM）用信噪比（SNR）回答了这个问题。定义
$$
\mathrm{SNR}_k:=\frac{\bar\alpha_k}{1-\bar\alpha_k},\qquad \eta_k:=\log\mathrm{SNR}_k ,
$$
它随 $k$ 单调递减。在 $x$-pred 参数化下，[逐步 KL](#ddpm-stepwise-kl) 中固定方差的 Gaussian KL 为 $\frac1{2\tilde\beta_k}\|\tilde{\boldsymbol\mu}_k(\boldsymbol x_k,\boldsymbol x_0)-\tilde{\boldsymbol\mu}_k(\boldsymbol x_k,\hat{\boldsymbol x}_0)\|^2$，只有 $\boldsymbol x_0$ 的系数参与：

<a id="eq-snr-kl"></a>

$$
\begin{aligned}
\frac{1}{2\tilde\beta_k}\Bigl(\frac{\sqrt{\bar\alpha_{k-1}}\beta_k}{1-\bar\alpha_k}\Bigr)^2
&=\frac{\bar\alpha_{k-1}\beta_k}{2(1-\bar\alpha_k)(1-\bar\alpha_{k-1})}\\
&=\frac12\cdot\frac{\bar\alpha_{k-1}(1-\bar\alpha_k)-\bar\alpha_k(1-\bar\alpha_{k-1})}{(1-\bar\alpha_k)(1-\bar\alpha_{k-1})}\\
&=\frac12\bigl(\mathrm{SNR}_{k-1}-\mathrm{SNR}_k\bigr),
\end{aligned}
$$
第一个等号代入 $\tilde\beta_k=\beta_k(1-\bar\alpha_{k-1})/(1-\bar\alpha_k)$ 并约去一个 $\beta_k$ 和一个 $1-\bar\alpha_k$；第二个等号用 $\bar\alpha_k=\alpha_k\bar\alpha_{k-1}$ 得 $\bar\alpha_{k-1}\beta_k=\bar\alpha_{k-1}-\bar\alpha_k=\bar\alpha_{k-1}(1-\bar\alpha_k)-\bar\alpha_k(1-\bar\alpha_{k-1})$；第三个等号把分式拆成两项，分别是 $\frac{\bar\alpha_{k-1}}{1-\bar\alpha_{k-1}}$ 与 $\frac{\bar\alpha_k}{1-\bar\alpha_k}$。

所以第 $k$ 项 KL 等于 $\frac12(\mathrm{SNR}_{k-1}-\mathrm{SNR}_k)\,\mathbb E_{\boldsymbol x_0\sim p_{\mathrm{data}},\,\boldsymbol x_k\sim q(\boldsymbol x_k\mid\boldsymbol x_0)}\|\boldsymbol x_0-\hat{\boldsymbol x}_0(\boldsymbol x_k,k)\|^2$。令步数趋于无穷，求和变成对 SNR 的积分；再用 $\|\boldsymbol x_0-\hat{\boldsymbol x}_0\|^2=\|\boldsymbol e-\hat{\boldsymbol e}\|^2/\mathrm{SNR}$（由 $\boldsymbol x_k=\sqrt{\bar\alpha_k}\boldsymbol x_0+\sqrt{1-\bar\alpha_k}\boldsymbol e$）换成噪声误差：

<a id="eq-snr-continuous-elbo"></a>

$$
\begin{aligned}
\sum_{k}D_{\mathrm{KL},k}\ \longrightarrow\ &
\frac12\int_{\mathrm{SNR}_{\min}}^{\mathrm{SNR}_{\max}}\mathbb E_{\boldsymbol x_0\sim p_{\mathrm{data}},\,\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}\bigl\|\boldsymbol x_0-\hat{\boldsymbol x}_0(\boldsymbol z_{\mathrm{SNR}},\mathrm{SNR})\bigr\|^2\,d\,\mathrm{SNR} \\
&=\frac12\int_{\eta_{\min}}^{\eta_{\max}}\mathbb E_{\boldsymbol x_0\sim p_{\mathrm{data}},\,\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}\bigl\|\boldsymbol e-\hat{\boldsymbol e}(\boldsymbol z_\eta,\eta)\bigr\|^2\,d\eta.
\end{aligned}
$$
<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：ELBO 与 noise schedule 的中间形状无关</div>

连续时间下，diffusion 部分的 ELBO 只依赖两端的 $\eta_{\min},\eta_{\max}$：只要网络以 $\eta$ 为输入，中间的 noise schedule 怎样弯曲都不改变目标，只改变 Monte Carlo 估计的方差。因此"选 schedule"与"选 loss 权重"是同一件事。

</div>

一般地，任何 diffusion loss 都可以写成 $\frac12\int w(\eta)\,\mathbb E_{\boldsymbol x_0\sim p_{\mathrm{data}},\,\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}\|\boldsymbol e-\hat{\boldsymbol e}\|^2\,d\eta$，其中有效权重 $w(\eta)$ 等于"抽样得到的 $\eta$ 的密度"乘以"单样本 loss 相对 ε-loss 的系数"：

| 训练配方 | 单样本系数（相对 ε-loss） | 有效权重 $w(\eta)$ |
|---|---|---|
| ELBO | $1$ | $1$（对 $\eta$ 均匀） |
| DDPM 的 $\mathcal L_{\mathrm{simple}}$：$k$ 均匀、ε-loss | $1$ | $\eta$ 的抽样密度 $p(\eta)$ |
| $x$-loss | $e^{-\eta}$ | $p(\eta)e^{-\eta}$ |
| $v$-loss（VP） | $1+e^{-\eta}$ | $p(\eta)(1+e^{-\eta})$ |
| EDM（VE，$e^{-\eta}=\sigma^2$） | $(\sigma^2+\sigma_{\mathrm{data}}^2)/\sigma_{\mathrm{data}}^2$ | $p(\eta)\,(1+e^{-\eta}/\sigma_{\mathrm{data}}^2)$ |

$v$-loss 的系数来自 VP 下 $\hat{\boldsymbol v}-\boldsymbol v=(\hat{\boldsymbol e}-\boldsymbol e)/\sqrt{\bar\alpha}$ 与 $1/\bar\alpha=1+e^{-\eta}$；EDM 的系数由其 $x$-loss 权重 $(\sigma^2+\sigma_{\mathrm{data}}^2)/(\sigma\sigma_{\mathrm{data}})^2$ 乘以 $\sigma^2$ 得到。实践中效果最好的权重都不是 ELBO 的均匀权重，而是把更多权重放在中等 $\eta$——与[第 4 章的时间采样分析](/notes/diffusion-theory/04-learning-the-flow/#sec-14)得到的结论一致：对视觉质量最重要的是"决定内容"的中段噪声，而不是 likelihood 最在意的极低噪声段。

<a id="sec-12"></a>

<a id="sec-ddim-family"></a>

### 6.6. 不重新训练能否少走几步：DDIM 的非 Markov 前向过程

$\mathcal L_{\mathrm{simple}}$ 训练有一个容易被忽略的性质：loss 只用到单步边缘 $q(\boldsymbol x_k\mid\boldsymbol x_0)=\mathcal N(\sqrt{\bar\alpha_k}\boldsymbol x_0,(1-\bar\alpha_k)\boldsymbol I_d)$，从没用到相邻两步的联合分布。因此任何具有同样边缘的前向过程，训练出的网络都完全相同。[DDIM](https://arxiv.org/abs/2010.02502v1) 利用这一点构造一族非 Markov 的前向过程。

下面这族反向条件分布都保持 DDPM 的单步边缘，并在一个特殊方差下还原 DDPM 的后验。对 $\sigma_k\in[0,\sqrt{1-\bar\alpha_{k-1}}]$，令

<a id="eq-ddim-family"></a>

$$
q_\sigma(\boldsymbol x_{k-1}\mid\boldsymbol x_k,\boldsymbol x_0)
=\mathcal N\!\left(\sqrt{\bar\alpha_{k-1}}\boldsymbol x_0
+\sqrt{1-\bar\alpha_{k-1}-\sigma_k^2}\,\frac{\boldsymbol x_k-\sqrt{\bar\alpha_k}\boldsymbol x_0}{\sqrt{1-\bar\alpha_k}},\ \sigma_k^2\boldsymbol I_d\right).
$$
若 $\boldsymbol x_k\mid\boldsymbol x_0$ 服从[前向单步边缘](#eq-5)，则按上式抽出的 $\boldsymbol x_{k-1}$ 满足 $\boldsymbol x_{k-1}\mid\boldsymbol x_0\sim\mathcal N(\sqrt{\bar\alpha_{k-1}}\boldsymbol x_0,(1-\bar\alpha_{k-1})\boldsymbol I_d)$，与 DDPM 相同。取 $\sigma_k^2=\tilde\beta_k$ 时，$q_\sigma(\boldsymbol x_{k-1}\mid\boldsymbol x_k,\boldsymbol x_0)$ 就是 [DDPM 的反向后验](#eq-15)。

保持边缘：设 $\boldsymbol x_k=\sqrt{\bar\alpha_k}\boldsymbol x_0+\sqrt{1-\bar\alpha_k}\boldsymbol e$，则上式中的分式恰好是 $\boldsymbol e$，于是

<a id="eq-ddim-marginal"></a>

$$
\begin{aligned}
\boldsymbol x_{k-1}&=\sqrt{\bar\alpha_{k-1}}\boldsymbol x_0+\sqrt{1-\bar\alpha_{k-1}-\sigma_k^2}\,\boldsymbol e+\sigma_k\boldsymbol e',\\
\operatorname{Cov}[\boldsymbol x_{k-1}\mid\boldsymbol x_0]&=(1-\bar\alpha_{k-1})\boldsymbol I_d.
\end{aligned}
$$
其中 $\boldsymbol e'$ 是与 $\boldsymbol e$ 独立的标准 Gaussian，所以均值为 $\sqrt{\bar\alpha_{k-1}}\boldsymbol x_0$，协方差为 $(1-\bar\alpha_{k-1}-\sigma_k^2)+\sigma_k^2=1-\bar\alpha_{k-1}$。包含 DDPM：取 $\sigma_k^2=\tilde\beta_k$，$\boldsymbol e$ 的系数为
$$
\sqrt{1-\bar\alpha_{k-1}-\tilde\beta_k}
=\sqrt{\frac{(1-\bar\alpha_{k-1})(1-\bar\alpha_k-\beta_k)}{1-\bar\alpha_k}}
=\sqrt{\frac{(1-\bar\alpha_{k-1})\,\alpha_k(1-\bar\alpha_{k-1})}{1-\bar\alpha_k}}
=\frac{\sqrt{\alpha_k}(1-\bar\alpha_{k-1})}{\sqrt{1-\bar\alpha_k}}.
$$
这正是把 $\boldsymbol x_k=\sqrt{\bar\alpha_k}\boldsymbol x_0+\sqrt{1-\bar\alpha_k}\boldsymbol e$ 代入[DDPM 后验均值](#eq-15)后 $\boldsymbol e$ 的系数（$\boldsymbol x_0$ 的系数同样化为 $\sqrt{\bar\alpha_{k-1}}$），方差也相同。

<strong>采样。</strong> 生成时 $\boldsymbol x_0$ 未知，用网络的预测 $\hat{\boldsymbol x}_0=(\boldsymbol x_k-\sqrt{1-\bar\alpha_k}\hat{\boldsymbol e})/\sqrt{\bar\alpha_k}$ 代替，并注意分式就是 $\hat{\boldsymbol e}$：

<a id="eq-ddim-update"></a>

$$
\boldsymbol x_{k-1}=\sqrt{\bar\alpha_{k-1}}\,\hat{\boldsymbol x}_0+\sqrt{1-\bar\alpha_{k-1}-\sigma_k^2}\,\hat{\boldsymbol e}+\sigma_k\boldsymbol e',
\qquad\boldsymbol e'\sim\mathcal N(\boldsymbol 0,\boldsymbol I_d).
$$
$\sigma_k=\sqrt{\tilde\beta_k}$ 就是 DDPM 采样，$\sigma_k=0$ 得到确定性的 DDIM。[§6.1](#sec-ddpm-small-step) 说明了随机的反向转移只有在小步时才接近 Gaussian；确定性 DDIM 之所以能走大步，是因为它不再近似随机的反向转移，而是在近似下一节的 ODE。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：只要单步边缘不变，网络就不必重训</div>

因为边缘对任意时间子序列 $k_1>k_2>\cdots>k_S$ 都成立，同一个 DDPM 网络可以直接在只有 $S\ll N$ 个时刻的子序列上运行上式，不需要重新训练。

</div>

### 6.7. 确定性 DDIM 与 probability flow ODE

取 $\sigma_k=0$ 的 DDIM 在一步之内固定当前的预测，只更换信号与噪声系数。把步长缩小，看它趋于什么。采用加噪时间 $\tau$，由当前状态 $\boldsymbol{z}_\tau$ 得到一对相容的预测 $\hat{\boldsymbol{x}}_\tau,\hat{\boldsymbol e}_\tau$：

<a id="eq-188"></a>

$$
\boldsymbol{z}_\tau=a_\tau\hat{\boldsymbol{x}}_\tau+b_\tau\hat{\boldsymbol e}_\tau.
$$
更新到噪声更低的时刻 $\tau+h$（$h<0$）时，

<a id="eq-189"></a>

$$
\boldsymbol{z}_{\tau+h}=a_{\tau+h}\hat{\boldsymbol{x}}_\tau+b_{\tau+h}\hat{\boldsymbol e}_\tau.
$$
减去当前值，再对系数 Taylor 展开：

<a id="eq-190"></a>

$$
\boldsymbol{z}_{\tau+h}-\boldsymbol{z}_\tau
=(a_{\tau+h}-a_\tau)\hat{\boldsymbol{x}}_\tau
+(b_{\tau+h}-b_\tau)\hat{\boldsymbol e}_\tau =h(\frac{da_\tau}{d\tau}\hat{\boldsymbol{x}}_\tau+\frac{db_\tau}{d\tau}\hat{\boldsymbol e}_\tau)+O(h^2).
$$
预测等于条件均值时，括号内就是这条路径的[边缘速度](/notes/diffusion-theory/04-learning-the-flow/#sec-independent-gaussian-score)，也就是 probability flow ODE 的速度。所以确定性 DDIM 是 probability flow ODE 的一种离散格式，有限步长下的误差在[第 6 章](/notes/diffusion-theory/06-sampling-and-error/)分析。它的实现见[附录](/notes/diffusion-theory/appendix-method-recipes/#legacy-05-code-ddim)。

<a id="sec-13"></a>

<a id="sec-next-chapter"></a>

## 7. 留给下一章的问题

本章得到的是一套在理想条件下成立的生成方法：[反向 SDE](#sec-reverse-time-sde) 与 [probability flow ODE](#eq-152) 给出连续时间的生成规则，[Gaussian 扰动](#sec-unified-score-training)使 score 可以训练，[DDPM](#sec-ddpm-hvae) 又从离散路径的 ELBO 得到同一个噪声回归。同一个噪声网络经已知系数可以换成反向均值、score 或 ODE 速度。"理想条件"留下了几个具体问题：

1. <strong>有限步离散。</strong> 精确场下 ODE 与补偿 drift 的 SDE 生成同一个分布（[§4](#sec-8-2)），但实际只能走有限步，DDPM 默认 1000 步。每步的局部误差怎样累积到终点？ODE 与 SDE 哪个对离散误差更稳？
2. <strong>场与起点都不精确。</strong> 网络学到的 score 有误差；有限加噪时长下，$p_T$ 也只是近似标准 Gaussian（[§5.3](#sec-vp-ve-kernel-details) 末尾）。这两类误差怎样传到终点分布？
3. <strong>生成服从条件。</strong> 本章只生成无条件的 $p_{\mathrm{data}}$。要按类别或文本生成，score 里该加入什么，加强条件又要付出什么代价？
4. <strong>步数太多。</strong> [DDIM](#sec-ddim-family) 不重新训练就能少走几步，但仍是逐步积分同一个瞬时场。能否让轨迹更直，或者直接学终点映射，把几十步压到几步？

[第 6 章](/notes/diffusion-theory/06-sampling-and-error/)处理前两点：把终点误差分解为离散误差与场误差，并比较 ODE 与 SDE 采样器。第 3 点见[第 7 章](/notes/diffusion-theory/06b-conditional-guidance/)，第 4 点见[第 8 章](/notes/diffusion-theory/07-coupling-ot-reflow/)（换配对，使轨迹变直）与[第 9 章](/notes/diffusion-theory/08-finite-step-generation/)（少步生成）。

<a id="sec-14"></a>
