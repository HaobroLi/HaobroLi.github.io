---
book: "diffusion-theory"
order: 8
title: "第8章：怎样选择更容易学习和采样的路径"
group: "chapter"
prevSlug: "06b-conditional-guidance"
prevTitle: "第7章：怎样让生成服从条件：guidance 与 latent diffusion"
nextSlug: "08-finite-step-generation"
nextTitle: "第9章：怎样把多步生成压缩成少步"
---

[上一章末尾](/notes/diffusion-theory/06b-conditional-guidance/#sec-ch7-open-problems)留下两个问题：独立配对下 CFM 标签的条件方差大；平均出来的速度场让轨迹弯曲，少步积分误差大（[第 6 章](/notes/diffusion-theory/06-sampling-and-error/#sec-sampler-gaussian)）。两个问题有同一个来源：噪声与数据独立抽取。本章固定噪声分布 $P_0$ 与数据分布 $P_1=P_{\mathrm{data}}$，把两者之间的配对（coupling）当作设计对象。

<a id="sec-coupling-role"></a>

记所有噪声边缘为 $P_0$、数据边缘为 $P_1$ 的联合分布为 $\Pi(P_0,P_1)$。配对 $\pi\in\Pi(P_0,P_1)$ 规定哪个噪声连到哪个数据，可以是确定性映射这样的退化分布。[第 4 章](/notes/diffusion-theory/04-learning-the-flow/#sec-regression-method-map)的 CFM 取 $\pi=P_0\times P_1$；本章允许任意 $\pi$。它与采样器、蒸馏的分工不同：改配对改变的是网络要拟合的速度场本身，加步数只改善固定速度场的积分精度。

<div class="note-env note-env-objective">
<div class="note-env-title">目标：一般配对下的条件速度回归</div>

直线插值 $\boldsymbol z_t=(1-t)\boldsymbol e+t\boldsymbol x$，标签 $\boldsymbol u=\boldsymbol x-\boldsymbol e$，端点按配对 $\pi\in\Pi(P_0,P_1)$ 抽取：

<a id="eq-coupling-objective"></a>

$$
L(\boldsymbol\theta;\pi)=\mathbb E_{t\sim\mathcal U[0,1],\,(\boldsymbol e,\boldsymbol x)\sim\pi}\bigl\|\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z_t,t)-(\boldsymbol x-\boldsymbol e)\bigr\|^2 .
$$
<strong>难点。</strong> 只要两个边缘不变，$\pi$ 可以任意选，网络精确时都生成 $P_1$。哪个 $\pi$ 让标签方差小、轨迹直？§1 在相关 Gaussian 中精确计算配对的影响，§2 用最优传输选配对并给出训练时的近似，§3 讨论配对改变后哪些公式失效，以及用旧轨迹重新配对的 reflow。

</div>

<a id="sec-1"></a>

## 1. 配对怎样改变标签方差和生成轨迹

### 1.1. 一般配对下的最优速度

[Flow Matching 的条件均值与密度证明](/notes/diffusion-theory/04-learning-the-flow/#sec-1)只用到对 $\pi$ 积分，不需要独立性。只要边缘速度场让连续性方程与 ODE 的解唯一，最优输出仍是标签的条件均值：

<a id="eq-1"></a>

$$
\boldsymbol{v}_t(\boldsymbol{z})=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol{x}-\boldsymbol{e}\mid \boldsymbol{z}_t=\boldsymbol{z}].
$$
loss 照常分解为可约的逼近误差与不可约的标签条件方差：

<a id="eq-2"></a>

$$
\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\|\boldsymbol{v}_{\boldsymbol{\theta}}-\boldsymbol{u}\|^2
=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\|\boldsymbol{v}_{\boldsymbol{\theta}}-\boldsymbol{v}_t\|^2
+\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\operatorname{tr}\operatorname{Cov}(\boldsymbol{u}\mid \boldsymbol{z}_t).
$$
换 $\pi$ 同时改变右端两项：目标场 $\boldsymbol v_t$ 变了，条件方差也变了。评价一种配对要看三件事：条件方差多大，$\boldsymbol v_t$ 是否好拟合，生成轨迹 $\boldsymbol y_t$ 是否接近匀速直线。

<a id="sec-2"></a>

### 1.2. 相关 Gaussian 配对的速度场

取噪声 $\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$、数据 $\boldsymbol x\sim\mathcal N(\boldsymbol m,\sigma^2\boldsymbol I_d)$，用一个标量 $\omega\in(-1,1)$ 调节两者的相关性。引入与 $\boldsymbol e$ 独立的辅助噪声 $\boldsymbol\xi\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$，令

<a id="eq-3"></a>

$$
\boldsymbol{x}=\boldsymbol{m}+\sigma\bigl(\omega \boldsymbol{e}+\sqrt{1-\omega^2}\boldsymbol\xi\bigr).
$$
由 $\boldsymbol e,\boldsymbol\xi$ 独立：

<a id="eq-4"></a>

$$
\mathbb E_{\boldsymbol x\sim p_1}[\boldsymbol{x}]=\boldsymbol{m},
$$
<a id="eq-5"></a>

$$
\operatorname{Cov}(\boldsymbol{x})
=\sigma^2\omega^2\boldsymbol{I}_d+\sigma^2(1-\omega^2)\boldsymbol{I}_d=\sigma^2\boldsymbol{I}_d,
$$
<a id="eq-6"></a>

$$
\operatorname{Cov}(\boldsymbol{e},\boldsymbol{x})=\omega\sigma \boldsymbol{I}_d.
$$
无论 $\omega$ 取何值，数据边缘都是 $\mathcal N(\boldsymbol m,\sigma^2\boldsymbol I_d)$；$\omega$ 只控制互协方差。记两个常数

<a id="eq-7"></a>

$$
c_{ue}=\omega \sigma-1,\qquad c_{uu}=1+\sigma^2-2\omega \sigma.
$$
把插值写成 $\boldsymbol z_t=\boldsymbol e+t\boldsymbol u$。标签 $\boldsymbol u=\boldsymbol x-\boldsymbol e$ 的矩为

<a id="eq-8"></a>

$$
\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol{u}]=\boldsymbol{m},\qquad \operatorname{Cov}(\boldsymbol{u})=c_{uu}\boldsymbol{I}_d,
$$
<a id="eq-9"></a>

$$
\operatorname{Cov}(\boldsymbol{u},\boldsymbol{e})=\operatorname{Cov}(\boldsymbol{x},\boldsymbol{e})-\boldsymbol{I}_d=c_{ue}\boldsymbol{I}_d.
$$
于是中间状态的协方差为

<a id="eq-10"></a>

$$
\operatorname{Cov}(\boldsymbol{z}_t)
=\boldsymbol{I}_d+2c_{ue}t\,\boldsymbol{I}_d+c_{uu}t^2\boldsymbol{I}_d=(1+2c_{ue}t+c_{uu}t^2)\boldsymbol{I}_d=:V_t\boldsymbol{I}_d.
$$
代回 $c_{ue},c_{uu}$，

<a id="eq-11"></a>

$$
V_t=(1-t)^2+t^2\sigma^2+2\omega\sigma t(1-t).
$$
标签与状态的互协方差为

<a id="eq-12"></a>

$$
\operatorname{Cov}(\boldsymbol{u},\boldsymbol{z}_t)
=\operatorname{Cov}(\boldsymbol{u},\boldsymbol{e}+t\boldsymbol{u})
=(c_{ue}+c_{uu}t)\boldsymbol{I}_d=:k_t\boldsymbol{I}_d,
$$
且 $\frac{dV_t}{dt}=2k_t$。从中心化标签中减去它在中心化状态上的线性投影，得到残差

<a id="eq-13"></a>

$$
\boldsymbol u^{\perp}=\boldsymbol{u}-\boldsymbol{m}-\frac{k_t}{V_t}(\boldsymbol{z}_t-t\boldsymbol{m}).
$$
它与 $\boldsymbol z_t$ 不相关：

<a id="eq-14"></a>

$$
\operatorname{Cov}(\boldsymbol u^{\perp},\boldsymbol{z}_t)
=k_t\boldsymbol{I}_d-\frac{k_t}{V_t}V_t\boldsymbol{I}_d=\boldsymbol{0}.
$$
$(\boldsymbol u^{\perp},\boldsymbol z_t)$ 是 $\boldsymbol e,\boldsymbol\xi$ 的线性变换，联合 Gaussian，所以不相关即独立，$\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol u^{\perp}\mid\boldsymbol z_t]=\boldsymbol0$。对[残差](#eq-13)取条件期望，得到精确的边缘速度场：

<a id="eq-15"></a>

$$
\boxed{\boldsymbol{v}_t(\boldsymbol{z})=\boldsymbol{m}+\frac{k_t}{V_t}(\boldsymbol{z}-t\boldsymbol{m}).}
$$
<a id="sec-3"></a>

### 1.3. 不可约损失与轨迹加速度

标签的条件协方差就是残差的协方差：

<a id="eq-16"></a>

$$
\operatorname{Cov}(\boldsymbol u^{\perp})
=c_{uu}\boldsymbol{I}_d-2\frac{k_t^2}{V_t}\boldsymbol{I}_d
+\frac{k_t^2}{V_t^2}V_t\boldsymbol{I}_d =\left(c_{uu}-\frac{k_t^2}{V_t}\right)\boldsymbol{I}_d.
$$
通分后的分子不含 $t$：

<a id="eq-17"></a>

$$
\begin{aligned}
c_{uu}V_t-k_t^2
&=c_{uu}(1+2c_{ue}t+c_{uu}t^2)-(c_{ue}+c_{uu}t)^2\\
&=c_{uu}-c_{ue}^2
=1+\sigma^2-2\omega \sigma-(\omega \sigma-1)^2 =\sigma^2(1-\omega^2).
\end{aligned}
$$
对 $d$ 个坐标求和，时刻 $t$ 的不可约 CFM 损失为

<a id="eq-18"></a>

$$
\boxed{\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\|\boldsymbol{u}-\boldsymbol{v}_t(\boldsymbol{z}_t)\|^2
=\frac{d \sigma^2(1-\omega^2)}{V_t}.}
$$
<a id="sec-4"></a>

再看生成轨迹 $\frac{d}{dt}\boldsymbol y_t=\boldsymbol v_t(\boldsymbol y_t)$，$\boldsymbol y_0\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$。令 $\tilde{\boldsymbol y}_t=\boldsymbol y_t-t\boldsymbol m$，由[速度场](#eq-15)与 $k_t=\frac12\frac{dV_t}{dt}$，

<a id="eq-19"></a>

$$
\frac{d}{dt}\tilde{\boldsymbol y}_t=\frac{k_t}{V_t}\tilde{\boldsymbol y}_t
=\frac{1}{2V_t}\frac{dV_t}{dt}\tilde{\boldsymbol y}_t.
$$
所以 $\tilde{\boldsymbol y}_t/\sqrt{V_t}$ 守恒：

<a id="eq-20"></a>

$$
\frac{d}{dt}\left(\frac{\tilde{\boldsymbol y}_t}{\sqrt{V_t}}\right)
=\frac{1}{\sqrt{V_t}}\frac{d\tilde{\boldsymbol y}_t}{dt}
-\frac{1}{2V_t^{3/2}}\frac{dV_t}{dt}\tilde{\boldsymbol y}_t=\boldsymbol{0}.
$$
由 $V_0=1$，

<a id="eq-21"></a>

$$
\boxed{\boldsymbol{y}_t=t\boldsymbol{m}+\sqrt{V_t}\boldsymbol{y}_0.}
$$
$V_1=\sigma^2$，所以对任意 $\omega\in(-1,1)$，终点映射都是

<a id="eq-22"></a>

$$
\boldsymbol{y}_1=\boldsymbol{m}+\sigma \boldsymbol{y}_0.
$$
不同 $\omega$ 的中间轨迹不同，起点到终点的映射却相同。对[闭式轨迹](#eq-21)求二阶导，$t\boldsymbol m$ 项消失，只需对 $\sqrt{V_t}$ 求两次导；由 $V_t=1+2c_{ue}t+c_{uu}t^2$ 有 $\frac{dV_t}{dt}=2k_t$、$\frac{d^2V_t}{dt^2}=2c_{uu}$，再用[恒等式](#eq-17)，轨迹加速度为

<a id="eq-49"></a>

$$
\frac{d^2}{dt^2}\boldsymbol{y}_t
=\frac{d}{dt}\Bigl(\frac{k_t}{\sqrt{V_t}}\Bigr)\boldsymbol{y}_0
=\Bigl(\frac{c_{uu}}{\sqrt{V_t}}-\frac{k_t^2}{V_t^{3/2}}\Bigr)\boldsymbol{y}_0
=\frac{c_{uu}V_t-k_t^2}{V_t^{3/2}}\boldsymbol{y}_0
=\frac{\sigma^2(1-\omega^2)}{V_t^{3/2}}\boldsymbol{y}_0.
$$
<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：一个相关系数同时决定标签方差与轨迹弯曲</div>

[不可约损失](#eq-18)与[轨迹加速度](#eq-49)的分子都是 $\sigma^2(1-\omega^2)$：配对越相关，标签越确定，轨迹越直。

</div>

两个退化端点说明"确定性配对"本身还不够。取 $\omega=1$，即 $\boldsymbol x=\boldsymbol m+\sigma\boldsymbol e$：

<a id="eq-23"></a>

$$
V_t=(1-t+t\sigma)^2,\qquad \boldsymbol{y}_t=t\boldsymbol{m}+(1-t+t\sigma)\boldsymbol{y}_0.
$$
每条轨迹都是匀速直线，标签方差为零，一步 Euler 精确。取 $\omega=-1$，即 $\boldsymbol x=\boldsymbol m-\sigma\boldsymbol e$：

<a id="eq-24"></a>

$$
V_t=(1-(1+\sigma)t)^2.
$$
在 $t_\star=1/(1+\sigma)$ 处 $V_{t_\star}=0$：所有条件直线交于一点 $t_\star\boldsymbol m$，速度场的斜率 $k_t/V_t$ 发散。配对是确定的，但条件路径在中间相交，同样不行。

<a id="fig-gaussian-paths"></a>



![相同噪声初值下的两组精确高斯 ODE 轨迹。左：独立端点 coupling；右：相关系数为 1 的 OT coupling。空心点为噪声初值，实心点为生成终点；曲线由闭式轨迹计算。取 $\boldsymbol{m}=(1,-1)^\top$、标准差 0.5，seed = 20261018。](/notes-assets/diff_theory/figures/gaussian_paths.png)

[轨迹对照图](#fig-gaussian-paths)中，$\omega=1$ 的轨迹是直线；$\omega=0$ 的轨迹先收缩再扩张。下图说明弯曲来自后验平均：每条条件路径都是直线，平均之后的边缘轨迹仍然弯曲。

<a id="fig-principles-5-10"></a>



![独立配对下，$p_0=\mathcal N(0,1)$、$p_1=\mathcal N(0,1.5^2)$ 的条件路径（灰）都是直线，边缘 ODE 轨迹（紫）却是弯的：先收缩、再扩张，偏离连接其两端的直线（虚线）。参照原图重绘。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/redraw/marginal_curved.png)

### 1.4. 怎样度量轨迹的"直"

"轨迹直"需要一个可计算的量。[Rectified Flow](https://arxiv.org/abs/2209.03003v1) 用瞬时速度偏离整条轨迹平均速度 $\boldsymbol y_1-\boldsymbol y_0$ 的程度来定义直线度：

<a id="eq-straightness"></a>

$$
S=\int_0^1\mathbb E_{\boldsymbol y_0\sim P_0}\bigl\|(\boldsymbol y_1-\boldsymbol y_0)-\boldsymbol v_t(\boldsymbol y_t)\bigr\|^2dt .
$$
$S=0$ 当且仅当几乎每条轨迹的速度都不随时间变，即都是匀速直线。此时 $\boldsymbol v_0(\boldsymbol y_0)=\boldsymbol y_1-\boldsymbol y_0$，一步 Euler 恰好落在 $\boldsymbol y_1$。$S$ 越大，速度在途中变化越多，少步积分的误差越大（[第 6 章](/notes/diffusion-theory/06-sampling-and-error/#sec-sampler-gaussian)）。

在相关 Gaussian 中，由[闭式轨迹](#eq-21)，$\frac{d}{dt}\boldsymbol y_t=\boldsymbol m+\frac{d\sqrt{V_t}}{dt}\boldsymbol y_0$，$\boldsymbol y_1-\boldsymbol y_0=\boldsymbol m+(\sigma-1)\boldsymbol y_0$。代入并用 $\mathbb E_{\boldsymbol y_0\sim P_0}\|\boldsymbol y_0\|^2=d$，

<a id="eq-straightness-gaussian"></a>

$$
\begin{aligned}
S&=d\int_0^1\Bigl(\frac{d\sqrt{V_t}}{dt}-(\sigma-1)\Bigr)^2dt\\
&=d\int_0^1\Bigl(\frac{d\sqrt{V_t}}{dt}\Bigr)^2dt-2d(\sigma-1)\int_0^1\frac{d\sqrt{V_t}}{dt}dt+d(\sigma-1)^2\\
&=d\int_0^1\Bigl(\frac{d\sqrt{V_t}}{dt}\Bigr)^2dt-d(\sigma-1)^2 .
\end{aligned}
$$
最后一个等号用了 $\int_0^1\frac{d\sqrt{V_t}}{dt}dt=\sqrt{V_1}-\sqrt{V_0}=\sigma-1$。所以 $S/d$ 是 $\sqrt{V_t}$ 的变化率在时间上的方差。由[加速度](#eq-49)，$\omega\in(-1,1)$ 时 $\frac{d\sqrt{V_t}}{dt}$ 随 $t$ 变化，$S>0$；$\omega=1$ 时 $\sqrt{V_t}=1-t+t\sigma$ 是线性函数，$S=0$。

### 1.5. 配对由数据给定的情形

有些任务的配对不由我们选，而由数据给定。inpainting 的源是被遮挡的图像，超分辨率的源是低分辨率图像。常用构造是先抽 $\boldsymbol x\sim P_1$，再用已知的随机退化（遮挡或下采样，加少量噪声使源分布有密度）生成 $\boldsymbol e\sim\pi(\cdot\mid\boldsymbol x)$，然后做同样的条件速度回归（[FM Guide](https://arxiv.org/abs/2412.06264) §4.9.1）。本节关于标签方差与轨迹弯曲的分析对这种配对同样成立。

<a id="sec-5"></a>

## 2. 从端点 OT 到 minibatch 配对

§1 中 $\omega=1$ 最好。推广到一般分布，一个自然的准则是：在 $\Pi(P_0,P_1)$ 中找端点平均平方距离最小的配对，即二次代价的 Kantorovich 最优传输（OT）。本节先验证 $\omega=1$ 正是 Gaussian 情形的 OT 解，再说明端点代价为什么与轨迹动能有关，最后给出训练时的近似算法。

### 2.1. Gaussian 端点的 OT 配对

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：Gaussian 端点的二次 OT</div>

<strong>定理。</strong> 设 $P_0=\mathcal N(\boldsymbol0,\boldsymbol I_d)$，$P_1=\mathcal N(\boldsymbol m,\sigma^2\boldsymbol I_d)$。对任意 $\pi\in\Pi(P_0,P_1)$，

<a id="eq-27"></a>

$$
\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\|\boldsymbol{x}-\boldsymbol{e}\|^2\ge\|\boldsymbol{m}\|^2+d(\sigma-1)^2,
$$
等号由 $\boldsymbol x=\boldsymbol m+\sigma\boldsymbol e$（$\omega=1$）取到。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 展开平方距离，并用 $\mathbb E_{\boldsymbol e\sim p_0}[\boldsymbol e]=\boldsymbol0$：

<a id="eq-25"></a>

$$
\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\|\boldsymbol{x}-\boldsymbol{e}\|^2
=\|\boldsymbol{m}\|^2+d\sigma^2+d-2\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol{e}^\top(\boldsymbol{x}-\boldsymbol{m})].
$$
交叉项由 Cauchy–Schwarz 控制：

<a id="eq-26"></a>

$$
\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol{e}^\top(\boldsymbol{x}-\boldsymbol{m})]
\le\sqrt{\mathbb E_{\boldsymbol e\sim p_0}\|\boldsymbol{e}\|^2\,\mathbb E_{\boldsymbol x\sim p_1}\|\boldsymbol{x}-\boldsymbol{m}\|^2}
=d\sigma.
$$
代回即得下界。$\boldsymbol x-\boldsymbol m=\sigma\boldsymbol e$ 与 $\boldsymbol e$ 正向共线，Cauchy–Schwarz 取等号。

</div>

文献中要区分两种"OT"。[Flow Matching 原论文](https://arxiv.org/abs/2210.02747v2)的 OT 路径指条件路径是位移插值，端点仍按 $P_0\times P_1$ 独立抽取；[OT-CFM](https://arxiv.org/abs/2302.00482v4) 改的是端点联合分布 $\pi$ 本身，让它逼近全局 OT。

<a id="sec-6"></a>

### 2.2. 端点代价与轨迹动能

为什么端点代价小，轨迹就直？设 $P_0,P_1$ 有有限二阶矩，二阶 Wasserstein 距离定义为

<a id="eq-28"></a>

$$
W_2^2(P_0,P_1)=\inf_{\pi\in\Pi(P_0,P_1)}\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\|\boldsymbol{x}-\boldsymbol{e}\|^2.
$$
<div class="note-env note-env-theorem">
<div class="note-env-title">定理：动能不小于端点代价（Benamou–Brenier 不等式）</div>

<strong>定理。</strong> 设速度场 $\boldsymbol v_t$ 的 ODE $\frac{d}{dt}\boldsymbol y_t=\boldsymbol v_t(\boldsymbol y_t)$ 把 $\boldsymbol y_0\sim P_0$ 推到 $\boldsymbol y_1\sim P_1$，$p_t$ 为 $\boldsymbol y_t$ 的密度。则

<a id="eq-31"></a>

$$
W_2^2(P_0,P_1)
\le\mathbb E_{\boldsymbol y_0\sim P_0}\|\boldsymbol{y}_1-\boldsymbol{y}_0\|^2
\le\int_0^1\mathbb E_{\boldsymbol z\sim p_t}\|\boldsymbol{v}_t(\boldsymbol{z})\|^2dt.
$$
第二个等号当且仅当每条轨迹是匀速直线；第一个等号当且仅当起终点配对 $(\boldsymbol y_0,\boldsymbol y_1)$ 是 OT 配对。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 总位移是速度的积分：

<a id="eq-29"></a>

$$
\boldsymbol{y}_1-\boldsymbol{y}_0=\int_0^1\boldsymbol{v}_t(\boldsymbol{y}_t)dt.
$$
对时间积分用 Cauchy–Schwarz，等号当且仅当 $\boldsymbol v_t(\boldsymbol y_t)$ 不随 $t$ 变：

<a id="eq-30"></a>

$$
\|\boldsymbol{y}_1-\boldsymbol{y}_0\|^2
=\left\|\int_0^1\boldsymbol{v}_t(\boldsymbol{y}_t)dt\right\|^2
\le\int_0^1\|\boldsymbol{v}_t(\boldsymbol{y}_t)\|^2dt.
$$
取期望得第二个不等号。$(\boldsymbol y_0,\boldsymbol y_1)$ 是 $\Pi(P_0,P_1)$ 中的一个配对，由 $W_2^2$ 的定义得第一个不等号。

</div>

若 OT 有光滑可逆的 Monge 映射 $\boldsymbol x=\boldsymbol T(\boldsymbol e)$，位移插值 $\boldsymbol y_t=(1-t)\boldsymbol e+t\boldsymbol T(\boldsymbol e)$ 使两个等号同时成立，动能达到最小值 $W_2^2$。

上式从下方限制动能。FM 学到的边缘速度场的动能还可以从上方用配对代价限制（[FM Guide](https://arxiv.org/abs/2412.06264) §4.7）。设条件路径为 $\boldsymbol z_t=\boldsymbol\psi_t(\boldsymbol e,\boldsymbol x)$，边缘速度 $\boldsymbol v_t(\boldsymbol z)=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\partial_t\boldsymbol\psi_t\mid\boldsymbol z_t=\boldsymbol z]$。对条件期望用 Jensen：

<a id="eq-kinetic-upper"></a>

$$
\int_0^1\mathbb E_{\boldsymbol z_t\sim p_t}\|\boldsymbol v_t(\boldsymbol z_t)\|^2dt
\le\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\int_0^1\|\partial_t\boldsymbol\psi_t(\boldsymbol e,\boldsymbol x)\|^2dt.
$$
右端对每个端点对分开最小化。端点固定为 $\boldsymbol e,\boldsymbol x$ 的曲线中，由[式 (#eq-30)](#eq-30) 同样的 Cauchy–Schwarz，直线 $(1-t)\boldsymbol e+t\boldsymbol x$ 的 $\int_0^1\|\partial_t\boldsymbol\psi_t\|^2dt$ 最小，等于 $\|\boldsymbol x-\boldsymbol e\|^2$。所以

<a id="eq-kinetic-coupling"></a>

$$
\int_0^1\mathbb E_{\boldsymbol z_t\sim p_t}\|\boldsymbol v_t(\boldsymbol z_t)\|^2dt\le\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\|\boldsymbol x-\boldsymbol e\|^2 .
$$
<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：直线条件路径最小化的是动能的上界</div>

直线插值使动能的上界最小，不等于使动能最小。Jensen 取等号要求给定 $\boldsymbol z_t$ 后 $\partial_t\boldsymbol\psi_t$ 唯一确定。一般情形下等号不成立；缩小差距的办法是换一个代价更小的配对 $\pi$。

</div>

<a id="fig-principles-7-2"></a>



![一维的动态 OT：每个点沿直线匀速移动，轨迹互不交叉，位移插值 $p_t^{\mathrm{OT}}$ 把 $p_0$ 连续地推到 $p_1$（图中画出 $t=\tfrac12$ 的密度）。参照原图重绘。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/redraw/ot_displacement.png)

<a id="sec-7"></a>

<a id="sec-coupling-attempts"></a>

### 2.3. 训练时怎样得到接近 OT 的配对

配对越接近 OT，标签方差与轨迹弯曲越小。落到训练上，依次试三种做法。

第一次，<strong>独立配对</strong>：每步独立抽噪声与数据。最便宜，但如[第 4 章的梯度方差](/notes/diffusion-theory/04-learning-the-flow/#sec-cfm-gradient-variance)所示，同一位置的标签方向分散，梯度嘈杂，轨迹弯曲。

第二次，<strong>在整个数据集上求精确 OT</strong>。噪声连续、数据是 $N$ 个点，这是半离散 OT。即使把噪声也离散成 $N$ 个样本，Hungarian 算法要 $O(N^3)$，Sinkhorn 每轮要 $O(N^2)$ 的时间与内存。$N=10^6$ 时代价矩阵有 $10^{12}$ 个元素，且每换一批噪声都要重算。走不通。

第三次，<strong>只在 minibatch 内配对</strong>：每步抽 $B$ 个噪声与 $B$ 个数据，在 $B\times B$ 代价矩阵上求 OT，代价降到 $O(B^3)$ 或 $O(B^2)$。它离真正的 OT 有多远？下表是数值实验：噪声 $\mathcal N(\boldsymbol0,\boldsymbol I_d)$，数据 $\mathcal N(\boldsymbol0,0.25\boldsymbol I_d)$，表中数字是 minibatch OT 消除的多余代价比例 $(C_{\mathrm{ind}}-C_{\mathrm{mb}})/(C_{\mathrm{ind}}-C_{\mathrm{OT}})$，$1$ 表示达到精确 OT。

| 维数 $d$ | $B=16$ | $B=64$ | $B=256$ |
|---|---|---|---|
| $1$ | $0.87$ | $0.96$ | $0.99$ |
| $2$ | $0.78$ | $0.92$ | $0.98$ |
| $16$ | $0.37$ | $0.50$ | $0.60$ |
| $64$ | $0.19$ | $0.27$ | $0.33$ |
| $256$ | $0.10$ | $0.14$ | $0.17$ |

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：minibatch OT 的收益随维数衰减</div>

低维时不大的 batch 就几乎达到 OT。维数升高后，$B$ 个样本在空间中过于稀疏，batch 内"最近的伙伴"并不比随机伙伴近多少，收益迅速衰减。

</div>

真实图像的有效维数远低于像素数，minibatch OT 在实践中仍有收益，但它不能把高维轨迹彻底拉直。[§3.2](#sec-reflow-role) 的 reflow 从另一个方向解决这个问题。

<a id="sec-ot-sinkhorn"></a>

### 2.4. Sinkhorn 算法

batch 内的 OT 是一个离散问题。记代价矩阵 $C_{ij}=\|\boldsymbol e_i-\boldsymbol x_j\|^2$，$i,j\in\{1,\ldots,B\}$。传输计划是非负矩阵 $\boldsymbol\Gamma=(\Gamma_{ij})$，行和、列和等于两侧的经验分布：

<a id="eq-32"></a>

$$
\sum_j\Gamma_{ij}=r_i,\qquad \sum_i\Gamma_{ij}=s_j,\qquad \sum_i r_i=\sum_js_j=1.
$$
均匀 batch 取 $r_i=s_j=1/B$。直接解线性规划 $\min_{\boldsymbol\Gamma}\sum_{ij}\Gamma_{ij}C_{ij}$ 不便并行。加上系数为 $\gamma>0$ 的熵正则：

<a id="eq-33"></a>

$$
\min_{\boldsymbol{\Gamma}}\sum_{ij}\Gamma_{ij}C_{ij}
+\gamma\sum_{ij}\Gamma_{ij}(\log\Gamma_{ij}-1).
$$
为行、列约束引入乘子 $\lambda_i,\mu_j$，对 $\Gamma_{ij}$ 求偏导并令其为零：

<a id="eq-34"></a>

$$
0=C_{ij}+\gamma\log\Gamma_{ij}+\lambda_i+\mu_j.
$$
解出 $\Gamma_{ij}$，它是 Gibbs 核 $K_{ij}=e^{-C_{ij}/\gamma}$ 左右各乘一个对角缩放：

<a id="eq-35"></a>

$$
\Gamma_{ij}
=e^{-\lambda_i/\gamma}e^{-C_{ij}/\gamma}e^{-\mu_j/\gamma}
=\alpha_iK_{ij}\beta_j .
$$
代回[边缘约束](#eq-32)，得到交替更新的不动点方程：

<a id="eq-36"></a>

$$
r_i=\alpha_i\sum_jK_{ij}\beta_j
\quad\Rightarrow\quad \alpha_i=\frac{r_i}{(\boldsymbol{K}\boldsymbol\beta)_i},
$$
<a id="eq-37"></a>

$$
s_j=\beta_j\sum_iK_{ij}\alpha_i
\quad\Rightarrow\quad \beta_j=\frac{s_j}{(\boldsymbol{K}^\top \boldsymbol\alpha)_j}.
$$
Sinkhorn 算法交替执行这两步：固定 $\boldsymbol\beta$ 让行和对上，再固定 $\boldsymbol\alpha$ 让列和对上。$\gamma$ 小时 $e^{-C_{ij}/\gamma}$ 会下溢，实现中在对数域用 `logsumexp` 更新 $\log\alpha_i,\log\beta_j$。

按 $\boldsymbol\Gamma$ 抽到的端点对仍是合法配对。batch 内 $\boldsymbol e_1,\ldots,\boldsymbol e_B$ 独立同分布于 $P_0$，Sinkhorn 收敛后行和 $\sum_j\Gamma_{ij}=1/B$。按概率 $\Gamma_{ij}$ 抽索引 $(I,J)$，对任意集合 $A$，

<a id="eq-minibatch-marginal"></a>

$$
\Pr(\boldsymbol e_I\in A)=\mathbb E_{\boldsymbol e_i\sim P_0,\,\boldsymbol x_j\sim P_1}\Bigl[\sum_{i,j}\Gamma_{ij}\mathbf 1[\boldsymbol e_i\in A]\Bigr]
=\mathbb E_{\boldsymbol e_i\sim P_0}\Bigl[\frac1B\sum_{i}\mathbf 1[\boldsymbol e_i\in A]\Bigr]=P_0(A).
$$
$\boldsymbol\Gamma$ 依赖整个 batch，但行和恒为 $1/B$，所以噪声端的边缘严格是 $P_0$；数据端同理。因此网络精确时 minibatch OT 仍生成 $P_1$，batch 大小只影响配对离 OT 有多近；$B\to\infty$ 时它收敛到真正的 OT 配对（[Multisample Flow Matching](https://arxiv.org/abs/2304.14772)）。这也说明为什么必须按 $\Gamma_{ij}$ 抽索引对：若把 $\boldsymbol e_i$ 的目标换成重心 $\sum_j(\Gamma_{ij}/r_i)\boldsymbol x_j$，上式对数据端不再成立，数据端的边缘被改变。

条件生成还要多注意一点。推理时对每个条件 $c$ 都从 $\mathcal N(\boldsymbol0,\boldsymbol I_d)$ 独立抽噪声；跨类别的混合 batch 做全局配对，会让某一类分到的噪声不再是标准正态。所以条件 OT 要在同一条件的样本内分别做。

完整训练代码见[附录：OT-CFM 与 reflow](/notes/diffusion-theory/appendix-code/#code-ot)。下图对比了独立配对与 OT 配对的条件路径和学到的生成流，以及生成误差随训练时间与 NFE 的变化。

<a id="fig-otcfm-1"></a>



![OT-CFM 对照条件路径及学到的两维生成流。 [ref](https://arxiv.org/pdf/2302.00482v4)](/notes-assets/diff_theory/figures/papers/otcfm-fig1.png)

<a id="sec-8"></a>

## 3. 相关配对下的 score 与 reflow

### 3.1. 配对改变后，哪些预测公式仍然成立

[FM 的密度演化证明](/notes/diffusion-theory/04-learning-the-flow/#sec-3)只对 $\pi$ 积分，对任意配对成立。[独立 Gaussian 路径下 ε-pred 与 score 的换算](/notes/diffusion-theory/04-learning-the-flow/#sec-independent-gaussian-score)却用到了 $\boldsymbol e\mid\boldsymbol x\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$，相关配对下不再成立。用[相关 Gaussian 配对](#eq-3)核对。$\boldsymbol z_t\sim\mathcal N(t\boldsymbol m,V_t\boldsymbol I_d)$，$V_t$ 见[式 (#eq-11)](#eq-11)，真实 score 为

<a id="eq-41"></a>

$$
\nabla_{\boldsymbol z}\log p_t(\boldsymbol{z})=-\frac{\boldsymbol{z}-t\boldsymbol{m}}{V_t}.
$$
由 $\boldsymbol z_t=(1-t)\boldsymbol e+t\boldsymbol x$ 与 $\operatorname{Cov}(\boldsymbol e,\boldsymbol x)=\omega\sigma\boldsymbol I_d$，噪声与状态的互协方差为

<a id="eq-42"></a>

$$
\operatorname{Cov}(\boldsymbol{e},\boldsymbol{z}_t)=(1-t)\operatorname{Cov}(\boldsymbol e,\boldsymbol e)+t\operatorname{Cov}(\boldsymbol e,\boldsymbol x)=\bigl[(1-t)+t\omega\sigma\bigr]\boldsymbol{I}_d,
$$
$(\boldsymbol e,\boldsymbol z_t)$ 联合 Gaussian，由条件均值公式 $\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol e\mid\boldsymbol z_t=\boldsymbol z]=\operatorname{Cov}(\boldsymbol e,\boldsymbol z_t)\operatorname{Cov}(\boldsymbol z_t)^{-1}(\boldsymbol z-\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol z_t])$，代入 $\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol z_t]=t\boldsymbol m$、$\operatorname{Cov}(\boldsymbol z_t)=V_t\boldsymbol I_d$，噪声的后验均值是

<a id="eq-43"></a>

$$
\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol{e}\mid \boldsymbol{z}_t=\boldsymbol{z}]
=\frac{(1-t)+t\omega\sigma}{V_t}(\boldsymbol{z}-t\boldsymbol{m}).
$$
独立情形的换算是 $\nabla_{\boldsymbol z}\log p_t=-\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol e\mid\boldsymbol z_t]/(1-t)$。这里用它会多出因子 $1+\frac{t\omega\sigma}{1-t}$，只有 $\omega=0$ 时才等于 $1$。因此用 OT 或 reflow 配对训练时，应直接回归速度 $\boldsymbol v_t$，不能沿用独立路径下 ε-pred 与 score 的换算。

<a id="sec-9"></a>

<a id="sec-reflow-role"></a>

### 3.2. 用旧生成轨迹重新产生端点配对

minibatch OT 在高维收益有限。[Rectified Flow](https://arxiv.org/abs/2209.03003v1) 换了一个思路：既然已训练的 ODE 本身就是一个从 $P_0$ 到 $P_1$ 的确定性映射，就用它产生配对。先在配对 $\pi$ 下学到速度场 $\boldsymbol v_t$，从 $\boldsymbol y_0=\boldsymbol e\sim P_0$ 积分得到 $\boldsymbol y_1$，再把 $(\boldsymbol y_0,\boldsymbol y_1)$ 作为下一轮直线回归的配对。这一步叫 reflow（rectification）。速度场精确、ODE 解唯一时，$\operatorname{Law}(\boldsymbol y_t)=\operatorname{Law}(\boldsymbol z_t)$，所以新配对的两个边缘仍是 $P_0,P_1$。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：reflow 不增加凸传输代价</div>

<strong>定理。</strong> 设 $\boldsymbol v_t$ 是配对 $\pi$ 下的精确边缘速度场，ODE 解唯一，$(\boldsymbol y_0,\boldsymbol y_1)$ 是其起终点。则对任意可积的凸函数 $\ell:\mathbb R^d\to\mathbb R$（如 $\ell(\boldsymbol w)=\|\boldsymbol w\|^2$），

<a id="eq-48"></a>

$$
\boxed{\mathbb E_{\boldsymbol y_0\sim P_0}\,\ell(\boldsymbol{y}_1-\boldsymbol{y}_0)\le\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\, \ell(\boldsymbol{x}-\boldsymbol{e}).}
$$
</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 总位移是速度的积分：

<a id="eq-44"></a>

$$
\boldsymbol{y}_1-\boldsymbol{y}_0=\int_0^1\boldsymbol{v}_t(\boldsymbol{y}_t)\,dt.
$$
对时间上的均匀平均用 Jensen：

<a id="eq-45"></a>

$$
\ell(\boldsymbol{y}_1-\boldsymbol{y}_0)\le\int_0^1\ell(\boldsymbol{v}_t(\boldsymbol{y}_t))\,dt.
$$
取期望，并用 $\operatorname{Law}(\boldsymbol y_t)=\operatorname{Law}(\boldsymbol z_t)$ 把对 $\boldsymbol y_t$ 的期望换成对 $\boldsymbol z_t$ 的期望：

<a id="eq-46"></a>

$$
\mathbb E_{\boldsymbol y_0\sim P_0}\,\ell(\boldsymbol{y}_1-\boldsymbol{y}_0)
\le\int_0^1\mathbb E_{\boldsymbol z_t\sim p_t}\,\ell(\boldsymbol{v}_t(\boldsymbol{z}_t))\,dt.
$$
$\boldsymbol v_t(\boldsymbol z_t)=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol u\mid\boldsymbol z_t]$，对条件期望再用一次 Jensen：

<a id="eq-47"></a>

$$
\ell(\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol{u}\mid \boldsymbol{z}_t])\le\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\ell(\boldsymbol{u})\mid \boldsymbol{z}_t].
$$
对 $\boldsymbol z_t$ 取期望、对 $t$ 积分，右端就是 $\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\ell(\boldsymbol x-\boldsymbol e)$。

</div>

$\ell$ 严格凸时，两次 Jensen 的等号条件给出 reflow 的不动点：[时间 Jensen](#eq-45) 取等号要求每条生成轨迹是匀速直线；[条件 Jensen](#eq-47) 取等号要求给定 $\boldsymbol z_t$ 后标签唯一，即条件直线互不交叉。

<a id="fig-rectified-2"></a>
<a id="fig-rectified-3"></a>

![两团噪声到两团数据的一次 reflow。(a) 独立配对的直线大量交叉；(b) 沿边缘速度求解 ODE，轨迹在交叉处解开原有配对；(c) 用 ODE 的起点与终点 $(\boldsymbol e,\boldsymbol y_1)$ 作新配对，直线不再交叉，传输代价从 44.8 降到 36.0。 [ref](https://arxiv.org/pdf/2209.03003v1)](/notes-assets/diff_theory/figures/redraw/reflow_pairs.png)

[reflow 示意图](#fig-rectified-2)用解析边缘速度场演示了一轮 reflow：ODE 轨迹在交叉处解开原有配对，新配对的直线不再交叉，传输代价随之下降。§1 的 Gaussian 族中，任意 $\omega\in(-1,1)$ 的终点映射都是 $\boldsymbol y_1=\boldsymbol m+\sigma\boldsymbol y_0$，一次精确 reflow 就得到 $\omega=1$ 的 OT 配对。一般分布下，定理只保证精确流的单调性；实际的多轮 reflow 还会叠加网络逼近误差与 ODE 离散误差。训练代码见[附录](/notes/diffusion-theory/appendix-code/#code-reflow)。

<a id="sec-reflow-two-point"></a>

### 3.3. 两点数据：一次 reflow 后一步精确

回到[第 4 章的两点算例](/notes/diffusion-theory/04-learning-the-flow/#eq-two-point-velocity)：一维先验 $\mathcal N(0,1)$，数据为 $\pm1$ 各半。独立配对下 $t=0$ 处的速度为 $v_0(e)=\tanh(0)-e=-e$，一步 Euler 给出 $e+v_0(e)=0$：所有样本塌到两个 mode 的中点，与[第 6 章单 Gaussian 例子](/notes/diffusion-theory/06-sampling-and-error/#sec-euler-heun-steps)的塌缩同理。

精确的 ODE 把 $e>0$ 送到 $+1$，$e<0$ 送到 $-1$，即 $T(e)=\operatorname{sign}(e)$。reflow 用 $(e,T(e))$ 作新配对。新的插值 $z_t=(1-t)e+t\operatorname{sign}(e)$ 关于 $e$ 严格单调（$e>0$ 时 $\partial z_t/\partial e=1-t>0$，且 $z_t$ 与 $e$ 同号），所以直线互不交叉。每个 $z_t$ 只对应一条直线，标签 $\operatorname{sign}(e)-e$ 由 $z_t$ 唯一确定，条件方差为零。新的速度沿每条直线是常数，一步 Euler 精确到达 $\operatorname{sign}(e)$。

<span style="color: #B52B2B;">一维中单调配对不交叉，一次 reflow 后一步生成即精确；高维中一次 reflow 只能减少交叉。</span>

代价也很明确。新端点 $T_{\boldsymbol\theta}(e)$ 来自教师 ODE，不是真实数据。reflow 后的模型最多复现教师的分布，教师与数据之间的误差 $W_2(P_1,T_{\boldsymbol\theta\#}P_0)$ 是它的下界；每多一轮还要再叠加一次拟合误差，所以实践中通常只做一到两轮。

大模型的实践与这些代价一致。[InstaFlow](https://arxiv.org/abs/2309.06380) 在 Stable Diffusion 上做一轮 reflow，再蒸馏成一步生成器，是 reflow 用于文生图的代表。[Stable Diffusion 3](https://arxiv.org/abs/2403.03206) 等模型采用的 rectified flow 则只是直线路径加独立配对，既不做 minibatch OT，也不做 reflow：高维中 minibatch OT 收益小（[§2.3](#sec-coupling-attempts)），reflow 要先用教师生成大量端点对并继承其误差。少步生成主要交给[第 9 章](/notes/diffusion-theory/08-finite-step-generation/)的蒸馏。

<a id="sec-straight-not-ot"></a>

### 3.4. 直线轨迹不等于 OT

两点算例中，reflow 后的配对恰好是 OT 映射。这容易让人以为"轨迹拉直"等价于"达到 OT"。[§2.2 的不等式链](#sec-6)只说明 OT 需要直线，没有说直线就够。

反例：$d\ge2$，$P_0=P_1=\mathcal N(\boldsymbol0,\boldsymbol I_d)$。取旋转矩阵 $\boldsymbol A$（$\boldsymbol A^\top\boldsymbol A=\boldsymbol I_d$，$\det\boldsymbol A=1$，$\boldsymbol A\ne\boldsymbol I_d$，$-1$ 不是特征值），配对 $\boldsymbol x=\boldsymbol A\boldsymbol e$。$\boldsymbol A\boldsymbol e$ 仍是标准 Gaussian，配对合法。插值为 $\boldsymbol z_t=\bigl((1-t)\boldsymbol I_d+t\boldsymbol A\bigr)\boldsymbol e$。$\boldsymbol A$ 的特征值 $\lambda$ 在单位圆上且 $\lambda\ne-1$，所以 $(1-t)+t\lambda\ne0$，矩阵 $(1-t)\boldsymbol I_d+t\boldsymbol A$ 对所有 $t\in[0,1]$ 可逆，直线互不相交。给定 $\boldsymbol z_t$ 唯一确定 $\boldsymbol e$，边缘速度为

<a id="eq-rotation-velocity"></a>

$$
\boldsymbol v_t(\boldsymbol z)=(\boldsymbol A-\boldsymbol I_d)\bigl((1-t)\boldsymbol I_d+t\boldsymbol A\bigr)^{-1}\boldsymbol z .
$$
沿它解 ODE 恰好复现每条直线，终点仍是 $\boldsymbol A\boldsymbol e$：再做一轮 reflow，配对不变。这个配对是 reflow 的不动点，轨迹全是匀速直线。可它的传输代价是

<a id="eq-rotation-cost"></a>

$$
\mathbb E_{\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}\|\boldsymbol A\boldsymbol e-\boldsymbol e\|^2
=\mathbb E_{\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}\bigl[\boldsymbol e^\top(2\boldsymbol I_d-\boldsymbol A-\boldsymbol A^\top)\boldsymbol e\bigr]
=2d-2\operatorname{tr}\boldsymbol A>0,
$$
而恒等配对 $\boldsymbol x=\boldsymbol e$ 的代价为 $0$。例如 $d=2$、旋转 $90^\circ$ 时 $\operatorname{tr}\boldsymbol A=0$，代价为 $4$（[Principles of Diffusion Models](https://arxiv.org/abs/2510.21890) §5.3、§7.5）。

从[第 3 章的动能分解](/notes/diffusion-theory/03-ode-and-density/#thm-gradient-min-energy)看，这个反例的问题在于速度场不是梯度场。$d=2$、旋转 $90^\circ$ 时，[速度场](#eq-rotation-velocity)在 $t=\tfrac12$ 处的 Jacobian 为
$$
(\boldsymbol A-\boldsymbol I_2)\bigl(\tfrac12\boldsymbol I_2+\tfrac12\boldsymbol A\bigr)^{-1}
=\begin{pmatrix}0&-2\\2&0\end{pmatrix},
$$
是反对称矩阵：此刻的运动全部属于不改变密度的那一部分。梯度场的 Jacobian 是 Hessian，必然对称，所以这里没有梯度部分。而 OT 的速度场必须是梯度场：否则把它换成自己的梯度部分，密度路径与端点不变，动能却严格变小，与[动能不小于端点代价](#sec-6)、OT 取等号矛盾。

<a id="sec-ot-straight-not-optimal"></a>

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：直线是 OT 的必要条件，不是充分条件</div>

reflow 的不动点只保证轨迹不交叉、是匀速直线，从而一步 Euler 精确；不保证传输代价最小。diffusion 的 probability flow ODE 给出的噪声到数据映射一般也不是 OT 映射。少步生成需要的是轨迹直，不是配对最优。

</div>

<a id="fig-principles-7-6"></a>



![同一批噪声与同一批终点之间，probability flow ODE 给出的配对（左）与二次代价的最优配对（右）。两者很接近，但红色的点配对不同，重新配对后总代价略有下降，所以 ODE 的映射不是 OT 映射。取 250 个样本，图中画出 90 个；参照原图重绘。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/redraw/pfode_vs_ot.png)

那么 OT 配对还多了什么结构？二次代价下有经典的 Brenier 定理：若 $P_0$ 有密度，OT 配对唯一，且由某个凸函数 $\varphi$ 的梯度给出，$\boldsymbol x=\nabla\varphi(\boldsymbol e)$。线性映射 $\boldsymbol e\mapsto\boldsymbol A\boldsymbol e$ 若是某个函数的梯度，它的 Jacobian $\boldsymbol A$ 就是该函数的 Hessian，必须对称；凸性还要求半正定。旋转 $\boldsymbol A\ne\boldsymbol I_d$ 不对称，所以不是 OT。[§2.1](#eq-27) 的 $\boldsymbol x=\boldsymbol m+\sigma\boldsymbol e$ 是 $\varphi(\boldsymbol e)=\boldsymbol m^\top\boldsymbol e+\frac\sigma2\|\boldsymbol e\|^2$ 的梯度，符合。

这也给出修正 reflow 的办法。[Liu (2022)](https://arxiv.org/abs/2209.14577) 把速度场限制为梯度场 $\boldsymbol v_t=\nabla_{\boldsymbol z}\phi_t$，在这个函数类里做同样的回归与 reflow。旋转那样带涡旋的速度场被排除，在一定正则条件下，reflow 的不动点就是二次 OT 配对。代价是网络输出标量势 $\phi_t$，速度要对它求梯度。

<a id="sec-10"></a>

<a id="sec-ch8-open-problems"></a>

## 4. 留给下一章的问题

本章把配对当作设计对象：配对越相关，标签方差越小，轨迹越直；OT 配对在端点代价意义下最优，minibatch Sinkhorn 是训练时的近似，但收益随维数衰减；reflow 用旧 ODE 的起终点重新配对，不增加凸代价，代价是继承教师的误差；它的不动点只保证轨迹直，要再加上梯度结构才是 OT。无论 OT-CFM 还是 reflow，有两件事没变：

1. <strong>网络输出的仍是瞬时速度。</strong> $\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)$ 只描述一个时刻的运动，生成时仍要用 ODE 求解器一步步推进。
2. <strong>少步误差仍然存在。</strong> 高维中轨迹不会完全变直，有限容量的网络在一两步积分下仍有截断误差；多轮 reflow 又会累积拟合误差。

<a id="sec-11"></a>

[第 9 章](/notes/diffusion-theory/08-finite-step-generation/)改变网络输出的定义本身：直接学习一段时间区间上的平均速度，或轨迹的终点映射。
