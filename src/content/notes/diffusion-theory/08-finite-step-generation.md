---
book: "diffusion-theory"
order: 9
title: "第9章：怎样把多步生成压缩成少步"
group: "chapter"
prevSlug: "07-coupling-ot-reflow"
prevTitle: "第8章：怎样选择更容易学习和采样的路径"
nextSlug: "09-stochastic-bridges"
nextTitle: "第10章：统一视角与延伸：stochastic interpolants 与 Schrödinger Bridge"
---

[上一章末尾](/notes/diffusion-theory/07-coupling-ot-reflow/#sec-ch8-open-problems)留下两个问题：网络输出的仍是瞬时速度，生成要靠求解器一步步推进；配对再好，高维轨迹也不会完全变直，少步积分仍有误差。本章不再改路径，而是改网络单次调用预测的对象。

<a id="sec-distillation-role"></a>

把瞬时速度模型的步数直接减到 1，得到的只是步长为 1 的 Euler 近似。要一步走得准，网络输出本身必须代表一段有限区间上的运动。下表列出三种预测对象：

| 网络预测的对象 | 回答什么 | 怎样获得训练监督 |
|---|---|---|
| 瞬时速度 | 此刻往哪走、每单位时间走多远 | 条件路径的时间导数 |
| 区间平均速度 | 一段运动的总位移除以时长 | 教师区间映射或相应微分条件 |
| 终点映射 | 沿教师运动继续走，最终到哪里 | 教师终点或沿轨迹的一致性 |

三者都是同一个对象的切片。沿用[第 3 章的区间流映射](/notes/diffusion-theory/03-ode-and-density/#sec-flow-interval-map)：确定性生成 ODE $\frac{d\boldsymbol z_t}{dt}=\boldsymbol v_t(\boldsymbol z_t)$ 在 $[0,1]$ 上有唯一光滑的流映射 $\boldsymbol\phi_t$，从 $t$ 到 $s$ 的区间映射为 $\boldsymbol\phi_{s\leftarrow t}=\boldsymbol\phi_s\circ\boldsymbol\phi_t^{-1}$。

<div class="note-env note-env-objective">
<div class="note-env-title">目标：学习区间映射</div>

网络 $\boldsymbol\phi^{\boldsymbol\theta}_{s\leftarrow t}:\mathbb R^d\to\mathbb R^d$，$0\le t\le s\le1$，拟合教师 ODE 的区间映射：

<a id="eq-flow-map-objective"></a>

$$
L(\boldsymbol\theta)=\mathbb E_{(t,s)\sim\rho,\,\boldsymbol z_t\sim p_t}\bigl\|\boldsymbol\phi^{\boldsymbol\theta}_{s\leftarrow t}(\boldsymbol z_t)-\boldsymbol\phi_{s\leftarrow t}(\boldsymbol z_t)\bigr\|^2 .
$$
$s\to t$ 时它退化为瞬时速度（FM），$s=1$ 时是终点映射（一步生成）。

<strong>难点。</strong> 目标 $\boldsymbol\phi_{s\leftarrow t}(\boldsymbol z_t)$ 要积分教师 ODE，每个样本都要几十次教师调用；没有教师时连这个目标都没有。§2 用教师的少步积分构造目标；§3 的 consistency 用"终点沿轨迹不变"把积分换成局部条件；§4 推广到任意区间；§5 放弃逐点目标，直接匹配分布；§6 讨论 guidance 与误差累积。

</div>

<a id="sec-1"></a>

## 1. 瞬时速度、终点映射与去噪均值

### 1.1. 终点映射满足的方程

把任意 $(\boldsymbol z,t)$ 沿 ODE 送到 $t=1$ 的函数称为终点映射 $\boldsymbol C:\mathbb R^d\times[0,1]\to\mathbb R^d$。同一条轨迹 $\boldsymbol z_t=\boldsymbol\phi_t(\boldsymbol z_0)$ 上，它的值不随 $t$ 变：

<a id="eq-1"></a>

<a id="eq-2"></a>

<a id="eq-3"></a>

<a id="eq-4"></a>

$$
\boldsymbol C(\boldsymbol z,t):=\boldsymbol\phi_{1\leftarrow t}(\boldsymbol z),\qquad
\boldsymbol C(\boldsymbol z_t,t)=\boldsymbol\phi_1\bigl(\boldsymbol\phi_t^{-1}(\boldsymbol\phi_t(\boldsymbol z_0))\bigr)=\boldsymbol\phi_1(\boldsymbol z_0).
$$
<div class="note-env note-env-theorem">
<div class="note-env-title">定理：终点映射的输运方程</div>

<strong>定理。</strong> 终点映射满足

<a id="eq-6"></a>

$$
\boxed{\partial_t\boldsymbol C(\boldsymbol z,t)
 +\boldsymbol J_{\boldsymbol z}\boldsymbol C(\boldsymbol z,t)\,\boldsymbol v_t(\boldsymbol z)=\boldsymbol0,\qquad
\boldsymbol C(\boldsymbol z,1)=\boldsymbol z,}
$$
其中 $\boldsymbol J_{\boldsymbol z}\boldsymbol C\in\mathbb R^{d\times d}$ 是对状态的 Jacobian。反过来，满足这组方程的光滑函数就是终点映射。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 对 $\boldsymbol C(\boldsymbol z_t,t)=\boldsymbol\phi_1(\boldsymbol z_0)$ 关于 $t$ 求全导数：

<a id="eq-5"></a>

$$
0=\frac{d}{dt}\boldsymbol C(\boldsymbol z_t,t)
=\partial_t\boldsymbol C(\boldsymbol z_t,t)+\boldsymbol J_{\boldsymbol z}\boldsymbol C(\boldsymbol z_t,t)\,\boldsymbol v_t(\boldsymbol z_t).
$$
任意 $\boldsymbol z$ 都是某条轨迹在时刻 $t$ 的位置，所以方程对所有 $(\boldsymbol z,t)$ 成立。边界条件来自 $\boldsymbol\phi_{1\leftarrow1}=\mathrm{id}$。反过来，方程说明 $\boldsymbol C$ 沿每条轨迹为常数，在 $t=1$ 处取值 $\boldsymbol z_1$，所以它在轨迹上处处等于该轨迹的终点。

</div>

边界条件不可少：常值函数 $\boldsymbol C\equiv\boldsymbol c$ 也满足齐次方程。[Consistency Models](https://arxiv.org/abs/2303.01469v1) 就是把这组条件施加在网络上，训练目标见 [§3](#sec-6)。

<a id="fig-consistency-2"></a>



![同一条 probability flow ODE 轨迹上，任意时刻的状态 $(\boldsymbol z_{t_k},t_k)$ 都被终点映射 $\boldsymbol C_{\boldsymbol\theta}$ 送到同一个终点。 [ref](https://arxiv.org/pdf/2303.01469v1)](/notes-assets/diff_theory/figures/redraw/consistency_map.png)

<a id="sec-2"></a>

### 1.2. 终点映射不是去噪均值

两者都"从 $\boldsymbol z$ 预测数据"，容易混淆。回到独立配对下从 $\mathcal N(\boldsymbol0,\boldsymbol I_d)$ 到 $\mathcal N(\boldsymbol m,\sigma^2\boldsymbol I_d)$ 的[单 Gaussian 精确轨迹](/notes/diffusion-theory/03-ode-and-density/#sec-3)：

<a id="eq-7"></a>

$$
\boldsymbol{y}_t=t\boldsymbol{m}+\sqrt{V_t}\boldsymbol{y}_0,\qquad \boldsymbol{y}_1=\boldsymbol{m}+\sigma \boldsymbol{y}_0,\qquad V_t=(1-t)^2+t^2\sigma^2.
$$
由 $\boldsymbol y_t=\boldsymbol z$ 反解初值：

<a id="eq-8"></a>

$$
\boldsymbol{y}_0=\frac{\boldsymbol{z}-t\boldsymbol{m}}{\sqrt{V_t}},
$$
代入 $\boldsymbol y_1$ 得终点映射：

<a id="eq-9"></a>

$$
\boxed{\boldsymbol{C}(\boldsymbol{z},t)=\boldsymbol{m}+\frac{\sigma}{\sqrt{V_t}}(\boldsymbol{z}-t\boldsymbol{m}).}
$$
而[独立 Gaussian 路径的后验均值](/notes/diffusion-theory/04-learning-the-flow/#sec-independent-gaussian-score)（$x$-pred 的最优输出）是

<a id="eq-10"></a>

$$
\boldsymbol{D}_t(\boldsymbol{z})=\mathbb E_{\boldsymbol e\sim p_0,\,\boldsymbol x\sim p_1}[\boldsymbol{x}\mid \boldsymbol{z}_t=\boldsymbol{z}]
=\boldsymbol{m}+\frac{t\sigma^2}{V_t}(\boldsymbol{z}-t\boldsymbol{m}).
$$
两者在 $t=1$ 处都等于 $\boldsymbol z$，在 $t=0$ 处截然不同：

<a id="eq-11"></a>

$$
\boldsymbol{C}(\boldsymbol{z},0)=\boldsymbol{m}+\sigma \boldsymbol{z},\qquad \boldsymbol{D}_0(\boldsymbol{z})=\boldsymbol{m}.
$$
输入噪声 $\boldsymbol z\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$ 时，$\boldsymbol C(\boldsymbol z,0)$ 一步给出服从 $\mathcal N(\boldsymbol m,\sigma^2\boldsymbol I_d)$ 的样本，$\boldsymbol D_0$ 把所有噪声塌到均值。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：终点映射不是去噪均值</div>

终点映射沿确定的 ODE 轨迹走到终点；去噪均值对所有可能经过 $\boldsymbol z$ 的数据端点取平均。本章用 $\boldsymbol C$ 表示前者，$\boldsymbol D_t$ 表示后者。

</div>

<a id="sec-3"></a>

## 2. 用教师轨迹构造目标

<a id="fig-principles-11-1"></a>



![学习区间映射的方法时间线：KD、PD、CM、CTM、sCM 与 MeanFlow。蓝色学习到终点的映射，橙色学习任意两时刻之间的映射。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/redraw/method_timeline.png)

### 2.1. 直接监督终点

最直接的做法是知识蒸馏：固定一个训练好的确定性教师 ODE，从噪声 $\boldsymbol e\sim p_0$ 积分得到教师终点 $\boldsymbol T(\boldsymbol e)=\boldsymbol\phi_{1\leftarrow0}(\boldsymbol e)$，让一步学生 $\boldsymbol G_{\boldsymbol\theta}:\mathbb R^d\to\mathbb R^d$ 回归它：

<a id="eq-12"></a>

$$
\mathcal L(\boldsymbol{\theta})=\mathbb E_{\boldsymbol e\sim p_0}\|\boldsymbol{G}_{\boldsymbol{\theta}}(\boldsymbol{e})-\boldsymbol{T}(\boldsymbol{e})\|^2.
$$
给定 $\boldsymbol e$ 时标签唯一，最优解就是教师映射：

<a id="eq-13"></a>

$$
\boldsymbol{G}^\star(\boldsymbol{e})=\boldsymbol{T}(\boldsymbol{e}).
$$
为什么非要教师？若直接把噪声与独立抽取的数据配对，

<a id="eq-14"></a>

$$
\mathbb E_{\boldsymbol e\sim p_0,\,\boldsymbol x\sim p_1}\|\boldsymbol{G}_{\boldsymbol{\theta}}(\boldsymbol{e})-\boldsymbol{x}\|^2,
$$
最优解是 $\boldsymbol x$ 对 $\boldsymbol e$ 的条件均值。两者独立，它退化为常数：

<a id="eq-15"></a>

$$
\boldsymbol{G}^\star(\boldsymbol{e})=\mathbb E_{\boldsymbol x\sim p_1}[\boldsymbol{x}].
$$
教师的作用是给每个噪声指派唯一的目标，消除标签的条件方差，与[第 8 章](/notes/diffusion-theory/07-coupling-ot-reflow/#sec-reflow-role)的 reflow 是同一个道理。若教师是 SDE 采样器，就要把沿途注入的噪声一并固定，或改用 §5 的分布匹配目标。代价是每个训练样本都要完整积分一次教师 ODE。

<a id="sec-4"></a>

### 2.2. 把一段位移写成区间平均速度

终点蒸馏只学 $t=0$ 到 $t=1$ 一段。要支持任意步数，就学任意子区间 $[t,t+h]$ 上的映射。从 $(\boldsymbol z,t)$ 出发的轨迹 $\boldsymbol z_s=\boldsymbol\phi_{s\leftarrow t}(\boldsymbol z)$ 在时长 $h$ 内的位移为

<a id="eq-16"></a>

$$
\boldsymbol{\phi}_{t+h\leftarrow t}(\boldsymbol{z})-\boldsymbol{z}=\int_t^{t+h}\boldsymbol{v}_s(\boldsymbol{z}_s)ds.
$$
在 $\mathcal D=\{(\boldsymbol z,t,h):\boldsymbol z\in\mathbb R^d,\ 0\le t<t+h\le1\}$ 上定义区间平均速度 $\bar{\boldsymbol v}:\mathcal D\to\mathbb R^d$，简记 $\bar{\boldsymbol v}_h(\boldsymbol z,t)$：

<a id="eq-17"></a>

$$
\bar{\boldsymbol{v}}_h(\boldsymbol{z},t)=\frac{\boldsymbol{\phi}_{t+h\leftarrow t}(\boldsymbol{z})-\boldsymbol{z}}{h}
=\frac1h\int_t^{t+h}\boldsymbol{v}_s(\boldsymbol{z}_s)ds.
$$
于是 $\boldsymbol z+h\bar{\boldsymbol v}_h(\boldsymbol z,t)$ 精确等于 $\boldsymbol\phi_{t+h\leftarrow t}(\boldsymbol z)$，而 $\boldsymbol z+h\boldsymbol v_t(\boldsymbol z)$ 只是 Euler 近似。两者差多少？用[第 6 章](/notes/diffusion-theory/06-sampling-and-error/#eq-5)流映射的二阶展开：

<a id="eq-18"></a>

$$
\boldsymbol{\phi}_{t+h\leftarrow t}(\boldsymbol{z})=\boldsymbol{z}+h\boldsymbol{v}_t(\boldsymbol{z})+\frac{h^2}{2}\boldsymbol{A}(\boldsymbol{z},t)+O(h^3),\qquad \boldsymbol{A}=\partial_t\boldsymbol{v}+\boldsymbol{J}_{\boldsymbol{v}}\boldsymbol{v},
$$
得到

<a id="eq-19"></a>

$$
\boxed{\bar{\boldsymbol{v}}_h(\boldsymbol{z},t)=\boldsymbol{v}_t(\boldsymbol{z})+\frac h2\boldsymbol{A}(\boldsymbol{z},t)+O(h^2).}
$$
只要轨迹有加速度 $\boldsymbol A\ne\boldsymbol0$，平均速度就依赖于 $h$，网络必须把 $h$ 当作输入。

<a id="sec-5"></a>

### 2.3. 把教师两步压缩为学生一步

区间映射仍要靠教师求解器近似。[Progressive Distillation](https://arxiv.org/abs/2202.00512v1) 每轮把步数减半：教师走两步步长 $h$，学生用一步步长 $2h$ 复现。以 Euler 教师为例，从 $(\boldsymbol z,t)$ 出发：

<a id="eq-20"></a>

$$
\boldsymbol k_1=\boldsymbol{v}_t(\boldsymbol{z}),\qquad \hat{\boldsymbol z}_{t+h}=\boldsymbol{z}+h\boldsymbol k_1,
$$
<a id="eq-21"></a>

$$
\boldsymbol k_2=\boldsymbol{v}_{t+h}(\hat{\boldsymbol z}_{t+h}),\qquad \hat{\boldsymbol z}_{t+2h}=\boldsymbol{z}+h(\boldsymbol k_1+\boldsymbol k_2).
$$
学生一步走 $\boldsymbol z+2h\bar{\boldsymbol v}_{\boldsymbol\theta}(\boldsymbol z,t,2h)$。要落在 $\hat{\boldsymbol z}_{t+2h}$，它的标签是两步速度的平均：

<a id="eq-22"></a>

$$
\bar{\boldsymbol v}^{\mathrm{tea}}(\boldsymbol{z},t,2h)=\frac{\hat{\boldsymbol z}_{t+2h}-\boldsymbol{z}}{2h}=\frac{\boldsymbol k_1+\boldsymbol k_2}{2}.
$$
这个标签离精确的 $\bar{\boldsymbol v}_{2h}$ 有多远？把 $\boldsymbol k_2$ 在 $(\boldsymbol z,t)$ 处展开：

<a id="eq-23"></a>

$$
\boldsymbol k_2
=\boldsymbol k_1+h\partial_t\boldsymbol{v}_t(\boldsymbol{z})+h\boldsymbol{J}_{\boldsymbol{v}}\boldsymbol k_1+O(h^2) =\boldsymbol k_1+h\boldsymbol{A}(\boldsymbol{z},t)+O(h^2),
$$
所以

<a id="eq-24"></a>

$$
\bar{\boldsymbol v}^{\mathrm{tea}}=\boldsymbol k_1+\frac h2\boldsymbol{A}+O(h^2).
$$
而由[式 (#eq-19)](#eq-19)，精确值为

<a id="eq-25"></a>

$$
\bar{\boldsymbol{v}}_{2h}=\boldsymbol k_1+h\boldsymbol{A}+O(h^2).
$$
Euler 教师的曲率修正只有精确值的一半；换成二阶的 Heun 教师才能对上 $h\boldsymbol A$。学生最多学到教师，教师自身的截断误差会原样传下去。

还有一处权重需要注意。记 $H=2h$，在位置上算误差与在平均速度上算误差相差因子 $H^2$：

<a id="eq-26"></a>

$$
\|\boldsymbol{z}+H\bar{\boldsymbol v}_{\boldsymbol{\theta}}-\hat{\boldsymbol z}_{t+H}\|^2
=H^2\left\|\bar{\boldsymbol v}_{\boldsymbol{\theta}}-\frac{\hat{\boldsymbol z}_{t+H}-\boldsymbol{z}}{H}\right\|^2,
$$
与[第 4 章预测参数化之间的时间权重换算](/notes/diffusion-theory/04-learning-the-flow/#sec-loss-weights)是同一结构。完整代码与原论文的实验图见[选读附录](/notes/diffusion-theory/appendix-method-recipes/#legacy-08-code-progressive)。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：教师的作用是给每个噪声指定唯一的目标</div>

噪声与数据独立配对时，回归只能学到平均图；教师 ODE 把每个噪声对应到唯一的终点，标签不再有条件方差。学任意区间时，区间平均速度随步长 $h$ 变化，必须作为网络输入；学生最多学到教师，教师求解器的截断误差会原样传下去。

</div>

<a id="sec-6"></a>

## 3. Consistency：用"终点不变"代替积分

§2 的目标都要积分教师。[§1.1 的定理](#eq-6)提供了另一条路：不去算终点在哪里，只要求同一条轨迹上的状态给出相同的终点。

### 3.1. 相邻一致性与网络参数化

取同一条轨迹上相邻的两个状态 $\boldsymbol z$ 与 $\boldsymbol z_h=\boldsymbol\phi_{t+h\leftarrow t}(\boldsymbol z)$，要求网络 $\boldsymbol C_{\boldsymbol\theta}$ 在两处输出相同。由

<a id="eq-27"></a>

$$
\boldsymbol{z}_h=\boldsymbol{z}+h\boldsymbol{v}_t(\boldsymbol{z})+O(h^2),
$$
两处输出之差是输运方程的残差乘以 $h$：

<a id="eq-28"></a>

$$
\boldsymbol{C}_{\boldsymbol{\theta}}(\boldsymbol{z}_h,t+h)-\boldsymbol{C}_{\boldsymbol{\theta}}(\boldsymbol{z},t)
=h\boldsymbol R_{\boldsymbol{\theta}}(\boldsymbol{z},t)+O(h^2),\qquad
\boldsymbol{R}_{\boldsymbol{\theta}}=\partial_t\boldsymbol{C}_{\boldsymbol{\theta}}+\boldsymbol{J}_{\boldsymbol{z}}\boldsymbol{C}_{\boldsymbol{\theta}}\boldsymbol{v}_t .
$$
平方后

<a id="eq-29"></a>

$$
\|h\boldsymbol R_{\boldsymbol{\theta}}+O(h^2)\|^2
=h^2\|\boldsymbol{R}_{\boldsymbol{\theta}}\|^2+O(h^3).
$$
所以相邻一致性损失是输运方程残差的离散版本，自带 $h^2$ 因子。实际训练在 $\boldsymbol C_{\boldsymbol\theta}(\boldsymbol z_h,t+h)$ 一侧加 stop-gradient 或用 EMA 参数，梯度因此与直接对 $\|\boldsymbol R_{\boldsymbol\theta}\|^2$ 求导不同。

残差为零还不够，边界条件 $\boldsymbol C_{\boldsymbol\theta}(\boldsymbol z,1)=\boldsymbol z$ 要排除常值解。用 skip connection 让网络结构自动满足它。网络输出 $\boldsymbol F_{\boldsymbol\theta}:\mathbb R^d\times[0,1]\to\mathbb R^d$（在 $t=1$ 处连续有界），令

<a id="eq-30"></a>

$$
\boldsymbol{C}_{\boldsymbol{\theta}}(\boldsymbol{z},t)=\boldsymbol{z}+(1-t)\boldsymbol{F}_{\boldsymbol{\theta}}(\boldsymbol{z},t).
$$
$t=1$ 时系数为零，边界条件自动成立。$\boldsymbol C_{\boldsymbol\theta}$ 精确时，

<a id="eq-31"></a>

$$
\boldsymbol{F}^\star(\boldsymbol{z},t)=\frac{\boldsymbol{\phi}_{1\leftarrow t}(\boldsymbol{z})-\boldsymbol{z}}{1-t}=\bar{\boldsymbol v}_{1-t}(\boldsymbol z,t),
$$
即 $\boldsymbol F^\star$ 是到终点的剩余区间平均速度；$t\to1^-$ 时它趋于瞬时速度 $\boldsymbol v_1(\boldsymbol z)$。

<a id="sec-ct-vs-cd"></a>

### 3.2. 有教师与无教师：consistency distillation 与 consistency training

相邻一致性要求 $(\boldsymbol z_t,\boldsymbol z_{t+h})$ 在同一条 ODE 轨迹上，以 $\operatorname{sg}[\boldsymbol C_{\boldsymbol\theta}(\boldsymbol z_{t+h},t+h)]$ 为 $\boldsymbol C_{\boldsymbol\theta}(\boldsymbol z_t,t)$ 的目标。这对状态从哪里来，决定了两种训练方式：
$$
\text{CD：}\ \boldsymbol z_{t+h}=\boldsymbol z_t+h\,\boldsymbol v_{\mathrm{ref}}(\boldsymbol z_t,t),\qquad
\text{CT：}\ \boldsymbol z_t=(1-t)\boldsymbol e+t\boldsymbol x,\ \ \boldsymbol z_{t+h}=\boldsymbol z_t+h(\boldsymbol x-\boldsymbol e).
$$
CD（distillation）用预训练教师的速度走一小步。CT（training）不要教师，直接用同一对端点在 $t+h$ 处的插值，相当于把边缘速度 $\boldsymbol v_t(\boldsymbol z_t)=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol u\mid\boldsymbol z_t]$ 换成条件速度 $\boldsymbol u=\boldsymbol x-\boldsymbol e$。这与[第 4 章 CFM](/notes/diffusion-theory/04-learning-the-flow/#sec-cfm-gradient) 的替换相同，结果却不同：CFM 的损失对标签是二次的，替换后期望梯度不变；一致性目标对 $\boldsymbol u$ 是非线性的。展开目标：

<a id="eq-ct-bias"></a>

$$
\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\bigl[\boldsymbol C(\boldsymbol z_t+h\boldsymbol u)\mid\boldsymbol z_t\bigr]
=\boldsymbol C(\boldsymbol z_t+h\boldsymbol v_t)
+\frac{h^2}{2}\,\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\bigl[(\boldsymbol u-\boldsymbol v_t)^\top\nabla^2\boldsymbol C\,(\boldsymbol u-\boldsymbol v_t)\mid\boldsymbol z_t\bigr]+O(h^3),
$$
一阶项因 $\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol u-\boldsymbol v_t\mid\boldsymbol z_t]=\boldsymbol0$ 消失，$\nabla^2\boldsymbol C$ 逐分量作用。有效信号是 $O(h)$ 的状态差，偏差是 $O(h^2)$，且正比于标签的条件方差，所以相对偏差为 $O(h)$。<span style="color: #B52B2B;">CT 省掉教师的代价，是一个随步长线性增长的偏差。</span>步长大时训练快但有偏，步长小时无偏但信号弱、方差大，所以 CT 需要步长课程，训练中逐步加密时间网格。连续时间版本令 $h\to0$，偏差消失，但要处理下一节的 JVP 与数值稳定性。

<a id="fig-principles-11-4"></a>



![consistency distillation（CD）与 consistency training（CT）的关系：步长趋于零时各自收敛到连续时间目标，教师精确时两者的连续时间目标一致。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/redraw/cd_ct_relations.png)

<a id="sec-continuous-consistency"></a>

### 3.3. 连续时间 consistency 的训练目标

$h\to0$ 时，目标就是输运方程本身。怎样把一个偏微分方程变成能回归的目标？[sCM](https://arxiv.org/abs/2410.11081v2) §3–4 系统讨论了连续时间一致性模型的参数化与稳定性；这里采用有公开代码的 [FACM](https://arxiv.org/abs/2507.03738v2) §3.3 配方：同一个网络同时学瞬时速度与剩余区间平均速度，用 JVP 构造 stop-gradient 目标（离散步与 EMA 教师的早期实现见[选读附录](/notes/diffusion-theory/appendix-method-recipes/#legacy-08-code-distillation)）。

设冻结的 FM 教师给出瞬时速度 $\boldsymbol v_{\mathrm{ref}}(\boldsymbol z,t)$。每次迭代抽 $\boldsymbol x\sim p_1$、$\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$、$t\sim\rho$，令 $\boldsymbol z=(1-t)\boldsymbol e+t\boldsymbol x$。插值只用来选查询位置；求导要沿的是在时刻 $t$ 经过 $\boldsymbol z$ 的教师轨迹：

<a id="eq-cm-query-vs-trajectory"></a>

$$
\frac{d\boldsymbol y_s^{\mathrm{ref}}}{ds}
=\boldsymbol v_{\mathrm{ref}}(\boldsymbol y_s^{\mathrm{ref}},s),\qquad
\boldsymbol y_t^{\mathrm{ref}}=\boldsymbol z.
$$
把 $\boldsymbol C_{\boldsymbol\theta}=\boldsymbol z+(1-s)\boldsymbol F_{\boldsymbol\theta}$ 沿这条轨迹对 $s$ 求全导数，在 $s=t$ 处求值：

<a id="eq-cm-average-identity"></a>

$$
\begin{gathered}
\begin{aligned}
\left.\frac{d}{ds}\boldsymbol C_{\boldsymbol\theta}(\boldsymbol y_s^{\mathrm{ref}},s)\right|_{s=t}
&=-\boldsymbol F_{\boldsymbol\theta}+(1-t)\partial_t\boldsymbol F_{\boldsymbol\theta}
+\left[\boldsymbol I_d+(1-t)\boldsymbol J_{\boldsymbol z}\boldsymbol F_{\boldsymbol\theta}\right]\boldsymbol v_{\mathrm{ref}}\\
&=\boldsymbol v_{\mathrm{ref}}-\boldsymbol F_{\boldsymbol\theta}
+(1-t)D_{\mathrm{ref}}\boldsymbol F_{\boldsymbol\theta},
\end{aligned}\\
D_{\mathrm{ref}}\boldsymbol F_{\boldsymbol\theta}
:=\partial_t\boldsymbol F_{\boldsymbol\theta}
+\boldsymbol J_{\boldsymbol z}\boldsymbol F_{\boldsymbol\theta}\boldsymbol v_{\mathrm{ref}} .
\end{gathered}
$$
所有函数都在 $(\boldsymbol z,t)$ 处求值。全导数为零等价于不动点方程
$$
\boldsymbol F_{\boldsymbol\theta}=\boldsymbol v_{\mathrm{ref}}+(1-t)D_{\mathrm{ref}}\boldsymbol F_{\boldsymbol\theta}.
$$
$D_{\mathrm{ref}}\boldsymbol F_{\boldsymbol\theta}$ 是 $\boldsymbol F_{\boldsymbol\theta}$ 沿切向量 $(\boldsymbol v_{\mathrm{ref}},1)$ 的方向导数，前向自动微分的 Jacobian–vector product（JVP）一次算出，不需要构造 $d\times d$ 的 Jacobian：

<a id="eq-cm-jvp"></a>

$$
D_{\mathrm{ref}}\boldsymbol F_{\boldsymbol\theta}
=\operatorname{JVP}_{(\boldsymbol z,t)}
\left[\boldsymbol F_{\boldsymbol\theta};(\boldsymbol v_{\mathrm{ref}},1)\right].
$$
JVP 只对输入 $(\boldsymbol z,t)$ 求导，不对参数求导。为避免二阶参数导数，FACM 用 $\operatorname{sg}[\cdot]$ 冻结整个目标，并加上逐坐标截断与松弛系数 $\alpha(t)$：

<a id="eq-facm-target"></a>

$$
\begin{gathered}
\boldsymbol g=\operatorname{sg}\!\left[
\boldsymbol F_{\boldsymbol\theta}(\boldsymbol z,t)
-\boldsymbol v_{\mathrm{ref}}(\boldsymbol z,t)
-(1-t)D_{\mathrm{ref}}\boldsymbol F_{\boldsymbol\theta}(\boldsymbol z,t)\right],\qquad
\alpha(t)=1-t^m,\ m>0,\\
\boldsymbol F^{\mathrm{tgt}}=\operatorname{sg}\!\left[\boldsymbol F_{\boldsymbol\theta}(\boldsymbol z,t)\right]
-\alpha(t)\operatorname{clip}(\boldsymbol g,-1,1).
\end{gathered}
$$
不触发截断时，$\boldsymbol F^{\mathrm{tgt}}=(1-\alpha)\operatorname{sg}[\boldsymbol F_{\boldsymbol\theta}]+\alpha\operatorname{sg}[\boldsymbol v_{\mathrm{ref}}+(1-t)D_{\mathrm{ref}}\boldsymbol F_{\boldsymbol\theta}]$，是当前预测与不动点右端的凸组合；$\alpha$ 越小，目标越接近当前预测，每步改动越保守。目标每次更新都按新的网络输出重算。

只用这个自指目标训练，初期的导数估计误差会在迭代中放大。FACM 让同一个网络再接受一个显式的瞬时速度监督：把时间输入从 $[0,1]$ 扩展到 $[0,2]$，CM 分支用 $t$，FM 分支用 $2-t$：

<a id="eq-facm-task-conditions"></a>

$$
\boldsymbol F^{\mathrm{CM}}_{\boldsymbol\theta}(\boldsymbol z,t)
:=\boldsymbol F_{\boldsymbol\theta}(\boldsymbol z,t),\qquad
\boldsymbol F^{\mathrm{FM}}_{\boldsymbol\theta}(\boldsymbol z,t)
:=\boldsymbol F_{\boldsymbol\theta}(\boldsymbol z,2-t),\qquad
\boldsymbol C_{\boldsymbol\theta}(\boldsymbol z,t)
=\boldsymbol z+(1-t)\boldsymbol F^{\mathrm{CM}}_{\boldsymbol\theta}(\boldsymbol z,t).
$$
两段时间输入只在 $t=1$ 处相接，此时剩余平均速度恰好等于瞬时速度 $\boldsymbol v_1$，两个分支在接缝处一致。FM 分支直接拟合 $\boldsymbol v_{\mathrm{ref}}$，为共享主干提供稳定的监督。

<a id="fig-facm-2"></a>



![FACM 用不同时间输入区分瞬时速度与终点平均速度；左侧为本节采用的扩展时间方案，右侧为额外时间条件方案。 [ref](https://arxiv.org/pdf/2507.03738v2)](/notes-assets/diff_theory/figures/papers/facm-fig2.png)

按[作者公开实现](https://github.com/ali-vilab/FACM/blob/8d80d4c65101f814095984a91329ce4aa37be79b/losses.py)，记坐标平均的平方误差 $\ell_{\mathrm{CM}}=\frac1d\|\boldsymbol F^{\mathrm{CM}}_{\boldsymbol\theta}(\boldsymbol z,t)-\boldsymbol F^{\mathrm{tgt}}\|^2$，平滑常数 $\delta_{\mathrm{CM}}=10^{-3}$，余弦分母保护常数 $\delta_{\cos}>0$，时间权重 $\beta_{\mathrm{CM}}(t)=\cos(\pi t/2)$。总损失为

<a id="eq-facm-loss"></a>

$$
\begin{gathered}
\mathcal L_{\mathrm{CM}}=
\mathbb E_{t\sim\rho,\,\boldsymbol x\sim p_1,\,\boldsymbol e\sim p_0}
\left[\beta_{\mathrm{CM}}(t)
\frac{\ell_{\mathrm{CM}}}{\operatorname{sg}[(\ell_{\mathrm{CM}}+\delta_{\mathrm{CM}})^{1/2}]}\right],\\
\mathcal L_{\mathrm{FM}}=
\mathbb E_{t\sim\rho,\,\boldsymbol x\sim p_1,\,\boldsymbol e\sim p_0}
\left[\frac1d\left\|\boldsymbol F^{\mathrm{FM}}_{\boldsymbol\theta}-\boldsymbol v_{\mathrm{ref}}\right\|^2
+1-\frac{\langle\boldsymbol F^{\mathrm{FM}}_{\boldsymbol\theta},\boldsymbol v_{\mathrm{ref}}\rangle}
{\max(\|\boldsymbol F^{\mathrm{FM}}_{\boldsymbol\theta}\|,\delta_{\cos})
\max(\|\boldsymbol v_{\mathrm{ref}}\|,\delta_{\cos})}\right],\\
\mathcal L=\mathcal L_{\mathrm{CM}}+\mathcal L_{\mathrm{FM}}.
\end{gathered}
$$
$\mathcal L_{\mathrm{CM}}$ 的分母被 stop-gradient，作用是抑制异常大的梯度（原文称 norm-L2 权重）；$\mathcal L_{\mathrm{FM}}$ 同时约束大小与方向。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：连续时间 consistency 把积分换成一次 JVP</div>

教师只提供局部瞬时速度 $\boldsymbol v_{\mathrm{ref}}$，JVP 给出学生沿教师轨迹的方向导数，两者合成 stop-gradient 目标。整个训练不需要积分教师 ODE；推理时只调用 CM 分支。

</div>

### 3.4. 一步生成与重新加噪的少步生成

一步生成直接输出 $\boldsymbol C_{\boldsymbol\theta}(\boldsymbol e,0)=\boldsymbol e+\boldsymbol F^{\mathrm{CM}}_{\boldsymbol\theta}(\boldsymbol e,0)$。想用多步改善质量，就在时刻 $t$ 预测终点，再加噪回到下一时刻 $s\in(t,1)$，再预测一次：

<a id="eq-facm-sampling"></a>

$$
\hat{\boldsymbol x}=\boldsymbol C_{\boldsymbol\theta}(\boldsymbol z_t,t),\qquad
\boldsymbol z_s=s\hat{\boldsymbol x}+(1-s)\boldsymbol\xi,
\quad\boldsymbol\xi\sim\mathcal N(\boldsymbol0,\boldsymbol I_d),\qquad \hat{\boldsymbol x}_{\mathrm{next}}=\boldsymbol C_{\boldsymbol\theta}(\boldsymbol z_s,s).
$$
每次调用都直接预测 $t=1$ 处的终点，所以系数是剩余时长 $1-s$，不是相邻时刻之差。训练与采样代码见[附录：FACM](/notes/diffusion-theory/appendix-code/#code-facm)。

<a id="sec-consistency-current-scope"></a>

[FACM v2](https://arxiv.org/abs/2507.03738v2) 在 ImageNet $256\times256$ 上报告一步 FID $1.70$、两步 FID $1.32$，并在 14B 参数的视频模型上做了少步蒸馏。

<a id="sec-interval-maps"></a>

## 4. 学习任意两时刻之间的映射

终点映射只能一步跳到 $t=1$。多步采样时，consistency 模型只能跳到终点再重新加噪（§3.4），每一步都丢掉已经走过的确定性轨迹。能不能直接学任意区间 $[t,s]$ 上的映射，而且不需要教师？

<a id="sec-meanflow-shortcut"></a>

### 4.1. MeanFlow 与 shortcut

区间平均速度 $\bar{\boldsymbol v}_h$（[§2.2](#sec-4)）的定义里有积分，不能直接算。两类方法分别给出它满足的微分方程与差分方程。

<strong>MeanFlow：对起点求导。</strong> 固定区间终点 $s=t+h$，让起点 $t$ 沿同一条轨迹移动。终点状态 $\boldsymbol\phi_{s\leftarrow t}(\boldsymbol z_t)$ 不随 $t$ 变：

<a id="eq-meanflow-identity"></a>

$$
\begin{aligned}
0&=\frac{d}{dt}\boldsymbol\phi_{s\leftarrow t}(\boldsymbol z_t)
=\frac{d}{dt}\Bigl[\boldsymbol z_t+(s-t)\,\bar{\boldsymbol v}_{s-t}(\boldsymbol z_t,t)\Bigr]\\
&=\boldsymbol v_t(\boldsymbol z_t)-\bar{\boldsymbol v}_{s-t}(\boldsymbol z_t,t)+(s-t)\frac{d}{dt}\bar{\boldsymbol v}_{s-t}(\boldsymbol z_t,t),\\
\bar{\boldsymbol v}_h(\boldsymbol z,t)
&=\boldsymbol v_t(\boldsymbol z)+h\Bigl[\partial_t\bar{\boldsymbol v}+\boldsymbol J_{\bar{\boldsymbol v}}\,\boldsymbol v_t\Bigr](\boldsymbol z,t)\Big|_{s\text{ 固定}} .
\end{aligned}
$$
右端只含瞬时速度与 $\bar{\boldsymbol v}$ 沿轨迹的方向导数，一次 JVP 可算。MeanFlow 用网络 $\bar{\boldsymbol v}_{\boldsymbol\theta}$ 拟合它：把 $\boldsymbol v_t$ 换成条件速度 $\boldsymbol x-\boldsymbol e$，右端加 stop-gradient 作为目标。$h=0$ 时目标退化为普通 FM，$h=1$ 时网络就是一步生成器。它与 §3.3 的连续时间 consistency 是同一个方程：后者固定 $s=1$。

<strong>shortcut model：两个半步等于一个整步。</strong> 由区间映射的复合 $\boldsymbol\phi_{t+2h\leftarrow t}=\boldsymbol\phi_{t+2h\leftarrow t+h}\circ\boldsymbol\phi_{t+h\leftarrow t}$，两边减去 $\boldsymbol z$ 并除以 $2h$：

<a id="eq-shortcut-consistency"></a>

$$
\bar{\boldsymbol v}_{2h}(\boldsymbol z,t)=\frac12\Bigl[\bar{\boldsymbol v}_h(\boldsymbol z,t)+\bar{\boldsymbol v}_h(\boldsymbol z',t+h)\Bigr],\qquad
\boldsymbol z'=\boldsymbol z+h\,\bar{\boldsymbol v}_h(\boldsymbol z,t).
$$
训练时 $h=0$ 的部分用 FM 损失，$h>0$ 的部分用网络自己在两个半步上的输出构造整步目标，步长按 $2^{-k}$ 逐级加倍。这就是 §2.3 的 progressive distillation，只是教师换成了网络自己。

两者约束的是同一个 $\bar{\boldsymbol v}_h$。差分形式只需前向计算，但误差随加倍层层传递；微分形式在每个 $h$ 上直接给目标，代价是一次 JVP。

<a id="sec-ctm"></a>

### 4.2. CTM：一般区间映射的参数化与训练

[Consistency Trajectory Models](https://arxiv.org/abs/2310.02279)（CTM）直接以一般的区间映射 $\boldsymbol\phi_{s\leftarrow t}$（$0\le t\le s\le1$）为学习对象，参数化在 $s=1$ 时退化为终点映射。

<strong>参数化。</strong> 把精确映射写成当前状态与一个"外推终点"的凸组合：

<a id="eq-ctm-param"></a>

$$
\begin{gathered}
\boldsymbol\phi_{s\leftarrow t}(\boldsymbol z)=\frac{1-s}{1-t}\,\boldsymbol z+\frac{s-t}{1-t}\,\boldsymbol g(\boldsymbol z,t,s),\qquad
\boldsymbol g(\boldsymbol z,t,s)=\boldsymbol z+(1-t)\,\bar{\boldsymbol v}_{s-t}(\boldsymbol z,t).
\end{gathered}
$$
代回[区间平均速度的定义](#eq-17)即可核对：右端等于 $\boldsymbol z+(s-t)\bar{\boldsymbol v}_{s-t}(\boldsymbol z,t)$。$\boldsymbol g$ 是"以 $[t,s]$ 上的平均速度一直走到 $t=1$"的位置：$s=1$ 时它就是终点映射 $\boldsymbol C(\boldsymbol z,t)$；$s\to t$ 时它是一步 Euler 外推 $\boldsymbol z+(1-t)\boldsymbol v_t(\boldsymbol z)$，在直线路径下就是[去噪均值](#sec-2)。CTM 用网络 $\boldsymbol g_{\boldsymbol\theta}$ 代替 $\boldsymbol g$，记代入后的区间映射为 $\boldsymbol\phi^{\boldsymbol\theta}_{s\leftarrow t}$；边界条件 $\boldsymbol\phi^{\boldsymbol\theta}_{t\leftarrow t}=\mathrm{id}$ 自动满足。

<strong>训练目标。</strong> 取 $t<u<s$，先用教师求解器（或网络自己的 EMA 副本）从 $\boldsymbol z_t$ 走一小段到 $u$，再用 stop-gradient 的学生从 $u$ 跳到 $s$，作为学生从 $t$ 直接跳到 $s$ 的目标：

<a id="eq-ctm-loss"></a>

$$
\mathcal L_{\mathrm{CTM}}(\boldsymbol\theta)=\mathbb E_{(t,u,s)\sim\rho,\,\boldsymbol z_t\sim p_t}\,
d\Bigl(\boldsymbol\phi^{\boldsymbol\theta}_{s\leftarrow t}(\boldsymbol z_t),\ 
\operatorname{sg}\bigl[\boldsymbol\phi^{\boldsymbol\theta^-}_{s\leftarrow u}\bigl(\mathrm{Solver}_{u\leftarrow t}(\boldsymbol z_t)\bigr)\bigr]\Bigr).
$$
这是复合性质 $\boldsymbol\phi_{s\leftarrow u}\circ\boldsymbol\phi_{u\leftarrow t}=\boldsymbol\phi_{s\leftarrow t}$ 的训练形式：$u\to s$ 时目标完全来自求解器（精确蒸馏），$u\to t$ 时目标完全来自学生自己（类似 consistency）。原论文的距离 $d$ 在两者各自再映到 $t=1$ 之后的空间中计算，并加入 DSM 与对抗损失作为辅助项。

<strong>CTM 与 MeanFlow 只差时间权重。</strong> 两种网络由 $\boldsymbol g_{\boldsymbol\theta}=\boldsymbol z+(1-t)\bar{\boldsymbol v}_{\boldsymbol\theta}$ 一一对应。用平方距离比较网络映射与精确映射：

<a id="eq-ctm-meanflow"></a>

$$
\begin{aligned}
\bigl\|\boldsymbol\phi^{\boldsymbol\theta}_{s\leftarrow t}(\boldsymbol z)-\boldsymbol\phi_{s\leftarrow t}(\boldsymbol z)\bigr\|^2
&=\Bigl(\frac{s-t}{1-t}\Bigr)^2\bigl\|\boldsymbol g_{\boldsymbol\theta}(\boldsymbol z,t,s)-\boldsymbol g(\boldsymbol z,t,s)\bigr\|^2\\
&=(s-t)^2\bigl\|\bar{\boldsymbol v}_{\boldsymbol\theta}(\boldsymbol z,t,s-t)-\bar{\boldsymbol v}_{s-t}(\boldsymbol z,t)\bigr\|^2 .
\end{aligned}
$$
oracle 目标下，两者学同一个区间映射，只是 loss 在不同 $(t,s)$ 上的权重不同（[Principles of Diffusion Models](https://arxiv.org/abs/2510.21890) §11.5.3）。这与[第 4 章 §8](/notes/diffusion-theory/04-learning-the-flow/#sec-loss-weights)中 $x$-pred 与 $v$-pred 只差时间权重是同一个现象。

<strong>γ-采样。</strong> 能跳到任意时刻，多步采样就多了一个旋钮 $\gamma\in[0,1]$：每步先确定性地跳到比下一网格点噪声略少的位置，再加回适量噪声到达下一网格点。$\gamma=0$ 时不加噪声，沿 ODE 轨迹逐段前进；$\gamma=1$ 时每步跳到 $t=1$ 再重新加噪，就是 consistency 的多步采样。CTM 原文观察到 $\gamma=1$ 时多步质量随步数增加反而下降：每次跳到终点的误差都被重新加噪带入下一步。

<a id="fig-principles-11-6"></a>



![CTM 的 γ-采样（图中纵轴向下为噪声减小）：左 $\gamma=1$ 每步跳到干净数据再重新加噪；中 $0<\gamma<1$ 跳到中间位置再补噪声；右 $\gamma=0$ 沿确定性轨迹逐段前进。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/papers/principles-fig11-6.png)

<a id="fig-ctm-map"></a>



![(a) 区间映射把轨迹上的 $(\boldsymbol z,t)$ 直接送到同一轨迹上的时刻 $s$；(b) CTM 的训练目标：求解器先走到 $u$，再由 stop-gradient 的学生跳到 $s$，与学生从 $t$ 直接跳到 $s$ 的结果匹配。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/redraw/ctm_map.png)

<a id="sec-flow-map-views"></a>

### 4.3. 区间映射的三种等价刻画

回头看 §2–§4，各方法利用的是精确区间映射的同一组性质，只是取了不同的形式（[Principles of Diffusion Models](https://arxiv.org/abs/2510.21890) §11.6）。设速度场满足[第 3 章的可解性条件](/notes/diffusion-theory/03-ode-and-density/#sec-flow-invertibility)，对 $0\le t\le u\le s\le1$：

<a id="eq-flow-map-three-views"></a>

$$
\begin{aligned}
\text{复合：}\quad&\boldsymbol\phi_{s\leftarrow u}\circ\boldsymbol\phi_{u\leftarrow t}=\boldsymbol\phi_{s\leftarrow t},\qquad\boldsymbol\phi_{t\leftarrow t}=\mathrm{id},\\
\text{Lagrangian（移动终点）：}\quad&\partial_s\boldsymbol\phi_{s\leftarrow t}(\boldsymbol z)=\boldsymbol v_s\bigl(\boldsymbol\phi_{s\leftarrow t}(\boldsymbol z)\bigr),\\
\text{Eulerian（沿轨迹移动起点）：}\quad&\partial_t\boldsymbol\phi_{s\leftarrow t}(\boldsymbol z)+\boldsymbol J_{\boldsymbol\phi_{s\leftarrow t}}(\boldsymbol z)\,\boldsymbol v_t(\boldsymbol z)=\boldsymbol 0 .
\end{aligned}
$$
Lagrangian 式就是区间映射的定义。Eulerian 式来自起点沿轨迹移动时终点不变，$s=1$ 时就是 [§1.1 的定理](#eq-6)。在复合式中令 $u\to s$ 并除以 $s-u$，得到 Lagrangian 式；令 $u\to t$ 并除以 $u-t$，得到 Eulerian 式。反过来，Lagrangian 式加上 $\boldsymbol\phi_{t\leftarrow t}=\mathrm{id}$，由 ODE 解的唯一性给出复合式。三者说的都是：过每个 $(\boldsymbol z,t)$ 只有一条轨迹。

<a id="fig-flowmap-views"></a>



![区间映射的三种等价刻画：(a) 复合；(b) 固定起点、移动终点，终点沿轨迹以 $\boldsymbol v_s$ 移动；(c) 固定终点时刻、沿轨迹移动起点，终点不变。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/redraw/flowmap_views.png)

| 方法 | 学习的对象 | 利用的形式 |
|---|---|---|
| Flow Matching | 瞬时速度 $\boldsymbol v_t=\partial_s\boldsymbol\phi_{s\leftarrow t}\big|_{s=t}$ | Lagrangian 式在 $s=t$ 处 |
| Progressive Distillation（§2.3） | $\boldsymbol\phi_{t+2h\leftarrow t}$ | 复合：两步教师合成一步 |
| Consistency（§3） | $\boldsymbol C(\cdot,t)=\boldsymbol\phi_{1\leftarrow t}$ | Eulerian 式取 $s=1$ |
| MeanFlow（§4.1） | $\bar{\boldsymbol v}_{s-t}(\cdot,t)$ | Eulerian 式代入 $\boldsymbol\phi_{s\leftarrow t}=\boldsymbol z+(s-t)\bar{\boldsymbol v}$ |
| shortcut（§4.1） | $\bar{\boldsymbol v}_h$ | 复合：两个半步合成一个整步 |
| CTM（§4.2） | 一般的 $\boldsymbol\phi_{s\leftarrow t}$ | 复合：求解器一小段加学生一跳 |

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：少步方法都在学同一个区间映射</div>

从 FM 到 consistency、MeanFlow 与 CTM，学习对象都是同一个 ODE 的区间映射或它的一个切片；差别在于用哪种等价刻画构造目标。复合式只需前向计算，但目标依赖网络自身或教师的多次调用；Eulerian 式只需一次 JVP，但要对时间求导，训练更不稳定（§3.3）；Lagrangian 式在 $s=t$ 处退化为普通 FM。

</div>

<a id="sec-distribution-matching"></a>

## 5. 不再逐点回归：分布匹配与对抗蒸馏

§2–§4 都在逐点监督：给每个噪声配一个教师终点，或约束同一条轨迹上的状态。逐点监督有两个代价。第一是计算：为 $M$ 个噪声生成教师终点要 $M\times N_{\mathrm{ODE}}$ 次教师调用，progressive distillation 每轮只能把步数减半，从 $1024$ 步降到 $1$ 步要 $10$ 轮。第二是目标本身：学生容量不足以精确复现教师映射时，平方误差让它输出几个可能终点的平均，样本又变模糊。我们最终只关心学生<strong>输出的分布</strong>，能不能直接匹配分布？

<a id="sec-dmd-vsd"></a>

### 5.1. 分布匹配蒸馏（DMD / VSD）

设一步学生 $\boldsymbol G_{\boldsymbol\theta}$ 把 $\boldsymbol e\sim p_0$ 映到 $\boldsymbol x=\boldsymbol G_{\boldsymbol\theta}(\boldsymbol e)$，输出密度为 $p_{\boldsymbol\theta}$。直接最小化 $D_{\mathrm{KL}}(p_{\boldsymbol\theta}\|p_{\mathrm{data}})$，梯度为

<a id="eq-dmd-gradient"></a>

$$
\begin{aligned}
\nabla_{\boldsymbol\theta}D_{\mathrm{KL}}(p_{\boldsymbol\theta}\|p_{\mathrm{data}})
&=\nabla_{\boldsymbol\theta}\,\mathbb E_{\boldsymbol e\sim p_0}\bigl[\log p_{\boldsymbol\theta}(\boldsymbol G_{\boldsymbol\theta}(\boldsymbol e))-\log p_{\mathrm{data}}(\boldsymbol G_{\boldsymbol\theta}(\boldsymbol e))\bigr]\\
&=\mathbb E_{\boldsymbol e\sim p_0}\Bigl[\bigl(\nabla_{\boldsymbol x}\log p_{\boldsymbol\theta}(\boldsymbol x)-\nabla_{\boldsymbol x}\log p_{\mathrm{data}}(\boldsymbol x)\bigr)^\top\frac{\partial\boldsymbol G_{\boldsymbol\theta}(\boldsymbol e)}{\partial\boldsymbol\theta}\Bigr]
+\mathbb E_{\boldsymbol x\sim p_{\boldsymbol\theta}}\bigl[\partial_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(\boldsymbol x)\bigr]\\
&=\mathbb E_{\boldsymbol e\sim p_0}\Bigl[\bigl(\boldsymbol s_{\mathrm{fake}}(\boldsymbol x)-\boldsymbol s_{\mathrm{real}}(\boldsymbol x)\bigr)^\top\frac{\partial\boldsymbol G_{\boldsymbol\theta}(\boldsymbol e)}{\partial\boldsymbol\theta}\Bigr].
\end{aligned}
$$
第二行：$\boldsymbol\theta$ 在 $\log p_{\boldsymbol\theta}(\boldsymbol G_{\boldsymbol\theta}(\boldsymbol e))$ 里出现两次，一次在样本 $\boldsymbol x=\boldsymbol G_{\boldsymbol\theta}(\boldsymbol e)$ 中，一次在密度的下标中。前者按链式法则给出"对 $\boldsymbol x$ 的梯度乘 $\partial\boldsymbol G_{\boldsymbol\theta}/\partial\boldsymbol\theta$"，$\log p_{\mathrm{data}}$ 只有这一部分；后者固定 $\boldsymbol x$ 对下标求导，再对 $\boldsymbol x=\boldsymbol G_{\boldsymbol\theta}(\boldsymbol e)\sim p_{\boldsymbol\theta}$ 求平均。这一项为零：$\mathbb E_{\boldsymbol x\sim p_{\boldsymbol\theta}}[\partial_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(\boldsymbol x)]=\int\partial_{\boldsymbol\theta}p_{\boldsymbol\theta}(\boldsymbol x)\,d\boldsymbol x=\partial_{\boldsymbol\theta}\int p_{\boldsymbol\theta}(\boldsymbol x)\,d\boldsymbol x=\partial_{\boldsymbol\theta}1=\boldsymbol 0$。梯度只需要两个 score：数据的 score $\boldsymbol s_{\mathrm{real}}$ 与学生输出分布的 score $\boldsymbol s_{\mathrm{fake}}$，不需要任何配对。分布匹配蒸馏（DMD）与变分 score 蒸馏（VSD）都从这个梯度出发。数据 score 在低密度区不可靠（[第 5 章 §5.1](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-score-matching-attempts)），所以两者在各个噪声水平上匹配加噪后的分布：对 $\boldsymbol z=a_\tau\boldsymbol x+b_\tau\boldsymbol e$，$\boldsymbol s_{\mathrm{real}}(\boldsymbol z,\tau)$ 由冻结的教师 diffusion 模型给出，$\boldsymbol s_{\mathrm{fake}}(\boldsymbol z,\tau)$ 由另一个在学生样本上用 DSM 持续训练的网络给出，梯度为 $\mathbb E_{\tau,\,\boldsymbol e\sim\mathcal N(\boldsymbol 0,\boldsymbol I_d)}\bigl[w(\tau)\,a_\tau(\boldsymbol s_{\mathrm{fake}}-\boldsymbol s_{\mathrm{real}})^\top\partial\boldsymbol G_{\boldsymbol\theta}/\partial\boldsymbol\theta\bigr]$。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：两个 score 之差就是分布之差的方向</div>

教师 score 把样本推向数据密度高的地方，fake score 把样本从学生自己扎堆的地方推开；两者之差是"学生分布离数据分布有多远"的局部方向。

</div>

<strong>score 蒸馏采样（SDS）是它的特例。</strong> 若"学生"只输出一个确定的图像（例如可微 3D 场景从固定视角渲染出的图），加噪后 $\boldsymbol z\mid\boldsymbol\theta\sim\mathcal N(a_\tau\boldsymbol G_{\boldsymbol\theta},b_\tau^2\boldsymbol I_d)$ 的 score 已知为 $-\boldsymbol e/b_\tau$，不必学习。代入 $\boldsymbol s_{\mathrm{real}}=-\hat{\boldsymbol e}/b_\tau$：

<a id="eq-sds"></a>

$$
\nabla_{\boldsymbol\theta}\mathcal L_{\mathrm{SDS}}
=\mathbb E_{\tau,\,\boldsymbol e\sim\mathcal N(\boldsymbol 0,\boldsymbol I_d)}\Bigl[w(\tau)\,\frac{a_\tau}{b_\tau}\bigl(\hat{\boldsymbol e}(\boldsymbol z,\tau)-\boldsymbol e\bigr)^\top\frac{\partial\boldsymbol G_{\boldsymbol\theta}}{\partial\boldsymbol\theta}\Bigr].
$$
reverse KL 是 mode-seeking 的：学生落在数据低密度处被重罚，漏掉某个 mode 却几乎不受罚。SDS 的输出过饱和、缺少多样性；VSD 与 DMD 用学到的 $\boldsymbol s_{\mathrm{fake}}$ 代替单点假设，部分缓解了这一点。DMD 还在少量教师配对样本上加一个回归损失，防止丢 mode。

<a id="sec-adversarial-distillation"></a>

### 5.2. 对抗蒸馏（ADD）

分布匹配依赖教师 score，学生最多学到教师的分布。另一条路是用[第 1 章的 GAN](/notes/diffusion-theory/01-generative-objects/#eq-gan-objective) 判别器直接比较学生样本与真实数据：
$$
\mathcal L_{\mathrm{ADD}}(\boldsymbol\theta)=\mathcal L_{\mathrm{adv}}(\boldsymbol\theta;\boldsymbol\psi)+\lambda_{\mathrm{distill}}\,\mathcal L_{\mathrm{distill}}(\boldsymbol\theta),
$$
判别器 $D_{\boldsymbol\psi}$ 通常建在冻结的预训练特征网络上。对抗项直接对真实数据负责，能让一到四步的样本比教师更锐利；蒸馏项（score 蒸馏或教师终点回归）把学生锚定在教师的整体分布上，弥补 GAN 容易丢 mode 的缺点。<span style="color: #B52B2B;">蒸馏项保证覆盖，对抗项保证锐利。</span>代价是重新引入了 GAN 的交替训练与超参数敏感性。

| 方法 | 监督来源 | 需要教师 ODE 求解 | 主要风险 |
|---|---|---|---|
| 终点 / progressive 蒸馏 | 教师终点 | 是 | 计算贵、容量不足时平均化 |
| CD / sCM / FACM | 教师一步速度 + 自一致 | 每步一次 | 误差沿轨迹累积 |
| CT / MeanFlow / shortcut | 条件速度 + 自一致 | 否 | 有限步长偏差、训练方差 |
| DMD / VSD | 教师 score 与 fake score | 否 | mode-seeking |
| ADD | 判别器 + 蒸馏项 | 视蒸馏项而定 | 对抗训练不稳定 |

<a id="sec-7"></a>

## 6. Guidance 与误差累积

### 6.1. guidance 与区间映射不交换

条件少步生成要回答：CFG 应该加在哪里？[第 7 章](/notes/diffusion-theory/06b-conditional-guidance/#eq-35)证明过，在固定时刻，对速度作线性组合与对 score 作同系数组合等价。区间映射却是速度的非线性函数：先对速度作 guidance 再积分，与先分别积分再对区间终点作组合，结果是否相同？

以下各量都在同一点 $(\boldsymbol z,t)$ 处求值。记无条件速度 $\boldsymbol v_u$，条件速度 $\boldsymbol v_c=\boldsymbol v_u+\boldsymbol d$，guidance 系数 $w\in\mathbb R$：

<a id="eq-32"></a>

$$
\boldsymbol{v}_w=(1-w)\boldsymbol{v}_u+w\boldsymbol{v}_c=\boldsymbol{v}_u+w\boldsymbol{d}.
$$
记加速度算子 $\boldsymbol A(\boldsymbol v)=\partial_t\boldsymbol v+\boldsymbol J_{\boldsymbol v}\boldsymbol v$。它对 $\boldsymbol v$ 是二次的：

<a id="eq-33"></a>

$$
\boldsymbol{A}(\boldsymbol{v}_w)
=\boldsymbol{A}(\boldsymbol{v}_u)+w\bigl(\partial_t\boldsymbol{d}+\boldsymbol{J}_{\boldsymbol{v}_u}\boldsymbol{d}+\boldsymbol{J}_{\boldsymbol{d}}\boldsymbol{v}_u\bigr)+w^2\boldsymbol{J}_{\boldsymbol{d}}\boldsymbol{d}.
$$
取 $w=1$：

<a id="eq-34"></a>

$$
\boldsymbol{A}(\boldsymbol{v}_c)=\boldsymbol{A}(\boldsymbol{v}_u)+\partial_t\boldsymbol{d}+\boldsymbol{J}_{\boldsymbol{v}_u}\boldsymbol{d}+\boldsymbol{J}_{\boldsymbol{d}}\boldsymbol{v}_u+\boldsymbol{J}_{\boldsymbol{d}}\boldsymbol{d},
$$
所以

<a id="eq-35"></a>

$$
(1-w)\boldsymbol{A}(\boldsymbol{v}_u)+w\boldsymbol{A}(\boldsymbol{v}_c)
=\boldsymbol{A}(\boldsymbol{v}_u)+w\bigl(\partial_t\boldsymbol{d}+\boldsymbol{J}_{\boldsymbol{v}_u}\boldsymbol{d}+\boldsymbol{J}_{\boldsymbol{d}}\boldsymbol{v}_u+\boldsymbol{J}_{\boldsymbol{d}}\boldsymbol{d}\bigr).
$$
两式相减，一次项抵消，只剩二次项：

<a id="eq-36"></a>

$$
\boxed{\boldsymbol{A}(\boldsymbol{v}_w)-[(1-w)\boldsymbol{A}(\boldsymbol{v}_u)+w\boldsymbol{A}(\boldsymbol{v}_c)]
=w(w-1)\boldsymbol{J}_{\boldsymbol{d}}\boldsymbol{d}.}
$$
记速度 $\boldsymbol v$ 生成的区间映射 $\boldsymbol\phi_h^{\boldsymbol v}:=\boldsymbol\phi^{\boldsymbol v}_{t+h\leftarrow t}$，$h\in(0,1-t]$。二阶展开为

<a id="eq-37"></a>

$$
\boldsymbol{\phi}_h^{\boldsymbol{v}}(\boldsymbol{z})=\boldsymbol{z}+h\boldsymbol{v}+\frac{h^2}{2}\boldsymbol{A}(\boldsymbol{v})+O(h^3).
$$
一阶项是线性的，差别全在二阶项：

<a id="eq-38"></a>

$$
\boxed{\boldsymbol{\phi}_h^{\boldsymbol{v}_w}(\boldsymbol{z})
-[(1-w)\boldsymbol{\phi}_h^{\boldsymbol{v}_u}(\boldsymbol{z})+w\boldsymbol{\phi}_h^{\boldsymbol v_c}(\boldsymbol{z})]
=\frac{h^2}{2}w(w-1)\boldsymbol{J}_{\boldsymbol{d}}\boldsymbol{d}+O(h^3).}
$$
一维线性场可以直接核对：$v_u(z)=az$，$v_c(z)=bz$ 时，$\phi_h^{v_w}(z)=e^{[a+w(b-a)]h}z$，与 $[(1-w)e^{ah}+we^{bh}]z$ 的二阶系数恰好相差 $\frac{h^2}{2}w(w-1)(b-a)^2z$。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：guidance 要在教师的速度上做</div>

guidance 与有限区间积分不交换，$w\ne0,1$ 时误差是 $O(h^2)$，步长越大越明显。所以条件少步蒸馏通常先在教师端合成 $\boldsymbol v_w$，沿 guided 轨迹构造目标，或把 $w$ 作为学生的输入；不能分别蒸馏条件与无条件学生再组合它们的输出。

</div>

<a id="sec-8"></a>

### 6.2. 学生误差与教师误差怎样累积

在网格 $0=t_0<t_1<\cdots<t_N=1$ 上，记第 $n$ 步的精确区间映射为 $\boldsymbol\Phi_n$，数值教师的单步映射为 $\hat{\boldsymbol\Phi}_n$，学生的单步映射为 $\boldsymbol S_n$。设在轨迹经过的区域内，学生对教师、教师对精确流的单步误差分别有界：

<a id="eq-39"></a>

$$
\|\boldsymbol{S}_n(\boldsymbol{z})-\hat{\boldsymbol\Phi}_n(\boldsymbol{z})\|\le\delta^{\mathrm S}_n,\qquad \|\hat{\boldsymbol\Phi}_n(\boldsymbol{z})-\boldsymbol\Phi_n(\boldsymbol{z})\|\le\delta^{\mathrm T}_n,
$$
于是

<a id="eq-40"></a>

$$
\|\boldsymbol{S}_n(\boldsymbol{z})-\boldsymbol\Phi_n(\boldsymbol{z})\|\le\delta^{\mathrm S}_n+\delta^{\mathrm T}_n.
$$
设 $\boldsymbol\Phi_n$ 是 $L_n$-Lipschitz 的，记学生状态与精确状态的误差 $\Delta_n=\|\boldsymbol z_n^{\mathrm{stu}}-\boldsymbol z_n^{\mathrm{exact}}\|$。插入中间项 $\boldsymbol\Phi_n(\boldsymbol z_n^{\mathrm{stu}})$：

<a id="eq-41"></a>

$$
\begin{aligned}
\Delta_{n+1}
&=\|\boldsymbol{S}_n(\boldsymbol{z}_n^{\mathrm{stu}})-\boldsymbol\Phi_n(\boldsymbol{z}_n^{\mathrm{exact}})\|\\
&\le\|\boldsymbol{S}_n(\boldsymbol{z}_n^{\mathrm{stu}})-\boldsymbol\Phi_n(\boldsymbol{z}_n^{\mathrm{stu}})\|
+\|\boldsymbol\Phi_n(\boldsymbol{z}_n^{\mathrm{stu}})-\boldsymbol\Phi_n(\boldsymbol{z}_n^{\mathrm{exact}})\|\\
&\le\delta^{\mathrm S}_n+\delta^{\mathrm T}_n+L_n\Delta_n.
\end{aligned}
$$
递推 $N$ 步（空乘积为 $1$）：

<a id="eq-42"></a>

$$
\Delta_N\le\left(\prod_{j=0}^{N-1}L_j\right)\Delta_0
+\sum_{i=0}^{N-1}(\delta^{\mathrm S}_i+\delta^{\mathrm T}_i)
\prod_{j=i+1}^{N-1}L_j.
$$
与[第 6 章的 Euler 误差递推](/notes/diffusion-theory/06-sampling-and-error/#eq-27)比，大步长 Euler 的局部截断误差被换成了两项：教师自身的离散误差 $\delta^{\mathrm T}_i$ 与学生的拟合误差 $\delta^{\mathrm S}_i$。步数 $N$ 少，误差被 Lipschitz 常数放大的次数也少；但学生永远不会比教师更准。

<a id="sec-9"></a>

### 6.3. 单 Gaussian 算例的汇总

回到单 Gaussian 目标 $\mathcal N(\boldsymbol m,\sigma^2\boldsymbol I_d)$，对同一个噪声 $\boldsymbol z\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$ 比较三种单步输出：

<a id="eq-43"></a>

$$
\begin{gathered}
\text{瞬时场的一步 Euler：}\quad \boldsymbol{z}+\boldsymbol{v}_0(\boldsymbol{z})=\boldsymbol{m},\\
\text{去噪均值：}\quad \boldsymbol{D}_0(\boldsymbol{z})=\boldsymbol{m},\\
\text{终点映射：}\quad \boldsymbol{C}(\boldsymbol{z},0)=\boldsymbol{m}+\sigma \boldsymbol{z}.
\end{gathered}
$$
前两行结果相同，原因不同。第一行是步长为 1 的 Euler 忽略了轨迹的加速度，属于积分误差；第二行是独立配对下 $\boldsymbol x$ 与 $\boldsymbol e$ 无关，后验均值本来就是 $\boldsymbol m$。精确一步生成有两条路：像[第 8 章](/notes/diffusion-theory/07-coupling-ot-reflow/)那样把配对改成 $\boldsymbol x=\boldsymbol m+\sigma\boldsymbol e$，让轨迹变直；或像本章这样保持轨迹，直接学终点映射。实践中两者常结合使用（例如 InstaFlow 先 reflow 再蒸馏）。各类模型在推理时的不同调用方式见[附录：生成调用对照](/notes/diffusion-theory/appendix-code/#code-flow_generation)。

<a id="fig-one-step-outputs"></a>

![单 Gaussian 目标（$\boldsymbol m=2,\ \sigma=0.5$）下，同一批 20000 个噪声的三种单步输出：一步 Euler 与去噪均值都把所有样本压到 $\boldsymbol m$，只有终点映射给出正确的分布。](/notes-assets/diff_theory/figures/redraw/one_step_outputs.png)

<a id="sec-10"></a>

<a id="sec-ch9-open-problems"></a>

## 7. 留给下一章的问题

本章改变了网络单次调用预测的对象：终点蒸馏与 progressive distillation 用教师积分构造目标；consistency 用终点沿轨迹不变把积分换成局部条件；MeanFlow、shortcut 与 CTM 推广到任意区间，三者都是区间映射的不同刻画；DMD 与 ADD 放弃逐点目标，直接匹配分布。到这里，CFM、DDPM、score SDE、OT 配对、reflow 与少步蒸馏各自改了路径、配对、噪声或网络输出中的一项。留下两个问题：

1. <strong>这些方法之间是什么关系？</strong> 它们都在"两个边缘分布之间的一族中间分布"上做文章，是否有一个框架把路径、配对与噪声放在一起描述？
2. <strong>随机性能否也当作设计对象？</strong> 本章的少步方法都依赖确定性 ODE 轨迹。第 8 章的 OT 配对是确定的；若在配对与路径中都允许随机性，最优的随机路径是什么？

[第 10 章](/notes/diffusion-theory/09-stochastic-bridges/)用 stochastic interpolants 统一前面的方法，并介绍熵正则 OT 的动态版本 Schrödinger Bridge。数值对比见[高斯混合实验章](/notes/diffusion-theory/10-gaussian-mixture-experiments/)。
