---
book: "diffusion-theory"
order: 6
title: "第6章：为什么场学对了，采样仍然不准"
group: "chapter"
prevSlug: "05-ddpm-to-continuous"
prevTitle: "第5章：SDE、时间反演与 diffusion 模型"
nextSlug: "06b-conditional-guidance"
nextTitle: "第7章：怎样让生成服从条件：guidance 与 latent diffusion"
---

[上一章末尾](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-next-chapter)留下两个问题：只能走有限步时误差有多大；学到的场与起始分布不精确时，误差怎样传到终点。这一章不引入新模型，而是固定训练好的网络，只研究采样器（sampler）：它怎样调用网络把初始噪声推到样本，以及每种选择会带来什么误差。

<a id="sec-sampler-role"></a>

<div class="note-env note-env-objective">
<div class="note-env-title">目标：采样要控制的误差</div>

给定训练好的速度场 $\boldsymbol v_{\boldsymbol\theta}$ 和网络调用次数（NFE）预算 $N$，选择求解器与时间网格，使数值终点 $\hat{\boldsymbol y}_1$ 的分布接近数据分布 $p_1$。用 $W_2$ 距离衡量：记 $\boldsymbol y_1^{\boldsymbol\theta}$ 为模型 ODE 从同一初值出发的精确终点、其分布为 $p_{\boldsymbol\theta,1}$，则

<a id="eq-sampler-objective"></a>

$$
W_2\bigl(\mathrm{law}(\hat{\boldsymbol y}_1),p_1\bigr)
\le\Bigl(\mathbb E_{\boldsymbol y_0\sim p_0}\|\hat{\boldsymbol y}_1-\boldsymbol y_1^{\boldsymbol\theta}\|^2\Bigr)^{1/2}
+W_2(p_{\boldsymbol\theta,1},p_1).
$$
<strong>难点。</strong> 两项来源不同，处理办法也不同。第一项是离散误差，只与求解器和网格有关，增加 NFE 就能减小（§1–§3）；第二项是场误差，再多的 NFE 也去不掉，只能看它怎样沿轨迹放大（§2、§5）。起点分布不精确、末端截断这两类误差，则可以靠换成随机采样器部分"忘掉"（§4）。

</div>

增加 Euler 步数或改用二阶 Heun，是在同一个 ODE 下提高数值精度；把 probability flow ODE 换成反向 SDE，则改变了单条轨迹的演化方式，但精确场下两者的单时刻边缘相同。guidance（[第 7 章](/notes/diffusion-theory/06b-conditional-guidance/)）会改变被积分的场本身，不属于本章的求解器选择。改善路径曲率（[第 8 章](/notes/diffusion-theory/07-coupling-ot-reflow/#sec-coupling-role)）与蒸馏（[第 9 章](/notes/diffusion-theory/08-finite-step-generation/#sec-distillation-role)）留到后面。

<a id="sec-1"></a>

## 1. 局部展开怎样产生采样误差

### 1.1. 终端误差分成离散误差与场误差

要分清"场没学准"和"积分没算准"，先写出三条轨迹：目标场的精确解、网络场的精确解、求解器在网格上算出的离散状态。目标速度场 $\boldsymbol v_t(\boldsymbol z)$ 与网络速度场 $\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)$ 都把状态和时刻映到 $\mathbb R^d$。求解器只在网格 $0=t_0<\cdots<t_N=1$ 上取值，步长 $h_n=t_{n+1}-t_n$（均匀时记 $h$）。从同一个精确状态出发走一步产生的偏差叫局部截断误差；走完 $N$ 步在 $t=1$ 处的偏差叫全局误差。

三条轨迹从同一个初值 $\boldsymbol y_0^\star=\boldsymbol y_0^{\boldsymbol\theta}=\hat{\boldsymbol y}_{t_0}$ 出发：目标 ODE 的解 $\boldsymbol y_t^\star$，模型 ODE 的解 $\boldsymbol y_t^{\boldsymbol\theta}$，求解器的输出 $\hat{\boldsymbol y}_{t_n}$。两条连续轨迹满足

<a id="eq-1"></a>

$$
\frac{d}{dt}\boldsymbol{y}_t^\star=\boldsymbol v_t(\boldsymbol{y}_t^\star),\qquad \frac{d}{dt}\boldsymbol{y}_t^{\boldsymbol{\theta}}=\boldsymbol{v}_{\boldsymbol{\theta}}(\boldsymbol{y}_t^{\boldsymbol{\theta}},t).
$$
在终点误差里加减模型轨迹的终点 $\boldsymbol y_1^{\boldsymbol\theta}$：

<a id="eq-2"></a>

$$
\hat{\boldsymbol{y}}_1-\boldsymbol{y}_1^\star
=(\hat{\boldsymbol{y}}_1-\boldsymbol{y}_1^{\boldsymbol{\theta}})+(\boldsymbol{y}_1^{\boldsymbol{\theta}}-\boldsymbol{y}_1^\star).
$$
取范数并用三角不等式：

<a id="eq-3"></a>

$$
\|\hat{\boldsymbol{y}}_1-\boldsymbol{y}_1^\star\|
\le\underbrace{\|\hat{\boldsymbol{y}}_1-\boldsymbol{y}_1^{\boldsymbol{\theta}}\|}_{\text{数值积分误差}}
+\underbrace{\|\boldsymbol{y}_1^{\boldsymbol{\theta}}-\boldsymbol{y}_1^\star\|}_{\text{模型场误差累积}}.
$$
第一项只取决于求解器和网格，增加网络调用次数（NFE）就能减小；第二项取决于网络学得好不好，NFE 再多也去不掉。起点分布或末端截断有偏差时，还要再加上相应的两项。

<a id="sec-2"></a>

### 1.2. Euler 与 Heun 在单步里忽略了什么

先看第一项。固定一个光滑速度场 $\boldsymbol v(\boldsymbol y,t)$，问显式 Euler 每走一步丢掉了什么。Euler 在一步内一直沿起点的速度匀速前进，速度沿轨迹的变化就被丢掉了。用[沿轨迹的链式法则](/notes/diffusion-theory/appendix-continuity/#sec-2)对 $\frac{d}{dt}\boldsymbol y=\boldsymbol v(\boldsymbol y,t)$ 再求一次导，得到轨迹的加速度：

<a id="eq-4"></a>

$$
\frac{d^2}{dt^2}\boldsymbol{y}=\partial_t\boldsymbol{v}+\boldsymbol{J}_{\boldsymbol{v}}\frac{d}{dt}\boldsymbol{y}=\partial_t\boldsymbol{v}+\boldsymbol{J}_{\boldsymbol{v}}\boldsymbol{v}.
$$
其中 $\boldsymbol J_{\boldsymbol v}\in\mathbb R^{d\times d}$ 是速度场对状态的 Jacobian。记加速度 $\boldsymbol A(\boldsymbol y,t)=\partial_t\boldsymbol v+\boldsymbol J_{\boldsymbol v}\boldsymbol v$，把精确解展开到二阶：

<a id="eq-5"></a>

$$
\boldsymbol{y}(t+h)=\boldsymbol{y}(t)+h\boldsymbol{v}(\boldsymbol{y}(t),t)+\frac{h^2}{2}\boldsymbol{A}(\boldsymbol{y}(t),t)+O(h^3).
$$
Euler 更新只保留前两项：

<a id="eq-6"></a>

$$
\hat{\boldsymbol{y}}_{n+1}=\hat{\boldsymbol{y}}_n+h_n\boldsymbol{v}(\hat{\boldsymbol{y}}_n,t_n).
$$
所以 Euler 的局部截断误差是 $\frac12h_n^2\boldsymbol A+O(h_n^3)$；速度场 Lipschitz 时，走约 $1/h$ 步后全局误差是 $O(h)$。误差为零要求加速度为零。注意这比"轨迹是直线"更严：沿直线运动但速率在变，加速度仍不为零，Euler 仍有误差。

<a id="sec-3"></a>

能不能把这个二阶项补回来？Heun 方法每步算两个斜率：先用起点速度 $\boldsymbol k_1$ 走一步 Euler 得到预测点，再算预测点处的速度 $\boldsymbol k_2$，最后用两者的平均更新：

<a id="eq-7"></a>

$$
\boldsymbol{k}_1=\boldsymbol{v}(\boldsymbol{y}_n,t_n),\qquad \boldsymbol{y}_{\mathrm{pred}}=\boldsymbol{y}_n+h\boldsymbol{k}_1,
$$
<a id="eq-8"></a>

$$
\boldsymbol{k}_2=\boldsymbol{v}(\boldsymbol{y}_{\mathrm{pred}},t_n+h),\qquad \boldsymbol{y}_{n+1}=\boldsymbol{y}_n+\frac h2(\boldsymbol{k}_1+\boldsymbol{k}_2).
$$
把 $\boldsymbol k_2$ 在 $(\boldsymbol y_n,t_n)$ 处展开一阶：

<a id="eq-9"></a>

$$
\begin{aligned}
\boldsymbol{k}_2
&=\boldsymbol{v}(\boldsymbol{y}_n,t_n)+h\partial_t\boldsymbol{v}(\boldsymbol{y}_n,t_n)+\boldsymbol{J}_{\boldsymbol{v}}(\boldsymbol{y}_n,t_n)(h\boldsymbol{k}_1)+O(h^2)\\
&=\boldsymbol{k}_1+h(\partial_t\boldsymbol{v}+\boldsymbol{J}_{\boldsymbol{v}}\boldsymbol{v})+O(h^2).
\end{aligned}
$$
代回 [Heun 更新](#eq-8)：

<a id="eq-10"></a>

$$
\begin{aligned}
\boldsymbol{y}_{n+1}
&=\boldsymbol{y}_n+\frac h2[2\boldsymbol{k}_1+h(\partial_t\boldsymbol{v}+\boldsymbol{J}_{\boldsymbol{v}}\boldsymbol{v})+O(h^2)]\\
&=\boldsymbol{y}_n+h\boldsymbol{v}+\frac{h^2}{2}(\partial_t\boldsymbol{v}+\boldsymbol{J}_{\boldsymbol{v}}\boldsymbol{v})+O(h^3).
\end{aligned}
$$
与[精确解的展开](#eq-5)对比，二阶项正好补上了，局部误差降为 $O(h^3)$，全局误差 $O(h^2)$。代价是每步调用两次网络，$N$ 步 Heun 的 NFE 约为 $2N$；比较采样器时要按相同的 NFE 比，而不是相同的步数。

[EDM](https://arxiv.org/pdf/2206.00364v2) 在相同 NFE 下比较了几种确定性采样器的 FID，Heun 的优势就来自补上的这一项。

<a id="sec-4"></a>

### 1.3. 步长还受稳定性限制

阶数说的是步长趋于零时的行为。步长有限时还有另一个限制：稳定性。看一维线性衰减方程

<a id="eq-11"></a>

$$
\frac{dy}{dt}=-\lambda y,\qquad\lambda>0.
$$
精确解 $y(t)=e^{-\lambda t}y_0$ 衰减到零。固定步长 $h$ 的 Euler 给出

<a id="eq-12"></a>

$$
y_{n+1}=y_n-h\lambda y_n=(1-h\lambda)y_n,\qquad y_n=(1-h\lambda)^ny_0.
$$
离散解衰减的条件是放大因子的绝对值小于 1：

<a id="eq-13"></a>

$$
|1-h\lambda|<1
\quad\Longleftrightarrow\quad
-1<1-h\lambda<1
\quad\Longleftrightarrow\quad
0<h\lambda<2.
$$
$h\lambda>2$ 时，精确解在衰减，Euler 的解却正负交替地发散。高维时 $\lambda$ 换成 $-\boldsymbol J_{\boldsymbol v}$ 的特征值：只要某个方向衰减得极快，它就会限制整个求解器的最大步长，这就是刚性（stiffness）。所以诊断刚性要看 Jacobian 的特征值，而不是速度的大小。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：终端误差的两个来源与求解器的阶</div>

终端误差分成离散误差与场误差两项，增加 NFE 只能减小前一项。显式 Euler 的局部误差是 $\frac12h^2$ 乘轨迹加速度，全局误差 $O(h)$；Heun 多一次网络调用，把全局误差降到 $O(h^2)$。显式方法还有稳定性限制：线性衰减方程要求 $h\lambda<2$。

</div>

<a id="sec-5"></a>

## 2. 精确场的离散误差与模型场误差

§1 的展开对任何光滑场成立。这一节先在单高斯算例上把离散误差精确算出来，再把场误差放进来，得到有限步采样的完整误差递推。

### 2.1. 单高斯算例：精确场下的离散误差

<a id="sec-sampler-gaussian"></a>

沿用[第 4 章的单高斯算例](/notes/diffusion-theory/04-learning-the-flow/#sec-gaussian-regression)：噪声 $\boldsymbol y_0\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$，数据 $\mathcal N(\boldsymbol m,\sigma^2\boldsymbol I_d)$，独立配对的直线插值。边缘方差 $V_t=(1-t)^2+t^2\sigma^2$，精确速度场为

<a id="eq-14"></a>

$$
\boldsymbol{v}_t(\boldsymbol{z})=\boldsymbol{m}+\frac{k_t}{V_t}(\boldsymbol{z}-t\boldsymbol{m}),\qquad k_t=t\sigma^2-(1-t)=\frac{dV_t}{dt}/2.
$$
先看最极端的情形：只走一步。$t=0$ 时 $V_0=1$、$k_0=-1$，速度为 $\boldsymbol v_0(\boldsymbol z)=\boldsymbol m-\boldsymbol z$，一步 Euler（$h=1$）给出

<a id="eq-15"></a>

$$
\hat{\boldsymbol{y}}_1=\boldsymbol{y}_0+\boldsymbol{v}_0(\boldsymbol{y}_0)=\boldsymbol{y}_0+\boldsymbol{m}-\boldsymbol{y}_0=\boldsymbol{m}.
$$
精确终点 $\boldsymbol m+\sigma\boldsymbol y_0$ 的标准差是 $\sigma$，一步 Euler 却把 $\boldsymbol y_0$ 完全消掉了：场是精确的，所有样本仍然塌到均值 $\boldsymbol m$。

原因是轨迹有加速度。对 $\boldsymbol y_t=t\boldsymbol m+\sqrt{V_t}\boldsymbol y_0$ 求二阶导：

<a id="eq-16"></a>

$$
\frac{d^2}{dt^2}\boldsymbol{y}_t=
\left(\frac{1}{2\sqrt{V_t}}\frac{d^2V_t}{dt^2}-\frac{(\frac{dV_t}{dt})^2}{4V_t^{3/2}}\right)\boldsymbol{y}_0.
$$
代入 $\frac{d^2V_t}{dt^2}=2(1+\sigma^2)$ 与 $\frac{dV_t}{dt}=2k_t$：

<a id="eq-17"></a>

$$
\frac{d^2}{dt^2}\boldsymbol{y}_t=\frac{(1+\sigma^2)V_t-k_t^2}{V_t^{3/2}}\boldsymbol{y}_0.
$$
再用[第 4 章的恒等式](/notes/diffusion-theory/04-learning-the-flow/#eq-23) $(1+\sigma^2)V_t-k_t^2=\sigma^2$：

<a id="eq-18"></a>

$$
\boxed{\frac{d^2}{dt^2}\boldsymbol{y}_t=\frac{\sigma^2}{V_t^{3/2}}\boldsymbol{y}_0.}
$$
中间时刻 $V_t$ 越小，分母 $V_t^{3/2}$ 越让加速度变大。均匀网格在平缓处浪费步数，在弯曲处误差大。[第 8 章](/notes/diffusion-theory/07-coupling-ot-reflow/)会换一种配对来减小这个加速度。

<a id="sec-euler-heun-steps"></a>

<strong>步数到底要多少？</strong> 这个算例的有限步误差可以精确算出。速度场对 $\boldsymbol z$ 仿射，记 $\kappa_t:=k_t/V_t$。把第 $n$ 步写成 $\hat{\boldsymbol y}_n=t_n\boldsymbol m+c_n\boldsymbol y_0$，代入 Euler 与 Heun 后形式不变：均值每步都精确，误差全在标准差系数 $c_n$ 上：

<a id="eq-euler-heun-recursion"></a>

$$
\begin{gathered}
\text{Euler：}\ c_{n+1}=c_n\bigl(1+h\,\kappa_{t_n}\bigr),\qquad
\text{Heun：}\ c_{n+1}=c_n\Bigl(1+\tfrac h2\bigl[\kappa_{t_n}+\kappa_{t_{n+1}}(1+h\,\kappa_{t_n})\bigr]\Bigr),\\
c_0=1,\qquad \text{精确终点 }c(1)=\sqrt{V_1}=\sigma .
\end{gathered}
$$
取 $\sigma=0.1$、均匀网格，按相同 NFE（Heun 每步 2 次）比较 $c_N/\sigma$：

| NFE | $2$ | $10$ | $20$ | $100$ |
|---|---|---|---|---|
| Euler | $0.10$ | $0.62$ | $0.80$ | $0.96$ |
| Heun | $5.0$ | $1.33$ | $1.08$ | $1.005$ |

<a id="fig-gauss-discretization"></a>

![单高斯算例（$\sigma=0.1$）的离散误差。(a) 精确的标准差系数 $\sqrt{V_t}$ 在 $t\to1$ 附近急剧弯折，5 步均匀网格的 Euler 在末段落到曲线下方（低估），Heun 落到上方（过冲）；(b) 终点标准差的相对误差随 NFE 的变化：Euler 斜率约 $-1$，Heun 约 $-2$；虚线是 [§3.2 的时间偏移网格](#eq-31)（$c_{\mathrm{shift}}=5$），把步数集中到弯曲处后误差明显下降。](/notes-assets/diff_theory/figures/redraw/gauss_discretization.png)

<span style="color: #B52B2B;">Euler 系统性地低估方差（样本过于集中），误差按 $1/N$ 下降；Heun 按 $1/N^2$ 下降，但 NFE 很少时大幅过冲。</span>二阶方法要等步长小到能"看清"轨迹弯曲才划算。所以少步生成不能只靠换求解器，还要[把轨迹拉直](/notes/diffusion-theory/07-coupling-ot-reflow/)或[直接学大步映射](/notes/diffusion-theory/08-finite-step-generation/)。

<a id="sec-sampler-spectral"></a>

<strong>数据各方向方差不同时：每个方向有自己的弯折时刻。</strong> 上面的数据在各方向方差相同，真实数据不是这样：图像在平滑变化的方向上方差大，在细节方向上方差小。把数据换成 $\mathcal N(\boldsymbol m,\boldsymbol\Sigma)$，协方差的特征分解为 $\boldsymbol\Sigma=\boldsymbol U\boldsymbol\Lambda\boldsymbol U^\top$，其中 $\boldsymbol U$ 正交，$\boldsymbol\Lambda=\operatorname{diag}(\lambda_1,\ldots,\lambda_d)$。在坐标 $\boldsymbol U^\top\boldsymbol z$ 下，标准正态噪声仍是标准正态，独立配对的直线插值、边缘分布与[精确速度场](#eq-14)都逐坐标分开：第 $i$ 个坐标就是把 $\sigma^2$ 换成 $\lambda_i$ 的一维算例，边缘方差 $V_{t,i}=(1-t)^2+t^2\lambda_i$。

每个方向何时"定型"？看给定当前状态后，数据在这个方向上还剩多少不确定性。记该坐标的数据为 $x_i\sim\mathcal N(m_i,\lambda_i)$、状态为 $z_{t,i}=tx_i+(1-t)e_i$。$(x_i,z_{t,i})$ 是二维 Gaussian，$\operatorname{Var}(z_{t,i})=t^2\lambda_i+(1-t)^2=:V_{t,i}$，$\operatorname{Cov}(x_i,z_{t,i})=t\lambda_i$，代入 Gaussian 条件方差公式 $\operatorname{Var}(x\mid z)=\operatorname{Var}(x)-\operatorname{Cov}(x,z)^2/\operatorname{Var}(z)$：

<a id="eq-spectral-decided"></a>

$$
\begin{gathered}
\frac{\operatorname{Var}(x_i\mid z_{t,i})}{\lambda_i}
=\frac{1}{\lambda_i}\Bigl(\lambda_i-\frac{t^2\lambda_i^2}{V_{t,i}}\Bigr)
=\frac{V_{t,i}-t^2\lambda_i}{V_{t,i}}
=\frac{(1-t)^2}{(1-t)^2+t^2\lambda_i},\\
\frac{\operatorname{Var}(x_i\mid z_{t,i})}{\lambda_i}=\frac12
\iff t=t_i^\star:=\frac{1}{1+\sqrt{\lambda_i}} .
\end{gathered}
$$
最后一步解 $(1-t)^2=t^2\lambda_i$ 即可。方差越小，$t_i^\star$ 越接近 $1$：这个方向要到生成后期才被确定。轨迹的弯折也随之后移、变尖：[加速度](#eq-18) $\lambda_i/V_{t,i}^{3/2}$ 在 $t=1/(1+\lambda_i)$ 处达到峰值 $(1+\lambda_i)^{3/2}/\sqrt{\lambda_i}$。固定 10 次 NFE，在均匀网格与[§3.2 的偏移网格](#eq-31)（$c_{\mathrm{shift}}=5$）上分别计算各方向终点标准差与真值之比：

| $\lambda_i$ | $t_i^\star$ | Euler 均匀 | Euler 偏移 | Heun 均匀 | Heun 偏移 |
|---|---|---|---|---|---|
| $1$ | 0.50 | 0.879 | 0.771 | 0.995 | 1.040 |
| $0.1$ | 0.76 | 0.828 | 0.872 | 1.025 | 1.111 |
| $0.01$ | 0.91 | 0.617 | 0.862 | 1.332 | 1.093 |
| $0.001$ | 0.97 | 0.270 | 0.729 | 3.273 | 1.253 |

<a id="fig-spectral-directions"></a>

![协方差的每个特征方向是一个独立的一维问题。(a) 各方向剩余的不确定性随 $t$ 下降，圆点是降到一半的时刻 $t^\star=1/(1+\sqrt\lambda)$；(b) 10 次 NFE 下各方向终点标准差与真值之比：小方差方向误差最大，偏移网格改善了这些方向，却让大方差方向略变差。](/notes-assets/diff_theory/figures/redraw/spectral_directions.png)

均匀网格下，小方差方向的误差最大：Euler 把这些方向压得过窄，Heun 则大幅过冲。[§3.2 的时间偏移](#eq-31)把步数挪向 $t=1$，正好补这些方向，代价是 $\lambda=1$ 的方向反而变差（Euler 从 0.879 降到 0.771）。网格往哪端集中，取决于更在乎哪些方向。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：每个方向按自己的方差决定生成顺序</div>

Gaussian 数据的每个协方差特征方向都是一个独立的一维问题。方差 $\lambda$ 越大，越早被确定（$t^\star=1/(1+\sqrt\lambda)$）；方差越小，越晚确定、轨迹弯折越尖，少步采样的误差也越大。自然图像的方差集中在平滑变化的方向上，所以生成过程先定轮廓、后定细节，而少步采样最先损失的也是细节。

</div>

<a id="sec-6"></a>

### 2.2. 场误差怎样沿轨迹放大

接下来分析第二类误差：即使数值积分完全精确，场的偏差也会沿轨迹累积。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：场误差沿轨迹的传播</div>

<strong>定理。</strong> 某一时刻的场误差传到终点时，被后续时间段 Lipschitz 常数的指数积分放大。设目标轨迹与模型轨迹分别满足 $\frac{d}{dt}\boldsymbol y_t^\star=\boldsymbol v_t(\boldsymbol y_t^\star)$、$\frac{d}{dt}\boldsymbol y_t^{\boldsymbol\theta}=\boldsymbol v_{\boldsymbol\theta}(\boldsymbol y_t^{\boldsymbol\theta},t)$，$\boldsymbol v_{\boldsymbol\theta}(\cdot,t)$ 的空间 Lipschitz 常数 $L(t)$ 可积。记轨迹偏差 $E(t)=\|\boldsymbol y_t^{\boldsymbol\theta}-\boldsymbol y_t^\star\|$，沿目标轨迹的场误差 $\delta(t)=\|\boldsymbol v_{\boldsymbol\theta}(\boldsymbol y_t^\star,t)-\boldsymbol v_t(\boldsymbol y_t^\star)\|$，则

<a id="eq-22"></a>

$$
E(1)\le e^{\int_0^1L(u)du}E(0)
+\int_0^1e^{\int_t^1L(u)du}\delta(t)dt.
$$
</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 两条轨迹的导数相减，并加减 $\boldsymbol v_{\boldsymbol\theta}(\boldsymbol y_t^\star,t)$：

<a id="eq-19"></a>

$$
\begin{aligned}
\frac{d}{dt}\boldsymbol{y}_t^{\boldsymbol{\theta}}-\frac{d}{dt}\boldsymbol{y}_t^\star
&=\boldsymbol{v}_{\boldsymbol{\theta}}(\boldsymbol{y}_t^{\boldsymbol{\theta}},t)-\boldsymbol{v}_{\boldsymbol{\theta}}(\boldsymbol{y}_t^\star,t)
+\boldsymbol{v}_{\boldsymbol{\theta}}(\boldsymbol{y}_t^\star,t)-\boldsymbol v_t(\boldsymbol{y}_t^\star).
\end{aligned}
$$
取范数，第一组差用 Lipschitz 条件、第二组差就是 $\delta(t)$，得到微分不等式（导数不存在处取右上导数）：

<a id="eq-20"></a>

$$
\frac{dE(t)}{dt}\le L(t)E(t)+\delta(t).
$$
这是 Grönwall 型不等式（一般形式见[附录 F](/notes/diffusion-theory/appendix-continuity/#lem-gronwall)）。乘积分因子 $M(t)=\exp[-\int_0^tL(u)du]$，左端合成一个导数：

<a id="eq-21"></a>

$$
\frac{d}{dt}[M(t)E(t)]\le M(t)\delta(t).
$$
将上式从 $t=0$ 到 $t=1$ 积分，再除以 $M(1)=\exp[-\int_0^1L(u)du]$，即得定理。

</div>

$t$ 时刻的场误差到终点被放大 $e^{\int_t^1L(u)du}$ 倍，放大倍数由网络场在轨迹附近的 Lipschitz 常数决定。对初值取期望，就能把它变成终点分布的 $W_2$ 距离（[§5](#sec-ode-distribution-error)）。

<a id="sec-7"></a>

### 2.3. 有限步 Euler 的误差递推

最后把场误差与单步截断误差合到同一个离散递推里，它对应实际的有限步采样。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：有限步 Euler 的误差递推</div>

<strong>定理。</strong> 有限步 Euler 的终点误差由初值误差、逐步的场误差与逐步的截断误差三部分组成，每一部分都被之后各步的 Lipschitz 因子放大。设网络场 $\boldsymbol v_{\boldsymbol\theta}(\cdot,t_n)$ 的空间 Lipschitz 常数为 $L_n$，目标轨迹在 $[t_n,t_{n+1}]$ 上的 Euler 截断余项为 $\boldsymbol R_n$，记 $E_n=\|\hat{\boldsymbol y}_n-\boldsymbol y_n^\star\|$、$\delta_n=\|\boldsymbol v_{\boldsymbol\theta}(\boldsymbol y_n^\star,t_n)-\boldsymbol v_{t_n}(\boldsymbol y_n^\star)\|$，则

<a id="eq-27"></a>

$$
E_N\le E_0\prod_{j=0}^{N-1}(1+h_jL_j)
+\sum_{i=0}^{N-1}(h_i\delta_i+\|\boldsymbol{R}_i\|)
\prod_{j=i+1}^{N-1}(1+h_jL_j).
$$
</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 网络场下的 Euler 更新为

<a id="eq-23"></a>

$$
\hat{\boldsymbol{y}}_{n+1}=\hat{\boldsymbol{y}}_n+h_n\boldsymbol{v}_{\boldsymbol{\theta}}(\hat{\boldsymbol{y}}_n,t_n).
$$
目标轨迹在一步内满足带余项的展开：

<a id="eq-24"></a>

$$
\boldsymbol{y}_{n+1}^\star=\boldsymbol{y}_n^\star+h_n\boldsymbol v_{t_n}(\boldsymbol{y}_n^\star)+\boldsymbol{R}_n,
$$
光滑时 $\boldsymbol R_n=\tfrac12h_n^2\boldsymbol A^\star(\boldsymbol y_n^\star,t_n)+O(h_n^3)$。两式相减，加减 $h_n\boldsymbol v_{\boldsymbol\theta}(\boldsymbol y_n^\star,t_n)$：

<a id="eq-25"></a>

$$
\begin{aligned}
\hat{\boldsymbol{y}}_{n+1}-\boldsymbol{y}_{n+1}^\star
&=(\hat{\boldsymbol{y}}_n-\boldsymbol{y}_n^\star)
+h_n[\boldsymbol{v}_{\boldsymbol{\theta}}(\hat{\boldsymbol{y}}_n,t_n)-\boldsymbol{v}_{\boldsymbol{\theta}}(\boldsymbol{y}_n^\star,t_n)]\\
&\quad+h_n[\boldsymbol{v}_{\boldsymbol{\theta}}(\boldsymbol{y}_n^\star,t_n)-\boldsymbol v_{t_n}(\boldsymbol{y}_n^\star)]-\boldsymbol{R}_n.
\end{aligned}
$$
取范数，用 Lipschitz 条件：

<a id="eq-26"></a>

$$
\boxed{E_{n+1}\le(1+h_nL_n)E_n+h_n\delta_n+\|\boldsymbol{R}_n\|.}
$$
三项依次是：前一步误差被放大 $1+h_nL_n$ 倍，这一步的场误差 $h_n\delta_n$，这一步的截断误差 $\|\boldsymbol R_n\|$。从 $n=0$ 展开到 $N$，即得定理。

</div>

[第 9 章](/notes/diffusion-theory/08-finite-step-generation/)分析蒸馏误差时会再次用到这种"单步误差被后续映射的 Lipschitz 因子逐步放大"的递推。

<a id="code-sampling"></a>

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：加密网格消不掉场误差</div>

场误差 $\delta$ 在 $t$ 时刻产生，到终点被放大 $e^{\int_t^1L(u)du}$ 倍；离散递推里同一个因子也放大每一步的截断误差。加密网格只能让截断误差之和趋于零，场误差的累积不随 NFE 改变。

</div>

采样代码（Euler、Heun 与补偿 drift 的 SDE）见[代码附录](/notes/diffusion-theory/appendix-code/#code-samplers)。

<a id="sec-8"></a>

## 3. 时间网格与实际诊断

前两节固定了时间坐标。实际中常换一个时钟，或用非均匀网格。换时钟同时改了两件事：训练时各时刻的权重，推理时各处的步长。这一节把两者分开。

### 3.1. 换时钟：同一条轨迹、不同的步长分布

设 $t=\gamma(s)$ 严格单调可微，$\gamma(0)=0,\gamma(1)=1$。同一条轨迹在新时钟下记为 $\tilde{\boldsymbol z}_s=\boldsymbol z_{\gamma(s)}$，由链式法则

<a id="eq-28"></a>

$$
\frac{d\tilde{\boldsymbol{z}}_{s}}{ds}
=\frac{d\gamma(s)}{ds}\boldsymbol{v}_{\gamma(s)}(\tilde{\boldsymbol{z}}_{s}).
$$
要在新时钟下得到同一条轨迹，速度场必须一起缩放：

<a id="eq-29"></a>

$$
\tilde{\boldsymbol{v}}_{s}(\boldsymbol{z})=\frac{d\gamma(s)}{ds}\boldsymbol{v}_{\gamma(s)}(\boldsymbol{z}).
$$
所以"换时钟"只有在路径系数也跟着换（$\tilde a_s=a_{\gamma(s)},\tilde b_s=b_{\gamma(s)}$）、速度乘上 $\frac{d\gamma}{ds}$ 时，才是同一条密度路径的重新参数化；系数曲线变了，中间分布也就变了。

### 3.2. 换时钟对训练权重的影响

训练时会怎样？记 $t$ 时刻的单时刻回归误差为 $\ell(t)$。在 $s$ 上均匀抽样、按[新速度](#eq-29)回归，换元 $dt=\frac{d\gamma}{ds}ds$ 后

<a id="eq-30"></a>

$$
\tilde L
=\int_0^1\left(\frac{d\gamma(s)}{ds}\right)^2\ell(\gamma(s))ds =\int_0^1\left.\frac{d\gamma(s)}{ds}\right|_{s=\gamma^{-1}(t)}\ell(t)dt.
$$
轨迹没变，但在 $s$ 上均匀抽样等于在 $t$ 上加了权重 $\frac{d\gamma}{ds}\big|_{s=\gamma^{-1}(t)}$；推理时在 $s$ 上等距划分，等于在 $t$ 上用非均匀步长。常用的时间偏移取参数 $c_{\mathrm{shift}}>0$：

<a id="eq-31"></a>

$$
\gamma(s)=\frac{c_{\mathrm{shift}} s}{1+(c_{\mathrm{shift}}-1)s}.
$$
它的导数为

<a id="eq-32"></a>

$$
\frac{d\gamma(s)}{ds}
=\frac{c_{\mathrm{shift}}[1+(c_{\mathrm{shift}}-1)s]-c_{\mathrm{shift}} s(c_{\mathrm{shift}}-1)}{[1+(c_{\mathrm{shift}}-1)s]^2} =\frac{c_{\mathrm{shift}}}{[1+(c_{\mathrm{shift}}-1)s]^2}>0.
$$
它保持两端不动，$c_{\mathrm{shift}}$ 控制网格往哪一端集中：$c_{\mathrm{shift}}>1$ 时更多时刻靠近数据端 $t=1$，$c_{\mathrm{shift}}<1$ 时更多时刻靠近噪声端 $t=0$。固定 NFE 时网格怎样分配最好，见 [§6.2](#sec-inference-grid-allocation)。

<a id="sec-resolution-shift"></a>

<strong>分辨率变高时，偏移应该取多大？</strong> [§2.1](#sec-sampler-spectral)说明每个方向的定型时刻由它的方差决定，而分辨率会改变这些方差。以整幅图的平均亮度为例。设图像（或 latent 的一个通道）有 $n$ 个位置，平均亮度 $\bar x=\frac1n\sum_{j=1}^nx_j$ 在不同图像之间的方差为 $s^2$。它对应单位方向 $\boldsymbol q=\frac{1}{\sqrt n}(1,\ldots,1)^\top$ 上的坐标 $\boldsymbol q^\top\boldsymbol x=\sqrt n\,\bar x$，方差为 $\lambda=ns^2$；噪声在任何单位方向上的方差都是 $1$。同一批图像换到更高的分辨率，$s^2$ 几乎不变，$\lambda$ 却随 $n$ 成正比增大。直观地说，位置越多，对同一个亮度的带噪观测就越多，平均之后噪声越小，所以整体结构在更早的时刻就已确定。

设位置数从 $n_0$ 变为 $n$。要让平均亮度在新时刻 $t$ 的信噪比 $t^2\lambda/(1-t)^2$ 与原分辨率在 $t_0$ 时相同：

<a id="eq-resolution-shift"></a>

$$
\begin{gathered}
\frac{t^2\,ns^2}{(1-t)^2}=\frac{t_0^2\,n_0s^2}{(1-t_0)^2}
\;\Longrightarrow\;
\frac{t}{1-t}=\sqrt{\frac{n_0}{n}}\,\frac{t_0}{1-t_0},\\
t=\frac{c_{\mathrm{shift}}t_0}{1+(c_{\mathrm{shift}}-1)t_0},\qquad c_{\mathrm{shift}}=\sqrt{\frac{n_0}{n}} .
\end{gathered}
$$
第二行把 $r=c_{\mathrm{shift}}t_0/(1-t_0)$ 代入 $t=r/(1+r)$，得到的正是[时间偏移](#eq-31)。它把对数信噪比整体平移 $-\log(n/n_0)$。例如边长加倍时 $n/n_0=4$，$c_{\mathrm{shift}}=\tfrac12$，原来 $t_0=0.5$ 处的整体结构信噪比，在新分辨率下 $t=\tfrac13$ 时就达到了。若仍用原来的时间分布，网络很少在整体结构还未确定的时刻受训，采样时分给这一段的步数也偏少。

[Stable Diffusion 3](https://arxiv.org/abs/2403.03206) 由"从常数图像估计亮度"得到同一公式。它的时间以 $1$ 为噪声端，所以文中的偏移系数是这里的 $1/c_{\mathrm{shift}}$。真实图像不是常数图，公式只给出方向和大致的量级；该文在 $1024\times1024$ 下由人工偏好评测选定 $3.0$（即 $c_{\mathrm{shift}}=\tfrac13$），训练与采样都使用。

这与 §2.1 取 $c_{\mathrm{shift}}=5$ 的方向相反，因为两者照顾的方向不同：那里是减小细节方向的离散误差，要在数据端多放步数；这里是保证整体结构学得准、走得细，要在噪声端多放时刻。分辨率越高，后一项考虑越重要。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：训练时钟与推理网格是两件事</div>

换时钟同时改变两件事：训练时间的抽样分布决定网络在哪些噪声水平学得更多，推理网格决定求解器在哪些时刻调用网络。分析时间偏移的效果时，两者要分开看。

</div>

<a id="sec-10"></a>

### 3.3. 实际调试时怎样区分误差来源

把前面的分析落到调试上，常见现象的成因与对照检查如下：

| 现象 | 可能原因 | 可区分的检查 |
|---|---|---|
| 少步差，多步好 | 离散误差、网格不合适 | 固定模型和初始噪声，比较高精度参考轨迹 |
| 增加 NFE 后仍差 | 场误差、条件建模或起始分布问题 | 比较模型场与可解析玩具场；检查端点处理 |
| 换 prediction target 后变化 | 函数族、skip、有效权重同时变化 | 先做同图等价 loss 检查，再逐项改变 |
| CFG 大时出现异常 | 场外推、分布偏离、刚性增大（[第 7 章 §4](/notes/diffusion-theory/06b-conditional-guidance/#sec-cg-side-effects)） | 固定种子，联合扫描 guidance 和 NFE |
| 总训练 loss 降低却质量不升 | 时间权重、标签方差或指标不对应 | 按时间分桶并区分超额误差和不可约部分 |

<a id="sec-sde-samplers"></a>

## 4. 将反向 SDE 写成可执行的采样器

前三节都是确定性 ODE。diffusion 学到的 score 网络 $\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z,\tau)$ 有三种用法：离散化反向 SDE，离散化 probability flow ODE，或者在固定噪声层内做 Langevin 校正。三者的 drift 系数、噪声大小和时间步含义都不同，下面逐一写出。

<a id="sec-em-reverse-diffusion"></a>

### 4.1. 把反向 SDE 与 probability flow ODE 放在同一网格上

沿用[第 5 章的时间约定](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-10)：加噪网格 $0\le\tau_0<\cdots<\tau_N=T$，生成从 $\tau_{i+1}$ 走到 $\tau_i$，步长 $h_i=\tau_{i+1}-\tau_i>0$。反向 SDE 的 Euler–Maruyama 更新为

<a id="eq-reverse-em-step"></a>

$$
\begin{gathered}
\boldsymbol z_i=\boldsymbol z_{i+1}
+h_i[-\boldsymbol f(\boldsymbol z_{i+1},\tau_{i+1})
+g(\tau_{i+1})^2\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z_{i+1},\tau_{i+1})]
+g(\tau_{i+1})\sqrt{h_i}\,\boldsymbol\xi_i,\\
\boldsymbol\xi_i\sim\mathcal N(\boldsymbol0,\boldsymbol I_d),
\end{gathered}
$$
同一网格上的 probability flow ODE 的 Euler 步：score 系数减半，不加噪声。

<a id="eq-reverse-pf-step"></a>

$$
\boldsymbol z_i=\boldsymbol z_{i+1}
+h_i\left[-\boldsymbol f(\boldsymbol z_{i+1},\tau_{i+1})
+\frac12g(\tau_{i+1})^2\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z_{i+1},\tau_{i+1})\right].
$$
[Euler–Maruyama 更新](#eq-reverse-em-step)里，Brownian 增量 $\sqrt{h_i}\boldsymbol\xi_i$ 的协方差是 $h_i\boldsymbol I_d$，乘上 $g(\tau_{i+1})$ 后单步噪声协方差为 $g(\tau_{i+1})^2h_i\boldsymbol I_d$。写代码时注意两点：反向步长若写成负数 $\Delta\tau=-h_i$，噪声标准差仍取 $\sqrt{|\Delta\tau|}$；若子程序已经把 $h_i$ 乘进 drift 和标准差，就不要再乘一次。沿前向离散链反推的 reverse diffusion 采样与 VE/VP 的具体系数见[选读附录](/notes/diffusion-theory/appendix-method-recipes/#legacy-06-eq-forward-discrete-increments)。

<a id="sec-ddpm-reverse-sde-limit"></a>

### 4.2. DDPM 采样器就是这个离散步

<a id="eq-ddpm-em-unified"></a>

单步加噪方差取 $\beta_i=\beta(\tau)h$ 并令 $h\to0$，DDPM 的反向更新与上面 VP 反向 SDE 的 Euler–Maruyama 步只差 $O(h^2)$。所以 DDPM 不是另一种采样器，本章对 Euler–Maruyama 的误差分析直接适用于它。前向过程的小步对应见[第 5 章 §6.4](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-ddpm-sde-limit)，反向更新的完整展开（包括采用后验方差 $\tilde\beta_i$ 的情形）见[配方附录](/notes/diffusion-theory/appendix-method-recipes/#legacy-06-sec-ddpm-reverse-sde-limit)。

<a id="sec-predictor-corrector"></a>

### 4.3. 时间推进与固定噪声层内的采样

反向 SDE 每推进一层都有截断误差。[Score SDE](https://arxiv.org/abs/2011.13456v2)（§4.2、Appendix G）的预测—校正（predictor-corrector，PC）采样在每层多做一件事：predictor（如 Euler–Maruyama）把状态从 $\tau_{i+1}$ 推到 $\tau_i$ 后，corrector 固定 $\tau_i$，跑几步以 $p_{\tau_i}$ 为平稳分布的 MCMC，把状态的分布拉回这一层的边缘。

<a id="sec-langevin-corrector"></a>

最常用的 corrector 是 Langevin 动力学。固定 $\tau_i$，设 $p_{\tau_i}>0$ 光滑、无穷远处概率流为零。引入与扩散时钟无关的内层时间 $\varsigma\ge0$，内层状态 $\boldsymbol y_\varsigma$ 满足

<a id="eq-langevin-fixed-density"></a>

$$
\begin{gathered}
d\boldsymbol y_\varsigma
=\nabla_{\boldsymbol z}\log p_{\tau_i}(\boldsymbol y_\varsigma)d\varsigma
+\sqrt2\,d\boldsymbol w_\varsigma,\\
-\nabla\cdot[p_{\tau_i}\nabla_{\boldsymbol z}\log p_{\tau_i}]+\Delta p_{\tau_i}
=-\nabla\cdot(\nabla p_{\tau_i})+\Delta p_{\tau_i}=0.
\end{gathered}
$$
第二式把 $p_{\tau_i}$ 代入 [Fokker–Planck 方程](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-6-2)：由 $p\nabla_{\boldsymbol z}\log p=\nabla p$，右端为零，所以 $p_{\tau_i}$ 是这个 SDE 的平稳密度。取内层步长 $\Delta\varsigma>0$，用 $\boldsymbol s_{\boldsymbol\theta}(\cdot,\tau_i)$ 代替真实 score，得到不带拒绝的 Langevin 校正步：

<a id="eq-pc-langevin-corrector"></a>

$$
\boldsymbol z_i^{j+1}=\boldsymbol z_i^j
+\Delta\varsigma\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z_i^j,\tau_i)
+\sqrt{2\Delta\varsigma}\,\boldsymbol\xi_{i,j},\qquad
\boldsymbol\xi_{i,j}\sim\mathcal N(\boldsymbol0,\boldsymbol I_d).
$$
上标 $j=0,\ldots,M-1$ 是同一层内的校正步。早期 SMLD 的退火 Langevin 采样只在每层重复这个更新再换到下一层；PC 采样则把 predictor 与 corrector 交替使用。每一步 corrector 都要多调用一次网络。

<a id="sec-pc-denoising"></a>

### 4.4. 最后去噪为什么是 Tweedie 估计

$\tau\to0$ 时噪声方差趋于零，score 会发散，所以反向迭代一般停在一个小的正时刻 $\tau_{\min}$。这时的状态仍带着尺度 $b_{\tau_{\min}}$ 的噪声。怎样一步去掉它？由[线性 Gaussian 扰动核](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-linear-gaussian-kernel) $\boldsymbol z_{\tau_{\min}}=a_{\tau_{\min}}\boldsymbol x+b_{\tau_{\min}}\boldsymbol e$，边缘 score 是条件 score 的后验平均：

<a id="eq-pc-tweedie-score"></a>

$$
\boldsymbol s_{\tau_{\min}}(\boldsymbol z)
=\mathbb E_{\boldsymbol x\sim q_{\tau_{\min}}(\boldsymbol x\mid\boldsymbol z)}
\left[-\frac{\boldsymbol z-a_{\tau_{\min}}\boldsymbol x}{b_{\tau_{\min}}^2}\right] =-\frac{\boldsymbol z-a_{\tau_{\min}}\mathbb E_{\boldsymbol x\sim q_{\tau_{\min}}(\boldsymbol x\mid\boldsymbol z)}[\boldsymbol x]}{b_{\tau_{\min}}^2}.
$$
解出后验均值，再把真实 score 换成网络（或等价的 $\boldsymbol\epsilon_{\boldsymbol\theta}=-b_{\tau_{\min}}\boldsymbol s_{\boldsymbol\theta}$），得到末端去噪：

<a id="eq-pc-tweedie-denoiser"></a>

$$
\mathbb E_{\boldsymbol x\sim q_{\tau_{\min}}(\boldsymbol x\mid\boldsymbol z)}[\boldsymbol x]
=\frac{\boldsymbol z+b_{\tau_{\min}}^2\boldsymbol s_{\tau_{\min}}(\boldsymbol z)}{a_{\tau_{\min}}},\qquad \hat{\boldsymbol x}
=\frac{\boldsymbol z+b_{\tau_{\min}}^2\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z,\tau_{\min})}{a_{\tau_{\min}}}
=\frac{\boldsymbol z-b_{\tau_{\min}}\boldsymbol\epsilon_{\boldsymbol\theta}(\boldsymbol z,\tau_{\min})}{a_{\tau_{\min}}}.
$$
VE 时 $a_{\tau_{\min}}=1$，即 $\hat{\boldsymbol x}=\boldsymbol z+b_{\tau_{\min}}^2\boldsymbol s_{\boldsymbol\theta}$；VP 与 sub-VP 还要除以 $a_{\tau_{\min}}$。完整的随机采样就是：从先验出发交替做 predictor 与 corrector 直到 $\tau_{\min}$，最后用[Tweedie 去噪](#eq-pc-tweedie-denoiser)输出。原论文按信噪比设定 corrector 步长的做法见[选读附录](/notes/diffusion-theory/appendix-method-recipes/#legacy-06-sec-pc-snr)。

<a id="sec-sde-sampler-comparison"></a>

### 4.5. 比较 ODE、SDE 与 PC 时固定哪些量

probability flow ODE 也可以交给 RK45 这类自适应步长求解器：传入[反向速度函数](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-174)、初值和区间 $[T,\tau_{\min}]$，求解器按容差 `atol`、`rtol` 自己选步长。容差越紧，NFE 越多，数值解越接近这个网络定义的连续 ODE 解。

比较 ODE、SDE 与 PC 时，要固定网络权重、初始噪声、截断时刻 $\tau_{\min}$、末端去噪方式和总 NFE；Heun 的第二次调用和 corrector 的内层步都要算进 NFE。<span style="color: #B52B2B;">同一个 score 网络可以配很多采样器；要把质量变化归因清楚，需要记下时间网格、drift 中 score 的系数、单步噪声标准差、corrector 步数与末端去噪。</span>

<a id="sec-exponential-integrator"></a>

### 4.6. 指数积分器：DDIM 与 DPM-Solver

Euler 与 Heun 把整个 drift 当黑箱近似。diffusion 的 probability flow ODE 却有结构：drift 的一部分对状态线性、系数已知，未知的只有网络那一部分。把 $\boldsymbol s=-\hat{\boldsymbol e}/b_\tau$ 代入 VP 型 probability flow ODE，并记[对数信噪比](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-snr-elbo) $\eta_\tau=\log(a_\tau^2/b_\tau^2)$：

<a id="eq-pf-ode-eps"></a>

$$
\frac{d\boldsymbol z_\tau}{d\tau}
=\frac{d\log a_\tau}{d\tau}\,\boldsymbol z_\tau-\frac12\,b_\tau\frac{d\eta_\tau}{d\tau}\,\hat{\boldsymbol e}(\boldsymbol z_\tau,\tau)
.
$$
推导：线性 SDE $d\boldsymbol z_\tau=\kappa(\tau)\boldsymbol z_\tau d\tau+g(\tau)d\boldsymbol w_\tau$ 中 $\kappa=\frac{d\log a_\tau}{d\tau}$，probability flow ODE 的 drift 是 $\kappa\boldsymbol z_\tau-\frac12g^2\boldsymbol s=\kappa\boldsymbol z_\tau+\frac{g^2}{2b_\tau}\hat{\boldsymbol e}$。对[方差公式](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-linear-gaussian-kernel) $b_\tau^2=a_\tau^2\int_0^\tau a_r^{-2}g(r)^2dr$ 求导得 $\frac{db_\tau^2}{d\tau}=2\kappa b_\tau^2+g^2$，再由 $\eta_\tau=2\log a_\tau-2\log b_\tau$：
$$
\frac{g^2}{2b_\tau}
=\frac{db_\tau}{d\tau}-\frac{d\log a_\tau}{d\tau}\,b_\tau
=-\frac12b_\tau\Bigl(2\frac{d\log a_\tau}{d\tau}-\frac2{b_\tau}\frac{db_\tau}{d\tau}\Bigr)
=-\frac12b_\tau\frac{d\eta_\tau}{d\tau}.
$$
<strong>一次不划算的尝试：对整个 drift 用 Euler。</strong> 线性项的系数 $d\log a_\tau/d\tau$ 在噪声端很大，Euler 要很小的步长才跟得上，而这一项本来可以精确积分。最极端的检验是数据只有一个点 $\boldsymbol m$：精确轨迹 $\boldsymbol z_\tau=a_\tau\boldsymbol m+b_\tau\boldsymbol e$ 上 $\hat{\boldsymbol e}\equiv\boldsymbol e$ 是常数，Euler 却仍在线性项上产生 $O(h)$ 误差。

<strong>常数变易：只近似网络项。</strong> probability flow ODE 的线性部分可以精确积分，近似只需要用在网络项上。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：指数积分器的精确解</div>

<strong>定理。</strong> 在对数信噪比坐标下，VP 型 probability flow ODE 的解等于线性部分的精确缩放，加上网络项的一个加权积分。设 $\boldsymbol z_\tau$ 满足[上式](#eq-pf-ode-eps)，$\eta_\tau$ 关于 $\tau$ 严格单调，则对任意两个加噪时刻 $\tau'\to\tau$，

<a id="eq-exponential-integrator"></a>

$$
\boldsymbol z_\tau
=\frac{a_\tau}{a_{\tau'}}\boldsymbol z_{\tau'}-\frac{a_\tau}2\int_{\eta_{\tau'}}^{\eta_\tau}e^{-\eta/2}\,\hat{\boldsymbol e}(\boldsymbol z_\eta,\eta)\,d\eta.
$$
这里 $\boldsymbol z_\eta$ 指对数信噪比为 $\eta$ 的时刻的状态。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 对 $\boldsymbol z_\tau/a_\tau$ 求导，线性项消失：

<a id="eq-exponential-derivative"></a>

$$
\frac{d}{d\tau}\Bigl(\frac{\boldsymbol z_\tau}{a_\tau}\Bigr)
=-\frac{b_\tau}{2a_\tau}\frac{d\eta_\tau}{d\tau}\hat{\boldsymbol e}(\boldsymbol z_\tau,\tau)
=-\frac12e^{-\eta_\tau/2}\frac{d\eta_\tau}{d\tau}\hat{\boldsymbol e}(\boldsymbol z_\tau,\tau).
$$
再用 $b_\tau/a_\tau=e^{-\eta_\tau/2}$ 把积分变量换成 $\eta$，从 $\tau'$ 积分到 $\tau$ 并乘回 $a_\tau$，即得定理。

</div>

定理是精确的，近似只剩下"网络项在 $[\eta_{\tau'},\eta_\tau]$ 上怎样变化"。记 $h:=(\eta_\tau-\eta_{\tau'})/2$。<strong>一阶</strong>：把 $\hat{\boldsymbol e}$ 固定为起点的值，剩下的积分有闭式 $\frac12\int_{\eta_{\tau'}}^{\eta_\tau}e^{-\eta/2}d\eta=e^{-\eta_{\tau'}/2}-e^{-\eta_\tau/2}$：

<a id="eq-dpm-solver-1"></a>

$$
\boldsymbol z_\tau=\frac{a_\tau}{a_{\tau'}}\boldsymbol z_{\tau'}-b_\tau\bigl(e^{h}-1\bigr)\hat{\boldsymbol e}(\boldsymbol z_{\tau'},\tau')
=a_\tau\hat{\boldsymbol x}_{\tau'}+b_\tau\hat{\boldsymbol e}(\boldsymbol z_{\tau'},\tau'),
\qquad \hat{\boldsymbol x}_{\tau'}=\frac{\boldsymbol z_{\tau'}-b_{\tau'}\hat{\boldsymbol e}}{a_{\tau'}}.
$$
第一个等号把闭式积分乘以 $a_\tau$，并用 $a_\tau e^{-\eta_\tau/2}=b_\tau$；第二个等号用 $e^{h}=\frac{a_\tau/b_\tau}{a_{\tau'}/b_{\tau'}}$，即 $b_\tau e^{h}=\frac{a_\tau}{a_{\tau'}}b_{\tau'}$，把 $-b_\tau e^h\hat{\boldsymbol e}$ 并入 $\frac{a_\tau}{a_{\tau'}}(\boldsymbol z_{\tau'}-b_{\tau'}\hat{\boldsymbol e})=a_\tau\hat{\boldsymbol x}_{\tau'}$。

一阶指数积分器正是[确定性 DDIM](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-ddim-family)。DDIM 能走大步，是因为它精确处理了线性部分，只把网络输出当作分段常数；单点数据时网络项严格为常数，这一步对任意步长都精确。<strong>二阶（DPM-Solver-2）</strong>：先在 $\eta$ 的中点 $m$（$\eta_m=\eta_{\tau'}+h$）走一个一阶步得到 $\boldsymbol u$，再用中点的网络值走完整步：

<a id="eq-dpm-solver-2"></a>

$$
\boldsymbol u=\frac{a_m}{a_{\tau'}}\boldsymbol z_{\tau'}-b_m\bigl(e^{h/2}-1\bigr)\hat{\boldsymbol e}(\boldsymbol z_{\tau'},\tau'),\qquad
\boldsymbol z_\tau=\frac{a_\tau}{a_{\tau'}}\boldsymbol z_{\tau'}-b_\tau\bigl(e^{h}-1\bigr)\hat{\boldsymbol e}(\boldsymbol u,m).
$$
局部误差从 $O(h^2)$ 降到 $O(h^3)$，代价是每步 2 次 NFE。

<strong>多步外推：DEIS。</strong> 为了中点的网络值多付一次 NFE 不划算的话，可以复用已经算过的网络输出。[DEIS](https://arxiv.org/abs/2204.13902) 用过去 $q+1$ 个网格点 $\eta_i,\ldots,\eta_{i-q}$ 上的 $\hat{\boldsymbol e}_{i-j}:=\hat{\boldsymbol e}(\boldsymbol z_{\eta_{i-j}},\eta_{i-j})$ 做 Lagrange 插值，代替[精确解](#eq-exponential-integrator)里的网络项，再对已知核 $e^{-\eta/2}$ 精确积分：

<a id="eq-deis"></a>

$$
\begin{gathered}
\hat{\boldsymbol e}(\boldsymbol z_\eta,\eta)\approx\sum_{j=0}^{q}\Lambda_j(\eta)\,\hat{\boldsymbol e}_{i-j},\qquad
\Lambda_j(\eta)=\prod_{k\ne j}\frac{\eta-\eta_{i-k}}{\eta_{i-j}-\eta_{i-k}},\\
\boldsymbol z_\tau=\frac{a_\tau}{a_{\tau'}}\boldsymbol z_{\tau'}-\frac{a_\tau}{2}\sum_{j=0}^{q}C_j\,\hat{\boldsymbol e}_{i-j},\qquad
C_j=\int_{\eta_{\tau'}}^{\eta_\tau}e^{-\eta/2}\Lambda_j(\eta)\,d\eta .
\end{gathered}
$$
系数 $C_j$ 只依赖网格，采样前一次算好；每步只调用一次网络，局部误差 $O(h^{q+2})$。$q=0$ 时 $\Lambda_0\equiv1$，$C_0=2(e^{-\eta_{\tau'}/2}-e^{-\eta_\tau/2})$，代入 $e^{-\eta/2}=b/a$ 得 $\frac{a_\tau}{2}C_0=\frac{a_\tau b_{\tau'}}{a_{\tau'}}-b_\tau=b_\tau(e^{h}-1)$，与[一阶指数积分器](#eq-dpm-solver-1)相同。

<strong>guidance 强时为什么改为固定 $\hat{\boldsymbol x}$：DPM-Solver++。</strong> 把 $\hat{\boldsymbol e}=(\boldsymbol z-a\hat{\boldsymbol x})/b$ 代入 probability flow ODE，对 $\boldsymbol z_\tau/b_\tau$ 做同样的常数变易，并把 $\hat{\boldsymbol x}$ 固定为起点的值，得到 [DPM-Solver++](https://arxiv.org/abs/2211.01095) 的一阶形式：

<a id="eq-dpm-solver-pp-1"></a>

$$
\boldsymbol z_\tau=\frac{b_\tau}{b_{\tau'}}\boldsymbol z_{\tau'}+a_\tau\bigl(1-e^{-h}\bigr)\hat{\boldsymbol x}(\boldsymbol z_{\tau'},\tau').
$$
把 $\hat{\boldsymbol e}(\boldsymbol z_{\tau'},\tau')=(\boldsymbol z_{\tau'}-a_{\tau'}\hat{\boldsymbol x})/b_{\tau'}$ 代入 DDIM，并用 $e^{-h}=a_{\tau'}b_\tau/(b_{\tau'}a_\tau)$，可以验证它仍是 DDIM：一阶时两种写法相同，高阶时近似的对象不同。[第 7 章](/notes/diffusion-theory/06b-conditional-guidance/#sec-cg-stiffness)的 guidance 把 $\hat{\boldsymbol e}$ 放大 $w$ 倍，对 $\hat{\boldsymbol e}$ 做多项式外推会把放大后的变化继续外推；$\hat{\boldsymbol x}$ 的系数 $1-e^{-h}\in(0,1)$，而且 $\hat{\boldsymbol x}$ 可以先截断到数据范围，所以强 guidance 下外推 $\hat{\boldsymbol x}$ 更稳。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：DDIM 是三族指数积分器的公共一阶形式</div>

DDIM、DEIS（$q=0$）、DPM-Solver-1 与 DPM-Solver++ 的一阶形式是同一个更新（[Principles of Diffusion Models](https://arxiv.org/abs/2510.21890) §9.3.3、§9.4.4）。它们的区别只在高阶：DPM-Solver 在步内取中间点（单步法，每步多次 NFE），DEIS 与 DPM-Solver++(2M) 复用历史网络输出（多步法，每步 1 次 NFE），后者近似 $\hat{\boldsymbol x}$ 而非 $\hat{\boldsymbol e}$。

</div>

<a id="fig-ddim-deis"></a>



![(a) DDIM 一步把网络输出当作常数，终点与精确 ODE 轨迹之间留下离散误差；(b) DEIS 用已算过的网络输出作多项式外推，代替常数近似。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/redraw/ddim_deis.png)

<a id="sec-sampler-unified-table"></a>

### 4.7. 常用 ODE 采样器对照

这些方法近似的是同一个积分，区别在于把什么当常数、在哪个时间坐标上划网格：

| 方法 | 把什么当作分段常数 / 多项式 | 局部误差 | 每步 NFE | 常用网格 |
|---|---|---|---|---|
| Euler | 整个速度 $\boldsymbol v$ | $O(h^2)$ | 1 | $t$ 均匀 |
| Heun（EDM） | $\boldsymbol v$ 的梯形近似 | $O(h^3)$ | 2 | EDM 幂次网格（指数 7） |
| DDIM | $\hat{\boldsymbol e}$（等价于 $\hat{\boldsymbol x}$），线性部分精确 | $O(h^2)$ | 1 | $k$ 的子序列 |
| DPM-Solver-2 | $\hat{\boldsymbol e}$ 的中点近似 | $O(h^3)$ | 2 | $\eta$ 均匀 |
| DEIS（$q$ 阶） | $\hat{\boldsymbol e}$ 的 $q$ 次 Lagrange 外推 | $O(h^{q+2})$ | 1 | $\eta$ 或 $t$ 均匀 |
| DPM-Solver++（2M） | $\hat{\boldsymbol x}$ 的两步线性外推 | $O(h^3)$ | 1 | $\eta$ 均匀 |

EDM 在噪声尺度上取 $\sigma_i=\bigl(\sigma_{\max}^{1/7}+\tfrac{i}{N-1}(\sigma_{\min}^{1/7}-\sigma_{\max}^{1/7})\bigr)^7$（原文把指数 7 记作 $\rho$，本书 $\rho$ 专指时间采样密度），把大部分步数放在低噪声端；$\eta$ 均匀则按对数信噪比均分。两者都是把网格加密在轨迹弯曲、网络输出变化快的地方，和 [§3 的换时钟](#sec-8)是同一件事。

<a id="sec-sde-error-contraction"></a>

### 4.8. SDE 采样为什么能纠正早期误差

ODE 采样器能做到高阶、确定、步数少，为什么还要用 SDE？[第 5 章的 OU 例子](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-ou-reverse-variance)可以精确回答。数据为 $\mathcal N(0,\sigma^2)$，前向 $dz_\tau=-\tfrac12z_\tau d\tau+dw_\tau$，边缘方差 $V_\tau$。设生成的起点有偏差：方差是 $(1+c)V_T$ 而不是 $V_T$（有限 $T$ 或 prior 不匹配都会这样）。记反向时刻 $r$ 的方差为 $\tilde V_r$，相对误差 $R_r:=\tilde V_r/V_{T-r}$，利用 $\frac{d}{dr}V_{T-r}=V_{T-r}-1$：

<a id="eq-sde-error-contraction"></a>

$$
\begin{aligned}
\text{ODE：}\ \frac{d\tilde V_r}{dr}&=\Bigl(1-\frac1{V}\Bigr)\tilde V_r
&&\Longrightarrow\ \frac{dR_r}{dr}=\frac{(V-1)\tilde V_r-\tilde V_r(V-1)}{V^2}=0,\\
\text{SDE：}\ \frac{d\tilde V_r}{dr}&=\Bigl(1-\frac2{V}\Bigr)\tilde V_r+1
&&\Longrightarrow\ \frac{dR_r}{dr}=\frac{(V-2)\tilde V_r+V-(V-1)\tilde V_r}{V^2}=\frac{1-R_r}{V},
\end{aligned}
$$
其中 $V=V_{T-r}$，两式分别来自 drift 系数 $\tfrac12(1-1/V)$ 与 $\tfrac12-1/V$（SDE 再加单位扩散）。于是
$$
\text{ODE：}\ R_T-1=c,\qquad
\text{SDE：}\ R_T-1=c\exp\Bigl(-\int_0^T\frac{d\tau}{V_\tau}\Bigr).
$$
取 $T=5$：$\sigma=0.5$ 时衰减因子约 $1.7\times10^{-3}$，$\sigma=0.1$ 时约 $7\times10^{-5}$。起点 $10\%$ 的方差误差，ODE 原样带到终点，SDE 只剩不到 $0.02\%$。代价有两个：Euler–Maruyama 只有一阶精度，每步注入的新噪声又要靠后面的 score 收回，达到同样的误差通常比高阶 ODE 求解器需要更多步；收缩只能忘掉早期误差，修不了当前时刻 score 本身的错。EDM 的随机 churn 在 ODE 步之间注入少量噪声，就是在两者之间折中。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：SDE 会忘掉早期误差</div>

ODE 是可逆映射，任何早期误差都会被一一对应地运到终点；SDE 每一步注入的新噪声与 score 的回拉一起构成收缩，早期的误差被逐渐"忘掉"。

</div>

<a id="sec-09-10"></a>

<a id="sec-ode-distribution-error"></a>

## 5. 从轨迹误差到端点分布距离

### 5.1. 场误差控制终点的 W₂ 距离

§2 的误差界是单条轨迹的。要比较的其实是两个分布：生成分布与数据分布。确定性 ODE 没有扩散项，不能像 SDE 那样借[路径 KL](/notes/diffusion-theory/appendix-brownian/#eq-70) 比较（那需要 $g_t>0$）。但从同一个初值出发的两条轨迹，天然给出两个终点分布之间的一个 coupling，于是可以用 $W_2$ 距离。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：场误差控制终点的 W₂ 距离</div>

<strong>定理。</strong> 确定性生成的终点分布与数据分布的 $W_2$ 距离，受各时刻场的超额均方误差的加权积分控制。在[场误差传播定理](#eq-22)的条件下，记模型 ODE 的终点分布为 $p_{\boldsymbol\theta,1}$，时刻 $t$ 在真实边缘 $p_t$ 下的场均方误差为 $\bar\delta(t)^2=\mathbb E_{\boldsymbol y_t^\star\sim p_t}\|\boldsymbol v_{\boldsymbol\theta}(\boldsymbol y_t^\star,t)-\boldsymbol v_t(\boldsymbol y_t^\star)\|^2$，放大倍数 $\Gamma(t)=\exp\int_t^1L(u)du$。对任意正权重 $w(t)$，

<a id="eq-50"></a>

$$
\begin{aligned}
W_2^2(p_{\boldsymbol\theta,1},p_1)
&\le\mathbb E_{\boldsymbol y_0\sim p_0}[E(1)^2]\\
&\le\left(\int_0^1\frac{\Gamma(t)^2}{w(t)}dt\right)
\mathbb E_{\boldsymbol y_0\sim p_0}\left[\int_0^1w(t)\delta(t)^2dt\right]\\
&=\left(\int_0^1\frac{\Gamma(t)^2}{w(t)}dt\right)
\left(\int_0^1w(t)\bar\delta(t)^2dt\right).
\end{aligned}
$$
</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 由[场误差传播定理](#eq-22)，两条轨迹从同一初值出发（$E(0)=0$）时

<a id="eq-48"></a>

$$
E(1)\le\int_0^1 \Gamma(t)\delta(t)dt,\qquad \Gamma(t)=\exp\left[\int_t^1L(u)du\right].
$$
任取正权重 $w(t)$，积分内乘除 $\sqrt{w(t)}$ 后用 Cauchy–Schwarz：

<a id="eq-49"></a>

$$
\begin{aligned}
E(1)^2
&\le\left(\int_0^1\Gamma(t)\delta(t)dt\right)^2 =\left(\int_0^1\frac{\Gamma(t)}{\sqrt{w(t)}}\sqrt{w(t)}\delta(t)dt\right)^2\\&\le\left(\int_0^1\frac{\Gamma(t)^2}{w(t)}dt\right)
\left(\int_0^1w(t)\delta(t)^2dt\right).
\end{aligned}
$$
对[上式](#eq-49)两端关于初值 $\boldsymbol y_0\sim p_0$ 取期望；共享初值的终点对 $(\boldsymbol y_1^{\boldsymbol\theta},\boldsymbol y_1^\star)$ 是两个终点分布的一个 coupling，而 $W_2^2$ 是所有 coupling 下均方距离的下确界，即得定理。

</div>

注意 $\bar\delta(t)^2$ 是相对真实边缘场的超额误差，不含[第 4 章](/notes/diffusion-theory/04-learning-the-flow/#sec-1)里与参数无关的条件标签方差：CFM 损失降不到零，不影响这个界。

<a id="sec-09-11"></a>

### 5.2. W₂ 与 KL 衡量的东西不同

$W_2$ 和 KL 衡量的东西不同。先算两个各向同性 Gaussian 之间的 $W_2$：

<a id="eq-51"></a>

$$
P=\mathcal N(\boldsymbol{m},\sigma^2\boldsymbol{I}_d),\qquad Q=\mathcal N(\hat{\boldsymbol{m}},\hat\sigma^2\boldsymbol{I}_d),
$$
其中 $\sigma,\hat\sigma>0$。用同一个 $\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$ 构造配对 $\boldsymbol x=\boldsymbol m+\sigma\boldsymbol e$、$\boldsymbol y=\hat{\boldsymbol m}+\hat\sigma\boldsymbol e$，均方距离为

<a id="eq-52"></a>

$$
\begin{aligned}
\mathbb E_{\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}\|\boldsymbol{x}-\boldsymbol{y}\|^2
&=\|\boldsymbol{m}-\hat{\boldsymbol{m}}\|^2
+2(\boldsymbol{m}-\hat{\boldsymbol{m}})^\top(\sigma-\hat\sigma)\mathbb E_{\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}[\boldsymbol e]\\&\quad+(\sigma-\hat\sigma)^2\mathbb E_{\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}\|\boldsymbol e\|^2 =\|\boldsymbol{m}-\hat{\boldsymbol{m}}\|^2+d(\sigma-\hat\sigma)^2.
\end{aligned}
$$
对任意 coupling $\pi\in\Pi(P,Q)$，由 Cauchy–Schwarz（[第 8 章](/notes/diffusion-theory/07-coupling-ot-reflow/)），中心化交叉项 $\mathbb E_{(\boldsymbol x,\boldsymbol y)\sim\pi}[(\boldsymbol x-\boldsymbol m)^\top(\boldsymbol y-\hat{\boldsymbol m})]$ 至多为 $d\sigma\hat\sigma$，所以上面的同向配对已经最优：

<a id="eq-53"></a>

$$
\boxed{W_2^2(P,Q)=\|\boldsymbol{m}-\hat{\boldsymbol{m}}\|^2+d(\sigma-\hat\sigma)^2.}
$$
$W_2^2$ 就是均值距离加标准差之差。KL 则对方差退化敏感。看一维的一族 Gaussian（$c>0$）：

<a id="eq-54"></a>

$$
P_c=\mathcal N(0,c^4),\qquad Q_c=\mathcal N(c,c^4),\quad c>0.
$$
两者标准差都是 $c^2$、均值差 $c$，由[上式](#eq-53) $W_2(P_c,Q_c)=c\to0$。而由[对角 Gaussian KL](/notes/diffusion-theory/02-likelihood-and-elbo/#eq-gauss-kl)，方差相同时只剩均值项 $(\mu_1-\mu_2)^2/(2\sigma^2)$，代入 $\sigma^2=c^4$：

<a id="eq-55"></a>

$$
D_{\mathrm{KL}}(p_c\|q_c)
=\frac{(0-c)^2}{2c^4}
=\frac1{2c^2}\to\infty.
$$
方差缩小时两个分布的质量几乎不重叠，搬运距离 $W_2$ 趋于零，密度比的对数期望却发散。这也解释了分工：有正扩散的 SDE 让分布保持光滑重叠，适合用 KL 分析；确定性 ODE 自然用 $W_2$ 分析。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：W₂ 看搬运距离，KL 看密度比</div>

确定性采样的终点 $W_2$ 距离由各时刻相对真实边缘场的超额均方误差控制，与条件标签方差无关。$W_2$ 衡量搬运距离，KL 衡量密度比：两个方差很小、位置略错开的分布，$W_2$ 趋于零而 KL 发散。

</div>

<a id="sec-12"></a>

<a id="sec-training-time-allocation"></a>

## 6. 分别分配训练采样与推理步数

最后一个问题是预算：训练时在哪些时刻多抽样，推理时在哪些时刻多走步。两者优化的量不同：训练要用少量样本低方差地估计梯度，推理要用有限步精确积分一条已学好的轨迹。所以最优分配也不同。

### 6.1. 训练时间怎样抽样

先看训练。总目标是各时刻损失的加权积分：

<a id="eq-56"></a>

$$
J(\boldsymbol{\theta})=\int_0^1w(t)\,\mathbb E_{\omega\sim \mu_t}[\ell_{\boldsymbol{\theta}}(t,\omega)]\,dt,
\qquad w(t)\ge0.
$$
$w(t)\ge0$ 是时间权重，$\omega$ 是时刻 $t$ 抽取的全部训练随机量（端点样本与噪声），给定 $t$ 的抽样分布为 $\mu_t$。单样本梯度记为 $\boldsymbol g(t,\omega)=\nabla_{\boldsymbol\theta}\ell_{\boldsymbol\theta}(t,\omega)$。若按密度 $\rho(t)>0$ 抽训练时刻、再抽 $\omega\sim\mu_t$，加权梯度估计为

<a id="eq-57"></a>

$$
\hat{\boldsymbol{g}}=\frac{w(t)}{\rho(t)}\boldsymbol{g}(t,\omega).
$$
它对任意 $\rho$ 都是无偏的：

<a id="eq-58"></a>

$$
\mathbb E_{t\sim\rho(t),\ \omega\sim \mu_t}[\hat{\boldsymbol{g}}]
=\int_0^1\rho(t)\frac{w(t)}{\rho(t)}
\mathbb E_{\omega\sim \mu_t}[\boldsymbol{g}(t,\omega)]dt =\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}).
$$
均值不随 $\rho$ 变，所以最小化方差就是最小化二阶矩。记 $G(t)=\mathbb E_{\omega\sim\mu_t}\|\boldsymbol g(t,\omega)\|^2$：

<a id="eq-59"></a>

$$
\mathbb E_{t\sim\rho(t),\ \omega\sim \mu_t}\|\hat{\boldsymbol{g}}\|^2
=\int_0^1\frac{w(t)^2G(t)}{\rho(t)}dt.
$$
对 $\frac{w(t)\sqrt{G(t)}}{\sqrt{\rho(t)}}$ 与 $\sqrt{\rho(t)}$ 用 Cauchy–Schwarz，并用 $\int_0^1\rho=1$：

<a id="eq-60"></a>

$$
\left(\int_0^1w(t)\sqrt{G(t)}dt\right)^2
\le\left(\int_0^1\frac{w(t)^2G(t)}{\rho(t)}dt\right)
\left(\int_0^1\rho(t)dt\right) =\int_0^1\frac{w(t)^2G(t)}{\rho(t)}dt.
$$
等号在 $\rho(t)\propto w(t)\sqrt{G(t)}$ 时成立。归一化后（设 $0<\int_0^1w\sqrt G<\infty$），最优训练时间密度为

<a id="eq-61"></a>

$$
\boxed{\rho^\star(t)=
\frac{w(t)\sqrt{G(t)}}{\int_0^1w(u)\sqrt{G(u)}du}.}
$$
即：权重大、梯度大的时刻多抽。实际做法是把时间分桶、在线统计每桶的 $G$，再混入一点均匀分布，防止某些区间抽得太少而统计停滞；重要性权重 $w/\rho$ 只当常数乘上去，不对 $\boldsymbol\theta$ 求导。

<a id="sec-13"></a>

<a id="sec-inference-grid-allocation"></a>

### 6.2. 推理步数怎样分配

再看推理。用 $p$ 阶求解器（Euler $p=1$，Heun $p=2$），时刻 $t$ 附近步长 $h$ 时，单步截断误差（乘上后续放大因子后）约为 $K(t)h^{p+1}$，$K(t)\ge0$ 反映轨迹在这里有多弯。用步数密度 $n(t)>0$ 描述网格：$t$ 附近单位时间放约 $n(t)$ 步，步长 $h(t)\approx1/n(t)$，总步数约束为

<a id="eq-62"></a>

$$
\int_0^1n(t)dt=N.
$$
一小段 $dt$ 里有 $n(t)dt$ 步，每步误差约 $K(t)n(t)^{-(p+1)}$，合计

<a id="eq-63"></a>

$$
n(t)dt\cdot K(t)\left(\frac1{n(t)}\right)^{p+1}
=\frac{K(t)}{n(t)^p}dt.
$$
积分后得到在总步数约束下的变分问题：

<a id="eq-64"></a>

$$
\min_{n>0}\int_0^1\frac{K(t)}{n(t)^p}dt,\qquad \int_0^1n(t)dt=N.
$$
引入 Lagrange 乘子 $\lambda>0$，对 $n(t)$ 逐点求导置零：

<a id="eq-65"></a>

$$
-pK(t)n(t)^{-p-1}+\lambda=0.
$$
解出

<a id="eq-66"></a>

$$
n(t)=\left(\frac{pK(t)}{\lambda}\right)^{1/(p+1)}.
$$
代入总步数约束定出 $\lambda$（设 $0<\int_0^1K^{1/(p+1)}<\infty$），得最优步数密度：

<a id="eq-67"></a>

$$
\boxed{n^\star(t)=
\frac{N K(t)^{1/(p+1)}}{\int_0^1K(u)^{1/(p+1)}du}.}
$$
Euler 的步数密度正比于 $\sqrt{K(t)}$，$K$ 来自轨迹加速度 $\frac12\|\partial_t\boldsymbol v+\boldsymbol J_{\boldsymbol v}\boldsymbol v\|$；Heun 正比于 $K(t)^{1/3}$。$K>0$ 时累积分布 $F$ 严格递增，求逆即得网格：

<a id="eq-68"></a>

$$
F(t)=\frac1N\int_0^t n^\star(u)du,\qquad t_i=F^{-1}(i/N),\qquad i=0,\ldots,N.
$$
对照[训练密度](#eq-61)与[推理密度](#eq-67)：

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：训练与推理分别按什么分配时间</div>

训练阶段的时间重要性采样密度 $\rho^\star(t)\propto w(t)\sqrt{G(t)}$ 由参数梯度的二阶矩决定，用于降低随机梯度估计的方差；推理阶段的网格步数密度 $n^\star(t)\propto K(t)^{1/(p+1)}$ 由轨迹的高阶导数（局部截断误差系数）决定，用于减小数值积分的离散化误差。

</div>

<a id="sec-11"></a>

<a id="sec-ch6-open-problems"></a>

## 7. 留给下一章的问题

本章把采样误差拆成离散误差与场误差，并说明了每种求解器在近似什么。两个问题自然留下来：

1. <strong>生成服从条件。</strong> 本章的场都在生成无条件的数据分布。按类别或文本生成时，场里要加入条件；加强条件的常用做法（guidance）会改变被积分的场本身，本章的误差分析要在新的场上重做。
2. <strong>轨迹本身太弯。</strong> 即使场完全学准，[单高斯算例](#sec-sampler-gaussian)里独立配对的轨迹也有很大加速度，少步时离散误差大。能否换一种噪声与数据的配对，让轨迹本身更直？

[第 7 章](/notes/diffusion-theory/06b-conditional-guidance/)处理第 1 点；第 2 点见[第 8 章](/notes/diffusion-theory/07-coupling-ot-reflow/)（配对与 reflow）和[第 9 章](/notes/diffusion-theory/08-finite-step-generation/)（直接学少步映射）。
