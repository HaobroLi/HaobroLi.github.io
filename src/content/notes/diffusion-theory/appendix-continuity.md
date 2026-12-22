---
book: "diffusion-theory"
order: 18
title: "附录：连续性方程与沿轨迹求导"
group: "appendix"
prevSlug: "appendix-brownian"
prevTitle: "附录：布朗运动、Itô 积分与 Fokker–Planck 方程"
---

本附录收集第 3、4 章用到但不在正文展开的推导：§1 从质量守恒推出连续性方程；§2–§3 区分固定位置求导与沿轨迹求导，并算出沿轨迹的 log 密度变化率；§4 证明残差层可逆的条件；§5–§6 给出压缩映射原理、ODE 解的存在唯一性、Grönwall 不等式与 Liouville 公式；§7 用测试函数证明直线插值满足连续性方程。

<a id="sec-continuity-role"></a>

## 1. 从流体质量守恒到概率密度方程

为了推导连续时间 flow 下的概率密度演化规律，我们先将随速度场移动的随机样本类比为流体中的运动粒子。在一维空间中，设流体的质量密度为函数 $m:\mathbb R\times[0,1]\to[0,\infty)$，粒子运动速度为函数 $v:\mathbb R\times[0,1]\to\mathbb R$（本节先按流体力学惯例将空间坐标 $x$ 写在时间 $t$ 之前）。这里 $m(x,t)$ 表示时刻 $t$ 在位置 $x$ 附近单位长度所含的标量质量密度，区间 $[a,b]$ 内的总质量由 $m(x,t)$ 对位置 $x$ 的积分给出；$v(x,t)$ 则表示时刻 $t$ 位于 $x$ 处的粒子瞬时速度。假设流体内部既无质量源也无质量汇，且 $m$ 与 $v$ 具备求导所需的光滑性，下面我们先由固定区间边界的流入与流出平衡导出质量密度满足的偏微分方程，再将同一守恒关系应用于概率密度。

<a id="sec-1"></a>

### 1.1. 固定区间里的质量怎样守恒

<a id="sec-1-1"></a>

设一维流体粒子的位置轨迹 $y_t\in\mathbb R$ 满足由速度场 $v(x,t)$ 决定的常微分方程（ODE）：

<a id="eq-1"></a>

$$
\frac{dy_t}{dt}=v(y_t,t).
$$
任取实轴上的固定闭区间 $[a,b]$，将质量密度 $m(x,t)$ 在该区间上对位置 $x$ 积分，得到时刻 $t$ 区间 $[a,b]$ 内的总质量 $M(t)$：

<a id="sec-1-2"></a>
<a id="eq-2"></a>

$$
M(t)=\int_a^b m(x,t)\,dx.
$$
为了计算 $M(t)$ 随时间的变化率，我们先考察极短时间步长 $h>0$ 内穿过某个固定位置 $x$ 的流体质量。当 $v(x,t)>0$ 时，粒子向右运动，在时间 $[t,t+h]$ 内从左侧越过位置 $x$ 的流体微段长度约为 $v(x,t)h$，所携带的质量约为 $m(x,t)v(x,t)h$；当 $v(x,t)<0$ 时，粒子向左运动，同一乘积自动给出负的向右净流量。我们将单位时间内向右穿过位置 $x$ 的质量定义为质量通量（mass flux）$j(x,t)$：

<a id="eq-3"></a>

$$
\begin{gathered}
\Delta M_{\mathrm{cross}}(x,t;h)=m(x,t)v(x,t)h+o(h),\\
j(x,t)=\lim_{h\to0}\frac{\Delta M_{\mathrm{cross}}(x,t;h)}{h}=m(x,t)v(x,t).
\end{gathered}
$$
由于固定区间 $[a,b]$ 内部没有质量生成或湮灭，区间内总质量 $M(t)$ 的改变完全来自左右两个端点 $x=a$ 与 $x=b$ 处的通量差：左端点 $x=a$ 处向右的通量 $j(a,t)$ 进入区间，右端点 $x=b$ 处向右的通量 $j(b,t)$ 离开区间。写出短时间 $h$ 内的质量增量并除以 $h$ 取 $h\to 0$ 的极限，可得：

<a id="eq-4"></a>

$$
\begin{gathered}
M(t+h)-M(t)=h[j(a,t)-j(b,t)]+o(h),\\
\underbrace{\frac{dM(t)}{dt}}_{\text{区间内质量的变化率}}
=\underbrace{j(a,t)-j(b,t)}_{\text{左端流入减右端流出}}.
\end{gathered}
$$
接下来我们将上式左右两端同时改写为区间 $[a,b]$ 上的空间积分。左端在固定积分限 $[a,b]$ 下将时间导数移入积分号内，化为 $\frac{\partial m(x,t)}{\partial t}$ 的积分；右端则应用微积分基本定理，将端点通量差 $j(a,t)-j(b,t)$ 写为空间偏导数 $-\frac{\partial j(x,t)}{\partial x}$ 在 $[a,b]$ 上的积分。令两端相等并移项合并可得：

<a id="eq-5"></a>

<a id="eq-6"></a>

<a id="eq-7"></a>

$$
\begin{gathered}
\frac{dM(t)}{dt}=\int_a^b\frac{\partial m(x,t)}{\partial t}\,dx,\\
j(a,t)-j(b,t)=-\int_a^b\frac{\partial j(x,t)}{\partial x}\,dx,\\
\begin{aligned}
\int_a^b\frac{\partial m(x,t)}{\partial t}\,dx
&=-\int_a^b\frac{\partial j(x,t)}{\partial x}\,dx,\\
\int_a^b\left[\frac{\partial m(x,t)}{\partial t}
 +\frac{\partial j(x,t)}{\partial x}\right]dx&=0.
\end{aligned}
\end{gathered}
$$
由于上式对任意闭区间 $[a,b]\subseteq\mathbb R$ 均成立，且被积函数连续（若在某点非零，则可在该点附近取足够小的区间使积分严格非零），被积函数必在全空间恒等于零。代入通量表达式 $j(x,t)=m(x,t)v(x,t)$，即得一维质量守恒的连续性方程（continuity equation）：

<a id="eq-mass-continuity"></a>

$$
\boxed{\frac{\partial m(x,t)}{\partial t}=-\frac{\partial}{\partial x}[m(x,t)v(x,t)].}
$$
<span style="color: #B52B2B;">我们用密度与速度的乘积 $m(x,t)v(x,t)$ 度量单位时间穿过位置 $x$ 的质量通量，再用左端流入减右端流出确定区间内的质量变化率；右端空间导数前的负号表明，当右端流出的质量大于左端流入的质量时，该位置附近的局部密度随时间下降。</span>

<a id="sec-probability-continuity"></a>
### 1.2. 用同一个守恒关系描述概率密度

现在将整批随机样本看作总概率质量恒为 $1$ 的粒子群。记时刻 $t$ 随机状态 $y_t$ 的概率密度为 $p(x,t)$（简写为 $p_t(x)$），速度场记为 $v_t(x):=v(x,t)$。当初始状态 $y_0\sim p_0(x)$ 沿 ODE $\frac{dy_t}{dt}=v_t(y_t)$ 演化时，时刻 $t$ 状态落入区间 $[a,b]$ 的概率为 $\Pr_{y_t\sim p_t(x)}(a\le y_t\le b)=\int_a^b p(x,t)\,dx$。由于每条样本轨迹都是连续曲线，样本只能通过区间端点 $a$ 和 $b$ 进出 $[a,b]$，将质量守恒中的 $m(x,t)$ 替换为概率密度 $p(x,t)$，即得一维概率密度的连续性方程：

<a id="eq-probability-continuity"></a>
<a id="eq-8"></a>

$$
\begin{gathered}
\frac{d}{dt}\int_a^b p(x,t)\,dx=p(a,t)v(a,t)-p(b,t)v(b,t),\\
\frac{\partial p(x,t)}{\partial t}=-\frac{\partial}{\partial x}[p(x,t)v(x,t)],\\
\partial_t p_t=-\partial_x(p_tv_t).
\end{gathered}
$$
我们用两个简单的一维速度场检验该方程。首先取常数速度场 $v_t(x)=c$（$c\in\mathbb R$），代入[一维概率连续性方程](#eq-probability-continuity)可得：

<a id="eq-49"></a>

$$
\partial_t p_t=-c\,\partial_x p_t.
$$
此时样本轨迹为匀速平移 $y_t=y_0+ct$，对应的密度函数为 $p_t(x)=p_0(x-ct)$：对 $t$ 求偏导得 $-c\left.\frac{dp_0(u)}{du}\right|_{u=x-ct}$，对 $x$ 求偏导得 $\left.\frac{dp_0(u)}{du}\right|_{u=x-ct}$，代入上式左右两端完全相等，密度图像随时间作整体平移而形状不变。

再取向原点线性收缩的速度场 $v_t(x)=-\kappa x$（常数 $\kappa>0$），代入[一维概率连续性方程](#eq-probability-continuity)并按乘积求导法则展开：

<a id="eq-50"></a>

$$
\partial_t p_t
=\kappa\,\partial_x(xp_t) =\kappa p_t+\kappa x\,\partial_xp_t.
$$
该 ODE 的样本轨迹为 $y_t=e^{-\kappa t}y_0$，由一维换元公式可知时刻 $t$ 的密度为 $p_t(x)=e^{\kappa t}p_0(e^{\kappa t}x)$。随着时间推进，所有样本向原点聚拢，密度分布宽度变窄而峰值按 $e^{\kappa t}$ 升高。若沿轨迹代入 $x=y_t$，则对数密度为 $\log p_t(y_t)=\kappa t+\log p_0(y_0)$，其关于时间的全导数为 $\frac{d}{dt}\log p_t(y_t)=\kappa=-\partial_x v_t(y_t)$；[第 3 节沿轨迹的密度变化率](#eq-31)将把这一关系推广到任意 $d$ 维光滑速度场。

<a id="sec-1-3"></a>

### 1.3. 多维区域的质量与概率守恒

将上述推导推广到 $d$ 维空间 $\mathbb R^d$。设多维质量密度为 $m:\mathbb R^d\times[0,1]\to[0,\infty)$，多维速度场为 $\boldsymbol v:\mathbb R^d\times[0,1]\to\mathbb R^d$。任取空间中固定且具有光滑边界 $\partial\Omega$ 的有界区域 $\Omega\subseteq\mathbb R^d$，记边界微元 $dS$ 处的单位外法向量为 $\boldsymbol n\in\mathbb R^d$。由于内积 $\boldsymbol v(\boldsymbol x,t)\cdot\boldsymbol n>0$ 对应流体向区域外部流出，区域 $\Omega$ 内总质量的时间变化率等于边界向外质量通量的负面积分：

<a id="eq-9"></a>

$$
\frac{d}{dt}\int_\Omega m(\boldsymbol x,t)\,d\boldsymbol x
=-\int_{\partial\Omega}m(\boldsymbol x,t)\boldsymbol v(\boldsymbol x,t)\cdot\boldsymbol n\,dS.
$$
对左端在固定区域 $\Omega$ 内求时间偏导，对右端应用多元微积分的散度定理（Gauss 公式）将边界面积分化为区域 $\Omega$ 上的散度体积分，并移项合并可得：

<a id="eq-10"></a>

$$
\begin{aligned}
\int_\Omega\frac{\partial m(\boldsymbol x,t)}{\partial t}\,d\boldsymbol x
&=-\int_\Omega\nabla\cdot[m(\boldsymbol x,t)\boldsymbol v(\boldsymbol x,t)]\,d\boldsymbol x,\\
\int_\Omega\left[\frac{\partial m(\boldsymbol x,t)}{\partial t}+\nabla\cdot[m(\boldsymbol x,t)\boldsymbol v(\boldsymbol x,t)]\right]d\boldsymbol x&=0.
\end{aligned}
$$
由区域 $\Omega$ 的任意性及被积函数的连续性，被积函数必处处为零。将同一守恒定律应用于[正文定义的概率密度函数](/notes/diffusion-theory/03-ode-and-density/#sec-flow-definition) $p:[0,1]\times\mathbb R^d\to[0,\infty)$（其中 $P_t(A)=\int_A p(t,\boldsymbol x)\,d\boldsymbol x$，时间切片记作 $p_t(\boldsymbol x):=p(t,\boldsymbol x)$），即得多维质量密度与概率密度的连续性方程：

<a id="eq-11"></a>

$$
\begin{gathered}
\frac{\partial m(\boldsymbol x,t)}{\partial t}=-\nabla\cdot[m(\boldsymbol x,t)\boldsymbol v(\boldsymbol x,t)],\\
\boxed{\partial_t p_t=-\nabla\cdot(p_t\boldsymbol v_t).}
\end{gathered}
$$
<a id="sec-2"></a>

## 2. 固定位置求导与沿轨迹求导

[连续性方程](#eq-11)左端的偏导数 $\partial_t p_t(\boldsymbol x)$ 是在固定空间位置 $\boldsymbol x$ 处观察密度随时间的变化；而在计算生成模型的对数似然时，我们需要追踪同一个样本沿 ODE 轨迹 $\boldsymbol y_t$ 运动过程中所处位置的密度变化，此时查询位置 $\boldsymbol y_t$ 本身也随时间 $t$ 移动。为了将这两种导数明确区分并建立联系，我们考察一般的可微标量函数 $F:[0,1]\times\mathbb R^d\to\mathbb R$，记其关于空间坐标的梯度为 $\nabla_{\boldsymbol x}F(t,\boldsymbol x)\in\mathbb R^d$。

对于任意固定的空间位置 $\boldsymbol a\in\mathbb R^d$，偏导数 $\partial_t F(t,\boldsymbol a)$ 将空间自变量固定为 $\boldsymbol a$，仅对第一个自变量 $t$ 求导；而沿可微轨迹 $t\mapsto\boldsymbol y_t$ 的全导数 $\frac{d}{dt}F(t,\boldsymbol y_t)$ 则同时计入时间自变量 $t$ 的推进与空间查询点 $\boldsymbol y_t$ 的移动。

我们先通过一个不显含时间 $t$ 的一维函数 $F(t,x)=x^2$ 说明两者的差异。设样本以常数速度 $v=1$ 运动，轨迹为 $y_t=y_0+t$。若将空间查询位置固定为常数 $x=a$，由于 $F(t,a)=a^2$ 不随 $t$ 改变，固定位置的时间偏导数为零：

<a id="eq-51"></a>

$$
\partial_tF(t,a)=0.
$$
若沿着移动轨迹 $y_t$ 观察函数值 $F(t,y_t)=y_t^2$，则由于查询位置 $y_t$ 随时间不断增大，全导数为

<a id="eq-52"></a>

$$
\frac{d}{dt}F(t,y_t)
=2y_t\frac{dy_t}{dt} =2y_t.
$$
在这个例子中，函数值的变化完全源于查询位置 $y_t$ 的移动。对于同时依赖时间 $t$ 与位置 $\boldsymbol x$ 的一般光滑函数 $F(t,\boldsymbol x)$ 及可微轨迹 $\boldsymbol y_t$，我们可以将短时间步长 $h$ 内的总增量 $F(t+h,\boldsymbol y_{t+h})-F(t,\boldsymbol y_t)$ 拆分为“固定位置变时间”与“固定时间变位置”两项之和：

<a id="eq-12"></a>

$$
\begin{aligned}
&F(t+h,\boldsymbol{y}_{t+h})-F(t,\boldsymbol{y}_t)\\
&=\underbrace{F(t+h,\boldsymbol{y}_{t+h})-F(t,\boldsymbol{y}_{t+h})}_{\text{位置暂时固定，改变时间}}\\
&\quad+\underbrace{F(t,\boldsymbol{y}_{t+h})-F(t,\boldsymbol{y}_t)}_{\text{时间暂时固定，改变位置}}.
\end{aligned}
$$
第一项除以 $h$ 并令 $h\to 0$，由轨迹的连续性 $\boldsymbol y_{t+h}\to\boldsymbol y_t$ 及偏导数 $\partial_t F$ 的连续性，收敛到 $\partial_t F(t,\boldsymbol y_t)$。第二项固定时刻 $t$ 对空间位置作一阶 Taylor 展开：

<a id="eq-13"></a>

$$
F(t,\boldsymbol{y}_{t+h})-F(t,\boldsymbol{y}_t)
=\nabla_{\boldsymbol{x}}F(t,\boldsymbol{y}_t)^\top(\boldsymbol{y}_{t+h}-\boldsymbol{y}_t)+o(\|\boldsymbol{y}_{t+h}-\boldsymbol{y}_t\|).
$$
再将可微轨迹的一阶展开

<a id="eq-14"></a>

$$
\boldsymbol{y}_{t+h}-\boldsymbol{y}_t=h\frac{d}{dt}\boldsymbol{y}_t+o(h),
$$
代入上式，两边同除以 $h$ 并令 $h\to 0$，第二项收敛到 $\nabla_{\boldsymbol x}F(t,\boldsymbol y_t)^\top\frac{d}{dt}\boldsymbol y_t$。将两项极限相加，即得沿轨迹求导的多元链式法则（流体力学中也称物质导数）：

<a id="eq-15"></a>

$$
\boxed{\frac{d}{dt}F(t,\boldsymbol{y}_t)
=\partial_tF(t,\boldsymbol{y}_t)+\left(\frac{d}{dt}\boldsymbol{y}_t\right)^{\!\top}\nabla_{\boldsymbol{x}}F(t,\boldsymbol{y}_t).}
$$
<span style="color: #B52B2B;">在链式法则中，$\partial_t F(t,\boldsymbol y_t)$ 表示先将空间坐标 $\boldsymbol x$ 视为固定常数对时间 $t$ 求偏导函数 $\partial_t F(t,\boldsymbol x)$，求导完成后再代入当前轨迹位置 $\boldsymbol x=\boldsymbol y_t$；位置 $\boldsymbol y_t$ 随时间移动所引起的变化则由后一项内积 $\left(\frac{d}{dt}\boldsymbol y_t\right)^\top\nabla_{\boldsymbol x}F(t,\boldsymbol y_t)$ 单独给出。</span>

<a id="sec-4"></a>

## 3. 沿轨迹的密度变化率

现在我们将[沿轨迹求导的链式法则](#eq-15)与[多维连续性方程](#eq-11)结合，推导对数概率密度 $F(t,\boldsymbol x)=\log p_t(\boldsymbol x)$ 沿 ODE 轨迹 $\frac{d}{dt}\boldsymbol y_t=\boldsymbol v_t(\boldsymbol y_t)$ 的时间变化率（假设在所考察区域上 $p_t(\boldsymbol x)>0$ 且 $p_t,\boldsymbol v_t$ 连续可微）。首先按乘积求导法则将散度 $\nabla\cdot(p_t\boldsymbol v_t)$ 展开为空间梯度 $\nabla p_t$ 与速度散度 $\nabla\cdot\boldsymbol v_t$ 两项：

<a id="eq-28"></a>

$$
\begin{aligned}
\nabla\cdot(p_t\boldsymbol v_t)
&=\sum_i\frac{\partial(p_tv_{t,i})}{\partial x_i}\\
&=\sum_i\left[\frac{\partial p_t}{\partial x_i}v_{t,i}
+p_t\frac{\partial v_{t,i}}{\partial x_i}\right]\\
&=\boldsymbol v_t^\top\nabla p_t+p_t\nabla\cdot\boldsymbol v_t.
\end{aligned}
$$
将其代入[连续性方程](#eq-11) $\partial_t p_t=-\nabla\cdot(p_t\boldsymbol v_t)$，可得固定位置处的密度时间偏导数：

<a id="eq-29"></a>

$$
\partial_t p_t=-\boldsymbol{v}_t^\top\nabla p_t-p_t\nabla\cdot \boldsymbol{v}_t.
$$
在 $p_t(\boldsymbol x)>0$ 处将等式两端同除以 $p_t$，利用对数导数恒等式 $\frac{1}{p_t}\frac{\partial p_t}{\partial t}=\frac{\partial\log p_t}{\partial t}$ 与 $\frac{\nabla p_t}{p_t}=\nabla\log p_t$，可得对数密度在固定空间位置处的时间偏导数：

<a id="eq-30"></a>

$$
\begin{gathered}
\frac{1}{p_t}\frac{\partial p_t}{\partial t}
=-\boldsymbol v_t^\top\frac{\nabla p_t}{p_t}-\nabla\cdot\boldsymbol v_t,\\
\frac{\partial\log p_t}{\partial t}
=-\boldsymbol v_t^\top\nabla\log p_t-\nabla\cdot\boldsymbol v_t.
\end{gathered}
$$
最后，对满足 $\frac{d}{dt}\boldsymbol y_t=\boldsymbol v_t(\boldsymbol y_t)$ 的样本轨迹应用[链式法则](#eq-15)，将上式代入 $\partial_t\log p_t(\boldsymbol y_t)$：

<a id="eq-31"></a>

$$
\begin{aligned}
\frac{d}{dt}\log p_t(\boldsymbol{y}_t)
&=\partial_t\log p_t(\boldsymbol{y}_t)+\boldsymbol{v}_t(\boldsymbol{y}_t)^\top\nabla\log p_t(\boldsymbol{y}_t)\\&=-\boldsymbol{v}_t(\boldsymbol{y}_t)^\top\nabla\log p_t(\boldsymbol{y}_t)-\nabla\cdot \boldsymbol{v}_t(\boldsymbol{y}_t)\\&\quad+\boldsymbol{v}_t(\boldsymbol{y}_t)^\top\nabla\log p_t(\boldsymbol{y}_t)\\&=-\nabla\cdot \boldsymbol{v}_t(\boldsymbol{y}_t).
\end{aligned}
$$
上式中代表概率密度整体平移的输运项 $\pm\boldsymbol v_t(\boldsymbol y_t)^\top\nabla\log p_t(\boldsymbol y_t)$ 恰好正负抵消，沿轨迹的对数密度变化率仅取决于当前位置处速度场的散度 $-\nabla\cdot\boldsymbol v_t(\boldsymbol y_t)$。[正文第 4.1 节的 Gaussian 算例](/notes/diffusion-theory/03-ode-and-density/#sec-3)逐项验证了这一抵消过程，[正文第 3.1 节的短时变量替换推导](/notes/diffusion-theory/03-ode-and-density/#sec-cnf-density)则从雅可比行列式的一阶展开导出了完全相同的公式。

<a id="sec-residual-invertibility"></a>

## 4. 残差层的可逆性

[第 3 章 §1.6](/notes/diffusion-theory/03-ode-and-density/#sec-residual-limit) 用到残差层 $\boldsymbol z\mapsto\boldsymbol z+h\boldsymbol v(\boldsymbol z)$ 在 $hL<1$ 时可逆。本节给出完整证明，并说明不动点迭代的收敛速度；用到的压缩映射原理见 [§5](#sec-ode-tools)。时间变量在这里不起作用，所以省略 $\boldsymbol v_{t_{k-1}}$ 的下标；$\|\cdot\|$ 是 Euclid 范数。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：残差层的可逆性</div>

<strong>定理。</strong> 设 $\boldsymbol v:\mathbb R^d\to\mathbb R^d$ 全局 Lipschitz，常数为 $L$，即对任意 $\boldsymbol z_1,\boldsymbol z_2\in\mathbb R^d$ 有 $\|\boldsymbol v(\boldsymbol z_1)-\boldsymbol v(\boldsymbol z_2)\|\le L\|\boldsymbol z_1-\boldsymbol z_2\|$。取步长 $h>0$ 满足 $hL<1$，定义残差映射 $\boldsymbol T(\boldsymbol z)=\boldsymbol z+h\boldsymbol v(\boldsymbol z)$。则：

1. $\boldsymbol T$ 是 $\mathbb R^d$ 到自身的双射；
2. 逆映射 Lipschitz，常数不超过 $1/(1-hL)$；
3. 对任意 $\boldsymbol y$ 与任意初值 $\boldsymbol z^{(0)}$，迭代 $\boldsymbol z^{(n+1)}=\boldsymbol y-h\boldsymbol v(\boldsymbol z^{(n)})$ 收敛到 $\boldsymbol T^{-1}(\boldsymbol y)$，误差满足

<a id="eq-residual-fixed-point-rate"></a>

$$
\|\boldsymbol z^{(n)}-\boldsymbol T^{-1}(\boldsymbol y)\|\le(hL)^n\,\|\boldsymbol z^{(0)}-\boldsymbol T^{-1}(\boldsymbol y)\|;
$$
4. 若 $\boldsymbol v$ 还连续可微，则处处有 $\det(\boldsymbol I_d+h\boldsymbol J_{\boldsymbol v}(\boldsymbol z))>0$。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> <strong>单射与逆的 Lipschitz 常数。</strong> 对任意 $\boldsymbol z_1,\boldsymbol z_2$，由三角不等式与 Lipschitz 条件，

<a id="eq-residual-lower-bound"></a>

$$
\begin{aligned}
\|\boldsymbol T(\boldsymbol z_1)-\boldsymbol T(\boldsymbol z_2)\|
&=\|(\boldsymbol z_1-\boldsymbol z_2)+h(\boldsymbol v(\boldsymbol z_1)-\boldsymbol v(\boldsymbol z_2))\|\\
&\ge\|\boldsymbol z_1-\boldsymbol z_2\|-h\|\boldsymbol v(\boldsymbol z_1)-\boldsymbol v(\boldsymbol z_2)\|
&&(\|\boldsymbol a+\boldsymbol b\|\ge\|\boldsymbol a\|-\|\boldsymbol b\|)\\
&\ge(1-hL)\|\boldsymbol z_1-\boldsymbol z_2\|.
\end{aligned}
$$
$1-hL>0$，所以 $\boldsymbol z_1\ne\boldsymbol z_2$ 时像不相同，$\boldsymbol T$ 是单射。把 $\boldsymbol z_i=\boldsymbol T^{-1}(\boldsymbol y_i)$ 代入，得 $\|\boldsymbol T^{-1}(\boldsymbol y_1)-\boldsymbol T^{-1}(\boldsymbol y_2)\|\le\|\boldsymbol y_1-\boldsymbol y_2\|/(1-hL)$，即结论 2。

<strong>满射。</strong> 固定 $\boldsymbol y$，令 $\boldsymbol G(\boldsymbol z)=\boldsymbol y-h\boldsymbol v(\boldsymbol z)$。$\boldsymbol T(\boldsymbol z)=\boldsymbol y$ 等价于 $\boldsymbol z=\boldsymbol G(\boldsymbol z)$，所以只需证明 $\boldsymbol G$ 有不动点。$\boldsymbol G$ 是压缩映射：

<a id="eq-residual-contraction"></a>

$$
\|\boldsymbol G(\boldsymbol z_1)-\boldsymbol G(\boldsymbol z_2)\|=h\|\boldsymbol v(\boldsymbol z_1)-\boldsymbol v(\boldsymbol z_2)\|\le hL\,\|\boldsymbol z_1-\boldsymbol z_2\|.
$$
由[压缩映射原理](#lem-contraction)（取完备空间 $\mathbb R^d$，压缩常数 $q=hL<1$），$\boldsymbol G$ 有唯一不动点 $\boldsymbol z^\star$，且从任意初值出发的迭代都收敛到它，即 $\boldsymbol T(\boldsymbol z^\star)=\boldsymbol y$。

<strong>收敛速度。</strong> $\boldsymbol z^\star=\boldsymbol T^{-1}(\boldsymbol y)$ 是不动点，用[压缩性](#eq-residual-contraction)得 $\|\boldsymbol z^{(n+1)}-\boldsymbol z^\star\|=\|\boldsymbol G(\boldsymbol z^{(n)})-\boldsymbol G(\boldsymbol z^\star)\|\le q\|\boldsymbol z^{(n)}-\boldsymbol z^\star\|$，递推即得[误差界](#eq-residual-fixed-point-rate)。

<strong>行列式为正。</strong> $\boldsymbol v$ 可微且 Lipschitz 时，对任意单位向量 $\boldsymbol u$ 有 $\|\boldsymbol J_{\boldsymbol v}(\boldsymbol z)\boldsymbol u\|=\lim_{\varepsilon\to0}\|\boldsymbol v(\boldsymbol z+\varepsilon\boldsymbol u)-\boldsymbol v(\boldsymbol z)\|/\varepsilon\le L$，所以 $\boldsymbol J_{\boldsymbol v}$ 的每个（可能为复数的）特征值 $\lambda$ 满足 $|\lambda|\le L$。$\boldsymbol I_d+sh\boldsymbol J_{\boldsymbol v}$ 的特征值是 $1+sh\lambda$，对 $s\in[0,1]$ 有 $|sh\lambda|\le hL<1$，故特征值不为零，行列式不为零。行列式关于 $s$ 连续、$s=0$ 时等于 $1$，且中途从不为零，所以 $s=1$ 时仍为正。

</div>

由[误差界](#eq-residual-fixed-point-rate)，要把误差缩小到初始的 $\varepsilon$ 倍，需要 $n\ge\log\varepsilon/\log(hL)$ 次迭代。取 $\varepsilon=10^{-6}$，$hL=0.1,\ 0.5,\ 0.9$ 分别需要 6、20、132 次，即第 3 章 §1.6 所用的数字。$hL\to1$ 时迭代次数发散，步长越小，求逆越快。条件 $hL<1$ 是充分而非必要的：它保证任意满足 Lipschitz 条件的网络都可逆，而不对网络结构做任何要求。

<a id="sec-ode-tools"></a>

## 5. 常微分方程的三个工具

正文多处用到三个常微分方程的基本结果：残差层求逆用到压缩映射原理（[第 3 章 §1.6](/notes/diffusion-theory/03-ode-and-density/#sec-residual-limit)），flow 可逆用到解的存在唯一性与对初值的可微性（[第 3 章 §2.2](/notes/diffusion-theory/03-ode-and-density/#sec-flow-invertibility)），误差分析用到 Grönwall 不等式（[第 6 章 §2](/notes/diffusion-theory/06-sampling-and-error/#sec-5)）。本节把它们写成引理。

<a id="lem-contraction"></a>

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：压缩映射原理</div>

<strong>定理。</strong> 设 $(X,\rho)$ 是完备度量空间，映射 $\boldsymbol G:X\to X$ 满足：存在常数 $q\in[0,1)$，对任意 $a,b\in X$ 有 $\rho(\boldsymbol G(a),\boldsymbol G(b))\le q\,\rho(a,b)$。则 $\boldsymbol G$ 有唯一不动点 $a^\star$；对任意初值 $a^{(0)}$，迭代 $a^{(n+1)}=\boldsymbol G(a^{(n)})$ 收敛到 $a^\star$，且 $\rho(a^{(n)},a^\star)\le q^n\rho(a^{(0)},a^\star)$。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 相邻迭代的距离满足 $\rho(a^{(n+1)},a^{(n)})\le q^n\rho(a^{(1)},a^{(0)})$，所以对 $n<m$，

<a id="eq-contraction-cauchy"></a>

$$
\rho(a^{(m)},a^{(n)})\le\sum_{k=n}^{m-1}q^k\rho(a^{(1)},a^{(0)})\le\frac{q^n}{1-q}\rho(a^{(1)},a^{(0)})
\qquad(\text{三角不等式；几何级数}).
$$
右端随 $n\to\infty$ 趋于零，序列是 Cauchy 列，由完备性收敛到某个 $a^\star$。$\boldsymbol G$ 满足压缩条件，因而连续，对 $a^{(n+1)}=\boldsymbol G(a^{(n)})$ 两边取极限得 $a^\star=\boldsymbol G(a^\star)$。若另有不动点 $b^\star$，则 $\rho(a^\star,b^\star)=\rho(\boldsymbol G(a^\star),\boldsymbol G(b^\star))\le q\rho(a^\star,b^\star)$，只能 $\rho(a^\star,b^\star)=0$。最后 $\rho(a^{(n+1)},a^\star)=\rho(\boldsymbol G(a^{(n)}),\boldsymbol G(a^\star))\le q\rho(a^{(n)},a^\star)$，递推即得误差界。

</div>

<a id="lem-ode-existence"></a>

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：ODE 解的全局存在唯一性与对初值的可微性</div>

<strong>定理。</strong> 设速度场 $\boldsymbol v:\mathbb R^d\times[0,1]\to\mathbb R^d$ 连续，且关于空间变量对时间一致地全局 Lipschitz：存在常数 $L$，对所有 $t$ 与 $\boldsymbol z_1,\boldsymbol z_2$ 有 $\|\boldsymbol v(\boldsymbol z_1,t)-\boldsymbol v(\boldsymbol z_2,t)\|\le L\|\boldsymbol z_1-\boldsymbol z_2\|$。则：

1. 对任意起始时刻 $s\in[0,1]$ 与起点 $\boldsymbol z\in\mathbb R^d$，初值问题 $\frac{d}{dt}\boldsymbol y_t=\boldsymbol v(\boldsymbol y_t,t)$、$\boldsymbol y_s=\boldsymbol z$ 在整个 $[0,1]$ 上有唯一连续可微解；
2. 若 $\nabla_{\boldsymbol z}\boldsymbol v$ 也连续，则区间映射 $\boldsymbol\phi_{t\leftarrow s}(\boldsymbol z):=\boldsymbol y_t$ 对 $\boldsymbol z$ 连续可微，其 Jacobian $\boldsymbol M_t:=\nabla_{\boldsymbol z}\boldsymbol\phi_{t\leftarrow s}(\boldsymbol z)$ 满足变分方程 $\frac{d}{dt}\boldsymbol M_t=\nabla_{\boldsymbol z}\boldsymbol v(\boldsymbol y_t,t)\,\boldsymbol M_t$，$\boldsymbol M_s=\boldsymbol I_d$。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 结论 1：初值问题等价于积分方程 $\boldsymbol y_t=\boldsymbol z+\int_s^t\boldsymbol v(\boldsymbol y_r,r)\,dr$。在连续函数空间 $X=C([0,1];\mathbb R^d)$ 上定义映射 $(\boldsymbol G\boldsymbol y)_t=\boldsymbol z+\int_s^t\boldsymbol v(\boldsymbol y_r,r)\,dr$，并取加权距离 $\rho_\lambda(\boldsymbol y,\tilde{\boldsymbol y})=\sup_{t\in[0,1]}e^{-\lambda|t-s|}\|\boldsymbol y_t-\tilde{\boldsymbol y}_t\|$，$\lambda=2L$。它与上确界距离只差有界因子 $e^{\pm\lambda}$，所以 $(X,\rho_\lambda)$ 完备。对任意 $t$，

<a id="eq-picard-contraction"></a>

$$
\begin{aligned}
\|(\boldsymbol G\boldsymbol y)_t-(\boldsymbol G\tilde{\boldsymbol y})_t\|
&\le\Bigl|\int_s^tL\|\boldsymbol y_r-\tilde{\boldsymbol y}_r\|\,dr\Bigr|
\le L\,\rho_\lambda(\boldsymbol y,\tilde{\boldsymbol y})\Bigl|\int_s^te^{\lambda|r-s|}dr\Bigr|\\
&\le\frac{L}{\lambda}e^{\lambda|t-s|}\rho_\lambda(\boldsymbol y,\tilde{\boldsymbol y}).
\end{aligned}
$$
两边乘 $e^{-\lambda|t-s|}$ 再对 $t$ 取上确界，得 $\rho_\lambda(\boldsymbol G\boldsymbol y,\boldsymbol G\tilde{\boldsymbol y})\le\frac12\rho_\lambda(\boldsymbol y,\tilde{\boldsymbol y})$。由[压缩映射原理](#lem-contraction)，积分方程在 $[0,1]$ 上有唯一连续解；被积函数连续，所以解连续可微。

结论 2 是常微分方程对初值可微依赖的标准结果：形式上对积分方程关于 $\boldsymbol z$ 求导即得变分方程，严格证明需要估计差商的一致收敛，见常微分方程教材（如 Hartman，*Ordinary Differential Equations*，第 V 章）。

</div>

<a id="lem-gronwall"></a>

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：Grönwall 不等式</div>

<strong>定理。</strong> 设 $e,L,\delta:[0,1]\to[0,\infty)$，$L,\delta$ 可积，$e$ 连续且几乎处处可导，满足 $\frac{d}{dt}e(t)\le L(t)e(t)+\delta(t)$。则对任意 $t\in[0,1]$，

<a id="eq-gronwall"></a>

$$
e(t)\le e^{\int_0^tL(r)dr}e(0)+\int_0^te^{\int_r^tL(u)du}\delta(r)\,dr .
$$
</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 令积分因子 $M(t)=\exp[-\int_0^tL(r)dr]>0$，则 $\frac{d}{dt}[M(t)e(t)]=M(t)\bigl(\frac{d}{dt}e(t)-L(t)e(t)\bigr)\le M(t)\delta(t)$。从 $0$ 积分到 $t$ 得 $M(t)e(t)\le e(0)+\int_0^tM(r)\delta(r)\,dr$，两边除以 $M(t)$ 即得结论。

</div>

<a id="sec-flow-jacobian-volume"></a>

## 6. 完整 flow 的 Jacobian：Liouville 公式

[第 3 章 §3.2](/notes/diffusion-theory/03-ode-and-density/#sec-6) 用短时展开与 Riemann 和得到 $\log p(1,\boldsymbol y_1)-\log p_0(\boldsymbol y_0)=-\int_0^1\nabla\cdot\boldsymbol v_t(\boldsymbol y_t)\,dt$。本节直接对完整 flow 的 Jacobian 求时间导数，得到同一结论，并说明体积缩放倍数恒为正。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：Liouville 公式</div>

<strong>定理。</strong> 设速度场 $\boldsymbol v_t$ 及其空间 Jacobian 连续，flow $\boldsymbol\phi_t$ 满足[第 3 章的可逆性条件](/notes/diffusion-theory/03-ode-and-density/#sec-flow-invertibility)，且二阶偏导连续。固定初值 $\boldsymbol e\in\mathbb R^d$，记 $\boldsymbol J_t:=D_{\boldsymbol e}\boldsymbol\phi_t(\boldsymbol e)\in\mathbb R^{d\times d}$。则 $\det\boldsymbol J_t>0$，且初值附近微元体积的对数缩放倍数等于 divergence 沿轨迹的时间积分：$\log\det\boldsymbol J_t=\int_0^t\nabla\cdot\boldsymbol v_s(\boldsymbol\phi_s(\boldsymbol e))\,ds$。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> $D_{\boldsymbol e}$ 表示固定网络参数、对初值求 Jacobian，$\boldsymbol J_t$ 描述初值处的微小扰动传到时刻 $t$ 时的线性变形。对 [flow 的 ODE](/notes/diffusion-theory/03-ode-and-density/#eq-flow-joint-ode) 两端关于 $\boldsymbol e$ 求导（二阶偏导连续时可以交换时间与空间求导的次序），得到 $\boldsymbol J_t$ 满足的线性矩阵 ODE：

<a id="eq-flow-jacobian-ode"></a>

$$
\begin{aligned}
\frac{d\boldsymbol J_t}{dt}
&=D_{\boldsymbol e}\!\left[\boldsymbol v_t(\boldsymbol\phi_t(\boldsymbol e))\right]\\
&=\left.D_{\boldsymbol z}\boldsymbol v_t(\boldsymbol z)
\right|_{\boldsymbol z=\boldsymbol\phi_t(\boldsymbol e)}\boldsymbol J_t,
\qquad \boldsymbol J_0=\boldsymbol I_d.
\end{aligned}
$$
对恒等式 $\boldsymbol\phi_t^{-1}(\boldsymbol\phi_t(\boldsymbol e))=\boldsymbol e$ 关于 $\boldsymbol e$ 求导，得 $\left.D_{\boldsymbol z}\boldsymbol\phi_t^{-1}(\boldsymbol z)\right|_{\boldsymbol z=\boldsymbol\phi_t(\boldsymbol e)}\boldsymbol J_t=\boldsymbol I_d$，所以 $\boldsymbol J_t$ 始终可逆。又 $\det\boldsymbol J_0=1>0$，且 $\det\boldsymbol J_t$ 关于 $t$ 连续、从不为零，所以它在 $[0,1]$ 上恒为正。把矩阵 ODE 代入 Jacobi 公式，得到 $\log\det\boldsymbol J_t$ 的变化率，再从 $0$ 积分到 $t$，就是 Liouville 公式（与[第 3 章的短时展开](/notes/diffusion-theory/03-ode-and-density/#eq-41)给出的结果一致）：

<a id="eq-flow-volume-exponential"></a>

$$
\begin{aligned}
\frac{d}{dt}\log\det\boldsymbol J_t
&=\operatorname{tr}\!\Bigl(\boldsymbol J_t^{-1}\frac{d\boldsymbol J_t}{dt}\Bigr)
&&(\text{Jacobi 公式})\\
&=\operatorname{tr}\!\Bigl(\boldsymbol J_t^{-1}\,\left.D_{\boldsymbol z}\boldsymbol v_t(\boldsymbol z)\right|_{\boldsymbol z=\boldsymbol\phi_t(\boldsymbol e)}\boldsymbol J_t\Bigr)\\
&=\operatorname{tr}\!\Bigl(\left.D_{\boldsymbol z}\boldsymbol v_t(\boldsymbol z)\right|_{\boldsymbol z=\boldsymbol\phi_t(\boldsymbol e)}\Bigr)
=\nabla\cdot\boldsymbol v_t(\boldsymbol\phi_t(\boldsymbol e)),\\
\log|\det\boldsymbol J_t|
&=\int_0^t\nabla\cdot\boldsymbol v_s(\boldsymbol\phi_s(\boldsymbol e))\,ds,\\
\det\boldsymbol J_t
&=\exp\!\left[\int_0^t\nabla\cdot\boldsymbol v_s(\boldsymbol\phi_s(\boldsymbol e))\,ds\right]>0.
\end{aligned}
$$
即得结论。

</div>

<a id="sec-straight-line-continuity-proof"></a>

## 7. 直线插值的连续性方程：测试函数证明

本节证明[第 4 章的定理](/notes/diffusion-theory/04-learning-the-flow/#thm-straight-line-continuity)：直线插值 $\boldsymbol z_t=(1-t)\boldsymbol e+t\boldsymbol x$ 的密度 $p_t$ 与条件均值速度 $\boldsymbol v_t$ 满足连续性方程。给定两个端点后 $\boldsymbol z_t$ 是一个确定的点，没有条件密度，所以改用测试函数。测试函数 $\varphi:\mathbb R^d\to\mathbb R$ 取光滑、只在有界区域内非零的函数；有界支撑保证分部积分时边界项为零。

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 任取这样一个不依赖 $t$ 的 $\varphi$，并设求导与期望可交换。对 $\varphi(\boldsymbol z_t)$ 用链式法则并代入 $\frac{d}{dt}\boldsymbol z_t=\boldsymbol u$，再先固定 $\boldsymbol z_t$ 求条件期望：

<a id="eq-sl-test-deriv"></a>

$$
\begin{aligned}
\frac{d}{dt}\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\varphi(\boldsymbol{z}_t)]
&=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\left[\nabla_{\boldsymbol z}\varphi(\boldsymbol{z}_t)^\top\frac{d\boldsymbol{z}_t}{dt}\right]
&&(\text{交换求导与期望})\\
&=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\nabla_{\boldsymbol z}\varphi(\boldsymbol{z}_t)^\top \boldsymbol{u}]\\
&=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\left[\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\nabla_{\boldsymbol z}\varphi(\boldsymbol{z}_t)^\top \boldsymbol{u}\mid \boldsymbol{z}_t]\right]\\
&=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\nabla_{\boldsymbol z}\varphi(\boldsymbol{z}_t)^\top\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol{u}\mid \boldsymbol{z}_t]]\\
&=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\nabla_{\boldsymbol z}\varphi(\boldsymbol{z}_t)^\top \boldsymbol{v}_t(\boldsymbol{z}_t)].
\end{aligned}
$$
$\boldsymbol z_t$ 有光滑密度 $p_t(\boldsymbol z)$ 时，把两端写成对 $p_t$ 的积分（左端的时间导数移进积分号）：

<a id="eq-sl-test-integral"></a>

$$
\int \varphi(\boldsymbol{z})\partial_t p_t(\boldsymbol{z})\,d\boldsymbol{z}
=\int\nabla_{\boldsymbol z}\varphi(\boldsymbol{z})^\top \boldsymbol{v}_t(\boldsymbol{z})p_t(\boldsymbol{z})\,d\boldsymbol{z}.
$$
对右端按坐标 $z_i$（$i=1,\ldots,d$）逐项分部积分；$\varphi$ 在有界区域外为零，边界项消失：

<a id="eq-sl-test-parts"></a>

$$
\begin{aligned}
\int\nabla_{\boldsymbol z}\varphi(\boldsymbol z)^\top \boldsymbol{v}_t(\boldsymbol z) p_t(\boldsymbol z)\,d\boldsymbol{z}
&=\sum_{i=1}^d\int(\partial_{z_i}\varphi(\boldsymbol z))v_{t,i}(\boldsymbol z) p_t(\boldsymbol z)\,d\boldsymbol{z}\\
&=-\sum_{i=1}^d\int \varphi(\boldsymbol z)\,\partial_{z_i}[p_t(\boldsymbol z)v_{t,i}(\boldsymbol z)]\,d\boldsymbol{z}
=-\int \varphi(\boldsymbol z)\,\nabla_{\boldsymbol z}\cdot[p_t(\boldsymbol z)\boldsymbol{v}_t(\boldsymbol z)]\,d\boldsymbol{z}.
\end{aligned}
$$
代回[积分等式](#eq-sl-test-integral)并移项，对任意光滑有界支撑的 $\varphi$ 都有

<a id="eq-sl-test-weak"></a>

$$
\int \varphi(\boldsymbol z)\,\big[\partial_t p_t(\boldsymbol z)+\nabla_{\boldsymbol z}\cdot(p_t(\boldsymbol z)\boldsymbol{v}_t(\boldsymbol z))\big]\,d\boldsymbol{z}=0.
$$
$p_t$ 与 $\boldsymbol v_t$ 有连续一阶偏导数时，上式对任意测试函数成立，等价于连续性方程逐点成立。再由[连续性方程](#sec-1)，从 $\boldsymbol y_0\sim p_0$ 出发解生成 ODE 得到的状态密度满足同一个方程；解唯一时两者在每个时刻相同。即使端点分布没有处处光滑的密度，第一个等式在分布意义下仍成立，所以论证对一般的 coupling $\pi$ 同样适用。

</div>
