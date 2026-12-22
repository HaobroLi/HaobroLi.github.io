---
book: "diffusion-theory"
order: 4
title: "第4章：Flow Matching：正确性与参数化"
group: "chapter"
prevSlug: "03-ode-and-density"
prevTitle: "第3章：确定性 flow、密度演化与可逆重建"
nextSlug: "05-ddpm-to-continuous"
nextTitle: "第5章：SDE、时间反演与 diffusion 模型"
---

[上一章](/notes/diffusion-theory/03-ode-and-density/#sec-ch3-open-problems)留下了四条线索。用最大似然训练 CNF 太贵：每次参数更新都要解整条 ODE、积分 divergence（[第 3 章 §3.4](/notes/diffusion-theory/03-ode-and-density/#sec-cnf-mle-cost)）。反过来，若先指定一条从 $p_0$ 到 $p_{\mathrm{data}}$ 的密度路径，就能求出产生它的速度场，训练就只是在单个时刻做均方误差（MSE）回归（[第 3 章的 Gaussian 算例](/notes/diffusion-theory/03-ode-and-density/#intro-sec-4)）。但同一条路径可以由不同的速度场产生，需要再加约束（[第 3 章 §4.2](/notes/diffusion-theory/03-ode-and-density/#sec-density-rotation)）；而真实数据只有样本，路径与速度场都写不出闭式。Flow Matching（FM）沿这几条线索构造训练目标：每次随机抽一个时刻 $t$，用数据与噪声算出该时刻的状态样本和速度标签，做一次 MSE 回归。正如[有限层与连续时间的对照](/notes/diffusion-theory/03-ode-and-density/#tab-finite-continuous-flow)所述，FM 训练的仍是 CNF，训练完成后照样从先验出发解 ODE 生成样本。

单时刻回归要能学出数据分布，必须回答两个问题：速度标签怎样从数据和噪声算出来；拟合这些局部标签后，为什么整批生成样本在终点服从数据分布。本章的顺序是：先写出理想的边缘速度回归目标（§1）；再证明条件路径怎样混合成边缘路径（§2），以及回归条件标签与回归边缘速度的梯度相同（§3）；然后用仿射 Gaussian 映射构造可解析的条件路径与标签（§4），以直线插值为例写出完整训练循环和闭式 Gaussian 算例（§5）；最后讨论网络输出的参数化：数据预测（$x$-pred）、噪声预测（ε-pred）、速度预测（$v$-pred）与 score 怎样换算，loss 的时间权重怎样选（§6–§9）。记号沿用[分布与密度的约定](/notes/diffusion-theory/01-generative-objects/#convention-law-density)：本章预先指定的目标分布路径记为 $P_t$，密度为 $p:[0,1]\times\mathbb R^d\to[0,\infty)$，时间切片 $p_t(\boldsymbol z)=p(t,\boldsymbol z)$；速度网络生成的模型密度仍记为 $p_{\boldsymbol\theta}(t,\boldsymbol z)$（时间切片 $p_{\boldsymbol\theta,t}(\boldsymbol z)$）。当网络学准目标速度场、初始分布等于 $p_0$、且 ODE 与连续性方程适定时，$p_{\boldsymbol\theta,t}$ 与 $p_t$ 重合。

<a id="fig-fmguide-2"></a>



![Flow Matching 的四步。(a) 噪声 $\boldsymbol e\sim p_0$ 与数据 $\boldsymbol x\sim p_{\mathrm{data}}$ 的样本；(b) 设计连接两端的概率路径 $p_t$；(c) 训练时在一对端点之间抽 $\boldsymbol z_t$，让网络回归速度标签；(d) 生成时从噪声出发求解学到的 ODE。 [ref](https://arxiv.org/abs/2412.06264)](/notes-assets/diff_theory/figures/redraw/fm_four_steps.png)

## 1. 理想 FM 目标：想学什么，为什么还不能直接训练

<a id="sec-ideal-fm"></a>

先假设目标密度路径 $p$ 和产生它的速度场都已给定，写出直接拟合的理想目标，再看它卡在哪里。目标速度场 $\boldsymbol v_t(\boldsymbol z)$ 是不含可训练参数的固定函数，对每个 $t\in[0,1]$ 给出 $\mathbb R^d\to\mathbb R^d$ 的映射；速度网络是 $\boldsymbol v_{\boldsymbol\theta}:\mathbb R^d\times[0,1]\to\mathbb R^d$，参数 $\boldsymbol\theta\in\Theta\subseteq\mathbb R^{n_\theta}$。[Flow Matching](https://arxiv.org/abs/2210.02747v2) 原文在 $[0,1]$ 上均匀抽时间；更一般地，我们允许任意不依赖 $\boldsymbol\theta$ 的时间采样密度 $\rho:[0,1]\to[0,\infty)$（$\int_0^1\rho(t)\,dt=1$，且在 $(0,1)$ 上 $\rho(t)>0$）和正权重 $\lambda:[0,1]\to(0,\infty)$。理想损失定义如下。

<div class="note-env note-env-objective">
<div class="note-env-title">目标：理想 Flow Matching</div>

在加权二阶矩有限的条件下，理想 Flow Matching 损失 $\mathcal L_{\mathrm{FM}}:\Theta\to[0,\infty)$ 定义为

<a id="eq-ideal-fm"></a>

$$
\mathcal L_{\mathrm{FM}}(\boldsymbol\theta)
=\mathbb E_{t\sim\rho(t)}\,
\mathbb E_{\boldsymbol z_t\sim p_t(\boldsymbol z)}
\left[\lambda(t)\|\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z_t,t)
-\boldsymbol v_t(\boldsymbol z_t)\|^2\right].
$$
也就是先按 $\rho$ 抽时刻 $t$，再从 $p_t$ 抽状态 $\boldsymbol z_t$，对加权速度误差取期望（等价于按联合密度 $\rho(t)p(t,\boldsymbol z)$ 积分）。若网络在各时刻的支撑集上准确拟合了 $\boldsymbol v_t$，生成时从 $p_0$ 出发解 ODE $\frac{d}{dt}\boldsymbol y_t=\boldsymbol v_{\boldsymbol\theta}(\boldsymbol y_t,t)$，就在 $t=1$ 得到服从 $p_1$ 的样本。

<strong>难点。</strong> 训练集只给出终点 $p_1=p_{\mathrm{data}}$ 的样本：我们既不知道怎样从中间时刻的 $p_t$ 抽样，也写不出 $\boldsymbol v_t(\boldsymbol z)$；而且如[同一密度路径的不同 flow](/notes/diffusion-theory/03-ode-and-density/#sec-density-rotation)所示，即便知道整条密度路径，速度场也不唯一。§2 用条件路径构造 $p_t$ 与 $\boldsymbol v_t$，§3 证明回归条件标签与回归 $\boldsymbol v_t$ 的梯度相同。

</div>

<strong>一次看似错误的尝试。</strong> 我们手头真正能算的只有单个样本的运动。抽一对端点 $(\boldsymbol e,\boldsymbol x)\sim p_0(\boldsymbol e)p_1(\boldsymbol x)$，用直线连接它们 $\boldsymbol z_t=(1-t)\boldsymbol e+t\boldsymbol x$，这个样本在时刻 $t$ 的速度就是 $\boldsymbol u=\boldsymbol x-\boldsymbol e$。能不能直接把它当作标签，最小化 $\mathbb E_{t,\,(\boldsymbol e,\boldsymbol x)\sim p_0p_1}\|\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z_t,t)-(\boldsymbol x-\boldsymbol e)\|^2$？乍看有两个问题：一是标签依赖数据端点 $\boldsymbol x$，而生成时网络只能看到 $\boldsymbol z_t$；二是不同端点对的直线会交叉，同一个位置上会出现方向完全不同的标签，网络不可能把 loss 降到零。

先回答第二个问题。网络的输入只有 $\boldsymbol z_t$，同一个 $\boldsymbol z_t$ 上可能对应许多不同的标签；平方误差下的最优输出由下面的定理给出。

<a id="thm-regression-conditional-mean"></a>

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：平方误差回归的最优解是条件均值</div>

<strong>定理。</strong> 设端点 $(\boldsymbol e,\boldsymbol x)$ 服从联合分布 $\pi$（这里取独立抽样 $\pi=p_0p_1$），状态 $\boldsymbol z_t$ 与标签 $\boldsymbol u$ 都由端点算出，且 $\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\|\boldsymbol u\|^2<\infty$。记条件均值 $\boldsymbol m(\boldsymbol z):=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol u\mid\boldsymbol z_t=\boldsymbol z]$。则对任意满足 $\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\|\boldsymbol f(\boldsymbol z_t)\|^2<\infty$ 的函数 $\boldsymbol f:\mathbb R^d\to\mathbb R^d$，平方误差分解为与 $\boldsymbol f$ 无关的一项加上 $\boldsymbol f$ 到条件均值的距离：

<a id="eq-regression-decomposition"></a>

$$
\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\|\boldsymbol u-\boldsymbol f(\boldsymbol z_t)\|^2
=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\|\boldsymbol u-\boldsymbol m(\boldsymbol z_t)\|^2
+\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\|\boldsymbol m(\boldsymbol z_t)-\boldsymbol f(\boldsymbol z_t)\|^2 .
$$
所以平方误差在 $\boldsymbol f=\boldsymbol m$ 处取最小，最小值是不可约的条件方差项。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 把 $\boldsymbol u-\boldsymbol f(\boldsymbol z_t)$ 写成 $(\boldsymbol u-\boldsymbol m(\boldsymbol z_t))+(\boldsymbol m(\boldsymbol z_t)-\boldsymbol f(\boldsymbol z_t))$ 再展开平方，只需说明交叉项为零。$\boldsymbol m(\boldsymbol z_t)-\boldsymbol f(\boldsymbol z_t)$ 只依赖 $\boldsymbol z_t$，先固定 $\boldsymbol z_t$ 对 $\boldsymbol u$ 取条件期望：

<a id="eq-regression-cross-term"></a>

$$
\begin{aligned}
&\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\bigl[(\boldsymbol u-\boldsymbol m(\boldsymbol z_t))^\top(\boldsymbol m(\boldsymbol z_t)-\boldsymbol f(\boldsymbol z_t))\bigr]\\
&=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\Bigl[\bigl(\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol u\mid\boldsymbol z_t]-\boldsymbol m(\boldsymbol z_t)\bigr)^\top(\boldsymbol m(\boldsymbol z_t)-\boldsymbol f(\boldsymbol z_t))\Bigr]=0 .
\end{aligned}
$$
最后一步用了条件均值的定义 $\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol u\mid\boldsymbol z_t]=\boldsymbol m(\boldsymbol z_t)$。

</div>

所以最优网络输出是条件均值 $\boldsymbol m(\boldsymbol z)$：交叉的标签不会让训练失败，只会被平均。问题于是变成：这个"平均速度"能不能把 $p_0$ 推到 $p_1$？

<strong>两点数据上的算例。</strong> 取一维先验 $\mathcal N(0,1)$，数据只有 $\pm1$ 两点、各占一半。给定 $z_t=z$ 与端点 $x$，有 $e=(z-tx)/(1-t)$，于是标签 $u=(x-z)/(1-t)$；$x$ 的后验由两个 Gaussian $\mathcal N(z;\pm t,(1-t)^2)$ 之比给出：

<a id="eq-two-point-velocity"></a>

$$
\begin{aligned}
\Pr(x=\pm1\mid z_t=z)&=\frac{1}{1+\exp\bigl(\mp2tz/(1-t)^2\bigr)},\\
\mathbb E_{(e,x)\sim p_0p_1}[x\mid z_t=z]&=\tanh\frac{tz}{(1-t)^2},\\
v_t(z)=\mathbb E_{(e,x)\sim p_0p_1}[u\mid z_t=z]&=\frac{1}{1-t}\Bigl(\tanh\frac{tz}{(1-t)^2}-z\Bigr),\\
\operatorname{Var}[u\mid z_t=z]&=\frac{1}{(1-t)^2}\Bigl(1-\tanh^2\frac{tz}{(1-t)^2}\Bigr).
\end{aligned}
$$
在 $z=0$ 处，标签是 $\pm1/(1-t)$ 两个相反的方向，平均速度却是 $0$；只要 $z>0$，$\tanh$ 项为正，样本就被推向 $+1$。回归把交叉的标签平均掉，留下的速度场让 $z>0$ 的样本走向 $+1$、$z<0$ 的样本走向 $-1$：两个 mode 各得一半质量，而 ODE 轨迹彼此不再交叉。剩下的条件方差 $\operatorname{Var}[u\mid z_t]$ 是任何网络都去不掉的不可约 loss（[§5.4](#sec-linear-gaussian-example)），也是 §3 末尾梯度噪声的来源。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：交叉的标签只会被平均</div>

单个样本的直线标签依赖数据端点，不同端点对的直线会交叉；但平方误差回归的最优解是条件均值，交叉的标签被平均成一个只依赖当前状态的速度场，沿它走的 ODE 轨迹互不相交。剩下的条件方差是任何网络都去不掉的不可约 loss。

</div>

下面两节把这个观察变成定理：§2 证明条件速度的后验平均正是驱动边缘密度路径的速度场；§3 证明直接回归条件标签与回归这个未知的边缘速度给出完全相同的期望梯度。

<a id="sec-conditional-mixture"></a>

## 2. 条件路径怎样混合成边缘路径

§1 的算例只有两个数据点。一般情形下，整体的 $p_{\mathrm{data}}$ 未知，但每取出一个训练样本 $\boldsymbol x$，我们都可以围绕它构造一条条件密度路径：从 $p_0$ 出发，在 $t=1$ 集中到 $\boldsymbol x$ 附近（例如终点取以 $\boldsymbol x$ 为均值的小方差 Gaussian；方差趋于零的极限见[末端噪声分析](#sec-endpoint-convolution)）。把所有条件密度按数据分布加权平均，就得到边缘密度 $p_t(\boldsymbol z)$。现在要回答：每条条件路径的速度场已知时，按什么权重把它们组合起来，合成的边缘速度场才恰好驱动 $p_t$？经过同一位置 $\boldsymbol z$ 的各条条件路径，在该处的密度各不相同；[Flow Matching](https://arxiv.org/abs/2210.02747v2) 用连续性方程证明，正确的权重是给定当前位置时端点的后验概率。

<a id="fig-fmguide-3"></a>



![以数据端点为条件的密度路径与速度：(a)(c) 为固定 $\boldsymbol x$ 的条件量，(b)(d) 为边缘量。边缘路径是条件路径的混合，边缘速度是条件速度的后验平均。 [ref](https://arxiv.org/abs/2412.06264)](/notes-assets/diff_theory/figures/redraw/fm_cond_marginal.png)

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：条件路径混合的边缘速度</div>

<strong>定理。</strong> 用随机索引 $c$ 标识不同的条件路径（例如单个数据端点 $c=\boldsymbol x$，或端点对 $c=(\boldsymbol e,\boldsymbol x)$）。设 $c\in\mathcal C\subseteq\mathbb R^r$ 的密度为 $\pi(c)$，它不随 $t$ 或 $\boldsymbol\theta$ 改变（$c$ 取有限个离散值时，把下文对 $c$ 的积分换成按概率加权求和；若生成任务还有类别、文本等外部 condition，先固定它，再在其内部对 $c$ 求平均）。条件密度记为 $p:[0,1]\times\mathbb R^d\times\mathcal C\to[0,\infty)$，时间切片 $p_t(\boldsymbol z\mid c):=p(t,\boldsymbol z\mid c)$，对每个固定的 $(t,c)$ 有 $\int p_t(\boldsymbol z\mid c)\,d\boldsymbol z=1$；条件速度场记为 $\boldsymbol u:\mathbb R^d\times[0,1]\times\mathcal C\to\mathbb R^d$，时间切片 $\boldsymbol u_t(\boldsymbol z\mid c)$。假设对每个 $c$，条件密度与条件速度有连续的一阶偏导数，并在 $[0,1]\times\mathbb R^d$ 上满足条件连续性方程：

<a id="eq-24"></a>

$$
\partial_t p_t(\boldsymbol{z}\mid c)
=-\nabla_{\boldsymbol{z}}\cdot[p_t(\boldsymbol{z}\mid c)\boldsymbol{u}_t(\boldsymbol{z}\mid c)].
$$
先抽 $c\sim\pi(c)$，再抽 $\boldsymbol z_t\sim p_t(\boldsymbol z\mid c)$，$\boldsymbol z_t$ 的边缘密度为

<a id="eq-25"></a>

$$
p_t(\boldsymbol{z})=\int p_t(\boldsymbol{z}\mid c)\,\pi(c)\,dc.
$$
固定满足 $p_t(\boldsymbol z)>0$ 的位置 $\boldsymbol z$，并设求导与积分可以交换。用 Bayes 公式定义给定 $\boldsymbol z_t=\boldsymbol z$ 时 $c$ 的后验密度 $r_t(c\mid\boldsymbol z)$，再按它对条件速度求平均，得到的边缘速度场 $\boldsymbol v_t(\boldsymbol z)$ 与 $p_t(\boldsymbol z)$ 满足连续性方程：

<a id="eq-conditional-posterior"></a>

$$
\begin{gathered}
r_t(c\mid\boldsymbol z)=\frac{p_t(\boldsymbol z\mid c)\pi(c)}{p_t(\boldsymbol z)},\qquad
\boldsymbol v_t(\boldsymbol z)=\int\boldsymbol u_t(\boldsymbol z\mid c)r_t(c\mid\boldsymbol z)\,dc,\\
\partial_t p_t(\boldsymbol z)=-\nabla_{\boldsymbol z}\cdot[p_t(\boldsymbol z)\boldsymbol v_t(\boldsymbol z)].
\end{gathered}
$$
当边缘速度场的 ODE 与连续性方程在 $[0,1]$ 上适定时，从 $p_0$ 出发沿 $\boldsymbol v_t$ 解 ODE，任意时刻的状态密度都等于 $p_t$。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 对[边缘密度](#eq-25)关于 $t$ 求偏导，代入[条件连续性方程](#eq-24)，再在积分内乘除 $p_t(\boldsymbol z)$：

<a id="eq-26"></a>

$$
\begin{aligned}
\partial_t p_t(\boldsymbol{z})
&=\int\partial_t p_t(\boldsymbol{z}\mid c)\,\pi(c)\,dc
&&(\text{交换求导与积分})\\
&=-\nabla_{\boldsymbol{z}}\cdot\int p_t(\boldsymbol{z}\mid c)\boldsymbol{u}_t(\boldsymbol{z}\mid c)\,\pi(c)\,dc
&&(\text{条件连续性方程；散度移出积分})\\
&=-\nabla_{\boldsymbol{z}}\cdot\left[p_t(\boldsymbol{z})
\int \boldsymbol{u}_t(\boldsymbol{z}\mid c)\frac{p_t(\boldsymbol{z}\mid c)\pi(c)}{p_t(\boldsymbol{z})}\,dc\right].
\end{aligned}
$$
方括号内的积分正是条件速度在后验 $r_t(c\mid\boldsymbol z)$ 下的期望：

<a id="eq-27"></a>

$$
\boldsymbol{u}_t(\boldsymbol{z})=\mathbb E_{c\sim r_t(c\mid\boldsymbol z)}[\boldsymbol{u}_t(\boldsymbol{z}\mid c)].
$$
代回即得 $\partial_t p_t(\boldsymbol z)=-\nabla_{\boldsymbol z}\cdot[p_t(\boldsymbol z)\boldsymbol v_t(\boldsymbol z)]$。积分变量是路径索引 $c$，查询位置 $\boldsymbol z$ 始终固定；除以 $p_t(\boldsymbol z)$ 保证后验权重对 $c$ 积分为 $1$。

</div>

以数据端点为索引 $c=\boldsymbol x\sim p_{\mathrm{data}}$ 为例：$p_t(\boldsymbol z)=\int p_t(\boldsymbol z\mid\boldsymbol x)p_{\mathrm{data}}(\boldsymbol x)\,d\boldsymbol x$，后验 $r_t(\boldsymbol x\mid\boldsymbol z)=p_t(\boldsymbol z\mid\boldsymbol x)p_{\mathrm{data}}(\boldsymbol x)/p_t(\boldsymbol z)$ 表示位于 $\boldsymbol z$ 的样本来自各个数据端点的相对可能性。<span style="color: #B52B2B;">经过同一位置的各条条件路径，按各自的后验概率加权合成边缘速度；而对条件标签做 MSE 回归，恰好在同一输入位置上自动完成这一加权平均。</span>后半句还只是 §1 的直观结论，§3 把它变成关于梯度的精确陈述。在此之前，先看实际构造条件路径时，索引 $c$ 可以固定哪一端。

<a id="sec-conditioning-choices"></a>

### 2.1. 条件索引固定哪一端：三种构造与一个反例

条件混合定理只要求每条条件路径有光滑的条件密度和条件速度。实际构造时，条件路径通常由一个条件映射给出：固定索引 $c$，把仍然随机的那一端沿已知映射推到时刻 $t$。按固定哪一端，常见的选择有三种（[FM Guide](https://arxiv.org/abs/2412.06264) §4.6）：

| 索引 $c$ | 时刻 $t$ 的状态 | 固定 $c$ 后仍随机的量 | 代表工作 |
|---|---|---|---|
| 数据端 $c=\boldsymbol x$ | $\boldsymbol z_t=\boldsymbol\psi_t(\boldsymbol e\mid\boldsymbol x)$ | 噪声 $\boldsymbol e\sim p_0$ | Flow Matching |
| 噪声端 $c=\boldsymbol e$ | $\boldsymbol z_t=\boldsymbol\psi_t(\boldsymbol x\mid\boldsymbol e)$ | 数据 $\boldsymbol x\sim p_{\mathrm{data}}$ | [Stable Diffusion 3](https://arxiv.org/abs/2403.03206) |
| 两端 $c=(\boldsymbol e,\boldsymbol x)$ | $\boldsymbol z_t=\boldsymbol\psi_t(\boldsymbol e,\boldsymbol x)$ | 无 | Rectified Flow、stochastic interpolants |

<a id="fig-fmguide-11"></a>



![三种条件化：固定数据端、固定噪声端、固定两端。三者写出的边缘密度与边缘速度形式相同。 [ref](https://arxiv.org/abs/2412.06264)](/notes-assets/diff_theory/figures/redraw/fm_three_conditionings.png)

前两种构造中，固定 $c$ 后另一端仍有密度。若对每个 $t\in[0,1)$，映射 $\boldsymbol e\mapsto\boldsymbol\psi_t(\boldsymbol e\mid\boldsymbol x)$ 是 $\mathbb R^d$ 上光滑可逆、逆映射也光滑的映射（微分同胚），[换元公式](/notes/diffusion-theory/03-ode-and-density/#eq-34)给出光滑的条件密度，条件速度就是沿条件映射的时间导数在当前位置的取值，

<a id="eq-conditional-flow-velocity"></a>

$$
\boldsymbol u_t(\boldsymbol z\mid\boldsymbol x)=\frac{\partial\boldsymbol\psi_t}{\partial t}\bigl(\boldsymbol\psi_t^{-1}(\boldsymbol z\mid\boldsymbol x)\bigm|\boldsymbol x\bigr),
$$
条件混合定理的假设全部满足。第三种构造固定两端后，$\boldsymbol z_t$ 是一个确定的点，条件密度退化为点质量，定理的光滑性假设不再成立。直观上，只要插值函数 $\boldsymbol\psi:[0,1]\times\mathbb R^d\times\mathbb R^d\to\mathbb R^d$ 满足端点条件 $\boldsymbol\psi_0(\boldsymbol e,\boldsymbol x)=\boldsymbol e$、$\boldsymbol\psi_1(\boldsymbol e,\boldsymbol x)=\boldsymbol x$，似乎仍可照搬后验平均公式，用 $\boldsymbol v_t(\boldsymbol z)=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\partial_t\boldsymbol\psi_t(\boldsymbol e,\boldsymbol x)\mid\boldsymbol z_t=\boldsymbol z]$ 作为边缘速度。下面的例子说明只要求端点条件不够。

记 $(s)_+=\max(s,0)$，考虑插值

<a id="eq-relu-interpolant"></a>

$$
\boldsymbol\psi_t(\boldsymbol e,\boldsymbol x)=(1-2t)_+^{3}\,\boldsymbol e+(2t-1)_+^{3}\,\boldsymbol x .
$$
它满足两个端点条件，并且 $(s)_+^3$ 二阶连续可导，所以插值对 $t$ 也二阶连续可导。但在 $t=\tfrac12$ 处两个系数同时为零，对所有端点对都有 $\boldsymbol z_{1/2}=\boldsymbol 0$，即 $p_{1/2}$ 是 $\boldsymbol 0$ 处的点质量。假设某个速度场 $\boldsymbol u_t$ 生成了这条边缘路径，它的 ODE flow 记为 $\boldsymbol\phi$，则 $t>\tfrac12$ 时的状态 $\boldsymbol z_t=\boldsymbol\phi_{t\leftarrow 1/2}(\boldsymbol 0)$ 是同一个确定点，$p_1$ 也只能是点质量，与 $p_1=p_{\mathrm{data}}$ 矛盾。问题出在 $t=\tfrac12$ 时映射 $\boldsymbol e\mapsto\boldsymbol\psi_t(\boldsymbol e,\boldsymbol x)$ 把整个空间压成一点，不再可逆；确定性 flow 无法把一个点重新展开成分布。

所以两端条件化还要求可逆性：对每个 $t\in(0,1)$，插值 $\boldsymbol\psi_t(\boldsymbol e,\boldsymbol x)$ 在固定 $\boldsymbol x$ 时对 $\boldsymbol e$、在固定 $\boldsymbol e$ 时对 $\boldsymbol x$ 都是微分同胚。满足这一条件时，三种构造给出同一条边缘路径和同一个边缘速度 $\boldsymbol v_t(\boldsymbol z)=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\partial_t\boldsymbol\psi_t(\boldsymbol e,\boldsymbol x)\mid\boldsymbol z_t=\boldsymbol z]$。直线插值 $\boldsymbol\psi_t=(1-t)\boldsymbol e+t\boldsymbol x$ 在 $t\in(0,1)$ 上对两端都可逆，所以 §5 可以直接对端点对做回归。

<a id="sec-conditioning-differences"></a>

<strong>三种构造到底差在哪。</strong> 先说相同的部分。三种构造用的是同一个插值 $\boldsymbol\psi_t$ 和同一个端点联合分布 $(\boldsymbol e,\boldsymbol x)\sim\pi$，区别只在把这个联合分布按哪个变量分组：$c=\boldsymbol x$ 先抽数据、再在给定 $\boldsymbol x$ 的条件下抽噪声；$c=\boldsymbol e$ 反过来；$c=(\boldsymbol e,\boldsymbol x)$ 两个一起抽。混合出来的都是 $\boldsymbol z_t=\boldsymbol\psi_t(\boldsymbol e,\boldsymbol x)$ 的分布，所以边缘路径相同。训练标签也相同：抽到一对端点、算出 $\boldsymbol z_t$ 后，在 $c=\boldsymbol x$ 下 $\boldsymbol\psi_t^{-1}(\boldsymbol z_t\mid\boldsymbol x)$ 恰好就是抽到的 $\boldsymbol e$，[条件速度](#eq-conditional-flow-velocity)等于 $\partial_t\boldsymbol\psi_t(\boldsymbol e,\boldsymbol x)$；$c=\boldsymbol e$ 同理；$c=(\boldsymbol e,\boldsymbol x)$ 直接就是这个量。以直线插值为例，三种构造的单样本标签都是 $\boldsymbol x-\boldsymbol e$，训练循环逐行相同。

差别不在训练算法，而在每种构造能提供什么、依赖什么：

| | 数据端 $c=\boldsymbol x$ | 噪声端 $c=\boldsymbol e$ | 两端 $c=(\boldsymbol e,\boldsymbol x)$ |
|---|---|---|---|
| 条件路径退化为点 | $t=1$，收缩到 $\boldsymbol x$（实际用小方差平滑，[§4.2](#sec-endpoint-convolution)） | $t=0$，从 $\boldsymbol e$ 出发 | 整条路径都是点 |
| 正确性 | 条件混合定理直接适用 | 同左 | 需两端可逆，或用 [§5.3](#thm-straight-line-continuity) 的测试函数论证 |
| 条件 score | 有闭式（另一端是 Gaussian 噪声） | 一般没有（剩下的随机性来自数据） | 没有（点质量） |
| 端点相关时 | 要用 $\pi(\boldsymbol e\mid\boldsymbol x)$，一般写不出密度 | 要用 $\pi(\boldsymbol x\mid\boldsymbol e)$ | 只需能从 $\pi$ 抽样 |

最后两行决定了后面各章的选择。diffusion 需要条件 score 作回归标签（[第 5 章 §5](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-score-training-goal)），而只有数据端条件化、另一端是 Gaussian 噪声时它才有闭式，所以第 5 章都按 $c=\boldsymbol x$ 写。改变端点配对的方法（minibatch OT、reflow，[第 8 章](/notes/diffusion-theory/07-coupling-ot-reflow/)）只给出一个能抽样、却写不出密度的 coupling，只能按两端条件化写；两端条件化没有条件 score，所以 stochastic interpolants 在插值上再加一份 Gaussian 噪声，把条件密度和条件 score 找回来（[第 10 章](/notes/diffusion-theory/09-stochastic-bridges/#sec-interpolant-framework)）。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：三种条件化给出同一个训练目标，差别在附带的条件量</div>

固定数据端、噪声端或两端，在插值对每一端都可逆时给出同一条边缘路径、同一个边缘速度，逐样本的训练标签也相同。差别在条件路径本身：固定一端时有光滑的条件密度，条件混合定理直接适用，固定数据端还能得到闭式的条件 score；固定两端时没有条件密度，却可以直接用任意能抽样的 coupling。

</div>

<a id="sec-cfm-gradient"></a>

## 3. 为什么条件标签给出相同的参数梯度

条件混合定理给出了边缘速度 $\boldsymbol v_t(\boldsymbol z)$ 的表达式，但其中的后验 $r_t(c\mid\boldsymbol z)$ 要对未知的数据分布积分，算不出来，所以 $\boldsymbol v_t(\boldsymbol z)$ 还不能直接当标签。§1 的算例提示了绕开的办法：每次训练先抽 $c\sim\pi(c)$，再抽 $\boldsymbol z_t\sim p_t(\boldsymbol z\mid c)$，让网络 $\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z_t,t)$ 直接回归已知的条件速度 $\boldsymbol u_t(\boldsymbol z_t\mid c)$。这个目标称为条件流匹配（Conditional Flow Matching，CFM）。下面证明它与直接回归边缘速度的 FM 有完全相同的参数梯度（[Flow Matching](https://arxiv.org/abs/2210.02747v2) 的 Theorem 2）。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：FM 与 CFM 的梯度等价</div>

<strong>定理。</strong> 沿用[条件混合定理](#sec-conditional-mixture)中的 $p_t(\boldsymbol z\mid c)$、$\pi(c)$、$\boldsymbol u_t(\boldsymbol z\mid c)$，以及固定的时间采样密度 $\rho(t)$ 与正权重 $\lambda(t)$，定义条件流匹配损失 $\mathcal L_{\mathrm{CFM}}:\Theta\to[0,\infty)$：

<a id="eq-general-cfm-loss"></a>

$$
\mathcal L_{\mathrm{CFM}}(\boldsymbol\theta)
=\mathbb E_{t\sim\rho(t)}\,
\mathbb E_{c\sim\pi(c)}\,
\mathbb E_{\boldsymbol z_t\sim p_t(\boldsymbol z\mid c)}
\left[\lambda(t)\|\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z_t,t)
-\boldsymbol u_t(\boldsymbol z_t\mid c)\|^2\right].
$$
设网络输出与条件速度在加权联合分布下平方可积，积分次序可交换，且可以在期望号下对 $\boldsymbol\theta$ 求导。由于 $p_t(\boldsymbol z\mid c)$、$\boldsymbol u_t(\boldsymbol z\mid c)$ 与 $\pi(c)$ 都不依赖 $\boldsymbol\theta$，$\mathcal L_{\mathrm{CFM}}(\boldsymbol\theta)$ 与 $\mathcal L_{\mathrm{FM}}(\boldsymbol\theta)$ 只差一个与 $\boldsymbol\theta$ 无关的非负常数 $K$，因而两者的梯度相同：

<a id="eq-fm-cfm-constant"></a>

$$
\begin{gathered}
\mathcal L_{\mathrm{CFM}}(\boldsymbol\theta)
=\mathcal L_{\mathrm{FM}}(\boldsymbol\theta)+K,\\
K=\mathbb E_{t\sim\rho(t)}\,
\mathbb E_{c\sim\pi(c)}\,
\mathbb E_{\boldsymbol z_t\sim p_t(\boldsymbol z\mid c)}
\left[\lambda(t)\|\boldsymbol u_t(\boldsymbol z_t\mid c)
-\boldsymbol v_t(\boldsymbol z_t)\|^2\right],\\
\nabla_{\boldsymbol\theta}\mathcal L_{\mathrm{CFM}}(\boldsymbol\theta)
=\nabla_{\boldsymbol\theta}\mathcal L_{\mathrm{FM}}(\boldsymbol\theta).
\end{gathered}
$$
</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 固定时刻 $t$，先略去共同的权重 $\lambda(t)$，比较单时刻项 $L_{\mathrm{CFM},t}(\boldsymbol\theta)$ 与 $L_{\mathrm{FM},t}(\boldsymbol\theta)$。把两个平方展开：

<a id="eq-fm-cfm-expansion"></a>

$$
\begin{gathered}
\begin{aligned}
L_{\mathrm{CFM},t}(\boldsymbol\theta)
&=\int\!\int p_t(\boldsymbol z\mid c)
\big(\|\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)\|^2
-2\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)^\top\boldsymbol u_t(\boldsymbol z\mid c)
+\|\boldsymbol u_t(\boldsymbol z\mid c)\|^2\big)
\,d\boldsymbol z\,\pi(c)\,dc,
\end{aligned}\\
\begin{aligned}
L_{\mathrm{FM},t}(\boldsymbol\theta)
&=\int p_t(\boldsymbol z)
\big(\|\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)\|^2
-2\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)^\top\boldsymbol v_t(\boldsymbol z)
+\|\boldsymbol v_t(\boldsymbol z)\|^2\big)\,d\boldsymbol z.
\end{aligned}
\end{gathered}
$$
第一项：网络 $\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)$ 的输入不含 $c$，交换积分次序后可以把 $\|\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)\|^2$ 移到对 $c$ 的积分外，再代入[边缘密度的定义](#eq-25)：

<a id="eq-cfm-square-term"></a>

$$
\begin{aligned}
&\int\!\int p_t(\boldsymbol z\mid c)\|\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)\|^2\,\pi(c)\,dc\,d\boldsymbol z\\
&=\int\|\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)\|^2\left[\int p_t(\boldsymbol z\mid c)\pi(c)\,dc\right]d\boldsymbol z
=\int p_t(\boldsymbol z)\|\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)\|^2\,d\boldsymbol z.
\end{aligned}
$$
交叉项：同样把 $\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)^\top$ 移到对 $c$ 的积分外。由[后验平均公式](#eq-conditional-posterior)，$\int p_t(\boldsymbol z\mid c)\boldsymbol u_t(\boldsymbol z\mid c)\pi(c)\,dc=p_t(\boldsymbol z)\boldsymbol v_t(\boldsymbol z)$，所以

<a id="eq-cfm-cross-term"></a>

$$
\begin{aligned}
&\int\!\int p_t(\boldsymbol z\mid c)\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)^\top\boldsymbol u_t(\boldsymbol z\mid c)\,\pi(c)\,dc\,d\boldsymbol z\\
&=\int\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)^\top\left[\int p_t(\boldsymbol z\mid c)\boldsymbol u_t(\boldsymbol z\mid c)\pi(c)\,dc\right]d\boldsymbol z\\
&=\int p_t(\boldsymbol z)\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)^\top\boldsymbol v_t(\boldsymbol z)\,d\boldsymbol z.
\end{aligned}
$$
因此两者中含 $\boldsymbol\theta$ 的项完全相同。相减后只剩不含 $\boldsymbol\theta$ 的标签平方项，它可以写成条件速度与边缘速度之差的平方：

<a id="eq-cfm-residual-constant"></a>

$$
\begin{aligned}
L_{\mathrm{CFM},t}(\boldsymbol\theta)-L_{\mathrm{FM},t}(\boldsymbol\theta)
&=\int\!\int p_t(\boldsymbol z\mid c)\|\boldsymbol u_t(\boldsymbol z\mid c)\|^2\,d\boldsymbol z\,\pi(c)\,dc
-\int p_t(\boldsymbol z)\|\boldsymbol v_t(\boldsymbol z)\|^2\,d\boldsymbol z\\
&=\int\!\int p_t(\boldsymbol z\mid c)\bigl(\|\boldsymbol u_t(\boldsymbol z\mid c)\|^2-2\boldsymbol u_t(\boldsymbol z\mid c)^\top\boldsymbol v_t(\boldsymbol z)+\|\boldsymbol v_t(\boldsymbol z)\|^2\bigr)\,d\boldsymbol z\,\pi(c)\,dc\\
&\qquad\bigl(\text{后验平均公式：后两项合计为 }-\textstyle\int p_t\|\boldsymbol v_t\|^2d\boldsymbol z\bigr)\\
&=\int\!\int p_t(\boldsymbol z\mid c)\|\boldsymbol u_t(\boldsymbol z\mid c)-\boldsymbol v_t(\boldsymbol z)\|^2
\,d\boldsymbol z\,\pi(c)\,dc.
\end{aligned}
$$
乘回 $\lambda(t)$ 并对 $t\sim\rho(t)$ 取期望，就得到常数 $K$；再对 $\boldsymbol\theta$ 求梯度，即得 $\nabla_{\boldsymbol\theta}\mathcal L_{\mathrm{CFM}}(\boldsymbol\theta)=\nabla_{\boldsymbol\theta}\mathcal L_{\mathrm{FM}}(\boldsymbol\theta)$。

</div>

两个目标在任意参数化函数族 $\{\boldsymbol v_{\boldsymbol\theta}:\boldsymbol\theta\in\Theta\}$ 上只差常数 $K$，所以即使网络容量有限，它们在 $\Theta$ 上也有相同的总体最优点与总体梯度（[线性插值的条件方差推导](#sec-2)会把 $K$ 解释为标签的条件方差并算出闭式）。mini-batch 训练中，每次抽样得到的是 $\nabla_{\boldsymbol\theta}\mathcal L_{\mathrm{CFM}}(\boldsymbol\theta)$ 的无偏估计。这个结论依赖 $\lambda$、$\pi$ 与条件路径都不含 $\boldsymbol\theta$；若训练中修改它们，或把条件路径设为可学习的映射，就要重新计算梯度。

<a id="fig-principles-5-8"></a>



![条件化技巧：边缘速度 $\boldsymbol v_t(\boldsymbol z)$ 要对全部数据按后验加权求和，无法直接计算；固定一个训练样本 $\boldsymbol x$ 后，条件速度 $\boldsymbol u_t(\boldsymbol z\mid\boldsymbol x)$ 是一个闭式向量，回归它与回归边缘速度的梯度相同。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/redraw/fm_cond_trick.png)

<a id="sec-cfm-gradient-variance"></a>

<strong>期望相同，方差不同。</strong> 梯度等价定理只保证两个梯度的期望相同，单个样本的梯度并不相同。固定 $(t,\boldsymbol z_t=\boldsymbol z)$，记速度网络对参数的 Jacobian 为 $\boldsymbol J_{\boldsymbol\theta}:=\partial\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)/\partial\boldsymbol\theta\in\mathbb R^{d\times n_\theta}$，则单样本梯度可以拆成

<a id="eq-cfm-gradient-variance"></a>

$$
\begin{aligned}
\boldsymbol g_{\mathrm{CFM}}
&:=2\lambda(t)\boldsymbol J_{\boldsymbol\theta}^\top\bigl(\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)-\boldsymbol u_t(\boldsymbol z\mid c)\bigr)
=\boldsymbol g_{\mathrm{FM}}+\boldsymbol\delta,\\
\boldsymbol g_{\mathrm{FM}}
&:=2\lambda(t)\boldsymbol J_{\boldsymbol\theta}^\top\bigl(\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)-\boldsymbol v_t(\boldsymbol z)\bigr),\\
\boldsymbol\delta
&:=2\lambda(t)\boldsymbol J_{\boldsymbol\theta}^\top\bigl(\boldsymbol v_t(\boldsymbol z)-\boldsymbol u_t(\boldsymbol z\mid c)\bigr),\\
\mathbb E_{c\sim r_t(c\mid\boldsymbol z)}[\boldsymbol\delta]&=\boldsymbol 0
\qquad(\boldsymbol v_t(\boldsymbol z)=\mathbb E_{c\sim r_t(c\mid\boldsymbol z)}[\boldsymbol u_t(\boldsymbol z\mid c)]\text{，条件混合定理}),\\
\operatorname{Cov}[\boldsymbol g_{\mathrm{CFM}}]
&=\operatorname{Cov}[\boldsymbol g_{\mathrm{FM}}]
+4\,\mathbb E_{t\sim\rho,\,\boldsymbol z\sim p_t}\Bigl[\lambda(t)^2\boldsymbol J_{\boldsymbol\theta}^\top\operatorname{Cov}\bigl[\boldsymbol u_t(\boldsymbol z\mid c)\mid t,\boldsymbol z\bigr]\boldsymbol J_{\boldsymbol\theta}\Bigr]\\
&\qquad(\boldsymbol g_{\mathrm{FM}}\text{ 给定 }(t,\boldsymbol z)\text{ 时为常数，交叉协方差为零}).
\end{aligned}
$$
多出来的一项正是标签在同一位置上的条件协方差——两点算例中的 $\operatorname{Var}[u\mid z_t]$，也就是不可约 loss。<span style="color: #B52B2B;">它不改变最优解，但让每一步梯度更嘈杂：经过同一位置的条件速度方向越分散，CFM 需要越大的 batch 才能达到 FM 的梯度精度。</span>端点独立配对时，经过同一位置的直线方向各异，这一项很大；[第 8 章](/notes/diffusion-theory/07-coupling-ot-reflow/)的 OT coupling 正是通过改变端点配对来减小它。

<a id="sec-bregman-loss"></a>

<strong>平方误差之外的 loss。</strong> 回看梯度等价的证明，真正用到的只有两点：网络输入不含 $c$，以及 loss 对参数的梯度关于标签是仿射的，因此对 $c$ 的平均可以移到标签上。[FM Guide](https://arxiv.org/abs/2412.06264) 指出，一整族称为 Bregman 散度的 loss 都有这两条性质。它在离散状态空间中尤其有用：[第 12 章](/notes/diffusion-theory/11-discrete-diffusion/#sec-dfm-loss)的交叉熵正是其中一员。

<div class="note-env note-env-definition">
<div class="note-env-title">定义：Bregman 散度</div>

<strong>定义。</strong> 设 $\Omega\subseteq\mathbb R^d$ 是凸集，$\Phi:\Omega\to\mathbb R$ 严格凸且二阶连续可微。Bregman 散度 $D_\Phi:\Omega\times\Omega\to[0,\infty)$ 是 $\Phi$ 在 $\boldsymbol u$ 处的值与它在 $\boldsymbol v$ 处的切平面在 $\boldsymbol u$ 处的值之差：

<a id="eq-bregman"></a>

$$
D_\Phi(\boldsymbol u,\boldsymbol v)=\Phi(\boldsymbol u)-\Phi(\boldsymbol v)-\nabla\Phi(\boldsymbol v)^\top(\boldsymbol u-\boldsymbol v).
$$
严格凸函数位于每条切平面上方，所以 $D_\Phi(\boldsymbol u,\boldsymbol v)\ge 0$，且当且仅当 $\boldsymbol u=\boldsymbol v$ 时取零。取 $\Phi(\boldsymbol u)=\|\boldsymbol u\|^2$ 得到平方误差 $\|\boldsymbol u-\boldsymbol v\|^2$；在概率单纯形上取负熵 $\Phi(\boldsymbol u)=\sum_i u_i\log u_i$ 得到 KL 散度。

</div>

<a id="fig-fmguide-10"></a>



![Bregman 散度是凸函数与其在 $v$ 处切线之间、在 $u$ 处的高度差。 [ref](https://arxiv.org/abs/2412.06264)](/notes-assets/diff_theory/figures/papers/fmguide-fig10.png)

沿用梯度等价定理的记号与正则性假设，网络输出取值于 $\Omega$。把平方误差换成 Bregman 散度，定义

<a id="eq-bregman-cfm"></a>

$$
\begin{gathered}
\mathcal L^{\Phi}_{\mathrm{CFM}}(\boldsymbol\theta)
=\mathbb E_{t\sim\rho(t)}\,\mathbb E_{c\sim\pi(c)}\,\mathbb E_{\boldsymbol z_t\sim p_t(\boldsymbol z\mid c)}
\bigl[\lambda(t)D_\Phi\bigl(\boldsymbol u_t(\boldsymbol z_t\mid c),\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z_t,t)\bigr)\bigr],\\
\mathcal L^{\Phi}_{\mathrm{FM}}(\boldsymbol\theta)
=\mathbb E_{t\sim\rho(t)}\,\mathbb E_{\boldsymbol z_t\sim p_t(\boldsymbol z)}
\bigl[\lambda(t)D_\Phi\bigl(\boldsymbol v_t(\boldsymbol z_t),\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z_t,t)\bigr)\bigr].
\end{gathered}
$$
两者的参数梯度仍然相同，总体最优解仍是边缘速度 $\boldsymbol v_t(\boldsymbol z)$。原因就在上面说的第二条性质。对第二个变量求梯度，$\Phi(\boldsymbol u)$ 不含 $\boldsymbol v$：

<a id="eq-bregman-grad"></a>

$$
\begin{aligned}
\nabla_{\boldsymbol v}D_\Phi(\boldsymbol u,\boldsymbol v)
&=-\nabla\Phi(\boldsymbol v)-\nabla^2\Phi(\boldsymbol v)(\boldsymbol u-\boldsymbol v)+\nabla\Phi(\boldsymbol v)\\
&=-\nabla^2\Phi(\boldsymbol v)(\boldsymbol u-\boldsymbol v).
\end{aligned}
$$
它对第一个变量 $\boldsymbol u$ 是仿射的。固定 $(t,\boldsymbol z_t=\boldsymbol z)$，$\boldsymbol v=\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)$ 不含 $c$，对后验 $r_t(c\mid\boldsymbol z)$ 取平均：

<a id="eq-bregman-posterior"></a>

$$
\begin{aligned}
\mathbb E_{c\sim r_t(c\mid\boldsymbol z)}\bigl[\nabla_{\boldsymbol v}D_\Phi(\boldsymbol u_t(\boldsymbol z\mid c),\boldsymbol v)\bigr]
&=-\nabla^2\Phi(\boldsymbol v)\bigl(\mathbb E_{c\sim r_t(c\mid\boldsymbol z)}[\boldsymbol u_t(\boldsymbol z\mid c)]-\boldsymbol v\bigr)\\
&=-\nabla^2\Phi(\boldsymbol v)\bigl(\boldsymbol v_t(\boldsymbol z)-\boldsymbol v\bigr)
&&(\text{后验平均公式})\\
&=\nabla_{\boldsymbol v}D_\Phi(\boldsymbol v_t(\boldsymbol z),\boldsymbol v).
\end{aligned}
$$
也就是说，对条件标签求平均后的梯度，等于直接用边缘标签的梯度。再乘上网络的 Jacobian $\boldsymbol J_{\boldsymbol\theta}=\partial\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)/\partial\boldsymbol\theta$ 就得到参数梯度：$\mathcal L^{\Phi}_{\mathrm{CFM}}$ 的梯度是 $\lambda(t)\boldsymbol J_{\boldsymbol\theta}^\top\nabla_{\boldsymbol v}D_\Phi$ 在 $(t,c,\boldsymbol z_t)$ 下的期望。按 $\pi(c)p_t(\boldsymbol z\mid c)=p_t(\boldsymbol z)r_t(c\mid\boldsymbol z)$ 改写为先对 $\boldsymbol z_t\sim p_t$、再对 $c\sim r_t(c\mid\boldsymbol z_t)$ 取期望，内层期望正是上式，所以 $\nabla_{\boldsymbol\theta}\mathcal L^{\Phi}_{\mathrm{CFM}}=\nabla_{\boldsymbol\theta}\mathcal L^{\Phi}_{\mathrm{FM}}$。最后，$D_\Phi(\boldsymbol v_t(\boldsymbol z),\boldsymbol v)\ge 0$ 且仅在 $\boldsymbol v=\boldsymbol v_t(\boldsymbol z)$ 时取零，所以逐点最小化 $\mathcal L^{\Phi}_{\mathrm{FM}}$ 的解是边缘速度。

与平方误差不同，一般的 Bregman 散度下 $\mathcal L^{\Phi}_{\mathrm{CFM}}-\mathcal L^{\Phi}_{\mathrm{FM}}$ 不一定是常数，但两者的梯度处处相同，这已经足够保证训练等价。

<a id="sec-regression-method-map"></a>

到这里，边缘目标（FM）与条件目标（CFM）都已定义清楚，可以对照[框架关系图](/notes/diffusion-theory/03-ode-and-density/#fig-flow-framework)看文献中几种常见的回归方法在训练时各自指定什么；它们训练出的速度网络在生成时都配合同样的 ODE 求解器。

| 名称 | 训练时选择什么 | 本书对应计算 |
|---|---|---|
| FM | 一条目标密度路径及产生它的速度 | [理想速度回归](#sec-ideal-fm) |
| CFM | 容易采样的条件路径与条件速度 | [条件混合](#sec-conditional-mixture)、[梯度等价](#sec-cfm-gradient) |
| Rectified Flow | 端点 coupling、直线插值与位移标签 | [直线回归](#sec-1)、[reflow](/notes/diffusion-theory/07-coupling-ot-reflow/#sec-reflow-role) |
| Stochastic Interpolants | 插值函数、端点联合分布与可选额外噪声 | [速度与 score 标签](/notes/diffusion-theory/09-stochastic-bridges/#sec-interpolant-framework) |
| Diffusion 路径的 FM | VP/VE 等 Gaussian 条件路径 | [均值与方差代入](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-ve-vp-conditional) |

其中 [Rectified Flow](https://arxiv.org/abs/2209.03003v1) 的直线速度回归，在代数上就是 CFM 取两端点线性插值的情形；它的 reflow 步骤再用已训练 ODE 的输出重新配对噪声与数据。[Stochastic Interpolants](https://arxiv.org/abs/2303.08797v3) 允许在插值中额外加入独立的 Gaussian 噪声，同时为 ODE 与 SDE 提供回归标签。<span style="color: #B52B2B;">训练时，状态样本与速度标签都由已知端点直接算出；网络只看当前状态与时间，在 MSE 下学到的是同一位置上条件标签的后验均值。生成时不需要数据端点，从先验噪声出发积分这个边缘速度场即可。</span>

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：条件标签：梯度相同，方差更大</div>

用条件标签 $\boldsymbol u_t(\boldsymbol z\mid c)$ 代替写不出的边缘标签 $\boldsymbol v_t(\boldsymbol z)$，loss 只差一个与参数无关的常数，梯度的期望完全相同，最优解不变。代价是每个样本的梯度多出一项零均值的噪声，经过同一位置的条件速度越分散，噪声越大。

</div>

<a id="sec-4"></a>

## 4. Gaussian 条件 flow：把路径与标签实际构造出来

<a id="sec-gaussian-affine-flow"></a>

### 4.1. 先指定 Gaussian 条件 flow，再求速度

梯度等价定理把训练归结为回归条件速度 $\boldsymbol u_t(\boldsymbol z_t\mid c)$。剩下的问题是选哪一族条件路径：它要容易采样、容易求逆、容易对时间求导，这样才能由训练样本和随机噪声直接算出 $\boldsymbol z_t$ 与 $\boldsymbol u_t(\boldsymbol z_t\mid c)$。[Flow Matching](https://arxiv.org/abs/2210.02747v2) 的选择是：以数据端点 $c=\boldsymbol x$ 为索引，用仿射映射把标准 Gaussian 噪声 $\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$ 变成指定均值与方差的条件 Gaussian，再对映射求时间导数得到条件速度。注意条件映射只在训练时用来构造带噪状态和标签（它要用到数据端点 $\boldsymbol x$）；生成时积分的是网络学到的边缘速度场。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：仿射 Gaussian 条件 flow 的速度</div>

<strong>定理。</strong> 固定数据端点 $\boldsymbol x\in\mathbb R^d$。设均值函数 $\boldsymbol\mu:[0,1]\times\mathbb R^d\to\mathbb R^d$ 与标准差函数 $\sigma:[0,1]\times\mathbb R^d\to(0,\infty)$ 对时间可微，时间切片记作 $\boldsymbol\mu_t(\boldsymbol x):=\boldsymbol\mu(t,\boldsymbol x)$ 与 $\sigma_t(\boldsymbol x):=\sigma(t,\boldsymbol x)$，且 $\boldsymbol\mu_0(\boldsymbol x)=\boldsymbol0$、$\sigma_0(\boldsymbol x)=1$。条件映射记为 $\boldsymbol\psi:[0,1]\times\mathbb R^d\times\mathbb R^d\to\mathbb R^d$，输入依次为时间 $t$、初始噪声 $\boldsymbol e$ 与数据端点 $\boldsymbol x$，时间切片写为 $\boldsymbol\psi_t(\boldsymbol e\mid\boldsymbol x)$（求时间导数时固定 $\boldsymbol e,\boldsymbol x$，求空间逆映射时固定 $t,\boldsymbol x$）。令 $\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$，仿射条件映射及其给出的条件密度为

<a id="eq-gaussian-affine-definition"></a>

$$
\boldsymbol\psi_t(\boldsymbol e\mid\boldsymbol x)
=\boldsymbol\mu_t(\boldsymbol x)+\sigma_t(\boldsymbol x)\boldsymbol e,\qquad p_t(\boldsymbol z\mid\boldsymbol x)
=\mathcal N\!\left(\boldsymbol z;\boldsymbol\mu_t(\boldsymbol x),
\sigma_t(\boldsymbol x)^2\boldsymbol I_d\right).
$$
$t=0$ 时 $\boldsymbol\psi_0(\boldsymbol e\mid\boldsymbol x)=\boldsymbol e$ 是恒等映射。这族映射在时刻 $t$、位置 $\boldsymbol z$ 处确定的条件速度为

<a id="eq-gaussian-affine-velocity"></a>

$$
\boldsymbol u_t(\boldsymbol z\mid\boldsymbol x)
=\frac{\partial_t\sigma_t(\boldsymbol x)}{\sigma_t(\boldsymbol x)}
[\boldsymbol z-\boldsymbol\mu_t(\boldsymbol x)]
+\partial_t\boldsymbol\mu_t(\boldsymbol x).
$$
</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 用[速度反解公式](/notes/diffusion-theory/03-ode-and-density/#eq-flow-field-inverse)：固定 $\boldsymbol x$ 与 $\boldsymbol e$，对 $\boldsymbol\psi_t(\boldsymbol e\mid\boldsymbol x)$ 关于 $t$ 求偏导，再代入逆映射 $\boldsymbol e=\boldsymbol\psi_t^{-1}(\boldsymbol z\mid\boldsymbol x)$ 消去 $\boldsymbol e$：

<a id="eq-gaussian-affine-proof"></a>

$$
\begin{gathered}
\frac{\partial}{\partial t}\boldsymbol\psi_t(\boldsymbol e\mid\boldsymbol x)
=\partial_t\boldsymbol\mu_t(\boldsymbol x)
+\partial_t\sigma_t(\boldsymbol x)\boldsymbol e,\qquad \boldsymbol\psi_t^{-1}(\boldsymbol z\mid\boldsymbol x)
=\frac{\boldsymbol z-\boldsymbol\mu_t(\boldsymbol x)}{\sigma_t(\boldsymbol x)},\\
\boldsymbol u_t(\boldsymbol z\mid\boldsymbol x)
=\left.\partial_t\boldsymbol\psi_t(\boldsymbol e\mid\boldsymbol x)
\right|_{\boldsymbol e=\boldsymbol\psi_t^{-1}(\boldsymbol z\mid\boldsymbol x)}
=\partial_t\boldsymbol\mu_t(\boldsymbol x)
+\frac{\partial_t\sigma_t(\boldsymbol x)}{\sigma_t(\boldsymbol x)}
[\boldsymbol z-\boldsymbol\mu_t(\boldsymbol x)].
\end{gathered}
$$
再核对 $\boldsymbol z_t=\boldsymbol\psi_t(\boldsymbol e\mid\boldsymbol x)$ 的密度。仿射映射关于 $\boldsymbol e$ 的 Jacobian 是 $\sigma_t(\boldsymbol x)\boldsymbol I_d$，行列式为 $\sigma_t(\boldsymbol x)^d>0$，由[换元公式](/notes/diffusion-theory/03-ode-and-density/#sec-5)得

<a id="eq-gaussian-affine-density"></a>

$$
\begin{aligned}
p_t(\boldsymbol z\mid\boldsymbol x)
&=\frac{1}{\sigma_t(\boldsymbol x)^d}(2\pi)^{-d/2}
\exp\!\left[-\frac12\left\|\frac{\boldsymbol z-\boldsymbol\mu_t(\boldsymbol x)}{\sigma_t(\boldsymbol x)}\right\|^2\right]\\
&=(2\pi\sigma_t(\boldsymbol x)^2)^{-d/2}
\exp\!\left[-\frac{\|\boldsymbol z-\boldsymbol\mu_t(\boldsymbol x)\|^2}{2\sigma_t(\boldsymbol x)^2}\right].
\end{aligned}
$$
所以 $\boldsymbol\psi_t(\boldsymbol e\mid\boldsymbol x)$ 的密度正是 $p_t(\boldsymbol z\mid\boldsymbol x)$，$\boldsymbol u_t(\boldsymbol z\mid\boldsymbol x)$ 是驱动这条条件路径的速度场。

</div>

<span style="color: #B52B2B;">选定 $\boldsymbol\mu_t(\boldsymbol x)$ 与 $\sigma_t(\boldsymbol x)$ 后，训练时只需抽标准正态噪声 $\boldsymbol e$，算出带噪状态 $\boldsymbol z_t=\boldsymbol\mu_t(\boldsymbol x)+\sigma_t(\boldsymbol x)\boldsymbol e$ 和速度标签 $\partial_t\boldsymbol\mu_t(\boldsymbol x)+\partial_t\sigma_t(\boldsymbol x)\boldsymbol e$；网络看不到 $\boldsymbol x$，MSE 回归会把这些标签平均成生成所需的边缘速度场。</span>正如[旋转算例](/notes/diffusion-theory/03-ode-and-density/#sec-density-rotation)所示，只给条件 Gaussian 密度族而不指定 $\boldsymbol\psi_t$，速度场还可以叠加保持 Gaussian 密度不变的旋转分量；显式指定仿射映射才唯一确定了上述条件速度。另外，逆映射和条件密度都要求 $\sigma_t(\boldsymbol x)>0$，所以下面先在末端标准差 $\sigma_{\min}>0$ 的情形写出具体路径，再分析 $\sigma_{\min}\to 0$ 的极限。

<a id="sec-positive-sigma-path"></a>

取常数 $0<\sigma_{\min}<1$，让条件均值随 $t$ 线性移向 $\boldsymbol x$，条件标准差从 $1$ 线性降到 $\sigma_{\min}$。抽 $\boldsymbol x\sim p_{\mathrm{data}}(\boldsymbol x)$ 与独立的 $\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$，记时刻 $t$ 的状态为 $\boldsymbol z_t\in\mathbb R^d$，固定 $(\boldsymbol e,\boldsymbol x)$ 对 $t$ 求导得到速度标签 $\boldsymbol u_t=\frac{d}{dt}\boldsymbol z_t\in\mathbb R^d$。代入[仿射速度公式](#eq-gaussian-affine-velocity)，得到这条路径的均值、标准差、状态样本、速度标签与条件速度场：

<a id="eq-positive-sigma-path"></a>

$$
\begin{gathered}
\boldsymbol\mu_t(\boldsymbol x)=t\boldsymbol x,\qquad
\sigma_t(\boldsymbol x)=1-(1-\sigma_{\min})t,\qquad \boldsymbol z_t=t\boldsymbol x+[1-(1-\sigma_{\min})t]\boldsymbol e,\\
\boldsymbol u_t=\boldsymbol x-(1-\sigma_{\min})\boldsymbol e,\\
\boldsymbol u_t(\boldsymbol z\mid\boldsymbol x)
=\boldsymbol x-\frac{1-\sigma_{\min}}{1-(1-\sigma_{\min})t}(\boldsymbol z-t\boldsymbol x)
=\frac{\boldsymbol x-(1-\sigma_{\min})\boldsymbol z}{1-(1-\sigma_{\min})t}.
\end{gathered}
$$
这就是 [Flow Matching](https://arxiv.org/abs/2210.02747v2) 中的条件最优输运（conditional OT）路径：固定一个数据端点 $\boldsymbol x$ 时，从 $\mathcal N(\boldsymbol0,\boldsymbol I_d)$ 到 $\mathcal N(\boldsymbol x,\sigma_{\min}^2\boldsymbol I_d)$ 的最优输运映射恰好给出上面的直线轨迹（它与边缘分布之间全局最优 coupling 的区别见[条件直线与边缘 OT](/notes/diffusion-theory/07-coupling-ot-reflow/)）。令 $\sigma_{\min}\to 0$，轨迹与标签简化为 $\boldsymbol z_t=t\boldsymbol x+(1-t)\boldsymbol e$ 与 $\boldsymbol u_t=\boldsymbol x-\boldsymbol e$。这个极限是否安全？下一节先算出 $\sigma_{\min}>0$ 时的终点分布。

<a id="sec-endpoint-convolution"></a>

### 4.2. 正的末端噪声为何只近似数据分布

保留 $\sigma_{\min}>0$ 的好处是：条件密度 $p_t(\boldsymbol z\mid\boldsymbol x)$、逆映射 $\boldsymbol\psi_t^{-1}(\boldsymbol z\mid\boldsymbol x)$ 和[条件速度](#eq-gaussian-affine-velocity)在闭区间 $[0,1]$ 上处处良定义。代价是终点不再精确等于数据分布。固定 $\boldsymbol x$，终点条件密度为 $p_1(\boldsymbol z\mid\boldsymbol x)=\mathcal N(\boldsymbol z;\boldsymbol x,\sigma_{\min}^2\boldsymbol I_d)$；抽 $\boldsymbol x\sim p_{\mathrm{data}}(\boldsymbol x)$ 与独立的 $\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$，终点状态为 $\boldsymbol z_1=\boldsymbol x+\sigma_{\min}\boldsymbol e$，其边缘密度 $p_1^{\sigma_{\min}}(\boldsymbol z)$ 是数据分布与各向同性 Gaussian 核的卷积：

<a id="eq-endpoint-convolution"></a>

$$
p_1^{\sigma_{\min}}(\boldsymbol z)
=\int\mathcal N(\boldsymbol z;\boldsymbol x,\sigma_{\min}^2\boldsymbol I_d)
\,p_{\mathrm{data}}(\boldsymbol x)\,d\boldsymbol x =(p_{\mathrm{data}}*\mathcal N(\boldsymbol0,\sigma_{\min}^2\boldsymbol I_d))(\boldsymbol z).
$$
[边缘混合积分](#eq-25)之所以能写成卷积，是因为 $p_1(\boldsymbol z\mid\boldsymbol x)$ 只依赖 $\boldsymbol z-\boldsymbol x$；训练集有限时把积分换成对样本的平均，就得到[后文的经验 Gaussian 混合](#eq-intro-14)。<span style="color: #B52B2B;">$\sigma_{\min}>0$ 时，模型学的终点分布是“每个训练样本加上标准差为 $\sigma_{\min}$ 的独立 Gaussian 噪声”之后的平滑分布，而不是数据分布本身。</span>当 $\sigma_{\min}\to 0$ 时，任取有界连续测试函数 $f:\mathbb R^d\to\mathbb R$，由控制收敛定理得到弱收敛：

<a id="eq-endpoint-weak-limit"></a>

$$
\int f(\boldsymbol z)p_1^{\sigma_{\min}}(\boldsymbol z)\,d\boldsymbol z
=\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}(\boldsymbol x)}
\mathbb E_{\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}
[f(\boldsymbol x+\sigma_{\min}\boldsymbol e)] \longrightarrow
\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}(\boldsymbol x)}[f(\boldsymbol x)].
$$
对每对固定的 $(\boldsymbol x,\boldsymbol e)$，$\boldsymbol x+\sigma_{\min}\boldsymbol e\to\boldsymbol x$，所以 $f(\boldsymbol x+\sigma_{\min}\boldsymbol e)\to f(\boldsymbol x)$；$f$ 有界，控制收敛定理允许极限与期望交换。因此 $\sigma_{\min}\to 0$ 时 $p_1^{\sigma_{\min}}$ 恢复目标数据分布 $P_{\mathrm{data}}$。

同样，若把条件索引取为端点对 $c=(\boldsymbol e,\boldsymbol x)$，又希望给定端点对后的条件路径在 $[0,1]$ 上始终有光滑的 Gaussian 密度，可以围绕直线中心 $(1-t)\boldsymbol e+t\boldsymbol x$ 加一个固定的小标准差 $\bar\sigma>0$：

<a id="eq-gaussian-conditional-path"></a>

$$
p_t^{\bar\sigma}(\boldsymbol z\mid\boldsymbol e,\boldsymbol x)
=\mathcal N\!\left(\boldsymbol z;(1-t)\boldsymbol e+t\boldsymbol x,\bar\sigma^2\boldsymbol I_d\right),
\qquad \boldsymbol u_t(\boldsymbol z\mid\boldsymbol e,\boldsymbol x)=\boldsymbol x-\boldsymbol e.
$$
对固定的 $(\boldsymbol e,\boldsymbol x)$，$p_t^{\bar\sigma}(\boldsymbol z\mid\boldsymbol e,\boldsymbol x)$ 以常速度 $\boldsymbol x-\boldsymbol e$ 整体平移，自然满足[条件连续性方程](#eq-24)。

<a id="fig-flowmatching-2"></a>



![固定数据端点 $\boldsymbol x$（橙点）时的条件 score（上，VP 路径）与条件速度（下，直线路径）；蓝点为原点，箭头只表示方向，底色越深模长越大。score 的方向随 $t$ 改变，直线路径的条件速度始终指向 $\boldsymbol x$，方向不变。参照原图重绘。 [ref](https://arxiv.org/pdf/2210.02747v2)](/notes-assets/diff_theory/figures/redraw/cond_score_vs_velocity.png)

<a id="fig-flowmatching-1"></a>



![Flow Matching 模型生成的 ImageNet-128 样本。 [ref](https://arxiv.org/pdf/2210.02747v2)](/notes-assets/diff_theory/figures/papers/flowmatching-fig1.png)

[条件路径对照图](#fig-flowmatching-2)比较了固定一个数据端点时 diffusion 路径与条件 OT 路径的几何形态，[生成样本图](#fig-flowmatching-1)是这一框架在 ImageNet-128 上的生成结果。注意图中画的是给定数据端点的条件场，生成时求解的是对端点取后验平均后的边缘速度场。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：Gaussian 条件 flow 让路径与标签都有闭式</div>

选定均值 $\boldsymbol\mu_t(\boldsymbol x)$ 与标准差 $\sigma_t(\boldsymbol x)$ 后，带噪状态 $\boldsymbol z_t=\boldsymbol\mu_t+\sigma_t\boldsymbol e$ 和速度标签 $\partial_t\boldsymbol\mu_t+\partial_t\sigma_t\,\boldsymbol e$ 都能由一对 $(\boldsymbol e,\boldsymbol x)$ 直接算出，训练不需要解任何方程。末端噪声 $\sigma_{\min}>0$ 时，学到的是数据加小噪声后的平滑分布。

</div>

<a id="sec-fm-three-theorems"></a>

到这里三个定理都已就位：[仿射 Gaussian 条件 flow](#sec-gaussian-affine-flow)给出由噪声和数据端点直接计算带噪状态与条件标签的公式；[条件混合定理](#sec-conditional-mixture)保证条件速度的后验平均满足边缘连续性方程；[梯度等价定理](#sec-cfm-gradient)保证用 MSE 回归条件标签与拟合边缘速度的梯度相同（[第 5 章的 VE/VP 条件路径](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-ve-vp-conditional)会把 diffusion 的均值与方差代入同一套 Gaussian 公式，并与 Fokker–Planck 方程核对）。写训练代码时，若在[条件 OT 路径](#eq-positive-sigma-path)中直接取 $\sigma_{\min}=0$（或在[双端点路径](#eq-gaussian-conditional-path)中取 $\bar\sigma=0$），带噪状态就是噪声与数据的确定性插值 $\boldsymbol z_t=(1-t)\boldsymbol e+t\boldsymbol x$，标签是与时间无关的位移 $\boldsymbol x-\boldsymbol e$。第 5 节专门展开这一直线插值：先写出一般 coupling 下的完整训练流程与条件期望分解，再用光滑测试函数直接验证 $\bar\sigma=0$ 时的连续性方程，最后在 Gaussian 算例中算出后验均值与不可约 loss 的闭式。

<a id="intro-sec-3"></a>

## 5. 直线插值：从三个定理到完整训练

现在把一般框架落到最常用的直线插值上。为了同时涵盖独立配对与更一般的配对方式，我们先指定一个以 $P_0$ 与 $P_1=P_{\mathrm{data}}$ 为边缘分布的联合分布 $\pi$，称为噪声与数据之间的 coupling（对应[条件混合定理](#sec-conditional-mixture)中的双端点索引 $c=(\boldsymbol e,\boldsymbol x)$）。最常见的选择是独立抽取两个端点；两端分别有密度 $p_0(\boldsymbol e)$ 与 $p_1(\boldsymbol x)$ 时，独立 coupling 的联合密度是乘积：

<a id="eq-intro-4"></a>

$$
(\boldsymbol e,\boldsymbol x)\sim p_0(\boldsymbol e)\,p_1(\boldsymbol x).
$$
一般的 coupling $\pi$ 允许 $\boldsymbol e$ 与 $\boldsymbol x$ 相关，只要两个边缘分布分别是 $P_0$ 与 $P_1$：

<a id="eq-intro-5"></a>

$$
(\boldsymbol e,\boldsymbol x)\sim\pi
\quad\Longrightarrow\quad
\boldsymbol e\sim p_0,\qquad \boldsymbol x\sim p_1.
$$
$\pi$ 有联合密度 $\pi:\mathbb R^d\times\mathbb R^d\to[0,\infty)$ 时，边缘条件就是 $\int\pi(\boldsymbol e,\boldsymbol x)\,d\boldsymbol x=p_0(\boldsymbol e)$ 与 $\int\pi(\boldsymbol e,\boldsymbol x)\,d\boldsymbol e=p_1(\boldsymbol x)$。抽一对端点 $(\boldsymbol e,\boldsymbol x)\sim\pi$，在两者之间线性插值，时刻 $t\in[0,1]$ 的状态记作 $d$ 维随机向量 $\boldsymbol z_t$（分布记作 $P_t$，有密度时记作 $p_t(\boldsymbol z)$）：

<a id="eq-intro-6"></a>

$$
\boldsymbol z_t=(1-t)\boldsymbol e+t\boldsymbol x,
$$
两端满足 $\boldsymbol z_0=\boldsymbol e\sim p_0$、$\boldsymbol z_1=\boldsymbol x\sim p_1$。固定端点对 $(\boldsymbol e,\boldsymbol x)$ 对 $t$ 求导，得到 $d$ 维速度标签 $\boldsymbol u$：

<a id="eq-intro-7"></a>

$$
\boldsymbol u=\frac{d\boldsymbol z_t}{dt}=-\boldsymbol e+\boldsymbol x .
$$
直线的速度不随 $t$ 变，所以标签记作不带时间下标的 $\boldsymbol u$（一般曲线插值的标签仍记作 $\boldsymbol u_t$）。生成时我们只能抽初始噪声，不知道会走到哪个数据端点，所以网络 $\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z_t,t)$ 的输入只有 $\boldsymbol z_t$ 与 $t$。而同一时刻的同一位置 $\boldsymbol z$ 往往有多条连接不同端点对的线段经过，各自携带不同的标签 $\boldsymbol u=\boldsymbol x-\boldsymbol e$，这正是 §1 两点算例中的情形。下面先写出训练与采样的计算流程（§5.1），再用 §1 的定理写出最优回归函数与不可约 loss（[§5.2](#sec-1)），并用光滑测试函数直接验证这个速度场生成的分布就是插值分布 $P_t$（[§5.3](#sec-3)）。本节记号如下：

| 符号 | 含义与类型 |
|---|---|
| $\pi$ | 噪声与数据的联合分布，即 coupling |
| $\pi(\boldsymbol e,\boldsymbol x)$ | 联合密度（存在时），标量 |
| $\boldsymbol z_t,p_t$ | 训练插值的 $d$ 维随机状态及其分布 |
| $\boldsymbol u_t$ | 给定端点后，对插值求导得到的 $d$ 维速度标签 |
| $\boldsymbol u=\boldsymbol x-\boldsymbol e$ | 直线插值的速度标签，与时间无关 |

<a id="intro-sec-5"></a>

### 5.1. 同一批端点怎样组成一次训练

给定时间采样密度 $\rho(t)$ 与正权重 $\lambda(t)>0$（基础设置取均匀分布 $\rho(t)=1$ 与常权重 $\lambda(t)=1$），一次训练采样依次是：抽端点对 $(\boldsymbol e,\boldsymbol x)\sim\pi$ 与时刻 $t\sim\rho(t)$，算出插值状态 $\boldsymbol z\in\mathbb R^d$ 与速度标签 $\boldsymbol u\in\mathbb R^d$：

<a id="eq-intro-19"></a>

$$
(\boldsymbol e,\boldsymbol x)\sim\pi,\qquad t\sim\rho(t),\qquad \boldsymbol z=(1-t)\boldsymbol e+t\boldsymbol x,\qquad \boldsymbol u=\boldsymbol x-\boldsymbol e,
$$
然后最小化网络输出与标签之间的加权 MSE：

<a id="eq-intro-20"></a>

$$
\begin{aligned}
\mathcal L(\boldsymbol\theta)
&=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\,
  \mathbb E_{t\sim\rho(t)}
  \left[\lambda(t)\|\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)-\boldsymbol u\|^2\right]\\
&=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\,
  \mathbb E_{t\sim\rho(t)}\!\left[
  \lambda(t)\left\|\boldsymbol v_{\boldsymbol\theta}
  \big((1-t)\boldsymbol e+t\boldsymbol x,t\big)
  -(\boldsymbol x-\boldsymbol e)\right\|^2\right].
\end{aligned}
$$
外层期望对端点对求平均，内层对独立抽取的 $t$ 求平均；$\|\cdot\|^2$ 对 $d$ 个坐标的误差平方求和。对 $\boldsymbol\theta$ 求梯度时，本次抽到的端点、时刻、状态与标签都是常数。训练完成后，生成沿用[上一章的 CNF](/notes/diffusion-theory/03-ode-and-density/)：从 $p_0$ 抽新的初始噪声 $\boldsymbol y_0$，沿网络给出的速度场解 ODE：

<a id="eq-intro-21"></a>

$$
\boldsymbol y_0\sim p_0(\boldsymbol z),\qquad \frac{d}{dt}\boldsymbol y_t=\boldsymbol v_{\boldsymbol\theta}(\boldsymbol y_t,t).
$$
对比[训练采样](#eq-intro-19)与[生成 ODE](#eq-intro-21)：训练时已知终点 $\boldsymbol x$，用线段 $\boldsymbol z_t=(1-t)\boldsymbol e+t\boldsymbol x$ 构造输入与标签；生成时只有初始状态 $\boldsymbol y_0$，每个时刻只用 $(\boldsymbol y_t,t)$ 查询网络。两者要靠两件事衔接：MSE 在每个 $(\boldsymbol z,t)$ 处确定的最优预测是什么；由它生成的轨迹 $\boldsymbol y_t$ 是否与插值 $\boldsymbol z_t$ 有相同的分布。下面依次回答。

<a id="intro-sec-6"></a>

<a id="sec-1"></a>

### 5.2. 训练标签怎样确定最优回归函数

§1 的[条件均值定理](#thm-regression-conditional-mean)对直线插值同样成立，这里把它写成训练损失的分解，并说明不可约部分的含义。固定时刻 $t\in[0,1]$，[训练损失](#eq-intro-20)在时刻 $t$ 的部分及其最优回归函数为

<a id="sec-2"></a>
<a id="eq-1"></a>

<a id="eq-3"></a>

$$
\mathcal L_t(\boldsymbol{\theta})=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\|\boldsymbol{v}_{\boldsymbol{\theta}}(\boldsymbol{z}_t,t)-\boldsymbol{u}\|^2,\qquad
\boldsymbol v_t(\boldsymbol z):=
 \mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}
 [\boldsymbol u\mid\boldsymbol z_t=\boldsymbol z].
$$
设 $\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\|\boldsymbol u\|^2<\infty$。在[条件均值定理](#thm-regression-conditional-mean)中取 $\boldsymbol f=\boldsymbol v_{\boldsymbol\theta}(\cdot,t)$，单时刻损失分解为网络对条件均值的拟合误差与标签的条件方差 $C_t$ 之和：

<a id="eq-2"></a>
<a id="eq-4"></a>
<a id="eq-5"></a>
<a id="eq-6"></a>

<a id="eq-7"></a>

$$
\begin{gathered}
\boxed{\mathcal L_t(\boldsymbol\theta)
=\underbrace{\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}
 \|\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z_t,t)
   -\boldsymbol v_t(\boldsymbol z_t)\|^2}_{\text{网络可以减小的拟合误差}}+C_t},\\
\begin{aligned}
C_t
&=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}
 \|\boldsymbol u-\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}
 [\boldsymbol u\mid\boldsymbol z_t]\|^2\\
&=\underbrace{\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}
 \operatorname{tr}\operatorname{Cov}(\boldsymbol u\mid\boldsymbol z_t)}_{\text{标签的条件方差，与网络参数无关}}.
\end{aligned}
\end{gathered}
$$
这正是[梯度等价定理](#sec-cfm-gradient)在直线插值下的具体形式：$C_t$ 只由 coupling $\pi$ 与 $t$ 决定，不含 $\boldsymbol\theta$；最小化 $\mathcal L_t(\boldsymbol\theta)$ 等价于让网络输出逼近条件均值 $\boldsymbol v_t(\boldsymbol z_t)$。再对 $t\sim\rho(t)$ 与权重 $\lambda(t)$ 积分，总体 CFM 损失为

<a id="eq-8"></a>

$$
\begin{aligned}
\mathcal L_{\mathrm{CFM}}(\boldsymbol\theta)
&=\int_0^1\rho(t)\lambda(t)\mathcal L_t(\boldsymbol\theta)\,dt\\
&=\int_0^1\rho(t)\lambda(t)
\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}\|\boldsymbol{v}_{\boldsymbol{\theta}}(\boldsymbol{z}_t,t)-\boldsymbol{v}_t(\boldsymbol{z}_t)\|^2\,dt
+\int_0^1\rho(t)\lambda(t)C_t\,dt.
\end{aligned}
$$
只要 $\rho(t)\lambda(t)>0$ 在 $(0,1)$ 上成立，每个时刻的逐点最优回归函数都是 $\boldsymbol v_t(\boldsymbol z)$（网络容量有限时，不同 $\lambda(t)$ 之间的折中见[第 8 节](#sec-loss-weights)）。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：loss 降不到零不说明网络没学好</div>

CFM 损失等于网络对条件均值 $\boldsymbol v_t$ 的拟合误差加上不可约项 $C_t$。$C_t$ 是同一位置上标签本身的分散程度，只由 coupling 与 $t$ 决定，任何网络都去不掉；衡量训练好坏的是拟合误差那一项。

</div>

训练与生成代码见[代码附录](/notes/diffusion-theory/appendix-code/#code-cfm)：每次更新抽数据、噪声与时刻，构造 $\boldsymbol z_t=(1-t)\boldsymbol e+t\boldsymbol x$，回归位移 $\boldsymbol x-\boldsymbol e$；训练循环里不解 ODE。

<a id="sec-training-endpoints"></a>

原始 $x$-pred 或 ε-pred 头需要把训练时间截断在内部区间 $[\delta,1-\delta]$（$0<\delta<1/2$），这时只有 $t\in[\delta,1-\delta]$ 上的速度场受到监督。对独立的 $\boldsymbol e\sim p_0(\boldsymbol e)$ 与 $\boldsymbol x\sim p_1(\boldsymbol x)$，区间两端的插值分布为

<a id="eq-interior-endpoint-laws"></a>

$$
\begin{gathered}
(1-\delta)\boldsymbol e+\delta\boldsymbol x\sim p_\delta(\boldsymbol z),\\
\delta\boldsymbol e+(1-\delta)\boldsymbol x\sim p_{1-\delta}(\boldsymbol z).
\end{gathered}
$$
所以，即使模型在 $[\delta,1-\delta]$ 内准确学到了 $\boldsymbol v_t(\boldsymbol z)$，它严格对应的 ODE 也只是把 $p_\delta$ 送到 $p_{1-\delta}$。受控实验中，可以用独立抽取的测试样本与噪声按 $(1-\delta)\boldsymbol e+\delta\boldsymbol x$ 构造准确的起始状态，单独检验内部速度场与求解器的精度（见[第 11 章的内部区间实验](/notes/diffusion-theory/10-gaussian-mixture-experiments/#sec-completed-benchmark)）；实际生成时，若直接从 $t=0$ 的标准正态出发积分到 $1-\delta$，或在 $t=1-\delta$ 处再加一步确定性去噪输出数据均值，就会引入两端截断的近似误差。若既想让网络输出数据或噪声预测，又想在整个 $[0,1]$ 上保持速度有界，可以采用带 skip 的参数化 $\hat{\boldsymbol x}_{\boldsymbol\theta}(\boldsymbol z,t)=\boldsymbol z+(1-t)\boldsymbol F_{\boldsymbol\theta}(\boldsymbol z,t)$ 或 $\hat{\boldsymbol e}_{\boldsymbol\theta}(\boldsymbol z,t)=\boldsymbol z-t\boldsymbol F_{\boldsymbol\theta}(\boldsymbol z,t)$：代入速度转换公式后，分子分母中的 $1-t$ 或 $t$ 约去，速度直接由 $\boldsymbol F_{\boldsymbol\theta}(\boldsymbol z,t)$ 给出（详见[输出转换](#sec-5-2)与[skip 信息通路](#sec-15)）。

<a id="sec-3"></a>

### 5.3. 条件均值速度确实生成插值路径

§5.2 说明网络学到的是条件均值 $\boldsymbol v_t$；还要确认沿它解 ODE，得到的分布正是插值分布 $p_t$。[§2 的条件混合定理](#sec-conditional-mixture)不能直接拿来用：它假设给定索引后的条件分布有光滑密度，而直线插值一旦同时给定两个端点，$\boldsymbol z_t$ 就是一个确定的点 $(1-t)\boldsymbol e+t\boldsymbol x$，没有关于 $\boldsymbol z$ 的普通条件密度。结论仍然成立：

<a id="thm-straight-line-continuity"></a>

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：直线插值的条件均值速度生成插值路径</div>

<strong>定理。</strong> 设端点 $(\boldsymbol e,\boldsymbol x)\sim\pi$ 有有限二阶矩，直线插值 $\boldsymbol z_t=(1-t)\boldsymbol e+t\boldsymbol x$ 的密度 $p_t(\boldsymbol z)$ 与条件均值速度 $\boldsymbol v_t(\boldsymbol z)=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol u\mid\boldsymbol z_t=\boldsymbol z]$ 都有连续一阶偏导数。则两者满足连续性方程

<a id="eq-13"></a>

$$
\boxed{\partial_t p_t(\boldsymbol z)=-\nabla_{\boldsymbol z}\cdot[p_t(\boldsymbol z)\boldsymbol{v}_t(\boldsymbol z)].}
$$
因此在 ODE 与连续性方程的解唯一时，从 $\boldsymbol y_0\sim p_0$ 出发解 $\frac{d}{dt}\boldsymbol y_t=\boldsymbol v_t(\boldsymbol y_t)$，每个时刻 $\boldsymbol y_t$ 的分布都等于 $p_t$，终点 $\boldsymbol y_1\sim p_{\mathrm{data}}$。

</div>

证明不需要条件密度：对任意光滑、有界支撑的测试函数 $\varphi$ 求 $\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\varphi(\boldsymbol z_t)]$ 的时间导数，先固定 $\boldsymbol z_t$ 对标签取条件期望，再分部积分，见[附录 F §7](/notes/diffusion-theory/appendix-continuity/#sec-straight-line-continuity-proof)。这一论证只用到端点的分布，对一般的 coupling $\pi$（包括没有光滑密度的情形）同样适用。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：平均标签不改变密度演化</div>

训练时每条线段只提供一个标签 $\boldsymbol u=\boldsymbol x-\boldsymbol e$，网络学到的是同一 $\boldsymbol z$ 处这些标签的平均；这个平均不改变任何测试函数期望的时间导数，所以生成 ODE 的密度沿训练插值指定的路径 $p_t$ 演化。

</div>

<a id="fig-fm-straight-vs-marginal"></a>

![同一批噪声端点。(a) 训练用的条件路径是连接 $(\boldsymbol e,\boldsymbol x)$ 的直线；(b) 沿条件均值速度 $\boldsymbol v_t$ 求解 ODE 得到的轨迹是弯曲的，终点落在数据的各个 mode 上。](/notes-assets/diff_theory/figures/redraw/fm_straight_vs_marginal.png)

下一节在 Gaussian 算例中把 $\boldsymbol v_t$ 与 $C_t$ 显式算出来。

<a id="sec-linear-gaussian-example"></a>

<a id="sec-gaussian-regression"></a>

### 5.4. 在线性 Gaussian 算例中算出后验与不可约 loss

§5.2–§5.3 的结论在独立 Gaussian 端点 $(\boldsymbol e,\boldsymbol x)\sim p_0(\boldsymbol e)p_1(\boldsymbol x)$ 下可以全部写成闭式：先验 $\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$，数据 $\boldsymbol x\sim\mathcal N(\boldsymbol m,\sigma^2\boldsymbol I_d)$；最后推广到有限数据集的 Gaussian 平滑混合。

[上一章的 Gaussian 算例](/notes/diffusion-theory/03-ode-and-density/#intro-sec-4)已经给出 $p_t(\boldsymbol z)=\mathcal N(\boldsymbol z;t\boldsymbol m,V_t\boldsymbol I_d)$，$V_t=(1-t)^2+t^2\sigma^2$，并由仿射轨迹导出速度场 $\boldsymbol v_t(\boldsymbol z)=\boldsymbol m+\frac{1}{2V_t}\frac{dV_t}{dt}(\boldsymbol z-t\boldsymbol m)$。这里换一个角度：从标签的条件期望出发确认它就是同一个速度场，再算出第 3 章没有的不可约 loss $C_t$。先算 $\boldsymbol u=\boldsymbol x-\boldsymbol e$ 的均值、协方差，以及 $\boldsymbol u$ 与 $\boldsymbol z_t$ 的互协方差：

<a id="eq-14"></a>

$$
\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}[\boldsymbol{u}]=\boldsymbol{m},\qquad \operatorname{Cov}(\boldsymbol{u})=(\sigma^2+1)\boldsymbol{I}_d,
$$
<a id="eq-15"></a>

$$
\begin{aligned}
\operatorname{Cov}(\boldsymbol{u},\boldsymbol{z}_t)
&=\operatorname{Cov}(\boldsymbol{x}-\boldsymbol{e},(1-t)\boldsymbol{e}+t\boldsymbol{x})\\&=t\operatorname{Cov}(\boldsymbol{x})-(1-t)\operatorname{Cov}(\boldsymbol{e}) =[t\sigma^2-(1-t)]\boldsymbol{I}_d=:k_t\boldsymbol{I}_d.
\end{aligned}
$$
$\boldsymbol u$ 与 $\boldsymbol z_t$ 是联合 Gaussian，条件期望就是线性回归。为此用协方差系数 $k_t=t\sigma^2-(1-t)$ 与 $V_t=(1-t)^2+t^2\sigma^2$ 构造残差 $\boldsymbol u^{\perp}\in\mathbb R^d$（标签中与 $\boldsymbol z_t$ 不相关的部分）：

<a id="eq-16"></a>

$$
\boldsymbol u^{\perp}=\boldsymbol{u}-\boldsymbol{m}-\frac{k_t}{V_t}(\boldsymbol{z}_t-t\boldsymbol{m}).
$$
它与 $\boldsymbol z_t$ 不相关：

<a id="eq-17"></a>

$$
\operatorname{Cov}(\boldsymbol u^{\perp},\boldsymbol{z}_t)
=k_t\boldsymbol{I}_d-\frac{k_t}{V_t}V_t\boldsymbol{I}_d=\boldsymbol 0.
$$
$(\boldsymbol u^{\perp},\boldsymbol z_t)$ 由独立 Gaussian $(\boldsymbol e,\boldsymbol x)$ 线性组合而成，是联合 Gaussian，所以不相关即独立；又 $\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}[\boldsymbol u^{\perp}]=\boldsymbol 0$。于是对 $\boldsymbol u=\boldsymbol m+\frac{k_t}{V_t}(\boldsymbol z_t-t\boldsymbol m)+\boldsymbol u^{\perp}$ 取条件期望时，$\boldsymbol u^{\perp}$ 的条件期望就是 $\boldsymbol 0$：

<a id="eq-18"></a>

$$
\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}[\boldsymbol{u}\mid \boldsymbol{z}_t=\boldsymbol{z}]
=\boldsymbol{m}+\frac{k_t}{V_t}(\boldsymbol{z}-t\boldsymbol{m}).
$$
<a id="eq-19"></a>
<a id="eq-20"></a>

而 $\frac{dV_t}{dt}=-2(1-t)+2t\sigma^2=2k_t$，所以上式正是[第 3 章由仿射轨迹导出的速度场](/notes/diffusion-theory/03-ode-and-density/#eq-18) $\boldsymbol v_t(\boldsymbol z)=\boldsymbol m+\frac{1}{2V_t}\frac{dV_t}{dt}(\boldsymbol z-t\boldsymbol m)$。沿它解生成 ODE $\frac{d}{dt}\boldsymbol y_t=\boldsymbol v_t(\boldsymbol y_t)$，得到的轨迹是 $\boldsymbol y_t=t\boldsymbol m+\sqrt{V_t}\boldsymbol y_0$。

再算网络精确等于 $\boldsymbol v_t(\boldsymbol z)$ 后仍然剩下的不可约损失 $C_t$。给定 $\boldsymbol z_t$ 时，标签相对条件均值的偏差正是与 $\boldsymbol z_t$ 独立的残差 $\boldsymbol u^{\perp}$，所以 $\operatorname{Cov}(\boldsymbol u\mid\boldsymbol z_t)=\operatorname{Cov}(\boldsymbol u^{\perp})$。按双线性展开：

<a id="eq-21"></a>

$$
\begin{aligned}
\operatorname{Cov}(\boldsymbol u^{\perp})
&=\operatorname{Cov}(\boldsymbol{u})
-\frac{k_t}{V_t}\operatorname{Cov}(\boldsymbol{u},\boldsymbol{z}_t)
-\frac{k_t}{V_t}\operatorname{Cov}(\boldsymbol{z}_t,\boldsymbol{u})
+\frac{k_t^2}{V_t^2}\operatorname{Cov}(\boldsymbol{z}_t)\\&=(1+\sigma^2)\boldsymbol{I}_d-\frac{k_t^2}{V_t}\boldsymbol{I}_d-\frac{k_t^2}{V_t}\boldsymbol{I}_d
+\frac{k_t^2}{V_t}\boldsymbol{I}_d =\left(1+\sigma^2-\frac{k_t^2}{V_t}\right)\boldsymbol{I}_d.
\end{aligned}
$$
于是给定 $\boldsymbol z_t$ 时标签的条件协方差为

<a id="eq-22"></a>

$$
\operatorname{Cov}(\boldsymbol{u}\mid \boldsymbol{z}_t)=\left(\sigma^2+1-\frac{k_t^2}{V_t}\right)\boldsymbol{I}_d.
$$
括号内通分后的分子展开化简：

<a id="eq-23"></a>

$$
\begin{aligned}
(\sigma^2+1)V_t-k_t^2
&=(\sigma^2+1)[(1-t)^2+t^2\sigma^2]-[t\sigma^2-(1-t)]^2\\
&=\sigma^2(1-t)^2+t^2\sigma^4+(1-t)^2+t^2\sigma^2-\bigl[t^2\sigma^4-2t\sigma^2(1-t)+(1-t)^2\bigr]\\
&=\sigma^2(1-t)^2+t^2\sigma^2+2t\sigma^2(1-t)\\
&=\sigma^2[(1-t)+t]^2=\sigma^2.
\end{aligned}
$$
对 $d$ 个坐标求迹，单时刻的不可约 loss 为 $C_t=\operatorname{tr}\operatorname{Cov}(\boldsymbol u\mid\boldsymbol z_t)=d\sigma^2/V_t>0$。它来自同一位置背后不同端点对的速度分散：网络拟合误差 $\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}\|\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z_t,t)-\boldsymbol v_t(\boldsymbol z_t)\|^2$ 降到零时，$\mathcal L_t(\boldsymbol\theta)$ 收敛到 $C_t$，而不是零。

<a id="sec-5"></a>

这个算例也显示了训练插值与生成轨迹的几何关系。训练时，给定端点对的插值是一条匀速直线，不同端点对的直线会在同一时刻穿过同一位置 $\boldsymbol z$，网络在那里学到的是所有经过 $\boldsymbol z$ 的条件速度的后验平均 $\boldsymbol v_t(\boldsymbol z)$。生成时，只要 $\boldsymbol v_t$ 对状态局部 Lipschitz，过每个时空点 $(\boldsymbol z,t)$ 的积分曲线就唯一且互不相交。单条生成轨迹 $\boldsymbol y_t=t\boldsymbol m+\sqrt{V_t}\boldsymbol y_0$ 是弯的（速度随 $\sqrt{V_t}$ 非线性变化，其加速度与有限步积分误差见[第 6 章](/notes/diffusion-theory/06-sampling-and-error/)），但在每个时刻 $t\in[0,1]$，$\boldsymbol y_t$ 与 $\boldsymbol z_t$ 都服从同一个 $\mathcal N(t\boldsymbol m,V_t\boldsymbol I_d)$。

<a id="sec-6"></a>

实际训练集只有有限个样本 $\{\boldsymbol x^{(i)}\}_{i=1}^N$。借助固定的小标准差 $\bar\sigma>0$，上面的单 Gaussian 计算可以推广成显式的 Gaussian 混合。

<a id="intro-empirical-gaussian-mixture"></a>
<a id="intro-sec-3-1"></a>

设训练集为 $\{\boldsymbol x^{(i)}\}_{i=1}^N\subset\mathbb R^d$，上标 $i$ 是样本索引。取固定的 $\bar\sigma>0$，从 $\{1,\ldots,N\}$ 中均匀抽索引 $i$，再独立抽 $\boldsymbol\xi\sim\mathcal N(\boldsymbol 0,\boldsymbol I_d)$，定义平滑后的数据向量 $\boldsymbol x$ 及其密度 $p_1^{\bar\sigma}(\boldsymbol x)$：

<a id="eq-intro-smoothed-data"></a>

$$
\boldsymbol x=\boldsymbol x^{(i)}+\bar\sigma\boldsymbol\xi,\qquad
p_1^{\bar\sigma}(\boldsymbol x)=\frac1N\sum_{i=1}^N
\mathcal N(\boldsymbol x;\boldsymbol x^{(i)},\bar\sigma^2\boldsymbol I_d).
$$
再独立抽初始噪声 $\boldsymbol e\sim\mathcal N(\boldsymbol 0,\boldsymbol I_d)$。固定 $i$ 时，$\boldsymbol z_t=(1-t)\boldsymbol e+t\boldsymbol x=(1-t)\boldsymbol e+t\boldsymbol x^{(i)}+t\bar\sigma\boldsymbol\xi$ 是独立 Gaussian 的线性组合，条件分布仍是各向同性 Gaussian：

<a id="eq-intro-smoothed-interpolation"></a>

$$
\boldsymbol z_t\mid i\sim\mathcal N\!\left(t\boldsymbol x^{(i)},
[(1-t)^2+t^2\bar\sigma^2]\boldsymbol I_d\right).
$$
对 $i$ 求平均，得到任意 $t\in[0,1]$ 的边缘密度 $p_t^{\bar\sigma}(\boldsymbol z)$：

<a id="eq-intro-14"></a>

$$
p_t^{\bar\sigma}(\boldsymbol z)=\frac1N\sum_{i=1}^N
\mathcal N\!\left(\boldsymbol z;t\boldsymbol x^{(i)},
[(1-t)^2+t^2\bar\sigma^2]\boldsymbol I_d\right),\qquad 0\le t\le1.
$$
固定一个训练样本时，插值状态是以 $t\boldsymbol x^{(i)}$ 为均值的 Gaussian；对样本求平均后，中间时刻的边缘密度是 $N$ 个分量的 Gaussian mixture，到 $t=1$ 时集中在每个训练样本周围半径约为 $\bar\sigma$ 的邻域内。

<a id="sec-memorization"></a>

<strong>训练集有限时，精确最优解只会复现训练点。</strong> 取 $\bar\sigma\to0$，平滑数据就是训练集本身的经验分布。此时[最优速度](#thm-regression-conditional-mean)有闭式：后验 $p(i\mid\boldsymbol z_t=\boldsymbol z)$ 正比于 $\mathcal N(\boldsymbol z;t\boldsymbol x^{(i)},(1-t)^2\boldsymbol I_d)$，于是

<a id="eq-empirical-optimal-velocity"></a>

$$
\boldsymbol v_t(\boldsymbol z)=\frac{\sum_{i=1}^Nw_i(\boldsymbol z,t)\,\boldsymbol x^{(i)}-\boldsymbol z}{1-t},\qquad
w_i(\boldsymbol z,t)=\frac{\exp\bigl(-\|\boldsymbol z-t\boldsymbol x^{(i)}\|^2/(2(1-t)^2)\bigr)}{\sum_{j=1}^N\exp\bigl(-\|\boldsymbol z-t\boldsymbol x^{(j)}\|^2/(2(1-t)^2)\bigr)} .
$$
括号里是训练样本按 softmax 权重的加权平均。$t\to1$ 时指数里的分母 $(1-t)^2\to0$，权重集中到离 $\boldsymbol z/t$ 最近的那个训练点上，速度把状态直接拉向它。所以沿 $\boldsymbol v_t$ 解 ODE，终点只能是某个训练样本：训练目标若被精确最小化，模型只会复现训练集。

用第 11 章的三分量 Gaussian 混合（[§1](/notes/diffusion-theory/10-gaussian-mixture-experiments/#sec-1)）验证。从中抽 $N$ 个训练点，用上式把 2000 个固定噪声推到 $t=0.999$（400 步 Heun）；作为对照，再用产生训练集的那个总体混合的精确速度场推同一批噪声。表中"距离"指终点到最近训练点的距离：

| $N$ | 经验最优场：距离 $<0.05$ 的比例 | 经验最优场：中位距离 | 总体场：中位距离 |
|---|---|---|---|
| 10 | 1.000 | 0.002 | 0.325 |
| 100 | 1.000 | 0.002 | 0.104 |
| 1000 | 1.000 | 0.002 | 0.035 |

经验最优场的终点全部落回训练点，中位距离 0.002 只是积分停在 $t=0.999$ 留下的余量。总体场的终点是新样本；它离训练点的距离随 $N$ 减小，只是因为二维平面被训练点铺得越来越密。在 $d=12288$ 维的图像空间里，有限个训练点不可能这样铺满。

那么网络的平滑近似为什么会接近总体分布，而不是随便一个平滑的场？这取决于网络结构与训练过程的归纳偏置，目前没有完整的理论。实验上，[Kadkhodaie et al.](https://arxiv.org/abs/2310.02557) 用两份互不重叠的训练集分别训练去噪网络：训练集小时两个网络各自记住自己的数据；训练集足够大时，它们学到几乎相同的 score，从同一个噪声生成几乎相同的新图像。

<a id="fig-fm-memorization"></a>

![10 个训练点（黑圈）下的生成终点。(a) 精确的经验最优速度场把所有噪声都送回训练点；(b) 总体分布的速度场生成散布在三个 mode 上的新样本。](/notes-assets/diff_theory/figures/redraw/fm_memorization.png)

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：泛化来自学不准，而不是学得准</div>

有限训练集上的 FM 目标有精确最优解，它只会复现训练样本。实际模型能生成新图像，是因为网络没有学到这个尖锐的 softmax 场，而是学到一个更平滑的近似。因此训练 loss 降到经验目标的最小值并不是我们想要的。

</div>

<a id="sec-7"></a>

§5.3 的定理对任意满足边缘约束的 coupling $\pi$ 都成立，不要求 $\boldsymbol e$ 与 $\boldsymbol x$ 独立；而本节的 Gaussian 闭式算例与后文的[噪声预测与 score 换算](#sec-independent-gaussian-score)用到了 $\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$ 且与 $\boldsymbol x$ 独立。

<a id="sec-8"></a>
<a id="eq-28"></a>

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：直线插值 FM 为什么能学出数据分布</div>

MSE 回归把可采样的条件标签 $\boldsymbol u=\boldsymbol x-\boldsymbol e$ 平均成条件均值 $\boldsymbol v_t(\boldsymbol z)=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol u\mid\boldsymbol z_t=\boldsymbol z]$（[§5.2](#sec-1)）；这个速度场与插值密度满足连续性方程（[§5.3](#thm-straight-line-continuity)），所以从 $p_0$ 出发解 ODE 在 $t=1$ 得到数据分布。实际质量还受网络拟合误差、coupling、时间权重和数值求解步数影响。

</div>

<a id="sec-4-2"></a>

## 6. 先确定网络输出代表哪个随机量

§5 让网络直接输出速度。可是同一次训练采样里，数据端点 $\boldsymbol x$、初始噪声 $\boldsymbol e$ 和速度标签 $\boldsymbol u_t$ 都是已知的，网络也可以输出数据或噪声，再换算成生成所需的速度；文献中三种做法都很常见。这就引出本章后半的问题：<strong>网络输出哪个量，有区别吗？</strong> 答案分两层。在总体最优处没有区别：三种最优预测由同一组线性关系相连（本节），也都能换算成 score（§7）。训练时有区别：换算系数依赖 $t$，同样大小的误差折算成不同的 loss，相当于改变了各时刻的权重（§8）；网络容量有限时，输出哪个量还决定 backbone 实际要拟合的函数（§9）。

为了同时涵盖直线插值（$a_t=t,\,b_t=1-t$）与下一章的 diffusion 调度，我们用两个对时间可微的已知函数 $a,b:[0,1]\to\mathbb R$（简记 $a_t=a(t),\,b_t=b(t)$，生成方向一般满足 $a_0=0,b_0=1,a_1=1,b_1=0$）定义线性组合路径及其速度标签（求时间导数时固定端点 $\boldsymbol x,\boldsymbol e\in\mathbb R^d$）：

<a id="eq-101"></a>

<a id="eq-103"></a>

$$
\boldsymbol{z}_t=a_t\boldsymbol{x}+b_t\boldsymbol{e},\qquad \boldsymbol{u}_t=\frac{da_t}{dt}\boldsymbol{x}+\frac{db_t}{dt}\boldsymbol{e}.
$$
端点在 coupling $\pi$ 下有有限二阶矩时，由[条件均值定理](#thm-regression-conditional-mean)，以 $(\boldsymbol z_t,t)$ 为输入分别回归 $\boldsymbol x$、$\boldsymbol e$、$\boldsymbol u_t$，总体最优预测 $\boldsymbol D,\boldsymbol N,\boldsymbol v:\mathbb R^d\times[0,1]\to\mathbb R^d$（时间切片 $\boldsymbol D_t,\boldsymbol N_t,\boldsymbol v_t$）都是各自的条件期望：

<a id="eq-102"></a>

$$
\begin{gathered}
\boldsymbol{D}_t(\boldsymbol{z})=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol{x}\mid \boldsymbol{z}_t=\boldsymbol{z}],\qquad \boldsymbol{N}_t(\boldsymbol{z})=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol{e}\mid \boldsymbol{z}_t=\boldsymbol{z}],\\
\boldsymbol{v}_t(\boldsymbol{z})=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[\boldsymbol{u}_t\mid \boldsymbol{z}_t=\boldsymbol{z}].
\end{gathered}
$$
<div class="note-env note-env-definition">
<div class="note-env-title">定义：网络输出的三种参数化</div>

<strong>定义。</strong> 设 backbone 为网络 $\boldsymbol F_{\boldsymbol\theta}:\mathbb R^d\times[0,1]\to\mathbb R^d$，参数为 $\boldsymbol\theta$。把它的输出解释为数据预测 $\hat{\boldsymbol x}=\boldsymbol F_{\boldsymbol\theta}(\boldsymbol z,t)$ 并与标签 $\boldsymbol x$ 比较，称为 $x$-pred；解释为噪声预测 $\hat{\boldsymbol e}$ 并与 $\boldsymbol e$ 比较，称为 ε-pred；解释为速度预测 $\hat{\boldsymbol u}$ 并与 $\boldsymbol u_t$ 比较，称为 $v$-pred。带帽的 $\hat{\boldsymbol x},\hat{\boldsymbol e},\hat{\boldsymbol u}$ 是网络的一次输出；由[条件均值定理](#thm-regression-conditional-mean)，三者在 MSE 下的总体最优分别是上式的条件均值 $\boldsymbol D_t(\boldsymbol z),\boldsymbol N_t(\boldsymbol z),\boldsymbol v_t(\boldsymbol z)$。

</div>

三者之间怎样换算？状态与速度是 $\boldsymbol x,\boldsymbol e$ 的两个线性组合，解这个二元方程组即可。记系数行列式为标量 $\Delta_t$：

<a id="sec-5-2"></a>
<a id="eq-104"></a>

$$
\Delta_t=a_t\frac{db_t}{dt}-b_t\frac{da_t}{dt}.
$$
先固定一对端点 $(\boldsymbol x,\boldsymbol e)$，在[状态与速度的定义](#eq-101)中，状态式乘 $\frac{db_t}{dt}$、速度式乘 $b_t$ 再相减，消去 $\boldsymbol e$：

<a id="eq-105"></a>

$$
\begin{aligned}
\frac{db_t}{dt}\boldsymbol{z}_t-b_t\boldsymbol{u}_t
&=\frac{db_t}{dt}(a_t\boldsymbol{x}+b_t\boldsymbol{e})-b_t(\frac{da_t}{dt}\boldsymbol{x}+\frac{db_t}{dt}\boldsymbol{e})\\
&=(a_t\frac{db_t}{dt}-b_t\frac{da_t}{dt})\boldsymbol{x}=\Delta_t\boldsymbol{x}.
\end{aligned}
$$
状态式乘 $-\frac{da_t}{dt}$、速度式乘 $a_t$ 再相加，消去 $\boldsymbol x$：

<a id="eq-106"></a>

$$
\begin{aligned}
-\frac{da_t}{dt}\boldsymbol{z}_t+a_t\boldsymbol{u}_t
&=-\frac{da_t}{dt}(a_t\boldsymbol{x}+b_t\boldsymbol{e})+a_t(\frac{da_t}{dt}\boldsymbol{x}+\frac{db_t}{dt}\boldsymbol{e})\\
&=(a_t\frac{db_t}{dt}-\frac{da_t}{dt}b_t)\boldsymbol{e}=\Delta_t\boldsymbol{e}.
\end{aligned}
$$
所以在 $\Delta_t\ne 0$ 的时刻，端点可以由 $\boldsymbol z_t$ 与 $\boldsymbol u_t$ 唯一表出：

<a id="eq-107"></a>

$$
\boxed{\boldsymbol{x}=\frac{\frac{db_t}{dt}\boldsymbol{z}_t-b_t\boldsymbol{u}_t}{\Delta_t},\qquad \boldsymbol{e}=\frac{-\frac{da_t}{dt}\boldsymbol{z}_t+a_t\boldsymbol{u}_t}{\Delta_t}.}
$$
<a id="thm-prediction-conversion"></a>

系数只依赖 $t$，所以给定 $\boldsymbol z_t=\boldsymbol z$ 对两边取条件期望，三个最优预测之间满足同样的关系：

<a id="eq-prediction-conversion"></a>

$$
\boldsymbol D_t(\boldsymbol z)=\frac{\frac{db_t}{dt}\boldsymbol z-b_t\boldsymbol v_t(\boldsymbol z)}{\Delta_t},\qquad
\boldsymbol N_t(\boldsymbol z)=\frac{-\frac{da_t}{dt}\boldsymbol z+a_t\boldsymbol v_t(\boldsymbol z)}{\Delta_t},\qquad
a_t\boldsymbol D_t(\boldsymbol z)+b_t\boldsymbol N_t(\boldsymbol z)=\boldsymbol z .
$$
知道其中任何一个，就能算出另外两个。

据此，网络输出数据预测 $\hat{\boldsymbol x}$ 时，在 $b_t\ne 0$ 处依次换算出噪声预测 $\hat{\boldsymbol e}$ 与速度预测 $\hat{\boldsymbol u}$：

<a id="eq-108"></a>

$$
\hat{\boldsymbol{e}}=\frac{\boldsymbol{z}-a_t\hat{\boldsymbol{x}}}{b_t},
$$
<a id="eq-109"></a>

$$
\hat{\boldsymbol{u}}
=\frac{da_t}{dt}\hat{\boldsymbol{x}}+\frac{db_t}{dt}\hat{\boldsymbol{e}} =\frac{da_t}{dt}\hat{\boldsymbol{x}}+\frac{\frac{db_t}{dt}}{b_t}(\boldsymbol{z}-a_t\hat{\boldsymbol{x}}) =\frac{\frac{db_t}{dt}}{b_t}\boldsymbol{z}-\frac{\Delta_t}{b_t}\hat{\boldsymbol{x}}.
$$
同理，网络输出噪声预测 $\hat{\boldsymbol e}$ 时，在 $a_t\ne 0$ 处换算出数据预测 $\hat{\boldsymbol x}$ 与速度预测 $\hat{\boldsymbol u}$：

<a id="eq-110"></a>

$$
\hat{\boldsymbol{x}}=\frac{\boldsymbol{z}-b_t\hat{\boldsymbol{e}}}{a_t},\qquad \hat{\boldsymbol{u}}=\frac{\frac{da_t}{dt}}{a_t}\boldsymbol{z}+\frac{\Delta_t}{a_t}\hat{\boldsymbol{e}}.
$$
若某个时刻 $\Delta_t=0$，则 $(\frac{da_t}{dt},\frac{db_t}{dt})$ 与 $(a_t,b_t)$ 共线，速度 $\boldsymbol u_t$ 只是 $\boldsymbol z_t$ 的标量倍数，无法由 $\boldsymbol z_t$ 与 $\boldsymbol u_t$ 解出 $\boldsymbol x$ 和 $\boldsymbol e$。

<a id="sec-6-2"></a>

代入直线插值 $a_t=t,\,b_t=1-t$：$\frac{da_t}{dt}=1,\,\frac{db_t}{dt}=-1,\,\Delta_t=-1$，状态与速度为

<a id="eq-111"></a>

$$
\boldsymbol{z}_t=t\boldsymbol{x}+(1-t)\boldsymbol{e},\qquad \boldsymbol{u}=\boldsymbol{x}-\boldsymbol{e}.
$$
三种直接输出参数化（$x$-pred、ε-pred 与 $v$-pred）之间的换算如下表（在分母非零的时段使用）：

| backbone 直接输出 | 数据预测 $\hat{\boldsymbol{x}}$ | 噪声预测 $\hat{\boldsymbol{e}}$ | 速度预测 $\hat{\boldsymbol{u}}$ |
|---|---|---|---|
| $\boldsymbol{F}_{\boldsymbol{\theta}}$ 解释为数据 | $\boldsymbol{F}_{\boldsymbol{\theta}}$ | $(\boldsymbol{z}-t\boldsymbol{F}_{\boldsymbol{\theta}})/(1-t)$ | $(\boldsymbol{F}_{\boldsymbol{\theta}}-\boldsymbol{z})/(1-t)$ |
| $\boldsymbol{F}_{\boldsymbol{\theta}}$ 解释为噪声 | $(\boldsymbol{z}-(1-t)\boldsymbol{F}_{\boldsymbol{\theta}})/t$ | $\boldsymbol{F}_{\boldsymbol{\theta}}$ | $(\boldsymbol{z}-\boldsymbol{F}_{\boldsymbol{\theta}})/t$ |
| $\boldsymbol{F}_{\boldsymbol{\theta}}$ 解释为速度 | $\boldsymbol{z}+(1-t)\boldsymbol{F}_{\boldsymbol{\theta}}$ | $\boldsymbol{z}-t\boldsymbol{F}_{\boldsymbol{\theta}}$ | $\boldsymbol{F}_{\boldsymbol{\theta}}$ |

以第三行（由速度还原端点）为例，代入 $\boldsymbol z_t$ 与 $\boldsymbol u$ 直接验证：

<a id="eq-112"></a>

$$
\begin{gathered}
\boldsymbol{z}_t+(1-t)\boldsymbol{u}
=t\boldsymbol{x}+(1-t)\boldsymbol{e}+(1-t)(\boldsymbol{x}-\boldsymbol{e})=\boldsymbol{x},\\
\boldsymbol{z}_t-t\boldsymbol{u}
=t\boldsymbol{x}+(1-t)\boldsymbol{e}-t(\boldsymbol{x}-\boldsymbol{e})=\boldsymbol{e}.
\end{gathered}
$$
生成时解 ODE 需要的始终是最后一列（速度 $\hat{\boldsymbol u}$）；训练时 backbone $\boldsymbol F_{\boldsymbol\theta}(\boldsymbol z,t)$ 代表哪一列，取决于我们怎样包装网络输出、拿它和哪个标签比较。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：三种参数化在总体最优处给出同一个速度场</div>

$x$-pred、ε-pred 与 $v$-pred 的总体最优由同一组只依赖 $t$ 的线性关系相连，换算后给出同一个速度场；差别只在网络实际输出哪个量、换算时乘上什么系数。生成时解 ODE 需要的始终是速度。

</div>

<a id="sec-7-2"></a>

## 7. 从 log density 推导 score 与去噪均值

§6 说明了数据预测、噪声预测与速度在总体最优处等价。下一章的 diffusion 让网络输出的却是第四个量：当前状态空间里密度沿哪个方向增长最快，即对数密度关于状态的梯度，称为 score。它和前三种参数化是否也等价？本节先用 Taylor 展开说明 score 的几何含义，再证明在独立 Gaussian 噪声下，score 与数据预测、噪声预测、速度只差依赖 $t$ 的线性系数（Tweedie 恒等式）。Taylor 推导中先固定时刻、略去时间下标：密度记作连续可微的正函数 $p:\mathbb R^d\to(0,\infty)$，$\boldsymbol\delta\in\mathbb R^d$ 表示微小位移。

<a id="sec-7-1"></a>

<div class="note-env note-env-definition">
<div class="note-env-title">定义：score</div>

<strong>定义。</strong> 设 $p:\mathbb R^d\to(0,\infty)$ 是连续可微的正密度。它的 score 是对数密度关于位置的梯度 $\boldsymbol s(\boldsymbol x):=\nabla_{\boldsymbol x}\log p(\boldsymbol x)\in\mathbb R^d$。对密度路径 $p_t$，时刻 $t$ 的边缘 score 记为 $\boldsymbol s_t(\boldsymbol z):=\nabla_{\boldsymbol z}\log p_t(\boldsymbol z)$，只在 $p_t(\boldsymbol z)>0$ 处定义。

</div>

对每个坐标 $x_i$（$i=1,\ldots,d$）用链式法则，对数密度的梯度就是密度梯度与密度值之比：

<a id="eq-116"></a>

<a id="eq-117"></a>

<a id="eq-121"></a>

$$
\begin{gathered}
\partial_{x_i}\log p(\boldsymbol x)
=\frac{\partial_{x_i}p(\boldsymbol x)}{p(\boldsymbol x)},\\
\boxed{\boldsymbol s(\boldsymbol x):=\nabla_{\boldsymbol x}\log p(\boldsymbol x)
=\frac{\nabla_{\boldsymbol x}p(\boldsymbol x)}{p(\boldsymbol x)}}.
\end{gathered}
$$
除以 $p(\boldsymbol x)$ 有什么意义？在 $\boldsymbol x$ 处把 $p(\boldsymbol x+\boldsymbol\delta)$ 作一阶 Taylor 展开，余项 $r_p(\boldsymbol\delta)=o(\|\boldsymbol\delta\|)$；$p(\boldsymbol x)>0$ 是常数，两边除以它后余项仍是 $o(\|\boldsymbol\delta\|)$，于是得到密度的相对变化：

<a id="eq-113"></a>

<a id="eq-114"></a>

<a id="eq-115"></a>

<a id="eq-118"></a>

$$
\begin{gathered}
p(\boldsymbol x+\boldsymbol\delta)
=p(\boldsymbol x)+\nabla_{\boldsymbol x}p(\boldsymbol x)^\top\boldsymbol\delta+r_p(\boldsymbol\delta),\\
\begin{aligned}
\frac{p(\boldsymbol x+\boldsymbol\delta)-p(\boldsymbol x)}{p(\boldsymbol x)}
&=\frac{\nabla_{\boldsymbol x}p(\boldsymbol x)^\top\boldsymbol\delta}{p(\boldsymbol x)}
 +\frac{r_p(\boldsymbol\delta)}{p(\boldsymbol x)}\\
&=\underbrace{\boldsymbol s(\boldsymbol x)^\top\boldsymbol\delta}_{\text{位移方向上的一阶相对变化}}
 +o(\|\boldsymbol\delta\|).
\end{aligned}
\end{gathered}
$$
<span style="color: #B52B2B;">$\boldsymbol s(\boldsymbol x)^\top\boldsymbol\delta$ 是沿小位移 $\boldsymbol\delta$ 移动时密度的一阶相对变化：score 指向密度相对增长最快的方向，与密度本身的大小无关。</span>恢复时间变量 $t\in[0,1]$ 后，对密度路径 $p:[0,1]\times\mathbb R^d\to[0,\infty)$，我们在正密度集合 $\mathcal D_+:=\{(\boldsymbol z,t):p(t,\boldsymbol z)>0\}$ 上定义含时 score $\boldsymbol s:\mathcal D_+\to\mathbb R^d$，时间切片记作 $\boldsymbol s_t(\boldsymbol z):=\nabla_{\boldsymbol z}\log p_t(\boldsymbol z)$（求空间梯度时始终固定 $t$）。

<a id="sec-7-2-2"></a>

score 还有一个计算上的好处。若密度由可微的能量函数 $\mathcal E:\mathbb R^d\to\mathbb R$ 以 Boltzmann 形式给出，归一化常数为 $Z=\int\exp[-\mathcal E(\boldsymbol y)]\,d\boldsymbol y\in(0,\infty)$（这里的 $\mathcal E$ 与[第 2 章的 ELBO](/notes/diffusion-theory/02-likelihood-and-elbo/#eq-vae-008) 只是符号相同），取对数再对 $\boldsymbol x$ 求梯度：

<a id="eq-119"></a>

<a id="eq-120"></a>

$$
\begin{gathered}
p(\boldsymbol x)=\frac{\exp[-\mathcal E(\boldsymbol x)]}{Z},\\
\log p(\boldsymbol x)=-\mathcal E(\boldsymbol x)-\log Z,\\
\begin{aligned}
\boldsymbol s(\boldsymbol x)
&=-\nabla_{\boldsymbol x}\mathcal E(\boldsymbol x)
  -\underbrace{\nabla_{\boldsymbol x}\log Z}_{\boldsymbol 0\text{，}\,Z\text{ 不随查询位置变化}}\\
&=-\nabla_{\boldsymbol x}\mathcal E(\boldsymbol x).
\end{aligned}
\end{gathered}
$$
所以计算 score 不需要知道归一化常数。

<a id="sec-7-3"></a>
<a id="eq-122"></a>
<a id="eq-123"></a>
<a id="eq-124"></a>
<a id="eq-125"></a>

<a id="sec-8-2"></a>

<a id="sec-independent-gaussian-score"></a>

<a id="thm-tweedie"></a>

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：Tweedie 恒等式</div>

<strong>定理。</strong> 设线性路径 $\boldsymbol z_t=a_t\boldsymbol x+b_t\boldsymbol e$ 中 $\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$ 与 $\boldsymbol x\sim p_{\mathrm{data}}$ 独立，$a_t\ne0$、$b_t>0$，且求导与积分可交换。则最优数据预测、噪声预测与速度都由边缘 score 线性表出：

<a id="eq-tweedie-summary"></a>

$$
\boldsymbol D_t(\boldsymbol z)=\frac{\boldsymbol z+b_t^2\boldsymbol s_t(\boldsymbol z)}{a_t},\qquad
\boldsymbol N_t(\boldsymbol z)=-b_t\boldsymbol s_t(\boldsymbol z),\qquad
\boldsymbol v_t(\boldsymbol z)=\frac{\frac{da_t}{dt}}{a_t}\boldsymbol z+\Bigl(\frac{\frac{da_t}{dt}b_t^2}{a_t}-b_t\frac{db_t}{dt}\Bigr)\boldsymbol s_t(\boldsymbol z).
$$
结论对任意数据分布 $p_{\mathrm{data}}$ 成立，只用到给定 $\boldsymbol x$ 后 $\boldsymbol z_t$ 是 Gaussian。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 把边缘 score $\boldsymbol s_t(\boldsymbol z)=\nabla_{\boldsymbol z}\log p_t(\boldsymbol z)$ 与[§6 的条件均值](#eq-102)联系起来。在线性路径 $\boldsymbol z_t=a_t\boldsymbol x+b_t\boldsymbol e$ 上取独立 Gaussian 配对：$\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$ 与 $\boldsymbol x\sim p_{\mathrm{data}}(\boldsymbol x)$ 独立，并只考虑 $b_t>0$ 的时刻。给定 $\boldsymbol x$，$\boldsymbol z_t$ 服从条件 Gaussian：

<a id="eq-126"></a>

$$
p_t(\boldsymbol{z}\mid \boldsymbol{x})=(2\pi b_t^2)^{-d/2}
\exp[-\|\boldsymbol{z}-a_t\boldsymbol{x}\|^2/(2b_t^2)].
$$
取对数并对 $\boldsymbol z$ 求梯度，得到单端点的条件 score：

<a id="eq-127"></a>

$$
\nabla_{\boldsymbol{z}}\log p_t(\boldsymbol{z}\mid \boldsymbol{x})=-(\boldsymbol{z}-a_t\boldsymbol{x})/b_t^2.
$$
边缘密度为 $p_t(\boldsymbol z)=\int p_t(\boldsymbol z\mid\boldsymbol x)p_{\mathrm{data}}(\boldsymbol x)\,d\boldsymbol x$。设求导与积分可交换，用 $\nabla_{\boldsymbol z}p_t(\boldsymbol z\mid\boldsymbol x)=p_t(\boldsymbol z\mid\boldsymbol x)\nabla_{\boldsymbol z}\log p_t(\boldsymbol z\mid\boldsymbol x)$ 与 Bayes 后验 $p_t(\boldsymbol x\mid\boldsymbol z)=p_t(\boldsymbol z\mid\boldsymbol x)p_{\mathrm{data}}(\boldsymbol x)/p_t(\boldsymbol z)$，边缘 score 就是条件 score 的后验期望：

<a id="eq-128"></a>

$$
\begin{aligned}
\boldsymbol{s}_t(\boldsymbol{z}):=\nabla_{\boldsymbol{z}}\log p_t(\boldsymbol{z})
&=\frac1{p_t(\boldsymbol{z})}\int\nabla_{\boldsymbol{z}}p_t(\boldsymbol{z}\mid \boldsymbol{x})p_{\mathrm{data}}(\boldsymbol{x})\,d\boldsymbol{x}
&&(\text{交换求导与积分})\\
&=\int\frac{p_t(\boldsymbol{z}\mid \boldsymbol{x})p_{\mathrm{data}}(\boldsymbol{x})}{p_t(\boldsymbol{z})}
\nabla_{\boldsymbol{z}}\log p_t(\boldsymbol{z}\mid \boldsymbol{x})\,d\boldsymbol{x}\\
&=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}\left[-\frac{\boldsymbol{z}-a_t\boldsymbol{x}}{b_t^2}\;\middle|\;\boldsymbol{z}_t=\boldsymbol{z}\right]\\
&=\frac{a_t\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}[\boldsymbol{x}\mid \boldsymbol{z}_t=\boldsymbol{z}]-\boldsymbol{z}}{b_t^2}.
\end{aligned}
$$
两边乘以 $b_t^2$：

<a id="eq-129"></a>

$$
b_t^2\boldsymbol{s}_t(\boldsymbol{z})=a_t\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}[\boldsymbol{x}\mid \boldsymbol{z}_t=\boldsymbol{z}]-\boldsymbol{z},
$$
$a_t\ne 0$ 时解出 $\boldsymbol D_t(\boldsymbol z)=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}[\boldsymbol x\mid\boldsymbol z_t=\boldsymbol z]$，就是带信号缩放的 Tweedie 恒等式：

<a id="eq-130"></a>

$$
\boxed{\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}[\boldsymbol{x}\mid \boldsymbol{z}_t=\boldsymbol{z}]=\frac{\boldsymbol{z}+b_t^2\boldsymbol{s}_t(\boldsymbol{z})}{a_t}}
$$
噪声的条件期望也能用 score 表示：把 $\boldsymbol z_t-a_t\boldsymbol x=b_t\boldsymbol e$ 代入[条件 score 期望式](#eq-128)的第三行，两边乘以 $-b_t$，得到 $\boldsymbol N_t(\boldsymbol z)=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}[\boldsymbol e\mid\boldsymbol z_t=\boldsymbol z]$：

<a id="eq-131"></a>

$$
\boxed{\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}[\boldsymbol{e}\mid \boldsymbol{z}_t=\boldsymbol{z}]=-b_t\boldsymbol{s}_t(\boldsymbol{z}).}
$$
再把两式代入速度的条件均值 $\boldsymbol v_t(\boldsymbol z)=\frac{da_t}{dt}\,\boldsymbol D_t(\boldsymbol z)+\frac{db_t}{dt}\,\boldsymbol N_t(\boldsymbol z)$，就得到同一条独立 Gaussian 路径（$a_t\ne 0,b_t>0$）上边缘速度与边缘 score 的精确换算：

<a id="eq-132"></a>

$$
\begin{aligned}
\boldsymbol{v}_t(\boldsymbol{z})
&=\frac{da_t}{dt}\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}[\boldsymbol{x}\mid \boldsymbol{z}_t=\boldsymbol{z}]+\frac{db_t}{dt}\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}[\boldsymbol{e}\mid \boldsymbol{z}_t=\boldsymbol{z}]\\
&=\frac{\frac{da_t}{dt}}{a_t}(\boldsymbol{z}+b_t^2\boldsymbol{s}_t(\boldsymbol{z}))-b_t\frac{db_t}{dt}\boldsymbol{s}_t(\boldsymbol{z})\\
&=\frac{\frac{da_t}{dt}}{a_t}\boldsymbol{z}
+\left(\frac{\frac{da_t}{dt}b_t^2}{a_t}-b_t\frac{db_t}{dt}\right)\boldsymbol{s}_t(\boldsymbol{z}).
\end{aligned}
$$
三式即定理的结论。

</div>

直线路径 $a_t=t,\,b_t=1-t$ 下 $\frac{da_t}{dt}=1$、$\frac{db_t}{dt}=-1$，代入[上式](#eq-tweedie-summary)的速度，对 $t\in(0,1)$ 有

<a id="eq-133"></a>

$$
\boldsymbol{v}_t(\boldsymbol{z})
=\frac{\boldsymbol{z}}t+\left(\frac{(1-t)^2}{t}+(1-t)\right)\boldsymbol{s}_t(\boldsymbol{z})
=\frac{\boldsymbol{z}}t+(1-t)\frac{(1-t)+t}{t}\boldsymbol{s}_t(\boldsymbol{z})
=\frac{\boldsymbol{z}}t+\frac{1-t}{t}\boldsymbol{s}_t(\boldsymbol{z}).
$$
$t=0$ 处 $1/t$ 发散，要回到条件期望的定义直接求值：$\boldsymbol v_0(\boldsymbol z)=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}[\boldsymbol x-\boldsymbol e\mid\boldsymbol e=\boldsymbol z]=\mathbb E_{\boldsymbol x\sim p_1(\boldsymbol x)}[\boldsymbol x]-\boldsymbol z$。

<a id="sec-9"></a>

用[§5.4 的单 Gaussian 算例](#sec-linear-gaussian-example)核对这些换算。$\boldsymbol z_t=t\boldsymbol x+(1-t)\boldsymbol e$，$\boldsymbol x\sim\mathcal N(\boldsymbol m,\sigma^2\boldsymbol I_d)$ 与 $\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$ 独立，时刻 $t$ 的边缘方差与边缘密度为

<a id="eq-134"></a>

$$
V_t=(1-t)^2+t^2\sigma^2,\qquad p_t(\boldsymbol{z})=(2\pi V_t)^{-d/2}\exp\left[-\frac{\|\boldsymbol{z}-t\boldsymbol{m}\|^2}{2V_t}\right].
$$
对 $\boldsymbol z$ 求梯度得到 score，再由[噪声后验公式](#eq-131)与 [Tweedie 公式](#eq-130)得到两个条件均值：

<a id="eq-135"></a>
<a id="eq-136"></a>
<a id="eq-137"></a>

<a id="eq-138"></a>

$$
\begin{aligned}
\boldsymbol{s}_t(\boldsymbol{z})&=-\frac{\boldsymbol{z}-t\boldsymbol{m}}{V_t},\qquad
\boldsymbol{N}_t(\boldsymbol{z})=-(1-t)\boldsymbol{s}_t(\boldsymbol{z})=\frac{1-t}{V_t}(\boldsymbol{z}-t\boldsymbol{m}),\\
\boldsymbol{D}_t(\boldsymbol{z})&=\frac{\boldsymbol{z}+(1-t)^2\boldsymbol{s}_t(\boldsymbol{z})}t
=\boldsymbol{m}+\frac{V_t-(1-t)^2}{tV_t}(\boldsymbol{z}-t\boldsymbol{m}) =\boldsymbol{m}+\frac{t\sigma^2}{V_t}(\boldsymbol{z}-t\boldsymbol{m}).
\end{aligned}
$$
两者相减，与[§5.4 直接由速度标签求出的最优速度场](#eq-18)完全一致：

<a id="eq-139"></a>

$$
\boldsymbol{D}_t(\boldsymbol{z})-\boldsymbol{N}_t(\boldsymbol{z})
=\boldsymbol{m}+\frac{t\sigma^2-(1-t)}{V_t}(\boldsymbol{z}-t\boldsymbol{m})=\boldsymbol{v}_t(\boldsymbol{z}).
$$
还要分清 score 与 ODE 速度场的作用。score $\boldsymbol s(\boldsymbol z)=\nabla_{\boldsymbol z}\log p(\boldsymbol z)$ 指向当前密度增长最快的方向，但不能直接拿来当速度场：例如对静态 Gaussian $\mathcal N(\boldsymbol m,\sigma^2\boldsymbol I_d)$ 解 $\frac{d}{dt}\boldsymbol y_t=\boldsymbol s(\boldsymbol y_t)$，得到

<a id="eq-140"></a>

$$
\frac d{dt}(\boldsymbol{y}_t-\boldsymbol{m})=-\frac{\boldsymbol{y}_t-\boldsymbol{m}}{\sigma^2},
$$
<a id="eq-141"></a>

$$
\frac d{dt}\left[e^{t/\sigma^2}(\boldsymbol{y}_t-\boldsymbol{m})\right]=\boldsymbol 0,\qquad \boldsymbol{y}_t-\boldsymbol{m}=e^{-t/\sigma^2}(\boldsymbol{y}_0-\boldsymbol{m}).
$$
这个确定性 flow 把所有样本按 $e^{-t/\sigma^2}$ 压到均值 $\boldsymbol m$，方差衰减到零，分布并不保持。[下一章的连续时间 Diffusion](/notes/diffusion-theory/05-ddpm-to-continuous/)会看到，要么同时加入 Brownian 扩散项，要么按[速度与 score 的换算](#eq-132)构造 probability flow ODE，状态分布才能沿目标密度路径演化。

<a id="sec-10"></a>

<a id="sec-score-matching"></a>

最后看怎样在不知道 $p_t(\boldsymbol z)$ 的情况下用网络 $\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z,t)$ 学 score。经典 score matching 用分部积分消去平方误差中未知的 $\boldsymbol s_t(\boldsymbol z)$，代价是目标中出现网络的 divergence $\nabla_{\boldsymbol z}\cdot\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z,t)$（完整推导见[方法选读附录](/notes/diffusion-theory/appendix-method-recipes/#legacy-04-eq-142)）。在独立 Gaussian 加噪路径 $\boldsymbol z_t=a_t\boldsymbol x+b_t\boldsymbol e$（$b_t>0$）下，[条件 score 的后验期望恒等式](#eq-128)给出一个不需要 divergence 的目标，即去噪分数匹配（denoising score matching，DSM）。单次采样的条件 score 为

<a id="eq-146"></a>

$$
\boldsymbol S_{\mathrm{cond}}=-(\boldsymbol{z}_t-a_t\boldsymbol{x})/b_t^2=-\boldsymbol{e}/b_t.
$$
它的条件期望为 $\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}[\boldsymbol S_{\mathrm{cond}}\mid\boldsymbol z_t=\boldsymbol z]=\boldsymbol s_t(\boldsymbol z)$，所以与[§5.2 的正交分解](#eq-4)同理，

<a id="eq-147"></a>

$$
\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}\|\boldsymbol{s}_{\boldsymbol{\theta}}(\boldsymbol{z}_t,t)-\boldsymbol S_{\mathrm{cond}}\|^2
=\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}\|\boldsymbol{s}_{\boldsymbol{\theta}}(\boldsymbol{z}_t,t)-\boldsymbol{s}_t(\boldsymbol{z}_t)\|^2
+\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}\|\boldsymbol S_{\mathrm{cond}}-\boldsymbol{s}_t(\boldsymbol{z}_t)\|^2.
$$
右端第二项与 $\boldsymbol\theta$ 无关，所以回归可计算的标签 $\boldsymbol S_{\mathrm{cond}}=-\boldsymbol e/b_t$，最优点就是真实的边缘 score $\boldsymbol s_t(\boldsymbol z)$。若把 score 网络写成噪声预测形式 $\boldsymbol s_{\boldsymbol\theta}(\boldsymbol z_t,t)=-\boldsymbol\epsilon_{\boldsymbol\theta}(\boldsymbol z_t,t)/b_t$，单样本的 score 误差与噪声误差相差因子 $1/b_t^2$：

<a id="eq-148"></a>

$$
\|\boldsymbol{s}_{\boldsymbol{\theta}}(\boldsymbol{z}_t,t)-\boldsymbol S_{\mathrm{cond}}\|^2
=\|\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\boldsymbol{z}_t,t)-\boldsymbol{e}\|^2/b_t^2.
$$
所以跨时间积分时，不加权的 score MSE 与不加权的 ε-pred MSE 对应不同的时间权重。下一节系统推导不同预测空间之间的 loss 换算。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：score 是第四种等价的参数化</div>

在独立 Gaussian 噪声下，score 与数据预测、噪声预测、速度只差依赖 $t$ 的线性系数：知道了 score，就知道带噪状态平均来自哪个干净样本，去噪网络与 score 网络学的是同一个东西。但 score 本身不是生成 ODE 的速度，沿 score 走只会把样本推向密度高处。

</div>

<a id="fig-param-relations"></a>



![四种参数化之间的换算：数据预测、噪声预测、速度与 score 在同一条 Gaussian 路径上只差依赖 $t$ 的线性系数。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/redraw/param_relations.png)

<a id="sec-11"></a>

<a id="sec-loss-weights"></a>

## 8. 同一组预测怎样转换 loss 与时间权重

§6–§7 给出的是预测值之间的换算；训练时更关心误差之间的换算，因为它决定了 loss 在各时刻的实际权重。我们问：网络在某一个预测空间里有误差，换算到另一个空间后，误差会变大还是变小？

<a id="thm-loss-conversion"></a>
固定一次采样 $(\boldsymbol x,\boldsymbol e,t)$，在一般路径 $\boldsymbol z_t=a_t\boldsymbol x+b_t\boldsymbol e$（$b_t\ne 0$）上取按[§6 的换算](#eq-108)相互一致的一组预测 $(\hat{\boldsymbol x},\hat{\boldsymbol e},\hat{\boldsymbol u})$。把预测的换算式与真实端点的关系式相减，$\boldsymbol z$ 的项相消：

<a id="eq-149"></a>

$$
\begin{gathered}
\hat{\boldsymbol{e}}-\boldsymbol{e}
=\frac{\boldsymbol{z}-a_t\hat{\boldsymbol{x}}}{b_t}-\frac{\boldsymbol{z}-a_t\boldsymbol{x}}{b_t}
=-\frac{a_t}{b_t}(\hat{\boldsymbol{x}}-\boldsymbol{x}),\\
\begin{aligned}
\hat{\boldsymbol{u}}-\boldsymbol{u}_t
&=\left(\frac{\frac{db_t}{dt}}{b_t}\boldsymbol{z}-\frac{\Delta_t}{b_t}\hat{\boldsymbol{x}}\right)
-\left(\frac{\frac{db_t}{dt}}{b_t}\boldsymbol{z}-\frac{\Delta_t}{b_t}\boldsymbol{x}\right)\\
&=-\frac{\Delta_t}{b_t}(\hat{\boldsymbol{x}}-\boldsymbol{x}).
\end{aligned}
\end{gathered}
$$
所以三种误差成比例，按不同预测空间写出的 MSE 只差一个依赖 $t$ 的权重：

<a id="eq-150"></a>

$$
\|\hat{\boldsymbol{e}}-\boldsymbol{e}\|^2=\frac{a_t^2}{b_t^2}\|\hat{\boldsymbol{x}}-\boldsymbol{x}\|^2,\qquad \|\hat{\boldsymbol{u}}-\boldsymbol{u}_t\|^2=\frac{\Delta_t^2}{b_t^2}\|\hat{\boldsymbol{x}}-\boldsymbol{x}\|^2.
$$
直线路径 $a_t=t,\,b_t=1-t,\,\Delta_t=-1$ 上，记单样本的数据、噪声、速度平方误差为 $L_{\boldsymbol x}=\|\hat{\boldsymbol x}-\boldsymbol x\|^2$、$L_{\boldsymbol e}=\|\hat{\boldsymbol e}-\boldsymbol e\|^2$、$L_{\boldsymbol v}=\|\hat{\boldsymbol u}-\boldsymbol u\|^2$，则

<a id="eq-151"></a>

$$
L_{\boldsymbol e}=\frac{t^2}{(1-t)^2}L_{\boldsymbol{x}},\qquad L_{\boldsymbol{v}}=\frac1{(1-t)^2}L_{\boldsymbol{x}}.
$$
三种 loss 可以互相表出：

| 目标 loss | 用 $L_{\boldsymbol{x}}$ 表示 | 用 $L_{\boldsymbol e}$ 表示 | 用 $L_{\boldsymbol{v}}$ 表示 |
|---|---|---|---|
| 数据 MSE | $L_{\boldsymbol{x}}$ | $(1-t)^2L_{\boldsymbol e}/t^2$ | $(1-t)^2L_{\boldsymbol{v}}$ |
| 噪声 MSE | $t^2L_{\boldsymbol{x}}/(1-t)^2$ | $L_{\boldsymbol e}$ | $t^2L_{\boldsymbol{v}}$ |
| 速度 MSE | $L_{\boldsymbol{x}}/(1-t)^2$ | $L_{\boldsymbol e}/t^2$ | $L_{\boldsymbol{v}}$ |

<a id="fig-fm-loss-weights"></a>

![直线路径上三种 MSE 相对数据 MSE 的权重。噪声 MSE 在噪声端（$t\to0$）几乎不计误差，速度 MSE 与噪声 MSE 在数据端（$t\to1$）都按 $(1-t)^{-2}$ 放大。](/notes-assets/diff_theory/figures/redraw/fm_loss_weights.png)

只要三种预测由同一个网络输出经上述公式换算得到，表中等式对每个样本和参数梯度都严格成立。例如网络直接输出 $\hat{\boldsymbol x}_{\boldsymbol\theta}(\boldsymbol z,t)$、按 $\hat{\boldsymbol u}_{\boldsymbol\theta}(\boldsymbol z,t)=(\hat{\boldsymbol x}_{\boldsymbol\theta}(\boldsymbol z,t)-\boldsymbol z)/(1-t)$ 换算成速度时，不加权的速度 loss $L_{\boldsymbol v}(\boldsymbol\theta)$ 与权重为 $1/(1-t)^2$ 的数据 loss 梯度相同（$\boldsymbol J_{\hat{\boldsymbol x}_{\boldsymbol\theta}(\boldsymbol z,t)}$ 为 $\hat{\boldsymbol x}_{\boldsymbol\theta}(\boldsymbol z,t)$ 对 $\boldsymbol\theta$ 的 Jacobian）：

<a id="eq-152"></a>

$$
\nabla_{\boldsymbol{\theta}} L_{\boldsymbol{v}}(\boldsymbol{\theta})
=\nabla_{\boldsymbol{\theta}}\left[\frac1{(1-t)^2}\|\hat{\boldsymbol{x}}_{\boldsymbol{\theta}}(\boldsymbol{z},t)-\boldsymbol{x}\|^2\right] =\frac{2}{(1-t)^2}\boldsymbol{J}_{\hat{\boldsymbol{x}}_{\boldsymbol{\theta}}(\boldsymbol{z},t)}^\top(\hat{\boldsymbol{x}}_{\boldsymbol{\theta}}(\boldsymbol{z},t)-\boldsymbol{x}).
$$
反过来，若分别训练三个直接输出 $\boldsymbol x$、$\boldsymbol e$ 或 $\boldsymbol u$、不做权重换算的网络，它们优化的是时间权重不同的 loss，网络的表示空间与输入/输出 skip 通路也随之不同（见[第 9 节](#sec-15)）。

<a id="sec-parameterization-amplification"></a>

<strong>哪种参数化的误差会被放大？</strong> loss 换算表中的系数同时说明了换算时误差怎样传递。以直线插值 $a_t=t,\ b_t=1-t$ 为例，由 $\hat{\boldsymbol x}=(\boldsymbol z-b_t\hat{\boldsymbol e})/a_t$、$\hat{\boldsymbol u}=(\hat{\boldsymbol x}-\boldsymbol z)/(1-t)$ 以及 $\boldsymbol x=\boldsymbol z+(1-t)\boldsymbol u$、$\boldsymbol e=\boldsymbol z-t\boldsymbol u$，网络直接输出某个量再换算成另一个量时，误差的放大倍数为：
$$
\underbrace{\frac{1-t}{t}}_{\epsilon\text{-pred}\to\hat{\boldsymbol x}},\qquad
\underbrace{\frac{1}{1-t}}_{x\text{-pred}\to\hat{\boldsymbol u}},\qquad
\underbrace{1-t}_{v\text{-pred}\to\hat{\boldsymbol x}},\qquad
\underbrace{t}_{v\text{-pred}\to\hat{\boldsymbol e}}.
$$
先试 ε-pred：在接近纯噪声的 $t\to0$ 端，换算出的数据预测误差被放大 $(1-t)/t$ 倍，$t=0.01$ 时近百倍，而生成的头几步正要靠这个 $\hat{\boldsymbol x}$ 决定大方向；早期 DDPM 采样器需要对 $\hat{\boldsymbol x}$ 截断（clipping），这是原因之一。改用 $x$-pred：数据端稳定了，但换算成速度时在 $t\to1$ 端放大 $1/(1-t)$ 倍，生成最后几步会抖。$v$-pred 换算到 $\boldsymbol x$ 与 $\boldsymbol e$ 的系数都不超过 $1$，这是 Rectified Flow、SD3 等模型默认预测速度的原因之一。无限容量下几种参数化等价；有限网络的误差无法避免，参数化决定了这个误差出现在哪一端、被放大多少。不过放大倍数只看了换算，没有看网络学哪个量更容易：[§9 的瓶颈算例](#sec-15)说明，在高维像素空间里直接预测位于低维流形附近的 $\boldsymbol x$，往往比预测满维的噪声或速度更容易，这正是 §9 介绍的 JiT 用 $x$-pred 配 $v$-loss 的理由。

<a id="sec-12"></a>

diffusion 常用的另一条路径是方差保持（variance-preserving，VP）路径，系数满足 $a_t^2+b_t^2=1$（其随机微分方程来源见[第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/)）。记信噪比 $\operatorname{SNR}_t=a_t^2/b_t^2$。[Progressive Distillation](https://arxiv.org/pdf/2202.00512v1) 在 VP 路径上定义了角度速度参数化 $\boldsymbol v_{\mathrm{VP},t}$：

<a id="eq-153"></a>

$$
\boldsymbol{z}_t=a_t\boldsymbol{x}+b_t\boldsymbol{e},\qquad \boldsymbol{v}_{\mathrm{VP},t}=a_t\boldsymbol{e}-b_t\boldsymbol{x}.
$$
用 $a_t^2+b_t^2=1$ 展开 $a_t\boldsymbol z_t-b_t\boldsymbol v_{\mathrm{VP},t}$ 与 $b_t\boldsymbol z_t+a_t\boldsymbol v_{\mathrm{VP},t}$：

<a id="eq-154"></a>

$$
\begin{gathered}
\begin{aligned}
a_t\boldsymbol{z}_t-b_t\boldsymbol{v}_{\mathrm{VP},t}
&=a_t(a_t\boldsymbol{x}+b_t\boldsymbol{e})-b_t(a_t\boldsymbol{e}-b_t\boldsymbol{x})\\
&=(a_t^2+b_t^2)\boldsymbol{x}=\boldsymbol{x},
\end{aligned}\\
\begin{aligned}
b_t\boldsymbol{z}_t+a_t\boldsymbol{v}_{\mathrm{VP},t}
&=b_t(a_t\boldsymbol{x}+b_t\boldsymbol{e})+a_t(a_t\boldsymbol{e}-b_t\boldsymbol{x})\\
&=(a_t^2+b_t^2)\boldsymbol{e}=\boldsymbol{e}.
\end{aligned}
\end{gathered}
$$
所以逆变换 $\hat{\boldsymbol x}=a_t\boldsymbol z_t-b_t\hat{\boldsymbol v}_{\mathrm{VP},t}$ 不含 $1/a_t$，在低信噪比区域（$a_t\to 0$）仍然稳定。把非负系数写成 $a_t=\cos\varphi_t,\,b_t=\sin\varphi_t$，$\boldsymbol v_{\mathrm{VP},t}$ 正是 $\boldsymbol z_t$ 对角度 $\varphi_t$ 的导数：

<a id="eq-155"></a>

$$
\frac{d\boldsymbol{z}_t}{d\varphi_t}=-\sin\varphi_t\,\boldsymbol{x}+\cos\varphi_t\,\boldsymbol{e}
=\boldsymbol{v}_{\mathrm{VP},t}.
$$
对实际时间 $t$ 求导时，还要乘上角度对时间的导数：

<a id="eq-156"></a>

$$
\frac{d\boldsymbol{z}_t}{dt}={\frac{d\varphi_t}{dt}}\boldsymbol{v}_{\mathrm{VP},t}.
$$
例如 $t$ 从噪声端（$\varphi_0=\pi/2$）走向数据端（$\varphi_1=0$）时 $\frac{d\varphi_t}{dt}<0$，实际速度 $\frac{d}{dt}\boldsymbol z_t$ 与 $\boldsymbol v_{\mathrm{VP},t}$ 相差一个负系数。由 $\hat{\boldsymbol x}-\boldsymbol x=-b_t(\hat{\boldsymbol v}_{\mathrm{VP},t}-\boldsymbol v_{\mathrm{VP},t})$，VP 路径下 $\boldsymbol v_{\mathrm{VP},t}$ 误差与数据误差的换算为

<a id="eq-157"></a>

$$
L_{\boldsymbol{v}}=\frac1{b_t^2}L_{\boldsymbol{x}}
=\frac{a_t^2+b_t^2}{b_t^2}L_{\boldsymbol{x}}=(1+\operatorname{SNR}_t)L_{\boldsymbol{x}}.
$$
对比[直线路径的权重](#eq-151)与[VP 路径的权重](#eq-157)：两者都叫 $v$-pred，但定义和 loss 权重都取决于各自的概率路径。

<a id="sec-13"></a>

[DDPM](https://arxiv.org/pdf/2006.11239v2) 讨论的 ε-pred 与 $x$-pred 也可以从误差传播来理解。一般路径 $\boldsymbol z_t=a_t\boldsymbol x+b_t\boldsymbol e$ 下，设噪声预测有误差 $\boldsymbol\delta_{\boldsymbol e}=\hat{\boldsymbol e}-\boldsymbol e$，代入数据还原公式：

<a id="eq-158"></a>

$$
\hat{\boldsymbol{x}}
=\frac{\boldsymbol{z}_t-b_t\hat{\boldsymbol{e}}}{a_t} =\frac{a_t\boldsymbol{x}+b_t\boldsymbol{e}-b_t(\boldsymbol{e}+\boldsymbol{\delta}_{\boldsymbol{e}})}{a_t} =\boldsymbol{x}-\frac{b_t}{a_t}\boldsymbol{\delta}_{\boldsymbol{e}}.
$$
即 $\boldsymbol\delta_{\boldsymbol x}=\hat{\boldsymbol x}-\boldsymbol x=-(b_t/a_t)\boldsymbol\delta_{\boldsymbol e}$。在靠近噪声端的低信噪比区域（$a_t/b_t\ll 1$），小的噪声误差被 $b_t/a_t$ 放大；对应地，不加权的噪声 loss $L_{\boldsymbol e}=(a_t^2/b_t^2)L_{\boldsymbol x}=\operatorname{SNR}_t L_{\boldsymbol x}$ 给低信噪比区域的数据误差的权重很小。在端点 $a_0=0$ 处（独立配对下 $\boldsymbol z_0=\boldsymbol e$ 不含 $\boldsymbol x$ 的信息），数据的条件期望就是总体均值 $\mathbb E_{\boldsymbol x\sim p_1(\boldsymbol x)}[\boldsymbol x]$。至于直线路径在 $t=0$ 由 ε-pred 还原数据、在 $t=1$ 由 $x$-pred 还原速度时的零分母，实际代码通常截断时间区间、限制分母下界，或采用带 skip 的无分母参数化。

loss 加权会不会改变网络要学的速度？固定输入 $(\boldsymbol z_t=\boldsymbol z,t)$，记网络在该处的输出为 $\boldsymbol h\in\mathbb R^d$，直接求加权平方误差的最优输出。沿用 coupling $(\boldsymbol e,\boldsymbol x)\sim\pi$ 与速度标签 $\boldsymbol u$，非负权重 $w=w(\boldsymbol u,\boldsymbol z_t,t)$ 在对 $\boldsymbol h$ 求导时固定。设当前输入处权重的条件期望严格为正、加权二阶矩有限，要最小化的条件损失为

<a id="eq-159"></a>

$$
\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[w(\boldsymbol{u},\boldsymbol{z}_t,t)\|\boldsymbol{h}-\boldsymbol{u}\|^2\mid \boldsymbol{z}_t=\boldsymbol{z}]
$$
单样本梯度为 $2w(\boldsymbol h-\boldsymbol u)$。固定输入后 $\boldsymbol h$ 与标签无关，移到条件期望外，令梯度为零：

<a id="eq-160"></a>

$$
2\boldsymbol{h}\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[w(\boldsymbol{u},\boldsymbol{z}_t,t)\mid \boldsymbol{z}_t=\boldsymbol{z}]-2\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[w(\boldsymbol{u},\boldsymbol{z}_t,t)\boldsymbol{u}\mid \boldsymbol{z}_t=\boldsymbol{z}]=\boldsymbol 0,
$$
解得最优输出是按 $w$ 加权的条件平均：

<a id="eq-161"></a>

$$
\boldsymbol{h}^\star(\boldsymbol{z},t)=\frac{\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[w(\boldsymbol{u},\boldsymbol{z}_t,t)\boldsymbol{u}\mid \boldsymbol{z}_t=\boldsymbol{z}]}{\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}[w(\boldsymbol{u},\boldsymbol{z}_t,t)\mid \boldsymbol{z}_t=\boldsymbol{z}]}.
$$
权重只依赖输入（如 $w(\boldsymbol z,t)$ 或 $\lambda(t)$）时，它在给定输入下是常数，分子分母约去，最优预测仍是标签的条件均值 $\boldsymbol v_t(\boldsymbol z)$。权重若还依赖标签 $\boldsymbol u$，同一输入处的不同标签权重不同，最优预测变成上式的加权平均；一旦它不等于 $\boldsymbol v_t(\boldsymbol z)$，训练对应的理想速度场也就变了。

<a id="sec-14"></a>

最后区分时间采样分布 $\rho(t)$ 与目标时间权重 $w(t)$。设要最小化的总体目标为

<a id="eq-162"></a>

$$
J(\boldsymbol{\theta})=\int_0^1w(t)\ell_{\boldsymbol{\theta}}(t)\,dt,
$$
$\ell_{\boldsymbol\theta}(t)$ 是时刻 $t$ 的期望损失。若训练时按在 $(0,1)$ 上处处为正的密度 $\rho(t)$ 抽 $t$，并把单样本损失乘以重要性权重 $w(t)/\rho(t)$，期望目标不变：

<a id="eq-163"></a>

$$
\mathbb E_{t\sim\rho(t)}\left[\frac{w(t)}{\rho(t)}\ell_{\boldsymbol{\theta}}(t)\right]
=\int_0^1\rho(t)\frac{w(t)}{\rho(t)}\ell_{\boldsymbol{\theta}}(t)\,dt =J(\boldsymbol{\theta}).
$$
所以按 $\rho(t)$ 抽时刻、再乘 $w(t)/\rho(t)$，batch 平均仍然估计同一个 $J(\boldsymbol\theta)$；改变的只是估计及其梯度的方差。反过来，若换了采样分布却仍直接用单样本权重 $\lambda(t)$，对时间取平均得到的有效权重就是 $\rho(t)\lambda(t)$。固定总体目标、选择 $\rho(t)$ 以减小梯度方差的推导见[时间分配分析](/notes/diffusion-theory/06-sampling-and-error/#sec-training-time-allocation)。

在不同时间坐标之间换算有效权重 $\rho(t)\lambda(t)$ 时（如 $t$ 与对数信噪比 $\eta(t)=\log[a_t^2/b_t^2]$），若 $\eta(t)$ 关于 $t$ 严格单调可微，一维换元给出

<a id="eq-164"></a>

$$
\rho(t)\lambda(t)\,dt
=\rho(t(\eta))\lambda(t(\eta))
\left|\frac{dt}{d\eta}\right|d\eta.
$$
以直线路径 $a_t=t,\,b_t=1-t$ 为例，对数信噪比及其导数为

<a id="eq-165"></a>

$$
\eta(t)=2\log t-2\log(1-t),
$$
<a id="eq-166"></a>

$$
\frac{d\eta}{dt}=\frac2t+\frac2{1-t}=\frac2{t(1-t)},\qquad \left|\frac{dt}{d\eta}\right|=\frac{t(1-t)}2.
$$
所以 $t$ 上的均匀采样（$\rho(t)=1$）折算到 $\eta$ 坐标下是非均匀密度 $\frac12 t(1-t)$。常用的 logit-normal 采样则是：先抽 $h\sim\mathcal N(\mu,\sigma^2)$，再令 $t=\operatorname{sigmoid}(h)\in(0,1)$。逆变换为 $h=\log[t/(1-t)]$，$\frac{dh}{dt}=\frac{1}{t(1-t)}$，换元得到 $t$ 的 logit-normal 密度：

<a id="eq-167"></a>

$$
\rho(t)=\frac{\exp\left[-\frac{(\log[t/(1-t)]-\mu)^2}{2\sigma^2}\right]}
{\sqrt{2\pi}\sigma t(1-t)}.
$$
$\mu$ 决定 $h$ 的中心：固定 $\sigma$，增大 $\mu$ 使采样偏向较大的 $t$，减小 $\mu$ 则偏向较小的 $t$；$\sigma$ 控制 $h$ 的分散程度。对任意有限的 $\mu$ 和 $\sigma>0$，这个密度在 $t\to0$ 和 $t\to1$ 时都趋于零。

<strong>为什么要把训练时刻集中在中间？</strong> 回到 [§1 的两点算例](#eq-two-point-velocity)，可以逐个时刻算出"还有多少东西可学"。下表是 Monte Carlo 估计：$\operatorname{Var}(\mathbb E_{(e,x)\sim p_0p_1}[x\mid z_t])$ 衡量 $z_t$ 已经透露了多少关于终点的信息，$\mathbb E_{z_t\sim p_t}\operatorname{Var}[u\mid z_t]$ 是该时刻的不可约速度 loss。

| $t$ | $0.1$ | $0.2$ | $0.3$ | $0.4$ | $0.5$ | $0.6$ | $0.7$ | $0.8$ | $0.9$ |
|---|---|---|---|---|---|---|---|---|---|
| $\operatorname{Var}(\mathbb E_{(e,x)\sim p_0p_1}[x\mid z_t])$ | $0.01$ | $0.06$ | $0.16$ | $0.32$ | $0.55$ | $0.80$ | $0.97$ | $1.00$ | $1.00$ |
| $\mathbb E_{z_t\sim p_t}\operatorname{Var}[u\mid z_t]$ | $1.22$ | $1.47$ | $1.72$ | $1.89$ | $1.80$ | $1.24$ | $0.33$ | $0.00$ | $0.00$ |

"去哪个 mode"的决定几乎全部发生在 $t\in[0.3,0.7]$：$t<0.3$ 时速度场接近"朝数据均值走"，形状简单；$t>0.75$ 后每个样本的去向已定，标签几乎没有噪声，速度场同样简单。均匀采样把约四分之一的训练预算花在 $t>0.75$ 这段几乎无事可学的区间；logit-normal 把预算集中在决定真正发生的中段。对真实数据，不同尺度的结构在不同时刻被"决定"（粗轮廓早、细纹理晚），决定区间更宽、位置也随分辨率变化，这正是需要调节 $\mu,\sigma$ 的原因。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：参数化决定误差出现在哪里、训练预算花在哪里</div>

无限容量下几种参数化等价；有限网络的误差无法避免，参数化通过只依赖 $t$ 的换算系数决定这个误差在哪一端被放大，也相当于给 loss 加了不同的时间权重。时间采样密度 $\rho(t)$ 则决定训练预算花在哪些时刻：均匀采样把约四分之一的预算花在几乎无事可学的 $t>0.75$，logit-normal 把它集中在决定真正发生的中段。

</div>

<a id="sec-15"></a>

## 9. 有限网络、skip 与实际训练对照

§8 回答了第二层问题的前一半：参数化改变 loss 的时间权重。剩下的一半在网络容量有限时才出现：直接输出哪个量、是否加输入/输出缩放和残差跳连（skip connection），会改变 backbone 实际要拟合的函数，以及信息穿过网络瓶颈的路径。设 backbone 为 $\boldsymbol F_{\boldsymbol\theta}:\mathbb R^d\times[0,1]\to\mathbb R^d$，$c_{\mathrm{in}}(t),\,c_{\mathrm{skip}}(t),\,c_{\mathrm{out}}(t)$ 为三个已知的标量系数函数，分别控制输入缩放、输入直连与输出缩放。包装后的数据预测器 $\hat{\boldsymbol x}_{\boldsymbol\theta}(\boldsymbol z,t)$ 为

<a id="eq-168"></a>

$$
\hat{\boldsymbol{x}}_{\boldsymbol{\theta}}(\boldsymbol{z},t)=c_{\mathrm{skip}}(t)\boldsymbol{z}
+c_{\mathrm{out}}(t)\boldsymbol{F}_{\boldsymbol{\theta}}(c_{\mathrm{in}}(t)\boldsymbol{z},t).
$$
在 $c_{\mathrm{out}}(t)\ne 0$ 的时刻，代入权重为 $\lambda_x(t)$ 的数据 MSE，提出因子 $c_{\mathrm{out}}(t)$：

<a id="eq-169"></a>

$$
\begin{gathered}
\hat{\boldsymbol{x}}_{\boldsymbol{\theta}}(\boldsymbol{z},t)-\boldsymbol{x}
=c_{\mathrm{out}}(t)\left[
\boldsymbol{F}_{\boldsymbol{\theta}}(c_{\mathrm{in}}(t)\boldsymbol{z},t)-\frac{\boldsymbol{x}-c_{\mathrm{skip}}(t)\boldsymbol{z}}{c_{\mathrm{out}}(t)}
\right],\\
\lambda_x(t)\|\hat{\boldsymbol{x}}_{\boldsymbol{\theta}}(\boldsymbol{z},t)-\boldsymbol{x}\|^2
=\lambda_x(t)c_{\mathrm{out}}(t)^2
\left\|\boldsymbol{F}_{\boldsymbol{\theta}}(c_{\mathrm{in}}(t)\boldsymbol{z},t)-\frac{\boldsymbol{x}-c_{\mathrm{skip}}(t)\boldsymbol{z}}{c_{\mathrm{out}}(t)}\right\|^2.
\end{gathered}
$$
这正是 [EDM](https://arxiv.org/abs/2206.00364v2) 构造去噪器（denoiser）的方式。包装之后，backbone 实际回归的是归一化残差 $(\boldsymbol x-c_{\mathrm{skip}}(t)\boldsymbol z)/c_{\mathrm{out}}(t)$，有效 loss 权重变为 $\lambda_x(t)c_{\mathrm{out}}(t)^2$；选 $c_{\mathrm{skip}},c_{\mathrm{out}}$ 就是在选网络要学的目标及其尺度。

<a id="code-edm"></a>

EDM 的系数这样确定。在加噪模型 $\boldsymbol z=\boldsymbol x+\sigma\boldsymbol e$ 下（$\boldsymbol x$ 为干净数据，每个坐标均值为零、方差为预设的 $\sigma_{\mathrm{data}}^2>0$；$\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$ 与 $\boldsymbol x$ 独立；$\sigma>0$ 为噪声标准差），要求网络输入 $c_{\mathrm{in}}(\sigma)\boldsymbol z$ 每个坐标方差为 $1$，即 $c_{\mathrm{in}}^2(\sigma^2+\sigma_{\mathrm{data}}^2)=1$；要求有效目标 $(\boldsymbol x-c_{\mathrm{skip}}\boldsymbol z)/c_{\mathrm{out}}$ 每个坐标方差为 $1$，即 $c_{\mathrm{out}}^2=(1-c_{\mathrm{skip}})^2\sigma_{\mathrm{data}}^2+c_{\mathrm{skip}}^2\sigma^2$，再取使 $c_{\mathrm{out}}$ 最小的 $c_{\mathrm{skip}}$（对 $c_{\mathrm{skip}}$ 求导令其为零）；最后令有效权重 $\lambda(\sigma)c_{\mathrm{out}}(\sigma)^2=1$。由此得到系数与去噪器 $\boldsymbol D_{\boldsymbol\theta}(\boldsymbol z,\sigma)$：

<a id="eq-code-edm"></a>
$$
\begin{gathered}
c_{\mathrm{skip}}(\sigma)=\frac{\sigma_{\mathrm{data}}^2}{\sigma^2+\sigma_{\mathrm{data}}^2},\qquad
c_{\mathrm{out}}(\sigma)=\frac{\sigma\sigma_{\mathrm{data}}}{\sqrt{\sigma^2+\sigma_{\mathrm{data}}^2}},\qquad
c_{\mathrm{in}}(\sigma)=\frac1{\sqrt{\sigma^2+\sigma_{\mathrm{data}}^2}},\\
\boldsymbol D_{\boldsymbol\theta}(\boldsymbol z,\sigma)
=c_{\mathrm{skip}}(\sigma)\boldsymbol z+c_{\mathrm{out}}(\sigma)\boldsymbol F_{\boldsymbol\theta}(c_{\mathrm{in}}(\sigma)\boldsymbol z,\tfrac14\log\sigma),\qquad \lambda(\sigma)=c_{\mathrm{out}}(\sigma)^{-2},\qquad
\boldsymbol z=\boldsymbol x+\sigma\boldsymbol e.
\end{gathered}
$$
于是加权损失 $\lambda(\sigma)\|\boldsymbol D_{\boldsymbol\theta}(\boldsymbol z,\sigma)-\boldsymbol x\|^2=\|\boldsymbol F_{\boldsymbol\theta}(c_{\mathrm{in}}(\sigma)\boldsymbol z,\frac14\log\sigma)-(\boldsymbol x-c_{\mathrm{skip}}(\sigma)\boldsymbol z)/c_{\mathrm{out}}(\sigma)\|^2$。训练与采样代码见[附录](/notes/diffusion-theory/appendix-code/#code-edm-impl)。

<a id="fig-edm-1"></a>



![不同噪声水平 $\sigma$ 下的带噪图像 $\boldsymbol z=\boldsymbol x+\sigma\boldsymbol e$（左）与最优去噪结果 $\boldsymbol D(\boldsymbol z,\sigma)$（右）。 [ref](https://arxiv.org/pdf/2206.00364v2)](/notes-assets/diff_theory/figures/papers/edm-fig1-crop.png)

[EDM 的去噪示意图](#fig-edm-1)展示了不同 $\sigma$ 下的带噪输入 $\boldsymbol z$ 与去噪均值 $\boldsymbol D(\boldsymbol z,\sigma)$：$\sigma$ 很小时 $c_{\mathrm{skip}}(\sigma)\approx 1$，去噪结果接近输入；$\sigma$ 很大时 $c_{\mathrm{skip}}(\sigma)\approx 0$，结果主要由网络输出决定，趋向数据的总体均值。

skip 与输出参数化除了调整目标的尺度，还影响信息穿过网络瓶颈（bottleneck）时的损失。用一个线性子空间算例来算：设数据 $\boldsymbol x$ 位于 $k$ 维线性子空间 $S\subset\mathbb R^d$（$k<d$），独立噪声 $\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$ 充满整个空间。记 $\boldsymbol P_\perp\in\mathbb R^{d\times d}$ 为到正交补 $S^\perp$ 的正交投影，对 $\boldsymbol z_t=a_t\boldsymbol x+b_t\boldsymbol e$ 左乘 $\boldsymbol P_\perp$：

<a id="eq-170"></a>

$$
\boldsymbol{P}_\perp \boldsymbol{x}=\boldsymbol{0},\qquad \boldsymbol{P}_\perp \boldsymbol{z}_t=b_t\boldsymbol{P}_\perp \boldsymbol{e}.
$$
所以在 $S^\perp$ 上，数据预测的目标恒为 $\boldsymbol 0$，噪声预测的目标却要完整保留输入在这些方向上的随机分量：

<a id="eq-171"></a>

$$
\boldsymbol{P}_\perp \boldsymbol{e}=\boldsymbol{P}_\perp \boldsymbol{z}_t/b_t.
$$
现在设 backbone 内部有一个把输入压到 $d'$ 维（$d'<d$）的线性瓶颈 $\boldsymbol B\in\mathbb R^{d'\times d}$：网络输出只依赖 $\boldsymbol B\boldsymbol z_t$，且没有从 $\boldsymbol z_t$ 直连到输出的外部 skip。若存在单位向量 $\boldsymbol w\in S^\perp\cap\ker\boldsymbol B$，则对任意样本有

<a id="eq-172"></a>

$$
\boldsymbol{w}^\top \boldsymbol{x}=0,\qquad \boldsymbol{B}\boldsymbol{w}=\boldsymbol{0}.
$$
$\boldsymbol w^\top\boldsymbol e$ 与 $\boldsymbol B\boldsymbol e$ 联合 Gaussian，且 $\operatorname{Cov}(\boldsymbol B\boldsymbol e,\boldsymbol w^\top\boldsymbol e)=\boldsymbol B\boldsymbol w=\boldsymbol 0$，所以两者独立；又 $\boldsymbol e$ 与 $\boldsymbol x$ 独立，所以 $\boldsymbol w^\top\boldsymbol e$ 与 $(\boldsymbol x,\boldsymbol B\boldsymbol e)$ 独立。而瓶颈特征 $\boldsymbol B\boldsymbol z_t=a_t\boldsymbol B\boldsymbol x+b_t\boldsymbol B\boldsymbol e$ 只依赖 $(\boldsymbol x,\boldsymbol B\boldsymbol e)$，因此给定 $\boldsymbol B\boldsymbol z_t$ 时，$\boldsymbol w$ 方向噪声分量的条件均值与条件方差为

<a id="eq-173"></a>

$$
\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}[\boldsymbol{w}^\top \boldsymbol{e}\mid \boldsymbol{B}\boldsymbol{z}_t]=0,\qquad \operatorname{Var}(\boldsymbol{w}^\top \boldsymbol{e}\mid \boldsymbol{B}\boldsymbol{z}_t)=1.
$$
由[§5.2 的 MSE 分解](#eq-6)，任何只以 $\boldsymbol B\boldsymbol z_t$ 为输入的噪声预测器，在 $\boldsymbol w$ 方向上至少有等于条件方差 $1$ 的不可约误差；数据预测器在该方向的目标恒为 $\boldsymbol w^\top\boldsymbol x=0$，不必让 $S^\perp$ 上的噪声分量穿过瓶颈就能做到零误差。若在数据预测器 $\hat{\boldsymbol x}(\boldsymbol B\boldsymbol z_t,t)$ 外部再用原始输入换算

<a id="eq-174"></a>

$$
\hat{\boldsymbol{e}}=(\boldsymbol{z}_t-a_t\hat{\boldsymbol{x}})/b_t,
$$
$\boldsymbol z_t$ 中的 $\boldsymbol P_\perp\boldsymbol z_t$ 分量就通过外部减法绕过了瓶颈 $\boldsymbol B$。数据位于低维结构附近、噪声充满全空间：瓶颈窄时，让网络预测 $\boldsymbol x$、在外部用 $\boldsymbol z_t$ 换算，比让网络直接预测 $\boldsymbol e$ 或速度容易得多。

所以当网络有特征压缩（例如大 patch embedding 的像素空间 Transformer）而没有逐像素直连时，预测低维结构附近的 $\boldsymbol x$ 与预测充满全空间的 $\boldsymbol e$ 对瓶颈宽度的要求截然不同。[JiT](https://arxiv.org/abs/2511.13720v2) 在像素空间大 patch Transformer 上系统研究了这一现象。它用 FID（Fréchet Inception Distance，比较生成图像与真实图像在 Inception 特征空间中的 Gaussian 拟合距离，越低越好）衡量，发现在紧瓶颈下让网络直接输出 $x$-pred、再换算成速度计算 $v$-loss 的组合能显著降低 FID。

<a id="fig-jit-1"></a>



![JiT 使用数据流形与高维噪声的区别解释预测目标。图中噪声的符号已改为 $\boldsymbol e$。 [ref](https://arxiv.org/pdf/2511.13720v2)](/notes-assets/diff_theory/figures/papers/jit-fig1-relabel.png)

[JiT 的原理示意图](#fig-jit-1)对比了同一带噪状态下的干净数据、噪声与速度目标。注意，数据在像素空间呈非凸的多 mode 结构时，后验均值 $\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim p_0p_1}[\boldsymbol x\mid\boldsymbol z_t=\boldsymbol z]$ 是多个 mode 的加权平均，在中间时刻未必落在数据流形上；生成样本最终落到流形上，仍要靠把换算得到的速度场代入 ODE 多步积分。

<a id="code-xpred"></a>

写成训练目标，就是让网络输出 $\hat{\boldsymbol x}_{\boldsymbol\theta}(\boldsymbol z_t,t)$，换算成速度后与 $\boldsymbol x-\boldsymbol e$ 比较：

<a id="eq-xpred-vloss"></a>

$$
\mathbb E_{t\sim\rho,\,(\boldsymbol e,\boldsymbol x)\sim p_0p_1}\Bigl\|\frac{\hat{\boldsymbol x}_{\boldsymbol\theta}(\boldsymbol z_t,t)-\boldsymbol z_t}{1-t}-(\boldsymbol x-\boldsymbol e)\Bigr\|^2
=\mathbb E_{t\sim\rho,\,(\boldsymbol e,\boldsymbol x)\sim p_0p_1}\frac{\|\hat{\boldsymbol x}_{\boldsymbol\theta}(\boldsymbol z_t,t)-\boldsymbol x\|^2}{(1-t)^2}.
$$
训练时把时间截断在 $[\delta,1-\delta]$ 以避开 $t=1$ 处的零分母。代码见[附录](/notes/diffusion-theory/appendix-code/#code-xpred-impl)。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：有限网络下，输出哪个量决定要拟合的函数</div>

skip 与输出缩放的包装决定 backbone 实际回归的目标及其尺度（EDM 的 $c_{\mathrm{skip}},c_{\mathrm{out}}$）。数据位于低维结构附近、噪声充满全空间：网络有窄瓶颈时，让它预测 $\boldsymbol x$、在外部用 $\boldsymbol z_t$ 换算，比直接预测 $\boldsymbol e$ 或速度容易得多。

</div>

<a id="sec-16"></a>

所以比较不同的 Flow Matching 或 diffusion 配方时，需要完整记录：端点 coupling $\pi$、路径系数 $(a_t,b_t)$、时间方向与时间采样密度 $\rho(t)$、backbone 直接输出的类型（$x$-pred、ε-pred 或 $v$-pred）、输入/输出缩放与 skip 系数、计算 MSE 的 loss 空间与权重 $\lambda(t)$、端点截断方式，以及采样求解器与 NFE。消融对照可以按三个层次设计：

1. 同一个网络计算图内只改变 loss 的代数写法，并按[换算表](#sec-11)严格换算时间权重：前向与反向完全等价，可用来检验实现是否正确。
2. 固定路径 $(a_t,b_t)$、有效 loss 权重与采样器，只改变 backbone 的直接输出目标或 skip 包装：单独评估网络表示空间与瓶颈的影响。
3. 固定输出参数化与 skip 结构，改变时间采样分布 $\rho(t)$ 或权重 $\lambda(t)$：分析有限容量在不同信噪比时段之间的分配。

<a id="sec-17"></a>
<a id="eq-175"></a>

<a id="sec-ch4-open-problems"></a>

## 10. 留给下一章的问题

本章在确定性 ODE 框架下建立了 Flow Matching：条件路径混合出边缘路径，条件速度回归与边缘速度回归梯度相同，各种预测参数化之间可以按已知系数换算。还有几件事没有回答：

1. <strong>生成只能是确定性的吗？</strong> 本章的样本一旦抽定初始噪声，整条轨迹就确定了。若每个小时间步再叠加一份独立的 Gaussian 噪声，样本的密度怎样演化？加了噪声以后，能否仍保持同一条边缘路径？
2. <strong>score 够不够用？</strong> [Tweedie 公式](#thm-tweedie)里，score 只是换算速度的中间量。如果只学 score，能不能直接生成？生成规则长什么样？
3. <strong>路径一定要由我们设计吗？</strong> 本章的 Gaussian 条件路径和直线路径都是直接指定的。另一条路线是先规定"从数据出发逐步加噪"的前向过程，由它决定中间分布。这样得到的路径和本章的路径是什么关系？
4. <strong>likelihood 去哪了？</strong> FM 放弃了最大似然。若把多步加噪看成[层次化 VAE](/notes/diffusion-theory/02-likelihood-and-elbo/#sec-hvae) 的固定编码器，能否从 ELBO 推出训练目标？它和本章的回归目标差多少？

[第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/)依次回答：§1–§4 用随机微分方程（SDE）、Fokker–Planck 方程与时间反演回答第 1、2 点；§5 回答第 3 点，并把 VE/VP 路径[代入本章的 Gaussian 条件 flow](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-ve-vp-conditional)；§6 把 DDPM 写成固定编码的 HVAE，回答第 4 点。
