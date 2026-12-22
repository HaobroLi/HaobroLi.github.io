---
book: "diffusion-theory"
order: 13
title: "第13章：几种反复用到的方法"
group: "chapter"
prevSlug: "11-discrete-diffusion"
prevTitle: "第12章：离散状态空间：离散 diffusion 与离散 Flow Matching"
nextSlug: "appendix-notation"
nextTitle: "附录：术语、数学记号与对象类型"
---

[上一章末尾](/notes/diffusion-theory/11-discrete-diffusion/#sec-ch12-open-problems)的问题是，换到新的状态空间或新的任务时，前面的结果还有哪些可以用。速度公式、SNR 和各种参数化之间的换算都依赖 Gaussian 路径，换了状态空间就要重新推导；推导中用过的几种方法则不依赖这些公式。本章在五个小问题上把它们重新算一遍：估计归一化常数时插入中间分布（§1），用相邻状态的关系代替整条轨迹（§2），保持期望不变并减小梯度的方差（§3），绕开归一化常数（§4），分别测量离散误差与模型误差（§5）。§1–§3 的问题来自统计与强化学习，不需要 diffusion 的背景。§6 用这些方法分析离散模型的少步生成。

条件期望回归与指数积分器也属于这类方法，[第 4 章](/notes/diffusion-theory/04-learning-the-flow/#sec-conditional-mixture)和[第 6 章 §4.6](/notes/diffusion-theory/06-sampling-and-error/#sec-exponential-integrator)已经讲过，本章不再重复。

<a id="sec-idea-intermediate"></a>

## 1. 用中间分布估计归一化常数

### 1.1. 直接抽样的方差

取 $p_0=\mathcal N(\boldsymbol0,\boldsymbol I_d)$，目标密度只知道未归一化的形式 $\tilde p_1(\boldsymbol z)=\exp(-\|\boldsymbol z\|^2/(2\sigma^2))$，其中 $\sigma=0.5$。要估计 $Z_1=\int\tilde p_1(\boldsymbol z)\,d\boldsymbol z$。这个积分有闭式，我们用它来检查估计方法的误差。

从 $p_0$ 抽 $M$ 个样本，对 $\tilde p_1/p_0$ 取平均，得到无偏估计 $\hat Z_1$。它的方差由密度比的二阶矩决定。各坐标独立，先算一个坐标。设两个一维 Gaussian 的方差为 $1$ 与 $c$，$0<c<2$，由 Gaussian 积分 $\int e^{-Az^2}dz=\sqrt{\pi/A}$，

<a id="eq-idea-ratio-moment"></a>

$$
\begin{aligned}
\mathbb E_{z\sim\mathcal N(0,1)}\left[\left(\frac{\mathcal N(z;0,c)}{\mathcal N(z;0,1)}\right)^2\right]
&=\int\frac{\mathcal N(z;0,c)^2}{\mathcal N(z;0,1)}\,dz
=\frac{1}{c\sqrt{2\pi}}\int\exp\left[-z^2\left(\frac1c-\frac12\right)\right]dz\\
&=\frac{1}{c\sqrt{2\pi}}\sqrt{\frac{\pi}{\frac1c-\frac12}}
=\frac{1}{\sqrt{c(2-c)}} .
\end{aligned}
$$
$d$ 个坐标相乘，$\hat Z_1$ 的相对方差为

<a id="eq-idea-direct-variance"></a>

$$
\frac{\operatorname{Var}[\hat Z_1]}{Z_1^2}=\frac1M\left(\frac{1}{\bigl(c(2-c)\bigr)^{d/2}}-1\right),\qquad c=\sigma^2=0.25 .
$$
$d=20$ 时括号内约为 $3.9\times10^3$，$d=100$ 时约为 $8.9\times10^{17}$。[第 2 章从 prior 抽样估计 likelihood](/notes/diffusion-theory/02-likelihood-and-elbo/#sec-prior-mc) 时遇到过同样的情况：$p_0$ 的样本很少落在 $p_1$ 的主要区域，所需样本数随维数指数增长。

### 1.2. 插入中间分布

上式中指数的底数只与两个分布的方差之比 $c$ 有关，$c$ 越接近 $1$，底数越接近 $1$。因此在 $p_0$ 与 $p_1$ 之间插入 $K-1$ 个 Gaussian，使相邻两个的方差之比都等于 $c=\sigma^{2/K}$，分别估计每一级的比值再相乘。总样本数仍为 $M$，每级使用 $M/K$ 个独立样本。$M$ 很大时，乘积的相对方差近似为各级相对方差之和：

<a id="eq-idea-staged-variance"></a>

$$
\frac{\operatorname{Var}[\hat Z_1]}{Z_1^2}
\approx\sum_{k=1}^K\frac{1}{M/K}\left(\frac{1}{(c(2-c))^{d/2}}-1\right)
=\frac{K^2}{M}\left(\frac{1}{(c(2-c))^{d/2}}-1\right),\qquad c=\sigma^{2/K}.
$$
代入 $\sigma=0.5$，得到

| 相对方差 $\times M$ | $K=1$ | $K=2$ | $K=5$ | $K=10$ | $K\to\infty$ |
|---|---|---|---|---|---|
| $d=20$ | $3.9\times10^3$ | $67$ | $21$ | $18$ | $19$ |
| $d=100$ | $8.9\times10^{17}$ | $7.1\times10^6$ | $4.9\times10^2$ | $1.3\times10^2$ | $96$ |

$K\to\infty$ 的一列可以直接算出。记 $\ell=\log(1/\sigma^2)$，则 $c=e^{-\ell/K}$，$c(2-c)=1-(1-c)^2\approx1-\ell^2/K^2$，于是

<a id="eq-idea-staged-limit"></a>

$$
K^2\left[\left(1-\frac{\ell^2}{K^2}\right)^{-d/2}-1\right]\;\longrightarrow\;\frac{d\,\ell^2}{2}\qquad(K\to\infty).
$$
总样本数相同，方差随维数的增长由指数变为线性。$d=20$ 时 $K=10$ 已经接近极限，继续加级数没有收益。

这个例子中每一级都能直接抽样。一般的中间分布做不到这一点，[退火重要性抽样](https://arxiv.org/abs/physics/9803008)用 MCMC 把上一级的样本推到下一级，并用累积的权重修正 MCMC 没有收敛带来的偏差。

### 1.3. 与加噪路径的关系

diffusion 的边缘分布 $p_\tau$ 也是一列中间分布。从纯噪声一步回到数据时，反向条件分布有多个 mode；步长足够小时它近似 Gaussian，网络只需给出均值（[第 5 章 §6.1](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-ddpm-small-step)）。两处的代价也相同：各级要依次计算，前一级的误差会传到后一级（[第 9 章的累积公式](/notes/diffusion-theory/08-finite-step-generation/#eq-42)）。

级数多并不保证每一级都近。如果路径在某个时刻突然出现新的 mode，这一级的两个分布仍然相差很大，在其他位置加密网格不会改善它。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：中间分布使方差对维数的依赖从指数变为线性</div>

在这个 Gaussian 例子中，直接估计的相对方差随 $d$ 指数增长；分成 $K$ 级并让相邻方差之比相等，$K\to\infty$ 时相对方差趋于 $\frac{d\ell^2}{2M}$。代价是各级要依次计算。

</div>

<a id="sec-idea-local"></a>

## 2. 用相邻状态的关系代替整条轨迹

### 2.1. 累计奖励与 Bellman 方程

第 9 章的终点映射 $\boldsymbol C(\boldsymbol z,t)$ 由整条 ODE 轨迹定义，强化学习中的价值函数也是这样。考虑状态链 $z_1\to z_2\to\cdots\to z_N\to\text{结束}$，在状态 $z$ 得到随机奖励 $R(z)$，价值是从当前状态到结束的期望累计奖励：

<a id="eq-idea-value-global"></a>

$$
Q(z)=\mathbb E_{(z_k,\ldots,z_N)\sim p(\cdot\mid z_k=z)}\left[\sum_{j=k}^NR(z_j)\right].
$$
可以跑完整条轨迹，用累计奖励作回归标签。标签无偏，但包含后面每一步的随机性。设各步奖励独立、方差都为 $1$，从 $z_1$ 出发的标签方差就是 $N$。$N=1000$ 时，要把均值估计到标准差 $0.1$，需要 $10^5$ 条完整轨迹。

把求和的第一项单独写出，其余各项之和的期望就是下一个状态的价值，由此得到 Bellman 方程

<a id="eq-idea-value-local"></a>

$$
Q(z)=\mathbb E_{z'\sim p(\cdot\mid z)}\bigl[R(z)+Q(z')\bigr],\qquad Q(\text{结束})=0 .
$$
用右端作标签只需要走一步。在上面的链中，若 $Q(z')$ 已知，标签的方差只有 $1$。实际训练时 $Q(z')$ 未知，要用网络当前的输出代替，标签因此依赖正在更新的参数，收敛性需要另外检查。

### 2.2. 两个状态的例子

取 $z_1\to z_2\to\text{结束}$，奖励全为零，真实价值处处为 $0$。用一个参数表示价值：$Q_\theta(z_1)=\theta$，$Q_\theta(z_2)=2\theta$，$\theta=0$ 就是精确解。标签 $Q_\theta(z_2)$ 停止梯度，步长为 $h$。只在 $z_1$ 上训练时，

<a id="eq-idea-bootstrap-diverge"></a>

$$
\theta_{n+1}=\theta_n+h\bigl[\underbrace{2\theta_n}_{\text{标签 }Q_\theta(z_2)}-\underbrace{\theta_n}_{Q_\theta(z_1)}\bigr]\cdot1=(1+h)\theta_n .
$$
取 $h=0.1$、$\theta_0=1$，100 步后 $\theta\approx1.4\times10^4$。$\theta$ 每增大一点，标签 $2\theta$ 增大得更多，迭代因此发散。

再把 $z_2$ 加入训练。它的下一个状态是结束，标签为已知值 $0$，$Q_\theta(z_2)$ 对 $\theta$ 的导数为 $2$，更新变为

<a id="eq-idea-bootstrap-converge"></a>

$$
\theta_{n+1}=\theta_n+h\bigl[(2\theta_n-\theta_n)\cdot1+(0-2\theta_n)\cdot2\bigr]=(1-3h)\theta_n ,
$$
100 步后 $\theta\approx3\times10^{-16}$。两次训练的模型、步长和方程都相同，差别只在 $z_2$ 是否参与训练。终点处的已知值要经过 $z_2$ 才能传到 $z_1$，漏掉 $z_2$ 后，参数就不再受它约束。强化学习把自举标签、函数近似、训练样本偏离实际轨迹三者合称[致命三要素](https://arxiv.org/abs/1812.02648)，同时出现时可能发散。

### 2.3. consistency 训练中的对应条件

consistency 模型要求同一轨迹上相邻两点的输出相同（[第 9 章 §3](/notes/diffusion-theory/08-finite-step-generation/#sec-6)），与 Bellman 方程的结构一样，可以逐项对照：

- 已知值是边界条件 $\boldsymbol C(\boldsymbol z,1)=\boldsymbol z$。去掉它以后，任何常数函数都满足相邻输出相同。
- 训练时刻要覆盖从噪声到数据的整个区间，边界值才能逐步传到 $t=0$。
- 标签由网络给出，所以要停止梯度，常用 EMA 参数计算标签，使标签的变化慢于网络。

相邻状态的取法还会影响偏差。有教师时，它由教师的速度场给出；没有教师时，用单个样本的条件速度代替，会产生随步长增大的偏差（[第 9 章 §3.2](/notes/diffusion-theory/08-finite-step-generation/#eq-ct-bias)）。

即使训练收敛，局部误差也会累积。每一步的输出相差 $\delta$，经过 $N$ 步最多相差 $N\delta$，因此局部 loss 小不能代替对终点输出的检验。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：只用相邻关系训练时，边界值必须能传到每个状态</div>

相邻关系省去了完整轨迹，标签方差也更小，但标签依赖网络自身。两状态的例子中，漏掉与边界相邻的状态，迭代从收敛变为发散。

</div>

<a id="sec-idea-freedom"></a>

## 3. 保持期望不变，减小梯度的方差

### 3.1. 策略梯度的方差

设样本 $z\sim p_\theta$，奖励为 $R(z)$，要计算平均奖励对参数的梯度。把求导移进积分，并用 $\partial_\theta p_\theta=p_\theta\,\partial_\theta\log p_\theta$：

<a id="eq-idea-policy-gradient"></a>

$$
\frac{d}{d\theta}\mathbb E_{z\sim p_\theta}[R(z)]
=\int R(z)\,\partial_\theta p_\theta(z)\,dz
=\mathbb E_{z\sim p_\theta}\bigl[R(z)\,\partial_\theta\log p_\theta(z)\bigr].
$$
于是可以抽一个 $z$，用 $R(z)\,\partial_\theta\log p_\theta(z)$ 估计梯度。取 $p_\theta=\mathcal N(\theta,1)$、$R(z)=10+z$，在 $\theta=0$ 处 $\partial_\theta\log p_\theta(z)=z$，梯度的精确值为 $1$，估计量的方差为

<a id="eq-idea-pg-variance"></a>

$$
\operatorname{Var}_{z\sim\mathcal N(0,1)}[z(10+z)]
=\mathbb E_{z\sim\mathcal N(0,1)}[100z^2+20z^3+z^4]-1^2
=100+0+3-1=102 .
$$
标准差约为 $10$，是梯度本身的十倍。方差主要来自奖励中的常数 $10$，而这个常数对梯度没有贡献。

### 3.2. 减去常数

能否从奖励中减去一项，要看期望是否改变。减去每个样本自己的奖励，估计恒为零，显然不行。对不依赖 $z$ 的常数 $B$，由密度的积分恒为 $1$，

<a id="eq-idea-baseline"></a>

$$
\mathbb E_{z\sim p_\theta}[\partial_\theta\log p_\theta(z)]=\int\partial_\theta p_\theta(z)\,dz=\frac{d}{d\theta}1=0 .
$$
所以用 $R(z)-B$ 代替 $R(z)$，梯度的期望不变。方差则依赖 $B$：

<a id="eq-idea-baseline-variance"></a>

$$
\operatorname{Var}_{z\sim\mathcal N(0,1)}[z(10+z-B)]
=(10-B)^2+3-1=(10-B)^2+2 ,
$$
$B=10$ 时方差为 $2$，达到同样精度所需的样本数约为原来的五十分之一。强化学习中把 $B$ 称为 baseline，常用平均奖励或价值函数的估计。

### 3.3. 前几章中不影响边缘的选择

前几章有几处推导与此相同：先确定哪个量必须保持不变，再在满足条件的选择中挑一个更容易计算的。

| 保持不变 | 可以选择 | 选择的依据 |
|---|---|---|
| 每个时刻的边缘 $p_t$ | SDE 的噪声强度 $\lambda$（[第 5 章 §4](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-8-2)） | 纠正早期误差，或减少步数 |
| 两端的边缘 $p_0,p_1$ | coupling $\pi$（[第 8 章](/notes/diffusion-theory/07-coupling-ot-reflow/#sec-coupling-role)） | 标签方差小，轨迹直 |
| 生成分布 | 调度与时间刻度（[第 5 章 §5.7](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-schedule-equivalence)） | 离散误差小 |

这些等价关系以场精确为前提。score 有误差时，drift 中的 $\lambda\boldsymbol s_{\boldsymbol\theta}$ 会把误差同时放大 $\lambda$ 倍，不同的 $\lambda$ 不再给出相同的边缘。CFG 的 $w$ 不属于这张表，它改变生成分布（[第 7 章 §3](/notes/diffusion-theory/06b-conditional-guidance/#sec-cg-what-cfg-samples)），调节 $w$ 相当于更换目标。

<a id="sec-idea-ratio"></a>

## 4. 不需要归一化常数的量

### 4.1. 密度比与 score

设模型只给出未归一化的密度 $\tilde p(\boldsymbol z)$，真正的密度为 $p(\boldsymbol z)=\tilde p(\boldsymbol z)/Z$，$Z=\int\tilde p(\boldsymbol z)\,d\boldsymbol z$。用数值积分求 $Z$，每个坐标取 100 个格点，$d=10$ 时就要计算 $100^{10}=10^{20}$ 次。

$Z$ 与 $\boldsymbol z$ 无关，在两点的密度比和对 $\boldsymbol z$ 的梯度中都会消去：

<a id="eq-idea-ratio-cancel"></a>

$$
\frac{p(\boldsymbol z')}{p(\boldsymbol z)}=\frac{\tilde p(\boldsymbol z')}{\tilde p(\boldsymbol z)},\qquad
\nabla_{\boldsymbol z}\log p(\boldsymbol z)=\nabla_{\boldsymbol z}\log\tilde p(\boldsymbol z)-\underbrace{\nabla_{\boldsymbol z}\log Z}_{=\,\boldsymbol0}.
$$
Metropolis 算法的接受率只用到第一式。diffusion 学习 score，用的是第二式（[第 5 章 §5.1](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-score-training-goal)）。CFG 用条件与无条件 score 之差代替带噪分类器的梯度，Bayes 公式中的 $\pi(c)$ 也在求导时消去（[第 7 章 §2](/notes/diffusion-theory/06b-conditional-guidance/#sec-cg-cfg)）。DMD 更新学生时只用到学生与教师的 score 之差（[第 9 章 §5.1](/notes/diffusion-theory/08-finite-step-generation/#sec-dmd-vsd)）。

两个分布都只能抽样时，密度比还可以用分类器估计。从 $p$ 与 $q$ 各取一半样本，训练分类器判断样本来自哪一个，最优分类器判为 $p$ 的概率是 $\frac{p}{p+q}$，它与判为 $q$ 的概率之比就是 $p/q$。GAN 的判别器估计的也是这个比值。

$Z$ 可以依赖 $t$。CFG 的倾斜密度在每个时刻有各自的 $Z_t$，对 $\boldsymbol z$ 求导时看不到它；检查这些密度能否由同一个过程生成时要对 $t$ 求导，$Z_t$ 就会出现（[第 7 章的判据](/notes/diffusion-theory/06b-conditional-guidance/#eq-cg-tilt-residual)）。

### 4.2. score 之差很难反映 mode 的权重

取两个一维混合分布，mode 都在 $\pm4$，标准差都是 $1$，$p$ 的权重为 $0.5/0.5$，$q$ 的权重为 $0.9/0.1$。用 score 之差的均方比较它们：

<a id="eq-idea-fisher"></a>

$$
D_{\mathrm F}(p\|q)=\mathbb E_{z\sim p}\bigl[(\partial_z\log p(z)-\partial_z\log q(z))^2\bigr].
$$
在每个 mode 附近，混合密度近似等于权重乘以单个 Gaussian，权重在求导时消去，所以两者的 score 几乎相同。给两个分布都加上标准差为 $b$ 的 Gaussian 噪声，再计算一次：

| 噪声标准差 $b$ | 0 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| $D_{\mathrm F}(p\Vert q)$ | 0.001 | 0.020 | 0.052 | 0.020 | 0.002 |
| $D_{\mathrm{KL}}(p\Vert q)$ | 0.51 | 0.51 | 0.44 | 0.24 | 0.08 |

$b=0$ 时 KL 为 $0.51$，score 之差的均方只有 $0.001$，仅凭 score 几乎看不出权重不同（[Wenliang 与 Kanagawa](https://arxiv.org/abs/2008.10087)）。$b=2$ 时两个 mode 开始重叠，权重影响重叠区域的 score，差别增大到 $0.052$。$b=8$ 时两个分布都接近同一个宽 Gaussian，差别又变小。因此只在一个噪声水平上比较 score 不够，diffusion 在多个噪声水平上训练，也包含了 mode 开始重叠的那一段。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：mode 相距很远时，score 几乎不含权重的信息</div>

密度比和 score 不需要归一化常数，但 score 只反映局部的变化。上面的例子中，权重从 $0.5/0.5$ 变为 $0.9/0.1$，不加噪声时 score 之差的均方只有 $0.001$，加噪使 mode 重叠后才明显增大。

</div>

<a id="sec-idea-error"></a>

## 5. 分别测量离散误差与模型误差

### 5.1. 总误差随步数的变化

取一维数据 $\mathcal N(0,\sigma^2)$、$\sigma=0.5$。直线路径的精确速度为 $v_t(z)=\frac{k_t}{V_t}z$，其中 $V_t=(1-t)^2+t^2\sigma^2$，$k_t=t\sigma^2-(1-t)$（[第 6 章](/notes/diffusion-theory/06-sampling-and-error/#sec-sampler-gaussian)）。设网络学到的速度为 $v_t(z)+0.05z$。从 $\mathcal N(0,1)$ 出发用 $N$ 步 Euler 采样，终点标准差相对 $\sigma$ 的误差为

| 步数 $N$ | 10 | 20 | 30 | 50 | 100 | 1000 |
|---|---|---|---|---|---|---|
| 学到的速度场（总误差） | $-9.0\%$ | $-2.2\%$ | $+0.2\%$ | $+2.1\%$ | $+3.6\%$ | $+5.0\%$ |
| 精确的速度场（只有离散误差） | $-13.8\%$ | $-7.2\%$ | $-4.8\%$ | $-2.9\%$ | $-1.5\%$ | $-0.15\%$ |

<a id="fig-error-cancel"></a>

![终点标准差的相对误差随 Euler 步数的变化。橙线是学到的速度场，蓝线是精确速度场；灰色虚线是学到的速度场在步数趋于无穷时的极限 $e^{0.05}-1\approx5.1\%$。30 步附近总误差接近零，是两种误差相互抵消的结果。](/notes-assets/diff_theory/figures/redraw/error_cancel.png)

只看第一行，30 步的误差最小，继续增加步数反而变差。第二行说明了原因：Euler 使终点标准差偏小，速度场的偏差使它偏大，30 步时两者大致抵消。换一个数据分布或求解器，抵消的位置就会改变。

### 5.2. 用模型 ODE 的精确解分开两项

[第 6 章](/notes/diffusion-theory/06-sampling-and-error/#eq-2)在数值终点 $\hat{\boldsymbol y}_1$ 与精确终点 $\boldsymbol y_1^\star$ 之间加入模型 ODE 的精确终点 $\boldsymbol y_1^{\boldsymbol\theta}$：

<a id="eq-idea-error-split"></a>

$$
\underbrace{\hat{\boldsymbol y}_1-\boldsymbol y_1^\star}_{\text{总误差}}
=\underbrace{(\hat{\boldsymbol y}_1-\boldsymbol y_1^{\boldsymbol\theta})}_{\text{同一个场，不同的求解：离散误差}}
+\underbrace{(\boldsymbol y_1^{\boldsymbol\theta}-\boldsymbol y_1^\star)}_{\text{都精确求解，不同的场：模型误差}} .
$$
把步数增加到结果不再变化，就得到第二项，本例约为 $5.1\%$。有限步的结果减去这个极限，得到第一项。30 步时两项约为 $-4.9\%$ 与 $+5.1\%$，要减小误差，应当改进速度场，30 步的结果好只是因为抵消。

第 9 章把学生的误差分成对教师的误差与教师自身的误差（[第 9 章](/notes/diffusion-theory/08-finite-step-generation/#eq-42)），第 11 章依次固定精确场、学习场与参数化（[第 11 章](/notes/diffusion-theory/10-gaussian-mixture-experiments/#sec-completed-benchmark)），用的都是这种加减中间项的办法。训练 loss 同样包含两项，即场误差与标签的条件方差（[第 4 章 §5.2](/notes/diffusion-theory/04-learning-the-flow/#eq-3)），后者不随训练减小。

真实数据没有精确的速度场，第二项只能近似测量。通常用同一网络的高步数解代替 $\boldsymbol y_1^{\boldsymbol\theta}$，再用更大的模型或有闭式解的合成数据估计模型误差。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：总误差小时，两项误差可能都不小</div>

上面的例子中，30 步的总误差只有 $0.2\%$，离散误差与模型误差却各约 $5\%$，符号相反。比较采样设置时，要同时给出高步数的结果。

</div>

<a id="sec-idea-use"></a>

## 6. 例子：离散模型的少步生成

现在回到[上一章](/notes/diffusion-theory/11-discrete-diffusion/#sec-ch12-open-problems)的第一个问题：离散模型减少采样步数后，误差来自哪里。按 §5 的办法，先假设网络精确，看还剩多少误差。

因子化的网络给出每个位置各自的后验 $p^i_{1\mid t}(\cdot\mid\boldsymbol z)$（[第 12 章](/notes/diffusion-theory/11-discrete-diffusion/#eq-mixture-marginal-rate)），一步更新多个位置时，各位置独立抽样。设数据只有两个词组"New York"与"Los Angeles"，概率各一半，两个位置都被 mask。第一个位置的精确后验是 New 与 Los 各一半，第二个位置是 York 与 Angeles 各一半。一步独立抽样时，有一半的概率得到"New Angeles"或"Los York"。网络没有误差，结果仍然有一半是错的，误差来自独立抽样丢掉了两个位置的联合分布。

分两步采样就没有这个问题：先抽第一个位置，再以它为条件计算第二个位置的后验，得到的词组总是正确的。这对应 §1 的中间分布，代价是步数增加。如果要保持一步，就需要另外给出联合信息，例如用一个模型给整个词组打分，再对独立抽样的结果重新加权。重新加权只用到不同词组的分数之比，按 §4，不需要计算归一化常数。这两条路线在长序列上的效果还需要实验检验。

下表列出前五节的问题与使用条件，供分析其他问题时查阅。

| 问题 | 方法 | 使用前要检查 |
|---|---|---|
| 两个分布相差太远 | 插入中间分布（§1） | 相邻分布是否都足够近 |
| 标签需要完整轨迹 | 用相邻状态的关系（§2） | 有没有已知的边界值，训练样本能否覆盖到边界 |
| 梯度或标签方差大 | 保持期望或边缘不变，改用方差更小的形式（§3） | 场有误差时等价关系是否仍近似成立 |
| 归一化常数算不出 | 用密度比或 score（§4） | 两个分布是否重叠 |
| 误差来源不明 | 加入中间项分别测量（§5） | 有没有可信的参照 |
