---
book: "diffusion-theory"
order: 7
title: "第7章：怎样让生成服从条件：guidance 与 latent diffusion"
group: "chapter"
prevSlug: "06-sampling-and-error"
prevTitle: "第6章：为什么场学对了，采样仍然不准"
nextSlug: "07-coupling-ot-reflow"
nextTitle: "第8章：怎样选择更容易学习和采样的路径"
---

[上一章末尾](/notes/diffusion-theory/06-sampling-and-error/#sec-ch6-open-problems)留下的第一个问题是条件生成。前几章生成的是"任意一张"数据分布中的样本。实际应用几乎总带条件：给定类别生成图像，给定一段文字生成图像。[第 1 章](/notes/diffusion-theory/01-generative-objects/)已经把这类附加信息统称为 condition $c$。本章回答四个问题：怎样训练条件模型；怎样让样本更"听"条件的话，以及这样做实际采到的是什么分布；guidance 为什么只在采样时出现、又为什么在新模型里越用越小；为什么大分辨率图像的 diffusion 都在 VAE 的 latent 里做。

全章沿用前文约定：生成时间 $t\in[0,1]$，$t=0$ 为标准 Gaussian 噪声，$t=1$ 为数据；插值路径 $\boldsymbol z_t=a_t\boldsymbol x+b_t\boldsymbol e$，$\boldsymbol e\sim\mathcal N(\boldsymbol 0,\boldsymbol I_d)$，算例取直线路径 $a_t=t,\ b_t=1-t$。

<a id="sec-cg-conditional-model"></a>

## 1. 条件模型：把 $c$ 当作网络输入

设 condition 取值于集合 $\mathcal C$（类别标签的有限集，或文本编码所在的空间），训练数据是成对样本 $(\boldsymbol x,c)$，$c$ 的边缘分布记为 $\pi(c)$，给定 $c$ 的数据密度记为 $p_1(\boldsymbol x\mid c)$。沿同一条路径加噪，得到条件边缘与无条件边缘

<a id="eq-cg-marginals"></a>

$$
p_t(\boldsymbol z\mid c)=\int p_t(\boldsymbol z\mid\boldsymbol x)\,p_1(\boldsymbol x\mid c)\,d\boldsymbol x,\qquad
p_t(\boldsymbol z)=\int p_t(\boldsymbol z\mid c)\,\pi(c)\,dc .
$$
条件模型最直接的做法是把 $c$ 当作网络的额外输入。

<div class="note-env note-env-objective">
<div class="note-env-title">目标：条件速度回归与 condition dropout</div>

速度网络 $\boldsymbol v_{\boldsymbol\theta}:\mathbb R^d\times[0,1]\times(\mathcal C\cup\{\varnothing\})\to\mathbb R^d$，其中 $\varnothing$ 是一个额外的"空条件"记号。训练时以概率 $p_{\mathrm{drop}}\in(0,1)$ 把 $c$ 换成 $\varnothing$，记换过之后的输入为 $\tilde c$，loss 为

<a id="eq-cg-loss"></a>

$$
L(\boldsymbol\theta)=\mathbb E_{t\sim\rho,\,(\boldsymbol x,c)\sim p_{\mathrm{data}},\,\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d),\,\tilde c}\Bigl\|\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z_t,t,\tilde c)-(\frac{da_t}{dt}\boldsymbol x+\frac{db_t}{dt}\boldsymbol e)\Bigr\|^2 .
$$
其中 $\tilde c$ 以概率 $p_{\mathrm{drop}}$ 取 $\varnothing$，否则取 $c$。

<strong>难点。</strong> 网络精确时，用条件场解 ODE 正好得到 $p_1(\cdot\mid c)$。实践中却还不够：网络在低密度区域误差大，样本会落到类别之间；我们也常常想用多样性换取每张样本更"像" $c$。§2 找让样本更服从条件的办法，§3 分析这样做实际采到什么分布，§4 讨论代价。

</div>

逐个输入值看最优解。给定 $\tilde c=c\ne\varnothing$ 时，$(\boldsymbol x,\boldsymbol e)$ 来自 $p_1(\cdot\mid c)\times\mathcal N(\boldsymbol 0,\boldsymbol I_d)$，最优输出是条件均值 $\boldsymbol v_t(\boldsymbol z\mid c)=\mathbb E_{\boldsymbol x\sim p_1(\cdot\mid c),\,\boldsymbol e\sim\mathcal N(\boldsymbol 0,\boldsymbol I_d)}[\frac{da_t}{dt}\boldsymbol x+\frac{db_t}{dt}\boldsymbol e\mid\boldsymbol z_t=\boldsymbol z,c]$，即只用类别 $c$ 的数据训练出的速度场；给定 $\tilde c=\varnothing$ 时，被丢掉标签的样本仍按 $\pi$ 来自全部类别，最优输出是无条件速度场 $\boldsymbol v_t(\boldsymbol z)$。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：一个网络同时给出条件场与无条件场</div>

condition dropout 让同一个网络同时学到条件场与无条件场，代价只是一个额外的输入记号。

</div>

两者的关系就是[第 4 章的条件后验平均](/notes/diffusion-theory/04-learning-the-flow/#eq-conditional-posterior)：无条件场是条件场按后验 $p_t(c\mid\boldsymbol z)=p_t(\boldsymbol z\mid c)\pi(c)/p_t(\boldsymbol z)$ 的平均。对 score 同样成立。记

<a id="eq-cg-scores"></a>

$$
\boldsymbol s_u(\boldsymbol z,t)=\nabla_{\boldsymbol z}\log p_t(\boldsymbol z),\qquad
\boldsymbol s_c(\boldsymbol z,t)=\nabla_{\boldsymbol z}\log p_t(\boldsymbol z\mid c),
$$
以下在不引起混淆时省略自变量。由[Tweedie 公式](/notes/diffusion-theory/04-learning-the-flow/#eq-130)与[噪声后验公式](/notes/diffusion-theory/04-learning-the-flow/#eq-131)，速度的条件均值 $\frac{da_t}{dt}\mathbb E_{\boldsymbol x\sim p_1(\cdot\mid c),\,\boldsymbol e\sim\mathcal N(\boldsymbol 0,\boldsymbol I_d)}[\boldsymbol x\mid\cdot]+\frac{db_t}{dt}\mathbb E_{\boldsymbol x\sim p_1(\cdot\mid c),\,\boldsymbol e\sim\mathcal N(\boldsymbol 0,\boldsymbol I_d)}[\boldsymbol e\mid\cdot]$ 与 score 之间有对 $c$ 不变的仿射换算：

<a id="eq-cg-v-from-s"></a>

$$
\boldsymbol v=\frac{da_t}{dt}\frac{\boldsymbol z+b_t^2\boldsymbol s}{a_t}-b_t\frac{db_t}{dt}\boldsymbol s
=\frac{1}{a_t}\frac{da_t}{dt}\boldsymbol z+\Bigl(\frac{b_t^2}{a_t}\frac{da_t}{dt}-b_t\frac{db_t}{dt}\Bigr)\boldsymbol s
=:A_t\boldsymbol z+B_t\boldsymbol s ,
$$
直线路径下 $A_t=1/t$、$B_t=(1-t)/t$，即 $\boldsymbol v=(\boldsymbol z+(1-t)\boldsymbol s)/t$。

如果网络精确，用 $\boldsymbol v_t(\cdot\mid c)$ 解 ODE 得到的正是 $p_1(\cdot\mid c)$。下一节从这里出发：理论上已经正确，为什么实践中还要改。

<a id="fig-guidance-steer"></a>



![guidance 在每个时刻沿 $w(\boldsymbol s_c-\boldsymbol s_u)$ 修正方向，把无条件轨迹推向满足条件的区域。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/redraw/guidance_steer.png)

<a id="sec-cg-attempts"></a>

## 2. 怎样让样本更服从条件：四次尝试

直接用条件场采样有两个实际问题。其一，网络在低密度区域误差大，样本会落到类别之间、看起来"不像任何一类"；其二，我们常常愿意牺牲多样性换取每张样本的典型性，就像 GAN 里的 truncation。两者都指向同一个目标：从"降温"后的分布 $p_1(\boldsymbol x\mid c)^\gamma$（$\gamma>1$，归一化后）采样，让概率集中到高密度区域。

为了让每次尝试都能算出数值，本节用一维两类算例：$\mathcal C=\{+1,-1\}$，$\pi(\pm1)=1/2$，$p_1(x\mid c)=\mathcal N(c\mu,\sigma^2)$，取 $\mu=1,\ \sigma=0.5$。沿直线路径，$p_t(z\mid c)=\mathcal N(tc\mu,V_t)$，$V_t=t^2\sigma^2+(1-t)^2$。

<a id="sec-cg-shrink-noise"></a>

### 2.1. 尝试一：缩小初始噪声

<strong>怎么做。</strong> 最便宜的降温办法是不动网络，只把初始噪声从 $\mathcal N(0,1)$ 换成 $\mathcal N(0,\sigma_0^2)$，$\sigma_0<1$。

<strong>单个 Gaussian 时恰好正确。</strong> 若 $p_1=\mathcal N(m,\sigma^2)$，[第 4 章的 Gaussian 算例](/notes/diffusion-theory/04-learning-the-flow/#eq-139)给出的速度场关于 $z$ 是仿射的，流映射因而是单调递增的仿射映射；它把 $\mathcal N(0,1)$ 送到 $\mathcal N(m,\sigma^2)$，只能是 $x=m+\sigma z_0$。于是 $z_0\sim\mathcal N(0,\sigma_0^2)$ 被送到 $\mathcal N(m,\sigma_0^2\sigma^2)\propto p_1^{1/\sigma_0^2}$，正好是 $\gamma=1/\sigma_0^2$ 的降温分布。

<strong>两个 mode 时出问题。</strong> 对上面的两类混合 $p_1=\tfrac12\mathcal N(-\mu,\sigma^2)+\tfrac12\mathcal N(\mu,\sigma^2)$ 做同样的事。我们用精确的混合速度场，把 4000 个初始噪声分位点沿 ODE 推到 $t=1$（DOP853，相对误差 $10^{-10}$），统计落在两个 mode 之间 $|x|<0.5$ 的比例，并与降温目标 $p_1^{1/\sigma_0^2}$ 在同一区间的概率比较：

| $\sigma_0$ | 对应 $\gamma=1/\sigma_0^2$ | 缩小噪声后 $\Pr(|x|<0.5)$ | 降温目标 $\Pr(|x|<0.5)$ |
|---|---|---|---|
| 1 | 1 | 0.158 | 0.157 |
| 0.7 | 2.04 | 0.223 | 0.090 |
| 0.5 | 4 | 0.309 | 0.028 |
| 0.3 | 11.1 | 0.492 | 0.0006 |

方向完全相反：降温目标把 mode 之间的概率压向 0，缩小噪声却把越来越多的样本送进 mode 之间的低谷。原因在对称性：两类混合的速度场是 $z$ 的奇函数，从 $z_0=0$ 出发的轨迹始终停在 0，而 0 正是低谷；缩小噪声等于把样本都堆到这条轨迹附近。<span style="color: #B52B2B;">缩小噪声是在噪声坐标里集中样本，而噪声坐标的中心不一定对应数据的高密度区域。</span>

<a id="fig-cfg-shrink-noise"></a>

![缩小初始噪声（蓝色实线，ODE 推送 4000 个分位点）与降温目标 $p_1^\gamma$（橙色虚线）的终点密度。灰色带为两个 mode 之间 $|x|<0.5$ 的区域，标题给出两者在这里的概率。$\sigma_0$ 越小，前者在 mode 之间的概率越大，后者越小，方向正好相反。](/notes-assets/diff_theory/figures/redraw/cfg_shrink_noise.png)

<strong>逼出的改进。</strong> 降温必须作用在密度本身，即作用在 score 上。

<a id="sec-cg-scale-score"></a>

### 2.2. 尝试二：把 score 整体放大

<strong>怎么做。</strong> 在 $t=1$ 处 $\nabla_{\boldsymbol z}\log p_1^\gamma=\gamma\boldsymbol s$。最直接的推广是在每个时刻都把 score 乘 $\gamma$，再按[速度换算](#eq-cg-v-from-s)得到速度 $\boldsymbol v_\gamma=(\boldsymbol z+(1-t)\gamma\boldsymbol s_t)/t$。

<strong>算出来的问题。</strong> 看 $t\to0$。此时 $p_t\to\mathcal N(\boldsymbol 0,\boldsymbol I_d)$，$\boldsymbol s_t(\boldsymbol z)=-\boldsymbol z+O(t)$，于是
$$
\boldsymbol v_\gamma(\boldsymbol z,t)=\frac{\boldsymbol z-(1-t)\gamma\boldsymbol z+O(t)}{t}=\frac{(1-\gamma)\boldsymbol z}{t}+O(1).
$$
$\gamma\ne1$ 时速度在 $t=0$ 附近像 $1/t$ 一样发散。从 $t_0$ 出发解主项 $d\boldsymbol z/dt=(1-\gamma)\boldsymbol z/t$，得 $\boldsymbol z_t=\boldsymbol z_{t_0}(t_0/t)^{\gamma-1}$：$\gamma>1$ 时初始噪声被乘上 $t_0^{\gamma-1}$，起点越接近 0，样本对初始噪声的依赖越弱，$t_0\to0$ 的极限下所有样本塌到同一条轨迹。

<strong>逼出的改进。</strong> 问题出在噪声端：$t=0$ 时数据信息已经完全消失，任何"加强"都应在那里自动消失。score 里哪一部分有这个性质？正是与条件有关的那一部分。由 Bayes 公式，

<a id="eq-cg-bayes"></a>

$$
\nabla_{\boldsymbol z}\log p_t(\boldsymbol z\mid c)=\nabla_{\boldsymbol z}\log p_t(\boldsymbol z)+\nabla_{\boldsymbol z}\log p_t(c\mid\boldsymbol z).
$$
$t=0$ 时 $\boldsymbol z_0$ 与 $c$ 独立，$p_0(c\mid\boldsymbol z)=\pi(c)$，第二项为零。所以只放大第二项：

<a id="eq-cg-classifier-guidance"></a>

$$
\tilde{\boldsymbol s}_w=\nabla_{\boldsymbol z}\log p_t(\boldsymbol z)+w\,\nabla_{\boldsymbol z}\log p_t(c\mid\boldsymbol z)
=\nabla_{\boldsymbol z}\log\bigl[p_t(\boldsymbol z)\,p_t(c\mid\boldsymbol z)^w\bigr],\qquad w\ge0 .
$$
$w=1$ 回到条件 score，$w>1$ 额外偏向"分类器更确信是 $c$"的位置。这就是 [classifier guidance](https://arxiv.org/abs/2105.05233)。剩下的问题是 $p_t(c\mid\boldsymbol z)$ 从哪里来。

<a id="sec-cg-clean-classifier"></a>

### 2.3. 尝试三：干净数据上的分类器 + Tweedie 代入

<strong>怎么做。</strong> 干净图像上的分类器 $p(c\mid\boldsymbol x)$ 现成可得，但它没见过带噪的 $\boldsymbol z$。自然的补救是先用 Tweedie 估计 $\boldsymbol D_t(\boldsymbol z)=\mathbb E_{\boldsymbol x\sim p_1,\,\boldsymbol e\sim\mathcal N(\boldsymbol 0,\boldsymbol I_d)}[\boldsymbol x\mid\boldsymbol z_t=\boldsymbol z]$ 去噪，再把 $p(c\mid\boldsymbol D_t(\boldsymbol z))$ 当作 $p_t(c\mid\boldsymbol z)$。

<strong>它应该等于什么。</strong> $\boldsymbol z_t$ 只通过 $\boldsymbol x$ 依赖 $c$，所以

<a id="eq-cg-noisy-posterior"></a>

$$
\begin{aligned}
p_t(c\mid\boldsymbol z)
&=\int p(c\mid\boldsymbol x,\boldsymbol z)\,p_t(\boldsymbol x\mid\boldsymbol z)\,d\boldsymbol x
=\int p(c\mid\boldsymbol x)\,p_t(\boldsymbol x\mid\boldsymbol z)\,d\boldsymbol x \\
&=\mathbb E_{\boldsymbol x\sim p_t(\boldsymbol x\mid\boldsymbol z)}\bigl[p(c\mid\boldsymbol x)\bigr]
\qquad(c\perp\boldsymbol z_t\mid\boldsymbol x).
\end{aligned}
$$
真后验是"先分类、再对去噪后验求平均"，代入法是"先求平均、再分类"。分类器非线性，两者一般不等。

<strong>算出来的问题。</strong> 在两类算例中两者都有闭式。干净分类器为 $p(+1\mid x)=\operatorname{sigmoid}(2\mu x/\sigma^2)$；两个条件 Gaussian 的密度比给出真后验 $p_t(+1\mid z)=\operatorname{sigmoid}(2t\mu z/V_t)$。代入法需要 $D_t(z)=\sum_cp_t(c\mid z)\,\mathbb E_{x\sim p_t(x\mid z,c)}[x]$，其中[单个 Gaussian 的去噪均值](/notes/diffusion-theory/04-learning-the-flow/#eq-138)为 $\mathbb E_{x\sim p_t(x\mid z,c)}[x]=c\mu+\tfrac{t\sigma^2}{V_t}(z-tc\mu)$。在第 $+1$ 类的中心 $z=t\mu$ 处比较概率与 guidance 实际使用的梯度 $\partial_z\log p(+1\mid\cdot)$：

| $t$ | 真后验 $p_t(+1\mid z)$ | 代入法 | 真梯度 | 代入法梯度 |
|---|---|---|---|---|
| 0.1 | 0.506 | 0.531 | 0.122 | 0.576 |
| 0.3 | 0.587 | 0.843 | 0.484 | 0.865 |
| 0.5 | 0.832 | 0.997 | 0.538 | 0.026 |
| 0.7 | 0.990 | 1.000 | 0.065 | 0.003 |
| 0.9 | 1.000 | 1.000 | 0.004 | 0.003 |

代入法系统性地过度自信。早期（$t=0.1$）梯度大了近 5 倍，把样本过早推向某一类；$t=0.5$ 时类别其实还重叠（真后验 0.83），代入法已经饱和到 0.997，梯度缩小约 20 倍，guidance 在最该起作用的阶段几乎消失。根源是 $D_t(z)$ 是双峰去噪后验的均值，而干净分类器在 $x=0$ 附近极陡（斜率 $2\mu/\sigma^2=8$）。

<strong>这条路并没有被放弃。</strong> 当条件不是类别、而是一次观测 $\boldsymbol y$（模糊图像、缺失一块的图像、压缩采样的测量），且似然 $p(\boldsymbol y\mid\boldsymbol x)$ 已知时，不可能为每种观测都训练一个带噪分类器。[DPS](https://arxiv.org/abs/2209.14687)正是用代入法近似 $\nabla_{\boldsymbol z}\log p_t(\boldsymbol y\mid\boldsymbol z)\approx\nabla_{\boldsymbol z}\log p(\boldsymbol y\mid\boldsymbol D_t(\boldsymbol z))$，用无条件模型做逆问题而不需要重新训练。上表说明这一近似会过度自信，所以 DPS 要额外调一个步长系数；这类免训练 guidance 的效果高度依赖这个系数。

<strong>逼出的改进。</strong> 类别条件下可以训练，那就直接对带噪状态分类：训练分类器 $p_{\boldsymbol\psi}(c\mid\boldsymbol z,t)$，参数 $\boldsymbol\psi\in\Psi\subseteq\mathbb R^{n_\psi}$，最小化 $\mathbb E_{t\sim\rho,\,(\boldsymbol x,c)\sim p_{\mathrm{data}},\,\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}[-\log p_{\boldsymbol\psi}(c\mid\boldsymbol z_t,t)]$，其最优解就是 $p_t(c\mid\boldsymbol z)$。

<a id="sec-cg-noisy-classifier"></a>

### 2.4. 尝试四：带噪分类器的代价

带噪分类器能用：[Dhariwal 与 Nichol](https://arxiv.org/abs/2105.05233) 的 ADM 模型正是靠它首次在 ImageNet 上让 diffusion 的样本质量超过 GAN。但它有两个代价。一是要额外训练一个覆盖全部噪声水平的分类器，模型规模与数据量都不小，而且换一种条件（例如从类别换成文本）就得重训。二是梯度质量没有保证：判别模型只被训练得"分对"，$\nabla_{\boldsymbol z}\log p_{\boldsymbol\psi}$ 可以沿肉眼不可见的对抗方向提高分类概率；生成模型的 score 则被训练成密度的梯度，没有这个问题。能不能不用分类器？

<a id="sec-cg-cfg"></a>

### 2.5. Classifier-free guidance：用生成模型自己当分类器

把 [Bayes 分解](#eq-cg-bayes)反过来读：分类器梯度等于两个 score 之差，
$$
\nabla_{\boldsymbol z}\log p_t(c\mid\boldsymbol z)=\boldsymbol s_c-\boldsymbol s_u ,
$$
而 §1 的 condition dropout 已经让一个网络同时给出 $\boldsymbol s_c$ 与 $\boldsymbol s_u$。代入 [classifier guidance](#eq-cg-classifier-guidance)：

<div class="note-env note-env-definition">
<div class="note-env-title">定义：Classifier-free guidance</div>

<strong>定义。</strong> 固定状态 $\boldsymbol z\in\mathbb R^d$、时刻 $t\in[0,1]$、条件 $c\in\mathcal C$ 与 guidance 系数 $w\ge0$，[Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598v1)（CFG）的 guided score 为

<a id="eq-33"></a>

$$
\boldsymbol{s}_w=\boldsymbol s_u+w(\boldsymbol s_c-\boldsymbol s_u)=(1-w)\boldsymbol{s}_u+w\boldsymbol{s}_c .
$$
</div>

$w=0$ 是无条件场，$w=1$ 是条件场，$w>1$ 沿差 $\boldsymbol s_c-\boldsymbol s_u$ 外推。部分代码库把 $w-1$ 记作 `guidance_scale`，对照实现时要留意。guidance 系数 $w$ 是常数，不要与[第 4 章的时间权重](/notes/diffusion-theory/04-learning-the-flow/) $w(t)$ 混淆。

两点值得注意。第一，$t=0$ 时 $\boldsymbol s_c=\boldsymbol s_u$，$\boldsymbol s_w=\boldsymbol s_u$：系数 $(1-w)+w=1$ 正好避开了尝试二的发散。第二，[速度换算](#eq-cg-v-from-s)的系数 $A_t,B_t$ 与 $c$ 无关，因此对速度作同样的组合与对 score 组合等价：

<a id="eq-35"></a>

$$
\begin{aligned}
(1-w)\boldsymbol{v}_u+w\boldsymbol{v}_c
&=(1-w)(A_t\boldsymbol{z}+B_t\boldsymbol{s}_u)+w(A_t\boldsymbol{z}+B_t\boldsymbol{s}_c)\\
&=A_t\boldsymbol{z}+B_t[(1-w)\boldsymbol{s}_u+w\boldsymbol{s}_c].
\end{aligned}
$$
只要不加截断、阈值化等非线性后处理，对 $x$-pred、ε-pred、$v$-pred 或 score 作线性 guidance 都彼此等价。代价是每个积分步要调用网络两次（实现上拼成一个 batch）。

CFG 的训练与采样代码见[代码附录](/notes/diffusion-theory/appendix-code/#code-cfg)：训练时以一定概率把标签换成空标签，采样时每步用空标签和 $c$ 各调用一次网络，按 $\boldsymbol v_u+w(\boldsymbol v_c-\boldsymbol v_u)$ 组合后积分。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：四次尝试的结论</div>

降温要作用在密度上，而不是噪声上；加强只能作用在随 $t\to0$ 自动消失的条件部分；分类器不能用干净数据训练的；最后连分类器也可以省掉，用条件 score 与无条件 score 之差代替。

</div>

下一节追问：CFG 到底采到了什么分布。

<a id="sec-cg-what-cfg-samples"></a>

## 3. CFG 实际采到的是什么分布

<a id="sec-cg-tilt"></a>

### 3.1. 每个时刻的 guided score 是一个倾斜密度的 score

由梯度的线性性，[guided score](#eq-33) 可以写成一个乘积的对数梯度：

<a id="eq-34"></a>

$$
\boldsymbol{s}_w
=(1-w)\nabla_{\boldsymbol z}\log p_t(\boldsymbol{z})+w\nabla_{\boldsymbol z}\log p_t(\boldsymbol{z}\mid c)
=\nabla_{\boldsymbol z}\log\bigl[p_t(\boldsymbol{z})^{1-w}p_t(\boldsymbol{z}\mid c)^w\bigr].
$$
当乘积可积时，记归一化后的倾斜（tilted）密度为 $\tilde p_{t,w}(\boldsymbol z)\propto p_t(\boldsymbol z)^{1-w}p_t(\boldsymbol z\mid c)^w$。用 Bayes 公式改写更好理解：

<a id="eq-cg-tilt-posterior"></a>

$$
p_t(\boldsymbol z)^{1-w}p_t(\boldsymbol z\mid c)^w
=p_t(\boldsymbol z\mid c)\Bigl(\frac{p_t(\boldsymbol z\mid c)}{p_t(\boldsymbol z)}\Bigr)^{w-1}
=p_t(\boldsymbol z\mid c)\Bigl(\frac{p_t(c\mid\boldsymbol z)}{\pi(c)}\Bigr)^{w-1}.
$$
$w>1$ 时，倾斜密度在条件密度上再乘以后验的 $w-1$ 次方，偏向"分类器更确信是 $c$"的位置。人们常说 CFG"从 $\tilde p_{1,w}\propto p_1^{1-w}p_1(\cdot\mid c)^w$ 采样"。这句话对吗？

<a id="sec-cg-noncommute"></a>

### 3.2. 倾斜与加噪不交换

[速度换算](#eq-cg-v-from-s)之所以能把 score 变成正确的速度，靠的是 $p_t$ 恰好是 $p_1$ 沿路径加噪的结果（[第 4 章](/notes/diffusion-theory/04-learning-the-flow/#eq-128)推导 Tweedie 时用到了这一点）。所以问题变成：$\tilde p_{t,w}$ 是不是 $\tilde p_{1,w}$ 加噪的结果？如果是，guided ODE 就精确地把噪声送到 $\tilde p_{1,w}$。

用 Gaussian 检验。设 $p_1=\mathcal N(0,1/P_u)$、$p_1(\cdot\mid c)=\mathcal N(\mu,1/P_c)$，$P_c>P_u>0$ 为精度。一维 Gaussian 加噪后仍是 Gaussian：精度为 $P$ 的分布在时刻 $t$ 的方差为 $t^2/P+(1-t)^2$，精度为
$$
\mathcal P_t(P)=\frac{P}{t^2+(1-t)^2P},\qquad \mathcal P_t''(P)=-\frac{2t^2(1-t)^2}{(t^2+(1-t)^2P)^3}<0\quad(t\in(0,1)).
$$
Gaussian 的幂与乘积仍是 Gaussian，精度按指数线性组合。于是两种顺序的精度分别为
$$
\text{先倾斜再加噪：}\ \mathcal P_t(\bar P),\quad \bar P=(1-w)P_u+wP_c;\qquad
\text{先加噪再倾斜：}\ (1-w)\mathcal P_t(P_u)+w\mathcal P_t(P_c).
$$
<div class="note-env note-env-theorem">
<div class="note-env-title">定理：倾斜与加噪不交换</div>

<strong>定理。</strong> 对 $w>1$、$t\in(0,1)$、$P_c\ne P_u$，有 $(1-w)\mathcal P_t(P_u)+w\mathcal P_t(P_c)>\mathcal P_t(\bar P)$：每个中间时刻，guided score 对应的倾斜密度都比目标 $\tilde p_{1,w}$ 加噪后的密度更集中。因此 $\tilde p_{t,w}$ 不是任何数据分布沿该路径加噪的边缘（若是，$t=1$ 处的数据分布只能是 $\tilde p_{1,w}$，矛盾）。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 把 $P_c$ 写成 $\bar P$ 与 $P_u$ 的凸组合：$P_c=\tfrac1w\bar P+(1-\tfrac1w)P_u$，权重 $\tfrac1w,1-\tfrac1w\in(0,1)$。$\mathcal P_t$ 严格凹，
$$
\begin{aligned}
\mathcal P_t(P_c)&>\tfrac1w\mathcal P_t(\bar P)+\bigl(1-\tfrac1w\bigr)\mathcal P_t(P_u),\\
w\mathcal P_t(P_c)+(1-w)\mathcal P_t(P_u)&>\mathcal P_t(\bar P).
\end{aligned}
$$
</div>

<span style="color: #B52B2B;">CFG 在每个时刻都"对"——它确实是某个倾斜密度的 score；但这些倾斜密度串不成一条加噪路径，所以沿它积分到 $t=1$ 得到的不是 $\tilde p_{1,w}$。</span>Gaussian 算例给出的是"不交换"的一个反例。对一般的倾斜方式，可以写出倾斜族成为合法路径的精确判据（[Principles of Diffusion Models](https://arxiv.org/abs/2510.21890) §8.4.2）。设无条件路径 $p_t$ 由速度 $\boldsymbol v_t=A_t\boldsymbol z+B_t\boldsymbol s_t$ 生成，$\boldsymbol s_t=\nabla_{\boldsymbol z}\log p_t$；任取光滑的正函数 $\vartheta_t(\boldsymbol z)$ 与系数 $w\ge 0$，倾斜族为 $\tilde p_t=p_t\vartheta_t^w/Z_t$，$Z_t=\int p_t\vartheta_t^w\,d\boldsymbol z<\infty$。按[速度换算](#eq-cg-v-from-s)，guided 速度为 $\tilde{\boldsymbol v}_t=A_t\boldsymbol z+B_t\nabla_{\boldsymbol z}\log\tilde p_t=\boldsymbol v_t+B_t\nabla\ell_t$，其中 $\ell_t=w\log \vartheta_t$。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：倾斜族成为路径的判据</div>

<strong>定理。</strong> guided 速度生成倾斜族，当且仅当一个余项恒为零。在上述设定下，$\tilde{\boldsymbol v}_t$ 生成倾斜族 $\tilde p_t$（即二者满足连续性方程）当且仅当对所有 $(t,\boldsymbol z)$，

<a id="eq-cg-tilt-residual"></a>

$$
R_t(\boldsymbol z):=\partial_t\ell_t+\boldsymbol v_t^\top\nabla\ell_t
+B_t\bigl(\Delta\ell_t+\boldsymbol s_t^\top\nabla\ell_t+\|\nabla\ell_t\|^2\bigr)-\frac{d}{dt}\log Z_t=0 .
$$
</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 由 $\log\tilde p_t=\log p_t+\ell_t-\log Z_t$，

<a id="eq-cg-tilt-proof"></a>

$$
\begin{aligned}
\partial_t\tilde p_t
&=\tilde p_t\Bigl(\partial_t\log p_t+\partial_t\ell_t-\frac{d}{dt}\log Z_t\Bigr),\\
\nabla\cdot(\tilde p_t\tilde{\boldsymbol v}_t)
&=\nabla\cdot(\tilde p_t\boldsymbol v_t)+B_t\nabla\cdot(\tilde p_t\nabla\ell_t)\\
&=\tilde p_t\bigl[\nabla\cdot\boldsymbol v_t+\boldsymbol v_t^\top(\boldsymbol s_t+\nabla\ell_t)\bigr]
+B_t\tilde p_t\bigl[\Delta\ell_t+(\boldsymbol s_t+\nabla\ell_t)^\top\nabla\ell_t\bigr].
\end{aligned}
$$
无条件路径满足连续性方程，除以 $p_t$ 得 $\partial_t\log p_t=-\nabla\cdot\boldsymbol v_t-\boldsymbol v_t^\top\boldsymbol s_t$。把两式相加并代入，$\nabla\cdot\boldsymbol v_t$ 与 $\boldsymbol v_t^\top\boldsymbol s_t$ 相消，得到 $\partial_t\tilde p_t+\nabla\cdot(\tilde p_t\tilde{\boldsymbol v}_t)=\tilde p_tR_t$。$\tilde p_t>0$，所以连续性方程成立当且仅当 $R_t\equiv0$。

</div>

CFG 对应 $\vartheta_t=p_t(c\mid\boldsymbol z)$。$w=1$ 时 $\tilde p_t=p_t(\boldsymbol z\mid c)$ 本身就是条件路径，由条件速度 $\boldsymbol v_c$ 生成，所以 $R_t\equiv0$，这正是 $w=1$ 的特殊之处；$w\ne1$ 时余项一般不为零，上面的 Gaussian 定理就是 $R_t\not\equiv0$ 的一个具体例子。注意这种偏差来自 guided 动力学本身：即使 score 精确、ODE 精确求解，它也不会消失。若确实希望沿一串给定的倾斜分布采样，需要像 Feynman–Kac corrector 那样用重要性权重显式修正这一项。

偏差有多大，下面用 Gaussian 算例精确算出来。

<a id="sec-cg-gauss-example"></a>

### 3.3. Gaussian 算例：精确的采样终点

沿用 §2 的两类数据，取条件分布 $p_1(x\mid c)=\mathcal N(\mu,\sigma^2)$，$\mu=1,\ \sigma=0.5$。为了让 guided 场是线性的，先把无条件分布换成与两类混合同均值同方差的 Gaussian $\mathcal N(0,\sigma_u^2)$，$\sigma_u^2=\mu^2+\sigma^2=1.25$（它与条件分布不严格相容，但足以展示机制；§3.4 换回真实的混合）。记 $V_{u,t}=t^2\sigma_u^2+(1-t)^2$、$V_{c,t}=t^2\sigma^2+(1-t)^2$，两个 score 都是线性的，
$$
s_w=-(1-w)\frac{z}{V_{u,t}}-w\frac{z-t\mu}{V_{c,t}}=-\Lambda_t(z-\bar\mu_t),\qquad
\Lambda_t=\frac{1-w}{V_{u,t}}+\frac{w}{V_{c,t}},\quad \bar\mu_t=\frac{wt\mu}{V_{c,t}\Lambda_t},
$$
即倾斜后的 score 是精度为 $\Lambda_t$、均值为 $\bar\mu_t$ 的 Gaussian 的 score。直线路径下 guided 速度为 $v_w(z)=(z+(1-t)s_w)/t$。它对 $z$ 线性，线性 ODE 把 Gaussian 送到 Gaussian，均值 $m_t$ 与方差 $\tilde V_t$ 满足

<a id="eq-cg-moment-ode"></a>

$$
\begin{aligned}
\frac{dm_t}{dt}&=\mathbb E_{z_t\sim\mathcal N(m_t,\tilde V_t)}[v_w(z_t)]=\frac{m_t-(1-t)\Lambda_t(m_t-\bar\mu_t)}{t},\\
\frac{d\tilde V_t}{dt}&=2\,\mathbb E_{z_t\sim\mathcal N(m_t,\tilde V_t)}\bigl[(z_t-m_t)\tfrac{d}{dt}(z_t-m_t)\bigr]=\frac{2\bigl(1-(1-t)\Lambda_t\bigr)}{t}\tilde V_t ,
\end{aligned}
$$
初值 $m_0=0,\ \tilde V_0=1$。目标 $\tilde p_{1,w}$ 的精度为 $\Lambda_1=(1-w)/\sigma_u^2+w/\sigma^2$，均值为 $\bar\mu_1=(w\mu/\sigma^2)/\Lambda_1$。高精度数值积分的结果列在 [§3.4 的对照表](#tab-cfg-two-examples)中“Gaussian”一栏。

$w=1$ 时完全吻合；$w>1$ 时偏差迅速变大：终点均值比目标更远离无条件均值 0，标准差比目标小得多，$w=5$ 时只剩目标的 1/12。中间时刻同样能看出不交换：$w=3$、$t=0.5$ 时，ODE 实际边缘的方差为 0.096，倾斜密度 $\tilde p_{0.5,3}$ 的方差为 0.165，目标加噪后的方差为 0.274，三者各不相同，并且排序与上面的定理一致。guided 场在每个时刻都按比目标更集中的密度往回拉，这种收缩沿轨迹不断累积。

<a id="sec-cg-mixture-example"></a>

### 3.4. 混合算例：真实的无条件分布

把无条件分布换回真实的两类混合 $p_1=\tfrac12\mathcal N(-\mu,\sigma^2)+\tfrac12\mathcal N(\mu,\sigma^2)$，条件分布仍为 $\mathcal N(\mu,\sigma^2)$。guided 场不再是线性的，我们用与 §2.1 相同的分位点推送求终点分布，目标 $\tilde p_{1,w}$ 用网格求积：

<a id="tab-cfg-two-examples"></a>

| 无条件分布 | $w$ | ODE 终点均值 | ODE 终点标准差 | 目标均值 | 目标标准差 |
|---|---|---|---|---|---|
| Gaussian | 1 | 1.000 | 0.500 | 1.000 | 0.500 |
| Gaussian | 1.5 | 1.210 | 0.334 | 1.071 | 0.423 |
| Gaussian | 2 | 1.323 | 0.224 | 1.111 | 0.373 |
| Gaussian | 3 | 1.400 | 0.100 | 1.154 | 0.310 |
| Gaussian | 5 | 1.373 | 0.020 | 1.190 | 0.244 |
| 两类混合 | 1 | 1.000 | 0.500 | 1.000 | 0.500 |
| 两类混合 | 1.5 | 1.191 | 0.403 | 1.023 | 0.479 |
| 两类混合 | 2 | 1.325 | 0.360 | 1.036 | 0.468 |
| 两类混合 | 3 | 1.525 | 0.315 | 1.051 | 0.457 |
| 两类混合 | 5 | 1.814 | 0.276 | 1.070 | 0.444 |

目标几乎不动：$t=1$ 时两类已经分开，后验 $p_1(c\mid x)$ 只在 $x=0$ 附近偏离 1，[倾斜式](#eq-cg-tilt-posterior)中的权重 $(p_1(c\mid x)/\pi(c))^{w-1}$ 在类别内部几乎是常数。ODE 终点却被推到 1.81，接近两个类别标准差之外。推力来自中间时刻：那时两类在 $z$ 空间里还重叠，后验权重变化剧烈，倾斜把样本强烈推离另一类；到了后期这股推力已经无法撤回。

<a id="fig-cfg-endpoints"></a>

![CFG + ODE 的采样终点（实线）与倾斜目标 $p_1^{1-w}p_1(\cdot\mid c)^w$（同色虚线），$w=1,2,3,5$。(a) §3.3 的 Gaussian 无条件分布：终点均值越过目标、方差缩得远比目标快；(b) §3.4 的真实两类混合：倾斜目标几乎不随 $w$ 移动，终点却一路外移、变窄。](/notes-assets/diff_theory/figures/redraw/cfg_endpoints.png)

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：CFG 采的不是倾斜目标</div>

CFG 的 guided score 在每个时刻都是 $p_t^{1-w}p_t(\cdot\mid c)^w$ 的 score，但这一族不是加噪路径的边缘，所以采样终点不是 $p_1^{1-w}p_1(\cdot\mid c)^w$。两个算例里，终点都比目标更远离其他类别、方差更小，而且主要效果发生在类别仍然重叠的中间时刻。

</div>

<a id="sec-cg-predictor-corrector"></a>

### 3.5. 换一个角度：CFG 是预测—校正

§3.3–§3.4 用的都是 ODE。同一个 guided score 放进反向 SDE（DDPM 式采样），终点又不一样。[Bradley & Nakkiran（2025）](https://arxiv.org/abs/2408.09000)在一维 Gaussian 上给出闭式：设数据侧 $p_1=\mathcal N(0,2)$、$p_1(\cdot\mid c)=\mathcal N(0,1)$，guidance 系数 $w$，则三个方差为

<a id="eq-cg-ddpm-ddim"></a>

$$
\text{倾斜目标：}\ \frac{2}{w+1},\qquad
\text{CFG + ODE：}\ 2^{1-w},\qquad
\text{CFG + SDE：}\ \frac{2-2^{2-2w}}{2w-1}.
$$
| $w$ | 倾斜目标 | CFG + SDE | CFG + ODE |
|---|---|---|---|
| 1 | 1.000 | 1.000 | 1.000 |
| 2 | 0.667 | 0.583 | 0.500 |
| 3 | 0.500 | 0.388 | 0.250 |

两种采样都比目标更集中，ODE 更甚，与 §3.3 的结论一致。差别来自哪里？他们证明，在小步极限下，SDE 采样的一步 CFG 等价于：先在条件分布 $p_t(\cdot\mid c)$ 上走一步确定性的去噪（predictor），再在倾斜密度 $p_t^{1-w'}p_t(\cdot\mid c)^{w'}$（$w'=2w-1$）上走一步 Langevin（corrector）。这和[第 6 章的 PC 采样](/notes/diffusion-theory/06-sampling-and-error/#sec-predictor-corrector)是同一个结构，只是 predictor 与 corrector 用的是两族不同的分布。这个视角解释了两件事：SDE 采样下 CFG 的过度集中更轻，因为每一步都有 Langevin 往倾斜密度拉；而 ODE 采样没有这一步校正，偏差只能沿轨迹累积。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：同一个 guided score，采样器不同终点也不同</div>

CFG 的终点不仅取决于 $w$，还取决于用 ODE 还是 SDE 采样。SDE 下 CFG 等价于"条件分布上的去噪 + 倾斜密度上的 Langevin 校正"，比 ODE 更接近倾斜目标，但两者都比目标更集中。

</div>

<a id="sec-cg-side-effects"></a>

## 4. guidance 尺度的副作用与缓解

<a id="sec-cg-diversity"></a>

### 4.1. 多样性下降与饱和

§3 的两张表已经给出副作用的定量形态。标准差随 $w$ 迅速缩小，对应样本多样性下降；均值越过类均值 $\mu=1$，对应图像里的过饱和：颜色、对比度被推向极端，因为"更像 $c$"的方向被外推得超出了数据的范围。

<a id="fig-cfg-2"></a>



![CFG 在三个高斯类别上的 guided conditional 密度变化。 [ref](https://arxiv.org/pdf/2207.12598v1)](/notes-assets/diff_theory/figures/papers/cfg-fig2.png)

图像上用两个指标衡量这件事。<strong>FID</strong> 把真实图像与生成图像分别送进同一个 Inception 网络，取特征的均值 $\boldsymbol m_r,\boldsymbol m_g$ 与协方差 $\boldsymbol\Sigma_r,\boldsymbol\Sigma_g$，计算两个 Gaussian 之间的 $W_2^2$：

<a id="eq-cg-fid"></a>

$$
\mathrm{FID}=\|\boldsymbol m_r-\boldsymbol m_g\|^2+\operatorname{tr}\Bigl(\boldsymbol\Sigma_r+\boldsymbol\Sigma_g-2(\boldsymbol\Sigma_r^{1/2}\boldsymbol\Sigma_g\boldsymbol\Sigma_r^{1/2})^{1/2}\Bigr),
$$
协方差为各向同性时就是[第 6 章的 Gaussian $W_2$](/notes/diffusion-theory/06-sampling-and-error/#eq-53)。它同时惩罚质量差与多样性不足。<strong>IS</strong> 只看生成图像：用分类器 $p(y\mid\boldsymbol x)$ 计算 $\exp\bigl(\mathbb E_{\boldsymbol x}D_{\mathrm{KL}}(p(y\mid\boldsymbol x)\|p(y))\bigr)$，每张图分类越确定、整体类别越均匀，IS 越高；它不和真实数据比较，所以对多样性下降不敏感。

[三类高斯图](#fig-cfg-2)显示，增大 $w$ 时各类的 guided 密度向远离其他类的方向集中，与 §3.4 一致。在真实图像上（[CFG 原文](https://arxiv.org/pdf/2207.12598v1)的 IS/FID 曲线）对应的现象是：$w$ 增大，类别一致性（IS）上升，但多样性下降使 FID 先降后升。

<a id="sec-cg-stiffness"></a>

### 4.2. 数值刚性

guidance 还改变了被积分的向量场本身。guided 速度 $\boldsymbol{v}_w=(1-w)\boldsymbol{v}_u+w\boldsymbol{v}_c$ 的空间 Jacobian 为

<a id="eq-36"></a>

$$
\boldsymbol{J}_{\boldsymbol{v}_w}=(1-w)\boldsymbol{J}_{\boldsymbol{v}_u}+w\boldsymbol{J}_{\boldsymbol{v}_c},
$$
取算子范数并用三角不等式，

<a id="eq-37"></a>

$$
\|\boldsymbol{J}_{\boldsymbol{v}_w}\|\le|1-w|\,\|\boldsymbol{J}_{\boldsymbol{v}_u}\|+|w|\,\|\boldsymbol{J}_{\boldsymbol{v}_c}\|.
$$
$w>1$ 时右端系数 $|1-w|+|w|=2w-1$ 随 $w$ 线性增长。按[第 6 章的 Euler 误差递推](/notes/diffusion-theory/06-sampling-and-error/#eq-27)，局部 Lipschitz 常数变大会放大每步误差的传播，显式求解器需要更小的步长。所以 guidance 与 NFE 要联合扫描，不能固定一个、只调另一个。

<a id="sec-cg-mitigation"></a>

### 4.3. 三种缓解办法

<strong>guidance interval。</strong> §2.3 和 §3.4 都说明 guidance 的作用随 $t$ 变化很大：后期后验已经饱和，梯度趋于零（§2.3 表中 $t=0.9$ 时真梯度只有 0.004），guidance 几乎不起作用；早期噪声大，决定样本落在哪个 mode，此时强 guidance 会把不同噪声推向同一个 mode，多样性损失最大。[Kynkäänniemi et al.](https://arxiv.org/abs/2404.07724) 因此只在中间一段时间区间内使用 $w>1$，其余时间取 $w=1$。

<strong>CFG rescale。</strong> 饱和体现为 guided 预测的幅度过大。[Lin et al.](https://arxiv.org/abs/2305.08891) 在 $x$-pred 上把 guided 预测 $\hat{\boldsymbol x}_w$ 的标准差拉回条件预测 $\hat{\boldsymbol x}_c$ 的水平，再与原值混合：

<a id="eq-cg-rescale"></a>

$$
\hat{\boldsymbol x}_{\mathrm{rs}}=\frac{\operatorname{std}(\hat{\boldsymbol x}_c)}{\operatorname{std}(\hat{\boldsymbol x}_w)}\hat{\boldsymbol x}_w,\qquad
\hat{\boldsymbol x}_{\mathrm{final}}=\lambda\,\hat{\boldsymbol x}_{\mathrm{rs}}+(1-\lambda)\hat{\boldsymbol x}_w ,
$$
其中 $\operatorname{std}$ 对单个样本的所有坐标计算，$\lambda\in[0,1]$。

<strong>dynamic thresholding。</strong> [Imagen](https://arxiv.org/abs/2205.11487) 对每个样本取 $|\hat{\boldsymbol x}_w|$ 各坐标的某个高分位数 $\varrho$；若 $\varrho>1$，就把 $\hat{\boldsymbol x}_w$ 截断到 $[-\varrho,\varrho]$ 再除以 $\varrho$，把像素拉回数据范围 $[-1,1]$。

后两种都是非线性操作，因此 [§2.5 的参数化等价](#eq-35)不再成立：同一个 rescale 用在 $x$-pred 上和用在 ε-pred 上，结果不同。

<a id="sec-cg-distill"></a>

### 4.4. 两倍 NFE 与 guidance 蒸馏

CFG 每步算两次网络。[Meng et al.](https://arxiv.org/abs/2210.03142) 的 guidance 蒸馏让学生网络 $\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t,c,w)$ 把 $w$ 也当输入，直接回归教师的 $\boldsymbol v_w$，训练时在一个区间内随机抽 $w$，NFE 减半；之后再用[第 9 章的教师—学生步数压缩](/notes/diffusion-theory/08-finite-step-generation/#sec-5)进一步减少步数。那里还会看到，[先对瞬时场作 guidance 再积分，与先积分再组合终点，在二阶项上相差 $w(w-1)\boldsymbol J_{\boldsymbol d}\boldsymbol d$](/notes/diffusion-theory/08-finite-step-generation/#sec-7)，所以少步学生必须直接学 guided 场的流映射。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：guidance 的代价</div>

$w$ 越大，样本越集中、越饱和，guided 场的 Lipschitz 常数也按 $2w-1$ 增长，需要更小的步长。缓解办法要么只在中间时段加 guidance，要么对预测做非线性修正（此时各参数化不再等价）；两倍的 NFE 可以用 guidance 蒸馏消掉。

</div>

至此我们知道了怎样加条件、怎样加强条件，以及代价是什么。下一节回到开头的那个奇怪之处：guidance 为什么只在采样时出现。

<a id="sec-cg-why-sampling-only"></a>

## 5. guidance 为什么只在采样时出现

CFG 有一个奇怪之处：训练时只学了条件场和无条件场，guided 场 $\boldsymbol v_u+w(\boldsymbol v_c-\boldsymbol v_u)$ 从没作为训练目标出现，只在采样时临时拼出来。另一个现象是，近几年的模型里 $w$ 越来越小，不少模型推理时干脆取 $w=1$。这两件事其实是一件事。

<a id="sec-cg-autoguidance"></a>

### 5.1. guided 场为什么不能直接当训练目标

普通的去噪训练只能学到某条加噪路径的 score：回归目标是条件期望，最优解就是这条路径上的边缘量。§3.2 已经证明，$w\ne1$ 时 guided score 对应的倾斜族不是任何数据分布的加噪路径。所以"用普通去噪损失直接学 guided 场"这件事本身就不成立：没有一份数据能让它成为最优解。CFG 只能在采样时把两个合法的场线性组合。

<a id="sec-cg-autoguidance-detail"></a>

### 5.2. CFG 修正的其实是模型误差

那么 $w>1$ 到底在修正什么？[Karras et al.](https://arxiv.org/abs/2406.02507)给了一个清楚的回答。score matching 和最大似然一样要覆盖每个训练样本，有限容量的网络因此把概率摊到数据之间的低密度区域，采样时出现"不像任何样本"的离群点。一个更弱的模型摊得更厉害，于是"强模型减弱模型"的方向指向数据的核心。CFG 恰好用了一个更弱的模型：无条件模型要解决更难的任务，同样容量下学得更差。由此得到 <strong>autoguidance</strong>：用同一条件下的一个更小、或训练更短的模型 $\boldsymbol s_{\mathrm{weak}}$ 代替无条件模型，

<a id="eq-cg-autoguidance"></a>

$$
\boldsymbol s=\boldsymbol s_{\mathrm{weak}}(\boldsymbol z,t,c)+w\bigl(\boldsymbol s_c(\boldsymbol z,t)-\boldsymbol s_{\mathrm{weak}}(\boldsymbol z,t,c)\bigr).
$$
两个模型解同一个条件任务，差值只反映"学得好与学得差"，不再混入"条件与无条件"的差别，所以能去掉离群点而不明显牺牲多样性。他们在 ImageNet-512 上把 EDM2-S 的 FID 从 CFG 的 2.23 降到 1.34。这个解释也说明了 $w$ 为什么会变小：guidance 补偿的是模型自己的误差，模型越准，需要补偿的越少。

<a id="sec-cg-guidance-in-training"></a>

### 5.3. 把 guidance 放回训练

另一条路是让网络直接输出 guided 场，采样时只调用一次。§5.1 说明普通去噪损失做不到，所以这些方法都要在目标里显式引入 guidance。

<strong>guidance 蒸馏</strong>（见 [§4.4](#sec-cg-distill)）先训练普通 CFG 模型，再让学生回归教师的 guided 场。

<strong>把 guidance 写进回归目标。</strong> [Model-guidance](https://arxiv.org/abs/2502.12154)把速度标签改为 $\boldsymbol u'=\boldsymbol u+\lambda\,\mathrm{sg}\bigl(\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z_t,t,c)-\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z_t,t,\varnothing)\bigr)$，$\mathrm{sg}$ 表示不求梯度（实际用参数的滑动平均计算）；被丢掉条件的样本仍用原标签。看理想情形下它学到什么：无条件输出仍收敛到 $\boldsymbol v_u$；条件输出满足不动点方程 $\boldsymbol v=\boldsymbol v_c+\lambda(\boldsymbol v-\boldsymbol v_u)$，解出

<a id="eq-cg-mg-fixed-point"></a>

$$
\boldsymbol v=\boldsymbol v_u+\frac{1}{1-\lambda}(\boldsymbol v_c-\boldsymbol v_u),\qquad 0\le\lambda<1,
$$
正是 $w=1/(1-\lambda)$ 的 CFG 场。[GFT](https://arxiv.org/abs/2501.15420)换了一种写法：训练一个采样网络 $\boldsymbol v^{\mathrm s}$，让 $\beta\boldsymbol v^{\mathrm s}+(1-\beta)\mathrm{sg}(\boldsymbol v_u)$ 去拟合条件标签，最优时 $\boldsymbol v^{\mathrm s}=\boldsymbol v_u+\frac1\beta(\boldsymbol v_c-\boldsymbol v_u)$，$\beta$ 作为输入，推理时调 $\beta$ 就相当于调 $w$。

这些方法推理时 $w=1$，但 guidance 并没有消失，只是从采样挪进了训练。它们学到的仍是 §3 里那个不是加噪路径的场，§3 的偏差分析照样适用。

<a id="sec-cg-shrinking-w"></a>

### 5.4. 为什么新模型的 $w$ 越来越小

把上面两节合起来，"推理时 $w$ 接近 1"有两种不同的原因，要分开看。

1. <strong>guidance 被挪进了训练或蒸馏。</strong> 推理时取 1，只是因为网络已经直接输出 guided 场（§5.3），或者少步蒸馏时把教师的 guided 场一起学了进去（[第 9 章](/notes/diffusion-theory/08-finite-step-generation/#sec-7)）。guidance 本身还在。
2. <strong>模型本身更准，需要补偿的误差更少。</strong> 按 §5.2 的解释，这才是真正的"guidance 变小"。例如在 ImageNet-256 上，用预训练表示网络作 latent 空间的 [RAE](https://arxiv.org/abs/2510.11690)不加 guidance 就达到 FID 1.51，加 autoguidance 后为 1.13，guidance 带来的提升已经很小。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：guidance 补偿的是模型误差</div>

guided 场不是任何加噪路径的 score，所以普通去噪训练学不到它，CFG 只能在采样时组合。$w>1$ 修正的主要是有限模型把概率摊到低密度区的误差；模型越准，需要的 $w$ 越小。推理时 $w=1$ 还可能只是因为 guidance 已经被蒸馏或写进了训练目标。

</div>

<a id="sec-cg-latent"></a>

## 6. latent diffusion：为什么在 VAE 的 latent 里做

最后是一个工程上同样关键的问题：在什么空间里做这一切。

<a id="sec-cg-pixel-cost"></a>

### 6.1. 尝试一：直接在像素空间做

<strong>怎么做。</strong> 把前面所有方法直接用在 $512\times512$ 的 RGB 图像上，$d=512\times512\times3=786{,}432$。

<strong>算出来的问题。</strong> 每次网络调用的计算量随空间位置数增长：卷积层的计算量与位置数 $512^2=262{,}144$ 成正比；全分辨率 self-attention 的两两交互数为 $262{,}144^2\approx6.9\times10^{10}$。每张图要调用几十次网络，用 CFG 再乘 2。更浪费的是，这些计算大多花在人眼几乎察觉不到的高频细节上：像素空间里，"感知上无关紧要的细节"和"语义结构"共用同一套 loss 与网络容量。

<strong>逼出的改进。</strong> 先把图像压缩到一个维度低得多、但仍保留感知内容的空间，再在那里做生成。

<a id="sec-cg-vae-prior"></a>

### 6.2. 尝试二：直接用 VAE 生成

[第 2 章的 VAE](/notes/diffusion-theory/02-likelihood-and-elbo/) 本身就带一个低维 latent 和 decoder。直接从 prior 抽 latent 再解码，会遇到两个已经分析过的问题：单步 Gaussian decoder 生成的图像会糊（[第 2 章 §11](/notes/diffusion-theory/02-likelihood-and-elbo/#sec-vae-limits)）；整体编码分布（aggregate posterior）一般不是 prior（[第 2 章 §6](/notes/diffusion-theory/02-likelihood-and-elbo/#sec-vae-7)），prior 样本会落在编码从未到达的区域。

<a id="sec-cg-ldm"></a>

### 6.3. 分工：VAE 只做压缩，diffusion 学 latent 分布

[Latent Diffusion](https://arxiv.org/abs/2112.10752) 把两件事拆开。第一阶段训练一个 autoencoder：encoder $\boldsymbol E:\mathbb R^d\to\mathbb R^m$，decoder $\boldsymbol D:\mathbb R^m\to\mathbb R^d$，loss 由重建、感知损失与对抗损失组成，KL 项的权重取得极小。这样做放弃了"latent 接近 Gaussian"的要求，换来清晰的重建——尝试二的两个问题都来自让一个 decoder 同时负责"从 Gaussian 生成"和"重建细节"。第二阶段冻结 autoencoder，记 $\boldsymbol h=\boldsymbol E(\boldsymbol x)\in\mathbb R^m$，在 $\boldsymbol h$ 的分布上训练前几章的 diffusion 或 flow，生成时先在 latent 里解 ODE 得到 $\hat{\boldsymbol h}$，再输出 $\boldsymbol D(\hat{\boldsymbol h})$。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：VAE 压缩，diffusion 学 latent 分布</div>

VAE 的 aggregate posterior 不是 Gaussian 这一缺点，恰好由 diffusion 补上：它最擅长的正是学一个复杂的、非 Gaussian 的分布。

</div>

常见设置是空间下采样 8 倍、4 个通道，$m=64\times64\times4=16{,}384$，维度是像素空间的 1/48；位置数从 $262{,}144$ 降到 $4096$（1/64），self-attention 的两两交互数降为 1/4096。

<strong>latent 的尺度。</strong> 前几章的噪声调度默认数据各坐标方差约为 1。若 latent 坐标的标准差为 $k$，路径 $\boldsymbol h_t=a_t\boldsymbol h+b_t\boldsymbol e$ 上的有效信噪比变为 $k^2a_t^2/b_t^2$，[对数信噪比](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-snr-elbo) $\eta$ 整体平移 $2\log k$。Stable Diffusion 的 latent 乘以 0.18215 使方差接近 1；若不缩放，$k\approx1/0.18215\approx5.49$，$\eta$ 平移约 3.41，所有时刻都比设计的"干净"得多，调度在噪声端浪费了大量时间。

<a id="fig-latent-diffusion"></a>

![latent diffusion 的两阶段分工：先训练自编码器把图像压到 $64\times64\times4$ 的 latent $\boldsymbol h=E(\boldsymbol x)$；再在 latent 上训练 diffusion 或 FM，文本条件 $c$ 经 cross-attention 进入速度网络；采样得到的 latent 最后由 decoder $D$ 解码成图像。](/notes-assets/diff_theory/figures/redraw/latent_diffusion.png)

<a id="sec-cg-text"></a>

### 6.4. 文本条件

文本条件下，$c$ 是冻结的文本 encoder（如 CLIP、T5）输出的 token 序列 $\boldsymbol C\in\mathbb R^{L\times d_c}$，$L$ 为 token 数。网络通过 cross-attention 读入它：设某层在 $n$ 个空间位置上的特征为 $\boldsymbol H\in\mathbb R^{n\times d_h}$，则

<a id="eq-cg-cross-attn"></a>

$$
\operatorname{CrossAttn}(\boldsymbol H,\boldsymbol C)=\operatorname{softmax}\Bigl(\frac{(\boldsymbol H\boldsymbol W_Q)(\boldsymbol C\boldsymbol W_K)^\top}{\sqrt{d_k}}\Bigr)\boldsymbol C\boldsymbol W_V ,
$$
$\boldsymbol W_Q\in\mathbb R^{d_h\times d_k}$，$\boldsymbol W_K\in\mathbb R^{d_c\times d_k}$，$\boldsymbol W_V\in\mathbb R^{d_c\times d_h}$。每个空间位置按与各 token 的相关性取文本信息。空条件 $\varnothing$ 通常取空字符串的编码。negative prompt 只是把 [CFG](#eq-33) 中的 $\boldsymbol s_u$ 换成另一条件 $c_-$ 的 score：$\boldsymbol s=\boldsymbol s_{c_-}+w(\boldsymbol s_c-\boldsymbol s_{c_-})$，沿"远离 $c_-$、靠近 $c$"的方向外推。

<a id="sec-cg-summary"></a>

<a id="sec-ch7-open-problems"></a>

## 7. 留给下一章的问题

本章在固定的路径上加入了条件：condition dropout 让一个网络同时给出条件场与无条件场，CFG 用两者之差加强条件，代价是终点偏离倾斜目标、多样性下降、刚性增大；guidance 补偿的主要是模型误差，模型越准需要的越少，也可以挪进训练；latent diffusion 则把这一切搬到低维 latent 里做。到这里，所有路径用的都是同一种配对：噪声与数据独立抽取，直线连接。这种配对留下两个问题：

1. <strong>标签方差大。</strong> 独立配对下，同一个中间状态 $\boldsymbol z_t$ 可以来自许多不同的端点对，CFM 标签的条件方差 $C_t$ 很大（[第 4 章](/notes/diffusion-theory/04-learning-the-flow/#sec-1)），网络只能学它们的平均。
2. <strong>轨迹弯曲。</strong> 平均出来的边缘速度场让轨迹弯曲，[第 6 章的单高斯算例](/notes/diffusion-theory/06-sampling-and-error/#sec-sampler-gaussian)已经算出，少步时离散误差因此很大。

[第 8 章](/notes/diffusion-theory/07-coupling-ot-reflow/)把噪声与数据的配对本身当作设计对象，用最优传输与 reflow 同时降低标签方差和轨迹曲率。
