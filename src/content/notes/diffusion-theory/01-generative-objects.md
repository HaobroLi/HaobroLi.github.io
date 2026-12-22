---
book: "diffusion-theory"
order: 1
title: "第1章：从数据样本到生成模型"
group: "chapter"
nextSlug: "02-likelihood-and-elbo"
nextTitle: "第2章：latent 模型：likelihood、ELBO 与 VAE"
---

生成模型要做的事情可以用一句话说清：给定一批训练样本，写出一段程序，让它每次运行都输出一个"像训练样本、但不是训练样本"的新样本。本章把这句话翻译成数学：先说明训练样本到底提供了什么信息（§1），再把"程序"写成从随机输入到样本的映射（§2），然后看为什么不能像监督学习那样直接回归（§3），最后概览目前主流的几类生成模型各自怎样绕过这个困难（§4），并给出全书的路线（§5）。

<a id="sec-1"></a>

## 1. 数据样本告诉了我们什么

<a id="fig-dgm-target"></a>

![(a) 每张训练图像展平成 $\mathbb R^d$ 中的一个点；(b) 我们只看到这些点，看不到数据密度 $p_{\mathrm{data}}$ 的等高线（虚线仅为示意）；(c) 生成模型用 $p_{\boldsymbol\theta}$ 拟合这些点，缩小两者的差异。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/redraw/dgm_target.png)

训练开始前，我们手里只有 $N$ 张训练图像。把每张图像的像素按固定顺序排成一列，就得到一个向量 $\boldsymbol x\in\mathbb R^d$，其中 $d$ 是像素（含颜色通道）总数；一张 $64\times64$ 的 RGB 图像对应 $d=12288$。于是训练集是 $\mathbb R^d$ 中的 $N$ 个点 $\boldsymbol x^{(1)},\ldots,\boldsymbol x^{(N)}$。

这些点不是随意散布的：真实图像只占 $\mathbb R^d$ 中极小的一部分区域，随机像素几乎从不构成一张"像样"的图。描述"哪些区域常出现真实图像"的对象就是概率分布。我们假设训练样本是从某个未知分布中独立抽取的，严格地：

<a id="convention-law-density"></a>

<div class="note-env note-env-definition">
<div class="note-env-title">定义：数据分布</div>

<strong>定义。</strong> 数据分布 $P_{\mathrm{data}}$ 是 $\mathbb R^d$ 上的概率分布，即对每个（可测）区域 $A\subseteq\mathbb R^d$ 给出概率 $P_{\mathrm{data}}(A)\in[0,1]$；训练样本满足 $\boldsymbol x^{(1)},\ldots,\boldsymbol x^{(N)}\overset{\mathrm{iid}}\sim P_{\mathrm{data}}$。需要用到密度时，记其密度为 $p_{\mathrm{data}}:\mathbb R^d\to(0,\infty)$，满足 $P_{\mathrm{data}}(A)=\int_A p_{\mathrm{data}}(\boldsymbol x)\,d\boldsymbol x$，并把"按密度 $p$ 抽样"简写为 $\boldsymbol x\sim p(\boldsymbol x)$。分布、密度与有限训练集的区别见[附录](/notes/diffusion-theory/appendix-notation/#probability-basics)。

</div>

关键的限制是：我们<strong>只能看到样本，看不到分布本身</strong>。训练集让我们估计"某个区域里大约有多少样本"，但对任意给定位置 $\boldsymbol x$，我们写不出 $p_{\mathrm{data}}(\boldsymbol x)$ 的数值。后面每一种方法，本质上都在回答同一个问题：只凭样本，怎样定义一个可计算的训练目标。

<a id="sec-generator"></a>

## 2. 把随机输入变成生成样本

既然目标是"每次运行输出不同的样本"，程序就必须带有随机输入：不含随机性的函数，每次运行都会输出同一个向量。最简单的做法是先选一个容易抽样的分布，每次运行前从中抽一个随机向量，再用确定性函数把它变成样本。

严格地，我们选定 $\mathbb R^d$ 上的噪声分布 $P_0$，通常取标准 Gaussian $\mathcal N(\boldsymbol 0,\boldsymbol I_d)$，其密度记为 $p_0:\mathbb R^d\to(0,\infty)$；生成程序是一个确定性映射 $\boldsymbol T:\mathbb R^d\to\mathbb R^d$。每次运行时抽取 $\boldsymbol e\sim p_0$ 并输出 $\boldsymbol T(\boldsymbol e)$。本节先讨论噪声与数据同维的情形；输入维数小于 $d$ 的情形留到[下一章](/notes/diffusion-theory/02-likelihood-and-elbo/)。

这样一来，生成任务自然涉及两个分布：起点分布 $P_0$ 由我们指定，用来提供随机性；终点分布 $P_1:=P_{\mathrm{data}}$ 由数据给定，是要学会的目标。下标 $0,1$ 分别对应"生成开始"与"生成结束"，后文连续时间模型中它们也正是时间 $t=0$ 与 $t=1$；相应地 $p_1=p_{\mathrm{data}}$。我们希望

<a id="eq-1"></a>

$$
\boldsymbol T(\boldsymbol e)\sim p_1,\qquad \boldsymbol e\sim p_0 .
$$
这个要求针对的是<strong>整批输出的分布</strong>，而不是单个输出：它不要求某个噪声 $\boldsymbol e$ 对应训练集中某张特定图像。为了把"分布相同"写成可检验的条件，我们看程序输出落入任一区域 $A$ 的概率。把程序实际输出的分布记为 $P_{\mathrm{out}}$，它是 $\mathbb R^d$ 上的概率分布，定义为

<a id="eq-2"></a>

$$
P_{\mathrm{out}}(A)
=\Pr_{\boldsymbol e\sim p_0}\{\boldsymbol T(\boldsymbol e)\in A\},\qquad A\subseteq\mathbb R^d .
$$
即输出落入 $A$ 的概率，等于抽到"被 $\boldsymbol T$ 送进 $A$"的噪声的概率。于是[生成目标](#eq-1)等价于：对所有区域 $A$ 都有 $P_{\mathrm{out}}(A)=P_1(A)$，简记 $P_{\mathrm{out}}=P_1$。

实际中 $\boldsymbol T$ 由神经网络实现。设网络的可训练参数为 $\boldsymbol\theta\in\Theta\subseteq\mathbb R^{n_\theta}$，其中 $n_\theta$ 是参数个数；需要显式写出参数依赖时，记 $\boldsymbol T_{\boldsymbol\theta}:\mathbb R^d\to\mathbb R^d$，对应的输出分布记为 $P^{\mathrm{out}}_{\boldsymbol\theta}$。<span style="color: #B52B2B;">更新 $\boldsymbol\theta$ 并不是在改某一个输出，而是同时移动所有噪声的落点，从而改变整个输出分布 $P^{\mathrm{out}}_{\boldsymbol\theta}$；训练要做的是让这个分布靠近 $P_1$。</span>

若生成时还给定类别标签、文本编码等附加信息，我们统称为 condition，记作 $c$，作为网络的额外输入，目标随之变为条件分布 $P_1(\cdot\mid c)$。主线推导先讨论无条件生成，条件生成在 [CVAE](/notes/diffusion-theory/02-likelihood-and-elbo/#sec-vae-11) 和 guidance 相关章节展开。

<a id="fig-generation-task"></a>

![训练与生成使用的数据。上方是真实样本；下方从选定的噪声分布抽样并运行生成器。训练目标使用两侧样本或模型密度计算 loss，更新参数后，生成器输出的整批样本分布随之改变。箭头不规定单个噪声与某张真实图像的配对。](/notes-assets/diff_theory/figures/generation_task.png)

<a id="sec-2"></a>

下表汇总本章的基础记号；后续方法专用的符号在各自章节首次使用时定义，全书记号见[符号附录](/notes/diffusion-theory/appendix-notation/#notation)。

| 符号 | 类型 | 含义 |
|---|---|---|
| $d$ | 正整数 | 样本坐标数 |
| $\boldsymbol x$ | $\mathbb R^d$ 中的向量 | 数据样本 |
| $N$ | 正整数 | 训练样本个数 |
| $P_1=P_{\mathrm{data}}$ | $\mathbb R^d$ 上的分布 | 目标数据分布 |
| $P_0$ | $\mathbb R^d$ 上的分布 | 选定的噪声分布 |
| $p_0,p_1$ | $\mathbb R^d\to(0,\infty)$ | $P_0,P_1$ 的密度 |
| $\boldsymbol e$ | $\mathbb R^d$ 中的向量 | 噪声输入 |
| $\boldsymbol T_{\boldsymbol\theta}$ | $\mathbb R^d\to\mathbb R^d$ | 生成映射 |
| $P^{\mathrm{out}}_{\boldsymbol\theta}$ | $\mathbb R^d$ 上的分布 | 生成映射的输出分布 |
| $\boldsymbol\theta,\ \Theta$ | $\boldsymbol\theta\in\Theta\subseteq\mathbb R^{n_\theta}$ | 可训练参数及其取值集合 |
| $\mathcal L$ | $\Theta\to\mathbb R$ | 训练目标（loss） |
| $c$ | 标签或编码 | condition |

多维量统一写为粗体，样本与状态统一用小写字母；抽样所依据的分布写在采样式或期望下标中。

<a id="sec-learning-problem"></a>

## 3. 只有数据样本，怎样确定参数

训练需要一个标量目标 $\mathcal L:\Theta\to\mathbb R$，它只能用数据样本和我们自己抽的噪声算出来。在监督学习中这很简单：每个输入都配有目标输出，直接回归即可。生成任务里最容易想到的模仿是：独立地抽噪声 $\boldsymbol e\sim p_0$ 和数据 $\boldsymbol x\sim p_1$，把它们当作"输入—标签"对，最小化平方误差

<a id="eq-naive-pairing"></a>

$$
\mathcal L_{\mathrm{pair}}:\Theta\to[0,\infty),\qquad
\mathcal L_{\mathrm{pair}}(\boldsymbol\theta)
=\mathbb E_{\boldsymbol e\sim p_0}\mathbb E_{\boldsymbol x\sim p_1}
\|\boldsymbol x-\boldsymbol T_{\boldsymbol\theta}(\boldsymbol e)\|^2 .
$$
我们看它的最优解长什么样。记数据均值 $\boldsymbol m:=\mathbb E_{\boldsymbol x\sim p_1}[\boldsymbol x]\in\mathbb R^d$，固定一个噪声 $\boldsymbol e$，把 $\boldsymbol T_{\boldsymbol\theta}(\boldsymbol e)$ 简写为 $\boldsymbol y$：

<a id="eq-naive-pairing-mean"></a>

$$
\begin{aligned}
\mathbb E_{\boldsymbol x\sim p_1}\|\boldsymbol x-\boldsymbol y\|^2
&=\mathbb E_{\boldsymbol x\sim p_1}\|(\boldsymbol x-\boldsymbol m)+(\boldsymbol m-\boldsymbol y)\|^2
\\
&=\mathbb E_{\boldsymbol x\sim p_1}\|\boldsymbol x-\boldsymbol m\|^2
+2\,\mathbb E_{\boldsymbol x\sim p_1}[\boldsymbol x-\boldsymbol m]^\top(\boldsymbol m-\boldsymbol y)
+\|\boldsymbol m-\boldsymbol y\|^2
\\
&=\mathbb E_{\boldsymbol x\sim p_1}\|\boldsymbol x-\boldsymbol m\|^2+\|\boldsymbol m-\boldsymbol y\|^2.
\end{aligned}
$$
第一项与参数无关，所以对每个噪声，最优输出都是 $\boldsymbol y=\boldsymbol m$：<span style="color: #B52B2B;">噪声与数据独立配对时，噪声不携带"该生成哪张图"的任何信息，平方误差只能逼网络对所有输入输出同一张平均图像。</span>

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：生成模型的训练目标比较的是分布</div>

生成模型的训练目标不能逐个比较"输出与某张图像"，而必须比较两个分布：$P^{\mathrm{out}}_{\boldsymbol\theta}$ 与 $P_1$。困难在于这两个分布我们都只能抽样；各类生成模型的区别，就在于用什么办法把"比较两个分布"变成可计算的标量。

</div>

<a id="sec-model-families"></a>

## 4. 主流生成模型怎样比较两个分布

比较两个分布大致有两种思路。一种是让模型给出<strong>密度</strong>，用训练样本在模型下的对数密度（likelihood）衡量匹配程度：若记模型密度为 $p_{\boldsymbol\theta}:\mathbb R^d\to(0,\infty)$，就最大化训练样本的平均对数密度。另一种不要密度，只用两边的样本来判断分布是否一致。本书主线走第一种思路，它的训练目标如下。

<div class="note-env note-env-objective">
<div class="note-env-title">目标：最大似然</div>

若模型给出密度 $p_{\boldsymbol\theta}:\mathbb R^d\to(0,\infty)$，最小化负对数似然

<a id="eq-mle-objective"></a>

$$
\mathcal L_{\mathrm{MLE}}(\boldsymbol\theta)
:=-\mathbb E_{\boldsymbol x\sim p_1}\log p_{\boldsymbol\theta}(\boldsymbol x).
$$
<strong>难点。</strong> 目标要求模型密度能算出来。把噪声送进神经网络得到的输出分布 $P^{\mathrm{out}}_{\boldsymbol\theta}$ 一般没有可算的密度：从低维 latent 生成时，密度是一个对 latent 的积分（[第 2 章](/notes/diffusion-theory/02-likelihood-and-elbo/)）；同维可逆生成时，密度要用换元公式算行列式（[第 3 章](/notes/diffusion-theory/03-ode-and-density/)）。

</div>

这个目标为什么是在比较两个分布？在里面加一项再减一项 $\log p_1(\boldsymbol x)$，就能看出它和 KL 散度 $D_{\mathrm{KL}}(p_1\|p_{\boldsymbol\theta}):=\mathbb E_{\boldsymbol x\sim p_1}\log\dfrac{p_1(\boldsymbol x)}{p_{\boldsymbol\theta}(\boldsymbol x)}$ 的关系：

<a id="eq-mle-kl"></a>

$$
\begin{aligned}
\mathcal L_{\mathrm{MLE}}(\boldsymbol\theta)
&=\mathbb E_{\boldsymbol x\sim p_1}\bigl[\log p_1(\boldsymbol x)-\log p_{\boldsymbol\theta}(\boldsymbol x)\bigr]-\mathbb E_{\boldsymbol x\sim p_1}\log p_1(\boldsymbol x)
\\
&=\mathbb E_{\boldsymbol x\sim p_1}\log\frac{p_1(\boldsymbol x)}{p_{\boldsymbol\theta}(\boldsymbol x)}-\mathbb E_{\boldsymbol x\sim p_1}\log p_1(\boldsymbol x)
\\
&=D_{\mathrm{KL}}(p_1\|p_{\boldsymbol\theta})+H(p_1),
\qquad H(p_1):=-\mathbb E_{\boldsymbol x\sim p_1}\log p_1(\boldsymbol x).
\end{aligned}
$$
最后一项是数据分布的熵，与参数无关，所以最小化 $\mathcal L_{\mathrm{MLE}}$ 就是最小化 $D_{\mathrm{KL}}(p_1\|p_{\boldsymbol\theta})$；又因为 $\mathcal L_{\mathrm{MLE}}$ 本身只是对数据求期望，它只需要数据样本，不需要知道 $p_1$。

下面先用两个不属于本书主线、但必须了解的模型说明这两种思路的代价，再引出主线。

### 4.1. 自回归模型：精确 likelihood，但只能逐坐标生成

由概率的乘法公式，任何 $\mathbb R^d$ 上的密度都可以按坐标顺序分解为一维条件密度的乘积：

<a id="eq-ar-factorization"></a>

$$
\begin{aligned}
p_{\boldsymbol\theta}(\boldsymbol x)
&=p_{\boldsymbol\theta}(x_1)\,p_{\boldsymbol\theta}(x_2\mid x_1)\cdots p_{\boldsymbol\theta}(x_d\mid x_1,\ldots,x_{d-1})
\\
&=\prod_{k=1}^d p_{\boldsymbol\theta}(x_k\mid\boldsymbol x_{<k}),\qquad \boldsymbol x_{<k}:=(x_1,\ldots,x_{k-1}),\\
\log p_{\boldsymbol\theta}(\boldsymbol x)
&=\sum_{k=1}^d\log p_{\boldsymbol\theta}(x_k\mid\boldsymbol x_{<k})
.
\end{aligned}
$$
自回归模型用一个网络输出每个一维条件分布（离散数据时是 softmax 概率，连续数据时可以是一维混合 Gaussian 的参数）。每一项都能直接计算，因此 log likelihood <strong>精确可算</strong>，训练时 $d$ 个条件还能用因果掩码并行计算。代价在生成：必须先抽 $x_1$，再以它为条件抽 $x_2$……共 $d$ 次串行网络调用。文本只有几百到几千个 token，这个代价可以接受，大语言模型正是这样工作；而一张图像有 $10^4\sim10^6$ 个坐标，逐像素生成太慢，并且"先生成哪个像素"的顺序是人为指定的。

### 4.2. GAN：不要密度，用判别器比较样本

GAN 放弃密度，引入第二个网络——判别器 $D_{\boldsymbol\psi}:\mathbb R^d\to(0,1)$（参数 $\boldsymbol\psi$），输出"输入来自真实数据"的概率。生成器与判别器做一个极小极大博弈：

<a id="eq-gan-objective"></a>

$$
\min_{\boldsymbol\theta}\max_{\boldsymbol\psi}\ V(\boldsymbol\theta,\boldsymbol\psi),\qquad
V(\boldsymbol\theta,\boldsymbol\psi)
=\mathbb E_{\boldsymbol x\sim p_1}\log D_{\boldsymbol\psi}(\boldsymbol x)
+\mathbb E_{\boldsymbol e\sim p_0}\log\bigl(1-D_{\boldsymbol\psi}(\boldsymbol T_{\boldsymbol\theta}(\boldsymbol e))\bigr).
$$
两个期望都只需抽样，所以 $V$ 可以直接估计。为了看清它比较的是什么，设输出分布有密度 $p^{\mathrm{out}}_{\boldsymbol\theta}$，并把判别器放宽为任意函数 $D:\mathbb R^d\to(0,1)$：

<a id="eq-gan-optimal-d"></a>

$$
\begin{aligned}
V(\boldsymbol\theta,D)
&=\int p_1(\boldsymbol x)\log D(\boldsymbol x)\,d\boldsymbol x
+\int p^{\mathrm{out}}_{\boldsymbol\theta}(\boldsymbol x)\log(1-D(\boldsymbol x))\,d\boldsymbol x\\
&=\int\bigl[p_1(\boldsymbol x)\log D(\boldsymbol x)+p^{\mathrm{out}}_{\boldsymbol\theta}(\boldsymbol x)\log(1-D(\boldsymbol x))\bigr]d\boldsymbol x .
\end{aligned}
$$
被积函数对每个 $\boldsymbol x$ 可以分开最大化。函数 $y\mapsto a\log y+b\log(1-y)$（$a,b>0$）在 $(0,1)$ 上的导数为 $a/y-b/(1-y)$，唯一零点 $y=a/(a+b)$ 是最大值点，所以最优判别器为

<a id="eq-gan-js"></a>

$$
\begin{gathered}
D^\star(\boldsymbol x)=\frac{p_1(\boldsymbol x)}{p_1(\boldsymbol x)+p^{\mathrm{out}}_{\boldsymbol\theta}(\boldsymbol x)},\qquad
\bar p(\boldsymbol x):=\tfrac12\bigl(p_1(\boldsymbol x)+p^{\mathrm{out}}_{\boldsymbol\theta}(\boldsymbol x)\bigr),\\
\begin{aligned}
V(\boldsymbol\theta,D^\star)
&=\int p_1\log\frac{p_1}{2\bar p}\,d\boldsymbol x+\int p^{\mathrm{out}}_{\boldsymbol\theta}\log\frac{p^{\mathrm{out}}_{\boldsymbol\theta}}{2\bar p}\,d\boldsymbol x
\\
&=D_{\mathrm{KL}}(p_1\|\bar p)+D_{\mathrm{KL}}(p^{\mathrm{out}}_{\boldsymbol\theta}\|\bar p)-2\log 2
\\
&=2\,D_{\mathrm{JS}}(p_1,p^{\mathrm{out}}_{\boldsymbol\theta})-\log4.
\end{aligned}
\end{gathered}
$$
因此在判别器最优时，生成器最小化的是 Jensen–Shannon 散度，它在 $p^{\mathrm{out}}_{\boldsymbol\theta}=p_1$ 时取最小值 $0$。GAN 一次网络调用就能出图，样本也很锐利；但实际训练中判别器从不是最优的，两个网络交替更新容易振荡，并且生成器可能只覆盖数据的一部分 mode（mode collapse）——目标里没有任何一项强迫它覆盖所有数据。本书在少步生成一章会再用到这里的判别器思路（对抗蒸馏）。

### 4.3. 本书主线：从 latent 模型到 flow 与 diffusion

自回归模型说明精确 likelihood 可以有，但要以串行生成为代价；GAN 说明可以不要密度，但训练不稳定、容易漏 mode。本书主线走第三条路：保留 likelihood 或与之等价的回归目标以保证训练稳定，同时让生成成为对整个向量的变换。

| 模型 | 怎样定义输出分布 | 训练目标 | 生成代价 |
|---|---|---|---|
| 自回归 | 逐坐标条件分布 | 精确 log likelihood | $d$ 次串行调用 |
| GAN | 噪声经生成器映射 | 对抗博弈（JS） | 1 次调用 |
| VAE（第 2 章） | latent 经 decoder 映射 | ELBO | 1 次调用 |
| NF / CNF（第 3 章） | 噪声经可逆映射 / ODE | 精确 log likelihood | 1 次或一次 ODE 求解 |
| FM / diffusion（第 4、5 章） | ODE / SDE 逐步变换 | 速度、噪声或 score 回归 | 多步，可蒸馏为少步 |

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：两种比较分布的思路各付一种代价</div>

要密度的模型（自回归、NF/CNF、VAE 的 ELBO）可以用 likelihood 训练，代价落在生成太慢或模型结构受限上；不要密度的 GAN 生成快，代价是训练变成不稳定的博弈。本书主线从 latent 模型出发，逐步走到把"比较分布"化成回归问题的 flow 与 diffusion。

</div>

<a id="sec-model-training-sampling"></a>

## 5. 留给后面各章的问题

上表的每一行混合了几个可以独立选择的问题：同一个概率模型可以换不同的训练目标，同一个训练目标可以让网络输出不同的量，训练好的模型在生成时还可以选不同的数值方法。后文按下面四个问题组织：

| 问题 | 决定什么 | 后文例子 |
|---|---|---|
| 模型怎样定义分布 | 随机输入经哪些变换成为输出 | [VAE/HVAE](/notes/diffusion-theory/02-likelihood-and-elbo/)、[NF/CNF](/notes/diffusion-theory/03-ode-and-density/#sec-nf-cnf-relationship) |
| 参数怎样训练 | 用数据计算什么 loss、标签从哪来 | [MLE/ELBO](/notes/diffusion-theory/02-likelihood-and-elbo/)、[FM/CFM](/notes/diffusion-theory/04-learning-the-flow/#sec-regression-method-map) |
| 网络输出什么 | 预测数据、噪声、速度还是 score | [参数化换算](/notes/diffusion-theory/04-learning-the-flow/#sec-4-2) |
| 生成怎样执行 | 怎样离散化、调用网络多少次 | [ODE/SDE 采样](/notes/diffusion-theory/06-sampling-and-error/#sec-sampler-role) |

例如，连续时间流模型（CNF）由 ODE 定义生成变换，训练时既可以沿轨迹积分散度做最大似然，也可以用 Flow Matching 做速度回归；diffusion 模型学到 score 之后，生成时既可以解随机的反向 SDE，也可以解确定性的 probability flow ODE。这些关系在[框架关系图](/notes/diffusion-theory/03-ode-and-density/#fig-flow-framework)和 [diffusion 的统一换算](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-diffusion-flow-map)中逐项展开。

下一章从第一条思路出发：给模型一个可计算的密度，用 likelihood 训练。我们会看到，只要生成映射从低维 latent 出发，密度里就会出现一个算不动的积分，而解决它的办法正是 VAE。
