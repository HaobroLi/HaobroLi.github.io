---
book: "diffusion-theory"
order: 2
title: "第2章：latent 模型：likelihood、ELBO 与 VAE"
group: "chapter"
prevSlug: "01-generative-objects"
prevTitle: "第1章：从数据样本到生成模型"
nextSlug: "03-ode-and-density"
nextTitle: "第3章：确定性 flow、密度演化与可逆重建"
---

上一章的结论是：训练生成模型需要一个只用样本就能算出的标量目标，而最直接的一类目标是 likelihood——给模型一个密度，让训练样本在模型下的对数密度尽量大。本章从最常见的生成结构出发：先从低维 latent 抽样，再用 decoder 映射成图像（§1）。我们会发现，这样定义的模型密度含有一个对 latent 的积分，直接计算行不通（§2）；为它构造一个可计算的下界 ELBO（§3），就得到 VAE 的训练方法（§4）。随后把单层 latent 推广成多层的 HVAE（§5），这是第 5 章 DDPM 的出发点。最后几节回答围绕 VAE 最常见的几个问题：latent 是不是 Gaussian（§6）、匹配 prior 会不会丢信息（§7–§8）、条件生成里 latent 表示什么（§9）、能否去掉 encoder 的随机性（§10），以及 VAE 的局限怎样引出后面的 flow 与 diffusion（§11）。

本章中 $p_{\mathrm{data}}=p_1$ 表示数据密度，期望在实际训练中用训练集上的样本平均估计；$\log$ 指自然对数；所有密度默认处处为正。[MLE](/notes/diffusion-theory/appendix-notation/#likelihood-meaning) 与 [KL 散度](/notes/diffusion-theory/appendix-notation/#sec-vae-0)的定义和基本性质见附录。

<a id="sec-latent-training-role"></a>

先说明本章几个名称所处的层面，免得后文混淆。VAE 与 HVAE 是<strong>模型结构</strong>：带 latent 的生成模型，加上一个训练时使用的 encoder；likelihood 是<strong>评价参数的量</strong>；ELBO 是 likelihood 算不动时改用的<strong>可优化下界</strong>。encoder 只在训练时用来计算 ELBO；生成新样本时只需从 prior 抽 latent 并运行 decoder。

<a id="sec-vae-1"></a>
## 1. 从 latent 采样到观测数据的模型密度

图像虽然有 $d$ 个坐标，但真实图像的变化远没有 $d$ 个自由度：同一张脸的姿态、光照、表情只需要少数几个量就能描述。这启发我们让生成程序从一个低维随机向量出发。具体地，我们选定 latent 维数 $m$（通常 $m<d$），以及一个容易抽样的 prior 密度 $p:\mathbb R^m\to(0,\infty)$，再用带参数的 decoder 把 latent 映射成图像。严格地，decoder 是映射
$$
\boldsymbol f:\mathbb R^m\times\Theta\to\mathbb R^d,\qquad
\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z):=\boldsymbol f(\boldsymbol z,\boldsymbol\theta),\qquad \Theta\subseteq\mathbb R^{n_\theta}.
$$
抽 $\boldsymbol z\sim p$、输出 $\hat{\boldsymbol x}=\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)$，就定义了生成程序及其输出分布（与[第 1 章的输出分布](/notes/diffusion-theory/01-generative-objects/#eq-2)同一定义，只是输入换成了 latent）：

<a id="eq-vae-068"></a>

$$
\hat{\boldsymbol x}=\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z),\qquad P^{\mathrm{out}}_{\boldsymbol\theta}(A)
=\Pr_{\boldsymbol z\sim p(\boldsymbol z)}\{\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)\in A\},\qquad A\subseteq\mathbb R^d.
$$
生成新样本时就按这个程序执行：

<a id="eq-vae-002"></a>

$$
\boldsymbol z\sim p(\boldsymbol z),\qquad
\hat{\boldsymbol x}=\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z).
$$
<a id="sec-vae-1-deterministic-conditional"></a>
现在想用 likelihood 训练，就需要对任意训练图像 $\boldsymbol x\in\mathbb R^d$ 算出模型密度。这里立刻遇到一个问题：当 $m<d$ 时，所有输出都落在 $m$ 维的集合 $\boldsymbol f_{\boldsymbol\theta}(\mathbb R^m)$ 上，它在 $\mathbb R^d$ 中体积为零，$P^{\mathrm{out}}_{\boldsymbol\theta}$ 没有密度；只要训练图像稍微偏离这个集合，它的 likelihood 就是零。标准的处理是只在训练时给 decoder 输出加一个很小的 Gaussian "容差"：取固定的 $\sigma_{\mathrm{dec}}>0$，定义条件密度 $p_{\boldsymbol\theta}(\cdot\mid\cdot):\mathbb R^d\times\mathbb R^m\to(0,\infty)$ 为

<a id="eq-vae-070"></a>

$$
p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)
=\mathcal N\!\left(\boldsymbol x;\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z),
\sigma_{\mathrm{dec}}^2\boldsymbol I_d\right)
=\frac{\exp[-\|\boldsymbol x-\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)\|^2/(2\sigma_{\mathrm{dec}}^2)]}
{(2\pi\sigma_{\mathrm{dec}}^2)^{d/2}}.
$$
$\sigma_{\mathrm{dec}}$ 是固定的超参数，决定重建误差在训练目标中的权重，和后文 encoder 输出的标准差无关。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：观测模型只是为了算 likelihood</div>

这个 Gaussian 只是让"解码图像离训练图像多远"变成一个可算的 log density，§4 会看到它的负对数正是平方重建误差；生成时我们仍直接输出均值 $\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)$，不在图像上叠加噪声。

</div>

由 prior 与条件密度，可以写出生成联合密度、模型边缘密度与真实后验：

<a id="eq-vae-003"></a>

$$
\begin{gathered}
p_{\boldsymbol\theta}(\boldsymbol x,\boldsymbol z)=p(\boldsymbol z)p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z),\qquad
p_{\boldsymbol\theta}(\boldsymbol x)=\int p(\boldsymbol z)p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)\,d\boldsymbol z,\\
p_{\boldsymbol\theta}(\boldsymbol z\mid\boldsymbol x)=\frac{p(\boldsymbol z)p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)}{p_{\boldsymbol\theta}(\boldsymbol x)}.
\end{gathered}
$$
注意 $p_{\boldsymbol\theta}(\boldsymbol x)$ 是 $P^{\mathrm{out}}_{\boldsymbol\theta}$ 被 $\sigma_{\mathrm{dec}}$ 平滑后的版本，只用于训练；$\sigma_{\mathrm{dec}}\to0$ 时两者趋于一致。

<a id="sec-vae-2"></a>
## 2. 直接算 likelihood 为什么行不通：从 prior 抽样到 encoder

有了模型边缘密度，最直接的训练方法是最大似然。

<div class="note-env note-env-objective">
<div class="note-env-title">目标：VAE 的最大似然</div>

调整 $\boldsymbol\theta$，让训练样本的平均对数密度尽量大，即最大化

<a id="eq-mle-objective"></a>

$$
\ell_N:\Theta\to\mathbb R,\qquad
\ell_N(\boldsymbol\theta)=\frac1N\sum_{i=1}^N\log p_{\boldsymbol\theta}(\boldsymbol x^{(i)}).
$$
<strong>难点。</strong> 给定单个 $\boldsymbol z$，条件密度 $p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)$ 只是一次解码加一个平方误差；但边缘密度要对整个 latent 空间积分：

<a id="eq-vae-007"></a>

$$
p_{\boldsymbol\theta}(\boldsymbol x)=\int p(\boldsymbol z)p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)\,d\boldsymbol z=\mathbb E_{\boldsymbol z\sim p}\bigl[p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)\bigr].
$$
decoder 是神经网络时，这个积分没有闭式解，只能数值估计。§2.1–§2.4 逐步尝试怎样估计它，最终得到 encoder；§3 用 encoder 构造可优化的下界 ELBO。

</div>

训练样本独立取自数据分布时，由大数定律，$N\to\infty$ 时 $\ell_N(\boldsymbol\theta)\to\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}[\log p_{\boldsymbol\theta}(\boldsymbol x)]$；后文的 ELBO 都是对这个期望形式求下界（它与 KL 散度的关系见[附录](/notes/diffusion-theory/appendix-notation/#likelihood-meaning)）。

下面按最朴素的做法逐步尝试，看每一步具体卡在哪里：先直接从 prior 抽样（§2.1），发现方差随维数指数爆炸；换成更好的抽样分布（§2.2），发现最好的分布恰好是算不出的后验；为每张图单独逼近后验（§2.3）又太贵；最后用一个网络统一完成这件事，这就是 encoder（§2.4）。

### 2.1. 第一次尝试：从 prior 抽样取平均

<a id="sec-prior-mc"></a>
[边缘密度积分](#eq-vae-007)是条件密度在 prior 下的期望。于是，固定一张训练图像 $\boldsymbol x$，我们从 prior 独立抽 $M$ 个 latent，逐个解码、按[观测模型](#eq-vae-070)算出条件密度，再取平均：

<a id="eq-prior-monte-carlo"></a>

$$
\boldsymbol z^{(k)}\overset{\mathrm{iid}}\sim p(\boldsymbol z),\quad k=1,\ldots,M,\qquad
\widehat p_M(\boldsymbol x)
=\frac1M\sum_{k=1}^M p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z^{(k)}).
$$
显然 $\mathbb E_{\boldsymbol z^{(1)},\ldots,\boldsymbol z^{(M)}\overset{\mathrm{iid}}\sim p}[\widehat p_M(\boldsymbol x)]=p_{\boldsymbol\theta}(\boldsymbol x)$，估计无偏。问题出在方差：

<a id="eq-prior-mc-var"></a>

$$
\begin{aligned}
\operatorname{Var}[\widehat p_M(\boldsymbol x)]
&=\frac1M\operatorname{Var}_{\boldsymbol z\sim p}\bigl[p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)\bigr]\\
&=\frac1M\Bigl(\mathbb E_{\boldsymbol z\sim p}\bigl[p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)^2\bigr]
-\bigl(\mathbb E_{\boldsymbol z\sim p}[p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)]\bigr)^2\Bigr)\\
&=\frac1M\Bigl(\mathbb E_{\boldsymbol z\sim p}\bigl[p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)^2\bigr]
-p_{\boldsymbol\theta}(\boldsymbol x)^2\Bigr)
,\\
\frac{\operatorname{Var}[\widehat p_M(\boldsymbol x)]}{p_{\boldsymbol\theta}(\boldsymbol x)^2}
&=\frac1M\bigl(R_{\mathrm{prior}}(\boldsymbol x)-1\bigr),\qquad
R_{\mathrm{prior}}(\boldsymbol x):=\mathbb E_{\boldsymbol z\sim p}\!\left[\frac{p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)^2}{p_{\boldsymbol\theta}(\boldsymbol x)^2}\right].
\end{aligned}
$$
要让相对标准差小于 $10\%$，需要 $M\gtrsim100\,R_{\mathrm{prior}}(\boldsymbol x)$。所以关键是 $R_{\mathrm{prior}}$ 有多大。把它改写成后验的语言：

<a id="eq-prior-mc-ratio"></a>

$$
\begin{aligned}
R_{\mathrm{prior}}(\boldsymbol x)
&=\int p(\boldsymbol z)\left(\frac{p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)}{p_{\boldsymbol\theta}(\boldsymbol x)}\right)^2d\boldsymbol z
\\
&=\int p(\boldsymbol z)\left(\frac{p_{\boldsymbol\theta}(\boldsymbol z\mid\boldsymbol x)}{p(\boldsymbol z)}\right)^2d\boldsymbol z
\\
&=\int p_{\boldsymbol\theta}(\boldsymbol z\mid\boldsymbol x)\,\frac{p_{\boldsymbol\theta}(\boldsymbol z\mid\boldsymbol x)}{p(\boldsymbol z)}\,d\boldsymbol z
=\mathbb E_{\boldsymbol z\sim p_{\boldsymbol\theta}(\cdot\mid\boldsymbol x)}\!\left[\frac{p_{\boldsymbol\theta}(\boldsymbol z\mid\boldsymbol x)}{p(\boldsymbol z)}\right]
.
\end{aligned}
$$
<span style="color: #B52B2B;">需要多少样本，只取决于后验 $p_{\boldsymbol\theta}(\boldsymbol z\mid\boldsymbol x)$ 比 prior 集中多少：后验越窄，prior 样本越难落进去，估计值越被少数"碰巧命中"的样本主导。</span>

<strong>算例：线性 Gaussian 模型。</strong> 为了看清这个数有多大，我们取一个所有量都能算出的线性 Gaussian 模型：$m=d$，$p(\boldsymbol z)=\mathcal N(\boldsymbol z;\boldsymbol 0,\boldsymbol I_d)$，decoder 取恒等映射 $\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)=\boldsymbol z$，$\sigma_{\mathrm{dec}}=s$。此时 $\boldsymbol x=\boldsymbol z+s\boldsymbol e$（$\boldsymbol e\sim\mathcal N(\boldsymbol 0,\boldsymbol I_d)$ 与 $\boldsymbol z$ 独立），所以 $p_{\boldsymbol\theta}(\boldsymbol x)=\mathcal N(\boldsymbol x;\boldsymbol 0,(1+s^2)\boldsymbol I_d)$；配方可得后验为 $\mathcal N\bigl(\boldsymbol x/(1+s^2),\,s^2/(1+s^2)\,\boldsymbol I_d\bigr)$（[附录推导](/notes/diffusion-theory/appendix-notation/#experiment-prior-monte-carlo)），每个方向宽约 $s$，而 prior 宽为 $1$。利用高斯密度恒等式 $\mathcal N(\boldsymbol x;\boldsymbol z,\tfrac{s^2}2\boldsymbol I_d)=(\pi s^2)^{-d/2}e^{-\|\boldsymbol x-\boldsymbol z\|^2/s^2}$ 以及高斯卷积性质 $\boldsymbol z+\tfrac{s}{\sqrt2}\boldsymbol e\sim\mathcal N(\boldsymbol 0,(1+\tfrac{s^2}2)\boldsymbol I_d)$，我们直接用 $R_{\mathrm{prior}}$ 的定义计算各项：

<a id="eq-prior-mc-gauss"></a>

$$
\begin{aligned}
p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)^2
&=(2\pi s^2)^{-d}\exp\!\left(-\frac{\|\boldsymbol x-\boldsymbol z\|^2}{s^2}\right)
=(4\pi s^2)^{-d/2}\,\mathcal N\!\left(\boldsymbol x;\boldsymbol z,\tfrac{s^2}{2}\boldsymbol I_d\right),\\
\mathbb E_{\boldsymbol z\sim p}\bigl[p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)^2\bigr]
&=(4\pi s^2)^{-d/2}\,\mathcal N\!\left(\boldsymbol x;\boldsymbol 0,\bigl(1+\tfrac{s^2}{2}\bigr)\boldsymbol I_d\right)\\
&=(4\pi s^2)^{-d/2}\bigl(2\pi(1+\tfrac{s^2}2)\bigr)^{-d/2}\exp\!\left(-\frac{\|\boldsymbol x\|^2}{2+s^2}\right),\\
p_{\boldsymbol\theta}(\boldsymbol x)^2
&=\bigl(2\pi(1+s^2)\bigr)^{-d}\exp\!\left(-\frac{\|\boldsymbol x\|^2}{1+s^2}\right),\\
R_{\mathrm{prior}}(\boldsymbol x)
&=\left(\frac{(2\pi)^2(1+s^2)^2}{4\pi s^2\cdot2\pi(1+\tfrac{s^2}2)}\right)^{d/2}
\exp\!\left(\|\boldsymbol x\|^2\Bigl(\frac1{1+s^2}-\frac1{2+s^2}\Bigr)\right)\\
&=\left(\frac{(1+s^2)^2}{s^2(2+s^2)}\right)^{d/2}
\exp\!\left(\frac{\|\boldsymbol x\|^2}{(1+s^2)(2+s^2)}\right).
\end{aligned}
$$
各行的依据：第一行把平方后的指数 $-\|\boldsymbol x-\boldsymbol z\|^2/s^2$ 看成方差 $s^2/2$ 的 Gaussian 的指数，补上它的归一化常数 $(\pi s^2)^{-d/2}$，剩下的系数是 $(2\pi s^2)^{-d}/(\pi s^2)^{-d/2}=(4\pi s^2)^{-d/2}$。第二行：$\mathbb E_{\boldsymbol z\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)}\mathcal N(\boldsymbol x;\boldsymbol z,\tfrac{s^2}2\boldsymbol I_d)$ 正是"$\boldsymbol z$ 加上独立的 $\mathcal N(\boldsymbol0,\tfrac{s^2}2\boldsymbol I_d)$ 噪声"后的密度，方差相加得 $(1+\tfrac{s^2}2)\boldsymbol I_d$。第四行由 $p_{\boldsymbol\theta}(\boldsymbol x)=\mathcal N(\boldsymbol x;\boldsymbol0,(1+s^2)\boldsymbol I_d)$ 平方得到。最后两行把两者相除：系数里 $\frac{(2\pi)^2(1+s^2)^2}{4\pi s^2\cdot2\pi(1+s^2/2)}=\frac{(1+s^2)^2}{s^2(2+s^2)}$，指数里 $\frac1{1+s^2}-\frac1{2+s^2}=\frac1{(1+s^2)(2+s^2)}$。

典型样本满足 $\|\boldsymbol x\|^2\approx d(1+s^2)$（每个坐标方差为 $1+s^2$），代入得

<a id="eq-prior-mc-typical"></a>

$$
R_{\mathrm{prior}}(\boldsymbol x)\approx\left(\frac{(1+s^2)^2}{s^2(2+s^2)}\,e^{2/(2+s^2)}\right)^{d/2}
\overset{s\ll1}{\approx}\left(\frac{e}{2s^2}\right)^{d/2}.
$$
取 $s=0.1$，相对标准差 $10\%$ 所需的样本数为：

| 维数 $d$ | $1$ | $10$ | $100$ | $784$（MNIST） |
|---|---|---|---|---|
| $R_{\mathrm{prior}}$ | $\approx12$ | $\approx5\times10^{10}$ | $\approx10^{107}$ | $\approx10^{838}$ |
| 所需 $M$ | $\approx10^{3}$ | $\approx5\times10^{12}$ | $\approx10^{109}$ | $\approx10^{840}$ |

底数 $e/(2s^2)$ 的来源很直观：prior 样本要落进宽约 $s$ 的后验区域，每多一个维度，命中率就再乘上一个约为 $s$ 的因子。真实 VAE 的 latent 维数 $m$ 小于 $d$，decoder 也不是恒等映射，但只要每个 latent 方向上后验都明显窄于 prior，所需样本数就照样随 $m$ 指数增长。[附录的一维实验](/notes/diffusion-theory/appendix-notation/#experiment-prior-monte-carlo)实际执行了这套抽样：$x=4,\ s=0.1$ 时 $R_{\mathrm{prior}}-1\approx1.9\times10^4$，与上式一致；抽 $2048$ 次仍有约 $87\%$ 的概率一次都落不进后验附近。

### 2.2. 第二次尝试：换一个抽样分布

<a id="sec-importance-sampling"></a>
先看 §2.1 输在哪里。一维例子中 $x=4,\ s=0.1$：后验集中在 $z\approx3.96$ 附近，宽约 $0.1$；prior $\mathcal N(0,1)$ 的样本却几乎全落在 $[-3,3]$ 内，那里每个样本的 $p_{\boldsymbol\theta}(x\mid z)$ 都几乎为 0，平均值完全由极少数碰巧落到 4 附近的样本决定。

既然知道有用的 latent 在哪里，就专门在那附近抽样。但这样抽出的样本不再服从 prior，直接取平均会高估：样本都集中在 $p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)$ 大的地方，平均值自然偏大。补救办法是给每个样本乘一个修正系数。

具体地，设 $\tilde q:\mathbb R^m\to(0,\infty)$ 是任意一个容易抽样、密度可算的概率密度，称为 proposal（意思是"提议从这里抽样"）。把被积函数先乘再除以 $\tilde q$，积分值不变，但它可以读成"对 $\tilde q$ 求期望"。定义权重函数 $w:\mathbb R^m\to(0,\infty)$，则

<a id="eq-importance-identity"></a>

$$
\begin{aligned}
w(\boldsymbol z)
&:=\frac{p(\boldsymbol z)\,p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)}{\tilde q(\boldsymbol z)},\\
p_{\boldsymbol\theta}(\boldsymbol x)
&=\int p(\boldsymbol z)p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)\,d\boldsymbol z\\
&=\int\tilde q(\boldsymbol z)\,\frac{p(\boldsymbol z)p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)}{\tilde q(\boldsymbol z)}\,d\boldsymbol z
=\mathbb E_{\boldsymbol z\sim\tilde q}\bigl[w(\boldsymbol z)\bigr].
\end{aligned}
$$
这个恒等式说明：从 $\tilde q$ 抽 $\boldsymbol z^{(1)},\ldots,\boldsymbol z^{(M)}$，取平均 $\frac1M\sum_kw(\boldsymbol z^{(k)})$，其期望仍是 $p_{\boldsymbol\theta}(\boldsymbol x)$。因子 $p(\boldsymbol z)/\tilde q(\boldsymbol z)$ 校正了抽样分布与积分所需分布之间的差异：$\tilde q$ 相对 prior 偏高的区域被抽到的次数偏多，样本权重相应降低；偏低的区域权重相应升高。这就是重要性抽样（importance sampling）。<span style="color: #B52B2B;">只要 proposal 在后验有密度的地方都大于零，加权平均就是无偏的；proposal 选得好不好，只影响方差。</span>方差按 §2.1 的同样步骤计算：

<a id="eq-importance-var"></a>

$$
\begin{aligned}
\frac{\operatorname{Var}\bigl[\frac1M\sum_{k}w(\boldsymbol z^{(k)})\bigr]}{p_{\boldsymbol\theta}(\boldsymbol x)^2}
&=\frac1M\left(\frac{\mathbb E_{\boldsymbol z\sim\tilde q}[w(\boldsymbol z)^2]}{p_{\boldsymbol\theta}(\boldsymbol x)^2}-1\right)\\
&=\frac1M\left(\int\tilde q(\boldsymbol z)\left(\frac{p(\boldsymbol z)p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)}{\tilde q(\boldsymbol z)\,p_{\boldsymbol\theta}(\boldsymbol x)}\right)^2d\boldsymbol z-1\right)
\\
&=\frac1M\left(\int\tilde q(\boldsymbol z)\left(\frac{p_{\boldsymbol\theta}(\boldsymbol z\mid\boldsymbol x)}{\tilde q(\boldsymbol z)}\right)^2d\boldsymbol z-1\right)
\\
&=\frac1M\left(\mathbb E_{\boldsymbol z\sim p_{\boldsymbol\theta}(\cdot\mid\boldsymbol x)}\!\left[\frac{p_{\boldsymbol\theta}(\boldsymbol z\mid\boldsymbol x)}{\tilde q(\boldsymbol z)}\right]-1\right)
.
\end{aligned}
$$
取 $\tilde q=p$ 就回到第一次尝试。取 $\tilde q=p_{\boldsymbol\theta}(\cdot\mid\boldsymbol x)$ 时，括号内为 $1-1=0$：此时 $w(\boldsymbol z)=p(\boldsymbol z)p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)/p_{\boldsymbol\theta}(\boldsymbol z\mid\boldsymbol x)=p_{\boldsymbol\theta}(\boldsymbol x)$ 对所有 $\boldsymbol z$ 成立，一个样本就给出精确值。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：最好的 proposal 是后验</div>

重要性抽样的相对方差由后验与 proposal 的密度比决定：proposal 等于后验时方差为零，越接近后验方差越小。但后验的分母正是我们要算的 $p_{\boldsymbol\theta}(\boldsymbol x)$——精确取后验等于绕回了原点。

</div>

好在不需要精确的后验。看[方差公式](#eq-importance-var)的最后一行：方差只取决于密度比 $p_{\boldsymbol\theta}(\boldsymbol z\mid\boldsymbol x)/\tilde q(\boldsymbol z)$ 在后验样本上的平均离 1 有多远。用一维 Gaussian 算出具体数值：设后验为 $\mathcal N(\mu_{\mathrm{post}},a^2)$，proposal 为 $\mathcal N(\mu_{\mathrm{post}}+\delta a,\,r^2a^2)$，即中心偏离 $\delta$ 个后验宽度、宽度是后验的 $r$ 倍。令 $u=(z-\mu_{\mathrm{post}})/a\sim\mathcal N(0,1)$，$\varphi$ 为标准正态密度：

<a id="eq-importance-gauss"></a>

$$
\begin{aligned}
\mathbb E_{z\sim p_{\boldsymbol\theta}(\cdot\mid x)}\!\left[\frac{p_{\boldsymbol\theta}(z\mid x)}{\tilde q(z)}\right]
&=\int\varphi(u)\,\frac{\varphi(u)}{\varphi\bigl((u-\delta)/r\bigr)/r}\,du
=\frac{r}{\sqrt{2\pi}}\int\exp\Bigl(-u^2+\frac{(u-\delta)^2}{2r^2}\Bigr)du\\
&=\frac{r}{\sqrt{2\pi}}\int\exp\Bigl(-\frac{2r^2-1}{2r^2}\Bigl(u+\frac{\delta}{2r^2-1}\Bigr)^2+\frac{\delta^2}{2r^2-1}\Bigr)du\\
&=\frac{r^2}{\sqrt{2r^2-1}}\exp\Bigl(\frac{\delta^2}{2r^2-1}\Bigr).
\end{aligned}
$$
$r\le1/\sqrt2$ 时积分发散。减去 1 就是[方差公式](#eq-importance-var)中的相对方差系数：

| 宽度比 $r$ | 中心偏离 $\delta=0$ | $\delta=0.5$ | $\delta=1$ | $\delta=2$ |
|---|---|---|---|---|
| 0.7 | $\infty$ | $\infty$ | $\infty$ | $\infty$ |
| 1 | 0 | 0.284 | 1.72 | 53.6 |
| 1.3 | 0.095 | 0.217 | 0.668 | 4.88 |
| 2 | 0.512 | 0.567 | 0.744 | 1.68 |

表中有两条规律。第一，proposal 宁宽勿窄：比后验窄到 $1/\sqrt2$ 以下时方差无穷大，因为后验尾部的点几乎抽不到，一旦抽到权重就极大。第二，中心比宽度更要紧：宽度恰好但中心偏 2 个后验宽度，系数就到 54；略宽一些（$r=2$）反而能容忍中心误差。prior 也可以代入这个公式：一维例子中 prior 的宽度约是后验的 $10.0$ 倍，中心偏离约 $39.8$ 个后验宽度，算出 $1.9\times10^4$，正是 §2.1 的数；附录实验中宽 $30\%$ 的 proposal（$r=1.3,\ \delta=0$）给出 $0.095$，样本数少了约 20 万倍。

所以目标是：对每张图像 $\boldsymbol x$，找一个中心接近其后验中心、宽度略大于后验的 $\tilde q$。难点在于后验随 $\boldsymbol x$ 变化：线性 Gaussian 例子里后验中心是 $\boldsymbol x/(1+s^2)$，换一张图就换一个位置，不存在一个对所有图像都好用的 proposal。下面两次尝试回答怎样为每张图找到它。

### 2.3. 第三次尝试：为每张图像单独拟合后验

<a id="sec-per-sample-posterior"></a>
直接的做法是给每个训练样本 $\boldsymbol x^{(i)}$ 配一组自己的 Gaussian 参数 $(\boldsymbol\mu_i,\boldsymbol\sigma_i)\in\mathbb R^m\times(0,\infty)^m$，对每张图单独优化，使 $\mathcal N(\boldsymbol\mu_i,\operatorname{diag}\boldsymbol\sigma_i^2)$ 逼近 $p_{\boldsymbol\theta}(\cdot\mid\boldsymbol x^{(i)})$；或者对每张图跑 MCMC 从后验抽样。经典的 EM 算法更进一步，要求每轮精确算出后验，这在神经网络 decoder 下本来就做不到。逐样本拟合有三个实际问题：

1. 需要存储的变分参数共 $2mN$ 个，随训练集大小线性增长；
2. 每更新一次 $\boldsymbol\theta$，所有后验都随之改变，每个 mini-batch 都要先跑一遍内层优化，才能做一步外层更新；
3. 遇到新图像（例如测试集）时，必须从头再优化一次，才能评估它的 likelihood。

### 2.4. encoder：用一个网络给出所有图像的 proposal

<a id="sec-amortized-encoder"></a>
§2.3 的三个问题有同一个根源：推断（为一张图找到后验）是按图像逐张付费的，每张图都要单独优化一次、单独存一份参数。再看线性 Gaussian 例子：后验 $\mathcal N\bigl(\boldsymbol x/(1+s^2),\,s^2/(1+s^2)\,\boldsymbol I_d\bigr)$ 的参数本身就是 $\boldsymbol x$ 的函数。逐张优化，等于对每个 $\boldsymbol x$ 把这个函数值重新算一遍；不如直接学这个函数：训练一个网络，输入图像，输出这张图的 proposal 参数。这个网络就是编码器（encoder）。

这种做法称为 amortized inference。amortize 的本意是"分期摊还"：逐张拟合时，每张图的推断成本（一次内层优化）都要当场付清；encoder 把成本集中付在训练阶段，学会"看图给出后验参数"之后，任何一张图（包括没见过的）的推断都只需一次前向传播，训练成本被摊到了所有图像上。

<div class="note-env note-env-definition">
<div class="note-env-title">定义：encoder 与近似后验</div>

<strong>定义。</strong> 设 encoder 参数集合为 $\Phi\subseteq\mathbb R^{n_\phi}$，选定 $\mathbb R^m$ 上一族正密度 $q:\mathbb R^m\times\Psi\to(0,\infty)$，其中 $\Psi$ 是该族的参数空间（对角 Gaussian 时 $\Psi=\mathbb R^m\times(0,\infty)^m$）。encoder 是映射

<a id="eq-encoder-def"></a>

$$
\boldsymbol\psi:\mathbb R^d\times\Phi\to\Psi,\qquad
q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x):=q\bigl(\boldsymbol z;\boldsymbol\psi(\boldsymbol x,\boldsymbol\phi)\bigr).
$$
称 $q_{\boldsymbol\phi}(\cdot\mid\boldsymbol x)$ 为 $\boldsymbol x$ 的近似后验。

</div>

[§4](#sec-vae-5) 取 $\boldsymbol\psi=(\boldsymbol\mu_{\boldsymbol\phi},\boldsymbol\sigma_{\boldsymbol\phi})$ 的具体形式。对照上面三个问题：参数量 $n_\phi$ 与 $N$ 无关；$\boldsymbol\theta$ 更新后不必重新求解后验，只需让 $\boldsymbol\phi$ 跟着一起训练；新图像只需一次前向传播。代价是 $q_{\boldsymbol\phi}(\cdot\mid\boldsymbol x)$ 被限制在所选分布族内，一般不等于真实后验；同一个网络还要兼顾所有图像，对单张图的拟合通常不如逐张优化，这部分差距称为 amortization gap。§3 会用一个 KL 散度精确量化这个差距。

还剩一步：把估计变成训练目标。最大似然要最大化的是 $\sum_i\log p_{\boldsymbol\theta}(\boldsymbol x^{(i)})$，所以训练需要的是 $\log p_{\boldsymbol\theta}(\boldsymbol x)$，而不是 $p_{\boldsymbol\theta}(\boldsymbol x)$ 本身。把 encoder 代入 [§2.2 的重要性抽样](#sec-importance-sampling)，proposal 取 $\tilde q=q_{\boldsymbol\phi}(\cdot\mid\boldsymbol x)$，权重与估计量写成

<a id="eq-encoder-importance"></a>

$$
w_{\boldsymbol\phi}(\boldsymbol z)=\frac{p(\boldsymbol z)\,p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)}{q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)},\qquad
\widehat p_{\boldsymbol\phi,K}(\boldsymbol x)=\frac1K\sum_{k=1}^Kw_{\boldsymbol\phi}(\boldsymbol z^{(k)}),\quad \boldsymbol z^{(k)}\overset{\mathrm{iid}}\sim q_{\boldsymbol\phi}(\cdot\mid\boldsymbol x).
$$
它是 $p_{\boldsymbol\theta}(\boldsymbol x)$ 的无偏估计，但取对数后期望偏低：

<a id="eq-log-estimator-jensen"></a>

$$
\begin{aligned}
\mathbb E_{\boldsymbol z^{(1)},\ldots,\boldsymbol z^{(K)}\overset{\mathrm{iid}}\sim q_{\boldsymbol\phi}(\cdot\mid\boldsymbol x)}\bigl[\log\widehat p_{\boldsymbol\phi,K}(\boldsymbol x)\bigr]
&\le\log\mathbb E_{\boldsymbol z^{(1)},\ldots,\boldsymbol z^{(K)}\overset{\mathrm{iid}}\sim q_{\boldsymbol\phi}(\cdot\mid\boldsymbol x)}\bigl[\widehat p_{\boldsymbol\phi,K}(\boldsymbol x)\bigr]
\qquad(\text{Jensen 不等式})\\
&=\log p_{\boldsymbol\theta}(\boldsymbol x).
\end{aligned}
$$
这个偏差不必修正，反而可以利用。左端对任意 $\boldsymbol\theta,\boldsymbol\phi$ 都是 $\log p_{\boldsymbol\theta}(\boldsymbol x)$ 的下界，并且只需从 $q_{\boldsymbol\phi}$ 抽样就能估计，因为 prior、decoder 与 encoder 的密度都能直接算。把它当作训练目标、同时对 $\boldsymbol\theta$ 和 $\boldsymbol\phi$ 求最大，只可能有两种效果：要么 $\log p_{\boldsymbol\theta}(\boldsymbol x)$ 本身上升，要么下界与它的差距缩小。§3 会证明，$K=1$ 时这个差距恰好是 $D_{\mathrm{KL}}\bigl(q_{\boldsymbol\phi}(\cdot\mid\boldsymbol x)\,\|\,p_{\boldsymbol\theta}(\cdot\mid\boldsymbol x)\bigr)$。缩小差距就是让 encoder 给出的 proposal 靠近真实后验，这正是 §2.2 要找的东西。$K=1$ 时左端就是 $\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\cdot\mid\boldsymbol x)}[\log w_{\boldsymbol\phi}(\boldsymbol z)]$，即下一节的 ELBO（$K>1$ 时下界随 $K$ 变紧，这是 [IWAE](https://arxiv.org/abs/1509.00519) 的目标）。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：不估计 p 再取对数，而是直接最大化它的下界</div>

$\log w_{\boldsymbol\phi}$ 的期望是 $\log p_{\boldsymbol\theta}(\boldsymbol x)$ 的下界，可以从 encoder 抽样估计。最大化这个下界，一方面抬高 likelihood，另一方面把 encoder 推向真实后验：§2.2 要求的好 proposal 由训练自动得到。

</div>

为了在记号上区分"从数据出发编码"与"从 prior 出发生成"这两套采样过程，我们把前者定义的联合分布记为编码联合分布 $q_{\boldsymbol\phi}:\mathbb R^d\times\mathbb R^m\to(0,\infty)$：

<a id="eq-vae-004"></a>

$$
\boldsymbol x\sim p_{\mathrm{data}}(\boldsymbol x),\qquad
\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x),\qquad
q_{\boldsymbol\phi}(\boldsymbol x,\boldsymbol z)=p_{\mathrm{data}}(\boldsymbol x)q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x).
$$
下表汇总本章用到的五个密度：

| 符号 | 它回答的问题 | 怎样得到 |
|---|---|---|
| $p(\boldsymbol z)$ | 生成前抽什么 latent | 人为指定，常取标准 Gaussian |
| $p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)$ | 解码图像离训练图像多远 | decoder 输出代入观测模型 |
| $p_{\boldsymbol\theta}(\boldsymbol x)$ | 模型给训练图像多少密度 | 对 latent 积分，算不动 |
| $p_{\boldsymbol\theta}(\boldsymbol z\mid\boldsymbol x)$ | 训练图像可能来自哪些 latent | Bayes 公式，算不动 |
| $q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)$ | encoder 给出的 proposal | encoder 输出代入分布族 |

<a id="fig-vae-original"></a>
<a id="fig-vae-graphical"></a>
<a id="fig-latent-chains"></a>

![(a) VAE：编码器 $q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)$ 把图像映到 latent，解码器 $p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)$ 从 latent 重建图像，生成时 latent 从 prior 抽取。(b) Markov HVAE（§5）：蓝色的编码链逐层推断 latent，橙色的生成链逐层解码。 [ref](https://arxiv.org/abs/2510.21890)](/notes-assets/diff_theory/figures/redraw/vae_hvae.png)

<a id="sec-vae-3"></a>

## 3. ELBO 的三个表达式，各自在解释什么

上一节已经说明了思路：用 encoder 给出的分布作 proposal，再对 log 用 Jensen 不等式。本节把它写成严格的推导，并从三个角度看这个下界：它怎样从 log likelihood 得到（式 1）、它离 log likelihood 差多少（式 2）、训练时怎样实际计算（式 3）。固定一张训练图像 $\boldsymbol x$：

<a id="eq-vae-008"></a>

$$
\begin{aligned}
\log p_{\boldsymbol\theta}(\boldsymbol x)
&=\log\int p_{\boldsymbol\theta}(\boldsymbol x,\boldsymbol z)\,d\boldsymbol z
\\
&=\log\int q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)
\frac{p_{\boldsymbol\theta}(\boldsymbol x,\boldsymbol z)}{q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}\,d\boldsymbol z
\\
&=\log\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}
\left[\frac{p_{\boldsymbol\theta}(\boldsymbol x,\boldsymbol z)}{q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}\right]
\\
&\ge\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}
\left[\log\frac{p_{\boldsymbol\theta}(\boldsymbol x,\boldsymbol z)}{q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}\right]=:\mathcal E(\boldsymbol x)
\qquad(\text{Jensen 不等式，}\log\text{ 凹}).
\end{aligned}
$$
右端 $\mathcal E(\boldsymbol x)$ 称为证据下界（Evidence Lower Bound，ELBO）。严格地，固定 $\boldsymbol x$ 后它是参数的函数 $\mathcal E(\boldsymbol x)=\mathcal E(\boldsymbol\theta,\boldsymbol\phi;\boldsymbol x)$，$\mathcal E(\cdot,\cdot;\boldsymbol x):\Theta\times\Phi\to\mathbb R$；不致混淆时省略参数。期望内部的联合密度与编码密度都能直接计算，只需从 encoder 抽 $\boldsymbol z$ 就能估计。

下界有多松？把 Jensen 不等式丢掉的部分精确算出来。

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：ELBO 的间隙</div>

<strong>定理。</strong> 对任意 $\boldsymbol x\in\mathbb R^d$、$\boldsymbol\theta\in\Theta$、$\boldsymbol\phi\in\Phi$，

<a id="eq-vae-010"></a>

$$
\mathcal E(\boldsymbol x)=\log p_{\boldsymbol\theta}(\boldsymbol x)-D_{\mathrm{KL}}(q_{\boldsymbol\phi}(\cdot\mid\boldsymbol x)\|p_{\boldsymbol\theta}(\cdot\mid\boldsymbol x))\le\log p_{\boldsymbol\theta}(\boldsymbol x),
$$
等号成立当且仅当 $q_{\boldsymbol\phi}(\cdot\mid\boldsymbol x)=p_{\boldsymbol\theta}(\cdot\mid\boldsymbol x)$。

</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 将近似后验与真实后验代入 KL 散度：

<a id="eq-vae-009"></a>

$$
\begin{aligned}
D_{\mathrm{KL}}(q_{\boldsymbol\phi}(\cdot\mid\boldsymbol x)
\|p_{\boldsymbol\theta}(\cdot\mid\boldsymbol x))
&=\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}\bigl[\log q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)
-\log p_{\boldsymbol\theta}(\boldsymbol z\mid\boldsymbol x)\bigr]
\\
&=\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}\bigl[\log q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)
-\log p_{\boldsymbol\theta}(\boldsymbol x,\boldsymbol z)
+\log p_{\boldsymbol\theta}(\boldsymbol x)\bigr]
\\
&=\log p_{\boldsymbol\theta}(\boldsymbol x)
-\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}\left[\log\frac{p_{\boldsymbol\theta}(\boldsymbol x,\boldsymbol z)}{q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}\right]
\\
&=\log p_{\boldsymbol\theta}(\boldsymbol x)-\mathcal E(\boldsymbol x).
\end{aligned}
$$
移项即得等式。KL 散度非负，且仅在两个分布相同时为零（[附录](/notes/diffusion-theory/appendix-notation/#sec-vae-0)），所以不等式成立，等号条件如上。

</div>

由此可以分开看两组参数的作用：固定 $\boldsymbol\theta$ 时 $\log p_{\boldsymbol\theta}(\boldsymbol x)$ 不变，最大化 ELBO 就是让 $q_{\boldsymbol\phi}$ 逼近后验，这正是 §2.2 需要的"接近后验的 proposal"；同时更新 $\boldsymbol\theta$ 时，ELBO 在提高 likelihood 与保持后验易于近似之间折中。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：ELBO 的间隙是后验 KL</div>

ELBO 比 log likelihood 小的部分，恰好是 encoder 给出的分布与真实后验之间的 KL；encoder 越接近后验，下界越紧。

</div>

第二种形式里仍有算不动的后验，不能直接用于训练。实际计算时把联合密度按生成方向拆开：

<a id="eq-vae-011"></a>

$$
\begin{aligned}
\mathcal E(\boldsymbol x)
&=\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}
\bigl[\log p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)
+\log p(\boldsymbol z)-\log q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)\bigr]
\\
&=\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}\log p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)
-\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}\log\frac{q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}{p(\boldsymbol z)}
\\
&=\underbrace{\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}\log p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)}_{\text{reconstruction}}
-\underbrace{D_{\mathrm{KL}}(q_{\boldsymbol\phi}(\cdot\mid\boldsymbol x)\|p(\cdot))}_{\text{prior matching}}
.
\end{aligned}
$$
第一项是重建项：从 encoder 抽的 latent 解码后，要能给 $\boldsymbol x$ 较高的 log density。第二项是 prior 匹配项。它为什么必要？训练时 latent 来自 encoder，生成时 latent 改从 prior 抽。如果只优化重建项，encoder 可以把每张图编码到 latent 空间中任意遥远、互不重叠的小区域，decoder 只在这些区域被训练过；生成时从 prior 抽到的 latent 大多落在这些区域之外，decoder 的输出没有意义。prior 匹配项把编码分布拉向 prior，保证训练时访问的 latent 与生成时访问的 latent 是同一片区域。

把第二项写回同一个期望内，就得到单次采样即可估计的形式：

<a id="eq-vae-012"></a>

$$
\mathcal E(\boldsymbol x)=\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}\left[\log p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)-\log\frac{q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}{p(\boldsymbol z)}\right].
$$
下一节选定 Gaussian 分布族，把[第三种形式](#eq-vae-011)的两项都算成显式代数式，得到 VAE 的 loss 与梯度。

<a id="sec-vae-5"></a>
## 4. VAE 怎样用直接解码的图像计算 loss

要让 ELBO 真正可训练，还差两件事：prior 匹配项最好有闭式解，重建项中对 $q_{\boldsymbol\phi}$ 的期望要能对 $\boldsymbol\phi$ 求导。标准 VAE 用 Gaussian 同时做到这两点：prior 取 $p(\boldsymbol z)=\mathcal N(\boldsymbol z;\boldsymbol 0,\boldsymbol I_m)$；encoder 取[一般定义](#eq-encoder-def)中的对角 Gaussian 族，即 $\boldsymbol\psi=(\boldsymbol\mu_{\boldsymbol\phi},\boldsymbol\sigma_{\boldsymbol\phi})$，其中
$$
\boldsymbol\mu_{\boldsymbol\phi}:\mathbb R^d\to\mathbb R^m,\qquad
\boldsymbol\sigma_{\boldsymbol\phi}:\mathbb R^d\to(0,\infty)^m .
$$
（实现中网络常输出实数 $\log\boldsymbol\sigma_{\boldsymbol\phi}^2(\boldsymbol x)$，再取指数和平方根，以保证标准差为正。）抽样时，先抽与参数无关的标准正态噪声，再做仿射变换，这称为重参数化（reparameterization）：

<a id="eq-vae-019"></a>

$$
\begin{aligned}
p(\boldsymbol z)&=\mathcal N(\boldsymbol z;\boldsymbol0,\boldsymbol I_m),
& q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)&=\mathcal N(\boldsymbol z;\boldsymbol\mu_{\boldsymbol\phi}(\boldsymbol x),\operatorname{diag}(\boldsymbol\sigma_{\boldsymbol\phi}^2(\boldsymbol x))),\\
\boldsymbol e^{(\ell)}&\sim\mathcal N(\boldsymbol0,\boldsymbol I_m),
& \boldsymbol z^{(\ell)}&=\boldsymbol\mu_{\boldsymbol\phi}(\boldsymbol x)+\boldsymbol\sigma_{\boldsymbol\phi}(\boldsymbol x)\odot\boldsymbol e^{(\ell)}.
\end{aligned}
$$
其中 $\odot$ 表示逐坐标相乘。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：重参数化让梯度穿过抽样</div>

重参数化把随机性全部放进与参数无关的 $\boldsymbol e^{(\ell)}$：固定 $\boldsymbol e^{(\ell)}$ 后，$\boldsymbol z^{(\ell)}$ 是 $\boldsymbol\mu_{\boldsymbol\phi}(\boldsymbol x)$ 与 $\boldsymbol\sigma_{\boldsymbol\phi}(\boldsymbol x)$ 的可微函数，梯度可以穿过抽样传回 encoder。

</div>

<a id="fig-vae-reparam"></a>

![重参数化的计算图：噪声 $\boldsymbol e$ 是与参数无关的输入，latent 由 $\boldsymbol\mu_{\boldsymbol\phi}(\boldsymbol x)$ 与 $\boldsymbol\sigma_{\boldsymbol\phi}(\boldsymbol x)$ 确定性地算出，loss 的梯度沿红色虚线经过它们传回 encoder。](/notes-assets/diff_theory/figures/redraw/vae_reparam.png)

<strong>prior 匹配项的闭式解。</strong> 记 $K_{\boldsymbol\phi}(\boldsymbol x):=D_{\mathrm{KL}}(q_{\boldsymbol\phi}(\cdot\mid\boldsymbol x)\|p(\cdot))$，并把坐标简写为 $\mu_j:=\mu_{\boldsymbol\phi,j}(\boldsymbol x)$、$\sigma_j:=\sigma_{\boldsymbol\phi,j}(\boldsymbol x)$，$j=1,\ldots,m$。encoder 与 prior 都是对角 Gaussian，它们之间的 KL 有闭式。

<a id="eq-gauss-kl"></a>

<div class="note-env note-env-theorem">
<div class="note-env-title">定理：对角 Gaussian 之间的 KL</div>

<strong>定理。</strong> 两个对角 Gaussian 之间的 KL 逐坐标相加，每个坐标只依赖两边的均值与方差。设 $q(\boldsymbol z)=\prod_{j=1}^m\mathcal N(z_j;\mu_j,\sigma_j^2)$、$p(\boldsymbol z)=\prod_{j=1}^m\mathcal N(z_j;\bar\mu_j,\bar\sigma_j^2)$，$\sigma_j,\bar\sigma_j>0$，则


$$
D_{\mathrm{KL}}(q\|p)
=\frac12\sum_{j=1}^m\left[\frac{\sigma_j^2}{\bar\sigma_j^2}+\frac{(\mu_j-\bar\mu_j)^2}{\bar\sigma_j^2}-1-\log\frac{\sigma_j^2}{\bar\sigma_j^2}\right].
$$
</div>

<div class="note-env note-env-proof">
<div class="note-env-title">证明</div>

<strong>证明。</strong> 先把两个 Gaussian 的解析式代入，再取对数：

<a id="eq-vae-gaussian-densities"></a>

$$
\begin{aligned}
q(\boldsymbol z)&=\prod_{j=1}^m\frac1{\sqrt{2\pi}\,\sigma_j}\exp\!\Bigl(-\frac{(z_j-\mu_j)^2}{2\sigma_j^2}\Bigr),\qquad
p(\boldsymbol z)=\prod_{j=1}^m\frac1{\sqrt{2\pi}\,\bar\sigma_j}\exp\!\Bigl(-\frac{(z_j-\bar\mu_j)^2}{2\bar\sigma_j^2}\Bigr),\\
\log q(\boldsymbol z)&=\sum_{j=1}^m\Bigl[-\tfrac12\log(2\pi)-\log\sigma_j-\frac{(z_j-\mu_j)^2}{2\sigma_j^2}\Bigr],\\
\log p(\boldsymbol z)&=\sum_{j=1}^m\Bigl[-\tfrac12\log(2\pi)-\log\bar\sigma_j-\frac{(z_j-\bar\mu_j)^2}{2\bar\sigma_j^2}\Bigr],\\
\log\frac{q(\boldsymbol z)}{p(\boldsymbol z)}&=\frac12\sum_{j=1}^m\Bigl[-\log\frac{\sigma_j^2}{\bar\sigma_j^2}-\frac{(z_j-\mu_j)^2}{\sigma_j^2}+\frac{(z_j-\bar\mu_j)^2}{\bar\sigma_j^2}\Bigr].
\end{aligned}
$$
对 $\boldsymbol z\sim q$ 取期望时，第 $j$ 项只依赖 $z_j$，所以只需它的边缘分布 $z_j\sim\mathcal N(\mu_j,\sigma_j^2)$，即 $z_j=\mu_j+\sigma_je_j$、$e_j\sim\mathcal N(0,1)$。两个二阶矩为

<a id="eq-vae-020"></a>

$$
\begin{gathered}
\mathbb E_{z_j\sim\mathcal N(\mu_j,\sigma_j^2)}[(z_j-\mu_j)^2]=\sigma_j^2,\\
\mathbb E_{z_j\sim\mathcal N(\mu_j,\sigma_j^2)}[(z_j-\bar\mu_j)^2]
=\mathbb E_{e_j\sim\mathcal N(0,1)}[(\sigma_je_j+\mu_j-\bar\mu_j)^2]
=\sigma_j^2+(\mu_j-\bar\mu_j)^2 .
\end{gathered}
$$
代回对数密度比的期望 $D_{\mathrm{KL}}(q\|p)=\mathbb E_{\boldsymbol z\sim q(\boldsymbol z)}\log\frac{q(\boldsymbol z)}{p(\boldsymbol z)}$，即得定理。

</div>

VAE 的 prior 是 $p(\boldsymbol z)=\mathcal N(\boldsymbol0,\boldsymbol I_m)$，代入 $\bar\mu_j=0$、$\bar\sigma_j=1$：

<a id="eq-vae-021"></a>

$$
K_{\boldsymbol\phi}(\boldsymbol x)
=\frac12\sum_{j=1}^m\left[\sigma_j^2+\mu_j^2-1-\log\sigma_j^2\right].
$$
每一项在 $\mu_j=0,\ \sigma_j=1$ 时为零，其余情况为正（$t-1-\log t\ge0$，等号仅在 $t=1$）。

<strong>重建项。</strong> 把[观测模型](#eq-vae-070)取负对数：

<a id="eq-vae-022"></a>

<a id="eq-vae-023"></a>

$$
\begin{aligned}
-\log p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)
&=-\log\left[(2\pi\sigma_{\mathrm{dec}}^2)^{-d/2}\exp\!\Bigl(-\frac{\|\boldsymbol x-\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)\|^2}{2\sigma_{\mathrm{dec}}^2}\Bigr)\right]
=\underbrace{\frac d2\log(2\pi\sigma_{\mathrm{dec}}^2)}_{\text{与参数无关}}+\underbrace{\boxed{\ell_{\mathrm{rec}}(\boldsymbol x,\boldsymbol z)}}_{\text{重建误差}},\\
\ell_{\mathrm{rec}}(\boldsymbol x,\boldsymbol z)
&:=\frac{\|\boldsymbol x-\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)\|^2}{2\sigma_{\mathrm{dec}}^2}
=\frac1{2\sigma_{\mathrm{dec}}^2}\sum_{k=1}^d(x_k-f_{\boldsymbol\theta,k}(\boldsymbol z))^2.
\end{aligned}
$$
<strong>总 loss。</strong> 把两项代回[第三种形式](#eq-vae-011)，并对数据取平均，得到要最小化的负 ELBO：

<a id="sec-vae-5-loss-vs-elbo"></a>
<a id="eq-vae-072"></a>

$$
\begin{aligned}
-\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}(\boldsymbol x)}\mathcal E(\boldsymbol x)
&=\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}(\boldsymbol x)}\!\left[
\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}[-\log p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)]
+K_{\boldsymbol\phi}(\boldsymbol x)\right]
\qquad(\text{ELBO 第三种形式})\\
&=\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}(\boldsymbol x)}\!\left[
\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}\ell_{\mathrm{rec}}(\boldsymbol x,\boldsymbol z)+K_{\boldsymbol\phi}(\boldsymbol x)\right]
+\frac d2\log(2\pi\sigma_{\mathrm{dec}}^2)
.
\end{aligned}
$$
去掉常数，并在 KL 项前加权重 $\beta\ge0$，得到训练目标 $\mathcal L_\beta:\Theta\times\Phi\to[0,\infty)$：

<a id="eq-vae-071"></a>

$$
\mathcal L_\beta(\boldsymbol\theta,\boldsymbol\phi)=\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}(\boldsymbol x)}\!\left[
\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}\ell_{\mathrm{rec}}(\boldsymbol x,\boldsymbol z)+\beta K_{\boldsymbol\phi}(\boldsymbol x)\right].
$$
$\beta=1$ 时最小化 $\mathcal L_1$ 与最大化 ELBO 只差常数。<span style="color: #B52B2B;">$\sigma_{\mathrm{dec}}$ 越小，系数 $1/(2\sigma_{\mathrm{dec}}^2)$ 越大，重建误差相对于 KL 的权重越高；把像素误差从求和改成取平均、或改变 $\beta$，本质上都是在调同一个比例。</span>

对含 $B$ 个样本的 mini-batch，每个样本独立抽 $L$ 份噪声得到 $\boldsymbol z^{(i,\ell)}=\boldsymbol\mu_{\boldsymbol\phi}(\boldsymbol x^{(i)})+\boldsymbol\sigma_{\boldsymbol\phi}(\boldsymbol x^{(i)})\odot\boldsymbol e^{(i,\ell)}$，经验损失为

<a id="eq-vae-024"></a>

$$
\widehat{\mathcal L}
=\frac1B\sum_{i=1}^B
\left[
\frac1L\sum_{\ell=1}^L
\frac{\|\boldsymbol x^{(i)}-\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z^{(i,\ell)})\|^2}{2\sigma_{\mathrm{dec}}^2}
+K_{\boldsymbol\phi}(\boldsymbol x^{(i)})
\right].
$$
注意 $L$ 次重建误差要先取平均，再与闭式的 $K_{\boldsymbol\phi}$ 相加，否则两项的比例会随 $L$ 改变。

<strong>梯度。</strong> 固定一个样本 $\boldsymbol x$ 与一份噪声 $\boldsymbol e$。记 decoder 对 latent 和对参数的 Jacobian 为 $\boldsymbol J_{\boldsymbol z}\boldsymbol f_{\boldsymbol\theta}\in\mathbb R^{d\times m}$、$\boldsymbol J_{\boldsymbol\theta}\boldsymbol f_{\boldsymbol\theta}\in\mathbb R^{d\times n_\theta}$，重参数化输出对 encoder 参数的 Jacobian 为 $\boldsymbol J_{\boldsymbol\phi}\boldsymbol z\in\mathbb R^{m\times n_\phi}$。由链式法则：

<a id="eq-vae-025"></a>

$$
\begin{aligned}
\nabla_{\boldsymbol f}\ell_{\mathrm{rec}}&=\frac{\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)-\boldsymbol x}{\sigma_{\mathrm{dec}}^2}
\\
\nabla_{\boldsymbol\theta}\ell_{\mathrm{rec}}&=(\boldsymbol J_{\boldsymbol\theta}\boldsymbol f_{\boldsymbol\theta})^\top\nabla_{\boldsymbol f}\ell_{\mathrm{rec}},\qquad
\nabla_{\boldsymbol z}\ell_{\mathrm{rec}}=(\boldsymbol J_{\boldsymbol z}\boldsymbol f_{\boldsymbol\theta})^\top\nabla_{\boldsymbol f}\ell_{\mathrm{rec}}
\\
\nabla_{\boldsymbol\phi}\ell_{\mathrm{rec}}&=(\boldsymbol J_{\boldsymbol\phi}\boldsymbol z)^\top\nabla_{\boldsymbol z}\ell_{\mathrm{rec}},\qquad
\frac{\partial\ell_{\mathrm{rec}}}{\partial\mu_j}=\frac{\partial\ell_{\mathrm{rec}}}{\partial z_j},\quad
\frac{\partial\ell_{\mathrm{rec}}}{\partial\sigma_j}=e_j\frac{\partial\ell_{\mathrm{rec}}}{\partial z_j},\\
\frac{\partial K_{\boldsymbol\phi}}{\partial\mu_j}&=\mu_j,\qquad
\frac{\partial K_{\boldsymbol\phi}}{\partial\sigma_j}=\frac12\Bigl(2\sigma_j-\frac{2}{\sigma_j}\Bigr)=\sigma_j-\frac1{\sigma_j}
.
\end{aligned}
$$
最后一行显示 KL 项把 $\mu_j$ 拉向 $0$、把 $\sigma_j$ 拉向 $1$；重建项的梯度 $\partial\ell_{\mathrm{rec}}/\partial z_j$ 则要求不同输入保持可区分的编码。训练完成后，生成时抽 $\boldsymbol z\sim\mathcal N(\boldsymbol0,\boldsymbol I_m)$ 并输出 $\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)$；重建给定图像时常直接用编码均值：

<a id="eq-vae-026"></a>

$$
\boldsymbol z_{\mathrm{mean}}=\boldsymbol\mu_{\boldsymbol\phi}(\boldsymbol x),\qquad
\hat{\boldsymbol x}=\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z_{\mathrm{mean}}).
$$
decoder 非线性时 $\boldsymbol f_{\boldsymbol\theta}(\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}[\boldsymbol z])\ne\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}[\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)]$，所以这是均值 latent 的解码，而不是多次采样解码的平均。

<a id="code-vae"></a>
完整的训练与采样代码见[附录 B 的 VAE 实现](/notes/diffusion-theory/appendix-code/#code-vae)。该实现使用二维三 mode 数据（$d=2,m=2$），运行 `python experiments/torch_vae.py` 会检验 Gaussian 负对数似然与 MSE 的常数差、不同写法的参数梯度一致性以及重参数化梯度的有限差分精度，并执行 300 步训练。

<a id="sec-hvae"></a>

## 5. 从一个 latent 到多层 latent：HVAE 在扩展什么

单层 VAE 要求 decoder 一步把 latent 变成图像，§11 会看到这一步正是 VAE 生成模糊的来源。一个自然的推广是把生成拆成多步：先从顶层 prior 抽 $\boldsymbol z_L$，再以它为条件生成 $\boldsymbol z_{L-1}$，依次往下，直到生成图像。每一步只需建模相邻两层之间的条件分布。这就是层次化 VAE（Hierarchical VAE，HVAE）。本节沿用 [Understanding Diffusion Models](https://arxiv.org/abs/2208.11970v1) 中 Markov HVAE 的设定（原文式 (23)–(29)），依次写出生成链、推断链与 ELBO，再把 ELBO 重新组合成逐层的形式——这个组合正是第 5 章推导 DDPM 训练目标的起点。

<strong>生成链。</strong> 设共有 $L\ge1$ 层 latent，第 $\ell$ 层为 $\boldsymbol z_\ell\in\mathbb R^{d_\ell}$，各层维数可以不同；为了统一记号，把图像记为第 $0$ 层：$\boldsymbol z_0:=\boldsymbol x$，$d_0=d$。生成方向需要两类密度：顶层 prior $p:\mathbb R^{d_L}\to(0,\infty)$，以及第 $\ell$ 层到第 $\ell-1$ 层的条件密度
$$
p_{\boldsymbol\theta,\ell}(\cdot\mid\cdot):\mathbb R^{d_{\ell-1}}\times\mathbb R^{d_\ell}\to(0,\infty),\qquad \ell=1,\ldots,L .
$$
记 $\boldsymbol z_{1:L}:=(\boldsymbol z_1,\ldots,\boldsymbol z_L)$。Markov 假设是：给定 $\boldsymbol z_\ell$ 后，$\boldsymbol z_{\ell-1}$ 与更高层 $\boldsymbol z_{\ell+1:L}$ 条件独立。由乘法公式与这个假设：

<a id="eq-hvae-generative-chain"></a>

$$
\begin{gathered}
\boldsymbol z_L\sim p(\boldsymbol z_L),\qquad
\boldsymbol z_{\ell-1}\sim p_{\boldsymbol\theta,\ell}(\boldsymbol z_{\ell-1}\mid\boldsymbol z_\ell),
\quad \ell=L,\ldots,1,\\
\begin{aligned}
p_{\boldsymbol\theta}(\boldsymbol x,\boldsymbol z_{1:L})
&=p(\boldsymbol z_L)\,p_{\boldsymbol\theta}(\boldsymbol z_{L-1}\mid\boldsymbol z_L)\,p_{\boldsymbol\theta}(\boldsymbol z_{L-2}\mid\boldsymbol z_{L-1},\boldsymbol z_L)\cdots p_{\boldsymbol\theta}(\boldsymbol z_0\mid\boldsymbol z_{1:L})\\
&=p(\boldsymbol z_L)\prod_{\ell=1}^{L}p_{\boldsymbol\theta,\ell}(\boldsymbol z_{\ell-1}\mid\boldsymbol z_\ell)\qquad(\text{Markov 假设：只依赖相邻上一层}).
\end{aligned}
\end{gathered}
$$
$L=1$ 时就是单层 VAE。中间层 $p_{\boldsymbol\theta,\ell}$（$\ell\ge2$）通常取条件 Gaussian，由网络输出均值与方差；最底层 $p_{\boldsymbol\theta,1}(\boldsymbol x\mid\boldsymbol z_1)$ 沿用[固定小方差 Gaussian 观测模型](#eq-vae-070)。边缘似然现在要对全部 $L$ 层积分：

<a id="eq-hvae-marginal"></a>

$$
p_{\boldsymbol\theta}(\boldsymbol x)=\int p_{\boldsymbol\theta}(\boldsymbol x,\boldsymbol z_{1:L})\,d\boldsymbol z_{1:L},\qquad d\boldsymbol z_{1:L}:=d\boldsymbol z_1\cdots d\boldsymbol z_L.
$$
§2 的困难在这里只会更严重：积分维数变成 $d_1+\cdots+d_L$。

<strong>推断链。</strong> 同样的办法：用 encoder 给出整组 latent 的 proposal。分层 encoder 从图像出发逐层往深处抽样，第 $\ell$ 层的条件密度为
$$
q_{\boldsymbol\phi,\ell}(\cdot\mid\cdot):\mathbb R^{d_\ell}\times\mathbb R^{d_{\ell-1}}\to(0,\infty),\qquad \boldsymbol\phi\in\Phi\subseteq\mathbb R^{n_\phi},
$$
它以第 $\ell-1$ 层样本为输入，输出第 $\ell$ 层的分布参数。仍假设 Markov 结构（给定 $\boldsymbol z_{\ell-1}$ 后 $\boldsymbol z_\ell$ 与更低层条件独立），整组 latent 的近似后验为

<a id="eq-hvae-inference-chain"></a>

$$
\begin{aligned}
q_{\boldsymbol\phi}(\boldsymbol z_{1:L}\mid\boldsymbol x)
&=q_{\boldsymbol\phi}(\boldsymbol z_1\mid\boldsymbol z_0)\,q_{\boldsymbol\phi}(\boldsymbol z_2\mid\boldsymbol z_{0:1})\cdots q_{\boldsymbol\phi}(\boldsymbol z_L\mid\boldsymbol z_{0:L-1})
\\
&=\prod_{\ell=1}^{L}
q_{\boldsymbol\phi,\ell}(\boldsymbol z_\ell\mid\boldsymbol z_{\ell-1}).
\end{aligned}
$$
编码链与生成链的结构见[图](#fig-latent-chains)(b)：蓝色箭头是编码器 $q_{\boldsymbol\phi}$，橙色箭头是解码器 $p_{\boldsymbol\theta}$。

<strong>ELBO。</strong> 推导与[单层情形](#eq-vae-008)逐行相同，只是积分变量换成整组 latent：

<a id="eq-hvae-elbo"></a>

$$
\begin{aligned}
\log p_{\boldsymbol\theta}(\boldsymbol x)
&=\log\int p_{\boldsymbol\theta}(\boldsymbol x,\boldsymbol z_{1:L})\,d\boldsymbol z_{1:L}
\\
&=\log\int q_{\boldsymbol\phi}(\boldsymbol z_{1:L}\mid\boldsymbol x)
\frac{p_{\boldsymbol\theta}(\boldsymbol x,\boldsymbol z_{1:L})}
{q_{\boldsymbol\phi}(\boldsymbol z_{1:L}\mid\boldsymbol x)}\,d\boldsymbol z_{1:L}
\\
&=\log\mathbb E_{\boldsymbol z_{1:L}\sim q_{\boldsymbol\phi}(\boldsymbol z_{1:L}\mid\boldsymbol x)}
\left[\frac{p_{\boldsymbol\theta}(\boldsymbol x,\boldsymbol z_{1:L})}
{q_{\boldsymbol\phi}(\boldsymbol z_{1:L}\mid\boldsymbol x)}\right]
\\
&\ge \mathbb E_{\boldsymbol z_{1:L}\sim q_{\boldsymbol\phi}(\boldsymbol z_{1:L}\mid\boldsymbol x)}
\left[\log\frac{p_{\boldsymbol\theta}(\boldsymbol x,\boldsymbol z_{1:L})}{q_{\boldsymbol\phi}(\boldsymbol z_{1:L}\mid\boldsymbol x)}\right]
=: \mathcal E_{\mathrm H}(\boldsymbol\theta,\boldsymbol\phi;\boldsymbol x)
\qquad(\text{Jensen 不等式}).
\end{aligned}
$$
<div class="note-env note-env-objective">
<div class="note-env-title">目标：HVAE 的 ELBO</div>

与单层 VAE 一样，用下界代替算不动的 likelihood：最大化 $\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}\mathcal E_{\mathrm H}(\boldsymbol\theta,\boldsymbol\phi;\boldsymbol x)$，其中 $\mathcal E_{\mathrm H}$ 由[上式](#eq-hvae-elbo)定义，生成链与推断链的参数一起训练。

<strong>难点。</strong> $\mathcal E_{\mathrm H}$ 是整组 $L$ 层 latent 上的期望，按联合分布抽样估计时看不出每一层该学什么，各层的梯度信号也混在一起。下面把它重组为逐层的重建、prior 匹配与相邻层一致性三类项；每一层的抽样再像单层 VAE 一样重参数化（见两层的例子）。

</div>

把两条链的乘积代入，对数化为逐层求和：

<a id="eq-hvae-elbo-expanded"></a>

$$
\begin{aligned}
\mathcal E_{\mathrm H}(\boldsymbol\theta,\boldsymbol\phi;\boldsymbol x)
&=\mathbb E_{\boldsymbol z_{1:L}\sim q_{\boldsymbol\phi}(\boldsymbol z_{1:L}\mid\boldsymbol x)}
\log\frac{p(\boldsymbol z_L)\prod_{\ell=1}^L p_{\boldsymbol\theta,\ell}(\boldsymbol z_{\ell-1}\mid\boldsymbol z_\ell)}
{\prod_{\ell=1}^L q_{\boldsymbol\phi,\ell}(\boldsymbol z_\ell\mid\boldsymbol z_{\ell-1})}\\
&=\mathbb E_{\boldsymbol z_{1:L}\sim q_{\boldsymbol\phi}(\boldsymbol z_{1:L}\mid\boldsymbol x)}
\Bigg[\log p(\boldsymbol z_L)+\sum_{\ell=1}^L\log p_{\boldsymbol\theta,\ell}(\boldsymbol z_{\ell-1}\mid\boldsymbol z_\ell)-\sum_{\ell=1}^L\log q_{\boldsymbol\phi,\ell}(\boldsymbol z_\ell\mid\boldsymbol z_{\ell-1})\Bigg].
\end{aligned}
$$
<strong>逐层重组。</strong> 上式把所有生成项和所有编码项分成两堆。更有用的看法是让每一层 latent 的"生成密度"和"编码密度"配对：$\boldsymbol z_\ell$（$1\le\ell\le L-1$）在生成链中由上一层 $\boldsymbol z_{\ell+1}$ 产生，在推断链中由下一层 $\boldsymbol z_{\ell-1}$ 产生；$\boldsymbol z_L$ 在生成链中来自 prior。把括号内的和式按这个思路重排：

<a id="eq-hvae-regroup"></a>

$$
\begin{aligned}
&\log p(\boldsymbol z_L)
+\sum_{\ell=1}^L\log p_{\boldsymbol\theta,\ell}(\boldsymbol z_{\ell-1}\mid\boldsymbol z_\ell)
-\sum_{\ell=1}^L\log q_{\boldsymbol\phi,\ell}(\boldsymbol z_\ell\mid\boldsymbol z_{\ell-1})\\
&=\log p_{\boldsymbol\theta,1}(\boldsymbol x\mid\boldsymbol z_1)
+\sum_{\ell=2}^{L}\log p_{\boldsymbol\theta,\ell}(\boldsymbol z_{\ell-1}\mid\boldsymbol z_\ell)
+\log p(\boldsymbol z_L)
-\log q_{\boldsymbol\phi,L}(\boldsymbol z_L\mid\boldsymbol z_{L-1}) \\
&\quad-\sum_{\ell=1}^{L-1}\log q_{\boldsymbol\phi,\ell}(\boldsymbol z_\ell\mid\boldsymbol z_{\ell-1})
\qquad(\text{拆出生成和 }\ell=1\text{ 项、编码和 }\ell=L\text{ 项})\\
&=\log p_{\boldsymbol\theta,1}(\boldsymbol x\mid\boldsymbol z_1)
+\log\frac{p(\boldsymbol z_L)}{q_{\boldsymbol\phi,L}(\boldsymbol z_L\mid\boldsymbol z_{L-1})}
+\sum_{\ell=1}^{L-1}\log\frac{p_{\boldsymbol\theta,\ell+1}(\boldsymbol z_\ell\mid\boldsymbol z_{\ell+1})}{q_{\boldsymbol\phi,\ell}(\boldsymbol z_\ell\mid\boldsymbol z_{\ell-1})} \\
&\qquad(\text{生成和换下标 }\ell\to\ell+1,\text{ 与编码和逐项配对}).
\end{aligned}
$$
再对 $q_{\boldsymbol\phi}(\boldsymbol z_{1:L}\mid\boldsymbol x)$ 取期望。每一项只依赖两三层 latent，对其余各层积分后只剩这几层的边缘分布；记推断链下第 $\ell$ 层的边缘为 $q_{\boldsymbol\phi}(\boldsymbol z_\ell\mid\boldsymbol x)$，由 Markov 结构有 $q_{\boldsymbol\phi}(\boldsymbol z_{L-1},\boldsymbol z_L\mid\boldsymbol x)=q_{\boldsymbol\phi}(\boldsymbol z_{L-1}\mid\boldsymbol x)\,q_{\boldsymbol\phi,L}(\boldsymbol z_L\mid\boldsymbol z_{L-1})$。于是

<a id="eq-hvae-layerwise"></a>

$$
\begin{aligned}
\mathcal E_{\mathrm H}(\boldsymbol\theta,\boldsymbol\phi;\boldsymbol x)
&=\underbrace{\mathbb E_{\boldsymbol z_1\sim q_{\boldsymbol\phi}(\boldsymbol z_1\mid\boldsymbol x)}\log p_{\boldsymbol\theta,1}(\boldsymbol x\mid\boldsymbol z_1)}_{\text{重建}}
+\mathbb E_{\boldsymbol z_{L-1}\sim q_{\boldsymbol\phi}(\boldsymbol z_{L-1}\mid\boldsymbol x)}\mathbb E_{\boldsymbol z_L\sim q_{\boldsymbol\phi,L}(\boldsymbol z_L\mid\boldsymbol z_{L-1})}\log\frac{p(\boldsymbol z_L)}{q_{\boldsymbol\phi,L}(\boldsymbol z_L\mid\boldsymbol z_{L-1})}\\
&\qquad+\sum_{\ell=1}^{L-1}\mathbb E_{(\boldsymbol z_{\ell-1},\boldsymbol z_\ell,\boldsymbol z_{\ell+1})\sim q_{\boldsymbol\phi}(\boldsymbol z_{\ell-1},\boldsymbol z_\ell,\boldsymbol z_{\ell+1}\mid\boldsymbol x)}\log\frac{p_{\boldsymbol\theta,\ell+1}(\boldsymbol z_\ell\mid\boldsymbol z_{\ell+1})}{q_{\boldsymbol\phi,\ell}(\boldsymbol z_\ell\mid\boldsymbol z_{\ell-1})}
\qquad(\text{边缘化无关的层})\\
&=\underbrace{\mathbb E_{\boldsymbol z_1\sim q_{\boldsymbol\phi}(\boldsymbol z_1\mid\boldsymbol x)}\log p_{\boldsymbol\theta,1}(\boldsymbol x\mid\boldsymbol z_1)}_{\text{重建}}
-\underbrace{\mathbb E_{\boldsymbol z_{L-1}\sim q_{\boldsymbol\phi}(\boldsymbol z_{L-1}\mid\boldsymbol x)}D_{\mathrm{KL}}\bigl(q_{\boldsymbol\phi,L}(\cdot\mid\boldsymbol z_{L-1})\|p\bigr)}_{\text{prior 匹配}}\\
&\qquad+\sum_{\ell=1}^{L-1}\underbrace{\mathbb E_{(\boldsymbol z_{\ell-1},\boldsymbol z_\ell,\boldsymbol z_{\ell+1})\sim q_{\boldsymbol\phi}(\boldsymbol z_{\ell-1},\boldsymbol z_\ell,\boldsymbol z_{\ell+1}\mid\boldsymbol x)}\log\frac{p_{\boldsymbol\theta,\ell+1}(\boldsymbol z_\ell\mid\boldsymbol z_{\ell+1})}{q_{\boldsymbol\phi,\ell}(\boldsymbol z_\ell\mid\boldsymbol z_{\ell-1})}}_{\text{第 }\ell\text{ 层的一致性}}
\qquad(\text{内层期望是负 KL}).
\end{aligned}
$$
$L=1$ 时求和为空、$\boldsymbol z_0=\boldsymbol x$ 固定，上式正好回到[单层的重建减 prior KL](#eq-vae-011)。三类项的含义分别是：底层 latent 要能重建图像；顶层编码要接近 prior，保证生成链的起点与训练时一致；中间每层 latent，"从上一层生成它"的密度要与"从下一层编码它"的密度一致。

<span style="color: #B52B2B;">一致性项不能写成一个 KL：在推断链中 $\boldsymbol z_{\ell+1}$ 是由 $\boldsymbol z_\ell$ 抽出来的，固定 $(\boldsymbol z_{\ell-1},\boldsymbol z_{\ell+1})$ 后 $\boldsymbol z_\ell$ 的分布并不是 $q_{\boldsymbol\phi,\ell}(\cdot\mid\boldsymbol z_{\ell-1})$，所以每一项都要同时抽三层 latent 来估计，方差很大。</span>第 5 章的 DDPM 正是针对这一点：把编码转移固定为已知的 Gaussian 加噪，就能用 Bayes 公式把 $q(\boldsymbol z_\ell\mid\boldsymbol z_{\ell-1})$ 反转成以 $\boldsymbol x$ 为条件的 $q(\boldsymbol z_{\ell-1}\mid\boldsymbol z_\ell,\boldsymbol x)$，从而把一致性项改写成闭式的 Gaussian KL。

<strong>两层的例子。</strong> $L=2$ 时，训练从图像依次抽出 $\boldsymbol z_1$ 与 $\boldsymbol z_2$，只需在这些样本处计算五个 log density：

<a id="eq-hvae-two-layer"></a>

$$
\begin{aligned}
\mathcal E_{\mathrm H}(\boldsymbol\theta,\boldsymbol\phi;\boldsymbol x)
=\mathbb E_{(\boldsymbol z_1,\boldsymbol z_2)\sim q_{\boldsymbol\phi}(\boldsymbol z_1,\boldsymbol z_2\mid\boldsymbol x)}\Big[
&\underbrace{\log p_{\boldsymbol\theta,1}(\boldsymbol x\mid\boldsymbol z_1)}_{\text{观测重建}}+
\underbrace{\log p_{\boldsymbol\theta,2}(\boldsymbol z_1\mid\boldsymbol z_2)}_{\text{从高层解释低层}}\\
&+\log p(\boldsymbol z_2)
-\log q_{\boldsymbol\phi,1}(\boldsymbol z_1\mid\boldsymbol x)
-\log q_{\boldsymbol\phi,2}(\boldsymbol z_2\mid\boldsymbol z_1)\Big].
\end{aligned}
$$
若各层 encoder 都是对角 Gaussian，就在第 1 层用一份独立标准噪声重参数化出 $\boldsymbol z_1$，把它作为第 2 层 encoder 的输入，再用另一份独立噪声得到 $\boldsymbol z_2$。固定这些噪声后，对五项之和反向传播，就能沿整条编码链更新各层参数。生成时先抽 $\boldsymbol z_2\sim p$，再从 $p_{\boldsymbol\theta,2}(\cdot\mid\boldsymbol z_2)$ 抽 $\boldsymbol z_1$，最后输出观测 decoder 的均值，不需要 encoder。

[逐层形式的 HVAE ELBO](#eq-hvae-layerwise) 直接通向 [DDPM 的层次 latent 视角](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-ddpm-hvae)：若所有 latent 都与数据同维（$d_\ell=d$），并把编码转移 $q_{\boldsymbol\phi,\ell}(\boldsymbol z_\ell\mid\boldsymbol z_{\ell-1})$ 固定为不含参数的 Gaussian 加噪，就不再需要学习 encoder，只需学习反向生成转移 $p_{\boldsymbol\theta,\ell}(\boldsymbol z_{\ell-1}\mid\boldsymbol z_\ell)$；同时选择加噪系数，让最深层的编码分布接近标准 Gaussian prior，prior 匹配项也就近似为零。在展开这一构造之前，下面几节先回到单层 VAE，回答几个关于 latent 的常见问题。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：HVAE 的 ELBO 按层拆开</div>

多层 latent 的 ELBO 拆成三类项：底层 latent 重建图像，顶层编码匹配 prior，中间每一层的编码分布与上一层的生成分布相互一致。每一项只涉及相邻两三层，可以逐层抽样、逐层计算。

</div>

<a id="sec-vae-7"></a>
## 6. latent space 是不是 Gaussian

"VAE 的 latent space 是 Gaussian 吗？"这个问题没有统一答案，因为 $\mathbb R^m$ 上同时涉及四个不同的分布，答案取决于问的是哪一个：

1. <strong>先验分布（prior）</strong> $p(\boldsymbol z)=\mathcal N(\boldsymbol z;\boldsymbol0,\boldsymbol I_m)$：<strong>是 Gaussian</strong>，由模型设计直接指定。
2. <strong>单样本编码分布（近似后验）</strong> $q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)=\mathcal N(\boldsymbol z;\boldsymbol\mu_{\boldsymbol\phi}(\boldsymbol x),\operatorname{diag}(\boldsymbol\sigma_{\boldsymbol\phi}^2(\boldsymbol x)))$：对每张固定的图像 $\boldsymbol x$ <strong>是 Gaussian</strong>，但均值与方差随输入变化。
3. <strong>整体编码分布（aggregated posterior）</strong> $q_{\boldsymbol\phi}(\boldsymbol z)$：把所有图像的编码分布按数据分布平均所得（即编码联合分布的 $\boldsymbol z$ 边缘），<strong>一般不是 Gaussian</strong>。代入高斯编码分布即得连续混合：

<a id="eq-vae-029"></a>

$$
q_{\boldsymbol\phi}(\boldsymbol z)=\int p_{\mathrm{data}}(\boldsymbol x)\,q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)\,d\boldsymbol x=\int p_{\mathrm{data}}(\boldsymbol x)\,\mathcal N(\boldsymbol z;\boldsymbol\mu_{\boldsymbol\phi}(\boldsymbol x),\operatorname{diag}(\boldsymbol\sigma_{\boldsymbol\phi}^2(\boldsymbol x)))\,d\boldsymbol x.
$$
在 $N$ 个等权训练样本上，$p_{\mathrm{data}}$ 换成经验分布，积分化为有限和，成为一个 $N$ 分量的高斯混合模型（Gaussian mixture）：

<a id="eq-vae-030"></a>

$$
q_{\boldsymbol\phi}(\boldsymbol z)
=\frac1N\sum_{n=1}^N\mathcal N(\boldsymbol z;\boldsymbol\mu_{\boldsymbol\phi}(\boldsymbol x^{(n)}),\operatorname{diag}(\boldsymbol\sigma_{\boldsymbol\phi}^2(\boldsymbol x^{(n)}))).
$$
整体编码分布同时决定了反方向的条件密度：

<a id="eq-vae-005"></a>

$$
q_{\boldsymbol\phi}(\boldsymbol x\mid\boldsymbol z)=\frac{p_{\mathrm{data}}(\boldsymbol x)q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}{q_{\boldsymbol\phi}(\boldsymbol z)}.
$$
4. <strong>生成模型的真实后验</strong> $p_{\boldsymbol\theta}(\boldsymbol z\mid\boldsymbol x)$：由 Bayes 公式决定，<strong>一般不是 Gaussian</strong>：

<a id="eq-vae-032"></a>

$$
p_{\boldsymbol\theta}(\boldsymbol z\mid\boldsymbol x)\propto p(\boldsymbol z)p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)\propto\exp\!\Bigl(-\frac{\|\boldsymbol z\|^2}{2}-\frac{\|\boldsymbol x-\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)\|^2}{2\sigma_{\mathrm{dec}}^2}\Bigr).
$$
指数关于 $\boldsymbol z$ 是二次函数当且仅当 $\boldsymbol f_{\boldsymbol\theta}$ 是仿射映射；decoder 非线性时，后验一般不是 Gaussian。这也是 Gaussian encoder 一般无法精确等于后验、ELBO 存在间隙的原因。

<span style="color: #B52B2B;">VAE 里有四个分布：prior、单张图像的编码分布、整体编码分布、真实后验。只有前两个按构造是 Gaussian；整体编码分布是 Gaussian 混合，真实后验在 decoder 非线性时一般不是 Gaussian。</span>

<a id="fig-aae-aggregated"></a>

![二维 latent 中的四个分布。(a) 各图像的编码分布彼此分开，合起来铺满 prior，整体编码分布接近 prior；(b) 编码分布挤在一个环上，prior 密度最高的中心没有任何图像被编码到，从这里抽 latent 解码出的图像没有训练依据；(c) 后验坍缩（§8）：所有图像的编码分布都等于 prior，latent 不携带输入的信息。](/notes-assets/diff_theory/figures/redraw/vae_aggregate.png)

<a id="sec-vae-8"></a>

## 7. 整体匹配 prior 与保留信息可以同时成立

§6 区分了单张图像的编码分布与整体编码分布。现在看对全体数据平均后，ELBO 对这两者分别施加了什么约束。一个常见的担心是：prior 匹配项要求编码分布接近 prior，而 prior 与输入无关，那 latent 岂不是会丢掉输入的信息？本节说明这个担心只对了一半。

先把平均 ELBO 写成两个联合分布之间的 KL。编码联合分布为 $q_{\boldsymbol\phi}(\boldsymbol x,\boldsymbol z)=p_{\mathrm{data}}(\boldsymbol x)q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)$，生成联合分布为 $p_{\boldsymbol\theta}(\boldsymbol x,\boldsymbol z)=p(\boldsymbol z)p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)$：

<a id="eq-vae-027"></a>

$$
\begin{aligned}
&D_{\mathrm{KL}}(q_{\boldsymbol\phi}(\boldsymbol x,\boldsymbol z)\|p_{\boldsymbol\theta}(\boldsymbol x,\boldsymbol z))\\
&=\mathbb E_{(\boldsymbol x,\boldsymbol z)\sim q_{\boldsymbol\phi}}\left[\log\frac{p_{\mathrm{data}}(\boldsymbol x)q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}{p(\boldsymbol z)p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)}\right]\\
&=\mathbb E_{(\boldsymbol x,\boldsymbol z)\sim q_{\boldsymbol\phi}}\log p_{\mathrm{data}}(\boldsymbol x)+\mathbb E_{(\boldsymbol x,\boldsymbol z)\sim q_{\boldsymbol\phi}}\log\frac{q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}{p(\boldsymbol z)}-\mathbb E_{(\boldsymbol x,\boldsymbol z)\sim q_{\boldsymbol\phi}}\log p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)\\
&=\underbrace{\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}[\log p_{\mathrm{data}}(\boldsymbol x)]}_{=:c_{\mathrm{data}}}+\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}\Bigl[D_{\mathrm{KL}}(q_{\boldsymbol\phi}(\cdot\mid\boldsymbol x)\|p)-\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}[\log p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z)]\Bigr]\\
&=c_{\mathrm{data}}-\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}\mathcal E(\boldsymbol x)\qquad(\text{ELBO 第三种形式}).
\end{aligned}
$$
$c_{\mathrm{data}}$ 与参数无关，所以<strong>最大化平均 ELBO 等价于最小化两个联合分布的 KL</strong>。把分母的生成联合密度改按后验方向分解 $p_{\boldsymbol\theta}(\boldsymbol x,\boldsymbol z)=p_{\boldsymbol\theta}(\boldsymbol x)p_{\boldsymbol\theta}(\boldsymbol z\mid\boldsymbol x)$，同一个 KL 又可以写成：

<a id="eq-vae-028"></a>

$$
\begin{aligned}
D_{\mathrm{KL}}(q_{\boldsymbol\phi}(\boldsymbol x,\boldsymbol z)\|p_{\boldsymbol\theta}(\boldsymbol x,\boldsymbol z))
&=\mathbb E_{(\boldsymbol x,\boldsymbol z)\sim q_{\boldsymbol\phi}}\left[\log\frac{p_{\mathrm{data}}(\boldsymbol x)q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}{p_{\boldsymbol\theta}(\boldsymbol x)p_{\boldsymbol\theta}(\boldsymbol z\mid\boldsymbol x)}\right]\\
&=\mathbb E_{(\boldsymbol x,\boldsymbol z)\sim q_{\boldsymbol\phi}}\log\frac{p_{\mathrm{data}}(\boldsymbol x)}{p_{\boldsymbol\theta}(\boldsymbol x)}+\mathbb E_{(\boldsymbol x,\boldsymbol z)\sim q_{\boldsymbol\phi}}\log\frac{q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}{p_{\boldsymbol\theta}(\boldsymbol z\mid\boldsymbol x)}\\
&=D_{\mathrm{KL}}(p_{\mathrm{data}}\|p_{\boldsymbol\theta})+\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}D_{\mathrm{KL}}(q_{\boldsymbol\phi}(\cdot\mid\boldsymbol x)\|p_{\boldsymbol\theta}(\cdot\mid\boldsymbol x)).
\end{aligned}
$$
两式对比可知，最大化平均 ELBO 同时缩小两件事：模型边缘分布与数据分布的 KL，以及编码分布与真实后验的平均 KL。这是[逐样本恒等式](#eq-vae-010)在数据平均意义下的版本。

现在回到担心。为了衡量 latent 保留了多少输入信息，定义编码联合分布下 $\boldsymbol x$ 与 $\boldsymbol z$ 的互信息（mutual information）：

<a id="eq-vae-033"></a>

$$
I_{q_{\boldsymbol\phi}}(\boldsymbol x;\boldsymbol z)=D_{\mathrm{KL}}\!\left(q_{\boldsymbol\phi}(\boldsymbol x,\boldsymbol z)\|p_{\mathrm{data}}(\boldsymbol x)q_{\boldsymbol\phi}(\boldsymbol z)\right)\in[0,\infty).
$$
它为零当且仅当编码时 $\boldsymbol x$ 与 $\boldsymbol z$ 独立；大于零就说明 latent 保留了区分不同输入的信息。在平均 prior KL 的对数密度比中插入整体编码密度 $q_{\boldsymbol\phi}(\boldsymbol z)$：

<a id="eq-vae-034"></a>

$$
\begin{aligned}
\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}D_{\mathrm{KL}}(q_{\boldsymbol\phi}(\cdot\mid\boldsymbol x)\|p)
&=\mathbb E_{(\boldsymbol x,\boldsymbol z)\sim q_{\boldsymbol\phi}}
\log\frac{q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}{p(\boldsymbol z)}
\\
&=\mathbb E_{(\boldsymbol x,\boldsymbol z)\sim q_{\boldsymbol\phi}}\log\left[
\frac{q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}{q_{\boldsymbol\phi}(\boldsymbol z)}
\cdot\frac{q_{\boldsymbol\phi}(\boldsymbol z)}{p(\boldsymbol z)}\right]
\\
&=\mathbb E_{(\boldsymbol x,\boldsymbol z)\sim q_{\boldsymbol\phi}}\log\frac{q_{\boldsymbol\phi}(\boldsymbol x,\boldsymbol z)}{p_{\mathrm{data}}(\boldsymbol x)q_{\boldsymbol\phi}(\boldsymbol z)}
+\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z)}\log\frac{q_{\boldsymbol\phi}(\boldsymbol z)}{p(\boldsymbol z)}
\\
&=I_{q_{\boldsymbol\phi}}(\boldsymbol x;\boldsymbol z)+D_{\mathrm{KL}}(q_{\boldsymbol\phi}(\boldsymbol z)\|p(\boldsymbol z))
.
\end{aligned}
$$
所以 VAE 的平均 prior KL 由两部分组成：互信息，以及整体编码分布与 prior 的 KL。最小化它确实会压低互信息，与要求保留信息的重建项形成折中——担心对的那一半在这里。

<span style="color: #B52B2B;">但"整体编码分布等于 prior"本身并不要求丢信息：</span>不同图像可以各自编码到 prior 中不同的小区域（$q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)\ne p(\boldsymbol z)$，互信息为正），只要这些小区域按数据平均后正好拼成 prior。

<a id="sec-vae-9"></a>
## 8. posterior collapse 怎样影响直接输出的图像

真正丢掉信息的情形是后验坍缩（posterior collapse）：对几乎所有输入，编码分布都退化为与输入无关的 prior，

<a id="eq-vae-040"></a>

$$
q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)=p(\boldsymbol z).
$$
此时编码联合分布为 $p_{\mathrm{data}}(\boldsymbol x)p(\boldsymbol z)$，$\boldsymbol x$ 与 $\boldsymbol z$ 独立，互信息为零（[图](#fig-aae-aggregated)(c)）；在标准 Gaussian prior 下，所有输入的编码均值都是 $\boldsymbol0$、标准差都是 $\boldsymbol1$。只有部分坐标退化时称为局部坍缩。坍缩后 decoder 会学成什么？平均重建误差变为

<a id="eq-vae-041"></a>

$$
\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)}\|\boldsymbol x-\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)\|^2=\mathbb E_{\boldsymbol z\sim p}\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}\|\boldsymbol x-\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)\|^2\qquad(\text{代入坍缩条件；交换积分次序}).
$$
这正是[第 1 章的独立配对目标](/notes/diffusion-theory/01-generative-objects/#eq-naive-pairing)，只是噪声换成了 latent。重复那里的推导，记 $\boldsymbol m:=\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}[\boldsymbol x]$，对固定的 $\boldsymbol z$：

<a id="eq-vae-042"></a>

$$
\begin{aligned}
\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}\|\boldsymbol x-\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)\|^2
&=\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}\|(\boldsymbol x-\boldsymbol m)+(\boldsymbol m-\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z))\|^2
\\
&=\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}\|\boldsymbol x-\boldsymbol m\|^2
\\
&\quad+2\,\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}[\boldsymbol x-\boldsymbol m]^\top(\boldsymbol m-\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z))
+\|\boldsymbol m-\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)\|^2
\\
&=\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}\|\boldsymbol x-\boldsymbol m\|^2
+\|\boldsymbol m-\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)\|^2.
\end{aligned}
$$
第一项是数据自身的方差，与 decoder 无关，所以最优 decoder 对任意 $\boldsymbol z$ 都输出数据均值：$\boldsymbol f_{\boldsymbol\theta}^\star(\boldsymbol z)=\boldsymbol m$。更一般的 decoder 设定下的坍缩分析可参见 Dieng 等人的 [Avoiding Latent Variable Collapse With Generative Skip Models](https://arxiv.org/abs/1807.04863)。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：latent 的分布：分清四个分布，整体匹配而不坍缩</div>

1. <strong>四个分布要分开。</strong> prior 与单张图像的编码分布按构造是 Gaussian；整体编码分布是 Gaussian 混合；真实后验一般不是 Gaussian。
2. <strong>整体匹配不等于丢信息。</strong> 各图像编码到 prior 中不同的小区域，平均起来拼成 prior，互信息仍可为正。
3. <strong>坍缩才丢信息。</strong> 编码与输入无关时，生成的多样性完全消失：无论从 prior 抽到什么 latent，输出都是同一张数据平均图。

</div>

<a id="sec-vae-11"></a>
<a id="fig-sentence-vae-kl"></a>

## 9. 条件生成中，z 还表示什么

到目前为止，样本的全部变化都由 latent 表示。若生成时已知类别、文本或局部观测等 condition $c\in\mathcal C$，可以参照条件 VAE（[CVAE，Sohn et al. 2015](https://proceedings.neurips.cc/paper/2015/file/8d55a249e6baa5c06772297520da2051-Paper.pdf) 第 4 节）把 $c$ 同时输入 encoder 与 decoder。设训练数据服从联合分布 $p_{\mathrm{data}}(\boldsymbol x,c)$，此时 decoder 为 $\boldsymbol f:\mathbb R^m\times\mathcal C\times\Theta\to\mathbb R^d$，生成过程与近似后验为

<a id="eq-vae-051"></a>

$$
\boldsymbol z\sim p(\boldsymbol z\mid c),\qquad
\hat{\boldsymbol x}=\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z,c),\qquad q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x,c).
$$
条件 prior $p(\boldsymbol z\mid c)$ 可以依赖 $c$，也可以就取标准正态。条件似然仍用固定小方差 Gaussian $p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z,c)=\mathcal N(\boldsymbol x;\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z,c),\sigma_{\mathrm{dec}}^2\boldsymbol I_d)$，真实条件后验为

<a id="eq-vae-052"></a>

$$
p_{\boldsymbol\theta}(\boldsymbol z\mid\boldsymbol x,c)
=\frac{p(\boldsymbol z\mid c)p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z,c)}
{p_{\boldsymbol\theta}(\boldsymbol x\mid c)}.
$$
固定 $c$ 后，[§3 的推导](#eq-vae-008)逐行成立，只是每个密度都多一个条件 $c$：

<a id="eq-vae-053"></a>

$$
\begin{aligned}
\log p_{\boldsymbol\theta}(\boldsymbol x\mid c)
&=\log\int p(\boldsymbol z\mid c)p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z,c)\,d\boldsymbol z
\\
&=\log\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x,c)}
\frac{p(\boldsymbol z\mid c)p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z,c)}
{q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x,c)}
\\
&\ge\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x,c)}\left[\log p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z,c)-\log\frac{q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x,c)}{p(\boldsymbol z\mid c)}\right]
\qquad(\text{Jensen 不等式})\\
&=\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x,c)}\log p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z,c)
-D_{\mathrm{KL}}(q_{\boldsymbol\phi}(\cdot\mid\boldsymbol x,c)\|p(\cdot\mid c))
.
\end{aligned}
$$
<div class="note-env note-env-objective">
<div class="note-env-title">目标：CVAE 的条件 ELBO</div>

对数据与条件的联合分布取平均，最大化条件 ELBO

<a id="eq-cvae-objective"></a>

$$
\mathbb E_{(\boldsymbol x,c)\sim p_{\mathrm{data}}}\Bigl[
\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x,c)}\log p_{\boldsymbol\theta}(\boldsymbol x\mid\boldsymbol z,c)
-D_{\mathrm{KL}}(q_{\boldsymbol\phi}(\cdot\mid\boldsymbol x,c)\|p(\cdot\mid c))\Bigr].
$$
<strong>难点。</strong> decoder 已经能直接看到 $c$，latent 可能被完全忽略，出现条件版的坍缩；下面说明它何时发生，以及 prior 要不要随 $c$ 改变。

</div>

在 CVAE 中，$c$ 提供已知的确定信息（如类别），latent 只需表示给定 $c$ 之后剩下的变化（如同一类别下的姿态、颜色与背景）。§8 的坍缩分析在这里有条件版本：若对几乎所有 $\boldsymbol x$ 都有

<a id="eq-vae-054"></a>

$$
q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x,c)=p(\boldsymbol z\mid c),
$$
则给定 $c$ 后 $\boldsymbol z$ 与 $\boldsymbol x$ 条件独立，条件互信息 $I_{q_{\boldsymbol\phi}}(\boldsymbol x;\boldsymbol z\mid c)=0$。对每个固定的 $c$ 重复[均值分解](#eq-vae-042)（把 $p_{\mathrm{data}}$ 换成 $p_{\mathrm{data}}(\cdot\mid c)$），最优 decoder 为条件均值 $\boldsymbol f_{\boldsymbol\theta}^\star(\boldsymbol z,c)=\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}(\boldsymbol x\mid c)}[\boldsymbol x]$：改变 $c$ 还能切换不同类别的平均图，但固定 $c$ 后改变 $\boldsymbol z$ 不再带来多样性。

另一个常见误解是：多类别条件生成需要 Gaussian mixture prior。其实若所有 $c$ 共用标准正态 prior，边缘 prior 仍是单个标准正态：

<a id="eq-vae-055"></a>

$$
p(\boldsymbol z)=\sum_c p(c)p(\boldsymbol z\mid c)=\sum_c p(c)\mathcal N(\boldsymbol z;\boldsymbol0,\boldsymbol I_m)=\mathcal N(\boldsymbol z;\boldsymbol0,\boldsymbol I_m).
$$
decoder 同时接收 $c$，同一个 $\boldsymbol z$ 配上 $c_{\mathrm{cat}}$ 与 $c_{\mathrm{dog}}$ 仍输出不同类别的样本。只有给不同条件指定不同的 Gaussian prior 时，边缘 prior 才是 Gaussian mixture（$c$ 连续时把求和换成积分）：

<a id="eq-vae-056"></a>

$$
p(\boldsymbol z\mid c)=\mathcal N(\boldsymbol z;\boldsymbol\mu(c),\boldsymbol\Sigma(c)),\qquad p(\boldsymbol z)=\sum_c p(c)\mathcal N(\boldsymbol z;\boldsymbol\mu(c),\boldsymbol\Sigma(c)).
$$
CVAE 的推导与单层 VAE 逐行相同，只是每个密度都多一个条件 $c$。<span style="color: #B52B2B;">latent 只需表示给定 $c$ 之后剩下的变化</span>；各条件共用标准正态 prior 时，边缘 prior 仍是单个 Gaussian。

<a id="sec-vae-12"></a>

## 10. 确定性编码与整体分布匹配

既然重建时常直接用编码均值 $\boldsymbol\mu_{\boldsymbol\phi}(\boldsymbol x)$，能不能在训练时也去掉随机性，把 encoder 设为确定性映射 $\boldsymbol g_{\boldsymbol\phi}:\mathbb R^d\to\mathbb R^m$？在 VAE 的框架里直接让编码方差趋于零是不行的，由 [KL 闭式](#eq-vae-021)：

<a id="eq-vae-050"></a>

$$
\sigma_{\boldsymbol\phi,j}^2(\boldsymbol x)\to0
\quad\Longrightarrow\quad
-\log\sigma_{\boldsymbol\phi,j}^2(\boldsymbol x)\to+\infty
\quad\Longrightarrow\quad
D_{\mathrm{KL}}(q_{\boldsymbol\phi}(\cdot\mid\boldsymbol x)\|\mathcal N(\boldsymbol0,\boldsymbol I_m))\to+\infty.
$$
原因是单点分布相对连续的 prior 没有有限的密度比。§7 的分解给出了出路：prior 真正需要匹配的是<strong>整体</strong>编码分布，而不是每张图像的编码分布。设 $\boldsymbol x\sim p_{\mathrm{data}}$ 经确定性编码得到 $\boldsymbol z=\boldsymbol g_{\boldsymbol\phi}(\boldsymbol x)$，记其分布为 $Q_{\boldsymbol\phi}$（它可能没有密度，所以用分布记号），记 prior 对应的分布为 $P_{\mathrm{prior}}$：

<a id="eq-deterministic-encoding-law"></a>

$$
\boldsymbol x\sim p_{\mathrm{data}},\qquad
\boldsymbol z=\boldsymbol g_{\boldsymbol\phi}(\boldsymbol x),\qquad
Q_{\boldsymbol\phi}(B)
=\Pr_{\boldsymbol x\sim p_{\mathrm{data}}}
\{\boldsymbol g_{\boldsymbol\phi}(\boldsymbol x)\in B\},\quad B\subseteq\mathbb R^m.
$$
<div class="note-env note-env-objective">
<div class="note-env-title">目标：确定性编码的整体匹配</div>

训练目标改为逐样本重建误差加上一个整体分布差异 $\mathcal D$（任一非负、且仅在两分布相同时为零的差异度量，例如用核函数比较两组样本的距离，或用对抗判别器给出的散度）：

<a id="eq-vae-058"></a>

$$
\mathcal L:\Theta\times\Phi\to[0,\infty),\qquad
\mathcal L(\boldsymbol\theta,\boldsymbol\phi)
=\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}
\|\boldsymbol x-\boldsymbol f_{\boldsymbol\theta}(\boldsymbol g_{\boldsymbol\phi}(\boldsymbol x))\|^2
+\lambda\,\mathcal D(Q_{\boldsymbol\phi},P_{\mathrm{prior}}),
\qquad\lambda>0.
$$
<strong>难点。</strong> $Q_{\boldsymbol\phi}$ 是确定性映射推前的分布，没有可用的密度，$\mathcal D$ 只能用两组样本估计，例如核方法或对抗判别器。

</div>

用核函数或判别器估计 $\mathcal D$ 的做法对应 [Wasserstein Auto-Encoder](https://arxiv.org/abs/1711.01558) 与 [Adversarial Autoencoder](https://arxiv.org/abs/1511.05644)。若两项都降为零，即重建精确 $\boldsymbol f_{\boldsymbol\theta}(\boldsymbol g_{\boldsymbol\phi}(\boldsymbol x))=\boldsymbol x$ 且 $Q_{\boldsymbol\phi}=P_{\mathrm{prior}}$，那么从 prior 抽样解码就能精确还原数据分布。任取区域 $A\subseteq\mathbb R^d$，记指示函数 $h_A:\mathbb R^d\to\{0,1\}$：

<a id="eq-vae-059"></a>

$$
\begin{aligned}
\Pr_{\boldsymbol z\sim p}\{\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)\in A\}
&=\mathbb E_{\boldsymbol z\sim p}[h_A(\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z))]
=\mathbb E_{\boldsymbol z\sim Q_{\boldsymbol\phi}}[h_A(\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z))]\\
&=\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}[h_A(\boldsymbol f_{\boldsymbol\theta}(\boldsymbol g_{\boldsymbol\phi}(\boldsymbol x)))]
=\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}[h_A(\boldsymbol x)]=P_{\mathrm{data}}(A).
\end{aligned}
$$
| 做法 | latent 怎样得到 | 与 prior 的匹配 |
|---|---|---|
| VAE | 随机 encoder $q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)$ | 逐样本 $D_{\mathrm{KL}}(q_{\boldsymbol\phi}(\cdot\mid\boldsymbol x)\|p)$ |
| 确定性编码 | $\boldsymbol z=\boldsymbol g_{\boldsymbol\phi}(\boldsymbol x)$ | 整体 $\mathcal D(Q_{\boldsymbol\phi},P_{\mathrm{prior}})$ |

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：确定性编码只需整体匹配</div>

确定性编码不能用逐样本的 KL，但 prior 真正要匹配的只是整体编码分布。重建误差与整体差异都为零时，从 prior 抽样再解码就精确还原数据分布。

</div>

<a id="sec-vae-limits"></a>

## 11. 单层 VAE 的局限：为什么生成图像会糊

VAE 训练稳定、一次前向就能出图，但生成的图像通常比 GAN 模糊。§8 的均值分解给出了精确的解释，只是这次要按 latent 分组来做。

<strong>第一步：先固定 latent，再对图像求期望。</strong> 编码联合分布 $q_{\boldsymbol\phi}(\boldsymbol x,\boldsymbol z)=p_{\mathrm{data}}(\boldsymbol x)q_{\boldsymbol\phi}(\boldsymbol z\mid\boldsymbol x)$ 也可以按另一个方向分解：由[整体编码分布的 Bayes 公式](#eq-vae-005)，$q_{\boldsymbol\phi}(\boldsymbol x,\boldsymbol z)=q_{\boldsymbol\phi}(\boldsymbol z)q_{\boldsymbol\phi}(\boldsymbol x\mid\boldsymbol z)$。于是平均重建误差可以先在 $q_{\boldsymbol\phi}(\boldsymbol z)$ 上抽 latent，再在"会被编码到这个 latent 的图像" $q_{\boldsymbol\phi}(\boldsymbol x\mid\boldsymbol z)$ 上求平均：
$$
\mathbb E_{(\boldsymbol x,\boldsymbol z)\sim q_{\boldsymbol\phi}(\boldsymbol x,\boldsymbol z)}\|\boldsymbol x-\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)\|^2
=\mathbb E_{\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z)}\,\mathbb E_{\boldsymbol x\sim q_{\boldsymbol\phi}(\boldsymbol x\mid\boldsymbol z)}\|\boldsymbol x-\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)\|^2 .
$$
<strong>第二步：对固定的 $\boldsymbol z$ 做均值分解。</strong> 内层期望里 $\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)$ 是常向量，与 §8 的情形一样，只是把数据分布 $p_{\mathrm{data}}$ 换成 $q_{\boldsymbol\phi}(\boldsymbol x\mid\boldsymbol z)$，把数据均值 $\boldsymbol m$ 换成条件均值 $\bar{\boldsymbol x}(\boldsymbol z):=\mathbb E_{\boldsymbol x\sim q_{\boldsymbol\phi}(\boldsymbol x\mid\boldsymbol z)}[\boldsymbol x]$。加一项减一项 $\bar{\boldsymbol x}(\boldsymbol z)$ 并展开平方：

<a id="eq-vae-blur"></a>

$$
\begin{aligned}
\mathbb E_{\boldsymbol x\sim q_{\boldsymbol\phi}(\boldsymbol x\mid\boldsymbol z)}\|\boldsymbol x-\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)\|^2
&=\mathbb E_{\boldsymbol x\sim q_{\boldsymbol\phi}(\boldsymbol x\mid\boldsymbol z)}\bigl\|(\boldsymbol x-\bar{\boldsymbol x}(\boldsymbol z))+(\bar{\boldsymbol x}(\boldsymbol z)-\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z))\bigr\|^2\\
&=\mathbb E_{\boldsymbol x\sim q_{\boldsymbol\phi}(\boldsymbol x\mid\boldsymbol z)}\|\boldsymbol x-\bar{\boldsymbol x}(\boldsymbol z)\|^2
+\|\bar{\boldsymbol x}(\boldsymbol z)-\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)\|^2\\
&\quad+2\,\underbrace{\mathbb E_{\boldsymbol x\sim q_{\boldsymbol\phi}(\boldsymbol x\mid\boldsymbol z)}[\boldsymbol x-\bar{\boldsymbol x}(\boldsymbol z)]^\top}_{=\boldsymbol 0^\top}(\bar{\boldsymbol x}(\boldsymbol z)-\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z))\\
&=\operatorname{tr}\operatorname{Cov}_{\boldsymbol x\sim q_{\boldsymbol\phi}(\boldsymbol x\mid\boldsymbol z)}[\boldsymbol x]
+\|\bar{\boldsymbol x}(\boldsymbol z)-\boldsymbol f_{\boldsymbol\theta}(\boldsymbol z)\|^2 .
\end{aligned}
$$
交叉项为零，因为 $\bar{\boldsymbol x}(\boldsymbol z)$ 正是这个分布的均值；最后一步用了 $\mathbb E\|\boldsymbol x-\bar{\boldsymbol x}\|^2=\sum_i\operatorname{Var}(x_i)=\operatorname{tr}\operatorname{Cov}[\boldsymbol x]$。再对 $\boldsymbol z\sim q_{\boldsymbol\phi}(\boldsymbol z)$ 取平均，平均重建误差就分成两部分：第一项是"同一个 latent 对应的图像彼此差多少"，与 decoder 无关；第二项是 decoder 输出离这些图像的均值有多远。

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：VAE 为什么糊</div>

最优 decoder 是 $\boldsymbol f_{\boldsymbol\theta}^\star(\boldsymbol z)=\mathbb E_{\boldsymbol x\sim q_{\boldsymbol\phi}(\boldsymbol x\mid\boldsymbol z)}[\boldsymbol x]$，即给定 latent 时，所有可能编码到这里的图像的平均。prior 匹配项把每张图的编码分布拉宽（$\sigma_j$ 拉向 $1$），不同图像的编码分布因而在 latent 空间中重叠；重叠处的 $q_{\boldsymbol\phi}(\boldsymbol x\mid\boldsymbol z)$ 同时覆盖几张不同的图，decoder 只能输出它们的平均——这就是模糊。

</div>

<a id="fig-vaegan-blur"></a>

![CelebA 人脸上不同生成模型的样本：VAE（上）偏糊，GAN（下）锐利。 [ref](https://arxiv.org/abs/1512.09300)](/notes-assets/diff_theory/figures/papers/vaegan-fig3.png)

第一行是用逐像素平方误差训练的标准 VAE，样本整体偏糊、细节缺失，与上面的均值解释一致；第二行是直接对抗训练的 GAN，样本更锐利、边缘细节更丰富。

坍缩是其极端情形：所有编码完全重叠，$q_{\boldsymbol\phi}(\boldsymbol x\mid\boldsymbol z)=p_{\mathrm{data}}(\boldsymbol x)$，平均图变成整个数据集的均值。

<a id="sec-ch2-open-problems"></a>

## 12. 留给下一章的问题

问题的根源有两处：decoder 只用一步、并用单个 Gaussian 解释 $q_{\boldsymbol\phi}(\boldsymbol x\mid\boldsymbol z)$ 这个多 mode 的分布；encoder 只能近似后验，ELBO 与 likelihood 之间有间隙。后面几章分别从两处入手：

1. <strong>从 likelihood 入手：如果 decoder 可逆，likelihood 能不能精确算？</strong> ELBO 间隙来自对 latent 的积分。若取 $m=d$ 并让生成映射成为双射，每张图像只对应唯一的噪声，积分退化为一个点，密度可以用换元公式精确算出，逆映射本身就是确定性 encoder。[第 3 章](/notes/diffusion-theory/03-ode-and-density/)沿这个问题依次构造有限层 NF 与连续时间 flow（CNF），并发现直接用 likelihood 训练 CNF 代价很高；[第 4 章](/notes/diffusion-theory/04-learning-the-flow/)的 Flow Matching 改用速度回归来训练同一个 CNF。
2. <strong>从生成方式入手：把一步拆成很多小步。</strong> 沿 §5 的 HVAE 走下去，把编码固定为逐步加入少量 Gaussian 噪声。每一步只加很少的噪声时，相邻两层之间的反向条件分布接近单 mode 的 Gaussian，每一步的"平均化"损失就很小；代价是生成需要很多步。这是[第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/)的 diffusion 模型。

两条路最终会合：第 5 章会说明，diffusion 学到的 score 可以换算成第 3、4 章意义下的速度场，二者描述的是同一条密度路径。
