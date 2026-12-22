---
book: "diffusion-rl"
order: 18
title: "第 H 章 正文省略的推导"
group: "appendix"
prevSlug: "app-g"
prevTitle: "第 G 章 读懂 Itô 公式所需的三个计算"
nextSlug: "app-i"
nextTitle: "第 I 章 计算图与训练代码"
---

<a id="app-H"></a>

## H.1 条件协方差与 reward 重加权

<a id="appsec-H-1"></a>

第[8.4](/notes/diffusion-rl/ch-08/#sec-7-3)节的 posterior 推导使用 $A({\boldsymbol{x}})=R({\boldsymbol{x}})-B(c)$。若改成 $A({\boldsymbol{x}},{\boldsymbol{z}})=R({\boldsymbol{x}})-B({\boldsymbol{z}})$，$B({\boldsymbol{z}})$ 就是随当前状态变化的 baseline；这里 $V_f({\boldsymbol{z}},t)$ 专指同一 forward joint 下的原始 reward 均值 $\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[R({\boldsymbol{x}})]$。固定 $t,c$ 后，直接对条件期望求导：
$$
\nabla_{\boldsymbol{z}}\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[A({\boldsymbol{x}},{\boldsymbol{z}})]
=\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[\nabla_{\boldsymbol{z}}A({\boldsymbol{x}},{\boldsymbol{z}})]
+\operatorname{Cov}(A,\nabla_{\boldsymbol{z}}\log q({\boldsymbol{z}}\mid {\boldsymbol{x}})\mid {\boldsymbol{z}}).
$$
第一项为 $-\nabla B({\boldsymbol{z}})$。协方差中，给定 ${\boldsymbol{z}}$ 后的 baseline 是常数，可以消掉，因此
$$
\nabla_{\boldsymbol{z}}(V_f-B)=\frac{t}{1-t}\operatorname{Cov}(R,{\boldsymbol{u}}\mid {\boldsymbol{z}})-\nabla B({\boldsymbol{z}}).
$$
这与 score-function baseline 恒等式的操作不同：后者在固定状态下对动作概率求参数导数，baseline 不依赖动作，因而贡献为零；这里在改变状态本身，所以要对 $B({\boldsymbol{z}})$ 求状态导数。

我们再按状态 ${\boldsymbol{z}}$ 分组。这里 $R$ 是随机 reward，${\boldsymbol{u}}$ 是一般的随机向量，随后会取成 matching target；随机源是 forward joint：独立抽取 $\boldsymbol{x}\sim p$、$\boldsymbol{e}\sim\mathcal N(\boldsymbol{0},\boldsymbol{I}_d)$，再加噪得到 $\boldsymbol{z}_t$。$\mathbb E_{\boldsymbol{x},\boldsymbol{e}}$ 对这两者平均，$\mathbb E_{\boldsymbol{z}\sim p_t}$ 对状态的边缘分布平均；不带条件的 $\operatorname{Cov}$ 在 forward joint 下计算，带 $\mid\boldsymbol{z}$ 的在后验 $q_t(\boldsymbol{x}\mid\boldsymbol{z})$ 下计算。区分组内协方差与组间均值的协方差，先展开 $\mathbb E_{\boldsymbol{x},\boldsymbol{e}}[R{\boldsymbol{u}}]$：
$$
\mathbb E_{\boldsymbol{x},\boldsymbol{e}}[R{\boldsymbol{u}}]=\mathbb E_{\boldsymbol{z}\sim p_t}\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[R{\boldsymbol{u}}]
=\mathbb E_{\boldsymbol{z}\sim p_t}\operatorname{Cov}(R,{\boldsymbol{u}}\mid {\boldsymbol{z}})
+\mathbb E_{\boldsymbol{z}\sim p_t}[\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[R]\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[{\boldsymbol{u}}]].
$$
减去 $\mathbb E_{\boldsymbol{x}}[R]\,\mathbb E_{\boldsymbol{x},\boldsymbol{e}}[{\boldsymbol{u}}]$，得到

<a id="eq-H-1"></a>
$$
\operatorname{Cov}(R,{\boldsymbol{u}})
=\mathbb E_{\boldsymbol{z}\sim p_t}\operatorname{Cov}(R,{\boldsymbol{u}}\mid {\boldsymbol{z}})
+\operatorname{Cov}_{\boldsymbol{z}\sim p_t}(\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[R],\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[{\boldsymbol{u}}]).
\qquad(H.1)
$$
对于 fresh re-noising 的 ${\boldsymbol{u}}={\boldsymbol{x}}-{\boldsymbol{e}}$，因 ${\boldsymbol{e}}$ 独立于 ${\boldsymbol{x}}$ 与其 reward，$\operatorname{Cov}(R,{\boldsymbol{u}})=\operatorname{Cov}(R,{\boldsymbol{x}})$。因此 ART 所用的样本 covariance 与 NFT 所用的条件 covariance 之间，还存在“不同状态条件均值之间的 covariance”这一项。

按 reward 重加权也会改变 matching 速度场。令 $p_\gamma({\boldsymbol{x}})\propto p({\boldsymbol{x}})e^{\gamma R({\boldsymbol{x}})}$，保持加噪核 $q_t({\boldsymbol{z}}\mid {\boldsymbol{x}})$ 不变，后验为
$$
p_\gamma({\boldsymbol{x}}\mid {\boldsymbol{z}})=\frac{q_t({\boldsymbol{x}}\mid {\boldsymbol{z}})e^{\gamma R({\boldsymbol{x}})}}{\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[e^{\gamma R}]}.
$$
对应 matching 速度场为 ${\boldsymbol{v}}_{f,\gamma}({\boldsymbol{z}},t)=\mathbb E_{\boldsymbol{x}\sim p_\gamma(\cdot\mid\boldsymbol{z})}[{\boldsymbol{u}}]$。对 $\gamma$ 用商法则，在零处得到

<a id="eq-H-2"></a>
$$
\left.\partial_\gamma {\boldsymbol{v}}_{f,\gamma}({\boldsymbol{z}},t)\right|_0
=\operatorname{Cov}(R,{\boldsymbol{u}}\mid {\boldsymbol{z}},t).
\qquad(H.2)
$$
所以同一个条件 covariance 同时具有两种解释：乘 $t/(1-t)$ 后是 forward value 的状态梯度；直接使用时是按 reward 重加权引起的 matching 速度场一阶变化。前者对状态 ${\boldsymbol{z}}$ 求导，后者对重加权强度 $\gamma$ 求导。

## H.2 AWM 的 matching-error ratio 与 ELBO gap

<a id="appsec-awm-ratio"></a>

第[6.3](/notes/diffusion-rl/ch-06/#sec-5-3)节的条件平均针对同一 joint 下的转移梯度。若进一步用 matching loss 近似最终样本的 log likelihood，需要保留 ELBO 与 log likelihood 之间的 posterior KL 差。下面将这一差写进新旧模型的 log ratio。

设 $\boldsymbol{z}_{1:T}$ 表示完整加噪路径，选定加噪分布 $q(\boldsymbol{z}_{1:T}\mid\boldsymbol{x})$。由 Jensen 不等式，
$$
\begin{aligned}
\log p_{\boldsymbol{\theta}}({\boldsymbol{x}})
&=\log\mathbb E_{q(\boldsymbol{z}_{1:T}\mid {\boldsymbol{x}})}\frac{p_{\boldsymbol{\theta}}({\boldsymbol{x}},\boldsymbol{z}_{1:T})}{q(\boldsymbol{z}_{1:T}\mid {\boldsymbol{x}})}\\
&\ge\mathbb E_{\boldsymbol{z}_{1:T}\sim q}[\log p_{\boldsymbol{\theta}}({\boldsymbol{x}},\boldsymbol{z}_{1:T})-\log q(\boldsymbol{z}_{1:T}\mid {\boldsymbol{x}})]
=\operatorname{ELBO}_{\boldsymbol{\theta}}({\boldsymbol{x}}).
\end{aligned}
$$
用 Bayes 公式还能得到准确的 gap：
$$
\log p_{\boldsymbol{\theta}}({\boldsymbol{x}})
=\operatorname{ELBO}_{\boldsymbol{\theta}}({\boldsymbol{x}})
+D_{\mathrm{KL}}(q(\boldsymbol{z}_{1:T}\mid {\boldsymbol{x}})\|p_{\boldsymbol{\theta}}(\boldsymbol{z}_{1:T}\mid {\boldsymbol{x}})).
$$
将 ELBO 写成 $-\ell_{\boldsymbol{\theta}}({\boldsymbol{x}})+C({\boldsymbol{x}})$：$\ell_{\boldsymbol{\theta}}({\boldsymbol{x}})$ 是对样本 ${\boldsymbol{x}}$ 的加噪路径取平均得到的 matching loss，$C({\boldsymbol{x}})$ 是与参数无关的项。把上式中的 posterior KL 记为 $\operatorname{gap}_{\boldsymbol{\theta}}({\boldsymbol{x}})$，下标 old 表示在冻结旧参数处计算。则

<a id="eq-5-11"></a>
$$
\log\frac{p_{\boldsymbol{\theta}}({\boldsymbol{x}})}{p_{\mathrm{old}}({\boldsymbol{x}})}
=-\ell_{\boldsymbol{\theta}}({\boldsymbol{x}})+\ell_{\mathrm{old}}({\boldsymbol{x}})
+\operatorname{gap}_{\boldsymbol{\theta}}({\boldsymbol{x}})-\operatorname{gap}_{\mathrm{old}}({\boldsymbol{x}}).
\qquad(H.3)
$$
因此 $\exp(-\ell_{\boldsymbol{\theta}}+\ell_{\mathrm{old}})$ 提供了一种以 matching loss 为基础的 ratio surrogate。它计算便宜、可直接沿预训练目标反传，gap 项则把它与最终样本的真实 likelihood 的关系表达清楚。

还有一种实现写法，在数值上让 ratio 恒为 1、梯度上保留 matching 更新：
$$
\widetilde\rho_{\boldsymbol{\theta}}=\exp[-\ell_{\boldsymbol{\theta}}+\operatorname{sg}(\ell_{\boldsymbol{\theta}})].
$$
forward 计算时指数为零；backward 时第二项导数为零，所以

<a id="eq-5-12"></a>
$$
\nabla_{\boldsymbol{\theta}}\widetilde\rho_{\boldsymbol{\theta}}=-\nabla_{\boldsymbol{\theta}}\ell_{\boldsymbol{\theta}}.
\qquad(H.4)
$$
这里的 stop-gradient 保留 loss 的数值，却去掉一项导数。因此，代码中的 ratio 数值恒为 1，同时仍能得到 matching 梯度；它并不是直接计算同一样本在新旧模型下的概率比。

## H.3 Baseline 与归一化尺度

<a id="appsec-H-2"></a>

reward 平移 $R\mapsto R+b$ 在使用相应 baseline 的 score-function gradient 以及 covariance 中抵消。reward 正比例缩放 $R\mapsto aR$ 会让原始 policy gradient 和 signed matching 梯度乘 $a$；组内标准化或 ART 的 RMS 归一化则可抵消这部分全局尺度。

令 $v_j$ 和 $T_j$ 分别为预测与冻结 target 的第 $j$ 个坐标。对于 $d$ 维输出，$\sum_j(v_j-T_j)^2$ 与 $d^{-1}\sum_j(v_j-T_j)^2$ 的梯度相差 $d$。如果同时平均 batch、time、coordinate 三个维度，总系数还会乘相应归一化因子。比较论文公式与代码时，先把这些 mean 明确展开，就能判断差异应由学习率补偿，还是由时间权重补偿。

ART 的 $\|\boldsymbol{G}\|=\sqrt d$，各坐标的平均 target 平方为 1。对 $L=w\|\boldsymbol{d}-\boldsymbol{G}\|^2/d$，初始输出梯度范数为 $2w/\sqrt d$；参数梯度还需乘网络 Jacobian。

## H.4 Diffusion-DPO：两个高斯均值之差

<a id="appsec-dpo-mean"></a>

第[4.4](/notes/diffusion-rl/ch-04/#sec-4-3)节需要两个高斯均值之差。用 $\epsilon$-pred 展开。记一步加噪方差为 $\beta_k$、$\alpha_k=1-\beta_k$、$\bar\alpha_k=\prod_{j=1}^k\alpha_j$，则
$$
{\boldsymbol{z}}_k=\sqrt{\bar\alpha_k}{\boldsymbol{x}}+\sqrt{1-\bar\alpha_k}{\boldsymbol{e}},
\qquad{\boldsymbol{e}}\sim\mathcal N(\boldsymbol{0},\boldsymbol{I}_d).
$$
附录[A.3](#sec-1-3)推导的反向均值为
$$
{\boldsymbol{\mu}}_{{\boldsymbol{\theta}},k}=\frac1{\sqrt{\alpha_k}}
\left[{\boldsymbol{z}}_k-\frac{\beta_k}{\sqrt{1-\bar\alpha_k}}{\boldsymbol{\epsilon}}_{\boldsymbol{\theta}}({\boldsymbol{z}}_k,k,c)\right].
$$
已知干净 ${\boldsymbol{x}}$ 时，将预测噪声换成构造 ${\boldsymbol{z}}_k$ 的真实噪声 ${\boldsymbol{e}}$，就得到 $\widetilde{\boldsymbol{\mu}}_k$。两者作差：
$$
\widetilde{\boldsymbol{\mu}}_k-{\boldsymbol{\mu}}_{{\boldsymbol{\theta}},k}
=\frac{\beta_k}{\sqrt{\alpha_k(1-\bar\alpha_k)}}({\boldsymbol{\epsilon}}_{\boldsymbol{\theta}}-{\boldsymbol{e}}).
$$
把它平方再除以 $2\nu_k^2$，就得到正文中的 $\omega_k$。

## H.5 HJB 方程的展开与指数变换

<a id="appsec-hjb"></a>

第[5.3](/notes/diffusion-rl/ch-05/#sec-4-4)节的 Bellman 递推为
$$
C({\boldsymbol{z}},t)=\min_{\boldsymbol{a}}\left\{\frac h2\|{\boldsymbol{a}}\|^2+
\mathbb E_{\boldsymbol{\xi}}[C(\boldsymbol{z}+h(\boldsymbol{b}_0+g\boldsymbol{a})+g\sqrt h\boldsymbol{\xi},t+h)]\right\}+o(h).
$$
${\boldsymbol{b}}_0,g,{\boldsymbol{a}}$ 都在当前 $({\boldsymbol{z}},t)$ 计算，${\boldsymbol{\xi}}\sim\mathcal N(\boldsymbol{0},\boldsymbol{I}_d)$。记位移 $\Delta {\boldsymbol{z}}=h({\boldsymbol{b}}_0+g{\boldsymbol{a}})+g\sqrt h{\boldsymbol{\xi}}$；$\partial_tC=\partial C/\partial t$ 是时间偏导，$\nabla C$ 是状态梯度，$\nabla^2C$ 是状态 Hessian，$\Delta C$ 是该 Hessian 的迹。Taylor 展开到二阶：
$$
C({\boldsymbol{z}}+\Delta {\boldsymbol{z}},t+h)
=C+h\,\partial_tC+\nabla C^\top\Delta {\boldsymbol{z}}+
\frac12\Delta {\boldsymbol{z}}^\top\nabla^2C\Delta {\boldsymbol{z}}+o(h).
$$
因为 $\mathbb E_{\boldsymbol{\xi}}\Delta\boldsymbol{z}=h(\boldsymbol{b}_0+g\boldsymbol{a})$、$\mathbb E_{\boldsymbol{\xi}}[\Delta\boldsymbol{z}\Delta\boldsymbol{z}^\top]=g^2h\boldsymbol{I}_d+O(h^2)$，取期望后
$$
0=\partial_tC+{\boldsymbol{b}}_0\cdot\nabla C+\frac12g^2\Delta C
+\min_{\boldsymbol{a}}\left\{\frac12\|{\boldsymbol{a}}\|^2+g{\boldsymbol{a}}\cdot\nabla C\right\}.
$$
将控制相关项配方：
$$
\frac12\|{\boldsymbol{a}}\|^2+g{\boldsymbol{a}}\cdot\nabla C
=\frac12\|{\boldsymbol{a}}+g\nabla C\|^2-\frac12g^2\|\nabla C\|^2.
$$
所以最小值在 $\boldsymbol{a}=-g\nabla C$ 处取到，剩下的项就是定理[5.1](/notes/diffusion-rl/ch-05/#thm-hjb)的方程。

<strong>指数变换。</strong>令 $C=-\log H$，逐项求导：
$$
\partial_tC=-\partial_tH/H,\qquad
\nabla C=-\nabla H/H,
$$
$$
\Delta C=-\Delta H/H+\|\nabla H\|^2/H^2.
$$
将这些式子代入 HJB：
$$
-\frac{\partial_tH+{\boldsymbol{b}}_0\cdot\nabla H+\frac12g^2\Delta H}{H}
+\frac{g^2\|\nabla H\|^2}{2H^2}
-\frac{g^2\|\nabla H\|^2}{2H^2}=0.
$$
最后两个二次项相消，乘以 $-H$ 就是式 [(5.7)](/notes/diffusion-rl/ch-05/#eq-4-10)。

## H.6 Lean adjoint 的条件均值

<a id="appsec-lean"></a>

第[5.5](/notes/diffusion-rl/ch-05/#sec-4-6)节用到：在最优控制下，lean adjoint 的条件均值等于 $\nabla C$。

设 ${\boldsymbol{\psi}}=\nabla C$ 为最优剩余代价的状态梯度。下面 $({\boldsymbol{b}}_0\cdot\nabla){\boldsymbol{\psi}}$ 表示逐坐标沿漂移 ${\boldsymbol{b}}_0$ 求方向导数，$\Delta {\boldsymbol{\psi}}$ 对 ${\boldsymbol{\psi}}$ 的每个分量取 Laplacian。对式 [(5.6)](/notes/diffusion-rl/ch-05/#eq-4-9) 关于 ${\boldsymbol{z}}$ 求导：
$$
\partial_t{\boldsymbol{\psi}}+\boldsymbol{J}_{\boldsymbol{z}}{\boldsymbol{b}}_0^\top {\boldsymbol{\psi}}+({\boldsymbol{b}}_0\cdot\nabla){\boldsymbol{\psi}}
+\frac12g^2\Delta {\boldsymbol{\psi}}-g^2(\nabla^2C){\boldsymbol{\psi}}=0.
$$
因为 ${\boldsymbol{a}}^\star=-g{\boldsymbol{\psi}}$，最后一个项可以并入受控漂移：

<a id="eq-4-22"></a>
$$
{\boldsymbol{\psi}}
=-\boldsymbol{J}_{\boldsymbol{z}}{\boldsymbol{b}}_0^\top {\boldsymbol{\psi}},
\qquad {\boldsymbol{\psi}}({\boldsymbol{z}},1)=\nabla\Phi({\boldsymbol{z}}).
\qquad(H.5)
$$
右边只含参考漂移的 Jacobian。在最优轨迹上对式 [(5.18)](/notes/diffusion-rl/ch-05/#eq-4-21) 取条件期望，其均值满足同一个线性反向方程与终端条件，所以两者相等。

## H.7 ART：速度差在正负分支中的贡献

<a id="appsec-art-branch"></a>

第[6.4](/notes/diffusion-rl/ch-06/#sec-6-1)节算出 NFT 的下降方向为 $2\boldsymbol{g}_r+(2\tilde r-1)\boldsymbol{\delta}$。单独看正、负分支，去掉相同正系数后分别得到
$$
{\boldsymbol{F}}_+=\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[r({\boldsymbol{u}}-{\boldsymbol{v}}_{\mathrm{old}})]={\boldsymbol{g}}_r+{\tilde r}{\boldsymbol{\delta}},
$$
<a id="eq-6-4"></a>
$$
{\boldsymbol{F}}_-=-\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[(1-r)({\boldsymbol{u}}-{\boldsymbol{v}}_{\mathrm{old}})]
={\boldsymbol{g}}_r-(1-{\tilde r}){\boldsymbol{\delta}}.
\qquad(H.6)
$$
两支都贡献 ${\boldsymbol{g}}_r$，对速度差的贡献则相反。相加后剩下 $(2{\tilde r}-1){\boldsymbol{\delta}}$。

> <strong>算例：全局中心化不等于条件中心化</strong>
>
> 全局 reward 中心化与这里的条件中心化不同。取两个等概率状态，$\tilde r_1=0.8,\tilde r_2=0.2$，则整体 goodness 的平均为 $1/2$，$2r-1$ 的平均为零。若一维速度差 $\delta_1=1,\delta_2=-1$，剩余项 $(2\tilde r-1)\delta$ 的平均却是
>
> 
$$
\frac12[(2\cdot0.8-1)\cdot1+(2\cdot0.2-1)\cdot(-1)]=0.6.
$$
>
> 原因是 goodness 均值和 gap 在不同状态上相关。这个计算说明，检查更新时需要看条件于训练状态的统计量。

## H.8 ART 的 trust-region 代理

<a id="appsec-art-trust"></a>

为了衡量当前预测偏离旧预测的程度，ART 还为 ODE 状态配置一个参考高斯转移尺度。设代理均值差为 $\Delta{\boldsymbol{\mu}}=h(1+\varsigma){\boldsymbol{d}}$，代理方差为 $g^2h\boldsymbol{I}_d$，按维数归一化的量为

<a id="eq-6-14"></a>
$$
m({\boldsymbol{y}},t)=\frac{\|\Delta{\boldsymbol{\mu}}\|^2}{2dg^2h}
=\frac{h(1+\varsigma)^2}{2dg^2}\|{\boldsymbol{d}}\|^2.
\qquad(H.7)
$$
这个量用参考高斯转移的方差对均值变化归一化，作为 trust-region proxy。当前 loss 对输出的下降方向是 ${\boldsymbol{G}}_c-{\boldsymbol{d}}$，沿此方向，预测差的平方范数变化率为
$$
\left.\frac d{d\alpha}\frac12\|{\boldsymbol{d}}+\alpha({\boldsymbol{G}}_c-{\boldsymbol{d}})\|^2\right|_0
={\boldsymbol{d}}^\top({\boldsymbol{G}}_c-{\boldsymbol{d}}).
$$
这里的 $\alpha$ 仅表示沿 ${\boldsymbol{G}}_c-{\boldsymbol{d}}$ 试探移动的标量距离。$m({\boldsymbol{y}},t)$ 是每个坐标平均后的高斯 KL 代理值。所以当 $m$ 超过设定的正阈值且该内积为正时，更新会进一步增大当前预测与旧预测的距离，此时令二元权重 mask 为 0，其余情况令 mask 为 1；内积为负时，这个距离减小。结合 [ART](https://arxiv.org/abs/2610.12572v1)（§4.2–4.3） 的噪声时间权重，在本文生成时间下可写为 $w=(1-t)\operatorname{sg}(\text{mask})$。

## H.9 ART：参数共享的影响

<a id="appsec-art-shared"></a>

第[6.4](/notes/diffusion-rl/ch-06/#sec-6-1)节的迭代把速度输出当作可直接更新的变量。实际训练改变的是共享网络参数，因此一个状态上的梯度也会影响其他状态。我们用网络 Jacobian 计算这一影响。

记 $\boldsymbol{J}_\omega=\partial_{\boldsymbol{\theta}}\boldsymbol{v}_{\boldsymbol{\theta}}(\omega)$，其中 $\omega=(\boldsymbol{y},t,c)$ 汇集一次网络调用的输入。$\boldsymbol{J}_\omega$ 是 $d\times n_\theta$ 矩阵，$\boldsymbol{F}(\omega)$ 是 loss 对速度输出的负梯度，$\alpha$ 是参数学习率；$\mathbb E_\omega$ 按训练输入的分布取平均。参数更新为
$$
\Delta{\boldsymbol{\theta}}=\alpha\mathbb E_\omega[\boldsymbol{J}_\omega^\top \boldsymbol{F}(\omega)].
$$
在另一个输入 $\omega'$ 上，一阶输出变化为

<a id="eq-6-15"></a>
$$
\Delta\boldsymbol{v}(\omega')=\boldsymbol{J}_{\omega'}\Delta{\boldsymbol{\theta}}
=\alpha\mathbb E_\omega[\boldsymbol{J}_{\omega'}\boldsymbol{J}_\omega^\top \boldsymbol{F}(\omega)].
\qquad(H.8)
$$
矩阵 $\boldsymbol{J}_{\omega'}\boldsymbol{J}_\omega^\top$ 决定输入 $\omega$ 上的训练怎样改变输入 $\omega'$ 上的输出。

> <strong>算例：两个状态的梯度抵消</strong>
>
> 一维参数在两个状态上的 Jacobian 为 $J_1=1,\ J_2=-1$，两处输出的下降方向均为 $1$，等权平均的参数更新为 $\alpha(1-1)/2=0$：两个状态都想让输出变大，参数却不动。

再看将当前预测拉回旧预测的部分。在旧参数附近，$\boldsymbol{d}(\omega)\approx \boldsymbol{J}_\omega\Delta\boldsymbol{\theta}$。惩罚预测偏离旧预测的 loss $\mathbb E_\omega\|\boldsymbol{d}(\omega)\|^2/2$ 的梯度近似为

<a id="eq-6-16"></a>
$$
\mathbb E_\omega[\boldsymbol{J}_\omega^\top \boldsymbol{J}_\omega]\Delta{\boldsymbol{\theta}}.
\qquad(H.9)
$$
其中 $\mathbb E_\omega[\boldsymbol{J}_\omega^\top \boldsymbol{J}_\omega]$ 半正定，负梯度会减小参数改变量在该矩阵正特征值方向上的分量。reward 对应的向量乘各状态的 Jacobian 后，得到的参数梯度可能相互抵消；二次项对应的矩阵是半正定的，对不同状态取平均后仍然半正定。这样就能理解，为什么输出空间看似不大的恢复项，也可能显著影响共享网络的训练。

> <strong>要点：恢复项的参数梯度是半正定矩阵，reward 项的参数梯度可以相互抵消</strong>
>
> reward 方向经各状态的 Jacobian 转置后相加，不同状态的贡献可能抵消；把预测拉回旧预测的二次项对应 $\mathbb E_\omega[\boldsymbol{J}_\omega^\top \boldsymbol{J}_\omega]$，平均后仍半正定，不会抵消。所以 ART 用附录[H.8](#appsec-art-trust)的代理在二次项变大时停止相应状态的更新。
