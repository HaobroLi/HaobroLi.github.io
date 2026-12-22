---
book: "diffusion-rl"
order: 13
title: "第 C 章 三个 mode 下的条件 reward 与 value gradient"
group: "appendix"
prevSlug: "app-b"
prevTitle: "第 B 章 高斯条件均值与条件方差"
nextSlug: "app-d"
nextTitle: "第 D 章 一个带数值的 NFT 与 AWM 条件更新"
---

<a id="app-B"></a>

我们在同一个带噪状态下计算平均 reward 与 value gradient。先在每个 mode 内积分，再按 mode 的后验概率加权。

固定时间 $t$ 和状态 ${\boldsymbol{z}}$，简写 ${\boldsymbol{\mu}}_j={\boldsymbol{\mu}}_{j,t}({\boldsymbol{z}})$、$\nu=\nu_t$。它们分别是该 mode 下干净样本的条件均值和每个坐标的条件方差，式 [(A.12)](#eq-1-12)与式 [(A.13)](#eq-1-13)给出 mode $j$ 内干净样本的后验 $q_t({\boldsymbol{x}}\mid {\boldsymbol{z}},j)=\mathcal N({\boldsymbol{x}};{\boldsymbol{\mu}}_j,\nu \boldsymbol{I}_d)$；不指定 mode 的后验 $q_t(\boldsymbol{x}\mid\boldsymbol{z})$ 是它们按 mode 后验概率 $\gamma_j$ 的混合。$\boldsymbol{x}_R=(2.5,0.7)$ 是偏离各 mode 中心的 reward 最大值点，$\ell$ 是 reward 的宽度，reward 为
$$
R({\boldsymbol{x}})=\exp[-\|{\boldsymbol{x}}-\boldsymbol{x}_R\|^2/(2\ell^2)].
$$
要计算 $\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z},j)}[R]$，把 reward 与高斯后验密度相乘。指数中有
$$
\frac{\|{\boldsymbol{x}}-{\boldsymbol{\mu}}_j\|^2}{\nu}+\frac{\|{\boldsymbol{x}}-\boldsymbol{x}_R\|^2}{\ell^2}.
$$
定义
$$
\widetilde\nu=\left(\frac1\nu+\frac1{\ell^2}\right)^{-1}
=\frac{\nu\ell^2}{\nu+\ell^2},
\qquad
\widetilde{\boldsymbol{\mu}}_j=\widetilde\nu\left(\frac{{\boldsymbol{\mu}}_j}\nu+\frac{\boldsymbol{x}_R}{\ell^2}\right)
=\frac{\ell^2{\boldsymbol{\mu}}_j+\nu \boldsymbol{x}_R}{\ell^2+\nu}.
$$
这里 $\widetilde{\boldsymbol{\mu}}_j$ 与 $\widetilde\nu$ 分别是乘上 reward 权重后、高斯项重新归一化所得的均值与每个坐标的方差。展开两边可以核对配方恒等式

<a id="eq-B-1"></a>
$$
\frac{\|{\boldsymbol{x}}-{\boldsymbol{\mu}}_j\|^2}{\nu}+\frac{\|{\boldsymbol{x}}-\boldsymbol{x}_R\|^2}{\ell^2}
=\frac{\|{\boldsymbol{x}}-\widetilde{\boldsymbol{\mu}}_j\|^2}{\widetilde\nu}
+\frac{\|{\boldsymbol{\mu}}_j-\boldsymbol{x}_R\|^2}{\nu+\ell^2}.
\qquad(C.1)
$$
积分第一项的高斯核，并保留原后验的归一化系数 $(2\pi\nu)^{-d/2}$，得到

<a id="eq-B-2"></a>
$$
\begin{aligned}
\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z},j)}[R]
&=\frac{(2\pi\widetilde\nu)^{d/2}}{(2\pi\nu)^{d/2}}
\exp\left[-\frac{\|{\boldsymbol{\mu}}_j-\boldsymbol{x}_R\|^2}{2(\ell^2+\nu)}\right]\\
&=\left(\frac{\ell^2}{\ell^2+\nu}\right)^{d/2}
\exp\left[-\frac{\|{\boldsymbol{\mu}}_j-\boldsymbol{x}_R\|^2}{2(\ell^2+\nu)}\right].
\end{aligned}
\qquad(C.2)
$$
例[1](/notes/diffusion-rl/ch-00/#ex-three-modes)是二维，所以前面的幂次为 1。再乘一个 ${\boldsymbol{x}}$ 积分，归一化后的高斯一阶矩就是 $\widetilde{\boldsymbol{\mu}}_j$，因此

<a id="eq-B-3"></a>
$$
\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z},j)}[{\boldsymbol{x}}R]
=\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z},j)}[R]\,\widetilde{\boldsymbol{\mu}}_j.
\qquad(C.3)
$$
使用 mode 后验权重 $\gamma_j({\boldsymbol{z}},t)$ 对三个 mode 求平均。$V_f=\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[R({\boldsymbol{x}})]$ 是当前状态上的平均 reward，$\bar {\boldsymbol{x}}=\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[{\boldsymbol{x}}]$ 是干净样本条件均值，$M_{{\boldsymbol{x}}R}=\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[{\boldsymbol{x}}R({\boldsymbol{x}})]$ 是 reward 加权的一阶矩：
$$
V_f({\boldsymbol{z}},t)=\sum_j\gamma_j\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z},j)}[R],
$$
$$
\bar {\boldsymbol{x}}({\boldsymbol{z}},t)=\sum_j\gamma_j{\boldsymbol{\mu}}_j,
\qquad
M_{{\boldsymbol{x}}R}({\boldsymbol{z}},t)=\sum_j\gamma_j\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z},j)}[R]\widetilde{\boldsymbol{\mu}}_j.
$$
条件协方差就是
$$
\operatorname{Cov}(R,{\boldsymbol{x}}\mid {\boldsymbol{z}},t)=M_{{\boldsymbol{x}}R}-V_f\bar {\boldsymbol{x}},
$$
从而

<a id="eq-B-4"></a>
$$
\nabla_{\boldsymbol{z}}V_f({\boldsymbol{z}},t)=\frac{t}{(1-t)^2}(M_{{\boldsymbol{x}}R}-V_f\bar {\boldsymbol{x}}).
\qquad(C.4)
$$
这些量都由有限求和与指数运算得到。取同一个位置 ${\boldsymbol{z}}=(0.4,0.1)$，在三个时间计算：

4pt

| <a id="tab-mode-statistics"></a>|                                   |                           |                                 |
|:---------------------------------|:----------------------------------|:--------------------------|:--------------------------------|
| <strong>时间 $t$</strong>                     | <strong>基础速度 ${\boldsymbol{v}}_f$</strong> | <strong>条件平均 reward $V_f$</strong> | <strong>value gradient $\nabla V_f$</strong> |
| <strong>时间 $t$</strong>                     | <strong>基础速度 ${\boldsymbol{v}}_f$</strong> | <strong>条件平均 reward $V_f$</strong> | <strong>value gradient $\nabla V_f$</strong> |
|                                  | $(-0.08312,0.72424)$              |                           | $(0.11611,-0.03694)$            |
|                                  | $(2.22711,0.58190)$               |                           | $(0.48049,-0.22799)$            |
|                                  | $(2.97603,-0.02853)$              |                           | $(0.27256,0.07727)$             |

例[1](/notes/diffusion-rl/ch-00/#ex-three-modes)在固定状态下的条件统计

在 $t=0.20$、${\boldsymbol{z}}=(0.4,0.1)$ 处，基础速度的第二坐标为 $0.72424$，与中心 ${\boldsymbol{m}}_3=(0,2)$ 的分量参与条件平均有关。value gradient 为 $(0.11611,-0.03694)$：保持时间不变，小幅增大状态的第一坐标、减小第二坐标，会提高这里的条件平均 reward。基础速度决定无 reward 优化时的状态更新，value gradient 则描述条件平均 reward 对状态的局部导数；它本身不是各 mode 概率的改变量。

同一个坐标在不同时间代表不同的不确定性，因此表[C.1](#tab-mode-statistics)中的 $V_f$ 没有单调关系。$t=0.8$ 时，${\boldsymbol{z}}=(0.4,0.1)$ 距离带噪分量中心 $t{\boldsymbol{m}}_j$ 较远，且此时分量方差 $C_t$ 较小，其密度约为 $9.99\times10^{-4}$；条件 reward 是在这个较少出现的状态下计算的。

同一组条件矩还可以用来核对 score。我们分别对混合密度求导、从速度参数化换元，并与数值差分比较。

混合密度为 $p_t({\boldsymbol{z}})=\sum_j\pi_j\mathcal N({\boldsymbol{z}};t{\boldsymbol{m}}_j,C_t\boldsymbol{I}_d)$。直接对其求导：

<a id="eq-B-5"></a>
$$
\nabla\log p_t({\boldsymbol{z}})
=\sum_j\gamma_j({\boldsymbol{z}},t)\frac{t{\boldsymbol{m}}_j-{\boldsymbol{z}}}{C_t}.
\qquad(C.5)
$$
另一方面，先用式 [(A.14)](#eq-1-14) 计算 ${\boldsymbol{v}}_f$，再算 $(t{\boldsymbol{v}}_f-{\boldsymbol{z}})/(1-t)$，也应得到相同结果。核查脚本使用第三种方式：对 $\log p_t({\boldsymbol{z}})$ 做中心有限差分，再与这两种解析表示比较。对 reward value 也以相同方式检验式 [(C.4)](#eq-B-4)。这比单纯重写同一公式更能检查符号和时间系数。
