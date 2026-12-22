---
book: "diffusion-rl"
order: 12
title: "第 B 章 高斯条件均值与条件方差"
group: "appendix"
prevSlug: "app-a"
prevTitle: "第 A 章 Flow Matching 与采样公式的补充推导"
nextSlug: "app-c"
nextTitle: "第 C 章 三个 mode 下的条件 reward 与 value gradient"
---

<a id="app-A"></a>

设 $(\boldsymbol{x},\boldsymbol{z})$ 联合高斯，联合密度为 $p(\boldsymbol{x},\boldsymbol{z})$。我们要在观测到 $\boldsymbol{z}$ 后预测 $\boldsymbol{x}$；正文中 $\boldsymbol{x}$ 是干净样本，$\boldsymbol{z}$ 是带噪状态。记均值向量 $\boldsymbol{\mu}_{\boldsymbol{x}}=\mathbb E_{\boldsymbol{x}\sim p}[\boldsymbol{x}]$、$\boldsymbol{\mu}_{\boldsymbol{z}}=\mathbb E_{\boldsymbol{z}\sim p}[\boldsymbol{z}]$，协方差矩阵 $\boldsymbol{\Sigma}_{\boldsymbol{z}\boldsymbol{z}}=\operatorname{Cov}(\boldsymbol{z})$、$\boldsymbol{\Sigma}_{\boldsymbol{x}\boldsymbol{x}}=\operatorname{Cov}(\boldsymbol{x})$，交叉协方差

$$\boldsymbol{\Sigma}_{\boldsymbol{x}\boldsymbol{z}}=\mathbb E_{(\boldsymbol{x},\boldsymbol{z})\sim p}[(\boldsymbol{x}-\boldsymbol{\mu}_{\boldsymbol{x}})(\boldsymbol{z}-\boldsymbol{\mu}_{\boldsymbol{z}})^\top],\qquad
\boldsymbol{\Sigma}_{\boldsymbol{z}\boldsymbol{x}}=\boldsymbol{\Sigma}_{\boldsymbol{x}\boldsymbol{z}}^\top.$$ 当 $\boldsymbol{\Sigma}_{\boldsymbol{z}\boldsymbol{z}}$ 可逆时，式 [(A.12)](#eq-1-12)使用的条件均值公式可以通过“减去可由 $\boldsymbol{z}$ 解释的部分”直接推导。用矩阵 $\boldsymbol{B}$ 将观测 $\boldsymbol{z}$ 的偏移映射为对 $\boldsymbol{x}$ 偏移的预测，用向量 $\boldsymbol{r}$ 表示减去这部分预测后的残差：

$$\boldsymbol{B}=\boldsymbol{\Sigma}_{\boldsymbol{x}\boldsymbol{z}}\boldsymbol{\Sigma}_{\boldsymbol{z}\boldsymbol{z}}^{-1},\qquad
\boldsymbol{r}=\boldsymbol{x}-\boldsymbol{\mu}_{\boldsymbol{x}}-\boldsymbol{B}(\boldsymbol{z}-\boldsymbol{\mu}_{\boldsymbol{z}}).$$

计算 $\boldsymbol{r}$ 与 $\boldsymbol{z}$ 的协方差：

$$\operatorname{Cov}(\boldsymbol{r},\boldsymbol{z})
=\boldsymbol{\Sigma}_{\boldsymbol{x}\boldsymbol{z}}-\boldsymbol{B}\boldsymbol{\Sigma}_{\boldsymbol{z}\boldsymbol{z}}=\boldsymbol{0}.$$

$\boldsymbol{r}$ 与 $\boldsymbol{z}$ 仍然联合高斯。联合高斯在交叉协方差为零时密度分解，所以两者独立。又因为 $\mathbb E_{p}[\boldsymbol{r}]=\boldsymbol{0}$，给定 $\boldsymbol{z}$ 后残差的条件均值仍为零：$\mathbb E_{\boldsymbol{x}\sim p(\cdot\mid\boldsymbol{z})}[\boldsymbol{r}]=\boldsymbol{0}$。由 $\boldsymbol{x}=\boldsymbol{\mu}_{\boldsymbol{x}}+\boldsymbol{B}(\boldsymbol{z}-\boldsymbol{\mu}_{\boldsymbol{z}})+\boldsymbol{r}$，得到

<a id="eq-A-1"></a>

$$\mathbb E_{\boldsymbol{x}\sim p(\cdot\mid\boldsymbol{z})}[\boldsymbol{x}]
=\boldsymbol{\mu}_{\boldsymbol{x}}+\boldsymbol{\Sigma}_{\boldsymbol{x}\boldsymbol{z}}\boldsymbol{\Sigma}_{\boldsymbol{z}\boldsymbol{z}}^{-1}(\boldsymbol{z}-\boldsymbol{\mu}_{\boldsymbol{z}}).
\qquad(B.1)$$

给定 $\boldsymbol{z}$ 后只有残差 $\boldsymbol{r}$ 仍然随机，因此条件协方差等于 $\operatorname{Cov}(\boldsymbol{r})$。展开四项：

$$\operatorname{Cov}(\boldsymbol{r})
=\boldsymbol{\Sigma}_{\boldsymbol{x}\boldsymbol{x}}-\boldsymbol{B}\boldsymbol{\Sigma}_{\boldsymbol{z}\boldsymbol{x}}-\boldsymbol{\Sigma}_{\boldsymbol{x}\boldsymbol{z}}\boldsymbol{B}^\top+\boldsymbol{B}\boldsymbol{\Sigma}_{\boldsymbol{z}\boldsymbol{z}}\boldsymbol{B}^\top.$$

后面三项中，两项为负、一项为正，都是同一个矩阵，故

<a id="eq-A-2"></a>

$$\operatorname{Cov}(\boldsymbol{x}\mid\boldsymbol{z})
=\boldsymbol{\Sigma}_{\boldsymbol{x}\boldsymbol{x}}-\boldsymbol{\Sigma}_{\boldsymbol{x}\boldsymbol{z}}\boldsymbol{\Sigma}_{\boldsymbol{z}\boldsymbol{z}}^{-1}\boldsymbol{\Sigma}_{\boldsymbol{z}\boldsymbol{x}}.
\qquad(B.2)$$

在线性插值的一个 mode 内，$\boldsymbol{\Sigma}_{\boldsymbol{x}\boldsymbol{x}}=s^2\boldsymbol{I}_d$、$\boldsymbol{\Sigma}_{\boldsymbol{x}\boldsymbol{z}}=ts^2\boldsymbol{I}_d$、$\boldsymbol{\Sigma}_{\boldsymbol{z}\boldsymbol{z}}=C_t\boldsymbol{I}_d$，逐项代入就得到附录[A](#app-J)中的式 [(A.12)](#eq-1-12)–[(A.13)](#eq-1-13)。在 AWM 的两步加噪链中，以 $\boldsymbol{z}_a$ 为预测对象、$\boldsymbol{z}_b$ 为观测，换成 $\boldsymbol{\Sigma}_{\boldsymbol{z}_a\boldsymbol{z}_b}=\kappa b_{t_a}^2\boldsymbol{I}_d$，同一个公式就给出正文式 [(6.17)](manuscript.md#eq-5-10)。

<span style="color: #B52B2B;">在这个联合高斯例子中，给定观测后，条件均值已经确定，只有与观测独立的残差仍在波动。构造梯度估计时，对这部分残差取条件平均，可以保留原来的平均梯度，同时减少随机波动。</span>
