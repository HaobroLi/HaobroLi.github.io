---
book: "diffusion-rl"
order: 14
title: "第 D 章 一个带数值的 NFT 与 AWM 条件更新"
group: "appendix"
prevSlug: "app-c"
prevTitle: "第 C 章 三个 mode 下的条件 reward 与 value gradient"
nextSlug: "app-e"
nextTitle: "第 E 章 直接计算一次高斯策略更新"
---

<a id="app-C"></a>

固定重新加噪的训练状态 $(\boldsymbol{z},t)$，下表给出条件速度 target ${\boldsymbol{u}}$ 及 goodness $r$ 的分布。以下期望均条件于该状态。

4pt

| <strong>条件概率</strong> | <strong>${\boldsymbol{u}}$</strong> | <strong>goodness $r$</strong> |
|:-------------|:-----------------------|:-----------------|
| <strong>条件概率</strong> | <strong>${\boldsymbol{u}}$</strong> | <strong>goodness $r$</strong> |
|              | $(-1,0.5)$             |                  |
|              | $(0.3,-0.7)$           |                  |
|              | $(1.2,0.8)$            |                  |

取旧预测 ${\boldsymbol{v}}_{\mathrm{old}}=(0.25,-0.1)$、分支系数 $\beta=0.7$。先算平均 target ${\boldsymbol{v}}_f$、平均 goodness ${\tilde r}$ 及速度差 ${\boldsymbol{\delta}}$：
$$
{\boldsymbol{v}}_f=0.2(-1,0.5)+0.3(0.3,-0.7)+0.5(1.2,0.8)=(0.49,0.29),
$$
$$
{\tilde r}=0.2\cdot0.1+0.3\cdot0.9+0.5\cdot0.6=0.59,
\qquad {\boldsymbol{\delta}}={\boldsymbol{v}}_f-{\boldsymbol{v}}_{\mathrm{old}}=(0.24,0.39).
$$
再算 reward 加权一阶矩：
$$
\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[r{\boldsymbol{u}}]=(0.421,0.061),\qquad
{\tilde r}{\boldsymbol{v}}_f=(0.2891,0.1711),
$$
$$
{\boldsymbol{g}}_r=\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[r{\boldsymbol{u}}]-{\tilde r}{\boldsymbol{v}}_f=(0.1319,-0.1101).
$$
于是 covariance 部分与 gap 部分分别为
$$
2{\boldsymbol{g}}_r=(0.2638,-0.2202),
$$
$$
(2{\tilde r}-1){\boldsymbol{\delta}}=0.18(0.24,0.39)=(0.0432,0.0702).
$$
两者相加：

<a id="eq-C-1"></a>
$$
{\boldsymbol{F}}=\mathbb E_{\boldsymbol{x}\sim q_t(\cdot\mid\boldsymbol{z})}[(2r-1)({\boldsymbol{u}}-{\boldsymbol{v}}_{\mathrm{old}})]=(0.307,-0.150).
\qquad(D.1)
$$
这里 ${\boldsymbol{F}}$ 是去掉常数系数后的条件更新方向，${\boldsymbol{d}}={\boldsymbol{v}}_{\boldsymbol{\theta}}-{\boldsymbol{v}}_{\mathrm{old}}$ 是当前输出相对旧输出的位移。在旧模型处，NFT 输出下降梯度为 $2\beta {\boldsymbol{F}}=(0.4298,-0.21)$。其条件回归最优位移为
$$
{\boldsymbol{d}}^\star={\boldsymbol{F}}/\beta=(0.438571,-0.214286),
$$
因此条件最优预测为 $(0.688571,-0.314286)$。

如果 AWM 使用同一个 $A=2r-1$、$w=1$，条件 advantage 均值是 $q_A=0.18$。损失对 ${\boldsymbol{d}}$ 的相关部分为
$$
L_{\mathrm{AWM}}({\boldsymbol{d}})=0.18\|{\boldsymbol{d}}\|^2-2{\boldsymbol{d}}^\top(0.307,-0.150)+\text{常数}.
$$
条件最优位移则是

<a id="eq-C-2"></a>
$$
{\boldsymbol{d}}^\star_{\mathrm{AWM}}={\boldsymbol{F}}/0.18=(1.705556,-0.833333).
\qquad(D.2)
$$
初始下降方向只差正比例系数；AWM 与 NFT 的二次项系数不同，所以最优位移不同。

如果把旧预测改为理想 ${\boldsymbol{v}}_f$，则 ${\boldsymbol{\delta}}=0$，${\boldsymbol{F}}$ 变成 $2{\boldsymbol{g}}_r$。同一个例子因此还能独立检验 consistency 项：更换旧预测只改变速度差对应的部分，条件 covariance 保持原值。
