---
book: "diffusion-theory"
order: 11
title: "第11章：高斯混合算例与实验对照"
group: "chapter"
prevSlug: "09-stochastic-bridges"
prevTitle: "第10章：统一视角与延伸：stochastic interpolants 与 Schrödinger Bridge"
nextSlug: "11-discrete-diffusion"
nextTitle: "第12章：离散状态空间：离散 diffusion 与离散 Flow Matching"
---

[上一章末尾](/notes/diffusion-theory/09-stochastic-bridges/#sec-ch10-open-problems)留下两个问题：前面的推导能否被数值复现；模型出错时，误差来自网络、求解器还是参数化。回答它们需要一个能写出解析场的任务。单 Gaussian 的轨迹是解析直线，太简单；三分量高斯混合在任意时刻的边缘密度、score 与条件均值仍有闭式，生成轨迹却要数值积分。于是可以先用解析场单独检验求解器，再换成训练出的网络测量逼近误差，最后比较 $v$-pred、$x$-pred、ε-pred 三种输出头。

前文已用一维算例讲清机制：[第 4 章的两点数据](/notes/diffusion-theory/04-learning-the-flow/)、[第 6 章的 Euler/Heun 步数表](/notes/diffusion-theory/06-sampling-and-error/#sec-euler-heun-steps)、[第 7 章的 CFG 算例](/notes/diffusion-theory/06b-conditional-guidance/#sec-cg-gauss-example)。本章在二维混合上做数值核对：§1 推导解析场，§2 是需要训练网络的三项实验，§3 是只用解析场的三项实验，§4 列出可继续做的对照。验证脚本与编译说明见[验证范围与编译方法](verification.md)。

<a id="sec-1"></a>

<a id="sec-mixture-task"></a>

## 1. 统一任务、解析场与误差指标

我们先定义目标数据分布与先验分布，并推导线性插值路径下各时刻的解析边缘密度、score 与速度场。实验代码采用二维空间 $\mathbb R^2$ 上的三分量高斯混合分布作为目标数据分布 $P_{\mathrm{data}}$：用 $\pi_k$ 表示第 $k$ 个分量的混合权重，$\boldsymbol m_k\in\mathbb R^2$ 表示第 $k$ 个分量的均值中心，$\sigma_k>0$ 表示该分量在每个坐标上的标准差；先验噪声分布 $P_0$ 取二维标准高斯分布 $\mathcal N(\boldsymbol0,\boldsymbol I_2)$。具体参数设定为：

<a id="eq-19"></a>
<a id="eq-20"></a>

$$
\begin{gathered}
(\pi_1,\pi_2,\pi_3)=(0.3,0.4,0.3),\\
\boldsymbol{m}_1=(-2,0)^\top,\quad
\boldsymbol{m}_2=(2,0)^\top,\quad
\boldsymbol{m}_3=(0,2.5)^\top,\\
\sigma_1=\sigma_2=\sigma_3=0.35,\qquad
P_0=\mathcal N(\boldsymbol{0},\boldsymbol{I}_2).
\end{gathered}
$$
每个分量的标准差 $\sigma_k=0.35$ 保证了末端数据密度处处光滑且大于零；由于三个中心 $\boldsymbol m_1,\boldsymbol m_2,\boldsymbol m_3$ 之间的距离显著大于 $\sigma_k$，该混合分布在二维平面上形成了三个清晰分离的局部密度峰（mode）。下文推导固定采用独立端点耦合（independent coupling）与线性插值路径 $\boldsymbol z_t=(1-t)\boldsymbol e+t\boldsymbol x$；在数值实现中，分量后验权重通过 `logsumexp` 在对数域计算，以保持尾部低密度区域的数值稳定性。

<a id="fig-three-modes"></a>



![统一三分量 Gaussian mixture 任务。圆点是 600 个固定噪声经过解析速度场与 256 步 Heun 后的样本；青色曲线是解析密度等高线。颜色按当前位置最近的分量中心划分，不表示训练配对；seed = 20261018。](/notes-assets/diff_theory/figures/three_modes.png)

[样本与密度对照图](#fig-three-modes)展示了 $600$ 个初始高斯噪声点沿解析速度场经 $256$ 步 Heun 求解器积分到 $t=1$ 后的样本位置及目标分布的解析等高线。以解析速度场作为基准，可以在不含神经网络近似误差的条件下单独检验数值积分器的精度。

<a id="sec-2"></a>

下面我们在一般维数 $d$ 与 $K$ 个高斯分量的记号下推导上述解析场。设离散随机变量 $j\in\{1,\ldots,K\}$ 表示混合分量的索引，其先验概率为 $\Pr\{j=k\}=\pi_k$；给定 $j=k$ 时，数据样本服从 $\boldsymbol x\mid(j=k)\sim\mathcal N(\boldsymbol m_k,\sigma_k^2\boldsymbol I_d)$。因此目标数据密度为：

<a id="eq-1"></a>

$$
p_{\mathrm{data}}(\boldsymbol{x})=\sum_{k=1}^K\pi_k\mathcal N(\boldsymbol{x};\boldsymbol{m}_k,\sigma_k^2\boldsymbol{I}_d),
\qquad \pi_k>0,\quad\sum_{k=1}^K\pi_k=1,\quad \sigma_k>0.
$$
抽取独立于 $(\boldsymbol x,j)$ 的标准正态噪声 $\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$，则 $(\boldsymbol e,\boldsymbol x,j)$ 的联合密度为 $q(\boldsymbol e,\boldsymbol x,j)=p_0(\boldsymbol e)\pi_j\mathcal N(\boldsymbol x;\boldsymbol m_j,\sigma_j^2\boldsymbol I_d)$（混合权重 $\pi_k$ 沿用惯例，不是配对）。在线性插值 $\boldsymbol z_t=(1-t)\boldsymbol e+t\boldsymbol x$ 下，给定分量索引 $j=k$ 时，$\boldsymbol z_t$ 是两个独立高斯向量的线性组合，因此仍服从各向同性的高斯分布：

<a id="eq-2"></a>

$$
\boldsymbol{z}_t\mid j=k\sim\mathcal N(t\boldsymbol{m}_k,V_{k,t}\boldsymbol{I}_d),\qquad V_{k,t}=(1-t)^2+t^2\sigma_k^2.
$$
由于对所有 $t\in[0,1]$ 均有 $V_{k,t}>0$，对离散索引 $j$ 求边缘化即得到时刻 $t$ 处处光滑且严格为正的边缘密度函数 $p:[0,1]\times\mathbb R^d\to(0,\infty)$（简记 $p_t(\boldsymbol z):=p(t,\boldsymbol z)$）：

<a id="eq-3"></a>

$$
p_t(\boldsymbol{z})=\sum_{k=1}^K\pi_k\mathcal N(\boldsymbol{z};t\boldsymbol{m}_k,V_{k,t}\boldsymbol{I}_d).
$$
给定时刻 $t$ 的状态位置 $\boldsymbol z_t=\boldsymbol z$，由 Bayes 公式可求得该状态来自第 $k$ 个分量的后验概率（responsibility）$r_k(\boldsymbol z,t)=\Pr\{j=k\mid\boldsymbol z_t=\boldsymbol z\}$：

<a id="eq-4"></a>

$$
r_k(\boldsymbol{z},t)=\frac{\pi_k\mathcal N(\boldsymbol{z};t\boldsymbol{m}_k,V_{k,t}\boldsymbol{I}_d)}{p_t(\boldsymbol{z})}.
$$
对式 [(3)](#eq-3) 两端关于 $\boldsymbol z$ 求梯度并除以 $p_t(\boldsymbol z)$，即可将时刻 $t$ 的边缘 score $\boldsymbol s_t(\boldsymbol z)=\nabla_{\boldsymbol z}\log p_t(\boldsymbol z)$ 表示为各分量高斯 score 按后验权重 $r_k(\boldsymbol z,t)$ 的加权平均：

<a id="eq-5"></a>

$$
\boldsymbol{s}_t(\boldsymbol{z})
=\frac1{p_t(\boldsymbol{z})}\sum_{k=1}^K\pi_k\nabla_{\boldsymbol{z}}\mathcal N(\boldsymbol{z};t\boldsymbol{m}_k,V_{k,t}\boldsymbol{I}_d) =\sum_{k=1}^Kr_k(\boldsymbol{z},t)\left[-\frac{\boldsymbol{z}-t\boldsymbol{m}_k}{V_{k,t}}\right].
$$
同理，利用全期望公式先对固定分量 $j=k$ 求条件期望，再按后验概率 $r_k(\boldsymbol z,t)$ 求和，再将[单高斯条件速度公式](/notes/diffusion-theory/04-learning-the-flow/#sec-gaussian-regression)代入每个分量，即得到高斯混合分布的解析边缘速度场：

<a id="eq-6"></a>

$$
\boxed{\boldsymbol{v}_t(\boldsymbol{z})=\sum_{k=1}^Kr_k(\boldsymbol{z},t)
\left[\boldsymbol{m}_k+\frac{t\sigma_k^2-(1-t)}{V_{k,t}}(\boldsymbol{z}-t\boldsymbol{m}_k)\right].}
$$
按照完全相同的条件分解步骤，给定 $\boldsymbol z_t=\boldsymbol z$ 时干净数据 $\boldsymbol x$ 的条件期望（最优 $x$-pred）与初始噪声 $\boldsymbol e$ 的条件期望（最优 ε-pred）分别为：

<a id="eq-7"></a>

$$
\boldsymbol D_t(\boldsymbol z)=\sum_{k=1}^Kr_k(\boldsymbol{z},t)
\left[\boldsymbol{m}_k+\frac{t\sigma_k^2}{V_{k,t}}(\boldsymbol{z}-t\boldsymbol{m}_k)\right],
$$
<a id="eq-8"></a>

$$
\boldsymbol N_t(\boldsymbol z)=\sum_{k=1}^Kr_k(\boldsymbol{z},t)
\frac{1-t}{V_{k,t}}(\boldsymbol{z}-t\boldsymbol{m}_k).
$$
$\boldsymbol D_t$ 与 $\boldsymbol N_t$ 就是[第 4 章参数化转换](/notes/diffusion-theory/04-learning-the-flow/#eq-102)中的总体最优预测函数。将两式中第 $k$ 个分量的项直接相减，可得：

<a id="eq-9"></a>

$$
\boldsymbol{m}_k+\frac{t\sigma_k^2-(1-t)}{V_{k,t}}(\boldsymbol{z}-t\boldsymbol{m}_k),
$$
对所有分量按 $r_k(\boldsymbol z,t)$ 加权求和后，即验证了线性恒等式 $\boldsymbol{v}_t(\boldsymbol z)=\boldsymbol D_t(\boldsymbol z)-\boldsymbol N_t(\boldsymbol z)$ 以及内部时刻的 score 关系式 $\boldsymbol{s}_t(\boldsymbol z)=-\boldsymbol N_t(\boldsymbol z)/(1-t)$。

<a id="sec-3"></a>

下面我们进一步计算给定位置 $(\boldsymbol z,t)$ 时条件速度标签 $\boldsymbol u=\boldsymbol x-\boldsymbol e$ 的条件方差，从而得到 Flow Matching 原始训练损失中的不可约常数项 $C(\boldsymbol z,t)$。记第 $k$ 个分量内部的条件平均速度为：

<a id="eq-10"></a>

$$
\begin{gathered}
\boldsymbol{u}_k(\boldsymbol{z},t):=\mathbb E_{(\boldsymbol e,\boldsymbol x,j)\sim q}[\boldsymbol{u}\mid \boldsymbol{z}_t=\boldsymbol{z},j=k]
=\boldsymbol{m}_k+\frac{t\sigma_k^2-(1-t)}{V_{k,t}}(\boldsymbol{z}-t\boldsymbol{m}_k),\\
\boldsymbol{u}=\boldsymbol{x}-\boldsymbol{e}.
\end{gathered}
$$
由此，精确边缘速度场可简写为后验加权平均 $\boldsymbol v_t(\boldsymbol{z})=\sum_{k=1}^K r_k(\boldsymbol{z},t)\boldsymbol{u}_k(\boldsymbol{z},t)$。我们先在固定分量 $j=k$ 内计算 $\boldsymbol u$ 给定 $\boldsymbol z_t=\boldsymbol z$ 的条件协方差。由 $\boldsymbol e\sim\mathcal N(\boldsymbol0,\boldsymbol I_d)$ 与 $\boldsymbol x\mid(j=k)\sim\mathcal N(\boldsymbol m_k,\sigma_k^2\boldsymbol I_d)$ 的独立性，$\boldsymbol u=\boldsymbol x-\boldsymbol e$ 与 $\boldsymbol z_t=(1-t)\boldsymbol e+t\boldsymbol x$ 在第 $k$ 个分量内的协方差与交叉协方差分别为：

<a id="eq-11"></a>

$$
\operatorname{Cov}(\boldsymbol{u}\mid j=k)=(1+\sigma_k^2)\boldsymbol{I}_d,
$$
<a id="eq-12"></a>

$$
\operatorname{Cov}(\boldsymbol{u},\boldsymbol{z}_t\mid j=k)
=[t\sigma_k^2-(1-t)]\boldsymbol{I}_d=\frac12\frac{dV_{k,t}}{dt}\boldsymbol{I}_d.
$$
应用联合高斯分布的条件协方差公式，可得固定 $(\boldsymbol z_t=\boldsymbol z,j=k)$ 时 $\boldsymbol u$ 的条件协方差矩阵为：

<a id="eq-13"></a>

$$
\operatorname{Cov}(\boldsymbol{u}\mid \boldsymbol{z}_t=\boldsymbol{z},j=k)
=\left(1+\sigma_k^2-\frac{1}{4V_{k,t}}\Bigl(\frac{dV_{k,t}}{dt}\Bigr)^2\right)\boldsymbol{I}_d.
$$
通分并展开括号内的分子项：

<a id="eq-14"></a>

$$
\begin{aligned}
(1+\sigma_k^2)V_{k,t}-\frac14\Bigl(\frac{dV_{k,t}}{dt}\Bigr)^2
&=(1+\sigma_k^2)[(1-t)^2+t^2\sigma_k^2]
-[t\sigma_k^2-(1-t)]^2\\
&=\sigma_k^2(1-t)^2+t^2\sigma_k^2+2t\sigma_k^2(1-t)\\
&=\sigma_k^2[(1-t)+t]^2=\sigma_k^2.
\end{aligned}
$$
因此，单个分量 $j=k$ 内部的条件协方差简化为 $\frac{\sigma_k^2}{V_{k,t}}\boldsymbol{I}_d$，对 $d$ 个坐标求迹即得单分量内的条件方差之和为 $\frac{d\sigma_k^2}{V_{k,t}}$。为了求混合分布下的总条件方差，我们将标签偏差 $\boldsymbol u-\boldsymbol v_t(\boldsymbol z)$ 拆分为分量内偏差与分量间均值差两项：

<a id="eq-15"></a>

$$
\boldsymbol{u}-\boldsymbol v_t=(\boldsymbol{u}-\boldsymbol{u}_k)+(\boldsymbol{u}_k-\boldsymbol v_t).
$$
在固定 $(\boldsymbol{z}_t=\boldsymbol{z},j=k)$ 的条件下，第一项 $\boldsymbol u-\boldsymbol u_k(\boldsymbol z,t)$ 的条件均值为零，而第二项 $\boldsymbol u_k(\boldsymbol z,t)-\boldsymbol v_t(\boldsymbol z)$ 为确定性向量，因此两者的交叉内积在条件期望下为零：

<a id="eq-16"></a>

$$
\mathbb E_{(\boldsymbol e,\boldsymbol x,j)\sim q}[\|\boldsymbol{u}-\boldsymbol v_t\|^2\mid \boldsymbol{z}_t=\boldsymbol{z},j=k]
=\frac{d\sigma_k^2}{V_{k,t}}+\|\boldsymbol{u}_k-\boldsymbol v_t\|^2.
$$
再对离散分量索引 $j$ 按后验权重 $r_k(\boldsymbol z,t)$ 求期望，即得到给定 $\boldsymbol z_t=\boldsymbol z$ 时速度标签的总条件方差（不可约损失）：

<a id="eq-17"></a>

$$
\boxed{C(\boldsymbol{z},t):=\mathbb E_{(\boldsymbol e,\boldsymbol x,j)\sim q}[\|\boldsymbol{u}-\boldsymbol v_t(\boldsymbol{z})\|^2\mid \boldsymbol{z}_t=\boldsymbol{z}]
=\sum_{k=1}^Kr_k\left[\frac{d\sigma_k^2}{V_{k,t}}+\|\boldsymbol{u}_k-\boldsymbol v_t\|^2\right].}
$$
右端分成两种不确定性：第一项 $\sum_{k=1}^K r_k\frac{d\sigma_k^2}{V_{k,t}}$ 是已知样本属于第 $k$ 个高斯分量后，该分量内部起终点尚未唯一确定所带来的分量内方差；第二项 $\sum_{k=1}^K r_k\|\boldsymbol u_k-\boldsymbol v_t\|^2$ 则是当前状态 $\boldsymbol z$ 可能来自不同混合分量所带来的分量间速度方差。对于任意参数化速度网络 $\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)$，它在位置 $(\boldsymbol z,t)$ 处的条件期望 CFM 损失可分解为：

<a id="eq-18"></a>

$$
\mathbb E_{(\boldsymbol e,\boldsymbol x,j)\sim q}[\|\boldsymbol{v}_{\boldsymbol{\theta}}-\boldsymbol{u}\|^2\mid \boldsymbol{z}_t=\boldsymbol{z}]
=\|\boldsymbol{v}_{\boldsymbol{\theta}}(\boldsymbol{z},t)-\boldsymbol v_t(\boldsymbol{z})\|^2+C(\boldsymbol{z},t).
$$
有了解析场 $\boldsymbol v_t(\boldsymbol z)$，实验中可以直接计算模型场与解析场的均方误差 $\|\boldsymbol{v}_{\boldsymbol{\theta}}(\boldsymbol z,t)-\boldsymbol v_t(\boldsymbol z)\|^2$，而不必受困于较大且随时间变化的常数项 $C(\boldsymbol z,t)$。

<a id="sec-error-metrics"></a>

### 1.1. 将解析量用于区分误差来源

固定一条目标概率路径，记其精确边缘速度场为 $\boldsymbol v_t$，精确 ODE 从初始分布 $p_0$ 出发的解轨迹为 $\boldsymbol y^\star$；记神经网络学习到的速度场为 $\boldsymbol{v}_{\boldsymbol{\theta}}$，对应的精确连续 ODE 解为 $\boldsymbol{y}^{\boldsymbol{\theta}}$，经过有限步数值求解器从实际初始分布 $\widehat p_0$ 出发得到的离散轨迹为 $\hat{\boldsymbol{y}}$。利用上述解析量，我们可以将端到端生成过程中的六类不同量区分开来：

| 对象 | 衡量什么 | 常见误判 |
|---|---|---|
| CFM 原始标签 loss | 模型场误差加标签条件方差 | 低 loss 就意味着 coupling 或模型更好 |
| $\boldsymbol{v}_{\boldsymbol{\theta}}-\boldsymbol v_t$ | 学习场偏离正确边缘场 | 只比较输出空间误差，忽略有效权重 |
| $\boldsymbol{y}^{\boldsymbol{\theta}}-\boldsymbol{y}^\star$ | 连续动力学中模型误差的累积 | 认为局部 MSE 直接等于端点误差 |
| $\hat{\boldsymbol{y}}-\boldsymbol{y}^{\boldsymbol{\theta}}$ | 数值积分误差 | 提升 NFE 能修复所有模型偏差 |
| $\widehat p_0-p_0$ | 初始分布或截断端点不匹配 | 将起点偏差都归因于求解器 |
| 学生对教师的误差 | 蒸馏逼近误差 | 学生复现教师就等于复现真实数据 |

下一节我们利用这套解析基准，依次固定或替换数值求解器、速度网络与输出头参数化，定量测量各项误差的大小。

<a id="sec-completed-benchmark"></a>

## 2. 已完成的二维基准：分别检查数值积分、学习场和预测头

我们通过运行 [run_framework_benchmark.py](experiments/run_framework_benchmark.py) 对[上表中的误差来源](#sec-error-metrics)进行逐项实验测量；完整的训练曲线、各随机种子的测试误差及各 mode 的样本比例保存在 [framework_benchmark.json](experiments/framework_benchmark.json) 中，并由 [plot_framework.py](experiments/plot_framework.py) 绘制成图。实验统一采用第 1 节的三分量高斯混合分布，网络结构为包含两个宽度为 $48$ 的 SiLU 隐藏层的 MLP，使用 Adam 优化器（学习率 $0.002$，batch size 为 $256$）训练 $3000$ 步；每组实验在三个独立随机种子（`20261030`、`20261031`、`20261032`）下重复运行，环境为 CPU 与 PyTorch 2.12.0。下文报告的均方误差（MSE）均先对二维坐标求和、再对测试集样本取平均，跨种子结果记为“均值 $\pm$ 样本标准差”。

<a id="fig-framework-benchmark"></a>



![完成的二维基准。(a) 固定解析速度场与同一批初始噪声，比较相同 NFE 的 Euler/Heun 端点配对误差；(b) 在相同内部时间区间用速度标签 loss 训练三种 raw 输出头，曲线是每 100 次更新的 loss 均值，阴影是三个 seed 的标准差；(c) 全区间速度模型的最近中心区域比例，误差棒为三个 seed 的标准差，青色横线为相同初始噪声经解析场生成的比例。](/notes-assets/diff_theory/figures/framework_benchmark.png)

第一项实验固定精确的解析速度场 $\boldsymbol v_t$，单独测量数值求解器的离散化误差。我们抽取 $2048$ 个固定的标准高斯初始噪声，以 `float64` 精度下 $2048$ 步 Heun 求解器的终点作为高精度参考解 $\boldsymbol y_1^\star$（其与 $1024$ 步 Heun 解的均方误差仅为 $5.44\times10^{-12}$，远小于待测量的离散误差）。考虑到 Heun 法每步调用两次速度场而 Euler 法每步调用一次，下表在相同的函数评估次数（NFE）下对比两者的终点配对 MSE：

| NFE | Euler 端点 MSE | Heun 端点 MSE |
|---|---|---|
| 8 | $4.95\times10^{-2}$ | $1.25\times10^{-2}$ |
| 16 | $1.59\times10^{-2}$ | $1.83\times10^{-3}$ |
| 32 | $5.56\times10^{-3}$ | $3.39\times10^{-4}$ |
| 64 | $2.11\times10^{-3}$ | $9.40\times10^{-6}$ |
| 128 | $5.79\times10^{-4}$ | $5.45\times10^{-7}$ |

由于本实验直接使用解析场，不存在网络逼近误差，随着 NFE 成倍增加，终点误差呈现规律下降，且在相同 NFE 下二阶 Heun 法的精度显著高于一阶 Euler 法。此外，在具有闭式轨迹的单高斯基准上测量 $32/64/128$ 步的均方根误差（RMSE），Euler 法的实测收敛阶数为 $0.985$ 与 $0.992$，Heun 法的实测收敛阶数为 $1.923$ 与 $1.963$，与[第 6 章推导的一阶和二阶全局截断误差](/notes/diffusion-theory/06-sampling-and-error/)吻合（注意收敛阶数定义在范数误差 RMSE 上，平方误差 MSE 的对数斜率则是该阶数的两倍）。

第二项实验将解析速度场替换为在全时间区间 $[0,1]$ 上训练得到的神经网络 $\boldsymbol v_{\boldsymbol\theta}$。我们在 $8192$ 个独立采样的中间插值状态上计算学习场与解析边缘速度场 $\boldsymbol v_t$ 的均方误差，并在 $1024$ 个固定初始噪声上用 $256$ 步 Heun 求解器生成终点样本，测量结果如下：

| 指标 | 三个 seed 的均值 ± 标准差 |
|---|---|
| 学习场对解析场的 MSE | $0.1139\pm0.0071$ |
| 学习场生成终点对解析场终点的配对 MSE | $0.1185\pm0.0387$ |
| 同一学习场的 128/256 步 Heun 结果差 MSE | $(1.23\pm0.35)\times10^{-8}$ |

对比上表数据可以看出，对于同一个已训练的速度网络，将 Heun 求解器从 $128$ 步加密到 $256$ 步所带来的终点变化仅为 $1.23\times10^{-8}$，而学习场终点与解析场终点的差距为 $0.1185$。这验证了[第 6 章的误差分解](/notes/diffusion-theory/06-sampling-and-error/)：当数值积分步长已经足够小时，生成误差由神经网络对真实速度场的逼近误差主导，此时继续增加采样步数 NFE 不会进一步减小模型偏差。按距离三个中心 $\boldsymbol m_1,\boldsymbol m_2,\boldsymbol m_3$ 最近的 Voronoi 区域统计生成样本落入各 mode 的比例，速度网络生成的比例为 $0.303\pm0.029$、$0.388\pm0.011$、$0.308\pm0.027$，与同一批测试噪声经解析场生成的比例 $(0.303,0.393,0.305)$ 接近。

第三项实验在截断内部时间区间 $[0.02,0.98]$ 上对比三种直接输出头参数化：网络直接输出速度（raw $v$-pred）、直接输出干净数据（raw $x$-pred）以及直接输出噪声（raw ε-pred）。三个网络采用完全相同的初始化参数、相同的 mini-batch 训练序列与相同的更新步数，在每次前向传播后将各自的预测值通过代数关系换算为隐含速度 $\hat{\boldsymbol v}_{\boldsymbol\theta}$，再统一使用同一个速度回归损失 $\|\hat{\boldsymbol v}_{\boldsymbol\theta}-(\boldsymbol x-\boldsymbol e)\|^2$ 计算梯度。测试时从精确的 $p_{0.02}$ 分布抽取起点并积分至 $t=0.98$，结果如下：

| Raw 输出头 | 场 MSE | 端点配对 MSE |
|---|---|---|
| $v$-pred | $0.1086\pm0.0062$ | $0.0963\pm0.0242$ |
| $x$-pred | $1.0283\pm0.1277$ | $0.3648\pm0.0382$ |
| ε-pred | $0.4187\pm0.0240$ | $0.2484\pm0.0247$ |

<div class="note-env note-env-keypoint">
<div class="note-env-title">要点：代数等价的输出头，优化并不等价</div>

三种输出头可以线性互换，但让有限宽度、无跳跃连接的 MLP 直接拟合速度、数据或噪声，参数梯度与优化轨迹不同；在这一小型 MLP 设置下，$v$-pred 的场误差与终点误差最低。

</div>

这一实验与[第 4 章固定计算图的梯度等价性](/notes/diffusion-theory/04-learning-the-flow/#sec-loss-weights)互为补充：当保持同一个网络输出并通过解析跳连（skip connection）构造其他预测时，计算图完全等价；而改变网络最后一层直接拟合的目标变量时，模型的归纳偏置与优化难度会随之改变。

<a id="sec-analytic-extensions"></a>

## 3. 解析场上的三项补充实验

上一节的三项实验都需要训练网络。本节的三项只用 §1 的解析场：条件 score 与无条件 score、数据预测 $\hat{\boldsymbol x}$ 与噪声预测 $\hat{\boldsymbol e}$ 都有闭式，因此结果不含网络误差，可以直接检验第 6、7 章的结论。脚本为 [analytic_extensions.py](experiments/analytic_extensions.py)（numpy/scipy）。三项实验分别对应第 6 章的[指数积分器](/notes/diffusion-theory/06-sampling-and-error/#eq-dpm-solver-1)与 [SDE 纠错](/notes/diffusion-theory/06-sampling-and-error/#eq-sde-error-contraction)，以及[第 7 章的 CFG 分布](/notes/diffusion-theory/06b-conditional-guidance/#sec-cg-what-cfg-samples)。

<a id="sec-exp-exponential"></a>

### 3.1. 指数积分器与 Euler/Heun

<strong>做法。</strong> 固定 2048 个初始噪声（seed `20261104`），以 2048 步 Heun 的终点为参考（与 1024 步的 MSE 为 $5.8\times10^{-12}$）。在同一均匀时间网格、同一 NFE 下比较四种求解器：Euler、Heun、DDIM（一阶指数积分器），以及数据预测形式的二阶指数积分器（单步两阶段，中点取在对数信噪比 $\eta/2=\log(a_t/b_t)$ 的中点；首末步 $\eta$ 为无穷，改取时间中点）。

| NFE | Euler | Heun | DDIM | 二阶指数积分器 |
|---|---|---|---|---|
| 8 | $5.09\times10^{-2}$ | $1.23\times10^{-2}$ | $5.09\times10^{-2}$ | $1.34\times10^{-2}$ |
| 16 | $1.52\times10^{-2}$ | $1.76\times10^{-3}$ | $1.52\times10^{-2}$ | $2.50\times10^{-3}$ |
| 32 | $4.30\times10^{-3}$ | $4.15\times10^{-4}$ | $4.30\times10^{-3}$ | $1.29\times10^{-3}$ |
| 64 | $2.02\times10^{-3}$ | $7.15\times10^{-6}$ | $2.02\times10^{-3}$ | $1.99\times10^{-5}$ |
| 128 | $1.44\times10^{-3}$ | $5.27\times10^{-7}$ | $1.44\times10^{-3}$ | $1.33\times10^{-6}$ |

Euler 与 Heun 两列和 §2 的表同量级，差别来自初始噪声不同。DDIM 与 Euler 逐位相同，这不是巧合。直线路径上 $\boldsymbol z_s=s\hat{\boldsymbol x}_s+(1-s)\hat{\boldsymbol e}_s$ 恒成立（[Tweedie 恒等式](/notes/diffusion-theory/04-learning-the-flow/#eq-130)），速度为 $\boldsymbol v=\hat{\boldsymbol x}-\hat{\boldsymbol e}$，于是
$$
\boldsymbol z_s+h(\hat{\boldsymbol x}_s-\hat{\boldsymbol e}_s)=(s+h)\hat{\boldsymbol x}_s+(1-s-h)\hat{\boldsymbol e}_s ,
$$
右端正是 DDIM 的更新。<span style="color: #B52B2B;">在 FM 的直线路径上，状态本来就是 $\hat{\boldsymbol x}$ 与 $\hat{\boldsymbol e}$ 的线性插值，没有需要"精确积分"的线性项，指数积分器退化为 Euler。</span>二阶指数积分器在均匀 $t$ 网格上也不如 Heun。换成 VP 型三角路径 $a_t=\sin(\pi t/2)$、$b_t=\cos(\pi t/2)$ 后，DDIM 与 Euler 仍在同一量级（NFE=32 时分别为 $4.35\times10^{-3}$ 与 $3.65\times10^{-3}$）。第 6 章单点数据例子里的优势，出现在网络输出近似不变、线性系数变化剧烈的情形；本任务的数据尺度与噪声相当，没有出现这种情形。

<a id="sec-exp-cfg"></a>

### 3.2. CFG 的二维扫描

<strong>做法。</strong> 以第 3 类（中心 $(0,2.5)$）为条件，guided 速度为 $(1-w)\boldsymbol v_u+w\boldsymbol v_c$，其中 $\boldsymbol v_c$ 是单个分量的解析速度场，$\boldsymbol v_u$ 是 §1 的混合场。20000 个噪声经 256 步 Heun 推到终点；倾斜目标 $p_1^{1-w}p_1(\cdot\mid c)^w$ 用 $1001\times1001$ 网格求积。标准差取两个坐标方差平均后开方。

| $w$ | 终点均值 | 终点标准差 | 落入第 3 类区域比例 | 目标均值 | 目标标准差 |
|---|---|---|---|---|---|
| 1 | $(0.00,\,2.50)$ | 0.348 | 1.000 | $(0,\,2.5)$ | 0.350 |
| 2 | $(-0.03,\,2.79)$ | 0.257 | 1.000 | $(0,\,2.5)$ | 0.350 |
| 3 | $(-0.04,\,2.97)$ | 0.227 | 1.000 | $(0,\,2.5)$ | 0.350 |
| 5 | $(-0.06,\,3.23)$ | 0.200 | 1.000 | $(0,\,2.5)$ | 0.350 |

三类在 $t=1$ 已经分得很开，倾斜目标与条件分布在三位小数内无法区分；CFG 的终点却沿 $+y$ 方向远离另外两类，$w=5$ 时均值外移 0.73（约两个类内标准差），标准差缩到 0.20。均值的 $x$ 坐标略偏负，是因为右侧第 2 类的权重 0.4 大于左侧第 1 类的 0.3，推离右侧的力更强。这与[第 7 章一维混合算例](/notes/diffusion-theory/06b-conditional-guidance/#sec-cg-mixture-example)的结论一致：CFG 的作用发生在类别仍重叠的中间时刻，采样终点不是倾斜目标。

<a id="sec-exp-sde-correction"></a>

### 3.3. 初始分布偏差：ODE 与 SDE

<strong>做法。</strong> 把初始噪声的标准差放大到 1.3 倍，模拟起点分布不匹配。ODE 用 256 步 Heun；SDE 取[共享边缘的一族](/notes/diffusion-theory/09-stochastic-bridges/#eq-8)：$d\boldsymbol z=(\boldsymbol v+\lambda\boldsymbol s)dt+\sqrt{2\lambda}\,d\boldsymbol w$，用 2000 步 Euler–Maruyama。20000 个样本按最近中心分到三个 mode，统计 mode 比例与 $(0.3,0.4,0.3)$ 的 $L^1$ 误差，以及三个 mode 类内标准差的平均（真值 0.35）。

| 初始标准差 | 采样器 | mode 比例 $L^1$ 误差 | 类内标准差 |
|---|---|---|---|
| 1.0 | ODE | 0.007 | 0.349 |
| 1.0 | SDE，$\lambda=0.5$ | 0.013 | 0.353 |
| 1.0 | SDE，$\lambda=1$ | 0.013 | 0.353 |
| 1.3 | ODE | 0.036 | 0.413 |
| 1.3 | SDE，$\lambda=0.5$ | 0.033 | 0.354 |
| 1.3 | SDE，$\lambda=1$ | 0.032 | 0.353 |

起点正确时，三者都在 Monte Carlo 误差与离散误差范围内。起点偏宽时，ODE 把偏差原样带到终点，类内标准差 0.413；SDE 把类内标准差拉回 0.353～0.354，与第 6 章 OU 例子的收缩一致。但 mode 比例的误差 SDE 几乎没有纠正（0.036 → 0.032）：类内的偏差可以靠局部扩散修复，跨 mode 的比例却要穿过 mode 之间的低密度区才能重新分配，这正是[第 5 章 Langevin 势垒](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-langevin-barrier)所说的困难。<span style="color: #B52B2B;">SDE 纠的是局部形状，纠不了早期已经决定的 mode 归属。</span>

<a id="fig-analytic-extensions"></a>

![§3 的三项解析实验。(a) §3.1 表中的端点 MSE：DDIM 与 Euler 重合，Heun 最好；(b) 以 $(0,2.5)$ 为条件的 CFG 终点，$w$ 增大时样本沿 $+y$ 外移并收窄；(c) 初始噪声标准差放大 1.3 倍后，ODE 把偏宽的类内分布带到终点，SDE（$\lambda=1$）把类内标准差拉回 0.35 附近（虚线圈为真实分布的 2 倍标准差）。](/notes-assets/diff_theory/figures/redraw/analytic_extensions.png)

<a id="sec-4"></a>

## 4. 还可以做的对照

<a id="sec-4-1"></a>
<a id="sec-5"></a>

同一套解析基准还能检验前面各章的其他设计。做法不变：先在解析场上排除网络误差，再换成学习场。下表列出每项对照要固定的量与要观察的量。

| 比较问题 | 固定因素 | 观察结果 |
|---|---|---|
| $x$-pred 的信息通路 | 路径、loss、数据、训练预算 | 加入等价 skip 后的差距 |
| 时间预算分配（[第 6 章](/notes/diffusion-theory/06-sampling-and-error/#sec-training-time-allocation)） | 训练目标或速度场 | 梯度方差与积分误差 |
| coupling 的路径几何（[第 8 章](/notes/diffusion-theory/07-coupling-ot-reflow/)、[第 10 章](/notes/diffusion-theory/09-stochastic-bridges/)） | 端点、教师精度、NFE | 标签方差、加速度、端点误差 |
| guidance 尺度（[第 7 章](/notes/diffusion-theory/06b-conditional-guidance/)） | 条件网络、初始噪声 | 类内标准差、均值外移、所需 NFE |

<a id="sec-ch11-open-problems"></a>

## 5. 留给下一章的问题

本章在可解析的二维任务上核对了前文的推导：求解器误差按理论阶数下降；步数足够时，误差由网络逼近主导；代数等价的输出头优化并不等价；直线路径上 DDIM 退化为 Euler；CFG 的终点偏离倾斜目标；SDE 能纠正局部形状，纠不了 mode 比例。这些结论都依赖一个前提：状态在 $\mathbb R^d$ 中连续变化，可以对它求导、加 Gaussian 噪声。

文本、代码与分子序列的状态是有限词表上的 token，既没有速度，也不能加 Gaussian 噪声。那么：

1. <strong>路径怎样定义？</strong> 在有限状态空间上，"从噪声到数据的一族中间分布"应该长什么样？
2. <strong>连续性方程换成什么？</strong> 没有速度，概率质量靠什么移动？条件化技巧还能把边缘目标变成可算的回归吗？

[第 12 章](/notes/diffusion-theory/11-discrete-diffusion/)把路径、条件化与守恒律搬到离散状态空间。
