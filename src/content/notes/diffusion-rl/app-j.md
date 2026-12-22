---
book: "diffusion-rl"
order: 20
title: "第 J 章 英文术语与数学符号说明"
group: "appendix"
prevSlug: "app-i"
prevTitle: "第 I 章 计算图与训练代码"
---

<a id="app-I"></a>

本附录集中解释英文术语、数学符号及其计算方式，方便阅读时回查。字体、大小写与帽号等记法集中在附录[J.8](#appsec-I-7)。正文仍在第一次使用时给出定义；方法专用记号按对应工作查询，链接返回具体推导。

## J.1 跨章共用的记号

<a id="appsec-I-0"></a>

下表列出跨章使用的记号，按“状态与分布、网络与采样器、RL 目标、运算”分组；只在一种方法中出现的记号在该方法处定义，并在附录[J.7](#appsec-I-6)汇总。

4pt

| <strong>符号</strong>                                                                                        | <strong>含义与首次定义</strong>                                                                                                                                                                                                                                                                                                             |
|:------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| <strong>符号</strong>                                                                                        | <strong>含义与首次定义</strong>                                                                                                                                                                                                                                                                                                             |
|                                                                                                 |                                                                                                                                                                                                                                                                                                                                |
| $\boldsymbol{\theta}\in\mathbb R^{n_\theta},\ c$                                                | 模型参数（维数 $n_\theta$）与生成条件；固定 $c$ 推导时省略它                                                                                                                                                                                                                                                                   |
| $d,\ \boldsymbol{I}_d$                                                                          | 状态维数与 $d$ 阶单位矩阵；本书算例 $d=2$                                                                                                                                                                                                                                                                                      |
| $\boldsymbol{x},\ \boldsymbol{y}_k,\ \boldsymbol{z}_t,\ \boldsymbol{e}$                         | 干净样本、rollout 状态、重新加噪状态、标准高斯噪声，见上面的约定                                                                                                                                                                                                                                                               |
| $\boldsymbol{y}_{0:N}$                                                                          | 一条 rollout 路径 $(\boldsymbol{y}_0,\ldots,\boldsymbol{y}_N)$，第 $i$ 条记为 $\boldsymbol{y}^{(i)}_{0:N}$；式 [(2.3)](/notes/diffusion-rl/ch-02/#eq-2-1)                                                                                                                              |
| $t,\ t_k,\ h_k,\ N$                                                                             | 生成时间（$t=0$ 噪声，$t=1$ 数据）、第 $k$ 个采样时刻、步长 $t_{k+1}-t_k$、采样步数                                                                                                                                                                                                                                            |
| $a_t,\ b_t$                                                                                     | Gaussian 路径 $\boldsymbol{z}_t=a_t\boldsymbol{x}+b_t\boldsymbol{e}$ 的信号与噪声系数；本书的线性路径取 $a_t=t,\ b_t=1-t$，式 [(1.1)](/notes/diffusion-rl/ch-01/#eq-prelim-fm)                                                                                             |
| $p_{\mathrm{data}},\ p_t$                                                                       | 数据密度与时间 $t$ 的状态边缘密度                                                                                                                                                                                                                                                                                              |
| $p_{\boldsymbol{\theta}}(\boldsymbol{x}\mid c),\ p_{\boldsymbol{\theta}}(\boldsymbol{y}_{0:N})$ | 最终样本密度与路径密度，由自变量区分；式 [(2.3)](/notes/diffusion-rl/ch-02/#eq-2-1)                                                                                                                                                                                                    |
| $p_{\mathrm{old}},\ p_{\mathrm{ref}},\ p_{\mathrm{pre}}$                                        | 收集数据时冻结的旧模型、KL 正则的 reference、预训练模型                                                                                                                                                                                                                                                                        |
| $q_t(\boldsymbol{z}\mid\boldsymbol{x}),\ q_t(\boldsymbol{x}\mid\boldsymbol{z})$                 | 重新加噪核 $\mathcal N(\boldsymbol{z};t\boldsymbol{x},(1-t)^2\boldsymbol{I}_d)$ 与它在给定 $\boldsymbol{z}$ 后对干净样本的后验；式 [(1.1)](/notes/diffusion-rl/ch-01/#eq-prelim-fm)，式 [(4.8)](/notes/diffusion-rl/ch-04/#eq-5-2) |
| $\mathbb E_{\boldsymbol{x}\sim p},\ D_{\mathrm{KL}}(p\|q)$                                      | 在下标所注分布下取期望；KL 散度，附录[J.5](#appsec-I-4)                                                                                                                                                                                              |
|                                                                                                 |                                                                                                                                                                                                                                                                                                                                |
| $\boldsymbol{v}_{\boldsymbol{\theta}}(\boldsymbol{z},t,c),\ \boldsymbol{u}$                     | 速度网络与 Flow Matching 的速度 target $\boldsymbol{x}-\boldsymbol{e}$；式 [(1.1)](/notes/diffusion-rl/ch-01/#eq-prelim-fm)                                                                                                                                                |
| $\boldsymbol{v}^\star,\ \boldsymbol{v}_f$                                                       | 数据分布下的最优（条件均值）速度；由旧模型样本重新加噪定义的条件均值速度，式 [(4.8)](/notes/diffusion-rl/ch-04/#eq-5-2)                                                                                                                                                                |
| $\hat{\boldsymbol{x}},\ \hat{\boldsymbol{e}},\ \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$     | 由网络输出换算的干净样本预测与噪声预测；$\epsilon$-pred 网络；式 [(1.3)](/notes/diffusion-rl/ch-01/#eq-prelim-pred)                                                                                                                                                    |
| $\boldsymbol{s}_t(\boldsymbol{z}),\ \boldsymbol{s}_{\boldsymbol{\theta}}$                       | score $\nabla_{\boldsymbol{z}}\log p_t(\boldsymbol{z})$ 与由速度网络换算的 score 预测；式 [(1.3)](/notes/diffusion-rl/ch-01/#eq-prelim-pred)                                                                                                                           |
| $\boldsymbol{b}_{\boldsymbol{\theta}},\ g_t,\ \boldsymbol{w}_t$                                 | 生成 SDE 的漂移、噪声系数与 $d$ 维标准布朗运动；式 [(1.4)](/notes/diffusion-rl/ch-01/#eq-prelim-sde)                                                                                                                                                                     |
| $\varsigma_t$                                                                                   | flow SDE 的噪声强度，$g_t^2=2\varsigma_t(1-t)/t$；第[3.1](/notes/diffusion-rl/ch-03/#sec-3-1)节                                                                                                                                                                                      |
| $\boldsymbol{\mu}_{\boldsymbol{\theta},k},\ \sigma_k,\ \boldsymbol{\xi}_k$                      | 第 $k$ 步高斯转移的均值、每坐标标准差与注入的标准高斯噪声；定义[2.1](/notes/diffusion-rl/ch-02/#def-denoising-mdp)                                                                                                                                               |
| $p_{\boldsymbol{\theta},k}(\boldsymbol{y}_{k+1}\mid\boldsymbol{y}_k)$                           | 单步策略密度，即去噪转移密度；式 [(2.2)](/notes/diffusion-rl/ch-02/#eq-denoising-transition)                                                                                                                                                         |
|                                                                                                 |                                                                                                                                                                                                                                                                                                                                |
| $R(\boldsymbol{x},c),\ J(\boldsymbol{\theta})$                                                  | 最终样本的标量 reward 与期望 reward 目标                                                                                                                                                                                                                                                                                       |
| $A,\ B_k,\ \rho_k$                                                                              | advantage、baseline、新旧单步密度比；式 [(1.5)](/notes/diffusion-rl/ch-01/#eq-prelim-reinforce)–[(1.6)](/notes/diffusion-rl/ch-01/#eq-prelim-ppo)                                                      |
| $K,\ \bar R,\ \widehat\sigma_R$                                                                 | 同一 condition 的组大小、组内 reward 均值与标准差；式 [(1.7)](/notes/diffusion-rl/ch-01/#eq-prelim-grpo)                                                                                                                                                               |
| $\lambda,\ p^\star$                                                                             | KL 正则系数与 KL 正则下的最优分布 $p^\star\propto p_{\mathrm{ref}}e^{R/\lambda}$；定理[4.1](/notes/diffusion-rl/ch-04/#thm-tilted-optimum)                                                                                                                     |
|                                                                                                 |                                                                                                                                                                                                                                                                                                                                |
| $\nabla_{\boldsymbol{z}},\ \nabla_{\boldsymbol{\theta}},\ \boldsymbol{J}_{\boldsymbol{y}}$      | 对状态的梯度、对参数的梯度、对状态的 Jacobian；附录[J.6](#appsec-I-5)                                                                                                                                                                                |
| $\frac{d}{dt},\ \partial_t$                                                                     | 沿轨迹的全导数与固定状态的偏导；不用点号或撇号表示导数                                                                                                                                                                                                                                                                         |
| $\operatorname{sg},\ \|\cdot\|$                                                                 | 停止梯度（代码中的 `detach`）与欧氏范数                                                                                                                                                                                                                                                                                        |

多维状态、样本、向量输出和矩阵用粗体，如 $\boldsymbol{x},\boldsymbol{y}_k,\boldsymbol{v}_{\boldsymbol\theta},\boldsymbol{I}_d,\boldsymbol{J}_{\boldsymbol{y}}$；参数向量写成 $\boldsymbol\theta$。向量按列排列，上标 $\top$ 表示转置，$\boldsymbol{a}^\top\boldsymbol{b}$ 是内积。时间、reward、概率密度、索引与单个坐标保持普通体；一维算例中的 $x,y,\theta$ 等也保持普通体。期望一律写出采样分布的下标，时间导数写成 $d/dt$ 分式。矩阵在使用处说明维数。表中只列共用记号；各方法的参数、权重、target 和导数记号随对应推导引入。字体、大小写与帽号等修饰的读法见附录[J.8](#appsec-I-7)，常用数学记号的计算方式见附录[J.5](#appsec-I-4)与附录[J.6](#appsec-I-5)。

## J.2 分布、采样与网络预测

<a id="appsec-I-1"></a>

<strong>mode、mode seeking 与 mode collapse</strong>。mode 是概率密度的局部峰。例[1](/notes/diffusion-rl/ch-00/#ex-three-modes)中，三个分离的高斯分量在各自中心附近形成三个 mode，我们用分量索引给它们编号。mode seeking 描述把概率集中到一个或少数高密度区域的倾向；mode collapse 描述生成结果的多样性减少，例如本来能生成三个 mode，训练后几乎只生成 mode 2（中心 ${\boldsymbol{m}}_2=(2,0)$）的样本。一个是分布集中方式，一个是多样性丢失的现象，讨论时需要说明概率质量实际怎样变化。

<strong>distribution、density 与 likelihood</strong>。distribution 描述随机样本落在各区域的概率；连续变量的 density 是概率密度，对区域积分才得到概率。likelihood 则在观测样本固定后，把同一个密度看成模型参数的函数。第[2.3](/notes/diffusion-rl/ch-02/#sec-2-3)节说明 ODE 也能定义最终样本的密度，而计算这一密度需要处理完整采样映射。

<strong>condition、latent、sample、rollout 与 seed</strong>。condition 是生成时给定的条件，记为 $c$；latent 是模型操作的表示，本文用二维点代替图像 latent。sample 是一次生成得到的结果；rollout 是从起始噪声到最终样本的一次采样过程，也可指保存下来的整条状态路径。seed 用于初始化伪随机数生成器，相同 seed 便于复用对应随机数；它与起始噪声向量是两个不同对象。第[3.3](/notes/diffusion-rl/ch-03/#sec-3-3)节用共同起始噪声比较生成结果。

<strong>forward process、reverse process 与 re-noising</strong>。forward process 在 diffusion 语境中通常指从数据逐渐加噪的过程；reverse process 从噪声逐步生成数据。re-noising 指对已经生成的干净样本重新抽取噪声，构造带噪训练状态，见式 [(4.7)](/notes/diffusion-rl/ch-04/#eq-5-1)。重新加噪得到的状态与实际 rollout 中访问的状态分别由各自的过程产生；第[6.4](/notes/diffusion-rl/ch-06/#sec-6-1)节比较它们。

<strong>生成时间、噪声系数与 timestep</strong>。正文的 $t$ 从 0 增到 1，表示噪声到数据的生成进度；Wan 代码对照处的 $\sigma=1-t$ 是标量噪声系数，采样时从 1 减到 0。本地 scheduler 的 timestep 为 $1000\sigma$，是网络时间输入，循环索引 $k$ 则只标记第几次调用。式 [(A.19a)](#eq-wan-clock)–[(A.19c)](#eq-wan-step)给出路径、速度符号和 Euler 更新的对应关系。$\sigma$ 在其他方法中也可表示高斯标准差，其含义由该处的分布定义；它不是所有 scheduler 共有的生成时间记号。

<strong>$v$-pred、$\epsilon$-pred、$x$-pred 与 score</strong>。$v$-pred、$\epsilon$-pred、$x$-pred 分别表示预测速度、噪声和干净样本。本文的 $v$-pred 使用线性插值路径的时间导数作为 target。diffusion score 是 log density 对状态坐标的梯度，式 [(A.18)](#eq-1-18)给出同一路径下四种预测之间的换算。

<strong>velocity field、drift、ODE 与 SDE</strong>。velocity field 给出各状态上的速度；ODE 按这一速度确定下一步位移。SDE 还加入随机噪声，其中 drift 决定给定当前状态后的平均位移率，噪声系数决定随机位移的尺度。第[3.1](/notes/diffusion-rl/ch-03/#sec-3-1)节在增加噪声的同时修正 drift，使连续过程保持指定的边缘密度。

<strong>joint、marginal 与 posterior</strong>。joint distribution 描述多个随机量的联合分布；marginal distribution 把其中一部分变量积分或求和消去；posterior 表示观察到某些变量之后，其他变量的条件分布。例如式 [(A.11)](#eq-1-11)的 posterior 给出：已经看到带噪状态后，干净样本属于各高斯分量的概率。

## J.3 Reward、策略更新与求导

<a id="appsec-I-2"></a>

<strong>policy、old policy 与 reference</strong>。policy 给出条件于当前状态的动作分布，在本讲义中动作可以是一整张图，也可以是一步去噪转移。old policy 是收集当前训练批次的旧模型；reference 是正则项或相对概率中用作比较基准的模型。两者在一次更新中的角色分别见第[2.1](/notes/diffusion-rl/ch-02/#sec-2-1)节；第[4.3](/notes/diffusion-rl/ch-04/#sec-4-2)节的 DPO 将 reference 固定，并比较 current/reference 的 log ratio。

<strong>reward、baseline、advantage 与 credit assignment</strong>。reward 是评价器返回的分数；baseline 是用于相减的比较基准；advantage 衡量分数相对基准高多少或低多少。组内标准化还会除以分数的标准差。credit assignment 讨论最终反馈如何分配给生成过程中的各步动作：例如第[3.4](/notes/diffusion-rl/ch-03/#sec-3-4)节用一步前后的 ODE 后缀 reward 差评价这一步，第[3.5](/notes/diffusion-rl/ch-03/#sec-3-5)节使用树上后代的 reward。

<strong>score-function gradient 与 pathwise gradient</strong>。score-function gradient 对采样概率的 log 求参数梯度，再乘 reward；此时采到的状态和动作固定。pathwise gradient 则对采样映射本身求导，让 reward 的导数沿生成过程传回参数。第[2.1](/notes/diffusion-rl/ch-02/#sec-2-1)节和第[2.2](/notes/diffusion-rl/ch-02/#sec-2-2)节分别推导这两种计算；这里的 score-function 对参数求导，diffusion score 对状态求导。

<strong>value 与 value gradient</strong>。value 是给定当前状态后，按指定后续采样过程得到的平均 reward。value gradient 是这一条件均值对当前状态的梯度，用来描述状态小幅移动后，后续平均 reward 如何改变。式 [(5.1)](/notes/diffusion-rl/ch-05/#eq-4-1)与式 [(5.2)](/notes/diffusion-rl/ch-05/#eq-4-2)分别定义并计算这两个量；它们依赖于继续生成所用的策略。

<strong>策略与环境转移。</strong>一般 MDP 的 $\pi_{\boldsymbol{\theta}}(a\mid s)$ 是 action 密度，$p_{\mathrm{env}}(s'\mid s,a)$ 是给定 action 后的环境转移；两者的关系见 式 [(2.1.1)](/notes/diffusion-rl/ch-02/#eq-policy-transition)。DDPO 把包含采样噪声的下一 latent 定义为 action，网络输出的均值或漂移则用来确定这一采样分布。本文将完整的单步去噪密度直接写成 $p_{\boldsymbol{\theta},k}(\boldsymbol{y}_{k+1}\mid\boldsymbol{y}_k,c)$，见 式 [(2.2)](/notes/diffusion-rl/ch-02/#eq-denoising-transition)。若把漂移控制量定义为 action，噪声可归入环境转移，对应 第[5.3](/notes/diffusion-rl/ch-05/#sec-4-4)节的受控 SDE。

<strong>probability ratio、log ratio 与 importance sampling</strong>。probability ratio 比较两个模型对同一个样本或动作给出的概率密度；log ratio 是这个比值的对数。importance sampling 用比值修正采样分布与目标分布的差别。式 [(3.4)](/notes/diffusion-rl/ch-03/#eq-3-4)把单步高斯策略的 log ratio 写成均值差的线性项和二次项，完整路径的比值则要考虑所有转移。

<strong>on policy、off policy 与 surrogate</strong>。on policy 表示训练数据由当前待更新策略采集；策略更新后继续复用旧数据，就出现采样策略与当前策略的差别。off policy 方法处理这类不同策略的数据。surrogate 是实际用于优化的替代目标，例如第[2.1](/notes/diffusion-rl/ch-02/#sec-2-1)节的逐步 PPO clipping loss，以及第[4.4](/notes/diffusion-rl/ch-04/#sec-4-3)节由路径近似和 Jensen 不等式得到的 Diffusion-DPO loss；它与原目标的关系在各自推导中说明。

<strong>adjoint 与 memoryless</strong>。adjoint 是沿路径反向传播的状态导数，第[5.5](/notes/diffusion-rl/ch-05/#sec-4-6)节用它把后续 reward 和控制代价对当前状态的影响算出来，再构造固定 target。本文 Adjoint Matching 语境中的 memoryless 指指定过程下起始噪声与最终样本独立；第[5.4](/notes/diffusion-rl/ch-05/#sec-4-5)节推导对应的噪声系数和条件归一化。

## J.4 回归目标、偏好数据与实现中的缩写

<a id="appsec-I-3"></a>

<strong>target、prediction、residual 与 matching</strong>。target 是本次拟合的目标值，prediction 是当前网络输出，residual 是二者的差。matching 在本文中通常指让网络预测拟合指定 target，并通过平方 loss 计算梯度。式 [(A.6)](#eq-1-6)说明：同一个输入对应多个随机 target 时，平方回归拟合的是它们的条件均值。

<strong>stop-gradient 与 frozen</strong>。stop-gradient 保留一个量的数值，在本次求导时将它当作常量；frozen 通常表示固定模型参数或数据。固定模型参数后，模型输出仍可能对输入有导数；是否保留这条路径由具体计算图决定。附录[I.1](#appsec-G-1)比较冻结 target、固定采样状态和保留后缀反传这几种情况。

<strong>reward tilting、RWR 与 signed matching</strong>。reward tilting 按 reward 决定的因子重新加权分布并归一化，式 [(4.2)](/notes/diffusion-rl/ch-04/#eq-4-4)使用指数权重。RWR 是 reward-weighted regression，用非负样本权重做回归，见第[4.2](/notes/diffusion-rl/ch-04/#sec-5-1)节。signed matching 允许权重带正负号，例如第[6.1](/notes/diffusion-rl/ch-06/#sec-5-2)节的 AWM 用 advantage 乘平方误差，因此需要逐项分析其梯度与曲率。

<strong>preference pair、winner/loser 与 margin</strong>。preference pair 是同一个 condition 下带有偏好次序的一对样本；winner 是被偏好的样本，loser 是另一张样本。margin 是两个比较得分之间的差。第[4.3](/notes/diffusion-rl/ch-04/#sec-4-2)节用 current/reference 的 log ratio 构造 preference logit；第[4.4](/notes/diffusion-rl/ch-04/#sec-4-3)节将其写成 winner/loser 的四个 denoising error 的组合。

<strong>ELBO、KL 与 gap</strong>。ELBO 是 evidence lower bound，即边缘 log likelihood 的一个下界。KL 是 Kullback–Leibler divergence，用于衡量两个分布的差异，交换分布顺序会改变数值和优化问题。式 [(4.18)](/notes/diffusion-rl/ch-04/#eq-4-5e)中的 gap 来自路径 posterior 的 KL；第[6.4](/notes/diffusion-rl/ch-06/#sec-6-1)节的 velocity gap 则是两个速度场的差。gap 的具体对象由所在公式决定。

<strong>covariance、consistency 与 restoration</strong>。covariance 是协方差，例如式 [(6.24)](/notes/diffusion-rl/ch-06/#eq-6-8)用 reward 与样本的协方差计算重加权后的均值变化。ART 分析中的 consistency 项与实际旧速度和重新加噪后的条件均值速度之差有关；restoration 项来自 loss 的正二次项，使当前预测偏离旧预测后出现拉回的梯度。式 [(6.21)](/notes/diffusion-rl/ch-06/#eq-6-5)可以直接算出这后一项。

<strong>MSE、EMA 与 RMS</strong>。MSE 是 mean squared error，即平方误差的平均；对样本维平均和对状态坐标平均会影响 loss 的尺度。EMA 是 exponential moving average，用指数滑动平均更新模型参数，例如第[6.2](/notes/diffusion-rl/ch-06/#sec-5-4)节的旧模型更新。RMS 是 root mean square，即均方根；第[6.4.4](/notes/diffusion-rl/ch-06/#sec-6-2)节用它归一化样本 covariance 的尺度。

<strong>branching、reward fusion 与 pruning</strong>。branching 从共享状态生成多个后续分支；reward fusion 把后代样本的分数汇总成中间节点的反馈；pruning 选择哪些路径或时间步参与参数更新。第[3.5](/notes/diffusion-rl/ch-03/#sec-3-5)节的 BranchGRPO 先用完整树计算反馈，再选择反传边，附录[I.2](#appsec-G-2)给出相应计算图。

## J.5 概率分布、期望与协方差记号

<a id="appsec-I-4"></a>

<strong>均匀分布。</strong>$\mathcal U[0,1]$ 表示 $[0,1]$ 上的均匀分布，区间内密度为 1，区间外为 0。第[1.1](/notes/diffusion-rl/ch-01/#sec-prelim-flow)节用它采样训练时间；$\mathbb E_{t\sim\mathcal U[0,1]}f(t)=\int_0^1f(t)dt$。

<strong>随机变量、取值与条件。</strong>随机向量与它的取值用同一个小写字母，例如 ${\boldsymbol{x}},{\boldsymbol{y}}_t$ 既可以是随机样本，也可以是积分变量；是否随机由期望的下标说明。将期望展开成积分时，保留同一字母和下标，例如 $\mathbb E_{\boldsymbol{y}_{k+1}\sim p_{\boldsymbol{\theta},k}(\cdot\mid\boldsymbol{y}_k)}[f(\boldsymbol{y}_{k+1})]=\int f(\boldsymbol{y}_{k+1})p_{\boldsymbol{\theta},k}(\boldsymbol{y}_{k+1}\mid\boldsymbol{y}_k)\,d\boldsymbol{y}_{k+1}$；${\boldsymbol{x}}\in\mathbb R^d$ 表示样本有 $d$ 个实数坐标。${\boldsymbol{x}}\sim p$ 表示 ${\boldsymbol{x}}$ 服从分布 $p$，也常用于描述“按 $p$ 抽取一次样本”的操作。$p({\boldsymbol{x}}\mid {\boldsymbol{z}},c)$ 中竖线右侧是已给定的值，左侧的 ${\boldsymbol{x}}$ 是仍需取平均或积分的变量。$p_{\boldsymbol{\theta}}(\cdot\mid c)$ 中的点表示把样本位置留作函数输入。固定 $c$ 后，我们经常将它从公式中省略。式 [(A.11)](#eq-1-11)是对离散分量索引计算条件概率的例子。

<strong>高斯分布与高斯密度。</strong>$\mathcal N({\boldsymbol{\mu}},\boldsymbol{\Sigma})$ 表示均值向量为 ${\boldsymbol{\mu}}\in\mathbb R^d$、协方差矩阵为 $\boldsymbol{\Sigma}\in\mathbb R^{d\times d}$ 的高斯分布。${\boldsymbol{x}}\sim\mathcal N({\boldsymbol{\mu}},\boldsymbol{\Sigma})$ 描述随机样本的分布；$\mathcal N({\boldsymbol{x}};{\boldsymbol{\mu}},\boldsymbol{\Sigma})$ 则是在指定位置 ${\boldsymbol{x}}$ 计算出的密度值。当 $\boldsymbol{\Sigma}$ 正定时，

<a id="eq-I-1"></a>
$$
\mathcal N({\boldsymbol{x}};{\boldsymbol{\mu}},\boldsymbol{\Sigma})
=\frac{\exp[-\tfrac12({\boldsymbol{x}}-{\boldsymbol{\mu}})^\top\boldsymbol{\Sigma}^{-1}({\boldsymbol{x}}-{\boldsymbol{\mu}})]}
{(2\pi)^{d/2}(\det\boldsymbol{\Sigma})^{1/2}}.
\qquad(J.1)
$$
这里 $\det\boldsymbol{\Sigma}$ 是矩阵的行列式，$\boldsymbol{\Sigma}^{-1}$ 是逆矩阵。$\boldsymbol{I}_d$ 是 $d$ 阶单位矩阵，$\boldsymbol{\Sigma}=s^2\boldsymbol{I}_d$ 表示各坐标方差均为 $s^2$、不同坐标的协方差为零。例如一维的 $\mathcal N(0,4)$ 的均值是零、方差是 $4$、标准差是 $2$。例[1](/notes/diffusion-rl/ch-00/#ex-three-modes)的每个高斯分量使用 $\boldsymbol{\Sigma}=s^2\boldsymbol{I}_d$，其条件分布由附录[B](#app-A)计算。

<strong>概率与指示函数。</strong>$\mathbb P(E)$ 表示事件 $E$ 发生的概率，$\boldsymbol{1}\{E\}$ 在事件发生时为 $1$、否则为 $0$，因此 $\boldsymbol{1}\{E\}$ 的期望等于 $\mathbb P(E)$。式 [(3.18)](/notes/diffusion-rl/ch-03/#eq-3-18)用它统计正负 reward 增量的个数；RWR 用 $\boldsymbol{1}\{R\ge C(c)\}$ 筛选超过阈值的样本。$\delta_{ij}$ 是 Kronecker delta，$i=j$ 时为 $1$、否则为 $0$，用于表达不同坐标或时间步的独立噪声的二阶矩。

<strong>期望与条件期望。</strong>$\mathbb E_p[f({\boldsymbol{x}})]$ 表示按 $p$ 对 $f({\boldsymbol{x}})$ 加权平均。离散分布将所有取值相加，连续分布对样本位置积分：

<a id="eq-I-2"></a>
$$
\mathbb E_p[f({\boldsymbol{x}})]=\sum_j p_j f({\boldsymbol{x}}_j),\qquad
\mathbb E_p[f({\boldsymbol{x}})]=\int f({\boldsymbol{x}})p({\boldsymbol{x}})\,d{\boldsymbol{x}}.
\qquad(J.2)
$$
第一式中 $p_j$ 是取到 ${\boldsymbol{x}}_j$ 的概率；第二式中 $p({\boldsymbol{x}})$ 是密度，$d{\boldsymbol{x}}$ 表示对样本坐标积分。$f$ 为标量时结果是标量，为向量时逐坐标取平均。条件期望 $\mathbb E_{\boldsymbol{x}\sim p(\cdot\mid\boldsymbol{z})}[f(\boldsymbol{x})]$ 固定竖线右侧的状态 ${\boldsymbol{z}}$，按条件密度 $p({\boldsymbol{x}}\mid {\boldsymbol{z}})$ 平均；它是 ${\boldsymbol{z}}$ 的确定函数。正文中重新加噪后的后验记为 $q_t(\boldsymbol{x}\mid\boldsymbol{z})$，rollout 上的条件期望写成 $\mathbb E_{\boldsymbol{y}_{0:N}\sim p_{\boldsymbol{\theta}}}[\cdot\mid\boldsymbol{y}_k]$。只有在段首已说明全部随机源的推导中，期望才简写为不带下标的 $\mathbb E[\cdot]$。$\mathbb E_{t,{\boldsymbol{x}},{\boldsymbol{e}}}$ 表示同时对时间、样本和噪声平均，具体联合采样方式由所在 loss 的定义给出。式 [(A.7)](#eq-1-7)的条件平均得到速度向量，式 [(5.1)](/notes/diffusion-rl/ch-05/#eq-4-1)的条件平均得到标量 value。

<strong>方差、标准差与协方差。</strong>对标量随机变量 $u,v$，记联合密度为 $p_{uv}$，均值 $\mu_u=\mathbb E_{u\sim p_u}[u]$、$\mu_v=\mathbb E_{v\sim p_v}[v]$。$\operatorname{Var}$ 表示标量方差，$\operatorname{Cov}$ 表示协方差：

<a id="eq-I-3"></a>
$$
\operatorname{Var}(u)=\mathbb E_{u\sim p_u}[(u-\mu_u)^2],\qquad
\operatorname{Cov}(u,v)=\mathbb E_{(u,v)\sim p_{uv}}[(u-\mu_u)(v-\mu_v)].
\qquad(J.3)
$$
标准差是 $\sqrt{\operatorname{Var}(u)}$，与原变量有相同单位。方差计算一个变量偏离均值的平方有多大；协方差计算两个变量是否倾向于同时高于或同时低于各自均值。例如 $(u,v)$ 等概率取 $(1,0)$ 和 $(3,2)$，均值是 $(2,1)$，两次偏差乘积都为 $1$，所以 $\operatorname{Cov}(u,v)=1$。

对列向量 ${\boldsymbol{u}}\in\mathbb R^m,{\boldsymbol{v}}\in\mathbb R^n$，协方差推广成矩阵：

<a id="eq-I-4"></a>
$$
\operatorname{Cov}({\boldsymbol{u}},{\boldsymbol{v}})
=\mathbb E_{(\boldsymbol{u},\boldsymbol{v})\sim p_{uv}}[({\boldsymbol{u}}-\boldsymbol{\mu}_{\boldsymbol{u}})({\boldsymbol{v}}-\boldsymbol{\mu}_{\boldsymbol{v}})^\top]
\in\mathbb R^{m\times n}.
\qquad(J.4)
$$
其中 $\boldsymbol{\mu}_{\boldsymbol{u}},\boldsymbol{\mu}_{\boldsymbol{v}}$ 是两者的均值向量，第 $(i,j)$ 个元素就是 $u_i$ 与 $v_j$ 的标量协方差。单个随机向量的协方差矩阵写作 $\operatorname{Cov}({\boldsymbol{x}}):=\operatorname{Cov}({\boldsymbol{x}},{\boldsymbol{x}})$，对角元是各坐标方差，非对角元是坐标之间的协方差；$\operatorname{Var}$ 只用于标量。附录[B](#app-A)中的 $\boldsymbol{\Sigma}_{\boldsymbol{x}\boldsymbol{z}}$ 使用这一矩阵约定。当一个量是标量 reward 时，本文把 $\operatorname{Cov}(R,{\boldsymbol{x}})$ 写成列向量，其第 $j$ 个分量是 $\operatorname{Cov}(R,x_j)$：

<a id="eq-I-5"></a>
$$
\operatorname{Cov}(R,{\boldsymbol{x}})=\mathbb E_{\boldsymbol{x}\sim p}[(R(\boldsymbol{x})-\mu_R)({\boldsymbol{x}}-\boldsymbol{\mu}_{\boldsymbol{x}})],\quad \mu_R=\mathbb E_{\boldsymbol{x}\sim p}[R(\boldsymbol{x})]
\in\mathbb R^d.
\qquad(J.5)
$$
这就是式 [(6.24)](/notes/diffusion-rl/ch-06/#eq-6-8)用于移动样本均值的向量。带条件的 $\operatorname{Cov}(R,{\boldsymbol{x}}\mid {\boldsymbol{z}})$ 将其中每个均值和最外层期望都改成后验 $q_t(\boldsymbol{x}\mid\boldsymbol{z})$ 下的条件期望。条件于状态和只条件于 $c$ 得到不同的量，见第[6.4.4](/notes/diffusion-rl/ch-06/#sec-6-2)节。

<strong>有限样本平均与估计符号。</strong>上方的横线常表示样本平均，如 $\bar R=K^{-1}\sum_{i=1}^K R_i$；帽子常表示由有限数据得到的估计或网络预测，如 $\widehat{\boldsymbol{C}}$ 和 $\hat {\boldsymbol{x}}$；字体与修饰符号的集中说明见附录[J.8](#appsec-I-7)。同一组独立同分布样本的 reward 与样本协方差可估计为

<a id="eq-I-6"></a>
$$
\widehat{\boldsymbol{C}}=\frac1{K-1}\sum_{i=1}^K(R_i-\bar R)({\boldsymbol{x}}_i-\bar {\boldsymbol{x}}),\qquad
\bar {\boldsymbol{x}}=\frac1K\sum_{i=1}^K {\boldsymbol{x}}_i,\quad K>1.
\qquad(J.6)
$$
这里的 $K-1$ 给出无偏样本协方差；若直接把这批数据视作等概率的经验分布，其协方差使用分母 $K$。组内 advantage 的标准化和 ART 的协方差估计分别采用其公式注明的约定，比较时应保留各自的分母。

<strong>KL、ELBO 与路径概率。</strong>$D_{\mathrm{KL}}(p\|q)$ 中的双竖线分隔两个分布；KL 是这一量的英文缩写。连续密度下，

<a id="eq-I-7"></a>
$$
D_{\mathrm{KL}}(p\|q)=\mathbb E_{{\boldsymbol{x}}\sim p}\log\frac{p({\boldsymbol{x}})}{q({\boldsymbol{x}})}
=\int p({\boldsymbol{x}})\log\frac{p({\boldsymbol{x}})}{q({\boldsymbol{x}})}\,d{\boldsymbol{x}}.
\qquad(J.7)
$$
平均所用的是左边的分布 $p$。若 $p$ 在 $q=0$ 的区域仍有正概率，KL 为无穷大。$\log$ 是自然对数，$\exp$ 是它的反函数。$\mathcal E_{\boldsymbol{\theta}}$ 或 $\operatorname{ELBO}$ 表示由给定 forward 路径分布构造的 log likelihood 下界，其具体定义见第[4.4](/notes/diffusion-rl/ch-04/#sec-4-3)节。离散 rollout 的路径密度写作 $p_{\boldsymbol{\theta}}(\boldsymbol{y}_{0:N})$，由各步转移密度相乘得到（式 [(2.3)](/notes/diffusion-rl/ch-02/#eq-2-1)）。连续时间路径 $\boldsymbol{y}_{[0,1]}$ 没有通常意义下的密度，此时用大写 $P,Q$ 表示整条路径的分布对象，$dP/dQ$ 表示将 $Q$ 下的期望换成 $P$ 下期望的密度比，见第[8.2](/notes/diffusion-rl/ch-08/#sec-7-1)节。

## J.6 向量、求导与随机过程中的运算

<a id="appsec-I-5"></a>

<strong>维数、转置与范数。</strong>$\mathbb R^{m\times n}$ 表示有 $m$ 行、$n$ 列的实矩阵；$\boldsymbol{a}\in\mathbb R^d$ 按列向量处理。上标 $\top$ 表示转置，所以 $\boldsymbol{a}^\top\boldsymbol{b}=\sum_{j=1}^d a_jb_j$ 是标量内积，而 $\boldsymbol{a}\boldsymbol{b}^\top$ 是 $d\times d$ 的外积矩阵。$\|\boldsymbol{a}\|=\sqrt{\sum_j a_j^2}$ 是欧氏范数，$\|\boldsymbol{a}\|^2$ 是平方范数。$\boldsymbol{I}_d$ 为 $d$ 阶单位矩阵，$\operatorname{tr}(M)=\sum_jM_{jj}$ 为方阵的迹。协方差矩阵的迹等于各坐标方差之和；式 [(A.6)](#eq-1-6)中的不可消除回归误差就是这类量。

<strong>梯度、偏导与 Jacobian。</strong>对标量函数 $f({\boldsymbol{z}},t,{\boldsymbol{\theta}})$，$\nabla_{\boldsymbol{z}} f$ 是关于 $d$ 维状态 ${\boldsymbol{z}}$ 的列梯度，$\nabla_{\boldsymbol{\theta}} f$ 是关于模型参数的列梯度。$\partial_t f$ 固定 ${\boldsymbol{z}},{\boldsymbol{\theta}}$ 后对时间求偏导，$d f({\boldsymbol{y}}_t,t)/dt$ 则沿整条状态轨迹求总导数。向量函数 ${\boldsymbol{v}}_{\boldsymbol{\theta}}:\mathbb R^d\to\mathbb R^d$ 的 Jacobian 收集每个输出对每个输入的偏导：

<a id="eq-I-8"></a>
$$
(\boldsymbol{J}_{\boldsymbol{z}}{\boldsymbol{v}})_{ij}=\frac{\partial v_i}{\partial z_j},\qquad
(\partial_{\boldsymbol{\theta}} {\boldsymbol{v}})_{ij}=\frac{\partial v_i}{\partial\theta_j}.
\qquad(J.8)
$$
若参数个数为 $n_\theta$，两者的形状分别是 $d\times d$ 与 $d\times n_\theta$。因此 $\nabla_{\boldsymbol{\theta}} f({\boldsymbol{v}}_{\boldsymbol{\theta}})=(\partial_{\boldsymbol{\theta}} {\boldsymbol{v}}_{\boldsymbol{\theta}})^\top\nabla_{\boldsymbol{v}} f$ 的结果是 $n_\theta$ 维参数梯度。第[2.2](/notes/diffusion-rl/ch-02/#sec-2-2)节的 $\boldsymbol{P}_k=\partial_{\boldsymbol{\theta}} {\boldsymbol{y}}_k$ 是状态对参数的 Jacobian 矩阵。$\nabla_{\boldsymbol{z}}^2f$ 是 Hessian 矩阵，第 $(i,j)$ 项为二阶偏导；对称矩阵 $\boldsymbol{H}\succeq0$ 表示 $\boldsymbol{a}^\top \boldsymbol{H}\boldsymbol{a}\ge0$ 对所有向量 $\boldsymbol{a}$ 成立，即半正定。

<strong>散度、Laplacian 与方向导数。</strong>$\nabla\cdot {\boldsymbol{v}}$ 是向量场的散度，$\Delta f$ 是标量函数的 Laplacian，$(\boldsymbol{b}\cdot\nabla)f$ 是沿向量 $\boldsymbol{b}$ 的方向导数：

<a id="eq-I-9"></a>
$$
\nabla\cdot {\boldsymbol{v}}=\sum_{j=1}^d\partial_{z_j}v_j,\qquad
\Delta f=\sum_{j=1}^d\partial_{z_j}^2 f,\qquad
(\boldsymbol{b}\cdot\nabla)f=\boldsymbol{b}^\top\nabla f.
\qquad(J.9)
$$
若 $f$ 是向量，上述后两种运算对每个分量分别进行。连续性方程用散度计算流入和流出的概率密度，见式 [(A.8)](#eq-1-8)；HJB 方程同时使用方向导数与 Laplacian，见第[5.3](/notes/diffusion-rl/ch-05/#sec-4-4)节。符号 $\Delta$ 在 $\Delta{\boldsymbol{\theta}}$ 或 $\Delta E$ 中表示两个值的改变量，在 $\Delta f$ 这种微分算子语境中才表示 Laplacian。

<strong>布朗运动与随机积分。</strong>${\boldsymbol{w}}_t$ 是标准布朗运动；对长度为 $h>0$ 的时间区间，增量 $\Delta {\boldsymbol{w}}={\boldsymbol{w}}_{t+h}-{\boldsymbol{w}}_t$ 服从 $\mathcal N(\boldsymbol{0},h\boldsymbol{I}_d)$，并与此前的信息独立。$d{\boldsymbol{w}}_t$ 是随机积分中的微分记号，$\int f_t^\top d{\boldsymbol{w}}_t$ 表示以当前已知的 $f_t$ 加权后累积随机增量。$dt$ 是普通时间积分中的微分。$d{\boldsymbol{y}}_t=\boldsymbol{b}_tdt+g_td{\boldsymbol{w}}_t$ 分别累积平均位移与随机位移；离散实现将后者写成 $g_t\sqrt h\,{\boldsymbol{\xi}}$，其中 ${\boldsymbol{\xi}}\sim\mathcal N(\boldsymbol{0},\boldsymbol{I}_d)$。附录[G](#app-F)推导其二阶 Taylor 项与随机积分的均值。

<strong>停止梯度、截断与归一化。</strong>$\operatorname{sg}(z)$ 在前向计算中等于 $z$，反向求导时对产生 $z$ 的变量贡献零梯度；代码中的 `detach()` 表示同一操作。$\operatorname{clip}(z,a,b)=\min(\max(z,a),b)$ 将标量限制在区间 $[a,b]$ 内。$\operatorname{sigm}(z)=1/(1+e^{-z})$ 是 sigmoid，$\operatorname{RMS}(\boldsymbol{a})=\sqrt{d^{-1}\sum_j a_j^2}$ 是 $d$ 维向量的均方根。各运算分别用于附录[I.1](#appsec-G-1)的冻结 target、第[2.1](/notes/diffusion-rl/ch-02/#sec-2-1)节的 PPO clipping、第[4.3](/notes/diffusion-rl/ch-04/#sec-4-2)节的 preference 概率和第[6.4.4](/notes/diffusion-rl/ch-06/#sec-6-2)节的向量归一化。

<strong>求和、最优解与更新记号。</strong>$\sum$ 表示求和，$\prod$ 表示连乘，$F\circ G$ 表示先计算 $G$ 再计算 $F$。$\arg\min_zL(z)$ 是使 $L$ 最小的变量取值，$\min_zL(z)$ 是最小的函数值；$\arg\max$ 与 $\max$ 类似。上标 $\star$ 常标记某个目标的理想最优解，如 ${\boldsymbol{v}}^\star$、$p^\star$，所优化的目标由所在推导给出。$\leftarrow$ 表示把右侧计算结果赋给左侧变量；$\approx$ 表示所注明近似下的关系；$O(h^2)$ 表示 $h\to0$ 时量级至多与 $h^2$ 成正比的余项。集合记号 $\in,\subset,|\mathcal S|$ 分别表示属于、子集和有限集合的元素个数；$\mathcal S({\boldsymbol{y}},t)$ 的括号则表示集合还依赖当前状态和时间。

## J.7 各方法的局部符号查阅位置

<a id="appsec-I-6"></a>

下面按方法汇总局部符号；链接处给出定义、条件和求导时固定的量。

<strong>主线记号。</strong>$t$ 是生成时间，$k$ 是离散步骤索引，$t_k$ 是对应时间点，$h_k=t_{k+1}-t_k$ 是步长。$d$ 是状态维数，${\boldsymbol{\theta}}$ 是模型参数向量，$c$ 是给定的 condition。$R$ 表示标量 reward，$J$ 或 $\mathcal J$ 表示要最大化的目标，$L$ 或 $\mathcal L$ 表示要最小化的 loss；下标 $\rm old$、$\rm ref$、$\rm data$ 分别表示旧模型、参考模型与数据分布。

<strong>Flow Matching 与加噪链。</strong>$\boldsymbol{x},\boldsymbol{z}_t,\boldsymbol{e},\boldsymbol{u},\boldsymbol{v}_{\boldsymbol{\theta}}$ 分别表示干净样本、重新加噪状态、新采样噪声、已知速度 target 和网络速度预测，见式 [(A.3)](#eq-1-3)至式 [(A.7)](#eq-1-7)；采样器产生的 rollout 状态记为 $\boldsymbol{y}_k$，终点 $\boldsymbol{y}_N=\boldsymbol{x}$。三个 mode 的例子中，$\boldsymbol{x}_R$ 是二维 reward 中心，与数据分量中心独立设置；$\pi_j,{\boldsymbol{m}}_j,s,\gamma_j,{\boldsymbol{\mu}}_{j,t},\nu_t,C_t$ 依次表示分量概率、中心、标准差、分量 posterior、条件均值、每坐标条件方差和带噪状态的每坐标方差，见例[1](/notes/diffusion-rl/ch-00/#ex-three-modes)和附录[A.2](#sec-1-2)。DDPM 中 $\beta_k,\alpha_k,\bar\alpha_k$ 是一步噪声方差、一步信号系数的平方及其累积乘积，见附录[A.3](#sec-1-3)。

<strong>策略梯度与逐步反馈。</strong>$p_{{\boldsymbol{\theta}},k},\rho_k,A_i$ 分别表示单步策略密度、新旧策略的概率比和第 $i$ 个样本的 advantage；$g_k,h_k,\varsigma_k,{\boldsymbol{\xi}}_k$ 是噪声系数、步长、漂移换元系数和标准高斯随机向量，见第[2.1](/notes/diffusion-rl/ch-02/#sec-2-1)节与第[3.1](/notes/diffusion-rl/ch-03/#sec-3-1)节。DenseGRPO 的 $U_k,\Delta_{i,k},\psi_k$ 是 ODE 后缀 reward、相邻状态的 reward 增量和校准后的噪声系数，见第[3.4](/notes/diffusion-rl/ch-03/#sec-3-4)节。BranchGRPO 的 $\mathcal B,\mathcal L(n),w_\ell^{(n)},\bar R(n)$ 是分支步骤集合、节点 $n$ 的后代叶节点集合、后代归一化权重和融合 reward；$\operatorname{path}$ 取连接路径，$\operatorname{child}(e)$ 取边 $e$ 的子节点，见第[3.5](/notes/diffusion-rl/ch-03/#sec-3-5)节。

<strong>DPO 与 Diffusion-DPO。</strong>$\boldsymbol{x}_w,\boldsymbol{x}_l,o_{\boldsymbol{\theta}}$ 是 winner、loser 和 preference logit，$\mathcal D$ 是偏好数据集。$p_{\mathrm{ref}}$ 是固定参考分布，$\lambda$ 控制 KL 正则尺度，$Z(c)$ 是归一化常数，见第[4.3](/notes/diffusion-rl/ch-04/#sec-4-2)节。Diffusion-DPO 中 ${\boldsymbol{z}}_k,q,\mathcal E_{\boldsymbol{\theta}},K_{\boldsymbol{\theta}},E_{{\boldsymbol{\theta}},k},\omega_k,\kappa_k$ 分别表示带噪状态、forward 路径分布、ELBO、路径 posterior 的 KL、denoising error、时间权重和正的梯度系数，见第[4.4](/notes/diffusion-rl/ch-04/#sec-4-3)节。这里的 $\boldsymbol{z}_k$ 是向量状态，$o_{\boldsymbol{\theta}}$ 是标量 logit，$K_{\boldsymbol{\theta}}$ 也不是样本个数。

<strong>最优控制与 Adjoint Matching。</strong>$V,C,H$ 分别是平均 reward、最优剩余代价与其指数变换；$\boldsymbol{b}_0,\boldsymbol{a},g,\boldsymbol\ell$ 分别是参考漂移、控制向量、噪声系数和 adjoint。$\lambda$ 在相关控制推导中给出 reward 与控制代价的相对尺度，见第[5.3](/notes/diffusion-rl/ch-05/#sec-4-4)节至第[5.5](/notes/diffusion-rl/ch-05/#sec-4-6)节。这里 $\partial_tC$ 表示 $C$ 的时间偏导；高斯例子中的 $C_t$ 则表示方差。此处 $\boldsymbol\ell$ 是向量，例[1](/notes/diffusion-rl/ch-00/#ex-three-modes)中的 $\ell$ 则是标量 reward 宽度。

<strong>RWR、AWM 与 NFT。</strong>RWR 的 $q_{\mathrm{R}},w_{\mathrm{R}},\lambda_{\mathrm{R}}$ 是重加权后的样本分布、非负回归权重与 KL 系数，见第[4.2](/notes/diffusion-rl/ch-04/#sec-5-1)节。AWM 的 $A,w_t$ 是冻结 advantage 与时间权重；其两步加噪推导另用 ${\boldsymbol{z}}_a,{\boldsymbol{z}}_b,\kappa$ 表示两个带噪状态及信号系数比，见第[6.1](/notes/diffusion-rl/ch-06/#sec-5-2)节与第[6.3](/notes/diffusion-rl/ch-06/#sec-5-3)节。NFT 的 $r,\tilde r,\boldsymbol{g}_r,A_r,\beta,\boldsymbol{d},\boldsymbol{h}$ 分别表示 goodness、其在给定重新加噪状态下的条件均值、goodness 与速度 target 的条件协方差、$2r-1$、分支系数、当前预测相对旧预测的变化和 ${\boldsymbol{u}}-{\boldsymbol{v}}_{\mathrm{old}}$ 残差，见第[6.2](/notes/diffusion-rl/ch-06/#sec-5-4)节。这里的 $\boldsymbol{h}$ 是向量，采样步长 $h_k$ 是标量；$\beta$ 也不同于 DDPM 的噪声方差 $\beta_k$。

<strong>ART 与统一路径推导。</strong>${\boldsymbol{v}}_f,\boldsymbol{\delta},\widehat{\boldsymbol{C}},\boldsymbol{G}_c$ 是重新加噪后的条件均值速度、它与实际旧速度的差、reward 与样本的协方差估计和归一化后的 target 增量，见第[6.4](/notes/diffusion-rl/ch-06/#sec-6-1)节与第[6.4.4](/notes/diffusion-rl/ch-06/#sec-6-2)节。$J_\omega$ 是网络在输入 $\omega=(\boldsymbol{y},t,c)$ 处对参数的 Jacobian，见式 [(H.8)](#eq-6-15)。路径推导中的 $P_{\boldsymbol{\theta}},Q,M_{\boldsymbol{\theta}},N,\boldsymbol{k}_{\boldsymbol{\theta}}$ 分别表示当前连续时间路径分布、用于采样的路径分布、current/proposal 的路径 log ratio、reference/proposal 的路径 log ratio 和归一化漂移差，见第[8.2](/notes/diffusion-rl/ch-08/#sec-7-1)节。$\widehat{\boldsymbol{D}},w_1,w_2$ 是统一局部 loss 中的向量估计、二次项系数和线性系数，各方法的具体取值见表[8.1](/notes/diffusion-rl/ch-08/#tab-local-losses)。

## J.8 字体、大小写与修饰符号的读法

<a id="appsec-I-7"></a>

我们把一个符号拆成“字母、字体、修饰和索引”来读：字母指明对象，粗体说明向量类型，帽号等修饰说明它是预测、估计或变换后的量，上下标说明时间、样本或模型版本。下面汇总本文的用法。

5pt

| <strong>记法与例子</strong>                                                                          | <strong>含义</strong>                                                                                                                                                                                                                                                                                                                                                                                                       |
|:----------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| <strong>记法与例子</strong>                                                                          | <strong>含义</strong>                                                                                                                                                                                                                                                                                                                                                                                                       |
| $\boldsymbol{y},\boldsymbol{v},\boldsymbol{\theta}$                                     | 粗体表示向量，分别可以是状态、速度输出和参数；用 $\boldsymbol{y}=(y_1,\ldots,y_d)^\top$ 表示一个 $d$ 维列向量，普通体 $y_j$ 是第 $j$ 个标量坐标。矩阵同样用粗体，如 $\boldsymbol{I}_d,\boldsymbol{\Sigma},\boldsymbol{J}_{\boldsymbol{z}}$，按所在定义给出维数。                                                                                                                                               |
| $\boldsymbol{x},\boldsymbol{y}_k,\boldsymbol{z}_t$                                      | 三个字母区分三种来源的状态：$\boldsymbol{x}$ 是数据或最终样本，$\boldsymbol{y}_k$ 是采样器产生的 rollout 状态（$\boldsymbol{y}_N=\boldsymbol{x}$），$\boldsymbol{z}_t$ 是由干净样本重新加噪得到的训练输入；函数的自变量也写 $\boldsymbol{z}$。标准高斯噪声记为 $\boldsymbol{e}$，$\epsilon$ 只用于 $\epsilon$-pred 的网络 $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$，噪声预测写作 $\hat{\boldsymbol{e}}$。 |
| $\mathbb E_{\boldsymbol{y}_{k+1}\sim p_{\boldsymbol{\theta},k}}$                        | 随机状态与它的取值用同一个小写字母，期望下标说明抽样分布；将期望写成积分时保持字母和下标一致。噪声沿用 $\boldsymbol{e},\boldsymbol{\xi}$，随机性由分布定义说明。                                                                                                                                                                                                                                               |
| $\hat{\boldsymbol{x}},\hat{\boldsymbol{e}},\widehat{\boldsymbol{C}}$                    | hat（帽号）表示预测或估计。前两者是干净样本和噪声的 pred；$\widehat{\boldsymbol{C}}$ 是用一批样本计算的协方差向量估计。帽号与粗体组合，表示“预测或估计得到的向量”。                                                                                                                                                                                                                                            |
| $\bar R,\bar{\boldsymbol{x}},\bar\alpha_k$                                              | bar（横线）在样本统计中表示平均，例如 $\bar R=K^{-1}\sum_iR_i$。DDPM 中 $\bar\alpha_k=\prod_{j=1}^k\alpha_j$ 专门表示信号系数的累积乘积，按该处定义读取。                                                                                                                                                                                                                                                      |
| $\widetilde{\boldsymbol{\mu}},\widetilde\beta_k$                                        | tilde（波浪号）区分经过条件化或重加权后得到的量。例如 DDPM 的 $\widetilde{\boldsymbol{\mu}}_k,\widetilde\beta_k$ 是后验高斯的均值和每坐标方差，NFT 的 $\tilde r(\boldsymbol{z},t)$ 是给定带噪状态后 goodness 的后验均值；具体变换由该段公式定义。                                                                                                                                                              |
| $da_t/dt,\ \partial_tC,\ \boldsymbol{y}^{\prime}$                                       | 导数一律写成 $d/dt$ 分式或偏导 $\partial_t$，不用上点或 prime。状态上的 prime 只表示下一状态，例如 $\boldsymbol{y}'$。                                                                                                                                                                                                                                                                                         |
| $\boldsymbol{y}_t,\boldsymbol{y}_k,\boldsymbol{y}_{k+1}^{(i)}$                          | 下标 $t$ 是连续时间，$k$ 是离散步骤，括号上标 $(i)$ 是第 $i$ 个样本或分支。单个坐标另按所在定义标记；索引本身不是向量。                                                                                                                                                                                                                                                                                        |
| $\boldsymbol{v}_{\boldsymbol{\theta}},\boldsymbol{v}_{\mathrm{old}},\boldsymbol{x}^{w}$ | 下标可以标记参数或版本：$\boldsymbol{\theta}$ 是当前参数，old、ref、data 分别指旧模型、参考模型和数据分布。上标 $w,l$ 在 preference pair 中标记 winner、loser，不是幂次。                                                                                                                                                                                                                                      |
| $\boldsymbol{v}^\star,p^\star,\boldsymbol{y}^{\top}$                                    | 星号只标记对应目标下的理想解或最优解（reward 中心因此记为 $\boldsymbol{x}_R$）；$\top$ 表示转置，把列向量变成行向量。两者的具体计算分别见相应推导与向量运算说明。                                                                                                                                                                                                                                              |
| $\mathbb R^d,\mathbb E_p,\mathcal N,\mathcal L$                                         | $\mathbb R^d$ 是 $d$ 维实向量空间，$\mathbb E_p$ 是在下标所注分布 $p$ 下的期望，下标一般不省；$\mathcal N$ 表示高斯分布，$\mathcal L$ 常用于 loss。花体也用于集合或数据集，名称和对象由首次定义说明。                                                                                                                                                                                                          |

例如 $\hat{\boldsymbol{x}}_{\boldsymbol{\theta}}(\boldsymbol{z}_t,t,c)$ 表示：参数为 $\boldsymbol{\theta}$ 的当前模型，给定重新加噪状态 $\boldsymbol{z}_t$、时间 $t$ 和 condition $c$ 后，对干净样本作出的 $d$ 维预测。去掉帽号的 $\boldsymbol{x}$ 是实际样本，预测向量的第 $j$ 个坐标写成普通体 $\hat x_j$。$\boldsymbol{v}_{\boldsymbol{\theta}}$ 本身已定义为网络速度预测，这里由参数下标和函数定义说明它是预测值。

再看 $\widehat{\boldsymbol{C}}$：这里的帽号表示有限样本估计，粗体表示估计结果是向量，其第 $j$ 个坐标估计 reward 与样本第 $j$ 个坐标的协方差。`\hat` 与 `\widehat` 只是帽号宽度不同；预测参数化的换算见式 [(A.17)](#eq-1-17)，协方差估计见式 [(J.6)](#eq-I-6)，转置和矩阵维数见附录[J.6](#appsec-I-5)。

随机变量与取值不再用大小写区分。$p_{\boldsymbol{\theta}}(\boldsymbol{y}_{0:N})$ 与 $p_{\boldsymbol{\theta}}(\boldsymbol{x})$ 在 DDPO 推导中分别表示轨迹联合密度与最终样本边缘密度，由自变量区分，见第[2.1](/notes/diffusion-rl/ch-02/#sec-2-1)节；大写 $P,Q$ 只用于连续时间路径的分布对象。

[^1]: 官方实现：<https://github.com/Wan-Video/Wan2.1/blob/main/wan/utils/fm_solvers.py>，核对 `get_sampling_sigmas` 与 `convert_model_output`，2026 年 10 月 16 日。
