---
book: "diffusion-theory"
order: 14
title: "附录：术语、数学记号与对象类型"
group: "appendix"
prevSlug: "12-recurring-ideas"
prevTitle: "第13章：几种反复用到的方法"
nextSlug: "appendix-code"
nextTitle: "附录：PyTorch 实现与运行方式"
---

本附录汇总全书共用的记号、概率与微分运算的约定、常用术语，以及一张跨章记号速查表。各模型专用的符号在正文首次使用处定义，这里只做索引。

<a id="notation"></a>

## 1. 记号约定

<strong>字体与维数。</strong> 向量与矩阵用粗斜体，标量、单个坐标与离散索引用普通体。例如 $\boldsymbol x\in\mathbb R^d$ 是数据向量，$x_i$ 是它的第 $i$ 个坐标；$\boldsymbol J\in\mathbb R^{d\times d}$ 是 Jacobian，$\boldsymbol I_d$ 是 $d$ 阶单位矩阵。网络参数记为 $\boldsymbol\theta\in\mathbb R^{n_\theta}$，维数 $n_\theta$ 与样本维数 $d$ 无关。代码中一个 mini-batch 是形状 `[B, d]` 的张量，推导中的单个样本是 $d$ 维列向量。

<strong>变量字母。</strong> 全书固定用下列字母，不在同一章内复用：

| 字母 | 含义 |
|---|---|
| $\boldsymbol x$ | 数据 |
| $\boldsymbol e$ | 噪声（源分布的样本） |
| $\boldsymbol z$ | 中间状态或查询位置；第 2 章中是 VAE 的 latent |
| $\boldsymbol y$ | ODE 的解轨迹 $\boldsymbol y_t$ |
| $t\in[0,1]$ | 生成时间，$t=0$ 为噪声，$t=1$ 为数据 |
| $\tau$ | diffusion 的加噪时间；$r$ 是反向时钟 |
| $k$ | 离散步索引 |

$\epsilon$ 只出现在噪声预测网络 $\boldsymbol\epsilon_{\boldsymbol\theta}$ 与名称 ε-pred 中；噪声预测的取值写作 $\hat{\boldsymbol e}$。生成时间 $t$、加噪时间 $\tau$、反向时钟 $r$ 与离散步 $k$ 的换算见[时间记号约定](/notes/diffusion-theory/03-ode-and-density/#convention-time)。同一条 Gaussian 路径在两个时钟下的系数写作 $a_t,b_t$ 与 $a_\tau,b_\tau$，不写 $a_{1-t}$ 这样的复合下标。

<strong>函数的输入顺序与切片。</strong> drift 与速度场写成"状态在前、时间在后"，如 $\boldsymbol f(\boldsymbol x,t)$、$\boldsymbol v(\boldsymbol x,t)$；代入随机过程的状态时写 $\boldsymbol f(\boldsymbol y_t,t)$。时间下标表示固定时间后的空间函数，如 $p_t(\boldsymbol z):=p(t,\boldsymbol z)$、$\boldsymbol v_t(\boldsymbol x):=\boldsymbol v(\boldsymbol x,t)$、$\boldsymbol\phi_t(\boldsymbol e):=\boldsymbol\phi(t,\boldsymbol e)$。参数下标表示固定参数后的函数，如模型密度 $p_{\boldsymbol\theta}$。第 2 章的 $\boldsymbol\phi$ 是 encoder 参数，第 3 章起的 $\boldsymbol\phi$ 是 flow，二者由自变量类型区分。

<a id="function-types"></a>

<strong>期望与密度。</strong> 期望一律写出抽样分布，如 $\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}$、$\mathbb E_{(\boldsymbol e,\boldsymbol x)\sim\pi}$；条件竖线右侧是固定的观测。只有在[布朗运动附录](/notes/diffusion-theory/appendix-brownian/#sec-brownian)等段首已经说明了全部随机源的推导中，才简写为 $\mathbb E[\cdot]$。密度用小写字母；Gaussian 路径的方差写作 $V_t$，某个过程自身的方差写作 $\tilde V_t$。$\boldsymbol v_t(\boldsymbol z)$ 是固定点处的函数值，代入随机状态后的 $\boldsymbol v_t(\boldsymbol z_t)$ 是随机向量。

<strong>导数。</strong> 导数都写出求导变量，如 $\frac{dV_t}{dt}$、$\partial_tp_t$，不用点号或撇号。score 写作 $\nabla_{\boldsymbol z}\log p$，对数据求导时写 $\nabla_{\boldsymbol x}$，一维时写 $\partial_y$。参数梯度 $\nabla_{\boldsymbol\theta}\mathcal L$ 与 score 的区别见 §3。

<strong>修饰符。</strong>

| 修饰符 | 含义 | 例子 |
|---|---|---|
| 尖号 $\hat{\ }$ | 模型预测或有限样本估计 | $\hat{\boldsymbol x}_{\boldsymbol\theta}$、$\hat{\boldsymbol e}$、$\hat{\boldsymbol m}=\frac1B\sum_b\boldsymbol x^{(b)}$ |
| 横线 $\bar{\ }$ | 跨步累积或区间平均 | $\bar\alpha_k=\prod_{j\le k}\alpha_j$、$\bar{\boldsymbol v}_h$ |
| 波浪号 $\tilde{\ }$ | 后验量或另一过程的对应量 | $\tilde{\boldsymbol\mu}_k,\tilde\beta_k$、$\tilde V_t$ |
| 星号 $^\star$ | 最优解或精确解 | $\pi^\star$、$\boldsymbol G^\star$、精确轨迹 $\boldsymbol y_t^\star$ |
| 撇号 $'$ | 另一个同类变量（不表示导数） | $\boldsymbol z'$、$\tau'$ |

<strong>Wiener 过程。</strong> [布朗运动附录](/notes/diffusion-theory/appendix-brownian/#sec-brownian)把一维标准 Wiener 过程记作 $w(t)$，网格增量记作 $d_k=w(t_{k+1})-w(t_k)$，对应正文的 $w_t$ 与 $\Delta w_k$；$(dw_t)^2=dt$ 的积分含义见[随机微分记号](/notes/diffusion-theory/appendix-brownian/#sec-differentials)。

<a id="probability"></a>

<a id="probability-basics"></a>

## 2. 分布、密度、期望与协方差怎样计算

概率分布 $P$ 描述随机样本落入状态空间各个区域的概率。当连续分布 $P$ 具有概率密度函数 $p:\mathbb R^d\to[0,\infty)$ 时，样本落入区域 $A\subseteq\mathbb R^d$ 的概率由积分 $P(A)=\int_Ap(\boldsymbol x)\,d\boldsymbol x$ 给出。将服从先验分布的随机输入送入确定性生成映射即可定义生成输出分布（见[生成分布定义](/notes/diffusion-theory/01-generative-objects/#eq-2)），若生成映射可逆且可微，则输出密度可通过[变量替换公式](/notes/diffusion-theory/03-ode-and-density/#eq-34)由雅可比行列式算出。有限训练集只给出样本点及其频率，不直接给出光滑的连续密度。需要对数据密度求导时，我们采用连续数据分布假设，或使用[Gaussian 平滑](/notes/diffusion-theory/04-learning-the-flow/#intro-empirical-gaussian-mixture)。密度函数在单个点上的取值 $p(\boldsymbol x)$ 可以大于 $1$，也可以在支撑集外取 $0$；当计算对数密度 $\log p(\boldsymbol x)$ 或 score $\nabla_{\boldsymbol x}\log p(\boldsymbol x)$ 时，均默认在满足 $p(\boldsymbol x)>0$ 的区域内进行。$d$ 维高斯分布及其密度函数的标准记法为：
$$
\begin{gathered}
\boldsymbol{x}\sim\mathcal N(\boldsymbol{m},\boldsymbol{\Sigma}),\qquad
\boldsymbol{m}\in\mathbb R^d,\quad \boldsymbol{\Sigma}\in\mathbb R^{d\times d},\\
\mathcal N(\boldsymbol{x};\boldsymbol{m},\boldsymbol{\Sigma})
=\frac{\exp[-\tfrac12(\boldsymbol{x}-\boldsymbol{m})^\top
\boldsymbol{\Sigma}^{-1}(\boldsymbol{x}-\boldsymbol{m})]}
{(2\pi)^{d/2}\det(\boldsymbol{\Sigma})^{1/2}}.
\end{gathered}
$$
上式要求协方差矩阵 $\boldsymbol\Sigma$ 对称正定：$\mathcal N(\boldsymbol m,\boldsymbol\Sigma)$ 表示概率分布，而带有分号的 $\mathcal N(\boldsymbol x;\boldsymbol m,\boldsymbol\Sigma)$ 表示在具体位置 $\boldsymbol x$ 处计算得到的标量密度值。正文中也将按密度 $p(\boldsymbol x)$ 抽样简写为 $\boldsymbol x\sim p(\boldsymbol x)$，并将两个分布之间的散度或距离简写为 $D_{\mathrm{KL}}(p\|q)$ 或 $W_2(p,q)$（详见[分布与密度约定](/notes/diffusion-theory/01-generative-objects/#convention-law-density)）。当需要在确定性输出附近构造光滑条件密度时，我们采用固定小方差的各向同性高斯分布，见[经验数据高斯平滑](/notes/diffusion-theory/04-learning-the-flow/#intro-empirical-gaussian-mixture)与[VAE 解码器似然](/notes/diffusion-theory/02-likelihood-and-elbo/#eq-vae-070)。

数学期望将函数在不同取值处的结果按概率密度加权积分。设随机向量 $\boldsymbol x$ 具有密度 $p_x(\boldsymbol x)$，对于向量值函数 $\boldsymbol{f}:\mathbb R^d\to\mathbb R^r$，其期望对每个输出坐标分别求积分，结果仍是一个确定的 $r$ 维向量：
$$
\mathbb E_{\boldsymbol x\sim p_x}[\boldsymbol{f}(\boldsymbol{x})]
=\int\boldsymbol{f}(\boldsymbol{x})p_x(\boldsymbol{x})\,d\boldsymbol{x}.
$$
设另一随机向量 $\boldsymbol y\sim p_y$ 取值于 $\mathbb R^r$，两者的联合密度为 $p_{xy}$，各自的均值向量分别为 $\boldsymbol{\mu}_x=\mathbb E_{\boldsymbol x\sim p_x}[\boldsymbol{x}]\in\mathbb R^d$ 与 $\boldsymbol{\mu}_y=\mathbb E_{\boldsymbol y\sim p_y}[\boldsymbol{y}]\in\mathbb R^r$，则它们的交叉协方差矩阵定义为外积的期望：
$$
\operatorname{Cov}(\boldsymbol{x},\boldsymbol{y})
=\mathbb E_{(\boldsymbol x,\boldsymbol y)\sim p_{xy}}[(\boldsymbol{x}-\boldsymbol{\mu}_x)
(\boldsymbol{y}-\boldsymbol{\mu}_y)^\top]\in\mathbb R^{d\times r}.
$$
特别地，单个随机向量 $\boldsymbol x$ 的协方差矩阵为 $\operatorname{Cov}(\boldsymbol{x}):=\operatorname{Cov}(\boldsymbol{x},\boldsymbol{x})\in\mathbb R^{d\times d}$。其第 $i$ 个对角元即为第 $i$ 个坐标的标量方差 $\operatorname{Var}(x_i)$，而矩阵的迹等于各坐标方差之和，即均方偏离距离 $\mathbb E_{\boldsymbol x\sim p_x}\|\boldsymbol{x}-\boldsymbol{\mu}_x\|^2=\operatorname{tr}\operatorname{Cov}(\boldsymbol{x})$。全书统一用 $\operatorname{Cov}$ 表示协方差矩阵（一维标量情形下为标量协方差），用 $\operatorname{Var}$ 表示标量方差。

条件期望是在固定某个已观测变量的条件下，按照后验条件密度对另一变量求加权平均：
$$
p(\boldsymbol{x}\mid\boldsymbol{z})
=\frac{p(\boldsymbol{z}\mid\boldsymbol{x})p(\boldsymbol{x})}{p(\boldsymbol{z})},\qquad \mathbb E_{\boldsymbol x\sim p(\boldsymbol x\mid\boldsymbol z)}[\boldsymbol x]
=\int\boldsymbol{x}\,p(\boldsymbol{x}\mid\boldsymbol{z})\,d\boldsymbol{x}.
$$
当固定的条件变量 $\boldsymbol z$ 改变时，条件期望 $\mathbb E_{\boldsymbol x\sim p(\boldsymbol x\mid\boldsymbol z)}[\boldsymbol x]$ 随之改变，因此它是关于 $\boldsymbol z$ 的确定性向量值函数；[均方误差回归的最优条件均值证明](/notes/diffusion-theory/04-learning-the-flow/#sec-2)与[高斯后验条件方差计算](/notes/diffusion-theory/04-learning-the-flow/#sec-4)均建立在这一运算之上。

<a id="sec-vae-0"></a>

KL 散度（Kullback–Leibler divergence）是对数密度比的期望。对同一空间上的正密度 $q,p$，沿用第 2 章所需的积分有限约定，有

<a id="eq-vae-001"></a>

$$
D_{\mathrm{KL}}(q(\boldsymbol z)\|p(\boldsymbol z))=\int q(\boldsymbol z)
\log\frac{q(\boldsymbol z)}{p(\boldsymbol z)}\,d\boldsymbol z.
$$
它等于 $\mathbb E_{\boldsymbol z\sim q}[\log(q(\boldsymbol z)/p(\boldsymbol z))]$。对 $\mathbb R^d$ 上的两个密度 $p,q$，同一个定义写为
$$
D_{\mathrm{KL}}(p\|q)
=\mathbb E_{\boldsymbol x\sim p}\!\left[\log\frac{p(\boldsymbol x)}{q(\boldsymbol x)}\right]
=\int p(\boldsymbol x)\log\frac{p(\boldsymbol x)}{q(\boldsymbol x)}\,d\boldsymbol x.
$$
由 Jensen 不等式，$-\mathbb E_{\boldsymbol x\sim q}\log(p/q)\ge-\log\mathbb E_{\boldsymbol x\sim q}[p/q]=0$；取等号恰好对应两个分布一致。单个位置的 log 密度比可以为负，非负的是对整个分布求平均后的 KL。第 2 章直接使用这一结果计算[ELBO 间隙](/notes/diffusion-theory/02-likelihood-and-elbo/#eq-vae-009)。2-Wasserstein 距离则比较搬运样本所需的距离：

对于具有有限二阶矩的两个分布 $P,Q$，2-Wasserstein 距离的平方定义为所有满足边缘约束的耦合分布 $\pi\in\Pi(P,Q)$ 下样本对欧氏距离平方的下确界：
$$
W_2(P,Q)^2=\inf_{\pi\in\Pi(P,Q)}
\mathbb E_{(\boldsymbol x,\boldsymbol y)\sim\pi}\|\boldsymbol x-\boldsymbol y\|^2.
$$
KL 散度逐点比较同一位置处的密度比值，而 $W_2$ 距离则在空间中寻找平均搬运代价最小的样本配对；两者的解析对比见[第 6 章的 Gaussian 算例](/notes/diffusion-theory/06-sampling-and-error/#sec-09-11)。

在一维标量推导中，随机变量记为普通体小写字母 $y,u,v$，其边缘密度与联合密度记为 $p_y,p_u,p_v$ 与 $p_{uv}$，均值记为 $\mu_y=\mathbb E_{y\sim p_y}[y]$、$\mu_u=\mathbb E_{u\sim p_u}[u]$ 与 $\mu_v=\mathbb E_{v\sim p_v}[v]$。标量方差与标量协方差分别计算为：

<a id="eq-scalar-variance-covariance"></a>

$$
\operatorname{Var}(y)=\mathbb E_{y\sim p_y}[(y-\mu_y)^2],\qquad \operatorname{Cov}(u,v)=\mathbb E_{(u,v)\sim p_{uv}}[(u-\mu_u)(v-\mu_v)].
$$
<a id="derivatives"></a>

## 3. 梯度、Jacobian、散度与时间导数

设 $f:\mathbb R^d\to\mathbb R$ 为可微标量函数，$\boldsymbol{v}:\mathbb R^d\to\mathbb R^d$ 为可微向量场，则梯度 $\nabla_{\boldsymbol x}f\in\mathbb R^d$（列向量）、雅可比矩阵 $\boldsymbol J_{\boldsymbol v}\in\mathbb R^{d\times d}$、散度 $\nabla\cdot\boldsymbol v\in\mathbb R$ 与拉普拉斯算子 $\Delta f\in\mathbb R$ 分别定义为：
$$
\begin{gathered}
\nabla_{\boldsymbol{x}}f=(\partial_{x_1}f,\ldots,\partial_{x_d}f)^\top,\qquad (\boldsymbol{J}_{\boldsymbol{v}})_{ij}=\partial_{x_j}v_i,\qquad \nabla\cdot\boldsymbol{v}=\sum_i\partial_{x_i}v_i
=\operatorname{tr}\boldsymbol{J}_{\boldsymbol{v}},\\
\Delta f=\sum_i\partial_{x_ix_i}f.
\end{gathered}
$$
注意区分拉普拉斯算子 $\Delta f$ 与[第 4 章参数化转换](/notes/diffusion-theory/04-learning-the-flow/#sec-5-2)中带时间下标的标量系数行列式 $\Delta_t=a_t\frac{db_t}{dt}-\frac{da_t}{dt}\,b_t$。

对于同时依赖时间与空间的函数 $f(t,\boldsymbol x)$，偏导数 $\partial_tf(t,\boldsymbol{x})$ 表示固定空间位置 $\boldsymbol x$ 时函数随时间的变化率，而沿轨迹的全导数 $\frac{d}{dt}f(t,\boldsymbol{y}_t)$ 则同时包含时刻推进与位置 $\boldsymbol y_t$ 移动带来的变化（两者的链式法则关系见[偏导与沿轨迹导数](/notes/diffusion-theory/appendix-continuity/#sec-2)）。同理，训练阶段的梯度 $\nabla_{\boldsymbol{\theta}}\mathcal L(\boldsymbol\theta)\in\mathbb R^{n_\theta}$ 对网络参数求导以更新模型，而扩散模型中的 score $\nabla_{\boldsymbol{x}}\log p_t(\boldsymbol x)\in\mathbb R^d$ 则固定模型参数、对样本状态坐标求导。

<a id="terms"></a>

## 4. 术语表

| 术语 | 含义 | 详见 |
|---|---|---|
| HVAE | 层次化 VAE：多层 latent，逐层生成、逐层编码。编码固定为 Gaussian 加噪、各层与数据同维时就是 DDPM | [第 2 章](/notes/diffusion-theory/02-likelihood-and-elbo/#sec-hvae)、[第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-ddpm-hvae) |
| SDE、diffusion | SDE 用 drift 与 Brownian 增量规定每一小步的随机转移；diffusion 模型由前向加噪、score 训练与反向生成组成 | [第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-sde-process-meaning) |
| flow、trajectory、velocity field | 速度场给出每个位置的瞬时速度；固定初值解 ODE 得到一条轨迹；从所有初值到当前状态的映射族就是 flow $\boldsymbol\phi_t$ | [第 3 章](/notes/diffusion-theory/03-ode-and-density/#sec-flow-definition) |
| 区间映射 | $\boldsymbol\phi_{t\leftarrow s}$：沿同一个 flow 从时刻 $s$ 的状态到时刻 $t$ 的状态 | [第 3 章](/notes/diffusion-theory/03-ode-and-density/#sec-flow-interval-map) |
| 微观、介观、宏观 | 依次指单条轨迹、速度场、整批样本的密度 | [第 3 章](/notes/diffusion-theory/03-ode-and-density/#sec-flow-three-levels)、[连续性附录](/notes/diffusion-theory/appendix-continuity/#sec-continuity-role) |
| NF、CNF | NF 串联 $K$ 个可逆层，密度由行列式累加；CNF 用速度场的 ODE 定义变换，密度由散度积分得到 | [第 3 章](/notes/diffusion-theory/03-ode-and-density/#tab-finite-continuous-flow) |
| FM、CFM | FM 回归边缘速度，CFM 回归条件速度标签；两者的参数梯度相同，训练时都不解 ODE | [第 3 章](/notes/diffusion-theory/03-ode-and-density/#tab-cnf-training-methods)、[第 4 章](/notes/diffusion-theory/04-learning-the-flow/#sec-cfm-gradient) |
| 仿射条件 flow | 固定数据端点后的条件映射 $\boldsymbol\psi_t(\boldsymbol e\mid\boldsymbol x)=\boldsymbol\mu_t(\boldsymbol x)+\sigma_t(\boldsymbol x)\boldsymbol e$ | [第 4 章](/notes/diffusion-theory/04-learning-the-flow/#sec-gaussian-affine-flow)、[连续性附录](/notes/diffusion-theory/appendix-continuity/#sec-continuity-role) |
| SMLD、NCSN | 在一串离散噪声层上学 score（网络称 NCSN），再从大噪声到小噪声逐层做 Langevin 采样 | [第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-unified-score-training)、[配方附录](/notes/diffusion-theory/appendix-method-recipes/#legacy-05-code-smld-md) |
| 扰动核 | $q_\tau(\boldsymbol z\mid\boldsymbol x)$：给定干净数据后，加噪到时刻 $\tau$ 的条件密度 | [第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-linear-sde-kernel) |
| sub-VP | drift 与 VP 相同、扩散系数更小的 SDE，条件标准差为 $1-e^{-B_\tau}$ | [第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-subvp-kernel)、[配方附录](/notes/diffusion-theory/appendix-method-recipes/#legacy-05-sec-subvp-kernel) |
| reverse diffusion、Euler–Maruyama | 反向 SDE 的两种离散格式：前者直接用前向链的单步增量，后者对连续 SDE 取步长；步长趋于零时一致 | [第 6 章](/notes/diffusion-theory/06-sampling-and-error/#sec-em-reverse-diffusion) |
| predictor、corrector | predictor 沿反向时间推进一步，corrector 在固定噪声水平上做 Langevin 校正 | [第 6 章](/notes/diffusion-theory/06-sampling-and-error/#sec-predictor-corrector) |
| SNR、cutoff | $\mathrm{SNR}=a_t^2/b_t^2$，对数记作 $\eta$；cutoff $\delta$ 是避免端点除零的截断时间。PC 采样器中名为 SNR 的超参数是位移范数比，含义不同 | [配方附录](/notes/diffusion-theory/appendix-method-recipes/#legacy-06-sec-pc-snr) |
| Tweedie 公式 | 由边缘 score 直接算出干净数据的后验均值，常用于采样最后一步的去噪 | [第 6 章](/notes/diffusion-theory/06-sampling-and-error/#sec-pc-denoising) |
| VE、VP | VE 保持信号、噪声方差不断增大；VP 同时衰减信号，标准 Gaussian 是它的平稳分布 | [第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-ve-discrete-origin) |
| coupling | 两个端点的联合分布 $\pi\in\Pi(P_0,P_1)$，决定训练时噪声与数据怎样配对 | [第 4 章](/notes/diffusion-theory/04-learning-the-flow/#intro-sec-3) |
| 概率路径 | 一族单时刻边缘分布 $(p_t)$；它不规定样本轨迹 | [第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-9) |
| velocity、drift | 分别是 ODE 与 SDE 的确定性部分；共享边缘时 $\boldsymbol v=\boldsymbol f-\frac12g^2\boldsymbol s$ | [第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-8-2) |
| score、denoiser | score 是 $\nabla_{\boldsymbol z}\log p_t$，denoiser 是干净数据的条件均值，两者由 Tweedie 公式换算 | [第 4 章](/notes/diffusion-theory/04-learning-the-flow/#sec-8-2) |
| condition | 生成时给定的类别、文本等附加信息；不同于概率论中的条件期望 | [第 1 章](/notes/diffusion-theory/01-generative-objects/#sec-generator) |
| mode、component | mode 是密度的局部极大点，component 是混合分布的一个分量；分量靠近时会合成一个 mode | [第 11 章](/notes/diffusion-theory/10-gaussian-mixture-experiments/#sec-mixture-task) |
| target、sample、rollout | 依次指回归标签、一次抽取的样本、按时间步迭代求解的完整状态序列 | [代码附录](/notes/diffusion-theory/appendix-code/#code-cfm) |
| CNF likelihood | 从 $t=1$ 反向解 ODE 并积分散度，得到数据的精确 log 密度 | [配方附录](/notes/diffusion-theory/appendix-method-recipes/#legacy-03-code-cnf) |
| MLE、adjoint、simulation-free | 最大似然训练；对 ODE 求参数梯度的低内存算法；训练循环中不解 ODE | [第 3 章](/notes/diffusion-theory/03-ode-and-density/#sec-framework-roadmap) |
| Rectified Flow、Stochastic Interpolants | 前者是直线插值的 CFM，再用 reflow 重新配对；后者允许一般插值与额外噪声 | [第 4 章](/notes/diffusion-theory/04-learning-the-flow/#sec-regression-method-map)、[第 10 章](/notes/diffusion-theory/09-stochastic-bridges/#sec-interpolant-framework) |
| backbone、skip、preconditioning | 主干网络；输入到输出的直连；随噪声尺度变化的输入、输出与跳连系数 | [第 4 章](/notes/diffusion-theory/04-learning-the-flow/#sec-15) |
| NFE | 生成一批样本时网络前向计算的次数：Euler 每步 1 次，Heun 每步 2 次 | [代码附录](/notes/diffusion-theory/appendix-code/#code-samplers) |
| OT、Sinkhorn、reflow | 平均平方距离最小的配对；熵正则 OT 的交替归一化算法；用 ODE 的起点与终点作新配对 | [第 8 章](/notes/diffusion-theory/07-coupling-ot-reflow/) |
| consistency、distillation | 一致性模型要求同一轨迹上各状态输出相同的终点；蒸馏用教师模型产生少步学生的训练目标 | [代码附录](/notes/diffusion-theory/appendix-code/#code-facm) |
| guidance、CFG、latent diffusion | 沿"更像条件 $c$"的方向外推 score；用条件与无条件场之差实现它；在 autoencoder 的 latent 中做 diffusion | [第 7 章](/notes/diffusion-theory/06b-conditional-guidance/) |
| KL、Wasserstein | KL 比较同一位置的密度比，要求支撑集相容；$W_2$ 比较搬运距离，支撑集不重叠时仍有定义 | [第 6 章](/notes/diffusion-theory/06-sampling-and-error/#sec-09-11) |
| Schrödinger bridge | 端点分布固定时，相对参考扩散过程路径 KL 最小的过程；参考过程为 Brownian 运动时，路径 KL 正比于 drift 平方的时间积分 | [第 10 章](/notes/diffusion-theory/09-stochastic-bridges/#sec-4) |
| FID、IS、LPIPS | 图像生成的评估指标：特征空间的 Gaussian 拟合距离；分类清晰度与多样性；两幅图像的感知差异 |  |
| ELBO、重建项 | $\log p_{\boldsymbol\theta}(\boldsymbol x)$ 的可计算下界；重建项是给定 latent 后观测的条件 log 密度 | [第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/#reconstruction-intuition) |
| JVP | Jacobian 与切向量的乘积，用一次前向计算得到；连续时间一致性训练用它求沿轨迹的导数 | [第 9 章](/notes/diffusion-theory/08-finite-step-generation/#eq-cm-jvp) |
| FACM | 同一个网络在 $t\in[0,1]$ 学剩余区间的平均速度，在扩展时间 $2-t$ 上学瞬时速度 | [第 9 章](/notes/diffusion-theory/08-finite-step-generation/#eq-facm-task-conditions) |
| EMA、stop-gradient | 参数的滑动平均；$\operatorname{sg}[\cdot]$ 保留数值但不求梯度 | [配方附录](/notes/diffusion-theory/appendix-method-recipes/#legacy-08-code-distillation)、[第 9 章](/notes/diffusion-theory/08-finite-step-generation/#eq-facm-target) |

<a id="likelihood-and-monte-carlo"></a>

<a id="sec-vae-14"></a>

## 5. MLE 回顾与 latent 积分的抽样实验

<a id="likelihood-meaning"></a>

### 5.1. Likelihood 与最大似然估计

我们先借一维正态分布说明密度（density）与似然（likelihood）的区别。设随机变量 $x\sim\mathcal N(\mu,1)$ 的方差固定为 $1$，均值 $\mu\in\mathbb R$ 为待学习的参数。当观测到具体取值 $x$ 时，正态密度函数与 likelihood 分别定义为

<a id="eq-likelihood-definition"></a>
$$
p_\mu(x)=\frac1{\sqrt{2\pi}}\exp\left[-\frac{(x-\mu)^2}{2}\right],\qquad L(\mu;x):=p_\mu(x).
$$
上式左右两端具有相同的代数形式，但自变量不同：固定参数 $\mu$ 而让 $x$ 变化时，$p_\mu(x)$ 是关于数据位置的概率密度函数，在小区间上的积分给出样本落入该区间的概率，并在整个实轴上满足 $\int p_\mu(x)\,dx=1$；固定已观测的样本 $x$ 而改变参数 $\mu$ 时，同一个表达式成为关于参数 $\mu$ 的函数 $L(\mu;x)$，称为参数 $\mu$ 在观测 $x$ 下的 likelihood，用于比较不同参数对当前观测数据的解释程度。由于自变量是 $\mu$，$L(\mu;x)$ 对 $\mu$ 的积分不必等于 $1$，它也不是参数的后验分布 $p(\mu\mid x)$。在固定方差的正态模型下，对 $L(\mu;x)$ 取负对数可得

<a id="eq-likelihood-log"></a>
$$
-\log L(\mu;x)
=\underbrace{\frac12\log(2\pi)}_{\text{与均值参数无关}}+\underbrace{\frac12(x-\mu)^2}_{\text{平方误差}}.
$$
右端第一项是不含 $\mu$ 的常数，第二项是预测均值 $\mu$ 与观测值 $x$ 的平方误差。参数固定时，$p_\mu(x)$ 作为密度描述不同观测值出现的相对可能性；观测固定时，同一个式子作为 likelihood $L(\mu;x)$ 用于比较并更新参数。在固定方差的 Gaussian 假设下，最大化 log likelihood 与最小化平方误差等价。对独立训练样本，MLE 最大化平均 log likelihood；[第 2 章](/notes/diffusion-theory/02-likelihood-and-elbo/#sec-vae-2)直接使用这一目标，将重点放在 latent 积分为什么难算。

样本数趋于无穷时，平均 log likelihood 收敛到数据分布下的期望。把它写成与数据密度 $p_{\mathrm{data}}$ 的比较：

<a id="eq-mle-kl"></a>

$$
\begin{aligned}
\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}[\log p_{\boldsymbol\theta}(\boldsymbol x)]
&=\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}[\log p_{\mathrm{data}}(\boldsymbol x)]-\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}\left[\log\frac{p_{\mathrm{data}}(\boldsymbol x)}{p_{\boldsymbol\theta}(\boldsymbol x)}\right]\\
&=\mathbb E_{\boldsymbol x\sim p_{\mathrm{data}}}[\log p_{\mathrm{data}}(\boldsymbol x)]-D_{\mathrm{KL}}(p_{\mathrm{data}}\|p_{\boldsymbol\theta}).
\end{aligned}
$$
第一项与 $\boldsymbol\theta$ 无关，所以最大化期望 log likelihood 等价于最小化 $D_{\mathrm{KL}}(p_{\mathrm{data}}\|p_{\boldsymbol\theta})$。第 1 章把数据密度记作 $p_1$，与这里的 $p_{\mathrm{data}}$ 是同一个函数。

<a id="experiment-prior-monte-carlo"></a>

### 5.2. 真正从 prior 抽样估计一次 likelihood

[正文的 prior Monte Carlo](/notes/diffusion-theory/02-likelihood-and-elbo/#eq-prior-monte-carlo)每次固定一个观测，对不同 latent 的条件密度取平均。为了同时知道真实答案，我们用一维模型 $z\sim\mathcal N(0,1)$、$x\mid z=z\sim\mathcal N(z,s^2)$，其中 $s>0$ 是固定观测标准差，decoder 为 $f(z)=z$。因此 $x=z+se$、$e\sim\mathcal N(0,1)$ 与 $z$ 独立，边缘密度为 $p(x)=\mathcal N(x;0,1+s^2)$。在给定观测 $x$ 后，将联合密度指数中的二次项配方，得到真实 posterior：

<a id="eq-monte-carlo-posterior"></a>

$$
\begin{gathered}
z^2+\frac{(x-z)^2}{s^2}
=\frac{1+s^2}{s^2}\left(z-\frac{x}{1+s^2}\right)^2+\frac{x^2}{1+s^2},\\
p(z\mid x)=\mathcal N(z;\mu_x,\nu_x),\qquad
\mu_x=\frac{x}{1+s^2},\quad \nu_x=\frac{s^2}{1+s^2}.
\end{gathered}
$$
我们再选一个近似 posterior 的 proposal（重要性采样中用来抽样的分布）$q(z\mid x)=\mathcal N(z;\mu_x,1.3^2\nu_x)$，并比较下面两个估计。proposal 比真实 posterior 宽一些，因此并未使用完全精确的 posterior：

<a id="eq-monte-carlo-comparison"></a>

$$
\begin{gathered}
z^{(r)}\overset{\mathrm{iid}}\sim\mathcal N(0,1),\qquad
\widehat p_M^{\mathrm{prior}}(x)=\frac1M\sum_{r=1}^M p(x\mid z^{(r)}),\\
\widetilde z^{(r)}\overset{\mathrm{iid}}\sim q(z\mid x),\qquad
\widehat p_M^{\mathrm{IS}}(x)=\frac1M\sum_{r=1}^M
\underbrace{\frac{p(\widetilde z^{(r)})p(x\mid\widetilde z^{(r)})}{q(\widetilde z^{(r)}\mid x)}}_{w(\widetilde z^{(r)})}.
\end{gathered}
$$
两个平均值都无偏估计 $p(x)$。在这个解析模型中，我们可以手工选择依赖 $x$ 的 proposal 来隔离抽样位置的影响；一般神经网络 VAE 并不知道真实 posterior，而是让 encoder 学习它。[单层 ELBO](/notes/diffusion-theory/02-likelihood-and-elbo/#eq-vae-008)所估计的是 $\mathbb E_{z\sim q}[\log w(z)]$，与这里的 $\mathbb E_{z\sim q}[w(z)]$ 是不同目标。

为什么正文用相对方差描述困难？记 $u_r=p(x\mid z^{(r)})$，独立抽样使不同 $u_r$ 的协方差为零，故

<a id="eq-monte-carlo-relative-variance"></a>

$$
\begin{aligned}
\operatorname{Var}\!\left[\frac1M\sum_{r=1}^M u_r\right]
&=\frac1{M^2}\sum_{r=1}^M\operatorname{Var}[u_r]
=\frac1M\left(\mathbb E_{z^{(1)}\sim p}[u_1^2]-p(x)^2\right),\\
\frac{\operatorname{Var}[\widehat p_M^{\mathrm{prior}}(x)]}{p(x)^2}
&=\frac1M\left(\frac{\mathbb E_{z^{(1)}\sim p}[u_1^2]}{p(x)^2}-1\right),\\
\mathbb E_{z^{(1)}\sim p}[u_1^2]
&=\int\mathcal N(z;0,1)\mathcal N(x;z,s^2)^2\,dz\\
&=\frac1{2\sqrt{\pi}s}\int\mathcal N(z;0,1)\mathcal N(x;z,s^2/2)\,dz
=\frac{\mathcal N(x;0,1+s^2/2)}{2\sqrt{\pi}s}.
\end{aligned}
$$
最后一行将两个相同 Gaussian 因子相乘得到方差减半的 Gaussian，再使用独立 Gaussian 和的边缘密度。重要性采样的相对方差则把第二矩换成 $\mathbb E_{z\sim q}[w(z)^2]$。由于 $w(z)=p(x)p(z\mid x)/q(z\mid x)$，可得

<a id="eq-monte-carlo-is-variance"></a>

$$
\frac{\operatorname{Var}[\widehat p_M^{\mathrm{IS}}(x)]}{p(x)^2}
=\frac1M\left(\int\frac{p(z\mid x)^2}{q(z\mid x)}\,dz-1\right).
$$
当 $q=p(\cdot\mid x)$ 时，所有样本的权重都等于 $p(x)$，方差为零；近似 posterior 的 proposal 是否有效，则取决于上式中的密度比。在本实验的 $x=4,s=0.1$ 下，真实边缘密度约为 $1.4414\times10^{-4}$，两个相对方差的系数分别约为 $18860.03/M$ 与 $0.09546/M$。prior 落入 posterior 均值两侧各两个标准差范围的概率仅约为 $6.85\times10^{-5}$，抽 $2048$ 次仍有约 $86.9\%$ 的概率一次也没落入该范围。我们用这个范围描述命中频率；积分并未截断到这个范围内。

<a id="fig-prior-monte-carlo"></a>

![同一解析模型中的抽样比较。左图为 prior、proposal 与真实 posterior 密度；右图在每个样本数下重复 512 次，线为估计值与真实值之比的中位数，色带为 10%–90% 分位区间。纵轴为 log 尺度，低于绘图区间的值截在下边界。prior 平均在少量抽样下经常严重低估，偶尔命中又会明显高估；集中在当前观测附近并补偿密度比后，估计在本例中稳定得多。](/notes-assets/diff_theory/figures/prior_monte_carlo.png)

复现脚本为 [`experiments/prior_monte_carlo.py`](experiments/prior_monte_carlo.py)，固定 seed 为 `20261101`；运行 `python experiments/prior_monte_carlo.py` 会重新输出矢量图、PNG 和[数值记录](experiments/prior_monte_carlo_checks.json)。脚本另用 Gauss–Hermite 积分核对 $\mathbb E_{z\sim q}[w]=p(x)$ 及 $\mathbb E_{z\sim q}[\log w]=\log p(x)-D_{\mathrm{KL}}(q\|p(\cdot\mid x))$，核对误差均小于 $10^{-10}$。实验说明的是这一模型中的抽样困难，并不把 encoder 的近似质量当作一般保证。

<a id="sec-notation-table"></a>

## 6. 全书统一记号速查

下表汇总跨章使用的记号。同一字母在不同章节有不同含义时，表中注明区分方式。

| 记号 | 含义 | 首次出现 |
|---|---|---|
| $\boldsymbol\theta\in\Theta\subseteq\mathbb R^{n_\theta}$ | 生成模型（decoder、速度或 score 网络）参数 | [第 2 章](/notes/diffusion-theory/02-likelihood-and-elbo/) |
| $\boldsymbol\phi\in\Phi\subseteq\mathbb R^{n_\phi}$ | encoder 参数 | [第 2 章](/notes/diffusion-theory/02-likelihood-and-elbo/) |
| $\boldsymbol\psi\in\Psi\subseteq\mathbb R^{n_\psi}$ | 带噪分类器参数（classifier guidance） | [第 7 章](/notes/diffusion-theory/06b-conditional-guidance/#sec-cg-clean-classifier) |
| $t\in[0,1]$ | 生成时间，$t=0$ 为噪声、$t=1$ 为数据 | [第 1 章](/notes/diffusion-theory/01-generative-objects/) |
| $\boldsymbol z$ | 第 2 章：VAE/HVAE 的低维 latent（$\boldsymbol z\in\mathbb R^m$）；第 3 章起：与数据同维的状态或位置变量，如插值状态 $\boldsymbol z_t$、带噪状态 $\boldsymbol z_\tau$ | [第 2 章](/notes/diffusion-theory/02-likelihood-and-elbo/)、[第 3 章](/notes/diffusion-theory/03-ode-and-density/) |
| $a_t,b_t$ 与 $a_\tau,b_\tau$ | 同一条路径在生成时钟与加噪时钟下的系数，在 $\tau=1-t$ 处相等 | [第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/#conv-two-clocks) |
| $\tau$ | diffusion 前向加噪时间，$\boldsymbol z_\tau=a_\tau\boldsymbol x+b_\tau\boldsymbol e$ | [第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/) |
| $a_t,b_t$ | Gaussian 路径的信号与噪声系数，$\boldsymbol z_t=a_t\boldsymbol x+b_t\boldsymbol e$ | [第 4 章](/notes/diffusion-theory/04-learning-the-flow/) |
| $\boldsymbol v_t(\boldsymbol z)$、$\boldsymbol v_{\boldsymbol\theta}(\boldsymbol z,t)$ | 精确的边缘速度场、速度网络 | [第 3 章](/notes/diffusion-theory/03-ode-and-density/)、[第 4 章](/notes/diffusion-theory/04-learning-the-flow/#sec-ideal-fm) |
| $\boldsymbol u_t(\boldsymbol z\mid c)$、$\boldsymbol u$ | 条件速度、训练用的速度标签；第 10 章 Schrödinger Bridge 中的 $\boldsymbol u_t$ 是控制 drift | [第 4 章](/notes/diffusion-theory/04-learning-the-flow/#sec-conditional-mixture) |
| $\boldsymbol D_t(\boldsymbol z)$、$\boldsymbol N_t(\boldsymbol z)$ | 最优数据预测、最优噪声预测，即给定 $\boldsymbol z_t=\boldsymbol z$ 时 $\boldsymbol x$、$\boldsymbol e$ 的条件均值 | [第 4 章](/notes/diffusion-theory/04-learning-the-flow/#eq-102) |
| $V_t,\ k_t,\ \kappa$ | 边缘方差、$\operatorname{Cov}(\boldsymbol u,\boldsymbol z_t)$ 的系数、线性 drift 或线性速度的系数 | [第 3 章](/notes/diffusion-theory/03-ode-and-density/#eq-18)、[第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-linear-sde-kernel) |
| $c_{\mathrm{shift}}$ | 时间偏移系数，大于 1 时网格向数据端集中 | [第 6 章](/notes/diffusion-theory/06-sampling-and-error/#eq-31) |
| $\eta=\log(a^2/b^2)$ | 对数信噪比（全书统一，不用 $\lambda$） | [第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-snr-elbo) |
| $\mathrm{SNR}_k=\bar\alpha_k/(1-\bar\alpha_k)$ | DDPM 第 $k$ 步信噪比；$\beta_k,\alpha_k,\bar\alpha_k$ 为 DDPM 调度 | [第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-snr-elbo) |
| $\bar\sigma$ | 固定的小平滑标准差 | [第 4 章](/notes/diffusion-theory/04-learning-the-flow/) |
| $\rho(t)$、$\lambda(t)$、$w(t)$ | 训练时间采样密度、CFM loss 权重、目标时间权重（均带自变量 $t$） | [第 4 章](/notes/diffusion-theory/04-learning-the-flow/) |
| $w$ | guidance 系数（常数，不带自变量；与 $w(t)$ 不同） | [第 7 章](/notes/diffusion-theory/06b-conditional-guidance/#eq-33) |
| $c$、$\varnothing$、$\pi(c)$ | condition、空条件、condition 的边缘分布 | [第 7 章](/notes/diffusion-theory/06b-conditional-guidance/#sec-cg-conditional-model) |
| $p_t(c\mid\boldsymbol z)$ | 带噪状态下 condition 的后验 | [第 7 章](/notes/diffusion-theory/06b-conditional-guidance/#eq-cg-noisy-posterior) |
| $\boldsymbol s_u,\boldsymbol s_c,\boldsymbol s_w$ | 无条件、条件、guided score | [第 7 章](/notes/diffusion-theory/06b-conditional-guidance/#eq-cg-scores) |
| $\boldsymbol v_u,\boldsymbol v_c,\boldsymbol v_w$ | 无条件、条件、guided 速度 | [第 7 章](/notes/diffusion-theory/06b-conditional-guidance/#eq-35) |
| $\tilde p_{t,w}$ | 倾斜密度 $\propto p_t^{1-w}p_t(\cdot\mid c)^w$ | [第 7 章](/notes/diffusion-theory/06b-conditional-guidance/#eq-34) |
| $\boldsymbol h=\boldsymbol E(\boldsymbol x)$ | latent diffusion 中 autoencoder 的 latent | [第 7 章](/notes/diffusion-theory/06b-conditional-guidance/#sec-cg-ldm) |
| $\bar{\boldsymbol v}_h$ | 长度为 $h$ 的区间平均速度 | [第 9 章](/notes/diffusion-theory/08-finite-step-generation/) |
| $\boldsymbol s_{\mathrm{real}},\boldsymbol s_{\mathrm{fake}}$ | DMD 中教师 score 与学生样本上的 score | [第 9 章](/notes/diffusion-theory/08-finite-step-generation/) |
| $\nu$ | 参考扩散噪声幅度 $\sqrt{2\nu}$ | [第 10 章](/notes/diffusion-theory/09-stochastic-bridges/) |
| $\gamma_t$、$\boldsymbol\zeta$ | interpolant 的额外噪声包络与 Gaussian 向量（不用 $\boldsymbol\eta$，以免与 $\eta$ 冲突） | [第 10 章](/notes/diffusion-theory/09-stochastic-bridges/#eq-1) |
| $\lambda$ | 共享边缘 SDE 族的采样噪声强度（常数，不带自变量；与 loss 权重 $\lambda(t)$ 不同） | [第 10 章](/notes/diffusion-theory/09-stochastic-bridges/#eq-8) |
| $h_t$ | Schrödinger 势（后向热方程的解）；与步长 $h$ 按是否带时间下标区分 | [第 10 章](/notes/diffusion-theory/09-stochastic-bridges/#eq-32) |
| $\boldsymbol\psi_t(\boldsymbol e\mid\boldsymbol x)$、$\boldsymbol\psi_t(\boldsymbol e,\boldsymbol x)$ | 条件映射：固定一端或两端时，时刻 $t$ 的状态 | [第 4 章](/notes/diffusion-theory/04-learning-the-flow/#sec-conditioning-choices) |
| $D_\Phi(\boldsymbol u,\boldsymbol v)$ | 由严格凸函数 $\Phi$ 定义的 Bregman 散度；平方误差与 KL 是特例 | [第 4 章](/notes/diffusion-theory/04-learning-the-flow/#sec-bregman-loss) |
| $t_{\bar t},\ c_{\bar t}$ | 调度变换的时间映射与缩放，$\bar{\boldsymbol z}_{\bar t}=c_{\bar t}\boldsymbol z_{t_{\bar t}}$ | [第 5 章](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-schedule-equivalence) |
| $\vartheta_t,\ \ell_t=w\log\vartheta_t$ | 一般 guidance 的倾斜势及其对数；$R_t$ 为倾斜族的守恒余项 | [第 7 章](/notes/diffusion-theory/06b-conditional-guidance/#eq-cg-tilt-residual) |
| $\boldsymbol g(\boldsymbol z,t,s)$、$\boldsymbol\phi^{\boldsymbol\theta}_{s\leftarrow t}$ | CTM 的外推终点及代入后的区间映射 | [第 9 章](/notes/diffusion-theory/08-finite-step-generation/#sec-ctm) |
| $\mathcal G_t$ | Markov 过程的生成元（不用 $\mathcal L_t$，以免与单时刻 loss 冲突） | [第 10 章](/notes/diffusion-theory/09-stochastic-bridges/#sec-generator-view) |
| $\mathcal V,\ \mathcal S=\mathcal V^d,\ \mathrm m$ | 词表、离散状态空间与 mask 记号 | [第 12 章](/notes/diffusion-theory/11-discrete-diffusion/#sec-ctmc) |
| $u_t(\boldsymbol y,\boldsymbol z)$、$u^i_t(y,\boldsymbol z)$ | CTMC 从 $\boldsymbol z$ 跳到 $\boldsymbol y$ 的速率及其第 $i$ 个位置的因子化分量 | [第 12 章](/notes/diffusion-theory/11-discrete-diffusion/#eq-ctmc-kernel) |
| $\chi_t,\ \omega_t$ | 离散混合路径的调度与跳跃速率 $\omega_t=\frac{1}{1-\chi_t}\frac{d\chi_t}{dt}$（不用 $\kappa$、$\lambda$，以免与线性 drift 系数、loss 权重冲突）；第 10 章生成元示例中的跳跃强度也记 $\omega_t$ | [第 12 章](/notes/diffusion-theory/11-discrete-diffusion/#eq-mixture-rate) |
| $p^i_{1\mid t}(y\mid\boldsymbol z)$ | 给定带噪序列时第 $i$ 个位置干净 token 的后验（离散 $x$-pred） | [第 12 章](/notes/diffusion-theory/11-discrete-diffusion/#eq-mixture-marginal-rate) |
