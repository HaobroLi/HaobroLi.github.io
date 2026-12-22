---
book: "diffusion-rl"
order: 19
title: "第 I 章 计算图与训练代码"
group: "appendix"
prevSlug: "app-h"
prevTitle: "第 H 章 正文省略的推导"
nextSlug: "app-j"
nextTitle: "第 J 章 英文术语与数学符号说明"
---

<a id="app-G"></a>

## I.1 冻结目标与两类梯度路径

<a id="appsec-G-1"></a>

设标量模型输出就是 $v_\theta=\theta$，当前参数为 $\theta_0$，希望输出增加的固定量为 $G$，target 为 $T=\operatorname{sg}(\theta_0+G)$。$\operatorname{sg}$ 保留数值并切断梯度，$\frac{dL}{d\theta}$ 表示 loss 对当前参数的导数。损失
$$
L(\theta)=(\theta-T)^2,
\qquad L(\theta_0)=G^2,
\qquad L'(\theta_0)=-2G.
$$
初始 loss 的数值只依赖 $G$，梯度却推动参数改变。原因是求导时 target 固定，而 current 自由变化。若把 target 写成参与反传的 $\theta+G$，loss 会成为恒等的 $G^2$，梯度变成零。两种计算图具有相同初始数值、不同导数。

训练代码中的差别也都是这一类：哪些量先算好并冻结，梯度又经过哪些网络调用。

## I.2 各方法冻结什么、梯度经过哪里

<a id="appsec-G-2"></a>

表[I.1](#tab-compute-graph)按这两个问题汇总训练代码，方法名链接到对应代码。

4pt

| <a id="tab-compute-graph"></a>      |                                       |                                                   |                                                                                                                   |
|:-------------------------------------|:--------------------------------------|:--------------------------------------------------|:------------------------------------------------------------------------------------------------------------------|
| <strong>方法</strong>                             | <strong>冻结的量</strong>                          | <strong>梯度经过</strong>                                      | <strong>实现时注意</strong>                                                                                                    |
| <strong>方法</strong>                             | <strong>冻结的量</strong>                          | <strong>梯度经过</strong>                                      | <strong>实现时注意</strong>                                                                                                    |
| [DDPO、Flow-GRPO](#code-ddpo)        | 已采样的状态、动作、advantage         | 当前步骤的条件概率                                | 过去步骤对访问状态的影响由 score 求和处理，不需要反传。TempFlow 只把完整随机轨迹换成同 seed 的 ODE–SDE–ODE 分支。 |
| [DRaFT](#code-draft)                 | 前 $N-N_{\mathrm{bp}}$ 步的状态       | 最后 $N_{\mathrm{bp}}$ 步的状态导数链             | $N_{\mathrm{bp}}=N$ 时为完整反传。即使只训练 LoRA，梯度也要穿过模型内部运算。                                     |
| [Adjoint Matching](#code-adjoint)    | 状态与 lean adjoint 给出的 target     | 当前控制的参数 Jacobian                           | 构造 target 时另外经过 reward 导数与 reference 的状态 Jacobian；两次求导之间冻结状态和 target。                   |
| [AWM](#code-awm)                     | 最终样本、advantage、旧误差           | 重新加噪状态上的一次网络调用                      | 最终样本的生成计算图已释放。                                                                                      |
| [NFT](#code-nft)                     | 最终样本、goodness、target            | 重新加噪状态上的一次网络调用                      | 每个样本先构造好 target，再做平方回归。                                                                           |
| [ART](#code-art)                     | ODE 访问状态、`v_old`、target         | 访问状态上的一次网络调用                          | 第二次更新仍用第一次之前保存的 `v_old` 与 target，所以 $\boldsymbol{d}\neq\boldsymbol{0}$，二次项开始起作用。     |
| [Diffusion-DPO](#code-diffusion_dpo) | reference 的两个 denoising error      | 当前模型在 winner、loser 上的两个 denoising error | 同一对图片共享时间与噪声；先相减得到 margin，再由 `softplus` 的导数得到这一对的权重。                             |
| [RWR](#code-rwr)                     | 由 reward 算出的样本权重              | 重新加噪状态上的一次网络调用                      | 二值版本把权重换成按阈值选出的 mask。有限 batch 的 softmax 是归一化权重的自归一化估计。                           |
| [DenseGRPO](#code-densegrpo)         | ODE 后缀评价、advantage、本轮噪声系数 | 当前步骤的条件概率                                | 逐状态完成全部剩余步数的后缀，每条 $N$ 步轨迹最多多出 $N(N+1)/2$ 次网络评估。                                     |
| [BranchGRPO](#code-branchgrpo)       | 整棵树、融合 reward、advantage        | 被选中的边的条件概率                              | 先用完整树计算融合值与 advantage，再剪枝；剪枝只改变参与反传的边。叶节点的融合值就是自身 reward。                 |

各方法的计算图

## I.3 代码约定

<a id="code-conventions"></a><strong>统一的代码记号。</strong>每段代码都从数据准备写到 optimizer 更新。我们固定一个 condition，使用同一个二维三个 mode 任务。网络只约定接口：`model(y,t)` 返回与 `y` 同形状的速度，`t` 可以是标量或末维为 1 的可广播张量；具体结构放在可运行示例的 `Velocity` 中，讲义不展开。

代码变量与公式符号一一对应：`y`、`y_next` 是当前与下一 rollout 状态 $\boldsymbol{y}_k,\boldsymbol{y}_{k+1}$，`x` 是最终样本或数据 $\boldsymbol{x}$，`z` 是重新加噪状态 $\boldsymbol{z}$，`eps` 是标准高斯噪声 $\boldsymbol{e}$，`u=x-eps` 是 matching target $\boldsymbol{u}$。`v`、`v_old`、`v_ref` 分别来自当前模型、采样模型与 reference；`target` 是训练时冻结的回归目标。`reward_value`、`advantage` 与 `logp` 沿坐标计算后为每个样本或转移的标量。代码统一用 `group_size`$=K$、`num_steps`$=N$、`d`$=2$；完整轨迹 `states` 的形状为 $[K,N+1,d]$，ART 保存每步更新前的状态，为 $[K,N,d]$。

`rounds` 是采样轮数，`epochs` 是同一批数据被完整遍历的次数，`batch_size` 是一次参数更新使用的行数，`lr` 是 Adam 学习率。各函数签名给出本例数值，其余方法参数在对应代码前说明。`old` 在一轮数据复用期间固定，`ref` 在指定训练过程内固定；NFT 在轮末对 `old` 做 EMA。普通 matching 沿坐标求和、沿样本平均，ART 沿坐标平均；逐步 PPO 沿保存的转移平均。`no_grad` 与 `detach` 标出停止梯度的位置，`history` 保存更新过程的 loss 等检查量。

所有生成过程使用 Euler 离散化。讲义代码运行的是同一个小规模任务，原论文实验结果由各工作后的原图展示。原图保持论文自己的符号与时间方向，图注注明原图号和版本；基础论文的图集中放在补充附录。公共函数的完整实现见[代码附录](#code-common)，基础论文原图见附录[A.5](#appsec-J-figures)。各训练函数位于 `torch_training.py`，以下导入供所有代码段共用。

```python
import torch
import torch.nn.functional as F
from torch_example import (
    reward, sample_data, frozen_copy, group_advantage, transition,
    gaussian_logp, collect_sde, collect_ode, ode_suffix,
)
from torch_algorithms import collect_tree, tree_advantage
```

## I.4 第[1](/notes/diffusion-rl/ch-01/#ch-1)章：Flow Matching 预训练

<a id="sec-impl-1"></a><a id="code-preliminary"></a><strong>PyTorch：Flow Matching 的训练循环。</strong>每次更新从三个 mode 的数据分布采 `x`，独立采 `t` 与 `eps`，构造重新加噪状态 `z` 和 target `u`，再计算 loss、反传并更新参数。`updates` 是 optimizer 更新次数。去噪轨迹的保存与 PPO 更新见[DDPO 代码](#code-ddpo)。

```python
def train_fm(model, updates=4, group_size=32, lr=1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for step in range(updates):
        x = sample_data(group_size)                  # [K, d], d=2
        eps = torch.randn_like(x)                   # [K, d]
        t = torch.rand(group_size, 1)                # [K, 1]
        z = t * x + (1 - t) * eps
        u = x - eps                                 # frozen velocity target
        v = model(z, t)                              # [K, d]
        loss = (v - u).square().sum(-1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    return history
```

## I.5 第[2](/notes/diffusion-rl/ch-02/#ch-2)章：DDPO 与 DRaFT

<a id="sec-impl-2"></a><a id="code-ddpo"></a><strong>PyTorch：DDPO 的 rollout、buffer 与重要性采样。</strong>我们先固定 old，保存完整 states 与每一步的 logp_old，再把最终 reward 减去组内均值得到 advantage。buffer 将 
$$
K,N
$$
 个转移展平成 K\*N 行；k 保存每行所属的步骤，ids 是随机打乱后的 minibatch 行号。一个 epoch 遍历全部行，多个 epoch 始终使用同一份旧密度和 advantage。ratio 的分子只重算已保存 y_next 的密度，不重新采 action。estimator 取 ppo 时使用下面的 clipping 更新，取 reinforce 时每轮只对完整 buffer 更新一次，使用 advantage 乘当前 logp 的 score-function loss。这里采用前文 flow 参数化的高斯 transition，展示 DDPO 的逐步 PPO surrogate；原始 DDPM sampler 只需按其公式提供 mu 与 std。

```python
def train_ddpo(model, rounds=2, group_size=32, num_steps=16,
               epochs=2, batch_size=64, lr=1e-3, clip_eps=0.2,
               estimator='ppo'):
    if estimator == 'reinforce':
        epochs, batch_size = 1, group_size * num_steps
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    times = torch.linspace(0, 1, num_steps + 1)
    g = torch.full((num_steps,), 0.5)
    history = []
    for iteration in range(rounds):
        old = frozen_copy(model)  # one behavior policy for this entire round
        with torch.no_grad():
            y = torch.randn(group_size, 2)
            states, logp_old = [y], []
            for k in range(num_steps):
                t, h = times[k], times[k + 1] - times[k]
                mu_old, std = transition(old, y, t, h, g[k])
                y_next = mu_old + std * torch.randn_like(y)
                logp_old.append(gaussian_logp(y_next, mu_old, std))
                states.append(y_next)
                y = y_next
            states = torch.stack(states, 1)          # [K, N+1, d]
            logp_old = torch.stack(logp_old, 1)      # [K, N]
            x = states[:, -1]                       # terminal sample
            reward_value = reward(x)                # [K]
            baseline = reward_value.mean()          # group baseline
            advantage = reward_value - baseline     # [K]
            # Each row of the buffer is ONE observed state/action pair.
            buffer = {
                'y': states[:, :-1].reshape(-1, 2),
                'y_next': states[:, 1:].reshape(-1, 2),
                'k': torch.arange(num_steps).repeat(group_size),
                'logp_old': logp_old.reshape(-1),
                'advantage': advantage[:, None].expand(-1, num_steps).reshape(-1),
            }
        num_transitions = group_size * num_steps
        for epoch in range(epochs):
            order = torch.randperm(num_transitions)
            for ids in order.split(batch_size):
                k = buffer['k'][ids]
                t = times[k, None]
                h = (times[k + 1] - times[k])[:, None]
                mu, std = transition(model, buffer['y'][ids], t, h, g[k, None])
                logp = gaussian_logp(buffer['y_next'][ids], mu, std)
                # Both densities evaluate the SAME saved x_next at SAME y.
                ratio = (logp - buffer['logp_old'][ids]).exp()
                advantage = buffer['advantage'][ids]
                objective = ratio * advantage
                clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantage
                if estimator == 'reinforce':
                    loss = -(advantage * logp).mean()  # one on-policy update
                else:
                    loss = -torch.minimum(objective, clipped).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                history.append((float(loss.detach()),
                                float((ratio.detach() - 1).abs().max())))
        # Next round takes a new snapshot and replaces the complete buffer.
    return history
```

<a id="code-draft"></a><strong>PyTorch：DRaFT、DRaFT-K 与 DRaFT-LV 的训练循环。</strong>mode 取 full、k 或 lv。full 保留所有采样步骤的计算图；k 只对最后 last_steps 步反传；lv 先冻结完整生成结果，再在 t_star 处采 repeats 组独立噪声。这里用线性 flow 的最后一步预测 x_pred。每次更新都重新采样，reward 保留对最终样本的梯度，因此不需要 old log probability 或 ratio。

```python
def train_draft(model, mode='full', rounds=2, group_size=32,
                num_steps=16, last_steps=3, repeats=4, lr=1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    times = torch.linspace(0, 1, num_steps + 1)
    history = []
    for iteration in range(rounds):
        y = torch.randn(group_size, 2)
        if mode == 'lv':
            with torch.no_grad():
                x = ode_suffix(model, y, times)      # [K, d], frozen endpoint
            t_star = times[-2]                      # last denoising time
            eps = torch.randn(repeats, group_size, 2)
            y = t_star * x[None] + (1 - t_star) * eps
            x_pred = y + (1 - t_star) * model(y, t_star)
            loss = -reward(x_pred).mean()            # average repeats and K
        else:
            keep = num_steps if mode == 'full' else last_steps
            for k in range(num_steps):
                t, h = times[k], times[k + 1] - times[k]
                if k < num_steps - keep:
                    with torch.no_grad():
                        y = y + h * model(y, t)      # DRaFT-K prefix
                else:
                    y = y + h * model(y, t)          # graph links retained
            x = y                                   # do NOT detach x
            loss = -reward(x).mean()
        optimizer.zero_grad()
        loss.backward()                             # through reward and sampler
        optimizer.step()
        history.append(float(loss.detach()))
        # The next update samples again with the updated network.
    return history
```

## I.6 第[3](/notes/diffusion-rl/ch-03/#ch-3)章：Flow-GRPO 系列

<a id="sec-impl-3"></a><a id="code-flow_grpo"></a><strong>PyTorch：Flow-GRPO 的完整训练循环。</strong>collect_sde 返回冻结的 states 
$$
K,N+1,d
$$
 与 logp_old 
$$
K,N
$$
，内部逐步存储过程与[DDPO 的展开代码](#code-ddpo)一致。advantage 在同一 condition 的 K 个最终 reward 上标准化，再广播到各采样步骤。ref 在整个训练期间固定，old 每轮刷新；KL 用同一状态下当前与 reference 的高斯均值计算，lambda_ref 控制其权重。

```python
def train_flow_grpo(model, rounds=2, group_size=32, num_steps=16,
                    epochs=2, batch_size=64, lr=1e-3,
                    clip_eps=0.2, lambda_ref=0.01):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    ref = frozen_copy(model)                        # fixed across all rounds
    times = torch.linspace(0, 1, num_steps + 1)
    g = torch.full((num_steps,), 0.5)
    history = []
    for iteration in range(rounds):
        old = frozen_copy(model)                    # refreshed each round
        y_seed = torch.randn(group_size, 2)
        states, logp_old = collect_sde(old, y_seed, times, g)
        with torch.no_grad():
            x = states[:, -1]
            reward_value = reward(x)
            advantage = (reward_value - reward_value.mean())
            advantage = advantage / reward_value.std(unbiased=False).clamp_min(1e-8)
            # Keep the trajectories and old log densities throughout all epochs.
            y = states[:, :-1].reshape(-1, 2)
            y_next = states[:, 1:].reshape(-1, 2)
            k_all = torch.arange(num_steps).repeat(group_size)
            logp_old = logp_old.reshape(-1)
            advantage = advantage[:, None].expand(-1, num_steps).reshape(-1)
        for epoch in range(epochs):
            for ids in torch.randperm(len(y)).split(batch_size):
                k = k_all[ids]
                t, h = times[k, None], (times[k + 1] - times[k])[:, None]
                mu, std = transition(model, y[ids], t, h, g[k, None])
                logp = gaussian_logp(y_next[ids], mu, std)
                ratio = (logp - logp_old[ids]).exp()
                objective = torch.minimum(
                    ratio * advantage[ids],
                    ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantage[ids])
                with torch.no_grad():
                    mu_ref, _ = transition(ref, y[ids], t, h, g[k, None])
                kl = ((mu - mu_ref).square() / (2 * std.square())).sum(-1)
                loss = (-objective + lambda_ref * kl).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                history.append((float(loss.detach()),
                                float((ratio.detach() - 1).abs().max())))
    return history
```

<a id="code-tempflow"></a><strong>PyTorch：TempFlow 的分支采样与更新。</strong>每轮先均匀选分支步骤 k，用一个 y_seed 运行 ODE 前缀，再从共同状态采 group_size 个 SDE action，各自运行 ODE 后缀得到 x。训练 buffer 只需保存这一步的 y、y_next、logp_old 和 advantage。time_weight 是该步标准差除以所有步骤标准差的平均值；本例 g 和步长恒定，所以该权重为 1，改用时间变化的 g 即会产生不同权重。

```python
def train_tempflow(model, rounds=2, group_size=32, num_steps=16,
                   epochs=2, batch_size=16, lr=1e-3, clip_eps=0.2):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    times = torch.linspace(0, 1, num_steps + 1)
    g = torch.full((num_steps,), 0.5)
    history = []
    for iteration in range(rounds):
        old = frozen_copy(model)
        k = int(torch.randint(num_steps, ()))        # one branch time per group
        t, h = times[k], times[k + 1] - times[k]
        with torch.no_grad():
            y_seed = torch.randn(1, 2)
            y_shared = ode_suffix(old, y_seed, times[:k + 1])
            y = y_shared.expand(group_size, -1).clone()
            mu_old, std = transition(old, y, t, h, g[k])
            y_next = mu_old + std * torch.randn_like(y)
            logp_old = gaussian_logp(y_next, mu_old, std)
            x = ode_suffix(old, y_next, times, start=k + 1)
            reward_value = reward(x)
            advantage = group_advantage(reward_value)
            time_weight = std / (g * torch.diff(times).sqrt()).mean()
            # y, x_next, logp_old, advantage are the saved one-step buffer.
        for epoch in range(epochs):
            for ids in torch.randperm(group_size).split(batch_size):
                mu, std = transition(model, y[ids], t, h, g[k])
                logp = gaussian_logp(y_next[ids], mu, std)
                ratio = (logp - logp_old[ids]).exp()
                objective = torch.minimum(
                    ratio * advantage[ids],
                    ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantage[ids])
                loss = -time_weight * objective.mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                history.append(float(loss.detach()))
    return history
```

<a id="code-densegrpo"></a><strong>PyTorch：DenseGRPO 的后缀评价、更新与噪声校准。</strong>每条 SDE 轨迹保存 N+1 个状态；我们分别从这些状态完成 ODE 后缀，得到 value 
$$
K,N+1
$$
，相邻差 delta 
$$
K,N
$$
 再按每个步骤的 K 个样本标准化。训练时使用本轮保存的 g_old 计算 ratio。完成更新后，按 delta 的正负样本数量差决定下一轮噪声增减：count_tol 是数量差阈值，noise_step 是调整幅度，本例将 g 的下界设为 0.05。

```python
def train_densegrpo(model, rounds=2, group_size=32, num_steps=16,
                    epochs=2, batch_size=64, lr=1e-3, clip_eps=0.2,
                    noise_step=0.02, count_tol=4):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    times = torch.linspace(0, 1, num_steps + 1)
    g = torch.full((num_steps,), 0.5)
    history = []
    for iteration in range(rounds):
        old = frozen_copy(model)
        g_old = g.clone()                           # noise used to collect data
        y_seed = torch.randn(group_size, 2)
        states, logp_old = collect_sde(old, y_seed, times, g_old)
        with torch.no_grad():
            values = []
            for k in range(num_steps + 1):
                x = ode_suffix(old, states[:, k], times, start=k)
                values.append(reward(x))
            value = torch.stack(values, 1)           # [K, N+1]
            delta = value[:, 1:] - value[:, :-1]     # [K, N]
            advantage = group_advantage(delta)       # normalize over K at each k
            y = states[:, :-1].reshape(-1, 2)
            y_next = states[:, 1:].reshape(-1, 2)
            k_all = torch.arange(num_steps).repeat(group_size)
            logp_old, advantage = logp_old.reshape(-1), advantage.reshape(-1)
        for epoch in range(epochs):
            for ids in torch.randperm(len(y)).split(batch_size):
                k = k_all[ids]
                t, h = times[k, None], (times[k + 1] - times[k])[:, None]
                mu, std = transition(model, y[ids], t, h, g_old[k, None])
                logp = gaussian_logp(y_next[ids], mu, std)
                ratio = (logp - logp_old[ids]).exp()
                objective = torch.minimum(
                    ratio * advantage[ids],
                    ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantage[ids])
                loss = -objective.mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                history.append(float(loss.detach()))
        # Calibrate only the NEXT rollout; saved data retain g_old.
        count_pos, count_neg = (delta > 0).sum(0), (delta < 0).sum(0)
        balanced = (count_pos - count_neg).abs() < count_tol
        g = (g_old + torch.where(balanced, noise_step, -noise_step)).clamp_min(0.05)
    return history
```

<a id="code-branchgrpo"></a><strong>PyTorch：BranchGRPO 的整树采样、pruning 与更新。</strong>collect_tree 保存节点状态 y、父节点 parent、深度 depth、入边 logp_old 与逐层节点 levels；tree_advantage 用完整树的叶节点 reward 做后代融合，再按深度归一化。这两个函数的完整实现见[代码附录](#code-common)。num_children 控制分支数，corr_scale 控制独立噪声相对共享噪声的尺度，fusion_beta 控制后缀路径权重。这里在融合后保留 reward 最高和最低的各 keep_extreme 条叶路径，并跳过宽度为 prune_depths 的滑动时间窗口。selected_edges 用集合保存入边，避免共享前缀被重复计数。

```python
def train_branchgrpo(model, rounds=2, num_steps=16, epochs=2,
                     batch_size=16, lr=1e-3, clip_eps=0.2,
                     num_children=4, corr_scale=1.0, fusion_beta=1.0,
                     keep_extreme=2, prune_depths=1):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    times = torch.linspace(0, 1, num_steps + 1)
    g = torch.full((num_steps,), 0.5)
    splits = {0, num_steps // 2}                     # two branching depths
    history = []
    for iteration in range(rounds):
        old = frozen_copy(model)
        y_seed = torch.randn(1, 2)
        tree = collect_tree(old, y_seed, times, g, splits,
                            num_children, corr_scale)
        y, parent, depth, logp_old, levels = tree
        # Every node stores its state and its incoming edge's old log density.
        advantage = tree_advantage(tree, fusion_beta)
        parent = torch.tensor(parent)
        depth = torch.tensor(depth)
        # Prune only AFTER all leaves have contributed to reward fusion.
        leaves = torch.tensor(levels[-1])
        ranked = leaves[reward(y[leaves]).argsort()]
        selected_leaves = torch.cat([ranked[:keep_extreme], ranked[-keep_extreme:]])
        selected_edges = set()
        skipped = set(range(iteration, min(iteration + prune_depths, num_steps)))
        for leaf in selected_leaves.tolist():
            child = leaf
            while child != 0:
                k = int(depth[child]) - 1
                if k not in skipped:
                    selected_edges.add(child)       # shared edges counted once
                child = int(parent[child])
        edge_ids = torch.tensor(sorted(selected_edges))
        for epoch in range(epochs):
            order = edge_ids[torch.randperm(len(edge_ids))]
            for child in order.split(batch_size):
                k = depth[child] - 1
                t, h = times[k, None], (times[k + 1] - times[k])[:, None]
                mu, std = transition(model, y[parent[child]], t, h, g[k, None])
                logp = gaussian_logp(y[child], mu, std)
                ratio = (logp - logp_old[child]).exp()
                objective = torch.minimum(
                    ratio * advantage[child],
                    ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantage[child])
                loss = -objective.mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                history.append(float(loss.detach()))
        # A new tree is generated with the updated network next round.
    return history
```

<a id="code-mixgrpo"></a><strong>PyTorch：MixGRPO 的混合采样与窗口内更新。</strong>collect_mixed 在窗口内用 transition 的高斯转移并保存状态、动作与旧 log probability，窗口外用旧模型的 Euler ODE，不保存任何训练数据。同一组轨迹共用一个窗口；每轮结束后左端点 left 按 stride 前移，直到窗口贴到最后一步。window_size 是窗口长度 $w$。

```python
@torch.no_grad()
def collect_mixed(old, y, times, g, window):
    """SDE steps inside the window, Euler ODE steps outside it."""
    y_win, y_next_win, logp_old = [], [], []
    for k in range(len(times) - 1):
        t, h = times[k], times[k + 1] - times[k]
        if k in window:                             # stochastic, keep the transition
            mu, std = transition(old, y, t, h, g[k])
            y_next = mu + std * torch.randn_like(y)
            y_win.append(y); y_next_win.append(y_next)
            logp_old.append(gaussian_logp(y_next, mu, std))
        else:                                       # deterministic, nothing to train
            y_next = y + h * old(y, t)
        y = y_next
    return y, torch.stack(y_win, 1), torch.stack(y_next_win, 1), torch.stack(logp_old, 1)

def train_mixgrpo(model, rounds=4, group_size=32, num_steps=16, window_size=4,
                  stride=2, epochs=2, batch_size=64, lr=1e-3, clip_eps=0.2):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    times = torch.linspace(0, 1, num_steps + 1)
    g = torch.full((num_steps,), 0.5)
    left, history = 0, []
    for iteration in range(rounds):
        old = frozen_copy(model)
        window = list(range(left, left + window_size))   # fixed within the group
        x, y, y_next, logp_old = collect_mixed(old, torch.randn(group_size, 2), times, g, window)
        with torch.no_grad():
            reward_value = reward(x)
            advantage = (reward_value - reward_value.mean())
            advantage = advantage / reward_value.std(unbiased=False).clamp_min(1e-8)
            k_all = torch.tensor(window).repeat(group_size)
            y, y_next = y.reshape(-1, 2), y_next.reshape(-1, 2)
            logp_old = logp_old.reshape(-1)
            advantage = advantage[:, None].expand(-1, window_size).reshape(-1)
        for epoch in range(epochs):
            for ids in torch.randperm(len(y)).split(batch_size):
                k = k_all[ids]
                t, h = times[k, None], (times[k + 1] - times[k])[:, None]
                mu, std = transition(model, y[ids], t, h, g[k, None])
                ratio = (gaussian_logp(y_next[ids], mu, std) - logp_old[ids]).exp()
                objective = torch.minimum(
                    ratio * advantage[ids],
                    ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantage[ids])
                loss = -objective.mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                history.append(float(loss.detach()))
        left = min(left + stride, num_steps - window_size)  # slide after each round
    return history
```

## I.7 第[4](/notes/diffusion-rl/ch-04/#ch-4)章：RWR、DPO 与 Diffusion-DPO

<a id="sec-impl-4"></a><a id="code-rwr"></a><strong>PyTorch：RWR 的在线重加权回归。</strong>每轮 old 生成一批 x，按 reward/lambda_reward 的 softmax 计算非负 weight，并乘 group_size 使组内平均权重为 1。x 与 weight 在本轮固定，每个 minibatch 重新采 t 和 eps，构造 matching target。这里时间权重取 1；一轮回归完成后用更新后的模型重新生成样本。

```python
def train_rwr(model, rounds=2, group_size=32, num_steps=16,
              epochs=2, batch_size=16, lr=1e-3, lambda_reward=0.5):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    times = torch.linspace(0, 1, num_steps + 1)
    history = []
    for iteration in range(rounds):
        old = frozen_copy(model)
        with torch.no_grad():
            y_seed = torch.randn(group_size, 2)
            x = ode_suffix(old, y_seed, times)
            reward_value = reward(x)
            weight = group_size * (reward_value / lambda_reward).softmax(0)
        for epoch in range(epochs):
            for ids in torch.randperm(group_size).split(batch_size):
                t = torch.rand(len(ids), 1)
                eps = torch.randn_like(x[ids])
                z = t * x[ids] + (1 - t) * eps
                u = x[ids] - eps
                v = model(z, t)
                error = (v - u).square().sum(-1)
                loss = (weight[ids] * error).mean()  # time weight is 1 in this demo
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                history.append(float(loss.detach()))
    return history
```

<a id="code-dpo"></a><strong>PyTorch：DPO 的 preference 数据与训练循环。</strong>为了直接算出端点密度，我们使用同一三个 mode 的高斯混合分布，把三个中心 means 作为待优化参数；means_ref、分量方差与混合概率固定。每对候选的 reward 决定 winner 与 loser，整份 preference 数据和 reference log density 在训练前保存。lambda_pref 是偏好 logit 的系数。这里的 log_density 完整写出了三个高斯密度的混合；后续 Diffusion-DPO 再换回速度网络。

```python
def train_dpo(epochs=2, num_pairs=64, batch_size=16, lr=1e-3,
              lambda_pref=1.0):
    # Exact endpoint-density example: optimize the three mode centers.
    means_ref = torch.tensor([[-2., 0.], [2., 0.], [0., 2.]])
    means = torch.nn.Parameter(means_ref.clone())
    optimizer = torch.optim.Adam([means], lr=lr)
    std = 0.35
    def log_density(x, centers):
        component = torch.distributions.Normal(centers, std)
        logp_mode = component.log_prob(x[:, None]).sum(-1)
        return logp_mode.logsumexp(-1) - torch.log(x.new_tensor(3.))
    with torch.no_grad():
        pair = sample_data(2 * num_pairs).reshape(num_pairs, 2, 2)
        reward_value = reward(pair)                  # [pairs, two candidates]
        winner = reward_value.argmax(1)
        ids = torch.arange(num_pairs)
        x_w, x_l = pair[ids, winner], pair[ids, 1 - winner]
        logp_ref_w = log_density(x_w, means_ref)
        logp_ref_l = log_density(x_l, means_ref)
    history = []
    for epoch in range(epochs):                      # reuse fixed preference data
        for ids in torch.randperm(num_pairs).split(batch_size):
            logp_w = log_density(x_w[ids], means)
            logp_l = log_density(x_l[ids], means)
            margin = lambda_pref * (
                (logp_w - logp_ref_w[ids]) - (logp_l - logp_ref_l[ids]))
            loss = F.softplus(-margin).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            history.append(float(loss.detach()))
    return history, means.detach()
```

<a id="code-diffusion_dpo"></a><strong>PyTorch：Diffusion-DPO 的数据准备与训练循环。</strong>先用固定 ref 生成候选 pair，按 reward 保存 x_w 与 x_l；每次更新重新采 t 与 eps，同一对样本共享它们，以计算当前模型和 ref 的四个 denoising error。代码沿用线性 flow 的 epsilon-pred 换算 eps_pred=z-t\*v，kappa 是本例取为常数的偏好误差系数，坐标误差求和。这是前文参数化换算后的实现，原始 DDPM 的时间权重按其 schedule 计算。

```python
def train_diffusion_dpo(model, epochs=2, num_pairs=64, batch_size=16,
                        num_steps=16, lr=1e-3, kappa=1.0):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    ref = frozen_copy(model)
    times = torch.linspace(0, 1, num_steps + 1)
    with torch.no_grad():
        y_seed = torch.randn(2 * num_pairs, 2)
        pair = ode_suffix(ref, y_seed, times).reshape(num_pairs, 2, 2)
        reward_value = reward(pair)
        winner = reward_value.argmax(1)
        ids = torch.arange(num_pairs)
        x_w, x_l = pair[ids, winner], pair[ids, 1 - winner]
    history = []
    for epoch in range(epochs):
        for ids in torch.randperm(num_pairs).split(batch_size):
            t = torch.rand(len(ids), 1)              # shared time within each pair
            eps = torch.randn(len(ids), 2)          # shared noise within each pair
            z_w = t * x_w[ids] + (1 - t) * eps
            z_l = t * x_l[ids] + (1 - t) * eps
            eps_pred_w = z_w - t * model(z_w, t)     # linear-flow parameterization
            eps_pred_l = z_l - t * model(z_l, t)
            with torch.no_grad():
                eps_ref_w = z_w - t * ref(z_w, t)
                eps_ref_l = z_l - t * ref(z_l, t)
            error_w = (eps_pred_w - eps).square().sum(-1)
            error_l = (eps_pred_l - eps).square().sum(-1)
            error_ref_w = (eps_ref_w - eps).square().sum(-1)
            error_ref_l = (eps_ref_l - eps).square().sum(-1)
            margin = -kappa * ((error_w - error_ref_w) - (error_l - error_ref_l))
            loss = F.softplus(-margin).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            history.append(float(loss.detach()))
    return history
```

## I.8 第[5](/notes/diffusion-rl/ch-05/#ch-control)章：Adjoint Matching

<a id="sec-impl-5"></a><a id="code-adjoint"></a><strong>PyTorch：Lean Adjoint Matching 的 rollout、反向递推与回归。</strong>本例从 delta=0.05 开始离散化 memoryless SDE，初始状态由 reference 在该时刻的边缘分布生成。先保存 old 的轨迹，再由终点 cost 对 `x` 的梯度初始化 adjoint；逆序通过 reference drift 对状态的 Jacobian-vector product 得到每步 target。ref 参数固定，但计算 vjp 时 y 需要梯度。全部 target 固定后才开始 minibatch 回归；weight 中的 num_steps 补偿均匀抽取步骤，使平均对应时间积分的离散求和。lambda_reward 控制终端 cost 的尺度。

```python
def train_adjoint(model, rounds=2, group_size=32, num_steps=64,
                  epochs=2, batch_size=64, lr=1e-3, lambda_reward=1.0):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    ref = frozen_copy(model)
    delta = 0.05                                    # truncate singular t=0
    times = torch.linspace(delta, 1, num_steps + 1)
    g = (2 * (1 - times[:-1]) / times[:-1]).sqrt()
    history = []
    for iteration in range(rounds):
        old = frozen_copy(model)
        x_data, eps = sample_data(group_size), torch.randn(group_size, 2)
        y_seed = delta * x_data + (1 - delta) * eps   # reference marginal at delta
        states, _ = collect_sde(old, y_seed, times, g)
        x = states[:, -1].detach().requires_grad_()
        cost = -reward(x).sum() / lambda_reward
        adjoint = torch.autograd.grad(cost, x)[0].detach()
        targets = [None] * num_steps
        for k in reversed(range(num_steps)):
            t, h = times[k], times[k + 1] - times[k]
            y = states[:, k].detach().requires_grad_()
            v_ref = ref(y, t)                        # params frozen, y differentiable
            drift_ref = 2 * v_ref - y / t            # memoryless reference drift
            vjp = torch.autograd.grad(drift_ref, y, adjoint)[0]
            adjoint = (adjoint + h * vjp).detach()    # backward Euler recursion
            targets[k] = (v_ref - 0.5 * g[k]**2 * adjoint).detach()
        y = states[:, :-1].reshape(-1, 2)
        target = torch.stack(targets, 1).reshape(-1, 2)
        k_all = torch.arange(num_steps).repeat(group_size)
        for epoch in range(epochs):
            for ids in torch.randperm(len(y)).split(batch_size):
                k = k_all[ids]
                v = model(y[ids], times[k, None])
                weight = num_steps * torch.diff(times)[k] * 2 / g[k].square()
                loss = (weight * (v - target[ids]).square().sum(-1)).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                history.append(float(loss.detach()))
    return history
```

## I.9 第[6](/notes/diffusion-rl/ch-06/#ch-5)章：AWM、NFT 与 ART

<a id="sec-impl-6"></a><a id="code-awm"></a><strong>PyTorch：AWM 的 Monte Carlo error 与 surrogate ratio。</strong>每轮先保存 x 和组内 advantage，再对每个 x 采 mc_samples 组 t、eps，得到 
$$
K,mc_samples,d
$$
 的 `z` 与 `u`。error_old 与当前 error 使用相同的加噪样本，先沿坐标求和，再平均 Monte Carlo 维。ratio=exp(error_old-error) 是论文以 matching error 构造的 likelihood surrogate；KL 同样用速度差近似。默认整个 rollout 只更新一次，此时 ratio 数值为 1 但其梯度不为零；增大 epochs 时才复用这份数据。本例时间权重取 1、reference 固定，lambda_ref 与 clip_eps 分别控制 KL surrogate 和 clipping。

```python
def train_awm(model, rounds=2, group_size=32, num_steps=16,
              epochs=1, batch_size=32, mc_samples=6, lr=1e-3,
              lambda_ref=0.01, clip_eps=0.2):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    ref = frozen_copy(model)
    times = torch.linspace(0, 1, num_steps + 1)
    history = []
    for iteration in range(rounds):
        old = frozen_copy(model)
        with torch.no_grad():
            y_seed = torch.randn(group_size, 2)
            x = ode_suffix(old, y_seed, times)
            reward_value = reward(x)
            advantage = group_advantage(reward_value)
            t = torch.rand(group_size, mc_samples, 1)
            eps = torch.randn(group_size, mc_samples, 2)
            z = t * x[:, None] + (1 - t) * eps
            u = x[:, None] - eps
            v_old, v_ref = old(z, t), ref(z, t)
            error_old = (v_old - u).square().sum(-1).mean(-1)
        for epoch in range(epochs):
            for ids in torch.randperm(group_size).split(batch_size):
                v = model(z[ids], t[ids])
                error = (v - u[ids]).square().sum(-1).mean(-1)
                # ELBO surrogate ratio, NOT an exact endpoint density ratio.
                ratio = (error_old[ids] - error).exp()
                objective = torch.minimum(
                    ratio * advantage[ids],
                    ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantage[ids])
                kl_surrogate = (v - v_ref[ids]).square().sum(-1).mean(-1)
                loss = (-objective + lambda_ref * kl_surrogate).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                history.append(float(loss.detach()))
        # Default: one update per rollout. Larger epochs reuse the saved MC pairs.
    return history
```

<a id="code-nft"></a><strong>PyTorch：NFT 的 goodness、冻结 target 与 EMA 更新。</strong>先将整组 reward 减均值、除以标准差，再 clip 到 
$$
-1,1
$$
 并映射到 
$$
0,1
$$
，得到保存的 goodness r。每个 minibatch 重新加噪，old 在该 `z`、`t` 上计算 v_old，构造冻结 target；beta 是隐式正负分支系数。代码使用前文等价的平方 target loss，时间权重取 1。完成本轮全部更新后，按 ema_decay 更新采样模型的参数，下一轮再生成新的 x 和 r。

```python
def train_nft(model, rounds=2, group_size=32, num_steps=16,
              epochs=2, batch_size=16, lr=1e-3, beta=1.0):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    times = torch.linspace(0, 1, num_steps + 1)
    history = []
    old = frozen_copy(model)                        # sampling policy persists across rounds
    for iteration in range(rounds):
        with torch.no_grad():
            y_seed = torch.randn(group_size, 2)
            x = ode_suffix(old, y_seed, times)
            reward_value = reward(x)
            centered = reward_value - reward_value.mean()
            scale = reward_value.std(unbiased=False).clamp_min(1e-8)
            r = 0.5 + 0.5 * (centered / scale).clamp(-1, 1)
        for epoch in range(epochs):
            for ids in torch.randperm(group_size).split(batch_size):
                t = torch.rand(len(ids), 1)
                eps = torch.randn_like(x[ids])
                z = t * x[ids] + (1 - t) * eps
                u = x[ids] - eps
                with torch.no_grad():
                    v_old = old(z, t)               # old params fixed; y newly noised
                    target = v_old + (2 * r[ids, None] - 1) / beta * (u - v_old)
                v = model(z, t)
                loss = beta**2 * (v - target).square().sum(-1).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                history.append(float(loss.detach()))
        with torch.no_grad():
            ema_decay = min(0.001 * (iteration + 1), 0.5)
            for p_old, p in zip(old.parameters(), model.parameters()):
                p_old.mul_(ema_decay).add_(p, alpha=1 - ema_decay)
        # Next round discards x/r and samples with the updated EMA policy.
    return history
```

<a id="code-art"></a><strong>PyTorch：ART 的状态缓存与两次更新。</strong>collect_ode 保存每一步实际访问的 states、对应 v_old 与终点 `x`。整组 reward 与 `x` 的协方差经坐标 RMS 归一化得到 guidance，随后构造固定 target。g 在这里用于高斯 KL proxy，采样本身为 ODE。两次更新使用不相交的样本子集，但共享同一个 old、guidance 和 target；第二次重算 d、proxy 与 mask，threshold 是 proxy 阈值。ART 的误差沿坐标平均，其余普通 matching 代码沿坐标求和。

```python
def train_art(model, rounds=2, group_size=32, num_steps=16,
              lr=1e-3, threshold=1e-4):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    times = torch.linspace(0, 1, num_steps + 1)
    g = torch.full((num_steps,), 0.5)                 # proxy variance, rollout is ODE
    t, h = times[:-1, None], torch.diff(times)[:, None]
    history = []
    for iteration in range(rounds):
        old = frozen_copy(model)
        y_seed = torch.randn(group_size, 2)
        states, v_old, x = collect_ode(old, y_seed, times)
        with torch.no_grad():
            reward_value = reward(x)
            centered = reward_value - reward_value.mean()
            covariance = (centered[:, None] * (x - x.mean(0))).mean(0)
            guidance = covariance / covariance.square().mean().sqrt().clamp_min(1e-8)
            target = v_old + guidance                # [K, N, d], frozen
            eta = g[:, None].square() * t / (2 * (1 - t))
            proxy_weight = h[:, 0] * (1 + eta[:, 0]).square() / (2 * g.square())
        # Same old snapshot and guidance, disjoint sample halves, two updates.
        for ids in torch.randperm(group_size).chunk(2):
            v = model(states[ids], t)
            d = v - v_old[ids]
            with torch.no_grad():
                proxy = proxy_weight * d.square().mean(-1)
                outward = (d * (guidance - d)).sum(-1) > 0
                mask = ~((proxy > threshold) & outward)
            error = (v - target[ids]).square().mean(-1)  # coordinate MEAN for ART
            loss = ((1 - t[:, 0]) * mask * error).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            history.append(float(loss.detach()))
    return history
```

## I.10 第[8](/notes/diffusion-rl/ch-08/#ch-7)章：posterior 估计

<a id="sec-impl-7"></a><a id="code-posterior"></a><strong>PyTorch：Posterior 估计接入局部训练 loss。</strong>这里完整展示前文估计器与局部 loss 的连接。候选 x 来自 sample_data，v_f 是同一分布的解析条件均值速度；我们固定它，只训练当前 model。每次从候选中均匀选 anchor，加噪得到 `z`，再计算所有候选的 posterior weight。signal 是去掉 t/(1-t) 系数后的加权 advantage-residual，直接代入前文重加权线性项；alpha1、alpha2 控制二次项与线性项的时间权重。t 在 
$$
0.05,0.95
$$
 内均匀采样，0.9 是该区间的逆采样密度。此处展示固定分布下的局部更新，供核对估计器与反传。

```python
def train_posterior(model, v_f, updates=4, group_size=64,
                    num_states=32, lr=1e-3, alpha1=1.0, alpha2=1.0):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    v_f = frozen_copy(v_f)                          # analytic velocity of sample_data
    history = []
    for step in range(updates):
        with torch.no_grad():
            x = sample_data(group_size)             # candidates from the same p_data
            t = 0.05 + 0.9 * torch.rand(())          # uniform on [0.05, 0.95]
            anchor = torch.randint(group_size, (num_states,))
            eps = torch.randn(num_states, 2)
            z = t * x[anchor] + (1 - t) * eps
            log_weight = -(z[:, None] - t * x[None]).square().sum(-1)
            log_weight = log_weight / (2 * (1 - t)**2)
            weight = log_weight.softmax(-1)          # [states, candidates]
            advantage = reward(x)                    # fixed scalar baseline = 0
            u = (x[None] - z[:, None]) / (1 - t)
            v_base = v_f(z, t)
            residual = u - v_base[:, None]
            signal = (weight[..., None] * advantage[None, :, None] * residual).sum(1)
        d = model(z, t) - v_base
        quadratic = t**alpha1 * d.square().sum(-1)
        linear = (1 - t)**alpha2 * (d * signal).sum(-1)
        loss = 0.9 * (quadratic - linear).mean()      # 1/rho(t)=0.9 on truncated interval
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    return history
```

## 公共实现

<a id="code-common"></a><strong>PyTorch 公共实现。</strong>以下代码完整提供 reward、数据采样、模型冻结、Gaussian log density、trajectory 存储与 ODE 后缀；只省略 Velocity 的具体结构。运行 `python experiments/run_training_examples.py` 可逐个执行正文的完整训练循环，原有 `run_torch_examples.py` 保留公式与梯度核查。

调用示例：Velocity 提供已初始化的二维速度模型，训练函数内部创建 optimizer 并执行采样与更新。逐个运行所有方法的入口为 `run_training_examples.py`。

```python
from torch_example import Velocity
from torch_training import train_ddpo

torch.manual_seed(20261018)
model = Velocity()  # runnable 2-D reference; architecture kept in source
history = train_ddpo(model)
```

```python
"""Shared two-dimensional task and PyTorch utilities used by the lecture.

One batch is one condition group; the final axis always contains coordinates.
The analytic reference velocity avoids a separate pretraining experiment.
"""

from copy import deepcopy
import torch
from torch import nn

def reward(x):
    x_star = x.new_tensor([2.5, 0.7])
    return torch.exp(-((x - x_star) ** 2).sum(-1) / (2 * 0.8**2))

def sample_data(group_size):
    means = torch.tensor([[-2., 0.], [2., 0.], [0., 2.]])
    mode = torch.randint(3, (group_size,))
    return means[mode] + 0.35 * torch.randn(group_size, 2)

```

```python
def frozen_copy(model):
    return deepcopy(model).requires_grad_(False)

def group_advantage(reward_value):
    centered = reward_value - reward_value.mean(0, keepdim=True)
    return centered / reward_value.std(0, unbiased=False, keepdim=True).clamp_min(1e-8)

def transition(model, y, t, h, g):
    v = model(y, t)
    score = (t * v - y) / (1 - t)
    mu = y + h * (v + 0.5 * g**2 * score)
    std = g * h.sqrt()
    return mu, std

def gaussian_logp(y_next, mu, std):
    return torch.distributions.Normal(mu, std).log_prob(y_next).sum(-1)

def ppo_loss(logp, logp_old, advantage, clip_eps=0.2):
    ratio = (logp - logp_old.detach()).exp()
    advantage = advantage.detach()
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps)
    return -torch.minimum(ratio * advantage, clipped * advantage)

def ode_suffix(model, y, times, start=0):
    for k in range(start, len(times) - 1):
        t, h = times[k], times[k + 1] - times[k]
        y = y + h * model(y, t)
    return y

@torch.no_grad()
def collect_sde(old, y, times, g):
    states, logp_old = [y], []
    for k in range(len(times) - 1):
        t, h = times[k], times[k + 1] - times[k]
        mu, std = transition(old, y, t, h, g[k])
        y = mu + std * torch.randn_like(y)
        states.append(y)
        logp_old.append(gaussian_logp(y, mu, std))
    return torch.stack(states, 1), torch.stack(logp_old, 1)

@torch.no_grad()
def collect_ode(old, y, times):
    states, v_old = [], []
    for k in range(len(times) - 1):
        t, h = times[k], times[k + 1] - times[k]
        v = old(y, t)
        states.append(y)
        v_old.append(v)
        y = y + h * v
    return torch.stack(states, 1), torch.stack(v_old, 1), y

def matching_inputs(x, t=None, eps=None):
    x = x.detach()
    if t is None:
        t = torch.rand_like(x[..., :1])
    if eps is None:
        eps = torch.randn_like(x)
    z = t * x + (1 - t) * eps
    u = x - eps
    return z.detach(), t.detach(), u.detach()

def update(loss, optimizer):
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

<strong>树采样与后代 reward 融合。</strong>以下两个函数供[BranchGRPO 的训练代码](#code-branchgrpo)使用。

```python
@torch.no_grad()
def collect_tree(old, y_seed, times, g, splits,
                 num_children=2, corr_scale=1.0):
    # Node 0 is the root. Each new node stores its incoming edge.
    y = [y_seed.squeeze(0)]
    parent, depth, logp_old = [-1], [0], [y_seed.new_tensor(0.)]
    levels = [[0]]
    for k in range(len(times) - 1):
        level = []
        t, h = times[k], times[k + 1] - times[k]
        for node in levels[-1]:
            count = num_children if k in splits else 1
            mu, std = transition(old, y[node], t, h, g[k])
            shared = torch.randn_like(mu)
            for _ in range(count):
                noise = (shared + corr_scale * torch.randn_like(mu))
                noise = noise / (1 + corr_scale**2)**0.5
                y_next = mu + std * noise
                level.append(len(y))
                y.append(y_next)
                parent.append(node)
                depth.append(k + 1)
                logp_old.append(gaussian_logp(y_next, mu, std))
        levels.append(level)
    return torch.stack(y), parent, depth, torch.stack(logp_old), levels

@torch.no_grad()
def tree_advantage(tree, fusion_beta=1.0):
    y, parent, depth, logp_old, levels = tree
    leaf_reward = reward(y[levels[-1]])
    scores, rewards = [[] for _ in parent], [[] for _ in parent]
    for leaf, reward_value in zip(levels[-1], leaf_reward):
        node, suffix_logp = leaf, logp_old.new_tensor(0.)
        while node >= 0:
            scores[node].append(suffix_logp)
            rewards[node].append(reward_value)
            suffix_logp = suffix_logp + logp_old[node]
            node = parent[node]
    fused = torch.stack([
        (torch.softmax(fusion_beta * torch.stack(s), 0) * torch.stack(r)).sum()
        for s, r in zip(scores, rewards)
    ])
    advantage = torch.zeros_like(fused)
    for level in levels[1:]:
        advantage[level] = group_advantage(fused[level])
    return advantage
```
