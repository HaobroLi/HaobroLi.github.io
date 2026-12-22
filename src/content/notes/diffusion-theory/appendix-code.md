---
book: "diffusion-theory"
order: 15
title: "附录：PyTorch 实现与运行方式"
group: "appendix"
prevSlug: "appendix-notation"
prevTitle: "附录：术语、数学记号与对象类型"
nextSlug: "appendix-method-recipes"
nextTitle: "附录：原论文配方与离散时间实现（选读）"
---

本附录收录正文各方法的 PyTorch 训练与采样代码。§1 是共用的数据与网络，§2 按正文章节顺序给出各模型的代码，§3 说明运行与核对方式，§4 是按模型查代码的索引。代码都能在 CPU 上运行，用途是核对推导，不追求生成质量。

<a id="common"></a>

## 1. 数据、网络与张量约定

本节给出全书共用的数据采样、MLP 与损失函数。各方法代码的差别主要在三处：回归目标怎样构造，哪些参数参与反向传播，采样器怎样更新状态。

所有代码都使用第 11 章的二维三 mode 高斯混合数据。代码的变量名与正文的对应是：`y` 是数据或教师终点（正文的 $\boldsymbol x$），`x` 是带噪状态（正文的 $\boldsymbol z$），`eps` 表示初始标准高斯噪声，`u = y - eps` 表示线性插值的条件速度标签，`v` 表示网络输出的速度预测；这些状态与向量场的张量形状均为 `[B, 2]`，时间输入 `t` 的张量形状为 `[B, 1]`。在涉及多网络协同的蒸馏与一致性算法中，`model` 表示当前正在通过梯度下降更新的学生网络，`old` 表示按固定轮次刷新或按指数移动平均（EMA）更新的目标网络（已关闭梯度），`ref` 则表示在整个蒸馏期间始终冻结的教师网络。

<!-- code: experiments/torch_course.py#common -->

```python
from copy import deepcopy
from pathlib import Path
import json
import math
import torch
from torch import nn

CENTERS = torch.tensor([[-2., 0.], [2., 0.], [0., 2.5]])
PROBS = torch.tensor([.3, .4, .3])
STD = .35

def sample_data(batch):
    component = torch.multinomial(PROBS, batch, replacement=True)
    return CENTERS[component] + STD * torch.randn(batch, 2)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, 48), nn.SiLU(),
                                 nn.Linear(48, 48), nn.SiLU(),
                                 nn.Linear(48, 2))
    def forward(self, x, t):
        return self.net(torch.cat([x, t], dim=-1))

def mse(pred, target):
    return (pred - target).square().sum(dim=-1).mean()

def freeze(model):
    snapshot = deepcopy(model).eval()
    snapshot.requires_grad_(False)
    return snapshot

def velocity(model, x, t, prediction="v"):
    pred = model(x, t)
    if prediction == "x":
        return (pred - x) / (1 - t)
    if prediction == "eps":
        return (x - pred) / t
    return pred
```

<a id="code-model_common"></a>

<a id="model-common"></a>
在带条件（condition）生成的算例中，`sample_condition` 在抽取二维数据样本 `y` 的同时返回其所属的高斯分量索引 `c`（取值 $0,1,2$）作为类别条件；`ConditionalField` 将类别条件编码为长度为 $4$ 的 one-hot 向量（其中索引 `3` 预留给 Classifier-Free Guidance 的无条件空标签 $\varnothing$），并与状态 `x` 和时间 `t` 拼接后送入 MLP。其余模型训练函数与求解器分别定义于[VAE](#code-vae)、[CFM](#code-cfm)、[OT / reflow](#code-ot)、[蒸馏](/notes/diffusion-theory/appendix-method-recipes/#legacy-08-code-distillation)以及[数值求解器](#code-samplers)。

<!-- code: experiments/torch_models.py#model_common -->

```python
import math
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F
from torch_course import (
    CENTERS, PROBS, STD, Model, sample_data, mse, freeze,
    ode, sinkhorn_pairs, train_cfm, train_ot, train_reflow,
    train_endpoint, train_consistency, train_progressive, endpoint,
)
from torch_vae import VAE, train_vae

def sample_condition(batch):
    c = torch.multinomial(PROBS, batch, replacement=True)  # [B], class id
    y = CENTERS[c] + STD * torch.randn(batch, 2)          # [B, 2]
    return y, c

class ConditionalField(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, 48), nn.SiLU(), nn.Linear(48, 2))

    def forward(self, x, t, c):
        condition = F.one_hot(c, num_classes=4).to(x.dtype)  # id 3 = null
        return self.net(torch.cat([x, t, condition], dim=-1))
```

## 2. 各模型的训练与采样代码

### 2.1. VAE

<a id="code-vae"></a>

下面的变分自编码器（VAE）实现直接对应[第 2 章的 Monte Carlo ELBO 损失函数](/notes/diffusion-theory/02-likelihood-and-elbo/#sec-vae-5)：编码器 `encoder` 输出潜变量高斯分布的均值 `mu` 与对数方差 `logvar`，通过重参数化技巧抽取 `draws=2` 个潜变量样本 `z`；解码器 `decoder` 输出重构均值 `x_hat`，并在固定观测标准差 `decoder_std`（即 $\sigma_{\mathrm{dec}}=0.1$）下计算平方重建误差 $\|\boldsymbol x-\hat{\boldsymbol x}\|^2/(2\sigma_{\mathrm{dec}}^2)$，加上解析高斯先验 KL 散度后对样本求平均。在评估阶段，对给定样本的重构直接解码编码器均值 `mu`，而生成新样本则从标准正态先验抽取 `z` 并直接输出解码器均值。

<!-- code: experiments/torch_vae.py#vae -->

```python
class VAE(nn.Module):
    def __init__(self, latent_dim=2, decoder_std=.1):
        super().__init__()
        self.decoder_std = decoder_std  # fixed observation standard deviation
        self.encoder = nn.Sequential(nn.Linear(2, 32), nn.SiLU(),
                                     nn.Linear(32, 2 * latent_dim))
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 32), nn.SiLU(),
                                     nn.Linear(32, 2))

    def encode(self, x):
        mu, logvar = self.encoder(x).chunk(2, dim=-1)  # each [B, m]
        return mu, logvar

def vae_loss(model, x, draws=2):
    mu, logvar = model.encode(x)
    sigma = (.5 * logvar).exp()
    eps = torch.randn(len(x), draws, mu.shape[-1])     # [B, L, m]
    z = mu[:, None, :] + sigma[:, None, :] * eps
    x_hat = model.decoder(z)                         # [B, L, d]
    rec = (x[:, None, :] - x_hat).square().sum(-1).mean(1) / (2 * model.decoder_std**2)
    kl = .5 * (mu.square() + logvar.exp() - 1 - logvar).sum(-1)
    loss = (rec + kl).mean()                         # beta = 1
    return loss, rec.mean(), kl.mean()

def train_vae(steps=300, batch=128):
    model = VAE()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    losses = []
    for step in range(steps):
        x = sample_data(batch)                      # fresh data [B, 2]
        loss, rec, kl = vae_loss(model, x, draws=2)  # fresh latent noise
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                             # both networks updated
        optimizer.step()
        losses.append(float(loss.detach()))

    with torch.no_grad():
        x = sample_data(batch)
        mu, _ = model.encode(x)
        reconstruction = model.decoder(mu)          # deterministic given x
        z = torch.randn(batch, mu.shape[-1])         # prior samples
        generated = model.decoder(z)                # no output noise
    return model, losses, x, reconstruction, generated
```

### 2.2. 条件 VAE

<a id="code-cvae"></a>

条件变分自编码器（CVAE）将类别条件 `c` 的 one-hot 编码同时拼接到编码器输入与解码器输入中，先验分布 $p(\boldsymbol z)=\mathcal N(\boldsymbol0,\boldsymbol I_2)$ 保持为与类别无关的标准正态分布。训练阶段通过最小化条件负 ELBO 同时更新编码器与解码器参数；生成阶段则固定目标类别 `c`，从共享的标准正态先验抽取潜变量并通过解码器输出对应类别的样本。

<!-- code: experiments/torch_models.py#cvae -->

```python
class ConditionalVAE(nn.Module):
    def __init__(self, decoder_std=.1):
        super().__init__()
        self.decoder_std = decoder_std  # fixed observation standard deviation
        self.encoder = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 4))
        self.decoder = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 2))

    def encode(self, y, c):
        condition = F.one_hot(c, 3).to(y.dtype)
        return self.encoder(torch.cat([y, condition], -1)).chunk(2, -1)

    def decode(self, z, c):
        condition = F.one_hot(c, 3).to(z.dtype)
        return self.decoder(torch.cat([z, condition], -1))

def train_cvae(updates=100, batch=64, lr=2e-3):
    model = ConditionalVAE()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(updates):
        y, c = sample_condition(batch)
        mu, logvar = model.encode(y, c)             # each [B, m], m=2
        eps = torch.randn_like(mu)
        z = mu + (.5 * logvar).exp() * eps
        y_pred = model.decode(z, c)                # [B, d], d=2
        rec = (y_pred - y).square().sum(-1) / (2 * model.decoder_std**2)
        kl = .5 * (mu.square() + logvar.exp() - 1 - logvar).sum(-1)
        loss = (rec + kl).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                            # encoder AND decoder
        optimizer.step()
    with torch.no_grad():
        y, c = sample_condition(batch)
        reconstruction = model.decode(model.encode(y, c)[0], c)
        generated = model.decode(torch.randn(batch, 2), c)  # shared prior
    return model, reconstruction, generated
```

### 2.3. 有限层 normalizing flow

<a id="code-normalizing-flow"></a>

下面的代码对应[第 3 章的分块三角结构](/notes/diffusion-theory/03-ode-and-density/#sec-coupling-layers)（文献与代码中称为仿射耦合层，类名 `AffineCoupling`）：

下面的 PyTorch 代码实现了二维空间上由交替仿射耦合层组成的有限层 NF。每一层 `AffineCoupling` 返回变换后的状态向量（形状 `[B, 2]`）以及每个样本的对数雅可比行列式（形状 `[B]`）。当传入 `inverse=True` 时，函数执行逆变换并返回逆映射的对数雅可比行列式 `inverse_logdet`，因此在 `log_prob(y)` 中直接将先验对数密度 `prior_logp` 与 `inverse_logdet` 相加即得观测样本的对数似然 $\log p^{(K)}(\boldsymbol y)$。训练循环最小化批次平均的负对数似然，并在训练结束后同时验证可逆重建 `model(model(y, inverse=True)[0])` 与新样本生成。

<!-- code: experiments/torch_models.py#normalizing_flow -->

```python
class AffineCoupling(nn.Module):
    def __init__(self, swap=False):
        super().__init__()
        self.swap = swap
        self.net = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 2))

    def forward(self, x, inverse=False):
        value = x.flip(-1) if self.swap else x
        a, b = value[:, :1], value[:, 1:]          # unchanged and changed coordinate
        raw_scale, shift = self.net(a).chunk(2, -1)
        log_scale = .5 * raw_scale.tanh()          # finite scale, still invertible
        if inverse:
            b = (b - shift) * (-log_scale).exp()
            logdet = -log_scale[:, 0]
        else:
            b = b * log_scale.exp() + shift
            logdet = log_scale[:, 0]
        value = torch.cat([a, b], -1)
        return (value.flip(-1) if self.swap else value), logdet

class NormalizingFlow(nn.Module):
    def __init__(self, layers=6):
        super().__init__()
        self.layers = nn.ModuleList(AffineCoupling(k % 2 == 1) for k in range(layers))

    def forward(self, x, inverse=False):
        logdet = x.new_zeros(len(x))               # [B], one log determinant per sample
        sequence = reversed(self.layers) if inverse else self.layers
        for layer in sequence:
            x, layer_logdet = layer(x, inverse=inverse)
            logdet = logdet + layer_logdet
        return x, logdet

    def log_prob(self, y):
        z, inverse_logdet = self(y, inverse=True)
        prior_logp = -.5 * (z.square() + math.log(2 * math.pi)).sum(-1)
        return prior_logp + inverse_logdet

def train_normalizing_flow(updates=100, batch=64, lr=2e-3):
    model = NormalizingFlow()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(updates):
        y = sample_data(batch)                    # [B, 2], fresh data each update
        loss = -model.log_prob(y).mean()          # coordinate sum, then batch mean
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                          # inverse and logdet both train
        optimizer.step()
    with torch.no_grad():
        z, _ = model(y, inverse=True)
        reconstructed, _ = model(z)
        generated, _ = model(torch.randn(batch, 2))
    return model, reconstructed, generated
```

<span style="color: #B52B2B;">有限层 NF 在正向传播时将可逆层的输出作为生成样本，在逆向传播时利用逆变换与对数雅可比行列式计算观测样本的精确对数密度；由于正逆方向共享同一组耦合层参数，最大化对数似然能够直接训练生成映射。</span>

<a id="sec-cfm-code"></a>

### 2.4. Flow Matching

对应[第 4 章 §5](/notes/diffusion-theory/04-learning-the-flow/#sec-1) 的直线插值 CFM。

<a id="code-cfm"></a>

下面是直线插值 CFM 的基础训练代码。默认 `prediction="v"` 让网络直接预测速度，在整个 $[0,1]$ 上均匀抽 $t$，目标固定为位移 $\boldsymbol y-\boldsymbol e$；标签和转换中都没有 $1/t$ 或 $1/(1-t)$ 这样的端点分母，所以生成时可以直接从 $p_0$ 积分到 $t=1$。代码还保留了不带 skip 的原始数据预测（`prediction="x"`）与噪声预测（`prediction="eps"`）分支，用于内部时段 $[0.02,0.98]$ 上的对比实验。每次迭代重新抽数据 `y`、独立标准正态噪声 `eps` 和时间 `t`，构造插值输入 `x` 与固定目标 `u`，只对模型参数反传梯度（数据采样、网络结构与 `velocity` 转换函数见[公共代码附录](/notes/diffusion-theory/appendix-code/#common)）。

<!-- code: experiments/torch_course.py#cfm -->

```python
def train_cfm(steps=200, batch=128, prediction="v", lr=2e-3):
    model = Model()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for step in range(steps):
        y = sample_data(batch)                    # [B, 2], refreshed
        eps = torch.randn_like(y)                 # [B, 2], independent
        t = torch.rand(batch, 1)                  # full interval for direct velocity
        if prediction != "v":
            t = .02 + .96 * t                    # raw x/eps heads: interior comparison
        x = (1 - t) * eps + t * y
        u = y - eps                              # fixed target
        v = velocity(model, x, t, prediction)
        loss = mse(v, u)                          # coordinate sum, batch mean
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return model, losses
```

训练完成后，抽初始噪声 `noise = torch.randn(B, 2)`，调用 `ode(model, noise, steps=32)` 即可沿学到的速度场生成样本（Euler 与 Heun 求解器见 [§2.7](#code-samplers)）。

### 2.5. x-pred 与 EDM 参数化

<a id="code-xpred-impl"></a>

JiT 式 x-pred 配 v-loss 的训练与采样（对应[第 4 章 §9](/notes/diffusion-theory/04-learning-the-flow/#sec-15)）。`model` 直接输出干净数据预测，再换算成速度与标签 `target = y - eps` 比较；训练时间服从 logit-normal 分布并截断在 `[delta, 1 - delta]`（`delta=0.02`），采样从 $t=0$ 积分到 `1 - delta`，再输出该处的去噪均值。

<!-- code: experiments/torch_models.py#xpred -->

```python
def train_xpred(updates=100, batch=64, lr=2e-3, delta=.02):
    model = Model()                               # predicts CLEAN y
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(updates):
        y = sample_data(batch)
        eps = torch.randn_like(y)
        t = torch.randn(batch, 1).sigmoid().clamp(delta, 1 - delta)
        x = (1 - t) * eps + t * y
        v_pred = (model(x, t) - x) / (1 - t)
        target = y - eps
        loss = mse(v_pred, target)                # x-error weight = 1/(1-t)^2
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model

@torch.no_grad()
def sample_xpred(model, batch=64, steps=64, delta=.02):
    def field(x, t):
        time = t.clamp(delta, 1 - delta)
        return (model(x, time) - x) / (1 - time)
    x = ode(field, torch.randn(batch, 2), steps, end=1 - delta)
    t = torch.full((batch, 1), 1 - delta)
    return model(x, t)                            # final deterministic decode
```

<a id="code-edm-impl"></a>

EDM 去噪器的训练与采样（对应[第 4 章 §9](/notes/diffusion-theory/04-learning-the-flow/#sec-15)）。取 $\sigma_{\mathrm{data}}=1$；`sigma` 服从对数正态分布，形状为 `[B, 1]`。采样函数 `sample_edm` 把 `sigma` 按幂次网格从 `sigma_max=10` 降到 `sigma_min=0.02`，再一步到 `0`，沿 $\frac{d\boldsymbol z}{d\sigma}=(\boldsymbol z-\boldsymbol D_{\boldsymbol\theta}(\boldsymbol z,\sigma))/\sigma$ 做二阶 Heun 更新；最后一步 `next_sigma == 0`，直接用 Euler 步输出去噪结果。

<!-- code: experiments/torch_models.py#edm -->

```python
def edm_denoise(model, x, sigma, sigma_data=1.):
    denominator = sigma.square() + sigma_data**2
    c_skip = sigma_data**2 / denominator
    c_out = sigma * sigma_data / denominator.sqrt()
    c_in = denominator.rsqrt()
    return c_skip * x + c_out * model(c_in * x, sigma.log() / 4)

def train_edm(updates=100, batch=64, sigma_data=1., lr=2e-3):
    model = Model()                               # backbone F, not denoiser D
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(updates):
        y = sample_data(batch)
        sigma = (-1.2 + 1.2 * torch.randn(batch, 1)).exp()
        x = y + sigma * torch.randn_like(y)
        pred = edm_denoise(model, x, sigma, sigma_data)
        weight = (sigma.square() + sigma_data**2) / (sigma * sigma_data).square()
        loss = (weight[:, 0] * (pred - y).square().sum(-1)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model

@torch.no_grad()
def sample_edm(model, batch=64, steps=32, sigma_max=10., sigma_min=.02,
               rho=7., sigma_data=1.):
    grid = torch.linspace(sigma_max**(1/rho), sigma_min**(1/rho), steps).pow(rho)
    grid = torch.cat([grid, torch.zeros(1)])
    x = grid[0] * torch.randn(batch, 2)
    for sigma, next_sigma in zip(grid[:-1], grid[1:]):
        s = sigma.expand(batch, 1)
        d = (x - edm_denoise(model, x, s, sigma_data)) / s
        proposal = x + (next_sigma - sigma) * d
        if next_sigma > 0:
            s_next = next_sigma.expand(batch, 1)
            d_next = (proposal - edm_denoise(model, proposal, s_next, sigma_data)) / s_next
            proposal = x + (next_sigma - sigma) * (d + d_next) / 2
        x = proposal                             # zero-noise step uses Euler
    return x
```

<a id="sec-ddpm-code"></a>

### 2.6. DDPM

对应[第 5 章 §6.3](/notes/diffusion-theory/05-ddpm-to-continuous/#sec-6) 的 simplified loss 与[反向后验](/notes/diffusion-theory/05-ddpm-to-continuous/#eq-15)。

<a id="code-ddpm"></a>

DDPM 训练的每次更新从数据中取干净 y，随机选加噪索引 k，再用累乘 alpha_bar 直接构造 x_k。网络看到带噪状态和归一化加噪时间，target 是本次采样的 eps。代码实现 simplified noise MSE，对应前述时间权重选择。数据采样、网络和 helper 的定义见[公共实现](/notes/diffusion-theory/appendix-code/#common)。

<!-- code: experiments/torch_course.py#ddpm -->

```python
def train_ddpm(steps=100, batch=64, noise_steps=1000, lr=2e-3):
    model = Model()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    beta = torch.linspace(1e-4, .02, noise_steps)
    model.register_buffer("beta", beta)        # saved with the trained model
    alpha_bar = torch.cumprod(1 - beta, dim=0)
    for _ in range(steps):
        y = sample_data(batch)                 # clean x_0 in the DDPM chapter
        eps = torch.randn_like(y)
        k = torch.randint(noise_steps, (batch,))
        abar = alpha_bar[k, None]
        x = abar.sqrt() * y + (1 - abar).sqrt() * eps
        tau = (k[:, None] + 1) / noise_steps
        loss = mse(model(x, tau), eps)          # simplified loss, not full ELBO
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model
```

<a id="code-ddpm_sampling"></a>

`train_ddpm` 默认使用 1000 个加噪步，把 beta 存入 model 的 buffer，因此 sampler 不另造一套系数。线性 beta 从 0.0001 到 0.02 时，$\bar\alpha_N\approx4.04\times10^{-5}$，末端标准 Gaussian 近似比原先仅用 100 步时合理。代码索引 k=0 对应公式中的加噪步 1，网络输入 `(k+1)/N` 与训练一致。每次网络调用输出 [B, 2] 的噪声预测，据此构造反向均值。这里选取后验方差 $\tilde\beta_k$；在最后一步 k=0，直接返回均值，不再加噪。噪声来自 sampler，网络本身仍只确定均值。训练调用为 `model = train_ddpm()`，随后 `sample_ddpm(model)` 得到一批样本。

<!-- code: experiments/torch_models.py#ddpm_sampling -->

```python
@torch.no_grad()
def sample_ddpm(model, batch=64):
    beta = model.beta
    alpha = 1 - beta
    abar = alpha.cumprod(0)
    x = torch.randn(batch, 2)
    for k in range(len(beta) - 1, -1, -1):
        tau = torch.full((batch, 1), (k + 1) / len(beta))
        eps_pred = model(x, tau)
        mean = (x - beta[k] / (1 - abar[k]).sqrt() * eps_pred) / alpha[k].sqrt()
        abar_previous = abar[k - 1] if k > 0 else torch.tensor(1.)
        variance = beta[k] * (1 - abar_previous) / (1 - abar[k])
        x = mean + variance.sqrt() * torch.randn_like(x) if k > 0 else mean
    return x                                     # no noise at last step
```

<a id="sec-sampler-code"></a>

### 2.7. 采样器：Euler、Heun 与补偿 drift 的 SDE

对应[第 6 章 §1–§2](/notes/diffusion-theory/06-sampling-and-error/#sec-1)。

<a id="code-samplers"></a>

下面的采样代码固定网络或解析场参数，分别实现显式 Euler、二阶 Heun 以及带扩散项补偿的随机 SDE 采样。`ode` 函数在每一步用当前速度计算 `x_next`，当指定 `method="heun"` 时在预测状态 `(x_next, t + h)` 处额外调用一次向量场并取平均斜率；`exact_fields` 针对二维三分量高斯混合分布直接按解析公式计算精确速度场 `v` 与得分函数 `score`（输出形状均为 `[B, 2]`）；`compensated_sde` 则在每步叠加漂移修正项 `.5 * g**2 * score` 与标准差为 `g * sqrt(h)` 的独立高斯噪声。数据集抽样、网络结构与辅助函数的定义见[公共实现](/notes/diffusion-theory/appendix-code/#common)。

<!-- code: experiments/torch_course.py#samplers -->

```python
@torch.no_grad()
def ode(field, eps, steps=32, method="heun", start=0., end=1.):
    x = eps.clone()
    h = (end - start) / steps
    for k in range(steps):
        t = torch.full((len(x), 1), start + k * h, dtype=x.dtype)
        v = field(x, t)
        x_next = x + h * v
        if method == "heun":
            v_next = field(x_next, t + h)
            x_next = x + .5 * h * (v + v_next)
        x = x_next
    return x

def exact_fields(x, t):
    # Three isotropic components; fixed x and t, posterior weights over J.
    q = (1 - t).square() + t.square() * STD**2    # [B, 1]
    residual = x[:, None, :] - t[:, None, :] * CENTERS[None]
    logits = PROBS.log()[None] - residual.square().sum(-1) / (2 * q)
    weights = logits.softmax(-1)                # [B, 3]
    score = -(weights[..., None] * residual / q[:, None]).sum(1)
    factor = (t * STD**2 - (1 - t)) / q
    components = CENTERS[None] + factor[:, None] * residual
    v = (weights[..., None] * components).sum(1)
    return v, score

@torch.no_grad()
def compensated_sde(eps, steps=128, g=.3):
    x = eps.clone()
    h = 1. / steps
    for k in range(steps):
        t = torch.full((len(x), 1), k * h, dtype=x.dtype)
        v, score = exact_fields(x, t)
        drift = v + .5 * g**2 * score
        x = x + h * drift + g * math.sqrt(h) * torch.randn_like(x)
    return x
```

<a id="sec-cfg-code"></a>

### 2.8. CFG

对应[第 7 章 §2.5](/notes/diffusion-theory/06b-conditional-guidance/#sec-cg-cfg)。

<a id="code-cfg"></a>

下面的代码展示 CFG 的完整训练与采样流程。我们在[带类别标签的三分量高斯混合数据](#model-common)上训练条件速度场 `ConditionalField`：类别编号 `0`、`1`、`2` 对应三个高斯分量，`3` 是空标签 $\varnothing$；网络输入为 `[B, 2]` 的状态 `x`、`[B, 1]` 的时间 `t` 与 `[B]` 的整型类别 `c_input`。训练时以概率 `drop_probability` 把标签换成 `3`，插值状态与目标速度 `y - eps` 不变，这正是 [condition dropout 的 loss](/notes/diffusion-theory/06b-conditional-guidance/#eq-cg-loss)。采样时在每个积分步分别以 `3` 和 `c` 调用网络，按 `unconditioned + scale * (conditioned - unconditioned)`（`scale` 即 $w$）组合后送入 `ode` 求解器。

<!-- code: experiments/torch_models.py#cfg -->

```python
def train_cfg(updates=100, batch=64, drop_probability=.2, lr=2e-3):
    model = ConditionalField()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(updates):
        y, c = sample_condition(batch)
        c_input = c.clone()
        c_input[torch.rand(batch) < drop_probability] = 3
        eps = torch.randn_like(y)
        t = torch.rand(batch, 1)
        x = (1 - t) * eps + t * y
        loss = mse(model(x, t, c_input), y - eps)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model

@torch.no_grad()
def sample_cfg(model, c, noise, scale=2., steps=32):
    def field(x, t):
        unconditioned = model(x, t, torch.full_like(c, 3))
        conditioned = model(x, t, c)
        return unconditioned + scale * (conditioned - unconditioned)
    return ode(field, noise, steps)
```

<a id="sec-ot-code"></a>

### 2.9. OT-CFM 与 reflow

对应[第 8 章 §2.4](/notes/diffusion-theory/07-coupling-ot-reflow/#sec-ot-sinkhorn) 的 minibatch Sinkhorn 配对与[第 8 章 §3.2](/notes/diffusion-theory/07-coupling-ot-reflow/#sec-reflow-role) 的 reflow。

<a id="code-ot"></a>

每个训练步先抽数据批次 `y` 与独立噪声 `eps`（形状均为 `[B, 2]`），在 `torch.no_grad()` 下调用 `sinkhorn_pairs`：算 $B\times B$ 的平方距离矩阵 `cost`，以熵系数 `entropy` 在对数域交替更新行、列缩放 `log_u`、`log_v`，再按传输计划 `plan` 的多项式分布抽出 $B$ 对重排后的 `(eps, y)`。之后与普通 CFM 相同：直线插值，回归位移 `y - eps`。生成时直接调用 `ode(model, torch.randn(B, 2), steps=32)`，不需要训练数据，也不需要 Sinkhorn。

<!-- code: experiments/torch_course.py#sinkhorn -->

```python
@torch.no_grad()
def sinkhorn_pairs(eps, y, entropy=.2, iterations=100):
    # Uniform empirical marginals; entropy has the same units as squared distance.
    cost = torch.cdist(eps, y).square()          # [B, B]
    log_kernel = -cost / entropy
    log_mass = -math.log(len(eps))
    log_u = torch.zeros(len(eps))
    log_v = torch.zeros(len(y))
    for _ in range(iterations):
        log_u = log_mass - torch.logsumexp(log_kernel + log_v[None], dim=1)
        log_v = log_mass - torch.logsumexp(log_kernel + log_u[:, None], dim=0)
    plan = (log_kernel + log_u[:, None] + log_v[None]).exp()
    flat = torch.multinomial(plan.flatten(), len(eps), replacement=True)
    return eps[flat // len(y)], y[flat % len(y)], plan

def train_ot(steps=100, batch=64, lr=2e-3):
    model = Model()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        y = sample_data(batch)
        eps = torch.randn_like(y)
        eps, y, plan = sinkhorn_pairs(eps, y)    # no gradient through pairing
        t = torch.rand(batch, 1)
        x = (1 - t) * eps + t * y
        loss = mse(model(x, t), y - eps)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model
```

<a id="code-reflow"></a>

每轮开始时用 `freeze(model)` 复制并冻结当前网络作为教师 `old`，抽噪声池 `eps_pool`（`[pool_size, 2]`），用 `ode(old, eps_pool, teacher_steps)` 生成教师终点池 `y_pool`。该轮的 `updates` 次更新都从池中抽配对 `(eps, y)`，在直线插值点上回归冻结标签 `(y - eps).detach()`；轮末用更新后的 `model` 刷新教师。

<!-- code: experiments/torch_course.py#reflow -->

```python
def train_reflow(model, rounds=2, pool_size=256, updates=20,
                 batch=64, teacher_steps=32, lr=1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for round_index in range(rounds):
        old = freeze(model)                    # refresh once per round
        eps_pool = torch.randn(pool_size, 2)
        y_pool = ode(old, eps_pool, teacher_steps)
        # Buffer stores only [noise, teacher endpoint], each [pool_size, 2].
        for _ in range(updates):
            index = torch.randint(pool_size, (batch,))
            eps, y = eps_pool[index], y_pool[index]
            t = torch.rand(batch, 1)
            x = (1 - t) * eps + t * y
            target = (y - eps).detach()
            loss = mse(model(x, t), target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        assert all(p.grad is None for p in old.parameters())
    return model
```

<a id="sec-facm-code"></a>

### 2.10. FACM

对应[第 9 章 §3.3–3.4](/notes/diffusion-theory/08-finite-step-generation/#sec-continuous-consistency)。

<a id="code-facm"></a>

先用[CFM 训练函数](#code-cfm)得到教师 `teacher`，冻结为 `ref`，并深拷贝一份作为学生 `model` 的初值。代码中数据记为 `y`、带噪状态记为 `x`，与正文的 $\boldsymbol x$、$\boldsymbol z$ 对应。每次迭代抽数据 `y`、独立噪声 `eps` 与 logit-normal 时间 `t`（截断到 `[delta, 1 - delta]`，见[训练端点](/notes/diffusion-theory/04-learning-the-flow/#sec-training-endpoints)）；`torch.func.jvp` 沿切向量 `(v, 1)` 同时给出 CM 分支输出 `pred` 与方向导数 `tangent`；在 `torch.no_grad()` 下组装截断松弛目标 `target`（正文的 $\boldsymbol F^{\mathrm{tgt}}$，`relaxation_power` 即 $\kappa$）；`cm_loss` 与时间输入为 `2 - t` 的 `fm_loss` 相加后反传。`sample_facm` 每步预测终点，未到 $t=1$ 时重新加噪。

<!-- code: experiments/torch_consistency.py#facm -->

```python
import math
from copy import deepcopy
import torch
from torch.nn import functional as F
from torch_course import Model, sample_data, freeze

def facm_terms(model, ref, y, eps, t, relaxation_power=1.):
    x = (1 - t) * eps + t * y                    # [B, 2], fresh interpolation
    with torch.no_grad():
        v = ref(x, t)                            # frozen instantaneous teacher
    pred, tangent = torch.func.jvp(
        model, (x, t), (v, torch.ones_like(t)))   # J_x F v + partial_t F
    with torch.no_grad():
        residual = pred.detach() - v - (1 - t) * tangent.detach()
        alpha = 1 - t.pow(relaxation_power)
        target = pred.detach() - alpha * residual.clamp(-1., 1.)
    error = (pred - target).square().mean(-1)     # coordinate MEAN, author recipe
    robust = error / (error.detach() + 1e-3).sqrt()
    cm_loss = (torch.cos(math.pi * t[:, 0] / 2) * robust).mean()
    fm_pred = model(x, 2 - t)                    # task condition, not physical time
    fm_error = (fm_pred - v).square().mean(-1)
    cosine = 1 - F.cosine_similarity(fm_pred, v, dim=-1, eps=1e-8)
    fm_loss = (fm_error + cosine).mean()
    return cm_loss, fm_loss, target

def train_facm(teacher, updates=100, batch=64, lr=1e-3,
               time_mean=0., time_std=1., delta=.02, relaxation_power=1.):
    ref = freeze(teacher)                       # never refreshed or optimized
    model = deepcopy(teacher).requires_grad_(True).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(updates):
        y = sample_data(batch)                  # [B, 2]
        eps = torch.randn_like(y)               # [B, 2], independent of data
        t = (time_mean + time_std * torch.randn(batch, 1)).sigmoid()
        t = t.clamp(delta, 1 - delta)            # [B, 1], teaching cutoff
        cm_loss, fm_loss, _ = facm_terms(model, ref, y, eps, t, relaxation_power)
        loss = cm_loss + fm_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                         # target and JVP are detached
        optimizer.step()
    assert all(p.grad is None for p in ref.parameters())
    return model

@torch.no_grad()
def sample_facm(model, noise, steps=1):
    x = noise.clone()                           # [B, 2], noise -> data
    grid = torch.linspace(0., 1., steps + 1, device=x.device, dtype=x.dtype)
    for time, next_time in zip(grid[:-1], grid[1:]):
        t = time.expand(len(x), 1)
        y_pred = x + (1 - t) * model(x, t)       # terminal map, not Euler velocity
        if next_time < 1:
            x = next_time * y_pred + (1 - next_time) * torch.randn_like(x)
    return y_pred                               # one call per step; no final noise
```

<a id="sec-bridge-code"></a>

### 2.11. Stochastic interpolant 与 Schrödinger bridge

对应[第 10 章 §3.4](/notes/diffusion-theory/09-stochastic-bridges/#sec-sb-drift)。

<a id="code-stochastic_bridge"></a>

下面的 PyTorch 实现同时训练速度网络 `velocity_model`（回归 $\partial_t\boldsymbol\psi_t+\frac{d\gamma_t}{dt}\boldsymbol\zeta$）与 drift 网络 `drift_model`（回归 [$(\boldsymbol x-\boldsymbol z_t)/(1-t)$](/notes/diffusion-theory/09-stochastic-bridges/#eq-43)），桥包络取 $\gamma_t=\sqrt{2\nu t(1-t)}$，内部时间限制在 $[\delta,1-\delta]$。代码中数据记为 `y`、带噪状态记为 `x`、$\boldsymbol\zeta$ 记为 `eta`，张量形状为 `[B, 2]`，时间为 `[B, 1]`。`coupling='independent'` 时端点独立抽取；`coupling='schrodinger'` 时在 batch 内用[离散 Sinkhorn](#code-ot) 近似求解[静态 SB 问题](/notes/diffusion-theory/09-stochastic-bridges/#eq-27)，熵系数为 `entropy=4 * nu`。生成时 ODE 用 `velocity_model`，SDE（每步注入 $\sqrt{2\nu h}$ 噪声）用 `drift_model`。

<!-- code: experiments/torch_models.py#stochastic_bridge -->

```python
def train_bridge(coupling='independent', updates=100, batch=64,
                 nu=.25, delta=.02, lr=2e-3):
    velocity_model, drift_model = Model(), Model()
    optimizer = torch.optim.Adam(list(velocity_model.parameters())
                                 + list(drift_model.parameters()), lr=lr)
    for _ in range(updates):
        e, y = torch.randn(batch, 2), sample_data(batch)
        if coupling == 'schrodinger':
            # Brownian kernel exp(-||y-e||^2/(4*nu)); horizon = 1.
            e, y, _ = sinkhorn_pairs(e, y, entropy=4 * nu, iterations=200)
        t = delta + (1 - 2 * delta) * torch.rand(batch, 1)
        eta = torch.randn_like(y)
        gamma = (2 * nu * t * (1 - t)).sqrt()
        gamma_dot = nu * (1 - 2 * t) / gamma
        x = (1 - t) * e + t * y + gamma * eta
        target_v = y - e + gamma_dot * eta
        target_b = (y - x) / (1 - t)             # conditional bridge drift
        loss = mse(velocity_model(x, t), target_v) + mse(drift_model(x, t), target_b)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return velocity_model, drift_model

@torch.no_grad()
def sample_bridge(velocity_model, drift_model, stochastic=True, batch=64,
                  steps=128, nu=.25, delta=.02):
    x = torch.randn(batch, 2)
    h = 1. / steps
    for k in range(steps):
        t = torch.full((batch, 1), k * h).clamp(delta, 1 - delta)
        field = drift_model(x, t) if stochastic else velocity_model(x, t)
        x = x + h * field
        if stochastic:
            x = x + math.sqrt(2 * nu * h) * torch.randn_like(x)
    return x
```

<a id="sec-flow-generation-code"></a>

### 2.12. 各类模型的生成调用对照

对应[第 9 章 §6.3](/notes/diffusion-theory/08-finite-step-generation/#sec-9)。

<a id="code-flow_generation"></a>

固定同一批初始噪声 `noise`：`cfm`、`ot_cfm` 与 `reflow` 输出瞬时速度，交给 `ode(..., steps=32)` 积分；终点蒸馏模型与一致性模型在 `t0` 一步输出样本（FACM 的少步采样见 [`sample_facm`](#code-facm)）；经 $8\to4\to2$ 步逐轮压缩的 `progressive` 学生按训练设定执行两步 Euler。完整训练脚本见[选读附录](/notes/diffusion-theory/appendix-method-recipes/#legacy-08-code-distillation)。

<!-- code: experiments/torch_models.py#flow_generation -->

```python
@torch.no_grad()
def generate_flow_models(cfm, ot, reflow, distilled, consistency, progressive,
                         batch=64):
    noise = torch.randn(batch, 2)                 # same initial samples
    t0 = torch.zeros(batch, 1)
    return {
        'cfm': ode(cfm, noise, steps=32),
        'ot_cfm': ode(ot, noise, steps=32),
        'reflow': ode(reflow, noise, steps=32),
        'endpoint_distillation': distilled(noise, t0),
        'consistency': endpoint(consistency, noise, t0),
        # This student was distilled from 8 -> 4 -> 2 Euler steps.
        'progressive': ode(progressive, noise, steps=2, method='euler'),
    }
```

<a id="run"></a>

## 3. 运行与核对

在仓库根目录下运行基础脚本：

```bash
python experiments/torch_course.py
```

该脚本仅依赖 PyTorch 且可在 CPU 上快速完成。源码片段中的 `from torch_course import ...` 按照 `experiments/` 目录下的模块路径导入；若在仓库根目录的交互式 Python 会话中逐段运行，可先执行 `import sys; sys.path.insert(0, "experiments")` 将脚本目录加入搜索路径。`torch_course.py` 保留了用于复算[选读历史配方](/notes/diffusion-theory/appendix-method-recipes/)的训练入口，而正文第 9 章的连续时间一致性模型则由[FACM 独立模块](#code-facm)实现。在 `torch_course.py` 中，随机种子固定为 `20261018`，依次运行三种预测参数化（各 $200$ 步更新）、OT-CFM（$100$ 步更新）、两轮 Reflow、终点蒸馏（$100$ 步更新）、离散步一致性蒸馏（$100$ 步更新）、DDPM（$100$ 步更新）以及两轮各 $40$ 步的 Progressive Distillation（Euler 两步合一步），并将各项检查结果保存至 `experiments/results.json`。

在默认超参数设置下，基础训练学习率为 `0.002`（Reflow 学习率为 `0.001`），CFM 的 batch size 为 `128`，其余算法为 `64`。为了在同一个速度损失下对比三种参数化并避免 $x$-pred 与 ε-pred 在端点处除以零，该脚本将内部采样时间限制在 `[0.02, 0.98]`。Reflow 默认使用 $32$ 步 Heun 教师，每轮缓存 $256$ 对起终点样本并更新 $20$ 次；终点蒸馏每 $20$ 次更新重新生成教师缓存；离散步一致性模型使用步长 `h = 0.05`、EMA 衰减率 `0.95` 以及满足边界条件 $\boldsymbol C(\boldsymbol x,1)=\boldsymbol x$ 的跳连包装 `C(x, t) = x + (1 - t) * F(x, t)`；Progressive Distillation 从 $8$ 步教师开始分两轮减半至 $2$ 步，每次缓存 $128$ 条轨迹并在每 $20$ 次更新后刷新。脚本运行过程中会自动核查同一计算图下的损失与梯度换算恒等式、教师模型参数冻结状态、Sinkhorn 双随机矩阵边缘残差，以及 Euler/Heun 随步长细化的截断误差收敛情况；完整实现见 [torch_course.py](experiments/torch_course.py)。

<a id="framework-experiments"></a>

[run_framework_benchmark.py](experiments/run_framework_benchmark.py) 用于运行第 11 章的解析速度场求解器比较、全区间速度学习以及截断内部区间的直接输出头（raw $v$-pred、$x$-pred、ε-pred）对比实验；完整的随机种子、训练损失轨迹、测试集误差与各 mode 样本比例保存在 [结果文件](experiments/framework_benchmark.json) 中，实验设计与定量分析详见[实验章](/notes/diffusion-theory/10-gaussian-mixture-experiments/#sec-completed-benchmark)。此外，[verify_framework_math.py](experiments/verify_framework_math.py) 用于独立核验 VP 速度与 score 的代数换算、匹配损失权重下的参数梯度等价性，以及沿教师轨迹求导与沿训练插值求导的区别；[plot_framework.py](experiments/plot_framework.py) 则用于复现正文中的框架关系图与基准实验图（同时输出矢量 PDF 与 PNG）。在仓库根目录下依次执行以下命令即可复现上述核验与绘图：

```bash
python experiments/verify_framework_math.py
python experiments/run_framework_benchmark.py
python experiments/plot_framework.py
```

运行上述脚本需要安装 PyTorch、NumPy 与 Matplotlib。基础条件流匹配（CFM）默认直接预测速度场，训练时间均匀覆盖整个生成区间 $[0,1]$；直接预测数据（$x$-pred）与直接预测噪声（ε-pred）的受控对比实验则在内部时间区间 $[0.02,0.98]$ 上训练，并从 $p_{0.02}$ 的精确边缘分布抽取测试起点以排除端点除零的影响。

<a id="model-index"></a>
## 4. 按模型查训练与生成代码

| 模型或计算 | 实现位置 | 生成方式 |
|---|---|---|
| VAE | [训练、重建与 prior](#code-vae) | latent 采样后直接 decode |
| CVAE | [condition 与两个网络](#code-cvae) | 固定 condition，从共享 prior 采样 |
| Normalizing Flow | [affine coupling、逆变换与 likelihood](#code-normalizing-flow) | prior 经有限个可逆层正向生成 |
| CNF | [反向积分与 likelihood](/notes/diffusion-theory/appendix-method-recipes/#legacy-03-code-cnf) | 正向 ODE，反向 ODE 用于编码 |
| Flow Matching | [条件标签训练](#code-cfm) | [Euler / Heun](#code-samplers) |
| 数据预测 / EDM | [数据预测与 velocity loss](/notes/diffusion-theory/04-learning-the-flow/#code-xpred)、[preconditioning](/notes/diffusion-theory/04-learning-the-flow/#code-edm) | 对应时间 / sigma sampler |
| DDPM / DDIM | [噪声训练](#code-ddpm)、[反向随机采样](#code-ddpm_sampling)、[确定性子序列](/notes/diffusion-theory/appendix-method-recipes/#legacy-05-code-ddim) | 共用噪声网络与保存的 beta |
| SMLD / NCSN（选读） | [噪声层训练与逐层 Langevin](/notes/diffusion-theory/appendix-method-recipes/#legacy-05-code-smld-md) | 每层固定噪声水平，重复内层采样 |
| 三种扰动核（选读） | [条件 Gaussian、训练与 ODE/SDE](/notes/diffusion-theory/appendix-method-recipes/#legacy-05-code-three-sde-kernels-md) | 从近似 prior 积分到正截断时刻 |
| PC（选读） | [单步更新](/notes/diffusion-theory/appendix-method-recipes/#legacy-06-code-reverse-diffusion-md)、[完整 PC 循环](/notes/diffusion-theory/appendix-method-recipes/#legacy-06-code-pc-md) | predictor、固定层 corrector、最后 Tweedie 去噪 |
| VP / VE score model | [训练与两个反演器](/notes/diffusion-theory/appendix-method-recipes/#code-score_sde) | 反向 SDE 或 probability flow ODE |
| CFG | [condition dropout 与组合速度](#code-cfg) | 给定 condition 的 ODE |
| OT-CFM / reflow | [端点 plan](#code-ot)、[教师缓存刷新](#code-reflow) | 生成时只需初始噪声与速度网络 |
| FACM | [JVP、冻结 target 与 FM 监督](#code-facm) | 一次终点预测；多次时重新加噪 |
| 蒸馏（选读） | [终点与 EMA 循环](/notes/diffusion-theory/appendix-method-recipes/#legacy-08-code-distillation)、[逐轮减步](/notes/diffusion-theory/appendix-method-recipes/#legacy-08-code-progressive) | [按学生输出含义生成](#code-flow_generation) |
| 随机桥 | [配对、两个 target 与训练](#code-stochastic_bridge) | velocity ODE 或 drift SDE |

全书公共模块中全部模型的统一运行与核验入口为 [run_model_examples.py](experiments/run_model_examples.py)，在仓库根目录下执行：

```bash
python experiments/run_model_examples.py
```

该脚本固定随机种子为 `20261020`，依次调用上表中的各个模型训练函数并执行生成采样，验证每次优化器更新的参数梯度有限且参数发生实际更新；同时对 Normalizing Flow 的正逆变换与雅可比行列式、CNF 的散度积分、VP/VE 噪声调度系数、CFG 的边界条件（引导强度为 $0$ 与 $1$）、DDIM 的确定性重建以及随机桥的回归目标和边缘匹配进行数值断言检查，所有核验结果输出至 `experiments/model_checks.json`。

<a id="sde-md-examples"></a>

此外，选读附录中关于连续 SDE 的四段独立代码——SMLD/NCSN、[三种高斯扰动核统一训练](/notes/diffusion-theory/appendix-method-recipes/#legacy-05-code-three-sde-kernels-md)、reverse diffusion 单步更新以及[Predictor–Corrector（PC）采样循环](/notes/diffusion-theory/appendix-method-recipes/#legacy-06-code-pc-md)——直接内嵌在选读附录的 Markdown 与 PDF 正文中，可在仓库根目录下复用 `experiments.torch_course` 中的 `Model` 与 `sample_data` 直接运行。

<a id="consistency-checks"></a>

第 9 章连续时间一致性模型（FACM）的实现保存在 [源码文件](experiments/torch_consistency.py) 中，对应的独立验证脚本为 [verify_consistency.py](experiments/verify_consistency.py)。运行该验证脚本会依次核查 JVP 与中心有限差分的一致性、区间平均速度积分恒等式、冻结目标（stop-gradient）与自适应 norm-L2 权重下的参数梯度、教师模型的冻结不变性以及 $1/2/4$ 步采样的函数评估次数（NFE），并将验证报告写入 [consistency_checks.json](experiments/consistency_checks.json)。
