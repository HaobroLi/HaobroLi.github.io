---
book: "diffusion-rl"
order: 15
title: "第 E 章 直接计算一次高斯策略更新"
group: "appendix"
prevSlug: "app-d"
prevTitle: "第 D 章 一个带数值的 NFT 与 AWM 条件更新"
nextSlug: "app-f"
nextTitle: "第 F 章 两步采样的完整反传与截断反传"
---

<a id="app-D"></a>

取一维状态 $y=0.4$，步长 $h=0.1$，扩散系数 $g=0.8$，旧漂移 $b_{\mathrm{old}}=0.3$，本次采样噪声 $\xi=0.5$。旧均值与动作分别为
$$
\mu_{\mathrm{old}}=0.4+0.1\cdot0.3=0.43,
\qquad y'=0.43+0.8\sqrt{0.1}\cdot0.5\approx0.556491.
$$
新漂移增加 $\delta b=0.2$，所以新均值 $\mu_\theta=0.45$。直接用高斯密度计算 log ratio：
$$
\log\rho=-\frac{(y'-0.45)^2-(y'-0.43)^2}{2\cdot0.8^2\cdot0.1}.
$$
使用式 [(3.4)](/notes/diffusion-rl/ch-03/#eq-3-4)的展开式则为
$$
\log\rho=\frac{0.2\cdot0.5\sqrt{0.1}}{0.8}
-\frac{0.1\cdot0.2^2}{2\cdot0.8^2}
\approx0.0364035,
\qquad\rho\approx1.03707.
$$
本次动作沿正噪声方向偏移，增加正漂移让这个动作更容易发生。若 reward advantage 为正，PPO 会倾向继续增加它；若 advantage 为负，则会降低它。二次项使漂移越远时付出越大的 log-probability 代价。

对应新旧一步 KL 为
$$
D_{\mathrm{KL}}=\frac{h\delta b^2}{2g^2}=0.003125.
$$
KL 与某条具体动作的 log ratio 有不同的数值，因为 KL 对新策略下所有可能动作做平均；log ratio 则描述当前这一条动作。
