---
title: "RL 理论：从策略梯度到 PPO、DPO 与 GRPO"
author: Haobo Li
pubDatetime: 2026-01-23T10:00:00+08:00
featured: true
draft: false
tags:
  - reinforcement-learning
  - lecture-notes
  - theory
  - llm-alignment
description: "90 页系统讲义：覆盖策略梯度、值函数、Model-based RL、Pathwise Gradient 与 LLM 对齐（REINFORCE、GAE、TRPO、PPO、SAC、Offline RL、Dreamer、SuperMimic、RLHF-PPO、DPO、GRPO）。"
pdf: "/pdf/rl_theory.pdf"
pdfLabel: "浏览器查看 PDF（90 页）"
---

这份讲义（2026 年 1 月 23 日版，共 **90 页**）系统整理了强化学习的理论与核心算法，主线放在策略梯度一族：从 bandit、MDP 与值函数出发，经由黑盒搜索、REINFORCE、GAE、TRPO、PPO、Off-policy / Offline RL 与 Model-based / Pathwise Gradient，一直延伸到语言模型对齐中的 **RLHF-PPO、DPO 与 GRPO 系列**。每章末尾均附有统一记号的 PyTorch 实现与算例验证。

<div class="not-prose my-6 flex flex-wrap items-center gap-3 text-sm">
  <a
    href="/pdf/rl_theory.pdf"
    target="_blank"
    rel="noopener"
    class="border-accent bg-accent/10 text-accent hover:bg-accent/20 rounded border px-3.5 py-1.5 font-medium transition"
  >
    浏览器直接查看 PDF（90 页）↗
  </a>
  <a
    href="/pdf/rl_theory.pdf"
    download
    class="border-border hover:border-accent hover:text-accent rounded border px-3 py-1.5 transition"
  >
    下载 PDF（2.8 MB）↓
  </a>
</div>

## 全书目录导览

### 导读
- 总目标、全书结构、阅读路线与写法约定

### 第一章 从 bandit 到 MDP
- 1.1 多臂 bandit（Greedy、$\epsilon$-greedy、UCB）
- 1.2 Contextual bandit
- 1.3 马尔可夫决策过程
- 1.4 价值函数与 Bellman 期望方程
- 1.5 最优策略与 Bellman 最优方程
- 1.6 留给下一章的问题

### 第二章 值函数方法
- 2.1 模型已知：动态规划
- 2.2 模型未知：Monte Carlo 与 TD
- 2.3 SARSA 与 Q-learning
- 2.4 函数近似与 DQN
- 2.5 实现 & 2.6 留给下一章的问题

### 第三章 不求梯度：黑盒策略搜索
- 3.1 有限差分
- 3.2 Random search 与 CEM
- 3.3 Evolution Strategies
- 3.4 方差随参数维数增长
- 3.5 实现 & 3.6 留给下一章的问题

### 第四章 策略梯度定理
- 4.1 把噪声放到动作上
- 4.2 轨迹分解与 REINFORCE
- 4.3 Causality 与 reward-to-go
- 4.4 策略梯度定理
- 4.5 Softmax 与 Gaussian 策略的 score
- 4.6 数值：估计量的方差
- 4.7 实现 & 4.8 留给下一章的问题

### 第五章 降方差：baseline、actor-critic 与 GAE
- 5.1 Baseline
- 5.2 Advantage 与 actor-critic
- 5.3 Advantage 估计的偏差与方差
- 5.4 GAE
- 5.5 不学 critic 的 baseline
- 5.6 实现 & 5.7 留给下一章的问题

### 第六章 怎样走一步：一阶与二阶更新
- 6.1 一阶更新在 RL 中的问题
- 6.2 参数距离不等于策略距离
- 6.3 Newton 法、Gauss-Newton 与 Fisher 矩阵
- 6.4 Natural policy gradient
- 6.5 Performance difference lemma 与 TRPO 下界
- 6.6 TRPO
- 6.7 K-FAC 与 ACKTR
- 6.8 实现 & 6.9 留给下一章的问题

### 第七章 PPO
- 7.1 样本复用与 importance ratio
- 7.2 KL 惩罚
- 7.3 Clip 目标
- 7.4 完整训练循环
- 7.5 应用：用 PPO 做 motion tracking
- 7.6 实现 & 7.7 留给下一章的问题

### 第八章 Off-policy actor-critic 与 max-entropy RL
- 8.1 DPG 与 DDPG
- 8.2 Q 的过估计与 TD3
- 8.3 Max-entropy 目标与 soft Bellman 方程
- 8.4 SAC
- 8.5 实现 & 8.6 留给下一章的问题

### 第九章 Offline RL
- 9.1 BC 与 distribution shift
- 9.2 AWR
- 9.3 CQL
- 9.4 IQL
- 9.5 实现 & 9.6 留给下一章的问题

### 第十章 用学到的模型做规划
- 10.1 Dyna
- 10.2 模型误差的复合
- 10.3 MPC 与 PETS
- 10.4 MBPO
- 10.5 搜索：MCTS、AlphaZero 与 MuZero
- 10.6 实现 & 10.7 留给下一章的问题

### 第十一章 沿模型反传：pathwise gradient
- 11.1 Pathwise 与 score function 两种估计量
- 11.2 已知可导模型：PILCO 与 SVG
- 11.3 长 horizon 的 BPTT 与 SHAC
- 11.4 Latent world model 与 Dreamer
- 11.5 SuperTrack 与 SuperMimic
- 11.6 实现 & 11.7 留给下一章的问题

### 第十二章 KL 正则 RL 与 RLHF-PPO
- 12.1 LLM 生成的两种 MDP 写法
- 12.2 Reward model
- 12.3 KL 正则与最优策略
- 12.4 RLHF-PPO
- 12.5 KL 的单样本估计量（$k_1, k_2, k_3$）
- 12.6 实现 & 12.7 留给下一章的问题

### 第十三章 DPO 系列
- 13.1 从最优策略反解 reward
- 13.2 DPO 的梯度
- 13.3 Likelihood 下降
- 13.4 IPO
- 13.5 SimPO 与 KTO
- 13.6 Online 与 iterative DPO
- 13.7 实现 & 13.8 留给下一章的问题

### 第十四章 GRPO 系列
- 14.1 组内 baseline：ReMax 与 RLOO
- 14.2 GRPO
- 14.3 RLVR 设定
- 14.4 Dr. GRPO
- 14.5 DAPO
- 14.6 GSPO
- 14.7 Entropy collapse
- 14.8 实现 & 14.9 留给下一章的问题

### 第十五章 统一视角与过度优化
- 15.1 统一梯度形式
- 15.2 On-policy 与 off-policy 的边界
- 15.3 过度优化
- 15.4 读一篇新 RL 论文时检查什么

### 附录与参考
- **附录 A** 符号与术语（MDP 与策略、算法记号、语言模型、英文术语）
- **附录 B** 概率工具（重要性采样、KL 散度、Score 与 Fisher 信息、Softmax 的导数）
- **附录 C** 优化（SGD 的收敛性、Adam、Newton 法与共轭梯度）
- **附录 D** 移到附录的证明（D.1–D.11）
- **附录 E** 策略梯度的全局收敛（可选）
- **附录 F** 代码（Toy 任务、工具函数与单元测试检查）
- **参考文献**
