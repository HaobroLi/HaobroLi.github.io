---
title: "Diffusion RL：从最终 reward 到生成动力学"
author: Haobo Li
pubDatetime: 2026-10-16T10:00:00+08:00
featured: true
draft: false
tags:
  - diffusion
  - reinforcement-learning
  - lecture-notes
  - theory
description: "151 页学习笔记：系统梳理策略更新、Preference、最优控制与 Matching 方法（DDPO、DRaFT、Flow-GRPO 系列、Diffusion-DPO、Adjoint Matching、AWM/NFT/ART）。"
---

这份学习笔记（2026 年 10 月 16 日版，共 **151 页**）聚焦于 **Diffusion / Flow Matching 的强化学习与后训练**，涵盖策略梯度、Preference Optimization、最优控制与 Matching 方法，并附带完整的推导附录与 PyTorch 实现对照。

<div class="not-prose my-6 flex flex-wrap gap-3 text-sm">
  <a
    href="/notes/diffusion-rl/ch-00/"
    class="border-accent bg-accent/10 text-accent hover:bg-accent/20 rounded border px-3 py-1.5 font-medium transition"
  >
    开始阅读 HTML 原生版 →
  </a>
  <a
    href="/notes/#diffusion-rl"
    class="border-border hover:border-accent hover:text-accent rounded border px-3 py-1.5 transition"
  >
    查看完整章节目录
  </a>
  <a
    href="/pdf/diffusion_rl.pdf"
    download
    class="border-border hover:border-accent hover:text-accent rounded border px-3 py-1.5 transition"
  >
    下载同版 PDF（35.2 MB，151 页）↓
  </a>
</div>

## 全书目录导览

### [导读：从策略更新到生成动力学](/notes/diffusion-rl/ch-00/)

### [第一章 Preliminary](/notes/diffusion-rl/ch-01/)

- 1.1 Flow Matching：训练目标与采样约定
- 1.2 RL：REINFORCE、PPO 与 GRPO

### [第二章 DDPO 与 DRaFT 如何计算参数梯度](/notes/diffusion-rl/ch-02/)

- 2.1 DDPO：用最终样本的 reward 调整路径概率
- 2.2 DRaFT：对 reward 沿采样过程反传
- 2.3 两种梯度的代价与采样条件
- 2.4 DPOK：用逐步 KL 防止坍缩
- 2.5 留给下一章的问题

### [第三章 Flow-GRPO 与逐步 credit assignment](/notes/diffusion-rl/ch-03/)

- 3.1 从 v-pred 计算高斯策略的 probability ratio
- 3.2 一轮 Flow-GRPO 训练的完整过程
- 3.3 TempFlow：让同一状态下的动作更容易比较
- 3.4 DenseGRPO：比较一步前后的 ODE 后缀 reward
- 3.5 BranchGRPO：共享前缀，用后代 reward 评价树上的动作
- 3.6 两个实践问题：CFG 与组内设置
- 3.7 MixGRPO：只在滑动窗口内随机采样
- 3.8 留给下一章的问题

### [第四章 最优分布：RWR、DPO 与 Diffusion-DPO](/notes/diffusion-rl/ch-04/)

- 4.1 KL 正则下的最优分布
- 4.2 RWR：用非负权重拟合最优分布
- 4.3 DPO：用 preference pair 拟合相对概率
- 4.4 Diffusion-DPO：从路径概率到成对 denoising error
- 4.5 留给下一章的问题

### [第五章 最优控制与 Adjoint Matching](/notes/diffusion-rl/ch-05/)

- 5.1 先看结论：训练时做什么
- 5.2 中间状态的平均 reward 与 value gradient
- 5.3 控制代价、路径 KL 与 HJB 方程
- 5.4 固定初始噪声分布与 Memoryless 构造
- 5.5 用 Adjoint 反传构造回归 target
- 5.6 留给下一章的问题

### [第六章 黑盒 reward 与 Matching 更新](/notes/diffusion-rl/ch-06/)

- 6.1 AWM：用 signed advantage 加权 matching loss
- 6.2 NFT：正负分支与回归 target
- 6.3 从随机转移到低方差的 Matching Target
- 6.4 DiffusionART：检查两个假设，换掉更新方向
- 6.5 留给下一章的问题

### [第七章 过度优化：KL、clipping、reward hacking 与多样性](/notes/diffusion-rl/ch-07/)

- 7.1 reward 与多样性的取舍
- 7.2 KL 加在哪里、对谁、怎么估计
- 7.3 clipping 为什么会失效
- 7.4 reward hacking
- 7.5 多个 reward 的组合
- 7.6 留给下一章的问题

### [第八章 方法对照与统一路径空间](/notes/diffusion-rl/ch-08/)

- 8.1 方法对照
- 8.2 路径概率比与局部优化目标
- 8.3 从路径上的随机扰动推导 value gradient
- 8.4 从条件分布推导 matching 梯度估计
- 8.5 留给下一章的问题

### [第九章 几个反复出现的研究问题](/notes/diffusion-rl/ch-09/)

- 9.1 方差与协方差
- 9.2 由模型自己给出的 target
- 9.3 最终 reward 的方差来自哪些步骤
- 9.4 按 reward model 优化后真实 reward 怎样变化
- 9.5 尚未解决的问题

### 附录与参考

- [**附录 A** Flow Matching 与采样公式的补充推导（含 v-pred / x-pred / ε-pred 与 DDPM）](/notes/diffusion-rl/app-a/)
- [**附录 B** 高斯条件均值与条件方差](/notes/diffusion-rl/app-b/)
- [**附录 C** 三个 mode 下的条件 reward 与 value gradient](/notes/diffusion-rl/app-c/)
- [**附录 D** 一个带数值的 NFT 与 AWM 条件更新](/notes/diffusion-rl/app-d/)
- [**附录 E** 直接计算一次高斯策略更新](/notes/diffusion-rl/app-e/)
- [**附录 F** 两步采样的完整反传与截断反传（离散 adjoint）](/notes/diffusion-rl/app-f/)
- [**附录 G** 读懂 Itô 公式所需的三个计算](/notes/diffusion-rl/app-g/)
- [**附录 H** 正文省略的推导（AWM、Diffusion-DPO、HJB、Lean adjoint、ART）](/notes/diffusion-rl/app-h/)
- [**附录 I** 计算图与训练代码（涵盖第 1–8 章全部方法）](/notes/diffusion-rl/app-i/)
- [**附录 J** 英文术语与数学符号说明](/notes/diffusion-rl/app-j/)
- **文献与推导对照** & **参考文献**
