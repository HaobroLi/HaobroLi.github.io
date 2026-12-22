---
title: "Flow Matching 与 Diffusion：从 likelihood 与 ELBO 到生成动力学"
author: Haobo Li
pubDatetime: 2026-10-05T10:00:00+08:00
featured: true
draft: false
tags:
  - diffusion
  - flow-matching
  - lecture-notes
  - theory
description: "292 页系统讲义：从 likelihood、ELBO 与 VAE 出发，打通 Flow Matching、SDE/Diffusion、采样误差、Guidance、少步蒸馏、Schrödinger Bridge 与离散生成模型。"
---

这份讲义整理自学习与推导笔记（2026 年 10 月 5 日版，共 **292 页**），主题覆盖 **VAE、Flow Matching、Diffusion 与少步生成**。全文从最基础的“只有数据样本，怎样确定模型参数”出发，沿着一条主线推演到现代连续与离散生成动力学。

<div class="not-prose my-6 flex flex-wrap gap-3 text-sm">
  <a
    href="/notes/diffusion-theory/01-generative-objects/"
    class="border-accent bg-accent/10 text-accent hover:bg-accent/20 rounded border px-3 py-1.5 font-medium transition"
  >
    开始阅读 HTML 原生版 →
  </a>
  <a
    href="/notes/#diffusion-theory"
    class="border-border hover:border-accent hover:text-accent rounded border px-3 py-1.5 transition"
  >
    查看完整章节目录
  </a>
  <a
    href="/pdf/diffusion_theory.pdf"
    download
    class="border-border hover:border-accent hover:text-accent rounded border px-3 py-1.5 transition"
  >
    下载同版 PDF（16.9 MB，292 页）↓
  </a>
</div>

## 全书目录导览

### [第一章 从数据样本到生成模型](/notes/diffusion-theory/01-generative-objects/)

- 1.1 数据样本告诉了我们什么
- 1.2 把随机输入变成生成样本
- 1.3 只有数据样本，怎样确定参数
- 1.4 主流生成模型怎样比较两个分布
- 1.5 留给后面各章的问题

### [第二章 latent 模型：likelihood、ELBO 与 VAE](/notes/diffusion-theory/02-likelihood-and-elbo/)

- 2.1 从 latent 采样到观测数据的模型密度
- 2.2 直接算 likelihood 为什么行不通：从 prior 抽样到 encoder
- 2.3 ELBO 的三个表达式，各自在解释什么
- 2.4 VAE 怎样用直接解码的图像计算 loss
- 2.5 从一个 latent 到多层 latent：HVAE 在扩展什么
- 2.6 latent space 是不是 Gaussian
- 2.7 整体匹配 prior 与保留信息可以同时成立
- 2.8 posterior collapse 怎样影响直接输出的图像
- 2.9 条件生成中，z 还表示什么
- 2.10 确定性编码与整体分布匹配
- 2.11 单层 VAE 的局限：为什么生成图像会糊
- 2.12 留给下一章的问题

### [第三章 确定性 flow、密度演化与可逆重建](/notes/diffusion-theory/03-ode-and-density/)

- 3.1 让生成映射可逆：从换元公式到残差层
- 3.2 取极限：flow、速度场与 CNF
- 3.3 NF 的 log determinant 怎样变成 CNF 的 divergence
- 3.4 绕开 likelihood 的线索：先指定密度路径，再求速度场
- 3.5 留给下一章的问题

### [第四章 Flow Matching：正确性与参数化](/notes/diffusion-theory/04-learning-the-flow/)

- 4.1 理想 FM 目标：想学什么，为什么还不能直接训练
- 4.2 条件路径怎样混合成边缘路径
- 4.3 为什么条件标签给出相同的参数梯度
- 4.4 Gaussian 条件 flow：把路径与标签实际构造出来
- 4.5 直线插值：从三个定理到完整训练
- 4.6 先确定网络输出代表哪个随机量
- 4.7 从 log density 推导 score 与去噪均值
- 4.8 同一组预测怎样转换 loss 与时间权重
- 4.9 有限网络、skip 与实际训练对照
- 4.10 留给下一章的问题

### [第五章 SDE、时间反演与 diffusion 模型](/notes/diffusion-theory/05-ddpm-to-continuous/)

- 5.1 从确定性轨迹到随机转移
- 5.2 从随机轨迹到密度演化与 probability flow ODE
- 5.3 怎样把加噪过程反转成生成过程
- 5.4 同一条分布路径可以怎样选择 ODE 与 SDE
- 5.5 选择可计算的过程：Gaussian 扰动、VE/VP 与 score 训练
- 5.6 DDPM：固定加噪编码的层次 latent 模型
- 5.7 留给下一章的问题

### [第六章 为什么场学对了，采样仍然不准](/notes/diffusion-theory/06-sampling-and-error/)

- 6.1 局部展开怎样产生采样误差
- 6.2 精确场的离散误差与模型场误差
- 6.3 时间网格与实际诊断
- 6.4 将反向 SDE 写成可执行的采样器
- 6.5 从轨迹误差到端点分布距离
- 6.6 分别分配训练采样与推理步数
- 6.7 留给下一章的问题

### [第七章 怎样让生成服从条件：guidance 与 latent diffusion](/notes/diffusion-theory/06b-conditional-guidance/)

- 7.1 条件模型：把 c 当作网络输入
- 7.2 怎样让样本更服从条件：四次尝试
- 7.3 CFG 实际采到的是什么分布
- 7.4 guidance 尺度的副作用与缓解
- 7.5 guidance 为什么只在采样时出现
- 7.6 latent diffusion：为什么在 VAE 的 latent 里做
- 7.7 留给下一章的问题

### [第八章 怎样选择更容易学习和采样的路径](/notes/diffusion-theory/07-coupling-ot-reflow/)

- 8.1 配对怎样改变标签方差和生成轨迹
- 8.2 从端点 OT 到 minibatch 配对
- 8.3 相关配对下的 score 与 reflow
- 8.4 留给下一章的问题

### [第九章 怎样把多步生成压缩成少步](/notes/diffusion-theory/08-finite-step-generation/)

- 9.1 瞬时速度、终点映射与去噪均值
- 9.2 用教师轨迹构造目标
- 9.3 Consistency：用“终点不变”代替积分
- 9.4 学习任意两时刻之间的映射
- 9.5 不再逐点回归：分布匹配与对抗蒸馏
- 9.6 Guidance 与误差累积
- 9.7 留给下一章的问题

### [第十章 统一视角与延伸：stochastic interpolants 与 Schrödinger Bridge](/notes/diffusion-theory/09-stochastic-bridges/)

- 10.1 四个旋钮：前面每种方法改了什么
- 10.2 Stochastic interpolants
- 10.3 Schrödinger Bridge：在所有路径中选一条
- 10.4 生成元视角：为什么不同过程可以组合
- 10.5 留给下一章的问题

### [第十一章 高斯混合算例与实验对照](/notes/diffusion-theory/10-gaussian-mixture-experiments/)

- 11.1 统一任务、解析场与误差指标
- 11.2 已完成的二维基准：分别检查数值积分、学习场和预测头
- 11.3 解析场上的三项补充实验
- 11.4 还可以做的对照
- 11.5 留给下一章的问题

### [第十二章 离散状态空间：离散 diffusion 与离散 Flow Matching](/notes/diffusion-theory/11-discrete-diffusion/)

- 12.1 离散状态与连续时间 Markov 链
- 12.2 Kolmogorov 前向方程：离散的连续性方程
- 12.3 条件路径：mask 与 uniform
- 12.4 边缘速率、因子化与训练
- 12.5 采样：逐位置独立跳跃
- 12.6 与连续情形真正不同的地方
- 12.7 留下的问题

### [第十三章 几种反复用到的方法](/notes/diffusion-theory/12-recurring-ideas/)

- 13.1 用中间分布估计归一化常数
- 13.2 用相邻状态的关系代替整条轨迹
- 13.3 保持期望不变，减小梯度的方差
- 13.4 不需要归一化常数的量
- 13.5 分别测量离散误差与模型误差
- 13.6 例子：离散模型的少步生成

### 附录与参考

- [**附录 A** 术语、数学记号与对象类型（含全书统一记号速查）](/notes/diffusion-theory/appendix-notation/)
- [**附录 B** PyTorch 实现与运行方式](/notes/diffusion-theory/appendix-code/)
- **附录 C** 验证范围与编译方法
- [**附录 D** 布朗运动、Itô 积分与 Fokker–Planck 方程](/notes/diffusion-theory/appendix-brownian/)
- [**附录 E** 原论文配方与离散时间实现（选读：CNF、SMLD、VE/VP、DDIM、PC、Progressive Distillation、EMA consistency）](/notes/diffusion-theory/appendix-method-recipes/)
- [**附录 F** 连续性方程与沿轨迹求导（Liouville 公式与连续性方程测试函数证明）](/notes/diffusion-theory/appendix-continuity/)
- **参考文献**
