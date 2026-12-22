---
book: "diffusion-rl"
order: 16
title: "第 F 章 两步采样的完整反传与截断反传"
group: "appendix"
prevSlug: "app-e"
prevTitle: "第 E 章 直接计算一次高斯策略更新"
nextSlug: "app-g"
nextTitle: "第 G 章 读懂 Itô 公式所需的三个计算"
---

<a id="app-E"></a>

取一个可以用多项式验证的 ODE Euler 模型：$v_\theta(y)=\theta y$，固定初始值 $z$，两步均为 $y\leftarrow y+h\theta y$。于是
$$
y_1=(1+h\theta)z,\qquad
x=y_2=(1+h\theta)^2z.
$$
令 $y_0=z$，$h$ 是两步共用的步长，$\theta$ 是标量参数，$m$ 是 reward 偏好的目标位置。reward 为 $R(x)=-(x-m)^2/2$。直接求导给出

<a id="eq-E-1"></a>
$$
\frac{dx}{d\theta}=2h(1+h\theta)z,
\qquad
\frac{dR}{d\theta}=-(x-m)\,2h(1+h\theta)z.
\qquad(F.1)
$$
现在按反向递推重新计算。最后一步的 adjoint 为 $a_2=-(x-m)$，一步状态 Jacobian 为 $1+h\theta$，一步参数 Jacobian 为 $hy$，所以
$$
a_1=(1+h\theta)a_2,
$$
$$
\nabla_\theta R=(hy_0)a_1+(hy_1)a_2
=hz(1+h\theta)a_2+h(1+h\theta)za_2.
$$
两个贡献相加，恢复式 [(F.1)](#eq-E-1)。如果只反传最后一步，得到
$$
\nabla_\theta R\big|_{N_{\mathrm{bp}}=1}=hy_1a_2,
$$
恰好是此例完整梯度的一半。这是因为两次相同参数调用在这个模型中贡献相等；一般非线性模型中，截断比例由后缀 Jacobian 决定。

## F.1 加上控制代价后的离散 adjoint

<a id="appsec-E-1"></a>

令一步状态为 $y_{k+1}=F_{\theta,k}(y_k,\xi_k)$，其中 $\xi_k$ 是固定后参与求导的随机噪声，$F_k$ 简写 $F_{\theta,k}$。$L_\theta(y_k)$ 是单位时间的运行代价，乘步长 $h_k$ 得到一步代价，$\Phi(y_N)$ 是终端代价。$k=0,\ldots,N-1$，总成本记为 $\mathcal C$：
$$
\mathcal C=\sum_kh_kL_\theta(y_k)+\Phi(y_N).
$$
定义 $\ell_k$ 为从第 $k$ 步起的总成本对 $y_k$ 的导数。先从末端开始，再用链式法则：

<a id="eq-E-2"></a>
$$
\ell_N=\nabla\Phi(y_N),\qquad
\ell_k=h_k\nabla_xL_\theta(y_k)+(J_xF_k)^\top\ell_{k+1}.
\qquad(F.2)
$$
参数总梯度为

<a id="eq-E-3"></a>
$$
\nabla_\theta\mathcal C
=\sum_k\left[h_k\partial_\theta L_\theta(y_k)
+(\partial_\theta F_k)^\top\ell_{k+1}\right].
\qquad(F.3)
$$
对于控制模型 $F=y+h(b_0+ga_\theta)+g\sqrt h\xi$、$L=\|a_\theta\|^2/2$，代入可得
$$
\nabla_\theta\mathcal C
=\sum_kh_k(\partial_\theta a_\theta)^\top(a_\theta+g_k\ell_{k+1}).
$$
离散 target 使用下一状态的 adjoint $\ell_{k+1}$，因为当前控制先影响 $y_{k+1}$。步长趋于零时，得到正文式 [(5.16)](/notes/diffusion-rl/ch-05/#eq-4-19)的连续公式。核查脚本将这个递推与对整条离散路径做有限差分比较，数值一致到 $10^{-10}$ 附近。
