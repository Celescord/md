> 艺术、工程、科学。
>
> 用随机梯度下降优化人生。
>
> ​																																																——李沐
>

## 深度学习基础

### 线性回归

训练损失：$\ell(\mathbf{x},y,\mathbf{w},b)=\frac{1}{2m}||\mathbf{y}-\mathbf{x}·\mathbf{w}||^2$

最小化损失学习参数：$\mathbf{w}^*,b^*=\arg \min_\limits{\mathbf{w},b}J(\mathbf{x},y,\mathbf{w},b)$

将偏差并入权重：$X:=[\mathbf{x},1],W:=[\mathbf{w},b]$

$L(X,y,W)=\frac{1}{2m}||y-X·W||^2$

最优显示解： $\frac{\part}{\part W}L(X,y,W)=\frac{1}{m}(y-X·W)^TX=0\iff W^*=(X^TX)^{-1}Xy$

梯度下降：$W_t=W_{t-1}-\eta\dfrac{\part\ell}{\part W_{t-1}}$



### 逻辑回归

[线性回归](赋予模型学习特征的能力)：$\mathbf{z}=\mathbf{w}·\mathbf{x}+b$

伯努利分布-统一概率公式：$\left.\begin{aligned}P(y=1)=p\\P(y=0)=1-p\end{aligned}\right\}\Rightarrow P(y)=P^y(1-p)^{1-y}$

[sigmoid函数](输出具有概率含义，自带决策分界点，处处可导且导数极简)：$\hat{y}=\dfrac{1}{1+e^{-\mathbf{z}}}\Rightarrow P(y|x)=\hat{y}^{y}(1-\hat{y})^{1-y}$

最大似然估计：$L(\theta)=\prod_\limits{i=1}^{m}\hat{y}_i^{y_i}(1-\hat{y}_i)^{1-y_i}$

[取对数](单调性保持一致、防止数值溢出)：$logL(\theta)=\sum_\limits{i=1}^{m}[y_ilog(\hat{y}_i)+(1-y_i)log(1-\hat{y}_i)]$

[交叉熵损失](MLE取负数即最小损失函数)：$J(\theta)=-\frac{1}{m}logL(\theta)$

| 真实标签 | 损失项            | 含义                                                  |
| -------- | ----------------- | ----------------------------------------------------- |
| $y=1$    | $-log(\hat{y})$   | $\ell\to 0(\hat{y}\to 1),\ell\to\infty(\hat{y}\to 0)$ |
| $y=0$    | $-log(1-\hat{y})$ | $\ell\to 0(\hat{y}\to 0),\ell\to\infty(\hat{y}\to 1)$ |

|                              | 线性回归                                            | 逻辑回归                                            |
| ---------------------------- | --------------------------------------------------- | --------------------------------------------------- |
| $\hat{y}$                    | $\mathbf{w}^T\mathbf{x}+b$                          | $\text{sigmiod}(\mathbf{w}^T\mathbf{x}+b)$          |
| $\dfrac{\part J}{\part w_j}$ | $\frac{1}{m}\sum_\limits{i}^{m}(\hat{y}_i-y_i)·x_j$ | $\frac{1}{m}\sum_\limits{i}^{m}(\hat{y}_i-y_i)·x_j$ |
| $\dfrac{\part J}{\part b}$   | $\frac{1}{m}\sum_\limits{i}^{m}(\hat{y}_i-y_i)$     | $\frac{1}{m}\sum_\limits{i}^{m}(\hat{y}_i-y_i)$     |

#### Softmax

独热编码：$y_i=\begin{cases}1,i=y\\ 0,\text{other}\end{cases}$

Softmax函数：$a_i=\dfrac{e^{z_i}}{\sum e^{z.}}$

最大值预测：$\hat{y}=\arg\max_\limits{i}a_i$

交叉熵：$H(p,q)=\sum_\limits{i=1}^{C}-p_{i}log(q_i)$

损失函数：$l(\hat{\mathbf{y}},\mathbf{y})=-\sum_\limits{i}y_i·log(\hat{y}_i)=-y_ylog(\hat{y}_y)$

梯度：$\dfrac{\part l}{\part z_i}=\left\{\begin{aligned}
\dfrac{\part l}{\part\hat{y}_y}·\dfrac{\part\hat{y}_y}{\part z_y}=-\dfrac{1}{\hat{y}_y}·\hat{y}_y(1-\hat{y}_y)=\hat{y}_y-1,i=y\\
\dfrac{\part l}{\part\hat{y}_y}·\dfrac{\part\hat{y}_y}{\part z_i}-\dfrac{1}{\hat{y}_y}·(-\hat{y}_y·\hat{y}_i)=\hat{y}_i,i\ne y
\end{aligned}\right\}\Rightarrow
\hat{y}_i-y_i$

- Softmax自导公式：$\dfrac{\part\hat{y}_i}{\part z_i}\xlongequal{S=\sum e^{z.}}\dfrac{\part\frac{e^{z_i}}{S}}{\part z_i}=\dfrac{e^{z_i}·S-e^{z_i}·e^{z_i}}{S^2}=\dfrac{e^{z_i}}{S}·(1-\dfrac{e^{z_i}}{S})=\hat{y}_i·(1-\hat{y}_i)$
  Softmax 交叉导公式：$\dfrac{\part\hat{y}_i}{\part z_j}\xlongequal{S=\sum e^{z.}}\dfrac{\part\frac{e^{z_i}}{S}}{\part z_j}=-\dfrac{e^{z_i}e^{z_j}}{S^2}=-\hat{y}_i·\hat{y}_j$



### 感知机

感知机是一个二分类线性分割模型，求解算法等价于使用批量为1的梯度下降，不能拟合XOR函数

输出：$o=\sigma(\mathbf{w}^T\mathbf{x}+b),\sigma(x)=\begin{cases}
1,x>0\\
0|-1,other\end{cases}$

训练感知机（等价于使用损失函数：$\ell(y,\mathbf{x},\mathbf{w})=\max(0,-y·\mathbf{w}^T\mathbf{x})$）

- 初始化：$\mathbf{w}=0,b=0$
  如果分类错误：$y·(\mathbf{w}^T\mathbf{x}+b)\le0\quad$ [修正](权重向量朝正确方向移动，偏置更新阈值)：$\mathbf{w}:=\mathbf{w}+y·\mathbf{x},b:=b+y$


#### 多层感知机

多层感知机使用隐藏层和激活函数得到非线性模型，常用的激活函数有Simgoid, Tanh, ReLU

- 单隐藏层，单输出层，$\sigma$ 为激活函数

  $\mathbf{h}=\sigma(W_1^T\mathbf{x}+\mathbf{b}_1)$

  $o=\mathbf{w}_2^T\mathbf{h}+b_2$

- 单隐藏层，多分类输出层

  $\mathbf{h}=\sigma(W_1^T\mathbf{x}+\mathbf{b}_1)$

  $\mathbf{o}=W_2^T\mathbf{h}+\mathbf{b}_2$

  $\mathbf{y}=\text{softmax}(\mathbf{o})$



### 模型选择与优化

训练误差：模型在训练数据上的误差

泛化误差：模型在新数据上的误差

训练集：训练模型参数

验证数据集：用来评估模型的好坏，选择模型超参数，在没有足够多的数据时使用k折交叉验证

测试数据集：只用一次的数据集

模型容量：模型拟合复杂函数的能力

VC维：对一个模型完美分类的最大数据集的大小。N维输入的感知机的VC维是N+1

#### 拟合

| 状况   | 特性   | 表现                                 | 解决方法                                                     |
| ------ | ------ | ------------------------------------ | ------------------------------------------------------------ |
| 欠拟合 | 高偏差 | 训练误差高                           | 增加更多特征（或多项式特征）<br/>减小正则化参数 λ（降低惩罚） |
| 过拟合 | 高方差 | 测试误差远大于训练误差，且训练误差低 | 增加训练数据量<br/>减少特征数量（降维或特征选择）<br/>增大正则化参数 λ（增强约束） |

#### 权重衰减

权重衰退通过L2正则项使得模型参数不会过大，从而控制模型复杂度

均方范数限制（硬性）：$\min\ell(\mathbf{w},b)\quad\text{s.t.}~||\mathbf{w}||^2\le\theta$ （通常不限制b）

均方范数限制（柔性）：$\min\ell(\mathbf{w},b)+\frac{\lambda}{2}||\mathbf{w}||^2$

计算梯度：$\frac{\part}{\part\ell(\mathbf{w},b)}(\ell(\mathbf{w},b)+\frac{\lambda}{2}||\mathbf{w}||^2)=\frac{\part\ell(\mathbf{w},b)}{\part\mathbf{w}}+\lambda\mathbf{w}$

更新参数：$\mathbf{w}_{t+1}=(1-\eta\lambda)\mathbf{w}_t-\eta\frac{\part\ell(\mathbf{w_t},b_t)}{\part\mathbf{w_t}}$

#### [丢弃法](一个好的模型需要对输入数据的扰动稳健)

丢弃法将一些输出项随机置0来控制模型复杂度，通常作用在MLP隐藏全连接层输出上

无偏差的对 $\mathbf{x}$ 加入噪音，满足：$\mathbb{E}[\mathbf{x}]=\mathbf{x}'$

对每个元素进行扰动：$x'_i=\begin{cases}
0,\text{with probability}~p\\
\dfrac{x_i}{1-p},\text{other}\end{cases}$

正则项只在训练中使用，影响模型参数的更新

#### 数值稳定性

- 设有d层nn：$\mathbf{h}^t=f_t(\mathbf{h}^{(t-1)})=\sigma(W^t\mathbf{h}^{(t-1)})\quad
  y=\ell\circ f_d\circ\dots\circ f_1(\mathbf{x})$

计算损失梯度：$\dfrac{\part\ell}{\part W^t}=\dfrac{\part\ell}{\part\mathbf{h}^d}
\dfrac{\part\mathbf{h}^d}{\part\mathbf{h}^{d-1}}\dots
\dfrac{\part\mathbf{h}^{t+1}}{\part\mathbf{h}^{t}}
\dfrac{\part\mathbf{h}^t}{\part W^{t}}
=\dfrac{\part\ell}{\part\mathbf{h}^d}\prod_\limits{i=t}^{d-1}\dfrac{\part\mathbf{h}^{i+1}}{\part\mathbf{h}^{i}}$

$\prod_\limits{i=t}^{d-1}\dfrac{\part\mathbf{h}^{i+1}}{\part\mathbf{h}^{i}}
=\prod_\limits{i=t}^{d-1}\text{diag}(\sigma'(W^i\mathbf{h}^{(i-1)}))(W^i)^T$

选取合理的权重初始值和激活函数可以提升数值稳定性，防止梯度爆炸与消失

- 对于MLP，假设$W^t\in\mathbb{R}^{n_t\times n_{t-1}},w_{i,j}^{t}\overset{\text{i.i.d.}}{\sim}\mathcal{N}(0,\gamma_t),h_{i}^{t-1}\perp\!\!\!\perp w_{i,j}^{t}$

$\mathbb{E}(h_{i}^{t})=\mathbb{E}(W^t\mathbf{h}^{t-1})
=\mathbb{E}(\sum_\limits{j}^{n_{t-1}}w_{i,j}^t\mathbf{h}^{t-1})
=\mathbb{E}(W^t_{i,j})\mathbb{E}(h_j^{t-1})=0$

$\mathbb{D}(h_{i}^{t})=\mathbb{E}[(h_{i}^{t})^2]-[\mathbb{E}(h_{i}^{t})]^2
=\mathbb{E}[(\sum_\limits{j}^{n_{t-1}}w^t_{i,j}h_j^{t-1})^2]\\
=\mathbb{E}[(\sum_\limits{j}^{n_{t-1}}w^t_{i,j})^2\sum_\limits{j}^{n_{t-1}}(h_j^{t-1})^2
+\sum_\limits{j\ne k}^{n_{t-1}}w^t_{i,j}w^t_{i,k}h_j^{t-1}h_k^{t-1})]\\
=\sum_\limits{j}^{n_{t-1}}\mathbb{E}[(w^t_{i,j})^2]\mathbb{E}[(h_j^{t-1})^2]\\
=\sum_\limits{j}^{n_{t-1}}\mathbb{D}(w^t_{i,j})\mathbb{D}(h_j^{t-1})\\
=n_{t-1}\gamma_t\mathbb{D}(h_j^{t-1})$

- 假设$\sigma(x)=\alpha x+\beta,\mathbf{h}^t=\sigma(\mathbf{h}')$

$\mathbb{E}(h_{i}^{t})=\mathbb{E}(\alpha h'_i+\beta)=\beta\Rightarrow\beta=0$

$\mathbb{D}(h_{i}^{t})=\mathbb{E}[(h_{i}^{t})^2]-\mathbb{E}[(h_{i}^{t})]^2\\
=\mathbb{E}[(\alpha h'_i+\beta)^2]-\beta^2\\
=\alpha^2\mathbb{D}(h_{i}^{t})\Rightarrow\alpha=1$

- 对于反向传播，假设$σ(x)=x,\mathbf{h}^{t}=W^t\mathbf{h}^{t-1}$

$\dfrac{\part\ell}{\part\mathbf{h}^{t-1}}=\dfrac{\part\ell}{\part\mathbf{h}^{t}}\dfrac{\part\mathbf{h}^{t}}{\part\mathbf{h}^{t-1}}=\dfrac{\part\ell}{\part\mathbf{h}^{t}}W^t$

令$X=\dfrac{\part\ell}{\part h_i^{t}},Y=W_i^t$，$X,Y$相互独立，且$\mathbb{E}(Y)=0,\mathbb{D}(Y)=n_t\gamma_t$

$\mathbb{E}(\dfrac{\part\ell}{\part\mathbf{h}^{t-1}})
=\mathbb{E}(XY)=\mathbb{E}(X)\mathbb{E}(Y)=0\Rightarrow
\mathbb{E}(X)=\mathbb{E}(\dfrac{\part\ell}{\part h_i^{t}})=0$

$\mathbb{D}(\dfrac{\part\ell}{\part h_i^{t-1}})
=\mathbb{D}(XY)=\mathbb{E}(X^2Y^2)-[\mathbb{E}(XY)]^2\\
=\mathbb{E}(X^2)\mathbb{E}(Y^2)-[\mathbb{E}(X)\mathbb{E}(Y)]^2\\
=([\mathbb{E}(X)]^2+\mathbb{D}(X))([\mathbb{E}(Y)]^2+\mathbb{D}(Y))\\
=\mathbb{D}(X)n_t\gamma_t$

若使$\mathbb{D}(h_{i}^{t})=\mathbb{D}(h_j^{t-1})$，则满足$\begin{cases}n_{t-1}\gamma_t=1\\n_t\gamma_t=1\end{cases}$

Xavier初始化：$\gamma_t=\dfrac{2}{n_{t-1}+n_t}$

| 激活函数         | 推荐初始化  | 缩放因子                    | 分布                                                         |
| :--------------- | :---------- | :-------------------------- | :----------------------------------------------------------- |
| Sigmoid\|Tanh    | Xavier      | $\dfrac{2}{N_{in}+N_{out}}$ | $W\sim\mathcal{N}(0,\dfrac{2}{N_{in}+N_{out}})$<br />$W\sim\mathcal{U}-\dfrac{\sqrt{6}}{\sqrt{N_{in}+N_{out}}},\dfrac{\sqrt{6}}{\sqrt{N_{in}+N_{out}}})$ |
| ReLU\|Leaky ReLU | He(Kaiming) | $\dfrac{2}{N_{in}}$         | $W\sim\mathcal{N}(0,\dfrac{2}{N_{in}})$<br />$W\sim(\mathcal{U}-\dfrac{\sqrt{6}}{\sqrt{N_{in}}},\dfrac{\sqrt{6}}{\sqrt{N_{in}}})$ |
| 线性\|无激活     | Xavier      | $\dfrac{1}{N_{in}}$         | $W\sim\mathcal{N}(0,\dfrac{1}{N_{in}})$                      |

$\text{sigmoid}(x)=\frac{1}{2}+\frac{x}{4}-\frac{x^3}{48}+O(x^5)\rightarrow4\times\text{sigmoid}(x)-2$

$\tanh(x)=x-\frac{x^3}{3}+O(x^5)$

$\text{relu}(x)=0+x,\ \text{for}\ x\ge 0$

> [为什么学习率太大损失函数会变成nan而不是inf](
> inf + 0 = inf
> inf - 0 = inf
> inf * 0 = nan
> inf / 0 = inf
> inf + inf = inf
> inf - inf = nan
> inf * inf = inf
> inf / inf = nan)

#### [批量归一化](损失离最底部数据远，链式连乘和非线性变换导致梯度衰减，权重更新量很小，底部层训练慢，且一旦变化，上面层都得跟着变，最后那些层需要重新学习多次，导致收敛变慢)

批量归一化固定小批量的均值和方差，然后学习出适合的偏移和缩放，可以加速收敛速度，但一般不改变模型精度

- 作用在输入上或输出与激活函数之间
- 对全连接层，作用在特征维
- 对卷积层，作用在通道维

$\mu=\frac{1}{m}\sum x_i,\ \sigma^2=\frac{1}{m}\sum(x_i-\mu)^2+\epsilon$

$x_{i+1}=\gamma\dfrac{x_i-\mu}{\sigma}+\beta$

[批量归一化作用机制](通过在每个小批量中加入噪音（随机偏移、随机缩放）来控制模型复杂度，因此没必要与丢弃法混合使用？)~~内部协变量偏移~~



### 硬件与架构

|          | DSP (数字信号处理器)                      | FPGA (现场可编程门阵列)                                | ASIC (专用集成电路)                  | 脉动阵列 (Systolic Array)                      |
| :------- | :---------------------------------------- | :----------------------------------------------------- | :----------------------------------- | :--------------------------------------------- |
| 定义     | 微处理器                                  | 可编程逻辑器件                                         | 专用定制芯片                         | 计算架构/方法（非芯片）                        |
| 特点     | 为数字信号处理算法设计（点积、卷积、FFT） | 有大量可编程逻辑单元和可配置的连接，可配置计算复杂函数 | 硬件固化，为特定任务深度优化         | 数据流驱动，通过数据“脉动”流减少搬运，提高效率 |
| 能耗比   | 中等                                      | 较高                                                   | 极高（最优）                         | 极高（架构优势）                               |
| 灵活性   | 高（软件修改）                            | 极高（硬件重连）                                       | 极低（无法修改）                     | 作为架构，可灵活部署于FPGA或ASIC               |
| 开发周期 | 短                                        | 中等                                                   | 很长（数月至数年）                   | 取决于部署平台                                 |
| 单位成本 | 低                                        | 中等                                                   | 极高（流片费用昂贵）                 | 取决于部署平台                                 |
| 典型应用 | 音频处理、通信基带、电机控制              | 通信基站原型、航天电子、算法验证                       | 比特币矿机、手机SoC、TPU等AI加速芯片 | 矩阵乘法、卷积神经网络（如TPU/NPU）、信号滤波  |

| 并行       | 数据并行                                         | 模型并行                                       |
| :--------- | :----------------------------------------------- | :--------------------------------------------- |
| 核心思想   | 将数据切分到多个设备，每个设备拥有完整的模型副本 | 将模型切分到多个设备，每个设备负责模型的一部分 |
| 切分对象   | 切分 Batch（批次数据）                           | 切分 模型层/参数                               |
| 拥有成分   | 完整的模型 + 一部分数据                          | 模型的一部分 + 完整的数据（或部分数据）        |
| 通信模式   | 梯度同步（All-Reduce）                           | 层间传递激活值和梯度（点对点通信）             |
| 通信量     | 与模型参数规模成正比（较大）                     | 与数据大小和模型层数有关（通常较小）           |
| 适合场景   | 模型能放入单卡显存，数据量大                     | 单卡放不下整个模型（超大模型）                 |
| 扩展性     | 强（增加设备可加速训练）                         | 有限（模型切分后并行度受模型结构限制）         |
| 负载均衡   | 容易实现负载均衡                                 | 不同层计算量不同，容易出现瓶颈                 |
| 实现复杂度 | 简单（框架原生支持）                             | 复杂（需要手动设计切分策略）                   |
| 典型框架   | PyTorch DDP、TensorFlow MirroredStrategy         | PyTorch PP、Mesh-TensorFlow、Megatron-LM       |



### 优化算法

优化问题：$\min J(\mathbf{x})\quad s.t.\,\mathbf{x}\in C$

凸函数优化：代价函数$f$是凸的，且限制集合$C$是凸的。严格的凸优化问题有唯一的全局最小

梯度下降：最简单的迭代求解算法

$\mathbf{x}_t=\mathbf{x}_{t-1}-\eta\nabla J(\mathbf{x}_{t-1}),\quad J(\mathbf{x}_{t-1})=\frac{1}{n}\sum_\limits{i=0}^{n}\ell_i(\mathbf{x})$

[随机梯度下降](计算n个样本的导数代价太高)：随机选择单个样本的损失$\ell_{t_i}$来近似$J(\mathbf{x})$，总体期望是无偏估计

$\mathbf{x}_t=\mathbf{x}_{t-1}-\eta\nabla\ell_{t_i}(\mathbf{x}_{t-1}),\quad \mathbb{E}[\nabla\ell_{t_i}(\mathbf{x})]=\nabla J(\mathbf{x})$

[小批量随机梯度下降](计算单个样本的梯度难以完全利用硬件资源)：采样一个随机子集$I_t$的损失来近似$J(\mathbf{x})$，同样是无偏估计，但降低了方差

$\mathbf{x}_t=\mathbf{x}_{t-1}-\frac{\eta}{|I_t|}\sum_\limits{i\in I_t}\nabla\ell_{i}(\mathbf{x}_{t-1}),\quad \mathbb{E}[\frac{1}{|I_t|}\sum_\limits{i\in I_t}\nabla\ell_{i}(\mathbf{x})]=\nabla J(\mathbf{x})$

#### 冲量法

使用平滑过的梯度对权重更新：$\mathbf{v}_t=\mathbf{g}_t+\beta\mathbf{g}_{t-1}+\beta^2\mathbf{g}_{t-2}+\cdots$

$\mathbf{g}_t=\frac{1}{b}\sum_\limits{i\in I_t}\nabla\ell_i(\mathbf{x}_{t-1})$

$\mathbf{v}_t=\beta\mathbf{v}_{t-1}+\mathbf{g}_t,\quad\mathbf{w}_t=\mathbf{w}_{t-1}-\eta\mathbf{v}_t$

#### [Adam](Adaptive Moment Estimation)

1. 梯度：$\mathbf{g}=\nabla L(w)$
2. 一阶矩： $\mathbf{m}=\beta_1\cdot\mathbf{m}+(1-\beta_1)\mathbf{g}$
3. 二阶矩: $\mathbf{v}=\beta_2\cdot\mathbf{v}+(1-\beta_2)\mathbf{g}^2$
4. 偏差修正：$\hat{\mathbf{m}}=\dfrac{\mathbf{m}}{1-\beta_1^t}\quad \hat{\mathbf{v}}=\dfrac{\mathbf{v}}{1-\beta_2^t}$
5. 更新参数: $\mathbf{w}=\mathbf{w}-\eta \cdot\dfrac{\hat{\mathbf{m}}}{\sqrt{\hat{\mathbf{v}}}+\epsilon}$

> 衰减率: $\beta_1=0.9, \beta_2=0.999$



## 卷积神经网络

### 卷积层

4-D张量重新索引：$h_{i,j}=\sum_\limits{k,l}w_{(i,j),(k,l)}x_{k,l}
\xlongequal{\Large{v_{(i,j),(a,b)}=w_{(i,j),(i+a,j+b)}}}
\sum_\limits{a,b}v_{(i,j),(a,b)}x_{i+a,j+b}$

平移不变性：$h_{i,j}=\sum_\limits{a,b}v_{(i,j),(a,b)}x_{i+a,j+b}
\xlongequal{\Large{v_{(i,j),(a,b)}
=v_{a,b}}}\sum_\limits{a,b}v_{a,b}x_{i+a,j+b}$【二维交叉相关】

局部性：$h_{i,j}=\sum_\limits{a,b=-\delta}^{\delta}v_{a,b}x_{i+a,j+b}$

二维卷积：$y_{i,j}=\sum_\limits{a,b}w_{-a,-b}x_{i+a,j+b}$

卷积公式：$\large{Y^{(n_h-k_h+1)\times(n_w-k_w+1)}=X^{n_h\times n_w}*W^{k_h\times k_w}}$

对全连接层使用平移不变性、局部性得到卷积层，卷积层将输入与核矩阵进行交叉相关，加上偏移后得到输出

1x1卷积层不识别空间模式，只是融合通道，相当于输入形状为$n_hn_w\times c_i$，权重为$c_o\times c_i$的全连接层

#### 填充

在输入周围添加额外的行列$p_h,p_w$，控制输出形状的减少量

输出形状为：$n-k+2p+1$

不改变高宽：$2p=k-1$

#### 步幅

行列的滑动步长$s_h,s_w$，成倍减少输出形状和计算量

输出形状为：$\lfloor(n-k+2p)/s+1\rfloor$

#### 多输入输出通道

$\large{Y^{(c_i\times n_h\times n_w)}=X^{(c_i\times n_h\times n_w)}*W^{(c_0\times m_h\times m_w)}+B^{(c_o\times c_i)}}$

计算复杂度：$O(c_ic_ok_hk_wm_hm_w)$

#### 池化层

池化层返回滑动窗口中的最大值或平均值，缓解卷积层的[位置敏感性](对局部位敏感（空间信息保留），特征图保留了像素的相对空间布局；对"绝对位置"不敏感（平移不变性）)



### 经典神经网络架构

| 网络          | 年份 | 贡献           | 介绍                                                         |
| :------------ | :--- | :------------- | :----------------------------------------------------------- |
| **LeNet**     | 1998 | 早期的神经网络 | 先使用卷积层学习图片空间信息，再使用全连接层转换到类别空间   |
| **AlexNet**   | 2012 | 开启深度学习   | 引入了dropout、ReLU、Maxpool，赢得ImageNet竞赛               |
| **VGG**       | 2014 | 小卷积核堆叠   | 使用可重复的卷积快来构建深度卷积神经网络，不同的卷积块个数和超参数可以得到不同复杂度的变种 |
| **NiN**       | 2014 | 1×1卷积        | 使用全局平均池化层来代替VGG和AlexNet中的全连接层，减少参数不容易过拟合，NiN块使用卷积层后跟2个1x1的卷积层，对每个像素增加了非线性 |
| **GoogLeNet** | 2014 | Inception模块  | 拥有4条不用超参数的卷积层和池化层的路来抽取不同的信息，优点是模型参数小，计算复杂度低 |
| **ResNet**    | 2015 | 残差连接       | 残差块可以训练很深的网络，对随后的深层神经网络设计产生了深远影响 |

#### LeNet & AlexNet

| LeNet（Conv+Pool+Dense\|2+2+2） | AlexNet（Conv+Pool+Dense\|5+3+2） |
| ------------------------------- | --------------------------------- |
| `image(24x24)`                  | `image(3x224x224)`                |
| $\fbox{5x5 Conv(6), pad 2}$     | $\fbox{11x11 Conv(96), stride 4}$ |
| $\fbox{2x2 AvgPool, stride 2}$  | $\fbox{3x3 MaxPool, stride 2}$    |
| $\fbox{5x5 Conv(16)}$           | $\fbox{5x5 Conv(256), pad 2}$     |
| $\fbox{2x2 AvgPool, stride 2}$  | $\fbox{3x3 Maxpool, stride 2}$    |
|                                 | $\fbox{3x3 Conv(384), pad 1}$     |
|                                 | $\fbox{3x3 Conv(384), pad 1}$     |
|                                 | $\fbox{3x3 Conv(384), pad 1}$     |
|                                 | $\fbox{3x3 MaxPool, stride 2}$    |
| $\fbox{Dense(120)}$             | $\fbox{Dense(4096)}$              |
| $\fbox{Dense(84)}$              | $\fbox{Dense(4096)}$              |
| $\fbox{Dense(10)}$              | $\fbox{Dense(1000)}$              |

|          | AlexNet参数 | LeNet参数 | AlexNet FLOP | LeNet FLOP |
| -------- | ----------- | --------- | ------------ | ---------- |
| Conv1    | 35K         | 150       | 101M         | 1.2M       |
| Conv2    | 614K        | 2.4K      | 415M         | 2.4M       |
| Conv3-5  | 3M          |           | 445M         |            |
| Dense1   | 26M         | 0.48M     | 26M          | 0.48M      |
| Dense1   | 16M         | 0.1M      | 16M          | 0.1M       |
| Total    | 46M         | 0.6M      | 1G           | 4M         |
| Increase | 77x         | 1x        | 250x         | 1x         |

#### VGG

VGG块: $\fbox{3x3 Conv, pad 1}\dots_{(\times N)}\rightarrow\fbox{2x2 MaxPool, stride 2}$

VGG: $\fbox{VGG block}\dots_{(\times N)}\rightarrow\fbox{Dense(4096)}\rightarrow\fbox{Dense(4096)}\rightarrow\fbox{Dense(1000)}$

#### NiN

NiN块: ${\fbox{Conv}\rightarrow\fbox{1x1 Conv}\rightarrow\fbox{1x1 Conv}}$

NiN: $\fbox{NiN block}\rightarrow\fbox{3x3 MaxPool, stride 2}\dots_{(\times N)}\rightarrow\fbox{NiN block}\rightarrow\fbox{Gobal AvgPool}$

#### GoogLeNet

Inception块：$\begin{array}{c}
\quad\quad\quad---&---\rightarrow\boxed{\text{Concatenation}}\leftarrow---&----\quad\quad\quad\quad\quad\\
|&\nearrow\quad\nwarrow&|\\
|&\boxed{\text{3x3 Conv, pad 1}}\quad\boxed{\text{5x5 Conv, pad 2}}&\boxed{\text{1x1 Conv}}\\
\boxed{\text{1x1 Conv}}&\uparrow\quad\quad\quad\uparrow&\uparrow\\
\uparrow&\boxed{\text{1x1 Conv}}\quad\boxed{\text{1x1 Conv}}&\boxed{\text{3x3 Maxpool, pad 1}}\\
|&\nwarrow\quad\nearrow&\uparrow\\
\quad\quad\quad---&------\boxed{\text{Input}}------&----\quad\quad\quad\quad\quad\\
\end{array}$



GoogLeNet(`5 stages, 9 inception blocks`)：$\underbrace{\fbox{7x7 Conv}\rightarrow\fbox{3x3 MaxPool}}_{\text{Stage1}}\rightarrow
\underbrace{\fbox{1x1 Conv}\rightarrow\fbox{3x3 Conv}\rightarrow\fbox{3x3 MaxPool}}_{\text{Stage2}}\rightarrow\\
\underbrace{\fbox{Inception}_{\times2}\rightarrow\fbox{3x3 MaxPool}}_{\text{Stage3}}\rightarrow
\underbrace{\fbox{Inception}_{\times5}\rightarrow\fbox{3x3 MaxPool}}_{\text{Stage4}}\rightarrow
\underbrace{\fbox{Inception}_{\times2}\rightarrow\fbox{3x3 MaxPool}}_{\text{Stage5}}\rightarrow\fbox{FC}$

#### [ResNet](用更复杂的模型增加神经网络的深度不总是正反馈的)

ResNet块：$\begin{array}{c}
\uparrow\\
\fbox{ReLU}\\
\uparrow\\
\bigcirc\!\!\!\!\!+&\leftarrow-\quad\quad\\
\uparrow&|\\
\fbox{BN}&|\\
\uparrow&|\\
\fbox{3x3 Conv}&|\\
\uparrow&|\\
\fbox{ReLU}&\text{1x1 Conv}\\
\uparrow&\uparrow\\
\fbox{BN}&|\\
\uparrow&|\\
\fbox{3x3 Conv}&|\\
\uparrow&|\\
\fbox{Input}&--\quad\quad
\end{array}$



ResNet：$\fbox{7x7 Conv}\rightarrow\fbox{BN}\rightarrow\fbox{3x3 MaxPool}\rightarrow\fbox{ResNet block}\dots_{(\times N)}\rightarrow\fbox{Gobal AvgPool}$





## 计算机视觉

|                    | 数据增广 (Data Augmentation)     | 微调 (Fine-tuning)                     | 数据迁移/领域自适应                |
| :----------------- | -------------------------------- | :------------------------------------- | :--------------------------------- |
| 核心目标           | 增加数据的多样性                 | 复用模型的知识                         | 对齐数据的分布                     |
| 操作对象           | 原始数据本身（图片翻转、裁剪等） | 模型的权重参数                         | 输入数据的特征空间                 |
| 是否需要预训练模型 | 不需要                           | 必须                                   | 非必需                             |
| 关键操作           | 对同一张图做旋转、变色等物理变换 | 加载预训练权重，在新数据上继续反向传播 | 利用对抗训练或统计方法拉近特征距离 |

### 目标检测

#### [锚框](直接回归出框的位置盲猜坐标，很难适应不同形状的物体)

1. 生成多个锚框
    [引入独立的参数](宽和高(w,h)属性是耦合的，很难系统性地遍历所有组合，尺度s^2表示线性大小)：缩放比s、宽高比r：$\begin{cases}
    \bar{w}·\bar{h}=s^2\text{(约束大小)}\\
    w/h=r\text{(约束形状)}
    \end{cases}$
    [生成(m+n-1)个锚框](减少计算量同时保持了足够的多样性)：$(s_1,r_1),\dots,(s_1,r_m),(s_2,r_1),\dots,(s_n,r_1)$
    [矩形修正](使锚框在像素空间中保持正确的物理形状)：$\bar{r}=r\frac{H}{W}$
    $\begin{cases}\bar{w}=s·\sqrt{\bar{r}},\bar{h}=s/\sqrt{\bar{r}}\\
    w=\bar{w}·W,h=\bar{h}·H\end{cases}$

2. 在训练数据中标注锚框

  将真实边界框分配给锚框
  先把 交并比(IoU)$\ge$θ 的锚框分配给对应的真实框，再用贪心策略确保每个真实框匹配剩余最优锚框
  杰卡德系数(Jaccard)：$J(\mathcal{A},\mathcal{B})=\dfrac{|\mathcal{A}\cap\mathcal{B}|}{|\mathcal{A}\cup\mathcal{B}|}$

3. 标记类别和偏移量

  标记类别：创建类别标签和掩码（匹配真实框的锚框索引），填充已匹配锚框的类别和坐标。通过计算偏移量乘以掩码，掩码变量中的零将在计算目标函数之前过滤掉负类偏移量。

  偏移量标记为：$(\dfrac{\dfrac{x_b-x_a}{w_a}-\mu_x}{\sigma_x},\dfrac{\dfrac{y_b-y_a}{h_a}-\mu_y}{\sigma_y},\dfrac{log\dfrac{w_b}{w_a}-\mu_w}{\sigma_w},\dfrac{log\dfrac{h_b}{h_a}-\mu_h}{\sigma_h})$
  默认值为：$\mu_x=\mu_y=\mu_w=\mu_h=0,\sigma_x=\sigma_w=0.1,\sigma_w=\sigma_h=0.2$

4. 使用非极大值抑制（NMS），重复直到所有预测边界框被选中或被去掉
  - 确定类别：对每个锚框，从真实类别（去掉背景类）中找出最高概率
  - 调整锚框：用偏移量调整锚框位置，得到预测边界框
  - NMS 筛选：用 NMS 去除重复框，得到保留下来的框索引，被删除的框类别设为-1，反转其置信度
    只保留与最高分框不重叠或重叠很少的预测框，代表不同的目标，去掉所有和它交并比 IoU>θ 的预测框

#### R-CNN

使用启发式搜索算法来选择锚框

使用预训练模型来对每个锚框抽取特征

训练一个SVM来对类别分类

训练一个线性回归模型来预测边缘框偏移

##### Fast R-CNN

使用CNN对图片抽取特性

使用RoI（兴趣区域）池化层生成固定长度特征
给定一个锚框，均匀分割成n×m块，输出每块中的最大值

##### Faster R-CNN

使用一个区域提议网络来替代启发式搜索来获得更好的锚框

##### Mask R-CNN

如果有像素级别的标号，使用FCN来利用这些信息

R-CNN是最早、最有名的一类基于锚框和CNN的目标检测算法，Faster R-CNN和Mask R-CNN是在要求高精度场景下的常用算法

#### SSD(Single Shot MultiBox Detector)

SSD通过单神经网络来检测模型，以每个像素为中心产生多个锚框，在多个段的输出上进行多尺度的检测

1. 先用基础网络来抽取特征，然后叠加多个下采样卷积层
2. 在每段都生成锚框，底部段来拟合小物体，顶部段来拟合大物体
3. 对每个锚框预测类别和边缘框

[平滑L1范数损失](它在零点附近使用平方函数从而更加平滑，当σ非常大时，这种损失类似于范数损失；当σ较小时，损失函数较平滑)：$\ell(x)=\begin{cases}
(σx)^2/2\quad\text{if}|x|<1/σ^2\\
|x|-0.5/σ^2,\quad\text{other}
\end{cases}$

[焦点损失](增大γ可以有效地减少正类预测概率较大时的相对损失，因此训练可以更集中在那些错误分类的困难示例上)：$\ell=-α(1-p_j)^γlogp_j$

#### YOLO(You Only Look Once)

优化SSD中锚框大量重叠

YOLO将图片均匀分成s×s个锚框

每个锚框预测B个边缘框



### 语义分割

#### [转置卷积](对Y=W*X的向量版本Y'=WX'，转置卷积中权重矩阵W被转置了)

转置卷积是一种变化了输入与核的卷积，来达到上采样（增大输入高宽）目的，不等同于反卷积，只是形状相同

转置卷积公式：$Y[i:i+h,j:j+w]+=X[i,j]·K$

当填充为p，步幅为s时：

1. 在行和列之间插入$s-1$行或列
2. 在输入填充$k-p-1$
3. 将核矩阵180°翻转
4. 输入与翻转核矩阵做卷积

输出形状：$n'=(n-1)·s+k-2p$

如果期望高宽成倍增加，则$k=2p+s$

#### FCN

FCN用转置卷积层来替换CNN最后的全连接层，实现每个像素的预测

##### 双线性插值核

用于将低分辨率特征图上采样回原始分辨率，同时保持图像的平滑性，双线性插值产生平滑的过渡，避免上采样后出现锯齿或方块效应

所有操作都是可微分的，训练时可以继续优化这个核

转置卷积本质上就是"带学习的插值"，用双线性核初始化提供了良好的起点

1. 计算归一化因子factor
2. 计算核的中心坐标center
3. 距离 = |坐标 - center|
   归一化距离 = 距离 / factor
   权重 = 1 - 归一化距离

### 样式迁移

#### Gram矩阵

在风格迁移中，内容是特征图的空间结构，而风格是特征图的统计特性

Gram矩阵的元素是不同特征图之间的内积，用来衡量特征通道之间的相关性

Gram 矩阵通过展平丢弃了所有空间位置信息，只保留了通道间的相关性。这种相关性对纹理、颜色、重复图案等风格特征非常敏感，但对物体的具体位置不敏感

归一化后，Gram 矩阵的值不随通道数和特征图尺寸变化，风格损失的权重可以跨图片复用

对于特征图 $F\in\mathbb{R}^{C\times H\times W}$，先将其重塑为 $F\in\mathbb{R}^{C\times(HW)}$，则Gram矩阵为：$G=F·F^T$

- $G$ 的大小是 $C\times C$
- $G_{ij}$是第i个通道与第j个通道的内积
- $G$是对称矩阵（$G_{ij}=G_{ji}$）

> [为什么用gram矩阵不用协方差矩阵](协方差矩阵保留了内部的变化信息，但损失了整体的信息（如亮度、强度)

#### 全变分损失（total variation loss）

惩罚相邻像素之间的剧烈变化，从而鼓励生成空间平滑的图像，减少噪点和棋盘效应

全变分损失衡量的是图像的总变化量即相邻像素之间差异的总和

$\sum_\limits{i,j}|x_{i,j}-x_{i+1,j}|+|x_{i,j}-x_{i,j+1}|$

| 图像类型           | TV Loss 值 | 特点             |
| :----------------- | :--------- | :--------------- |
| 完全平滑（如纯色） | 0          | 相邻像素完全相同 |
| 自然图像           | 中等       | 有边缘但不锐利   |
| 噪声图像           | 高         | 相邻像素差异大   |
| 棋盘效应图像       | 高         | 像素值剧烈振荡   |

> [关于模型选择](VGG的线性堆叠结构使得分析和提取中间层特征非常方便)
>
> [使用ImageNet预训练参数（标准做法）](结果：最稳定、效果最好。生成图像能在保留内容结构的同时，成功迁移风格纹理
> 原因：网络学到了从低级到高级的丰富特征，不同层自然地区分了内容和风格信息，这是风格迁移算法设计的基础)
>
> [使用随机初始化的参数（未经训练）](结果：风格迁移失败。优化过程不会生成有意义的图像，通常只会得到一张布满彩色噪点的图片
> 原因：随机特征空间不具备层次化的语义信息。内容损失会迫使合成图像在随机噪声上接近内容图，风格损失则会去匹配随机噪声的“风格”，优化过程变得毫无意义)
>
> [使用不同任务预训练的参数（如人脸识别模型）](结果：能迁移，但效果跑偏。生成图像可能过分强调人脸的轮廓或姿态，而忽略了应有的纹理和颜色风格
> 原因：特征空间被"扭曲"了，它擅长区分人脸，但对通用纹理的表示能力较弱)
>
> [使用不同架构的预训练模型（如ResNet）](结果：风格迁移仍然可行，但图像的视觉效果会有差异。ResNet因为有残差连接，提取的特征可能更侧重物体形状，导致内容保留更好但风格迁移"力度"稍弱)



## 循环神经网络

### 序列模型

时序模型中，数据跟在此之前的数据相关

自回归模型：使用自身过去的数据预测未来 $p(x_t|x_1,\dots,x_{t-1})=p(x_t|f(x_1,\dots,x_{t-1}))$

马尔科夫模型：假设当前数据只跟 $\tau$ 个过去数据相关，从而简化模型

潜变量模型：使用潜变量来概括历史信息 $h_t=f(x_1,\dots,x_{t-1})$

### 语言模型

给定文本序列$x_1,\dots,x_T$，语言模型估计文本序列的联合概率 $p(x_1,\dots,x_T)$

当序列很长，文本量不够大，$n(x_1,\dots,x_T)\le1$，使用统计方法时常采用n元语法

### RNN模型

循环神经网络的输出取决于当下输入和前一时间的隐变量，通常使用困惑度衡量语言模型的好坏

更新隐藏状态：$\mathbf{H}_t=\phi(\underbrace{\mathbf{W}_h\mathbf{H}_{t-1}}_\text{去掉变为MLP}+\mathbf{W}_i\mathbf{X}_{t-1}+\mathbf{b}_h)$

输出：$\mathbf{Y}_t=\mathbf{H}_t\mathbf{W}_{o}+\mathbf{b}_o$

困惑度(perplexity)：$\exp(\pi)=\frac{1}{n}\sum_{i=1}^{n}-l\log p(x_t|x_{t-1},\dots)\in[1,+\infin)$

梯度裁剪：$\mathbf{g}\leftarrow\min(1,\frac{\theta}{||\mathbf{g}||})\mathbf{g}$

### [门控循环单元](每个观察值不是同等重要)(GRU)

[重置门](遗忘机制)(reset gate)：$\mathbf{R}_t=\sigma(\mathbf{X}_t\mathbf{W}_{xr}+\mathbf{H}_{t-1}\mathbf{W}_{hr}+\mathbf{b}_r)$

[更新门](关注机制)(update gate)：$\mathbf{Z}_t=\sigma(\mathbf{X}_t\mathbf{W}_{xz}+\mathbf{H}_{t-1}\mathbf{W}_{hz}+\mathbf{b}_z)$

候选隐状态(candidate hidden state)：$\tilde{\mathbf{H}}_t=\tanh(\mathbf{X}_t\mathbf{W}_{xh}+(\mathbf{R}_{t}\odot\mathbf{H}_{t-1})\mathbf{W}_{hh}+\mathbf{b}_h)$

隐状态(hidden state)：$\mathbf{H}_t=\mathbf{Z}_t\odot\mathbf{H}_{t-1}+(1-\mathbf{Z}_t)\odot\tilde{\mathbf{H}}_t$

输出：$\mathbf{Y}_t=\mathbf{H}_t\mathbf{W}_{ho}+\mathbf{b}_o$

### 长短期记忆网络(LSTM)

[忘记门](选择数据遗忘比例)(forget gate)：$\mathbf{F}_t=\sigma(\mathbf{X}_t\mathbf{W}_{xf}+\mathbf{H}_{t-1}\mathbf{W}_{hf}+\mathbf{b}_f)$

[输入门](是否忽略输入数据)(input gate)：$\mathbf{I}_t=\sigma(\mathbf{X}_t\mathbf{W}_{xi}+\mathbf{H}_{t-1}\mathbf{W}_{hi}+\mathbf{b}_i)$

[输出门](是否使用隐状态)(output gate)：$\mathbf{O}_t=\sigma(\mathbf{X}_t\mathbf{W}_{xo}+\mathbf{H}_{t-1}\mathbf{W}_{ho}+\mathbf{b}_o)$

候选记忆单元(candidate memory)：$\tilde{\mathbf{C}}_t=\tanh(\mathbf{X}_t\mathbf{W}_{xc}+\mathbf{H}_{t-1}\mathbf{W}_{hc}+\mathbf{b}_c)$

记忆单元(memory)：$\mathbf{C}_t=\mathbf{F}_t\odot\mathbf{C}_{t-1}+\mathbf{I}_t\odot\tilde{\mathbf{C}}_t$

隐状态(hidden state)：$\mathbf{H}_t=\mathbf{O}_t\odot\tanh(\mathbf{C}_{t})$

输出：$\mathbf{Y}_t=\mathbf{H}_t\mathbf{W}_{hh}+\mathbf{b}_h$

### deep-RNN

深度循环神经网络使用多个隐藏层来获得更多的非线性

$\mathbf{H}_t^{(l)}=\phi_l(\mathbf{H}_t^{(l-1)}\mathbf{W}_{xh}^{(l)}+\mathbf{H}_{t-1}^{(l)}\mathbf{W}_{hh}^{(l)}+\mathbf{b}_h^{(l)})$

$\mathbf{O}_t=\mathbf{H}_t^{(L)}\mathbf{W}_{ho}+\mathbf{b}_o$

### bi-RNN

双向循环神经网络通过反向更新的隐藏层来利用方向时间信息

通常用来对序列抽取特征、填空，而不是预测未来

$\overrightarrow{\mathbf{H}}_t=\phi^{(f)}(\mathbf{X}_t\mathbf{W}_{xh}^{(f)}+\overrightarrow{\mathbf{H}}_{t-1}\mathbf{W}_{hh}^{(f)}+\mathbf{b}_h^{(f)})$

$\overleftarrow{\mathbf{H}}_t=\phi^{(b)}(\mathbf{X}_t\mathbf{W}_{xh}^{(b)}+\overleftarrow{\mathbf{H}}_{t-1}\mathbf{W}_{hh}^{(b)}+\mathbf{b}_h^{(b)})$

$\mathbf{H}_t=[\overrightarrow{\mathbf{H}}_t,\overleftarrow{\mathbf{H}}_t]$

$\mathbf{O}_t=\mathbf{H}_t\mathbf{W}_{ho}+\mathbf{b}_o$

### Seq2seq

使用编码器—解码器架构的模型，编码器负责表示输入，解码器负责输出，Seq2seq通过隐状态在编码器和解码器中传递信息

编码器是一个RNN（可以是双向），读取输入句子，解码器使用另外一个RNN来输出

编码器是没有输出的RNN，编码器最后时间步的隐状态用作解码器的初始隐状态

训练时解码器使用真实的目标序列作为解码器输入，而不是使用模型自己的预测

[BLEU](Bilingual evaluation understudy)衡量生成序列的好坏：$\exp\{\min(0,1-\dfrac{\text{len}_{label}}{\text{len}_{pred}})\}\prod_\limits{n=1}^{k}p_n^{1/2^n}$，$p_n$是预测中所有n-gram的精度

#### [束搜索](贪心局部最优策略并不一定是全局最优)

束搜索保存最好的k个候选，每次在新加的kn个选项中选出最好的k个候选

时间复杂度$O(knT)$，最终分数为$\dfrac{1}{L^α}\sum_\limits{t'=1}^{L}\log p(y_t'|y_1,\dots,y_{t'})$，通常α取0.75

## 注意力机制

注意力机制通过query（随意线索）和key（不随意线索）有偏向性的选择某些输入

注意力分数是query和key的相似度，注意力权重是注意力分数的softmax结果

注意力机制可以根据解码器RNN的输出来匹配到合适的编码器RNN的输出来更有效的传递信息

$f(x)=\sum_\limits{i}α(x,x_i)y_i,\,α(x,x_i)$是注意力权重

平均池化是最简单的非参注意力池化层：$f(x)=\frac{1}{n}\sum_\limits{i}y_i$

Nadaraya-Watson核回归

- 使用高斯核 $K(u)=\frac{1}{\sqrt{2\pi}}e^{-\frac{u^2}{2}}$

- $f(x)=\sum_\limits{i=1}^n\dfrac{K(x-x_i)}{\sum_{j=1}^{n}K(x-x_j)}y_i
  =\sum_\limits{i=1}^{n}\dfrac{e^{-\frac{1}{2}(x-x_i)^2}}{\sum_{j=1}^{n}e^{-\frac{1}{2}(x-x_j)^2}}y_i
  =\sum_\limits{i=1}^{n}\text{softmax}(-\frac{1}{2}(x-x_i)^2)y_i$

- 参数化的注意力机制 $f(x)=\sum_\limits{i=1}^{n}\text{softmax}(-\frac{1}{2}((x-x_i)w)^2)y_i$

注意力分数计算

- 加性注意力(Additive Attention): $a(\mathbf{q},\mathbf{k})=\mathbf{v}^T\tanh(\mathbf{W}_k\mathbf{k}+\mathbf{W}_q\mathbf{q})$
  等价于将key和value合并起来到一个单输出单隐藏层MLP

- 缩放点积注意力(Scaled Dot-Product Attention): $a(\mathbf{q},\mathbf{k})=\langle \mathbf{q},\mathbf{k}\rangle/\sqrt{d}$

|            | CNN            | RNN       | self-attention |
| ---------- | -------------- | --------- | -------------- |
| 计算复杂度 | $O(knd^2)$     | $O(nd^2)$ | $O(n^2d)$      |
| 并行度     | $O(n)$         | $O(1)$    | $O(n)$         |
| 最长路径   | $O(\log_k(n))$ | $O(n)$    | $O(1)$         |

### 自注意力

自注意力池化层Query, Key, Value都来自同一个输入序列

自注意力没有记录位置信息，需要将位置编码整合输入

位置编码矩阵 $p_{i,2j}=\sin(\dfrac{i}{10000^{2j/d}}),\;p_{i,2j+1}=\cos(\dfrac{i}{10000^{2j/d}})$

### Transformer

Transformer是纯使用注意力实现的编码器—解码器架构

编码器和解码器都有n个Transformer块

编码器使用多头注意力(Multi-head attention)、基于位置的前馈网络(FFN)、残差连接(Residual Connection)、层归一化(Layer Norm)，解码器在此基础上增加了带有掩码的多头注意力

多头注意力：使用h个独立的注意力池化，希望对同一query, key, value抽取不同的信息，最终合并各注意力头，通过全连接得到最终输出

基于位置的前馈网络：将输入形状由(b,n,d)变为(bn,d)，等价于1个隐藏层的MLP

层归一化：对每个样本进行归一化

信息传递：解码器多头注意力的key, value来自编码器的输出，query来自解码器掩码的多头注意力的输出经残差连接和层归一化后的输出

### [BERT](Bidirectional Encoder Representations from Transformers)

[NLP迁移学习](word2vec忽略了时序信息，语言模型只看了一个方向)使用预训练好的模型来抽取词句的信息。BERT是基于微调的NLP模型，只有编码器版本的Transformer

|       | blocks | hidden size | heads | parameters |
| ----- | ------ | ----------- | ----- | ---------- |
| Base  | 12     | 768         | 12    | 110M       |
| Large | 24     | 1024        | 16    | 340M       |

对输入的修改

- 每个样本是一个句子对
- 加入额外的片段嵌入
- 位置编码可学习

带掩码的语言模型：每次随机选中一些词元（15%）

- 80%概率将选中的词元变成<mask>
- 10%概率替换成一个随机词元
- 10%概率保持原有词元

下一句子预测：将<cls>句子对放到一个全连接层来预测

- 50%概率选择相邻句子对
- 50%概率选择随机句子对

#### 微调BERT

BERT对每一个词元返回抽取了上下文信息的特征向量，使用BERT微调只需增加输出层，根据不同的任务使用不同的BERT特征

- 句子分类：将<cls>对应的向量输入到全连接层分类
- 命名实体识别：将非特殊词元放进全连接层分类
- 问题回答：对片段中的每个词预测是否为回答的开头、结束