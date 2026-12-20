"use strict";
const lessons = {
  flow:["Flow Matching","流匹配","学习速度场，观察高斯噪声如何沿连续路径变成目标分布。",
    "xₜ = (1 − t)z + t x₁  ·  L = E ‖vθ(xₜ,t) − (x₁ − z)‖²",
    "从标准高斯采样 z，独立抽取数据 x₁。固定一对端点，对路径求导得到 x₁ − z。许多路径会经过相邻位置，平方损失下最优速度是给定位置和时刻的条件均值。对这个场做数值积分，单个粒子的轨迹可以弯曲。",
    "先把采样步数降到 6，再切换 Euler 和 Heun。Euler 使用起点的斜率，Heun 还会在预测终点求一次斜率取平均。固定权重和种子，再比较耗时与轨迹。",
    "若 xₜ = (1 − t)z + t x₁，固定这两个端点时的目标速度是什么？",["xₜ − z","x₁ − z","x₁ + z"],1,"genlab/engine.py · ode_step / train"],
  vae:["VAE","变分自编码器","把数字编码为二维坐标，再从潜空间解码和插值。",
    "z = μ + exp(½ log σ²) ⊙ ε  ·  L = BCE + β KL(q ‖ N(0,I))",
    "编码器预测每一维的均值与对数方差。将随机性放进独立的 ε 后，重建误差能沿 z 反向传播。对角高斯的 KL 等于 ½ Σ(μ² + σ² − log σ² − 1)。",
    "固定种子比较 β 为 0 和 1 的结果。观察重建误差与潜变量分布，再点选两个坐标查看中间数字。",
    "重参数化中独立采样的变量是哪一个？",["μ","σ","ε"],2,"genlab/models.py · VAE.forward"],
  gan:["GAN","生成对抗网络","在同一坐标系里追踪真实数据和生成器样本。",
    "Lᴅ = E softplus(−D(x)) + E softplus(D(G(z)))",
    "判别器输出 logit，真实样本应为正，生成样本应为负。生成器使用非饱和目标 E softplus(−D(G(z)))。更新判别器时要切断到生成器的梯度。",
    "选择八峰环形，分别调整两个网络的学习率。若生成点只占据少数峰，可能发生了模式坍塌。结合散点判断，不能单看 Loss。",
    "训练判别器时为何要对假样本 detach？",["阻断到生成器的梯度","减少数据维度","改变噪声分布"],0,"genlab/engine.py · train / GAN"],
  ddpm:["Diffusion","去噪扩散模型","拖动时间步查看加噪过程，训练 U-Net 从随机噪声生成数字。",
    "xₜ = √ᾱₜ x₀ + √(1 − ᾱₜ) ε  ·  L = E ‖ε − εθ(xₜ,t)‖²",
    "每一步保留 αₜ 的信号方差。高斯独立相加，经过多步后保留的比例为 ᾱₜ = ∏αᵢ。由网络估计 ε 可以反推 x₀，再用后验均值和方差采样前一步。",
    "比较两种日程在同一时间点保留的结构。上传图片仅在浏览器里演示正向加噪。训练后显示的是从新噪声采样的数字，不能还原任意照片。",
    "当 ᾱₜ 接近 0，xₜ 主要由什么组成？",["原始信号","标准高斯噪声","分类标签"],1,"genlab/engine.py · schedule / sample"],
  realnvp:["Normalizing Flow","归一化流","逐层查看可逆仿射耦合，检查密度与逆变换误差。",
    "y₂ = x₂ exp(s(x₁)) + b(x₁)  ·  log |det J| = s(x₁)",
    "第一维保持不变，Jacobian 是三角矩阵，行列式为对角线乘积。逆变换只需减去平移再除以尺度。训练从数据逆映射到高斯，最大化 log p(z) 加逆变换的对数行列式。",
    "沿时间轴从高斯向前逐层播放，再反向查看。检查数值往返误差，比较棋盘格与双月。",
    "固定第一维时，怎样从 y₂ 恢复 x₂？",["y₂ + b","y₂ exp(s)","(y₂ − b) exp(−s)"],2,"genlab/models.py · RealNVP.forward"],
  ar:["Autoregressive","自回归生成","用小型字符 Transformer 训练并逐字采样，查看下一字符的概率。",
    "p(x) = ∏ p(xᵢ | x₍₁:ᵢ₋₁₎)  ·  pᵢ = softmax(logits / T)ᵢ",
    "把联合概率按链式法则分解。因果掩码阻止模型看到未来字符。交叉熵训练下一字符预测，采样时先调温，再取 Top-P 与 Top-K 的交集并重新归一化。",
    "完成预训练后，固定提示词和种子，分别使用 0.3 与 1.2 的温度。小语料适合观察记忆和分布变化，无法提供通用问答。",
    "温度降低时，非均匀概率分布通常怎样变化？",["更集中","更平坦","不变"],0,"genlab/models.py · CharGPT.forward"],
  mlp:["MLP","多层感知机","训练异或分类器，检查四组输入在隐藏层的激活。",
    "h = SiLU(Wx + b)  ·  ŷ = sigmoid(wᵀh + c)",
    "异或的两个正样本位于正方形的一条对角线上，单条直线无法分开两类。多次线性变换仍是线性变换，加入非线性激活后网络可弯折决策边界。",
    "比较不同训练步数下四个样本的输出，确认四个分类都正确。",
    "只堆叠线性层能否分开 XOR？",["可以","不可以"],1,"genlab/models.py · mlp"]
};
const datasets={moons:"双月 · Two Moons",spiral:"瑞士卷 · Swiss Roll",ring:"八峰环形",checker:"棋盘格",gaussian:"标准高斯",draw:"手绘分布",mnist:"MNIST 手写数字",segments:"七段数字 · 离线",xor:"XOR 真值表",text:"字符语料"};
const states={queued:"排队中",running:"训练中",paused:"已暂停",sampling:"采样中",done:"已完成",failed:"失败",interrupted:"已中断",cancelled:"已取消"};
const active = r=>r && ["queued","running","paused","sampling"].includes(r.status);
const planeNames=["moons","spiral","ring","checker","gaussian","draw"];
const imageNames=["mnist","segments"];
function defaults(kind){
  const [dataset,updates,batch,lr,steps]={
    flow:["moons",4800,256,.001,32],gan:["moons",2000,128,.0002,32],
    realnvp:["moons",1000,128,.001,6],vae:["mnist",1600,128,.001,32],
    ddpm:["mnist",3000,32,.0005,100],ar:["text",450,32,.002,32],mlp:["xor",800,4,.01,32]
  }[kind];
  return {kind,dataset,updates,batch,lr,steps,seed:42,solver:"heun",device:"auto",schedule:"cosine",beta:1,
    dlr:.0002,prompt:"春风",length:48,topK:12,topP:.95,temperature:.8,drawing:[],mode:"pretrain",base:"",
    rank:4,alpha:8,corpus:"",a:[-1,-1],b:[1,1]};
}
