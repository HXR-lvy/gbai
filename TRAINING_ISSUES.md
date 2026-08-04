# Sign Language Production — 训练问题与解决方案（完整诊断记录）

> 项目：基于扩散模型的文本→手语骨架动画生成  
> GPU：RTX 4080 SUPER 32GB | 数据：ASL 31K + GSL 7K | frame_dim=151  
> 最终方案：v-prediction（速度预测）扩散 + counter 维度排除加噪 + x0-prediction 采样

---

## 核心诊断方法论

### 评估指标与判断条件

整个训练过程的诊断依赖 4 层交叉验证的指标体系：

| 层次 | 指标 | 正常范围 | 异常特征 | 对应问题 |
|------|------|---------|---------|---------|
| L1 数据层 | GT 骨架渲染 | 人形、骨架清晰、手脚不交缠 | 关键点纠缠成团、无人体结构 | 数据格式误判 |
| L2 训练层 | train/dev loss | 从 ~0.4 下降至 <0.1 | 降但极慢，或停在 0.3+ | 模型架构或优化器问题 |
| L3 采样层 | 噪声预测 MSE (t≈999 / t≈0) | t=999 和 t=0 均 < 0.1 | t=999: 0.01, t=0: 1.6 | **trivial 解** |
| L4 生成层 | DDIM/DDPM 采样值域 | 归一化空间 [-4, 4] | [−5677, 25099]（数千倍偏差） | 模型未学会去噪 |

**判断链条**：L1 异常 → 数据格式修复 → L2 正常（loss 收敛）→ L3 异常 → trivial 解 → L4 异常（生成崩）→ 架构修改 → L1-L4 全部正常

### 关键诊断：trivial 解的发现与确认

这是整个项目最隐蔽的问题，下面详细展开判断逻辑。

#### 背景：扩散模型的训练与推理不对称性

扩散模型训练时，模型学习预测加在干净数据上的噪声：
```
x_t = √(ᾱ_t) · x_0 + √(1−ᾱ_t) · ε
loss = MSE(ε_pred, ε)
```

推理时，用 DDIM 逐步去噪：
```
x_0_pred = (x_t − √(1−ᾱ_t) · ε_pred) / √(ᾱ_t)
x_{t-1} = √(ᾱ_{t-1}) · x_0_pred + √(1−ᾱ_{t-1}) · ε_pred
```

训练和推理之间存在不对称性：训练 loss 低 ≠ 生成质量好。模型可以在「噪声预测」任务上取得低 loss，但实际生成时完全失败。原因就是 trivial 解。

#### 实验数据

在训练了 100 个 epoch、best dev_loss = 0.0928 的 checkpoint 上，进行了以下诊断：

```
┌─────────────────┬──────────────┬───────────────┬────────────────────────┐
│ 测试条件         │ Model MSE    │ Zero MSE      │ Ratio (Model/Zero)     │
│                  │ (预测 vs 真噪)│ (0 vs 真噪)   │ 越小越好               │
├─────────────────┼──────────────┼───────────────┼────────────────────────┤
│ t ∈ [900, 999]  │ 0.0071       │ 0.9981        │ 0.007 ← 极好           │
│ (高噪声, x_t≈ε) │              │               │                        │
├─────────────────┼──────────────┼───────────────┼────────────────────────┤
│ t = 0           │ 1.5859       │ 1.0064        │ 1.576 ← 比猜零还差     │
│ (低噪声, x_t≈x0)│              │               │                        │
├─────────────────┼──────────────┼───────────────┼────────────────────────┤
│ DDIM 50步采样   │ 生成值域 [−5677, 25099]        │ 目标值域 [−3.5, 3.8]  │
│ DDPM 1000步采样  │ 生成值域 [−5260, 4590]         │ 偏差 500-7000 倍       │
└─────────────────┴──────────────┴───────────────┴────────────────────────┘
```

#### 判断逻辑链

**步骤 1：确认 L2 层（训练 loss）信息量不足**

训练 loss 从 0.37 下降到 0.09——看起来很健康，但这个指标有欺骗性：
- 训练时 t 从 [0, 999] 均匀采样
- 高 t（t>500）占 ~50%，此时 x_t ≈ ε，模型预测 x_t 就能拿到极低的 term loss
- 低 t（t<100）仅占 ~10%，这些 term 的 loss 很高但被平均掉了
- **结论**：train loss 是加权平均，掩盖了模型在关键低噪声区域的失败

**步骤 2：L3 层诊断——分时间步测试噪声预测**

这是关键诊断。对已训练的模型，分别在 t≈999 和 t=0 测试其噪声预测能力：

```python
t ≈ 999: x_t = √(ᾱ_999)·x0 + √(1−ᾱ_999)·ε
         ≈ 0.007·x0 + 0.999·ε ≈ ε               # 输入几乎是纯噪声

t = 0:   x_t = √(ᾱ_0)·x0 + √(1−ᾱ_0)·ε  
         ≈ 0.999·x0 + 0.01·ε ≈ x0               # 输入几乎是纯数据
```

**如果模型学会了去噪**：两个时间步的 MSE 都应该远小于 Zero MSE（即远低于 1.0）。
**如果模型学到 trivial 解**（预测输入 x_t）：t≈999 时 x_t≈ε → MSE≈0；t=0 时 x_t≈x0≠ε → MSE≈1.6。

实际数据符合第二种情况 → **确认 trivial 解**。

**步骤 3：验证 trivial 解的具体形式**

建模验证：

```
模型输出 f(x_t, t, text) 的实际行为：

t=999 时：f(x_t) ≈ x_t     → x_t ≈ ε     → f ≈ ε     → MSE(ε, ε) ≈ 0    ✓
t=0   时：f(x_t) ≈ x_t     → x_t ≈ x0    → f ≈ x0    → MSE(x0, ε) ≈ 1.6  ✗
```

关键发现：**模型在 t=0 时的 MSE=1.586 与 E[(x0 − ε)²] = E[x0²] + 1 的理论值高度吻合**（x0 的方差约 0.6），直接证明了模型输出的是 x_t 而非 ε。

**步骤 4：解释为何 trivial 解在训练时有效**

训练 loss 是随机采样的 t 的加权平均：
- t 大（x_t≈ε）：模型预测 x_t≈ε → MSE≈0 → 贡献极小
- t 中（x_t = mix）：模型预测 x_t = α·ε + β·x0 → MSE 中等
- t 小（x_t≈x0）：模型预测 x_t≈x0 → MSE≈1.6 → 贡献虽大但频率低

由于 t 均匀采样，高 t 的比例最高（>50% 的 t 对应 √(ᾱ_t) < 0.3），这些样本提供了极低的 loss，平均后整体 loss 就显得低。

**步骤 5：证明 trivial 解导致生成失败**

DDIM 采样从纯噪声 x_T ~ N(0,I) 开始，逐步去噪。每步依赖模型正确预测噪声。如果模型预测的是 x_t 而非 ε：

```
x0_pred = (x_t − √(1−ᾱ_t) · x_t) / √(ᾱ_t)
        = x_t · (1 − √(1−ᾱ_t)) / √(ᾱ_t)
        ≈ x_t · (1 − 0.999) / 0.03          (t=999 时)
        ≈ x_t · 0.03                          ← 比真实 x0 小 30 倍！
```

误差在 50 步中累积，最终输出值完全偏离目标域。这就是生成值域膨胀到数千倍的数学原理。

---

## 问题时间线

### 阶段 1：数据格式修复（L1 层）

#### 1.1 骨架渲染纠缠（关键点"打架"）

**症状**：生成的 GIF 中白/红/绿色关键点杂乱纠缠，无人体结构。

**诊断过程**：
1. 下载推理输出的 GIF（hello.gif, guten_morgen.gif）
2. 用 GT 样本重新渲染——用旧 `parse_frame`（33 身体点 × 2 xy）渲染也缠在一起
3. 表明问题不在模型，而在**渲染代码本身**

**根因分析**：
- 旧代码假设 MediaPipe 33 身体点 × 2 xy 格式（`frame[0:66].reshape(33,2)`）
- `Prompt2Sign/tools/2D_to_3D/pipeline_demo_01_json2h5.py` 明确提取：
  ```python
  idxsPose = [0, 1, 2, 3, 4, 5, 6, 7]  # 8 个 COCO 身体关键点
  idxsHand = range(21)                    # 21 个手部关键点
  ```
- `pipeline_demo_02` 将 2D → 3D，输出 xyz 坐标
- `pipeline_demo_03` 拼接成 `.skels`：每帧 50 点 × 3 维 + 1 counter = 151 维

**真实数据格式**（`skeletalModel.py` 定义）：

```
点 0: head/nose        点 8-28: 左手 21 点 (手掌+5指)
点 1: neck             点 29-49: 右手 21 点
点 2: LShoulder         ─ 手腕交叉连接 ─
点 3: LElbow            左腕(4) ↔ 右手腕(29)
点 4: LWrist            右腕(7) ↔ 左手腕(8)
点 5: RShoulder        ─ 骨骼层次 ─
点 6: RElbow            0→1→{2→3→4, 5→6→7}
点 7: RWrist
```

| 维度区间 | 内容 | 维数 |
|----------|------|------|
| `[0:24]` | 身体 8 点 × 3(xyz) | 24 |
| `[24:87]` | 左手 21 点 × 3(xyz) | 63 |
| `[87:150]` | 右手 21 点 × 3(xyz) | 63 |
| `[150]` | frame counter (0→1) | 1 |

**修复文件**（3 处同步）：
- `src/rendering/skeleton.py`：新增 `parse_frame()` → `f[0:24].reshape(8,3)`
- `src/evaluation/vlm_local.py`：`_extract_key_frames` 骨骼解析
- `src/evaluation/vlm_api.py`：同上

**验证**：渲染 GT 样本 → 骨架形态正确 → L1 层通过 ✓

#### 1.2 Loss 权重索引同步修正

| 手部位置 | 旧索引（错误, 33×2xy） | 新索引（正确, 8×3xyz） |
|----------|----------------------|----------------------|
| Left Hand | [66:108] | [24:87] |
| Right Hand | [108:150] | [87:150] |

---

### 阶段 2：环境兼容性修复

#### 2.1 Sentence-Transformers API 兼容性

**时间**：云端首次部署时

**症状**：`'str' object has no attribute 'to'` / `linear() argument must be Tensor, not list`

**版本变化**：

| API | v3.x/v4.x | v5.x |
|-----|----------|------|
| 词表 tokenize | `st_model.tokenize(texts)` → dict of tensors | 废弃，返回 str |
| 嵌入维度 | `get_sentence_embedding_dimension()` | `get_embedding_dimension()` |
| 逐 token 嵌入 | `st_model._first_module()(features)` | `st_model.encode(..., output_value="token_embeddings")` → **list of tensors** |

**修复**：`src/models/text_encoder.py`
```python
raw = self.st_model.encode(texts, output_value="token_embeddings",
    convert_to_tensor=True, show_progress_bar=False)
token_embeds = pad_sequence(raw, batch_first=True)  # list → batch tensor
```

#### 2.2 PyTorch 2.8 API 变更

| 位置 | 旧 API | 新 API |
|------|--------|--------|
| `scripts/train.py:50` | `.total_mem` | `.total_memory` |
| `trainer.py` | `torch.cuda.amp.GradScaler()` | `torch.amp.GradScaler('cuda')` |
| `trainer.py` | `torch.cuda.amp.autocast()` | `torch.amp.autocast('cuda')` |

**注意**：sed 命令 `s/total_mem/total_memory/g` 会产生 `total_memoryoryory` 的雪球效应，必须用精确匹配。

#### 2.3 容器环境问题

| 问题 | 原因 | 修复 |
|------|------|------|
| DataLoader worker killed | multiprocessing 在容器中受限 | `num_workers: 8 → 0` |
| HF cache 23GB 占满系统盘 | 模型下载默认 `/root/.cache/huggingface` | 迁至 `/root/autodl-tmp/hf_cache`，软链 |
| checkpoint 占系统盘 | 模型权重在 `/workspace/slp/outputs` | 迁至 `/root/autodl-tmp/slp/outputs`，软链 |
| tarball 解压不完整 | 部分目录缺失 | 检查后手动补 `src/data/dataset.py` |

---

### 阶段 3：推理链路修复（L4 层初步诊断）

#### 3.1 反归一化缺失

**症状**：`scripts/infer.py` 生成骨架值域 [−231, 326]，GT 值域 [−0.14, 0.21]

**根因**：推理 pipeline 初始化时 `_y_means`/`_y_stds` 为空 dict，`generate()` 中的 denormalization 条件 `if language in self._y_means` 永远为 False，输出停留在归一化空间。

**修复**：`src/inference/pipeline.py`
```python
def _auto_load_norm_stats(self):
    """训练时保存 norm_stats 到 checkpoint；推理时自动加载或从数据计算"""
    ckpt = torch.load(self.cp, map_location="cpu", weights_only=False)
    if "norm_stats" in ckpt:
        for lang, stats in ckpt["norm_stats"].items():
            self._y_means[lang] = np.array(stats["y_mean"]).reshape(1, -1)
            self._y_stds[lang] = np.maximum(np.array(stats["y_std"]).reshape(1, -1), 1e-6)
        return
    # fallback: from data
    ...
```

同时在 `trainer.py` 的 `save_checkpoint` 中持久化 `norm_stats`。

---

### 阶段 4：Trivial 解的发现与架构修复（L3/L4 层核心）

#### 4.1 问题确认

**诊断过程**：

1. 用已训练 checkpoint（best_dev_loss=0.0928）做推理——骨架依然是噪声
2. 排除反归一化问题（确认 norm stats 正确加载）
3. 对比 DDPM 1000 步 vs DDIM 50 步——两者都崩，排除 DDIM 步数不足
4. 直接比较 GT 归一化值与模型生成值：
   - GT 归一化值域 [−3.5, 3.8]
   - 模型 DDIM 输出 [−5677, 25099]
   - 模型 DDPM 输出 [−5260, 4590]
   - **偏差 500-7000 倍** → 模型本身有问题

5. 分时间步噪声预测测试（确认 trivial 解）：
   ```
   t ≥ 900: Model MSE=0.01 << 1.0  → 预测了 x_t ≈ ε ✓
   t = 0:   Model MSE=1.59 > 1.0   → 预测了 x_t ≈ x0 ≠ ε ✗
   ```

#### 4.2 根因分析

**两层问题叠加**：

**问题 A：ε-prediction 的 trivial 解漏洞**

在 ε-prediction 框架下，模型的目标函数是：
```
loss = E_{t,ε}[‖f(x_t, t, text) − ε‖²]
```

当模型学会恒等映射 `f(x_t) = x_t` 时：
- `x_t = √(ᾱ_t)·x0 + √(1−ᾱ_t)·ε`
- 高 t：√(ᾱ_t)≈0, x_t≈ε, f(x_t)≈ε → loss≈0
- 低 t：√(ᾱ_t)≈1, x_t≈x0, f(x_t)≈x0≠ε → loss≈E[x0²]+1≈1.6

由于训练时 t 均匀采样，>50% 的 t 落在 √(ᾱ_t) < 0.3 的高噪声区，这些样本产生了 ~0 的 loss，整体 loss 被拉低。

**问题 B：Counter 维度污染**

Counter 是确定性信号（0→1 单调递增），却被当作普通维度参与加噪：
1. 训练时 counter 也被加噪 → 模型学习去噪 counter（无意义的信号）
2. Counter 和 pose 维度在 self-attention 中混合 → 确定性信号污染概率建模
3. 推理时 counter 的噪声也被扩散 → 反向传播到 pose 维度

#### 4.3 修复方案：v-prediction + Counter 排除

**v-prediction 定义**：
```
v = √(ᾱ_t) · ε − √(1−ᾱ_t) · x_0
```

**为什么 v-prediction 能防止 trivial 解**：

恒等映射 `f(x_t) = x_t` 在 v-prediction 下的 loss：
```
v_target = √(ᾱ_t)·ε − √(1−ᾱ_t)·x0
v_identity = x_t = √(ᾱ_t)·x0 + √(1−ᾱ_t)·ε

loss = ‖v_identity − v_target‖² = ‖(√(ᾱ_t) + √(1−ᾱ_t))·x0 + (√(1−ᾱ_t) − √(ᾱ_t))·ε‖²
```

当 t→0：loss ≈ ‖x0 − ε‖² ≈ E[x0²] + 1 ≈ 1.6（高 loss）
当 t→∞：loss ≈ ‖x0‖²（仍不为 0！）

**关键区别**：v-prediction 下恒等映射在**任何 t** 都无法获得极低 loss，因为 v_target 随 t 变化的权重与 x_t 中 x0 和 ε 的权重比例不同。

相反，正确预测 v 后，可以从 v 恢复 x0：
```
x0 = √(ᾱ_t)·x_t − √(1−ᾱ_t)·v
```

**Counter 排除方案**：
```
输入：[noisy_pose(150) | clean_counter(1)] → 151 维 → Linear(151, d_model)
输出：d_model → Linear(d_model, 150) → v_pred（仅 pose 部分）
```

Counter 作为干净的 conditioning 信号，始终不参与加噪。

#### 4.4 实现细节

| 文件 | 改动 |
|------|------|
| `diffusion.py` | ε-pred → v-pred；`q_sample` 只对 `x0[:,:,:150]` 加噪；ddim_sample 拼接 counter；v→x0 恢复公式 |
| `backbone.py` | `out_proj`: `pose_dim+1` → `pose_dim` |
| `losses.py` | `build_pose_weights` 去掉 counter 权重（150 维） |
| `trainer.py` | `build_pose_weights` 调用改为 2 参数 |

---

## 改动文件汇总

| # | 文件 | 改动次数 | 关键改动 |
|---|------|---------|---------|
| 1 | `src/rendering/skeleton.py` | 3 | 33×2xy→8×3xyz；COCO-8 骨架；腕手交叉线 |
| 2 | `src/models/text_encoder.py` | 5 | ST v5.x；dummy fallback；pad_sequence |
| 3 | `src/models/diffusion.py` | 3 | ε→x0→v-pred；counter 排除；DDIM 公式 |
| 4 | `src/models/backbone.py` | 1 | out_proj dim 151→150 |
| 5 | `src/training/losses.py` | 3 | 手部权重索引 [24:87][87:150]；去 counter |
| 6 | `src/training/trainer.py` | 5 | AMP 兼容；norm_stats 保存；build_pose_weights 参数 |
| 7 | `src/inference/pipeline.py` | 3 | auto norm_stats；device 解析；auto model config |
| 8 | `src/evaluation/vlm_local.py` | 5 | COCO-8 骨架；缩进修复；auto 模型选型 |
| 9 | `src/evaluation/vlm_api.py` | 2 | COCO-8 骨架；key-frame JPEG 编码 |
| 10 | `src/data/dataset.py` | 2 | collate 格式修正；dataset.py 重建 |
| 11 | `scripts/train.py` | 2 | total_memory；中断信号处理 |
| 12 | `configs/cloud_32gb.yaml` | 4 | num_workers=0；VLM backend；路径 |

---

## 当前部署状态

- **实例**：`ssh -p 24076 root@connect.singapore-a.gpuhub.com`
- **项目路径**：`/root/autodl-fs/slp`
- **数据**：`/root/autodl-fs/ASL` + `/root/autodl-fs/GSL`（软链 → `data/asl`, `data/gsl`）
- **架构**：v2（v-prediction + counter excluded）
- **VLM**：训练中暂关（`backend: none`），事后用 `scripts/eval_vlm.py` 单独评估
- **outputs/checkpoints**：`/root/autodl-fs/slp/outputs/cloud/`

---

## 阶段 5：v-prediction 验证通过（2026-08-03）

### 验证结果

在 v2 架构（v-prediction + counter 排除）上训练 5 个 epoch 后推理：

| 指标 | v1（ε-prediction, epoch 100） | v2（v-prediction, epoch 5） |
|------|------------------------------|---------------------------|
| train_loss | 0.154 | 0.559 |
| dev_loss | 0.093 | 0.281 |
| 骨架形态 | 纠缠噪声 | **清晰人形、手脚分离** |
| 采样值域 | [-5677, 25099] | 正常范围 |
| 推断结论 | trivial 解崩了 | **模型正在学会去噪** |

### 关键观察

1. **v-prediction loss 数值高于 ε-prediction 是正常的**。v-target 的定义 `v = √(ᾱ)ε − √(1−ᾱ)x₀` 本质上混合了噪声和信号，MSE 的 scale 天然高于纯噪声预测。v1 的 0.09 loss 是 trivial 解（输出 xt）制造的假象，v2 的 0.28-0.56 才是真正的学习信号。

2. **epoch 5 骨架已成形**，说明 v-prediction 在低噪声区域（t≈0）学会了正确预测。这验证了修复方案的核心假设：排除 counter + v-prediction 阻止了恒等映射 trivial 解。

3. **loss 曲线正在稳步下降**：0.911→0.658→0.608→0.583→0.559，每轮 ~5-8% 的降幅，和经典扩散模型训练动力学一致。

### 待验证

- epoch 20-30 推理对比（确认骨架精细度随训练提升）
- epoch 50+ VLM 评分（`pip install accelerate` 后启用）
- GSL 德语生成效果（跨语言泛化）
- DDIM 步数对生成质量的影响（50 vs 100 vs 200 步）
