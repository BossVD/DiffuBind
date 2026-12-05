# DiffuBind

**面向跨材质域泛化的抗屏摄水印迁移方法**

**A Cross-Material Domain Generalization-Oriented Screen-Shooting Resilient Watermark Transfer Method**

DiffuBind 在载体图像中嵌入二进制水印，并用独立解码器从干净图像、数字退化图像或屏摄图像中提取水印。条件 UNet 以载体为锚点重构图像，通过内容相关的空间条件和残差约束控制嵌入位置与视觉失真。

标准配置使用 128×128 RGB 图像、30-bit 消息和 1000 步线性扩散。训练分两个阶段。

| 阶段 | 配置 | 训练任务 |
| --- | --- | --- |
| Stage 1 | [watermark_stage1.yaml](configs/watermark_stage1.yaml) | 依次执行 Warmup、Balance 和 Full，从干净图像的水印提取逐步过渡到数字鲁棒性训练。 |
| Stage 2 | [watermark_stage2.yaml](configs/watermark_stage2.yaml) | 在 Stage 1 权重基础上联合训练屏摄和数字鲁棒性。两类退化分别作用于同一张带水印图像。 |

## 环境与数据

在已激活的 Python 环境中，从仓库根目录执行命令。使用 GPU 时，请在该环境中安装与 CUDA 环境匹配的 PyTorch 和 torchvision。

```bash
python -m pip install -r requirements.txt
```

准备分开的训练和验证图像目录，在两个 YAML 中将 `data.train_dir` 和 `data.val_dir` 改为对应路径。建议把图片直接放在各自目录下，并统一使用 PNG 或 JPEG。数据加载器会将训练输入缩放到配置尺寸。训练数据和预训练权重需自行准备。训练完成后可用生成的检查点运行下文示例。

## 训练

### 自动训练

```bash
python train_watermark_pipeline.py \
  --stage1-config configs/watermark_stage1.yaml \
  --stage2-config configs/watermark_stage2.yaml
```

Stage 1 的三个阶段默认各运行 10000 步，可通过 `--steps-per-phase` 修改。每个阶段使用上一阶段的最终权重初始化。自动模式进入 Stage 2 后持续训练，直到手动停止。中断后使用相同命令并加上 `--continue`，可从最近保存的检查点恢复。首次运行前可加 `--dry-run` 检查计划和输出路径。

### 手动训练

手动模式每次运行一个阶段。根据下表设置 Stage 1 YAML 中的 `train.stage`，并用 `--config configs/watermark_stage1.yaml` 启动 [train_watermark_diffusion.py](train_watermark_diffusion.py)。

| 阶段 | `train.stage` | 初始化 |
| --- | --- | --- |
| Warmup | `warmup` | 从头训练 |
| Balance | `balance` | 用 `--init_from` 加载 Warmup 最佳权重 |
| Full | `full` | 用 `--init_from` 加载 Balance 最佳权重 |

Stage 1 Full 完成后，使用对应检查点初始化 Stage 2。以下命令对应手动模式的默认输出目录。

```bash
python train_watermark_diffusion.py \
  --config configs/watermark_stage2.yaml \
  --init_from checkpoints_stage1/best_digital_full.pt
```

新阶段用 `--init_from` 加载模型和解码器权重。恢复同一阶段时，用 `--resume` 加载保存的训练状态，例如 Stage 2 输出目录中的 `latest.pt`。每次运行只使用其中一个参数。手动模式的训练轮数由 YAML 控制。

## 嵌入水印

将示例中的 `input.jpg` 和检查点路径换成自己的文件。下面使用 Stage 2 训练产生的 `best_screen.pt`。

```bash
python sample_embed_watermark.py \
  --checkpoint checkpoints_stage2/best_screen.pt \
  --input input.jpg \
  --output outputs/demo/watermarked.png \
  --watermark 101100101011001010110010101100 \
  --t_start 200 \
  --seed 42 \
  --device cuda
```

- 省略 `--watermark` 可使用随机消息。
- 将 `--input` 改为图片目录、`--output` 改为输出目录，可批量嵌入。同一条 `--watermark` 会用于该批图片。
- 为每张图片指定不同消息时，用 `--watermark_file` 读取 JSON 映射，键为输入图片的完整文件名，值为与模型消息长度匹配的二进制字符串。输出目录中的 `embedded_watermarks.json` 可用作后续离线解码的真值。
- 添加 `--save_degraded` 可保存屏摄退化预览。通过 `--degradation_types` 选择要保存的分支。

## 评估

### 干净图像与模拟屏摄

独立评估从原始载体执行完整反向采样，再对生成的水印图像施加所选退化。将 `data/val` 替换为验证图像目录。

```bash
python eval_watermark_robustness.py \
  --checkpoint checkpoints_stage2/best_screen.pt \
  --data_dir data/val \
  --output outputs/eval/results.csv \
  --noise_layers clean,branch_1,branch_2,branch_4,branch_3 \
  --num_eval_images 500 \
  --t_start 200 \
  --seed 42 \
  --subset_seed 42 \
  --device cuda
```

`--num_eval_images 0` 使用完整验证集。若要从原图进行数字鲁棒性评估，可设 `--noise_layers clean` 并加上 `--digital_attacks all`。

### 已有水印图的数字鲁棒性

将已嵌入同一条消息的图片放入一个目录，先生成数字退化图和清单，再对磁盘上的图像解码。请填入实际嵌入的完整比特串，且使用与嵌入时匹配的检查点。

```bash
python digital_attacks.py \
  --input_dir outputs/watermarked \
  --output_dir outputs/digital_attacks \
  --attacks all

python decode_attacked_watermarks.py \
  --checkpoint checkpoints_stage2/best_screen.pt \
  --input_dir outputs/digital_attacks \
  --watermark 101100101011001010110010101100 \
  --device cuda
```

若每张图片的消息不同，用 `--watermark_file` 提供真值映射，键为施加退化前的水印图片文件名。只查看提取结果时，可以省略真值参数。

### 真实屏摄

先在显示设备上展示带水印图像并拍摄，再对照片中的显示区域做透视校正。可在有图形界面的环境中使用 [manual_inspection.py](manual_inspection.py) 交互选择四个角点，并根据程序提示找到校正后的输出目录。将该目录传给评估脚本。

```bash
python eval_real_screen.py \
  --checkpoint checkpoints_stage2/best_screen.pt \
  --input_dir path/to/rectified-images \
  --watermark 101100101011001010110010101100 \
  --device cuda
```

传入实际嵌入的消息可计算比特准确率。省略 `--watermark` 时，脚本只输出预测消息。

### 指标口径

- **Bit Accuracy** 是正确比特占比，**BER** 是错误比特占比。
- **Message Success Rate** 按完整消息统计，30 个比特全部正确才算恢复成功。
- 训练期验证使用单次噪声预测得到的重构图像。独立鲁棒性评估使用完整反向采样。离线数字评估使用保存到磁盘的图像。报告结果时请注明采用的评估协议。

## 许可证

本项目依据 [GPL-3.0](LICENSE) 发布，供学习和实验对比。第三方代码来源及适用的版权和许可说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
