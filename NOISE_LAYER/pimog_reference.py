"""PIMoG reference code adapted for DiffuBind and distributed on 2026-12-05.

Source: Fang et al., PIMoG, ACM Multimedia 2022, Noise_Layer.py.
See THIRD_PARTY_NOTICES.md and LICENSE for attribution and GPL-3.0 terms.
"""

import torch.nn as nn
import numpy as np
import torch
import kornia
from kornia.geometry.transform import get_perspective_transform
from kornia.geometry.transform import warp_perspective
import random
import math

# 二、工具函数：变换矩阵生成
# 对图像施加透视变换、光照畸变、摩尔纹畸变和高斯噪声
# 1. _compute_translation_matrix：生成平移变换矩阵
def _compute_translation_matrix(translation: torch.Tensor) -> torch.Tensor:
    """Computes affine matrix for translation."""
    # 初始化3x3单位矩阵（仿射变换的基础矩阵）
    matrix: torch.Tensor = torch.eye(3, device=translation.device, dtype=translation.dtype)
    # 批量扩展：适配多通道/多批次输入（如C通道的平移矩阵）
    matrix = matrix.repeat(translation.shape[0], 1, 1)

    # 拆分平移量：dx（x轴）、dy（y轴）
    dx, dy = torch.chunk(translation, chunks=2, dim=-1)
    # 平移矩阵核心：修改单位矩阵的(0,2)和(1,2)位置（对应x/y轴平移）
    matrix[..., 0, 2:3] += dx
    matrix[..., 1, 2:3] += dy
    return matrix

# 2. _compute_tensor_center：计算图像张量的中心坐标
def _compute_tensor_center(tensor: torch.Tensor) -> torch.Tensor:
    """Computes the center of tensor plane for (H, W), (C, H, W) and (B, C, H, W)."""
    # 校验张量维度：必须是HW/CHW/BCHW（图像的常见格式）
    assert 2 <= len(tensor.shape) <= 4, f"Must be a 3D tensor as HW, CHW and BCHW. Got {tensor.shape}."
    # 提取高、宽（最后两个维度）
    height, width = tensor.shape[-2:]
    # 计算中心坐标（像素索引从0开始，故减1后除以2）
    center_x: float = float(width - 1) / 2
    center_y: float = float(height - 1) / 2
    # 转为张量（与输入张量同设备、同 dtype）
    center: torch.Tensor = torch.tensor(
        [center_x, center_y],
        device=tensor.device, dtype=tensor.dtype)
    return center

# 3. _compute_scaling_matrix：生成缩放变换矩阵
def _compute_scaling_matrix(scale: torch.Tensor,
                            center: torch.Tensor) -> torch.Tensor:
    """Computes affine matrix for scaling."""
    # 角度置0（纯缩放，无旋转）
    angle: torch.Tensor = torch.zeros(scale.shape[0])
    # 复用kornia的旋转矩阵API（角度为0时仅缩放）
    matrix: torch.Tensor = kornia.get_rotation_matrix2d(center, angle, scale)
    return matrix

# 4. _compute_rotation_matrix：生成旋转变换矩阵
def _compute_rotation_matrix(angle: torch.Tensor,
                             center: torch.Tensor) -> torch.Tensor:
    """Computes a pure affine rotation matrix."""
    # 缩放因子置1（纯旋转，无缩放）
    scale: torch.Tensor = torch.ones((angle.shape[0],2))
    # 调用Kornia API生成旋转矩阵
    matrix: torch.Tensor = kornia.get_rotation_matrix2d(center, angle, scale)
    return matrix

# 三、几何变换函数：图像的平移 / 旋转 / 透视
# 1. translate：图像平移
def translate(image, device, d=8):
    # 提取图像维度：C(通道)、H(高)、W(宽)
    c = image.shape[0]
    h = image.shape[-2]
    w = image.shape[-1]
    # 初始化平移量张量（C通道，每个通道随机平移）
    trans = torch.ones(c, 2)
    for i in range(c):
        # 随机生成x/y轴平移量（范围[-d, d]，d默认8像素）
        dx = random.uniform(-d, d)
        dy = random.uniform(-d, d)
        trans[i, :] = torch.tensor([dx, dy])
    # 生成平移矩阵
    translation_matrix: torch.Tensor = _compute_translation_matrix(trans)
    # 提取前2行3列（仿射变换仅需2×3矩阵）
    matrix = translation_matrix[..., :2, :3]

    # 适配BCHW格式：Kornia的warp_affine要求输入为批次格式
    is_unbatched: bool = image.ndimension() == 3  # 若为CHW（无批次），标记为unbatched
    if is_unbatched:
        image = torch.unsqueeze(image, dim=0)  # 增加批次维度：CHW → BCHW

    # 矩阵广播：适配批次维度，确保与图像张量形状匹配
    matrix = matrix.expand(image.shape[0], -1, -1).to(device)

    # 执行仿射平移：padding_mode='border'表示边界用边缘像素填充（避免黑边）
    data_warp: torch.Tensor = kornia.warp_affine(image, matrix, dsize=(h, w), padding_mode='border').to(device)

    # 恢复原形状：移除批次维度
    if is_unbatched:
        data_warp = torch.squeeze(data_warp, dim=0)

    return data_warp

# 2. rotate：图像旋转
def rotate(image, device, d=8):
    # 提取维度：C(通道)、H(高)、W(宽)
    c = image.shape[0]
    h = image.shape[-2]
    w = image.shape[-1]
    # 初始化角度/中心张量
    angle = torch.ones(c)
    center = torch.ones(c, 2)
    for i in range(c):
        # 随机生成旋转角度（范围[-d, d]度，d默认8）
        an = random.uniform(-d, d)
        angle[i] = torch.tensor([an])
        # 手动指定旋转中心（图像中心）
        center[i, :] = torch.tensor([[h / 2 - 1, w / 2 - 1], ])
    # 若未指定中心，自动计算（兜底逻辑）
    if center is None:
        center = _compute_tensor_center(image)
    # 扩展维度：适配批次
    angle = angle.expand(image.shape[0])
    center = center.expand(image.shape[0], -1)
    # 生成旋转矩阵
    rotation_matrix: torch.Tensor = _compute_rotation_matrix(angle, center)

    # 适配BCHW格式（同translate函数）
    matrix = rotation_matrix[..., :2, :3]
    is_unbatched: bool = image.ndimension() == 3
    if is_unbatched:
        image = torch.unsqueeze(image, dim=0)
    matrix = matrix.expand(image.shape[0], -1, -1).to(device)

    # 执行仿射旋转
    data_warp: torch.Tensor = kornia.warp_affine(image, matrix, dsize=(h, w), padding_mode='border').to(device)

    # 恢复原形状
    if is_unbatched:
        data_warp = torch.squeeze(data_warp, dim=0)

    return data_warp

# 3. perspective：图像透视变换
# 参数d：控制角点偏移的最大像素数，d越大，透视畸变越明显；
def perspective(image, device, d=8):
    # 提取维度：C(通道)、H(高)、W(宽)
    c = image.shape[0]
    h = image.shape[2]
    w = image.shape[3]
    image_size = h
    # 初始化源点/目标点张量（4个角点，对应透视变换的关键点）
    points_src = torch.ones(c, 4, 2)
    points_dst = torch.ones(c, 4, 2)
    for i in range(c):
        # 源点：图像的4个原始角点（左上、右上、右下、左下）
        points_src[i, :, :] = torch.tensor([[
            [0., 0.], [w - 1., 0.], [w - 1., h - 1.], [0., h - 1.],
        ]])

        # 目标点：随机偏移后的角点（模拟拍摄视角的透视畸变）
        tl_x = random.uniform(-d, d)  # 左上x偏移
        tl_y = random.uniform(-d, d)  # 左上y偏移
        bl_x = random.uniform(-d, d)  # 左下x偏移
        bl_y = random.uniform(-d, d)  # 左下y偏移
        tr_x = random.uniform(-d, d)  # 右上x偏移
        tr_y = random.uniform(-d, d)  # 右上y偏移
        br_x = random.uniform(-d, d)  # 右下x偏移
        br_y = random.uniform(-d, d)  # 右下y偏移

        # 构造偏移后的目标点（基于图像尺寸，保证偏移后仍覆盖图像）
        points_dst[i, :, :] = torch.tensor([[
            [tl_x, tl_y],
            [tr_x + image_size, tr_y],
            [br_x + image_size, br_y + image_size],
            [bl_x, bl_y + image_size],
        ]])
    # 计算透视变换矩阵（Kornia API：源点→目标点）
    M: torch.tensor = get_perspective_transform(points_src, points_dst).to(device)

    # 执行透视变换
    data_warp: torch.tensor = warp_perspective(image.float(), M, dsize=(h, w)).to(device)

    return data_warp
# 四、畸变生成函数：光照 / 摩尔纹畸变
# 1. MoireGen：摩尔纹生成
# theta（希腊字母 θ）核心含义是莫尔纹（Moire Pattern）生成时的旋转角度
def MoireGen(p_size, theta, center_x, center_y):
    # 初始化摩尔纹矩阵（尺寸p_size×p_size）
    z = np.zeros((p_size,p_size))
    for i in range(p_size):
        for j in range(p_size):
            # 第一部分：径向余弦（模拟同心圆条纹）
            z1 = 0.5+0.5*math.cos(2*math.pi*np.sqrt((i+1-center_x)**2+(j+1-center_y)**2))
            # 第二部分：角度余弦（模拟斜向条纹）
            z2 = 0.5+0.5*math.cos(math.cos(theta/180*math.pi)*(j+1)+math.sin(theta/180*math.pi)*(i+1))
            # 摩尔纹：取两个条纹的最小值（模拟干涉效果）
            z[i,j] = np.min([z1,z2])
    # 归一化到[0,1]区间
    M = (z+1)/2
    return M

# 2. Light_Distortion：光照畸变生成
def Light_Distortion(c, embed_image):
    # 初始化光照掩码（与输入图像同形状）
    mask = np.zeros((embed_image.shape))
    mask_2d = np.zeros((embed_image.shape[2], embed_image.shape[3]))
    # 随机生成光照强度范围：a（最小）∈[0.7,0.9]，b（最大）∈[1.1,1.3]
    a = 0.7 + np.random.rand(1) * 0.2
    b = 1.1 + np.random.rand(1) * 0.2

    # 模式0：方向型光照（如从左到右/从上到下的渐变）
    if c == 0:
        # 随机选择光照方向（1-4对应上下左右）
        direction = np.random.randint(1, 5)
        # 生成一维渐变掩码（行方向）
        for i in range(embed_image.shape[2]):
            mask_2d[i, :] = -((b - a) / (mask.shape[2] - 1)) * (i - mask.shape[3]) + a
        # 旋转掩码适配不同方向
        if direction == 1:
            O = mask_2d
        elif direction == 2:
            O = np.rot90(mask_2d, 1)
        elif direction == 3:
            O = np.rot90(mask_2d, 1)
        elif direction == 4:
            O = np.rot90(mask_2d, 1)
        # 扩展到批次和通道维度
        for batch in range(embed_image.shape[0]):
            for channel in range(embed_image.shape[1]):
                mask[batch, channel, :, :] = mask_2d
    # 模式1：中心型光照（如中心亮、边缘暗，或反之）
    else:
        # 随机选择光照中心
        x = np.random.randint(0, mask.shape[2])
        y = np.random.randint(0, mask.shape[3])
        # 计算到四角的最大距离（用于归一化）
        max_len = np.max([np.sqrt(x ** 2 + y ** 2), np.sqrt((x - 255) ** 2 + y ** 2), np.sqrt(x ** 2 + (y - 255) ** 2),
                          np.sqrt((x - 255) ** 2 + (y - 255) ** 2)])
        # 生成径向渐变掩码
        for i in range(mask.shape[2]):
            for j in range(mask.shape[3]):
                mask[:, :, i, j] = np.sqrt((i - x) ** 2 + (j - y) ** 2) / max_len * (a - b) + b
        O = mask
    return O

# 3. Moire_Distortion：批量摩尔纹生成
def Moire_Distortion(embed_image):
    # 初始化摩尔纹张量（与输入图像同形状）
    Z = np.zeros((embed_image.shape))
    # 为3个通道分别生成摩尔纹（适配RGB图像）
    for i in range(3):
        # 随机参数：角度、中心坐标
        theta = np.random.randint(0,180)
        center_x = np.random.rand(1)*embed_image.shape[2]
        center_y = np.random.rand(1)*embed_image.shape[3]
        # 生成单通道摩尔纹并赋值
        M = MoireGen(embed_image.shape[2], theta, center_x, center_y)
        Z[:,i,:,:] = M
    return Z

# 五、网络层模块：ScreenShooting 与 Identity
# 1. ScreenShooting：核心失真层
class ScreenShooting(nn.Module):
    def __init__(self):
        super(ScreenShooting, self).__init__()

    def forward(self, embed_image):
        # 初始化输出张量（与输入同形状）
        noised_image = torch.zeros_like(embed_image)
        device = embed_image.device

        # 步骤1：透视变换（模拟拍摄视角偏差）
        noised_image = perspective(embed_image,device,2)

        # 步骤2：光照畸变（模拟屏幕反光/亮度不均）
        c = np.random.randint(0,2)  # 随机选择光照模式（0/1）
        L = Light_Distortion(c,embed_image)

        # 步骤3：摩尔纹畸变（模拟拍摄条纹干扰）
        Z = Moire_Distortion(embed_image)*2-1  # 归一化到[-1,1]，增强干扰幅度

        # 步骤4：融合光照+摩尔纹畸变
        Li = L.copy()  # 光照掩码
        Mo = Z.copy()  # 摩尔纹掩码
        noised_image = noised_image*torch.from_numpy(Li).to(device)*0.85 + torch.from_numpy(Mo).to(device)*0.15

        # 步骤5：添加高斯噪声（模拟传感器噪声）
        noised_image = noised_image + 0.001**0.5*torch.randn(noised_image.size()).to(device)

        return noised_image

# 2. Identity：恒等映射层
class Identity(nn.Module):

    def __init__(self):
        super(Identity, self).__init__()

    def forward(self, embed_image):
        output = embed_image
        return output
