# -*- coding: utf-8 -*-


import torch
import numpy as np
from sympy.physics.units import time
from tensorboardX import SummaryWriter
import visdom

# --- 准备工作 ---
# 确保 visdom 服务器正在运行！
# 在您的终端中运行: python -m visdom.server
# 然后在浏览器中打开 http://localhost:8097

# --- 1. TensorBoardX 部分 ---

print("--- TensorBoardX 示例 ---")
# 创建 writer 对象，日志将保存在 'logs/visualization_example' 目录下
writer = SummaryWriter('logs/visualization_example')

# 模拟一个训练循环
print("模拟训练循环，生成 TensorBoard 日志...")
for total_iter in range(100):
    # 模拟损失值（通常由 model 和 loss_function 计算得出）
    # loss.item() 是从0维张量中获取Python数值的正确方法
    total_loss = torch.tensor(np.exp(-total_iter / 100.0)) # 模拟总损失
    rpn_loss = total_loss / 2.0  # 模拟另一个损失分量

    # 使用 writer.add_scalar() 添加标量数据（曲线）
    # 标签格式 'group/name' 会在 TensorBoard 中创建分组
    writer.add_scalar('loss/total_loss', total_loss.item(), total_iter)
    writer.add_scalar('loss/rpn_loss', rpn_loss.item(), total_iter)

# 关闭 writer
writer.close()
print("TensorBoard 日志已写入 'logs/visualization_example'")
print("请在终端中运行以下命令来查看:")
print("tensorboard --logdir=logs/visualization_example")
print("-" * 25)


# --- 2. Visdom 部分 ---

print("\n--- Visdom 示例 ---")
try:
    # 创建visdom客户端，使用默认端口8097，环境(env)为'main_demo'
    # 环境的作用是对可视化的空间进行分区，避免不同项目的图表混在一起
    vis = visdom.Visdom(env='main_demo')

    # 检查服务器连接状态
    assert vis.check_connection(), "Visdom服务器未连接。请先在终端运行 'python -m visdom.server'"

    print("Visdom 连接成功。")

    # 1. 使用 text() 函数显示文本
    # win 参数是窗口(pane)的唯一标识符
    vis.text('第一个 Visdom 文本窗口!', win='text1', opts={'title': '文本窗口1'})
    # 使用 append=True 来追加内容，否则会覆盖之前的内容
    vis.text('你好, PyTorch!', win='text1', append=True)

    # 2. 使用 line() 函数绘制曲线
    # 先生成所有数据点，然后一次性绘制，效率更高
    x_coords = torch.arange(0, 20, 0.1)
    y_coords = -x_coords**2 + 20 * x_coords + 1
    vis.line(Y=y_coords, X=x_coords,
            win='loss_curve', # 给这个窗口命名为 'loss_curve'
            opts={'title': 'y = -x^2 + 20x + 1', 'xlabel': 'x', 'ylabel': 'y'})

    # 演示使用 update='append' 逐点更新
    # 注意: X 和 Y 必须是包含单个元素的张量或列表
    for i in range(20):
        # *** 修正了缩进错误 ***
        vis.line(X=[i], Y=[np.sin(i) * 10 + 50], # 绘制另一条曲线
                win='realtime_update', # 在一个新窗口中
                update='append',
                opts={'title': '实时更新示例'})
        time.sleep(0.1) # 减慢更新速度以便观察


    # 图片张量形状为 (C, H, W)，例如 (3, 256, 256)
    random_image = torch.randn(3, 256, 256)
    vis.image(random_image, win='random_image', opts={'title': '随机噪声图'})

    print("Visdom 示例已发送，请检查浏览器窗口。")

except (ConnectionError, AssertionError) as e:
    print(f"错误: {e}")
    print("请确保 Visdom 服务器正在运行，命令: python -m visdom.server")
