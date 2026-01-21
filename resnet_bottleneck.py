import torch.nn as nn
import torch

class Bottleneck(nn.Module):
    def __init__(self, in_dim, out_dim, stride=1):
        super(Bottleneck, self).__init__()
        # ⽹路堆叠层是由1×1、3×3、1×1这3个卷积组成的，中间包含BN层
        self.bottleneck = nn.Sequential(
        nn.Conv2d(in_dim, in_dim, 1, bias=False),
        nn.BatchNorm2d(in_dim),
        nn.ReLU(inplace=True),
        nn.Conv2d(in_dim, in_dim, 3, stride, 1, bias=False),
        nn.BatchNorm2d(in_dim),
        nn.ReLU(inplace=True),
        nn.Conv2d(in_dim, out_dim, 1, bias=False),
        nn.BatchNorm2d(out_dim),
        )
        self.relu = nn.ReLU(inplace=True)
        # Downsample部分是由⼀个包含BN层的1×1卷积组成
        self.downsample = nn.Sequential(
        nn.Conv2d(in_dim, out_dim, 1, 1 , bias=False),
        nn.BatchNorm2d(out_dim),
        )
    def forward(self, x):
        identity = x
        out = self.bottleneck(x)
        identity = self.downsample(x)
        # 将identity（恒等映射）与⽹络堆叠层输出进⾏相加，并经过ReLU后输出
        out += identity
        out = self.relu(out)
        return out
# 输⼊通道数为64，输出为256，对应第⼀个卷积组的第⼀个Bottleneck
bottleneck_1_1 = Bottleneck(64, 256)
print(bottleneck_1_1)
input = torch.randn(1 , 64 , 56 , 56)
# 将输⼊送到Bottleneck结构中
output = bottleneck_1_1(input)
print(input.shape)
# 相⽐输⼊，输出的特征图分辨率没变，⽽通道数变为4倍
print(output.shape)
