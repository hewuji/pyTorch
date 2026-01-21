import torch.nn as nn
import torch
import torch.nn.functional as F

# 实现⼀个Bottleneck的类，初始化需要输⼊通道数与GrowthRate这两个参数
class Bottleneck(nn.Module):
    def __init__(self, in_Channels, growthRate):
        super(Bottleneck, self).__init__()
        # 通常1×1卷积的通道数为GrowthRate的4倍
        inter_channels = 4 * growthRate
        self.bn1 = nn.BatchNorm2d(in_Channels)
        self.conv1 = nn.Conv2d(in_Channels, inter_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(inter_channels)
        self.conv2 = nn.Conv2d(inter_channels, growthRate, kernel_size=3, stride=1, padding=1, bias=False)
    def forward ( self, x ) :
        out = self.conv1 ( F.relu ( self.bn1 ( x ) ) )
        out = self.conv2 ( F.relu ( self.bn2 ( out ) ) )
        # 将输⼊x同计算的结果out进⾏通道拼接
        out = torch.cat ( (x, out), 1 )
        return out
class Denseblock(nn.Module):
    def __init__(self, in_channels, growthRate, in_DenseBlocks):
        super(Denseblock, self).__init__()
        layers = []
        # 将每⼀个Bottleneck利⽤nn.Sequential()整合起来，输⼊通道数需要线性增⻓
        for i in range(int(in_DenseBlocks)):
            layers.append(Bottleneck(in_channels, growthRate))
            in_channels += growthRate
            self.denseblock = nn.Sequential(*layers)
    def forward(self, x):
        return self.denseblock(x)
# 实例化DenseBlock，包含了6个Bottleneck
denseblock = Denseblock(64, 32, 6)
print(denseblock)
input = torch.randn(1, 64, 256, 256)
# 将输⼊传⼊denseblock结构中
output = denseblock(input)
# 输出的通道数为：224+32=64+32×6=256
print(output.shape)