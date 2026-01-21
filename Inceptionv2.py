import torch
import torch.nn as nn
import torch.nn.functional as F


# 构建基础的卷积模块，与Inception v1的基础模块相⽐，增加了BN层
class BasicConv2(nn.Module):
    def __init__(self , in_channels, out_channels, kernel_size, padding=0):
        super(BasicConv2, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn = nn.BatchNorm2d ( out_channels, eps=0.001 )
    def forward ( self, x ) :
        x = self.conv ( x )
        x = self.bn ( x )
        return F.relu ( x, inplace=True )

class Inceptionv2(nn.Module):
    def __init__( self ):
        super(Inceptionv2, self).__init__()
        # 对应1x1卷积分⽀
        self.branch1 = BasicConv2 ( 192, 96, 1, 0 )
        # 对应1x1卷积与3x3卷积分⽀
        self.branch2 = nn.Sequential (
            BasicConv2 ( 192, 48, 1, 0 ),
            BasicConv2 ( 48, 64, 3, 1 )
        )
        # 对应1x1卷积、3x3卷积与3x3卷积分⽀
        self.branch3 = nn.Sequential (
            BasicConv2 ( 192, 64, 1, 0 ),
            BasicConv2 ( 64, 96, 3, 1 ),
            BasicConv2 ( 96, 96, 3, 1 )
        )
        # 对应3x3平均池化与1x1卷积分⽀
        self.branch4 = nn.Sequential (
            nn.AvgPool2d ( 3, stride=1, padding=1, count_include_pad=False ),
            BasicConv2 ( 192, 64, 1, 0 )
        )

        # 前向过程，将4个分⽀进⾏torch.cat()拼接起来
    def forward ( self, x ) :
        x0 = self.branch1 ( x )
        x1 = self.branch2 ( x )
        x2 = self.branch3 ( x )
        x3 = self.branch4 ( x )
        out = torch.cat ( (x0, x1, x2, x3), 1 )
        return out
net_inception = Inceptionv2()
print(net_inception)
input = torch.randn(1, 192, 32, 32)
print(input.shape)
# 将输⼊传⼊实例的⽹络
output = net_inception(input)
# 输出特征图的通道数为：96+64+96+64=320
print(output.shape)
