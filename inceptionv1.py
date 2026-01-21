import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Sequential


# 定义⼀个包含conv与ReLU的基础卷积类
class BasicConv(nn.Module):
    def __init__( self ,in_channels, out_channels, kernel_size, padding=0):
        super (BasicConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
    def forward(self, x):
        x = self.conv(x)
        return F.relu(x, inplace=True)
# Inceptionv1的类，初始化时需要提供各个⼦模块的通道数⼤⼩
class Inceptionv1(nn.Module):
    def __init__( self , in_dim, hid_1_1, hid_2_1, hid_2_3, hid_3_1, out_3_5, out_4_1):
        super(Inceptionv1, self).__init__()
        # 下⾯分别是4个⼦模块各⾃的⽹络定义
        # 第⼀个分⽀，使⽤1×1卷积，输出通道数为64
        self.branch1x1 = BasicConv(in_dim, hid_1_1, kernel_size=1)
        # 第⼆个分⽀，使⽤1×1卷积与3×3卷积，输出通道数为64
        self.branch3x3 = Sequential(
            BasicConv( in_dim, hid_2_1, kernel_size = 1 ),
            BasicConv( hid_2_1, hid_2_3, kernel_size = 3, padding=1 )
        )
        # 第三个分⽀，使⽤1×1卷积与5×5卷积，输出通道数为96
        self.branch5x5 = nn.Sequential (
            BasicConv( in_dim, hid_3_1, kernel_size = 1 ),
            BasicConv( hid_3_1, out_3_5, kernel_size = 5, padding=2 )
        )
        # 第四个分⽀，使⽤最⼤值池化3×3与1×1卷积，输出通道数为32
        self.branch_pool = nn.Sequential (
            nn.MaxPool2d ( kernel_size = 3, stride=1, padding=1 ),
            BasicConv( in_dim, out_4_1, kernel_size = 1 )
        )
    def forward ( self, x ) :
        b1 = self.branch1x1 ( x )
        b2 = self.branch3x3 ( x )
        b3 = self.branch5x5 ( x )
        b4 = self.branch_pool ( x )
        # 将这四个⼦模块沿着通道⽅向进⾏拼接
        output = torch.cat ( (b1, b2, b3, b4), dim=1 )
        return output
net_inceptionv1 = Inceptionv1(3, 64, 32, 64, 64, 96, 32)
print(net_inceptionv1)
input = torch.randn(1, 3, 256, 256)
print(f"Input shape: {input.shape}")
output = net_inceptionv1(input)
# 输出的通道数是输⼊通道数的和，即256=64+64+96+32
print(f"Output shape: {output.shape}")
