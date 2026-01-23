import torch.nn as nn
import torch.nn.functional as F
import math
import torch


# ResNet的基本Bottleneck类
class Bottleneck(nn.Module):
    # 通道倍增数
    expansion = 4
    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()

        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_planes, planes , kernel_size=1, stride = stride,  bias=False) ,
            nn.BatchNorm2d(planes) ,
            nn.ReLU(inplace=True) ,
            nn.Conv2d(planes, planes, 3, stride = 1, padding = 1, bias=False),
            nn.BatchNorm2d ( planes ),
            nn.ReLU ( inplace=True ),
            nn.Conv2d ( planes, self.expansion * planes, 1, bias=False ),
            nn.BatchNorm2d ( self.expansion * planes ),
        )
        self.relu = nn.ReLU ( inplace=True )
        self.downsample = downsample

    def forward ( self, x ) :
        identity = x
        out = self.bottleneck ( x )
        if self.downsample is not None :
            identity = self.downsample ( x )
        out += identity
        out = self.relu ( out )
        return out
# FPN的类，初始化需要⼀个list，代表ResNet每⼀个阶段的Bottleneck的数量
class FPN(nn.Module):
    def __init__(self, layers):
        super(FPN, self).__init__()
        self.in_planes = 64
        # 处理输⼊的C1模块
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.max_pool = nn.MaxPool2d(3, 2, 1)
        # 搭建⾃下⽽上的C2、C3、C4、C5
        self.layer1 = self._make_layer(64, layers[0])
        self.layer2 = self._make_layer(128, layers[1], 2)
        self.layer3 = self._make_layer(256, layers[2], 2)
        self.layer4 = self._make_layer(512, layers[3], 2)
        # 对C5减少通道数，得到 P5
        self.top_layer = nn.Conv2d(2048, 256, 1, 1, 0)
        # 3×3卷积融合特征
        self.smooth1 = nn.Conv2d(256, 256, 3, 1, 1)
        self.smooth2 = nn.Conv2d(256, 256, 3, 1, 1)
        self.smooth3 = nn.Conv2d(256, 256, 3, 1, 1)
        # 横向连接，保证通道数相同
        self.lat_layer1 = nn.Conv2d(1024, 256, 1, 1, 0)
        self.lat_layer2 = nn.Conv2d( 512, 256, 1, 1, 0)
        self.lat_layer3 = nn.Conv2d( 256, 256, 1, 1, 0)
    # 构建C2到C5，注意区分stride值为1和2的情况
    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_planes != Bottleneck.expansion * planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_planes, Bottleneck.expansion * planes, 1,
                stride, bias=False),
                nn.BatchNorm2d(Bottleneck.expansion * planes)
                )
        layers = []
        layers.append(Bottleneck(self.in_planes, planes, stride, downsample))
        self.in_planes = planes * Bottleneck.expansion
        for i in range(1, blocks):
            layers.append(Bottleneck(self.in_planes, planes))
        return nn.Sequential(*layers)
    # ⾃上⽽下的上采样模块
    def _upsample_add(self, x, y):
        _,_,H,W = y.shape
        return F.interpolate(x, size=(H,W), mode='bilinear') + y
    def forward(self, x):
        # ⾃下⽽上
        c1 = self.max_pool(self.relu(self.bn1(self.conv1(x))))
        c2 = self.layer1(c1)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        # ⾃上⽽下
        p5 = self.top_layer(c5)
        p4 = self._upsample_add(p5, self.lat_layer1(c4))
        p3 = self._upsample_add(p4, self.lat_layer2(c3))
        p2 = self._upsample_add(p3, self.lat_layer3(c2))
        # 卷积融合，平滑处理
        p4 = self.smooth1(p4)
        p3 = self.smooth2(p3)
        p2 = self.smooth3(p2)
        return p2, p3, p4, p5
if __name__ == '__main__':
    net_fpn = FPN([3, 4, 6, 3])
    # 查看FPN的第⼀个卷积层
    print(net_fpn.conv1)
    # 查看FPN的第⼀个bn层
    print(net_fpn.bn1)
    # 查看FPN的第⼀个ReLU层
    print(net_fpn.relu)
    # 查看FPN的第⼀个最大池化层
    print(net_fpn.max_pool)
    # 查看FPN的第⼀个layer，即前⾯的C2，包含了3个Bottleneck
    print(net_fpn.layer1)
    # 1×1的卷积，以得到P5
    print(net_fpn.top_layer)
    # 对P4进⾏平滑的卷积层
    print(net_fpn.smooth1)
    # 对C4进⾏横向处理的卷积层
    print(net_fpn.lat_layer1)
    input = torch.randn(1, 3, 224, 224)

    output =net_fpn(input)
    print(output[0].shape)
    print(output[1].shape)
    print(output[2].shape)
    print(output[3].shape)
    print(net_fpn.forward(input))