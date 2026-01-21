import torch
import torch.nn as nn
import torch.nn.functional as F

# 使⽤torch.nn中的Conv2d()搭建卷积层
conv = nn.Conv2d(in_channels=1, out_channels=3, kernel_size=3, stride=1, padding=1)
print(conv)
print(conv.weight.shape)
print(conv.bias.shape)
# 输⼊特征图，需要注意特征必须是四维，第⼀维作为batch数，即使是1也要保留
input = torch.ones(1, 1, 5, 5)
output = conv(input)
print(input.shape)
print(output.shape)

input1 = torch.ones(1 , 1 , 2 ,2)
print(input1)
sigmoid = nn.Sigmoid()
print(sigmoid(input1))

input2 = torch.randn(1 , 1 , 2 ,2)
relu = nn.ReLU()
print(relu(input2))
# 利⽤nn.LeakyReLU()构建激活函数，并且其为0.04，即ai为25，True代表in-place操作
leaky_relu = nn.LeakyReLU(0.04 , True)
print(leaky_relu(input2))

score = torch.randn(1,4)
print(score)
# 利⽤torch.nn.functional.softmax()函数，第⼆个参数表⽰按照第⼏个维度进⾏
print(F.softmax(score , 1))

# 池化主要需要两个参数，第⼀个参数代表池化区域⼤⼩，第⼆个参数表⽰步⻓
max_pool = nn.MaxPool2d(2, 2)
average_pool = nn.AvgPool2d(2, 2)
input3 = torch.randn(1 , 1 , 4 ,4)
print(input3)
# 调⽤最⼤值池化与平均值池化，可以看到size从[1, 1, 4, 4]变为了[1, 1, 2, 2]
print(max_pool(input3))
print(average_pool(input3))

# PyTorch将元素置0来实现Dropout层，第⼀个参数为置0概率，第⼆个为是否原地操作
dropout = nn.Dropout(0.5 , False)
input4 = torch.randn(2, 64, 7, 7)
print(dropout(input4))

# 使⽤BN层需要传⼊⼀个参数为num_features，即特征的通道数
bn = nn.BatchNorm2d(64)
# eps为公式中的є，momentum为均值⽅差的动量，affine为添加可学习参数
print(bn)
input5 = torch.randn(4, 64, 224, 224)
output = bn(input5)
# BN层不改变输⼊、输出的特征⼤⼩
print(output.shape)

# 定义普通卷积，默认dilation为1
conv1 = nn.Conv2d(3,256,3 , 1 ,1 , 1)
print(conv1)
# 定义dilation为2的卷积，打印卷积后会有dilation的参数
conv2 = nn.Conv2d(3,256,1,1 , 1 ,2 )
print(conv2)