# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torchvision import datasets, transforms, models
from torch.utils.data import Dataset, DataLoader


# ⾸先建⽴⼀个全连接的⼦module，继承nn.Module
class Linear ( nn.Module ) :
    def __init__ ( self, in_dim, out_dim ) :
        super ( Linear, self ).__init__ ()
        self.w = nn.Parameter ( torch.randn ( in_dim, out_dim ) )
        self.b = nn.Parameter ( torch.randn ( out_dim ) )

    def forward ( self, x ) :
        x = x.matmul ( self.w )
        # 使用广播机制，无需手动 expand_as
        y = x + self.b
        return y


# 构建感知机类，继承nn.Module，并调⽤了Linear的⼦module
class Perception ( nn.Module ) :
    def __init__ ( self, in_dim, hid_dim, out_dim ) :
        super ( Perception, self ).__init__ ()
        self.layer1 = nn.Linear ( in_dim, hid_dim )
        self.layer2 = nn.Linear ( hid_dim, out_dim )

    def forward ( self, x ) :
        x = self.layer1 ( x )
        y = torch.sigmoid ( x )
        y = self.layer2 ( y )
        y = torch.sigmoid ( y )
        return y


# 三层感知机
class MLP ( nn.Module ) :
    def __init__ ( self, in_dim, hid_dim1, hid_dim2, out_dim ) :
        super ( MLP, self ).__init__ ()
        self.layer = nn.Sequential (
            Linear ( in_dim, hid_dim1 ),
            nn.ReLU (),
            Linear ( hid_dim1, hid_dim2 ),
            nn.ReLU (),
            Linear ( hid_dim2, out_dim )
        )

    def forward ( self, x ) :
        x = self.layer ( x )
        return x


# 数据集
class m_date ( Dataset ) :
    def __init__ ( self, transform=None ) :
        self.transform = transform
        self.data = torch.randn ( 100, 1, 28, 28 )
        self.labels = torch.randint ( 0, 10, (100,) )

    def __len__ ( self ) :
        return len ( self.data )

    def __getitem__ ( self, id ) :
        image = self.data[id]
        label = self.labels[id]

        if self.transform :
            image = self.transform ( image )

        return image, label


if __name__ == '__main__' :
    # 定义图像尺寸变量，方便统一修改
    IMG_SIZE = 32
    FLATTENED_SIZE = IMG_SIZE * IMG_SIZE

    # 实例化模型时，使用变换后的图像尺寸
    model = MLP ( FLATTENED_SIZE, 300, 200, 10 )
    print ( "模型结构:" )
    print ( model )

    optimizer = optim.SGD ( params=model.parameters (), lr=0.01 )

    # 同样使用32x32的尺寸进行单次前向传播演示，以保持一致性
    data_sample = torch.randn ( 10, 1, IMG_SIZE, IMG_SIZE )
    output = model ( data_sample.view ( 10, -1 ) )  # 展平为 (10, 1024)

    label = torch.Tensor ( [1, 0, 4, 7, 9, 3, 4, 5, 3, 2] ).long ()
    print ( "\n标签示例:", label )

    criterion = nn.CrossEntropyLoss ()
    loss = criterion ( output, label )
    print ( f"\n计算损失: {loss.item ()}" )

    optimizer.zero_grad ()
    loss.backward ()
    optimizer.step ()
    print ( "已完成一次优化步骤 (backward + step)。" )

    print ( "\n加载预训练的VGG16模型..." )
    try :
        vgg = models.vgg16 ( weights='IMAGENET1K_V1' )
    except Exception as e :
        print ( f"加载预训练权重失败，可能需要更新torchvision库或检查网络连接。错误: {e}" )
        vgg = models.vgg16 ( weights=None )

    print ( f"VGG16特征层数量: {len ( vgg.features )}" )
    print ( f"VGG16分类层数量: {len ( vgg.classifier )}" )
    print ( "VGG16分类层最后一层:", vgg.classifier[-1] )
    print ( "从第24层开始的特征层:", vgg.features[24 :] )
    for i, layer in enumerate ( vgg.features ) :
        if i < 10 :
            for p in layer.parameters () :
                p.requires_grad = False
    print ( "VGG16模型前10个特征层已被冻结，不参与梯度更新。" )
    torch.save ( {
        'model' : model.state_dict (),
        'optimizer' : optimizer.state_dict (),
    }, 'model_path.pth' )
    print ( "\n模型和优化器状态已保存至 'model_path.pth'" )

    # 数据变换，将图像尺寸调整为 IMG_SIZE
    tensor_transforms = transforms.Compose ( [
        transforms.Resize ( IMG_SIZE ),
        transforms.Normalize ( [0.5], [0.5] )
    ] )

    dataset = m_date ( transform=tensor_transforms )
    dataloader = DataLoader ( dataset, batch_size=4, shuffle=True, num_workers=0 )

    print ( "\n开始遍历DataLoader..." )

    for i, (images, labels) in enumerate ( dataloader ) :
        # 展平图像以输入MLP
        images_flattened = images.view ( images.shape[0], -1 )

        model.train ()
        optimizer.zero_grad ()
        outputs = model ( images_flattened )
        loss = criterion ( outputs, labels )
        loss.backward ()
        optimizer.step ()

        if i < 3 :
            print ( f"批次 {i + 1}:" )
            print ( f"  - 图像数据形状: {images.shape}" )  # torch.Size([4, 1, 32, 32])
            print ( f"  - 展平后形状: {images_flattened.shape}" )  # torch.Size([4, 1024])
            print ( f"  - 标签: {labels}" )

    print ( "\nDataLoader遍历完成。" )