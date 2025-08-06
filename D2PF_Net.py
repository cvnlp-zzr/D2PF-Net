import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import einops

from core.unet_parts import *
from torch.nn.parameter import Parameter


class sa_layer(nn.Module):
    """Constructs a Channel Spatial Group module.

    Args:
        k_size: Adaptive selection of kernel size
    """

    def __init__(self, channel,groups=64):
        super(sa_layer, self).__init__()
        self.groups = groups
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.cweight = Parameter(torch.zeros(1, channel // (2 * groups), 1, 1))
        self.cbias = Parameter(torch.ones(1, channel // (2 * groups), 1, 1))
        self.sweight = Parameter(torch.zeros(1, channel // (2 * groups), 1, 1))
        self.sbias = Parameter(torch.ones(1, channel // (2 * groups), 1, 1))

        self.sigmoid = nn.Sigmoid()
        self.gn = nn.GroupNorm(channel // (2 * groups), channel // (2 * groups))

    @staticmethod
    def channel_shuffle(x, groups):
        b, c, h, w = x.shape

        x = x.reshape(b, groups, -1, h, w)
        x = x.permute(0, 2, 1, 3, 4)

        # flatten
        x = x.reshape(b, -1, h, w)

        return x

    def forward(self, x):
        b, c, h, w = x.shape

        x = x.reshape(b * self.groups, -1, h, w)
        x_0, x_1 = x.chunk(2, dim=1)

        # channel attention
        xn = self.avg_pool(x_0)
        xn = self.cweight * xn + self.cbias
        xn = x_0 * self.sigmoid(xn)

        # spatial attention
        xs = self.gn(x_1)
        xs = self.sweight * xs + self.sbias
        xs = x_1 * self.sigmoid(xs)

        # concatenate along channel axis
        out = torch.cat([xn, xs], dim=1)
        out = out.reshape(b, -1, h, w)
        out = self.channel_shuffle(out, 2)
        return out


# DFF : decoding feature fusion
class DFF(nn.Module):
    def __init__(self, in_channel_1, in_channel_2, device):
        super(DFF, self).__init__()

        self.maxPool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_channel_1, in_channel_1 // 4, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_channel_1 // 4, in_channel_1, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

        self.conv_layer = nn.Conv2d(in_channel_2, in_channel_1, kernel_size=1, stride=1,
                                    padding=0)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.avgPool = nn.AdaptiveAvgPool2d(1)

        self.conv_layer2 = nn.Conv2d(in_channel_1 * 2, in_channel_1, kernel_size=1, stride=1, padding=0)

    def forward(self, x_up, x_down):
        x_down = self.up(x_down)
        x_down = self.conv_layer(x_down)

        x_down_gap = self.avgPool(x_down)
        x_down_gmp = self.maxPool(x_down)

        x_down_weight = torch.cat((x_down_gap, x_down_gmp), dim=1)
        x_down_weight = self.conv_layer2(x_down_weight)

        x_down_weight = self.sigmoid(self.fc2(self.relu1((self.fc1(x_down_weight)))))
        x_down = x_down.mul(x_down_weight)
        out1 = torch.cat((x_up, x_down), dim=1)
        out2 = self.conv_layer2(out1)
        out3 = self.avgPool(out2)
        out2 = out2.mul(out3)
        return x_up + out2


# CCF: cross-scale context fusion
class CCF(nn.Module):
    def __init__(self, in_channel_1,in_channel_2,device):
        super(CCF, self).__init__()

        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.sa = sa_layer(in_channel_1,groups=16)
        self.conv_1x1 = nn.Conv2d(in_channel_2 , in_channel_1, kernel_size=1, stride= 1,padding=0)
        self.conv_block = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(in_channel_1 , in_channel_1, kernel_size=1, stride= 1,padding=0),
            nn.BatchNorm2d(in_channel_1)
        )
        self.sigmoid = nn.Sigmoid()
        self.conv_layer = nn.Conv2d(2 * in_channel_1, in_channel_1, kernel_size=1, stride=1, padding=0)


    def forward(self, x_up,x_down):

        x_down = self.up(x_down)
        x_down = self.conv_1x1(x_down)
        x = x_up + x_down

        x = self.sa(x)
        x = self.conv_block(x)
        weight = self.sigmoid(x)
        x_up_weighted = x_up.mul(weight)
        x_down_weighted = x_down.mul(weight)
        out1 = torch.cat((x_up_weighted,x_down_weighted),dim=1)
        out = self.conv_layer(out1)
        return out


# MFA: multi-scale feature aggregation
class MFA(nn.Module):
    def __init__(self, channel):
        self.init__ = super(MFA, self).__init__()

        # 1x1 convolution
        self.layer1_1 = nn.Sequential(nn.Conv2d(channel, channel, kernel_size=1, stride=1, padding=0))

        # Activation function: 1x1 convolution + Sigmoid
        act_fn = nn.Sequential(self.layer1_1,nn.Sigmoid())


        # 3x3,dilation:1
        self.layer3_3_1 = nn.Conv2d(channel, channel , kernel_size=3, stride=1, padding=1)
        # 3x3,dilation:3
        self.layer3_3_3 = nn.Conv2d(channel, channel , kernel_size=3, stride=1, padding=3,dilation=3)
        # 3x3,dilation:5
        self.layer3_3_5 = nn.Conv2d(channel, channel, kernel_size=3, stride=1, padding=5, dilation=5)

        # path_1 : 3x3 + 1x1
        self.path1 = nn.Sequential(self.layer3_3_1,act_fn)
        # path_2 : 3x3 + 3x3 + 1x1
        self.path2 = nn.Sequential(self.layer3_3_1,self.layer3_3_1,act_fn)
        # path_3 : 3x3 + 3x3 + 3x3 + 1x1
        self.path3 = nn.Sequential(self.layer3_3_1, self.layer3_3_1, self.layer3_3_1,act_fn)
        # path_4 : 3x3 + (3x3,d=3) + 1x1
        self.path4 = nn.Sequential(self.layer3_3_1, self.layer3_3_3, act_fn)
        # path_5 : 3x3 + (3x3,d=3) + (3x3,d=5) + 1x1
        self.path5 = nn.Sequential(self.layer3_3_1, self.layer3_3_3,self.layer3_3_5, act_fn)

        # adjust channel number
        self.layer6 = nn.Sequential(nn.Conv2d(channel * 5, channel , kernel_size=1, stride=1, padding=0),
                                      nn.BatchNorm2d(channel), nn.ReLU())

    def forward(self, x):
        x1= self.path1(x)
        x2 = self.path2(x)
        x3 = self.path3(x)
        x4 = self.path4(x)
        x5 = self.path5(x)
        x6=torch.cat((x1,x2,x3,x4,x5),dim=1)
        out = self.layer6(x6)
        return out


class D2PF_Net(nn.Module):
    def __init__(self, n_channels, n_classes, device,bilinear=False):
        super(D2PF_Net, self).__init__()

        self.bilinear = bilinear
        self.pool = nn.MaxPool2d((2, 2))
        self.conv1 = DoubleConv(n_channels, 32)
        self.conv2 = Conv(n_channels, 64)
        self.conv3 = Conv(n_channels, 128)
        self.conv4 = Conv(n_channels, 256)

        self.down1 = Down_Cat(32, 64)
        self.down2 = Down_Cat(64, 128)
        self.down3 = Down_Cat(128, 256)
        self.down4 = Down(256, 512)


        # DFF:  decoding feature fusion
        self.dff5_2 = DFF(256, 512,device=device)
        self.dff6_2 = DFF(128, 256,device=device)
        self.dff7_2 = DFF(64, 128,device=device)
        self.dff8_2 = DFF(32, 64,device=device)

        # CCF: cross-scale context fusion
        self.ccf5 = CCF(256, 512,device=device)
        self.ccf6 = CCF(128, 256,device=device)
        self.ccf7 = CCF(64, 128,device=device)
        self.ccf8 = CCF(32, 64,device=device)


        # MFA: multi-scale feature aggregation
        self.mfa = MFA(32)

        # prediction
        self.conv_layer_to1 = nn.Conv2d(32,n_classes,kernel_size=1,padding=0,stride=1)

        # Upsample1
        self.up1 = Up(512, 256, bilinear=True)
        self.up2 = Up(256, 128, bilinear=True)
        self.up3 = Up(128, 64, bilinear=True)
        self.up4 = Up(64, 32, bilinear=True)

        # Upsample2
        self.up1_2 = Up(512, 256, bilinear=False)
        self.up2_2 = Up(256, 128, bilinear=False)
        self.up3_2 = Up(128, 64, bilinear=False)
        self.up4_2 = Up(64, 32, bilinear=False)

    def forward(self, x):

        p2 = self.pool(x)
        p3 = self.pool(p2)
        p4 = self.pool(p3)
        p2c = self.conv2(p2)       # 256*256*64
        p3c = self.conv3(p3)       # 128*128*128
        p4c = self.conv4(p4)       # 64*64 *256

        x1 = self.conv1(x)         # 512*512*32
        x2 = self.down1(x1, p2c)    # 256*256*64
        x3 = self.down2(x2, p3c)    # 128*128*128
        x4 = self.down3(x3, p4c)    # 64*64 *256
        x5 = self.down4(x4)         # 32*32*512


        x4_1 = self.ccf5(x4, x5)
        x3_1 = self.ccf6(x3, x4)
        x2_1 = self.ccf7(x2, x3)
        x1_1 = self.ccf8(x1, x2)


        x6 = self.up1(x5, x4_1)
        x7 = self.up2(x6, x3_1)
        x8 = self.up3(x7, x2_1)
        x9 = self.up4(x8, x1_1)


        x4_2 = self.dff5_2(x4,x5)
        x6_2 = self.up1_2(x5,x4_2)


        x3_2 = self.dff6_2(x3, x6_2)
        x7_2 = self.up2_2(x6_2,x3_2)

        x2_2 = self.dff7_2(x2,x7_2)
        x8_2 = self.up3_2(x7_2,x2_2)

        x1_2 = self.dff8_2(x1,x8_2)
        x9_2 = self.up4_2(x8_2,x1_2)

        # element-wise addition
        out = x9 + x9_2

        # mfa
        out = self.mfa(out)

        # adjust channel
        out_final = self.conv_layer_to1(out)
        out_dp = self.conv_layer_to1(x9)
        out_op = self.conv_layer_to1(x9_2)

        return out_final,out_dp,out_op
