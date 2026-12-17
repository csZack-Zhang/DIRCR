from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from .network_utils import (
    Classifier, 
    ResBlock, 
    ConvNormAct, 
    convert_to_rpm_matrix_v9,
)


class CroAttention(nn.Module):
    def __init__(
        self,
        in_planes,
        dropout = 0.1,
        num_heads = 8
    ): 
        super().__init__()
        self.q = nn.Linear(in_planes, in_planes)
        self.kv = nn.Linear(in_planes, in_planes*2)
        self.num_heads=num_heads
        self.head_dim=in_planes//num_heads
        self.m = nn.Linear(in_planes, in_planes)
        self.drop = nn.Dropout(dropout)
    
    def forward(self, x1, x2):
        b,t,l,c = x1.shape
        shortcut = x1
        q = F.normalize(self.q(x1).reshape(b, t, l, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4), dim=-1)
        k, v = self.kv(x2).reshape(b, t, l, self.num_heads*2, self.head_dim).permute(0, 1, 3, 2, 4).chunk(2, dim=2)
        k, v = F.normalize(k, dim=-1), F.normalize(v, dim=-1)

        atten = self.drop(q @ k.transpose(-2, -1))
        atten = F.softmax(atten / math.sqrt(self.head_dim), dim=-1)
        x = (atten @ v)

        x = self.m(x.permute(0,1,3,2,4).reshape(b,t,l,c))+shortcut
        return x

class PredictiveReasoningBlock(nn.Module):

    def __init__(
        self, 
        in_planes, 
        ou_planes, 
        downsample, 
        stride = 1, 
        dropout = 0.0, 
        num_contexts = 8
    ):

        super().__init__()

        self.stride = stride

        md_planes = ou_planes*4
        self.pconv1 = ConvNormAct(in_planes, in_planes, (2, 1))
        self.pconv2 = ConvNormAct(in_planes, in_planes, (2, 1))
        self.pconv3 = ConvNormAct(in_planes, in_planes, (2, 1))
        self.lp1 = nn.Linear(in_planes, in_planes*2)
        self.lp2 = nn.Linear(in_planes, in_planes)
        self.m = nn.Linear(in_planes, in_planes)
        self.conv = nn.Sequential(ConvNormAct(9, 9*4, 3, 1, activate=True), ConvNormAct(9*4, 9, 3, 1, activate=True))

        self.pconv = ConvNormAct(in_planes, in_planes, (8, 1))
        self.conv1 = ConvNormAct(in_planes, md_planes, 3, 1)
        self.conv2 = ConvNormAct(md_planes, ou_planes, 3, 1)

        self.atten1 = CroAttention(in_planes)
        self.atten2 = CroAttention(in_planes)
        self.atten3 = CroAttention(in_planes)
        self.drop = nn.Dropout(dropout) if dropout > .0 else nn.Identity()

        self.downsample = downsample

    def forward(self, x, return_groups: bool = False):
        
        b, c, t, l = x.size()
        x = x.permute(0,2,3,1)
        g, x = self.lp1(x).chunk(2, dim=-1)
        x = x.permute(0,3,1,2)
        g = self.m(self.conv(g))

        c1, t1 = x[:,:,:2], x[:,:,2:3]
        p1 = self.pconv1(c1)
        e1 = F.relu(t1) - p1

        c2, t2 = x[:,:,3:5], x[:,:,5:6]
        p2 = self.pconv1(c2)
        e2 = F.relu(t2) - p2

        c3, t3 = x[:,:,6:8], x[:,:,8:]
        p3 = self.pconv1(c3)
        e3 = F.relu(t3) - p3
        
        out = torch.cat((c1, e1, c2, e2, c3, e3), dim=2).permute(0,2,3,1)

        p = self.pconv(x[:,:,:t-1])
        e = F.relu(x[:,:,t-1:]) - p
        out2 = torch.cat((x[:,:,:t-1], e), dim=2).permute(0,2,3,1)

        out = self.atten1(out, out2)
        out2 = self.atten2(out2, out)
        out = self.atten3(out+out2, out+out2)
        out = self.lp2(F.gelu(g)*out).permute(0,3,1,2)

        out = self.conv1(out)
        out = self.conv2(out)
        out = self.drop(out)
        identity = self.downsample(x)
        out = out + identity
        if return_groups:
            g1 = torch.cat([c1, e1], dim=2).mean(dim=(2, 3))
            g2 = torch.cat([c2, e2], dim=2).mean(dim=(2, 3))
            g3 = torch.cat([c3, e3], dim=2).mean(dim=(2, 3))
            return out, (g1, g2, g3)
        
        return out

class PredRNet(nn.Module):

    def __init__(self, num_filters=32, block_drop=0.0, classifier_drop=0.0, 
                 classifier_hidreduce=1.0, in_channels=1, num_classes=8, 
                 num_extra_stages=1, reasoning_block=PredictiveReasoningBlock,
                 num_contexts=8):

        super().__init__()

        channels = [num_filters, num_filters*2, num_filters*3, num_filters*4]
        strides = [2, 2, 2, 2]

        # -------------------------------------------------------------------
        # frame encoder 

        self.in_planes = in_channels

        for l in range(len(strides)):
            setattr(
                self, "res"+str(l), 
                self._make_layer(
                    channels[l], stride=strides[l], 
                    block=ResBlock, dropout=block_drop,
                )
            )
        # -------------------------------------------------------------------

        

        # -------------------------------------------------------------------
        # predictive coding 
        self.num_extra_stages = num_extra_stages
        self.num_contexts = num_contexts
        self.in_planes = 32
        self.channel_reducer = ConvNormAct(channels[-1], self.in_planes, 1, 0, activate=False)    

        for l in range(num_extra_stages):
            setattr(
                self, "prb"+str(l), 
                self._make_layer(
                    self.in_planes, stride = 1, 
                    block = reasoning_block, 
                    dropout = block_drop
                )
            )
        # -------------------------------------------------------------------

        self.featr_dims = 1024

        self.classifier = Classifier(
            self.featr_dims, 1, 
            norm_layer = nn.BatchNorm1d, 
            dropout = classifier_drop, 
            hidreduce = classifier_hidreduce
        )


        
        self.in_channels = in_channels
        self.ou_channels = num_classes


    def _make_layer(self, planes, stride, dropout, block, downsample=True):
        if downsample and block == ResBlock:
            downsample = nn.Sequential(
                nn.AvgPool2d(kernel_size = 2, stride = stride) if stride != 1 else nn.Identity(),
                ConvNormAct(self.in_planes, planes, 1, 0, activate = False, stride=1),
            )
        elif downsample and (block == PredictiveReasoningBlock or type(block) == partial):
            downsample = ConvNormAct(self.in_planes, planes, 1, 0, activate = False)
        else:
            downsample = nn.Identity()

        if block == PredictiveReasoningBlock or type(block) == partial:
            stage = block(self.in_planes, planes, downsample, stride = stride, 
                          dropout = dropout, num_contexts = self.num_contexts)
        elif block == ResBlock:
            stage = block(self.in_planes, planes, downsample, stride = stride, dropout = dropout)

        self.in_planes = planes

        return stage

    def forward(self, x, return_groups: bool = False):
        # A) Frame encoder (same as original implementation)
        # Reshape for single-channel input: [B, N, H, W] → [B*N, 1, H, W]
        b, n, h, w = x.size()
        x = x.reshape(b * n, 1, h, w)
    
        # Pass through 4 residual blocks
        for l in range(4):
            x = getattr(self, "res" + str(l))(x)
    
        # Reduce channel dimension using channel reducer layer
        x = self.channel_reducer(x)

        # B) Reshape to [B*Nc, C, 9, L], where Nc = number of candidates (8)
        _, c, h5, w5 = x.size()
    
        x = convert_to_rpm_matrix_v9(x, b, h5, w5)
    
        # Reshape and permute dimensions to match PRB input requirements
        # [B*Nc, (num_contexts+1), H5*W5, C] → [B*Nc, C, 9, L]
        x = x.reshape(b * self.ou_channels, self.num_contexts + 1, -1, h5 * w5)
        x = x.permute(0, 2, 1, 3)  # Final shape: [B*Nc, C, 9, L]

        # C) Pass through K PRB (Progressive Relation Block) layers; return groups if required
        groups = None  # To store group-level representations from the last PRB
        for i in range(self.num_extra_stages):
            # Get current PRB layer by name (e.g., "prb0", "prb1")
            prb = getattr(self, "prb" + str(i))
        
            # For the last PRB layer: return group representations if return_groups is True
            if return_groups and (i == self.num_extra_stages - 1):
                # groups: tuple (g1, g2, g3), each with shape [B*Nc, C]
                x, groups = prb(x, return_groups=True)
            else:
                # Standard forward pass (no group return)
                x = prb(x)

        # D) Classification branch (same as original implementation)
        # Reshape to [B, Nc, Features] for adaptive pooling
        x_cls = x.reshape(b, self.ou_channels, -1)
    
        # Apply adaptive average pooling to fixed feature dimension
        x_cls = F.adaptive_avg_pool1d(x_cls, self.featr_dims)
    
        # Reshape to [B*Nc, Fixed_Feature_Dim] for classifier input
        x_cls = x_cls.reshape(b * self.ou_channels, self.featr_dims)
    
        # Pass through classifier and reshape to [B, Nc] (logits per candidate)
        logits = self.classifier(x_cls).view(b, self.ou_channels)  # Final shape: [B, Nc]

        # Return logits (and group representations if requested)
        return (logits, groups) if return_groups else logits
    

def predrnet_raven(**kwargs):
    return PredRNet(**kwargs, num_contexts=8)
