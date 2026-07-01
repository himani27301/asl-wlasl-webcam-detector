import math
import torch
import torch.nn as nn
from torch.nn.parameter import Parameter


class GraphConvolutionAtt(nn.Module):
    def __init__(self, in_features, out_features, bias=True, num_nodes=55):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_nodes = num_nodes
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        self.att = Parameter(torch.FloatTensor(num_nodes, num_nodes))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        self.att.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x):
        support = torch.matmul(x, self.weight)
        out = torch.matmul(self.att, support)
        if self.bias is not None:
            return out + self.bias
        return out


class GCBlock(nn.Module):
    def __init__(self, features, p_dropout=0.3, num_nodes=55, is_resi=True):
        super().__init__()
        self.is_resi = is_resi
        self.gc1 = GraphConvolutionAtt(features, features, num_nodes=num_nodes)
        self.bn1 = nn.BatchNorm1d(num_nodes * features)
        self.gc2 = GraphConvolutionAtt(features, features, num_nodes=num_nodes)
        self.bn2 = nn.BatchNorm1d(num_nodes * features)
        self.drop = nn.Dropout(p_dropout)
        self.act = nn.Tanh()

    def forward(self, x):
        y = self.gc1(x)
        b, n, f = y.shape
        y = self.bn1(y.reshape(b, -1)).reshape(b, n, f)
        y = self.act(y)
        y = self.drop(y)

        y = self.gc2(y)
        b, n, f = y.shape
        y = self.bn2(y.reshape(b, -1)).reshape(b, n, f)
        y = self.act(y)
        y = self.drop(y)

        return y + x if self.is_resi else y


class GCN_muti_att(nn.Module):
    # Name kept compatible with checkpoint/model-card naming.
    def __init__(self, input_feature, hidden_feature, num_class, p_dropout, num_stage=1, is_resi=True, num_nodes=55):
        super().__init__()
        self.num_stage = num_stage
        self.gc1 = GraphConvolutionAtt(input_feature, hidden_feature, num_nodes=num_nodes)
        self.bn1 = nn.BatchNorm1d(num_nodes * hidden_feature)
        self.blocks = nn.ModuleList([
            GCBlock(hidden_feature, p_dropout=p_dropout, num_nodes=num_nodes, is_resi=is_resi)
            for _ in range(num_stage)
        ])
        self.drop = nn.Dropout(p_dropout)
        self.act = nn.Tanh()
        self.fc_out = nn.Linear(hidden_feature, num_class)

    def forward(self, x):
        y = self.gc1(x)
        b, n, f = y.shape
        y = self.bn1(y.reshape(b, -1)).reshape(b, n, f)
        y = self.act(y)
        y = self.drop(y)

        for block in self.blocks:
            y = block(y)

        out = torch.mean(y, dim=1)
        return self.fc_out(out)
