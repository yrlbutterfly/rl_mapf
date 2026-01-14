import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp.autocast_mode import autocast

from alg_parameters import *


def normalized_columns_initializer(weights, std=1.0):
    """weight initializer"""
    out = torch.randn(weights.size())
    out *= std / torch.sqrt(out.pow(2).sum(1).expand_as(out))
    return out


def weights_init(m):
    """initialize weights"""
    class_name = m.__class__.__name__
    if class_name.find('Conv') != -1:
        weight_shape = list(m.weight.data.size())
        fan_in = np.prod(weight_shape[1:4])
        fan_out = np.prod(weight_shape[2:4]) * weight_shape[0]
        w_bound = np.sqrt(6. / (fan_in + fan_out))
        m.weight.data.uniform_(-w_bound, w_bound)
        m.bias.data.fill_(0)
    elif class_name.find('Linear') != -1:
        weight_shape = list(m.weight.data.size())
        fan_in = weight_shape[1]
        fan_out = weight_shape[0]
        w_bound = np.sqrt(6. / (fan_in + fan_out))
        m.weight.data.uniform_(-w_bound, w_bound)
        if m.bias is not None:
            m.bias.data.fill_(0)


class MAPFNet(nn.Module):
    """network with transformer-based communication mechanism"""

    def __init__(self):
        """initialization"""
        super(MAPFNet, self).__init__()
        # 11 *11
        self.conv1 = nn.Conv2d(NetParameters.NUM_CHANNEL, NetParameters.NET_SIZE // 4, 3, 1, 1)
        self.conv1a = nn.Conv2d(NetParameters.NET_SIZE // 4, NetParameters.NET_SIZE // 4, 3, 1, 1)
        self.conv1b = nn.Conv2d(NetParameters.NET_SIZE // 4, NetParameters.NET_SIZE // 4, 3, 1, 1)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(NetParameters.NET_SIZE // 4, NetParameters.NET_SIZE // 2, 3, 1, 1)
        self.conv2a = nn.Conv2d(NetParameters.NET_SIZE // 2, NetParameters.NET_SIZE // 2, 3, 1, 1)
        self.conv2b = nn.Conv2d(NetParameters.NET_SIZE // 2, NetParameters.NET_SIZE // 2, 3, 1, 1)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(NetParameters.NET_SIZE // 2, NetParameters.NET_SIZE - NetParameters.GOAL_REPR_SIZE, 2,
                               1, 0)
        # self.fully_connected_1 = nn.Linear(NetParameters.VECTOR_LEN, NetParameters.GOAL_REPR_SIZE)
        self.fully_connected_2 = nn.Linear(NetParameters.NET_SIZE, NetParameters.NET_SIZE)
        self.fully_connected_3 = nn.Linear(NetParameters.NET_SIZE, NetParameters.NET_SIZE)
        self.lstm_memory = nn.LSTMCell(input_size=NetParameters.NET_SIZE, hidden_size=NetParameters.NET_SIZE // 2)

        # output heads
        self.fully_connected_4 = nn.Linear(NetParameters.NET_SIZE + NetParameters.NET_SIZE // 2, # change
                                           NetParameters.NET_SIZE)

        # 连续动作策略头
        if EnvParameters.CONTINUOUS_ACTIONS:
            # 连续动作：输出均值和对数标准差
            self.policy_mean_layer = nn.Linear(NetParameters.NET_SIZE, EnvParameters.ACTION_DIM)
            self.policy_logstd_layer = nn.Linear(NetParameters.NET_SIZE, EnvParameters.ACTION_DIM)
            # 初始化对数标准差为LOG_STD_INIT
            self.policy_logstd_layer.weight.data.fill_(0.0)
            self.policy_logstd_layer.bias.data.fill_(TrainingParameters.LOG_STD_INIT)
        else:
            # 离散动作：保持原有策略头
            self.policy_layer = nn.Linear(NetParameters.NET_SIZE, EnvParameters.N_ACTIONS)
            self.softmax_layer = nn.Softmax(dim=-1)

        self.value_layer = nn.Linear(NetParameters.NET_SIZE, 1)
        self.blocking_layer = nn.Linear(NetParameters.NET_SIZE, 1)

        self.apply(weights_init)

    @autocast('cuda')
    def forward(self, obs, input_state=None):
        """run neural network"""
        num_agent = obs.shape[1]
        obs = torch.reshape(obs, (-1,  NetParameters.NUM_CHANNEL, EnvParameters.FOV_SIZE, EnvParameters.FOV_SIZE))

        # matrix input
        x_1 = F.relu(self.conv1(obs))
        x_1 = F.relu(self.conv1a(x_1))
        x_1 = F.relu(self.conv1b(x_1))
        x_1 = self.pool1(x_1)

        x_1 = F.relu(self.conv2(x_1))
        x_1 = F.relu(self.conv2a(x_1))
        x_1 = F.relu(self.conv2b(x_1))
        x_1 = self.pool2(x_1)
        x_1 = self.conv3(x_1)
        x_1 = F.relu(x_1.view(x_1.size(0), -1))

        h1 = F.relu(self.fully_connected_2(x_1))
        h1 = self.fully_connected_3(h1)
        h2 = F.relu(h1 + x_1)
        # LSTM cell
        if input_state is None:
            batch_size = h2.size(0)
            # Initialize hidden state and cell state with zeros
            h_0 = torch.zeros(batch_size, self.lstm_memory.hidden_size, device=h2.device)
            c_0 = torch.zeros(batch_size, self.lstm_memory.hidden_size, device=h2.device)
            input_state = (h_0, c_0)
        else:
            # 确保input_state是torch张量，并且数据类型匹配
            h_state, c_state = input_state
            if isinstance(h_state, np.ndarray):
                h_state = torch.from_numpy(h_state).float().to(h2.device)
            if isinstance(c_state, np.ndarray):
                c_state = torch.from_numpy(c_state).float().to(h2.device)
            input_state = (h_state, c_state)

        memories, memory_c = self.lstm_memory(h2, input_state)
        output_state = (memories, memory_c)
        memories = torch.reshape(memories, (-1, NetParameters.NET_SIZE // 2))
        h2 = torch.reshape(h2, (-1, NetParameters.NET_SIZE))


        c1 = torch.cat([memories, h2], -1)
        c1 = F.relu(self.fully_connected_4(c1))

        if EnvParameters.CONTINUOUS_ACTIONS:
            # 连续动作：输出高斯分布的参数
            policy_mean = self.policy_mean_layer(c1)
            policy_mean = torch.reshape(policy_mean, (-1, num_agent, EnvParameters.ACTION_DIM))
            # 对均值应用tanh激活函数限制在[-ACTION_BOUND, ACTION_BOUND]范围内
            policy_mean = torch.tanh(policy_mean) * EnvParameters.ACTION_BOUND

            policy_logstd = self.policy_logstd_layer(c1)
            policy_logstd = torch.reshape(policy_logstd, (-1, num_agent, EnvParameters.ACTION_DIM))
            # 限制对数标准差在[LOG_STD_MIN, LOG_STD_MAX]范围内
            policy_logstd = torch.clamp(policy_logstd, TrainingParameters.LOG_STD_MIN, TrainingParameters.LOG_STD_MAX)

            # 计算标准差
            policy_std = torch.exp(policy_logstd)

            # 为兼容性，创建policy和policy_sig变量
            policy = torch.cat([policy_mean, policy_std], dim=-1)  # 拼接均值和标准差用于返回
            policy_sig = policy_mean  # 使用均值作为policy_sig的替代

            value = self.value_layer(c1)
            value = torch.reshape(value, (-1, num_agent, 1))
            blocking = torch.sigmoid(self.blocking_layer(c1))
            blocking = torch.reshape(blocking, (-1, num_agent, 1))

            return policy, value, blocking, policy_sig, output_state, policy_mean
        else:
            # 离散动作：保持原有逻辑
            policy_layer = self.policy_layer(c1)
            policy_layer = torch.reshape(policy_layer, (-1, num_agent, EnvParameters.N_ACTIONS))
            policy = self.softmax_layer(policy_layer)
            policy_sig = torch.sigmoid(policy_layer)
            value = self.value_layer(c1)
            value = torch.reshape(value, (-1, num_agent, 1))
            blocking = torch.sigmoid(self.blocking_layer(c1))
            blocking = torch.reshape(blocking, (-1, num_agent, 1))

            return policy, value, blocking, policy_sig, output_state, policy_layer

