import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler

from alg_parameters import *
from net import MAPFNet


class Model(object):
    """model0 of agents"""

    def __init__(self, env_id, device, global_model=False):
        """initialization"""
        self.ID = env_id
        self.device = device
        self.network = MAPFNet().to(device)  # neural network
        if global_model:
            self.net_optimizer = optim.Adam(self.network.parameters(), lr=TrainingParameters.lr)
            # self.multi_gpu_net = torch.nn.DataParallel(self.network) # training on multiple GPU
            self.net_scaler = GradScaler()

    def step(self, observation, valid_action, input_state, num_agent):
        """using neural network in training for prediction"""
        num_invalid = 0
        observation = torch.from_numpy(observation).to(self.device)
        policy_output, v, block, _, output_state, policy_params = self.network(observation, input_state)

        if EnvParameters.CONTINUOUS_ACTIONS:
            # 连续动作：从高斯分布采样
            actions = np.zeros((num_agent, EnvParameters.ACTION_DIM))
            policy_params = policy_params.cpu().detach().numpy()  # policy_mean
            policy_output_np = policy_output.cpu().detach().numpy()

            # 分离均值和标准差
            batch_size = policy_output_np.shape[0] // num_agent
            policy_mean = policy_output_np[:, :, :EnvParameters.ACTION_DIM]
            policy_std = policy_output_np[:, :, EnvParameters.ACTION_DIM:]

            v = v.cpu().detach().numpy()
            block = np.squeeze(block.cpu().detach().numpy())

            action_idx = 0
            for b in range(batch_size):
                for i in range(num_agent):
                    # 从高斯分布采样动作
                    mean = policy_mean[b, i]
                    std = policy_std[b, i]
                    action = np.random.normal(mean, std)

                    # 应用动作边界限制
                    action = np.clip(action, -EnvParameters.ACTION_BOUND, EnvParameters.ACTION_BOUND)
                    actions[action_idx] = action
                    action_idx += 1

                    # 对于连续动作，暂时不检查"无效"动作（因为所有动作都是连续的）
                    # 可以添加一些合理的检查，比如动作幅度过大等

            return actions, policy_params, v, block, output_state, num_invalid
        else:
            # 离散动作：保持原有逻辑
            actions = np.zeros(num_agent)
            ps = np.squeeze(policy_output.cpu().detach().numpy())
            v = v.cpu().detach().numpy()
            block = np.squeeze(block.cpu().detach().numpy())

            for i in range(num_agent):
                if np.argmax(ps[i], axis=-1) not in valid_action[i]:
                    num_invalid += 1
                # choose action from complete action distribution
                actions[i] = np.random.choice(range(EnvParameters.N_ACTIONS), p=ps[i].ravel())
            return actions, ps, v, block, output_state, num_invalid

    def evaluate(self, observation, valid_action, input_state, greedy, num_agent):
        """using neural network in evaluations of training code for prediction"""
        num_invalid = 0
        if EnvParameters.CONTINUOUS_ACTIONS:
            eval_action = np.zeros((num_agent, EnvParameters.ACTION_DIM))
        else:
            eval_action = np.zeros(num_agent)

        observation = torch.from_numpy(np.asarray(observation)).to(self.device)
        policy_output, v, block, _, output_state, policy_params = self.network(observation, input_state)

        if EnvParameters.CONTINUOUS_ACTIONS:
            # 连续动作评估
            policy_params_np = policy_params.cpu().detach().numpy()  # policy_mean
            policy_output_np = policy_output.cpu().detach().numpy()

            # 分离均值和标准差
            policy_mean = policy_output_np[:, :, :EnvParameters.ACTION_DIM]
            policy_std = policy_output_np[:, :, EnvParameters.ACTION_DIM:]

            block = np.squeeze(block.cpu().detach().numpy())
            v = v.cpu().detach().numpy()

            for i in range(num_agent):
                if greedy:
                    # 贪婪策略：选择均值作为动作
                    eval_action[i] = policy_mean[0, i]  # 假设batch_size=1
                else:
                    # 随机采样
                    mean = policy_mean[0, i]
                    std = policy_std[0, i]
                    action = np.random.normal(mean, std)
                    eval_action[i] = np.clip(action, -EnvParameters.ACTION_BOUND, EnvParameters.ACTION_BOUND)

            return eval_action, block, output_state, num_invalid, v, policy_params_np
        else:
            # 离散动作：保持原有逻辑
            ps = np.squeeze(policy_output.cpu().detach().numpy())
            block = np.squeeze(block.cpu().detach().numpy())
            greedy_action = np.argmax(ps, axis=-1)
            v = v.cpu().detach().numpy()

            for i in range(num_agent):
                if greedy_action[i] not in valid_action[i]:
                    num_invalid += 1
                if not greedy:
                    eval_action[i] = np.random.choice(range(EnvParameters.N_ACTIONS), p=ps[i].ravel())
            if greedy:
                eval_action = greedy_action
            return eval_action, block, output_state, num_invalid, v, ps

    def value(self, obs, input_state):
        """using neural network to predict state values"""
        obs = torch.from_numpy(obs).to(self.device)
        _, v, _, _, _, _ = self.network(obs, input_state)
        v = v.cpu().detach().numpy()
        return v

    def generate_state(self, obs, input_state):
        """generate corresponding hidden states and messages in imitation learning"""
        obs = torch.from_numpy(obs).to(self.device)
        _, _, _, _, output_state, _ = self.network(obs, input_state)
        return output_state

    def final_evaluate(self, observation, input_state, num_agent, greedy):
        """using neural network in independent evaluations for prediction"""
        if EnvParameters.CONTINUOUS_ACTIONS:
            eval_action = np.zeros((num_agent, EnvParameters.ACTION_DIM))
        else:
            eval_action = np.zeros(num_agent)

        observation = torch.from_numpy(np.asarray(observation)).to(self.device)
        policy_output, v, _, _, output_state, policy_params = self.network(observation, input_state)

        if EnvParameters.CONTINUOUS_ACTIONS:
            # 连续动作评估
            policy_params_np = policy_params.cpu().detach().numpy()  # policy_mean
            policy_output_np = policy_output.cpu().detach().numpy()

            # 分离均值和标准差
            policy_mean = policy_output_np[:, :, :EnvParameters.ACTION_DIM]

            v = v.cpu().detach().numpy()

            for i in range(num_agent):
                if greedy:
                    # 贪婪策略：选择均值作为动作
                    eval_action[i] = policy_mean[0, i]  # 假设batch_size=1
                else:
                    # 随机采样
                    mean = policy_mean[0, i]
                    std = policy_output_np[0, i, EnvParameters.ACTION_DIM:]  # 标准差
                    action = np.random.normal(mean, std)
                    eval_action[i] = np.clip(action, -EnvParameters.ACTION_BOUND, EnvParameters.ACTION_BOUND)

            return eval_action, output_state, v, policy_params_np
        else:
            # 离散动作：保持原有逻辑
            ps = np.squeeze(policy_output.cpu().detach().numpy())
            greedy_action = np.argmax(ps, axis=-1)
            v = v.cpu().detach().numpy()

            for i in range(num_agent):
                if not greedy:
                    eval_action[i] = np.random.choice(range(EnvParameters.N_ACTIONS), p=ps[i].ravel())
            if greedy:
                eval_action = greedy_action
            return eval_action, output_state, v, ps

    def train(self, observation, returns, old_v, action, old_ps, input_state, train_valid, target_blockings):
        """train model0 by reinforcement learning"""
        self.net_optimizer.zero_grad()

        if EnvParameters.CONTINUOUS_ACTIONS:
            # 连续动作训练
            # from numpy to torch
            observation = torch.from_numpy(observation).to(self.device)
            returns = torch.from_numpy(returns).to(self.device)
            old_v = torch.from_numpy(old_v).to(self.device)
            action = torch.from_numpy(action).to(self.device)  # action shape: (batch_size, num_agents, ACTION_DIM)
            old_ps = torch.from_numpy(old_ps).to(self.device)  # old policy mean
            train_valid = torch.from_numpy(train_valid).to(self.device)
            target_blockings = torch.from_numpy(target_blockings).to(self.device)

            input_state_h = torch.from_numpy(
                np.reshape(input_state[:, 0], (-1, NetParameters.NET_SIZE // 2))).to(self.device)
            input_state_c = torch.from_numpy(
                np.reshape(input_state[:, 1], (-1, NetParameters.NET_SIZE // 2))).to(self.device)
            input_state_processed = (input_state_h, input_state_c)

            advantage = returns - old_v
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)

            with autocast():
                policy_output, new_v, block, policy_sig, _, policy_mean = self.network(observation, input_state_processed)

                # 分离新的均值和标准差
                new_mean = policy_output[:, :, :EnvParameters.ACTION_DIM]
                new_logstd = policy_output[:, :, EnvParameters.ACTION_DIM:]
                new_std = torch.exp(new_logstd)

                # 创建新的高斯分布
                new_dist = torch.distributions.Normal(new_mean, new_std)
                # 计算新策略下动作的对数概率
                new_log_prob = new_dist.log_prob(action).sum(dim=-1, keepdim=True)

                # 计算旧策略下动作的对数概率 (使用旧的均值和标准差)
                old_mean = old_ps
                old_logstd = torch.from_numpy(np.full_like(old_ps.cpu().detach().numpy(),
                                                         TrainingParameters.LOG_STD_INIT)).to(self.device)
                old_std = torch.exp(old_logstd)
                old_dist = torch.distributions.Normal(old_mean, old_std)
                old_log_prob = old_dist.log_prob(action).sum(dim=-1, keepdim=True)

                # 计算ratio
                ratio = torch.exp(new_log_prob - old_log_prob)

                # 计算熵 (连续动作的熵)
                entropy = torch.mean(new_dist.entropy().sum(dim=-1))

                # critic loss
                new_v = torch.squeeze(new_v)
                new_v_clipped = old_v + torch.clamp(new_v - old_v, -TrainingParameters.CLIP_RANGE,
                                                  TrainingParameters.CLIP_RANGE)
                value_losses1 = torch.square(new_v - returns)
                value_losses2 = torch.square(new_v_clipped - returns)
                critic_loss = torch.mean(torch.maximum(value_losses1, value_losses2))

                # actor loss (PPO裁剪)
                ratio_squeezed = torch.squeeze(ratio)
                policy_losses = advantage * ratio_squeezed
                policy_losses2 = advantage * torch.clamp(ratio_squeezed, 1.0 - TrainingParameters.CLIP_RANGE,
                                                       1.0 + TrainingParameters.CLIP_RANGE)
                policy_loss = torch.mean(torch.min(policy_losses, policy_losses2))

                # valid loss and blocking loss decreased by supervised learning
                valid_loss = - torch.mean(torch.log(torch.clamp(policy_sig, 1e-6, 1.0 - 1e-6)) *
                                          train_valid + torch.log(torch.clamp(1 - policy_sig, 1e-6, 1.0 - 1e-6)) * (
                                                  1 - train_valid))
                block = torch.squeeze(block)
                blocking_loss = - torch.mean(target_blockings * torch.log(torch.clamp(block, 1e-6, 1.0 - 1e-6))
                                             + (1 - target_blockings) * torch.log(torch.clamp(1 - block, 1e-6, 1.0 - 1e-6)))

                # total loss
                all_loss = -policy_loss - entropy * TrainingParameters.CONTINUOUS_ENTROPY_COEF + \
                    TrainingParameters.VALUE_COEF * critic_loss + \
                    TrainingParameters.VALID_COEF * valid_loss + \
                    TrainingParameters.BLOCK_COEF * blocking_loss

            clip_frac = torch.mean(torch.greater(torch.abs(ratio - 1.0), TrainingParameters.CLIP_RANGE).float())

            # critic loss
            new_v = torch.squeeze(new_v)
            new_v_clipped = old_v + torch.clamp(new_v - old_v, - TrainingParameters.CLIP_RANGE,
                                                      TrainingParameters.CLIP_RANGE)
            value_losses1 = torch.square(new_v - returns)
            value_losses2 = torch.square(new_v_clipped - returns)
            critic_loss = torch.mean(torch.maximum(value_losses1, value_losses2))

            # actor loss
            ratio = torch.squeeze(ratio)
            policy_losses = advantage * ratio
            policy_losses2 = advantage * torch.clamp(ratio, 1.0 - TrainingParameters.CLIP_RANGE,
                                                     1.0 + TrainingParameters.CLIP_RANGE)
            policy_loss = torch.mean(torch.min(policy_losses, policy_losses2))

            # valid loss and blocking loss decreased by supervised learning
            valid_loss = - torch.mean(torch.log(torch.clamp(policy_sig, 1e-6, 1.0 - 1e-6)) *
                                      train_valid + torch.log(torch.clamp(1 - policy_sig, 1e-6, 1.0 - 1e-6)) * (
                                              1 - train_valid))
            block = torch.squeeze(block)
            blocking_loss = - torch.mean(target_blockings * torch.log(torch.clamp(block, 1e-6, 1.0 - 1e-6))
                                         + (1 - target_blockings) * torch.log(torch.clamp(1 - block, 1e-6, 1.0 - 1e-6)))

            # total loss
            all_loss = -policy_loss - entropy * TrainingParameters.ENTROPY_COEF + \
                TrainingParameters.VALUE_COEF * critic_loss + \
                TrainingParameters.VALID_COEF * valid_loss + \
                TrainingParameters.BLOCK_COEF * blocking_loss

            clip_frac = torch.mean(torch.greater(torch.abs(ratio - 1.0), TrainingParameters.CLIP_RANGE).float())
        else:
            # 离散动作训练：保持原有逻辑
            # from numpy to torch
            observation = torch.from_numpy(observation).to(self.device)
            returns = torch.from_numpy(returns).to(self.device)
            old_v = torch.from_numpy(old_v).to(self.device)
            action = torch.from_numpy(action).to(self.device)
            action = torch.unsqueeze(action, -1)
            old_ps = torch.from_numpy(old_ps).to(self.device)
            train_valid = torch.from_numpy(train_valid).to(self.device)
            target_blockings = torch.from_numpy(target_blockings).to(self.device)

            input_state_h = torch.from_numpy(
                np.reshape(input_state[:, 0], (-1, NetParameters.NET_SIZE // 2))).to(self.device)
            input_state_c = torch.from_numpy(
                np.reshape(input_state[:, 1], (-1, NetParameters.NET_SIZE // 2))).to(self.device)
            input_state = (input_state_h, input_state_c)

            advantage = returns - old_v
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)

            with autocast():
                new_ps, new_v, block, policy_sig, _, _ = self.network(observation, input_state)
                new_p = new_ps.gather(-1, action)
                old_p = old_ps.gather(-1, action)
                ratio = torch.exp(torch.log(torch.clamp(new_p, 1e-6, 1.0)) - torch.log(torch.clamp(old_p, 1e-6, 1.0)))
                entropy = torch.mean(-torch.sum(new_ps * torch.log(torch.clamp(new_ps, 1e-6, 1.0)), dim=-1, keepdim=True))

                # critic loss
                new_v = torch.squeeze(new_v)
                new_v_clipped = old_v + torch.clamp(new_v - old_v, - TrainingParameters.CLIP_RANGE,
                                                      TrainingParameters.CLIP_RANGE)
                value_losses1 = torch.square(new_v - returns)
                value_losses2 = torch.square(new_v_clipped - returns)
                critic_loss = torch.mean(torch.maximum(value_losses1, value_losses2))

                # actor loss
                ratio = torch.squeeze(ratio)
                policy_losses = advantage * ratio
                policy_losses2 = advantage * torch.clamp(ratio, 1.0 - TrainingParameters.CLIP_RANGE,
                                                         1.0 + TrainingParameters.CLIP_RANGE)
                policy_loss = torch.mean(torch.min(policy_losses, policy_losses2))

                # valid loss and blocking loss decreased by supervised learning
                valid_loss = - torch.mean(torch.log(torch.clamp(policy_sig, 1e-6, 1.0 - 1e-6)) *
                                          train_valid + torch.log(torch.clamp(1 - policy_sig, 1e-6, 1.0 - 1e-6)) * (
                                                  1 - train_valid))
                block = torch.squeeze(block)
                blocking_loss = - torch.mean(target_blockings * torch.log(torch.clamp(block, 1e-6, 1.0 - 1e-6))
                                             + (1 - target_blockings) * torch.log(torch.clamp(1 - block, 1e-6, 1.0 - 1e-6)))

                # total loss
                all_loss = -policy_loss - entropy * TrainingParameters.ENTROPY_COEF + \
                    TrainingParameters.VALUE_COEF * critic_loss + \
                    TrainingParameters.VALID_COEF * valid_loss + \
                    TrainingParameters.BLOCK_COEF * blocking_loss

            clip_frac = torch.mean(torch.greater(torch.abs(ratio - 1.0), TrainingParameters.CLIP_RANGE).float())

        self.net_scaler.scale(all_loss).backward()
        self.net_scaler.unscale_(self.net_optimizer)

        # Clip gradient
        grad_norm = torch.nn.utils.clip_grad_norm_(self.network.parameters(), TrainingParameters.MAX_GRAD_NORM)

        self.net_scaler.step(self.net_optimizer)
        self.net_scaler.update()

        stats_list = [all_loss.cpu().detach().numpy(), policy_loss.cpu().detach().numpy(),
                      entropy.cpu().detach().numpy(),
                      critic_loss.cpu().detach().numpy(),
                      valid_loss.cpu().detach().numpy(),
                      blocking_loss.cpu().detach().numpy(),
                      clip_frac.cpu().detach().numpy(), grad_norm.cpu().detach().numpy(),
                      torch.mean(advantage).cpu().detach().numpy()]  # for recording

        return stats_list

    def set_weights(self, weights):
        """load global weights to local models"""
        self.network.load_state_dict(weights)

