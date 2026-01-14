import numpy as np
import ray
import torch

from alg_parameters import *
from mapf_gym_simple import MAPFEnv
from model import Model
from util import one_step, update_perf, reset_env, set_global_seeds


@ray.remote(num_cpus=1, num_gpus=SetupParameters.NUM_GPU / (TrainingParameters.N_ENVS + 1))
class Runner(object):
    """sub-process used to collect experience"""

    def __init__(self, env_id):
        """initialize model0 and environment"""
        self.ID = env_id
        set_global_seeds(env_id*123)
        self.num_agent = EnvParameters.N_AGENTS
        self.imitation_num_agent = EnvParameters.N_AGENTS
        self.one_episode_perf = {'num_step': 0, 'episode_reward': 0, 'invalid': 0, 'block': 0, 'num_leave_goal': 0,
                                 'wrong_blocking': 0, 'num_collide': 0, 'reward_count': 0}

        self.env = MAPFEnv(num_agents=self.num_agent)
        self.imitation_env = MAPFEnv(num_agents=self.imitation_num_agent)

        self.local_device = torch.device('cuda') if SetupParameters.USE_GPU_LOCAL else torch.device('cpu')
        self.local_model = Model(env_id, self.local_device)
        self.hidden_state = (
            torch.zeros((self.num_agent, NetParameters.NET_SIZE // 2)).to(self.local_device),
            torch.zeros((self.num_agent, NetParameters.NET_SIZE // 2)).to(self.local_device))

        self.done, self.valid_actions, self.obs, self.train_valid = reset_env(self.env, self.num_agent)

    def run(self, weights, total_steps):
        """run multiple steps and collect data for reinforcement learning"""
        with torch.no_grad():
            mb_obs, mb_rewards, mb_values, mb_done, mb_ps, mb_actions = [], [], [], [], [], []
            mb_hidden_state = []
            mb_train_valid, mb_blocking = [], []
            performance_dict = {'per_r': [], 'per_in_r': [], 'per_ex_r': [], 'per_valid_rate': [],
                                'per_episode_len': [], 'per_block': [],
                                'per_leave_goal': [], 'per_final_goals': [], 'per_half_goals': [], 'per_block_acc': [],
                                'per_max_goals': [], 'per_num_collide': [], 'rewarded_rate': []}

            self.local_model.set_weights(weights)
            for _ in range(TrainingParameters.N_STEPS):
                mb_obs.append(self.obs)
                mb_hidden_state.append(
                    [self.hidden_state[0].cpu().detach().numpy(), self.hidden_state[1].cpu().detach().numpy()])
                actions, ps, values, pre_block, self.hidden_state, num_invalid = \
                    self.local_model.step(self.obs, self.valid_actions, self.hidden_state, self.num_agent)
                self.one_episode_perf['invalid'] += num_invalid
                mb_values.append(values)
                mb_train_valid.append(self.train_valid)
                mb_ps.append(ps)
                mb_done.append(self.done)

                rewards, self.valid_actions, self.obs, self.train_valid, self.done, blockings, \
                    num_on_goals, self.one_episode_perf, max_on_goals, action_status, modify_actions, on_goal \
                    = one_step(self.env, self.one_episode_perf, actions, pre_block, self.local_model, values,
                               self.hidden_state, ps, self.num_agent)

                mb_actions.append(modify_actions)
                for i in range(self.num_agent):
                    if action_status[i] == -3:
                        if not EnvParameters.CONTINUOUS_ACTIONS:
                            # 离散动作：标记无效动作
                            mb_train_valid[-1][i][int(modify_actions[i])] = 0
                        # 连续动作：暂时不需要特殊处理，因为所有连续动作都被认为是有效的

                mb_rewards.append(rewards)
                mb_blocking.append(blockings)

                self.one_episode_perf['episode_reward'] += np.sum(rewards)
                if self.one_episode_perf['num_step'] == EnvParameters.EPISODE_LEN // 2:
                    performance_dict['per_half_goals'].append(num_on_goals)

                if self.done:
                    performance_dict = update_perf(self.one_episode_perf, performance_dict, num_on_goals, max_on_goals,
                                                   self.num_agent)
                    self.one_episode_perf = {'num_step': 0, 'episode_reward': 0, 'invalid': 0, 'block': 0,
                                             'num_leave_goal': 0, 'wrong_blocking': 0, 'num_collide': 0,
                                             'reward_count': 0, 'ex_reward': 0, 'in_reward': 0}
                    self.num_agent = EnvParameters.N_AGENTS

                    self.done, self.valid_actions, self.obs, self.train_valid = reset_env(self.env, self.num_agent)
                    self.done = True

                    self.hidden_state = (
                        torch.zeros((self.num_agent, NetParameters.NET_SIZE // 2)).to(self.local_device),
                        torch.zeros((self.num_agent, NetParameters.NET_SIZE // 2)).to(self.local_device))

            mb_obs = np.concatenate(mb_obs, axis=0)

            mb_rewards = np.concatenate(mb_rewards, axis=0)

            mb_values = np.squeeze(np.concatenate(mb_values, axis=0), axis=-1)

            mb_actions = np.asarray(mb_actions, dtype=np.int64)
            mb_ps = np.stack(mb_ps)
            mb_done = np.asarray(mb_done, dtype=np.bool_)
            mb_hidden_state = np.stack(mb_hidden_state)

            mb_train_valid = np.stack(mb_train_valid)
            mb_blocking = np.concatenate(mb_blocking, axis=0)

            last_values = np.squeeze(
                self.local_model.value(self.obs, self.hidden_state))

            # calculate advantages
            mb_advs = np.zeros_like(mb_rewards)
            last_gaelam_all = 0
            for t in reversed(range(TrainingParameters.N_STEPS)):
                if t == TrainingParameters.N_STEPS - 1:
                    next_nonterminal = 1.0 - self.done
                    next_values = last_values
                else:
                    next_nonterminal = 1.0 - mb_done[t + 1]
                    next_values = mb_values[t + 1]

                delta = np.subtract(np.add(mb_rewards[t], TrainingParameters.GAMMA * next_nonterminal *
                                               next_values), mb_values[t])


                mb_advs[t] = last_gaelam_all = np.add(delta,
                                                          TrainingParameters.GAMMA * TrainingParameters.LAM
                                                          * next_nonterminal * last_gaelam_all)

            mb_returns = np.add(mb_advs, mb_values)

        return (mb_obs, mb_returns, mb_values, mb_actions, mb_ps, mb_hidden_state,
                mb_train_valid, mb_blocking, len(performance_dict['per_r']), performance_dict)