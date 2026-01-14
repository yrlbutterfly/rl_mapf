import copy
import math
import random
import sys
import time

import pandas as pd

import gym
import numpy as np
from gym import spaces
from matplotlib.colors import hsv_to_rgb

from alg_parameters import *
from od_mstar3 import od_mstar as cbs
from od_mstar3.col_set_addition import NoSolutionError, OutOfTimeError

opposite_actions = {0: -1, 1: 3, 2: 4, 3: 1, 4: 2, 5: 7, 6: 8, 7: 5, 8: 6}
dirDict = {0: (0, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1), 4: (-1, 0), 5: (1, 1), 6: (1, -1), 7: (-1, -1),
           8: (-1, 1)}  # x,y operation for corresponding action
# -{0:STILL, 1:MOVE_NORTH, 2:MOVE_EAST, 3:MOVE_SOUTH, 4:MOVE_WEST}
actionDict = {v: k for k, v in dirDict.items()}


class State(object):
    """ map the environment as 2 2d numpy arrays """

    def __init__(self, world0, goals, num_agents):
        """initialization"""
        self.state = world0.copy()  # static obstacle: -1,empty: 0,agent = positive integer (agent_id)
        self.goals = goals.copy()  # empty: 0, goal = positive integer (corresponding to agent_id)
        self.num_agents = num_agents
        self.agents, self.agent_goals = self.scan_for_agents()  # position of agents, and position of goals
        assert (len(self.agents) == num_agents)
        self.dist_maps = []
        for i in range(self.num_agents):
            self.dist_maps.append(self.calculate_distance_map(i+1))

    def scan_for_agents(self):
        """find the position of agents and goals"""
        agents = [(-1, -1) for _ in range(self.num_agents)]
        agent_goals = [(-1, -1) for _ in range(self.num_agents)]

        for i in range(self.state.shape[0]):
            for j in range(self.state.shape[1]):  # check every position in the environment
                if self.state[i, j] > 0:  # agent
                    agents[self.state[i, j] - 1] = (i, j)
                if self.goals[i, j] > 0:  # goal
                    agent_goals[self.goals[i, j] - 1] = (i, j)
        assert ((-1, -1) not in agents and (-1, -1) not in agent_goals)
        return agents, agent_goals

    def get_pos(self, agent_id):
        """agent's current position"""
        return self.agents[agent_id - 1]

    def get_goal(self, agent_id):
        """the position of agent's goal"""
        return self.agent_goals[agent_id - 1]

    def find_swap(self, curr_position, past_position, actions, collide_with_obstacle):
        """check if there is a swap collision"""
        swap_index = []
        for i in range(self.num_agents):
            if EnvParameters.CONTINUOUS_ACTIONS:
                # 连续动作：检查是否与其他智能体发生位置交换
                # 由于是连续移动，我们使用位置接近性来检测碰撞
                if collide_with_obstacle[i] == 1:
                    continue

                curr_x, curr_y = curr_position[i]
                past_x, past_y = past_position[i]

                # 检查与其他智能体的距离
                for j in range(self.num_agents):
                    if i != j and collide_with_obstacle[j] != 1:
                        other_curr_x, other_curr_y = curr_position[j]
                        other_past_x, other_past_y = past_position[j]

                        # 如果两个智能体交换了位置（近似检查）
                        if (abs(curr_x - other_past_x) < 1.0 and abs(curr_y - other_past_y) < 1.0 and
                            abs(other_curr_x - past_x) < 1.0 and abs(other_curr_y - past_y) < 1.0):
                            swap_index.append([i, j])
            else:
                # 离散动作：保持原有逻辑
                if actions[i] == 0 or collide_with_obstacle[i] == 1:  # stay can not cause swap error
                    continue
                else:
                    ax = curr_position[i][0]
                    ay = curr_position[i][1]
                    agent_index = [index for (index, value) in enumerate(past_position) if value == (ax, ay)]
                    for item in agent_index:
                        if i != item and curr_position[item] == past_position[i]:
                            swap_index.append([i, item])

        return swap_index

    def joint_move(self, true_actions, model, pre_value, input_state, ps):
        """simultaneously move agents and checks for collisions on the joint action """
        imag_state = (self.state > 0).astype(int)  # map of world 0-no agent, 1- have agent
        actions = copy.deepcopy(true_actions)
        past_position = copy.deepcopy(self.agents)  # the position of agents before moving
        curr_position = copy.deepcopy(self.agents)  # the current position of agents after moving
        agent_status = np.zeros(self.num_agents)  # use to determine rewards and invalid actions
        collide_with_obstacle = np.zeros(self.num_agents)  # if agents collide with obstacles or out of boundaries
        collide_with_agent = np.zeros(self.num_agents)  # if agents collide with obstacles or out of boundaries

        # imagine moving
        for i in range(self.num_agents):
            direction = self.get_dir(actions[i])
            ax = self.agents[i][0]
            ay = self.agents[i][1]  # current position

            # Not moving is always allowed
            if np.allclose(direction, (0, 0)):
                continue

            # 处理连续动作移动
            if EnvParameters.CONTINUOUS_ACTIONS:
                # 连续动作：计算新的浮点数位置
                dx, dy = direction[0], direction[1]
                new_x = ax + dx
                new_y = ay + dy

                # 检查边界碰撞
                if new_x >= self.state.shape[0] or new_x < 0 or new_y >= self.state.shape[1] or new_y < 0:
                    agent_status[i] = -1
                    collide_with_obstacle[i] = 1
                    continue

                # 对于连续动作，我们需要检查移动路径上的碰撞
                # 简化处理：检查目标位置的整数坐标
                target_x = int(round(new_x))
                target_y = int(round(new_y))

                # 确保目标位置在边界内
                target_x = np.clip(target_x, 0, self.state.shape[0] - 1)
                target_y = np.clip(target_y, 0, self.state.shape[1] - 1)

                # 检查静态障碍物碰撞
                if self.state[target_x, target_y] < 0:
                    agent_status[i] = -2
                    collide_with_obstacle[i] = 1
                    continue

                # 更新位置（连续坐标）：使用整数坐标更新状态
                int_ax, int_ay = int(round(ax)), int(round(ay))
                # 确保坐标在边界内
                int_ax = np.clip(int_ax, 0, imag_state.shape[0] - 1)
                int_ay = np.clip(int_ay, 0, imag_state.shape[1] - 1)
                imag_state[int_ax, int_ay] -= 1
                # 对于连续动作，我们在imag_state中使用四舍五入的位置来检测碰撞
                imag_state[target_x, target_y] += 1
                curr_position[i] = (new_x, new_y)

            else:
                # 离散动作：保持原有逻辑
                dx, dy = direction[0], direction[1]
                if ax + dx >= self.state.shape[0] or ax + dx < 0 or ay + dy >= self.state.shape[1] or ay + dy < 0:
                    # out of boundaries
                    agent_status[i] = -1
                    collide_with_obstacle[i] = 1
                    # print('collide with bound')
                    continue

                # Check for collision only if moving diagonally
                if abs(dx) == 1 and abs(dy) == 1 and (self.state[ax+dx][ay] < 0 or self.state[ax][ay+dy] < 0):
                    agent_status[i] = -2
                    collide_with_obstacle[i] = 1
                    continue

                if self.state[ax + dx, ay + dy] < 0:  # collide with static obstacles
                    agent_status[i] = -2
                    collide_with_obstacle[i] = 1
                    # print('collide with static obstacles')
                    continue

                imag_state[ax, ay] -= 1  # set the previous position to empty
                imag_state[ax + dx, ay + dy] += 1  # move to the new position
                curr_position[i] = (ax + dx, ay + dy)  # update agent's current position

            # solve collision between agents
        swap_index = self.find_swap(curr_position, past_position, actions,
                                    collide_with_obstacle)  # search for swapping collision
        collide_poss = np.argwhere(imag_state > 1)  # search for vertex collision

        for i in range(self.num_agents):
            if len(np.where(swap_index == i)[0]) > 0:
                agent_status[i] = -3
                # print('swap collide')
                collide_with_agent[i] = 1
                continue
            for j in range(len(collide_poss)):
                if curr_position[i][0] == collide_poss[j][0] and curr_position[i][1] == collide_poss[j][1]:
                    # print('collide with agent')
                    # print('agent', i)

                    agent_status[i] = -3
                    collide_with_agent[i] = 1
                    continue

        # True moving
        for i in range(self.num_agents):
            direction = self.get_dir(actions[i])
            # execute valid action
            if collide_with_obstacle[i] != 1 and collide_with_agent[i] != 1:
                dx, dy = direction[0], direction[1]
                ax = self.agents[i][0]
                ay = self.agents[i][1]

                if EnvParameters.CONTINUOUS_ACTIONS:
                    # 连续动作：更新为浮点数坐标
                    new_x = ax + dx
                    new_y = ay + dy
                    self.state[int(ax), int(ay)] = 0  # clean previous position (整数坐标)
                    self.agents[i] = (new_x, new_y)  # update agent's current position (浮点数坐标)

                    # 检查是否到达目标（使用最近的整数坐标）
                    goal_x_int = int(round(new_x))
                    goal_y_int = int(round(new_y))
                    if (goal_x_int >= 0 and goal_x_int < self.state.shape[0] and
                        goal_y_int >= 0 and goal_y_int < self.state.shape[1] and
                        self.goals[goal_x_int, goal_y_int] == i + 1):
                        agent_status[i] = 1  # reach goal
                        continue
                    elif (self.goals[int(ax), int(ay)] == i + 1 and
                          self.goals[goal_x_int, goal_y_int] != i + 1):
                        agent_status[i] = 2  # on goal in last step and leave goal now
                        continue
                    elif math.sqrt((ax - self.agent_goals[i][0])**2 + (ay - self.agent_goals[i][1])**2) > \
                        math.sqrt((new_x - self.agent_goals[i][0])**2 + (new_y - self.agent_goals[i][1])**2):
                        agent_status[i] = 3  # approach goal
                    else:
                        agent_status[i] = 0  # nothing happen
                else:
                    # 离散动作：保持原有逻辑
                    self.state[ax, ay] = 0  # clean previous position
                    self.agents[i] = (ax + dx, ay + dy)  # update agent's current position
                    if self.goals[ax + dx, ay + dy] == i + 1:
                        agent_status[i] = 1  # reach goal
                        continue
                    elif self.goals[ax + dx, ay + dy] != i + 1 and self.goals[ax, ay] == i + 1:
                        agent_status[i] = 2
                        continue  # on goal in last step and leave goal now
                    elif math.sqrt((ax - self.agent_goals[i][0])**2 + (ay - self.agent_goals[i][1])**2) > \
                        math.sqrt((ax + dx - self.agent_goals[i][0])**2 + (ay + dy - self.agent_goals[i][1])**2):
                        agent_status[i] = 3
                    else:
                        agent_status[i] = 0  # nothing happen

        for i in range(self.num_agents):
            # 对于连续动作，将浮点坐标转换为整数坐标来更新状态
            if EnvParameters.CONTINUOUS_ACTIONS:
                agent_pos = self.agents[i]
                if isinstance(agent_pos, (tuple, list)) and len(agent_pos) == 2:
                    x, y = agent_pos
                    int_x, int_y = int(round(x)), int(round(y))
                    # 确保坐标在边界内
                    int_x = np.clip(int_x, 0, self.state.shape[0] - 1)
                    int_y = np.clip(int_y, 0, self.state.shape[1] - 1)
                    self.state[int_x, int_y] = i + 1
                else:
                    self.state[agent_pos] = i + 1
            else:
                self.state[self.agents[i]] = i + 1  # move to new position
        return agent_status, actions

    def get_dir(self, action):
        """obtain corresponding x,y operation based on action"""
        if EnvParameters.CONTINUOUS_ACTIONS:
            # 连续动作：action直接是(vx, vy)速度向量
            # 应用动作缩放和边界限制
            vx, vy = action
            vx = np.clip(vx * EnvParameters.ACTION_SCALE, -EnvParameters.ACTION_BOUND, EnvParameters.ACTION_BOUND)
            vy = np.clip(vy * EnvParameters.ACTION_SCALE, -EnvParameters.ACTION_BOUND, EnvParameters.ACTION_BOUND)
            return (vx, vy)
        else:
            # 离散动作：使用原有的映射表
            return dirDict[action]

    def get_action(self, direction):
        """obtain corresponding action based on x,y operation"""
        return actionDict[direction]

    def task_done(self):
        """check if all agents on their goal"""
        num_complete = 0
        for i in range(1, len(self.agents) + 1):
            agent_pos = self.agents[i - 1]
            # 对于连续动作，将浮点坐标转换为整数坐标进行检查
            if EnvParameters.CONTINUOUS_ACTIONS:
                agent_x, agent_y = int(round(agent_pos[0])), int(round(agent_pos[1]))
                # 确保坐标在边界内
                agent_x = np.clip(agent_x, 0, self.goals.shape[0] - 1)
                agent_y = np.clip(agent_y, 0, self.goals.shape[1] - 1)
            else:
                agent_x, agent_y = agent_pos[0], agent_pos[1]

            if self.goals[agent_x, agent_y] == i:
                num_complete += 1
        return num_complete == len(self.agents), num_complete

    def calculate_distance_map(self, agent_id):
        """
        Calculate the shortest distance map to the target position using BFS.

        :param occupancy_map: 2D numpy array where -1 indicates an obstacle.
        :param target_position: Tuple (x, y) indicating the target position.
        :return: 2D numpy array with shortest distances to the target position.
        """
        # Initialize the distance map with high values
        occupancy_map = self.state.copy()
        occupancy_map[occupancy_map > 0] = 0
        target_position = self.get_goal(agent_id)
        dist_map = np.ones_like(occupancy_map) * np.iinfo(np.int32).max
        rows, cols = occupancy_map.shape
        x, y = target_position

        # Check if the target position is within the map boundaries and not an obstacle
        if 0 <= x < rows and 0 <= y < cols and occupancy_map[x, y] != -1:
            dist_map[x, y] = 0
            open_list = [target_position]

            # BFS to calculate the shortest distances
            while open_list:
                x, y = open_list.pop(0)
                dist = dist_map[x, y]

                # Check all four directions
                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    new_x, new_y = x + dx, y + dy

                    # If the new position is within the map boundaries, not an obstacle,
                    # and the current distance is larger than the previous distance + 1
                    if 0 <= new_x < rows and 0 <= new_y < cols and occupancy_map[new_x, new_y] != -1 and dist_map[
                        new_x, new_y] > dist + 1:
                        dist_map[new_x, new_y] = dist + 1
                        open_list.append((new_x, new_y))
        else:
            print('wrong goal')

        dist_map[dist_map == np.iinfo(np.int32).max] = -1
        max_dist = np.max(dist_map)
        if max_dist > 0:
            dist_map = dist_map / max_dist * 0.5
        dist_map[dist_map < 0] = 1
        return dist_map


class MAPFEnv(gym.Env):
    """map MAPF problems to a standard RL environment"""

    metadata = {"render.modes": ["human", "ansi"], 'render_fps': 10}

    def __init__(self, num_agents=EnvParameters.N_AGENTS, size=EnvParameters.WORLD_SIZE,
                 prob=EnvParameters.OBSTACLE_PROB, world0=EnvParameters.WORLD):
        """initialization"""
        self.num_agents = num_agents
        self.observation_size = EnvParameters.FOV_SIZE
        self.SIZE = size  # size of a side of the square grid
        self.PROB = prob  # obstacle density
        self.max_on_goal = 0
        self.world0 = world0

        self.set_world()
        # 根据配置选择离散或连续动作空间
        if EnvParameters.CONTINUOUS_ACTIONS:
            # 连续动作空间：每个智能体的动作是(vx, vy)速度向量
            self.action_space = spaces.Tuple([
                spaces.Discrete(self.num_agents),
                spaces.Box(low=-EnvParameters.ACTION_BOUND, high=EnvParameters.ACTION_BOUND,
                          shape=(EnvParameters.ACTION_DIM,), dtype=np.float32)
            ])
        else:
            # 离散动作空间：保持原有9个离散动作
            self.action_space = spaces.Tuple([spaces.Discrete(self.num_agents), spaces.Discrete(EnvParameters.N_ACTIONS)])
        self.viewer = None

    def reset(self):
        """Reset the environment to initial state and return initial observation"""
        # 重新设置世界
        self.set_world()
        self.max_on_goal = 0

        # 返回初始观察
        obs = []
        for i in range(self.num_agents):
            obs.append(self.observe(i + 1))
        return np.array(obs)

    def is_connected(self, world0):
        """check if each agent's start position and goal position are sampled from the same connected region"""
        sys.setrecursionlimit(10000)
        world0 = world0.copy()

        def first_free(world):
            for x in range(world.shape[0]):
                for y in range(world.shape[1]):
                    if world[x, y] == 0:
                        return x, y

        def flood_fill(world, k, g):
            sx, sy = world.shape[0], world.shape[1]
            if k < 0 or k >= sx or g < 0 or g >= sy:  # out of boundaries
                return
            if world[k, g] == -1:
                return  # obstacles
            world[k, g] = -1
            flood_fill(world, k + 1, g)
            flood_fill(world, k, g + 1)
            flood_fill(world, k - 1, g)
            flood_fill(world, k, g - 1)

        i, j = first_free(world0)
        flood_fill(world0, i, j)
        if np.any(world0 == 0):
            return False
        else:
            return True

    def get_obstacle_map(self):
        """get obstacle map"""
        return (self.world.state == -1).astype(int)

    def get_goals(self):
        """get all agents' goal position"""
        result = []
        for i in range(1, self.num_agents + 1):
            result.append(self.world.get_goal(i))
        return result

    def get_positions(self):
        """get all agents' position"""
        result = []
        for i in range(1, self.num_agents + 1):
            result.append(self.world.get_pos(i))
        return result

    def set_world(self):
        """randomly generate a new task"""

        def get_connected_region(world0, regions_dict, x0, y0):
            # ensure at the beginning of an episode, all agents and their goal at the same connected region
            sys.setrecursionlimit(1000000)
            if (x0, y0) in regions_dict:  # have done
                return regions_dict[(x0, y0)]
            visited = set()
            sx, sy = world0.shape[0], world0.shape[1]
            work_list = [(x0, y0)]
            while len(work_list) > 0:
                (i, j) = work_list.pop()
                if i < 0 or i >= sx or j < 0 or j >= sy:
                    continue
                if world0[i, j] == -1:
                    continue  # crashes
                if world0[i, j] > 0:
                    regions_dict[(i, j)] = visited
                if (i, j) in visited:
                    continue
                visited.add((i, j))
                work_list.append((i + 1, j))
                work_list.append((i, j + 1))
                work_list.append((i - 1, j))
                work_list.append((i, j - 1))
            regions_dict[(x0, y0)] = visited
            return visited

        def load_excel_map(file_path):
            # 从.xlsx文件加载地图数据
            df = pd.read_excel(file_path, header=None)
            # 转换为NumPy数组
            map_array = np.array(df)
            # map_array = np.rot90(map_array, k=3)
            return map_array

        if not self.world0:
            prob = np.random.triangular(self.PROB[0], .33 * self.PROB[0] + .66 * self.PROB[1],
                                        self.PROB[1])  # sample a value from triangular distribution
            size = np.random.choice([self.SIZE[0], self.SIZE[0] * .5 + self.SIZE[1] * .5, self.SIZE[1]],
                                    p=[0.25, 0.25, 0.5])  # sample a value according to the given probability
            # prob = self.PROB
            # size = self.SIZE  # fixed world0 size and obstacle density for evaluation
            world = -(np.random.rand(int(size), int(size)) < prob).astype(int)  # -1 obstacle,0 nothing, >0 agent id
        else:
            # load map.xlsx
            static_map = load_excel_map(EnvParameters.MAP)
            world = -static_map.astype(int)


        # randomize the position of agents
        agent_counter = 1
        agent_locations = []
        while agent_counter <= self.num_agents:
            x, y = np.random.randint(0, world.shape[0]), np.random.randint(0, world.shape[1])
            if world[x, y] == 0:
                world[x, y] = agent_counter
                agent_locations.append((x, y))
                agent_counter += 1

        # randomize the position of goals
        goals = np.zeros(world.shape).astype(int)
        goal_counter = 1
        agent_regions = dict()
        while goal_counter <= self.num_agents:
            agent_pos = agent_locations[goal_counter - 1]
            valid_tiles = get_connected_region(world, agent_regions, agent_pos[0], agent_pos[1])
            x, y = random.choice(list(valid_tiles))
            if goals[x, y] == 0 and world[x, y] != -1:
                # ensure new goal does not at the same grid of old goals or obstacles
                goals[x, y] = goal_counter
                goal_counter += 1

        self.world = State(world, goals, self.num_agents)

    def observe(self, agent_id):
        """return one agent's observation"""
        assert (agent_id > 0)
        agent_pos = self.world.get_pos(agent_id)
        # 对于连续动作，将浮点坐标转换为整数坐标来计算观察窗口
        if EnvParameters.CONTINUOUS_ACTIONS:
            agent_x, agent_y = int(round(agent_pos[0])), int(round(agent_pos[1]))
        else:
            agent_x, agent_y = agent_pos[0], agent_pos[1]

        top_left = (agent_x - self.observation_size // 2,
                    agent_y - self.observation_size // 2)  # (top, left)
        obs_shape = (self.observation_size, self.observation_size)
        poss_map = np.zeros(obs_shape)  # agents
        goals_map = np.zeros(obs_shape)  # other observable agents' goal
        obs_map = np.zeros(obs_shape)  # obstacle
        dist_map = np.zeros(obs_shape)
        dist_map = self.world.dist_maps[agent_id-1]
        visible_agents = []
        for i in range(top_left[0], top_left[0] + self.observation_size):
            for j in range(top_left[1], top_left[1] + self.observation_size):  # left and right
                if i >= self.world.state.shape[0] or i < 0 or j >= self.world.state.shape[1] or j < 0:
                    # out of boundaries
                    obs_map[i - top_left[0], j - top_left[1]] = 1
                    continue
                # if self.world.state[i, j] == -1:
                #     # obstacles
                #     obs_map[i - top_left[0], j - top_left[1]] = 1
                if 0 <= dist_map[i, j] <= 1:
                    obs_map[i - top_left[0], j - top_left[1]] = dist_map[i, j]
                if self.world.state[i, j] == agent_id:
                    # own position
                    poss_map[i - top_left[0], j - top_left[1]] = 1
                if self.world.state[i, j] > 0 and self.world.state[i, j] != agent_id:
                    # other agents' positions
                    visible_agents.append(self.world.state[i, j])
                    poss_map[i - top_left[0], j - top_left[1]] = 1

        for agent in visible_agents:
            x, y = self.world.get_goal(agent)
            # project the goal out of FOV to the boundary of FOV
            min_node = (max(top_left[0], min(top_left[0] + self.observation_size - 1, x)),
                        max(top_left[1], min(top_left[1] + self.observation_size - 1, y)))
            goals_map[min_node[0] - top_left[0], min_node[1] - top_left[1]] = 1
        return [poss_map, goals_map, obs_map]

    def _reset(self, num_agents):
        """restart a new task"""
        self.num_agents = num_agents
        self.max_on_goal = 0
        if self.viewer is not None:
            self.viewer = None

        self.set_world()  # back to the initial situation
        return False

    def astar(self, world, start, goal, robots):
        """A* function for single agent"""
        for (i, j) in robots:
            world[i, j] = 1
        try:
            path = cbs.find_path(world, [start], [goal], inflation=1, time_limit=20)
        except NoSolutionError:
            path = None
        except OutOfTimeError:
            path = None
        for (i, j) in robots:
            world[i, j] = 0
        return path

    def get_blocking_reward(self, agent_id):
        """calculates how many agents are prevented from reaching goal and returns the blocking penalty"""
        other_agents = []
        other_locations = []
        inflation = 10
        top_left = (self.world.get_pos(agent_id)[0] - self.observation_size // 2,
                    self.world.get_pos(agent_id)[1] - self.observation_size // 2)
        bottom_right = (top_left[0] + self.observation_size, top_left[1] + self.observation_size)
        for agent in range(1, self.num_agents):
            if agent == agent_id:
                continue
            x, y = self.world.get_pos(agent)
            if x < top_left[0] or x >= bottom_right[0] or y >= bottom_right[1] or y < top_left[1]:
                # exclude agent not in FOV
                continue
            other_agents.append(agent)
            other_locations.append((x, y))

        num_blocking = 0
        world = self.get_obstacle_map()
        for agent in other_agents:
            other_locations.remove(self.world.get_pos(agent))
            # before removing
            path_before = self.astar(world, self.world.get_pos(agent), self.world.get_goal(agent),
                                     robots=other_locations + [self.world.get_pos(agent_id)])
            # after removing
            path_after = self.astar(world, self.world.get_pos(agent), self.world.get_goal(agent),
                                    robots=other_locations)
            other_locations.append(self.world.get_pos(agent))
            if path_before is None and path_after is None:
                continue
            if path_before is not None and path_after is None:
                continue
            if (path_before is None and path_after is not None) or (len(path_before) > len(path_after) + inflation):
                num_blocking += 1
        return num_blocking * EnvParameters.BLOCKING_COST, num_blocking

    def list_next_valid_actions(self, agent_id, prev_action=0):
        """obtain the valid actions that can not lead to colliding with obstacles and boundaries
        or backing to previous position at next time step"""
        if EnvParameters.CONTINUOUS_ACTIONS:
            # 连续动作：返回动作边界范围而不是离散动作列表
            # 返回格式：[min_vx, max_vx, min_vy, max_vy]
            # 这个范围表示当前智能体可以安全执行的动作范围
            agent_pos = self.world.get_pos(agent_id)
            ax, ay = agent_pos[0], agent_pos[1]

            # 计算每个方向的最大安全移动距离
            max_dx_right = min(EnvParameters.ACTION_BOUND / EnvParameters.ACTION_SCALE,
                              self.world.state.shape[0] - 1 - ax)
            max_dx_left = min(EnvParameters.ACTION_BOUND / EnvParameters.ACTION_SCALE,
                             ax)
            max_dy_up = min(EnvParameters.ACTION_BOUND / EnvParameters.ACTION_SCALE,
                           self.world.state.shape[1] - 1 - ay)
            max_dy_down = min(EnvParameters.ACTION_BOUND / EnvParameters.ACTION_SCALE,
                             ay)

            # 对于连续动作，我们返回允许的动作范围
            # 注意：这只是一个近似，在joint_move中会进行精确的碰撞检测
            return [-max_dx_left, max_dx_right, -max_dy_down, max_dy_up]
        else:
            # 离散动作：保持原有逻辑
            available_actions = [0]  # staying still always allowed

            agent_pos = self.world.get_pos(agent_id)
            ax, ay = agent_pos[0], agent_pos[1]

            for action in range(1, EnvParameters.N_ACTIONS):  # every action except 0
                direction = self.world.get_dir(action)
                dx, dy = direction[0], direction[1]
                if ax + dx >= self.world.state.shape[0] or ax + dx < 0 or ay + dy >= self.world.state.shape[
                        1] or ay + dy < 0:  # out of boundaries
                    continue
                if self.world.state[ax + dx, ay + dy] < 0:  # collide with static obstacles
                    continue
                # otherwise we are ok to carry out the action
                available_actions.append(action)

            if opposite_actions[prev_action] in available_actions:  # back to previous position
                available_actions.remove(opposite_actions[prev_action])
            return available_actions

    def joint_step(self, actions, num_step, model, pre_value, input_state, ps, blocking_penalty=True):
        """execute joint action and obtain reward"""
        action_status, modify_actions = self.world.joint_move(actions, model, pre_value, input_state, ps)
        valid_actions = [action_status[i] >= 0 for i in range(self.num_agents)]
        #     3: action executed and approach its goal
        #     2: action executed and agent leave its own goal
        #     1: action executed and reached/stayed on goal
        #     0: action executed
        #    -1: out of boundaries
        #    -2: collision with obstacles
        #    -3: collision with agents

        # initialization
        blockings = np.zeros((1, self.num_agents), dtype=np.float32)
        rewards = np.zeros((1, self.num_agents), dtype=np.float32)
        obs = np.zeros((1, self.num_agents, NetParameters.NUM_CHANNEL, EnvParameters.FOV_SIZE, EnvParameters.FOV_SIZE),
                       dtype=np.float32)
        next_valid_actions = []
        on_goals = [False for _ in range(self.num_agents)]
        num_blockings = 0
        leave_goals = 0
        num_collide = 0

        for i in range(self.num_agents):
            # 检查是否静止：对于连续动作，检查动作向量是否接近零
            if EnvParameters.CONTINUOUS_ACTIONS:
                is_still = np.allclose(modify_actions[i], 0.0, atol=1e-6)
            else:
                is_still = modify_actions[i] == 0

            if is_still:  # staying still
                if action_status[i] == 1:  # stayed on goal
                    rewards[:, i] = EnvParameters.GOAL_REWARD
                    if self.num_agents < 32 and blocking_penalty:  # do not calculate A* for increasing speed
                        x, num_blocking = self.get_blocking_reward(i + 1)
                        num_blockings += num_blocking
                        rewards[:, i] += x
                        if x < 0:
                            blockings[:, i] = 1
                elif action_status[i] == 0:  # stayed off goal
                    rewards[:, i] = EnvParameters.IDLE_COST  # stop penalty
                elif action_status[i] == -3 or action_status[i] == -2 or action_status[i] == -1:
                    rewards[:, i] = EnvParameters.COLLISION_COST
                    num_collide += 1

            else:  # moving
                if action_status[i] == 1:  # reached goal
                    rewards[:, i] = EnvParameters.GOAL_REWARD
                elif action_status[i] == -2 or action_status[i] == -1 or action_status[i] == -3:
                    rewards[:, i] = EnvParameters.COLLISION_COST
                    num_collide += 1
                elif action_status[i] == 2:  # leave own goal
                    rewards[:, i] = EnvParameters.IDLE_COST
                    leave_goals += 1
                elif action_status[i] ==3:
                    rewards[:, i] = EnvParameters.APPROACH_REWARD
                else:  # nothing happen
                    rewards[:, i] = EnvParameters.ACTION_COST
                    # if modify_actions[i] < 5:
                    #     rewards[:, i] = -self.world.dist_maps[i][self.world.get_pos(i+1)]*0.5
                    # else:
                    #     rewards[:, i] = -self.world.dist_maps[i][self.world.get_pos(i+1)]*0.5*1.414
            state = self.observe(i + 1)
            obs[:, i, :, :, :] = state

            next_valid_actions.append(self.list_next_valid_actions(i + 1, modify_actions[i]))

            on_goals[i] = self.world.get_pos(i + 1) == self.world.get_goal(i + 1)
        done, num_on_goal = self.world.task_done()
        if num_on_goal > self.max_on_goal:
            self.max_on_goal = num_on_goal
        if num_step >= EnvParameters.EPISODE_LEN - 1:
            done = True
        return obs, rewards, done, next_valid_actions, on_goals, blockings, valid_actions, num_blockings, \
            leave_goals, num_on_goal, self.max_on_goal, num_collide, action_status, modify_actions

    def create_rectangle(self, x, y, width, height, fill, permanent=False):
        from gym.envs.classic_control import rendering
        """draw a rectangle to represent an agent"""
        ps = [(x, y), ((x + width), y), ((x + width), (y + height)), (x, (y + height))]
        rect = rendering.FilledPolygon(ps)
        rect.set_color(fill[0], fill[1], fill[2])
        rect.add_attr(rendering.Transform())
        if permanent:
            self.viewer.add_geom(rect)
        else:
            self.viewer.add_onetime(rect)

    def create_circle(self, x, y, diameter, size, fill, resolution=20):
        from gym.envs.classic_control import rendering
        """draw a circle to represent a goal"""
        c = (x + size / 2, y + size / 2)
        dr = math.pi * 2 / resolution
        ps = []
        for i in range(resolution):
            x = c[0] + math.cos(i * dr) * diameter / 2
            y = c[1] + math.sin(i * dr) * diameter / 2
            ps.append((x, y))
        circ = rendering.FilledPolygon(ps)
        circ.set_color(fill[0], fill[1], fill[2])
        circ.add_attr(rendering.Transform())
        self.viewer.add_onetime(circ)

    def init_colors(self):
        """the colors of agents and goals"""
        c = {a + 1: hsv_to_rgb(np.array([a / float(self.num_agents), 1, 1])) for a in range(self.num_agents)}
        return c

    def _render(self, mode='human', close=False, screen_width=800, screen_height=800, action_probs=None):
        from gym.envs.classic_control import rendering
        if close:
            return
        # values is an optional parameter which provides a visualization for the value of each agent per step
        size = screen_width / max(self.world.state.shape[0], self.world.state.shape[1])
        colors = self.init_colors()
        if self.viewer is None:
            self.viewer = rendering.Viewer(screen_width, screen_height)
            self.reset_renderer = True
        if self.reset_renderer:
            self.create_rectangle(0, 0, screen_width, screen_height, (.6, .6, .6), permanent=True)
            for i in range(self.world.state.shape[0]):
                start = 0
                end = 1
                scanning = False
                write = False
                for j in range(self.world.state.shape[1]):
                    if self.world.state[i, j] != -1 and not scanning:  # free
                        start = j
                        scanning = True
                    if (j == self.world.state.shape[1] - 1 or self.world.state[i, j] == -1) and scanning:
                        end = j + 1 if j == self.world.state.shape[1] - 1 else j
                        scanning = False
                        write = True
                    if write:
                        x = i * size
                        y = start * size
                        self.create_rectangle(x, y, size, size * (end - start), (1, 1, 1), permanent=True)
                        write = False
        for agent in range(1, self.num_agents + 1):
            i, j = self.world.get_pos(agent)
            x = i * size
            y = j * size
            color = colors[self.world.state[i, j]]
            self.create_rectangle(x, y, size, size, color)
            i, j = self.world.get_goal(agent)
            x = i * size
            y = j * size
            color = colors[self.world.goals[i, j]]
            self.create_circle(x, y, size, size, color)
            if self.world.get_goal(agent) == self.world.get_pos(agent):
                color = (0, 0, 0)
                self.create_circle(x, y, size, size, color)
        if action_probs is not None:
            for agent in range(1, self.num_agents + 1):
                # take the a_dist from the given data and draw it on the frame
                a_dist = action_probs[agent - 1]
                if a_dist is not None:
                    for m in range(EnvParameters.N_ACTIONS):
                        dx, dy = self.world.get_dir(m)
                        x = (self.world.get_pos(agent)[0] + dx) * size
                        y = (self.world.get_pos(agent)[1] + dy) * size
                        s = a_dist[m] * size
                        self.create_circle(x, y, s, size, (0, 0, 0))
        self.reset_renderer = False
        result = self.viewer.render(return_rgb_array=mode == 'rgb_array')
        return result

    def _close(self):
        if self.viewer is not None:
            self.viewer.close()