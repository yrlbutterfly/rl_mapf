from mapf.cbs_mapf.planner import Planner
import pandas as pd
import numpy as np
from PIL import Image
import random
import time
import os
from datetime import datetime

directions_y = [[0, 1], [0, -1]]
directions_x = [[1, 0], [-1, 0]]

GRAY = (127, 127, 127, 255)
WHITE = (255, 255, 255, 255)
RED = (255, 0, 0, 255)
YELLOW = (255, 255, 0, 255)
BORDER = (0, 0, 0, 255)
BLACK = (0, 0, 0, 255)

def find_path(world, init_pos, goals, inflation=None, time_limit=None):
    '''
    world - matrix specifying obstacles, 1 for obstacle, 0 for free
    init_pos  - [[x, y], ...] specifying start position for each robot
    goals     - [[x, y], ...] specifying goal position for each robot
    inflation - inflation factor for heuristic
    time_limit - time until failure in seconds

    returns:
    [[[x1, y1], ...], [[x2, y2], ...], ...] path in the joint
    configuration space
    '''
    game_map = world
    x_obs, y_obs = np.where(game_map == 1)
    x_avl, y_avl = np.where(game_map == 0)
    obstacle = list(zip(x_obs, y_obs))
    available = list(zip(x_avl, y_avl))

    start = init_pos
    target = goals

    # obstacles = [(0, 0), (59, 59)] + obstacle # ?
    obstacles = obstacle
    planner = Planner(grid_size=1, robot_radius=1, static_obstacles=obstacles)
    result_path = planner.plan(starts=start, goals=target, time_limit=time_limit)
    result_path = path_refine(result_path, directions_x, directions_y, obstacle)
    result_path = transpose_3d_list(result_path)

    return result_path

def path_refine(result_path, directions_x, directions_y, obstacle):
    '''
    专门解决路径交叉问题
    :param direction_y:
    :param direction_x:
    :param result_path -> ndarray
    :return: result_path -> list
    '''
    # 处理智能体坐标交换的情况，只可能出现水平和垂直方向的交换
    result_path = result_path.tolist()
    for i, path_i in enumerate(result_path):
        for j, path_j in enumerate(result_path):
            for k in range(len(path_i)):
                if i == j:
                    break
                if k > 0:
                    if path_i[k][0] == path_j[k - 1][0] and path_j[k][0] == path_i[k - 1][0] and path_i[k][1] == \
                            path_j[k - 1][1] and path_j[k][1] == path_i[k - 1][1]:
                        if path_i[k][1] == path_i[k - 1][1]:
                            # y方向交汇
                            for direction in directions_y:
                                next_block = [path_i[k - 1][0] + direction[0], path_i[k - 1][1] + direction[1]]
                                if tuple(next_block) in obstacle:
                                    pass
                                else:
                                    if path_i[k][0] > path_i[k - 1][0]:
                                        # 往下走
                                        result_path[i].insert(k, next_block)
                                        n_next_block = [next_block[0] + 1, next_block[1]]
                                        result_path[i].insert(k + 1, n_next_block)
                                    else:
                                        result_path[i].insert(k, next_block)
                                        n_next_block = [next_block[0] - 1, next_block[1]]
                                        result_path[i].insert(k + 1, n_next_block)
                                    for m, path_m in enumerate(result_path):
                                        # 补齐
                                        if m == i:
                                            continue
                                        else:
                                            result_path[m] = result_path[m] + [result_path[m][-1]] + [result_path[m][-1]]
                                    break
                        elif path_i[k][0] == path_i[k - 1][0]:
                            # x方向交汇
                            for direction in directions_x:
                                next_block = [path_i[k - 1][0] + direction[0], path_i[k - 1][1] + direction[1]]
                                if tuple(next_block) in obstacle:
                                    pass
                                else:
                                    if path_i[k][1] > path_i[k - 1][1]:
                                        # 往右走
                                        result_path[i].insert(k, next_block)
                                        n_next_block = [next_block[0], next_block[1] + 1]
                                        result_path[i].insert(k + 1, n_next_block)
                                    else:
                                        result_path[i].insert(k, next_block)
                                        n_next_block = [next_block[0], next_block[1] - 1]
                                        result_path[i].insert(k + 1, n_next_block)
                                    for m, path_m in enumerate(result_path):
                                        # 补齐
                                        if m == i:
                                            continue
                                        else:
                                            result_path[m] = result_path[m] + [result_path[m][-1]] + [result_path[m][-1]]
                                    break
    return result_path

def transpose_3d_list(lst):
    '''
    三维列表的前两维转置
    :param: multi agent path
    :return: multi time pos
    '''
    return [list(x) for x in zip(*lst)]

def draw_grid(game_map, result_path, target):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = "./draw_grid/" + timestamp + "/"
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    if len(result_path) > 0:
        result3D = convert_array_to_pixel(game_map, result_path, target)
        images = []
        # 将生成的图像添加到列表中
        for pix in result3D:
            array = np.asarray(pix, dtype=np.uint8)
            image = Image.fromarray(array, 'RGBA')
            images.append(image)
        # 设置GIF的持续时间（以毫秒为单位）
        duration = 500
        # 保存GIF
        gif_path = save_path + 'animation.gif'
        images[0].save(gif_path, format='GIF', append_images=images[1:], save_all=True, duration=duration, loop=0)

def convert_array_to_pixel(arr, all_path, targets):
    """
    将字符数组转化为像素
    :param targets:
    :param all_path:
    :param arr:
    :return:
    """
    width = 20
    height = 20
    pixels = []
    map3D = []
    num_agents = len(all_path)
    num_waypoints = len(all_path[0])
    color_bar = np.round(np.linspace(RED, YELLOW, num_agents))

    # 基本地图
    for i in range(0, len(arr)):
        line = []
        for j in range(0, len(arr[i])):
            if arr[i][j] == 1:
                line.append(GRAY)
            elif arr[i][j] == 0:
                line.append(WHITE)
        pixels.append(line)
    # 绘制终点（黑色）
    for target in targets:
        pixels[target[0]][target[1]] = BLACK
    # 绘制路径
    for step in range(num_waypoints):
        for agent_idx in range(num_agents):
            x, y = all_path[agent_idx][step]
            # print(x, " ", y, " ", agent_idx)
            pixels[x][y] = color_bar[agent_idx]

        # 处理分辨率，放大
        result = [[BORDER] * ((len(pixels[0])) * width + (len(pixels[0]) + 1))]
        for i in range(len(pixels)):
            line = [BORDER]
            for j in range(len(pixels[i])):
                line.extend([pixels[i][j]] * width)
                line.append(BORDER)
            for j in range(height):
                result.append(line)
            result.append([BORDER] * len(line))
        map3D.append(result)
    return map3D

if __name__ == "__main__":
    game_map = pd.read_excel("map.xlsx", header=None)

    start = [(41, 34), (74, 61)]
    target = [(34, 38), (38, 58)]
    start_time = time.time()
    result_path = find_path(game_map, start, target, time_limit=20)
    result_path = transpose_3d_list(result_path)
    end_time = time.time()
    time_cost = - start_time + end_time
    print(result_path)
    print(time_cost)
