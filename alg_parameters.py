import datetime

""" Hyperparameters of SCRIMP!"""


class EnvParameters:
    N_AGENTS = 10  # number of agents used in training # *******************************************
    # 连续动作相关参数
    ACTION_DIM = 2  # 连续动作维度 (vx, vy) - 速度控制
    ACTION_SCALE = 1.0  # 动作缩放因子，控制最大移动速度
    ACTION_BOUND = 1.0  # 动作边界 [-ACTION_BOUND, ACTION_BOUND]
    # 离散动作相关参数 (保留以防需要回退)
    N_ACTIONS = 9  # 离散动作数量 (当使用离散动作时)
    CONTINUOUS_ACTIONS = True  # 是否使用连续动作

    WORLD = False  # whether to use fixed map
    MAP = 'map.xlsx'  # *******************************************
    EPISODE_LEN = 256  # maximum episode length in training # *******************************************
    FOV_SIZE = 11
    WORLD_SIZE = (20, 80)
    OBSTACLE_PROB = (0, 0.3)
    ACTION_COST = -0.3
    IDLE_COST = -0.3
    GOAL_REWARD = 0.0
    APPROACH_REWARD = -0.1
    COLLISION_COST = -2
    BLOCKING_COST = -1


class TrainingParameters:
    lr = 1e-4
    GAMMA = 0.95  # discount factor
    LAM = 0.95  # For GAE
    CLIP_RANGE = 0.2
    MAX_GRAD_NORM = 10
    ENTROPY_COEF = 0.01
    IN_VALUE_COEF = 0.08
    EX_VALUE_COEF = 0.08
    VALUE_COEF = 0.16
    POLICY_COEF = 10
    VALID_COEF = 0.5
    BLOCK_COEF = 0.5
    # 连续动作相关参数
    LOG_STD_INIT = -0.5  # 连续动作标准差的初始对数值 (exp(-0.5) ≈ 0.607)
    LOG_STD_MIN = -2.0   # 标准差最小值
    LOG_STD_MAX = 0.5    # 标准差最大值
    CONTINUOUS_ENTROPY_COEF = 0.01  # 连续动作熵系数

    N_EPOCHS = 10
    N_ENVS = 8  # number of processes
    N_WAIT_ENVS = 4 # async env data collect
    N_MAX_STEPS = 8e7  # maximum number of time steps used in training
    N_STEPS = 2 ** 10  # number of time steps per process per data collection
    MINIBATCH_SIZE = int(2 ** 10)


class NetParameters:
    NET_SIZE = 512
    NUM_CHANNEL = 3  # number of channels of observations -[FOV_SIZE x FOV_SIZEx NUM_CHANNEL]
    GOAL_REPR_SIZE = 0
    N_POSITION = 1024  # maximum number of unique ID
    D_MODEL = NET_SIZE  # for input and inner feature of attention
    D_HIDDEN = 1024  # for feed-forward network
    N_LAYERS = 1  # number of computation block
    N_HEAD = 8
    D_K = 32
    D_V = 32


class SetupParameters:
    SEED = 1234
    USE_GPU_LOCAL = False
    USE_GPU_GLOBAL = True
    NUM_GPU = 1


class RecordingParameters:
    RETRAIN = False
    TENSORBOARD = True
    TXT_WRITER = True
    ENTITY = 'sa'
    TIME = datetime.datetime.now().strftime('%d-%m-%y%H%M')
    EXPERIMENT_PROJECT = 'MAPF'
    EXPERIMENT_NAME = 'SIM2'
    EXPERIMENT_NOTE = ''
    SAVE_INTERVAL = 5e5  # interval of saving model
    BEST_INTERVAL = 1  # interval of saving model with the best performance
    GIF_INTERVAL = 1e6  # interval of saving gif
    EVAL_INTERVAL = TrainingParameters.N_ENVS * TrainingParameters.N_STEPS  # interval of evaluating training model0
    EVAL_EPISODES = 10  # number of episode used in evaluation
    RECORD_BEST = True
    MODEL_PATH = './models' + '/' + EXPERIMENT_PROJECT + '/' + EXPERIMENT_NAME + TIME
    GIFS_PATH = './gifs' + '/' + EXPERIMENT_PROJECT + '/' + EXPERIMENT_NAME + TIME
    SUMMARY_PATH = './summaries' + '/' + EXPERIMENT_PROJECT + '/' + EXPERIMENT_NAME + TIME
    TXT_NAME = 'alg.txt'
    LOSS_NAME = ['all_loss', 'policy_loss', 'policy_entropy', 'critic_loss', 'valid_loss',
                 'blocking_loss', 'clipfrac',
                 'grad_norm', 'advantage']


all_args = {'N_AGENTS': EnvParameters.N_AGENTS, 'N_ACTIONS': EnvParameters.N_ACTIONS,
            'ACTION_DIM': EnvParameters.ACTION_DIM, 'ACTION_SCALE': EnvParameters.ACTION_SCALE,
            'ACTION_BOUND': EnvParameters.ACTION_BOUND, 'CONTINUOUS_ACTIONS': EnvParameters.CONTINUOUS_ACTIONS,
            'MAP': EnvParameters.MAP,
            'EPISODE_LEN': EnvParameters.EPISODE_LEN, 'FOV_SIZE': EnvParameters.FOV_SIZE,
            'WORLD_SIZE': EnvParameters.WORLD_SIZE,
            'OBSTACLE_PROB': EnvParameters.OBSTACLE_PROB,
            'ACTION_COST': EnvParameters.ACTION_COST,
            'IDLE_COST': EnvParameters.IDLE_COST, 'GOAL_REWARD': EnvParameters.GOAL_REWARD,
            'COLLISION_COST': EnvParameters.COLLISION_COST,
            'BLOCKING_COST': EnvParameters.BLOCKING_COST,
            'lr': TrainingParameters.lr, 'GAMMA': TrainingParameters.GAMMA, 'LAM': TrainingParameters.LAM,
            'CLIPRANGE': TrainingParameters.CLIP_RANGE, 'MAX_GRAD_NORM': TrainingParameters.MAX_GRAD_NORM,
            'ENTROPY_COEF': TrainingParameters.ENTROPY_COEF,
            'IN_VALUE_COEF': TrainingParameters.IN_VALUE_COEF, 'EX_VALUE_COEF': TrainingParameters.EX_VALUE_COEF,
            'POLICY_COEF': TrainingParameters.POLICY_COEF,
            'VALID_COEF': TrainingParameters.VALID_COEF, 'BLOCK_COEF': TrainingParameters.BLOCK_COEF,
            'LOG_STD_INIT': TrainingParameters.LOG_STD_INIT, 'LOG_STD_MIN': TrainingParameters.LOG_STD_MIN,
            'LOG_STD_MAX': TrainingParameters.LOG_STD_MAX, 'CONTINUOUS_ENTROPY_COEF': TrainingParameters.CONTINUOUS_ENTROPY_COEF,
            'N_EPOCHS': TrainingParameters.N_EPOCHS, 'N_ENVS': TrainingParameters.N_ENVS,
            'N_MAX_STEPS': TrainingParameters.N_MAX_STEPS,
            'N_STEPS': TrainingParameters.N_STEPS, 'MINIBATCH_SIZE': TrainingParameters.MINIBATCH_SIZE,
            'NET_SIZE': NetParameters.NET_SIZE, 'NUM_CHANNEL': NetParameters.NUM_CHANNEL,
            'GOAL_REPR_SIZE': NetParameters.GOAL_REPR_SIZE,
            'N_POSITION': NetParameters.N_POSITION,
            'D_MODEL': NetParameters.D_MODEL, 'D_HIDDEN': NetParameters.D_HIDDEN, 'N_LAYERS': NetParameters.N_LAYERS,
            'N_HEAD': NetParameters.N_HEAD, 'D_K': NetParameters.D_K, 'D_V': NetParameters.D_V,
            'SEED': SetupParameters.SEED, 'USE_GPU_LOCAL': SetupParameters.USE_GPU_LOCAL,
            'USE_GPU_GLOBAL': SetupParameters.USE_GPU_GLOBAL,
            'NUM_GPU': SetupParameters.NUM_GPU, 'RETRAIN': RecordingParameters.RETRAIN,
            'TENSORBOARD': RecordingParameters.TENSORBOARD, 'TXT_WRITER': RecordingParameters.TXT_WRITER,
            'ENTITY': RecordingParameters.ENTITY,
            'TIME': RecordingParameters.TIME, 'EXPERIMENT_PROJECT': RecordingParameters.EXPERIMENT_PROJECT,
            'EXPERIMENT_NAME': RecordingParameters.EXPERIMENT_NAME,
            'EXPERIMENT_NOTE': RecordingParameters.EXPERIMENT_NOTE,
            'SAVE_INTERVAL': RecordingParameters.SAVE_INTERVAL, "BEST_INTERVAL": RecordingParameters.BEST_INTERVAL,
            'GIF_INTERVAL': RecordingParameters.GIF_INTERVAL, 'EVAL_INTERVAL': RecordingParameters.EVAL_INTERVAL,
            'EVAL_EPISODES': RecordingParameters.EVAL_EPISODES, 'RECORD_BEST': RecordingParameters.RECORD_BEST,
            'MODEL_PATH': RecordingParameters.MODEL_PATH, 'GIFS_PATH': RecordingParameters.GIFS_PATH,
            'SUMMARY_PATH': RecordingParameters.SUMMARY_PATH,
            'TXT_NAME': RecordingParameters.TXT_NAME}
