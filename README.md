   ## Key Files

`alg_parameters.py` - Training parameters.

`driver.py` - Main file to run. Holds global training network for PPO.

`eval_model.py` - Evaluates trained model.

`mapf_gym_simple.py` - Defines the classical Reinforcement Learning environment of Multi-Agent Pathfinding.

`model.py` - Defines the neural network-based operation model. 

`net.py` - Defines network architecture.

`runner.py` - A single process for collecting training data. 

   ### Env Install

conda create -n env_name python=3.8

conda activate env_namey

pip install -r .\requirements.txt

   ### Install torch(cuda 2.4.1): https://pytorch.org/get-started/previous-versions/
