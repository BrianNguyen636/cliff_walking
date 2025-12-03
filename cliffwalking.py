import gymnasium as gym
from gymnasium.wrappers import RecordEpisodeStatistics, RecordVideo
from collections import defaultdict
import numpy as np
from tqdm import tqdm
from matplotlib import pyplot as plt

env = gym.make('CliffWalking-v0',
    render_mode = "rgb_array"
 )

class Agent:
    def __init__(self,
        env,
        learning_rate: float,
        initial_epsilon: float,
        epsilon_decay: float,
        final_epsilon: float,
        discount_factor: float = 0.95,
    ):
        #Initializes q values as zeros
        self.q_values = defaultdict(lambda: np.zeros(env.action_space.n))

        self.lr = learning_rate
        self.discount_factor = discount_factor

        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.final_epsilon = final_epsilon

        self.training_error = []

    #Returns best action with probability 1-epsilon other wise random
    def get_action(self, env, obs:tuple[int, int, bool]) -> int:
        if np.random.random() < self.epsilon:
            return env.action_space.sample()
        else:
            #Greedy action with probability 1-epsilon
            return int(np.argmax(self.q_values[obs]))

    def update(
        self,
        obs: tuple[int, int, bool],
        action: int,
        reward: float,
        terminated: bool,
        next_obs: tuple[int, int, bool],
    ):
        #updates Q value of an action
        future_q_value = (not terminated) * np.max(self.q_values[next_obs])
        temporal_difference = (
            reward + self.discount_factor * future_q_value - self.q_values[obs][action]
        )

        self.q_values[obs][action] = (
            self.q_values[obs][action] + self.lr * temporal_difference
        )
        self.training_error.append(temporal_difference)

    def decay_epsilon(self):
        self.epsilon = max(self.final_epsilon, self.epsilon - self.epsilon_decay)


learning_rate = 0.001
n_episodes = 100_000
start_epsilon = 0.1
epsilon_decay = start_epsilon / (n_episodes / 2)  # reduce the exploration over time
final_epsilon = 0.1
record_period = 10000


agent = Agent(
    env=env,
    learning_rate=learning_rate,
    initial_epsilon=start_epsilon,
    epsilon_decay=epsilon_decay,
    final_epsilon=final_epsilon,
)

env = gym.wrappers.RecordEpisodeStatistics(env, buffer_length=n_episodes)
env = RecordVideo(env, video_folder="cliffwalking-agent", name_prefix="eval",
                  episode_trigger=lambda x: x % record_period == 0)
 
for episode in tqdm(range(n_episodes)):
    obs, info = env.reset()
    episode_over = False

    #play episode
    while not episode_over:
        action = agent.get_action(env, obs)
        next_obs, reward, terminated, truncated, info = env.step(action)

        #update agent
        agent.update(obs, action, reward, terminated, next_obs)

        #update if environment is done and current observation
        episode_over = terminated or truncated
        obs = next_obs

# agent.decay_epsilon()
env.close()


