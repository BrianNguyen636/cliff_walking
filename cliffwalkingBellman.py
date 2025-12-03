import gymnasium as gym
# from gymnasium.wrappers import RecordEpisodeStatistics, RecordVideo
# from collections import defaultdict
# import numpy as np
# from tqdm import tqdm
# from matplotlib import pyplot as plt

env = gym.make('CliffWalking-v0',
    render_mode = "human"
)

# env = gym.wrappers.RecordEpisodeStatistics(env, buffer_length=n_episodes)
# env = RecordVideo(env, video_folder="cliffwalking-bellman-agent", name_prefix="eval",
#                   episode_trigger=lambda x: x % record_period == 0)

transitional_model = 1

## Helper function to visualize board and policy
def print_board(board):
    rowCount = 0
    row = ""
    for i in range(len(board)):
        row += str(round(board[i], 2))
        rowCount = rowCount + 1
        if rowCount == 12:
            print(row)
            row =""
            rowCount = 0

## Bellman equation for the max between all neighbouring states
def bellman(state, actions, gamma, values):
    results = []
    for action in actions:


        if (action == 0): 
            next_state = state - 12
        elif (action == 1):
            next_state = state + 1
        elif (action == 2):
            next_state = state + 12
        elif (action == 3): 
            next_state = state - 1

        #remove impossible actions
        if ((state % 12 == 0 and action == 3) or (state < 12 and action == 0)
            or (state >= 36 and action == 2) or (state % 12 == 11 and action == 1)
        ):
            next_state = state

        results.append(reward_function(state, action, next_state) + gamma * values[next_state])
    return max(results)

## Main function to use value iteration to find the optimal policy
def value_iteration(states, actions, gamma, epsilon):
    #Initialize all initial values as 0
    V = {s: 0 for s in states}
        
    iteration = 0

    while True:
        iteration = iteration + 1
        delta = 0
        #For each state
        for s in states:
            #hold the initial value of a state
            v = V[s]

            #Bellman
            V[s] = bellman(s, actions, gamma, V)

            #delta value is abs value of the difference in initial value and bellman updated value
            delta = max(delta, abs(v - V[s]))

        #if the delta converges
        if delta < epsilon:
            break
    print("Iterations:" + str(iteration))

    #Extracting optimal policy
    policy = {}

    for s in states:
        max_reward = -99999
        best_action = -1
        for action in actions:


            if (action == 0): 
                next_state = s - 12
            elif (action == 1):
                next_state = s + 1
            elif (action == 2):
                next_state = s + 12
            elif (action == 3): 
                next_state = s - 1     

            #remove impossible actions
            if ((s % 12 == 0 and action == 3) or (s < 12 and action == 0)
                or (s >= 36 and action == 2) or (s % 12 == 11 and action == 1)
            ):
                next_state = s

            #if reward is new max
            if (V[next_state] > max_reward):
                best_action = action
                max_reward = V[next_state]
        policy[s] = best_action

    return policy, V

## Reward function for the cliff walking
def reward_function(state, action, next_state) -> int:
    #Cliff
    if ((next_state > 36 and next_state < 47) or (state > 36 and state < 47)):
        return -100
    #Target
    if (state == 47):
        return 0
    #anywhere else
    else: return -1


#discounting factor, how much future reward is valued
gamma = 0.8
#convergence epsilon
epsilon = 0.01

policy, values = value_iteration(range(env.observation_space.n), range(4), gamma, epsilon)

print_board(values)
print_board(policy)


obs, info = env.reset()
episode_over = False
#play episode
while not episode_over:
    #Get next action from policy
    action = policy[obs]
    next_obs, reward, terminated, truncated, info = env.step(action)

    #update if environment is done and current observation
    episode_over = terminated or truncated
    obs = next_obs

env.close()