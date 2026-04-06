import numpy as np
import torch
import torch.nn as nn
import random
from collections import deque

# AML - Deep Q-Network (RL Agent)
# DL  - Neural network as policy (Module 2: Dropout, Batch Norm)

class DQNNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQNNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),               # DL Module 2 - Dropout
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_size)
        )

    def forward(self, x):
        return self.net(x)

class DQNAgent:
    def __init__(self, state_size, action_size=3,
                 lr=5e-4, gamma=0.99, epsilon=1.0,
                 epsilon_min=0.05, epsilon_decay=0.997,
                 memory_size=5000, batch_size=64):

        self.state_size    = state_size
        self.action_size   = action_size
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size    = batch_size

        self.memory = deque(maxlen=memory_size)
        self.model  = DQNNetwork(state_size, action_size)
        self.target = DQNNetwork(state_size, action_size)
        self.target.load_state_dict(self.model.state_dict())
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.action_size)
        with torch.no_grad():
            q = self.model(torch.FloatTensor(state).unsqueeze(0))
        return q.argmax().item()

    def replay(self):
        if len(self.memory) < self.batch_size:
            return
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states      = torch.FloatTensor(np.array(states))
        next_states = torch.FloatTensor(np.array(next_states))
        rewards     = torch.FloatTensor(rewards)
        dones       = torch.FloatTensor(dones)

        current_q  = self.model(states).gather(1, torch.LongTensor(actions).unsqueeze(1)).squeeze()
        with torch.no_grad():
            max_next_q = self.target(next_states).max(1)[0]
        target_q = rewards + self.gamma * max_next_q * (1 - dones)

        loss = self.criterion(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def update_target(self):
        self.target.load_state_dict(self.model.state_dict())

    def save(self, path="models/dqn_weights.pth"):
        torch.save(self.model.state_dict(), path)
        print(f"DQN saved to {path}")

    def load(self, path="models/dqn_weights.pth"):
        self.model.load_state_dict(torch.load(path))
        self.epsilon = self.epsilon_min