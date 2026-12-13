"""
This contains the Replay Memory module. This stores the transitions of the DQN Agent.
And stabilize and improve the training procedure.
"""
import random
from collections import deque, namedtuple

Transition = namedtuple('Transition', (
    'observation',
    'action',
    'next_observation',
    'reward',
    'game_terminated',
    'next_action_mask'
    )
)


class ReplayMemory(object):
    
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        """Save transition to memory"""
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        """Sample random action"""
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)
