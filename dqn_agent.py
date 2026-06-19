import numpy as np, random
from collections import deque
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

class DQNAgent:
    def __init__(self,s,a):
        self.s=s; self.a=a
        self.mem=deque(maxlen=2000)
        self.gamma=0.95
        self.epsilon=1.0
        self.epsilon_min=0.01
        self.epsilon_decay=0.995
        self.model=self.build()

    def build(self):
        m=Sequential([
            Dense(128,input_dim=self.s,activation='relu'),
            Dense(128,activation='relu'),
            Dense(self.a,activation='linear')
        ])
        m.compile(loss='mse',optimizer=Adam(0.001))
        return m

    def act(self,state):
        if np.random.rand()<self.epsilon:
            return random.randrange(self.a)
        return np.argmax(self.model.predict(state,verbose=0)[0])

    def remember(self,s,a,r,ns):
        self.mem.append((s,a,r,ns))

    def replay(self,bs=32):
        if len(self.mem)<bs: return
        batch=random.sample(self.mem,bs)
        for s,a,r,ns in batch:
            t=r+self.gamma*np.max(self.model.predict(ns,verbose=0)[0])
            tf=self.model.predict(s,verbose=0)
            tf[0][a]=t
            self.model.fit(s,tf,epochs=1,verbose=0)
