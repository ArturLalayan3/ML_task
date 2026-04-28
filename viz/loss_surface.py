import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# 1. Մոդելի սահմանում
class SpiralNN(nn.Module):
    def __init__(self):
        super(SpiralNN, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(3, 16), nn.ReLU(),
            nn.Linear(16, 8), nn.ReLU(),
            nn.Linear(8, 1), nn.Sigmoid()
        )
    def forward(self, x): return self.layers(x)

model = SpiralNN()
model.load_state_dict(torch.load('model/model.pth'))
df = pd.read_csv('data/dataset.csv')
X = torch.tensor(df[['x', 'y', 'z']].values, dtype=torch.float32)
y = torch.tensor(df['target'].values, dtype=torch.float32).view(-1, 1)
criterion = nn.BCELoss()

# 2. Ստեղծել ցանց (Grid) կշիռների համար
# Մենք մի փոքր կփոխենք մոդելի վերջին շերտի երկու կշիռները
w = model.layers[4].weight.data.clone()
w1_range = np.linspace(w[0, 0] - 2, w[0, 0] + 2, 30)
w2_range = np.linspace(w[0, 1] - 2, w[0, 1] + 2, 30)

Z = np.zeros((30, 30))

for i, w1 in enumerate(w1_range):
    for j, w2 in enumerate(w2_range):
        model.layers[4].weight.data[0, 0] = w1
        model.layers[4].weight.data[0, 1] = w2
        with torch.no_grad():
            outputs = model(X)
            loss = criterion(outputs, y)
            Z[i, j] = loss.item()

# 3. Վիզուալիզացիա
fig = go.Figure(data=[go.Surface(z=Z, x=w1_range, y=w2_range, colorscale='Viridis')])
fig.update_layout(
    title='3D Loss Surface (Optimization Landscape)',
    scene = dict(
        xaxis_title='Weight 1',
        yaxis_title='Weight 2',
        zaxis_title='Loss (Error)'
    ),
    template="plotly_dark"
)
fig.show()