import torch
import pandas as pd
import plotly.graph_objects as go
import numpy as np

# 1. Սահմանել նույն մոդելը, ինչ train.py-ում
class SpiralNN(torch.nn.Module):
    def __init__(self):
        super(SpiralNN, self).__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(3, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 8),
            torch.nn.ReLU(),
            torch.nn.Linear(8, 1),
            torch.nn.Sigmoid()
        )
    def forward(self, x): return self.layers(x)

model = SpiralNN()
model.load_state_dict(torch.load('model/model.pth'))
model.eval()

# 2. Ստեղծել "Grid" (ցանց) տարածության մեջ ստուգելու համար
x_range = np.linspace(-15, 15, 20)
y_range = np.linspace(-15, 15, 20)
z_range = np.linspace(-15, 15, 20)
grid_x, grid_y, grid_z = np.meshgrid(x_range, y_range, z_range)
grid_points = np.vstack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()]).T
grid_tensor = torch.tensor(grid_points, dtype=torch.float32)

# 3. Մոդելի կանխատեսումը ամբողջ տարածության համար
with torch.no_grad():
    predictions = model(grid_tensor).numpy().flatten()

# 4. Վիզուալիզացիա
fig = go.Figure(data=go.Isosurface(
    x=grid_points[:,0], y=grid_points[:,1], z=grid_points[:,2],
    value=predictions,
    isomin=0.4, isomax=0.6, # Սա ցույց կտա այն "պատը", որը բաժանում է երկու դասերը
    opacity=0.3,
    colorscale='RdBu',
    name="Decision Boundary"
))

# Ավելացնենք նաև օրիգինալ կետերը համեմատության համար
df = pd.read_csv('data/dataset.csv')
fig.add_trace(go.Scatter3d(x=df['x'], y=df['y'], z=df['z'], mode='markers',
                           marker=dict(size=2, color=df['target'], colorscale='RdBu')))

fig.update_layout(title="Neural Network Decision Boundary", template="plotly_dark")
fig.show()