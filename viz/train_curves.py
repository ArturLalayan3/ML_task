import plotly.graph_objects as go
import json

with open('model/history.json', 'r') as f:
    history = json.load(f)

fig = go.Figure()
fig.add_trace(go.Scatter(y=history['loss'], mode='lines', name='Training Loss', line=dict(color='cyan')))

fig.update_layout(
    title="Training Loss Over Epochs",
    xaxis_title="Epoch",
    yaxis_title="Loss",
    template="plotly_dark"
)

fig.write_html('outputs/train_curves.html')
fig.show()