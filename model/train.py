import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import json
import os

# 1. Տվյալների բեռնում
df = pd.read_csv('data/dataset.csv')
X = torch.tensor(df[['x', 'y', 'z']].values, dtype=torch.float32)
y = torch.tensor(df['target'].values, dtype=torch.float32).view(-1, 1)

# 2. Նեյրոնային ցանցի սահմանում (3 մուտք -> 16 թաքնված -> 8 թաքնված -> 1 ելք)
class SpiralNN(nn.Module):
    def __init__(self):
        super(SpiralNN, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid() # 0-ից 1 միջակայքի համար
        )

    def forward(self, x):
        return self.layers(x)

model = SpiralNN()
criterion = nn.BCELoss() # Loss ֆունկցիա Binary Classification-ի համար
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 3. Մարզման ցիկլ
epochs = 300
history = {"loss": []}

print("Սկսում ենք մարզումը...")
for epoch in range(epochs):
    optimizer.zero_grad()
    outputs = model(X)
    loss = criterion(outputs, y)
    loss.backward()
    optimizer.step()
    
    history["loss"].append(loss.item())
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

# 4. Պահպանում
os.makedirs('model', exist_ok=True)
torch.save(model.state_dict(), 'model/model.pth')
with open('model/history.json', 'w') as f:
    json.dump(history, f)

print("✅ Մարզումն ավարտվեց: Մոդելը պահպանված է 'model/' թղթապանակում:")