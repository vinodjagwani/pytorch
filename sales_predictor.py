import torch
import torch.nn as nn
import torch.optim as optim

# Customer Data
# age, income, visits
X = torch.tensor([
    [25, 30000, 5],
    [35, 60000, 12],
    [45, 80000, 20],
    [22, 25000, 3],
    [40, 70000, 15],
    [30, 50000, 8]
], dtype=torch.float32)

# Output: 0 = No Buy, 1 = Buy
y = torch.tensor([
    [0],
    [1],
    [1],
    [0],
    [1],
    [0]
], dtype=torch.float32)

# Normalize
X = X / X.max(dim=0).values

# Neural Network
model = nn.Sequential(
    nn.Linear(3, 8),
    nn.ReLU(),
    nn.Linear(8, 1),
    nn.Sigmoid()
)

loss_fn = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Training
for epoch in range(500):
    pred = model(X)
    loss = loss_fn(pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# User Input
print("Enter Customer Data")

age = float(input("Age: "))
income = float(input("Income: "))
visits = float(input("Website Visits: "))

new_customer = torch.tensor([[age, income, visits]], dtype=torch.float32)
new_customer = new_customer / X.max(dim=0).values

result = model(new_customer).item()

if result > 0.5:
    print("Likely to BUY")
else:
    print("Likely NOT to buy")

print("Score:", round(result, 2))