# Sevde Öztürk - Projet de Fin d'Études (GNN)

# Requirements: pip install -r requirements.txt

import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv, GATConv
from torch.nn import Linear
import matplotlib.pyplot as plt

dataset = Planetoid(root='./data/Cora', name='Cora')
data = dataset[0]

class MLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin1 = Linear(dataset.num_node_features, 16)
        self.lin2 = Linear(16, dataset.num_classes)
        
    def forward(self, data):
        x = F.relu(self.lin1(data.x))
        return self.lin2(x)

class GCN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = GCNConv(dataset.num_node_features, 16)
        self.conv2 = GCNConv(16, dataset.num_classes)
        
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.relu(self.conv1(x, edge_index))
        return self.conv2(x, edge_index)

class GAT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # p=0.6 (GAT paper)
        self.conv1 = GATConv(dataset.num_node_features, 8, heads=8, dropout=0.6)
        self.conv2 = GATConv(8 * 8, dataset.num_classes, heads=1, concat=False, dropout=0.6)
        
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.dropout(x, p=0.6, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.6, training=self.training)
        return self.conv2(x, edge_index)

class DeepGCN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(dataset.num_node_features, 16))
        for _ in range(8):
            self.convs.append(GCNConv(16, 16))
        self.convs.append(GCNConv(16, dataset.num_classes))
        
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        for i in range(9):
            x = F.relu(self.convs[i](x, edge_index))
        return self.convs[9](x, edge_index)

class DeepGCN_Skip(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(dataset.num_node_features, 16))
        for _ in range(8):
            self.convs.append(GCNConv(16, 16))
        self.convs.append(GCNConv(16, dataset.num_classes))
        
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.relu(self.convs[0](x, edge_index))
        # skip connections
        for i in range(1, 9):
            x = x + F.relu(self.convs[i](x, edge_index))
        return self.convs[9](x, edge_index)


def train_evaluate(model_name, model_class, epochs=200):
    print(f"Training {model_name}...")
    model = model_class()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    test_acc_hist = []

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(data)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            pred = model(data).argmax(dim=1)
            correct = (pred[data.test_mask] == data.y[data.test_mask]).sum()
            acc = int(correct) / int(data.test_mask.sum())
            test_acc_hist.append(acc)

    print(f"Final Acc: {acc:.4f}\n")
    return test_acc_hist, acc


models_to_run = {
    "MLP (Baseline)": MLP,
    "GCN (2 Couches)": GCN,
    "GAT (2 Couches)": GAT,
    "GCN (10 Couches - Sur-lissage)": DeepGCN,
    "GCN (10 Couches + Skip Connection)": DeepGCN_Skip
}

styles = [
    ('-', 'o'), 
    ('--', 's'),
    ('-.', '^'), 
    (':', 'x'),  
    ((0, (3, 5, 1, 5)), 'D')
]

histories = {}
plt.figure(figsize=(10, 6))

for i, (name, model_cls) in enumerate(models_to_run.items()):
    hist, f_acc = train_evaluate(name, model_cls)
    histories[name] = hist
    
    ls, marker = styles[i]
    plt.plot(hist, label=f"{name} ({f_acc:.1%})",
             linestyle=ls, marker=marker,
             markevery=20, linewidth=2, markersize=5)

plt.xlabel("Époques")
plt.ylabel("Précision de Test")
plt.title("Comparaison des Architectures sur Cora")

plt.legend(loc="lower right", fontsize=9)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()

plt.savefig('cora_karsilastirma.png', dpi=300)
# plt.savefig('cora_karsilastirma.pdf')
plt.show()
