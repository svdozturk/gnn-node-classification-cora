# Graph Neural Networks for Node Classification on Cora

Code for my senior thesis in Mathematics at Galatasaray University, *Réseaux de neurones sur graphes (GNN)* (May 2026, supervisor: Serap Gürer).

The thesis covers the theory behind graph neural networks: graph theory basics, spectral methods on graphs (the graph Laplacian and the graph Fourier transform), message passing, GCN and GAT. This repository contains the experiment from the last chapter: five models compared on a standard node classification benchmark.

## Question

Does using the graph structure improve node classification? And what happens when a graph convolutional network is made much deeper?

## Data

**Cora** citation network (loaded with `torch_geometric.datasets.Planetoid`): 2,708 scientific papers (nodes), 5,429 citation links (edges), a bag-of-words feature vector per paper, and 7 subject classes. I used the standard semi-supervised split of Kipf & Welling: 140 labelled training nodes and 1,000 test nodes.

## Models

| Model | Description |
|---|---|
| MLP | Baseline. Uses only the node features and ignores the graph. |
| GCN, 2 layers | Graph Convolutional Network (Kipf & Welling, 2017), hidden size 16 |
| GAT, 2 layers | Graph Attention Network (Veličković et al., 2018), 8 attention heads, dropout 0.6 |
| GCN, 10 layers | Deep GCN, to observe over-smoothing |
| GCN, 10 layers + skip connections | Same deep GCN with residual connections between layers |

All models are trained for 200 epochs with Adam (learning rate 0.01, weight decay 5e-4) and cross-entropy loss.

## Results

Test accuracy after 200 epochs:

| Model | Test accuracy |
|---|---|
| MLP (baseline) | 54.1% |
| GCN, 2 layers | **80.4%** |
| GAT, 2 layers | 78.8% |
| GCN, 10 layers | 60.6% |
| GCN, 10 layers + skip connections | 72.2% |

![Test accuracy over epochs](figures/cora_comparison.png)

## Findings

- **The graph structure matters.** The 2-layer GCN improves accuracy from 54.1% to 80.4% compared with the MLP, which sees the same node features but not the citation links.
- **GCN and GAT perform similarly here.** GAT learns attention weights for neighbours, but on Cora it does not beat the simpler GCN.
- **Deeper is not better (over-smoothing).** With 10 layers, accuracy falls to 60.6%: after many rounds of neighbourhood averaging, node representations become too similar to tell apart.
- **Skip connections reduce the problem but do not remove it.** Adding residual connections brings the 10-layer model back to 72.2%, still below the 2-layer GCN.

## How to run

```bash
pip install -r requirements.txt
python cora_gnn.py
```

The script downloads Cora automatically, trains the five models, prints each model's final test accuracy and saves the plot as `cora_karsilastirma.png`. Plot labels are in French, as in the thesis.

No random seed is fixed, so the accuracies can differ slightly from one run to another. The numbers above come from the run reported in the thesis.

## References

1. T. N. Kipf and M. Welling. *Semi-Supervised Classification with Graph Convolutional Networks*. ICLR, 2017.
2. P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò and Y. Bengio. *Graph Attention Networks*. ICLR, 2018.
3. W. L. Hamilton. *Graph Representation Learning*. Morgan & Claypool, 2020.
