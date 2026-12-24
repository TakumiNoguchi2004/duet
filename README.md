# DuET: Dual-axis Equivariant Transformer

> **Work in progress.** This is a preliminary report (December 2026). Experiments are ongoing, and the results may change.

**TL;DR**: In weight space learning, accounting for permutation symmetries is important because the rows and columns of weight matrices have no inherent order. We propose the Dual-axis Equivariant Transformer (DuET), composed only of operations that commute with independent permutations of the rows and columns of the input weight matrix. We further introduce a permutation-equivariant input embedding that incorporates the relationships between rows and between columns. Through contrastive learning on CLIP weights, DuET learns representations from which the weight matrix type, the encoder (image or text) and the layer depth can be predicted, without supervision on these attributes.

## Method

Given a weight matrix $W \in \mathbb{R}^{m \times n}$ of arbitrary shape, DuET first scales it as $H = W / s$, where $s$ is a positive scaling factor (Experimental setup). Each element of $H$ is embedded into a $c$-dimensional vector, yielding $E^0 \in \mathbb{R}^{m \times n \times c}$, and DuET keeps this $m \times n \times c$ shape throughout its layers. The encoder $f$ satisfies

$$
f(\Pi_r W \Pi_c)=\Pi_r f(W)\Pi_c,
$$

where $\Pi_r$ and $\Pi_c$ are arbitrary row and column permutation matrices. In contrast, slicing each weight matrix into tokens of consecutive weights, row by row, with their [row, column] positions (cf. [Theta](https://weightspacelabs.ai/theta/)) ties each coordinate of a token to a fixed column.

### Input embedding

Permutation-equivariant weight encoders project each weight independently to the hidden channel dimension, for example with random Fourier features (cf. [NFT](https://arxiv.org/abs/2305.13546)) or with a pointwise MLP, that is, one MLP $\varphi:\mathbb{R}\to\mathbb{R}^c$ (Linear, GELU, Linear) applied to each weight independently, $E^0_{ij}=\varphi(H_{ij})$ (pointwise embedding). The initial representation of each weight is then a function of its own value alone. Instead, we incorporate relationships between rows and between columns into the input embedding (relationship-based embedding). With learnable functions $q_r, k_r, q_c, k_c:\mathbb{R}\to\mathbb{R}^c$ (each Linear, GELU, Linear), the relationship between rows $i$ and $l$ and between columns $j$ and $l$ is, for each channel $a$,

$$
D^r_{il,a}=\frac{1}{n}\sum_{k=1}^{n} q_r(H_{ik})_a\, k_r(H_{lk})_a, \quad
D^c_{jl,a}=\frac{1}{m}\sum_{k=1}^{m} q_c(H_{kj})_a\, k_c(H_{kl})_a .
$$

The input embedding is then

$$
E^0_{ij,a}=H_{ij}+\frac{1}{m}\sum_{l=1}^{m} D^r_{il,a}H_{lj}+\frac{1}{n}\sum_{l=1}^{n} H_{il}D^c_{jl,a}.
$$

### DuET layer

Each layer consists of row and column attention followed by a feed-forward network, each preceded by a normalization over all weights and channels of the weight matrix and wrapped in a residual connection. We employ row and column attention that computes attention scores between entire rows and between entire columns (cf. [MSA Transformer](https://proceedings.mlr.press/v139/rao21a/rao21a.pdf), [NFT](https://arxiv.org/abs/2305.13546)), with one head per channel. For each channel,

$$
P^r=\mathrm{softmax}\left(\frac{Q^r(K^r)^\top}{\sqrt{n}}\right), \quad
Y^r=P^rV^r,
$$

$$
P^c=\mathrm{softmax}\left(\frac{(Q^c)^\top K^c}{\sqrt{m}}\right), \quad
Y^c=V^c(P^c)^\top.
$$

The two outputs are combined through learnable gates. All parameters are shared across rows and columns, and no positional encoding is used.

### Readout

For tasks requiring a fixed-dimensional representation, the output of DuET can be aggregated by any readout invariant to row and column permutations. In our experiments, we use cross-attention from eight learned query embeddings.

## Experiments

We perform contrastive learning on the weights of ViT-S CLIP models from the [LAION scaling-law model collection](https://arxiv.org/abs/2506.04598).

Two weight matrices from the same training run form a positive pair, while weight matrices from different runs form negative pairs. No labels indicating weight matrix type, encoder, or layer depth are used during contrastive learning.

### Experimental setup

- **Dataset:** 324 CLIP training runs (229 train / 45 validation / 50 test).
- **Input:** Query, key, value, and output projection weight matrices (384 × 384) from both encoders. During training, each weight matrix is a random subset of 128–384 rows and columns; test weight matrices are used whole.
- **Scaling:** The two settings differ in whether differences in magnitude between weight matrices are kept. *Constant*: $s$ is one constant for the whole dataset (the RMS over 400 training weight matrices), so differences in magnitude between weight matrices are kept. *RMS*: $s$ is the RMS of each weight matrix, so every input has unit RMS and these differences are removed. During training, one of the two is chosen at random for each weight matrix; results are reported for both.
- **Encoder:** 4 DuET layers, 128 channels.
- **Readout:** Cross-attention from 8 learned query embeddings (2 blocks), concatenated into a 1024-dimensional vector, followed by a projection head (BatchNorm, Linear 256, BatchNorm, ReLU, Linear 128).
- **Objective:** InfoNCE on 128-dimensional normalized representations.
- **Baseline:** As a baseline, we consider DuET with the pointwise embedding.

### Same-run retrieval

The query is one weight matrix of a test run. The gallery contains, from each of the 50 test runs, the weight matrix in a given relation to the query: the same type in the next layer (Layer +1), the same type 8 layers deeper (Layer +8), the key or output weight matrix of the same layer (Q → K, Q → O), or the weight matrix of the same type and layer in the other encoder of the CLIP pair (Image ↔ text). R@1 is the fraction of queries whose nearest gallery weight matrix comes from the same run; random retrieval yields 0.02.

| Input embedding | Scale | Layer +1 | Layer +8 | Q → K | Q → O | Image ↔ text |
|---|---|---|---|---|---|---|
| Pointwise | Constant | .520 | .246 | .549 | **.247** | .260 |
| Relationship-based | Constant | **.530** | **.267** | **.598** | .234 | **.297** |
| Pointwise | RMS | .439 | .199 | .472 | .159 | .198 |
| Relationship-based | RMS | **.451** | **.201** | **.520** | **.174** | **.236** |

DuET retrieves weight matrices from the same training run across different layers, projection types, and encoders. The proposed input embedding improves retrieval in most settings.

### Linear probing

We evaluate the learned representations using linear probes on the frozen 1024-dimensional readout features.

| Input embedding | Scale | Weight matrix type | Image / text | Depth ordering |
|---|---|---|---|---|
| Pointwise, untrained | Constant | .796 | .749 | .730 |
| Pointwise | Constant | .947 | .920 | .820 |
| Relationship-based | Constant | .947 | **.939** | **.851** |
| Pointwise | RMS | .948 | .912 | .815 |
| Relationship-based | RMS | **.951** | **.935** | **.844** |

Although the contrastive objective uses only training-run identity, linear probes on the learned representations predict weight matrix type, encoder and depth more accurately than on an untrained encoder.

### Ablation study

Variants of the input embedding (constant scaling):

- **(a)** Relationship-based.
- **(b)** (a) without the first term $H_{ij}$.
- **(c)** (a) with a feed-forward network applied to the relationships, $D \leftarrow D+\mathrm{FFN}(\mathrm{LN}(D))$ for $D^r$ and $D^c$ (channels $128 \to 512 \to 128$).
- **(d)** (c) without the first term $H_{ij}$.

| Input embedding | Layer +1 | Layer +8 | Q → K | Q → O | Image ↔ text |
|---|---|---|---|---|---|
| (a) | **.530** | **.267** | **.598** | **.234** | **.297** |
| (b) | .336 | .124 | .216 | .096 | .102 |
| (c) | .524 | .241 | .574 | .233 | .253 |
| (d) | .396 | .182 | .352 | .141 | .141 |

Keeping the weight's own value $H$ in the input embedding appears important ((a) vs. (b), (c) vs. (d)), while the feed-forward network on the relationships does not improve retrieval ((a) vs. (c)).

## Future work

- Evaluation across model architectures and sizes.
- Comparison with existing weight encoders and statistical baselines.
- Evaluation on independently row- and column-permuted MNIST.
- Extension to larger-scale weight representation learning.

The current results are based on a single seed per configuration.

## How to cite

```bibtex
@misc{noguchi2026duet,
    title  = {DuET: Dual-axis Equivariant Transformer},
    author = {Takumi Noguchi},
    year   = {2026},
    month  = {December},
    url    = {https://github.com/TakumiNoguchi2004/duet}
}
```
