# DuET: Dual-axis Equivariant Transformer

> **Work in progress.** This is a preliminary report (December 2026). Experiments are ongoing, and the results may change.

**TL;DR**: In weight space learning, accounting for permutation symmetries is important because the rows and columns of weight matrices have no inherent order. We propose the Dual-axis Equivariant Transformer (DuET), composed only of operations that commute with independent permutations of the rows and columns of the input weight matrix. We further introduce a permutation-equivariant input embedding that incorporates the relationships between rows and between columns. We train DuET on CLIP weights with contrastive learning, where weight matrices from the same training run form positive pairs. Given a weight matrix from one encoder (image or text), DuET retrieves the corresponding weight matrix in the other encoder of the same CLIP model among 50 test runs with an R@1 of .297 (random: .02). Although the training objective uses only training-run identity, linear probing suggests that the learned representations also capture the role of each weight matrix within the network: its type, its relative depth, and whether it belongs to the image or text encoder.

![MNIST test images, the permuted images given to the models, and the predictions of DuET and the CNN](assets/permuted_mnist.png)

**Figure 1.** MNIST with randomly permuted rows and columns, a simple benchmark for permutation equivariance ([Experiment 3](#experiment-3-row--and-column-permuted-mnist)). Examples that DuET classifies correctly, and the predictions of a CNN on them.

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

For tasks requiring a fixed-dimensional representation, the output of DuET can be aggregated by any readout invariant to row and column permutations, such as average pooling, max pooling, or cross-attention from learned query embeddings. In our experiments, we use cross-attention with eight queries.

## Experiments

### Experiment 1: Contrastive learning on CLIP weights

We examine what DuET can learn about neural networks through contrastive learning alone. Two weight matrices from the same training run form a positive pair, while weight matrices from different runs form negative pairs. We then test whether the learned representations also capture properties for which no labels are provided during training, such as the weight matrix type, the layer depth, and whether the weight matrix belongs to the image or text encoder. In future work, we aim to use such representations to study similarities among more diverse models.

#### Experimental setup

- **Dataset:** For contrastive learning, we use the [LAION scaling-law model collection](https://arxiv.org/abs/2506.04598), which contains more than 4,600 training runs that vary in training data, number of training samples, and hyperparameters. The collection does not include widely used checkpoints such as OpenAI CLIP, so these can be reserved for testing and analysis. From this collection, we use 324 training runs of ViT-S CLIP models, each trained on at least 30M samples ([list](data/clip_runs.csv)), and split them by run into 229 for training, 45 for validation, and 50 for testing.
- **Input:** Each input is a single query, key, value, or output projection weight matrix (384 × 384) from either encoder. During training, each input is a random subset of 128–384 rows and columns of the weight matrix; test weight matrices are used whole.
- **Scaling:** The two settings differ in whether differences in magnitude between weight matrices are kept. *Constant*: $s$ is one constant for the whole dataset (the RMS over 400 training weight matrices), so differences in magnitude between weight matrices are kept. *RMS*: $s$ is the RMS of each weight matrix, so every input has unit RMS and these differences are removed. During training, one of the two is chosen at random for each weight matrix; results are reported for both.
- **Input embedding:** We compare the pointwise and relationship-based embeddings.
- **Encoder:** 4 DuET layers, 128 channels.
- **Readout:** Cross-attention from 8 learned query embeddings (2 blocks), concatenated into a 1024-dimensional vector, followed by a projection head (BatchNorm, Linear 256, BatchNorm, ReLU, Linear 128).
- **Objective:** InfoNCE (temperature 0.1) on 128-dimensional normalized representations. Each step uses two weight matrices from each of 16 training runs.
- **Training:** AdamW (learning rate $10^{-4}$) and early stopping on validation same-run retrieval R@1, evaluated every 300 steps (patience 8).

#### Same-run retrieval

The query is one weight matrix of a test run. The gallery contains, from each of the 50 test runs, the weight matrix in a given relation to the query: the same type in the next layer (Layer +1), the same type 8 layers deeper (Layer +8), the key or output weight matrix of the same layer (Q → K, Q → O), or the weight matrix of the same type and layer in the other encoder of the CLIP pair (Image ↔ text). R@1 is the fraction of queries whose nearest gallery weight matrix comes from the same run; random retrieval yields 0.02.

**Table 1.** Same-run weight matrix retrieval on CLIP models under two input scaling settings (R@1).

| Method | Scale | Layer +1 | Layer +8 | Q → K | Q → O | Image ↔ text |
|---|---|---|---|---|---|---|
| DuET (pointwise) | Constant | .520 | .246 | .549 | **.247** | .260 |
| DuET (relationship-based) | Constant | **.530** | **.267** | **.598** | .234 | **.297** |
| DuET (pointwise) | RMS | .439 | .199 | .472 | .159 | .198 |
| DuET (relationship-based) | RMS | **.451** | **.201** | **.520** | **.174** | **.236** |

Table 1 shows that DuET retrieves weight matrices from the same training run across different layers, projection types, and encoders. The relationship-based embedding improves retrieval in most settings.

#### Linear probing

We evaluate the learned representations using linear probes on the frozen 1024-dimensional readout features. We report test accuracy; *Depth ordering* is the fraction of pairs of weight matrices of the same type, from the same encoder and training run, for which the probe correctly predicts which one is in the deeper layer.

**Table 2.** Linear probing of weight matrix type, image or text encoder, and relative layer depth (accuracy).

| Method | Scale | Weight matrix type | Image / text | Depth ordering |
|---|---|---|---|---|
| DuET (pointwise), untrained | Constant | .796 | .749 | .730 |
| DuET (pointwise) | Constant | **.947** | .920 | .820 |
| DuET (relationship-based) | Constant | **.947** | **.939** | **.851** |
| DuET (pointwise) | RMS | .948 | .912 | .815 |
| DuET (relationship-based) | RMS | **.951** | **.935** | **.844** |

The results in Table 2 suggest that contrastive learning based only on training-run identity also leads DuET to capture the role of each weight matrix within the network: its type, its relative depth, and whether it belongs to the image or text encoder.

#### Ablation study

Table 3 compares the following variants of the input embedding with constant scaling:

- **(a)** Relationship-based.
- **(b)** (a) without the first term $H_{ij}$.
- **(c)** (a) with a feed-forward network applied to the relationships, $D \leftarrow D+\mathrm{FFN}(\mathrm{LN}(D))$ for $D^r$ and $D^c$ (channels $128 \to 512 \to 128$).
- **(d)** (c) without the first term $H_{ij}$.

**Table 3.** Ablation study of the relationship-based input embedding on same-run retrieval (R@1, constant scaling).

| Input embedding | Layer +1 | Layer +8 | Q → K | Q → O | Image ↔ text |
|---|---|---|---|---|---|
| (a) | **.530** | **.267** | **.598** | **.234** | **.297** |
| (b) | .411 | .174 | .304 | .147 | .155 |
| (c) | .524 | .241 | .574 | .233 | .253 |
| (d) | .445 | .210 | .407 | .137 | .196 |

Table 3 shows that keeping the weight's own value $H$ in the input embedding improves retrieval ((a) vs. (b), (c) vs. (d)), whereas applying a feed-forward network to the relationships $D^r$ and $D^c$ does not ((a) vs. (c)).

### Experiment 2: Masked weight reconstruction

With potential applications in [Weight-Space Programming (WSP)](https://rikiyat.github.io/blog/weight-space-programming/) in mind, we investigate the ability of DuET not only to encode weights but also to manipulate them. As a first step, we consider masked weight reconstruction, in which DuET is trained to reconstruct the masked weights of a weight matrix from the unmasked ones.

#### Experimental setup

- **Dataset:** The same CLIP training runs and splits as in Experiment 1.
- **Input:** Each input is a single query, key, value, or output projection weight matrix (384 × 384) from either encoder, used whole in both training and testing.
- **Scaling:** We use the same two settings as in Experiment 1, and choose one of them at random for each weight matrix during training. The RMS is computed over the unmasked weights only.
- **Masking:** One of four types: 2% of the weights at random (*Random 2%*), one row (*Row*), one column (*Column*), or one contiguous block with sides of 8 to 32 (*Block*).
- **Input embedding:** We assign a shared learned vector to each masked position, and compute the input embeddings of Experiment 1 from the unmasked weights only.
- **Encoder:** 4 DuET layers, 128 channels.
- **Output:** One linear layer ($128 \to 1$) applied to the output of the last layer at each position.
- **Objective:** Mean squared error on the masked weights. 16 weight matrices per step.
- **Training:** AdamW (learning rate $10^{-4}$) and early stopping on validation $R^2$ averaged over the four mask types, evaluated every 300 steps (patience 8).
- **Metric:** The coefficient of determination ($R^2$) over all masked weights of the test weight matrices, for each mask type. Predicting zero for every masked weight yields $R^2 \approx 0$.

#### Results

**Table 4.** Weight reconstruction under four masking patterns and two input scaling settings ($R^2$).

| Method | Scale | Random 2% | Row | Column | Block |
|---|---|---|---|---|---|
| DuET (pointwise) | Constant | .454 | **.029** | .026 | .406 |
| DuET (relationship-based) | Constant | **.458** | **.029** | **.027** | **.407** |
| DuET (pointwise) | RMS | .444 | .029 | .024 | **.400** |
| DuET (relationship-based) | RMS | **.448** | **.030** | **.025** | **.400** |

Table 4 shows that DuET partially reconstructs randomly masked weights and masked blocks, whereas a masked entire row or column is hardly reconstructed. The two input embeddings perform similarly. Figure 2 shows examples of block reconstruction.

![Masked input, ground truth, and prediction of DuET for four weight matrices](assets/masked_reconstruction.png)

**Figure 2.** Examples of block reconstruction by DuET for query, key, value, and output projection weight matrices ($W^Q$, $W^K$, $W^V$, $W^O$), selected from the test examples with the highest $R^2$. The input is the whole 384 × 384 weight matrix; each panel shows only the 40 × 40 region around the masked block (black frame). MSE and $R^2$ are computed over the masked weights.

### Experiment 3: Row- and column-permuted MNIST

We classify MNIST images whose rows and columns are randomly permuted, treating each image as a 28 × 28 matrix. Although this is not a weight space learning task, it serves as a simple benchmark for permutation equivariance.

#### Experimental setup

- **Data:** The 60,000 MNIST training images are split into 50,000 for training and 10,000 for validation, and the 10,000 test images are used for testing. The rows and columns of each image are permuted at random (*Permuted*). For reference, the CNN is also trained and tested on the original images (*Original*).
- **DuET:** The same architecture as in Experiment 1 (4 layers, 128 channels, readout, and projection head) with either input embedding, except that the projection head has 10 outputs without normalization.
- **CNN:** The network of the [PyTorch MNIST example](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/mnist/main.py).
- **Training:** The same for all models: cross-entropy, AdamW (learning rate $10^{-4}$, batch size 256), and early stopping on validation accuracy, evaluated every epoch (patience 8).

#### Results

**Table 5.** Classification of original and row- and column-permuted MNIST images (accuracy, %).

| Method | Parameters | Images | Test accuracy |
|---|---|---|---|
| CNN | 1.20M | Original | 99.11 |
| CNN | 1.20M | Permuted | 42.20 |
| DuET (pointwise) | 2.00M | Permuted | 92.51 |
| DuET (relationship-based) | 2.05M | Permuted | 91.62 |

Table 5 shows that DuET achieves an accuracy of about 92% on permuted MNIST, substantially higher than the CNN (42.20%). The relationship-based embedding does not improve accuracy over the pointwise embedding on this task.

## Code

The code reproduces all tables and figures of this report. Install the dependencies with `pip install -r requirements.txt`. The training and evaluation scripts require a CUDA GPU; our runs used one GPU with 32 GB of memory (`--chunk` reduces the memory usage of Experiments 1 and 2).

```python
import torch
from duet import DuET

encoder = DuET(c=128, depth=4, embedding="relationship")
H = torch.randn(2, 384, 256)   # two scaled weight matrices of any shape
E = encoder(H)                 # (2, 384, 256, 128)
```

### Checkpoints

The checkpoints of all models in this report are available on [Hugging Face](https://huggingface.co/TakumiNoguchi/duet) and can be used in place of `runs/<name>/best.safetensors` in the evaluation commands below:

```bash
hf download TakumiNoguchi/duet --local-dir checkpoints
```

```python
from duet import load_model

model, info = load_model("checkpoints/contrastive_relationship.safetensors")
W = torch.randn(1, 384, 384) * info["scale"]   # a weight matrix
features = model.features(W / info["scale"])   # (1, 1024), constant scaling
```

### CLIP weights

The CLIP weights are not included in this repository. [data/clip_runs.csv](data/clip_runs.csv) lists the 324 training runs of Experiments 1 and 2 with their split, architecture, training data, number of training samples, and checkpoint epoch. The following command downloads the query, key, value, and output projection weights of these runs from the [LAION collection on Hugging Face](https://huggingface.co/laion/scaling-laws-for-comparison) (about 18 GB of traffic, 9 GB on disk):

```bash
python scripts/prepare_clip_weights.py --out weights
```

### Experiment 1

```bash
python scripts/train_contrastive.py --embedding relationship --out runs/contrastive_relationship
python scripts/eval_contrastive.py --checkpoint runs/contrastive_relationship/best.safetensors --out results/contrastive_relationship
python scripts/eval_contrastive.py --untrained --tasks probing --out results/contrastive_untrained
```

`--embedding` is `pointwise` or `relationship`. For the ablation study, (a) is `relationship`, (b) `relationship_no_weight`, (c) `relationship_ffn`, and (d) `relationship_ffn_no_weight`; we used `--chunk 2` for (c) and (d).

### Experiment 2

```bash
python scripts/train_reconstruction.py --embedding relationship --out runs/reconstruction_relationship
python scripts/eval_reconstruction.py --checkpoint runs/reconstruction_relationship/best.safetensors --out results/reconstruction_relationship
python scripts/plot_reconstruction.py --checkpoint runs/reconstruction_relationship/best.safetensors --results results/reconstruction_relationship --out figure2.png
```

### Experiment 3

MNIST is downloaded automatically.

```bash
python scripts/train_mnist.py --model duet --embedding pointwise --out runs/mnist_duet_pointwise
python scripts/train_mnist.py --model duet --embedding relationship --out runs/mnist_duet_relationship
python scripts/train_mnist.py --model cnn --images permuted --out runs/mnist_cnn_permuted
python scripts/train_mnist.py --model cnn --images original --out runs/mnist_cnn_original
python scripts/plot_mnist.py --duet runs/mnist_duet_relationship/test.jsonl --cnn runs/mnist_cnn_permuted/test.jsonl --out figure1.png
```

## Future work

- Investigation of when the relationship-based embedding is beneficial.
- Evaluation across model architectures and sizes.
- Comparison with existing weight encoders and statistical baselines.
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
