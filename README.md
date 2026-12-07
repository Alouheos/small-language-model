# Small Language Model — Character-Level GPT with PyTorch

A decoder-only Transformer language model implemented from scratch using **PyTorch**, trained on the Tiny Shakespeare dataset to learn character-level language patterns and generate Shakespeare-like text.

This project explores the fundamental components of modern GPT architectures, including token and positional embeddings, causal multi-head self-attention, Transformer decoder blocks, autoregressive generation, and language model training.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Model Architecture](#model-architecture)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Technical Stack](#technical-stack)
- [Model Configuration](#model-configuration)
- [Training Methodology](#training-methodology)
- [Experimental Results](#experimental-results)
- [Text Generation](#text-generation)
- [Installation and Usage](#installation-and-usage)
- [Future Improvements](#future-improvements)
- [Learning Outcomes](#learning-outcomes)
- [References](#references)

---

## Project Overview

The objective of this project is to implement and train a small autoregressive language model based on the GPT (Generative Pre-trained Transformer) architecture.

Unlike large language models that rely on subword tokenization and billions of parameters, this implementation uses **character-level tokenization** and a relatively small Transformer architecture.

The model learns to predict the next character based on the preceding context:

${
P(x_t \mid x_1,x_2,\ldots,x_{t-1})
}$

By learning these conditional probabilities, the model can generate new sequences of text one character at a time.

The implementation covers the complete language modeling pipeline:

1. Text preprocessing and character-level tokenization.
2. Dataset construction and train/validation splitting.
3. Transformer architecture implementation.
4. Causal multi-head self-attention.
5. Model training and optimization.
6. Training and validation performance monitoring.
7. Perplexity-based evaluation.
8. Autoregressive text generation.

## Objectives

The main objectives are:

- Understand the mathematical foundations of Transformer-based language models.
- Implement a decoder-only GPT architecture using PyTorch.
- Understand how causal attention prevents information leakage from future tokens.
- Explore the role of embeddings, attention heads, feed-forward networks, and residual connections.
- Train a language model using cross-entropy loss and gradient-based optimization.
- Evaluate generalization using validation loss and perplexity.
- Experiment with sampling strategies for text generation.

## Model Architecture

The model follows a decoder-only Transformer architecture inspired by GPT.

**Architecture overview:**

```text
                 Input Text
                     |
                     v
          Character-Level Tokenizer
                     |
                     v
              Token Embeddings
                     +
             Positional Embeddings
                     |
                     v
             Embedding Dropout
                     |
                     v
          Transformer Decoder Blocks
                     |
          +----------+----------+
          |                     |
          v                     |
    Causal Multi-Head            |
      Self-Attention             |
          |                     |
          v                     |
    Residual Connection          |
      + LayerNorm                |
          |                     |
          v                     |
    Feed-Forward Network         |
          |                     |
          v                     |
    Residual Connection          |
      + LayerNorm                |
          |                     |
          +---------------------+
                     |
                     v
            Final LayerNorm
                     |
                     v
              Linear Output Head
                     |
                     v
               Token Logits
                     |
                     v
             Next Character Prediction
```

### Main Components

| Component | Description |
|---|---|
| Character Tokenizer | Converts characters into integer token IDs. |
| Token Embeddings | Learns vector representations of characters. |
| Positional Embeddings | Encodes character positions in a sequence. |
| Causal Multi-Head Self-Attention | Learns contextual dependencies while preventing access to future positions. |
| Feed-Forward Network | Applies nonlinear transformations to token representations. |
| Transformer Decoder Block | Combines attention, feed-forward layers, and residual connections. |
| Language Model Output Head | Maps hidden representations to vocabulary logits. |

### Core Implementation Classes

The implementation is organized around the following Python classes:

- `ModelConfiguration`
- `CharacterLanguageModelDataset`
- `CausalMultiHeadSelfAttention`
- `FeedForwardNetwork`
- `TransformerDecoderBlock`
- `CharacterLevelGPTLanguageModel`
- `TrainingValidationLossVisualizer`
- `LearningCurveVisualizer`

The main model also implements:

- `_initialize_weights()`: initializes model parameters.
- `forward()`: performs the forward pass and optionally computes the loss.
- `generate()`: generates new characters autoregressively.

## Dataset

The model is trained on the **Tiny Shakespeare** dataset.

The corpus contains excerpts from Shakespeare's works and is commonly used for educational language modeling experiments.

**Dataset source:**

https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

### Dataset Statistics

| Property | Value |
|---|---:|
| Total characters | 1,115,394 |
| Vocabulary size | 65 |
| Training split | 90% |
| Validation split | 10% |
| Tokenization | Character-level |

### Character-Level Tokenization

Each unique character is assigned an integer ID.

For example:

```text
Input:       "hello"

Token IDs:   [ ... ]
```

The dataset constructs two mappings:

- `character_to_token_id`
- `token_id_to_character`

Training samples use shifted sequences:

```text
Input:   h e l l
Target:  e l l o
```

The model therefore learns to predict the next character at every position.

## Project Structure

A recommended repository organization:

```text
small-language-model/
│
├── notebooks/
│   └── Project2_2.ipynb
│
├── data/
│   └── README.md
│
├── results/
│   └── README.md
│
├── README.md
├── requirements.txt
└── .gitignore
```

The notebook contains the current implementation and experiments. The `data/` directory can document how to obtain the dataset without necessarily storing the full corpus in Git.

## Technical Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep Learning framework |
| NumPy | Numerical operations |
| Matplotlib | Training visualization |
| tqdm | Training progress monitoring |
| Jupyter Notebook | Interactive development and experimentation |
| Google Colab | Notebook execution environment |

## Model Configuration

The notebook includes different configurations depending on whether CUDA is available.

The recorded CPU configuration is:

| Hyperparameter | Value |
|---|---:|
| Transformer layers | 4 |
| Attention heads | 4 |
| Embedding dimension | 128 |
| Maximum sequence length | 128 |
| Batch size | 64 |
| Maximum training steps | 1,500 |
| Initial learning rate | 0.001 |
| Minimum learning rate | 0.0001 |
| Dropout probability | 0.1 |
| Warmup steps | 100 |
| Gradient clipping norm | 1.0 |
| Weight decay | 0.0 |

The CUDA configuration defined in the notebook uses a larger architecture.

## Training Methodology

The model is trained using the following methodology:

**Loss function**

Cross-entropy loss measures the difference between predicted next-character distributions and the actual target characters.


${
\mathcal{L} =
-\frac{1}{N}
\sum_{i=1}^{N}
\log P(x_i \mid x_{<i})
}$

**Optimizer**

Adam is used to update the model parameters.

**Learning rate scheduling**

The learning rate follows two stages:

1. Linear warmup.
2. Cosine decay.

**Gradient clipping**

Gradient clipping is applied to limit the gradient norm and improve training stability.

**Evaluation**

The model is evaluated using:

- Training loss.
- Validation loss.
- Perplexity.

Perplexity is calculated as:


${
\operatorname{Perplexity} = e^{\mathcal{L}_{validation}}
}$

## Experimental Results

The saved training history provides the following observations:

- Training loss decreases progressively.
- Validation loss initially decreases.
- Validation loss reaches its recorded minimum around training step 1,000.
- Validation loss subsequently increases while training loss continues to decrease.

This behavior indicates **overfitting**: the model continues improving on the training data but progressively loses generalization performance.

### Best Recorded Validation Result

| Metric | Recorded value |
|---|---:|
| Training step | 1,000 |
| Validation loss | 1.5254 |
| Perplexity | 4.60 |

These values are taken from the saved notebook training output. The notebook's displayed CPU configuration specifies 1,500 steps, whereas its saved training log reports a run of 6,000 steps. This discrepancy should be resolved when reproducing the experiment.

## Text Generation

The model generates text autoregressively, predicting one character at a time.

Generation supports:

- Temperature sampling.
- Top-k filtering.
- Greedy decoding.
- Autoregressive context updates.

Example configuration:

```python
generated_token_ids = model.generate(
    initial_context_token_ids,
    maximum_new_tokens=500,
    temperature=0.8,
    top_k=40
)
```

Example prompt:

```text
O God, O God!
```

The generated sequence is decoded back into readable text using the dataset's inverse vocabulary mapping.

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/Alouheos/small-language-model.git

cd small-language-model
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install torch numpy matplotlib tqdm jupyter
```

For GPU training, install a PyTorch build compatible with your CUDA environment. Consult the official PyTorch installation guide.

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
notebooks/Project2_2.ipynb
```

**Important:** The current notebook uses Google Colab's Google Drive integration and a Drive-specific dataset path. When running locally, adapt the dataset loading section to use a local `data/input.txt` file, or execute the notebook in Google Colab.

## Future Improvements

Potential directions for further development include:

-
