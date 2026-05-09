# Custom LLM

## What it is
This project is a from-scratch implementation of a Large Language Model (LLM) inspired by the GPT architecture. It demonstrates the core components of modern generative AI, built entirely using PyTorch and the `tiktoken` library for subword tokenization.

## Architecture
The model follows a decoder-only Transformer architecture:
- **Embedding Layer**: Token and learned positional embeddings.
- **Transformer Layers**: 6 layers of masked multi-head self-attention.
- **Feed-Forward**: MLP blocks with GELU activation.
- **Normalisation**: LayerNorm applied before each sub-layer (pre-norm).
- **Output**: Linear projection back to the vocabulary size (50,257 tokens).

## Dataset
The model is trained on a custom text corpus. 
- **Files**: `train_data.txt` and `val_data.txt`.
- **Location**: These files should be placed in a `datasets/` folder sibling to the project directory (at `../datasets/`).
- **Loading**: Data is loaded directly using Python's `open()` function and tokenized using the GPT-2 byte-pair encoding (BPE) via the `tiktoken` library.

## Training
- **Device**: Optimized for CPU training using multiple threads.
- **Optimizer**: AdamW with weight decay (0.1).
- **Loss Function**: Cross-Entropy Loss.
- **Features**: Gradient clipping (max_norm=1.0) and auto-saving functionality to prevent data loss during long runs.

## Results
The model is capable of generating coherent text sequences from a given prompt. It supports text generation with configurable:
- **Max New Tokens**: Length of generation.
- **Temperature**: Control over randomness/creativity.
- **Top-k Sampling**: Filtering the top K most likely tokens.
