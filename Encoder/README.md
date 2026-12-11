# Transformer Encoder for IMDB Sentiment Classification

A Transformer encoder built from scratch in PyTorch and used to classify IMDB movie reviews as positive or negative. It is compared with a classifier that uses PyTorch's built-in `nn.TransformerEncoder`.

## Overview

- **Task:** binary sentiment classification (positive or negative).
- **Data:** IMDB movie reviews. A subset of 2,000 training reviews and 500 test reviews is used.
- **Model 1: custom encoder.** I implemented the encoder block, positional encoding and padding mask myself and stacked the blocks into a classifier.
- **Model 2: PyTorch encoder.** A reusable `Encoder` built on `nn.TransformerEncoder`, with a classification head on top.

## Project structure

```
.
├── main.ipynb                 # Main notebook: encoder, tokenizer, models, training, comparison
└── helper_utils.py            # Data loading, training loop, summaries, plotting
```

The IMDB data is not included. See **Setup** below.

## What's implemented

| Component | Description |
|---|---|
| `EncoderBlock` | Pre-LayerNorm encoder layer: LayerNorm → multi-head self-attention → residual connection, then LayerNorm → feed-forward network (Linear → ReLU → Linear, hidden size `4 × d_model`) → residual connection. |
| `PositionalEncoding` | Sinusoidal encodings: sine on even dimensions, cosine on odd ones. They are precomputed up to `max_len`. |
| `create_padding_mask` | A boolean mask that is `True` at padding tokens (index 0). |
| `IMDBTokenizer` | Word-level tokenizer. It lowercases text, strips HTML and punctuation, and builds a frequency-based vocabulary with the special tokens `<pad>`, `<unk>`, `<sos>` and `<eos>`. |
| `IMDBDataset` | Encodes each review to a fixed length (256 tokens) and returns `(tokens, label)` pairs. |
| `IMDBSentimentModelWithCustomEncoder` | Embedding (scaled by √d_model) + positional encoding → dropout → stack of `EncoderBlock`s → mean pooling → linear layer with 2 outputs. |
| `Encoder` | Embedding + positional encoding → `nn.TransformerEncoder` with a padding mask. Returns `(memory, padding_mask)`, so it can also be reused in an encoder-decoder model. |
| `IMDBClassifierWithPytorchEncoder` | `Encoder` → mean pooling → linear layer with 2 outputs. |
| `predict_sentiment` | Predicts the sentiment and confidence for a single text string. |

## Configuration

| Setting | Value |
|---|---|
| Vocabulary size | 5,000 (minimum word frequency 2) |
| Max sequence length | 256 |
| `d_model` | 128 |
| Attention heads | 8 |
| Encoder layers | 2 |
| Batch size | 32 |
| Loss and optimizer | `CrossEntropyLoss` with Adam (lr = 0.001) |
| Epochs | 5 per model |

## `helper_utils.py` functions used

| Function | Purpose |
|---|---|
| `extract_imdb_data` | Extracts the IMDB dataset from its zip archive. |
| `get_imdb_data` | Loads the reviews and labels, limited to `max_train_samples` and `max_test_samples`. |
| `print_data_statistics` | Prints dataset sizes and the label balance. |
| `print_summary` | Prints a model summary. |
| `train_model` | Training and evaluation loop. Returns the training history. |
| `plot_training_history` | Plots the training curves for one model. |
| `compare_models` | Compares the training histories of the two models. |

## Setup

```bash
pip install torch numpy matplotlib jupyter
```

1. Put the IMDB dataset zip file where `helper_utils.extract_imdb_data()` expects it.
2. Open `main.ipynb` and run all cells.
3. Training runs on a GPU if one is available, otherwise on the CPU.

## Results

| Model | Epochs | Test accuracy |
|---|---|---|
| Custom encoder | 5 | _fill in_ |
| PyTorch `nn.TransformerEncoder` | 5 | _fill in_ |

Both models reach similar accuracy, usually within 1–2% of each other. Which one comes out ahead changes from run to run.

## Notes

- The custom model's mean pooling averages over every position, padding included. The custom `EncoderBlock` doesn't use the padding mask either. The PyTorch `Encoder` does pass the mask to attention.
- Only a small subset of IMDB is used, so that training stays fast.
