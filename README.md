# RNN Language Model — Persian Text Generation

🌐 English | [فارسی](README.fa.md)

A recurrent neural network language model for Persian
text generation using LSTM and Simple RNN architectures.

## Features
- Persian text preprocessing with Hazm
- Custom vocabulary builder with special tokens (`<PAD>`, `<UNK>`, `<START>`, `<END>`)
- Sentence-boundary-aware sequence generation (each sentence is processed separately with `<START>`/`<END>`)
- Two model architectures:
  - LSTM (Long Short-Term Memory)
  - Simple RNN
- Temperature-based text generation
- Model comparison and evaluation

## Model Architecture
- Embedding Layer (64 dims)
- LSTM / SimpleRNN (128 units)
- Dropout (0.3)
- Dense Layer (64 units, ReLU)
- Dropout (0.2)
- Output Dense (vocab_size, Softmax)

## Bug Fixes from the Original Version
- The `<START>`/`<END>` tokens were reserved in the vocabulary but
  never actually used in the training data (the whole corpus was
  concatenated with no sentence boundaries). Now each sentence is
  processed separately and marked with `<START>`/`<END>`.
- The sequence length (`sequence_length`) in `generate_text` was
  hardcoded to 5, separate from the value the model was actually
  trained with. It's now passed in as a real parameter.

## Installation
```
pip install -r requirements.txt
```

## Usage
```
python main.py
```

## Note
This is a demo with a very small corpus (15 sentences); generated
text may be short or somewhat incoherent — that's an inherent
limitation of the tiny dataset, not a bug.

## Technologies
- Python 3.x
- TensorFlow / Keras
- Hazm — Persian NLP
- NumPy

## Author
Seyed Amirhossein Andalib — Linguistics & NLP
