# RNN Language Model — Persian Text Generation

A recurrent neural network language model for Persian
text generation using LSTM and Simple RNN architectures.

## Features
- Persian text preprocessing with Hazm
- Custom vocabulary builder with special tokens (`<PAD>`, `<UNK>`, `<START>`, `<END>`)
- Sentence-boundary-aware sequence generation (هر جمله جدا با `<START>`/`<END>` پردازش می‌شود)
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

## Bug Fixes از نسخه‌ی اولیه
- توکن‌های `<START>`/`<END>` قبلاً در دیکشنری واژگان رزرو شده بودند ولی
  هیچ‌وقت در داده‌ی آموزشی استفاده نمی‌شدند (کل کورپوس بدون مرز جمله به‌هم
  چسبیده بود). الان هر جمله جدا پردازش و با `<START>`/`<END>` مشخص می‌شود.
- طول دنباله (`sequence_length`) در `generate_text` قبلاً هاردکد (۵) بود،
  جدا از مقداری که مدل واقعاً با آن آموزش دیده بود — الان به‌صورت پارامتر
  واقعی پاس داده می‌شود.

## Installation
```
pip install -r requirements.txt
```

## Usage
```
python main.py
```

## Note
این یک دمو با کورپوس بسیار کوچک (۱۵ جمله) است؛ متن تولیدشده ممکن است
کوتاه یا کمی نامنسجم باشد — این طبیعی و محدودیت اندازه‌ی داده است، نه باگ.

## Technologies
- Python 3.x
- TensorFlow / Keras
- Hazm — Persian NLP
- NumPy

## Author
Seyed Amirhossein Andalib — Linguistics & NLP
