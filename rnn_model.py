import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, SimpleRNN, LSTM, Dense, Dropout
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')


class RNNLanguageModel:
    def __init__(self, vocab_size, embedding_dim=64,
                 rnn_units=128, model_type='lstm', sequence_length=5):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.rnn_units = rnn_units
        self.model_type = model_type
        # باگ مهم: قبلاً در generate_text عدد ۵ مستقیم نوشته شده بود،
        # جدا از sequence_length واقعی‌ای که مدل با آن آموزش دیده. اگر
        # کسی sequence_length را در main.py عوض می‌کرد، مدل با طول ورودی
        # نادرست feed می‌شد. الان sequence_length واقعاً اینجا ذخیره و
        # در generate_text استفاده می‌شود.
        self.sequence_length = sequence_length
        self.model = self._build_model()

    def _build_model(self):
        """Build RNN/LSTM model"""
        model = Sequential([
            Embedding(
                input_dim=self.vocab_size,
                output_dim=self.embedding_dim,
                name='embedding'
            ),
            LSTM(
                self.rnn_units,
                return_sequences=False,
                name='lstm_1'
            ) if self.model_type == 'lstm' else SimpleRNN(
                self.rnn_units,
                return_sequences=False,
                name='rnn_1'
            ),
            Dropout(0.3),
            Dense(self.rnn_units // 2, activation='relu'),
            Dropout(0.2),
            Dense(self.vocab_size, activation='softmax')
        ])

        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        return model

    def train(self, X, y, epochs=50, batch_size=16):
        """Train the model"""
        print(f"\n🤖 آموزش مدل {self.model_type.upper()}...")
        print(self.model.summary())

        early_stopping = EarlyStopping(
            monitor='loss',
            patience=5,
            restore_best_weights=True
        )

        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping],
            verbose=1
        )

        return history

    def generate_text(self, seed_tokens, word2idx,
                      idx2word, num_words=10, temperature=1.0):
        """Generate text from seed tokens"""
        generated = list(seed_tokens)
        current_sequence = [
            word2idx.get(w, 1) for w in seed_tokens
        ]

        for _ in range(num_words):
            # Pad or trim sequence
            seq = current_sequence[-self.sequence_length:]
            if len(seq) < self.sequence_length:
                seq = [0] * (self.sequence_length - len(seq)) + seq

            seq_array = np.array([seq])
            predictions = self.model.predict(seq_array, verbose=0)[0]

            # Apply temperature
            predictions = np.log(predictions + 1e-10) / temperature
            predictions = np.exp(predictions)
            predictions = predictions / predictions.sum()

            # Sample next word
            next_idx = np.random.choice(
                len(predictions), p=predictions
            )
            next_word = idx2word.get(next_idx, '<UNK>')

            if next_word in ['<PAD>', '<UNK>', '<END>']:
                continue

            generated.append(next_word)
            current_sequence.append(next_idx)

        return ' '.join(generated)
