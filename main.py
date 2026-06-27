from data_preparation import DataPreparation, get_corpus
from rnn_model import RNNLanguageModel
import numpy as np


def main():
    print("=" * 55)
    print("   RNN LANGUAGE MODEL — Persian Text Generation")
    print("=" * 55)

    # ── Step 1: Prepare Data ──
    corpus = get_corpus()
    prep = DataPreparation()
    X, y, tokens = prep.prepare(corpus, sequence_length=5)

    print(f"\n📊 اطلاعات داده:")
    print(f"   حجم واژگان  : {prep.vocab_size}")
    print(f"   تعداد نمونه : {len(X)}")

    # ── Step 2: Train LSTM Model ──
    print("\n" + "=" * 55)
    # نکته: sequence_length را از روی شکل واقعی X می‌گیریم (نه عدد ثابت)
    # تا همیشه با داده‌ی آموزشی هم‌خوان باشد، حتی اگر بالاتر تغییر کند.
    seq_len = X.shape[1]
    lstm_model = RNNLanguageModel(
        vocab_size=prep.vocab_size,
        embedding_dim=64,
        rnn_units=128,
        model_type='lstm',
        sequence_length=seq_len
    )

    history = lstm_model.train(X, y, epochs=50, batch_size=16)

    # Print training results
    final_loss = history.history['loss'][-1]
    final_acc = history.history['accuracy'][-1]
    print(f"\n✅ نتایج آموزش LSTM:")
    print(f"   Loss نهایی    : {final_loss:.4f}")
    print(f"   Accuracy نهایی: {final_acc * 100:.2f}%")

    # ── Step 3: Generate Text ──
    print("\n" + "=" * 55)
    print("✍️  تولید متن:")
    print("=" * 55)

    seed_phrases = [
        ["زبان‌شناسی", "علم", "مطالعه"],
        ["پردازش", "زبان", "طبیعی"],
        ["شبکه‌های", "عصبی", "بازگشتی"],
        ["هوش", "مصنوعی", "در"],
    ]

    for seed in seed_phrases:
        # Check if seed words are in vocabulary
        valid_seed = [w for w in seed if w in prep.word2idx]
        if len(valid_seed) < 2:
            continue

        generated = lstm_model.generate_text(
            seed_tokens=valid_seed,
            word2idx=prep.word2idx,
            idx2word=prep.idx2word,
            num_words=8,
            temperature=0.8
        )

        print(f"🌱 Seed   : {' '.join(valid_seed)}")
        print(f"📝 متن    : {generated}")
        print("-" * 55)

    # ── Step 4: Train Simple RNN for comparison ──
    print("\n" + "=" * 55)
    print("🤖 مقایسه با Simple RNN...")
    print("=" * 55)

    rnn_model = RNNLanguageModel(
        vocab_size=prep.vocab_size,
        embedding_dim=64,
        rnn_units=128,
        model_type='rnn',
        sequence_length=seq_len
    )

    rnn_history = rnn_model.train(X, y, epochs=30, batch_size=16)

    rnn_loss = rnn_history.history['loss'][-1]
    rnn_acc = rnn_history.history['accuracy'][-1]

    print(f"\n📊 مقایسه نهایی:")
    print("=" * 55)
    print(f"{'مدل':<15} {'Loss':<15} {'Accuracy'}")
    print("-" * 55)
    print(f"{'LSTM':<15} {final_loss:<15.4f} {final_acc * 100:.2f}%")
    print(f"{'Simple RNN':<15} {rnn_loss:<15.4f} {rnn_acc * 100:.2f}%")


if __name__ == "__main__":
    main()
