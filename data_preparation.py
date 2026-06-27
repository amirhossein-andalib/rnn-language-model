import numpy as np
from hazm import *
import re


class DataPreparation:
    def __init__(self):
        self.normalizer = Normalizer()
        self.tokenizer = WordTokenizer()
        self.word2idx = {}
        self.idx2word = {}
        self.vocab_size = 0

    def normalize(self, text):
        """Normalize Persian text"""
        return self.normalizer.normalize(text)

    def clean_text(self, text):
        """Clean text from unwanted characters (except sentence-ending dot)"""
        # نکته: نقطه‌ی پایان جمله (.) اینجا حذف نمی‌شود — قبل از این متد،
        # خودِ split_sentences از روی همین نقطه جمله‌ها را جدا کرده.
        text = re.sub(r'[،؛؟!«»\(\)\[\]{}]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def tokenize(self, text):
        """Tokenize text"""
        return self.tokenizer.tokenize(text)

    def split_sentences(self, text):
        """Split raw corpus into sentences using the sentence-ending dot"""
        return [s.strip() for s in text.split('.') if s.strip()]

    def tokenize_corpus_with_boundaries(self, text):
        """
        باگ مهم: نسخه‌ی قبلی، نقطه‌ی پایان جمله را همراه بقیه‌ی علائم
        نگارشی حذف می‌کرد و کل کورپوس را به یک رشته‌ی توکن واحد تبدیل
        می‌کرد. نتیجه: مدل یاد می‌گرفت که انتهای یک جمله مستقیماً به
        ابتدای جمله‌ی بعدی (با موضوعی کاملاً متفاوت) وصل است. همچنین
        توکن‌های ویژه‌ی <START> و <END> که در دیکشنری واژگان رزرو شده
        بودند، هیچ‌وقت در داده‌ی آموزشی استفاده نمی‌شدند.
        این متد، هر جمله را جدا نرمال‌سازی/توکنایز می‌کند و با
        <START> ... <END> به دنباله‌ی نهایی اضافه می‌کند تا مرز جمله‌ها
        برای مدل واقعاً معنا داشته باشد.
        """
        all_tokens = []
        for sentence in self.split_sentences(text):
            sentence = self.normalize(sentence)
            sentence = self.clean_text(sentence)
            if not sentence:
                continue
            sent_tokens = self.tokenize(sentence)
            if not sent_tokens:
                continue
            all_tokens.append('<START>')
            all_tokens.extend(sent_tokens)
            all_tokens.append('<END>')
        return all_tokens

    def build_vocabulary(self, tokens):
        """Build word to index mapping"""
        unique_words = sorted(set(tokens))

        # Add special tokens
        self.word2idx = {
            '<PAD>': 0,
            '<UNK>': 1,
            '<START>': 2,
            '<END>': 3
        }

        for word in unique_words:
            if word not in self.word2idx:
                self.word2idx[word] = len(self.word2idx)

        self.idx2word = {idx: word for word, idx in self.word2idx.items()}
        self.vocab_size = len(self.word2idx)

        print(f"   حجم واژگان: {self.vocab_size} کلمه")
        return self.word2idx, self.idx2word

    def texts_to_sequences(self, tokens, sequence_length=5):
        """Convert tokens to input/output sequences"""
        sequences = []
        for i in range(len(tokens) - sequence_length):
            seq = tokens[i:i + sequence_length + 1]
            sequences.append(seq)

        X = []
        y = []
        for seq in sequences:
            X.append([self.word2idx.get(w, 1) for w in seq[:-1]])
            y.append(self.word2idx.get(seq[-1], 1))

        return np.array(X), np.array(y)

    def prepare(self, text, sequence_length=5):
        """Full data preparation pipeline"""
        print("\n⚙️  آماده‌سازی داده‌ها...")
        # باگ مهم: قبلاً اینجا normalize/clean_text/tokenize روی کل
        # کورپوس یک‌جا اجرا می‌شد و مرز جمله‌ها (و توکن‌های <START>/<END>)
        # کاملاً از بین می‌رفت. الان هر جمله جدا پردازش می‌شود.
        tokens = self.tokenize_corpus_with_boundaries(text)
        print(f"   تعداد توکن‌ها: {len(tokens)}")

        self.build_vocabulary(tokens)
        X, y = self.texts_to_sequences(tokens, sequence_length)
        print(f"   تعداد دنباله‌ها: {len(X)}")

        return X, y, tokens


# ── Sample Persian Corpus ──
def get_corpus():
    return """
    زبان‌شناسی علم مطالعه زبان است و به بررسی ساختار زبان می‌پردازد.
    پردازش زبان طبیعی یکی از شاخه‌های مهم هوش مصنوعی است.
    شبکه‌های عصبی بازگشتی برای پردازش داده‌های متوالی استفاده می‌شوند.
    یادگیری عمیق روش‌های جدیدی برای پردازش زبان طبیعی ارائه داده است.
    مدل‌های زبانی می‌توانند متن جدید تولید کنند.
    دانشگاه شیراز یکی از دانشگاه‌های معتبر ایران است.
    زبان فارسی یکی از زبان‌های قدیمی و غنی دنیا است.
    هوش مصنوعی در سال‌های اخیر پیشرفت زیادی داشته است.
    یادگیری ماشین روش‌های مختلفی برای تحلیل داده دارد.
    پردازش متن یکی از کاربردهای اصلی هوش مصنوعی است.
    شبکه‌های عصبی از نورون‌های مصنوعی تشکیل شده‌اند.
    داده‌های زبانی برای آموزش مدل‌های هوش مصنوعی استفاده می‌شوند.
    زبان‌شناسی محاسباتی ترکیبی از زبان‌شناسی و علوم کامپیوتر است.
    مدل‌های ترانسفورمر انقلابی در پردازش زبان طبیعی ایجاد کردند.
    تحلیل احساسات یکی از وظایف مهم پردازش زبان طبیعی است.
    """
