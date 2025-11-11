import pandas as pd
import numpy as np
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk
from collections import Counter
import logging
import json
import argparse
import sys

# LSTM imports (optional, requires TensorFlow)
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    LSTM_AVAILABLE = True
except ImportError:
    LSTM_AVAILABLE = False
    print("⚠️ TensorFlow not available. LSTM sentiment analysis will be skipped.")

nltk.download('vader_lexicon', quiet=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LexiconSentimentAnalyzer:
    """
    Lexicon-based sentiment analysis using VADER (Valence Aware Dictionary 
    and sEntiment Reasoner). Designed for social media and short text.
    
    Outputs: Positive, Negative, Neutral, Compound (-1 to 1) scores.
    """
    
    def __init__(self):
        """Initialize VADER sentiment analyzer."""
        self.analyzer = SentimentIntensityAnalyzer()
        self.sentiment_distribution = Counter()
        self.polarity_scores = []
        
        # Custom lexicon for product reviews
        self.custom_lexicon = {
            'excellent': 0.9,
            'amazing': 0.9,
            'great': 0.8,
            'good': 0.7,
            'decent': 0.5,
            'ok': 0.3,
            'poor': -0.7,
            'bad': -0.8,
            'terrible': -0.9,
            'waste': -0.8,
            'disappointing': -0.8,
            'broken': -0.8,
            'defective': -0.8,
            'bug': -0.6,
            'issue': -0.5,
            'problem': -0.6,
            'reliable': 0.8,
            'durable': 0.8,
            'sturdy': 0.7,
            'fragile': -0.7,
            'overpriced': -0.7,
            'cheap': -0.5,
            'affordable': 0.6,
            'worth': 0.7,
        }
    
    def get_sentiment_scores(self, text):
        """
        Get VADER sentiment scores for text.
        
        Output:
        - positive: 0-1 (intensity of positive sentiment)
        - negative: 0-1 (intensity of negative sentiment)
        - neutral: 0-1 (proportion of neutral text)
        - compound: -1 to 1 (normalized aggregate score)
        
        Args:
            text (str): Input text
        
        Returns:
            dict: Sentiment scores
        """
        scores = self.analyzer.polarity_scores(text)
        return scores
    
    def classify_sentiment(self, compound_score, threshold_positive=0.05, threshold_negative=-0.05):
        """
        Classify sentiment based on compound score.
        
        Args:
            compound_score (float): VADER compound score (-1 to 1)
            threshold_positive (float): Threshold for positive sentiment
            threshold_negative (float): Threshold for negative sentiment
        
        Returns:
            str: 'positive', 'negative', or 'neutral'
        """
        if compound_score >= threshold_positive:
            return 'positive'
        elif compound_score <= threshold_negative:
            return 'negative'
        else:
            return 'neutral'
    
    def analyze_review(self, text, rating=None):
        """
        Complete sentiment analysis for a single review.
        
        Args:
            text (str): Review text
            rating (float): Optional star rating (1-5) for comparison
        
        Returns:
            dict: Sentiment analysis results
        """
        if not isinstance(text, str):
            text = ''  # Convert nan/float/None to empty string
        
        scores = self.get_sentiment_scores(text)
        sentiment = self.classify_sentiment(scores['compound'])
        
        self.sentiment_distribution[sentiment] += 1
        self.polarity_scores.append(scores['compound'])
        
        return {
            'positive': round(scores['pos'], 3),
            'negative': round(scores['neg'], 3),
            'neutral': round(scores['neu'], 3),
            'compound': round(scores['compound'], 3),
            'sentiment': sentiment,
            'rating': rating
        }
    
    def analyze_corpus(self, df, text_column='processed_text', rating_column='Rating'):
        """
        Sentiment analysis for all reviews.
        
        Args:
            df (pd.DataFrame): DataFrame with reviews
            text_column (str): Column with review text
            rating_column (str): Column with star rating
        
        Returns:
            pd.DataFrame: DataFrame with sentiment columns
        """
        logger.info(f"Analyzing sentiment for {len(df)} reviews...")
        
        results = []
        for idx, row in df.iterrows():
            text = row.get(text_column, '')
            rating = row.get(rating_column, None)
            if not isinstance(text, str):
                text = ''  # Always convert to empty string
            sentiment = self.analyze_review(text, rating)
            result_row = dict(row)
            result_row[text_column] = text
            result_row.update(sentiment)
            results.append(result_row)
        
        logger.info(f"✅ Sentiment analysis complete!")
        return pd.DataFrame(results)
    
    def get_sentiment_distribution(self):
        """Get distribution of sentiment classes."""
        return dict(self.sentiment_distribution)
    
    def get_polarity_stats(self):
        """Get statistics on polarity scores."""
        scores = np.array(self.polarity_scores)
        return {
            'mean': round(np.mean(scores), 3),
            'median': round(np.median(scores), 3),
            'std': round(np.std(scores), 3),
            'min': round(np.min(scores), 3),
            'max': round(np.max(scores), 3)
        }
    
    def extract_key_phrases(self, df, sentiment_column='sentiment', text_column='processed_text'):
        """
        Extract key phrases contributing to positive/negative sentiment.
        
        Args:
            df (pd.DataFrame): Analyzed DataFrame
            sentiment_column (str): Column with sentiment labels
            text_column (str): Column with text
        
        Returns:
            dict: Key phrases by sentiment
        """
        phrases = {'positive': Counter(), 'negative': Counter()}
        
        for idx, row in df.iterrows():
            text = row[text_column]
            sentiment = row[sentiment_column]
            if sentiment not in phrases:
                continue
            
            words = text.split()
            for word in words:
                if len(word) > 3:  # Filter short words
                    phrases[sentiment][word] += 1
        
        return {
            'positive': dict(phrases['positive'].most_common(20)),
            'negative': dict(phrases['negative'].most_common(20))
        }


class LSTMSentimentAnalyzer:
    """
    LSTM-based sentiment analysis using neural networks.
    Better performance than lexicon for domain-specific reviews.
    """
    
    def __init__(self, max_vocab=5000, max_sequence_length=100):
        """
        Initialize LSTM sentiment analyzer.
        
        Args:
            max_vocab (int): Maximum vocabulary size
            max_sequence_length (int): Maximum sequence length for padding
        """
        if not LSTM_AVAILABLE:
            raise ImportError("TensorFlow is required for LSTM sentiment analysis")
        
        self.max_vocab = max_vocab
        self.max_sequence_length = max_sequence_length
        self.tokenizer = None
        self.model = None
    
    def prepare_data(self, texts, labels):
        """
        Prepare text data for LSTM training.
        
        Args:
            texts (list): List of review texts
            labels (list): List of sentiment labels (0=negative, 1=positive)
        
        Returns:
            tuple: (sequences, labels_array)
        """
        # Create tokenizer
        self.tokenizer = Tokenizer(num_words=self.max_vocab, oov_token='<OOV>')
        self.tokenizer.fit_on_texts(texts)
        
        # Convert texts to sequences
        sequences = self.tokenizer.texts_to_sequences(texts)
        
        # Pad sequences
        padded = pad_sequences(sequences, maxlen=self.max_sequence_length, padding='post')
        
        return padded, np.array(labels)
    
    def build_model(self, embedding_dim=100, lstm_units=64):
        """
        Build LSTM neural network model.
        
        Architecture:
        Embedding → LSTM → Dropout → Dense → Output
        
        Args:
            embedding_dim (int): Embedding dimension
            lstm_units (int): LSTM units
        
        Returns:
            model: Compiled Keras model
        """
        model = Sequential([
            Embedding(self.max_vocab, embedding_dim, input_length=self.max_sequence_length),
            LSTM(lstm_units, return_sequences=False),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dropout(0.2),
            Dense(1, activation='sigmoid')  # Binary classification
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def train(self, X_train, y_train, epochs=10, batch_size=32, validation_split=0.2):
        """
        Train LSTM model.
        
        Args:
            X_train (array): Training sequences
            y_train (array): Training labels
            epochs (int): Number of training epochs
            batch_size (int): Batch size
            validation_split (float): Validation data proportion
        
        Returns:
            history: Training history
        """
        if self.model is None:
            self.build_model()
        
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=1
        )
        
        return history
    
    def predict(self, texts):
        """
        Predict sentiment for texts.
        
        Args:
            texts (list): List of review texts
        
        Returns:
            array: Predicted labels (0 or 1)
        """
        sequences = self.tokenizer.texts_to_sequences(texts)
        padded = pad_sequences(sequences, maxlen=self.max_sequence_length, padding='post')
        predictions = self.model.predict(padded)
        return (predictions > 0.5).astype(int).flatten()


# ===================== USAGE EXAMPLE =====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lexicon & LSTM Sentiment Analysis")
    parser.add_argument('--input', type=str, default='reviews_analyzed.csv', help='Input CSV file')
    parser.add_argument('--output', type=str, default='reviews_sentiment.csv', help='Output CSV file')
    parser.add_argument('--text_column', type=str, default='processed_text', help='Column with processed text')
    parser.add_argument('--rating_column', type=str, default='Rating', help='Column with star rating')
    args = parser.parse_args()

    try:
        df = pd.read_csv(args.input)
    except Exception as e:
        logger.error(f"Failed to load input file: {e}")
        sys.exit(1)

    lexicon_analyzer = LexiconSentimentAnalyzer()
    try:
        df_sentiment = lexicon_analyzer.analyze_corpus(df, text_column=args.text_column, rating_column=args.rating_column)
    except Exception as e:
        logger.error(f"Sentiment analysis failed: {e}")
        sys.exit(1)

    df_sentiment.to_csv(args.output, index=False, encoding='utf-8')
    logger.info(f"✅ Sentiment analysis saved to '{args.output}'")
    print(f"Next: Run phase2_3.py for topic modeling.")