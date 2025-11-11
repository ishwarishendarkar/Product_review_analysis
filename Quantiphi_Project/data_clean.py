import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer, PorterStemmer
from langdetect import detect_langs, LangDetectException
import logging
import json
import argparse
import sys

try:
    from deep_translator import GoogleTranslator
    TRANSLATOR_AVAILABLE = True
except ImportError:
    TRANSLATOR_AVAILABLE = False
    logging.warning("deep-translator not available. Non-English reviews will not be translated.")

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPreprocessor:
    """
    Comprehensive data cleaning and preprocessing for review text.
    Handles encoding, HTML removal, tokenization, lemmatization/stemming.
    """
    
    def __init__(self, use_lemmatization=True):
        """
        Initialize preprocessor.
        
        Args:
            use_lemmatization (bool): Use lemmatization (True) or stemming (False)
                Lemmatization: "running", "runs" → "run" (word-based)
                Stemming: "running", "runs" → "runn" (rule-based, faster)
        """
        self.use_lemmatization = use_lemmatization
        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
    
    def detect_language(self, text):
        """
        Detect language of text using frequency-based method.
        
        Args:
            text (str): Input text
        
        Returns:
            tuple: (language_code, confidence)
        """
        try:
            lang_probs = detect_langs(text)
            if lang_probs:
                top_lang = lang_probs[0]
                return (top_lang.lang, top_lang.prob)
        except LangDetectException:
            return ('unknown', 0.0)
        return ('unknown', 0.0)
    
    def translate_non_english(self, text, source_lang):
        """
        Translate non-English text to English using deep-translator if available.
        """
        if TRANSLATOR_AVAILABLE and source_lang != 'en':
            try:
                translated = GoogleTranslator(source=source_lang, target='en').translate(text)
                return translated
            except Exception as e:
                logging.warning(f"Translation failed: {e}")
                return text
        return text
    
    def clean_text(self, text):
        """
        Remove HTML tags, URLs, special characters, and normalize text.
        
        Args:
            text (str): Raw text
        
        Returns:
            str: Cleaned text
        """
        if not isinstance(text, str):
            return ""
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove non-ASCII characters (keep only English letters, numbers, punctuation)
        text = re.sub(r'[^\x00-\x7F]+', '', text)
        
        return text
    
    def normalize_case(self, text):
        """Convert text to lowercase."""
        return text.lower()
    
    def tokenize(self, text):
        """
        Split text into words (tokens).
        
        Args:
            text (str): Input text
        
        Returns:
            list: List of tokens
        """
        return word_tokenize(text)
    
    def remove_stopwords(self, tokens):
        """
        Remove common English stopwords (a, the, is, etc.).
        
        Args:
            tokens (list): List of tokens
        
        Returns:
            list: Filtered tokens
        """
        return [token for token in tokens if token.lower() not in self.stop_words and len(token) > 1]
    
    def lemmatize(self, tokens):
        """
        Reduce words to base form (lemma).
        Example: running, runs, ran → run
        
        Args:
            tokens (list): List of tokens
        
        Returns:
            list: Lemmatized tokens
        """
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def stem(self, tokens):
        """
        Apply stemming (rule-based, faster but less accurate than lemmatization).
        Example: running → runn
        
        Args:
            tokens (list): List of tokens
        
        Returns:
            list: Stemmed tokens
        """
        return [self.stemmer.stem(token) for token in tokens]
    
    def preprocess_single_review(self, text, remove_stops=True, remove_punctuation=True):
        """
        Complete preprocessing pipeline for a single review.
        
        Args:
            text (str): Raw review text
            remove_stops (bool): Remove stopwords
            remove_punctuation (bool): Remove punctuation
        
        Returns:
            dict: Contains original, cleaned, and processed text
        """
        # Detect language
        lang, confidence = self.detect_language(text)
        
        # Translate if not English
        if lang != 'en' and confidence > 0.7:
            text = self.translate_non_english(text, source_lang=lang)
        
        # Clean HTML, URLs, etc.
        cleaned = self.clean_text(text)
        
        # Normalize case
        normalized = self.normalize_case(cleaned)
        
        # Tokenize
        tokens = self.tokenize(normalized)
        
        # Remove punctuation if requested
        if remove_punctuation:
            tokens = [t for t in tokens if t.isalnum()]
        
        # Remove stopwords if requested
        if remove_stops:
            tokens = self.remove_stopwords(tokens)
        
        # Apply lemmatization or stemming
        if self.use_lemmatization:
            tokens = self.lemmatize(tokens)
        else:
            tokens = self.stem(tokens)
        
        return {
            'original': text,
            'cleaned': cleaned,
            'normalized': normalized,
            'tokens': tokens,
            'processed_text': ' '.join(tokens),
            'language': lang,
            'lang_confidence': confidence
        }
    
    def preprocess_dataframe(self, df, text_column='Comment', remove_stops=True):
        """
        Preprocess all reviews in a DataFrame.
        
        Args:
            df (pd.DataFrame): DataFrame with reviews
            text_column (str): Name of column containing review text
            remove_stops (bool): Remove stopwords
        
        Returns:
            pd.DataFrame: DataFrame with added preprocessing columns
        """
        if text_column not in df.columns:
            raise ValueError(f"Column '{text_column}' not found in input data.")
        
        logger.info(f"Preprocessing {len(df)} reviews...")
        
        results = []
        for idx, row in df.iterrows():
            processed = self.preprocess_single_review(row[text_column], remove_stops=remove_stops)
            results.append(processed)
            
            if (idx + 1) % 50 == 0:
                logger.info(f"Processed {idx + 1}/{len(df)} reviews")
        
        # Create new DataFrame with processed data
        processed_df = pd.DataFrame(results)
        processed_df.drop_duplicates(subset=['original'], inplace=True)
        
        # Combine with original data
        final_df = pd.concat([df.reset_index(drop=True), processed_df], axis=1)
        
        logger.info(f"✅ Preprocessing complete!")
        return final_df
    
    def get_preprocessing_stats(self, df, processed_column='processed_text'):
        """
        Generate statistics about preprocessing.
        
        Args:
            df (pd.DataFrame): Processed DataFrame
            processed_column (str): Column with processed text
        
        Returns:
            dict: Statistics
        """
        token_counts = df[processed_column].apply(lambda x: len(x.split()))
        
        stats = {
            'total_reviews': len(df),
            'avg_tokens_per_review': token_counts.mean(),
            'max_tokens': token_counts.max(),
            'min_tokens': token_counts.min(),
            'median_tokens': token_counts.median(),
            'language_distribution': df['language'].value_counts().to_dict()
        }
        return stats


# ===================== USAGE EXAMPLE =====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Review Data Preprocessing")
    parser.add_argument('--input', type=str, default='product_reviews Reviews.csv', help='Input CSV file')
    parser.add_argument('--output', type=str, default='reviews_processed.csv', help='Output CSV file')
    parser.add_argument('--text_column', type=str, default='Comment', help='Column containing review text')
    parser.add_argument('--remove_stops', action='store_true', help='Remove stopwords')
    args = parser.parse_args()

    try:
        df = pd.read_csv(args.input)
    except Exception as e:
        logger.error(f"Failed to load input file: {e}")
        sys.exit(1)

    preprocessor = DataPreprocessor(use_lemmatization=True)
    try:
        processed_df = preprocessor.preprocess_dataframe(df, text_column=args.text_column, remove_stops=args.remove_stops)
    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        sys.exit(1)

    processed_df.to_csv(args.output, index=False, encoding='utf-8')
    logger.info(f"✅ Processed reviews saved to '{args.output}'")
    print(f"\nSample processed review:\n{processed_df.iloc[0]['processed_text']}")
    print(f"Next: Run phase2_1.py for syntactic analysis.")