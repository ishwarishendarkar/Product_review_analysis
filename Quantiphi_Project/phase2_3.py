import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
import logging
import json
import argparse
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TopicModelingLSA:
    """
    Latent Semantic Analysis (LSA) for topic modeling.
    
    How LSA works:
    1. Convert text to TF-IDF matrix (importance of words)
    2. Apply SVD decomposition to find latent topics
    3. Each topic = linear combination of words
    4. Each document = weighted combination of topics
    
    Advantages: Efficient, interpretable, works well with smaller datasets
    Limitations: Fixed number of topics, less sophisticated than LDA
    """
    
    def __init__(self, n_topics=5, max_features=500, min_df=2, max_df=0.8):
        """
        Initialize LSA topic modeler.
        
        Args:
            n_topics (int): Number of topics to extract
            max_features (int): Maximum number of features in TF-IDF
            min_df (int): Minimum document frequency
            max_df (float): Maximum document frequency (proportion)
        """
        self.n_topics = n_topics
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            stop_words='english'
        )
        self.lsa_model = TruncatedSVD(n_components=n_topics, random_state=42)
        self.topics = None
        self.feature_names = None
        self.doc_topic_matrix = None
    
    def fit_transform(self, texts):
        """
        Fit LSA model on text corpus.
        
        Args:
            texts (list): List of text documents
        
        Returns:
            array: Document-topic matrix
        """
        logger.info(f"Vectorizing {len(texts)} documents...")
        
        # Convert texts to TF-IDF matrix
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
        self.feature_names = self.tfidf_vectorizer.get_feature_names_out()
        
        logger.info(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
        logger.info(f"Applying LSA with {self.n_topics} topics...")
        
        # Fit LSA model
        doc_topic_matrix = self.lsa_model.fit_transform(tfidf_matrix)
        self.doc_topic_matrix = doc_topic_matrix
        
        logger.info(f"✅ LSA model fitted!")
        return doc_topic_matrix
    
    def get_topics(self, top_n_words=10):
        """
        Extract and display topics with top words.
        
        Args:
            top_n_words (int): Number of top words per topic
        
        Returns:
            dict: Topics with keywords
        """
        topics = {}
        
        for topic_idx, topic in enumerate(self.lsa_model.components_):
            # Get indices of top words
            top_word_indices = np.argsort(np.abs(topic))[-top_n_words:][::-1]
            
            top_words = [(self.feature_names[i], topic[i]) for i in top_word_indices]
            
            topics[f'Topic_{topic_idx + 1}'] = {
                'words': top_words,
                'description': self._generate_topic_label(top_words)
            }
        
        self.topics = topics
        return topics
    
    def _generate_topic_label(self, top_words, n_label=3):
        """
        Generate a human-readable label for topic.
        
        Args:
            top_words (list): Top words in topic
            n_label (int): Number of words to use in label
        
        Returns:
            str: Topic label
        """
        words = [w[0] for w in top_words[:n_label]]
        return ' + '.join(words)
    
    def get_document_topics(self, doc_idx, top_n=3):
        """
        Get dominant topics for a document.
        
        Args:
            doc_idx (int): Document index
            top_n (int): Number of top topics
        
        Returns:
            list: Top topics with weights
        """
        doc_topics = self.doc_topic_matrix[doc_idx]
        top_topic_indices = np.argsort(doc_topics)[-top_n:][::-1]
        
        return [
            {
                'topic': f'Topic_{idx + 1}',
                'weight': doc_topics[idx],
                'description': self.topics[f'Topic_{idx + 1}']['description']
            }
            for idx in top_topic_indices if doc_topics[idx] > 0
        ]
    
    def analyze_corpus(self, df, text_column='processed_text'):
        """
        Analyze topic distribution across corpus.
        
        Args:
            df (pd.DataFrame): DataFrame with reviews
            text_column (str): Column with text
        
        Returns:
            pd.DataFrame: DataFrame with topic information
        """
        # Fit LSA model
        doc_topic_matrix = self.fit_transform(df[text_column].tolist())
        
        # Get topics
        topics = self.get_topics(top_n_words=10)
        
        logger.info(f"\n📊 Extracted Topics:")
        for topic_name, topic_info in topics.items():
            print(f"\n{topic_name}: {topic_info['description']}")
            print(f"  Top words: {[w[0] for w in topic_info['words'][:5]]}")
        
        # Add topic columns to DataFrame
        topic_df = pd.DataFrame(
            doc_topic_matrix,
            columns=[f'topic_{i+1}_weight' for i in range(self.n_topics)]
        )
        
        # Add dominant topic
        topic_df['dominant_topic'] = doc_topic_matrix.argmax(axis=1) + 1
        topic_df['dominant_topic_weight'] = doc_topic_matrix.max(axis=1)
        
        final_df = pd.concat([df.reset_index(drop=True), topic_df], axis=1)
        
        return final_df, topics
    
    def get_topic_distribution(self):
        """Get distribution of dominant topics across documents."""
        if self.doc_topic_matrix is None:
            return None
        
        dominant_topics = self.doc_topic_matrix.argmax(axis=1) + 1
        distribution = Counter(dominant_topics)
        
        # Convert keys to int for JSON serialization
        return {int(k): int(v) for k, v in distribution.items()}


class VectorSemantics:
    """
    Vector semantic analysis using TF-IDF and pre-trained embeddings.
    Analyzes word similarities and contextual meaning.
    """
    
    def __init__(self):
        """Initialize vector semantic analyzer."""
        self.tfidf_vectorizer = TfidfVectorizer(max_features=500)
        self.word_vectors = None
        self.feature_names = None
    
    def compute_tfidf_vectors(self, texts):
        """
        Compute TF-IDF vectors for texts.
        
        Args:
            texts (list): List of texts
        
        Returns:
            tuple: (matrix, feature_names)
        """
        self.word_vectors = self.tfidf_vectorizer.fit_transform(texts).toarray()
        self.feature_names = self.tfidf_vectorizer.get_feature_names_out()
        
        return self.word_vectors, self.feature_names
    
    def find_similar_words(self, target_word, n_similar=5):
        """
        Find words similar to target word using TF-IDF cosine similarity.
        
        Args:
            target_word (str): Query word
            n_similar (int): Number of similar words
        
        Returns:
            list: Similar words with similarity scores
        """
        try:
            word_idx = list(self.feature_names).index(target_word)
        except ValueError:
            return []
        
        # Get TF-IDF vector for target word
        target_vector = self.word_vectors[:, word_idx].reshape(1, -1)
        
        # Compute cosine similarity with all other words
        similarities = cosine_similarity(target_vector, self.word_vectors.T)[0]
        
        # Get top similar words (exclude the word itself)
        similar_indices = np.argsort(similarities)[::-1][1:n_similar+1]
        
        similar_words = [
            (self.feature_names[idx], similarities[idx])
            for idx in similar_indices
        ]
        
        return similar_words
    
    def analyze_feature_words(self, df, features=['quality', 'battery', 'sound', 'design'], 
                             text_column='processed_text'):
        """
        Analyze semantic context around feature words.
        
        Args:
            df (pd.DataFrame): DataFrame with reviews
            features (list): Features to analyze
            text_column (str): Column with text
        
        Returns:
            dict: Context analysis for each feature
        """
        # Compute TF-IDF vectors
        self.compute_tfidf_vectors(df[text_column].tolist())
        
        analysis = {}
        for feature in features:
            similar = self.find_similar_words(feature, n_similar=5)
            analysis[feature] = {
                'similar_words': similar,
                'mentions': sum(1 for text in df[text_column] if feature in text.split())
            }
        
        return analysis


# ===================== VISUALIZATION HELPER =====================
def plot_topic_distribution(topic_df, topic_column='dominant_topic'):
    """
    Plot distribution of topics across reviews.
    
    Args:
        topic_df (pd.DataFrame): DataFrame with topic assignments
        topic_column (str): Column with topic assignments
    """
    try:
        import matplotlib.pyplot as plt
        
        topic_counts = topic_df[topic_column].value_counts().sort_index()
        
        plt.figure(figsize=(10, 6))
        plt.bar(topic_counts.index, topic_counts.values, color='steelblue', edgecolor='black')
        plt.xlabel('Topic Number', fontsize=12)
        plt.ylabel('Number of Reviews', fontsize=12)
        plt.title('Topic Distribution Across Reviews', fontsize=14, fontweight='bold')
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig('topic_distribution.png', dpi=300)
        print("✅ Topic distribution plot saved!")
        
    except ImportError:
        print("⚠️ Matplotlib not available for visualization")


# ===================== USAGE EXAMPLE =====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LSA Topic Modeling & Vector Semantics")
    parser.add_argument('--input', type=str, default='reviews_sentiment.csv', help='Input CSV file')
    parser.add_argument('--output', type=str, default='reviews_topics.csv', help='Output CSV file')
    parser.add_argument('--text_column', type=str, default='processed_text', help='Column with processed text')
    args = parser.parse_args()

    try:
        df = pd.read_csv(args.input)
    except Exception as e:
        logger.error(f"Failed to load input file: {e}")
        sys.exit(1)

    # Clean text column: replace np.nan or non-string with empty string
    df[args.text_column] = df[args.text_column].apply(lambda x: x if isinstance(x, str) else '')

    lsa = TopicModelingLSA(n_topics=5, max_features=500)
    try:
        df_topics, topics = lsa.analyze_corpus(df, text_column=args.text_column)
    except Exception as e:
        logger.error(f"Topic modeling failed: {e}")
        sys.exit(1)

    print("\n📊 Topic Distribution:")
    print(json.dumps(lsa.get_topic_distribution(), indent=2))

    semantics = VectorSemantics()
    feature_analysis = semantics.analyze_feature_words(
        df,
        features=['quality', 'battery', 'sound', 'design', 'price'],
        text_column=args.text_column
    )

    print("\n🔍 Feature Word Analysis:")
    for feature, analysis in feature_analysis.items():
        print(f"{feature}: {analysis}")

    plot_topic_distribution(df_topics)
    df_topics.to_csv(args.output, index=False, encoding='utf-8')
    print("\n✅ Topic analysis saved!")
    print(f"Next: Run phase3_1.py for review summarization and Q&A.")