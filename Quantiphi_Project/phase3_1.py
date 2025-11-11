import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import logging
import json
import argparse
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ReviewSummarizer:
    """
    Review summarization through clustering and representative extraction.
    
    Algorithm:
    1. Vectorize reviews using TF-IDF
    2. Cluster similar reviews using K-Means
    3. Extract representative review from each cluster (closest to centroid)
    4. Summarize cluster characteristics (sentiment, topics, entities)
    """
    
    def __init__(self, n_clusters=10, max_features=500):
        """
        Initialize summarizer.
        
        Args:
            n_clusters (int): Number of clusters
            max_features (int): TF-IDF max features
        """
        self.n_clusters = n_clusters
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=2,
            max_df=0.8,
            stop_words='english'
        )
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.tfidf_matrix = None
        self.clusters = None
    
    def vectorize_reviews(self, texts):
        """
        Convert reviews to TF-IDF vectors.
        
        Args:
            texts (list): List of review texts
        
        Returns:
            array: TF-IDF matrix
        """
        logger.info(f"Vectorizing {len(texts)} reviews...")
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts).toarray()
        logger.info(f"✅ TF-IDF matrix shape: {self.tfidf_matrix.shape}")
        
        return self.tfidf_matrix
    
    def cluster_reviews(self, vectors):
        """
        Cluster reviews using K-Means.
        
        Args:
            vectors (array): TF-IDF vectors
        
        Returns:
            array: Cluster assignments
        """
        logger.info(f"Clustering reviews into {self.n_clusters} clusters...")
        self.clusters = self.kmeans.fit_predict(vectors)
        logger.info(f"✅ Clustering complete!")
        
        return self.clusters
    
    def get_representative_reviews(self, df, text_column='original', cluster_labels=None):
        """
        Extract representative review from each cluster.
        Representative = closest to cluster centroid.
        
        Args:
            df (pd.DataFrame): DataFrame with reviews
            text_column (str): Column with original text
            cluster_labels (array): Cluster assignments
        
        Returns:
            list: Representative reviews with metadata
        """
        if cluster_labels is None:
            cluster_labels = self.clusters
        
        representative_reviews = []
        
        for cluster_id in range(self.n_clusters):
            # Find indices of reviews in this cluster
            cluster_indices = np.where(cluster_labels == cluster_id)[0]
            
            if len(cluster_indices) == 0:
                continue
            
            # Get vectors for reviews in this cluster
            cluster_vectors = self.tfidf_matrix[cluster_indices]
            
            # Get cluster centroid
            centroid = self.kmeans.cluster_centers_[cluster_id]
            
            # Calculate distance from each review to centroid
            distances = np.linalg.norm(cluster_vectors - centroid, axis=1)
            
            # Find closest review (most representative)
            closest_idx = cluster_indices[np.argmin(distances)]
            
            review_row = df.iloc[closest_idx]
            
            representative_reviews.append({
                'cluster_id': cluster_id,
                'review_id': review_row.get('review_id', closest_idx),
                'representative_review': review_row[text_column][:200],
                'full_review': review_row[text_column],
                'cluster_size': len(cluster_indices),
                'rating': review_row.get('rating', None),
                'sentiment': review_row.get('sentiment', None)
            })
        
        return representative_reviews
    
    def summarize_clusters(self, df, cluster_labels=None):
        """
        Generate summary statistics for each cluster.
        
        Args:
            df (pd.DataFrame): Analyzed DataFrame with sentiment, topics, etc.
            cluster_labels (array): Cluster assignments
        
        Returns:
            dict: Cluster summaries
        """
        if cluster_labels is None:
            cluster_labels = self.clusters
        
        summaries = {}
        
        for cluster_id in range(self.n_clusters):
            cluster_indices = np.where(cluster_labels == cluster_id)[0]
            
            if len(cluster_indices) == 0:
                continue
            
            cluster_df = df.iloc[cluster_indices]
            
            # Aggregate statistics
            summary = {
                'cluster_id': cluster_id,
                'size': len(cluster_indices),
                'avg_rating': cluster_df['rating'].mean() if 'rating' in df.columns else None,
                'sentiment_distribution': cluster_df['sentiment'].value_counts().to_dict() if 'sentiment' in df.columns else None,
                'avg_rating_numeric': round(cluster_df['rating'].mean(), 2) if 'rating' in df.columns else None,
            }
            
            # Topics if available
            if 'dominant_topic' in df.columns:
                summary['top_topics'] = cluster_df['dominant_topic'].value_counts().to_dict()
            
            summaries[f'cluster_{cluster_id}'] = summary
        
        return summaries
    
    def analyze_corpus(self, df, text_column='processed_text', original_column='original'):
        """
        Complete clustering and summarization pipeline.
        
        Args:
            df (pd.DataFrame): DataFrame with reviews
            text_column (str): Column with processed text
            original_column (str): Column with original text
        
        Returns:
            tuple: (representative_reviews, cluster_summaries, cluster_labels)
        """
        # Vectorize
        vectors = self.vectorize_reviews(df[text_column].tolist())
        
        # Cluster
        cluster_labels = self.cluster_reviews(vectors)
        
        # Get representatives
        representatives = self.get_representative_reviews(df, text_column=original_column, cluster_labels=cluster_labels)
        
        # Summarize
        summaries = self.summarize_clusters(df, cluster_labels=cluster_labels)
        
        logger.info(f"✅ Analysis complete! Found {len(representatives)} clusters")
        
        return representatives, summaries, cluster_labels


class QuestionAnswering:
    """
    Simulated question answering system using extracted insights.
    Generates data-driven answers to customer questions.
    """
    
    def __init__(self, df, sentiment_column='sentiment', topic_column='dominant_topic', 
                 adjective_column='adjectives', rating_column='rating'):
        """
        Initialize QA system with analyzed data.
        
        Args:
            df (pd.DataFrame): Analyzed DataFrame
            sentiment_column (str): Sentiment labels
            topic_column (str): Topic assignments
            adjective_column (str): Extracted adjectives
            rating_column (str): Star ratings
        """
        self.df = df
        self.sentiment_column = sentiment_column
        self.topic_column = topic_column
        self.adjective_column = adjective_column
        self.rating_column = rating_column
    
    def answer_overall_satisfaction(self):
        """Answer: What is overall customer satisfaction?"""
        pos_count = (self.df[self.sentiment_column] == 'positive').sum()
        total_count = len(self.df)
        satisfaction_rate = (pos_count / total_count * 100) if total_count > 0 else 0
        
        avg_rating = self.df[self.rating_column].mean() if self.rating_column in self.df.columns else None
        
        return {
            'question': 'What is overall customer satisfaction?',
            'answer': f"{satisfaction_rate:.1f}% of reviews are positive",
            'avg_rating': f"{avg_rating:.2f}/5" if avg_rating else "N/A",
            'total_reviews': total_count,
            'positive_reviews': pos_count,
            'negative_reviews': (self.df[self.sentiment_column] == 'negative').sum()
        }
    
    def answer_common_issues(self, top_n=5):
        """Answer: What are the most common customer complaints?"""
        negative_df = self.df[self.df[self.sentiment_column] == 'negative']
        if len(negative_df) == 0 or self.adjective_column not in self.df.columns:
            return {
                'question': 'What are the most common customer complaints?',
                'answer': 'No significant complaints detected or no adjective data.'
            }
        # Extract adjectives from negative reviews
        all_adjectives = []
        for adj_list in negative_df[self.adjective_column]:
            if isinstance(adj_list, list):
                all_adjectives.extend(adj_list)
        from collections import Counter
        complaint_words = Counter(all_adjectives).most_common(top_n)
        return {
            'question': 'What are the most common customer complaints?',
            'answer': f"Top complaints: {', '.join([w[0] for w in complaint_words])}",
            'complaint_frequency': dict(complaint_words),
            'complaint_reviews': len(negative_df)
        }

    def answer_strengths(self, top_n=5):
        """Answer: What are product strengths appreciated by customers?"""
        positive_df = self.df[self.df[self.sentiment_column] == 'positive']
        if len(positive_df) == 0 or self.adjective_column not in self.df.columns:
            return {
                'question': 'What are product strengths?',
                'answer': 'Insufficient positive reviews or no adjective data.'
            }
        # Extract adjectives from positive reviews
        all_adjectives = []
        for adj_list in positive_df[self.adjective_column]:
            if isinstance(adj_list, list):
                all_adjectives.extend(adj_list)
        from collections import Counter
        strength_words = Counter(all_adjectives).most_common(top_n)
        return {
            'question': 'What are product strengths appreciated by customers?',
            'answer': f"Top strengths: {', '.join([w[0] for w in strength_words])}",
            'strength_frequency': dict(strength_words),
            'strength_reviews': len(positive_df)
        }
    
    def answer_price_perception(self):
        """Answer: What is customer perception of pricing?"""
        price_related = self.df[self.df['processed_text'].str.contains('price|expensive|cheap|afford|cost', case=False, na=False)]
        
        if len(price_related) == 0:
            return {
                'question': 'What is customer perception of pricing?',
                'answer': 'Limited pricing discussions in reviews.'
            }
        
        positive_price = (price_related[self.sentiment_column] == 'positive').sum()
        negative_price = (price_related[self.sentiment_column] == 'negative').sum()
        
        if positive_price > negative_price:
            perception = "Customers find the product reasonably priced."
        elif negative_price > positive_price:
            perception = "Customers perceive the product as overpriced."
        else:
            perception = "Mixed opinions on pricing."
        
        return {
            'question': 'What is customer perception of pricing?',
            'answer': perception,
            'price_mentions': len(price_related),
            'positive_mentions': positive_price,
            'negative_mentions': negative_price
        }
    
    def answer_reliability(self):
        """Answer: Is the product reliable/durable?"""
        reliability_words = ['reliable', 'durable', 'broke', 'broken', 'defect', 'stop', 'fail', 'lasted']
        reliability_df = self.df[self.df['processed_text'].str.contains('|'.join(reliability_words), case=False, na=False)]
        
        if len(reliability_df) == 0:
            return {
                'question': 'Is the product reliable/durable?',
                'answer': 'Limited reliability discussions in reviews.'
            }
        
        reliability_sentiment = reliability_df[self.sentiment_column].value_counts()
        positive = reliability_sentiment.get('positive', 0)
        negative = reliability_sentiment.get('negative', 0)
        
        if positive > negative:
            assessment = "Customers report high reliability and durability."
        elif negative > positive:
            assessment = "Customers report reliability concerns."
        else:
            assessment = "Mixed reliability reports."
        
        return {
            'question': 'Is the product reliable/durable?',
            'answer': assessment,
            'reliability_mentions': len(reliability_df),
            'positive_reliability': positive,
            'negative_reliability': negative
        }
    
    def generate_qa_report(self):
        """Generate comprehensive Q&A report."""
        qa_report = {
            'overall_satisfaction': self.answer_overall_satisfaction(),
            'common_issues': self.answer_common_issues(),
            'strengths': self.answer_strengths(),
            'pricing': self.answer_price_perception(),
            'reliability': self.answer_reliability()
        }
        
        return qa_report


# ===================== USAGE EXAMPLE =====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Review Summarization & Q&A")
    parser.add_argument('--input', type=str, default='reviews_sentiment.csv', help='Input CSV file')
    parser.add_argument('--output', type=str, default='qa_report.json', help='Output Q&A report file')
    parser.add_argument('--text_column', type=str, default='processed_text', help='Column with processed text')
    parser.add_argument('--original_column', type=str, default='original', help='Column with original review text')
    args = parser.parse_args()

    try:
        df = pd.read_csv(args.input)
    except Exception as e:
        logger.error(f"Failed to load input file: {e}")
        sys.exit(1)

    # Clean text columns: replace np.nan or non-string with empty string
    df[args.text_column] = df[args.text_column].apply(lambda x: x if isinstance(x, str) else '')
    df[args.original_column] = df[args.original_column].apply(lambda x: x if isinstance(x, str) else '')

    summarizer = ReviewSummarizer(n_clusters=8)
    try:
        representatives, summaries, cluster_labels = summarizer.analyze_corpus(
            df,
            text_column=args.text_column,
            original_column=args.original_column
        )
    except Exception as e:
        logger.error(f"Review summarization failed: {e}")
        sys.exit(1)

    print("\n📊 Representative Reviews:")
    for rep in representatives[:3]:
        print(rep)

    print("\n📊 Cluster Summaries:")
    for cluster_name, summary in list(summaries.items())[:3]:
        print(f"{cluster_name}: {summary}")

    qa = QuestionAnswering(df)
    qa_report = qa.generate_qa_report()

    # Convert all numpy types in qa_report to native Python types before saving
    def convert_types(obj):
        if isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_types(v) for v in obj]
        elif hasattr(obj, 'item'):
            return obj.item()
        else:
            return obj
    qa_report_clean = convert_types(qa_report)

    with open(args.output, 'w') as f:
        import json
        json.dump(qa_report_clean, f, indent=2)

    print("\n✅ Q&A report saved!")
    print(f"Next: Run final.py for full pipeline visualizations and summary.")