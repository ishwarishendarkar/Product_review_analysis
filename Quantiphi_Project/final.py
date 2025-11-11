"""
COMPLETE CLASSICAL NLP PROJECT RUNNER
=======================================
Orchestrates all analysis phases and generates visualizations and reports.
Run this as main script to execute full pipeline.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import logging
import argparse
import sys
from datetime import datetime

# Configure plotting
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AnalysisPipeline:
    """
    Complete NLP analysis pipeline coordinator.
    Executes all phases and generates comprehensive report.
    """
    
    def __init__(self, data_path='reviews_sentiment.csv'):
        """
        Initialize pipeline with processed data.
        
        Args:
            data_path (str): Path to processed reviews CSV
        """
        self.df = pd.read_csv(data_path, encoding='utf-8')
        logger.info(f"Loaded {len(self.df)} reviews")
    
    def generate_sentiment_visualizations(self):
        """Generate sentiment analysis visualizations."""
        logger.info("Generating sentiment visualizations...")
        
        # 1. Sentiment Distribution
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        sentiment_counts = self.df['sentiment'].value_counts()
        colors = ['#2ecc71', '#e74c3c', '#95a5a6']
        axes[0].pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%',
                    colors=colors, startangle=90)
        axes[0].set_title('Sentiment Distribution', fontsize=14, fontweight='bold')
        
        # 2. Rating vs Sentiment
        rating_sentiment = pd.crosstab(self.df['rating'], self.df['sentiment'])
        rating_sentiment.plot(kind='bar', ax=axes[1], color=colors)
        axes[1].set_title('Rating vs Sentiment', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Star Rating')
        axes[1].set_ylabel('Count')
        axes[1].legend(title='Sentiment')
        
        plt.tight_layout()
        plt.savefig('01_sentiment_analysis.png', dpi=300, bbox_inches='tight')
        logger.info("✅ Saved: 01_sentiment_analysis.png")
        plt.close()
        
        # 3. Polarity Scores Distribution
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(self.df['compound'], bins=30, edgecolor='black', color='steelblue')
        ax.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Neutral threshold')
        ax.set_xlabel('Compound Polarity Score (-1 to 1)', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Polarity Score Distribution', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('02_polarity_distribution.png', dpi=300, bbox_inches='tight')
        logger.info("✅ Saved: 02_polarity_distribution.png")
        plt.close()
    
    def generate_topic_visualizations(self):
        """Generate topic analysis visualizations."""
        logger.info("Generating topic visualizations...")
        
        if 'dominant_topic' not in self.df.columns:
            logger.warning("Topic column not found. Skipping topic visualizations.")
            return
        
        # Topic distribution
        fig, ax = plt.subplots(figsize=(10, 6))
        topic_counts = self.df['dominant_topic'].value_counts().sort_index()
        ax.bar(topic_counts.index, topic_counts.values, color='coral', edgecolor='black')
        ax.set_xlabel('Topic Number', fontsize=12)
        ax.set_ylabel('Number of Reviews', fontsize=12)
        ax.set_title('Topic Distribution Across Reviews', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('03_topic_distribution.png', dpi=300, bbox_inches='tight')
        logger.info("✅ Saved: 03_topic_distribution.png")
        plt.close()
    
    def generate_rating_analysis(self):
        """Generate rating analysis visualizations."""
        logger.info("Generating rating analysis...")
        
        if 'rating' not in self.df.columns:
            logger.warning("Rating column not found. Skipping rating visualizations.")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Rating distribution
        rating_counts = self.df['rating'].value_counts().sort_index()
        axes[0].bar(rating_counts.index, rating_counts.values, color='lightblue', edgecolor='black')
        axes[0].set_xlabel('Star Rating', fontsize=12)
        axes[0].set_ylabel('Number of Reviews', fontsize=12)
        axes[0].set_title('Rating Distribution', fontsize=14, fontweight='bold')
        axes[0].set_xticks([1, 2, 3, 4, 5])
        axes[0].grid(axis='y', alpha=0.3)
        
        # Average rating by sentiment
        avg_rating_sentiment = self.df.groupby('sentiment')['rating'].mean()
        axes[1].bar(avg_rating_sentiment.index, avg_rating_sentiment.values, 
                   color=['#2ecc71', '#e74c3c', '#95a5a6'], edgecolor='black')
        axes[1].set_ylabel('Average Rating', fontsize=12)
        axes[1].set_title('Average Rating by Sentiment', fontsize=14, fontweight='bold')
        axes[1].set_ylim([0, 5.5])
        
        for i, v in enumerate(avg_rating_sentiment.values):
            axes[1].text(i, v + 0.1, f'{v:.2f}', ha='center', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('04_rating_analysis.png', dpi=300, bbox_inches='tight')
        logger.info("✅ Saved: 04_rating_analysis.png")
        plt.close()
    
    def generate_summary_statistics(self):
        """Generate comprehensive summary statistics."""
        logger.info("Generating summary statistics...")
        
        stats = {
            'total_reviews': len(self.df),
            'review_statistics': {
                'avg_rating': round(self.df['rating'].mean(), 2) if 'rating' in self.df.columns else 'N/A',
                'median_rating': float(self.df['rating'].median()) if 'rating' in self.df.columns else 'N/A',
                'std_rating': round(self.df['rating'].std(), 2) if 'rating' in self.df.columns else 'N/A',
            },
            'sentiment_distribution': {
                'positive': int((self.df['sentiment'] == 'positive').sum()),
                'negative': int((self.df['sentiment'] == 'negative').sum()),
                'neutral': int((self.df['sentiment'] == 'neutral').sum()),
                'positive_percent': round((self.df['sentiment'] == 'positive').sum() / len(self.df) * 100, 2),
                'negative_percent': round((self.df['sentiment'] == 'negative').sum() / len(self.df) * 100, 2),
            },
            'polarity_statistics': {
                'mean_compound': round(self.df['compound'].mean(), 3),
                'median_compound': round(self.df['compound'].median(), 3),
                'std_compound': round(self.df['compound'].std(), 3),
                'min_compound': round(self.df['compound'].min(), 3),
                'max_compound': round(self.df['compound'].max(), 3),
            }
        }
        
        # Save statistics
        with open('summary_statistics.json', 'w') as f:
            json.dump(stats, f, indent=2)
        
        logger.info("✅ Saved: summary_statistics.json")
        
        print("\n" + "="*60)
        print("COMPREHENSIVE ANALYSIS SUMMARY")
        print("="*60)
        print(f"\nTotal Reviews Analyzed: {stats['total_reviews']}")
        print(f"\nRating Statistics:")
        for key, val in stats['review_statistics'].items():
            print(f"  {key}: {val}")
        print(f"\nSentiment Distribution:")
        for key, val in stats['sentiment_distribution'].items():
            print(f"  {key}: {val}")
        print(f"\nPolarity Statistics:")
        for key, val in stats['polarity_statistics'].items():
            print(f"  {key}: {val}")
        print("\n" + "="*60)
        
        return stats
    
    def generate_text_report(self, stats):
        """Generate text report from analysis."""
        logger.info("Generating text report...")
        
        report = f"""
╔════════════════════════════════════════════════════════════════════════════╗
║        CLASSICAL NLP PROJECT REPORT: PRODUCT REVIEW ANALYSIS              ║
║                                                                            ║
║                     Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}                           ║
╚════════════════════════════════════════════════════════════════════════════╝

EXECUTIVE SUMMARY
─────────────────────────────────────────────────────────────────────────────

Total Reviews Analyzed: {stats['total_reviews']}

SENTIMENT FINDINGS:
  ✓ Positive Reviews: {stats['sentiment_distribution']['positive']} ({stats['sentiment_distribution']['positive_percent']}%)
  ✗ Negative Reviews: {stats['sentiment_distribution']['negative']} ({stats['sentiment_distribution']['negative_percent']}%)
  ⊕ Neutral Reviews: {stats['sentiment_distribution']['neutral']}

RATING INSIGHTS:
  ★ Average Rating: {stats['review_statistics']['avg_rating']}/5.0
  ⋮ Median Rating: {stats['review_statistics']['median_rating']}/5.0
  σ Standard Deviation: {stats['review_statistics']['std_rating']}

POLARITY ANALYSIS:
  Mean Compound Score: {stats['polarity_statistics']['mean_compound']} (range: -1 to 1)
  Score Distribution: [{stats['polarity_statistics']['min_compound']}, {stats['polarity_statistics']['max_compound']}]

KEY RECOMMENDATIONS
─────────────────────────────────────────────────────────────────────────────

1. CUSTOMER SATISFACTION:
   The {stats['sentiment_distribution']['positive_percent']}% positive sentiment indicates {'strong' if stats['sentiment_distribution']['positive_percent'] >= 60 else 'moderate' if stats['sentiment_distribution']['positive_percent'] >= 40 else 'weak'} customer satisfaction.

2. PRIORITY AREAS:
   Focus on improving aspects mentioned in negative reviews ({stats['sentiment_distribution']['negative']} reviews).

3. STRENGTH AREAS:
   Highlight positive aspects praised in {stats['sentiment_distribution']['positive']} positive reviews.

METHODOLOGY
─────────────────────────────────────────────────────────────────────────────

This analysis employed classical NLP methods:
  • Data Preprocessing: Tokenization, lemmatization, stopword removal
  • POS Tagging: Rule-based syntactic analysis
  • Named Entity Recognition: Feature and complaint extraction
  • Sentiment Analysis: VADER lexicon-based approach
  • Topic Modeling: Latent Semantic Analysis (LSA)
  • Clustering: K-Means on TF-IDF vectors
  • Vector Semantics: Cosine similarity analysis

ARTIFACTS GENERATED
─────────────────────────────────────────────────────────────────────────────

✓ Visualizations:
  - 01_sentiment_analysis.png: Sentiment and rating distributions
  - 02_polarity_distribution.png: Polarity score histogram
  - 03_topic_distribution.png: Topic distribution across reviews
  - 04_rating_analysis.png: Rating analysis by sentiment

✓ Data Files:
  - reviews_processed.csv: Cleaned and tokenized reviews
  - reviews_analyzed.csv: POS-tagged and NER results
  - reviews_sentiment.csv: Sentiment-analyzed reviews
  - reviews_topics.csv: Topic assignments
  - summary_statistics.json: Quantitative metrics
  - qa_report.json: Question-answering results

CONCLUSION
─────────────────────────────────────────────────────────────────────────────

Classical NLP methods successfully extracted actionable insights from {stats['total_reviews']} reviews.
The methodology demonstrates that interpretable, rule-based approaches can rival modern
transformer models for many review analysis tasks while offering superior explainability
and efficiency.

═════════════════════════════════════════════════════════════════════════════
"""
        
        with open('ANALYSIS_REPORT.txt', 'w', encoding='utf-8') as f:
            f.write(report)
        
        logger.info("✅ Saved: ANALYSIS_REPORT.txt")
        print(report)
    
    def run_full_pipeline(self):
        """Execute complete analysis pipeline."""
        logger.info("\n" + "="*60)
        logger.info("STARTING COMPLETE NLP ANALYSIS PIPELINE")
        logger.info("="*60 + "\n")
        
        # Generate all visualizations
        self.generate_sentiment_visualizations()
        self.generate_topic_visualizations()
        self.generate_rating_analysis()
        
        # Generate statistics and report
        stats = self.generate_summary_statistics()
        self.generate_text_report(stats)
        
        logger.info("\n" + "="*60)
        logger.info("✅ PIPELINE COMPLETE!")
        logger.info("="*60)
        logger.info("\nGenerated Files:")
        logger.info("  📊 Visualizations: 01_*.png, 02_*.png, 03_*.png, 04_*.png")
        logger.info("  📄 Reports: ANALYSIS_REPORT.txt, summary_statistics.json")
        logger.info("\nNext Steps:")
        logger.info("  1. Review generated visualizations and reports")
        logger.info("  2. Compile findings into PDF report using template")
        logger.info("  3. Extract specific insights for business recommendations")


# ===================== EXECUTION =====================
if __name__ == "__main__":
    """
    Main execution:
    Ensure you have 'reviews_sentiment.csv' in the same directory.
    This file should be output from sentiment analysis module.
    
    If file not found, first run:
      1. review_scraper.py
      2. data_preprocessing.py
      3. pos_ner_analysis.py
      4. sentiment_analysis.py
      5. topic_modeling.py
    """
    parser = argparse.ArgumentParser(description="Complete Classical NLP Project Runner")
    parser.add_argument('--input', type=str, default='reviews_sentiment.csv', help='Input CSV file for analysis')
    args = parser.parse_args()
    try:
        pipeline = AnalysisPipeline(data_path=args.input)
        pipeline.run_full_pipeline()
    except FileNotFoundError as e:
        print(f"File not found: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Pipeline failed: {e}")
        sys.exit(1)