import pandas as pd
import nltk
from nltk import pos_tag, word_tokenize
from nltk.chunk import ne_chunk
from nltk.tag import CRFTagger
from collections import Counter
import re
import logging
import json
import argparse
import sys
nltk.download('averaged_perceptron_tagger_eng', quiet=True)
nltk.download('maxent_ne_chunker', quiet=True)
nltk.download('words', quiet=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SyntacticAnalyzer:
    """
    POS tagging using NLTK's HMM-based tagger and NER using rule-based chunking.
    Extracts adjectives and verbs for sentiment analysis.
    """
    
    def __init__(self):
        """Initialize POS tagger and entity recognizer."""
        self.pos_distribution = Counter()
        self.adjectives_found = Counter()
        self.verbs_found = Counter()
        self.entities_found = Counter()
    
    def pos_tag_sentence(self, tokens):
        """
        Tag tokens with their part-of-speech using NLTK's default tagger.
        Uses statistical model (Averaged Perceptron Tagger).
        
        POS Tags:
        - NN/NNS: Noun (singular/plural)
        - VB/VBD/VBG: Verb (base/past/gerund)
        - JJ: Adjective
        - RB: Adverb
        - DT: Determiner
        - IN: Preposition
        
        Args:
            tokens (list): List of tokens
        
        Returns:
            list: List of (token, POS tag) tuples
        """
        return pos_tag(tokens)
    
    def extract_adjectives_verbs(self, pos_tagged_tokens):
        """
        Extract adjectives (JJ*) and verbs (VB*) from POS-tagged tokens.
        These are most informative for customer sentiment.
        
        Args:
            pos_tagged_tokens (list): List of (token, tag) tuples
        
        Returns:
            dict: Contains 'adjectives' and 'verbs' lists
        """
        adjectives = []
        verbs = []
        
        for token, tag in pos_tagged_tokens:
            if tag.startswith('JJ'):  # Adjective (JJ, JJR, JJS)
                adjectives.append(token)
                self.adjectives_found[token] += 1
            elif tag.startswith('VB'):  # Verb (VB, VBD, VBG, VBN, VBP, VBZ)
                verbs.append(token)
                self.verbs_found[token] += 1
            
            self.pos_distribution[tag] += 1
        
        return {
            'adjectives': adjectives,
            'verbs': verbs
        }
    
    def rule_based_ner(self, pos_tagged_tokens):
        """
        Rule-based Named Entity Recognition using POS patterns.
        Identifies: brands, product features, complaint categories.
        
        Rules:
        - Proper nouns (NNP/NNPS): Brand names, product names
        - Noun + Noun sequences: Product features
        - Adjective + Noun sequences: Feature descriptions
        
        Args:
            pos_tagged_tokens (list): List of (token, tag) tuples
        
        Returns:
            dict: Contains identified entities by category
        """
        entities = {
            'product_names': [],
            'features': [],
            'complaints': []
        }
        
        for i, (token, tag) in enumerate(pos_tagged_tokens):
            # Product names (Proper nouns)
            if tag in ['NNP', 'NNPS']:
                entities['product_names'].append(token)
                self.entities_found[('product_name', token)] += 1
            
            # Features (Noun + Noun or Adj + Noun)
            if i < len(pos_tagged_tokens) - 1:
                next_token, next_tag = pos_tagged_tokens[i + 1]
                
                if tag.startswith('NN') and next_tag.startswith('NN'):
                    feature = f"{token} {next_token}"
                    entities['features'].append(feature)
                    self.entities_found[('feature', feature)] += 1
                
                # Adjective + Noun patterns (quality descriptors)
                if tag.startswith('JJ') and next_tag.startswith('NN'):
                    feature = f"{token} {next_token}"
                    entities['features'].append(feature)
                    self.entities_found[('quality', feature)] += 1
        
        return entities
    
    def nltk_ne_chunk(self, pos_tagged_tokens):
        """
        Use NLTK's default named entity chunker (rule-based).
        Identifies: PERSON, ORGANIZATION, GPE (location), etc.
        
        Args:
            pos_tagged_tokens (list): List of (token, tag) tuples
        
        Returns:
            nltk.Tree: Parsed tree with named entities
        """
        return ne_chunk(pos_tagged_tokens)
    
    def analyze_review(self, tokens):
        """
        Complete syntactic analysis for a single review.
        
        Args:
            tokens (list): Tokenized review
        
        Returns:
            dict: Comprehensive analysis
        """
        # POS tagging
        pos_tagged = self.pos_tag_sentence(tokens)
        
        # Extract adjectives and verbs
        adj_verbs = self.extract_adjectives_verbs(pos_tagged)
        
        # Rule-based NER
        entities = self.rule_based_ner(pos_tagged)
        
        return {
            'pos_tagged': pos_tagged,
            'adjectives': adj_verbs['adjectives'],
            'verbs': adj_verbs['verbs'],
            'entities': entities
        }
    
    def analyze_corpus(self, df, processed_text_column='processed_text'):
        """
        Analyze all reviews in a DataFrame.
        Args:
            df (pd.DataFrame): DataFrame with processed reviews
            processed_text_column (str): Column with processed text (should be space-separated tokens)
        Returns:
            pd.DataFrame: DataFrame with added analysis columns
        """
        logger.info(f"Performing syntactic analysis on {len(df)} reviews...")
        results = []
        for idx, row in df.iterrows():
            # Accept both list and string for tokens
            tokens = row[processed_text_column]
            if isinstance(tokens, str):
                tokens = tokens.split()
            elif isinstance(tokens, list):
                pass
            else:
                tokens = []
            analysis = self.analyze_review(tokens)
            results.append({
                'review_id': row.get('review_id', idx),
                'adjectives': analysis['adjectives'],
                'verbs': analysis['verbs'],
                'entities': analysis['entities'],
                'entity_features': analysis['entities'].get('features', []),
                'entity_products': analysis['entities'].get('product_names', [])
            })
            if (idx + 1) % 50 == 0:
                logger.info(f"Analyzed {idx + 1}/{len(df)} reviews")
        analysis_df = pd.DataFrame(results)
        final_df = pd.concat([df.reset_index(drop=True), analysis_df], axis=1)
        logger.info(f"✅ Syntactic analysis complete!")
        return final_df
    
    def get_pos_distribution(self):
        """Get distribution of POS tags."""
        return dict(self.pos_distribution.most_common(15))
    
    def get_top_adjectives(self, top_n=20):
        """Get most frequent adjectives."""
        return dict(self.adjectives_found.most_common(top_n))
    
    def get_top_verbs(self, top_n=20):
        """Get most frequent verbs."""
        return dict(self.verbs_found.most_common(top_n))
    
    def get_top_entities(self, top_n=20):
        """Get most frequent extracted entities."""
        # Convert tuple keys to string for JSON serialization
        return {str(k): v for k, v in self.entities_found.most_common(top_n)}


class SemanticAnalyzer:
    """
    Vector representations using TF-IDF and Word2Vec.
    Computes similarity between reviews and key terms.
    """
    
    def __init__(self, use_tfidf=True, use_word2vec=True):
        """
        Initialize semantic analyzer.
        
        Args:
            use_tfidf (bool): Use TF-IDF vectorization
            use_word2vec (bool): Use Word2Vec embeddings
        """
        self.use_tfidf = use_tfidf
        self.use_word2vec = use_word2vec
        
        if use_tfidf:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.tfidf_vectorizer = TfidfVectorizer(max_features=100, min_df=2)
        
        if use_word2vec:
            try:
                import gensim.downloader as api
                self.word2vec_model = api.load('word2vec-google-news-300')
            except Exception as e:
                logger.warning(f"Could not load Word2Vec: {e}")
                self.word2vec_model = None
    
    def get_tfidf_features(self, texts):
        """
        Compute TF-IDF features for texts.
        TF-IDF: Importance of word in document relative to corpus.
        
        Args:
            texts (list): List of text strings
        
        Returns:
            tuple: (tfidf_matrix, feature_names)
        """
        if not self.use_tfidf:
            return None, None
        
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
        feature_names = self.tfidf_vectorizer.get_feature_names_out()
        
        return tfidf_matrix, feature_names
    
    def get_word2vec_embedding(self, token):
        """
        Get Word2Vec embedding for a token.
        
        Args:
            token (str): Input token
        
        Returns:
            array: 300-dimensional embedding or None
        """
        if not self.word2vec_model:
            return None
        
        try:
            return self.word2vec_model[token]
        except KeyError:
            return None
    
    def find_similar_words(self, word, top_n=5):
        """
        Find semantically similar words using Word2Vec.
        
        Args:
            word (str): Query word
            top_n (int): Number of similar words
        
        Returns:
            list: Similar words with similarity scores
        """
        if not self.word2vec_model:
            return []
        
        try:
            similar = self.word2vec_model.most_similar(word, topn=top_n)
            return similar
        except KeyError:
            return []


# ===================== USAGE EXAMPLE =====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Syntactic Analysis (POS, NER)")
    parser.add_argument('--input', type=str, default='reviews_processed.csv', help='Input CSV file')
    parser.add_argument('--output', type=str, default='reviews_analyzed.csv', help='Output CSV file')
    parser.add_argument('--text_column', type=str, default='processed_text', help='Column with processed text')
    args = parser.parse_args()

    try:
        df = pd.read_csv(args.input)
    except Exception as e:
        logger.error(f"Failed to load input file: {e}")
        sys.exit(1)

    analyzer = SyntacticAnalyzer()
    try:
        analysis_df = analyzer.analyze_corpus(df, processed_text_column=args.text_column)
    except Exception as e:
        logger.error(f"Syntactic analysis failed: {e}")
        sys.exit(1)

    analysis_df.to_csv(args.output, index=False, encoding='utf-8')
    logger.info(f"✅ Syntactic analysis saved to '{args.output}'")
    print(f"Next: Run phase2_2.py for sentiment analysis.")