"""
Global Opinion Analysis System with Machine Learning
Repository: AI_Global_Opinion
Author: AI Assistant
Description: Comprehensive system for analyzing global opinions from social media, news, and web content using NLP and ML
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, pipeline
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import LatentDirichletAllocation, NMF
import sqlite3
import json
import logging
import time
import re
import requests
from bs4 import BeautifulSoup
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Optional, Any, Set, Union
from dataclasses import dataclass, field
from enum import Enum
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from textblob import TextBlob
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SentimentLabel(Enum):
    VERY_NEGATIVE = -2
    NEGATIVE = -1
    NEUTRAL = 0
    POSITIVE = 1
    VERY_POSITIVE = 2

class OpinionSource(Enum):
    TWITTER = "twitter"
    REDDIT = "reddit"
    NEWS = "news"
    BLOG = "blog"
    FORUM = "forum"
    FACEBOOK = "facebook"
    INSTAGRAM = "instagram"
    YOUTUBE = "youtube"

class TopicCategory(Enum):
    POLITICS = "politics"
    TECHNOLOGY = "technology"
    HEALTHCARE = "healthcare"
    ECONOMY = "economy"
    ENVIRONMENT = "environment"
    SPORTS = "sports"
    ENTERTAINMENT = "entertainment"
    EDUCATION = "education"
    SOCIAL_ISSUES = "social_issues"
    INTERNATIONAL = "international"

@dataclass
class OpinionData:
    """Structure for opinion data"""
    text: str
    sentiment: SentimentLabel
    confidence: float
    source: OpinionSource
    topic: TopicCategory
    location: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)
    author: Optional[str] = None
    engagement_metrics: Dict[str, int] = field(default_factory=dict)
    language: str = "en"
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class OpinionTrend:
    """Represents opinion trends over time"""
    topic: TopicCategory
    time_period: Tuple[datetime, datetime]
    sentiment_distribution: Dict[SentimentLabel, float]
    volume: int
    key_phrases: List[str]
    geographic_distribution: Dict[str, int]
    source_distribution: Dict[OpinionSource, int]
    trend_direction: str  # "rising", "falling", "stable"

class OpinionDataset(Dataset):
    """Dataset for training opinion analysis models"""
    
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

class SentimentAnalyzer(nn.Module):
    """Neural network for sentiment analysis"""
    
    def __init__(self, model_name: str = 'bert-base-uncased', num_classes: int = 5, dropout: float = 0.3):
        super(SentimentAnalyzer, self).__init__()
        
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)
        
        # Freeze BERT layers (optional)
        for param in self.bert.parameters():
            param.requires_grad = False
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        output = self.dropout(pooled_output)
        return self.classifier(output)

class TopicModeling:
    """Topic modeling for opinion analysis"""
    
    def __init__(self, n_topics: int = 10, method: str = 'lda'):
        self.n_topics = n_topics
        self.method = method
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english', ngram_range=(1, 2))
        
        if method == 'lda':
            self.model = LatentDirichletAllocation(n_components=n_topics, random_state=42)
        elif method == 'nmf':
            self.model = NMF(n_components=n_topics, random_state=42)
        else:
            raise ValueError("Method must be 'lda' or 'nmf'")
        
        self.is_fitted = False
        self.topic_words = {}
    
    def fit(self, texts: List[str]):
        """Fit topic model on texts"""
        logger.info(f"Fitting {self.method.upper()} topic model with {self.n_topics} topics")
        
        # Vectorize texts
        tfidf_matrix = self.vectorizer.fit_transform(texts)
        
        # Fit topic model
        self.model.fit(tfidf_matrix)
        
        # Extract topic words
        feature_names = self.vectorizer.get_feature_names_out()
        
        for topic_idx, topic in enumerate(self.model.components_):
            top_words_idx = topic.argsort()[-10:][::-1]  # Top 10 words
            top_words = [feature_names[i] for i in top_words_idx]
            self.topic_words[topic_idx] = top_words
        
        self.is_fitted = True
        logger.info("Topic modeling completed")
    
    def predict_topics(self, texts: List[str]) -> List[Tuple[int, float]]:
        """Predict topics for new texts"""
        if not self.is_fitted:
            logger.warning("Model not fitted. Call fit() first.")
            return []
        
        tfidf_matrix = self.vectorizer.transform(texts)
        topic_distributions = self.model.transform(tfidf_matrix)
        
        results = []
        for distribution in topic_distributions:
            top_topic = np.argmax(distribution)
            confidence = distribution[top_topic]
            results.append((top_topic, confidence))
        
        return results
    
    def get_topic_words(self, topic_id: int, n_words: int = 10) -> List[str]:
        """Get top words for a topic"""
        if topic_id in self.topic_words:
            return self.topic_words[topic_id][:n_words]
        return []

class EmotionAnalyzer:
    """Analyze emotions in text beyond basic sentiment"""
    
    def __init__(self):
        self.emotion_lexicon = {
            'joy': ['happy', 'joy', 'excited', 'delighted', 'pleased', 'cheerful', 'elated'],
            'anger': ['angry', 'furious', 'rage', 'mad', 'irritated', 'annoyed', 'outraged'],
            'fear': ['afraid', 'scared', 'terrified', 'worried', 'anxious', 'nervous', 'panic'],
            'sadness': ['sad', 'depressed', 'miserable', 'disappointed', 'grief', 'sorrow'],
            'disgust': ['disgusted', 'revolted', 'sick', 'nauseated', 'repulsed'],
            'surprise': ['surprised', 'amazed', 'shocked', 'astonished', 'stunned']
        }
        
        self.emotion_classifier = None
        self._load_emotion_classifier()
    
    def _load_emotion_classifier(self):
        """Load pre-trained emotion classifier"""
        try:
            self.emotion_classifier = pipeline("text-classification", 
                                             model="j-hartmann/emotion-english-distilroberta-base")
        except Exception as e:
            logger.warning(f"Could not load emotion classifier: {e}")
    
    def analyze_emotions(self, text: str) -> Dict[str, float]:
        """Analyze emotions in text"""
        emotions = {emotion: 0.0 for emotion in self.emotion_lexicon.keys()}
        
        # Lexicon-based approach
        text_lower = text.lower()
        total_emotion_words = 0
        
        for emotion, words in self.emotion_lexicon.items():
            emotion_count = sum(1 for word in words if word in text_lower)
            emotions[emotion] = emotion_count
            total_emotion_words += emotion_count
        
        # Normalize scores
        if total_emotion_words > 0:
            for emotion in emotions:
                emotions[emotion] = emotions[emotion] / total_emotion_words
        
        # Use transformer model if available
        if self.emotion_classifier:
            try:
                results = self.emotion_classifier(text)
                # Map results to our emotion categories
                for result in results:
                    emotion_label = result['label'].lower()
                    confidence = result['score']
                    
                    if emotion_label in emotions:
                        emotions[emotion_label] = max(emotions[emotion_label], confidence)
            
            except Exception as e:
                logger.warning(f"Emotion classification failed: {e}")
        
        return emotions

class GeographicAnalyzer:
    """Analyze geographic distribution of opinions"""
    
    def __init__(self):
        self.location_patterns = {
            'countries': [
                'usa', 'united states', 'america', 'uk', 'united kingdom', 'britain',
                'canada', 'australia', 'germany', 'france', 'japan', 'china', 'india',
                'brazil', 'russia', 'italy', 'spain', 'mexico', 'south korea'
            ],
            'cities': [
                'new york', 'london', 'paris', 'tokyo', 'berlin', 'sydney',
                'toronto', 'los angeles', 'chicago', 'houston', 'philadelphia'
            ]
        }
        
        self.location_sentiment = defaultdict(list)
    
    def extract_locations(self, text: str) -> List[str]:
        """Extract location mentions from text"""
        locations = []
        text_lower = text.lower()
        
        # Simple pattern matching
        for location_type, location_list in self.location_patterns.items():
            for location in location_list:
                if location in text_lower:
                    locations.append(location.title())
        
        return list(set(locations))
    
    def analyze_geographic_sentiment(self, opinions: List[OpinionData]) -> Dict[str, Dict[str, float]]:
        """Analyze sentiment by geographic location"""
        location_sentiments = defaultdict(list)
        
        for opinion in opinions:
            locations = self.extract_locations(opinion.text)
            if opinion.location:
                locations.append(opinion.location)
            
            for location in locations:
                location_sentiments[location].append(opinion.sentiment.value)
        
        # Calculate average sentiment per location
        geographic_analysis = {}
        for location, sentiments in location_sentiments.items():
            if len(sentiments) >= 5:  # Minimum threshold
                geographic_analysis[location] = {
                    'average_sentiment': np.mean(sentiments),
                    'sentiment_variance': np.var(sentiments),
                    'opinion_count': len(sentiments),
                    'sentiment_distribution': {
                        'positive': len([s for s in sentiments if s > 0]) / len(sentiments),
                        'negative': len([s for s in sentiments if s < 0]) / len(sentiments),
                        'neutral': len([s for s in sentiments if s == 0]) / len(sentiments)
                    }
                }
        
        return geographic_analysis

class TrendAnalyzer:
    """Analyze opinion trends over time"""
    
    def __init__(self):
        self.time_series_data = defaultdict(list)
        
    def add_opinion(self, opinion: OpinionData):
        """Add opinion to time series analysis"""
        key = (opinion.topic, opinion.timestamp.date())
        self.time_series_data[key].append(opinion)
    
    def analyze_trends(self, topic: TopicCategory, days_back: int = 30) -> OpinionTrend:
        """Analyze trends for a specific topic"""
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=days_back)
        
        # Collect opinions for the time period
        relevant_opinions = []
        for (topic_key, date), opinions in self.time_series_data.items():
            if topic_key == topic and start_date <= date <= end_date:
                relevant_opinions.extend(opinions)
        
        if not relevant_opinions:
            return OpinionTrend(
                topic=topic,
                time_period=(datetime.combine(start_date, datetime.min.time()), 
                           datetime.combine(end_date, datetime.max.time())),
                sentiment_distribution={},
                volume=0,
                key_phrases=[],
                geographic_distribution={},
                source_distribution={},
                trend_direction="stable"
            )
        
        # Calculate sentiment distribution
        sentiments = [op.sentiment for op in relevant_opinions]
        sentiment_counts = Counter(sentiments)
        total_opinions = len(relevant_opinions)
        
        sentiment_distribution = {
            sentiment: count / total_opinions 
            for sentiment, count in sentiment_counts.items()
        }
        
        # Extract key phrases
        all_texts = [op.text for op in relevant_opinions]
        key_phrases = self._extract_key_phrases(all_texts)
        
        # Geographic distribution
        geo_dist = Counter()
        for op in relevant_opinions:
            if op.location:
                geo_dist[op.location] += 1
        
        # Source distribution
        source_dist = Counter(op.source for op in relevant_opinions)
        
        # Determine trend direction
        trend_direction = self._calculate_trend_direction(relevant_opinions, days_back)
        
        return OpinionTrend(
            topic=topic,
            time_period=(datetime.combine(start_date, datetime.min.time()), 
                        datetime.combine(end_date, datetime.max.time())),
            sentiment_distribution=sentiment_distribution,
            volume=total_opinions,
            key_phrases=key_phrases,
            geographic_distribution=dict(geo_dist),
            source_distribution=dict(source_dist),
            trend_direction=trend_direction
        )
    
    def _extract_key_phrases(self, texts: List[str], top_k: int = 10) -> List[str]:
        """Extract key phrases from texts"""
        # Simple TF-IDF approach
        vectorizer = TfidfVectorizer(max_features=100, stop_words='english', ngram_range=(1, 3))
        
        try:
            tfidf_matrix = vectorizer.fit_transform(texts)
            feature_names = vectorizer.get_feature_names_out()
            
            # Get average TF-IDF scores
            mean_scores = np.mean(tfidf_matrix.toarray(), axis=0)
            
            # Get top phrases
            top_indices = np.argsort(mean_scores)[::-1][:top_k]
            key_phrases = [feature_names[i] for i in top_indices]
            
            return key_phrases
        
        except Exception as e:
            logger.warning(f"Key phrase extraction failed: {e}")
            return []
    
    def _calculate_trend_direction(self, opinions: List[OpinionData], days_back: int) -> str:
        """Calculate if sentiment trend is rising, falling, or stable"""
        if len(opinions) < 10:
            return "stable"
        
        # Sort by timestamp
        opinions.sort(key=lambda x: x.timestamp)
        
        # Split into first and second half
        mid_point = len(opinions) // 2
        first_half = opinions[:mid_point]
        second_half = opinions[mid_point:]
        
        # Calculate average sentiment for each half
        first_avg = np.mean([op.sentiment.value for op in first_half])
        second_avg = np.mean([op.sentiment.value for op in second_half])
        
        # Determine trend
        diff = second_avg - first_avg
        
        if diff > 0.2:
            return "rising"
        elif diff < -0.2:
            return "falling"
        else:
            return "stable"

class OpinionDatabase:
    """Database for storing opinion analysis data"""
    
    def __init__(self, db_path: str = 'global_opinions.db'):
        self.db_path = db_path
        self.connection = sqlite3.connect(db_path)
        self.create_tables()
    
    def create_tables(self):
        """Create database tables"""
        cursor = self.connection.cursor()
        
        # Opinions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS opinions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                sentiment INTEGER,
                confidence REAL,
                source TEXT,
                topic TEXT,
                location TEXT,
                author TEXT,
                language TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                metadata TEXT
            )
        ''')
        
        # Topics table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS topics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE,
                category TEXT,
                keywords TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Trends table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS trends (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT,
                time_period_start TIMESTAMP,
                time_period_end TIMESTAMP,
                sentiment_distribution TEXT,
                volume INTEGER,
                key_phrases TEXT,
                trend_direction TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Analytics table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS analytics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                metric_name TEXT,
                metric_value REAL,
                topic TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        self.connection.commit()
    
    def save_opinion(self, opinion: OpinionData) -> int:
        """Save opinion to database"""
        cursor = self.connection.cursor()
        
        cursor.execute('''
            INSERT INTO opinions (text, sentiment, confidence, source, topic, location, 
                                author, language, timestamp, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            opinion.text,
            opinion.sentiment.value,
            opinion.confidence,
            opinion.source.value,
            opinion.topic.value,
            opinion.location,
            opinion.author,
            opinion.language,
            opinion.timestamp,
            json.dumps(opinion.metadata)
        ))
        
        opinion_id = cursor.lastrowid
        self.connection.commit()
        
        return opinion_id
    
    def get_opinions_by_topic(self, topic: TopicCategory, limit: int = 1000) -> List[OpinionData]:
        """Get opinions by topic"""
        cursor = self.connection.cursor()
        
        cursor.execute('''
            SELECT text, sentiment, confidence, source, topic, location, 
                   author, language, timestamp, metadata
            FROM opinions 
            WHERE topic = ? 
            ORDER BY timestamp DESC 
            LIMIT ?
        ''', (topic.value, limit))
        
        opinions = []
        for row in cursor.fetchall():
            opinion = OpinionData(
                text=row[0],
                sentiment=SentimentLabel(row[1]),
                confidence=row[2],
                source=OpinionSource(row[3]),
                topic=TopicCategory(row[4]),
                location=row[5],
                author=row[6],
                language=row[7],
                timestamp=datetime.fromisoformat(row[8]),
                metadata=json.loads(row[9]) if row[9] else {}
            )
            opinions.append(opinion)
        
        return opinions
    
    def save_trend(self, trend: OpinionTrend):
        """Save trend analysis to database"""
        cursor = self.connection.cursor()
        
        cursor.execute('''
            INSERT INTO trends (topic, time_period_start, time_period_end,
                              sentiment_distribution, volume, key_phrases, trend_direction)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            trend.topic.value,
            trend.time_period[0],
            trend.time_period[1],
            json.dumps({k.value: v for k, v in trend.sentiment_distribution.items()}),
            trend.volume,
            json.dumps(trend.key_phrases),
            trend.trend_direction
        ))
        
        self.connection.commit()
    
    def get_sentiment_statistics(self, topic: TopicCategory = None) -> Dict[str, Any]:
        """Get sentiment statistics"""
        cursor = self.connection.cursor()
        
        if topic:
            cursor.execute('''
                SELECT sentiment, COUNT(*) as count
                FROM opinions 
                WHERE topic = ?
                GROUP BY sentiment
            ''', (topic.value,))
        else:
            cursor.execute('''
                SELECT sentiment, COUNT(*) as count
                FROM opinions 
                GROUP BY sentiment
            ''')
        
        sentiment_counts = dict(cursor.fetchall())
        total_opinions = sum(sentiment_counts.values())
        
        if total_opinions == 0:
            return {}
        
        return {
            'total_opinions': total_opinions,
            'sentiment_distribution': {
                str(SentimentLabel(k)): v / total_opinions 
                for k, v in sentiment_counts.items()
            },
            'average_sentiment': sum(k * v for k, v in sentiment_counts.items()) / total_opinions
        }

class WebScraper:
    """Web scraper for collecting opinion data"""
    
    def __init__(self):
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)
    
    def scrape_news_articles(self, topic: str, max_articles: int = 50) -> List[Dict[str, Any]]:
        """Scrape news articles about a topic"""
        articles = []
        
        # This is a simplified example - in practice, you'd use proper APIs
        search_urls = [
            f"https://newsapi.org/v2/everything?q={topic}&apiKey=YOUR_API_KEY",
            # Add more news sources
        ]
        
        # For demonstration, create sample articles
        sample_articles = [
            {
                'title': f'Breaking: New developments in {topic}',
                'content': f'Recent analysis shows significant public interest in {topic} with mixed reactions from experts.',
                'url': 'https://example.com/article1',
                'source': 'Example News',
                'timestamp': datetime.now() - timedelta(hours=i)
            }
            for i in range(min(max_articles, 10))
        ]
        
        return sample_articles
    
    def scrape_social_media(self, topic: str, platform: str = 'twitter') -> List[Dict[str, Any]]:
        """Scrape social media posts (placeholder implementation)"""
        # In practice, you'd use official APIs (Twitter API, Reddit API, etc.)
        # This is a placeholder that generates sample data
        
        sample_posts = []
        
        sentiments = ['positive', 'negative', 'neutral']
        
        for i in range(20):
            sentiment = np.random.choice(sentiments)
            
            if sentiment == 'positive':
                text = f"Really excited about the progress in {topic}! This is amazing."
            elif sentiment == 'negative':
                text = f"Not happy with how {topic} is being handled. Something needs to change."
            else:
                text = f"Interesting developments in {topic}. Let's see how this plays out."
            
            sample_posts.append({
                'text': text,
                'author': f'user_{i}',
                'platform': platform,
                'timestamp': datetime.now() - timedelta(minutes=i*30),
                'engagement': {
                    'likes': np.random.randint(0, 1000),
                    'shares': np.random.randint(0, 100),
                    'comments': np.random.randint(0, 50)
                }
            })
        
        return sample_posts

class GlobalOpinionSystem:
    """Main system for global opinion analysis"""
    
    def __init__(self):
        self.sentiment_analyzer = None
        self.topic_modeler = TopicModeling()
        self.emotion_analyzer = EmotionAnalyzer()
        self.geographic_analyzer = GeographicAnalyzer()
        self.trend_analyzer = TrendAnalyzer()
        self.database = OpinionDatabase()
        self.web_scraper = WebScraper()
        
        # Initialize sentiment analyzer
        self._initialize_sentiment_analyzer()
        
        logger.info("Global Opinion Analysis System initialized")
    
    def _initialize_sentiment_analyzer(self):
        """Initialize sentiment analysis model"""
        try:
            # Try to use a pre-trained model
            self.sentiment_pipeline = pipeline("sentiment-analysis", 
                                             model="cardiffnlp/twitter-roberta-base-sentiment-latest")
        except Exception as e:
            logger.warning(f"Could not load sentiment model: {e}")
            self.sentiment_pipeline = None
    
    def analyze_text_sentiment(self, text: str) -> Tuple[SentimentLabel, float]:
        """Analyze sentiment of text"""
        if self.sentiment_pipeline:
            try:
                result = self.sentiment_pipeline(text)[0]
                label = result['label']
                confidence = result['score']
                
                # Map to our sentiment labels
                if 'POSITIVE' in label.upper():
                    return SentimentLabel.POSITIVE, confidence
                elif 'NEGATIVE' in label.upper():
                    return SentimentLabel.NEGATIVE, confidence
                else:
                    return SentimentLabel.NEUTRAL, confidence
            
            except Exception as e:
                logger.warning(f"Sentiment analysis failed: {e}")
        
        # Fallback to TextBlob
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        
        if polarity > 0.3:
            sentiment = SentimentLabel.POSITIVE
        elif polarity < -0.3:
            sentiment = SentimentLabel.NEGATIVE
        else:
            sentiment = SentimentLabel.NEUTRAL
        
        confidence = abs(polarity)
        
        return sentiment, confidence
    
    def classify_topic(self, text: str) -> TopicCategory:
        """Classify text into topic categories"""
        text_lower = text.lower()
        
        # Simple keyword-based classification
        topic_keywords = {
            TopicCategory.POLITICS: ['election', 'government', 'policy', 'politics', 'vote', 'campaign'],
            TopicCategory.TECHNOLOGY: ['tech', 'ai', 'software', 'computer', 'digital', 'innovation'],
            TopicCategory.HEALTHCARE: ['health', 'medical', 'hospital', 'doctor', 'medicine', 'covid'],
            TopicCategory.ECONOMY: ['economy', 'market', 'stock', 'finance', 'money', 'business'],
            TopicCategory.ENVIRONMENT: ['climate', 'environment', 'green', 'pollution', 'sustainability'],
            TopicCategory.SPORTS: ['sports', 'game', 'team', 'player', 'match', 'championship'],
            TopicCategory.ENTERTAINMENT: ['movie', 'music', 'celebrity', 'entertainment', 'show'],
            TopicCategory.EDUCATION: ['school', 'education', 'student', 'university', 'learning'],
            TopicCategory.SOCIAL_ISSUES: ['social', 'rights', 'equality', 'justice', 'community'],
            TopicCategory.INTERNATIONAL: ['international', 'global', 'world', 'country', 'foreign']
        }
        
        topic_scores = {}
        for topic, keywords in topic_keywords.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            topic_scores[topic] = score
        
        # Return topic with highest score, or SOCIAL_ISSUES as default
        if topic_scores and max(topic_scores.values()) > 0:
            return max(topic_scores, key=topic_scores.get)
        
        return TopicCategory.SOCIAL_ISSUES
    
    def collect_opinions(self, topic: str, sources: List[OpinionSource] = None) -> List[OpinionData]:
        """Collect opinions from various sources"""
        if sources is None:
            sources = [OpinionSource.TWITTER, OpinionSource.NEWS, OpinionSource.REDDIT]
        
        collected_opinions = []
        
        for source in sources:
            logger.info(f"Collecting opinions from {source.value}")
            
            if source == OpinionSource.NEWS:
                articles = self.web_scraper.scrape_news_articles(topic)
                
                for article in articles:
                    sentiment, confidence = self.analyze_text_sentiment(article['content'])
                    topic_category = self.classify_topic(article['content'])
                    
                    opinion = OpinionData(
                        text=article['content'],
                        sentiment=sentiment,
                        confidence=confidence,
                        source=source,
                        topic=topic_category,
                        timestamp=article['timestamp'],
                        author=article.get('source', 'Unknown'),
                        metadata={'title': article['title'], 'url': article['url']}
                    )
                    
                    collected_opinions.append(opinion)
            
            elif source in [OpinionSource.TWITTER, OpinionSource.REDDIT]:
                posts = self.web_scraper.scrape_social_media(topic, source.value)
                
                for post in posts:
                    sentiment, confidence = self.analyze_text_sentiment(post['text'])
                    topic_category = self.classify_topic(post['text'])
                    
                    opinion = OpinionData(
                        text=post['text'],
                        sentiment=sentiment,
                        confidence=confidence,
                        source=source,
                        topic=topic_category,
                        timestamp=post['timestamp'],
                        author=post.get('author', 'Anonymous'),
                        engagement_metrics=post.get('engagement', {}),
                        metadata={'platform': post.get('platform', source.value)}
                    )
                    
                    collected_opinions.append(opinion)
        
        # Save opinions to database
        for opinion in collected_opinions:
            self.database.save_opinion(opinion)
            self.trend_analyzer.add_opinion(opinion)
        
        logger.info(f"Collected {len(collected_opinions)} opinions")
        
        return collected_opinions
    
    def analyze_global_opinion(self, topic: str) -> Dict[str, Any]:
        """Perform comprehensive global opinion analysis"""
        logger.info(f"Analyzing global opinion on: {topic}")
        
        # Collect opinions
        opinions = self.collect_opinions(topic)
        
        if not opinions:
            return {'error': 'No opinions collected'}
        
        # Sentiment analysis
        sentiments = [op.sentiment.value for op in opinions]
        sentiment_stats = {
            'average_sentiment': np.mean(sentiments),
            'sentiment_variance': np.var(sentiments),
            'sentiment_distribution': dict(Counter([op.sentiment for op in opinions]))
        }
        
        # Emotion analysis
        emotion_results = []
        for opinion in opinions[:50]:  # Sample for performance
            emotions = self.emotion_analyzer.analyze_emotions(opinion.text)
            emotion_results.append(emotions)
        
        # Average emotions
        avg_emotions = {}
        if emotion_results:
            for emotion in emotion_results[0].keys():
                avg_emotions[emotion] = np.mean([result[emotion] for result in emotion_results])
        
        # Geographic analysis
        geographic_sentiment = self.geographic_analyzer.analyze_geographic_sentiment(opinions)
        
        # Topic modeling
        texts = [op.text for op in opinions]
        self.topic_modeler.fit(texts)
        
        # Trend analysis
        topic_category = self.classify_topic(topic)
        trend = self.trend_analyzer.analyze_trends(topic_category)
        self.database.save_trend(trend)
        
        # Source analysis
        source_distribution = Counter([op.source for op in opinions])
        
        analysis_result = {
            'topic': topic,
            'total_opinions': len(opinions),
            'sentiment_analysis': sentiment_stats,
            'emotion_analysis': avg_emotions,
            'geographic_analysis': geographic_sentiment,
            'source_distribution': dict(source_distribution),
            'trend_analysis': {
                'direction': trend.trend_direction,
                'volume': trend.volume,
                'key_phrases': trend.key_phrases,
                'time_period': [trend.time_period[0].isoformat(), trend.time_period[1].isoformat()]
            },
            'topic_modeling': {
                'topics': {i: words for i, words in self.topic_modeler.topic_words.items()},
                'method': self.topic_modeler.method
            },
            'analysis_timestamp': datetime.now().isoformat()
        }
        
        return analysis_result
    
    def compare_topics(self, topics: List[str]) -> Dict[str, Any]:
        """Compare opinion sentiment across multiple topics"""
        comparison_results = {}
        
        for topic in topics:
            # Get stored opinions for topic
            topic_category = self.classify_topic(topic)
            opinions = self.database.get_opinions_by_topic(topic_category, limit=500)
            
            if opinions:
                sentiments = [op.sentiment.value for op in opinions]
                comparison_results[topic] = {
                    'average_sentiment': np.mean(sentiments),
                    'opinion_count': len(opinions),
                    'sentiment_distribution': dict(Counter([op.sentiment for op in opinions])),
                    'recent_trend': self.trend_analyzer.analyze_trends(topic_category, days_back=7).trend_direction
                }
            else:
                comparison_results[topic] = {
                    'average_sentiment': 0,
                    'opinion_count': 0,
                    'sentiment_distribution': {},
                    'recent_trend': 'no_data'
                }
        
        return {
            'comparison': comparison_results,
            'most_positive': max(comparison_results.keys(), 
                               key=lambda t: comparison_results[t]['average_sentiment']),
            'most_negative': min(comparison_results.keys(), 
                               key=lambda t: comparison_results[t]['average_sentiment']),
            'most_discussed': max(comparison_results.keys(), 
                                key=lambda t: comparison_results[t]['opinion_count'])
        }
    
    def generate_opinion_report(self, topic: str = None) -> Dict[str, Any]:
        """Generate comprehensive opinion analysis report"""
        if topic:
            # Topic-specific report
            analysis = self.analyze_global_opinion(topic)
            db_stats = self.database.get_sentiment_statistics(self.classify_topic(topic))
        else:
            # Global report
            db_stats = self.database.get_sentiment_statistics()
            analysis = {'topic': 'Global Analysis'}
        
        report = {
            'report_type': 'topic_specific' if topic else 'global',
            'generated_at': datetime.now().isoformat(),
            'topic': topic if topic else 'All Topics',
            'database_statistics': db_stats,
            'system_capabilities': [
                'Sentiment Analysis',
                'Emotion Detection',
                'Topic Modeling',
                'Trend Analysis',
                'Geographic Analysis',
                'Multi-source Data Collection'
            ],
            'data_sources': [source.value for source in OpinionSource],
            'supported_languages': ['en'],  # Expandable
            'analysis_methods': [
                'Transformer-based Sentiment Analysis',
                'Lexicon-based Emotion Analysis',
                'TF-IDF Topic Modeling',
                'Time Series Trend Analysis'
            ]
        }
        
        if topic:
            report.update(analysis)
        
        return report

def create_sample_opinion_system():
    """Create a sample opinion analysis system with test data"""
    system = GlobalOpinionSystem()
    
    # Generate sample opinions for testing
    sample_topics = ['artificial intelligence', 'climate change', 'healthcare reform', 'economic policy']
    
    for topic in sample_topics:
        logger.info(f"Generating sample data for: {topic}")
        opinions = system.collect_opinions(topic, sources=[OpinionSource.NEWS, OpinionSource.TWITTER])
    
    return system

def demonstrate_global_opinion_system():
    """Demonstrate the global opinion analysis system"""
    print("=== Global Opinion Analysis System Demonstration ===\n")
    
    # Create and initialize system
    system = create_sample_opinion_system()
    
    # Analyze opinion on a specific topic
    test_topic = "artificial intelligence"
    print(f"=== Analyzing Global Opinion on: {test_topic} ===")
    
    analysis_result = system.analyze_global_opinion(test_topic)
    
    print(f"Total opinions analyzed: {analysis_result.get('total_opinions', 0)}")
    print(f"Average sentiment: {analysis_result.get('sentiment_analysis', {}).get('average_sentiment', 0):.3f}")
    print(f"Trend direction: {analysis_result.get('trend_analysis', {}).get('direction', 'unknown')}")
    
    # Show sentiment distribution
    sentiment_dist = analysis_result.get('sentiment_analysis', {}).get('sentiment_distribution', {})
    print("\nSentiment Distribution:")
    for sentiment, count in sentiment_dist.items():
        print(f"  {sentiment}: {count}")
    
    # Show top emotions
    emotions = analysis_result.get('emotion_analysis', {})
    if emotions:
        print("\nTop Emotions:")
        sorted_emotions = sorted(emotions.items(), key=lambda x: x[1], reverse=True)
        for emotion, score in sorted_emotions[:3]:
            print(f"  {emotion.title()}: {score:.3f}")
    
    # Show key phrases
    key_phrases = analysis_result.get('trend_analysis', {}).get('key_phrases', [])
    if key_phrases:
        print("\nKey Phrases:")
        for phrase in key_phrases[:5]:
            print(f"  - {phrase}")
    
    # Topic comparison
    print("\n=== Topic Comparison ===")
    comparison_topics = ['artificial intelligence', 'climate change', 'healthcare reform']
    comparison = system.compare_topics(comparison_topics)
    
    print(f"Most positive topic: {comparison.get('most_positive', 'N/A')}")
    print(f"Most negative topic: {comparison.get('most_negative', 'N/A')}")
    print(f"Most discussed topic: {comparison.get('most_discussed', 'N/A')}")
    
    print("\nTopic Sentiment Scores:")
    for topic, data in comparison.get('comparison', {}).items():
        print(f"  {topic}: {data.get('average_sentiment', 0):.3f} ({data.get('opinion_count', 0)} opinions)")
    
    # Generate comprehensive report
    print("\n=== System Report ===")
    report = system.generate_opinion_report()
    
    print(f"Report generated at: {report['generated_at']}")
    print(f"System capabilities: {len(report['system_capabilities'])}")
    print(f"Data sources: {', '.join(report['data_sources'])}")
    
    db_stats = report.get('database_statistics', {})
    if db_stats:
        print(f"Total opinions in database: {db_stats.get('total_opinions', 0)}")
        print(f"Overall sentiment: {db_stats.get('average_sentiment', 0):.3f}")
    
    print("\n=== Geographic Analysis Sample ===")
    geographic_data = analysis_result.get('geographic_analysis', {})
    if geographic_data:
        print("Top locations by opinion volume:")
        sorted_locations = sorted(geographic_data.items(), 
                                key=lambda x: x[1].get('opinion_count', 0), reverse=True)
        for location, data in sorted_locations[:3]:
            print(f"  {location}: {data.get('opinion_count', 0)} opinions, "
                  f"avg sentiment: {data.get('average_sentiment', 0):.3f}")
    
    print("\n=== Demonstration Complete ===")

if __name__ == "__main__":
    demonstrate_global_opinion_system()
