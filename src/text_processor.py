import os
from collections import Counter
from typing import Dict, List, Tuple, Optional
import numpy as np

try:
    import jieba
    import jieba.analyse
    JIEBA_AVAILABLE = True
except ImportError:
    JIEBA_AVAILABLE = False

try:
    from wordcloud import WordCloud
    WORDCLOUD_AVAILABLE = True
except ImportError:
    WORDCLOUD_AVAILABLE = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class TextProcessor:
    def __init__(self, 
                 custom_dict_path: str = None,
                 stopwords_path: str = None,
                 sentiment_dict_path: str = None):
        self.custom_dict_path = custom_dict_path
        self.stopwords_path = stopwords_path
        self.sentiment_dict_path = sentiment_dict_path
        
        self.stopwords: set = set()
        self.positive_words: set = set()
        self.negative_words: set = set()
        self.degree_words: Dict[str, float] = {}
        self.negative_words_list: List[str] = []
        
        self._load_resources()
    
    def _load_resources(self):
        if JIEBA_AVAILABLE and self.custom_dict_path and os.path.exists(self.custom_dict_path):
            try:
                jieba.load_userdict(self.custom_dict_path)
            except Exception as e:
                print(f"加载自定义词典失败: {e}")
        
        if self.stopwords_path and os.path.exists(self.stopwords_path):
            try:
                with open(self.stopwords_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        word = line.strip()
                        if word:
                            self.stopwords.add(word)
            except Exception as e:
                print(f"加载停用词表失败: {e}")
        
        if self.sentiment_dict_path and os.path.exists(self.sentiment_dict_path):
            self._load_sentiment_dict()
    
    def _load_sentiment_dict(self):
        pos_path = os.path.join(self.sentiment_dict_path, 'positive.txt')
        neg_path = os.path.join(self.sentiment_dict_path, 'negative.txt')
        degree_path = os.path.join(self.sentiment_dict_path, 'degree.txt')
        inverse_path = os.path.join(self.sentiment_dict_path, 'inverse.txt')
        
        if os.path.exists(pos_path):
            try:
                with open(pos_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        word = line.strip()
                        if word:
                            self.positive_words.add(word)
            except Exception as e:
                print(f"加载积极情感词表失败: {e}")
        
        if os.path.exists(neg_path):
            try:
                with open(neg_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        word = line.strip()
                        if word:
                            self.negative_words.add(word)
            except Exception as e:
                print(f"加载消极情感词表失败: {e}")
        
        if os.path.exists(degree_path):
            try:
                with open(degree_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 2:
                            word = parts[0]
                            try:
                                degree = float(parts[1])
                                self.degree_words[word] = degree
                            except ValueError:
                                continue
            except Exception as e:
                print(f"加载程度副词表失败: {e}")
        
        if os.path.exists(inverse_path):
            try:
                with open(inverse_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        word = line.strip()
                        if word:
                            self.negative_words_list.append(word)
            except Exception as e:
                print(f"加载否定词表失败: {e}")
    
    def segment(self, text: str) -> List[str]:
        if not JIEBA_AVAILABLE:
            return list(text) if text else []
        
        if not text or not text.strip():
            return []
        
        words = jieba.lcut(text.strip())
        
        filtered_words = []
        for word in words:
            word_stripped = word.strip()
            if (word_stripped and 
                word_stripped not in self.stopwords and 
                len(word_stripped) > 1):
                filtered_words.append(word_stripped)
        
        return filtered_words
    
    def extract_keywords(self, text: str, top_k: int = 20) -> List[Tuple[str, float]]:
        if not JIEBA_AVAILABLE:
            return []
        
        try:
            keywords = jieba.analyse.extract_tags(text, topK=top_k, withWeight=True)
            return keywords
        except Exception as e:
            print(f"提取关键词失败: {e}")
            return []
    
    def get_word_freq(self, words_list: List[List[str]], top_k: int = 100) -> Dict[str, int]:
        all_words = []
        for words in words_list:
            all_words.extend(words)
        
        word_freq = Counter(all_words)
        
        if top_k:
            return dict(word_freq.most_common(top_k))
        return dict(word_freq)
    
    def generate_wordcloud(self, 
                           word_freq: Dict[str, int],
                           output_path: str = None,
                           width: int = 800,
                           height: int = 600,
                           background_color: str = 'white',
                           font_path: str = None) -> Optional[np.ndarray]:
        if not WORDCLOUD_AVAILABLE:
            print("wordcloud 库未安装")
            return None
        
        if not word_freq:
            return None
        
        try:
            wc = WordCloud(
                width=width,
                height=height,
                background_color=background_color,
                font_path=font_path,
                max_words=200,
                max_font_size=100,
                random_state=42,
                margin=2,
                prefer_horizontal=0.7
            )
            
            wc.generate_from_frequencies(word_freq)
            
            if output_path:
                wc.to_file(output_path)
            
            return wc.to_array()
        except Exception as e:
            print(f"生成词云失败: {e}")
            return None
    
    def extract_tfidf_features(self, texts: List[str], max_features: int = 5000):
        if not SKLEARN_AVAILABLE:
            print("scikit-learn 库未安装")
            return None, None
        
        try:
            def tokenizer(text):
                return self.segment(text)
            
            vectorizer = TfidfVectorizer(
                tokenizer=tokenizer,
                max_features=max_features,
                min_df=2,
                max_df=0.8
            )
            
            tfidf_matrix = vectorizer.fit_transform(texts)
            return tfidf_matrix, vectorizer
        except Exception as e:
            print(f"提取TF-IDF特征失败: {e}")
            return None, None
    
    def count_sentiment_words(self, words: List[str]) -> Dict[str, int]:
        pos_count = 0
        neg_count = 0
        degree_count = 0
        negation_count = 0
        
        for word in words:
            if word in self.positive_words:
                pos_count += 1
            elif word in self.negative_words:
                neg_count += 1
            elif word in self.degree_words:
                degree_count += 1
            elif word in self.negative_words_list:
                negation_count += 1
        
        return {
            'positive': pos_count,
            'negative': neg_count,
            'degree': degree_count,
            'negation': negation_count
        }
    
    def generate_sentiment_wordclouds(
        self,
        words_list: List[List[str]],
        sentiments: List[str],
        output_path_positive: str = None,
        output_path_neutral: str = None,
        output_path_negative: str = None,
        width: int = 800,
        height: int = 600,
        font_path: str = None
    ) -> Dict[str, Optional[np.ndarray]]:
        if len(words_list) != len(sentiments):
            raise ValueError("词汇列表数量与情感标签数量不匹配")
        
        positive_words = []
        neutral_words = []
        negative_words = []
        
        for words, sentiment in zip(words_list, sentiments):
            if sentiment == 'positive':
                positive_words.extend(words)
            elif sentiment == 'negative':
                negative_words.extend(words)
            else:
                neutral_words.extend(words)
        
        from collections import Counter
        
        pos_freq = dict(Counter(positive_words).most_common(200)) if positive_words else {}
        neu_freq = dict(Counter(neutral_words).most_common(200)) if neutral_words else {}
        neg_freq = dict(Counter(negative_words).most_common(200)) if negative_words else {}
        
        result = {
            'positive': None,
            'neutral': None,
            'negative': None,
            'positive_freq': pos_freq,
            'neutral_freq': neu_freq,
            'negative_freq': neg_freq,
            'positive_count': len(positive_words),
            'neutral_count': len(neutral_words),
            'negative_count': len(negative_words)
        }
        
        if pos_freq:
            result['positive'] = self._generate_colored_wordcloud(
                pos_freq,
                width, height,
                background_color='white',
                colormap='Greens',
                font_path=font_path,
                output_path=output_path_positive
            )
        
        if neu_freq:
            result['neutral'] = self._generate_colored_wordcloud(
                neu_freq,
                width, height,
                background_color='white',
                colormap='Grays',
                font_path=font_path,
                output_path=output_path_neutral
            )
        
        if neg_freq:
            result['negative'] = self._generate_colored_wordcloud(
                neg_freq,
                width, height,
                background_color='white',
                colormap='Reds',
                font_path=font_path,
                output_path=output_path_negative
            )
        
        return result
    
    def _generate_colored_wordcloud(
        self,
        word_freq: Dict[str, int],
        width: int,
        height: int,
        background_color: str,
        colormap: str,
        font_path: str,
        output_path: str = None
    ) -> Optional[np.ndarray]:
        if not WORDCLOUD_AVAILABLE:
            return None
        
        if not word_freq:
            return None
        
        try:
            wc = WordCloud(
                width=width,
                height=height,
                background_color=background_color,
                font_path=font_path,
                max_words=150,
                max_font_size=80,
                random_state=42,
                margin=3,
                prefer_horizontal=0.7,
                colormap=colormap,
                min_font_size=10,
            )
            
            wc.generate_from_frequencies(word_freq)
            
            if output_path:
                wc.to_file(output_path)
            
            return wc.to_array()
        except Exception as e:
            print(f"生成词云失败: {e}")
            return None
    
    def generate_sentiment_wordclouds_from_df(
        self,
        df,
        text_col: str = 'text',
        sentiment_col: str = 'sentiment',
        width: int = 800,
        height: int = 600,
        font_path: str = None
    ) -> Dict:
        if df.empty:
            return {'error': '数据为空'}
        
        positive_df = df[df[sentiment_col] == 'positive']
        neutral_df = df[df[sentiment_col] == 'neutral']
        negative_df = df[df[sentiment_col] == 'negative']
        
        pos_words = []
        for text in positive_df[text_col].tolist():
            words = self.segment(text)
            pos_words.extend(words)
        
        neu_words = []
        for text in neutral_df[text_col].tolist():
            words = self.segment(text)
            neu_words.extend(words)
        
        neg_words = []
        for text in negative_df[text_col].tolist():
            words = self.segment(text)
            neg_words.extend(words)
        
        from collections import Counter
        
        pos_freq = dict(Counter(pos_words).most_common(200)) if pos_words else {}
        neu_freq = dict(Counter(neu_words).most_common(200)) if neu_words else {}
        neg_freq = dict(Counter(neg_words).most_common(200)) if neg_words else {}
        
        result = {
            'positive': None,
            'neutral': None,
            'negative': None,
            'positive_freq': pos_freq,
            'neutral_freq': neu_freq,
            'negative_freq': neg_freq,
            'positive_df_count': len(positive_df),
            'neutral_df_count': len(neutral_df),
            'negative_df_count': len(negative_df),
            'positive_word_count': len(pos_words),
            'neutral_word_count': len(neu_words),
            'negative_word_count': len(neg_words)
        }
        
        if pos_freq:
            result['positive'] = self._generate_colored_wordcloud(
                pos_freq, width, height, 'white', 'Greens', font_path
            )
        
        if neu_freq:
            result['neutral'] = self._generate_colored_wordcloud(
                neu_freq, width, height, 'white', 'Grays', font_path
            )
        
        if neg_freq:
            result['negative'] = self._generate_colored_wordcloud(
                neg_freq, width, height, 'white', 'Reds', font_path
            )
        
        return result
