import os
from typing import Dict, List, Optional, Tuple
import numpy as np

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.svm import SVC
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class DictionarySentimentAnalyzer:
    def __init__(self,
                 positive_words: set = None,
                 negative_words: set = None,
                 degree_words: Dict[str, float] = None,
                 negative_words_list: List[str] = None):
        self.positive_words = positive_words or set()
        self.negative_words = negative_words or set()
        self.degree_words = degree_words or {}
        self.negative_words_list = negative_words_list or []
        
        self._load_default_words()
    
    def _load_default_words(self):
        default_positive = {
            '好', '棒', '优秀', '精彩', '厉害', '完美', '不错', '喜欢',
            '爱', '支持', '加油', '感谢', '太棒了', '精彩', '好看', '好听',
            '开心', '快乐', '幸福', '满足', '满意', '惊艳', '震撼', '感动',
            '温暖', '治愈', '励志', '正能量', '热血', '燃', '甜', '可爱',
            '美丽', '漂亮', '帅气', '酷', '萌', '温柔', '善良', '真诚',
            '努力', '认真', '用心', '专业', '厉害', '强', '牛', '666',
            '学到了', '干货', '涨知识', '受益匪浅', '感谢分享', '辛苦了',
            '期待', '支持', '点赞', '投币', '收藏', '三连', '关注',
            '精彩', '好看', '有意思', '有趣', '好玩', '刺激', '过瘾',
            '感动', '哭了', '泪目', '破防', '暖心', '治愈', '温馨'
        }
        
        default_negative = {
            '差', '烂', '糟糕', '垃圾', '恶心', '讨厌', '厌恶', '失望',
            '生气', '愤怒', '无语', '尴尬', '无聊', '枯燥', '乏味', '无趣',
            '难看', '难听', '难吃', '难闻', '难看', '丑', '笨', '蠢',
            '傻', '呆', '懒', '坏', '恶', '凶', '狠', '毒',
            '失望', '绝望', '崩溃', '难受', '痛苦', '悲伤', '难过', '伤心',
            '郁闷', '烦躁', '焦虑', '紧张', '害怕', '恐惧', '担心', '忧虑',
            '无聊', '没意思', '浪费时间', '看不懂', '不明白', '混乱',
            '拖沓', '慢', '啰嗦', '复杂', '困难', '麻烦', '烦人',
            '假', '虚伪', '做作', '刻意', '尴尬', '生硬', '违和',
            '差', '不好', '不行', '差劲', '低劣', '劣质', '次品'
        }
        
        default_degree = {
            '非常': 2.0, '极其': 2.5, '特别': 1.8, '相当': 1.5,
            '很': 1.5, '太': 1.8, '真': 1.5, '好': 1.3,
            '超级': 2.0, '超': 1.8, '巨': 2.0, '爆': 2.0,
            '有点': 0.8, '稍微': 0.7, '略微': 0.7, '比较': 1.2,
            '更加': 1.5, '越发': 1.3, '越来越': 1.5
        }
        
        default_negation = [
            '不', '没', '无', '未', '否', '非', '别', '莫',
            '没有', '不是', '不会', '不能', '不好', '不用',
            '不必', '不要', '无需', '无须', '并非', '绝非'
        ]
        
        if not self.positive_words:
            self.positive_words = default_positive
        if not self.negative_words:
            self.negative_words = default_negative
        if not self.degree_words:
            self.degree_words = default_degree
        if not self.negative_words_list:
            self.negative_words_list = default_negation
    
    def analyze_sentiment_score(self, words: List[str]) -> float:
        if not words:
            return 0.0
        
        score = 0.0
        current_degree = 1.0
        negation = False
        
        for i, word in enumerate(words):
            if word in self.negative_words_list:
                negation = not negation
                continue
            
            if word in self.degree_words:
                current_degree = self.degree_words[word]
                continue
            
            word_score = 0.0
            if word in self.positive_words:
                word_score = 1.0
            elif word in self.negative_words:
                word_score = -1.0
            
            if word_score != 0:
                if negation:
                    word_score = -word_score
                word_score *= current_degree
                score += word_score
                
                current_degree = 1.0
                negation = False
        
        return score
    
    def predict(self, text: str) -> str:
        if not text or not text.strip():
            return 'neutral'
        
        try:
            import jieba
            words = jieba.lcut(text.strip())
        except ImportError:
            words = list(text.strip())
        
        return self.predict_with_words(words)
    
    def predict_with_words(self, words: List[str]) -> str:
        score = self.analyze_sentiment_score(words)
        
        if score > 0.1:
            return 'positive'
        elif score < -0.1:
            return 'negative'
        else:
            return 'neutral'
    
    def predict_proba(self, text: str) -> Dict[str, float]:
        if not text or not text.strip():
            return {'positive': 0.33, 'neutral': 0.34, 'negative': 0.33}
        
        try:
            import jieba
            words = jieba.lcut(text.strip())
        except ImportError:
            words = list(text.strip())
        
        score = self.analyze_sentiment_score(words)
        
        if score > 0:
            pos_prob = min(0.5 + score * 0.25, 0.95)
            neg_prob = 0.025
            neu_prob = 1.0 - pos_prob - neg_prob
        elif score < 0:
            neg_prob = min(0.5 + abs(score) * 0.25, 0.95)
            pos_prob = 0.025
            neu_prob = 1.0 - pos_prob - neg_prob
        else:
            pos_prob = 0.25
            neg_prob = 0.25
            neu_prob = 0.50
        
        return {'positive': pos_prob, 'neutral': neu_prob, 'negative': neg_prob}


class SentimentAnalyzer:
    def __init__(self, model_type: str = 'naive_bayes'):
        self.model_type = model_type
        self.model = None
        self.vectorizer = None
        self.is_trained = False
        
        self._initialize_model()
    
    def _initialize_model(self):
        if not SKLEARN_AVAILABLE:
            print("scikit-learn 未安装，使用情感词典法作为备用")
            self.dict_analyzer = DictionarySentimentAnalyzer()
            return
        
        if self.model_type == 'naive_bayes':
            self.model = MultinomialNB(alpha=1.0)
        elif self.model_type == 'svm':
            self.model = SVC(kernel='linear', probability=True, random_state=42)
        else:
            self.model = MultinomialNB(alpha=1.0)
        
        try:
            import jieba
            self.jieba_available = True
        except ImportError:
            self.jieba_available = False
        
        self.vectorizer = TfidfVectorizer(
            tokenizer=self._tokenize,
            max_features=5000,
            min_df=2,
            max_df=0.8
        )
    
    def _tokenize(self, text: str) -> List[str]:
        if self.jieba_available:
            import jieba
            return [w for w in jieba.lcut(text) if len(w.strip()) > 1]
        else:
            return [text[i:i+2] for i in range(len(text)-1)]
    
    def train(self, texts: List[str], labels: List[str], test_size: float = 0.2):
        if not SKLEARN_AVAILABLE:
            print("scikit-learn 未安装，无法训练模型")
            return False
        
        if len(texts) != len(labels):
            print("文本数量与标签数量不匹配")
            return False
        
        label_map = {'positive': 0, 'neutral': 1, 'negative': 2}
        y = [label_map.get(l, 1) for l in labels]
        
        X_train, X_test, y_train, y_test = train_test_split(
            texts, y, test_size=test_size, random_state=42, stratify=y
        )
        
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        self.model.fit(X_train_vec, y_train)
        
        y_pred = self.model.predict(X_test_vec)
        
        target_names = ['positive', 'neutral', 'negative']
        print(classification_report(y_test, y_pred, target_names=target_names))
        
        self.is_trained = True
        return True
    
    def predict(self, text: str) -> str:
        if not SKLEARN_AVAILABLE or not self.is_trained:
            if not hasattr(self, 'dict_analyzer'):
                self.dict_analyzer = DictionarySentimentAnalyzer()
            return self.dict_analyzer.predict(text)
        
        if not text or not text.strip():
            return 'neutral'
        
        X_vec = self.vectorizer.transform([text])
        pred = self.model.predict(X_vec)[0]
        
        label_map = {0: 'positive', 1: 'neutral', 2: 'negative'}
        return label_map.get(pred, 'neutral')
    
    def predict_proba(self, text: str) -> Dict[str, float]:
        if not SKLEARN_AVAILABLE or not self.is_trained:
            if not hasattr(self, 'dict_analyzer'):
                self.dict_analyzer = DictionarySentimentAnalyzer()
            return self.dict_analyzer.predict_proba(text)
        
        if not text or not text.strip():
            return {'positive': 0.33, 'neutral': 0.34, 'negative': 0.33}
        
        X_vec = self.vectorizer.transform([text])
        
        if hasattr(self.model, 'predict_proba'):
            proba = self.model.predict_proba(X_vec)[0]
            return {
                'positive': float(proba[0]),
                'neutral': float(proba[1]),
                'negative': float(proba[2])
            }
        else:
            pred = self.model.predict(X_vec)[0]
            result = {'positive': 0.0, 'neutral': 0.0, 'negative': 0.0}
            label_map = {0: 'positive', 1: 'neutral', 2: 'negative'}
            result[label_map[pred]] = 1.0
            return result


try:
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_squared_error, r2_score
    PREDICTION_AVAILABLE = True
except ImportError:
    PREDICTION_AVAILABLE = False


class SentimentTrendPredictor:
    def __init__(self, window_size: int = 5):
        self.window_size = window_size
        self.model = LinearRegression()
        self.scaler = StandardScaler()
        self.is_fitted = False
        
        self.history_data = []
        self.time_points = []
        self.sentiment_values = []
    
    def add_history_data(
        self,
        time_points: List[float],
        sentiment_values: List[float]
    ):
        if len(time_points) != len(sentiment_values):
            raise ValueError("时间点数量与情感值数量不匹配")
        
        sorted_pairs = sorted(zip(time_points, sentiment_values), key=lambda x: x[0])
        self.time_points = [p[0] for p in sorted_pairs]
        self.sentiment_values = [p[1] for p in sorted_pairs]
        
        self.history_data = list(zip(self.time_points, self.sentiment_values))
    
    def add_history_from_df(
        self,
        df,
        time_col: str = 'time_seconds',
        sentiment_col: str = 'sentiment'
    ):
        if df.empty:
            return
        
        time_bins = 30
        max_time = df[time_col].max()
        
        if max_time <= 0:
            return
        
        bin_size = max(max_time / time_bins, 60)
        
        def sentiment_to_value(sent):
            if sent == 'positive':
                return 1.0
            elif sent == 'negative':
                return -1.0
            else:
                return 0.0
        
        df_copy = df.copy()
        df_copy['sentiment_value'] = df_copy[sentiment_col].apply(sentiment_to_value)
        df_copy['time_bin'] = (df_copy[time_col] // bin_size) * bin_size
        
        time_stats = df_copy.groupby('time_bin').agg({
            'sentiment_value': 'mean'
        }).reset_index()
        
        self.add_history_data(
            time_points=time_stats['time_bin'].tolist(),
            sentiment_values=time_stats['sentiment_value'].tolist()
        )
    
    def _prepare_features(self, time_points: List[float]) -> List[List[float]]:
        features = []
        for t in time_points:
            feat = [
                t,
                t ** 2,
                t ** 0.5,
                np.sin(t / 60),
                np.cos(t / 60),
            ]
            features.append(feat)
        return features
    
    def fit(self):
        if len(self.time_points) < 3:
            raise ValueError("历史数据点不足，至少需要3个时间点")
        
        X = self._prepare_features(self.time_points)
        y = self.sentiment_values
        
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        
        self.is_fitted = True
        
        y_pred = self.model.predict(X_scaled)
        mse = mean_squared_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        
        return {
            'mse': mse,
            'rmse': np.sqrt(mse),
            'r2': r2,
            'sample_count': len(self.time_points)
        }
    
    def predict(self, future_time_points: List[float]) -> Dict:
        if not self.is_fitted:
            if len(self.time_points) >= 3:
                self.fit()
            else:
                raise ValueError("模型未训练，请先调用 fit() 方法或提供足够的历史数据")
        
        X_future = self._prepare_features(future_time_points)
        X_future_scaled = self.scaler.transform(X_future)
        
        predictions = self.model.predict(X_future_scaled)
        
        predictions = np.clip(predictions, -1.0, 1.0)
        
        avg_prediction = float(np.mean(predictions))
        trend_direction = 'upward' if avg_prediction > 0.05 else (
            'downward' if avg_prediction < -0.05 else 'stable'
        )
        
        last_value = self.sentiment_values[-1] if self.sentiment_values else 0
        trend_change = avg_prediction - last_value
        
        return {
            'predictions': [
                {'time': t, 'predicted_value': float(p)}
                for t, p in zip(future_time_points, predictions)
            ],
            'average_prediction': avg_prediction,
            'trend_direction': trend_direction,
            'trend_change': trend_change,
            'sentiment_summary': {
                'predicted_positive_ratio': float(np.mean(predictions > 0.1)),
                'predicted_neutral_ratio': float(np.mean((predictions >= -0.1) & (predictions <= 0.1))),
                'predicted_negative_ratio': float(np.mean(predictions < -0.1)),
            },
            'confidence': {
                'sample_count': len(self.time_points),
                'is_reliable': len(self.time_points) >= 10
            }
        }
    
    def predict_next_bins(self, num_bins: int = 5, bin_size: float = 60.0) -> Dict:
        if not self.time_points:
            raise ValueError("没有历史数据")
        
        last_time = max(self.time_points)
        future_times = [last_time + (i + 1) * bin_size for i in range(num_bins)]
        
        return self.predict(future_times)
    
    def get_trend_analysis(self) -> Dict:
        if len(self.time_points) < 5:
            return {
                'has_enough_data': False,
                'message': '历史数据不足，无法进行可靠的趋势分析'
            }
        
        X = np.array(self.time_points).reshape(-1, 1)
        y = np.array(self.sentiment_values)
        
        simple_model = LinearRegression()
        simple_model.fit(X, y)
        
        slope = simple_model.coef_[0]
        
        if len(self.time_points) >= 5:
            first_half = self.sentiment_values[:len(self.sentiment_values) // 2]
            second_half = self.sentiment_values[len(self.sentiment_values) // 2:]
            
            avg_first = np.mean(first_half)
            avg_second = np.mean(second_half)
            change = avg_second - avg_first
        else:
            avg_first = avg_second = 0
            change = 0
        
        recent = self.sentiment_values[-min(5, len(self.sentiment_values)):]
        recent_avg = np.mean(recent)
        
        if slope > 0.001:
            overall_trend = 'upward'
        elif slope < -0.001:
            overall_trend = 'downward'
        else:
            overall_trend = 'stable'
        
        if change > 0.1:
            recent_trend = 'improving'
        elif change < -0.1:
            recent_trend = 'worsening'
        else:
            recent_trend = 'stable'
        
        return {
            'has_enough_data': True,
            'overall_trend': overall_trend,
            'recent_trend': recent_trend,
            'slope': float(slope),
            'average_first_half': float(avg_first),
            'average_second_half': float(avg_second),
            'change_between_halves': float(change),
            'recent_average': float(recent_avg),
            'total_average': float(np.mean(self.sentiment_values)),
            'trend_description': self._generate_trend_description(
                overall_trend, recent_trend, recent_avg
            )
        }
    
    def _generate_trend_description(
        self,
        overall_trend: str,
        recent_trend: str,
        recent_avg: float
    ) -> str:
        descriptions = []
        
        if recent_avg > 0.3:
            descriptions.append("观众情绪整体积极")
        elif recent_avg > 0.1:
            descriptions.append("观众情绪偏向积极")
        elif recent_avg < -0.3:
            descriptions.append("观众情绪整体消极")
        elif recent_avg < -0.1:
            descriptions.append("观众情绪偏向消极")
        else:
            descriptions.append("观众情绪保持中性")
        
        if overall_trend == 'upward':
            descriptions.append("整体情感趋势呈上升态势")
        elif overall_trend == 'downward':
            descriptions.append("整体情感趋势呈下降态势")
        else:
            descriptions.append("整体情感趋势保持稳定")
        
        if recent_trend == 'improving':
            descriptions.append("近期情感有改善迹象")
        elif recent_trend == 'worsening':
            descriptions.append("近期情感有所下滑")
        
        return "，".join(descriptions)
    
    def get_full_analysis(self, predict_bins: int = 5) -> Dict:
        trend_analysis = self.get_trend_analysis()
        
        if self.is_fitted or len(self.time_points) >= 3:
            try:
                if not self.is_fitted and len(self.time_points) >= 3:
                    self.fit()
                
                if self.is_fitted:
                    prediction = self.predict_next_bins(num_bins=predict_bins)
                else:
                    prediction = None
            except:
                prediction = None
        else:
            prediction = None
        
        return {
            'trend_analysis': trend_analysis,
            'prediction': prediction,
            'historical_data': {
                'time_points': self.time_points,
                'sentiment_values': self.sentiment_values,
                'count': len(self.time_points)
            }
        }
