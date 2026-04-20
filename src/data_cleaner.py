import re
import os
from typing import List, Dict, Set


class DataCleaner:
    def __init__(self, stopwords_path: str = None):
        self.stopwords_path = stopwords_path
        self.stopwords: Set[str] = set()
        self._load_stopwords()
        
        self.meaningless_patterns = [
            r'^[哈呵啊哦嗯哈哈哈哈哈哈哈]+$',
            r'^[?!？！]+$',
            r'^[.。]+$',
            r'^[a-zA-Z]+$',
            r'^[0-9]+$',
            r'^[，、；：""''（）【】]+$',
        ]
    
    def _load_stopwords(self):
        if self.stopwords_path and os.path.exists(self.stopwords_path):
            try:
                with open(self.stopwords_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        word = line.strip()
                        if word:
                            self.stopwords.add(word)
            except Exception as e:
                print(f"加载停用词表失败: {e}")
    
    def full_to_half(self, text: str) -> str:
        result = []
        for char in text:
            code = ord(char)
            if code == 12288:
                code = 32
            elif 65281 <= code <= 65374:
                code -= 65248
            result.append(chr(code))
        return ''.join(result)
    
    def remove_special_chars(self, text: str) -> str:
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def remove_emoji(self, text: str) -> str:
        emoji_pattern = re.compile(
            "["
            u"\U0001F600-\U0001F64F"
            u"\U0001F300-\U0001F5FF"
            u"\U0001F680-\U0001F6FF"
            u"\U0001F1E0-\U0001F1FF"
            u"\U00002702-\U000027B0"
            u"\U000024C2-\U0001F251"
            "]+",
            flags=re.UNICODE,
        )
        return emoji_pattern.sub(r'', text)
    
    def is_meaningless(self, text: str) -> bool:
        if not text or len(text.strip()) == 0:
            return True
        
        text_stripped = text.strip()
        
        for pattern in self.meaningless_patterns:
            if re.match(pattern, text_stripped, re.IGNORECASE):
                return True
        
        if len(text_stripped) < 2:
            return True
        
        if all(c == text_stripped[0] for c in text_stripped):
            return True
        
        return False
    
    def clean_text(self, text: str) -> str:
        if not text:
            return ''
        
        text = self.full_to_half(text)
        text = self.remove_emoji(text)
        text = self.remove_special_chars(text)
        
        return text
    
    def clean_danmaku_list(self, danmaku_list: List[Dict]) -> List[Dict]:
        if not danmaku_list:
            return []
        
        cleaned_list = []
        seen_texts = set()
        
        for danmaku in danmaku_list:
            text = danmaku.get('text', '')
            if not text:
                continue
            
            cleaned_text = self.clean_text(text)
            
            if cleaned_text in seen_texts:
                continue
            
            if self.is_meaningless(cleaned_text):
                continue
            
            seen_texts.add(cleaned_text)
            
            cleaned_danmaku = danmaku.copy()
            cleaned_danmaku['cleaned_text'] = cleaned_text
            cleaned_list.append(cleaned_danmaku)
        
        return cleaned_list
    
    def filter_by_stopwords(self, words: List[str]) -> List[str]:
        return [word for word in words if word not in self.stopwords]
