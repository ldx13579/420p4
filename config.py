import os


class Config:
    def __init__(self):
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        
        self.resources_dir = os.path.join(self.base_dir, 'resources')
        self.stopwords_path = os.path.join(self.resources_dir, 'stopwords.txt')
        self.sentiment_dict_path = os.path.join(self.resources_dir, 'sentiment_dict')
        self.custom_dict_path = os.path.join(self.resources_dir, 'custom_dict.txt')
        
        self.font_path = self._get_font_path()
        
        self.bilibili_api = {
            'video_info': 'https://api.bilibili.com/x/web-interface/view',
            'danmaku': 'https://comment.bilibili.com/{cid}.xml',
        }
        
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Referer': 'https://www.bilibili.com',
        }
    
    def _get_font_path(self) -> str:
        possible_fonts = [
            'C:/Windows/Fonts/msyh.ttc',
            'C:/Windows/Fonts/simhei.ttf',
            'C:/Windows/Fonts/simsun.ttc',
            '/System/Library/Fonts/PingFang.ttc',
            '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf',
        ]
        
        for font_path in possible_fonts:
            if os.path.exists(font_path):
                return font_path
        
        return None
    
    def ensure_directories(self):
        os.makedirs(self.resources_dir, exist_ok=True)
        os.makedirs(self.sentiment_dict_path, exist_ok=True)
