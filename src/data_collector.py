import re
import requests
import xml.etree.ElementTree as ET
from typing import List, Dict, Optional
from datetime import datetime


class BilibiliDanmakuCollector:
    def __init__(self):
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Referer': 'https://www.bilibili.com',
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)
    
    def extract_bvid(self, input_str: str) -> Optional[str]:
        bv_pattern = r'(BV[a-zA-Z0-9]+)'
        match = re.search(bv_pattern, input_str)
        if match:
            return match.group(1)
        return None
    
    def get_video_info(self, bvid: str) -> Optional[Dict]:
        url = f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}"
        try:
            response = self.session.get(url, timeout=10)
            data = response.json()
            if data.get('code') == 0:
                return data.get('data', {})
        except Exception as e:
            print(f"获取视频信息失败: {e}")
        return None
    
    def get_cid(self, bvid: str) -> Optional[int]:
        video_info = self.get_video_info(bvid)
        if video_info:
            return video_info.get('cid')
        return None
    
    def parse_danmaku_xml(self, xml_content: bytes) -> List[Dict]:
        danmaku_list = []
        try:
            root = ET.fromstring(xml_content)
            for d in root.findall('d'):
                p_attr = d.get('p', '')
                if p_attr:
                    attrs = p_attr.split(',')
                    if len(attrs) >= 7:
                        video_time = float(attrs[0])
                        send_time = int(attrs[4])
                        user_id = attrs[6]
                        
                        minutes = int(video_time // 60)
                        seconds = int(video_time % 60)
                        hours = minutes // 60
                        minutes = minutes % 60
                        
                        if hours > 0:
                            time_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
                        else:
                            time_str = f"{minutes:02d}:{seconds:02d}"
                        
                        danmaku = {
                            'text': d.text or '',
                            'send_time': time_str,
                            'video_seconds': video_time,
                            'send_timestamp': send_time,
                            'user_id': user_id,
                        }
                        danmaku_list.append(danmaku)
        except Exception as e:
            print(f"解析弹幕XML失败: {e}")
        
        return danmaku_list
    
    def get_danmaku_by_cid(self, cid: int) -> List[Dict]:
        url = f"https://comment.bilibili.com/{cid}.xml"
        try:
            response = self.session.get(url, timeout=15)
            response.encoding = 'utf-8'
            return self.parse_danmaku_xml(response.content)
        except Exception as e:
            print(f"获取弹幕失败: {e}")
        return []
    
    def get_danmaku_by_bvid(self, bvid: str) -> List[Dict]:
        cid = self.get_cid(bvid)
        if cid:
            return self.get_danmaku_by_cid(cid)
        return []
    
    def get_danmaku(self, video_input: str) -> List[Dict]:
        bvid = self.extract_bvid(video_input)
        if not bvid:
            print("无法识别有效的BV号")
            return []
        
        return self.get_danmaku_by_bvid(bvid)


class DouyinDanmakuCollector:
    def __init__(self):
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Referer': 'https://www.douyin.com',
        }
    
    def extract_video_id(self, url: str) -> Optional[str]:
        patterns = [
            r'video/(\d+)',
            r'video_id=(\d+)',
        ]
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        return None
    
    def get_danmaku(self, video_url: str) -> List[Dict]:
        print("抖音弹幕采集需要更复杂的API签名，建议使用B站视频")
        return []
