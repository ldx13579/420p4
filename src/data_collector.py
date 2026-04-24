import re
import time
import random
import requests
import xml.etree.ElementTree as ET
from typing import List, Dict, Optional, Tuple
from datetime import datetime
from urllib.parse import urlparse, parse_qs


USER_AGENTS = [
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Safari/605.1.15',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/118.0.0.0 Safari/537.36 Edg/118.0.0.0',
    'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36',
]


class DanmakuCollectorError(Exception):
    pass


class NetworkError(DanmakuCollectorError):
    pass


class ParseError(DanmakuCollectorError):
    pass


class AntiSpiderError(DanmakuCollectorError):
    pass


class BaseDanmakuCollector:
    def __init__(
        self,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        request_delay: Tuple[float, float] = (0.5, 1.5),
        proxies: Optional[Dict[str, str]] = None,
        cookies: Optional[str] = None,
    ):
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.request_delay = request_delay
        self.proxies = proxies
        self.cookies = cookies
        
        self.session = requests.Session()
        self._update_headers()
        
        if proxies:
            self.session.proxies.update(proxies)
    
    def _update_headers(self):
        user_agent = random.choice(USER_AGENTS)
        self.headers = {
            'User-Agent': user_agent,
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
        }
        if self.cookies:
            self.headers['Cookie'] = self.cookies
        self.session.headers.update(self.headers)
    
    def _random_delay(self):
        delay = random.uniform(*self.request_delay)
        time.sleep(delay)
    
    def _rotate_ua(self):
        user_agent = random.choice(USER_AGENTS)
        self.session.headers['User-Agent'] = user_agent
    
    def _request_with_retry(
        self,
        method: str,
        url: str,
        timeout: float = 15.0,
        **kwargs
    ) -> requests.Response:
        last_exception = None
        
        for attempt in range(self.max_retries):
            try:
                self._rotate_ua()
                self._random_delay()
                
                response = self.session.request(
                    method,
                    url,
                    timeout=timeout,
                    **kwargs
                )
                
                if response.status_code == 412:
                    raise AntiSpiderError(f"被反爬拦截 (412)，建议添加cookie或使用代理")
                elif response.status_code == 403:
                    raise AntiSpiderError(f"访问被禁止 (403)，可能需要登录cookie")
                elif response.status_code == 404:
                    raise NetworkError(f"资源不存在 (404): {url}")
                elif response.status_code >= 400:
                    raise NetworkError(f"HTTP错误: {response.status_code}")
                
                return response
                
            except requests.exceptions.Timeout as e:
                last_exception = NetworkError(f"请求超时 (尝试 {attempt + 1}/{self.max_retries})")
            except requests.exceptions.ConnectionError as e:
                last_exception = NetworkError(f"连接错误: {str(e)[:50]} (尝试 {attempt + 1}/{self.max_retries})")
            except requests.exceptions.RequestException as e:
                last_exception = NetworkError(f"请求异常: {str(e)[:50]} (尝试 {attempt + 1}/{self.max_retries})")
            
            if attempt < self.max_retries - 1:
                delay = self.retry_delay * (2 ** attempt)
                time.sleep(delay)
        
        raise last_exception or NetworkError("请求失败")
    
    def get(self, url: str, timeout: float = 15.0, **kwargs) -> requests.Response:
        return self._request_with_retry('GET', url, timeout, **kwargs)
    
    def post(self, url: str, timeout: float = 15.0, **kwargs) -> requests.Response:
        return self._request_with_retry('POST', url, timeout, **kwargs)


class BilibiliDanmakuCollector(BaseDanmakuCollector):
    def __init__(
        self,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        request_delay: Tuple[float, float] = (0.5, 1.5),
        proxies: Optional[Dict[str, str]] = None,
        cookies: Optional[str] = None,
        get_history_danmaku: bool = True,
    ):
        super().__init__(max_retries, retry_delay, request_delay, proxies, cookies)
        self.get_history_danmaku = get_history_danmaku
        self.session.headers.update({
            'Referer': 'https://www.bilibili.com',
            'Origin': 'https://www.bilibili.com',
        })
    
    def extract_bvid(self, input_str: str) -> Optional[str]:
        bv_pattern = r'(BV[a-zA-Z0-9]+)'
        match = re.search(bv_pattern, input_str)
        if match:
            return match.group(1)
        return None
    
    def extract_aid(self, input_str: str) -> Optional[int]:
        aid_pattern = r'av(\d+)'
        match = re.search(aid_pattern, input_str, re.IGNORECASE)
        if match:
            return int(match.group(1))
        return None
    
    def get_video_info(self, bvid: str) -> Optional[Dict]:
        url = f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}"
        try:
            response = self.get(url, timeout=10)
            data = response.json()
            if data.get('code') == 0:
                return data.get('data', {})
            elif data.get('code') == -403:
                raise AntiSpiderError(f"视频信息获取被限制，code={data.get('code')}，建议添加登录cookie")
            else:
                raise NetworkError(f"获取视频信息失败: {data.get('message', '未知错误')}")
        except DanmakuCollectorError:
            raise
        except Exception as e:
            raise ParseError(f"解析视频信息失败: {str(e)[:50]}")
    
    def get_cid(self, bvid: str) -> Optional[int]:
        video_info = self.get_video_info(bvid)
        if video_info:
            return video_info.get('cid')
        return None
    
    def get_all_cids(self, bvid: str) -> List[Dict]:
        video_info = self.get_video_info(bvid)
        cids = []
        
        if video_info:
            pages = video_info.get('pages', [])
            for page in pages:
                cids.append({
                    'cid': page.get('cid'),
                    'page': page.get('page'),
                    'part': page.get('part', ''),
                })
        
        return cids
    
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
                        
                        send_datetime = datetime.fromtimestamp(send_time).strftime('%Y-%m-%d %H:%M:%S')
                        
                        danmaku = {
                            'text': d.text or '',
                            'send_time': time_str,
                            'video_seconds': video_time,
                            'send_timestamp': send_time,
                            'send_datetime': send_datetime,
                            'user_id': user_id,
                            'source': 'bilibili',
                        }
                        danmaku_list.append(danmaku)
        except Exception as e:
            raise ParseError(f"解析弹幕XML失败: {str(e)[:50]}")
        
        return danmaku_list
    
    def get_danmaku_by_cid(self, cid: int) -> List[Dict]:
        url = f"https://comment.bilibili.com/{cid}.xml"
        try:
            response = self.get(url, timeout=15)
            response.encoding = 'utf-8'
            return self.parse_danmaku_xml(response.content)
        except DanmakuCollectorError:
            raise
        except Exception as e:
            raise NetworkError(f"获取默认弹幕失败: {str(e)[:50]}")
    
    def get_history_dates(self, cid: int) -> List[str]:
        if not self.cookies:
            return []
        
        url = f"https://api.bilibili.com/x/v2/dm/history/index?type=1&oid={cid}"
        try:
            response = self.get(url, timeout=10)
            data = response.json()
            
            if data.get('code') == 0:
                return data.get('data', []) or []
            elif data.get('code') == -101:
                return []
        except Exception:
            pass
        
        return []
    
    def get_history_danmaku_by_date(self, cid: int, date: str) -> List[Dict]:
        url = f"https://api.bilibili.com/x/v2/dm/history?type=1&oid={cid}&date={date}"
        try:
            response = self.get(url, timeout=15)
            response.encoding = 'utf-8'
            return self.parse_danmaku_xml(response.content)
        except Exception:
            return []
    
    def get_danmaku_by_bvid(self, bvid: str) -> List[Dict]:
        cids = self.get_all_cids(bvid)
        
        if not cids:
            cid = self.get_cid(bvid)
            if cid:
                cids = [{'cid': cid, 'page': 1, 'part': '默认'}]
        
        all_danmaku = []
        seen_texts = set()
        
        for cid_info in cids:
            cid = cid_info['cid']
            part = cid_info.get('part', '')
            
            try:
                default_danmaku = self.get_danmaku_by_cid(cid)
                
                for danmaku in default_danmaku:
                    text_key = (danmaku['text'], danmaku['video_seconds'], danmaku.get('user_id', ''))
                    if text_key not in seen_texts:
                        seen_texts.add(text_key)
                        danmaku['part'] = part
                        all_danmaku.append(danmaku)
                
                if self.get_history_danmaku and self.cookies:
                    history_dates = self.get_history_dates(cid)
                    
                    for date in history_dates[:7]:
                        try:
                            history_danmaku = self.get_history_danmaku_by_date(cid, date)
                            
                            for danmaku in history_danmaku:
                                text_key = (danmaku['text'], danmaku['video_seconds'], danmaku.get('user_id', ''))
                                if text_key not in seen_texts:
                                    seen_texts.add(text_key)
                                    danmaku['part'] = part
                                    danmaku['history_date'] = date
                                    all_danmaku.append(danmaku)
                        except Exception:
                            continue
                            
            except DanmakuCollectorError:
                continue
        
        all_danmaku.sort(key=lambda x: x['video_seconds'])
        
        return all_danmaku
    
    def get_danmaku(self, video_input: str) -> List[Dict]:
        bvid = self.extract_bvid(video_input)
        if not bvid:
            aid = self.extract_aid(video_input)
            if aid:
                bvid = self._aid_to_bvid(aid)
        
        if not bvid:
            raise ParseError("无法识别有效的BV号，请检查输入格式")
        
        return self.get_danmaku_by_bvid(bvid)
    
    def _aid_to_bvid(self, aid: int) -> Optional[str]:
        url = f"https://api.bilibili.com/x/web-interface/view?aid={aid}"
        try:
            response = self.get(url, timeout=10)
            data = response.json()
            if data.get('code') == 0:
                return data.get('data', {}).get('bvid')
        except Exception:
            pass
        return None


class DouyinDanmakuCollector(BaseDanmakuCollector):
    def __init__(
        self,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        request_delay: Tuple[float, float] = (0.8, 2.0),
        proxies: Optional[Dict[str, str]] = None,
        cookies: Optional[str] = None,
    ):
        super().__init__(max_retries, retry_delay, request_delay, proxies, cookies)
        self.session.headers.update({
            'Referer': 'https://www.douyin.com',
            'Origin': 'https://www.douyin.com',
        })
    
    def extract_video_id(self, url: str) -> Optional[str]:
        patterns = [
            r'video/(\d+)',
            r'note/(\d+)',
            r'video_id=(\d+)',
        ]
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        return None
    
    def extract_share_url(self, text: str) -> Optional[str]:
        short_url_pattern = r'(https?://[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(/[^\s<>\"]*)?)'
        match = re.search(short_url_pattern, text)
        if match:
            return match.group(1)
        return None
    
    def resolve_short_url(self, short_url: str) -> Optional[str]:
        try:
            response = self.session.get(
                short_url,
                allow_redirects=True,
                timeout=15
            )
            return response.url
        except Exception:
            return None
    
    def get_video_info_from_page(self, url: str) -> Optional[Dict]:
        try:
            final_url = url
            if 'v.douyin.com' in url or 'iesdouyin.com' in url:
                final_url = self.resolve_short_url(url)
                if not final_url:
                    return None
            
            video_id = self.extract_video_id(final_url)
            if video_id:
                return {
                    'video_id': video_id,
                    'url': final_url,
                }
        except Exception:
            pass
        
        return None
    
    def get_danmaku(self, video_input: str) -> List[Dict]:
        video_info = self.get_video_info_from_page(video_input)
        
        if not video_info:
            video_id = self.extract_video_id(video_input)
            if not video_id:
                raise ParseError("无法识别有效的抖音视频ID，请检查输入")
            video_info = {'video_id': video_id}
        
        video_id = video_info['video_id']
        
        danmaku_list = []
        
        try:
            danmaku_list = self._get_danmaku_from_web(video_id)
        except Exception as e:
            pass
        
        if not danmaku_list:
            danmaku_list = self._get_danmaku_from_api(video_id)
        
        return danmaku_list
    
    def _get_danmaku_from_web(self, video_id: str) -> List[Dict]:
        url = f"https://www.douyin.com/video/{video_id}"
        try:
            response = self.get(url, timeout=20)
            response.encoding = 'utf-8'
            
            danmaku_patterns = [
                r'"content"\s*:\s*"([^"]+)"',
                r'"text"\s*:\s*"([^"]+)"',
            ]
            
            danmaku_list = []
            seen_texts = set()
            
            for pattern in danmaku_patterns:
                matches = re.findall(pattern, response.text)
                for i, match in enumerate(matches):
                    text = match.encode('utf-8').decode('unicode_escape', errors='ignore')
                    if text and text not in seen_texts:
                        seen_texts.add(text)
                        danmaku = {
                            'text': text,
                            'send_time': f"{i // 60:02d}:{i % 60:02d}",
                            'video_seconds': float(i),
                            'user_id': f'dy_user_{i}',
                            'source': 'douyin',
                        }
                        danmaku_list.append(danmaku)
            
            return danmaku_list
        except Exception:
            return []
    
    def _get_danmaku_from_api(self, video_id: str) -> List[Dict]:
        api_urls = [
            f"https://www.douyin.com/aweme/v1/web/comment/list/?aweme_id={video_id}&count=50",
            f"https://www.iesdouyin.com/web/api/v2/comment/list/?aweme_id={video_id}&count=50",
        ]
        
        danmaku_list = []
        
        for api_url in api_urls:
            try:
                response = self.get(api_url, timeout=15)
                data = response.json()
                
                comments = data.get('comments', []) or data.get('data', []) or []
                
                for i, comment in enumerate(comments):
                    text = comment.get('text', '') or comment.get('content', '')
                    if text:
                        create_time = comment.get('create_time', int(time.time()))
                        try:
                            send_datetime = datetime.fromtimestamp(create_time).strftime('%Y-%m-%d %H:%M:%S')
                        except:
                            send_datetime = ''
                        
                        danmaku = {
                            'text': text,
                            'send_time': f"{i // 60:02d}:{i % 60:02d}",
                            'video_seconds': float(i),
                            'send_timestamp': create_time,
                            'send_datetime': send_datetime,
                            'user_id': comment.get('user', {}).get('uid', f'dy_user_{i}'),
                            'source': 'douyin',
                            'is_comment': True,
                        }
                        danmaku_list.append(danmaku)
                
                if danmaku_list:
                    break
                    
            except Exception:
                continue
        
        return danmaku_list


def create_collector(
    platform: str = 'bilibili',
    max_retries: int = 3,
    proxies: Optional[Dict[str, str]] = None,
    cookies: Optional[str] = None,
    **kwargs
) -> BaseDanmakuCollector:
    if platform.lower() == 'bilibili':
        return BilibiliDanmakuCollector(
            max_retries=max_retries,
            proxies=proxies,
            cookies=cookies,
            **kwargs
        )
    elif platform.lower() == 'douyin':
        return DouyinDanmakuCollector(
            max_retries=max_retries,
            proxies=proxies,
            cookies=cookies,
            **kwargs
        )
    else:
        raise ValueError(f"不支持的平台: {platform}")


try:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading
    CONCURRENT_AVAILABLE = True
except ImportError:
    CONCURRENT_AVAILABLE = False


class MultiThreadDanmakuCollector:
    def __init__(
        self,
        max_workers: int = 4,
        max_retries: int = 3,
        proxies: Optional[Dict[str, str]] = None,
        cookies: Optional[str] = None,
        get_history_danmaku: bool = True,
    ):
        self.max_workers = max_workers
        self.max_retries = max_retries
        self.proxies = proxies
        self.cookies = cookies
        self.get_history_danmaku = get_history_danmaku
        
        self._lock = threading.Lock()
        self._results = {}
        self._errors = {}
    
    def _collect_single_video(
        self,
        video_input: str,
        platform: str = 'auto',
        task_id: str = None
    ) -> Dict:
        try:
            if platform == 'auto':
                if 'bilibili.com' in video_input or 'BV' in video_input.upper() or 'av' in video_input.lower():
                    platform = 'bilibili'
                elif 'douyin.com' in video_input or 'iesdouyin.com' in video_input:
                    platform = 'douyin'
                else:
                    platform = 'bilibili'
            
            if platform == 'bilibili':
                collector = BilibiliDanmakuCollector(
                    max_retries=self.max_retries,
                    proxies=self.proxies,
                    cookies=self.cookies,
                    get_history_danmaku=self.get_history_danmaku
                )
                danmaku_list = collector.get_danmaku(video_input)
            else:
                collector = DouyinDanmakuCollector(
                    max_retries=self.max_retries,
                    proxies=self.proxies,
                    cookies=self.cookies
                )
                danmaku_list = collector.get_danmaku(video_input)
            
            result = {
                'task_id': task_id or video_input,
                'video_input': video_input,
                'platform': platform,
                'danmaku_list': danmaku_list,
                'count': len(danmaku_list),
                'success': True,
                'error': None
            }
            
            with self._lock:
                self._results[task_id or video_input] = result
            
            return result
            
        except Exception as e:
            error_msg = str(e)[:200]
            result = {
                'task_id': task_id or video_input,
                'video_input': video_input,
                'platform': platform,
                'danmaku_list': [],
                'count': 0,
                'success': False,
                'error': error_msg
            }
            
            with self._lock:
                self._errors[task_id or video_input] = error_msg
                self._results[task_id or video_input] = result
            
            return result
    
    def collect(
        self,
        video_inputs: List[Tuple[str, str]] or List[str],
        progress_callback=None
    ) -> List[Dict]:
        if not CONCURRENT_AVAILABLE:
            results = []
            for i, item in enumerate(video_inputs):
                if isinstance(item, tuple):
                    video_input, platform = item
                    task_id = f"{i}_{video_input}"
                else:
                    video_input = item
                    platform = 'auto'
                    task_id = f"{i}_{video_input}"
                
                if progress_callback:
                    progress_callback(i + 1, len(video_inputs), task_id)
                
                result = self._collect_single_video(video_input, platform, task_id)
                results.append(result)
            
            return results
        
        tasks = []
        for i, item in enumerate(video_inputs):
            if isinstance(item, tuple):
                video_input, platform = item
                task_id = f"{i}_{video_input}"
            else:
                video_input = item
                platform = 'auto'
                task_id = f"{i}_{video_input}"
            
            tasks.append({
                'video_input': video_input,
                'platform': platform,
                'task_id': task_id
            })
        
        results = []
        completed = 0
        total = len(tasks)
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_task = {
                executor.submit(
                    self._collect_single_video,
                    t['video_input'],
                    t['platform'],
                    t['task_id']
                ): t for t in tasks
            }
            
            for future in as_completed(future_to_task):
                task = future_to_task[future]
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    result = {
                        'task_id': task['task_id'],
                        'video_input': task['video_input'],
                        'platform': task['platform'],
                        'danmaku_list': [],
                        'count': 0,
                        'success': False,
                        'error': str(e)[:200]
                    }
                    results.append(result)
                
                completed += 1
                if progress_callback:
                    progress_callback(completed, total, task['task_id'])
        
        return results
    
    def collect_bilibili_batch(
        self,
        bvids: List[str],
        progress_callback=None
    ) -> List[Dict]:
        video_inputs = [(bvid, 'bilibili') for bvid in bvids]
        return self.collect(video_inputs, progress_callback)
    
    def collect_douyin_batch(
        self,
        urls: List[str],
        progress_callback=None
    ) -> List[Dict]:
        video_inputs = [(url, 'douyin') for url in urls]
        return self.collect(video_inputs, progress_callback)
    
    def collect_mixed(
        self,
        video_list: List[Dict],
        progress_callback=None
    ) -> List[Dict]:
        video_inputs = []
        for item in video_list:
            video_input = item.get('video_input') or item.get('url') or item.get('bvid')
            platform = item.get('platform', 'auto')
            video_inputs.append((video_input, platform))
        
        return self.collect(video_inputs, progress_callback)
    
    def get_combined_danmaku(self, results: List[Dict]) -> List[Dict]:
        all_danmaku = []
        seen_texts = set()
        
        for result in results:
            if not result['success']:
                continue
            
            for danmaku in result['danmaku_list']:
                text_key = (
                    danmaku.get('text', ''),
                    danmaku.get('video_seconds', 0),
                    danmaku.get('user_id', '')
                )
                
                if text_key not in seen_texts:
                    seen_texts.add(text_key)
                    danmaku_copy = dict(danmaku)
                    danmaku_copy['source_video'] = result['video_input']
                    danmaku_copy['source_platform'] = result['platform']
                    all_danmaku.append(danmaku_copy)
        
        all_danmaku.sort(key=lambda x: x.get('video_seconds', 0))
        
        return all_danmaku
    
    def get_summary(self, results: List[Dict]) -> Dict:
        success_count = sum(1 for r in results if r['success'])
        fail_count = len(results) - success_count
        total_danmaku = sum(r['count'] for r in results)
        
        platform_stats = {}
        for r in results:
            platform = r['platform']
            if platform not in platform_stats:
                platform_stats[platform] = {'videos': 0, 'danmaku': 0, 'success': 0}
            platform_stats[platform]['videos'] += 1
            platform_stats[platform]['danmaku'] += r['count']
            if r['success']:
                platform_stats[platform]['success'] += 1
        
        return {
            'total_videos': len(results),
            'success_count': success_count,
            'fail_count': fail_count,
            'total_danmaku': total_danmaku,
            'platform_stats': platform_stats,
            'errors': {r['task_id']: r['error'] for r in results if not r['success']}
        }
