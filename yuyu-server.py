"""
YUYU AI 分析伺服器
支援 YouTube、TikTok、Instagram、Facebook 等 1000+ 平台
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import yt_dlp
import cv2
import base64
import os
import tempfile
import json
import time
import re
import requests

app = Flask(__name__)
CORS(app)


def download_video(url: str, output_dir: str):
    ydl_opts = {
        'format': 'best[ext=mp4][filesize<150M]/best[filesize<150M]/best',
        'outtmpl': os.path.join(output_dir, '%(id)s.%(ext)s'),
        'quiet': True,
        'no_warnings': True,
        'noplaylist': True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        path = ydl.prepare_filename(info)
        if not os.path.exists(path):
            base = os.path.splitext(path)[0]
            for ext in ['.mp4', '.webm', '.mkv', '.mov']:
                if os.path.exists(base + ext):
                    path = base + ext
                    break
        return path, info.get('title', '影片'), info.get('duration', 0)


def extract_frames(video_path: str, interval: int = 3):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError('無法開啟影片檔案')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / fps
    frames = []
    t = 0.0
    while t < duration:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (640, 360))
        _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        b64 = base64.b64encode(buf).decode('utf-8')
        frames.append({'time': round(t, 1), 'raw': b64})
        t += interval
    cap.release()
    return frames, round(duration, 1)


def call_gemini(api_key: str, parts: list, retries: int = 2):
    url = (
        'https://generativelanguage.googleapis.com/v1beta'
        f'/models/gemini-1.5-flash:generateContent?key={api_key}'
    )
    body = {
        'contents': [{'parts': parts}],
        'generationConfig': {'temperature': 0.35, 'maxOutputTokens': 4096},
    }
    for attempt in range(retries + 1):
        try:
            r = requests.post(url, json=body, timeout=60)
            data = r.json()
            if 'error' in data:
                raise RuntimeError(data['error']['message'])
            return data['candidates'][0]['content']['parts'][0]['text']
        except Exception as e:
            if attempt == retries:
                raise
            time.sleep(2)


def parse_json(raw: str):
    cleaned = re.sub(r'```json\s*', '', raw)
    cleaned = re.sub(r'```\s*', '', cleaned).strip()
    return json.loads(cleaned)


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'version': '1.0'})


@app.route('/analyze-url', methods=['POST'])
def analyze_url():
    data = request.get_json(force=True)
    url = (data.get('url') or '').strip()
    api_key = (data.get('api_key') or '').strip()

    if not url:
        return jsonify({'error': '請提供影片連結'}), 400
    if not api_key:
        return jsonify({'error': '請設定 Gemini API Key'}), 400

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            video_path, title, _ = download_video(url, tmpdir)
        except Exception as e:
            return jsonify({'error': f'下載失敗：{e}'}), 500

        try:
            frames, duration = extract_frames(video_path, interval=3)
        except Exception as e:
            return jsonify({'error': f'影格提取失敗：{e}'}), 500

        if not frames:
            return jsonify({'error': '無法從影片提取影格'}), 500

        ratios = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
        key_indices = list({min(int(r * len(frames)), len(frames) - 1) for r in ratios})
        key_frames = [frames[i] for i in sorted(key_indices)]

        overall_prompt = '''你是世界頂級短影音運營師，精通 TikTok、IG Reels、YouTube Shorts 爆款規律。
以下是一支短影音的關鍵幀截圖（含時間點）。
請以繁體中文，嚴格 JSON 格式回應，不要任何其他文字：
{
  "hook_score":0-10,"pacing_score":0-10,"visual_quality":0-10,
  "content_value":0-10,"platform_fit":0-10,"viral_potential":0-10,
  "completion_rate":"估計完播率如'60-75%'",
  "hook_type":"好奇心型/利益型/驚喜型/衝突型/情感型",
  "structure":"問題解答/前後對比/清單型/反轉型/故事型",
  "summary":"整體評價100字內",
  "success":["成功點1，50字內","成功點2","成功點3","成功點4","成功點5"],
  "weak":[{"t":"xx秒","issue":"問題描述","impact":"對觀看的影響","sev":"高/中/低"}],
  "optimize":["具體優化建議1","建議2","建議3","建議4","建議5"],
  "rep":{
    "hook_formula":"這支影片的開場公式描述",
    "structure_template":"內容結構模板",
    "visual_style":"視覺風格重點",
    "pacing":"剪輯節奏規律",
    "copy":["必複製元素1","元素2","元素3","元素4"],
    "avoid":["下次要避免的1","避免2","避免3"]
  }
}'''

        overall_parts = [{'text': overall_prompt}]
        for f in key_frames:
            overall_parts.append({'text': f'\n第 {int(f["time"])} 秒：'})
            overall_parts.append({'inline_data': {'mime_type': 'image/jpeg', 'data': f['raw']}})

        try:
            overall = parse_json(call_gemini(api_key, overall_parts))
        except Exception as e:
            return jsonify({'error': f'AI 整體分析失敗：{e}'}), 500

        frame_results = []
        BATCH = 5
        for i in range(0, len(frames), BATCH):
            batch = frames[i: i + BATCH]
            parts = [{'text': (
                f'分析以下 {len(batch)} 個影片幀，繁體中文，嚴格 JSON 陣列，不要其他文字：\n'
                '[{"time":秒數數字,"scene":"畫面描述30字","elements":"視覺元素","energy":1-10數字,"slide_risk":"低/中/高","obs":"運營師觀察20字"}]'
            )}]
            for f in batch:
                parts.append({'text': f'\n第 {int(f["time"])} 秒：'})
                parts.append({'inline_data': {'mime_type': 'image/jpeg', 'data': f['raw']}})
            try:
                parsed = parse_json(call_gemini(api_key, parts))
                frame_results.extend(parsed)
            except Exception:
                for f in batch:
                    frame_results.append({
                        'time': f['time'], 'scene': '分析中斷', 'elements': '—',
                        'energy': 5, 'slide_risk': '中', 'obs': '—'
                    })
            if i + BATCH < len(frames):
                time.sleep(0.8)

        frames_payload = [
            {'time': f['time'], 'data': f'data:image/jpeg;base64,{f["raw"]}'}
            for f in frames
        ]

        return jsonify({
            'success': True,
            'title': title,
            'duration': duration,
            'frame_count': len(frames),
            'frames_data': frames_payload,
            'overall': overall,
            'frames': frame_results,
        })


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5001))
    print(f'⚡ YUYU AI Server → http://0.0.0.0:{port}')
    app.run(host='0.0.0.0', port=port, debug=False)
