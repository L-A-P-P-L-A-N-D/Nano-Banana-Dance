#!/usr/bin/env python3
"""One-shot 127.0.0.1 loopback-only browser UI to store GEMINI_API_KEY in macOS System Keychain."""

import argparse
import html
import http.server
import json
import os
import secrets
import subprocess
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_SERVICE_NAME = "AGY_ANIME_GEMINI_API_KEY"
TOKEN = secrets.token_urlsafe(24)
DONE_EVENT = threading.Event()
RESULT_INFO = {}

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Gemini API Key 安全钥匙串录入</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; background: #0f1117; color: #e6edf3; display: flex; align-items: center; justify-content: center; min-height: 100vh; margin: 0; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 14px; padding: 32px; width: 460px; box-shadow: 0 16px 48px rgba(0,0,0,0.45); }
  h2 { margin: 0 0 10px; font-size: 20px; color: #58a6ff; }
  p { font-size: 13px; color: #8b949e; line-height: 1.6; margin: 0 0 20px; }
  .badge { display: inline-block; background: rgba(46,160,67,0.15); color: #3fb950; border: 1px solid rgba(46,160,67,0.4); border-radius: 20px; padding: 3px 10px; font-size: 12px; margin-bottom: 14px; }
  .input-row { display: flex; gap: 8px; margin-bottom: 16px; }
  input { flex: 1; padding: 11px 12px; border-radius: 8px; border: 1px solid #30363d; background: #0d1117; color: #fff; font-size: 14px; font-family: ui-monospace, monospace; outline: none; }
  input:focus { border-color: #58a6ff; }
  button.toggle { background: #21262d; color: #c9d1d9; border: 1px solid #30363d; border-radius: 8px; padding: 0 12px; cursor: pointer; font-size: 13px; }
  button.submit { width: 100%; padding: 12px; border: none; border-radius: 8px; background: #238636; color: #fff; font-size: 15px; font-weight: 600; cursor: pointer; }
  button.submit:hover { background: #2ea043; }
  button.submit:disabled { opacity: 0.6; cursor: wait; }
  #msg { margin-top: 16px; font-size: 13px; line-height: 1.5; white-space: pre-wrap; }
  .ok { color: #3fb950; }
  .err { color: #f85149; }
</style>
</head>
<body>
<div class="card">
  <div class="badge">仅本机回环 127.0.0.1 · 零日志留存 · macOS 系统钥匙串加密</div>
  <h2>录入官方 Gemini API Key</h2>
  <p>密钥将通过本机内存直接写入 <b>macOS 系统钥匙串</b>（服务名：<code>__SERVICE__</code>），<b>绝不会</b>出现在终端历史、聊天上下文或任何项目文件中。保存成功后此一次性本地页面立即自动关闭。</p>
  <form id="f" autocomplete="off">
    <div class="input-row">
      <input id="k" type="password" placeholder="粘贴官方 Gemini API Key" autocomplete="off" spellcheck="false" required autofocus />
      <button type="button" class="toggle" id="tog">显示</button>
    </div>
    <button type="submit" class="submit" id="btn">加密存入钥匙串并校验可用生图模型</button>
  </form>
  <div id="msg"></div>
</div>
<script>
const k = document.getElementById('k');
const tog = document.getElementById('tog');
const msg = document.getElementById('msg');
const btn = document.getElementById('btn');
tog.onclick = () => {
  k.type = k.type === 'password' ? 'text' : 'password';
  tog.textContent = k.type === 'password' ? '显示' : '隐藏';
};
document.getElementById('f').onsubmit = async (e) => {
  e.preventDefault();
  btn.disabled = true;
  msg.className = '';
  msg.textContent = '正在校验官方 Gemini API 连通性并写入 macOS 钥匙串...';
  try {
    const r = await fetch('/save', {
      method: 'POST',
      headers: {'Content-Type': 'application/json', 'X-Vault-Token': '__TOKEN__'},
      body: JSON.stringify({api_key: k.value.trim()})
    });
    const d = await r.json();
    if (d.ok) {
      k.value = '';
      msg.className = 'ok';
      msg.textContent = '校验并加密保存成功！\\n可用图像模型：' + (d.image_models.join(', ') || '默认模型') + '\\n\\n一次性本地服务已自动销毁，现在可直接关闭此页面。';
      btn.textContent = '已完成安全录入';
    } else {
      btn.disabled = false;
      msg.className = 'err';
      msg.textContent = '校验未通过：' + d.error;
    }
  } catch (err) {
    btn.disabled = false;
    msg.className = 'err';
    msg.textContent = '请求异常：' + err;
  }
};
</script>
</body>
</html>
"""


def make_handler(service_name: str):
    class VaultHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path != "/" or qs.get("t", [""])[0] != TOKEN:
                self.send_response(403)
                self.end_headers()
                return
            body = HTML_PAGE.replace("__TOKEN__", TOKEN).replace("__SERVICE__", html.escape(service_name)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/save" or self.headers.get("X-Vault-Token") != TOKEN:
                self.send_response(403)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            api_key = str(data.get("api_key", "")).strip()
            if len(api_key) < 20:
                self._reply(400, {"ok": False, "error": "Key 长度异常，请检查是否完整粘贴。"})
                return

            try:
                req = urllib.request.Request(
                    "https://generativelanguage.googleapis.com/v1beta/models?pageSize=100",
                    headers={"x-goog-api-key": api_key},
                    method="GET",
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    mdata = json.loads(resp.read().decode("utf-8"))
                img_models = [
                    m.get("name", "").replace("models/", "")
                    for m in mdata.get("models", [])
                    if any(t in m.get("name", "").lower() for t in ("image", "banana", "imagen"))
                ]
            except urllib.error.HTTPError as e:
                err_txt = e.read().decode("utf-8", errors="replace").replace(api_key, "[REDACTED]")
                self._reply(400, {"ok": False, "error": f"Google API 返回 HTTP {e.code}: {err_txt[:240]}"})
                return
            except Exception as e:
                self._reply(400, {"ok": False, "error": str(e).replace(api_key, "[REDACTED]")})
                return

            # Keep credentials out of process arguments and exception messages.
            account = os.environ.get("USER", "")
            if any(c in account + service_name for c in '\x00\r\n"\\'):
                self._reply(400, {"ok": False, "error": "账户或服务名含有不支持的字符。"})
                return
            command = (
                f'add-generic-password -U -a "{account}" -s "{service_name}" '
                f'-X {api_key.encode("utf-8").hex()}\n'
            )
            try:
                subprocess.run(
                    ["/usr/bin/security", "-i"],
                    input=command.encode("utf-8"),
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except (OSError, subprocess.CalledProcessError):
                self._reply(500, {"ok": False, "error": "未能保存至钥匙串，请检查访问权限。"})
                return
            RESULT_INFO["key_len"] = len(api_key)
            RESULT_INFO["image_models"] = img_models
            self._reply(200, {"ok": True, "image_models": img_models})
            DONE_EVENT.set()

        def _reply(self, status: int, payload: dict):
            b = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

    return VaultHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Store GEMINI_API_KEY securely in macOS Keychain via localhost browser UI")
    parser.add_argument("--service", default=DEFAULT_SERVICE_NAME, help="macOS Keychain service name")
    parser.add_argument("--timeout", type=int, default=600, help="Seconds to wait before closing local server")
    args = parser.parse_args()

    if sys.platform != "darwin":
        raise SystemExit("macOS Keychain helper requires macOS (`darwin`). On Linux/Windows, export GEMINI_API_KEY in your shell.")

    server = http.server.HTTPServer(("127.0.0.1", 0), make_handler(args.service))
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}/?t={TOKEN}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    subprocess.run(["open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Localhost Keychain vault ready on port {port} (waiting up to {args.timeout}s)...", flush=True)
    entered = DONE_EVENT.wait(timeout=args.timeout)
    server.shutdown()
    if entered:
        print(
            json.dumps(
                {
                    "status": "KEYCHAIN_SAVED_AND_VERIFIED",
                    "service": args.service,
                    "key_length": RESULT_INFO.get("key_len"),
                    "available_image_models": RESULT_INFO.get("image_models", []),
                },
                ensure_ascii=False,
            )
        )
    else:
        print('{"status": "TIMEOUT_NO_KEY_ENTERED"}')


if __name__ == "__main__":
    main()
