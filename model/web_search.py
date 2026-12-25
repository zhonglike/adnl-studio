#!/usr/bin/env python3
"""ADNL 个体联网搜索工具层 — 零预算免费路线, 纯标准库。

路线 (按序尝试, 任一拿到结果即停):
  1. DuckDuckGo HTML 端点  https://html.duckduckgo.com/html/?q=
  2. DuckDuckGo Lite 端点  https://lite.duckduckgo.com/lite/?q=
  3. Bing 搜索页抓取       https://www.bing.com/search?q=
  4. Bing 中国搜索页抓取   https://cn.bing.com/search?q=  (同为 Bing, 兜底)

无 API key、无第三方依赖: urllib 请求 (超时 10s, 带 UA 头) +
正则/html.parser 风格的轻量解析提取标题/摘要/URL。
任一引擎失败 (网络错误/HTTP 错误/反爬页/零结果) 都降级到下一引擎;
全部失败返回结构化错误, 不抛异常、不崩溃。

API:
  search(query, max_results=5) -> [{title, snippet, url, ...}, ...]
      全部失败时返回单元素结构化错误:
      [{title: "", snippet: "", url: "", error: "...", engine_errors: [...]}]
  search_with_status(query, max_results=5) ->
      {ok, query, engine, results: [...], errors: [{engine, error}, ...],
       fetched_at}
      run.py 接入层用这个版本, 拿 engine/errors 做记账与降级说明。

结果页正文抓取 (2026-12-19 引用修复): 搜索摘要常无具体数值 (如温度),
故对前 max_pages 条结果 URL 再抓正文页 (urllib, 超时 <=8s/页, UA 头,
并行抓取), 提取纯文本后截取与查询关键词/数值 (温度℃、数字+单位)
相关的片段, 附 result["page_excerpt"] 与 result["numbers"];
抓取失败只记 result["page_fetch_error"] 并降级为仅摘要, 不崩溃。
--no-pages / fetch_pages=False 可关。

CLI:
  python3 web_search.py "2026年12月18日 示例城市 天气"
  python3 web_search.py "查询" --max-results 5 --json

记账纪律: 搜索结果是外部网络来源, 不是个体亲身经历, 也不是基座知识。
写入分层记忆时 provenance="web", meta 存 url + 抓取时间 (见 run.py /
memory.py); web 来源默认不进自学习训练 (self_learn 只收 experience/user)。
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import html as html_mod
from html.parser import HTMLParser
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
DEFAULT_TIMEOUT = 10  # 秒 (搜索页)
PAGE_FETCH_TIMEOUT = 8  # 秒/页 (结果正文页, 上限)
DEFAULT_MAX_PAGES = 3  # 抓正文的结果条数
MAX_PAGE_BYTES = 2_000_000  # 正文页读取上限, 防大页拖死
EXCERPT_MAX_CHARS = 500

ENGINES = ("duckduckgo_html", "duckduckgo_lite", "bing", "bing_cn")


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ------------------------------------------------------------------ 文本清洗
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def _clean(fragment):
    """HTML 片段 -> 纯文本: 去标签、反转义实体、压空白。"""
    if not fragment:
        return ""
    text = _TAG_RE.sub(" ", fragment)
    text = html_mod.unescape(text)
    return _WS_RE.sub(" ", text).strip()


def _unwrap_ddg_url(href):
    """DuckDuckGo 跳转链接 //duckduckgo.com/l/?uddg=<编码后真实URL> -> 真实 URL。"""
    href = html_mod.unescape(href or "").strip()
    if href.startswith("//"):
        href = "https:" + href
    parsed = urllib.parse.urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = urllib.parse.parse_qs(parsed.query)
        target = (qs.get("uddg") or [""])[0]
        if target:
            return target
    return href


def _unwrap_bing_url(href):
    """Bing 跳转链接 /ck/a?...&u=a1<base64url> -> 真实 URL; 直链原样返回。"""
    href = html_mod.unescape(href or "").strip()
    if href.startswith("//"):
        href = "https:" + href
    parsed = urllib.parse.urlparse(href)
    if parsed.path.startswith("/ck/a"):
        qs = urllib.parse.parse_qs(parsed.query)
        u = (qs.get("u") or [""])[0]
        if u.startswith("a1") and len(u) > 2:
            payload = u[2:]
            payload += "=" * (-len(payload) % 4)
            try:
                decoded = base64.urlsafe_b64decode(payload).decode(
                    "utf-8", "replace")
                if decoded.startswith(("http://", "https://")):
                    return decoded
            except Exception:
                pass
        if href.startswith("/"):
            return "https://www.bing.com" + href
    return href


# ------------------------------------------------------------------ 解析器
# 解析器都是纯函数 (HTML 文本 -> 结果列表), 离线样例可测 (test_web_search.py)。

_DDG_HTML_RESULT_RE = re.compile(
    r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>'
    r'(?:.*?<a[^>]+class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>)?',
    re.S | re.I)
# href 与 class 顺序互换的变体
_DDG_HTML_RESULT_RE2 = re.compile(
    r'<a[^>]+href="([^"]+)"[^>]+class="[^"]*result__a[^"]*"[^>]*>(.*?)</a>'
    r'(?:.*?<a[^>]+class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>)?',
    re.S | re.I)


def parse_duckduckgo_html(page, max_results=5):
    """解析 html.duckduckgo.com 结果页。"""
    results = []
    seen = set()
    for pattern in (_DDG_HTML_RESULT_RE, _DDG_HTML_RESULT_RE2):
        for href, title_html, snippet_html in pattern.findall(page or ""):
            url = _unwrap_ddg_url(href)
            title = _clean(title_html)
            if not title or not url.startswith(("http://", "https://")):
                continue
            if url in seen:
                continue
            seen.add(url)
            results.append({"title": title,
                            "snippet": _clean(snippet_html or ""),
                            "url": url})
            if len(results) >= max_results:
                return results
        if results:
            break
    return results


_DDG_LITE_LINK_RE = re.compile(
    r"<a[^>]+href=['\"]([^'\"]+)['\"][^>]*class=['\"][^'\"]*result-link"
    r"[^'\"]*['\"][^>]*>(.*?)</a>", re.S | re.I)
_DDG_LITE_LINK_RE2 = re.compile(
    r"<a[^>]+class=['\"][^'\"]*result-link[^'\"]*['\"][^>]*"
    r"href=['\"]([^'\"]+)['\"][^>]*>(.*?)</a>", re.S | re.I)
_DDG_LITE_SNIPPET_RE = re.compile(
    r"<td[^>]+class=['\"][^'\"]*result-snippet[^'\"]*['\"][^>]*>(.*?)</td>",
    re.S | re.I)


def parse_duckduckgo_lite(page, max_results=5):
    """解析 lite.duckduckgo.com 结果页 (链接与摘要分行, 按出现顺序配对)。"""
    page = page or ""
    links = _DDG_LITE_LINK_RE.findall(page) or _DDG_LITE_LINK_RE2.findall(page)
    snippets = _DDG_LITE_SNIPPET_RE.findall(page)
    results = []
    seen = set()
    for i, (href, title_html) in enumerate(links):
        url = _unwrap_ddg_url(href)
        title = _clean(title_html)
        if not title or not url.startswith(("http://", "https://")):
            continue
        if url in seen:
            continue
        seen.add(url)
        snippet = _clean(snippets[i]) if i < len(snippets) else ""
        results.append({"title": title, "snippet": snippet, "url": url})
        if len(results) >= max_results:
            break
    return results


_BING_ALGO_RE = re.compile(
    r'<li[^>]+class="[^"]*\bb_algo\b[^"]*"[^>]*>(.*?)</li>', re.S | re.I)
_BING_TITLE_RE = re.compile(
    r'<h2[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', re.S | re.I)
_BING_SNIPPET_RE = re.compile(r"<p[^>]*>(.*?)</p>", re.S | re.I)


def parse_bing(page, max_results=5):
    """解析 Bing 搜索结果页 (li.b_algo 块: h2>a 标题/链接, p 摘要)。"""
    results = []
    seen = set()
    for block in _BING_ALGO_RE.findall(page or ""):
        m = _BING_TITLE_RE.search(block)
        if not m:
            continue
        url = _unwrap_bing_url(m.group(1))
        title = _clean(m.group(2))
        if not title or not url.startswith(("http://", "https://")):
            continue
        if url in seen:
            continue
        seen.add(url)
        snippet = ""
        for p_html in _BING_SNIPPET_RE.findall(block):
            text = _clean(p_html)
            if len(text) > len(snippet):
                snippet = text
        results.append({"title": title, "snippet": snippet, "url": url})
        if len(results) >= max_results:
            break
    return results


_PARSERS = {
    "duckduckgo_html": parse_duckduckgo_html,
    "duckduckgo_lite": parse_duckduckgo_lite,
    "bing": parse_bing,
    "bing_cn": parse_bing,
}


def _engine_url(engine, query, max_results):
    q = urllib.parse.quote_plus(query)
    if engine == "duckduckgo_html":
        return f"https://html.duckduckgo.com/html/?q={q}"
    if engine == "duckduckgo_lite":
        return f"https://lite.duckduckgo.com/lite/?q={q}"
    if engine == "bing":
        # cc/mkt 必须带: 不带时中文查询会被按出口 IP 地区跑偏 (2026-12-18 实测)
        return (f"https://www.bing.com/search?q={q}"
                f"&count={max(max_results, 10)}"
                "&cc=CN&mkt=zh-CN&setlang=zh-Hans")
    if engine == "bing_cn":
        return (f"https://cn.bing.com/search?q={q}"
                f"&count={max(max_results, 10)}")
    raise ValueError(f"unknown engine {engine!r}")


# ------------------------------------------------------------------ 抓取
def _fetch(url, timeout=DEFAULT_TIMEOUT):
    """GET 一个页面返回文本。失败抛异常, 由调用方记结构化错误并降级。"""
    req = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read(MAX_PAGE_BYTES + 1)[:MAX_PAGE_BYTES]
        charset = None
        try:
            charset = resp.headers.get_content_charset()
        except Exception:
            charset = None
    if not charset:  # 中文站常只在 meta 里标 gb2312/gbk
        m = re.search(rb'charset=["\']?\s*([\w-]+)', raw[:4096], re.I)
        if m:
            charset = m.group(1).decode("ascii", "ignore")
    try:
        return raw.decode(charset or "utf-8", "replace")
    except (LookupError, UnicodeDecodeError):
        return raw.decode("utf-8", "replace")


def _looks_blocked(page):
    """反爬/验证页粗判: 命中则当作该引擎失败, 降级下一引擎。"""
    low = (page or "").lower()
    markers = ("anomaly", "captcha", "unusual traffic",
               "are you a robot", "verify you are human",
               "请输入验证码", "人机验证")
    return any(m in low for m in markers)


# ---------------------------------------------------------- 结果页正文提取
# 纯函数层 (HTML/文本 -> 片段/数值), 离线样例可测; 抓取层失败降级不崩。

# 只含容器标签; meta/link/img/input 等空元素无 endtag, 进计数会吞掉全文
_SKIP_TAGS = {"script", "style", "noscript", "svg", "iframe", "form",
              "button", "select", "textarea", "nav", "header", "footer",
              "aside"}
# span/a/strong/td 等行内标签不换行: 天气预报的日期/天气/温度/风力
# 常是同一 li 里的多个 span, 换行会碎成无上下文的孤立数值
_BLOCK_TAGS = {"p", "div", "li", "tr", "h1", "h2", "h3", "h4",
               "h5", "h6", "br", "section", "article", "table", "ul", "ol",
               "dl", "dt", "dd"}


class _TextExtractor(HTMLParser):
    """可见文本提取: 跳过 script/style/导航等, 块级标签换行保结构。"""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self.chunks = []

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif tag in _BLOCK_TAGS:
            self.chunks.append("\n")

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        elif tag in _BLOCK_TAGS:
            self.chunks.append("\n")

    def handle_data(self, data):
        if not self._skip_depth and data.strip():
            self.chunks.append(data.strip())


def extract_page_text(page):
    """HTML -> 可见纯文本 (逐行, 压空白, 去空行/重复行)。"""
    parser = _TextExtractor()
    try:
        parser.feed(page or "")
        parser.close()
    except Exception:
        return _clean(page)
    lines, seen = [], set()
    for raw in "".join(
            c if c == "\n" else c + " " for c in parser.chunks).split("\n"):
        line = _WS_RE.sub(" ", raw).strip()
        if len(line) < 2 or line in seen:
            continue
        seen.add(line)
        lines.append(line)
    return "\n".join(lines)


# 数值+单位: 温度区间优先, 其次单值; 无单位的裸数字不收 (防年份/页码噪声)
_UNIT = (r"(?:℃|°C|°F|摄氏度|%|mm|毫米|级|km/h|公里/小时|m/s|米/秒|"
         r"hPa|百帕|元|万元|亿元|美元|亿美元|万人|亿人)")
_NUMBER_RE = re.compile(
    r"-?\d+(?:\.\d+)?\s*[~～/-]\s*-?\d+(?:\.\d+)?\s*" + _UNIT +
    r"|-?\d+(?:\.\d+)?\s*" + _UNIT)
_TEMP_RE = re.compile(r"-?\d+(?:\.\d+)?\s*(?:℃|°C|°F|摄氏度)")


def extract_numbers(text, max_numbers=20):
    """文本 -> 数值+单位列表 (去空格、去重、保序)。"""
    out, seen = [], set()
    for m in _NUMBER_RE.finditer(text or ""):
        value = re.sub(r"\s+", "", m.group(0))
        if value not in seen:
            seen.add(value)
            out.append(value)
            if len(out) >= max_numbers:
                break
    return out


def _query_keywords(query):
    """查询 -> 关键词集: 空格分词 + 中文整串与二元组 (示例城市天气->示例城市/天气)。"""
    keywords = []
    for token in re.split(r"[\s,，、/]+", (query or "").strip()):
        if len(token) < 2:
            continue
        keywords.append(token)
        for run in re.findall(r"[\u4e00-\u9fff]{2,}", token):
            keywords += [run[i:i + 2] for i in range(len(run) - 1)]
    return list(dict.fromkeys(keywords))


_WEATHER_TERMS = ("温度", "气温", "最高", "最低", "实时", "今日", "今天",
                  "湿度", "风力", "降水", "晴", "多云", "阴", "雨", "雪")


def _segment_score(segment, query, keywords):
    score = 0
    if query and query in segment:
        score += 5
    score += 3 * sum(1 for k in keywords if k in segment)
    numbers = _NUMBER_RE.findall(segment)
    score += 4 * min(len(numbers), 3)
    if _TEMP_RE.search(segment):
        score += 6
    if any(k in (query or "") for k in ("天气", "温度", "气温")):
        score += sum(1 for t in _WEATHER_TERMS if t in segment)
    return score


def _window(segment, query, keywords, width=220):
    """长段落截到首个命中 (数值优先, 其次关键词) 前后窗口。"""
    if len(segment) <= width:
        return segment
    m = _NUMBER_RE.search(segment)
    pos = m.start() if m else -1
    if pos < 0:
        hits = [segment.find(k) for k in keywords if k in segment]
        pos = min(hits) if hits else 0
    start = max(0, pos - width // 3)
    return ("…" if start else "") + segment[start:start + width] + "…"


def extract_excerpt(text, query="", max_chars=EXCERPT_MAX_CHARS):
    """正文纯文本 -> 与查询/数值相关的片段 (按相关度选段, 原序拼接)。"""
    text = (text or "").strip()
    if not text:
        return ""
    keywords = _query_keywords(query)
    segments = [s.strip() for s in re.split(r"[\n。；;！!？?]+", text)
                if len(s.strip()) >= 2]
    scored = [(i, _segment_score(s, query, keywords), s)
              for i, s in enumerate(segments)]
    picked, total = [], 0
    for i, score, seg in sorted(scored, key=lambda x: (-x[1], x[0])):
        if score <= 0 or total >= max_chars or len(picked) >= 14:
            break
        piece = _window(seg, query, keywords)
        if picked and total + len(piece) > max_chars:
            continue
        picked.append((i, piece))
        total += len(piece)
    if not picked:
        return _WS_RE.sub(" ", text)[:max_chars]
    return " … ".join(p for _i, p in sorted(picked))[:max_chars + 40]


def _script_number_contexts(page, query, max_contexts=3):
    """可见文本无数值时兜底: 从 script 内嵌数据里捞数值上下文片段。"""
    raw = _clean(page)  # 去标签但保留 script 文本
    contexts = []
    for m in _TEMP_RE.finditer(raw):
        start = max(0, m.start() - 60)
        contexts.append(raw[start:m.end() + 60].strip())
        if len(contexts) >= max_contexts:
            break
    return contexts


def enrich_result_with_page(result, query="", timeout=PAGE_FETCH_TIMEOUT,
                            fetch=None):
    """抓一条结果的正文页, 附 page_excerpt/numbers; 失败降级不抛异常。"""
    result.setdefault("page_excerpt", "")
    result.setdefault("numbers", [])
    url = result.get("url") or ""
    if not url.startswith(("http://", "https://")):
        result["page_fetch_error"] = "no usable url"
        return result
    try:
        page = (fetch or _fetch)(url, min(timeout, PAGE_FETCH_TIMEOUT))
    except Exception as e:
        result["page_fetch_error"] = f"{type(e).__name__}: {e}"
        return result
    try:
        text = extract_page_text(page)
        excerpt = extract_excerpt(text, query)
        numbers = extract_numbers(excerpt) or extract_numbers(text)
        if not numbers:  # JS 渲染站: 数值可能只在 script 数据里
            contexts = _script_number_contexts(page, query)
            if contexts:
                numbers = extract_numbers(" ".join(contexts))
                excerpt = (excerpt + " … " + " … ".join(contexts)).strip(" …")
        result["page_excerpt"] = excerpt
        result["numbers"] = numbers
        result.pop("page_fetch_error", None)
    except Exception as e:
        result["page_fetch_error"] = f"extract {type(e).__name__}: {e}"
    return result


def enrich_results_with_pages(results, query="", max_pages=DEFAULT_MAX_PAGES,
                              timeout=PAGE_FETCH_TIMEOUT, fetch=None):
    """对前 max_pages 条结果并行抓正文 (每页超时 <=8s), 原序返回。"""
    targets = [r for r in (results or [])
               if r.get("url") and not r.get("error")][:max(0, max_pages)]
    if not targets:
        return results
    with ThreadPoolExecutor(max_workers=min(3, len(targets))) as pool:
        list(pool.map(
            lambda r: enrich_result_with_page(r, query, timeout, fetch),
            targets))
    return results


def _is_baidu_url(url):
    """所有者规矩: 不用百度 (2026-12-16 定), 百度域名结果不进引用。"""
    host = urllib.parse.urlparse(url or "").netloc.lower()
    return host == "baidu.com" or host.endswith(".baidu.com")


def filter_relevant(results, query):
    """相关性门: 标题+摘要须命中足够查询关键词, 滤百度域名。

    2026-12-19 实测 Bing 对本机出口返回随机无关结果 (蒙古人口/衡阳
    政府/B站下载器), 无门会把垃圾喂给模型。关键词 >=3 时须命中 >=2 个
    (「示例城市天气」-> 示例城市+天气; 只有「示例城市市」百科页命中 1 个, 滤掉),
    否则命中 >=1 个。纯函数, 可测。
    """
    keywords = [k.lower() for k in _query_keywords(query)]
    required = 2 if len(keywords) >= 3 else 1
    kept = []
    for r in results or []:
        if _is_baidu_url(r.get("url", "")):
            continue
        haystack = f"{r.get('title', '')} {r.get('snippet', '')}".lower()
        if not keywords or sum(1 for k in keywords if k in haystack) >= required:
            kept.append(r)
    return kept


# Bing 无关结果是随机投毒式返回, 重试可能命中真结果; 其余引擎不重试
_ENGINE_ATTEMPTS = {"bing": 3, "bing_cn": 2}


def search_with_status(query, max_results=5, timeout=DEFAULT_TIMEOUT,
                       engines=ENGINES, fetch=None, fetch_pages=True,
                       max_pages=DEFAULT_MAX_PAGES,
                       page_timeout=PAGE_FETCH_TIMEOUT):
    """带状态的搜索: 逐引擎尝试, 首个有相关结果的引擎胜出。

    返回 {ok, query, engine, results, errors, fetched_at}。
    全部失败 ok=False、results=[]、errors 逐引擎记录原因; 不抛异常。
    fetch 可注入 (测试用): fetch(url, timeout) -> HTML 文本。
    """
    query = (query or "").strip()
    status = {"ok": False, "query": query, "engine": None,
              "results": [], "errors": [], "fetched_at": _now()}
    if not query:
        status["errors"].append({"engine": None, "error": "empty query"})
        return status
    fetch = fetch or _fetch
    max_results = max(1, int(max_results))
    for engine in engines:
        url = _engine_url(engine, query, max_results)
        reason = "no_results_parsed"
        for _attempt in range(_ENGINE_ATTEMPTS.get(engine, 1)):
            try:
                page = fetch(url, timeout)
            except Exception as e:  # 网络/HTTP/超时: 记录并降级, 不崩溃
                reason = f"{type(e).__name__}: {e}"
                break
            try:
                parsed = _PARSERS[engine](page, max_results=max_results)
            except Exception as e:
                reason = f"parse {type(e).__name__}: {e}"
                break
            results = filter_relevant(parsed, query)
            if results:
                if fetch_pages:  # 摘要无数值时靠正文片段/numbers 补
                    enrich_results_with_pages(
                        results, query, max_pages=max_pages,
                        timeout=page_timeout, fetch=fetch)
                status.update(ok=True, engine=engine, results=results,
                              fetched_at=_now())
                return status
            if parsed:  # 有结果但全无关/全百度: 投毒式返回, 值得重试
                reason = "irrelevant_results"
                continue
            reason = "blocked_or_captcha_page" if _looks_blocked(page) \
                else "no_results_parsed"
            break
        status["errors"].append({"engine": engine, "error": reason})
    return status


def search(query, max_results=5, timeout=DEFAULT_TIMEOUT, fetch_pages=True,
           max_pages=DEFAULT_MAX_PAGES):
    """搜索 -> [{title, snippet, url, page_excerpt, numbers}, ...]。

    全部引擎失败时返回单元素结构化错误 (含 error 与 engine_errors),
    调用方据 "error" 键判断, 不会因网络问题崩溃。
    """
    status = search_with_status(query, max_results=max_results,
                                timeout=timeout, fetch_pages=fetch_pages,
                                max_pages=max_pages)
    if status["ok"]:
        return status["results"]
    detail = "; ".join(f"{e['engine']}: {e['error']}"
                       for e in status["errors"]) or "no engine tried"
    return [{"title": "", "snippet": "", "url": "",
             "error": f"web search failed for {query!r}: {detail}",
             "engine_errors": status["errors"]}]


def format_results_for_prompt(results, query="", engine=None, fetched_at=None):
    """把搜索结果格式化为 prompt 注入块: 逐条带来源 URL, 要求引用。

    results 为 [{title, snippet, url}] (已过滤 error 项)。空则返回空串。
    """
    usable = [r for r in (results or []) if r.get("url") and not r.get("error")]
    if not usable:
        return ""
    head = "[网络搜索结果 — 外部来源, 非亲身经历、非基座知识; "
    head += "不得把搜索内容说成亲身经历]"
    head += ("\n[引用要求] 回答中引用搜索信息时必须在句末标注编号, 如 [1]; "
             "回答末尾必须另起一行列出来源, 格式: 来源：[1] <URL> [2] <URL>。"
             "具体数值 (如温度) 只能来自下面的摘要/正文片段/关键数值, "
             "没有就如实说未查到, 不得编造。")
    if query:
        head += f"\n查询: {query}"
    if engine or fetched_at:
        head += f"\n搜索引擎: {engine or 'unknown'}; 抓取时间: {fetched_at or ''}"
    lines = [head]
    for i, r in enumerate(usable, 1):
        lines.append(f"[{i}] {r.get('title', '')}")
        if r.get("snippet"):
            lines.append(f"    摘要: {r['snippet']}")
        if r.get("page_excerpt"):
            lines.append(f"    正文片段: {r['page_excerpt']}")
        if r.get("numbers"):
            lines.append(f"    关键数值: {', '.join(r['numbers'])}")
        lines.append(f"    来源URL: {r['url']}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="ADNL 联网搜索 (DDG -> Bing 降级)")
    ap.add_argument("query", help="查询词")
    ap.add_argument("--max-results", type=int, default=5)
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    ap.add_argument("--max-pages", type=int, default=DEFAULT_MAX_PAGES,
                    help="抓正文的结果条数 (默认 3)")
    ap.add_argument("--no-pages", action="store_true",
                    help="不抓结果页正文, 只出摘要")
    ap.add_argument("--json", action="store_true", help="输出 JSON 状态对象")
    args = ap.parse_args(argv)

    status = search_with_status(args.query, max_results=args.max_results,
                                timeout=args.timeout,
                                fetch_pages=not args.no_pages,
                                max_pages=args.max_pages)
    if args.json:
        print(json.dumps(status, ensure_ascii=False, indent=1))
        return 0 if status["ok"] else 1
    if not status["ok"]:
        print(f"搜索失败: {args.query!r}", file=sys.stderr)
        for e in status["errors"]:
            print(f"  {e['engine']}: {e['error']}", file=sys.stderr)
        return 1
    print(f"[引擎 {status['engine']}, 抓取 {status['fetched_at']}] "
          f"{args.query}")
    for i, r in enumerate(status["results"], 1):
        print(f"[{i}] {r['title']}")
        if r["snippet"]:
            print(f"   摘要: {r['snippet']}")
        if r.get("page_excerpt"):
            print(f"   正文片段: {r['page_excerpt']}")
        if r.get("numbers"):
            print(f"   关键数值: {', '.join(r['numbers'])}")
        if r.get("page_fetch_error"):
            print(f"   (正文抓取降级: {r['page_fetch_error']})",
                  file=sys.stderr)
        print(f"   来源URL: {r['url']}")
    if status["errors"]:
        print(f"(降级记录: {status['errors']})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
