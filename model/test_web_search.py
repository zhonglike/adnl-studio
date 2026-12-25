#!/usr/bin/env python3
"""ADNL 联网搜索工具层验收 (离线, 不依赖网络/权重)。

覆盖: DDG html/lite 与 Bing 解析器样例 (含跳转链接还原)、
引擎降级与全部失败的结构化错误、相关性门 (Bing 无关结果重试/百度
域名过滤)、结果页正文提取与数值/片段截取 (含抓取失败降级、script
数据兜底)、web 来源写入 semantic 记忆的记账 (meta url+抓取时间+
正文片段/数值, 非亲身经历)、web 不进自学习训练的过滤、
run.py 实时触发/查询派生/prompt 编号+URL 引用要求、生成后引用校验
兜底 (citation_mode=model/appended/none)。
真实联网实测见 web_search_demo_v2.json (手动跑, 不进本测试)。
"""
import base64
import os
import shutil
import sys
import tempfile

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODEL_DIR)
import web_search  # noqa: E402
from memory import LayeredMemory, format_for_prompt, PROVENANCES  # noqa: E402
import run as run_mod  # noqa: E402
import self_learn  # noqa: E402
import entity_setup  # noqa: E402

TMP = tempfile.mkdtemp(prefix="adnl_web_search_test_")

DDG_HTML_SAMPLE = """
<html><body>
<div class="result results_links">
  <a rel="nofollow" class="result__a"
     href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.weather.com.cn%2Fweather%2F101070201.shtml&amp;rut=abc">示例城市天气 <b>预报</b></a>
  <a class="result__snippet" href="//duckduckgo.com/l/?uddg=x">示例城市天气预报，及时准确发布中央气象台天气信息。</a>
</div>
<div class="result results_links">
  <a rel="nofollow" class="result__a" href="https://example.org/example-city">示例城市 - 示例</a>
  <a class="result__snippet" href="https://example.org/example-city">示例摘要 &amp; 说明</a>
</div>
</body></html>
"""

DDG_LITE_SAMPLE = """
<html><body><table>
<tr><td><a rel="nofollow" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa" class="result-link">标题甲</a></td></tr>
<tr><td class="result-snippet">摘要甲的内容</td></tr>
<tr><td><a rel="nofollow" href="https://example.com/b" class="result-link">标题乙</a></td></tr>
<tr><td class="result-snippet">摘要乙的内容</td></tr>
</table></body></html>
"""


def _bing_sample():
    target = "https://www.tianqi.com/example-city/"
    u = "a1" + base64.urlsafe_b64encode(
        target.encode()).decode().rstrip("=")
    return (
        '<html><body><ol id="b_results">'
        '<li class="b_algo"><h2><a href="https://www.bing.com/ck/a?!'
        f'&amp;&amp;p=x&amp;u={u}&amp;ntb=1">示例城市天气预报一周</a></h2>'
        '<div class="b_caption"><p>天气网提供示例城市天气预报15天，今日天气。</p>'
        "</div></li>"
        '<li class="b_algo"><h2><a href="https://example.net/news">'
        "直链新闻标题</a></h2><p>直链摘要。</p></li>"
        "</ol></body></html>")


def test_parsers():
    r = web_search.parse_duckduckgo_html(DDG_HTML_SAMPLE)
    assert len(r) == 2, r
    assert r[0]["title"] == "示例城市天气 预报", r[0]
    assert r[0]["url"] == "https://www.weather.com.cn/weather/101070201.shtml"
    assert "中央气象台" in r[0]["snippet"]
    assert r[1]["snippet"] == "示例摘要 & 说明"

    r = web_search.parse_duckduckgo_lite(DDG_LITE_SAMPLE)
    assert [x["title"] for x in r] == ["标题甲", "标题乙"], r
    assert r[0]["url"] == "https://example.com/a"
    assert r[0]["snippet"] == "摘要甲的内容"
    assert r[1]["snippet"] == "摘要乙的内容"

    r = web_search.parse_bing(_bing_sample())
    assert len(r) == 2, r
    assert r[0]["url"] == "https://www.tianqi.com/example-city/", r[0]
    assert "15天" in r[0]["snippet"]
    assert r[1]["url"] == "https://example.net/news"

    assert len(web_search.parse_bing(_bing_sample(), max_results=1)) == 1
    assert web_search.parse_bing("<html></html>") == []
    assert web_search.parse_duckduckgo_html("") == []
    print("PASS parsers: DDG html/lite + Bing 样例, 跳转还原, 实体反转义")


def test_fallback_and_structured_error():
    pages = {
        "html.duckduckgo.com": "<html>anomaly captcha</html>",
        "lite.duckduckgo.com": "<html>no results here</html>",
        "www.bing.com": _bing_sample(),
    }

    def fake_fetch(url, timeout):
        for host, page in pages.items():
            if host in url:
                return page
        raise AssertionError(url)

    status = web_search.search_with_status("示例城市天气", fetch=fake_fetch)
    assert status["ok"] and status["engine"] == "bing", status
    # 相关性门滤掉样例中无关的「直链新闻标题」, 只剩示例城市天气一条;
    # 正文页抓取走 fake_fetch 抛 AssertionError -> 降级记 page_fetch_error
    assert len(status["results"]) == 1, status["results"]
    assert "page_fetch_error" in status["results"][0]
    assert [e["engine"] for e in status["errors"]] == [
        "duckduckgo_html", "duckduckgo_lite"], status["errors"]
    assert status["errors"][0]["error"] == "blocked_or_captcha_page"

    def boom_fetch(url, timeout):
        raise OSError("network unreachable")

    status = web_search.search_with_status("示例城市天气", fetch=boom_fetch)
    assert not status["ok"] and status["results"] == []
    assert len(status["errors"]) == len(web_search.ENGINES)
    assert all("OSError" in e["error"] for e in status["errors"])

    status = web_search.search_with_status("  ", fetch=boom_fetch)
    assert not status["ok"] and status["errors"][0]["error"] == "empty query"
    print("PASS fallback: DDG 拦/空 -> Bing 降级; 全失败结构化错误不崩溃")


FAKE_STATUS = {
    "ok": True, "query": "示例城市天气", "engine": "bing",
    "fetched_at": "2026-12-18T10:00:00Z", "errors": [],
    "results": [
        {"title": "示例城市天气预报", "snippet": "及时准确发布中央气象台天气信息。",
         "url": "https://www.weather.com.cn/weather/101070201.shtml",
         "page_excerpt": "19日 星期六 晴 -1℃/-9℃ 北风 4-5级",
         "numbers": ["-1/-9℃", "4-5级"]},
        {"title": "示例城市天气网", "snippet": "提供15天预报。",
         "url": "https://www.tianqi.com/example-city/",
         "page_excerpt": "", "numbers": [],
         "page_fetch_error": "HTTPError: HTTP Error 403: Forbidden"},
    ],
}


def test_web_memory_accounting():
    assert "web" in PROVENANCES
    mem = LayeredMemory(os.path.join(TMP, "memory_store"))
    status, items = run_mod.fetch_and_remember_search(
        "今天（2026年12月18日）示例城市天气怎么样？", mem,
        search_fn=lambda q, n: dict(FAKE_STATUS, query=q))
    assert status["ok"] and status["query"] == "示例城市天气"
    assert len(items) == 2
    for item in items:
        assert item.layer == "semantic" and item.provenance == "web"
        assert not item.is_personal_experience
        assert item.meta["url"].startswith("https://")
        assert item.meta["fetched_at"] == "2026-12-18T10:00:00Z"
        assert item.meta["query"] == "示例城市天气"
        assert item.meta["engine"] == "bing"
        assert "来源URL" in item.text and "web-search" in item.tags
    assert items[0].meta["numbers"] == ["-1/-9℃", "4-5级"]
    assert "-1℃/-9℃" in items[0].text and "关键数值" in items[0].text

    _s, items2 = run_mod.fetch_and_remember_search(
        "今天示例城市天气怎么样？", mem,
        search_fn=lambda q, n: dict(FAKE_STATUS, query=q))
    assert [i.item_id for i in items2] == [i.item_id for i in items]
    assert mem.counts()["semantic"] == 2

    summary = mem.provenance_summary()
    assert summary["semantic"]["web"] == 2, summary
    assert summary["personal_experiences"] == 0

    block = format_for_prompt(mem.recall("示例城市天气 中央气象台", top_k=5))
    assert "网络搜索（非亲身经历）" in block, block
    assert "来源URL: https://www.weather.com.cn/weather/101070201.shtml" in block
    assert "2026-12-18T10:00:00Z" in block

    assert LayeredMemory(mem.root).counts()["semantic"] == 2
    print("PASS web memory: semantic/provenance=web/meta记账/去重/分账/注入标签")
    return mem


def test_web_excluded_from_self_learn(mem):
    assert "web" not in self_learn.TRAINABLE_PROVENANCES
    assert self_learn.TRAINABLE_PROVENANCES == ("experience", "user")
    ep = mem.remember_episode("第一次联网搜索后操作者读了结果",
                              provenance="experience")
    state = {"consumed_ids": [], "round": 0}
    collected = self_learn.collect_new_items(mem, state)
    assert [i.item_id for i in collected] == [ep.item_id], collected
    print("PASS self_learn filter: web 来源不进自学习训练, experience 正常收")


def test_run_trigger_and_prompt():
    assert run_mod.needs_search("今天示例城市天气怎么样")
    assert run_mod.needs_search("最新新闻")
    assert not run_mod.needs_search("你是谁")
    assert run_mod.should_search("你是谁", "force")
    assert not run_mod.should_search("今天天气", "off")
    assert run_mod.derive_search_query(
        "今天（2026年12月18日）示例城市天气怎么样？") == "示例城市天气"
    assert run_mod.derive_search_query("2026年12月18日 示例城市 天气") == "示例城市天气"

    manifest = entity_setup.load_manifest(os.path.join(TMP, "entity_store"))
    mem = LayeredMemory(os.path.join(TMP, "prompt_memory"))
    messages, status, items = run_mod.assemble_messages(
        "今天示例城市天气怎么样？", mem, manifest, search_mode="auto",
        search_fn=lambda q, n: dict(FAKE_STATUS, query=q))
    assert status["ok"] and len(items) == 2
    system = messages[0]["content"]
    for needle in ("网络搜索结果", "[1] 示例城市天气预报", "[2] 示例城市天气网",
                   "来源URL: https://www.tianqi.com/example-city/",
                   "来源URL: https://www.weather.com.cn/weather/101070201.shtml",
                   "正文片段: 19日 星期六 晴 -1℃/-9℃",
                   "关键数值: -1/-9℃, 4-5级",
                   "[引用要求]", "标注编号", "来源：[1] <URL>",
                   "不是你的亲身经历", "provenance=web",
                   "不要编造具体数值"):
        assert needle in system, f"prompt 缺 {needle!r}"
    assert messages[-1] == {"role": "user", "content": "今天示例城市天气怎么样？"}

    mem2 = LayeredMemory(os.path.join(TMP, "prompt_memory_fail"))
    fail = {"ok": False, "query": "示例城市天气", "engine": None, "results": [],
            "errors": [{"engine": "bing", "error": "OSError: down"}],
            "fetched_at": "2026-12-18T10:00:00Z"}
    messages, status, items = run_mod.assemble_messages(
        "今天示例城市天气怎么样？", mem2, manifest, search_mode="auto",
        search_fn=lambda q, n: dict(fail, query=q))
    assert not status["ok"] and items == []
    assert mem2.counts()["semantic"] == 0
    assert "网络搜索失败" in messages[0]["content"]
    assert "不要编造实时信息" in messages[0]["content"]

    def forbidden(q, n):
        raise AssertionError("off 模式不应搜索")

    _m, status, _i = run_mod.assemble_messages(
        "今天示例城市天气怎么样？", mem2, manifest, search_mode="off",
        search_fn=forbidden)
    assert status is None
    print("PASS run: 实时触发/查询派生/prompt引用要求/失败注明/off不搜索")


PAGE_SAMPLE = """
<html><head><meta charset="utf-8"><link rel="stylesheet" href="x.css">
<title>示例城市天气预报</title><style>.a{color:red}</style>
<script>var tracker = "脚本里的 -99℃ 不该进正文";</script></head>
<body><nav>导航 首页 登录</nav><header>站点头部</header>
<div class="forecast"><ul>
<li><span>19日</span><span>星期六</span><span>晴</span>
<span>-1℃</span>/<span>-9℃</span><span>北风</span><span>4-5级</span></li>
<li><span>20日</span><span>星期日</span><span>多云</span>
<span>2℃</span>/<span>-6℃</span><span>西北风</span><span>5-6级</span></li>
</ul></div>
<p>示例城市今日天气寒冷，湿度 48%，请注意保暖。</p>
<footer>页脚版权</footer></body></html>
"""


def test_page_extraction():
    text = web_search.extract_page_text(PAGE_SAMPLE)
    assert "19日 星期六 晴 -1℃ / -9℃ 北风 4-5级" in text, text
    assert "脚本里的" not in text and "导航" not in text
    assert "站点头部" not in text and "页脚版权" not in text
    assert "-99℃" not in text  # script 数值不混入可见正文

    numbers = web_search.extract_numbers(text)
    assert "-1℃" in numbers and "-9℃" in numbers, numbers
    assert "4-5级" in numbers, numbers
    assert web_search.extract_numbers("最高/最低 -1/-9℃") == ["-1/-9℃"]
    assert "48%" in numbers and "-5级" not in numbers  # 区间不误读
    assert web_search.extract_numbers("2026年12月19日 第3页") == []

    excerpt = web_search.extract_excerpt(text, "示例城市天气")
    assert "-1℃" in excerpt and "19日" in excerpt, excerpt
    assert web_search.extract_excerpt("", "示例城市天气") == ""

    result = {"title": "示例城市天气预报", "snippet": "摘要无数值",
              "url": "https://example.com/weather"}
    web_search.enrich_result_with_page(
        result, "示例城市天气", fetch=lambda url, timeout: PAGE_SAMPLE)
    assert "-9℃" in result["page_excerpt"], result
    assert result["numbers"] and "page_fetch_error" not in result

    def boom(url, timeout):
        raise OSError("connection reset")

    result2 = {"title": "x", "snippet": "y", "url": "https://example.com/a"}
    web_search.enrich_result_with_page(result2, "示例城市天气", fetch=boom)
    assert result2["page_excerpt"] == "" and result2["numbers"] == []
    assert "OSError" in result2["page_fetch_error"]  # 降级不崩

    # JS 渲染站: 可见文本无数值, 从 script 内嵌数据兜底捞温度
    js_page = ('<html><body><div id="app">加载中</div>'
               '<script>window.DATA={"temp":"-3℃","city":"示例城市"}</script>'
               "</body></html>")
    result3 = {"title": "x", "snippet": "y", "url": "https://example.com/js"}
    web_search.enrich_result_with_page(
        result3, "示例城市天气", fetch=lambda url, timeout: js_page)
    assert "-3℃" in result3["numbers"], result3
    print("PASS page extraction: 正文/片段/数值/降级/script兜底")


def test_relevance_gate_and_retry():
    junk = [{"title": "蒙古国人口", "snippet": "人口统计",
             "url": "https://zh.wikipedia.org/wiki/x"},
            {"title": "示例城市市_百度百科", "snippet": "示例城市天气晴",
             "url": "https://baike.baidu.com/item/x"},
            {"title": "示例城市市人民政府", "snippet": "示例城市市新闻",
             "url": "https://www.dl.gov.cn/"}]
    assert web_search.filter_relevant(junk, "示例城市天气") == []
    good = [{"title": "示例城市天气预报", "snippet": "今日天气",
             "url": "https://www.weather.com.cn/weather/101070201.shtml"}]
    assert web_search.filter_relevant(good, "示例城市天气") == good

    # Bing 先投毒无关结果, 重试后给真结果 -> 应拿到真结果
    junk_page = ('<li class="b_algo"><h2><a href="https://example.org/m">'
                 "蒙古国人口</a></h2><p>人口</p></li>")
    calls = {"n": 0}

    def flaky_fetch(url, timeout):
        if "bing.com/search" in url:
            calls["n"] += 1
            return junk_page if calls["n"] == 1 else _bing_sample()
        return PAGE_SAMPLE  # 正文页

    status = web_search.search_with_status(
        "示例城市天气", engines=("bing",), fetch=flaky_fetch)
    assert status["ok"] and calls["n"] == 2, (status, calls)
    assert status["results"][0]["numbers"], status["results"][0]

    status = web_search.search_with_status(
        "示例城市天气", engines=("bing",),
        fetch=lambda url, timeout: junk_page)
    assert not status["ok"]
    assert status["errors"][0]["error"] == "irrelevant_results", status
    print("PASS relevance: 无关/百度过滤, Bing 投毒重试, 全无关结构化失败")


def test_citation_fallback():
    results = FAKE_STATUS["results"]
    text, mode, urls = run_mod.ensure_citations(
        "示例城市今天晴，-1℃/-9℃[1]。\n来源：[1] "
        "https://www.weather.com.cn/weather/101070201.shtml", results)
    assert mode == "model" and "来源：" in text

    text, mode, urls = run_mod.ensure_citations("示例城市今天晴，很冷。", results)
    assert mode == "appended"
    assert text.endswith(
        "来源：[1] https://www.weather.com.cn/weather/101070201.shtml "
        "[2] https://www.tianqi.com/example-city/"), text

    # 只有编号没 URL / 只有 URL 没编号, 都算没引全 -> 追加
    _t, mode, _u = run_mod.ensure_citations("示例城市晴[1]。", results)
    assert mode == "appended"
    _t, mode, _u = run_mod.ensure_citations(
        "见 https://www.tianqi.com/example-city/", results)
    assert mode == "appended"

    text, mode, urls = run_mod.ensure_citations("你好。", [])
    assert (text, mode, urls) == ("你好。", "none", [])

    # 全链路: 假生成器不带引用 -> 程序兜底追加并标注 appended
    manifest = entity_setup.load_manifest(os.path.join(TMP, "entity_store2"))
    mem = LayeredMemory(os.path.join(TMP, "citation_memory"))
    orig = run_mod.generate_answer
    run_mod.generate_answer = lambda *a, **k: "示例城市今天晴，最高 -1℃。"
    try:
        answer, info = run_mod.answer_question_with_citation(
            "今天示例城市天气怎么样？", None, None, mem, manifest,
            search_mode="auto",
            search_fn=lambda q, n: dict(FAKE_STATUS, query=q))
    finally:
        run_mod.generate_answer = orig
    assert info["citation_mode"] == "appended", info
    assert "来源：[1] https://www.weather.com.cn" in answer
    assert len(info["source_urls"]) == 2
    print("PASS citation: model/appended/none 三态 + 生成后程序兜底")


if __name__ == "__main__":
    try:
        test_parsers()
        test_fallback_and_structured_error()
        test_page_extraction()
        test_relevance_gate_and_retry()
        mem = test_web_memory_accounting()
        test_web_excluded_from_self_learn(mem)
        test_run_trigger_and_prompt()
        test_citation_fallback()
        print("ALL PASS: ADNL 联网搜索工具层验收 (离线)")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
