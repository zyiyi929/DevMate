# scripts/build_corpus.py
# 抓取公开技术文档，生成可评测的知识库语料
#
# 用法（项目根目录执行）：
#   python scripts/build_corpus.py            # 下载缺失的文档
#   python scripts/build_corpus.py --force    # 重新下载覆盖
#   python scripts/build_corpus.py --list     # 只列出计划抓取的文档
#
# 说明：
#   - 只用标准库（urllib + html.parser），不引入新依赖
#   - 目标是 Sphinx 生成的文档页面（Python 官方中文教程），正文位于 role="main" 的 div 中
#   - 保存为 data/documents/<slug>.md，首行标注来源 URL，便于检索结果回溯

import argparse
import html
import re
import sys
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "documents"

BASE_URL = "https://docs.python.org/zh-cn/3/tutorial/"

# 选取与日常开发问答最相关的章节
PAGES = [
    ("py_tutorial_introduction", "introduction.html", "Python 教程：课前甜点"),
    ("py_tutorial_controlflow", "controlflow.html", "Python 教程：更多控制流工具"),
    ("py_tutorial_datastructures", "datastructures.html", "Python 教程：数据结构"),
    ("py_tutorial_modules", "modules.html", "Python 教程：模块"),
    ("py_tutorial_inputoutput", "inputoutput.html", "Python 教程：输入与输出"),
    ("py_tutorial_errors", "errors.html", "Python 教程：错误和异常"),
    ("py_tutorial_classes", "classes.html", "Python 教程：类"),
    ("py_tutorial_stdlib", "stdlib.html", "Python 教程：标准库概览"),
    ("py_tutorial_stdlib2", "stdlib2.html", "Python 教程：标准库概览第二部分"),
    ("py_tutorial_venv", "venv.html", "Python 教程：虚拟环境和包"),
]


class MainContentParser(HTMLParser):
    """只抽取 <div role="main"> 内部的文本，丢掉导航、侧边栏、脚本。"""

    SKIP_TAGS = {"script", "style", "nav", "header", "footer"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.depth = 0
        self.capture_depth = None
        self.parts = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)

        if tag in self.SKIP_TAGS:
            self.skip_depth += 1
            return

        if tag == "div":
            self.depth += 1

            # 进入 Sphinx 的正文容器
            if self.capture_depth is None and attrs.get("role") == "main":
                self.capture_depth = self.depth

        if self.capture_depth is not None and self.skip_depth == 0:
            if tag in {"p", "div", "li", "h1", "h2", "h3", "h4", "pre", "tr", "br", "dt", "dd"}:
                self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP_TAGS:
            self.skip_depth = max(0, self.skip_depth - 1)
            return

        if tag == "div":
            if self.capture_depth is not None and self.depth == self.capture_depth:
                self.capture_depth = None
            self.depth = max(0, self.depth - 1)

    def handle_data(self, data):
        if self.capture_depth is not None and self.skip_depth == 0:
            self.parts.append(data)

    def text(self):
        raw = "".join(self.parts)

        # 合并空白行，保留段落结构
        lines = [re.sub(r"[ \t\u3000]+", " ", line).strip() for line in raw.splitlines()]
        lines = [line for line in lines if line]

        return "\n".join(lines)


def fetch_text(url: str, timeout: int = 30) -> str:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "DevMate-corpus-builder/1.0 (learning project)"}
    )

    with urllib.request.urlopen(request, timeout=timeout) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        raw = response.read().decode(charset, errors="ignore")

    parser = MainContentParser()
    parser.feed(raw)

    return parser.text()


def main():
    parser = argparse.ArgumentParser(description="抓取技术文档生成知识库语料")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的文档")
    parser.add_argument("--list", action="store_true", help="只列出计划抓取的文档")
    args = parser.parse_args()

    if args.list:
        for slug, _, title in PAGES:
            print(f"{slug:<32} {title}")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_chars = 0
    created = 0
    skipped = 0

    for slug, filename, title in PAGES:

        target = OUTPUT_DIR / f"{slug}.md"

        if target.exists() and not args.force:
            print(f"跳过（已存在）：{target.name}")
            skipped += 1
            continue

        url = BASE_URL + filename

        try:
            text = fetch_text(url)
        except Exception as error:
            print(f"抓取失败：{url} -> {error}", file=sys.stderr)
            continue

        if len(text) < 500:
            print(f"抓取内容过短，已丢弃：{url}（{len(text)} 字符）", file=sys.stderr)
            continue

        content = (
            f"# {title}\n\n"
            f"> 来源：{url}\n"
            f"> 说明：本文档由 scripts/build_corpus.py 抓取自 Python 官方中文教程，仅用于本地知识库评测。\n\n"
            f"{html.unescape(text)}\n"
        )

        target.write_text(content, encoding="utf-8")

        total_chars += len(content)
        created += 1

        print(f"已保存：{target.name}（{len(content)} 字符）")

    print("\n" + "=" * 50)
    print(f"新增 {created} 篇，跳过 {skipped} 篇，共写入 {total_chars} 字符")
    print(f"语料目录：{OUTPUT_DIR}")
    print("下一步：python build_knowledge_base.py 重建向量库")


if __name__ == "__main__":
    main()
