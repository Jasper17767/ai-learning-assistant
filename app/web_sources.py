import hashlib
import io
import ipaddress
import re
import socket
from datetime import datetime, timezone
from urllib.parse import urlencode, urljoin, urlsplit, urlunsplit
from xml.etree import ElementTree

import requests
from lxml import html
from pypdf import PdfReader
from .research_budget import current_budget


OFFICIAL_HOSTS = {
    'arxiv.org', 'proceedings.mlr.press', 'proceedings.neurips.cc', 'papers.nips.cc',
    "pytorch.org", "docs.pytorch.org", "scikit-learn.org", "numpy.org",
    "pandas.pydata.org", "docs.python.org", "d2l.ai", "zh.d2l.ai",
    "tensorflow.org", "www.tensorflow.org", "keras.io", "sqlite.org",
    "www.sqlite.org", "fastapi.tiangolo.com", "flask.palletsprojects.com",
    "developer.mozilla.org", "vuejs.org", "react.dev", "ocw.mit.edu",
    "cs231n.github.io", "www.cs.cornell.edu", "www.statlearning.com",
    "docs.sqlalchemy.org", "sqlmodel.tiangolo.com", "httpwg.org", "www.rfc-editor.org",
}

COURSE_LIBRARY = [
    ("pytorch torch neural tensor 张量", "PyTorch 张量基础", "https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html"),
    ("pytorch torch neural autograd gradient backpropagation 神经 梯度 反向", "PyTorch 自动微分与反向传播", "https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html"),
    ("pytorch torch optimization loss training 梯度 损失 训练", "PyTorch 损失与优化", "https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html"),
    ("segmentation mask pixel 语义分割 掩膜 图像分割", "D2L 语义分割与数据集", "https://zh.d2l.ai/chapter_computer-vision/semantic-segmentation-and-dataset.html"),
    ("segmentation mask 分割", "TensorFlow 图像分割", "https://www.tensorflow.org/tutorials/images/segmentation"),
    ("图像 像素 识别 通道 张量 image pixel", "PyTorch 张量与图像", "https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html"),
    ("cnn convolution neural pytorch 卷积", "D2L LeNet卷积神经网络", "https://zh.d2l.ai/chapter_convolutional-neural-networks/lenet.html"),
    ("convolution cnn 卷积", "D2L 卷积的定义与机制", "https://zh.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html"),
    ("pooling cnn 池化 汇聚", "D2L 池化", "https://zh.d2l.ai/chapter_convolutional-neural-networks/pooling.html"),
    ("overfit generalization validation model 过拟合 泛化", "D2L 泛化与数据划分", "https://zh.d2l.ai/chapter_linear-regression/generalization.html"),
    ("sklearn scikit classification regression features iris 分类 回归 鸢尾", "scikit-learn 机器学习入门", "https://scikit-learn.org/stable/getting_started.html"),
    ("sklearn scikit data leakage preprocessing pipeline 泄漏 标准化 流水线", "scikit-learn 数据泄漏与常见陷阱", "https://scikit-learn.org/stable/common_pitfalls.html"),
    ("sklearn scikit validation split test 交叉 验证 划分", "scikit-learn 交叉验证与数据划分", "https://scikit-learn.org/stable/modules/cross_validation.html"),
    ("sklearn scikit iris tree classification 鸢尾 决策树 分类", "scikit-learn 决策树", "https://scikit-learn.org/stable/modules/tree.html"),
    ("sklearn scikit linear regression house housing 回归 房价", "scikit-learn 线性回归", "https://scikit-learn.org/stable/modules/linear_model.html"),
    ("sklearn scikit linear regression numerical features target housing 回归 房价 特征 目标", "scikit-learn 数值特征与连续目标的线性回归实例", "https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html"),
    ("sklearn scikit california housing numerical features target regression 房价 连续 数值", "scikit-learn 房价数据集与特征目标", "https://scikit-learn.org/stable/modules/real_world_datasets.html"),
    ("sklearn scikit text tf-idf bag words 文本 分词 词袋", "scikit-learn 文本分类教程", "https://scikit-learn.org/stable/tutorial/text_analytics/working_with_text_data.html"),
    ("sklearn scikit tf-idf sparse text 词袋 文本 稀疏", "scikit-learn 文本特征提取", "https://scikit-learn.org/stable/modules/feature_extraction.html"),
    ("precision recall f1 accuracy mse evaluation 分类 回归 评价 准确率 均方", "scikit-learn 评价指标", "https://scikit-learn.org/stable/modules/model_evaluation.html"),
    ("fastapi sqlite sqlmodel session crud 主键 数据库 会话 事务", "FastAPI SQL数据库完整教程", "https://fastapi.tiangolo.com/tutorial/sql-databases/"),
    ("fastapi validation pydantic request 校验 请求", "FastAPI 请求体与校验", "https://fastapi.tiangolo.com/tutorial/body/"),
    ("fastapi test pytest 接口 测试", "FastAPI 接口测试", "https://fastapi.tiangolo.com/tutorial/testing/"),
    ("http method rest crud 请求 方法 路由", "MDN HTTP请求方法", "https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Methods"),
    ("http status code 状态码", "MDN HTTP响应状态码", "https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Status"),
    ("sqlite transaction commit rollback sql 事务 提交 回滚", "SQLite事务语义", "https://sqlite.org/lang_transaction.html"),
    ("sqlalchemy session transaction commit rollback 会话 事务 提交 回滚", "SQLAlchemy会话与事务基础", "https://docs.sqlalchemy.org/en/20/orm/session_basics.html"),
    ("sqlmodel relationship foreign key relational 关系 模型 外键", "SQLModel关系数据模型", "https://sqlmodel.tiangolo.com/tutorial/relationship-attributes/define-relationships-attributes/"),
]


def library_search(query):
    query = query.casefold()
    ranked = sorted(((sum(token in query for token in terms.split()), title, url) for terms, title, url in COURSE_LIBRARY), reverse=True)
    return [{"title": title, "url": url, "discovery": "curated_primary_directory",
             "verified": False} for score, title, url in ranked if score > 0][:8]


def checked_url(value):
    parts = urlsplit(value)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password:
        raise ValueError("仅接受公开 HTTP(S) 网页")
    if parts.port not in {None, 80, 443}:
        raise ValueError("网页端口不受支持")
    addresses = socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80), type=socket.SOCK_STREAM)
    if not addresses or any(not ipaddress.ip_address(address[4][0]).is_global for address in addresses):
        raise ValueError("不能抓取本机或内网地址")
    return urlunsplit((parts.scheme, parts.netloc.lower(), parts.path or "/", parts.query, ""))


def download(url, limit=2_000_000, headers=None, session=None, read_timeout=22):
    origin = urlsplit(url).hostname
    for attempt in range(5):
        url = checked_url(url)
        request_headers = {"User-Agent": "AILearningAssistant/1.0 (educational source verification)", **(headers or {})}
        if urlsplit(url).hostname != origin:
            request_headers.pop("Authorization", None)
        request = session.get if session is not None else requests.get
        budget = current_budget()
        remaining = budget.remaining() if budget else 120
        with request(url, timeout=(min(8, read_timeout, remaining), min(read_timeout, remaining)), stream=True, allow_redirects=False,
                          headers=request_headers) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers["Location"])
                continue
            try:
                response.raise_for_status()
            except requests.HTTPError as error:
                # Preserve a bounded error body before the streaming response is closed.
                try:
                    error.response_body = response.raw.read(8192).decode('utf-8', errors='replace')
                except (OSError, requests.RequestException):
                    error.response_body = ''
                raise
            blocks, size = [], 0
            for block in response.iter_content(32768):
                if budget:
                    budget.remaining()
                size += len(block)
                if size > limit:
                    raise ValueError("网页超过下载上限")
                blocks.append(block)
            return url, b"".join(blocks), response.headers.get("Content-Type", "")
    raise ValueError("网页重定向次数过多")


def search_web(query):
    url = "https://www.bing.com/search?" + urlencode({"q": query, "format": "rss", "setlang": "en-US", "cc": "US"})
    _, raw, _ = download(url, limit=500_000)
    root = ElementTree.fromstring(raw)
    results = [{"title": item.findtext("title", ""), "url": item.findtext("link", ""),
                "snippet": item.findtext("description", "")[:500], "discovery": "bing_rss"} for item in root.findall(".//item")[:8]]
    return library_search(query) + results


def read_page(url):
    final, raw, content_type = download(url)
    if not any(kind in content_type for kind in ('html', 'text/plain', 'application/pdf')):
        raise ValueError("当前联网资料支持 HTML、PDF 或纯文本网页")
    links = []
    if 'application/pdf' in content_type:
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted or len(reader.pages) > 40:
            raise ValueError('PDF 加密或超过40页完整阅读预算')
        text = ' '.join((page.extract_text() or '') for page in reader.pages)
        text = ' '.join(text.split())
        title = str((reader.metadata or {}).get('/Title') or final.rsplit('/', 1)[-1])[:240]
    elif "html" in content_type:
        tree = html.fromstring(raw)
        title = " ".join(" ".join(tree.xpath("//title/text()")).split())[:240]
        if re.search(r"page not found|404 not found|access denied|captcha", title, re.I):
            raise ValueError("网页是错误或验证页面，不能作为教学资料")
        candidates = tree.xpath("//article | //main | //*[@role='main']")
        body = candidates[0] if candidates else tree
        for element in body.xpath(".//script | .//style | .//nav | .//footer | .//header | .//aside"):
            element.drop_tree()
        for anchor in body.xpath(".//a[@href]"):
            target = urljoin(final, anchor.get("href"))
            label = " ".join(anchor.text_content().split())
            if label and target.startswith("https://") and urlsplit(target).hostname == urlsplit(final).hostname:
                links.append({"title": label[:100], "url": target.split("#")[0]})
        text = " ".join(body.text_content().split())
    else:
        title, text = final.rsplit("/", 1)[-1], " ".join(raw.decode("utf-8").split())
    if len(text) < 350:
        raise ValueError("网页缺少可验证的教学正文")
    host = urlsplit(final).hostname
    return {"url": final, "title": title, "host": host, "text": text,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "authority": "recognized_primary" if host in OFFICIAL_HOSTS or host.endswith((".edu", ".ac.uk")) else "requires_review",
            "links": list({item["url"]: item for item in links}.values())[:45]}
