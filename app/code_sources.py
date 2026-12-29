"""Bounded source views; notebook outputs never become teaching evidence."""
import hashlib
import json
from pathlib import PurePosixPath

SOURCE_BYTES = 160 * 1024
NOTEBOOK_BYTES = 8 * 1024 * 1024
DOCUMENT_BYTES = 256 * 1024
CASE_BYTES = 16 * 1024 * 1024
CODE_CHARACTERS = 28_000
CASE_CHARACTERS = 48_000
DOCUMENT_CHARACTERS = 12_000
CASE_DOCUMENT_CHARACTERS = 20_000
NORMALIZATION_VERSION = 'code-source-2'
README_NAMES = {'readme', 'readme.md', 'readme.rst', 'readme.txt'}
DEPENDENCY_NAMES = {'requirements.txt', 'pyproject.toml', 'package.json', 'environment.yml',
                    'setup.cfg', 'cargo.toml', 'go.mod', 'pom.xml', 'build.gradle'}


def is_document(path):
    return PurePosixPath(path).name.casefold() in README_NAMES | DEPENDENCY_NAMES


def transfer_limit(path):
    return NOTEBOOK_BYTES if path.endswith('.ipynb') else DOCUMENT_BYTES if is_document(path) else SOURCE_BYTES


def source_view(path, raw, url):
    text = raw.decode('utf-8-sig').replace('\r\n', '\n').replace('\r', '\n')
    metadata = {'path': path, 'url': url, 'sha256': hashlib.sha256(raw).hexdigest(),
                'raw_bytes': len(raw), 'normalization_version': NORMALIZATION_VERSION}
    markdown, cell_map = [], []
    if path.endswith('.ipynb'):
        notebook = json.loads(text)
        cells = notebook.get('cells') if isinstance(notebook, dict) else None
        if not isinstance(cells, list):
            raise ValueError('Notebook 缺少有效的单元列表')
        code, start, characters = [], 1, 0
        for index, cell in enumerate(cells):
            if not isinstance(cell, dict):
                raise ValueError('Notebook 单元格式无效')
            source = cell.get('source', [])
            if isinstance(source, list) and all(isinstance(line, str) for line in source):
                source = ''.join(source)
            if not isinstance(source, str):
                raise ValueError('Notebook 单元内容格式无效')
            source = source.replace('\r\n', '\n').replace('\r', '\n')
            if cell.get('cell_type') == 'code':
                characters += len(source) + (2 if code else 0)
                if characters > CODE_CHARACTERS:
                    raise ValueError('Notebook 代码超过完整阅读预算')
                code.append(source)
                end = start + source.count('\n')
                cell_map.append({'cell_index': index, 'start_line': start, 'end_line': end,
                                 'source_sha256': hashlib.sha256(source.encode()).hexdigest()})
                start = end + 2
            elif cell.get('cell_type') == 'markdown':
                markdown.append(source)
        text = '\n\n'.join(code)
    if not text.strip() or len(text) > CODE_CHARACTERS:
        raise ValueError('代码为空或超过完整阅读预算；改选更紧凑案例')
    result = {**metadata, 'content': text, 'line_numbering': 'joined_code_cells' if path.endswith('.ipynb') else 'source_file',
              'text_sha256': hashlib.sha256(text.encode()).hexdigest()}
    if cell_map:
        result['cell_map'] = cell_map
    notes = document_view(path, '\n\n'.join(markdown), metadata, 'notebook_markdown') if markdown else None
    return result, notes


def document_view(path, text, metadata, numbering='source_file', limit=DOCUMENT_CHARACTERS):
    content = text[:max(0, limit)]
    return {**metadata, 'path': path, 'content': content, 'line_numbering': numbering,
            'truncated': bool(metadata.get('truncated')) or len(content) < len(text), 'text_sha256': hashlib.sha256(content.encode()).hexdigest()}


def evidence_fragments(files):
    """Cover complete code once; models select IDs, while software supplies quotes/lines."""
    result = []
    for file in files:
        body = file['content']
        offset = 0
        while offset < len(body):
            end = min(offset + 600, len(body))
            boundary = body.rfind('\n', offset, end)
            if boundary > offset and end < len(body):
                end = boundary + 1
            quote = body[offset:end]
            result.append({'source_id': len(result) + 1, 'path': file['path'],
                           'start_line': body[:offset].count('\n') + 1,
                           'end_line': body[:end].count('\n') + (0 if quote.endswith('\n') else 1),
                           'quote': quote})
            offset = end
    return result
