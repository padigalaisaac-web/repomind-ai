import ast
import re
from dataclasses import dataclass
from pathlib import Path

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


@dataclass(frozen=True, slots=True)
class CodeChunk:
    """A single indexed slice of a repository file with 1-indexed line bounds."""

    file_path: str
    start_line: int
    end_line: int
    symbol_name: str | None
    content: str


def _slice_lines(lines: list[str], start_line: int, end_line: int) -> str:
    """Return newline-joined text for 1-indexed inclusive [start_line, end_line]."""
    return "\n".join(lines[start_line - 1 : end_line])


def _split_line_range(
    lines: list[str],
    file_path: str,
    start_line: int,
    end_line: int,
    symbol_name: str | None,
    max_lines: int,
    overlap_lines: int = 0,
) -> list[CodeChunk]:
    """Emit one or more CodeChunks for [start_line, end_line], trimming outer blank lines."""
    while start_line <= end_line and not lines[start_line - 1].strip():
        start_line += 1
    while end_line >= start_line and not lines[end_line - 1].strip():
        end_line -= 1

    if start_line > end_line:
        return []

    total = end_line - start_line + 1
    if max_lines <= 0 or total <= max_lines:
        return [
            CodeChunk(
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
                symbol_name=symbol_name,
                content=_slice_lines(lines, start_line, end_line),
            )
        ]

    step = max(1, max_lines - max(0, overlap_lines))
    chunks: list[CodeChunk] = []
    cursor = start_line
    while cursor <= end_line:
        window_end = min(end_line, cursor + max_lines - 1)
        content = _slice_lines(lines, cursor, window_end)
        if content.strip():
            chunks.append(
                CodeChunk(
                    file_path=file_path,
                    start_line=cursor,
                    end_line=window_end,
                    symbol_name=symbol_name,
                    content=content,
                )
            )
        if window_end == end_line:
            break
        cursor += step
    return chunks


def _node_span(node: ast.AST) -> tuple[int, int]:
    """Return 1-indexed (start_line, end_line) including decorators on an AST node."""
    decorators = getattr(node, "decorator_list", ())
    start_line = min((d.lineno for d in decorators), default=node.lineno)
    end_line = getattr(node, "end_lineno", None) or node.lineno
    return start_line, end_line


def _extract_class_chunks(
    node: ast.ClassDef,
    lines: list[str],
    file_path: str,
    max_lines: int,
) -> list[CodeChunk]:
    """Split a Python class into its header (if needed) and individual method chunks."""
    class_start, class_end = _node_span(node)
    methods = [
        item
        for item in node.body
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    if not methods:
        return _split_line_range(lines, file_path, class_start, class_end, node.name, max_lines)

    chunks: list[CodeChunk] = []
    first_method_start, _ = _node_span(methods[0])
    if first_method_start > class_start:
        chunks.extend(
            _split_line_range(
                lines,
                file_path,
                class_start,
                first_method_start - 1,
                node.name,
                max_lines,
            )
        )

    cursor = first_method_start
    for method in methods:
        m_start, m_end = _node_span(method)
        if m_start > cursor:
            chunks.extend(
                _split_line_range(
                    lines,
                    file_path,
                    cursor,
                    m_start - 1,
                    node.name,
                    max_lines,
                )
            )
        chunks.extend(
            _split_line_range(
                lines,
                file_path,
                m_start,
                m_end,
                f"{node.name}.{method.name}",
                max_lines,
            )
        )
        cursor = m_end + 1

    if cursor <= class_end:
        chunks.extend(
            _split_line_range(lines, file_path, cursor, class_end, node.name, max_lines)
        )

    return chunks


def chunk_python(content: str, file_path: str, max_lines: int = 200) -> list[CodeChunk]:
    """Chunk a Python file by top-level functions, classes/methods, and module gaps via ast."""
    if not content.strip():
        return []

    lines = content.splitlines()
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return chunk_text(content, file_path=file_path, max_lines=max_lines, overlap_lines=20)

    chunks: list[CodeChunk] = []
    cursor = 1

    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue

        start_line, end_line = _node_span(node)
        if start_line > cursor:
            chunks.extend(
                _split_line_range(lines, file_path, cursor, start_line - 1, None, max_lines)
            )

        if isinstance(node, ast.ClassDef):
            chunks.extend(_extract_class_chunks(node, lines, file_path, max_lines))
        else:
            chunks.extend(
                _split_line_range(lines, file_path, start_line, end_line, node.name, max_lines)
            )

        cursor = end_line + 1

    if cursor <= len(lines):
        chunks.extend(_split_line_range(lines, file_path, cursor, len(lines), None, max_lines))

    return chunks


def chunk_markdown(content: str, file_path: str, max_lines: int = 200) -> list[CodeChunk]:
    """Split a Markdown document by ATX headings while ignoring headings in fenced blocks."""
    if not content.strip():
        return []

    lines = content.splitlines()
    sections: list[tuple[int, str | None]] = []
    fence_char: str | None = None
    fence_len = 0

    for idx, line in enumerate(lines, start=1):
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence_char is None:
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                fence_char = None
                fence_len = 0
            continue

        if fence_char is not None:
            continue

        heading_match = _HEADING_RE.match(line)
        if heading_match:
            sections.append((idx, heading_match.group(2).strip()))

    if not sections:
        return _split_line_range(lines, file_path, 1, len(lines), None, max_lines)

    chunks: list[CodeChunk] = []
    first_heading_line = sections[0][0]
    if first_heading_line > 1:
        chunks.extend(
            _split_line_range(lines, file_path, 1, first_heading_line - 1, None, max_lines)
        )

    for i, (start_line, title) in enumerate(sections):
        end_line = sections[i + 1][0] - 1 if i + 1 < len(sections) else len(lines)
        chunks.extend(_split_line_range(lines, file_path, start_line, end_line, title, max_lines))

    return chunks


def chunk_text(
    content: str,
    file_path: str,
    max_lines: int = 120,
    overlap_lines: int = 20,
) -> list[CodeChunk]:
    """Chunk plain text or unsupported file types into overlapping line windows."""
    if not content.strip():
        return []

    lines = content.splitlines()
    return _split_line_range(
        lines,
        file_path,
        1,
        len(lines),
        symbol_name=None,
        max_lines=max_lines,
        overlap_lines=overlap_lines,
    )


def chunk_file(file_path: str | Path, content: str | None = None) -> list[CodeChunk]:
    """Dispatch chunking strategy based on file extension."""
    path_obj = Path(file_path)
    normalized_path = path_obj.as_posix()
    text = path_obj.read_text(encoding="utf-8") if content is None else content

    suffix = path_obj.suffix.lower()
    if suffix == ".py":
        return chunk_python(text, normalized_path)
    if suffix in {".md", ".markdown"}:
        return chunk_markdown(text, normalized_path)
    return chunk_text(text, normalized_path)
