import React, { useState } from 'react';
import { CopyIcon } from './Icons';

interface CodeBlockProps {
  lang: string;
  code: string;
}

const TOKEN_RE =
  /(\/\/[^\n]*|#[^\n]*|\/\*[\s\S]*?\*\/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|\b(?:const|let|var|function|return|if|else|for|while|switch|case|break|continue|struct|class|namespace|template|typename|using|auto|void|bool|int|uint32_t|uint64_t|float|double|size_t|std|import|export|from|async|await|def|None|True|False|true|false|null|nullptr)\b|\b0x[0-9a-fA-F]+\b|\b\d+(?:\.\d+)?\b)/g;

function highlightLine(line: string, lang: string): React.ReactNode[] {
  if (lang === 'sovereign-tool' || lang === 'text' || lang === 'plain') {
    return [line];
  }
  const out: React.ReactNode[] = [];
  let lastIdx = 0;
  TOKEN_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  let k = 0;
  while ((m = TOKEN_RE.exec(line)) !== null) {
    if (m.index > lastIdx) {
      out.push(line.slice(lastIdx, m.index));
    }
    const tok = m[0];
    let cls = 'tok-num';
    if (tok.startsWith('//') || tok.startsWith('/*') || (tok.startsWith('#') && lang === 'python')) {
      cls = 'tok-comment';
    } else if (tok.startsWith('#')) {
      cls = 'tok-macro';
    } else if (tok.startsWith('"') || tok.startsWith("'") || tok.startsWith('`')) {
      cls = 'tok-str';
    } else if (/^[A-Za-z_]/.test(tok)) {
      cls = 'tok-kw';
    }
    out.push(
      <span key={k++} className={cls}>
        {tok}
      </span>
    );
    lastIdx = m.index + tok.length;
  }
  if (lastIdx < line.length) {
    out.push(line.slice(lastIdx));
  }
  return out;
}

const CodeBlock: React.FC<CodeBlockProps> = ({ lang, code }) => {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1400);
    } catch {
      // ignore clipboard restrictions
    }
  };

  if (lang === 'sovereign-tool') {
    return (
      <div className="tool-trace-block">
        <div className="tool-trace-header">
          <span className="tool-trace-tag">TOOL OUTPUT</span>
          <button type="button" className="code-copy-btn" onClick={handleCopy}>
            <CopyIcon size={12} />
            <span>{copied ? 'Copied' : 'Copy'}</span>
          </button>
        </div>
        <pre className="tool-trace-body">
          <code>{code}</code>
        </pre>
      </div>
    );
  }

  const lines = code.split('\n');
  return (
    <div className="code-block">
      <div className="code-block-header">
        <span className="code-lang">{lang || 'plain'}</span>
        <span className="code-lines">{lines.length} ln</span>
        <button type="button" className="code-copy-btn" onClick={handleCopy}>
          <CopyIcon size={12} />
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>
      </div>
      <pre className="code-block-pre">
        <code>
          {lines.map((ln, idx) => (
            <span key={idx} className="code-line">
              {highlightLine(ln, lang)}
              {idx < lines.length - 1 ? '\n' : ''}
            </span>
          ))}
        </code>
      </pre>
    </div>
  );
};

function renderInline(text: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  const inlineRe = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\[[^\]]+\]\([^)]+\))/g;
  let last = 0;
  let m: RegExpExecArray | null;
  let k = 0;

  while ((m = inlineRe.exec(text)) !== null) {
    if (m.index > last) {
      nodes.push(text.slice(last, m.index));
    }
    const seg = m[0];
    if (seg.startsWith('`') && seg.endsWith('`')) {
      nodes.push(
        <code key={k++} className="inline-code">
          {seg.slice(1, -1)}
        </code>
      );
    } else if (seg.startsWith('**') && seg.endsWith('**')) {
      nodes.push(<strong key={k++}>{renderInline(seg.slice(2, -2))}</strong>);
    } else if (seg.startsWith('*') && seg.endsWith('*')) {
      nodes.push(<em key={k++}>{renderInline(seg.slice(1, -1))}</em>);
    } else if (seg.startsWith('[')) {
      const linkMatch = /^\[([^\]]+)\]\(([^)]+)\)$/.exec(seg);
      if (linkMatch) {
        const [, label, href] = linkMatch;
        const cleanHref = href.trim();
        if (/^https?:\/\//i.test(cleanHref)) {
          nodes.push(
            <a key={k++} href={cleanHref} target="_blank" rel="noreferrer noopener" className="md-link">
              {label}
            </a>
          );
        } else {
          nodes.push(label);
        }
      } else {
        nodes.push(seg);
      }
    }
    last = m.index + seg.length;
  }
  if (last < text.length) {
    nodes.push(text.slice(last));
  }
  return nodes;
}

type MdBlock =
  | { kind: 'code'; lang: string; code: string }
  | { kind: 'heading'; level: number; text: string }
  | { kind: 'hr' }
  | { kind: 'quote'; lines: string[] }
  | { kind: 'list'; ordered: boolean; items: string[] }
  | { kind: 'table'; headers: string[]; rows: string[][] }
  | { kind: 'para'; lines: string[] };

function parseBlocks(src: string): MdBlock[] {
  const normalized = src.replace(/\r\n/g, '\n');
  const lines = normalized.split('\n');
  const blocks: MdBlock[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Fenced code block (handle incomplete streaming fence gracefully)
    const fence = /^```([A-Za-z0-9_-]*)\s*$/.exec(line);
    if (fence) {
      const lang = (fence[1] || 'plain').toLowerCase();
      const codeLines: string[] = [];
      i++;
      while (i < lines.length && !/^```\s*$/.test(lines[i])) {
        codeLines.push(lines[i]);
        i++;
      }
      if (i < lines.length && /^```\s*$/.test(lines[i])) i++;
      blocks.push({ kind: 'code', lang, code: codeLines.join('\n') });
      continue;
    }

    if (!line.trim()) {
      i++;
      continue;
    }

    if (/^---+$|^\*\*\*+$/.test(line.trim())) {
      blocks.push({ kind: 'hr' });
      i++;
      continue;
    }

    const hd = /^(#{1,4})\s+(.+)$/.exec(line);
    if (hd) {
      blocks.push({ kind: 'heading', level: hd[1].length, text: hd[2] });
      i++;
      continue;
    }

    // Markdown table
    if (
      line.includes('|') &&
      i + 1 < lines.length &&
      /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])
    ) {
      const parseCells = (row: string) =>
        row
          .trim()
          .replace(/^\|/, '')
          .replace(/\|$/, '')
          .split('|')
          .map((c) => c.trim());
      const headers = parseCells(line);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].includes('|') && lines[i].trim() !== '') {
        rows.push(parseCells(lines[i]));
        i++;
      }
      blocks.push({ kind: 'table', headers, rows });
      continue;
    }

    if (line.trimStart().startsWith('>')) {
      const qLines: string[] = [];
      while (i < lines.length && lines[i].trimStart().startsWith('>')) {
        qLines.push(lines[i].replace(/^\s*>\s?/, ''));
        i++;
      }
      blocks.push({ kind: 'quote', lines: qLines });
      continue;
    }

    const ulMatch = /^\s*[-*+]\s+(.+)$/.exec(line);
    if (ulMatch) {
      const items: string[] = [];
      while (i < lines.length) {
        const m = /^\s*[-*+]\s+(.+)$/.exec(lines[i]);
        if (!m) break;
        items.push(m[1]);
        i++;
      }
      blocks.push({ kind: 'list', ordered: false, items });
      continue;
    }

    const olMatch = /^\s*\d+\.\s+(.+)$/.exec(line);
    if (olMatch) {
      const items: string[] = [];
      while (i < lines.length) {
        const m = /^\s*\d+\.\s+(.+)$/.exec(lines[i]);
        if (!m) break;
        items.push(m[1]);
        i++;
      }
      blocks.push({ kind: 'list', ordered: true, items });
      continue;
    }

    const pLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() !== '' &&
      !/^```/.test(lines[i]) &&
      !/^(#{1,4})\s+/.test(lines[i]) &&
      !/^\s*[-*+]\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i]) &&
      !lines[i].trimStart().startsWith('>') &&
      !/^---+$/.test(lines[i].trim())
    ) {
      pLines.push(lines[i]);
      i++;
    }
    if (pLines.length > 0) {
      blocks.push({ kind: 'para', lines: pLines });
    } else {
      i++;
    }
  }
  return blocks;
}

export const MarkdownRenderer: React.FC<{ content: string }> = React.memo(({ content }) => {
  const blocks = parseBlocks(content);
  return (
    <div className="md-root">
      {blocks.map((b, idx) => {
        switch (b.kind) {
          case 'code':
            return <CodeBlock key={idx} lang={b.lang} code={b.code} />;
          case 'hr':
            return <hr key={idx} className="md-hr" />;
          case 'heading': {
            const Tag = `h${Math.min(4, b.level)}` as 'h1' | 'h2' | 'h3' | 'h4';
            return (
              <Tag key={idx} className={`md-h md-h${b.level}`}>
                {renderInline(b.text)}
              </Tag>
            );
          }
          case 'quote': {
            const joined = b.lines.join('\n');
            const isAction = joined.includes('Native Action:');
            return (
              <blockquote key={idx} className={isAction ? 'md-native-action' : 'md-quote'}>
                {b.lines.map((ln, j) => (
                  <div key={j}>{renderInline(ln.replace(/^⚡\s*/, ''))}</div>
                ))}
              </blockquote>
            );
          }
          case 'list':
            return b.ordered ? (
              <ol key={idx} className="md-list">
                {b.items.map((it, j) => (
                  <li key={j}>{renderInline(it)}</li>
                ))}
              </ol>
            ) : (
              <ul key={idx} className="md-list">
                {b.items.map((it, j) => (
                  <li key={j}>{renderInline(it)}</li>
                ))}
              </ul>
            );
          case 'table':
            return (
              <div key={idx} className="md-table-wrap">
                <table className="md-table">
                  <thead>
                    <tr>
                      {b.headers.map((h, j) => (
                        <th key={j}>{renderInline(h)}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {b.rows.map((r, ri) => (
                      <tr key={ri}>
                        {r.map((cell, ci) => (
                          <td key={ci}>{renderInline(cell)}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );
          case 'para':
            return (
              <p key={idx} className="md-p">
                {b.lines.map((ln, j) => (
                  <React.Fragment key={j}>
                    {renderInline(ln)}
                    {j < b.lines.length - 1 ? <br /> : null}
                  </React.Fragment>
                ))}
              </p>
            );
        }
      })}
    </div>
  );
});
