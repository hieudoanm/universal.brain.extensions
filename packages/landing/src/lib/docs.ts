import hljs from 'highlight.js/lib/common';
import { marked } from 'marked';
import type { Tokens } from 'marked';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';

const DOCS_DIR = path.join(process.cwd(), 'md', 'docs');
const REPO_BLOB =
  'https://github.com/hieudoanm/universal.brain.extensions/blob/master';
// Must match basePath in next.config.ts (GitHub Pages project site).
// Used in raw HTML hrefs, so basePath is not applied automatically.
const BASE_PATH =
  process.env.NODE_ENV === 'production' ? '/universal.brain.extensions' : '';

const escapeHtml = (s: string): string =>
  s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');

// Fenced code blocks get highlight.js spans at build time; token colors come
// from globals.css (code blocks keep the fixed dark pre background).
marked.use({
  renderer: {
    code({ text, lang }: Tokens.Code): string {
      const language = lang && hljs.getLanguage(lang) ? lang : null;
      const value = language
        ? hljs.highlight(text, { language }).value
        : escapeHtml(text);
      return `<pre><code${language ? ` class="language-${language}"` : ''}>${value}</code></pre>`;
    },
  },
});

export interface DocHeading {
  /** Anchor id added by addHeadingIds */
  id: string;
  /** Heading text with HTML tags stripped */
  text: string;
  /** Heading level 1–6 */
  level: number;
}

export interface DocPage {
  /** URL slug, e.g. "spec/overview"; "" for docs/README.md */
  slug: string;
  /** Top-level section: spec | "" */
  section: string;
  /** Display title from frontmatter or the first `# ` heading */
  title: string;
  /** Rendered HTML */
  html: string;
  /** h2+ headings for the "On this page" TOC */
  toc: DocHeading[];
  /** Plain text (tags stripped) for full-text search */
  text: string;
}

const walk = (dir: string, prefix: string, out: string[]): void => {
  for (const entry of readdirSync(dir)) {
    const full = path.join(dir, entry);
    if (statSync(full).isDirectory()) {
      walk(full, prefix ? `${prefix}/${entry}` : entry, out);
    } else if (entry.endsWith('.md')) {
      out.push(prefix ? `${prefix}/${entry}` : entry);
    }
  }
};

const slugFor = (file: string): string => {
  if (file === 'README.md') return '';
  if (file.endsWith('/README.md')) {
    return file.slice(0, -'/README.md'.length);
  }
  return file.replace(/\.md$/, '');
};

interface Frontmatter {
  title?: string;
  order: number;
  body: string;
}

const FRONTMATTER = /^---\r?\n([\s\S]*?)\r?\n---\r?\n?/;

const parseFrontmatter = (markdown: string): Frontmatter => {
  const m = markdown.match(FRONTMATTER);
  if (!m) return { order: 999, body: markdown };
  const meta = m[1];
  const title = meta
    .match(/^title:\s*(.+)$/m)?.[1]
    .trim()
    .replace(/^(['"])(.*)\1$/, '$2');
  const order = Number(meta.match(/^order:\s*(\d+)/m)?.[1] ?? 999);
  return { title, order, body: markdown.slice(m[0].length) };
};

const titleFor = (fm: Frontmatter, markdown: string, file: string): string => {
  if (fm.title) return fm.title;
  const m = fm.body.match(/^#\s+(.+)$/m);
  return m ? m[1].trim() : file;
};

/** Resolve a relative `.md` href against the current doc's directory. */
const resolveHref = (href: string, fromSlug: string): string => {
  const [filePart, anchor] = href.split('#');
  const fromDir = fromSlug ? fromSlug.split('/').slice(0, -1) : [];
  const targetParts = filePart.split('/');
  const stack = [...fromDir];
  let escaped = false;
  for (const part of targetParts) {
    if (part === '..') {
      if (stack.length === 0) escaped = true;
      else stack.pop();
    } else if (part !== '.' && part !== '') {
      stack.push(part);
    }
  }
  const suffix = anchor ? `#${anchor}` : '';
  if (escaped) {
    // Link escapes the docs tree — point at the repo blob.
    const repoPath = targetParts
      .filter((p) => p !== '..' && p !== '.' && p !== '')
      .join('/')
      .replace(/\.md$/, '');
    return `${REPO_BLOB}/${repoPath}${suffix}`;
  }
  const resolved = stack.join('/').replace(/\.md$/, '');
  const prefix = resolved
    ? `${BASE_PATH}/docs/${resolved}/`
    : `${BASE_PATH}/docs/`;
  return `${prefix}${suffix}`;
};

const rewriteLinks = (html: string, fromSlug: string): string => {
  return html.replace(
    /href="((?!https?:|\/|#)[^"]*?\.md(?:#[^"]*)?)"/g,
    (_m, href: string) => `href="${resolveHref(href, fromSlug)}"`
  );
};

/** GitHub-style heading slug: lowercase, spaces→dashes, drop punctuation. */
const slugify = (text: string): string => {
  return text
    .toLowerCase()
    .replace(/<[^>]+>/g, '')
    .replace(/\{#[^}]+\}/g, '')
    .replace(/[^\p{L}\p{N}\s_-]/gu, '')
    .trim()
    .replace(/[\s_]+/g, '-');
};

/** Add id attributes to h1–h6; strip `{#custom-id}` syntax if present. */
const addHeadingIds = (html: string): string => {
  const used = new Map<string, number>();
  return html.replace(
    /<h([1-6])>([\s\S]*?)<\/h\1>/g,
    (match, level: string, inner: string) => {
      const text = inner.replace(/\s*\{#[^}]+\}\s*$/, '');
      let id = slugify(text);
      const n = used.get(id) ?? 0;
      used.set(id, n + 1);
      if (n > 0) id = `${id}-${n}`;
      return `<h${level} id="${id}">${text}</h${level}>`;
    }
  );
};

const ALERT = /^\s*<p>\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*(<\/p>)?/;

const ALERT_STYLES: Record<string, string> = {
  note: 'border-l-info bg-info/10',
  tip: 'border-l-success bg-success/10',
  important: 'border-l-secondary bg-secondary/10',
  warning: 'border-l-warning bg-warning/10',
  caution: 'border-l-error bg-error/10',
};

const ALERT_BASE =
  'my-4 rounded-r-lg border border-l-4 border-base-300 px-4 py-3 text-sm [&_p]:my-1';

/** HTML → plain text for the search index. */
const toPlainText = (html: string): string => {
  return html
    .replace(/<script[\s\S]*?<\/script>/g, ' ')
    .replace(/<style[\s\S]*?<\/style>/g, ' ')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&(?:amp|lt|gt|quot|#39|nbsp);/g, (e) => {
      const entities: Record<string, string> = {
        '&amp;': '&',
        '&lt;': '<',
        '&gt;': '>',
        '&quot;': '"',
        '&#39;': "'",
        '&nbsp;': ' ',
      };
      return entities[e] ?? e;
    })
    .replace(/\s+/g, ' ')
    .trim();
};

/** Pull h2+ headings (with their ids) out of rendered HTML for the TOC. */
export const extractToc = (html: string): DocHeading[] => {
  const toc: DocHeading[] = [];
  for (const m of html.matchAll(/<h([1-6]) id="([^"]*)">([\s\S]*?)<\/h\1>/g)) {
    const level = Number(m[1]);
    if (level < 2) continue;
    toc.push({
      level,
      id: m[2],
      text: m[3].replace(/<[^>]+>/g, ''),
    });
  }
  return toc;
};

interface DocEntry extends DocPage {
  order: number;
}

// Directory-index pages (guides/README.md → slug "guides") resolve relative
// links against their directory, so pass a trailing-slash link slug.
const linkSlugFor = (file: string, slug: string): string =>
  file.endsWith('/README.md') ? `${slug}/` : slug;

/** Render a markdown body to HTML: links, heading ids, alerts, TOC-ready. */
export const renderBodyHtml = (body: string, linkSlug = ''): string => {
  const raw = marked.parse(body, { async: false }) as string;
  return rewriteAlerts(addHeadingIds(rewriteLinks(raw, linkSlug)));
};

export const getDocPages = (): DocPage[] => {
  const files: string[] = [];
  walk(DOCS_DIR, '', files);
  files.sort();
  const entries: DocEntry[] = files.map((file) => {
    const slug = slugFor(file);
    const markdown = readFileSync(path.join(DOCS_DIR, file), 'utf8');
    const fm = parseFrontmatter(markdown);
    const html = renderBodyHtml(fm.body, linkSlugFor(file, slug));
    return {
      slug,
      // Section = top-level folder of the source file. Slug-based grouping
      // breaks on section index pages (pipeline/README.md → slug "pipeline"
      // has no "/", but still belongs to the pipeline section).
      section: file.includes('/')
        ? (file.split('/')[0] ?? '')
        : slug === ''
          ? ''
          : 'spec',
      title: titleFor(fm, markdown, file),
      order: fm.order,
      html,
      toc: extractToc(html),
      text: toPlainText(html),
    };
  });
  entries.sort((a, b) => a.order - b.order || a.title.localeCompare(b.title));
  return entries.map((entry) => {
    const { order, ...page } = entry;
    void order;
    return page;
  });
};

/** Convert `> [!KIND]` blockquotes into styled alert boxes. */
const rewriteAlerts = (html: string): string => {
  return html.replace(
    /<blockquote>([\s\S]*?)<\/blockquote>/g,
    (match, inner: string) => {
      const m = inner.match(ALERT);
      if (!m) return match;
      const body = inner.slice(m[0].length);
      const open = m[2] ? '' : '<p>';
      const kind = m[1].toLowerCase();
      return `<aside class="${ALERT_BASE} ${ALERT_STYLES[kind] ?? ''}">${open}${body}</aside>`;
    }
  );
};

export { DOC_SECTIONS, sectionLabel } from './sections';
