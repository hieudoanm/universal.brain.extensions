import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';

import { extractToc, renderBodyHtml, type DocHeading } from './docs';

const BLOG_DIR = path.join(process.cwd(), 'md', 'blog');
// Must match basePath in next.config.ts (GitHub Pages project site).
const BASE_PATH =
  process.env.NODE_ENV === 'production' ? '/universal.brain.extensions' : '';

export interface Post {
  slug: string;
  title: string;
  description?: string;
  date?: string;
  author?: string;
  category?: string;
  tags: string[];
  order?: number;
  featured?: boolean;
  draft?: boolean;
  notebook?: string;
  toc: DocHeading[];
  dataProvenance?: string;
  acquisition?: string;
  modelExecution?: string;
  scientificStatus?: string;
  dataset?: { name?: string; source?: string; licence?: string };
  related: string[];
  readingTime: number;
  html: string;
}

interface Frontmatter {
  data: Record<string, string>;
  body: string;
}

const FRONTMATTER = /^---\r?\n([\s\S]*?)\r?\n---\r?\n?/;

const parseFrontmatter = (raw: string): Frontmatter => {
  const m = raw.match(FRONTMATTER);
  if (!m) return { data: {}, body: raw };
  const data: Record<string, string> = {};
  let key: string | undefined;
  for (const line of m[1].split('\n')) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    // Indented lines continue a folded scalar from the previous key.
    if (/^\s/.test(line) && key !== undefined) {
      data[key] = `${data[key]} ${trimmed}`;
      continue;
    }
    const idx = trimmed.indexOf(':');
    if (idx === -1) continue;
    key = trimmed.slice(0, idx).trim();
    data[key] = trimmed
      .slice(idx + 1)
      .trim()
      .replace(/^['"]|['"]$/g, '');
  }
  // Strip quotes left dangling by folded scalars (e.g. `key:\n  'text …'`).
  for (const [k, v] of Object.entries(data)) {
    data[k] = v.trim().replace(/^['"]/, '').replace(/['"]$/, '');
  }
  return { data, body: raw.slice(m[0].length) };
};

const parseTags = (value: string | undefined): string[] => {
  if (!value) return [];
  const trimmed = value.trim();
  const list =
    trimmed.startsWith('[') && trimmed.endsWith(']')
      ? trimmed.slice(1, -1).split(',')
      : trimmed.split(',');
  return [
    ...new Set(
      list
        .map((t) => t.trim().replace(/^['"]|['"]$/g, ''))
        .filter(Boolean)
        .map((t) => t.toLowerCase())
    ),
  ];
};

const WORDS_PER_MINUTE = 200;

const readingTime = (markdown: string): number => {
  const words = markdown
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/[#>*`\-[\]()!]/g, ' ')
    .split(/\s+/)
    .filter(Boolean).length;
  return Math.max(1, Math.round(words / WORDS_PER_MINUTE));
};

const readPost = (filePath: string): Post => {
  const slug = path.basename(filePath).replace(/\.md$/i, '');
  const { data, body: rawBody } = parseFrontmatter(
    readFileSync(filePath, 'utf8')
  );
  // The page renders the title itself — drop a leading `# ` heading so it
  // doesn't appear twice.
  const body = rawBody.replace(/^\s*#\s+[^\n]*\n+/, '');
  const order = data.order !== undefined ? Number(data.order) : undefined;
  // Markdown image paths are site-absolute; add basePath for Pages.
  const html = renderBodyHtml(body).replace(
    /src="\/images\//g,
    `src="${BASE_PATH}/images/`
  );
  return {
    slug,
    title:
      data.title?.trim() || rawBody.match(/^#\s+(.+)$/m)?.[1]?.trim() || slug,
    description: data.description,
    date: data.date,
    author: data.author,
    category: data.category,
    tags: parseTags(data.tags),
    order: order !== undefined && !Number.isNaN(order) ? order : undefined,
    featured: data.featured === 'true',
    draft: data.draft === 'true',
    notebook: data.notebook,
    dataProvenance: data.data_provenance,
    acquisition: data.acquisition,
    modelExecution: data.model_execution,
    scientificStatus: data.scientific_status,
    dataset: {
      name: data.dataset_name,
      source: data.dataset_source,
      licence: data.dataset_licence,
    },
    related: parseTags(data.relatedArticles),
    readingTime: readingTime(body),
    html,
    toc: extractToc(html),
  };
};

const walk = (dir: string, out: string[] = []): string[] => {
  for (const entry of readdirSync(dir)) {
    const full = path.join(dir, entry);
    if (statSync(full).isDirectory()) walk(full, out);
    else if (/^[a-z0-9-]+\.md$/i.test(entry)) out.push(full);
  }
  return out;
};

/** Ordering: explicit `order` first, then newest date, then title. */
export const comparePosts = (a: Post, b: Post): number => {
  if (a.order !== undefined && b.order !== undefined) return a.order - b.order;
  if (a.order !== undefined) return -1;
  if (b.order !== undefined) return 1;
  if (a.date && b.date) return b.date.localeCompare(a.date);
  return a.title.localeCompare(b.title);
};

export const getPosts = (): Post[] => {
  if (!existsSync(BLOG_DIR)) return [];
  return walk(BLOG_DIR)
    .map(readPost)
    .filter((p) => !p.draft)
    .sort(comparePosts);
};

export const getPost = (slug: string): Post | undefined => {
  if (!/^[a-z0-9-]+$/.test(slug)) return undefined;
  return getPosts().find((p) => p.slug === slug);
};
