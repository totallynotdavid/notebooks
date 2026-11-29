import { error } from "@sveltejs/kit";

import { topics } from "#lib/catalog.generated.js";
import { loadArticle } from "#lib/server/article.js";

import type { EntryGenerator, PageServerLoad } from "./$types";

const articles = topics.flatMap((topic) =>
  topic.notebooks.map((notebook) => ({ topic, notebook })),
);

export const trailingSlash = "always";

export const entries: EntryGenerator = () =>
  articles.map(({ notebook }) => {
    const [topic, id] = notebook.slug.split("/");
    return { topic, id };
  });

export const load: PageServerLoad = async ({ params }) => {
  const slug = `${params.topic}/${params.id}`;
  const index = articles.findIndex(({ notebook }) => notebook.slug === slug);
  if (index < 0) error(404, `No article ${slug}`);
  const entry = articles[index];
  return {
    topic: { id: entry.topic.id, title: entry.topic.title },
    notebook: entry.notebook,
    previous: articles[index - 1]?.notebook ?? null,
    next: articles[index + 1]?.notebook ?? null,
    ...(await loadArticle(slug)),
  };
};
