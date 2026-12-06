/** Turns free text into a safe fuzzy Lucene query: "jesica noris" -> "jesica~ noris~". */
export function fuzzyQuery(text: string, fuzzy = true): string {
  const terms = text
    .replace(/[+\-&|!(){}\[\]^"~*?:\\/]/g, " ")
    .split(/\s+/)
    .filter((t) => t.length > 1 && !STOP.has(t.toLowerCase()))
    .slice(0, 12);
  return terms.map((t) => (fuzzy && t.length > 3 ? `${t}~` : t)).join(" ");
}
const STOP = new Set(["the", "a", "an", "for", "and", "or", "of", "in", "to", "with", "on", "is", "by", "at", "be", "not"]);
