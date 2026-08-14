/*
 Copyright © 2024 Dell Inc. or its subsidiaries. All Rights Reserved.

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at
      http://www.apache.org/licenses/LICENSE-2.0
 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
*/

import React, { FC } from "react";
import { cn } from "@/lib/utils";

export interface Citation {
  index: number;
  id: string;
  source: string;
  page?: number | string | null;
  section?: string | null;
  score: number;
  text: string;
  characters: number;
  truncated: boolean;
  tokens: number;
  included: boolean;
}

export interface RetrievalDetails {
  query: string;
  top_k?: number;
  min_score?: number;
  low_confidence_threshold?: number;
  top_score?: number | null;
  low_confidence?: boolean;
  retrieved_chunks?: number;
  included_chunks?: number;
  included_chunk_ids?: string[];
  max_document_length?: number;
  chunk_tokens?: number;
  prompt_characters?: number;
  prompt_tokens?: number;
  error?: string;
}

export interface Retrieval {
  citations: Citation[];
  details: RetrievalDetails;
  vectorstore?: string;
  directory?: string;
}

const STOP_WORDS = new Set([
  "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for", "from",
  "how", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
  "what", "when", "where", "which", "who", "why", "with",
]);

const escapeRegExp = (value: string) => value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

export const queryTerms = (query: string): string[] =>
  (query ?? "")
    .toLowerCase()
    .split(/[^a-z0-9]+/i)
    .filter((term, i, terms) =>
      term.length > 2 && !STOP_WORDS.has(term) && terms.indexOf(term) === i
    );

/** Wraps every occurrence of a query term in the chunk text with a highlight */
export const HighlightedText: FC<{ text: string; query: string }> = ({ text, query }) => {
  const terms = queryTerms(query);
  if (terms.length === 0) {
    return <>{text}</>;
  }
  const pattern = new RegExp(`(${terms.map(escapeRegExp).join("|")})`, "gi");
  return (
    <>
      {text.split(pattern).map((segment, i) =>
        terms.includes(segment.toLowerCase()) ? (
          <mark key={i} className="bg-yellow-200 text-black rounded px-0.5">
            {segment}
          </mark>
        ) : (
          <React.Fragment key={i}>{segment}</React.Fragment>
        )
      )}
    </>
  );
};

const scoreLabel = (score?: number | null) =>
  typeof score === "number" ? score.toFixed(3) : "n/a";

const SourceRow: FC<{
  citation: Citation;
  query: string;
  expanded: boolean;
  onToggle: () => void;
}> = ({ citation, query, expanded, onToggle }) => (
  <li id={`cite-${citation.index}`} className="rounded-lg border border-gray-300 bg-white">
    <button
      type="button"
      onClick={onToggle}
      aria-expanded={expanded}
      className="flex w-full items-center gap-2 px-3 py-2 text-left text-sm text-gray-900 hover:bg-gray-100"
    >
      <span className="flex size-5 shrink-0 items-center justify-center rounded-full bg-gray-700 text-xs text-white">
        {citation.index}
      </span>
      <span className="grow truncate font-medium">{citation.source}</span>
      {citation.page !== null && citation.page !== undefined && (
        <span className="shrink-0 text-xs text-gray-500">p. {citation.page}</span>
      )}
      {citation.section && (
        <span className="hidden shrink-0 max-w-48 truncate text-xs text-gray-500 sm:inline">
          {citation.section}
        </span>
      )}
      <span className="shrink-0 rounded bg-gray-200 px-1.5 py-0.5 text-xs text-gray-700">
        score {scoreLabel(citation.score)}
      </span>
      {!citation.included && (
        <span className="shrink-0 rounded bg-amber-100 px-1.5 py-0.5 text-xs text-amber-800">
          not sent to model
        </span>
      )}
      <span className="shrink-0 text-xs text-gray-400">{expanded ? "▲" : "▼"}</span>
    </button>
    {expanded && (
      <div className="border-t border-gray-200 px-3 py-2">
        <p className="whitespace-pre-wrap text-sm leading-6 text-gray-800">
          <HighlightedText text={citation.text} query={query} />
        </p>
        <p className="mt-2 text-xs text-gray-500">
          {`chunk ${citation.id} · ${citation.characters} characters · ~${citation.tokens} tokens`}
          {citation.truncated ? " · truncated for the model prompt" : ""}
        </p>
      </div>
    )}
  </li>
);

const WhyThisAnswer: FC<{ retrieval: Retrieval }> = ({ retrieval }) => {
  const { citations, details } = retrieval;
  return (
    <details className="mt-2 rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm">
      <summary className="cursor-pointer select-none font-medium text-gray-700">
        Why this answer
      </summary>
      <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs text-gray-600">
        <dt className="font-medium">Effective query</dt>
        <dd className="break-words">{details.query}</dd>
        <dt className="font-medium">Vector store</dt>
        <dd className="break-words">{retrieval.vectorstore ?? "unknown"}</dd>
        <dt className="font-medium">Top-k / min score</dt>
        <dd>{`${details.top_k ?? citations.length} / ${scoreLabel(details.min_score)}`}</dd>
        <dt className="font-medium">Chunks sent to model</dt>
        <dd>{`${details.included_chunks ?? 0} of ${details.retrieved_chunks ?? citations.length} retrieved`}</dd>
        <dt className="font-medium">Token budget</dt>
        <dd>
          {`~${details.chunk_tokens ?? 0} chunk tokens of ~${details.prompt_tokens ?? 0} prompt tokens`}
          {details.max_document_length
            ? ` (chunk cap ${details.max_document_length} characters)`
            : ""}
        </dd>
      </dl>
      <ol className="mt-2 space-y-1 text-xs text-gray-600">
        {citations.map((citation) => (
          <li key={citation.id} className="flex items-center gap-2">
            <span className="w-4 shrink-0 text-right">{citation.index}.</span>
            <span className="grow truncate">{citation.source}</span>
            <span className="shrink-0">score {scoreLabel(citation.score)}</span>
            <span
              className={cn(
                "shrink-0 rounded px-1.5 py-0.5",
                citation.included ? "bg-green-100 text-green-800" : "bg-gray-200 text-gray-600"
              )}
            >
              {citation.included ? "passed to model" : "filtered out"}
            </span>
          </li>
        ))}
      </ol>
    </details>
  );
};

const RetrievalSources: FC<{
  retrieval: Retrieval;
  expandedIndex: number | null;
  onExpand: (index: number | null) => void;
}> = ({ retrieval, expandedIndex, onExpand }) => {
  const { citations, details } = retrieval;

  if (citations.length === 0) {
    return (
      <div className="mt-2 max-w-4xl rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-900">
        No supporting documents were retrieved for this question, so the answer is not
        grounded in the local vector store.
      </div>
    );
  }

  return (
    <div className="mt-2 max-w-4xl">
      {details.low_confidence && (
        <div className="mb-2 rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-900">
          {`Low confidence / weak retrieval: the best matching chunk scored ${scoreLabel(details.top_score)}, below the ${scoreLabel(details.low_confidence_threshold)} threshold. Treat this answer as weakly grounded and check the sources below.`}
        </div>
      )}
      <p className="mb-1 text-xs font-medium uppercase tracking-wide text-gray-500">Sources</p>
      <ol className="space-y-1">
        {citations.map((citation) => (
          <SourceRow
            key={citation.id}
            citation={citation}
            query={details.query}
            expanded={expandedIndex === citation.index}
            onToggle={() => onExpand(expandedIndex === citation.index ? null : citation.index)}
          />
        ))}
      </ol>
      <WhyThisAnswer retrieval={retrieval} />
    </div>
  );
};

export default RetrievalSources;
