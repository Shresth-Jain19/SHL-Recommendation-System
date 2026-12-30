import { type FormEvent, type ReactNode, useRef, useState } from "react";
import { type Assessment, type Recommendation, recommend } from "./api";

const MAX_CHARS = 20_000;
const LONG_TEXT = 700; // same as in api.py

const EXAMPLES = [
  "Java developers who can also work with business teams, in 40 minutes",
  "Executive assistant who uses Word, Excel and PowerPoint every day",
  "Numerical reasoning test for graduate applicants",
];

type Status =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "error"; message: string }
  | { kind: "done"; data: Recommendation; weak: boolean };

// "auto" reads a limit from the search text, "any" ignores it.
type Limit = "auto" | "any" | "15" | "30" | "45" | "60";

export function App() {
  const [query, setQuery] = useState("");
  const [count, setCount] = useState(5);
  const [limit, setLimit] = useState<Limit>("auto");
  const [individualOnly, setIndividualOnly] = useState(false);
  const [status, setStatus] = useState<Status>({ kind: "idle" });
  const running = useRef<AbortController | null>(null);

  async function run(text: string) {
    if (!text.trim()) return;
    running.current?.abort();
    const controller = new AbortController();
    running.current = controller;
    setStatus({ kind: "loading" });
    try {
      const data = await recommend(
        {
          query: text,
          top_k: count,
          max_minutes: limit === "auto" || limit === "any" ? null : Number(limit),
          detect_time_limit: limit === "auto",
          individual_only: individualOnly,
        },
        controller.signal,
      );
      const isLong = data.source === "job_page" || text.trim().length > LONG_TEXT;
      setStatus({ kind: "done", data, weak: isLong && !data.summary });
    } catch (error) {
      if (controller.signal.aborted) return;
      setStatus({ kind: "error", message: (error as Error).message });
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    run(query);
  }

  return (
    <div className="mx-auto grid min-h-dvh max-w-6xl content-start gap-x-12 gap-y-8 px-5 py-8 lg:grid-cols-[22rem_1fr] lg:py-14">
      <header className="lg:col-span-2">
        <h1 className="text-3xl font-bold tracking-tight text-balance sm:text-4xl">
          Which SHL assessment fits this job?
        </h1>
        <p className="mt-2 max-w-2xl text-soft">
          Describe the role, paste the job description, or paste a link to a public job posting.
        </p>
      </header>

      <form onSubmit={submit} className="self-start lg:sticky lg:top-8">
        <label htmlFor="query" className="font-semibold">
          Role or job description
        </label>
        <textarea
          id="query"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) run(query);
          }}
          maxLength={MAX_CHARS}
          rows={7}
          required
          className="mt-2 block w-full resize-y rounded-lg border border-line bg-panel p-3 leading-relaxed"
        />

        <div className="mt-4 grid grid-cols-2 gap-4">
          <Select
            label="Time limit"
            value={limit}
            onChange={(value) => setLimit(value as Limit)}
            options={[
              ["auto", "From my text"],
              ["any", "Any length"],
              ["15", "Up to 15 min"],
              ["30", "Up to 30 min"],
              ["45", "Up to 45 min"],
              ["60", "Up to 60 min"],
            ]}
          />
          <Select
            label="Results"
            value={String(count)}
            onChange={(value) => setCount(Number(value))}
            options={[
              ["3", "3"],
              ["5", "5"],
              ["10", "10"],
            ]}
          />
        </div>

        <label className="mt-4 flex items-start gap-2.5 text-sm">
          <input
            type="checkbox"
            checked={individualOnly}
            onChange={(event) => setIndividualOnly(event.target.checked)}
            className="mt-0.5 size-4 accent-brand"
          />
          Individual tests only, no pre-packaged job solutions
        </label>

        <button
          type="submit"
          disabled={status.kind === "loading"}
          className="mt-5 w-full rounded-lg bg-brand px-4 py-3 font-semibold text-on-brand hover:opacity-90 disabled:opacity-60"
        >
          {status.kind === "loading" ? "Searching…" : "Find assessments"}
        </button>
      </form>

      <main aria-live="polite" aria-busy={status.kind === "loading"}>
        {status.kind === "idle" && (
          <section>
            <h2 className="font-semibold">Try an example</h2>
            <ul className="mt-2 divide-y divide-line border-y border-line">
              {EXAMPLES.map((example) => (
                <li key={example}>
                  <button
                    type="button"
                    onClick={() => {
                      setQuery(example);
                      run(example);
                    }}
                    className="w-full py-3.5 text-left text-brand hover:underline"
                  >
                    {example}
                  </button>
                </li>
              ))}
            </ul>
          </section>
        )}
        {status.kind === "loading" && <p className="text-soft">Searching…</p>}
        {status.kind === "error" && (
          <p role="alert" className="border-l-4 border-alert pl-4 text-alert">
            {status.message}
          </p>
        )}
        {status.kind === "done" && <Results data={status.data} weak={status.weak} />}
      </main>

      <footer className="border-t border-line pt-5 text-sm text-soft lg:col-span-2">
        Built as a take-home assignment for a 2025 hackathon, with an intern role at SHL as the
        prize. Assessment details were collected from SHL's catalog in 2025 and may have changed.
      </footer>
    </div>
  );
}

function Select(props: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  options: [value: string, text: string][];
}) {
  return (
    <label className="text-sm font-semibold">
      {props.label}
      <select
        value={props.value}
        onChange={(event) => props.onChange(event.target.value)}
        className="mt-1.5 block w-full rounded-lg border border-line bg-panel px-2.5 py-2 text-base font-normal"
      >
        {props.options.map(([value, text]) => (
          <option key={value} value={value}>
            {text}
          </option>
        ))}
      </select>
    </label>
  );
}

function Results({ data, weak }: { data: Recommendation; weak: boolean }) {
  const { results, max_minutes, summary } = data;
  if (results.length === 0) {
    return <p>No assessment fits these filters. Try a longer time limit.</p>;
  }
  return (
    <section>
      <h2 className="text-xl font-bold">
        {results.length} {results.length === 1 ? "assessment" : "assessments"}, best match first
      </h2>
      {max_minutes !== null && (
        <p className="mt-1 text-sm text-soft">
          Limited to {max_minutes} minutes each. Assessments with no listed length are still shown.
        </p>
      )}
      {weak && (
        <p className="mt-3 rounded-lg bg-tint p-3 text-sm">
          Full job descriptions give weaker matches. For better results, describe the role and its
          main skills in a sentence or two.
        </p>
      )}
      {summary && (
        <p className="mt-3 rounded-lg bg-tint p-3 text-sm">
          <span className="font-semibold">Searched for:</span> {summary}
        </p>
      )}
      <ol className="mt-4 divide-y divide-line border-y border-line">
        {results.map((item) => (
          <Result key={item.url} item={item} />
        ))}
      </ol>
    </section>
  );
}

function Result({ item }: { item: Assessment }) {
  const languages = item.languages.slice(0, 3).join(", ");
  const more = item.languages.length - 3;
  return (
    <li className="grid gap-x-6 gap-y-1 py-5 sm:grid-cols-[6.5rem_1fr]">
      <p className="text-lg font-semibold text-brand tabular-nums">
        {item.duration === "Not listed" ? (
          <span className="text-sm font-normal text-soft">Length not listed</span>
        ) : (
          item.duration
        )}
      </p>
      <div className="group min-w-0">
        <h3 className="text-lg leading-snug font-semibold">{item.name}</h3>
        <p className="mt-0.5 text-sm text-soft">
          {item.test_types.join(", ")}
          {item.pre_packaged && " (pre-packaged job solution)"}
        </p>
        <p className="mt-2 line-clamp-2 max-w-prose leading-relaxed group-has-[details[open]]:hidden">
          {item.description}
        </p>
        <details className="mt-2 text-sm">
          <summary className="w-fit font-semibold text-brand">Details</summary>
          <p className="mt-2 max-w-prose text-base leading-relaxed">{item.description}</p>
          <dl className="mt-3 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1">
            <Fact label="Job levels">{item.job_levels.join(", ") || "Not listed"}</Fact>
            <Fact label="Languages">
              {languages || "Not listed"}
              {more > 0 && ` and ${more} more`}
            </Fact>
            <Fact label="Adaptive">{item.adaptive ? "Yes" : "No"}</Fact>
          </dl>
          <a
            href={item.related_page}
            target="_blank"
            rel="noreferrer"
            className="mt-3 inline-block text-brand underline"
          >
            Related page on SHL's site
          </a>
          <span className="text-soft"> (SHL has removed this assessment's own page)</span>
        </details>
      </div>
    </li>
  );
}

function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <>
      <dt className="text-soft">{label}</dt>
      <dd>{children}</dd>
    </>
  );
}
