export type Assessment = {
  name: string;
  url: string;
  related_page: string;
  description: string;
  duration: string;
  max_minutes: number | null;
  test_types: string[];
  job_levels: string[];
  languages: string[];
  remote_testing: boolean;
  adaptive: boolean;
  pre_packaged: boolean;
};

export type Recommendation = {
  source: "text" | "job_page";
  summary: string | null;
  max_minutes: number | null;
  results: Assessment[];
};

export type Search = {
  query: string;
  top_k: number;
  max_minutes: number | null;
  detect_time_limit: boolean;
  individual_only: boolean;
};

export async function recommend(search: Search, signal: AbortSignal): Promise<Recommendation> {
  let response: Response;
  try {
    response = await fetch("/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(search),
      signal,
    });
  } catch (error) {
    if (signal.aborted) throw error;
    throw new Error("The server did not answer. Try again in a minute.");
  }
  if (response.ok) return response.json();
  if (response.status === 502 || response.status === 503) {
    throw new Error("The site is waking up. Try again in about 30 seconds.");
  }
  const detail = await response
    .json()
    .then((body) => body.detail)
    .catch(() => null);
  throw new Error(
    typeof detail === "string"
      ? detail
      : `The search failed (status ${response.status}). Try again.`,
  );
}
