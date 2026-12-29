export type Inspection = {
  id: number;
  batch: number;
  inspected_at: string;
  predicted: string;
  confidence: number;
  needs_review: boolean;
  dataset_label: string;
  dies: string;
  rows: number;
  cols: number;
  failed: number;
  yield: number;
  clusters: number;
  largest_cluster: number;
  reviewed_as: string | null;
};
export type Detail = Inspection & { heat: number[]; scores: { name: string; p: number }[] };
export type Overview = { wafers: number; yield: number; waiting: number; reviewed: number; batches: number; classes: string[] };

export async function call<T>(path: string, body?: unknown): Promise<T> {
  const init = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : undefined;
  const response = await fetch(path, init);
  if (!response.ok) {
    const detail = (await response.json().catch(() => null))?.detail;
    throw new Error(typeof detail === "string" ? detail : `Request failed (${response.status})`);
  }
  return response.json();
}

export const pattern = (name: string) => (name === "none" ? "No pattern" : name);
