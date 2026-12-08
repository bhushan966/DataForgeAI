const API_BASE = "http://localhost:8000/api/v1";

export const api = {
  async uploadFile(file: File): Promise<{ job_id: string; file_name: string; size_mb: number }> {
    const formData = new FormData();
    formData.append("file", file);
    const res = await fetch(`${API_BASE}/upload`, { method: "POST", body: formData });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  async configurePipeline(params: {
    job_id: string;
    target_mode: string;
    target_column?: string;
    problem_type?: string;
    output_formats: string;
    human_in_loop: boolean;
  }): Promise<{ job_id: string; status: string }> {
    const query = new URLSearchParams({
      job_id: params.job_id,
      target_mode: params.target_mode,
      output_formats: params.output_formats,
      human_in_loop: String(params.human_in_loop),
      ...(params.target_column && { target_column: params.target_column }),
      ...(params.problem_type && { problem_type: params.problem_type }),
    });
    const res = await fetch(`${API_BASE}/configure?${query}`, { method: "POST" });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  async getStatus(job_id: string): Promise<{
    status: string;
    current_agent: string | null;
    progress_pct: number;
    awaiting_human_input: boolean;
    human_checkpoint: string | null;
    error: string | null;
  }> {
    const res = await fetch(`${API_BASE}/status/${job_id}`);
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  async getResults(job_id: string): Promise<{
    status: string;
    summary: Record<string, unknown>;
    feature_importance: Array<Record<string, unknown>>;
    decision_log: Array<Record<string, unknown>>;
    output_paths: Record<string, string>;
    download_urls: Record<string, string>;
  }> {
    const res = await fetch(`${API_BASE}/results/${job_id}`);
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  getDownloadUrl(job_id: string, file_name: string): string {
    return `${API_BASE}/download/${job_id}/${file_name}`;
  },
};