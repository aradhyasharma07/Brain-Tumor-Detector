
import { PredictionResponse, HealthResponse } from "@/types/api";

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export async function checkBackendHealth(
  timeoutMs: number = 15000,
  signal?: AbortSignal
): Promise<boolean> {
  const controller = new AbortController();

  const abortRequest = () => controller.abort();

  if (signal?.aborted) {
    return false;
  }

  signal?.addEventListener("abort", abortRequest, { once: true });

  const timeout = setTimeout(() => {
    controller.abort();
  }, timeoutMs);

  try {
    const response = await fetch(`${API_BASE_URL}/health`, {
      method: "GET",
      cache: "no-store",
      headers: {
        Accept: "application/json",
      },
      signal: controller.signal,
    });

    if (!response.ok) {
      return false;
    }

    const data: HealthResponse = await response.json();

    return data.status === "healthy";
  } catch {
    return false;
  } finally {
    clearTimeout(timeout);
    signal?.removeEventListener("abort", abortRequest);
  }
}

export async function predictMriImage(
  file: File
): Promise<PredictionResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API_BASE_URL}/api/v1/predict`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    let errorMessage = `Server error (${response.status})`;

    try {
      const errorData = await response.json();

      if (errorData.detail) {
        errorMessage = errorData.detail;
      }
    } catch {
      // Fallback to HTTP status
    }

    throw new Error(errorMessage);
  }

  return response.json();
}

export async function downloadPdfReport(file: File): Promise<Blob> {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API_BASE_URL}/api/v1/report`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    let errorMessage = `Failed to generate PDF report (${response.status})`;

    try {
      const errorData = await response.json();

      if (errorData.detail) {
        errorMessage = errorData.detail;
      }
    } catch {
      // Fallback
    }

    throw new Error(errorMessage);
  }

  return response.blob();
}
