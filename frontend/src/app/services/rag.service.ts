import { Injectable } from '@angular/core';
import { environment } from '../../environments/environment';
import { StreamEvent, UploadResponse } from '../models/rag.models';

@Injectable({ providedIn: 'root' })
export class RagService {
  private readonly baseUrl = environment.apiUrl;

  async uploadPdf(file: File): Promise<UploadResponse> {
    const formData = new FormData();
    formData.append('file', file);

    const response = await fetch(`${this.baseUrl}/api/upload`, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.detail || 'An error occurred while uploading the PDF.');
    }

    return response.json();
  }

  async streamQuestion(
    question: string,
    onEvent: (event: StreamEvent) => void,
    signal?: AbortSignal,
  ): Promise<void> {
    const response = await fetch(`${this.baseUrl}/api/ask/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
      signal,
    });

    if (!response.ok || !response.body) {
      throw new Error(`Server error: ${response.status}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split('\n\n');
      buffer = frames.pop() ?? '';

      for (const frame of frames) {
        const line = frame.trim();
        if (!line.startsWith('data: ')) continue;

        const jsonStr = line.slice(6);
        try {
          const parsed = JSON.parse(jsonStr) as StreamEvent;
          onEvent(parsed);
        } catch {
          continue;
        }
      }
    }
  }

  async sendFeedback(traceId: string, isPositive: boolean, comment?: string): Promise<void> {
    await fetch(`${this.baseUrl}/api/feedback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        trace_id: traceId,
        is_positive: isPositive,
        comment: comment ?? null,
      }),
    });
  }
}
