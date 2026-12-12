export interface Citation {
  file_name: string;
  page_number: number;
  snippet: string;
}

export interface UploadResponse {
  status: 'indexed' | 'skipped' | 'error';
  chunks_added: number;
  reason?: string;
}

export type StreamEvent =
  | { type: 'token'; content: string }
  | { type: 'metadata'; trace_id: string; citations: Citation[] }
  | { type: 'error'; message: string };

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  citations?: Citation[];
  traceId?: string;
  feedback?: 'up' | 'down' | null;
  isStreaming?: boolean;
  error?: string;
}
