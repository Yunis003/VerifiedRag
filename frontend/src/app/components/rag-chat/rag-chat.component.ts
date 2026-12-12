import { Component, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { NxAccordionModule } from '@aposin/ng-aquila/accordion';
import { NxBadgeModule } from '@aposin/ng-aquila/badge';
import { NxButtonModule } from '@aposin/ng-aquila/button';
import { NxCardModule } from '@aposin/ng-aquila/card';
import { NxCopytextModule } from '@aposin/ng-aquila/copytext';
import { NxFormfieldModule } from '@aposin/ng-aquila/formfield';
import { NxHeadlineModule } from '@aposin/ng-aquila/headline';
import { NxInputModule } from '@aposin/ng-aquila/input';
import { NxMessageModule } from '@aposin/ng-aquila/message';
import { NxSpinnerModule } from '@aposin/ng-aquila/spinner';
import { ChatMessage } from '../../models/rag.models';
import { RagService } from '../../services/rag.service';

@Component({
  selector: 'app-rag-chat',
  standalone: true,
  imports: [
    FormsModule,
    NxAccordionModule,
    NxBadgeModule,
    NxButtonModule,
    NxCardModule,
    NxCopytextModule,
    NxFormfieldModule,
    NxHeadlineModule,
    NxInputModule,
    NxMessageModule,
    NxSpinnerModule,
  ],
  templateUrl: './rag-chat.component.html',
  styleUrl: './rag-chat.component.scss',
})
export class RagChatComponent {
  private readonly ragService = inject(RagService);

  questionInput = '';
  messages = signal<ChatMessage[]>([]);
  uploadedDocs = signal<string[]>([]);
  isUploading = signal(false);
  isStreaming = signal(false);
  uploadNotice = signal<string | null>(null);
  uploadIsError = signal(false);

  async onFileSelected(event: Event): Promise<void> {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;

    this.isUploading.set(true);
    this.uploadNotice.set(null);

    try {
      const res = await this.ragService.uploadPdf(file);
      if (res.status === 'indexed') {
        this.uploadIsError.set(false);
        this.uploadNotice.set(`Uploaded (${res.chunks_added} chunks indexed).`);
        this.uploadedDocs.update((docs) => [...new Set([...docs, file.name])]);
      } else if (res.status === 'skipped') {
        this.uploadIsError.set(false);
        this.uploadNotice.set(res.reason || 'This file is already indexed.');
        this.uploadedDocs.update((docs) => [...new Set([...docs, file.name])]);
      } else {
        this.uploadIsError.set(true);
        this.uploadNotice.set(res.reason || 'Could not extract text from the file.');
      }
    } catch (err: unknown) {
      this.uploadIsError.set(true);
      this.uploadNotice.set(err instanceof Error ? err.message : 'Upload error.');
    } finally {
      this.isUploading.set(false);
      input.value = '';
    }
  }

  async sendQuestion(): Promise<void> {
    const question = this.questionInput.trim();
    if (!question || this.isStreaming()) return;

    this.questionInput = '';
    this.isStreaming.set(true);

    const userMsg: ChatMessage = {
      id: crypto.randomUUID(),
      role: 'user',
      content: question,
    };
    const assistantId = crypto.randomUUID();
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: 'assistant',
      content: '',
      isStreaming: true,
    };

    this.messages.update((list) => [...list, userMsg, assistantMsg]);

    try {
      await this.ragService.streamQuestion(question, (event) => {
        this.messages.update((list) =>
          list.map((m) => {
            if (m.id !== assistantId) return m;
            if (event.type === 'token') {
              return { ...m, content: m.content + event.content };
            }
            if (event.type === 'metadata') {
              return { ...m, traceId: event.trace_id, citations: event.citations };
            }
            if (event.type === 'error') {
              return { ...m, error: event.message };
            }
            return m;
          }),
        );
      });
    } catch (err: unknown) {
      this.messages.update((list) =>
        list.map((m) =>
          m.id === assistantId
            ? { ...m, error: err instanceof Error ? err.message : 'Connection error.' }
            : m,
        ),
      );
    } finally {
      this.messages.update((list) =>
        list.map((m) => (m.id === assistantId ? { ...m, isStreaming: false } : m)),
      );
      this.isStreaming.set(false);
    }
  }

  async rateMessage(msg: ChatMessage, isPositive: boolean): Promise<void> {
    if (!msg.traceId || msg.feedback) return;

    this.messages.update((list) =>
      list.map((m) => (m.id === msg.id ? { ...m, feedback: isPositive ? 'up' : 'down' } : m)),
    );
    await this.ragService.sendFeedback(msg.traceId, isPositive);
  }
}
