export interface PendingApproval {
  id: string;
  chatId: string;
  toolName: string;
  summary: string;
  input: Record<string, unknown>;
  createdAt: string;
}

interface DeferredApproval {
  meta: PendingApproval;
  resolve: (decision: { allowed: boolean; reason?: string }) => void;
  timer: ReturnType<typeof setTimeout>;
}

/**
 * Holds risky tool calls until the browser clicks Allow or Deny.
 * Includes timeout & AbortSignal cancellation so dropped clients never hang pi.
 */
export class ApprovalManager {
  private pending = new Map<string, DeferredApproval>();

  listPending(chatId?: string): PendingApproval[] {
    const all = [...this.pending.values()].map((d) => d.meta);
    return chatId ? all.filter((p) => p.chatId === chatId) : all;
  }

  request(
    params: {
      chatId: string;
      toolName: string;
      summary: string;
      input: Record<string, unknown>;
      timeoutMs?: number;
      signal?: AbortSignal;
    },
    onCreated?: (pending: PendingApproval) => void,
  ): Promise<{ allowed: boolean; reason?: string }> {
    const id = crypto.randomUUID();
    const meta: PendingApproval = {
      id,
      chatId: params.chatId,
      toolName: params.toolName,
      summary: params.summary,
      input: params.input,
      createdAt: new Date().toISOString(),
    };

    return new Promise((resolve) => {
      const cleanup = () => {
        const entry = this.pending.get(id);
        if (entry) {
          clearTimeout(entry.timer);
          this.pending.delete(id);
        }
        params.signal?.removeEventListener("abort", onAbort);
      };

      const finish = (decision: { allowed: boolean; reason?: string }) => {
        cleanup();
        resolve(decision);
      };

      const onAbort = () => finish({ allowed: false, reason: "Request aborted by client" });
      if (params.signal?.aborted) {
        onAbort();
        return;
      }
      params.signal?.addEventListener("abort", onAbort, { once: true });

      const timer = setTimeout(() => {
        finish({ allowed: false, reason: "Approval timed out" });
      }, params.timeoutMs ?? 120_000);

      this.pending.set(id, { meta, resolve: finish, timer });
      onCreated?.(meta);
    });
  }

  decide(id: string, allowed: boolean, reason?: string): boolean {
    const entry = this.pending.get(id);
    if (!entry) return false;
    entry.resolve({ allowed, reason });
    return true;
  }

  cancelForChat(chatId: string, reason = "Chat closed"): void {
    for (const [id, entry] of this.pending.entries()) {
      if (entry.meta.chatId === chatId) {
        entry.resolve({ allowed: false, reason });
        this.pending.delete(id);
      }
    }
  }
}
