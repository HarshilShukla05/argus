export class WorkerClient {
  private id = 0;
  private calls = new Map<number, { resolve: (value: any) => void; reject: (error: Error) => void }>();
  private worker: Worker;
  private failure?: Error;

  constructor(url: URL, report: (message: string) => void) {
    this.worker = new Worker(url, { type: "module" });
    this.worker.onmessage = ({ data }) => {
      if (data.progress) return report(data.progress);
      const pending = this.calls.get(data.id);
      this.calls.delete(data.id);
      if (!pending) return;
      if (data.error) pending.reject(new Error(data.error));
      else pending.resolve(data.result);
    };
    this.worker.onerror = (error) => this.close(new Error(error.message));
  }
  call<T>(op: string, data?: unknown, transfer: Transferable[] = []): Promise<T> {
    if (this.failure) return Promise.reject(this.failure);
    return new Promise((resolve, reject) => {
      const id = ++this.id;
      this.calls.set(id, { resolve, reject });
      try {
        this.worker.postMessage({ id, op, data }, transfer);
      } catch (error) {
        this.calls.delete(id);
        reject(error);
      }
    });
  }
  close(error = new Error("Worker closed")) {
    if (this.failure) return;
    this.failure = error;
    this.worker.terminate();
    for (const pending of this.calls.values()) pending.reject(error);
    this.calls.clear();
  }
}
