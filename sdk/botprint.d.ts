export {};
declare global {
  interface BotPrintConfig {
    consent: true;
    siteId?: string;
    endpoint?: string;
    pages?: string[];
    initialPage?: string;
    mouseSampleMs?: number;
    flushIntervalMs?: number;
    batchSize?: number;
    maxQueue?: number;
  }
  interface BotPrintStatus {
    readonly version: string;
    readonly schema: string;
    readonly status: 'idle' | 'active' | 'ending' | 'ended' | 'withdrawn';
    readonly sessionId: string | null;
    readonly page: string | null;
    readonly queued: number;
    readonly delivered: number;
    readonly dropped: number;
    readonly lastError: string | null;
  }
  interface Window {
    readonly BotPrint: {
      readonly version: string;
      readonly schema: string;
      start(options: BotPrintConfig): BotPrintStatus;
      navigate(screenId: string): BotPrintStatus;
      flush(): Promise<BotPrintStatus>;
      finish(): Promise<BotPrintStatus>;
      withdraw(): BotPrintStatus;
      getStatus(): BotPrintStatus;
    };
  }
}
