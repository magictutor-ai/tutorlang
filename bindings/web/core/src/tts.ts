/** 宿主实现的合成接口。一次调用处理一组按顺序朗读的 say。 */
export interface TTSClient {
  /** 承诺在跨句播放前提供可用的句子边界。 */
  readonly aligned?: boolean;
  synthesize(request: TTSRequest, signal: AbortSignal): AsyncIterable<TTSEvent>;
}

export interface TTSSay {
  readonly sayId: string;
  readonly speechText: string;
}

export interface TTSRequest {
  readonly says: readonly TTSSay[];
  readonly locale?: string;
  readonly voiceId?: string;
}

export interface TTSAlignment {
  readonly sayId: string;
  readonly startMs: number;
  readonly marks: readonly {
    /** 原始 speechText 的 UTF-16 范围，左闭右开。 */
    readonly textStart: number;
    readonly textEnd: number;
    /** 以本次合成音频为原点。 */
    readonly sourceMs: number;
  }[];
}

export type TTSEvent =
  // aligned 为真时，音频输出只调度已对齐的前缀，直到收到 done。
  | { readonly type: "start"; readonly sampleRate: number; readonly aligned?: boolean }
  | { readonly type: "audio"; readonly startFrame: number; readonly samples: Int16Array }
  // says 为该批次当前的对齐快照，throughMs 是可安全播放的源音频位置。
  | { readonly type: "alignment"; readonly says: readonly TTSAlignment[]; readonly throughMs: number }
  | { readonly type: "done"; readonly totalFrames: number };

export type NarrationCommand =
  | ({
      type: "start";
      id: number;
      offsetMs: number;
      pauses: readonly { beforeSayId: string; durationMs: number }[];
    } & TTSRequest & NarrationSettings)
  | ({ type: "control"; id: number } & NarrationSettings)
  | { type: "stop"; id: number };

interface NarrationSettings {
  playing: boolean;
  rate: number;
  muted: boolean;
}
