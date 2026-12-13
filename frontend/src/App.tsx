import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";

type Asset = {
  id: string;
  name: string;
  compressor_family: string;
  manufacturer?: string | null;
  model?: string | null;
  location?: string | null;
  operating_status: string;
};

type AnalysisItem = {
  id: string;
  created_at: string;
  compressor_family: string;
  original_filename: string;
  sample_rate: number;
  channels: number;
  duration_seconds: number;
};

type AnalysisResult = {
  analysis_id: string;
  recording: { filename: string; sample_rate: number; channels: number; duration_seconds: number };
  quality: Record<string, number>;
  features: Record<string, { mean: number; max: number }>;
  decision: { status: string; message: string };
};

type EventItem = {
  id: string;
  asset_id?: string | null;
  title: string;
  description: string;
  severity: string;
  status: string;
  created_at: string;
  occurrence_count?: number;
  last_seen_at?: string | null;
  source_screening_id?: string | null;
};

type ScreeningItem = {
  id: string;
  created_at: string;
  asset_id?: string | null;
  model_id: string;
  compressor_family: string;
  operating_condition: string;
  original_filename: string;
};

type ModelItem = {
  id: string;
  compressor_family: string;
  operating_condition: string;
  status: string;
  evaluation_status: string;
};

type BaselineScoreResult = {
  screening_id: string;
  decision: {
    status: string;
    message: string;
    persistence_candidate?: boolean;
    frame_summary?: Record<string, number>;
  };
  generated_event?: { id: string; title: string; occurrence_count: number; deduplicated: boolean } | null;
};

type ScreeningDetail = ScreeningItem & {
  quality: Record<string, number | string | boolean>;
  decision: {
    status: string;
    message: string;
    persistence_candidate?: boolean;
    frame_summary?: Record<string, number>;
    fault_diagnosis?: string | null;
  };
};


type LiveSession = {
  id: string;
  status: string;
  asset_id: string;
  model_id: string;
  operating_condition: string;
  sample_rate: number;
  chunk_count: number;
  started_at: string;
};
type TemporalSummary = {
  state: string;
  flagged_chunk_ratio: number;
  consecutive_flagged_chunks: number;
  score_slope_per_chunk: number;
  latest_score: number | null;
  observed_chunks: number;
  interpretation: string;
};
type SpectralSummary = {
  status: string;
  spectral_centroid_hz: number;
  rolloff_85_hz: number;
  spectral_flatness: number;
  frequency_resolution_hz: number;
  band_energy_ratio: { band: string; lower_hz: number; upper_hz: number; energy_ratio: number }[];
  interpretation: string;
};
type LiveChunk = {
  chunk_id: string;
  sequence: number;
  created_at: string;
  duration_seconds: number;
  rpm?: number | null;
  load_percent?: number | null;
  temporal_summary?: TemporalSummary;
  quality: { status?: string; rms?: number };
  decision: {
    status: string;
    message: string;
    persistence_candidate?: boolean;
    spectral_analysis?: SpectralSummary;
    frame_summary?: { flagged_frame_count?: number; flagged_frame_ratio?: number; longest_consecutive_flagged_frames?: number };
  };
};
function encodeWav(samples: Float32Array, sampleRate: number): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const write = (offset: number, value: string) => {
    for (let index = 0; index < value.length; index += 1) view.setUint8(offset + index, value.charCodeAt(index));