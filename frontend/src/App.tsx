import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";

type SignaturePhenomenon = {
  id: string;
  label: string;
  descriptors: string[];
  what_it_means: string;
  possible_mechanisms: string[];
  required_context: string[];
  corroboration: string[];
  limitations: string[];
};
type SignatureFamily = {
  family_id: string;
  label: string;
  mechanism_focus: string[];
  priority_phenomena: string[];
  must_capture: string[];
};
type SignatureLibrary = {
  status: string;
  phenomena: SignaturePhenomenon[];
  family_guidance: SignatureFamily[];
  candidate_hypotheses: {
    id: string; label: string; supporting_observations: string[];
    required_geometry: string[]; independent_evidence: string[]; do_not_conclude: string;
  }[];
  validation_requirements: { dataset_requirements: string[]; evaluation_requirements: string[]; safety: string };
};

type Asset = {
  id: string;
  name: string;
  compressor_family: string;
  manufacturer?: string | null;
  model?: string | null;
  location?: string | null;
  operating_status: string;
  microphone_type?: string | null;
  microphone_position?: string | null;
  microphone_distance_m?: number | null;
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

type IitkCnnResult = {
  status: string;
  model: string;
  source_dataset: string;
  recording: { filename: string; sample_rate_hz: number; channels_received: number; window_seconds: number };
  top_prediction: { class_name: string; probability: number };
  class_probabilities: { class_name: string; probability: number }[];
  fault_diagnosis: null;
  message: string;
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
  operating_context_status: string;
  rpm_spread_percent: number | null;
  load_spread_points: number | null;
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
type Spectrogram = {
  status: string;
  frequency_bins_hz: number[];
  time_bins_seconds: number[];
  values: number[][];
  frequency_bin_count: number;
  time_bin_count: number;
  normalization: string;
  interpretation: string;
};
type AcousticDiagnostics = {
  status: string;
  harmonic_analysis: { status: string; rpm: number | null; shaft_frequency_hz: number | null; harmonics: { order: number; target_frequency_hz: number; observed_peak_hz: number; relative_amplitude: number }[] };
  envelope_spectrum: { status: string; carrier_band_hz: number[] | null; modulation_peaks: { frequency_hz: number; amplitude: number }[] };
  spectral_kurtosis: { status: string; highest_excess_kurtosis: number; peaks: { frequency_hz: number; excess_kurtosis: number }[] };
  shaft_order_note: string;
  fault_diagnosis: null;
};
type SignatureComparison = {
  status: string; comparable: boolean;
  missing_reference_fields?: string[]; missing_live_fields?: string[]; mismatched_fields?: string[];
  outside_features?: string[];
  feature_comparisons?: { feature: string; current_median: number; reference_q05: number; reference_q95: number; within_reference_envelope: boolean }[];
  interpretation: string;
};
type FrequencyCompareResult = {
  status: string;
  sample_rate_hz: number;
  duration_seconds: number;
  frequency_resolution_hz: number;
  comparisons: {
    signature_id: string; theoretical_frequency_hz: number;
    observed_peak_hz: number | null; delta_hz: number | null;
    relative_power: number | null; tolerance_hz: number; status: string;
  }[];
  observed_peaks: { frequency_hz: number; relative_power: number }[];
  interpretation: { fault_diagnosis: null; confirmed_faults: string[]; message: string; resolution_warning: string | null };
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
    spectrogram?: Spectrogram;
    signature_comparison?: SignatureComparison;
    acoustic_diagnostics?: AcousticDiagnostics;
    frame_summary?: { flagged_frame_count?: number; flagged_frame_ratio?: number; longest_consecutive_flagged_frames?: number };
  };
};
function encodeWav(samples: Float32Array, sampleRate: number): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const write = (offset: number, value: string) => {
    for (let index = 0; index < value.length; index += 1) view.setUint8(offset + index, value.charCodeAt(index));
  };
  write(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true);
  write(8, "WAVE"); write(12, "fmt "); view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  write(36, "data"); view.setUint32(40, samples.length * 2, true);
  for (let index = 0; index < samples.length; index += 1) {
    const value = Math.max(-1, Math.min(1, samples[index]));
    view.setInt16(44 + index * 2, value < 0 ? value * 32768 : value * 32767, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

const statusLabel: Record<string, string> = {
  open: "Open",
  acknowledged: "Acknowledged",
  investigating: "Investigating",
  resolved: "Resolved",
};

function App() {
  const [assets, setAssets] = useState<Asset[]>([]);
  const [events, setEvents] = useState<EventItem[]>([]);
  const [screenings, setScreenings] = useState<ScreeningItem[]>([]);
  const [models, setModels] = useState<ModelItem[]>([]);
  const [signatureLibrary, setSignatureLibrary] = useState<SignatureLibrary | null>(null);
  const [signatureFamilyFilter, setSignatureFamilyFilter] = useState("all");
  const [signatureSearch, setSignatureSearch] = useState("");
  const [frequencyFile, setFrequencyFile] = useState<File | null>(null);
  const [frequencyRpm, setFrequencyRpm] = useState("1800");
  const [frequencyTolerance, setFrequencyTolerance] = useState("2");
  const [bearingCount, setBearingCount] = useState("");
  const [bearingElementDiameter, setBearingElementDiameter] = useState("");
  const [bearingPitchDiameter, setBearingPitchDiameter] = useState("");
  const [bearingContactAngle, setBearingContactAngle] = useState("0");
  const [passingCount, setPassingCount] = useState("");
  const [gearToothCount, setGearToothCount] = useState("");
  const [gearShaftRpm, setGearShaftRpm] = useState("");
  const [frequencyCompareBusy, setFrequencyCompareBusy] = useState(false);
  const [frequencyCompareError, setFrequencyCompareError] = useState("");
  const [frequencyCompareResult, setFrequencyCompareResult] = useState<FrequencyCompareResult | null>(null);
  const [selectedModelId, setSelectedModelId] = useState("");
  const [baselineFile, setBaselineFile] = useState<File | null>(null);
  const [baselineResult, setBaselineResult] = useState<BaselineScoreResult | null>(null);
  const [eventFilter, setEventFilter] = useState("all");
  const [selectedEventId, setSelectedEventId] = useState("");
  const [selectedScreening, setSelectedScreening] = useState<ScreeningDetail | null>(null);
  const [apiOnline, setApiOnline] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [showAssetForm, setShowAssetForm] = useState(false);
  const [assetName, setAssetName] = useState("");
  const [family, setFamily] = useState("reciprocating");
  const [location, setLocation] = useState("");
  const [microphoneType, setMicrophoneType] = useState("");
  const [microphonePosition, setMicrophonePosition] = useState("");
  const [microphoneDistance, setMicrophoneDistance] = useState("");
  const [selectedAssetId, setSelectedAssetId] = useState("");
  const [assetHistory, setAssetHistory] = useState<AnalysisItem[]>([]);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [analysisResult, setAnalysisResult] = useState<AnalysisResult | null>(null);
  const [analysisBusy, setAnalysisBusy] = useState(false);
  const [iitkCnnFile, setIitkCnnFile] = useState<File | null>(null);
  const [iitkCnnResult, setIitkCnnResult] = useState<IitkCnnResult | null>(null);
  const [iitkCnnBusy, setIitkCnnBusy] = useState(false);
  const [iitkCnnError, setIitkCnnError] = useState("");
  const [iitkMicActive, setIitkMicActive] = useState(false);
  const [iitkMicBusy, setIitkMicBusy] = useState(false);
  const iitkMicStreamRef = useRef<MediaStream | null>(null);
  const iitkAudioContextRef = useRef<AudioContext | null>(null);
  const iitkProcessorRef = useRef<ScriptProcessorNode | null>(null);
  const iitkSourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const iitkGainRef = useRef<GainNode | null>(null);
  const iitkBuffersRef = useRef<Float32Array[]>([]);
  const iitkSampleCountRef = useRef(0);
  const iitkUploadQueueRef = useRef<Promise<void>>(Promise.resolve());
  const iitkUploadInFlightRef = useRef(false);
  const [liveSession, setLiveSession] = useState<LiveSession | null>(null);
  const [liveChunks, setLiveChunks] = useState<LiveChunk[]>([]);
  const [liveBusy, setLiveBusy] = useState(false);
  const [liveError, setLiveError] = useState("");
  const [liveMicActive, setLiveMicActive] = useState(false);
  const [liveCondition, setLiveCondition] = useState("steady");
  const [liveRpm, setLiveRpm] = useState("");
  const [liveLoad, setLiveLoad] = useState("");
  const liveRpmRef = useRef("");
  const liveLoadRef = useRef("");
  const audioContextRef = useRef<AudioContext | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const sourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const silentGainRef = useRef<GainNode | null>(null);
  const sampleBuffersRef = useRef<Float32Array[]>([]);
  const sampleCountRef = useRef(0);
  const uploadQueueRef = useRef<Promise<void>>(Promise.resolve());
  const liveSessionIdRef = useRef("");


  const refresh = useCallback(async () => {
    setError("");
    try {
      const [healthResponse, assetsResponse, eventsResponse, screeningsResponse, modelsResponse, signatureLibraryResponse] = await Promise.all([
        fetch("/api/v1/health"),
        fetch("/api/v1/assets"),
        fetch("/api/v1/events?limit=100"),
        fetch("/api/v1/screenings?limit=20"),
        fetch("/api/v1/models"),
        fetch("/api/v1/signature-library"),
      ]);
      if (!healthResponse.ok || !assetsResponse.ok || !eventsResponse.ok || !screeningsResponse.ok || !modelsResponse.ok || !signatureLibraryResponse.ok) {
        throw new Error("The API returned an error. Check that the backend is running.");
      }
      const [health, assetData, eventData, screeningData, modelData, signatureLibraryData] = await Promise.all([
        healthResponse.json(),
        assetsResponse.json(),
        eventsResponse.json(),
        screeningsResponse.json(),
        modelsResponse.json(),
        signatureLibraryResponse.json(),
      ]);
      setApiOnline(health.status === "ok");
      setAssets(assetData.items);
      setEvents(eventData.items);
      setScreenings(screeningData.items);
      setModels(modelData.items);
      setSignatureLibrary(signatureLibraryData);
      setSelectedEventId((current) => current || eventData.items[0]?.id || "");
      setSelectedAssetId((current) => current || assetData.items[0]?.id || "");
    } catch (cause) {
      setApiOnline(false);
      setError(cause instanceof Error ? cause.message : "Could not connect to the local API.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  useEffect(() => {
    const selectedEvent = events.find((item) => item.id === selectedEventId);
    if (!selectedEvent?.source_screening_id) {
      setSelectedScreening(null);
      return;
    }
    let cancelled = false;
    fetch("/api/v1/screenings/" + selectedEvent.source_screening_id)
      .then(async (response) => {
        if (!response.ok) throw new Error("Could not load screening evidence.");
        return response.json();
      })
      .then((data: ScreeningDetail) => { if (!cancelled) setSelectedScreening(data); })
      .catch(() => { if (!cancelled) setSelectedScreening(null); });
    return () => { cancelled = true; };
  }, [selectedEventId, events]);

  useEffect(() => {
    const selectedModel = models.find((model) => model.id === selectedModelId);
    if (selectedModel) setLiveCondition(selectedModel.operating_condition);
  }, [selectedModelId, models]);

  useEffect(() => {
    const selectedAsset = assets.find((asset) => asset.id === selectedAssetId);
    const compatible = models.filter((model) =>
      model.compressor_family === selectedAsset?.compressor_family &&
      ["research_unvalidated", "eligible_for_review"].includes(model.status),
    );
    setSelectedModelId((current) => compatible.some((model) => model.id === current)
      ? current
      : compatible[0]?.id || "");
  }, [selectedAssetId, assets, models]);

  useEffect(() => {
    if (!selectedAssetId) {
      setAssetHistory([]);
      return;
    }
    let cancelled = false;
    fetch("/api/v1/assets/" + selectedAssetId + "/analyses")
      .then(async (response) => {
        if (!response.ok) throw new Error("Could not load asset analysis history.");
        return response.json();
      })
      .then((data) => { if (!cancelled) setAssetHistory(data.items); })
      .catch((cause: unknown) => {
        if (!cancelled) setError(cause instanceof Error ? cause.message : "History unavailable.");
      });
    return () => { cancelled = true; };
  }, [selectedAssetId, assets]);

  async function analyzeRecording(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!selectedFile) { setError("Choose an audio recording first."); return; }
    const selectedAsset = assets.find((item) => item.id === selectedAssetId);
    if (!selectedAsset) { setError("Register or select a compressor asset first."); return; }
    setAnalysisBusy(true);
    setError("");
    setAnalysisResult(null);
    const form = new FormData();
    form.append("file", selectedFile);
    form.append("compressor_family", selectedAsset.compressor_family);
    form.append("asset_id", selectedAsset.id);
    try {
      const response = await fetch("/api/v1/audio/analyze", { method: "POST", body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Audio analysis failed.");
      setAnalysisResult(data);
      setSelectedFile(null);
      const fileInput = document.getElementById("audio-file") as HTMLInputElement | null;
      if (fileInput) fileInput.value = "";
      await refresh();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Audio analysis failed.");
    } finally {
      setAnalysisBusy(false);
    }
  }


  async function runIitkCnnScreening(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!iitkCnnFile) { setIitkCnnError("Choose a WAV recording first."); return; }
    setIitkCnnBusy(true);
    setIitkCnnError("");
    setIitkCnnResult(null);
    const form = new FormData();
    form.append("file", iitkCnnFile);
    try {
      const response = await fetch("/api/v1/research/iitk-cnn/predict", { method: "POST", body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "IITK CNN screening failed.");
      setIitkCnnResult(data as IitkCnnResult);
      setIitkCnnFile(null);
      const input = document.getElementById("iitk-cnn-file") as HTMLInputElement | null;
      if (input) input.value = "";
    } catch (cause) {
      setIitkCnnError(cause instanceof Error ? cause.message : "IITK CNN screening failed.");
    } finally {
      setIitkCnnBusy(false);
    }
  }


  async function uploadIitkCnnWindow(samples: Float32Array) {
    const form = new FormData();
    form.append("file", encodeWav(samples, 16000), `iitk-live-${Date.now()}.wav`);
    const response = await fetch("/api/v1/research/iitk-cnn/predict", { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "IITK CNN live screening failed.");
    setIitkCnnResult(data as IitkCnnResult);
  }

  function releaseIitkMicrophone() {
    iitkProcessorRef.current?.disconnect();
    iitkSourceRef.current?.disconnect();
    iitkGainRef.current?.disconnect();
    iitkMicStreamRef.current?.getTracks().forEach((track) => track.stop());
    void iitkAudioContextRef.current?.close();
    iitkProcessorRef.current = null;
    iitkSourceRef.current = null;
    iitkGainRef.current = null;
    iitkMicStreamRef.current = null;
    iitkAudioContextRef.current = null;
    iitkBuffersRef.current = [];
    iitkSampleCountRef.current = 0;
    setIitkMicActive(false);
  }

  async function startIitkCnnMicrophone() {
    if (!navigator.mediaDevices?.getUserMedia) {
      setIitkCnnError("Microphone access requires localhost or HTTPS and browser permission.");
      return;
    }
    setIitkMicBusy(true);
    setIitkCnnError("");
    setIitkCnnResult(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      iitkMicStreamRef.current = stream;
      const context = new AudioContext({ sampleRate: 16000 });
      iitkAudioContextRef.current = context;
      await context.resume();
      if (context.sampleRate !== 16000) {
        throw new Error(`Browser audio engine opened at ${context.sampleRate} Hz; 16 kHz is required for this research model.`);
      }
      const source = context.createMediaStreamSource(stream);
      const processor = context.createScriptProcessor(4096, 1, 1);
      const gain = context.createGain();
      gain.gain.value = 0;
      iitkSourceRef.current = source;
      iitkProcessorRef.current = processor;
      iitkGainRef.current = gain;
      iitkBuffersRef.current = [];
      iitkSampleCountRef.current = 0;
      processor.onaudioprocess = (event) => {
        const incoming = new Float32Array(event.inputBuffer.getChannelData(0));
        iitkBuffersRef.current.push(incoming);
        iitkSampleCountRef.current += incoming.length;
        const windowSize = 50000;
        while (iitkSampleCountRef.current >= windowSize) {
          const merged = new Float32Array(iitkSampleCountRef.current);
          let offset = 0;
          for (const part of iitkBuffersRef.current) { merged.set(part, offset); offset += part.length; }
          const windowSamples = merged.slice(0, windowSize);
          const remainder = merged.slice(windowSize);
          iitkBuffersRef.current = remainder.length ? [remainder] : [];
          iitkSampleCountRef.current = remainder.length;
          // Keep at most one inference request in flight. Drop stale windows
          // rather than allowing latency to build an unbounded upload queue.
          if (!iitkUploadInFlightRef.current) {
            iitkUploadInFlightRef.current = true;
            iitkUploadQueueRef.current = iitkUploadQueueRef.current
              .then(() => uploadIitkCnnWindow(windowSamples))
              .catch((cause: unknown) => setIitkCnnError(cause instanceof Error ? cause.message : "Live CNN upload failed."))
              .finally(() => { iitkUploadInFlightRef.current = false; });
          }
        }
      };
      source.connect(processor);
      processor.connect(gain);
      gain.connect(context.destination);
      setIitkMicActive(true);
    } catch (cause) {
      releaseIitkMicrophone();
      setIitkCnnError(cause instanceof Error ? cause.message : "Could not start the IITK microphone.");
    } finally {
      setIitkMicBusy(false);
    }
  }

  async function stopIitkCnnMicrophone() {
    setIitkMicBusy(true);
    releaseIitkMicrophone();
    await iitkUploadQueueRef.current;
    setIitkMicBusy(false);
  }

  async function scoreBaselineRecording(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const selectedAsset = assets.find((item) => item.id === selectedAssetId);
    const selectedModel = models.find((item) => item.id === selectedModelId);
    if (!selectedAsset || !selectedModel || !baselineFile) {
      setError("Select a compatible asset, registered baseline model, and audio file.");
      return;
    }
    setAnalysisBusy(true);
    setError("");
    setBaselineResult(null);
    const form = new FormData();
    form.append("file", baselineFile);
    form.append("model_id", selectedModel.id);
    form.append("compressor_family", selectedAsset.compressor_family);
    form.append("operating_condition", selectedModel.operating_condition);
    form.append("asset_id", selectedAsset.id);
    try {
      const response = await fetch("/api/v1/audio/score", { method: "POST", body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || data.message || "Baseline screening failed.");
      if (data.status === "insufficient_audio_quality") {
        throw new Error(data.message || "Recording failed the audio-quality gate.");
      }
      setBaselineResult(data);
      if (data.generated_event?.id) setSelectedEventId(data.generated_event.id);
      setBaselineFile(null);
      const input = document.getElementById("baseline-audio-file") as HTMLInputElement | null;
      if (input) input.value = "";
      await refresh();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Baseline screening failed.");
    } finally {
      setAnalysisBusy(false);
    }
  }


  async function compareFrequencyRecording(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!frequencyFile) { setFrequencyCompareError("Choose an audio recording."); return; }
    if ((bearingCount || bearingElementDiameter || bearingPitchDiameter) && !(bearingCount && bearingElementDiameter && bearingPitchDiameter)) {
      setFrequencyCompareError("Complete all bearing geometry fields or leave all three blank.");
      return;
    }
    setFrequencyCompareBusy(true);
    setFrequencyCompareError("");
    setFrequencyCompareResult(null);
    const form = new FormData();
    form.append("file", frequencyFile);
    form.append("rpm", frequencyRpm);
    form.append("tolerance_hz", frequencyTolerance);
    if (bearingCount && bearingElementDiameter && bearingPitchDiameter) {
      form.append("bearing_geometry", JSON.stringify({
        rolling_element_count: Number(bearingCount),
        rolling_element_diameter_mm: Number(bearingElementDiameter),
        pitch_diameter_mm: Number(bearingPitchDiameter),
        contact_angle_deg: Number(bearingContactAngle || "0"),
      }));
    }
    if (passingCount) form.append("passing_element_count", passingCount);
    if (gearToothCount) {
      const gear: { tooth_count: number; shaft_rpm?: number } = { tooth_count: Number(gearToothCount) };
      if (gearShaftRpm) gear.shaft_rpm = Number(gearShaftRpm);
      form.append("gear_geometry", JSON.stringify(gear));
    }
    try {
      const response = await fetch("/api/v1/audio/frequency-compare", { method: "POST", body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : data.detail?.message || "Frequency comparison failed.");
      setFrequencyCompareResult(data as FrequencyCompareResult);
    } catch (cause) {
      setFrequencyCompareError(cause instanceof Error ? cause.message : "Frequency comparison failed.");
    } finally {
      setFrequencyCompareBusy(false);
    }
  }

  async function uploadLiveChunk(sessionId: string, samples: Float32Array, sampleRate: number, rpm: string, load: string) {
    const form = new FormData();
    form.append("file", encodeWav(samples, sampleRate), `live-${Date.now()}.wav`);
    if (rpm.trim()) form.append("rpm", rpm);
    if (load.trim()) form.append("load_percent", load);
    const response = await fetch(`/api/v1/live-sessions/${sessionId}/chunks`, { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : data.detail?.message || "Live audio chunk was rejected.";
      throw new Error(detail);
    }
    setLiveChunks((current) => [...current.slice(-19), data as LiveChunk]);
    setLiveSession((current) => current ? { ...current, chunk_count: data.sequence } : current);
  }

  function releaseMicrophone() {
    processorRef.current?.disconnect();
    sourceRef.current?.disconnect();
    silentGainRef.current?.disconnect();
    mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
    void audioContextRef.current?.close();
    processorRef.current = null;
    sourceRef.current = null;
    silentGainRef.current = null;
    mediaStreamRef.current = null;
    audioContextRef.current = null;
    setLiveMicActive(false);
  }

  async function startLiveMonitoring() {
    const asset = assets.find((item) => item.id === selectedAssetId);
    const model = models.find((item) => item.id === selectedModelId);
    if (!asset || !model) { setLiveError("Select an asset and a compatible registered baseline model first."); return; }
    if (!navigator.mediaDevices?.getUserMedia) {
      setLiveError("This browser cannot access a microphone. Use localhost or HTTPS and allow microphone permission.");
      return;
    }
    setLiveBusy(true); setLiveError(""); setLiveChunks([]);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      mediaStreamRef.current = stream;
      const context = new AudioContext();
      audioContextRef.current = context;
      await context.resume();
      if (context.sampleRate < 8000 || context.sampleRate > 96000) {
        throw new Error(`Microphone sample rate ${context.sampleRate} Hz is outside the supported 8–96 kHz range.`);
      }
      const response = await fetch("/api/v1/live-sessions", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          asset_id: asset.id, model_id: model.id,
          operating_condition: liveCondition, sample_rate: context.sampleRate,
        }),
      });
      const sessionData = await response.json();
      if (!response.ok) throw new Error(sessionData.detail || "Could not start live session.");
      const session = sessionData as LiveSession;
      liveSessionIdRef.current = session.id;
      setLiveSession(session);
      sampleBuffersRef.current = []; sampleCountRef.current = 0;
      const source = context.createMediaStreamSource(stream);
      const processor = context.createScriptProcessor(4096, 1, 1);
      sourceRef.current = source; processorRef.current = processor;
      const silentGain = context.createGain();
      silentGain.gain.value = 0;
      silentGainRef.current = silentGain;
      processor.onaudioprocess = (event) => {
        const input = event.inputBuffer.getChannelData(0);
        sampleBuffersRef.current.push(new Float32Array(input));
        sampleCountRef.current += input.length;
        const target = Math.round(context.sampleRate * 2);
        if (sampleCountRef.current >= target) {
          const merged = new Float32Array(sampleCountRef.current);
          let offset = 0;
          for (const part of sampleBuffersRef.current) { merged.set(part, offset); offset += part.length; }
          sampleBuffersRef.current = []; sampleCountRef.current = 0;
          const chunk = merged.slice(0, target);
          uploadQueueRef.current = uploadQueueRef.current
            .then(() => uploadLiveChunk(session.id, chunk, context.sampleRate, liveRpmRef.current, liveLoadRef.current))
            .catch((cause: unknown) => setLiveError(cause instanceof Error ? cause.message : "Live chunk upload failed."));
        }
      };
      source.connect(processor);
      processor.connect(silentGain);
      silentGain.connect(context.destination);
      setLiveMicActive(true);
    } catch (cause) {
      releaseMicrophone();
      setLiveError(cause instanceof Error ? cause.message : "Could not start microphone monitoring.");
      setLiveSession(null);
    } finally {
      setLiveBusy(false);
    }
  }

  async function stopLiveMonitoring() {
    setLiveBusy(true); setLiveError("");
    const sessionId = liveSessionIdRef.current;
    releaseMicrophone();
    try {
      await uploadQueueRef.current;
      if (sessionId) {
        const response = await fetch(`/api/v1/live-sessions/${sessionId}/stop`, { method: "POST" });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || "Could not stop live session.");
        setLiveSession(data as LiveSession);
      }
    } catch (cause) {
      setLiveError(cause instanceof Error ? cause.message : "Could not stop live monitoring.");
    } finally {
      liveSessionIdRef.current = "";
      setLiveBusy(false);
    }
  }

  useEffect(() => () => {
    processorRef.current?.disconnect();
    sourceRef.current?.disconnect();
    silentGainRef.current?.disconnect();
    mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
    void audioContextRef.current?.close();
    iitkProcessorRef.current?.disconnect();
    iitkSourceRef.current?.disconnect();
    iitkGainRef.current?.disconnect();
    iitkMicStreamRef.current?.getTracks().forEach((track) => track.stop());
    void iitkAudioContextRef.current?.close();
  }, []);

  async function addAsset(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    try {
      const response = await fetch("/api/v1/assets", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: assetName,
          compressor_family: family,
          location: location || null,
          microphone_type: microphoneType || null,
          microphone_position: microphonePosition || null,
          microphone_distance_m: microphoneDistance ? Number(microphoneDistance) : null,
        }),
      });
      if (!response.ok) {
        const detail = await response.json();
        throw new Error(detail.detail || "Could not create compressor asset.");
      }
      setAssetName("");
      setLocation("");
      setMicrophoneType("");
      setMicrophonePosition("");
      setMicrophoneDistance("");
      setShowAssetForm(false);
      await refresh();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not create asset.");
    }
  }

  async function changeEventStatus(item: EventItem, nextStatus: string) {
    try {
      const response = await fetch(`/api/v1/events/${item.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status: nextStatus }),
      });
      if (!response.ok) throw new Error("Could not update event status.");
      await refresh();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not update event.");
    }
  }

  const openEvents = events.filter((item) => item.status !== "resolved").length;
  const criticalEvents = events.filter(
    (item) => item.severity === "critical" && item.status !== "resolved",
  ).length;
  const activeAssets = assets.filter((item) => item.operating_status === "active").length;
  const latestTemporalSummary = liveChunks.at(-1)?.temporal_summary;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">CI</div>
          <div><strong>COMPRESSOR</strong><span>ACOUSTIC INTELLIGENCE</span></div>
        </div>
        <div className="workspace-label">WORKSPACE</div>
        <nav>
          <a className="nav-item selected" href="#overview"><span>◫</span> Fleet overview</a>
          <a className="nav-item" href="#assets"><span>▦</span> Compressor assets</a>
          <a className="nav-item" href="#events"><span>◉</span> Event inbox</a>
          <a className="nav-item" href="#live-monitor"><span>◉</span> Live monitoring</a>
          <a className="nav-item" href="#analysis"><span>⌁</span> Acoustic analysis</a>
          <a className="nav-item" href="#signature-library"><span>⌘</span> Signature library</a>
          <a className="nav-item" href="#models"><span>✳</span> Model registry</a>
        </nav>
        <div className="sidebar-bottom">
          <div className="local-card"><span className="local-dot" /> LOCAL MODE <small>Data stays on this machine</small></div>
          <div className="version">PLATFORM PREVIEW · 0.1.0</div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div><span className="eyebrow">MONITORING / OVERVIEW</span><h1>Fleet overview</h1></div>
          <div className="topbar-right">
            <span className={`connection ${apiOnline ? "online" : "offline"}`}>
              <i /> {apiOnline ? "Backend connected" : "Backend offline"}
            </span>
            <button className="icon-button" onClick={() => void refresh()} aria-label="Refresh data">↻</button>
          </div>
        </header>

        {error && <div className="error-banner" role="alert">{error}</div>}

        <section className="welcome-row" id="overview">
          <div><h2>Industrial acoustic monitoring</h2><p>Track compressor assets, review acoustic events, and manage investigations.</p></div>
          <span className="local-pill">● ON-PREMISE</span>
        </section>

        <section className="metrics-grid" aria-label="Fleet summary">
          <article className="metric-card"><span className="metric-label">REGISTERED ASSETS</span><strong>{loading ? "—" : assets.length}</strong><small>All compressor families</small></article>
          <article className="metric-card"><span className="metric-label">ACTIVE ASSETS</span><strong>{loading ? "—" : activeAssets}</strong><small>Marked operational</small></article>
          <article className="metric-card"><span className="metric-label">OPEN EVENTS</span><strong>{loading ? "—" : openEvents}</strong><small>Awaiting resolution</small></article>
          <article className="metric-card"><span className="metric-label">CRITICAL EVENTS</span><strong className="critical-number">{loading ? "—" : criticalEvents}</strong><small>Require priority review</small></article>
        </section>

        <section className="content-grid">
          <article className="panel assets-panel" id="assets">
            <div className="panel-heading">
              <div><span className="eyebrow">EQUIPMENT REGISTER</span><h3>Compressor assets</h3></div>
              <button className="primary-button" onClick={() => setShowAssetForm((value) => !value)}>＋ Add asset</button>
            </div>

            {showAssetForm && (
              <form className="asset-form" onSubmit={addAsset}>
                <label>Asset name<input required value={assetName} onChange={(event) => setAssetName(event.target.value)} placeholder="e.g. Compressor Line 01" /></label>
                <label>Compressor family<select value={family} onChange={(event) => setFamily(event.target.value)}>
                  <option value="reciprocating">Reciprocating / piston</option>
                  <option value="rotary_screw">Rotary screw</option>
                  <option value="rotary_vane">Rotary vane</option>
                  <option value="scroll">Scroll</option>
                  <option value="centrifugal">Centrifugal</option>
                  <option value="axial">Axial</option>
                  <option value="diaphragm">Diaphragm</option>
                  <option value="liquid_ring">Liquid ring</option>
                  <option value="roots_lobe">Roots / lobe</option>
                  <option value="dynamic_other">Other dynamic compressor</option>
                  <option value="positive_displacement_other">Other positive-displacement compressor</option>
                  <option value="unclassified_compressor">Unclassified compressor</option>
                </select></label>
                <label>Location<input value={location} onChange={(event) => setLocation(event.target.value)} placeholder="Factory / production line" /></label>
                <label>Microphone type<input value={microphoneType} onChange={(event) => setMicrophoneType(event.target.value)} placeholder="e.g. USB measurement microphone" /></label>
                <label>Microphone position<input value={microphonePosition} onChange={(event) => setMicrophonePosition(event.target.value)} placeholder="e.g. compressor_body_drive_end" /></label>
                <label>Microphone distance (m)<input type="number" min="0.01" max="100" step="0.01" value={microphoneDistance} onChange={(event) => setMicrophoneDistance(event.target.value)} placeholder="e.g. 0.30" /></label>
                <div className="form-actions"><button type="button" className="secondary-button" onClick={() => setShowAssetForm(false)}>Cancel</button><button className="primary-button" type="submit">Save asset</button></div>
              </form>
            )}

            {loading ? <div className="empty-state">Loading equipment register…</div> : assets.length === 0 ? (
              <div className="empty-state"><div className="empty-icon">▦</div><strong>No compressor assets yet</strong><span>Add your first compressor to start building the fleet register.</span></div>
            ) : (
              <div className="table-wrap"><table><thead><tr><th>ASSET</th><th>FAMILY</th><th>LOCATION</th><th>STATUS</th></tr></thead><tbody>
                {assets.map((asset) => <tr key={asset.id}><td><strong>{asset.name}</strong><small>{asset.manufacturer || "Manufacturer not set"}{asset.model ? ` · ${asset.model}` : ""}</small></td><td>{asset.compressor_family.replaceAll("_", " ")}</td><td>{asset.location || "—"}</td><td><span className={`status-tag ${asset.operating_status}`}>{asset.operating_status}</span></td></tr>)}
              </tbody></table></div>
            )}
          </article>

          <article className="panel events-panel" id="events">
            <div className="panel-heading">
              <div><span className="eyebrow">OPERATOR WORKFLOW</span><h3>Alert review center</h3></div>
              <select className="filter-select" aria-label="Filter events" value={eventFilter} onChange={(event) => setEventFilter(event.target.value)}>
                <option value="all">All events</option><option value="open">Open</option><option value="acknowledged">Acknowledged</option><option value="investigating">Investigating</option><option value="resolved">Resolved</option>
              </select>
            </div>
            {loading ? <div className="empty-state">Loading event inbox…</div> : events.filter((item) => eventFilter === "all" || item.status === eventFilter).length === 0 ? (
              <div className="empty-state"><div className="empty-icon">◉</div><strong>No matching events</strong><span>New review candidates will appear here after an eligible acoustic screening.</span></div>
            ) : (
              <div className="event-list">{events.filter((item) => eventFilter === "all" || item.status === eventFilter).slice(0, 12).map((item) => (
                <button type="button" className={`event-row event-selectable ${selectedEventId === item.id ? "event-selected" : ""}`} key={item.id} onClick={() => setSelectedEventId(item.id)}>
                  <div className={`severity-mark ${item.severity}`} />
                  <div className="event-copy"><strong>{item.title}</strong><p>{item.description || "No additional details"}</p><small>{new Date(item.created_at).toLocaleString()}{item.occurrence_count && item.occurrence_count > 1 ? ` · ${item.occurrence_count} observations` : ""}</small></div>
                  <div className="event-actions"><span className={`status-tag ${item.status}`}>{statusLabel[item.status] || item.status}</span></div>
                </button>
              ))}</div>
            )}
            {events.find((item) => item.id === selectedEventId) && (() => {
              const item = events.find((candidate) => candidate.id === selectedEventId)!;
              return <div className="review-detail">
                <div className="review-detail-heading"><div><span className="eyebrow">SELECTED EVENT</span><strong>{item.title}</strong></div><span className={`status-tag ${item.status}`}>{statusLabel[item.status] || item.status}</span></div>
                <p>{item.description || "No additional details supplied."}</p>
                <div className="review-meta"><span>Occurrences <strong>{item.occurrence_count || 1}</strong></span><span>Last seen <strong>{item.last_seen_at ? new Date(item.last_seen_at).toLocaleString() : "—"}</strong></span></div>
                {item.status !== "resolved" && <div className="review-actions">
                  {item.status === "open" && <button className="secondary-button" onClick={() => void changeEventStatus(item, "acknowledged")}>Acknowledge</button>}
                  {item.status !== "investigating" && <button className="secondary-button" onClick={() => void changeEventStatus(item, "investigating")}>Investigate</button>}
                  <button className="primary-button" onClick={() => void changeEventStatus(item, "resolved")}>Resolve event</button>
                </div>}
                {selectedScreening && <div className="evidence-card">
                  <span className="eyebrow">LINKED SCREENING EVIDENCE</span>
                  <strong>{selectedScreening.original_filename}</strong>
                  <small>{selectedScreening.compressor_family.replaceAll("_", " ")} · {selectedScreening.operating_condition} · {new Date(selectedScreening.created_at).toLocaleString()}</small>
                  <div className="evidence-metrics">
                    <span>Flagged frames <strong>{selectedScreening.decision.frame_summary?.flagged_frame_count ?? "—"}</strong></span>
                    <span>Flagged ratio <strong>{selectedScreening.decision.frame_summary?.flagged_frame_ratio !== undefined ? (selectedScreening.decision.frame_summary.flagged_frame_ratio * 100).toFixed(1) + "%" : "—"}</strong></span>
                    <span>Longest run <strong>{selectedScreening.decision.frame_summary?.longest_consecutive_flagged_frames ?? "—"}</strong></span>
                  </div>
                  <p className="analysis-disclaimer">{selectedScreening.decision.message}</p>
                </div>}
              </div>;
            })()}
          </article>
        </section>

        <section className="panel screening-panel" aria-label="Recent acoustic screenings">
          <div className="panel-heading"><div><span className="eyebrow">MODEL SCREENING HISTORY</span><h3>Recent acoustic screenings</h3></div><span className="count-badge">{screenings.length} recent</span></div>
          {screenings.length === 0 ? <div className="empty-state">No baseline screenings recorded yet. Upload a recording to the scoring endpoint after registering an eligible model.</div> : (
            <div className="table-wrap"><table><thead><tr><th>TIME</th><th>ASSET</th><th>RECORDING</th><th>FAMILY / CONDITION</th><th>MODEL</th></tr></thead><tbody>
              {screenings.map((item) => <tr key={item.id}><td>{new Date(item.created_at).toLocaleString()}</td><td>{assets.find((asset) => asset.id === item.asset_id)?.name || "Unassigned"}</td><td><strong>{item.original_filename}</strong></td><td>{item.compressor_family.replaceAll("_", " ")} / {item.operating_condition}</td><td><small>{item.model_id.slice(0, 12)}…</small></td></tr>)}
            </tbody></table></div>
          )}
        </section>



        <section className="panel screening-panel" id="iitk-cnn-research">
          <div className="panel-heading">
            <div><span className="eyebrow">IITK RESEARCH MODEL · CPU INFERENCE</span><h3>Eight-state Log-Mel CNN screening</h3></div>
            <span className="live-state">RESEARCH ONLY</span>
          </div>
          <p className="live-intro">Run the trained single-machine IITK CNN against one 3.125-second WAV window. Audio must be mono or stereo PCM at 16 kHz. The model compares only the eight seeded IITK recording states.</p>
          <form className="frequency-compare-form" onSubmit={runIitkCnnScreening}>
            <label>WAV recording<input id="iitk-cnn-file" type="file" accept=".wav,audio/wav" onChange={(event) => setIitkCnnFile(event.target.files?.[0] || null)} /></label>
            <div className="live-buttons"><button className="primary-button" type="submit" disabled={iitkCnnBusy || iitkMicActive || !iitkCnnFile}>{iitkCnnBusy ? "Running CNN…" : "Screen WAV file"}</button></div>
          </form>
          <div className="live-buttons" style={{ marginTop: 12 }}>
            {!iitkMicActive
              ? <button className="primary-button" type="button" disabled={iitkMicBusy || iitkCnnBusy} onClick={() => void startIitkCnnMicrophone()}>{iitkMicBusy ? "Starting microphone…" : "Start live CNN microphone"}</button>
              : <button className="danger-button" type="button" disabled={iitkMicBusy} onClick={() => void stopIitkCnnMicrophone()}>{iitkMicBusy ? "Stopping…" : "Stop live CNN"}</button>}
            <span className={iitkMicActive ? "live-state active" : "live-state"}>{iitkMicActive ? "● CAPTURING · 3.125 s WINDOWS" : "MICROPHONE STANDBY"}</span>
          </div>
          {iitkCnnError && <div className="live-error" role="alert">{iitkCnnError}</div>}
          {iitkCnnResult && <div className="frequency-compare-results">
            <div className="live-chunk-heading"><strong>Top predicted recording state: {iitkCnnResult.top_prediction.class_name.replaceAll("_", " ")}</strong><span>{(iitkCnnResult.top_prediction.probability * 100).toFixed(1)}% model score</span></div>
            <div className="spectral-bands">
              {iitkCnnResult.class_probabilities.map((item) => <div className="spectral-band" key={item.class_name}>
                <div><span>{item.class_name.replaceAll("_", " ")}</span><strong>{(item.probability * 100).toFixed(1)}%</strong></div>
                <div className="spectral-track"><i style={{ width: `${Math.max(0, Math.min(100, item.probability * 100))}%` }} /></div>
              </div>)}
            </div>
            <small>{iitkCnnResult.message} · {iitkCnnResult.recording.window_seconds.toFixed(3)} s · {iitkCnnResult.recording.sample_rate_hz.toLocaleString()} Hz</small>
          </div>}
        </section>

        <section className="panel live-monitor-panel" id="live-monitor">
          <div className="panel-heading">
            <div><span className="eyebrow">REAL-TIME MICROPHONE INPUT</span><h3>Live acoustic monitoring</h3></div>
            <span className={liveMicActive ? "live-state active" : "live-state"}>{liveMicActive ? "● CAPTURING" : liveSession?.status === "stopped" ? "SESSION STOPPED" : "● STANDBY"}</span>
          </div>
          <p className="live-intro">Capture from this browser's microphone or connected USB audio interface. Audio is sent to the local API in two-second WAV windows.</p>
          <div className="live-controls">
            <label>Compressor asset<select value={selectedAssetId} onChange={(event) => setSelectedAssetId(event.target.value)} disabled={liveMicActive}>
              <option value="">Select asset</option>{assets.map((asset) => <option key={asset.id} value={asset.id}>{asset.name} · {asset.compressor_family.replaceAll("_", " ")}</option>)}
            </select></label>
            <label>Baseline model<select value={selectedModelId} onChange={(event) => setSelectedModelId(event.target.value)} disabled={liveMicActive || !selectedAssetId}>
              <option value="">Select model</option>{models.filter((model) => model.compressor_family === assets.find((asset) => asset.id === selectedAssetId)?.compressor_family && ["research_unvalidated", "eligible_for_review"].includes(model.status)).map((model) => <option key={model.id} value={model.id}>{model.operating_condition} · {model.status.replaceAll("_", " ")}</option>)}
            </select></label>
            <label>Operating condition<input value={liveCondition} onChange={(event) => setLiveCondition(event.target.value)} disabled={liveMicActive} placeholder="steady" /></label>
            <label>Measured RPM (optional)<input type="number" min="1" max="200000" value={liveRpm} onChange={(event) => { setLiveRpm(event.target.value); liveRpmRef.current = event.target.value; }} placeholder="e.g. 1800" /></label>
            <label>Load % (optional)<input type="number" min="0" max="100" value={liveLoad} onChange={(event) => { setLiveLoad(event.target.value); liveLoadRef.current = event.target.value; }} placeholder="0–100" /></label>
            <div className="live-buttons">
              {!liveMicActive ? <button className="primary-button" disabled={liveBusy || !selectedAssetId || !selectedModelId} onClick={() => void startLiveMonitoring()}>{liveBusy ? "Starting…" : "Start microphone"}</button> :
                <button className="danger-button" disabled={liveBusy} onClick={() => void stopLiveMonitoring()}>{liveBusy ? "Stopping…" : "Stop monitoring"}</button>}
            </div>
          </div>
          {liveError && <div className="live-error" role="alert">{liveError}</div>}
          {liveSession && <div className="live-session-meta"><span>Session <strong>{liveSession.id.slice(0, 8)}…</strong></span><span>Sample rate <strong>{(liveSession.sample_rate / 1000).toFixed(1)} kHz</strong></span><span>Chunks processed <strong>{liveSession.chunk_count}</strong></span><span>State <strong>{liveSession.status}</strong></span></div>}
          {latestTemporalSummary && <div className="live-temporal-summary">
            <span className="eyebrow">ROLLING TEMPORAL SCREEN</span>
            <strong>{latestTemporalSummary.state.replaceAll("_", " ")}</strong>
            <div className="live-session-meta">
              <span>Flagged windows <strong>{(latestTemporalSummary.flagged_chunk_ratio * 100).toFixed(0)}%</strong></span>
              <span>Consecutive <strong>{latestTemporalSummary.consecutive_flagged_chunks}</strong></span>
              <span>Latest score <strong>{latestTemporalSummary.latest_score?.toFixed(2) ?? "—"}</strong></span>
              <span>Score trend <strong>{latestTemporalSummary.score_slope_per_chunk.toFixed(3)} / chunk</strong></span>
              <span>RPM / load context <strong>{latestTemporalSummary.operating_context_status.replaceAll("_", " ")}</strong></span>
              <span>RPM spread <strong>{latestTemporalSummary.rpm_spread_percent !== null ? latestTemporalSummary.rpm_spread_percent.toFixed(1) + "%" : "—"}</strong></span>
              <span>Load spread <strong>{latestTemporalSummary.load_spread_points !== null ? latestTemporalSummary.load_spread_points.toFixed(1) + " pts" : "—"}</strong></span>
            </div>
            <p>{latestTemporalSummary.interpretation}</p>
          </div>}
          {liveChunks.at(-1)?.decision.spectral_analysis && (() => {
            const spectral = liveChunks.at(-1)!.decision.spectral_analysis!;
            return <div className="live-spectral-panel">
              <div className="live-chunk-heading"><strong>Live spectral profile</strong><span>{spectral.status.replaceAll("_", " ")}</span></div>
              <div className="spectral-metrics">
                <span>Centroid <strong>{spectral.spectral_centroid_hz.toFixed(0)} Hz</strong></span>
                <span>85% rolloff <strong>{spectral.rolloff_85_hz.toFixed(0)} Hz</strong></span>
                <span>Flatness <strong>{spectral.spectral_flatness.toFixed(3)}</strong></span>
                <span>Resolution <strong>{spectral.frequency_resolution_hz.toFixed(1)} Hz</strong></span>
              </div>
              <div className="spectral-bands">
                {spectral.band_energy_ratio.map((band) => <div className="spectral-band" key={band.band}>
                  <div><span>{band.band}</span><strong>{(band.energy_ratio * 100).toFixed(1)}%</strong></div>
                  <div className="spectral-track"><i style={{ width: `${Math.max(0, Math.min(100, band.energy_ratio * 100))}%` }} /></div>
                </div>)}
              </div>
              <p>{spectral.interpretation}</p>
            </div>;
          })()}
          {liveChunks.at(-1)?.decision.acoustic_diagnostics && (() => {
            const diagnostics = liveChunks.at(-1)!.decision.acoustic_diagnostics!;
            const harmonics = diagnostics.harmonic_analysis;
            const envelope = diagnostics.envelope_spectrum;
            const kurtosis = diagnostics.spectral_kurtosis;
            return <div className="live-advanced-diagnostics">
              <div className="live-chunk-heading"><strong>Advanced acoustic signature analysis</strong><span>DSP research descriptors</span></div>
              <div className="advanced-diagnostic-grid">
                <article>
                  <h4>Harmonic / shaft-order profile</h4>
                  <p>{harmonics.status === "rpm_required" ? "RPM is required for shaft-order mapping." : `Shaft frequency: ${harmonics.shaft_frequency_hz?.toFixed(2)} Hz at ${harmonics.rpm} RPM`}</p>
                  {harmonics.harmonics.length ? <div className="advanced-peak-list">{harmonics.harmonics.map((peak) => <span key={peak.order}>Order {peak.order} · {peak.observed_peak_hz.toFixed(1)} Hz · {(peak.relative_amplitude * 100).toFixed(0)}%</span>)}</div> : <small>No measurable harmonic candidates in the available band.</small>}
                </article>
                <article>
                  <h4>Envelope spectrum</h4>
                  <p>{envelope.status.replaceAll("_", " ")}{envelope.carrier_band_hz ? ` · ${envelope.carrier_band_hz[0]}–${envelope.carrier_band_hz[1]} Hz carrier band` : ""}</p>
                  {envelope.modulation_peaks.length ? <div className="advanced-peak-list">{envelope.modulation_peaks.slice(0, 6).map((peak) => <span key={peak.frequency_hz}> {peak.frequency_hz.toFixed(1)} Hz</span>)}</div> : <small>No clear modulation peaks reported.</small>}
                </article>
                <article>
                  <h4>Spectral kurtosis</h4>
                  <p>Highest excess kurtosis: {kurtosis.highest_excess_kurtosis.toFixed(2)}</p>
                  {kurtosis.peaks.length ? <div className="advanced-peak-list">{kurtosis.peaks.slice(0, 6).map((peak) => <span key={peak.frequency_hz}>{peak.frequency_hz.toFixed(1)} Hz · {peak.excess_kurtosis.toFixed(2)}</span>)}</div> : <small>No eligible spectral bins.</small>}
                </article>
              </div>
              <p>{diagnostics.shaft_order_note} These outputs describe signal behavior; they do not identify a damaged component or a named fault.</p>
            </div>;
          })()}
          {liveChunks.at(-1)?.decision.signature_comparison && (() => {
            const signature = liveChunks.at(-1)!.decision.signature_comparison!;
            return <div className="live-signature-panel">
              <div className="live-chunk-heading"><strong>Healthy acoustic signature comparison</strong><span>{signature.status.replaceAll("_", " ")}</span></div>
              <p>{signature.interpretation}</p>
              {signature.comparable ? <div className="signature-feature-list">
                {(signature.feature_comparisons || []).map((feature) => <div className="signature-feature" key={feature.feature}>
                  <span>{feature.feature.replaceAll("_", " ")}</span><strong>{feature.current_median.toFixed(3)}</strong>
                  <small>Healthy range: {feature.reference_q05.toFixed(3)} – {feature.reference_q95.toFixed(3)}</small>
                  <em className={feature.within_reference_envelope ? "signature-in-range" : "signature-out-range"}>{feature.within_reference_envelope ? "Within reference" : "Outside reference"}</em>
                </div>)}
              </div> : <div className="signature-context-gaps">{[
                ...(signature.missing_reference_fields || []).map((field) => `Reference missing: ${field}`),
                ...(signature.missing_live_fields || []).map((field) => `Live context missing: ${field}`),
                ...(signature.mismatched_fields || []).map((field) => `Context mismatch: ${field}`),
              ].map((item) => <span key={item}>{item.replaceAll("_", " ")}</span>)}</div>}
            </div>;
          })()}
          {liveChunks.at(-1)?.decision.spectrogram && (() => {
            const spectrogram = liveChunks.at(-1)!.decision.spectrogram!;
            return <div className="live-spectrogram-panel">
              <div className="live-chunk-heading"><strong>Live time-frequency spectrogram</strong><span>{spectrogram.frequency_bin_count} × {spectrogram.time_bin_count} bins</span></div>
              <div className="spectrogram-axis-labels"><span>High frequency</span><span>Low frequency</span></div>
              <div className="spectrogram-heatmap" role="img" aria-label="Chunk-relative log-power spectrogram; frequency increases from bottom to top and time moves left to right" style={{ gridTemplateColumns: `repeat(${spectrogram.time_bin_count}, minmax(0, 1fr))` }}>
                {spectrogram.values.slice().reverse().flatMap((row, rowIndex) => row.map((value, columnIndex) => <i key={`${rowIndex}-${columnIndex}`} style={{ opacity: 0.08 + value * 0.92 }} title={`${spectrogram.frequency_bins_hz[spectrogram.frequency_bin_count - rowIndex - 1].toFixed(0)} Hz · ${spectrogram.time_bins_seconds[columnIndex].toFixed(2)} s · ${Math.round(value * 60 - 60)} dB relative`} />))}
              </div>
              <div className="spectrogram-time-axis"><span>Earlier</span><span>Time →</span><span>Later</span></div>
              <p>{spectrogram.interpretation}</p>
            </div>;
          })()}
          <div className="live-chunk-list">
            <div className="live-chunk-heading"><strong>Recent live windows</strong><span>{liveChunks.length} shown</span></div>
            {liveChunks.length === 0 ? <div className="history-empty">Start microphone monitoring to see rolling acoustic screening results.</div> :
              [...liveChunks].reverse().map((chunk) => <div className="live-chunk-row" key={chunk.chunk_id}>
                <span className="chunk-sequence">#{chunk.sequence}</span>
                <div><strong>{chunk.decision.persistence_candidate ? "Review candidate" : "No persistence candidate"}</strong><small>{new Date(chunk.created_at).toLocaleTimeString()} · {chunk.duration_seconds.toFixed(1)} s · quality: {chunk.quality.status || "passed"}</small></div>
                <span className={chunk.decision.persistence_candidate ? "chunk-result flagged" : "chunk-result"}>{chunk.decision.persistence_candidate ? "REVIEW" : "SCREENED"}</span>
              </div>)}
          </div>
          <p className="analysis-disclaimer">Research screening only. Microphone capture is browser-based; use localhost or HTTPS and grant permission. Results are not fault diagnoses or production alarms. Browser acoustic processing and operating conditions may differ from the field installation.</p>
        </section>

        <section className="analysis-workspace" id="analysis">
          <div className="section-heading"><div><span className="eyebrow">SIGNAL INSPECTION</span><h2>Acoustic analysis lab</h2><p>Upload a short recording and inspect its signal quality and extracted acoustic features.</p></div><span className="research-tag">NO FAULT CLASSIFIER ENABLED</span></div>
          <div className="content-grid analysis-grid">
            <article className="panel">
              <div className="panel-heading"><div><span className="eyebrow">NEW INSPECTION</span><h3>Analyze recording</h3></div></div>
              <form className="analysis-form" onSubmit={analyzeRecording}>
                <label>Compressor asset
                  <select required value={selectedAssetId} onChange={(event) => { setSelectedAssetId(event.target.value); setAnalysisResult(null); }}>
                    <option value="">Select a registered compressor</option>
                    {assets.map((asset) => <option key={asset.id} value={asset.id}>{asset.name} · {asset.compressor_family.replaceAll("_", " ")}</option>)}
                  </select>
                </label>
                <label>Audio file
                  <input id="audio-file" type="file" accept=".wav,.flac,.ogg,.aiff,.aif,audio/*" required onChange={(event) => setSelectedFile(event.target.files?.[0] || null)} />
                  <small>WAV, FLAC, OGG or AIFF · up to 25 MiB · maximum 60 seconds</small>
                </label>
                <button className="primary-button" type="submit" disabled={analysisBusy || !selectedAssetId || !selectedFile}>{analysisBusy ? "Analyzing recording…" : "Run acoustic inspection"}</button>
              </form>
              {analysisResult && <div className="analysis-result">
                <div className="result-title"><strong>Inspection complete</strong><span className="status-tag acknowledged">Analysis only</span></div>
                <div className="result-metrics">
                  <div><small>DURATION</small><strong>{analysisResult.recording.duration_seconds.toFixed(2)} s</strong></div>
                  <div><small>SAMPLE RATE</small><strong>{(analysisResult.recording.sample_rate / 1000).toFixed(1)} kHz</strong></div>
                  <div><small>CHANNELS</small><strong>{analysisResult.recording.channels}</strong></div>
                  <div><small>RMS LEVEL</small><strong>{analysisResult.quality.rms.toFixed(4)}</strong></div>
                  <div><small>PEAK AMPLITUDE</small><strong>{analysisResult.quality.peak_amplitude.toFixed(4)}</strong></div>
                  <div><small>CLIPPED SAMPLES</small><strong>{(analysisResult.quality.clipped_sample_fraction * 100).toFixed(2)}%</strong></div>
                </div>
                <audio controls preload="metadata" src={"/api/v1/analyses/" + analysisResult.analysis_id + "/recording"} />
                <p className="analysis-disclaimer">{analysisResult.decision.message}</p>
              </div>}
              <div className="baseline-screening">
                <div className="panel-heading"><div><span className="eyebrow">RESEARCH BASELINE</span><h3>Run anomaly screening</h3></div><span className="research-tag">NOT A DIAGNOSIS</span></div>
                <form className="analysis-form" onSubmit={scoreBaselineRecording}>
                  <label>Registered model
                    <select required value={selectedModelId} onChange={(event) => { setSelectedModelId(event.target.value); setBaselineResult(null); }} disabled={!selectedAssetId}>
                      <option value="">Select a compatible baseline</option>
                      {models.filter((model) => model.compressor_family === assets.find((asset) => asset.id === selectedAssetId)?.compressor_family && ["research_unvalidated", "eligible_for_review"].includes(model.status)).map((model) => <option key={model.id} value={model.id}>{model.compressor_family.replaceAll("_", " ")} · {model.operating_condition} · {model.status.replaceAll("_", " ")}</option>)}
                    </select>
                    {models.length === 0 && <small>No registered models found. Train and register a healthy baseline using the CLI first.</small>}
                  </label>
                  <label>Screening audio
                    <input id="baseline-audio-file" type="file" accept=".wav,.flac,.ogg,.aiff,.aif,audio/*" required onChange={(event) => setBaselineFile(event.target.files?.[0] || null)} />
                    <small>Audio is quality-gated before scoring. The uploaded file is temporary and is not retained by baseline screening.</small>
                  </label>
                  <button className="primary-button" type="submit" disabled={analysisBusy || !selectedAssetId || !selectedModelId || !baselineFile}>{analysisBusy ? "Screening…" : "Score against baseline"}</button>
                </form>
                {baselineResult && <div className="analysis-result">
                  <div className="result-title"><strong>Research screening complete</strong><span className="status-tag acknowledged">{baselineResult.decision.persistence_candidate ? "Review candidate" : "No persistence candidate"}</span></div>
                  <p className="analysis-disclaimer">{baselineResult.decision.message}</p>
                  {baselineResult.generated_event && <p className="generated-event-note">{baselineResult.generated_event.deduplicated ? "Updated existing" : "Created new"} review event · {baselineResult.generated_event.occurrence_count} observation(s). Select it in the Alert Review Center above.</p>}
                </div>}
              </div>
            </article>
            <article className="panel">
              <div className="panel-heading"><div><span className="eyebrow">ASSET CONTEXT</span><h3>Selected compressor</h3></div></div>
              {assets.find((asset) => asset.id === selectedAssetId) ? (
                <div className="asset-detail">
                  <strong>{assets.find((asset) => asset.id === selectedAssetId)?.name}</strong>
                  <span>{assets.find((asset) => asset.id === selectedAssetId)?.compressor_family.replaceAll("_", " ")}</span>
                  <small>{assets.find((asset) => asset.id === selectedAssetId)?.location || "Location not set"}</small>
                  <div className="history-heading">Recording history <span>{assetHistory.length}</span></div>
                  {assetHistory.length === 0 ? <div className="history-empty">No recordings for this compressor yet.</div> : assetHistory.map((item) => (
                    <div className="history-item" key={item.id}>
                      <div><strong>{item.original_filename}</strong><small>{new Date(item.created_at).toLocaleString()} · {item.duration_seconds.toFixed(1)} s</small></div>
                      <audio controls preload="none" src={"/api/v1/analyses/" + item.id + "/recording"} />
                    </div>
                  ))}
                </div>
              ) : <div className="empty-state"><strong>No asset selected</strong><span>Register a compressor first, then associate recordings with it.</span></div>}
            </article>
          </div>
          {analysisResult && <article className="panel feature-panel">
            <div className="panel-heading"><div><span className="eyebrow">DSP FEATURE SUMMARY</span><h3>Extracted acoustic features</h3></div><span className="count-badge">{Object.keys(analysisResult.features).length} features</span></div>
            <div className="feature-grid">{Object.entries(analysisResult.features).map(([name, values]) => <div className="feature-tile" key={name}><span>{name.replaceAll("_", " ")}</span><strong>{values.mean.toFixed(4)}</strong><small>Maximum {values.max.toFixed(4)}</small></div>)}</div>
          </article>}
        </section>
        <section className="model-registry-section" id="models">
          <div className="section-heading">
            <div><span className="eyebrow">MODEL GOVERNANCE</span><h2>Baseline model registry</h2><p>Inspect registered research models and their evaluation state. Model registration alone does not mean field approval.</p></div>
            <span className="research-tag">NO PRODUCTION-APPROVED MODELS</span>
          </div>
          <article className="panel">
            <div className="panel-heading"><div><span className="eyebrow">REGISTERED ARTIFACT METADATA</span><h3>Available baseline models</h3></div><span className="count-badge">{models.length} registered</span></div>
            {models.length === 0 ? <div className="empty-state"><strong>No baseline models registered</strong><span>Train a healthy-only baseline from curated recordings, then register its artifact with the CLI.</span></div> : (
              <div className="model-registry-grid">{models.map((model) => (
                <article className="model-registry-card" key={model.id}>
                  <div className="model-registry-heading"><strong>{model.compressor_family.replaceAll("_", " ")}</strong><span className={`status-tag ${model.status}`}>{model.status.replaceAll("_", " ")}</span></div>
                  <div className="model-registry-condition">{model.operating_condition.replaceAll("_", " ")}</div>
                  <div className="model-registry-meta"><span>Evaluation state</span><strong>{model.evaluation_status.replaceAll("_", " ")}</strong></div>
                  <small title={model.id}>Model ID · {model.id}</small>
                </article>
              ))}</div>
            )}
            <p className="analysis-disclaimer">Only compatible research models are selectable for live monitoring and baseline screening. Artifact paths and private model contents are not exposed in the dashboard.</p>
          </article>
        </section>
        <section className="signature-library-section" id="signature-library">
          <div className="section-heading">
            <div><span className="eyebrow">ENGINEERING REFERENCE · RESEARCH ONLY</span><h2>Compressor acoustic signature library</h2><p>Interpret acoustic observations in the context of compressor construction, geometry, RPM and operating state.</p></div>
            <span className="research-tag">HYPOTHESES · NOT DIAGNOSES</span>
          </div>
          {signatureLibrary ? <>
            <article className="frequency-compare-panel">
              <div className="panel-heading"><div><span className="eyebrow">MEASURED AUDIO · EXPLICIT TOLERANCE</span><h3>Compare theoretical frequencies with recording peaks</h3></div><span className="research-tag">RESEARCH ONLY</span></div>
              <p>Upload a recording and enter measured shaft RPM. Add only component geometry confirmed from OEM data or inspection. Peak matches are frequency proximity observations, not fault confirmation.</p>
              <form className="frequency-compare-form" onSubmit={compareFrequencyRecording}>
                <label>Audio recording<input type="file" accept="audio/*,.wav,.flac,.ogg,.aiff" onChange={(event) => setFrequencyFile(event.target.files?.[0] || null)} required /></label>
                <label>Measured shaft RPM<input type="number" min="1" max="200000" step="any" value={frequencyRpm} onChange={(event) => setFrequencyRpm(event.target.value)} required /></label>
                <label>User tolerance (Hz)<input type="number" min="0.01" max="500" step="any" value={frequencyTolerance} onChange={(event) => setFrequencyTolerance(event.target.value)} required /></label>
                <div className="frequency-geometry-group">
                  <strong>Rolling-element bearing geometry · optional</strong>
                  <label>Element count<input type="number" min="1" max="100" value={bearingCount} onChange={(event) => setBearingCount(event.target.value)} placeholder="e.g. 8" /></label>
                  <label>Element diameter (mm)<input type="number" min="0.001" step="any" value={bearingElementDiameter} onChange={(event) => setBearingElementDiameter(event.target.value)} placeholder="OEM value" /></label>
                  <label>Pitch diameter (mm)<input type="number" min="0.001" step="any" value={bearingPitchDiameter} onChange={(event) => setBearingPitchDiameter(event.target.value)} placeholder="OEM value" /></label>
                  <label>Contact angle (°)<input type="number" min="0" max="90" step="any" value={bearingContactAngle} onChange={(event) => setBearingContactAngle(event.target.value)} /></label>
                </div>
                <div className="frequency-geometry-group">
                  <strong>Other rotating components · optional</strong>
                  <label>Blade / vane / lobe count<input type="number" min="1" max="10000" value={passingCount} onChange={(event) => setPassingCount(event.target.value)} placeholder="Verified count" /></label>
                  <label>Gear tooth count<input type="number" min="1" max="10000" value={gearToothCount} onChange={(event) => setGearToothCount(event.target.value)} placeholder="Verified tooth count" /></label>
                  <label>Gear shaft RPM<input type="number" min="1" max="200000" step="any" value={gearShaftRpm} onChange={(event) => setGearShaftRpm(event.target.value)} placeholder="Defaults to shaft RPM" /></label>
                </div>
                <button className="primary-button" type="submit" disabled={frequencyCompareBusy || !frequencyFile}>{frequencyCompareBusy ? "Comparing…" : "Analyze and compare peaks"}</button>
              </form>
              {frequencyCompareError && <div className="live-error" role="alert">{frequencyCompareError}</div>}
              {frequencyCompareResult && <div className="frequency-compare-results">
                <div className="live-session-meta"><span>Recording <strong>{frequencyCompareResult.duration_seconds.toFixed(1)} s</strong></span><span>Sample rate <strong>{(frequencyCompareResult.sample_rate_hz / 1000).toFixed(1)} kHz</strong></span><span>FFT resolution <strong>{frequencyCompareResult.frequency_resolution_hz.toFixed(2)} Hz</strong></span><span>Peaks ranked <strong>{frequencyCompareResult.observed_peaks.length}</strong></span></div>
                {frequencyCompareResult.interpretation.resolution_warning && <p className="frequency-warning">{frequencyCompareResult.interpretation.resolution_warning}</p>}
                <div className="frequency-comparison-table"><table><thead><tr><th>Reference</th><th>Theoretical</th><th>Observed peak</th><th>Δ Hz</th><th>Result</th></tr></thead><tbody>
                  {frequencyCompareResult.comparisons.map((item) => <tr key={item.signature_id}><td>{item.signature_id.replaceAll("_", " ")}</td><td>{item.theoretical_frequency_hz.toFixed(2)} Hz</td><td>{item.observed_peak_hz === null ? "—" : item.observed_peak_hz.toFixed(2) + " Hz"}</td><td>{item.delta_hz === null ? "—" : item.delta_hz.toFixed(2)}</td><td><span className={item.observed_peak_hz === null ? "frequency-no-match" : "frequency-match"}>{item.status.replaceAll("_", " ")}</span></td></tr>)}
                </tbody></table></div>
                <p>{frequencyCompareResult.interpretation.message}</p>
                <small>All matches use the user-entered ±{frequencyTolerance} Hz tolerance. No fault is diagnosed or confirmed.</small>
              </div>}
            </article>
            <div className="signature-library-controls">
              <label>Compressor family
                <select value={signatureFamilyFilter} onChange={(event) => setSignatureFamilyFilter(event.target.value)}>
                  <option value="all">All families</option>
                  {signatureLibrary.family_guidance.map((item) => <option key={item.family_id} value={item.family_id}>{item.label}</option>)}
                </select>
              </label>
              <label>Search acoustic observations
                <input value={signatureSearch} onChange={(event) => setSignatureSearch(event.target.value)} placeholder="e.g. envelope, pulsation, bearing..." />
              </label>
            </div>
            {(() => {
              const selectedFamily = signatureLibrary.family_guidance.find((item) => item.family_id === signatureFamilyFilter);
              const allowed = selectedFamily?.priority_phenomena;
              const query = signatureSearch.trim().toLowerCase();
              const phenomena = signatureLibrary.phenomena.filter((item) =>
                (!allowed || allowed.includes(item.id)) &&
                (!query || [item.label, item.what_it_means, ...item.descriptors, ...item.possible_mechanisms].join(" ").toLowerCase().includes(query)),
              );
              return <>
                {selectedFamily && <article className="signature-family-guidance">
                  <h3>{selectedFamily.label} · mechanism-aware context</h3>
                  <p>{selectedFamily.mechanism_focus.join(" · ")}</p>
                  <strong>Metadata required before interpretation</strong>
                  <div className="signature-chip-list">{selectedFamily.must_capture.map((item) => <span key={item}>{item}</span>)}</div>
                </article>}
                <div className="signature-phenomena-grid">
                  {phenomena.map((item) => <article className="signature-phenomenon-card" key={item.id}>
                    <div className="signature-card-heading"><h3>{item.label}</h3><span>{item.descriptors.join(" · ")}</span></div>
                    <p>{item.what_it_means}</p>
                    <div><strong>Possible physical sources</strong><ul>{item.possible_mechanisms.map((value) => <li key={value}>{value}</li>)}</ul></div>
                    <div><strong>Context needed</strong><ul>{item.required_context.map((value) => <li key={value}>{value}</li>)}</ul></div>
                    <div><strong>Independent corroboration</strong><ul>{item.corroboration.map((value) => <li key={value}>{value}</li>)}</ul></div>
                    <div className="signature-limitations"><strong>Important limitations</strong><ul>{item.limitations.map((value) => <li key={value}>{value}</li>)}</ul></div>
                  </article>)}
                  {phenomena.length === 0 && <div className="empty-state">No signature reference matches this search.</div>}
                </div>
              </>;
            })()}
            <div className="candidate-hypotheses">
              <div className="panel-heading"><div><span className="eyebrow">EVIDENCE GATES</span><h3>Candidate hypotheses · never auto-classified</h3></div></div>
              <div className="hypothesis-grid">{signatureLibrary.candidate_hypotheses.map((item) => <article key={item.id}>
                <h4>{item.label}</h4>
                <strong>Supporting observations</strong><ul>{item.supporting_observations.map((value) => <li key={value}>{value}</li>)}</ul>
                <strong>Geometry / machine data</strong><ul>{item.required_geometry.map((value) => <li key={value}>{value}</li>)}</ul>
                <strong>Independent evidence</strong><ul>{item.independent_evidence.map((value) => <li key={value}>{value}</li>)}</ul>
                <p>{item.do_not_conclude}</p>
              </article>)}</div>
            </div>
            <div className="signature-validation-strip"><strong>Validation gate</strong><span>{signatureLibrary.validation_requirements.safety}</span><ul>{signatureLibrary.validation_requirements.evaluation_requirements.map((value) => <li key={value}>{value}</li>)}</ul></div>
          </> : <div className="empty-state">Signature reference library is unavailable.</div>}
        </section>
        <section className="notice-panel">
          <div className="notice-icon">ⓘ</div>
          <div><strong>Research screening is not a fault diagnosis</strong><p>Registered healthy baselines can flag persistent acoustic deviations for operator review. No named mechanical fault is inferred, and these research events are not production safety alarms.</p></div>
          <span className="research-tag">MODEL VALIDATION PENDING</span>
        </section>
        <footer>LOCAL-FIRST INDUSTRIAL AI <span>·</span> UNIVERSAL COMPRESSOR ACOUSTIC INTELLIGENCE</footer>
      </main>
    </div>
  );
}

export default App;
