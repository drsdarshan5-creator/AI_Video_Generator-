import { useEffect, useRef, useState } from 'react';
import {
  analyzeStory,
  checkRenderStatus,
  exportScreenplay,
  generateSceneAudio,
  generateSceneVideo,
  generateMovieReferences,
  generateStoryboard,
  generateVoicePreview,
  getConfiguredProviders,
  getProviderCatalog,
  getErrorDetails,
  renderMovie,
  resolveMediaUrl,
  saveCharacter,
  saveScene,
} from './services/api';

const STEPS = [
  { id: 1, title: 'Create', subtitle: 'Your story' },
  { id: 2, title: 'Visualize', subtitle: 'Choose a look' },
  { id: 3, title: 'Produce', subtitle: 'Make your movie' },
];
const SCENE_VIDEO_PROVIDER = 'cogvideox';
const VISUAL_STYLES = {
  'Cinematic Realistic': 'cinematic realism, natural human motion, realistic film lighting',
  Animation: 'polished cinematic 3D animation, expressive character animation',
  Anime: 'cinematic anime illustration, expressive anime character animation',
  Stylized: 'distinctive stylized cinema, intentional art direction and color palette',
};
const QUALITY_PRESETS = {
  Fast: { resolution: '720p', fps: 24 },
  Balanced: { resolution: '1080p', fps: 24 },
  'High Quality': { resolution: '1080p', fps: 30 },
};
const PROVIDER_LABELS = {
  image: { placeholder: 'Placeholder images', onnx_directml: 'AI Image Generation' },
  voice: { placeholder: 'Placeholder voice', piper_onnx: 'Piper ONNX' },
  video: { placeholder: 'Placeholder video', cogvideox: 'CogVideoX' },
  audio: { placeholder: 'Placeholder audio', local_audio: 'Procedural Audio', ai_audio: 'AudioLDM 2' },
};

function providerLabel(kind, provider) {
  if (!provider) return 'Checking configuration';
  return PROVIDER_LABELS[kind]?.[provider] || 'Custom provider';
}

const POLL_INTERVAL_MS = Math.max(
  1000,
  Number(import.meta.env.VITE_MOVIE_POLL_INTERVAL_MS) || 2500,
);
const POLL_TIMEOUT_MS = Math.max(
  POLL_INTERVAL_MS,
  Number(import.meta.env.VITE_MOVIE_POLL_TIMEOUT_MS) || 30 * 60 * 1000,
);

function audioTypeLabel(audioType) {
  return {
    ambience: 'Ambience',
    sound_effect: 'Sound effect',
    music: 'Music',
  }[audioType] || 'Ambience';
}

function sceneAudioSuggestion(scene) {
  const action = (scene.action_description || '').toLowerCase();
  const environment = [
    scene.heading,
    scene.location,
    scene.weather,
    scene.action_description,
  ].filter(Boolean).join(' ').toLowerCase();
  if (/\b(footsteps?|steps?|running|run|door|slam|explosion|blast|vehicle|car|truck|engine|impact|crash|gunfire|knock|splash)\b/.test(action)) {
    return 'sound_effect';
  }
  if (/\b(rain|rainfall|wind|storm|city|urban|street|forest|woods|crowd|market|ocean|sea|waves|river|birds|traffic|room tone)\b/.test(environment)) {
    return 'ambience';
  }
  if (/\b(dramatic|tense|suspense|romantic|emotional|hopeful|melancholy|eerie|mysterious|uplifting|joyful)\b/.test(scene.mood || '')) {
    return 'music';
  }
  return 'ambience';
}

function durationLabel(seconds) {
  const safeSeconds = Math.max(0, Math.round(Number(seconds) || 0));
  const minutes = Math.floor(safeSeconds / 60);
  const remainder = safeSeconds % 60;
  return minutes ? `${minutes}m ${remainder}s` : `${remainder}s`;
}

function movieStage(job) {
  if (job?.status === 'completed') return 'Completed';
  if (job?.status === 'failed') return 'Needs attention';
  const message = (job?.message || '').toLowerCase();
  if (message.includes('dialogue') || message.includes('narration')) return 'Generating voice';
  if (message.includes('audio assets')) return 'Generating sound';
  if (message.includes('synchroniz')) return 'Finalizing sound';
  if (message.includes('validat') || message.includes('prepar')) return 'Preparing scenes';
  if (message.includes('assembling') || message.includes('encoding')) return 'Assembling movie';
  return 'Generating your movie';
}

function providerReadiness(catalog, capability, providerName) {
  if (!catalog) return 'Checking';
  const selected = catalog.capabilities?.[capability]?.providers?.find(
    (provider) => provider.id === providerName,
  );
  if (!selected) return 'Unavailable';
  return selected.available
    ? selected.status === 'configured' ? 'Configured' : 'Ready'
    : 'Unavailable';
}

function responseAssetState(response, kind) {
  const providerStatus = response?.status || (response?.[`${kind}_url`] ? 'generated' : 'failed');
  const status = providerStatus === 'placeholder' ? 'unavailable' : providerStatus;
  const rawMessage = response?.error || response?.message || null;
  const failureMessages = {
    image: 'Storyboard generation failed. Check the configured image provider.',
    video: 'Scene video generation failed. Check the configured video provider.',
    audio: 'Audio generation failed. Check the configured audio provider.',
  };
  const message = status === 'failed'
    ? failureMessages[kind]
    : status === 'unavailable'
      ? `${kind[0].toUpperCase()}${kind.slice(1)} is unavailable right now.`
      : rawMessage;
  return {
    status,
    url: status === 'generated' ? response?.[`${kind}_url`] || null : null,
    prompt: response?.visual_prompt || response?.metadata?.prompt || null,
    provider: response?.provider_name || response?.provider || null,
    message,
    error: rawMessage ? { message: rawMessage, detail: rawMessage } : null,
  };
}

function ErrorDetails({ error }) {
  const details = getErrorDetails(error);
  if (!details) return null;
  return (
    <details className="technical-details">
      <summary>Technical details</summary>
      <pre>{details}</pre>
    </details>
  );
}

function ProviderSelector({ catalog, capability, value, onChange }) {
  const options = catalog?.capabilities?.[capability]?.providers || [];
  const selected = options.find((option) => option.id === value);
  const labels = {
    story: 'Story planning provider',
    image: 'Image generation provider',
    video: 'Video generation provider',
    voice: 'Voice provider',
    audio: 'Audio provider',
  };
  return (
    <label className="field advanced-provider-field">
      <span>{labels[capability] || capability.replace(/_/g, ' ')}</span>
      <select value={value || ''} onChange={(event) => onChange(event.target.value)}>
        {!options.length && <option value="">Checking availability…</option>}
        {options.map((option) => (
          <option value={option.id} key={option.id} disabled={!option.available}>
            {option.label}{option.available ? '' : ' — unavailable'}
          </option>
        ))}
      </select>
      <small className={`provider-readiness ${selected?.available ? 'is-ready' : ''}`}>
        {selected?.status === 'configured'
          ? 'Configured; generation will validate real output.'
          : selected?.status === 'ready'
          ? 'Ready'
          : selected?.message || 'Provider readiness is being checked.'}
      </small>
    </label>
  );
}

export default function App() {
  const [currentStep, setCurrentStep] = useState(1);
  const [titleInput, setTitleInput] = useState('');
  const [storyText, setStoryText] = useState('');
  const [originalPrompt, setOriginalPrompt] = useState('');
  const [genre, setGenre] = useState('');
  const [language, setLanguage] = useState('');
  const [targetDuration, setTargetDuration] = useState(3);
  const [storyData, setStoryData] = useState(null);
  const [referenceCandidates, setReferenceCandidates] = useState([]);
  const [recommendedReferenceId, setRecommendedReferenceId] = useState(null);
  const [referenceResponse, setReferenceResponse] = useState(null);
  const [referenceError, setReferenceError] = useState(null);
  const [referenceLoading, setReferenceLoading] = useState(false);
  const [selectedReference, setSelectedReference] = useState(null);
  const [visualStyle, setVisualStyle] = useState('Cinematic Realistic');
  const [movieQuality, setMovieQuality] = useState('Balanced');
  const [screenplay, setScreenplay] = useState(null);
  const [screenplayError, setScreenplayError] = useState('');
  const [storyError, setStoryError] = useState(null);
  const [storyLoading, setStoryLoading] = useState(false);
  const [providers, setProviders] = useState(null);
  const [providerCatalog, setProviderCatalog] = useState(null);
  const [selectedProviders, setSelectedProviders] = useState({});
  const [providerError, setProviderError] = useState(null);
  const [sceneAssets, setSceneAssets] = useState({});
  const [voiceAssets, setVoiceAssets] = useState({});
  const [audioTypes, setAudioTypes] = useState({});
  const [movieTitle, setMovieTitle] = useState('');
  const [movieResolution, setMovieResolution] = useState('1080p');
  const [movieFps, setMovieFps] = useState(24);
  const [movieJob, setMovieJob] = useState(null);
  const [movieError, setMovieError] = useState(null);
  const [moviePollError, setMoviePollError] = useState('');
  const [moviePollTimedOut, setMoviePollTimedOut] = useState(false);
  const [movieStarting, setMovieStarting] = useState(false);
  const [advancedToolsOpen, setAdvancedToolsOpen] = useState(false);
  const [createAdvancedOpen, setCreateAdvancedOpen] = useState(false);
  const [visualAdvancedOpen, setVisualAdvancedOpen] = useState(false);
  const [productionPhase, setProductionPhase] = useState('');
  const [productionSceneNumber, setProductionSceneNumber] = useState(null);
  const [editingCharacterId, setEditingCharacterId] = useState(null);
  const [characterEdit, setCharacterEdit] = useState({ name: '', description: '' });
  const [editingSceneNumber, setEditingSceneNumber] = useState(null);
  const [sceneEdit, setSceneEdit] = useState(null);
  const [sceneSaveError, setSceneSaveError] = useState(null);
  const [characterSaveError, setCharacterSaveError] = useState(null);
  const videoRef = useRef(null);

  useEffect(() => {
    const controller = new AbortController();
    getConfiguredProviders(controller.signal)
      .then(setProviders)
      .catch((error) => {
        if (error.name !== 'AbortError') setProviderError(error);
      });
    getProviderCatalog(controller.signal)
      .then((catalog) => {
        setProviderCatalog(catalog);
        setSelectedProviders((current) => {
          const defaults = Object.fromEntries(
            Object.entries(catalog.capabilities || {}).map(([capability, value]) => [
              capability,
              value.configured,
            ]),
          );
          return { ...defaults, ...current };
        });
      })
      .catch((error) => {
        if (error.name !== 'AbortError') setProviderError(error);
      });
    return () => controller.abort();
  }, []);

  const movieId = movieJob?.movie_id;
  const movieStatus = movieJob?.status;

  useEffect(() => {
    if (!movieId || movieStatus !== 'processing') return undefined;

    let active = true;
    let inFlight = false;
    let timerId;
    let controller;
    const startedAt = Date.now();

    const poll = async () => {
      if (!active || inFlight) return;
      if (Date.now() - startedAt >= POLL_TIMEOUT_MS) {
        setMoviePollTimedOut(true);
        return;
      }

      inFlight = true;
      let terminalStatus = false;
      controller = new AbortController();
      try {
        const latest = await checkRenderStatus(movieId, controller.signal);
        if (active) {
          setMovieJob(latest);
          setMoviePollError('');
        }
        if (latest.status === 'completed' || latest.status === 'failed') {
          terminalStatus = true;
          return;
        }
      } catch (error) {
        if (active && error.name !== 'AbortError') {
          setMoviePollError(error.message || 'Movie status could not be retrieved.');
        }
      } finally {
        inFlight = false;
        if (active && !terminalStatus) {
          if (Date.now() - startedAt >= POLL_TIMEOUT_MS) {
            setMoviePollTimedOut(true);
          } else {
            timerId = window.setTimeout(poll, POLL_INTERVAL_MS);
          }
        }
      }
    };

    timerId = window.setTimeout(poll, POLL_INTERVAL_MS);
    return () => {
      active = false;
      window.clearTimeout(timerId);
      controller?.abort();
    };
  }, [movieId, movieStatus]);

  const updateSceneAsset = (sceneNumber, kind, asset) => {
    setSceneAssets((current) => ({
      ...current,
      [sceneNumber]: {
        ...current[sceneNumber],
        [kind]: { ...current[sceneNumber]?.[kind], ...asset },
      },
    }));
  };

  const updateSceneRecord = (sceneNumber, updates) => {
    setStoryData((current) => {
      if (!current) return current;
      return {
        ...current,
        scenes: current.scenes.map((scene) =>
          scene.scene_number === sceneNumber ? { ...scene, ...updates } : scene,
        ),
      };
    });
  };

  const handleGenerateReferences = async (targetStory, append = false) => {
    if (!targetStory?.story_id) return;
    setReferenceLoading(true);
    setReferenceError(null);
    try {
      const response = await generateMovieReferences({
        story_id: targetStory.story_id,
        count: 3,
        seed: Math.floor(Date.now() % 2147483647),
        provider: selectedProviders.image || undefined,
      });
      setReferenceResponse(response);
      setRecommendedReferenceId((current) =>
        response.recommended_reference_id || (append ? current : null),
      );
      setReferenceCandidates((current) =>
        append ? [...current, ...response.candidates] : response.candidates,
      );
      if (response.status !== 'generated') {
        setReferenceError({
          message: response.message || 'Visual references are not available right now.',
          error: response.error,
        });
      }
    } catch (error) {
      setReferenceError({
        message: 'CineAI couldn’t prepare visual references for this story.',
        error,
      });
    } finally {
      setReferenceLoading(false);
    }
  };

  const handleAnalyze = async (event) => {
    event.preventDefault();
    if (storyText.trim().length < 10) {
      setStoryError({ message: 'Enter at least 10 characters of story text to analyze.' });
      return;
    }

    setStoryLoading(true);
    setStoryError(null);
    setOriginalPrompt(storyText.trim());
    setScreenplayError('');
    setScreenplay(null);
    setReferenceCandidates([]);
    setRecommendedReferenceId(null);
    setReferenceResponse(null);
    setReferenceError(null);
    setSelectedReference(null);
    const guidance = [
      storyText.trim(),
      language.trim() ? `Preferred story language: ${language.trim()}.` : '',
    ].filter(Boolean).join('\n\n');

    try {
      const result = await analyzeStory(
        guidance,
        genre.trim() || 'Cinematic Drama',
        Number(targetDuration) || 1,
        undefined,
        selectedProviders.story,
      );
      setStoryData(result);
      setMovieJob(null);
      setMovieError(null);
      setMoviePollError('');
      setMoviePollTimedOut(false);
      setMovieTitle(titleInput.trim() || result.title);
      setSceneAssets(Object.fromEntries((result.scenes || []).map((scene) => [
        scene.scene_number,
        {
          storyboard: scene.image_url
          ? { status: 'existing', url: scene.image_url }
            : { status: 'pending', url: null },
          video: scene.video_url
          ? { status: 'existing', url: scene.video_url }
            : { status: 'pending', url: null },
          audio: { status: 'pending', url: null },
        },
      ])));
      setVoiceAssets({});
      setAudioTypes(Object.fromEntries((result.scenes || []).map((scene) => [
        scene.scene_number,
        sceneAudioSuggestion(scene),
      ])));
      setCurrentStep(2);
      await handleGenerateReferences(result);
      try {
        const screenplayResult = await exportScreenplay(
          titleInput.trim() || result.title,
          result.story_id,
        );
        setScreenplay(screenplayResult);
      } catch (error) {
        setScreenplayError(error.message || 'Screenplay details could not be loaded.');
      }
    } catch (error) {
      setStoryError({
        message: 'We couldn’t analyze your story. Check the details and try again.',
        error,
      });
    } finally {
      setStoryLoading(false);
    }
  };

  const handleGenerateStoryboard = async (scene) => {
    updateSceneAsset(scene.scene_number, 'storyboard', { status: 'generating', message: '' });
    try {
      const response = await generateStoryboard(
        scene.scene_number,
        storyData.story_id,
        scene.visual_prompt,
        undefined,
        selectedProviders.image,
      );
      const asset = responseAssetState(response, 'image');
      if (asset.status !== 'generated' || !asset.url) {
        updateSceneAsset(scene.scene_number, 'storyboard', {
          ...asset,
          status: asset.status === 'unavailable' ? 'unavailable' : 'failed',
          url: null,
          message: asset.message || 'CineAI could not create a scene preview.',
        });
        return;
      }
      updateSceneAsset(scene.scene_number, 'storyboard', asset);
      updateSceneRecord(scene.scene_number, { image_url: asset.url });
    } catch (error) {
      updateSceneAsset(scene.scene_number, 'storyboard', {
        status: 'failed',
        url: null,
        message: `We couldn’t create a preview for Scene ${scene.scene_number}.`,
        error,
      });
    }
  };

  const handleGenerateAllStoryboards = async () => {
    if (!storyData) return;
    for (const scene of storyData.scenes) {
      await handleGenerateStoryboard(scene);
    }
  };

  const handleVoicePreview = async (character) => {
    const dialogue = (storyData?.scenes || [])
      .flatMap((scene) => scene.dialogues || [])
      .find((line) => line.character_name?.toLowerCase() === character.name.toLowerCase());
    const text = dialogue?.text || `This is a voice preview for ${character.name}.`;
    setVoiceAssets((current) => ({
      ...current,
      [character.id]: { status: 'generating', url: null },
    }));
    try {
      const response = await generateVoicePreview(
        character.id,
        text,
        undefined,
        selectedProviders.voice,
      );
      const status = response.status === 'placeholder'
        ? 'unavailable'
        : response.status || (response.audio_url ? 'generated' : 'failed');
      setVoiceAssets((current) => ({
        ...current,
        [character.id]: {
          status,
          url: status === 'generated' ? response.audio_url || null : null,
          message: status === 'failed'
            ? 'We couldn’t create this voice preview.'
            : status === 'unavailable'
              ? 'Voice previews are unavailable right now.'
              : '',
          error: response.message ? { message: response.message, detail: response.message } : null,
        },
      }));
    } catch (error) {
      setVoiceAssets((current) => ({
        ...current,
        [character.id]: {
          status: 'failed',
          url: null,
          message: 'We couldn’t create this voice preview.',
          error,
        },
      }));
    }
  };

  const handleGenerateVideo = async (scene, productionOptions = {}) => {
    setMovieError(null);
    updateSceneAsset(scene.scene_number, 'video', { status: 'generating', message: '' });
    try {
      const requestedStyle = productionOptions.visualStyle;
      const referenceDescription = productionOptions.selectedReference?.visual_description
        || productionOptions.selectedReference?.prompt;
      const videoPrompt = [
        originalPrompt,
        scene.visual_prompt || scene.action_description,
        requestedStyle ? VISUAL_STYLES[requestedStyle] : '',
        referenceDescription ? `Visual reference description: ${referenceDescription}` : '',
      ].filter(Boolean).join('\n\nScene direction: ');
      const payload = {
        scene_id: scene.id ? String(scene.id) : `${storyData.story_id}:${scene.scene_number}`,
        story_id: storyData.story_id,
        provider: selectedProviders.video || SCENE_VIDEO_PROVIDER,
        prompt: videoPrompt,
        seed: scene.scene_number,
        metadata: {
          heading: scene.heading,
          original_user_prompt: originalPrompt,
          visual_style: requestedStyle || null,
          selected_reference_id: productionOptions.selectedReference?.reference_id || null,
          selected_reference_url: productionOptions.selectedReference?.image_url || null,
        },
      };
      console.info('[FRONTEND] scene video request', {
        scene_id: payload.scene_id,
        scene_number: scene.scene_number,
        prompt: payload.prompt,
        provider: payload.provider,
      });
      const response = await generateSceneVideo(scene.scene_number, payload);
      console.info('[FRONTEND] scene video response', {
        scene_id: payload.scene_id,
        status: response.status,
        provider: response.provider,
        video_url: response.video_url,
        output_path: response.output_path,
        error: response.error,
      });
      const asset = responseAssetState(response, 'video');
      if (asset.status === 'generated' && asset.url) {
        updateSceneRecord(scene.scene_number, { video_url: asset.url });
      }
      updateSceneAsset(scene.scene_number, 'video', asset);
      if (asset.status !== 'generated' || !asset.url) {
        updateSceneAsset(scene.scene_number, 'video', {
          ...asset,
          message: `Something went wrong while generating Scene ${scene.scene_number}. Your completed scenes are safe.`,
        });
        return false;
      }
      return true;
    } catch (error) {
      updateSceneAsset(scene.scene_number, 'video', {
        status: 'failed',
        url: null,
        message: `Something went wrong while generating Scene ${scene.scene_number}. Your completed scenes are safe.`,
        error,
      });
      return false;
    }
  };

  const handleGenerateAllVideos = async () => {
    if (!storyData) return;
    for (const scene of storyData.scenes) {
      await handleGenerateVideo(scene, { visualStyle, selectedReference });
    }
  };

  const startCharacterEdit = (character) => {
    setCharacterSaveError(null);
    setEditingCharacterId(character.id);
    setCharacterEdit({
      name: character.name || '',
      description: character.description || character.personality || '',
    });
  };

  const handleSaveCharacter = async (character) => {
    const updated = {
      ...character,
      name: characterEdit.name.trim(),
      description: characterEdit.description.trim(),
    };
    try {
      const saved = await saveCharacter(updated);
      setStoryData((current) => current && ({
        ...current,
        characters: current.characters.map((item) => item.id === saved.id ? saved : item),
      }));
      setEditingCharacterId(null);
      setCharacterSaveError(null);
    } catch (error) {
      setCharacterSaveError({
        message: 'We couldn’t save this character. Your other work is safe.',
        error,
      });
    }
  };

  const startSceneEdit = (scene) => {
    setSceneSaveError(null);
    setEditingSceneNumber(scene.scene_number);
    setSceneEdit({ ...scene });
  };

  const handleSaveScene = async () => {
    if (!sceneEdit) return;
    try {
      const saved = await saveScene({
        ...sceneEdit,
        story_id: storyData.story_id,
        duration_seconds: Number(sceneEdit.duration_seconds) || 5,
      });
      setStoryData((current) => current && ({
        ...current,
        scenes: current.scenes.map((item) =>
          item.scene_number === saved.scene_number ? saved : item,
        ),
      }));
      setEditingSceneNumber(null);
      setSceneEdit(null);
      setSceneSaveError(null);
    } catch (error) {
      setSceneSaveError({
        message: `We couldn’t save Scene ${sceneEdit.scene_number}. Your other work is safe.`,
        error,
      });
    }
  };

  const handleAddScene = async () => {
    const sceneNumber = storyScenes.length
      ? Math.max(...storyScenes.map((scene) => scene.scene_number)) + 1
      : 1;
    const scene = {
      story_id: storyData.story_id,
      scene_number: sceneNumber,
      heading: `SCENE ${String(sceneNumber).padStart(2, '0')} - NEW SCENE`,
      location: '',
      time_of_day: '',
      mood: '',
      lighting: '',
      weather: '',
      shot_type: 'Medium shot',
      action_description: 'Add a short description of what happens in this scene.',
      visual_prompt: 'A cinematic scene based on the story.',
      camera_movement: 'Static shot',
      duration_seconds: 5,
      dialogues: [],
      image_url: null,
      video_url: null,
    };
    try {
      const saved = await saveScene(scene);
      setStoryData((current) => current && ({
        ...current,
        scenes: [...current.scenes, saved].sort((a, b) => a.scene_number - b.scene_number),
      }));
      setSceneAssets((current) => ({
        ...current,
        [sceneNumber]: {
          storyboard: { status: 'pending', url: null },
          video: { status: 'pending', url: null },
          audio: { status: 'pending', url: null },
        },
      }));
      startSceneEdit(saved);
      setSceneSaveError(null);
    } catch (error) {
      setSceneSaveError({
        message: 'We couldn’t add a scene. Your existing scenes are safe.',
        error,
      });
    }
  };

  const handleGenerateAudio = async (scene) => {
    const audioType = audioTypes[scene.scene_number] || sceneAudioSuggestion(scene);
    updateSceneAsset(scene.scene_number, 'audio', { status: 'generating', message: '' });
    try {
      const response = await generateSceneAudio(scene.scene_number, {
        story_id: storyData.story_id,
        audio_type: audioType,
        duration_seconds: scene.duration_seconds,
        seed: scene.scene_number,
        provider: selectedProviders.audio,
      });
      const asset = responseAssetState(response, 'audio');
      updateSceneAsset(scene.scene_number, 'audio', asset);
    } catch (error) {
      updateSceneAsset(scene.scene_number, 'audio', {
        status: 'failed',
        url: null,
        message: `We couldn’t create sound for Scene ${scene.scene_number}.`,
        error,
      });
    }
  };

  const handleStartMovie = async (regenerateAllScenes = false) => {
    if (!storyData?.story_id || !storyData.scenes?.length) {
      setMovieError({
        message: 'Analyze a story with at least one scene before assembling a movie.',
      });
      return;
    }
    if (!selectedReference?.reference_id || !selectedReference?.image_url) {
      setMovieError({ message: 'Choose a visual reference before production.' });
      return;
    }
    setMovieStarting(true);
    setMovieError(null);
    setMoviePollError('');
    setMoviePollTimedOut(false);
    setMovieJob(null);
    setProductionPhase('Preparing scenes…');
    setProductionSceneNumber(null);
    try {
      for (const scene of storyData.scenes) {
        if (scene.video_url && !regenerateAllScenes) continue;
        setProductionSceneNumber(scene.scene_number);
        setProductionPhase(`Generating visuals for Scene ${scene.scene_number}…`);
        const generated = await handleGenerateVideo(scene, {
          visualStyle,
          selectedReference,
        });
        if (!generated) {
          setProductionPhase('');
          setProductionSceneNumber(null);
          setMovieError({
            message: `Something went wrong while generating Scene ${scene.scene_number}. Your completed scenes are safe.`,
            sceneNumber: scene.scene_number,
          });
          return;
        }
      }
      setProductionSceneNumber(null);
      setProductionPhase('Assembling movie…');
      const job = await renderMovie({
        storyId: storyData.story_id,
        title: movieTitle.trim() || storyData.title,
        fps: Number(movieFps),
        resolution: movieResolution,
        narrationText: originalPrompt,
        selectedReferenceId: selectedReference.reference_id,
        selectedReferenceUrl: selectedReference.image_url,
      });
      setMovieJob(job);
      setProductionPhase('');
      setProductionSceneNumber(null);
    } catch (error) {
      setProductionPhase('');
      setProductionSceneNumber(null);
      setMovieError({
        message: 'We couldn’t generate your movie. Your completed scenes are safe.',
        error,
      });
    } finally {
      setMovieStarting(false);
    }
  };

  const handleCreateAnotherMovie = () => {
    setCurrentStep(1);
    setTitleInput('');
    setStoryText('');
    setStoryData(null);
    setScreenplay(null);
    setReferenceCandidates([]);
    setRecommendedReferenceId(null);
    setReferenceResponse(null);
    setReferenceError(null);
    setSelectedReference(null);
    setMovieJob(null);
    setMovieError(null);
    setSceneAssets({});
    setVoiceAssets({});
    setMovieTitle('');
    setProductionPhase('');
    setProductionSceneNumber(null);
  };

  const storyScenes = storyData?.scenes || [];
  const storyCharacters = storyData?.characters || [];
  const selectedVideoProvider = selectedProviders.video || SCENE_VIDEO_PROVIDER;
  const visualsStatus = movieStarting
    ? 'Generating'
    : storyScenes.length && storyScenes.every((scene) => scene.video_url)
      ? 'Generated'
      : providerReadiness(providerCatalog, 'video', selectedVideoProvider);
  const voiceStatus = movieJob?.voice_status === 'generated'
    ? 'Generated'
    : movieJob?.voice_status === 'generating'
      ? 'Generating'
    : movieJob?.voice_status === 'failed'
      ? 'Failed'
      : providerReadiness(providerCatalog, 'voice', selectedProviders.voice);
  const soundStatus = movieJob?.audio_status === 'generated'
    ? 'Generated'
    : movieJob?.audio_status === 'generating'
      ? 'Generating'
    : movieJob?.audio_status === 'failed'
      ? 'Failed'
      : movieJob?.audio_status === 'unavailable'
        ? 'Unavailable'
        : providerReadiness(providerCatalog, 'audio', selectedProviders.audio);
  const movieDuration = storyScenes.reduce(
    (total, scene) => total + (Number(scene.duration_seconds) || 0),
    0,
  );
  const isMovieActive = movieJob?.status === 'processing';

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="CineAI Studio home">
          <span className="brand-mark" aria-hidden="true">C</span>
          <span>
            <strong>CineAI</strong>
            <small>Story-to-screen studio</small>
          </span>
        </a>
        <div className="topbar-meta">
          <span className={`connection-indicator ${providers ? 'is-connected' : ''}`} />
          <span>{providers ? 'Ready to create' : 'Getting ready'}</span>
          <span className="environment-badge">Local workspace</span>
        </div>
      </header>

      <main className="workspace">
        <section className="workspace-heading">
          <div>
            <p className="eyebrow">CINEMATIC PRODUCTION WORKSPACE</p>
            <h1>From story idea to final cut.</h1>
            <p className="workspace-intro">Tell us your story. CineAI will shape it into scenes and create your movie.</p>
          </div>
          {storyData && (
            <div className="project-chip">
              <span className="project-chip-label">CURRENT STORY</span>
              <strong>{movieTitle || storyData.title}</strong>
              <span>{storyScenes.length} scenes · {storyCharacters.length} characters</span>
            </div>
          )}
        </section>

        <nav className="workflow-nav" aria-label="Production workflow">
          {STEPS.map((step) => (
            <button
              key={step.id}
              type="button"
              className={`workflow-step ${currentStep === step.id ? 'is-active' : ''} ${storyData && step.id < currentStep ? 'is-complete' : ''}`}
              onClick={() => setCurrentStep(step.id)}
              disabled={step.id > 1 && !storyData}
              aria-current={currentStep === step.id ? 'step' : undefined}
            >
              <span className="step-number">{storyData && step.id < currentStep ? '✓' : `0${step.id}`}</span>
              <span className="step-copy"><strong>{step.title}</strong><small>{step.subtitle}</small></span>
            </button>
          ))}
        </nav>

        {currentStep === 1 && (
          <section className="panel story-panel">
            <div className="panel-heading">
              <div>
                <p className="eyebrow">STEP 1 · CREATE</p>
                <h2>What movie should CineAI make?</h2>
                <p>Give us the idea. CineAI will shape it into a story and plan the visuals.</p>
              </div>
            </div>
            <form onSubmit={handleAnalyze} className="story-form">
              <div className="form-grid">
                <label className="field">
                  <span>Story title</span>
                  <input
                    value={titleInput}
                    onChange={(event) => setTitleInput(event.target.value)}
                    placeholder="The name of your film"
                    maxLength={120}
                  />
                </label>
                <label className="field">
                  <span>Genre</span>
                  <input
                    value={genre}
                    onChange={(event) => setGenre(event.target.value)}
                    placeholder="e.g. Science fiction"
                    maxLength={120}
                  />
                </label>
                <label className="field">
                  <span>Language</span>
                  <input
                    value={language}
                    onChange={(event) => setLanguage(event.target.value)}
                    placeholder="e.g. English"
                    maxLength={60}
                  />
                </label>
                <label className="field field-duration">
                  <span>Target duration</span>
                  <select value={targetDuration} onChange={(event) => setTargetDuration(event.target.value)}>
                    <option value={1}>1 minute</option>
                    <option value={3}>3 minutes</option>
                    <option value={5}>5 minutes</option>
                    <option value={10}>10 minutes</option>
                  </select>
                </label>
              </div>
              <label className="field story-field">
                <span>Your story <b aria-label="required">*</b></span>
                <textarea
                  value={storyText}
                  onChange={(event) => setStoryText(event.target.value)}
                  rows={6}
                  minLength={10}
                  required
                  placeholder="Describe the story you want to tell..."
                />
                <small className="field-hint">A few sentences is a great place to start.</small>
              </label>
              {storyError && (
                <div className="notice notice-error" role="alert">
                  <strong>{storyError.message}</strong>
                  {storyError.error && <ErrorDetails error={storyError.error} />}
                </div>
              )}
              {storyLoading && (
                <ol className="creation-progress" aria-live="polite">
                  {['Analyzing story…', 'Creating characters…', 'Planning scenes…', 'Preparing cinematic references…'].map((stage, index) => (
                    <li className={index === 0 ? 'is-current' : ''} key={stage}>{stage}</li>
                  ))}
                </ol>
              )}
              <details
                className="advanced-settings"
                open={createAdvancedOpen}
                onToggle={(event) => setCreateAdvancedOpen(event.currentTarget.open)}
              >
                <summary>Advanced Settings</summary>
                <div className="advanced-settings-grid">
                  <ProviderSelector
                    catalog={providerCatalog}
                    capability="story"
                    value={selectedProviders.story}
                    onChange={(value) => setSelectedProviders((current) => ({ ...current, story: value }))}
                  />
                  <ProviderSelector
                    catalog={providerCatalog}
                    capability="image"
                    value={selectedProviders.image}
                    onChange={(value) => setSelectedProviders((current) => ({ ...current, image: value }))}
                  />
                  {providerError && <ErrorDetails error={providerError} />}
                </div>
              </details>
              <div className="form-footer">
                <p>Characters, scenes and production details are handled by CineAI.</p>
                <button className="button button-primary" type="submit" disabled={storyLoading || storyText.trim().length < 10}>
                  {storyLoading ? <><span className="button-spinner" /> Creating your movie…</> : 'Create My Movie'}
                  {!storyLoading && <span aria-hidden="true">→</span>}
                </button>
              </div>
            </form>
          </section>
        )}

        {currentStep === 2 && storyData && (
          <section className="panel">
            <div className="panel-heading">
              <div>
                <p className="eyebrow">STEP 2 · VISUALIZE</p>
                <h2>Choose your visual reference</h2>
                <p>These images help set the look and feel of your movie.</p>
              </div>
            </div>
            {referenceLoading && (
              <div className="reference-progress" role="status" aria-live="polite">
                <span className="button-spinner" />
                <span>Preparing cinematic references…</span>
              </div>
            )}
            {referenceError && (
              <div className="notice notice-warning" role="status">
                <strong>{referenceError.message}</strong>
                {referenceError.error && <ErrorDetails error={referenceError.error} />}
              </div>
            )}
            {referenceCandidates.length ? (
              <div className="reference-grid">
                {referenceCandidates.map((candidate, index) => {
                  const isRecommended = candidate.reference_id === recommendedReferenceId;
                  const isSelected = candidate.reference_id === selectedReference?.reference_id;
                  return (
                    <article
                      className={`reference-card ${isSelected ? 'is-selected' : ''}`}
                      key={candidate.reference_id}
                    >
                      <div className="reference-image">
                        <img
                          src={resolveMediaUrl(candidate.image_url)}
                          alt={candidate.visual_description || `Visual reference ${index + 1}`}
                        />
                        {isRecommended && <span className="recommended-badge">CineAI Recommended</span>}
                      </div>
                      <div className="reference-card-copy">
                        <h3>Reference {index + 1}</h3>
                        <p>{candidate.visual_description || 'A distinct visual direction for your movie.'}</p>
                        <button
                          type="button"
                          className={`button ${isSelected ? 'button-primary' : 'button-secondary'} button-small`}
                          aria-pressed={isSelected}
                          onClick={() => setSelectedReference(candidate)}
                        >
                          {isSelected ? 'Selected' : 'Choose this reference'}
                        </button>
                      </div>
                    </article>
                  );
                })}
              </div>
            ) : !referenceLoading && (
              <div className="reference-empty">
                <span className="capability-icon">✦</span>
                <p>No visual references are available yet. CineAI won’t substitute placeholder images.</p>
              </div>
            )}
            {referenceCandidates.length > 0 && referenceResponse?.ranking_status !== 'generated' && (
              <p className="reference-ranking-note">
                {referenceResponse?.message || 'References are ready, but no recommendation is available.'}
              </p>
            )}
            <div className="reference-actions">
              <button
                type="button"
                className="button button-secondary"
                disabled={referenceLoading}
                onClick={() => handleGenerateReferences(storyData, referenceCandidates.length > 0)}
              >
                {referenceLoading ? 'Preparing references…' : referenceCandidates.length ? 'Generate more references' : 'Try references again'}
              </button>
            </div>
            <details
              className="advanced-settings visual-advanced-settings"
              open={visualAdvancedOpen}
              onToggle={(event) => setVisualAdvancedOpen(event.currentTarget.open)}
            >
              <summary>Advanced Settings · edit characters and scenes</summary>
              <div className="advanced-settings-grid">
                <ProviderSelector
                  catalog={providerCatalog}
                  capability="image"
                  value={selectedProviders.image}
                  onChange={(value) => setSelectedProviders((current) => ({ ...current, image: value }))}
                />
              </div>
            {storyCharacters.length ? (
              <div className="character-grid character-grid-simple">
                {storyCharacters.map((character) => {
                  const isEditing = editingCharacterId === character.id;
                  const shortDescription = character.description
                    || character.personality
                    || character.appearance_description
                    || 'A character in your story.';
                  return (
                    <article className="character-card character-card-simple" key={character.id}>
                      <div className="character-card-top">
                        <div className="avatar-mark">{character.name?.slice(0, 1)?.toUpperCase() || 'C'}</div>
                        <div className="character-card-copy"><h4>{character.name}</h4><p>{shortDescription}</p></div>
                        <button
                          className="text-button character-edit-button"
                          type="button"
                          onClick={() => isEditing ? setEditingCharacterId(null) : startCharacterEdit(character)}
                        >
                          {isEditing ? 'Cancel' : 'Edit'}
                        </button>
                      </div>
                      {isEditing && (
                        <div className="inline-edit-form">
                          <label className="field">
                            <span>Character name</span>
                            <input value={characterEdit.name} onChange={(event) => setCharacterEdit((current) => ({ ...current, name: event.target.value }))} maxLength={120} />
                          </label>
                          <label className="field">
                            <span>Short description</span>
                            <textarea value={characterEdit.description} onChange={(event) => setCharacterEdit((current) => ({ ...current, description: event.target.value }))} rows={3} />
                          </label>
                          <button
                            className="button button-secondary button-small"
                            type="button"
                            disabled={!characterEdit.name.trim()}
                            onClick={() => handleSaveCharacter(character)}
                          >
                            Save character
                          </button>
                        </div>
                      )}
                      <details className="prompt-details character-advanced">
                        <summary>Character details</summary>
                        <dl className="detail-list">
                          <div><dt>Role</dt><dd>{character.role || 'Character'}</dd></div>
                          <div><dt>Personality</dt><dd>{character.personality || 'Not specified'}</dd></div>
                          <div><dt>Appearance</dt><dd>{character.appearance_description || 'Not specified'}</dd></div>
                          <div><dt>Clothing</dt><dd>{character.clothing_style || 'Not specified'}</dd></div>
                        </dl>
                      </details>
                    </article>
                  );
                })}
              </div>
            ) : <p className="empty-state">No character profiles were returned for this story.</p>}
            {characterSaveError && (
              <div className="notice notice-error" role="alert">
                <strong>{characterSaveError.message}</strong>
                <ErrorDetails error={characterSaveError.error} />
              </div>
            )}
            </details>
            <div className="panel-footer">
              <button type="button" className="button button-quiet" onClick={() => setCurrentStep(1)}>Back</button>
              <button
                type="button"
                className="button button-primary"
                disabled={!selectedReference}
                onClick={() => setCurrentStep(3)}
              >
                Continue <span aria-hidden="true">→</span>
              </button>
            </div>
          </section>
        )}

        {currentStep === 2 && storyData && visualAdvancedOpen && (
          <details className="advanced-settings scene-editor-settings" open>
            <summary>Scene planning and editing</summary>
            <section className="panel">
            <div className="panel-heading">
              <div>
                <p className="eyebrow">ADVANCED · SCENES</p>
                <h2>Your story, scene by scene</h2>
                <p>Review and edit scene planning if you want to make adjustments.</p>
              </div>
              <div className="panel-heading-actions">
                <span className="count-badge">{storyScenes.length} scenes · {durationLabel(movieDuration)}</span>
                <button type="button" className="button button-secondary button-small" onClick={handleAddScene}>Add scene</button>
              </div>
            </div>
            {sceneSaveError && (
              <div className="notice notice-error" role="alert">
                <strong>{sceneSaveError.message}</strong>
                <ErrorDetails error={sceneSaveError.error} />
              </div>
            )}
            {storyScenes.length ? (
              <div className="scene-list">
                {storyScenes.map((scene) => {
                  const storyboardAsset = sceneAssets[scene.scene_number]?.storyboard || { status: 'pending' };
                  const videoAsset = sceneAssets[scene.scene_number]?.video || { status: 'pending' };
                  const thumbnail = storyboardAsset.url || scene.image_url;
                  const isEditing = editingSceneNumber === scene.scene_number;
                  const ready = Boolean(scene.video_url || videoAsset.status === 'generated');
                  const status = videoAsset.status === 'generating'
                    ? 'Generating'
                    : ready
                      ? 'Ready'
                      : videoAsset.status === 'unavailable'
                        ? 'Unavailable'
                      : videoAsset.status === 'failed'
                        ? 'Needs attention'
                        : 'Ready to create';
                  return (
                    <article className="scene-card scene-card-simple" key={scene.scene_number}>
                      <div className="scene-frame scene-frame-compact">
                        {thumbnail ? (
                          <img src={resolveMediaUrl(thumbnail)} alt={`Scene ${scene.scene_number} preview`} />
                        ) : scene.video_url ? (
                          <video muted playsInline preload="metadata" src={resolveMediaUrl(scene.video_url)} />
                        ) : (
                          <div className="frame-empty"><span className="frame-icon">✦</span><strong>Scene preview</strong></div>
                        )}
                      </div>
                      <div className="scene-content">
                        <div className="scene-title-row">
                          <div>
                            <span className="scene-number">SCENE {scene.scene_number}</span>
                            <h3>{scene.heading || `Scene ${scene.scene_number}`}</h3>
                          </div>
                          <span className="duration-pill">{scene.duration_seconds || 5} sec</span>
                        </div>
                        <p className="scene-action">{scene.action_description}</p>
                        <div className="scene-card-footer">
                          <span className={`status-tag ${status === 'Ready' ? 'status-generated' : status === 'Generating' ? 'status-generating' : status === 'Unavailable' ? 'status-unavailable' : status === 'Needs attention' ? 'status-failed' : 'status-pending'}`}>{status}</span>
                          <div className="scene-card-actions">
                            <button type="button" className="text-button" onClick={() => isEditing ? (setEditingSceneNumber(null), setSceneEdit(null)) : startSceneEdit(scene)}>
                              {isEditing ? 'Cancel' : 'Edit scene'}
                            </button>
                            <button type="button" className="button button-secondary button-small" disabled={videoAsset.status === 'generating' || movieStarting} onClick={() => handleGenerateVideo(scene, { visualStyle, selectedReference })}>
                              {videoAsset.status === 'failed' ? `Retry Scene ${scene.scene_number}` : ready ? 'Regenerate' : 'Create scene'}
                            </button>
                          </div>
                        </div>
                        {videoAsset.message && <p className="asset-message">{videoAsset.message}</p>}
                        {videoAsset.error && <ErrorDetails error={videoAsset.error} />}
                        {isEditing && sceneEdit && (
                          <div className="inline-edit-form scene-edit-form">
                            <label className="field">
                              <span>Scene title</span>
                              <input value={sceneEdit.heading} onChange={(event) => setSceneEdit((current) => ({ ...current, heading: event.target.value }))} maxLength={240} />
                            </label>
                            <label className="field">
                              <span>Scene description</span>
                              <textarea rows={3} value={sceneEdit.action_description} onChange={(event) => setSceneEdit((current) => ({ ...current, action_description: event.target.value }))} />
                            </label>
                            <label className="field field-duration">
                              <span>Duration (seconds)</span>
                              <input type="number" min="1" max="60" value={sceneEdit.duration_seconds} onChange={(event) => setSceneEdit((current) => ({ ...current, duration_seconds: event.target.value }))} />
                            </label>
                            <details className="prompt-details scene-advanced">
                              <summary>Advanced scene settings</summary>
                              <div className="scene-advanced-grid">
                                <label className="field"><span>Location</span><input value={sceneEdit.location || ''} onChange={(event) => setSceneEdit((current) => ({ ...current, location: event.target.value }))} /></label>
                                <label className="field"><span>Weather</span><input value={sceneEdit.weather || ''} onChange={(event) => setSceneEdit((current) => ({ ...current, weather: event.target.value }))} /></label>
                                <label className="field"><span>Lighting</span><input value={sceneEdit.lighting || ''} onChange={(event) => setSceneEdit((current) => ({ ...current, lighting: event.target.value }))} /></label>
                                <label className="field"><span>Shot type</span><input value={sceneEdit.shot_type || ''} onChange={(event) => setSceneEdit((current) => ({ ...current, shot_type: event.target.value }))} /></label>
                                <label className="field"><span>Camera movement</span><input value={sceneEdit.camera_movement || ''} onChange={(event) => setSceneEdit((current) => ({ ...current, camera_movement: event.target.value }))} /></label>
                                <label className="field scene-prompt-field"><span>Visual prompt</span><textarea rows={3} value={sceneEdit.visual_prompt || ''} onChange={(event) => setSceneEdit((current) => ({ ...current, visual_prompt: event.target.value }))} /></label>
                              </div>
                            </details>
                            <button type="button" className="button button-primary button-small" disabled={!sceneEdit.heading.trim() || !sceneEdit.action_description.trim()} onClick={handleSaveScene}>Save scene</button>
                          </div>
                        )}
                      </div>
                    </article>
                  );
                })}
              </div>
            ) : <p className="empty-state">The analyzer did not return any scenes.</p>}
          </section>
          </details>
        )}

        {currentStep === 3 && storyData && (
          <section className="panel">
            <div className="panel-heading">
              <div>
                <p className="eyebrow">STEP 3 · PRODUCE</p>
                <h2>Make your movie</h2>
                <p>Review the creative direction, then let CineAI handle production.</p>
              </div>
            </div>

            <section className="production-overview" aria-label="Movie overview">
              <div className="production-summary">
                <div>
                  <span>Movie</span>
                  <strong>{movieTitle || storyData.title}</strong>
                </div>
                <div>
                  <span>Genre · Language</span>
                  <strong>{genre || 'Cinematic'} · {language || 'English'}</strong>
                </div>
                <div>
                  <span>Estimated duration</span>
                  <strong>{durationLabel(movieDuration)}</strong>
                </div>
              </div>
              {selectedReference && (
                <div className="selected-reference">
                  <img
                    src={resolveMediaUrl(selectedReference.image_url)}
                    alt={selectedReference.visual_description || 'Selected visual reference'}
                  />
                  <div>
                    <span>Selected visual reference</span>
                    <strong>{selectedReference.visual_description || 'Your chosen look'}</strong>
                    <small>CineAI keeps this reference with production and uses it as visual direction. The selected local video model supports text prompts, not image-conditioned video.</small>
                  </div>
                </div>
              )}
            </section>

            <div className="production-choices">
              <label className="field">
                <span>Visual style</span>
                <select value={visualStyle} onChange={(event) => setVisualStyle(event.target.value)}>
                  {Object.keys(VISUAL_STYLES).map((style) => <option value={style} key={style}>{style}</option>)}
                </select>
              </label>
              <label className="field">
                <span>Quality</span>
                <select
                  value={movieQuality}
                  onChange={(event) => {
                    const preset = event.target.value;
                    setMovieQuality(preset);
                    setMovieResolution(QUALITY_PRESETS[preset].resolution);
                    setMovieFps(QUALITY_PRESETS[preset].fps);
                  }}
                >
                  {Object.keys(QUALITY_PRESETS).map((preset) => <option value={preset} key={preset}>{preset}</option>)}
                </select>
              </label>
            </div>

            <div className="production-capabilities">
                <article className="capability-card">
                  <span className="capability-icon">✦</span>
                  <div><h3>Visuals</h3><p>AI-generated cinematic scenes</p></div>
                  <span className={`capability-status status-${visualsStatus.toLowerCase()}`}>{visualsStatus}</span>
                </article>
                <article className="capability-card">
                  <span className="capability-icon capability-voice">◖</span>
                  <div><h3>Voice</h3><p>AI narration and character dialogue</p></div>
                  <span className={`capability-status status-${voiceStatus.toLowerCase()}`}>{voiceStatus}</span>
                </article>
                <article className="capability-card">
                  <span className="capability-icon capability-sound">♫</span>
                  <div><h3>Sound</h3><p>Music, ambience and effects</p></div>
                  <span className={`capability-status status-${soundStatus.toLowerCase()}`}>{soundStatus}</span>
                </article>
            </div>

            {(movieStarting || productionPhase) && (
              <div className="production-progress" role="status" aria-live="polite">
                <span className="button-spinner" />
                <div>
                  <strong>{productionPhase || 'Preparing your movie…'}</strong>
                  {productionSceneNumber && <span>Scene {productionSceneNumber} of {storyScenes.length}</span>}
                </div>
              </div>
            )}
            {movieError && (
              <div className="notice notice-error" role="alert">
                <strong>{movieError.message}</strong>
                {movieError.error && <ErrorDetails error={movieError.error} />}
                {movieError.sceneNumber && (
                  <button
                    type="button"
                    className="text-button retry-button"
                    disabled={movieStarting}
                    onClick={() => {
                      const scene = storyScenes.find((item) => item.scene_number === movieError.sceneNumber);
                      if (scene) handleGenerateVideo(scene, { visualStyle, selectedReference });
                    }}
                  >
                    Retry Scene {movieError.sceneNumber}
                  </button>
                )}
              </div>
            )}
            <div className="movie-action">
              <button
                className="button button-primary"
                type="button"
                onClick={() => handleStartMovie(false)}
                disabled={movieStarting || isMovieActive || visualsStatus === 'Unavailable'}
              >
                {movieStarting ? <><span className="button-spinner" /> Creating your movie…</> : isMovieActive ? 'Creating your movie…' : 'Generate Movie'}
                {!movieStarting && !isMovieActive && <span aria-hidden="true">→</span>}
              </button>
            </div>

            <details className="advanced-tools" open={advancedToolsOpen} onToggle={(event) => setAdvancedToolsOpen(event.currentTarget.open)}>
                <summary>Advanced Settings</summary>
                <div className="advanced-tools-content">
                  <p className="advanced-tools-intro">Optional provider and production controls. The defaults are selected from your CineAI configuration.</p>
                  {providerError && (
                    <div className="notice notice-warning" role="status">
                      <strong>Some production options are unavailable right now.</strong>
                      <ErrorDetails error={providerError} />
                    </div>
                  )}
                  <div className="advanced-settings-grid">
                    {['image', 'video', 'voice', 'audio'].map((capability) => (
                      <ProviderSelector
                        key={capability}
                        catalog={providerCatalog}
                        capability={capability}
                        value={selectedProviders[capability]}
                        onChange={(value) => setSelectedProviders((current) => ({ ...current, [capability]: value }))}
                      />
                    ))}
                  </div>
                  {providerCatalog?.runtime && (
                    <details className="prompt-details runtime-details">
                      <summary>Model and runtime details</summary>
                      <dl className="detail-list">
                        <div><dt>Image model</dt><dd>{providerCatalog.runtime.image_model} · {providerCatalog.runtime.image_size}</dd></div>
                        <div><dt>Video model</dt><dd>{providerCatalog.runtime.video_model} · {providerCatalog.runtime.video_size}</dd></div>
                        <div><dt>Video runtime</dt><dd>{providerCatalog.runtime.video_frames} frames · {providerCatalog.runtime.video_fps} FPS · {providerCatalog.runtime.dtype}</dd></div>
                        <div><dt>Video sampling</dt><dd>{providerCatalog.runtime.inference_steps} steps · {providerCatalog.runtime.scheduler} scheduler · {providerCatalog.runtime.offload} CPU offload</dd></div>
                        <div><dt>GPU runtime</dt><dd>{providerCatalog.runtime.device}</dd></div>
                        <div><dt>Voice model</dt><dd>{providerCatalog.runtime.voice_model}</dd></div>
                        <div><dt>Audio model</dt><dd>{providerCatalog.runtime.audio_model}</dd></div>
                      </dl>
                    </details>
                  )}

                  <div className="generation-grid">
              <article className="generation-card generation-card-wide">
                <div className="generation-card-heading">
                  <div><span className="generation-icon image-icon">01</span><div><h3>Storyboard images</h3><p>Generate one frame per scene using the configured image provider.</p></div></div>
                  <div className="generation-heading-actions">
                    <span className="provider-caption">{providerLabel('image', selectedProviders.image || providers?.image)}</span>
                    <button
                      type="button"
                      className="text-button"
                      disabled={storyScenes.some((scene) => sceneAssets[scene.scene_number]?.storyboard?.status === 'generating')}
                      onClick={handleGenerateAllStoryboards}
                    >
                      Generate all
                    </button>
                  </div>
                </div>
                <div className="generation-list">
                  {storyScenes.map((scene) => {
                    const asset = sceneAssets[scene.scene_number]?.storyboard || { status: 'pending' };
                    return (
                      <div className="generation-row" key={`image-${scene.scene_number}`}>
                        <span>Scene {scene.scene_number}</span>
                        <span className={`status-tag status-${asset.status}`}>{asset.status}</span>
                        <button type="button" className="text-button" disabled={asset.status === 'generating'} onClick={() => handleGenerateStoryboard(scene)}>
                          {asset.url ? 'Regenerate' : 'Generate'}
                        </button>
                      </div>
                    );
                  })}
                </div>
              </article>

              <article className="generation-card">
                <div className="generation-card-heading">
                  <div><span className="generation-icon voice-icon">02</span><div><h3>Dialogue voice</h3><p>Preview a representative line for each character.</p></div></div>
                  <span className="provider-caption">{providerLabel('voice', selectedProviders.voice || providers?.voice)}</span>
                </div>
                <div className="generation-list">
                  {storyCharacters.map((character) => {
                    const asset = voiceAssets[character.id] || { status: 'pending' };
                    return (
                      <div className="generation-row" key={`voice-${character.id}`}>
                        <span>{character.name}</span>
                        <span className={`status-tag status-${asset.status}`}>{asset.status}</span>
                        <button type="button" className="text-button" disabled={asset.status === 'generating'} onClick={() => handleVoicePreview(character)}>Preview</button>
                        {asset.url && <audio className="audio-player row-audio" controls src={resolveMediaUrl(asset.url)}>Audio preview unavailable.</audio>}
                        {asset.message && <p className="asset-message row-message">{asset.message}</p>}
                        {asset.error && <ErrorDetails error={asset.error} />}
                      </div>
                    );
                  })}
                </div>
              </article>

              <article className="generation-card">
                <div className="generation-card-heading">
                  <div><span className="generation-icon video-icon">03</span><div><h3>Scene video</h3><p>Generate clips explicitly. Provider limits and availability apply.</p></div></div>
                  <div className="generation-heading-actions">
                    <span className="provider-caption">{providerLabel('video', selectedProviders.video || SCENE_VIDEO_PROVIDER)}</span>
                    <button
                      type="button"
                      className="text-button"
                      disabled={storyScenes.some((scene) => sceneAssets[scene.scene_number]?.video?.status === 'generating')}
                      onClick={handleGenerateAllVideos}
                    >
                      Generate all
                    </button>
                  </div>
                </div>
                <div className="generation-list">
                  {storyScenes.map((scene) => {
                    const asset = sceneAssets[scene.scene_number]?.video || { status: 'pending' };
                    return (
                      <div className="generation-row" key={`video-${scene.scene_number}`}>
                        <span>Scene {scene.scene_number}</span>
                        <span className={`status-tag status-${asset.status}`}>{asset.status}</span>
                        <button type="button" className="text-button" disabled={asset.status === 'generating'} onClick={() => handleGenerateVideo(scene)}>
                          {asset.url ? 'Regenerate' : 'Generate'}
                        </button>
                        {asset.url && <video className="row-video" controls playsInline preload="metadata" src={resolveMediaUrl(asset.url)} />}
                        {asset.message && <p className="asset-message row-message">{asset.message}</p>}
                        {asset.error && <ErrorDetails error={asset.error} />}
                      </div>
                    );
                  })}
                </div>
              </article>

              <article className="generation-card">
                <div className="generation-card-heading">
                  <div><span className="generation-icon audio-icon">04</span><div><h3>Scene audio</h3><p>Generate ambience, effects, or music for a selected scene. Audio generation is separate from CogVideoX scene video.</p></div></div>
                  <span className="provider-caption">{providerLabel('audio', selectedProviders.audio || providers?.audio)}</span>
                </div>
                <div className="generation-list">
                  {storyScenes.map((scene) => {
                    const asset = sceneAssets[scene.scene_number]?.audio || { status: 'pending' };
                    const selectedType = audioTypes[scene.scene_number] || sceneAudioSuggestion(scene);
                    return (
                      <div className="generation-row audio-generation-row" key={`audio-${scene.scene_number}`}>
                        <span>Scene {scene.scene_number}</span>
                        <select
                          aria-label={`Scene ${scene.scene_number} audio type`}
                          value={selectedType}
                          onChange={(event) => setAudioTypes((current) => ({ ...current, [scene.scene_number]: event.target.value }))}
                        >
                          <option value="ambience">Ambience</option>
                          <option value="sound_effect">Sound effect</option>
                          <option value="music">Music</option>
                        </select>
                        <span className={`status-tag status-${asset.status}`}>{asset.status}</span>
                        <button type="button" className="text-button" disabled={asset.status === 'generating'} onClick={() => handleGenerateAudio(scene)}>
                          {asset.url ? 'Regenerate' : 'Generate'}
                        </button>
                        {asset.url && <audio className="audio-player row-audio" controls src={resolveMediaUrl(asset.url)}>Audio playback unavailable.</audio>}
                        {asset.message && <p className="asset-message row-message">{asset.message}</p>}
                        {asset.error && <ErrorDetails error={asset.error} />}
                      </div>
                    );
                  })}
                </div>
              </article>
                </div>
              </div>
            </details>

            <details className="advanced-settings technical-output-settings">
              <summary>Advanced output settings</summary>
              <section className="movie-section" aria-labelledby="movie-heading">
                <div className="section-heading movie-heading">
                  <div><p className="eyebrow">OUTPUT FORMAT</p><h3 id="movie-heading">Resolution and frame rate</h3></div>
                </div>
                <div className="movie-options">
                  <label className="field">
                    <span>Output resolution</span>
                    <select value={movieResolution} onChange={(event) => setMovieResolution(event.target.value)}>
                      <option value="480p">480p</option><option value="720p">720p</option><option value="1080p">1080p</option>
                    </select>
                  </label>
                  <label className="field">
                    <span>Frame rate</span>
                    <select value={movieFps} onChange={(event) => setMovieFps(event.target.value)}>
                      {[24, 25, 30].map((fps) => <option value={fps} key={fps}>{fps} fps</option>)}
                    </select>
                  </label>
                  <div className="movie-estimate"><span>Estimated timeline</span><strong>{durationLabel(movieDuration)}</strong><small>{storyScenes.length} scenes</small></div>
                </div>
              </section>
            </details>

            {movieJob && (
              <section className="render-panel" aria-live="polite">
                <div className="render-header">
                  <div>
                    <h3>{movieJob.title || movieTitle || 'Movie render'}</h3>
                  </div>
                  <span className={`status-tag status-${movieJob.status}`}>
                    {movieJob.status === 'completed' ? 'Ready' : movieJob.status === 'failed' ? 'Needs attention' : 'In progress'}
                  </span>
                </div>
                <div className="render-stage">
                  <div><span>{movieJob.status === 'completed' ? 'Your movie is ready' : 'Making your movie'}</span><strong>{movieStage(movieJob)}</strong></div>
                  <span className="render-progress-value">{Number.isFinite(movieJob.progress) ? `${movieJob.progress}%` : ''}</span>
                </div>
                {Number.isFinite(movieJob.progress) && (
                  <div
                    className="progress-track"
                    role="progressbar"
                    aria-label="Movie render progress"
                    aria-valuemin="0"
                    aria-valuemax="100"
                    aria-valuenow={movieJob.progress}
                  >
                    <span style={{ width: `${Math.min(100, Math.max(0, movieJob.progress))}%` }} />
                  </div>
                )}
                <p className="render-message">{movieJob.status === 'failed'
                  ? 'Something went wrong while making your movie. Your completed scenes are safe.'
                  : movieJob.status === 'completed' ? 'Your movie is ready to watch.' : 'CineAI is bringing your scenes together.'}</p>
                {moviePollError && isMovieActive && (
                  <div className="notice notice-warning" role="status">
                    <span>We’re still working on your movie. Your completed scenes are safe.</span>
                    <details className="technical-details"><summary>Technical details</summary><pre>{moviePollError}</pre></details>
                  </div>
                )}
                {moviePollTimedOut && isMovieActive && (
                  <p className="notice notice-warning" role="alert">
                    This is taking longer than expected. Your completed scenes are safe; check back shortly.
                  </p>
                )}
                {movieJob.status === 'failed' && movieJob.message && (
                  <details className="technical-details"><summary>Technical details</summary><pre>{movieJob.message}</pre></details>
                )}
                {movieJob.status === 'completed' && movieJob.video_url && (
                  <div className="movie-result">
                    <div className="movie-result-meta">
                      <div><span>Runtime</span><strong>{durationLabel(movieJob.duration_seconds || movieDuration)}</strong></div>
                      <div>
                        <span>Resolution · frame rate</span>
                        <strong>
                          {movieJob.width && movieJob.height
                            ? `${movieJob.width}×${movieJob.height}`
                            : movieResolution}
                          {' · '}
                          {movieJob.fps || movieFps} fps · MP4
                        </strong>
                      </div>
                    </div>
                    <video
                      ref={videoRef}
                      className="movie-player"
                      controls
                      playsInline
                      preload="metadata"
                      src={resolveMediaUrl(movieJob.video_url)}
                    >
                      Your browser does not support HTML video.
                    </video>
                    <div className="movie-result-actions">
                      <button type="button" className="button button-primary" onClick={() => videoRef.current?.play()}>
                        Play movie <span aria-hidden="true">▶</span>
                      </button>
                      <a className="button button-secondary" href={resolveMediaUrl(movieJob.video_url)} download>
                        Download MP4 <span aria-hidden="true">↓</span>
                      </a>
                      <button type="button" className="button button-secondary" onClick={() => handleStartMovie(true)}>
                        Regenerate
                      </button>
                      <button type="button" className="text-button" onClick={handleCreateAnotherMovie}>
                        Create another movie
                      </button>
                    </div>
                    <details className="technical-details"><summary>Technical details</summary><code>{movieJob.video_url}</code></details>
                  </div>
                )}
                {movieJob.status === 'completed' && !movieJob.video_url && (
                  <p className="notice notice-warning">The backend marked the render complete but did not return a playable movie URL.</p>
                )}
              </section>
            )}

            <div className="panel-footer">
              <button type="button" className="button button-quiet" onClick={() => setCurrentStep(2)}>← Back to references</button>
            </div>
          </section>
        )}
      </main>
      <footer className="app-footer">
        <span>CineAI Studio</span><span>Your story · Your scenes · Your movie</span>
      </footer>
    </div>
  );
}
