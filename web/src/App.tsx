import { useCallback, useEffect, useRef, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { cancelJob, editSpeech, importLora, startSynthesis, ttsFileUrl, unloadModel } from './api'
import type { SynthesisParams, TtsJob } from './api'
import { engineName, firstVoice } from './engines'
import { formatStep } from './format'
import type { VoiceChoice } from './engines'
import { forgetPeaks } from './peaks'
import { History } from './components/History'
import { ConvertView } from './components/ConvertView'
import { ModelsView } from './components/ModelsView'
import type { Clip } from './components/History'
import { PrepareView } from './components/PrepareView'
import { StatusBar } from './components/StatusBar'
import { ThemeToggle } from './components/ThemeToggle'
import { LanguageToggle } from './components/LanguageToggle'
import { useT } from './i18n'
import { KEYS, onQueryError, useEngines, useEvents, useLoras, useRefresh, useStatus } from './queries'
import { SynthesisPanel } from './components/SynthesisPanel'
import { TrainingView } from './components/TrainingView'
import { VoiceDetails } from './components/VoiceDetails'
import { VoicePicker } from './components/VoicePicker'

// Speech first (text, then recordings), then the workflow behind voices: raw audio -> dataset -> training.
const TABS = ['synthesize', 'convert', 'prepare', 'train', 'models'] as const
type Tab = (typeof TABS)[number]
const DISMISSED_UPDATE_KEY = 'polyvox.dismissedUpdate' // the newer version whose notice was dismissed

function tabFromHash(): Tab {
  const t = location.hash.slice(1)
  if (t === 'data') return 'prepare' // the tab's earlier name
  return (TABS as readonly string[]).includes(t) ? (t as Tab) : 'synthesize'
}

export default function App() {
  const t = useT()
  const [tab, setTab] = useState<Tab>(tabFromHash)
  // Set by the Data tab's "Train on this"; opens New run with that dataset.
  const [trainDataset, setTrainDataset] = useState<{ id: string; key: number } | null>(null)
  // Set by the Train tab's "Try" on a conversion engine's checkpoint (RVC): the Convert tab selects it.
  const [convertPick, setConvertPick] = useState<{ id: string; key: number } | null>(null)
  const status = useStatus().data ?? null
  const lorasQuery = useLoras()
  const loras = lorasQuery.data ?? []
  const engines = useEngines().data ?? []
  const refresh = useRefresh()
  const client = useQueryClient()
  const [voice, setVoice] = useState<VoiceChoice>({ engine: '', lora: null }) // set once the engines are known
  const [seed, setSeed] = useState<number | null>(null)
  const [clips, setClips] = useState<Clip[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const nextClipId = useRef(1)
  const showError = useCallback((message: string) => setError(message), [])
  useEffect(() => onQueryError(showError), [showError])
  useEvents() // jobs, progress, training and status, as the server reports them (also a newer release)
  const refreshStatus = () => refresh('status')

  // The first engine's base model once the engines are known.
  if (!voice.engine && engines.length) setVoice(firstVoice(engines))
  // A checkpoint that disappeared leaves its engine's base model selected.
  if (voice.lora && lorasQuery.data && !loras.some((l) => l.id === voice.lora)) {
    setVoice({ engine: voice.engine, lora: null })
  }

  const [dismissedUpdate, setDismissedUpdate] = useState<string | null>(() => {
    try {
      return localStorage.getItem(DISMISSED_UPDATE_KEY)
    } catch {
      return null
    }
  })
  function dismissUpdate(version: string) {
    setDismissedUpdate(version) // until a newer one is out
    try {
      localStorage.setItem(DISMISSED_UPDATE_KEY, version)
    } catch {
      // Hidden for this session only.
    }
  }

  // How a take names the voice it was spoken with: its name (and checkpoint), or the base model.
  function voiceLabel(): string {
    const lora = loras.find((l) => l.id === voice.lora)
    if (!lora) return `${t.baseModel} · ${engineName(voice.engine, engines)}`
    return lora.step !== null ? `${lora.voice} · ${t.stepLabel(formatStep(lora.step))}` : lora.voice
  }

  // Generate queues a take (a job): it shows in the takes at once and is filled in when spoken.
  async function generate(params: Omit<SynthesisParams, 'loraId' | 'engine'>) {
    setError(null)
    try {
      const job = await startSynthesis({ ...params, engine: voice.engine, loraId: voice.lora })
      const clip: Clip = {
        id: nextClipId.current++,
        url: '',
        text: params.text.trim(),
        voice: voiceLabel(),
        seed: null,
        elapsedMs: 0,
        createdAt: new Date(),
        job,
      }
      setClips((prev) => [clip, ...prev])
    } catch (e) {
      setError((e as Error).message)
    }
  }

  async function spoken(clip: Clip, job: TtsJob) {
    const drop = () => setClips((prev) => prev.filter((c) => c.id !== clip.id))
    if (job.state === 'failed') setError(job.error ?? t.generationFailed)
    if (job.state !== 'done') return drop()
    try {
      // Kept in the page (the server keeps a take's files only for a while).
      const resp = await fetch(ttsFileUrl(job.id, 'take'))
      if (!resp.ok) throw new Error(t.takeFetchFailed(resp.status))
      const url = URL.createObjectURL(await resp.blob())
      const elapsedMs = Date.now() - clip.createdAt.getTime()
      setClips((prev) =>
        prev.map((c) => (c.id === clip.id ? { ...c, url, seed: job.result.seed, elapsedMs, job: undefined } : c)),
      )
    } catch (e) {
      setError((e as Error).message)
      drop()
    }
    refreshStatus()
  }

  // Engines that convert recordings (RVC) have their own tab; Synthesize lists the others and their voices.
  const converter = engines.find((e) => e.capabilities.conversion) ?? null
  const ttsEngines = engines.filter((e) => !e.capabilities.conversion)
  const ttsLoras = loras.filter((l) => !engines.some((e) => e.id === l.engine && e.capabilities.conversion))

  // The engine that edits recorded speech (any take: it keeps the voice from the audio itself).
  const editor = engines.find((e) => e.capabilities.speech_edit && !e.unavailable) ?? null

  async function editClip(clip: Clip, newText: string): Promise<boolean> {
    if (!editor) return false
    setBusy(true)
    setError(null)
    const started = performance.now()
    try {
      const audio = await (await fetch(clip.url)).blob()
      const out = await editSpeech(editor.id, audio, clip.text, newText)
      const edited: Clip = {
        id: nextClipId.current++,
        url: URL.createObjectURL(out.audio),
        text: newText,
        voice: t.editedVoice(clip.voice),
        seed: out.seed,
        elapsedMs: performance.now() - started,
        createdAt: new Date(),
        edited: out.span ?? undefined,
      }
      setClips((prev) => [edited, ...prev])
      return true
    } catch (e) {
      setError((e as Error).message)
      return false
    } finally {
      setBusy(false)
      refreshStatus()
    }
  }

  function removeClip(id: number) {
    setClips((prev) => {
      const clip = prev.find((c) => c.id === id)
      if (clip?.job) cancelJob(clip.job.id).catch(() => {})
      else if (clip) {
        URL.revokeObjectURL(clip.url)
        forgetPeaks(clip.url)
      }
      return prev.filter((c) => c.id !== id)
    })
  }

  async function unload() {
    try {
      client.setQueryData(KEYS.status, await unloadModel())
    } catch (e) {
      setError((e as Error).message)
    }
  }

  function switchTab(next: Tab) {
    setTab(next)
    setTrainDataset(null)
    history.replaceState(null, '', next === 'synthesize' ? location.pathname : `#${next}`)
    // Training writes checkpoints and may unload the inference model.
    if (next === 'synthesize' || next === 'convert') refresh('loras', 'status')
  }

  async function importPackage(file: File) {
    try {
      const { id } = await importLora(file)
      await refresh('loras')
      tryCheckpoint(id)
    } catch (e) {
      setError((e as Error).message)
    }
  }

  // A voice made here (GPT-SoVITS weights imported, a reference saved): list it and speak with it.
  async function voiceMade(id: string, engine: string) {
    await refresh('loras')
    if (client.getQueryData<typeof loras>(KEYS.loras)?.some((l) => l.id === id)) setVoice({ engine, lora: id })
  }

  function tryCheckpoint(loraId: string) {
    const checkpoint = client.getQueryData<typeof loras>(KEYS.loras)?.find((l) => l.id === loraId)
    if (!checkpoint) return
    const { engine } = checkpoint
    if (engines.some((e) => e.id === engine && e.capabilities.conversion)) {
      setConvertPick({ id: loraId, key: Date.now() })
      switchTab('convert')
      return
    }
    setVoice({ engine, lora: loraId })
    switchTab('synthesize')
  }

  function trainOn(datasetId: string) {
    switchTab('train')
    setTrainDataset({ id: datasetId, key: Date.now() })
  }

  return (
    <div className="app">
      <header className="topbar">
        <h1>
          Polyvox <span>Studio</span>
        </h1>
        <nav className="tabs" aria-label={t.sections}>
          {TABS.map((name) => (
            <button
              key={name}
              type="button"
              className={tab === name ? 'active' : ''}
              aria-current={tab === name ? 'page' : undefined}
              onClick={() => switchTab(name)}
            >
              {t.tabs[name]}
            </button>
          ))}
        </nav>
        <span className="spacer" />
        <StatusBar status={status} engines={engines} onUnload={unload} />
        <LanguageToggle />
        <ThemeToggle />
      </header>

      {error && (
        <div className="error" role="alert">
          <span>{error}</span>
          <button type="button" className="ghost small" onClick={() => setError(null)}>
            {t.dismiss}
          </button>
        </div>
      )}

      {tab !== 'models' && status?.no_speech_model && (
        <div className="notice">
          <span>{t.noSpeechModel}</span>
          <button type="button" className="ghost small" onClick={() => switchTab('models')}>
            {t.openModels}
          </button>
        </div>
      )}

      {status?.update && dismissedUpdate !== status.update.version && (
        <div className="notice">
          <span>{t.updateAvailable(status.update.version)}</span>
          {status.update.url && (
            <a className="button ghost small" href={status.update.url} target="_blank" rel="noreferrer">
              {t.releaseNotes}
            </a>
          )}
          <button type="button" className="ghost small" onClick={() => dismissUpdate(status.update!.version)}>
            {t.dismiss}
          </button>
        </div>
      )}

      {/* Both views stay mounted so form input and clips survive tab switches. */}
      <main hidden={tab !== 'synthesize'}>
        <SynthesisPanel
          engine={engines.find((e) => e.id === voice.engine) ?? null}
          busy={busy}
          speaking={clips.some((c) => c.job)}
          seed={seed}
          onSeedChange={setSeed}
          onGenerate={generate}
          onError={showError}
          onTranscribed={refreshStatus}
          voiceReference={loras.find((l) => l.id === voice.lora)?.reference_text ?? null}
          isBase={!voice.lora}
          voiceVersion={loras.find((l) => l.id === voice.lora)?.version ?? null}
          voicePicker={
            <VoicePicker
              engines={ttsEngines}
              loras={ttsLoras}
              selected={voice}
              onSelect={setVoice}
              onImport={importPackage}
              onImported={voiceMade}
              onError={showError}
            />
          }
          voiceDetails={
            <VoiceDetails
              engines={ttsEngines}
              loras={ttsLoras}
              selected={voice}
              onSelect={setVoice}
              onImported={voiceMade}
              onError={showError}
            />
          }
        >
          <History
            clips={clips}
            onUseSeed={setSeed}
            onRemove={removeClip}
            editor={editor ? editor.name : null}
            busy={busy}
            onEdit={editClip}
            onSpoken={spoken}
            onError={showError}
          />
        </SynthesisPanel>
      </main>
      <ConvertView
        hidden={tab !== 'convert'}
        pick={convertPick}
        engine={converter}
        onError={showError}
        onOpenModels={() => switchTab('models')}
      />
      {tab === 'prepare' && <PrepareView onTrain={trainOn} />}
      {tab === 'models' && <ModelsView onError={showError} />}
      {tab === 'train' && (
        <TrainingView
          key={trainDataset?.key}
          onError={showError}
          onTryCheckpoint={tryCheckpoint}
          newRunDataset={trainDataset?.id}
        />
      )}
    </div>
  )
}
