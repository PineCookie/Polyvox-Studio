// Server state shared across the UI (TanStack Query): each list is fetched once, kept in one cache,
// and fetched again where something changed it (useRefresh) instead of by each component. What
// changes on its own (jobs, a synthesis' progress, a training run) the server pushes (useEvents);
// the polls below stand in only while that connection is down.
import { useEffect, useSyncExternalStore } from 'react'
import { QueryCache, QueryClient, useQuery, useQueryClient } from '@tanstack/react-query'
import { getStatus, getTtsProgress, listDatasets, listEngines, listLoras, listRuns } from './api'
import type { Job, TtsProgress } from './api'

const RUNS_POLL_MS = 4000 // the run list while the Train tab is open
const ENGINES_POLL_MS = 10000 // model availability can change even while Models is closed
const PROGRESS_POLL_MS = 400 // a synthesis' progress while it runs
const TRAINING_POLL_MS = 2000 // a training run's new log lines

// Failed fetches go to the app's error banner (set by App).
let reportError: (message: string) => void = () => {}
export function onQueryError(report: (message: string) => void) {
  reportError = report
}

export const queryClient = new QueryClient({
  // Polls that stand in for a moment (meta.quiet) don't report: the next one answers.
  queryCache: new QueryCache({ onError: (e, query) => query.meta?.quiet || reportError(e.message) }),
  defaultOptions: {
    // A local server: answers are cheap, so lists refetch when a view mounts again; a failed one is
    // tried once more (busy or restarting).
    queries: { staleTime: 0, retry: 1, refetchOnWindowFocus: false },
  },
})

// The server's events are arriving (useEvents): polls rest.
let live = false
const liveListeners = new Set<() => void>()
function subscribeLive(listener: () => void) {
  liveListeners.add(listener)
  return () => liveListeners.delete(listener)
}
function setEventsLive(next: boolean) {
  if (next === live) return
  live = next
  liveListeners.forEach((listener) => listener())
}
export const useEventsLive = () => useSyncExternalStore(subscribeLive, () => live)
const useFallbackInterval = (ms: number) => (useEventsLive() ? false : ms)

export const KEYS = {
  status: ['status'],
  engines: ['engines'],
  loras: ['loras'],
  datasets: ['datasets'],
  runs: ['runs'],
} as const
export type Shared = keyof typeof KEYS

export const jobKey = (id: string | undefined) => ['job', id] as const
const PROGRESS_KEY = ['tts-progress']
const TRAINING_KEY = ['training']

export const useStatus = () => useQuery({ queryKey: KEYS.status, queryFn: getStatus })
export const useEngines = () =>
  useQuery({
    queryKey: KEYS.engines,
    queryFn: listEngines,
    staleTime: Infinity,
    refetchInterval: useFallbackInterval(ENGINES_POLL_MS),
  })
export const useLoras = () => useQuery({ queryKey: KEYS.loras, queryFn: listLoras })
export const useDatasets = () => useQuery({ queryKey: KEYS.datasets, queryFn: listDatasets })
export const useRuns = () =>
  useQuery({ queryKey: KEYS.runs, queryFn: listRuns, refetchInterval: useFallbackInterval(RUNS_POLL_MS) })
export const useTtsProgress = () =>
  useQuery({
    queryKey: PROGRESS_KEY,
    queryFn: getTtsProgress,
    refetchInterval: useFallbackInterval(PROGRESS_POLL_MS),
    gcTime: 0, // shown only while a synthesis runs: never the last one's progress
    meta: { quiet: true },
  })

/** The training run's activity ({run, stopping, logged}, or null) as the events report it: it changes
 * when the run logs more. While the events are down, a counter that ticks instead. */
export const useTrainingActivity = () =>
  useQuery<unknown>({
    queryKey: TRAINING_KEY,
    queryFn: () => Date.now(),
    staleTime: Infinity,
    refetchInterval: useFallbackInterval(TRAINING_POLL_MS),
  }).data

/** Fetch these shared lists again (after something here changed them). */
export function useRefresh() {
  const client = useQueryClient()
  return (...which: Shared[]) => Promise.all(which.map((k) => client.invalidateQueries({ queryKey: KEYS[k] })))
}

/** Follow the server's events (GET /api/events) into the cache; once, at the top of the app. */
export function useEvents() {
  const client = useQueryClient()
  useEffect(() => {
    const source = new EventSource('/api/events')
    const on = <T>(kind: string, handle: (data: T) => void) =>
      source.addEventListener(kind, (e) => handle(JSON.parse((e as MessageEvent<string>).data) as T))
    source.onopen = () => {
      setEventsLive(true)
      // Anything may have changed while the connection was down.
      client.invalidateQueries({ queryKey: KEYS.status })
      client.invalidateQueries({ queryKey: KEYS.engines })
      client.invalidateQueries({ queryKey: KEYS.runs })
      // A restarted server cannot send snapshots of jobs from the previous process.
      client.invalidateQueries({
        queryKey: ['job'],
        predicate: (q) => (q.state.data as Job | undefined)?.state === 'running',
      })
    }
    source.onerror = () => {
      setEventsLive(false) // the browser reconnects by itself; polls cover the gap
    }
    on<Job>('job', (job) => {
      const key = jobKey(job.id)
      const previous = client.getQueryData<Job>(key)
      if (job.state === 'running' && previous && previous.state !== 'running') return
      // The streamed snapshot supersedes an in-flight fallback poll.
      client.cancelQueries({ queryKey: key, exact: true })
      client.setQueryData(key, job)
      if (job.kind === 'download' && job.state !== 'running' && previous?.state !== job.state) {
        client.invalidateQueries({ queryKey: KEYS.engines })
        client.invalidateQueries({ queryKey: KEYS.status })
      }
    })
    on<TtsProgress>('tts', (progress) => client.setQueryData(PROGRESS_KEY, progress))
    on('status', () => client.invalidateQueries({ queryKey: KEYS.status }))
    on('training', (activity) => {
      client.setQueryData(TRAINING_KEY, activity)
      client.invalidateQueries({ queryKey: KEYS.runs }) // their steps and states
    })
    return () => {
      source.close()
      setEventsLive(false)
    }
  }, [client])
}
