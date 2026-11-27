// Server state shared across the UI (TanStack Query): each list is fetched once, kept in one cache,
// and fetched again where something changed it (useRefresh) instead of by each component.
import { QueryCache, QueryClient, useQuery, useQueryClient } from '@tanstack/react-query'
import { getStatus, getTtsProgress, listDatasets, listEngines, listLoras, listRuns } from './api'

const RUNS_POLL_MS = 4000 // the run list while the Train tab is open
const PROGRESS_POLL_MS = 400 // a synthesis' progress while it runs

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

export const KEYS = {
  status: ['status'],
  engines: ['engines'],
  loras: ['loras'],
  datasets: ['datasets'],
  runs: ['runs'],
} as const
export type Shared = keyof typeof KEYS

export const useStatus = () => useQuery({ queryKey: KEYS.status, queryFn: getStatus })
export const useEngines = () => useQuery({ queryKey: KEYS.engines, queryFn: listEngines, staleTime: Infinity })
export const useLoras = () => useQuery({ queryKey: KEYS.loras, queryFn: listLoras })
export const useDatasets = () => useQuery({ queryKey: KEYS.datasets, queryFn: listDatasets })
export const useRuns = () => useQuery({ queryKey: KEYS.runs, queryFn: listRuns, refetchInterval: RUNS_POLL_MS })
export const useTtsProgress = () =>
  useQuery({
    queryKey: ['tts-progress'],
    queryFn: getTtsProgress,
    refetchInterval: PROGRESS_POLL_MS,
    gcTime: 0, // shown only while a synthesis runs: never the last one's progress
    meta: { quiet: true },
  })

/** Fetch these shared lists again (after something here changed them). */
export function useRefresh() {
  const client = useQueryClient()
  return (...which: Shared[]) => Promise.all(which.map((k) => client.invalidateQueries({ queryKey: KEYS[k] })))
}
