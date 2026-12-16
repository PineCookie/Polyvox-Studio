// Follow a background job until it ends: the server's events keep it current in the cache
// (queries.ts useEvents). Private takes always poll because they aren't broadcast.
import { useCallback, useEffect, useRef, useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { ApiError, getJob } from './api'
import type { Job } from './api'
import { jobKey, useEventsLive } from './queries'

const JOB_POLL_MS = 700
// Polls that may fail in a row (server busy or restarting) before the job is shown as failed; each
// waits a little longer (about 15 s in all).
const MAX_FAILURES = 6

/** The job being followed (set it to a freshly started one, or give it as `initial`); `onEnd` runs
 * once when it stops running. */
export function useJob<J extends Job>(onEnd: (job: J) => void, initial: J | null = null) {
  const [started, setStarted] = useState<J | null>(initial)
  const client = useQueryClient()
  const live = useEventsLive()
  const onEndRef = useRef(onEnd)
  useEffect(() => {
    onEndRef.current = onEnd
  })

  const query = useQuery({
    queryKey: jobKey(started?.id),
    queryFn: ({ signal }) => getJob<J>(started!.id, signal),
    enabled: started?.state === 'running',
    initialData: started ?? undefined,
    staleTime: Infinity, // the events bring changes
    refetchInterval: (q) =>
      (live && started?.kind !== 'tts') ||
      q.state.status === 'error' ||
      (q.state.data as J | undefined)?.state !== 'running'
        ? false
        : JOB_POLL_MS,
    retry: (failures, error) => !(error instanceof ApiError && error.status === 404) && failures < MAX_FAILURES - 1,
    retryDelay: (failures) => JOB_POLL_MS * (failures + 1),
    meta: { quiet: true },
  })
  let job = (query.data as J | undefined) ?? started
  if (started && started.state !== 'running' && job?.state === 'running') job = started
  if (query.isError && job?.state === 'running') job = { ...job, state: 'failed', error: query.error.message }

  // Also handle jobs that ended before the start request answered.
  const ended = useRef<string | null>(null)
  useEffect(() => {
    if (!job || !started || job.id !== started.id) return
    if (job.state !== 'running' && ended.current !== job.id) {
      ended.current = job.id
      onEndRef.current(job)
    }
  }, [job, started])

  // Stable, as a state setter is (callers list it in their hooks' dependencies).
  const current = useRef(job)
  useEffect(() => {
    current.current = job
  })
  const setJob = useCallback(
    (next: J | null | ((current: J | null) => J | null)) => {
      const value = typeof next === 'function' ? next(current.current) : next
      // An event may already have brought a newer state (a quick job can end before its start answers).
      if (value && client.getQueryData(jobKey(value.id)) === undefined) client.setQueryData(jobKey(value.id), value)
      setStarted(value)
    },
    [client],
  )

  return [job, setJob] as const
}
