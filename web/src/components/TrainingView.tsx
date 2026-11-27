import { useEffect, useRef, useState } from 'react'
import { appendNew, getRun, resumeRun, startRun, stopTraining } from '../api'
import type { RunDetail as Run, TrainRequest } from '../api'
import { useT } from '../i18n'
import { useDatasets, useEngines, useLoras, useRefresh, useRuns, useTrainingActivity } from '../queries'
import { NewRunForm } from './NewRunForm'
import { RunDetail } from './RunDetail'
import { NEW_RUN, RunList } from './RunList'

interface Props {
  onError: (message: string) => void
  onTryCheckpoint: (loraId: string) => void
  // Open the New run form with this dataset (from the Data tab).
  newRunDataset?: string
}

const isLive = (run: { status: string }) => run.status === 'running' || run.status === 'stopping'

export function TrainingView({ onError, onTryCheckpoint, newRunDataset }: Props) {
  const t = useT()
  const runsQuery = useRuns() // refreshed as the training run changes (events)
  const runs = runsQuery.data ?? []
  const datasets = useDatasets().data ?? []
  const loras = useLoras().data ?? []
  // Their training forms (fields, this GPU's defaults): New run and the runs' Parameters tab.
  const engines = useEngines().data ?? []
  const refresh = useRefresh()
  const [selected, setSelected] = useState<string | null>(newRunDataset ? NEW_RUN : null)
  const [detail, setDetail] = useState<Run | null>(null)

  const activeRun = runs.find(isLive)?.name ?? null
  // First load: show the job in progress, else the most recent run, else the form.
  if (selected === null && runsQuery.data) setSelected((runs.find(isLive) ?? runs[0])?.name ?? NEW_RUN)

  // The selected run's detail: in full when chosen or when its summary changes (a checkpoint, a new
  // state); while it trains, only what is new (metric points, console lines) each time its logs
  // grow (the training events), added to what is shown.
  const summary = runs.find((r) => r.name === selected)
  const summaryKey = summary && `${summary.status}:${summary.saved_step}`
  const live = !!summary && isLive(summary)
  const activity = useTrainingActivity()
  const shownRef = useRef<Run | null>(null)
  shownRef.current = detail
  useEffect(() => {
    if (!selected || selected === NEW_RUN) {
      setDetail(null)
      return
    }
    let cancelled = false
    getRun(selected).then(
      (run) => cancelled || setDetail(run),
      (e: Error) => cancelled || onError(e.message),
    )
    return () => {
      cancelled = true
    }
  }, [selected, summaryKey, onError])
  const fetching = useRef(false)
  useEffect(() => {
    const known = shownRef.current
    if (!live || !known || known.name !== selected || fetching.current) return
    fetching.current = true // one at a time: each asks from where the last one left off
    getRun(known.name, known)
      .then(
        (fetched) => setDetail((d) => (d && d.name === fetched.name ? appendNew(d, fetched) : d)),
        () => {}, // the next activity asks again
      )
      .finally(() => {
        fetching.current = false
      })
  }, [activity, live, selected])

  async function act(action: () => Promise<unknown>) {
    try {
      await action()
    } catch (e) {
      onError((e as Error).message)
    }
    await refresh('runs')
  }

  async function start(params: TrainRequest) {
    await act(async () => {
      const run = await startRun(params)
      setDetail(run)
      setSelected(run.name)
    })
  }

  const shown = detail && detail.name === selected ? detail : null

  return (
    <main className="layout training">
      <div className="main-col">
        {selected === NEW_RUN ? (
          <NewRunForm
            datasets={datasets}
            runNames={runs.map((r) => r.name)}
            activeRun={activeRun}
            onStart={start}
            initialDataset={newRunDataset}
            engines={engines}
          />
        ) : shown ? (
          <RunDetail
            key={shown.name}
            run={shown}
            loras={loras}
            activeRun={activeRun}
            onStop={() => act(stopTraining)}
            onResume={(numIters) => act(() => resumeRun(shown.name, numIters))}
            onTryCheckpoint={onTryCheckpoint}
            engines={engines}
          />
        ) : (
          <section className="panel">
            <p className="muted empty">{t.loading}</p>
          </section>
        )}
      </div>
      <aside className="side-col">
        <RunList
          runs={runs}
          selected={selected}
          onSelect={setSelected}
          onNew={() => setSelected(NEW_RUN)}
          loading={!runsQuery.data}
          engines={engines}
        />
      </aside>
    </main>
  )
}
