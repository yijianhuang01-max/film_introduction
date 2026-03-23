import React, { useEffect, useState } from 'react'
import axios from 'axios'

const createEntry = (id) => ({
  id,
  movieId: '',
  dateTime: '',
  rating: '',
})

const normalizeDateTimeForInput = (value) => value?.replace(' ', 'T') || ''

const parseLocalDateTimeToTimestamp = (value) => {
  const match = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})$/.exec(value)
  if (!match) {
    return Number.NaN
  }

  const [, year, month, day, hour, minute, second] = match
  return Math.floor(
    new Date(
      Number(year),
      Number(month) - 1,
      Number(day),
      Number(hour),
      Number(minute),
      Number(second),
    ).getTime() / 1000,
  )
}

function FindMoviesPage() {
  const [entries, setEntries] = useState([createEntry(1)])
  const [nextEntryId, setNextEntryId] = useState(2)
  const [predictionModels, setPredictionModels] = useState([])
  const [selectedModel, setSelectedModel] = useState('')
  const [hints, setHints] = useState(null)
  const [useSmallDataset, setUseSmallDataset] = useState(false)
  const [quantity, setQuantity] = useState(10)
  const [results, setResults] = useState([])
  const [status, setStatus] = useState({ tone: 'info', text: 'Load a trained model, add one or more interactions, then request recommendations.' })
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    let active = true

    async function loadCatalog() {
      try {
        const response = await axios.get('/api/models')
        if (!active || !response.data.success) {
          return
        }

        const availableModels = response.data.prediction_models || []
        setPredictionModels(availableModels)
        setSelectedModel((current) => current || availableModels[0]?.name || '')
        setHints(response.data.hints || null)
      } catch (error) {
        if (!active) {
          return
        }
        setStatus({
          tone: 'error',
          text: `Unable to load trained models: ${error.response?.data?.error || error.message}`,
        })
      }
    }

    loadCatalog()
    return () => {
      active = false
    }
  }, [])

  const updateEntry = (entryId, field, value) => {
    setEntries((current) => current.map((entry) => (
      entry.id === entryId ? { ...entry, [field]: value } : entry
    )))
  }

  const appendEntry = () => {
    setEntries((current) => [...current, createEntry(nextEntryId)])
    setNextEntryId((current) => current + 1)
  }

  const removeEntry = (entryId) => {
    setEntries((current) => {
      if (current.length === 1) {
        return [createEntry(nextEntryId)]
      }
      return current.filter((entry) => entry.id !== entryId)
    })
    setNextEntryId((current) => current + 1)
  }

  const normalizeEntries = () => {
    const nonEmptyEntries = entries.filter((entry) => (
      entry.movieId.trim() || entry.dateTime.trim() || entry.rating.trim()
    ))

    if (nonEmptyEntries.length === 0) {
      throw new Error('Add at least one complete interaction before submitting.')
    }

    return nonEmptyEntries.map((entry, index) => {
      if (!entry.movieId.trim() || !entry.dateTime.trim() || !entry.rating.trim()) {
        throw new Error(`Row ${index + 1} is incomplete. Fill Movie ID, Time, and Rating or delete the row.`)
      }

      const movieId = Number.parseInt(entry.movieId, 10)
      const rating = Number.parseFloat(entry.rating)
      const timestamp = parseLocalDateTimeToTimestamp(entry.dateTime)
      const movieMin = hints?.movie_id?.min ?? 1
      const movieMax = hints?.movie_id?.max ?? Number.MAX_SAFE_INTEGER
      const timeMin = hints?.time?.min_timestamp ?? Number.MIN_SAFE_INTEGER
      const timeMax = hints?.time?.max_timestamp ?? Number.MAX_SAFE_INTEGER
      const ratingMin = hints?.rating?.min ?? 0.5
      const ratingMax = hints?.rating?.max ?? 5.0
      const ratingStep = hints?.rating?.step ?? 0.5

      if (!Number.isInteger(movieId) || movieId < movieMin || movieId > movieMax) {
        throw new Error(`Row ${index + 1}: Movie ID must be between ${movieMin} and ${movieMax}.`)
      }
      if (!Number.isFinite(timestamp)) {
        throw new Error(`Row ${index + 1}: Time must use the format YYYY-MM-DD HH:MM:SS.`)
      }
      if (timestamp < timeMin || timestamp > timeMax) {
        throw new Error(`Row ${index + 1}: Time must be between ${hints?.time?.min} and ${hints?.time?.max}.`)
      }
      if (!Number.isFinite(rating) || rating < ratingMin || rating > ratingMax) {
        throw new Error(`Row ${index + 1}: Rating must be between ${ratingMin} and ${ratingMax}.`)
      }
      if (Math.abs((rating * 10) % (ratingStep * 10)) > 1e-9) {
        throw new Error(`Row ${index + 1}: Rating must follow the ${ratingStep} step size.`)
      }

      return { movieId, rating, timestamp }
    })
  }

  const handleSubmit = async () => {
    if (!selectedModel) {
      setStatus({
        tone: 'error',
        text: 'No trained model was found in the models folder. Train a model first, then refresh this page.',
      })
      return
    }

    setLoading(true)
    setResults([])
    setStatus({ tone: 'info', text: 'Packaging manual inputs and requesting recommendations...' })

    try {
      const normalizedEntries = normalizeEntries()
      const userInput = {
        movie_ids: normalizedEntries.map((entry) => entry.movieId),
        timestamps: normalizedEntries.map((entry) => entry.timestamp),
        ratings: normalizedEntries.map((entry) => entry.rating),
        num_predictions: quantity,
      }

      const response = await axios.post('/api/predict', {
        model_config: { model_name: selectedModel },
        user_input: userInput,
        use_small_dataset: useSmallDataset,
      })

      if (!response.data.success) {
        throw new Error(response.data.error || 'Prediction failed.')
      }

      setResults(response.data.results.recommendations || [])
      setStatus({
        tone: 'success',
        text: `Recommendations generated with ${selectedModel}. ${response.data.results.recommendations?.length || 0} results returned.`,
      })
    } catch (error) {
      setStatus({
        tone: 'error',
        text: error.response?.data?.error || error.message,
      })
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="workflow-shell">
      <section className="hero-band">
        <div className="hero-copy">
          <p className="eyebrow">Recommendation Console</p>
          <h1>Shape a watch history, pick a trained model, and generate recommendations in one pass.</h1>
          <p className="hero-note">
            Each row becomes one interaction. Local datetimes are converted to Unix timestamps automatically when you submit.
          </p>
        </div>
        <div className="hero-aside">
          <div className="hero-stat">
            <span>Model Source</span>
            <strong>{predictionModels.length > 0 ? 'models/' : 'not available'}</strong>
          </div>
          <div className="hero-stat">
            <span>Rows Ready</span>
            <strong>{entries.length}</strong>
          </div>
          <div className="hero-stat">
            <span>Recommendation Count</span>
            <strong>{quantity}</strong>
          </div>
        </div>
      </section>

      <section className="workspace-grid">
        <div className="panel panel-tall">
          <div className="panel-header">
            <div>
              <p className="eyebrow">Manual Input</p>
              <h2>Interaction builder</h2>
            </div>
            <button className="button secondary" type="button" onClick={appendEntry}>
              Add Row
            </button>
          </div>

          <div className="hint-strip">
            <div>
              <strong>Movie IDs</strong>
              <span>
                {hints?.movie_id?.max
                  ? `${hints.movie_id.min} to ${hints.movie_id.max}`
                  : 'Positive catalog IDs'}
              </span>
            </div>
            <div>
              <strong>Time</strong>
              <span>
                {hints?.time?.min && hints?.time?.max
                  ? `${hints.time.min} to ${hints.time.max}`
                  : (hints?.time?.format || 'YYYY-MM-DD HH:MM:SS')}
              </span>
            </div>
            <div>
              <strong>Ratings</strong>
              <span>{`${hints?.rating?.min ?? 0.5} to ${hints?.rating?.max ?? 5.0} (step ${hints?.rating?.step ?? 0.5})`}</span>
            </div>
          </div>

          <div className="hint-copy">
            <p>{hints?.movie_id?.tip || 'Use positive MovieLens movie IDs from the local catalog.'}</p>
            <p>{hints?.time?.tip || 'Enter a local datetime; the frontend converts it to a Unix timestamp.'}</p>
            <p>{hints?.rating?.tip || 'Ratings must be between 0.5 and 5.0 in 0.5-star increments.'}</p>
          </div>

          <div className="entry-table">
            <div className="entry-table-header">
              <span>Movies IDs</span>
              <span>Time</span>
              <span>Ratings</span>
              <span className="entry-actions-label">Action</span>
            </div>
            <div className="entry-table-body">
              {entries.map((entry, index) => (
                <div key={entry.id} className="entry-row">
                  <input
                    type="number"
                    min={hints?.movie_id?.min ?? 1}
                    max={hints?.movie_id?.max ?? undefined}
                    value={entry.movieId}
                    onChange={(event) => updateEntry(entry.id, 'movieId', event.target.value)}
                    placeholder={`Movie ${index + 1}`}
                  />
                  <input
                    type="datetime-local"
                    step="1"
                    min={normalizeDateTimeForInput(hints?.time?.min)}
                    max={normalizeDateTimeForInput(hints?.time?.max)}
                    value={entry.dateTime}
                    onChange={(event) => updateEntry(entry.id, 'dateTime', event.target.value)}
                  />
                  <input
                    type="number"
                    min={hints?.rating?.min ?? 0.5}
                    max={hints?.rating?.max ?? 5.0}
                    step={hints?.rating?.step ?? 0.5}
                    value={entry.rating}
                    onChange={(event) => updateEntry(entry.id, 'rating', event.target.value)}
                    placeholder="4.5"
                  />
                  <button
                    className="button ghost"
                    type="button"
                    onClick={() => removeEntry(entry.id)}
                    aria-label={`Delete row ${index + 1}`}
                  >
                    Remove
                  </button>
                </div>
              ))}
            </div>
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <div>
              <p className="eyebrow">Model Selection</p>
              <h2>Inference target</h2>
            </div>
          </div>

          <div className="input-stack">
            <label>
              <span>Trained model artifact</span>
              <select value={selectedModel} onChange={(event) => setSelectedModel(event.target.value)}>
                {predictionModels.length === 0 && <option value="">No trained models found</option>}
                {predictionModels.map((artifact) => (
                  <option key={artifact.name} value={artifact.name}>
                    {artifact.name}
                  </option>
                ))}
              </select>
            </label>

            <label className="toggle-row">
              <span>Use small dataset artifact if available</span>
              <input
                type="checkbox"
                checked={useSmallDataset}
                onChange={(event) => setUseSmallDataset(event.target.checked)}
              />
            </label>

            <label>
              <span>Recommendation count</span>
              <input
                type="number"
                min={1}
                max={50}
                value={quantity}
                onChange={(event) => setQuantity(Number.parseInt(event.target.value, 10) || 1)}
              />
            </label>
          </div>

          <div className="selection-note">
            <p>
              The dropdown is populated directly from the <code>models</code> folder, so prediction always targets a real artifact.
            </p>
          </div>

          <button className="button primary wide" type="button" onClick={handleSubmit} disabled={loading}>
            {loading ? 'Submitting...' : 'Submit'}
          </button>
        </div>
      </section>

      <div className={`status-banner ${status.tone}`}>{status.text}</div>

      {results.length > 0 && (
        <section className="results-section">
          <div className="panel-header">
            <div>
              <p className="eyebrow">Output</p>
              <h2>Recommended movies</h2>
            </div>
          </div>
          <div className="results-list">
            {results.map((movie, index) => (
              <article key={`${movie.movieId}-${index}`} className="result-row">
                <span className="result-rank">{String(index + 1).padStart(2, '0')}</span>
                <div className="result-copy">
                  <h3>{movie.title}</h3>
                  <p>Movie ID {movie.movieId}</p>
                </div>
              </article>
            ))}
          </div>
        </section>
      )}
    </div>
  )
}

export default FindMoviesPage
