import React, { useEffect, useState } from 'react'
import axios from 'axios'

function TrainModelPage() {
  const [trainingModels, setTrainingModels] = useState([])
  const [selectedModel, setSelectedModel] = useState('')
  const [policyParams, setPolicyParams] = useState('')
  const [useSmallDataset, setUseSmallDataset] = useState(false)
  const [trainingLog, setTrainingLog] = useState('No training logs yet.')
  const [isTraining, setIsTraining] = useState(false)

  useEffect(() => {
    let active = true

    async function loadCatalog() {
      try {
        const response = await axios.get('/api/models')
        if (!active || !response.data.success) {
          return
        }
        const families = response.data.training_models || []
        setTrainingModels(families)
        setSelectedModel((current) => current || families[0] || '')
      } catch (error) {
        if (!active) {
          return
        }
        setTrainingLog(`Unable to load available training models.\n${error.response?.data?.error || error.message}`)
      }
    }

    loadCatalog()
    return () => {
      active = false
    }
  }, [])

  const handleStartTraining = async () => {
    if (!selectedModel) {
      setTrainingLog('No training-capable model was discovered in the models folder.')
      return
    }

    setIsTraining(true)
    setTrainingLog(`Starting training for ${selectedModel}...\n`)

    try {
      const [modelCatalogResponse, policyResponse] = await Promise.all([
        axios.get('/api/models'),
        axios.get('/api/train-policy'),
      ])

      if (!modelCatalogResponse.data.success) {
        throw new Error(modelCatalogResponse.data.error || 'Unable to load model config.')
      }
      if (!policyResponse.data.success) {
        throw new Error(policyResponse.data.error || 'Unable to load train policy.')
      }

      const modelConfig = {
        ...modelCatalogResponse.data.config,
        model_name: selectedModel,
      }

      const trainPolicy = policyParams.trim()
        ? JSON.parse(policyParams)
        : policyResponse.data.policy

      trainPolicy.small_dataset = useSmallDataset

      setTrainingLog((current) => (
        `${current}Model family: ${selectedModel}\nPolicy:\n${JSON.stringify(trainPolicy, null, 2)}\n\n`
      ))

      const response = await axios.post('/api/train', {
        model_config: modelConfig,
        train_policy: trainPolicy,
      })

      if (!response.data.success) {
        throw new Error(response.data.error || 'Training failed.')
      }

      setTrainingLog((current) => (
        `${current}Training completed successfully.\n${JSON.stringify(response.data.results, null, 2)}\n`
      ))
    } catch (error) {
      setTrainingLog((current) => (
        `${current}Error: ${error.response?.data?.error || error.message}\n`
      ))
    } finally {
      setIsTraining(false)
    }
  }

  return (
    <div className="workflow-shell">
      <section className="hero-band compact">
        <div className="hero-copy">
          <p className="eyebrow">Training Console</p>
          <h1>Start a new run from a model family already present in the models folder.</h1>
          <p className="hero-note">
            The dropdown is populated from existing artifacts, so the UI only offers families that are already part of the local workflow.
          </p>
        </div>
      </section>

      <section className="workspace-grid training-layout">
        <div className="panel">
          <div className="panel-header">
            <div>
              <p className="eyebrow">Model Selection</p>
              <h2>Training target</h2>
            </div>
          </div>

          <div className="input-stack">
            <label>
              <span>Model family</span>
              <select value={selectedModel} onChange={(event) => setSelectedModel(event.target.value)}>
                {trainingModels.length === 0 && <option value="">No model family found</option>}
                {trainingModels.map((model) => (
                  <option key={model} value={model}>
                    {model}
                  </option>
                ))}
              </select>
            </label>

            <label className="toggle-row">
              <span>Use 1% small-dataset mode</span>
              <input
                type="checkbox"
                checked={useSmallDataset}
                onChange={(event) => setUseSmallDataset(event.target.checked)}
              />
            </label>
          </div>

          <div className="selection-note">
            <p>
              Training still uses the checked-in configuration files. The dropdown only removes the need to type model names manually.
            </p>
          </div>
        </div>

        <div className="panel panel-tall">
          <div className="panel-header">
            <div>
              <p className="eyebrow">Advanced Policy</p>
              <h2>Optional JSON override</h2>
            </div>
          </div>

          <div className="input-stack">
            <label>
              <span>Training policy override</span>
              <textarea
                value={policyParams}
                onChange={(event) => setPolicyParams(event.target.value)}
                placeholder={getPolicyParamsExample()}
                rows={10}
              />
            </label>
          </div>

          <button className="button primary wide" type="button" onClick={handleStartTraining} disabled={isTraining}>
            {isTraining ? 'Training...' : 'Start Training'}
          </button>
        </div>
      </section>

      <section className="results-section">
        <div className="panel-header">
          <div>
            <p className="eyebrow">Runtime</p>
            <h2>Training log</h2>
          </div>
        </div>
        <div className="log-container">{trainingLog}</div>
      </section>
    </div>
  )
}

function getPolicyParamsExample() {
  return '{\n  "batch_size": 256,\n  "epochs": 10,\n  "learning_rate": 0.001\n}'
}

export default TrainModelPage
