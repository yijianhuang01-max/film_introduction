import React, { useState } from 'react'
import FindMoviesPage from './pages/FindMoviesPage'
import TrainModelPage from './pages/TrainModelPage'

function App() {
  const [activeTab, setActiveTab] = useState(0)

  const tabs = [
    { label: 'Find Movies', detail: 'Manual history input and recommendation lookup' },
    { label: 'Train Models', detail: 'Launch a new run from an available model family' },
  ]

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="app-header-copy">
          <p className="eyebrow">Film Introduction System</p>
          <h1>Operate training and recommendation workflows from one focused front end.</h1>
          <p className="app-header-note">
            Choose a tab, select an available model from the local artifact catalog, and keep the whole interaction inside a single workspace.
          </p>
        </div>
        <div className="app-header-panel">
          <span>Frontend Mode</span>
          <strong>{tabs[activeTab].label}</strong>
          <p>{tabs[activeTab].detail}</p>
        </div>
      </header>

      <nav className="tab-rail" aria-label="Workflow tabs">
        {tabs.map((tab, index) => (
          <button
            key={tab.label}
            className={`tab-button ${activeTab === index ? 'active' : ''}`}
            onClick={() => setActiveTab(index)}
            type="button"
          >
            <span>{tab.label}</span>
            <small>{tab.detail}</small>
          </button>
        ))}
      </nav>

      <main className="page-container">
        {activeTab === 0 ? <FindMoviesPage /> : <TrainModelPage />}
      </main>
    </div>
  )
}

export default App
