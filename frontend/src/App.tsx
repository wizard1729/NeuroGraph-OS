import { NavLink, Route, Routes } from "react-router-dom";

import Dashboard from "./pages/Dashboard";
import EEGLive from "./pages/EEGLive";

export default function App(): JSX.Element {
  return (
    <div className="app-shell">
      <aside className="app-sidebar">
        <div>
          <p className="eyebrow">Brain Connectome Intelligence</p>
          <h1>NeuroGraph OS</h1>
          <p className="lede">
            Dynamic graph analytics for multimodal neuroimaging, lesion perturbation,
            and live EEG network monitoring.
          </p>
        </div>
        <nav className="nav-stack">
          <NavLink to="/" end className="nav-link">
            Clinical Dashboard
          </NavLink>
          <NavLink to="/eeg-live" className="nav-link">
            Real-time EEG Mode
          </NavLink>
        </nav>
      </aside>
      <main className="app-main">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/eeg-live" element={<EEGLive />} />
        </Routes>
      </main>
    </div>
  );
}

