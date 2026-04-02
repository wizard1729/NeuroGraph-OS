import { NavLink, Route, Routes } from "react-router-dom";
import { Dashboard } from "./pages/Dashboard";
import { EEGLive } from "./pages/EEGLive";

export function App() {
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <h1>NeuroGraph OS</h1>
        <p>Brain Connectome Intelligence Platform</p>
        <nav>
          <NavLink to="/">Clinical Dashboard</NavLink>
          <NavLink to="/eeg-live">EEG Live</NavLink>
        </nav>
      </aside>
      <main className="main-panel">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/eeg-live" element={<EEGLive />} />
        </Routes>
      </main>
    </div>
  );
}
