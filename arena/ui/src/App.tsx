import React from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { ComparePage } from './pages/ComparePage';
import { EvolutionTreePage } from './pages/EvolutionTreePage';
import { LeaderboardPage } from './pages/LeaderboardPage';
import { SubmissionDetailPage } from './pages/SubmissionDetailPage';

export const App: React.FC = () => {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/" element={<LeaderboardPage />} />
          <Route path="/submissions/:id" element={<SubmissionDetailPage />} />
          <Route path="/evolution" element={<EvolutionTreePage />} />
          <Route path="/compare" element={<ComparePage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
};

export default App;
