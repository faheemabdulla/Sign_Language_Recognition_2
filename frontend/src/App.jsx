import { BrowserRouter, Routes, Route } from 'react-router-dom'
import Navbar from './components/Navbar'
import Home from './pages/Home'
import RecognitionPage from './pages/RecognitionPage'

export default function App() {
  return (
    <BrowserRouter>
      <div className="min-h-screen animated-bg flex flex-col">
        <Navbar />
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/recognize/:mode" element={<RecognitionPage />} />
        </Routes>
      </div>
    </BrowserRouter>
  )
}
