import { useEffect, useRef, useState, useCallback } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import { motion, AnimatePresence } from 'framer-motion'

const MODE_CONFIG = {
    asl: {
        label: 'ASL Letters',
        subtitle: 'American Sign Language — A to Z',
        wsUrl: 'ws://localhost:8000/ws/asl',
        accent: '#0ea5e9',
        accentLight: '#e0f2fe',
        speakLang: 'en',
        hint: 'Hold a letter sign steady for ~0.5s to type it. Drop hand briefly to repeat a letter.',
    },
    malayalam: {
        label: 'Malayalam Signs',
        subtitle: 'മലയാളം ഭാഷ',
        wsUrl: 'ws://localhost:8000/ws/malayalam',
        accent: '#8b5cf6',
        accentLight: '#ede9fe',
        speakLang: 'ml',
        hint: 'Sign Malayalam characters — hold each sign steady to add it to your sentence.',
        charMap: {
            a: "അ", aa: "ആ", i: "ഇ", ee: "ഈ", u: "ഉ", oo: "ഊ", r: "ഋ", e: "എ", ae: "ഏ", ai: "ഐ",
            o: "ഒ", oa: "ഓ", au: "ഔ", am: "അം", ah: "അഃ", ka: "ക", kha: "ഖ", ga: "ഗ", gha: "ഘ",
            nga: "ങ", cha: "ച", chha: "ഛ", ja: "ജ", jha: "ഝ", nja: "ഞ", ta: "ട", tha: "ഠ", da: "ഡ",
            dha: "ഢ", na: "ണ", tha2: "ത", thha: "ഥ", da2: "ദ", dha2: "ധ", na2: "ന", pa: "പ", pha: "ഫ",
            ba: "ബ", bha: "ഭ", ma: "മ", ya: "യ", ra: "ര", la: "ല", va: "വ", sha: "ശ", sha2: "ഷ", sa: "സ",
            ha: "ഹ", la2: "ള", zha: "ഴ", ra2: "റ", space: " ", del: "DEL", nothing: "",
        },
    },
    word: {
        label: 'Word Signs',
        subtitle: '6 Common Conversational Words',
        wsUrl: 'ws://localhost:8000/ws/word',
        accent: '#f59e0b',
        accentLight: '#fef3c7',
        speakLang: 'en',
        hint: 'Hold a word gesture steady — it is automatically spoken aloud when detected.',
    },
}

function frameRateThrottle(cb, fps) {
    const interval = 1000 / fps
    let last = 0
    return () => {
        const now = Date.now()
        if (now - last >= interval) { last = now; cb() }
    }
}

export default function RecognitionPage() {
    const { mode } = useParams()
    const navigate = useNavigate()
    const config = MODE_CONFIG[mode]

    const videoRef = useRef(null)
    const canvasRef = useRef(null)
    const wsRef = useRef(null)

    const [connected, setConnected] = useState(false)
    const [camReady, setCamReady] = useState(false)
    const [predicted, setPredicted] = useState('...')
    const [confidence, setConfidence] = useState(0)
    const [sentence, setSentence] = useState('')
    const [serverFrame, setServerFrame] = useState(null)
    const [speaking, setSpeaking] = useState(false)
    const [flashKey, setFlashKey] = useState(0)
    const [error, setError] = useState(null)

    if (!config) { navigate('/'); return null }

    const accent = config.accent
    const accentLight = config.accentLight

    // ── Webcam ───────────────────────────────────────────
    useEffect(() => {
        let stream = null
        async function startCam() {
            try {
                stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } })
                if (videoRef.current) {
                    videoRef.current.srcObject = stream
                    videoRef.current.onloadedmetadata = () => { videoRef.current.play(); setCamReady(true) }
                }
            } catch {
                setError('Camera access denied. Please allow camera permissions and refresh.')
            }
        }
        startCam()
        return () => { if (stream) stream.getTracks().forEach(t => t.stop()); setCamReady(false) }
    }, [])

    // ── WebSocket ─────────────────────────────────────────
    useEffect(() => {
        if (!camReady) return
        const ws = new WebSocket(config.wsUrl)
        wsRef.current = ws
        ws.onopen = () => { setConnected(true); setError(null) }
        ws.onerror = () => setError('Cannot connect to backend. Make sure `uvicorn server:app` is running at localhost:8000.')
        ws.onclose = () => setConnected(false)
        ws.onmessage = ({ data }) => {
            const d = JSON.parse(data)
            if (d.predicted) setPredicted(prev => { if (prev !== d.predicted) setFlashKey(k => k + 1); return d.predicted })
            if (d.confidence !== undefined) setConfidence(d.confidence)
            if (d.sentence !== undefined) setSentence(d.sentence)
            if (d.frame) setServerFrame('data:image/jpeg;base64,' + d.frame)
            if (d.speak) { const u = new SpeechSynthesisUtterance(d.speak); u.lang = 'en-US'; window.speechSynthesis.speak(u) }
        }

        const fps = mode === 'word' ? 8 : 10
        const jpegQuality = mode === 'word' ? 0.6 : 0.75

        const sendFrame = frameRateThrottle(() => {
            if (ws.readyState !== WebSocket.OPEN || !videoRef.current || !canvasRef.current) return
            const ctx = canvasRef.current.getContext('2d')
            canvasRef.current.width = 320
            canvasRef.current.height = 240
            ctx.drawImage(videoRef.current, 0, 0, 320, 240)
            ws.send(JSON.stringify({ frame: canvasRef.current.toDataURL('image/jpeg', jpegQuality).split(',')[1] }))
        }, fps)

        const id = setInterval(sendFrame, 50)
        return () => { clearInterval(id); ws.close() }
    }, [camReady, config.wsUrl])

    // ── Speak ─────────────────────────────────────────────
    const handleSpeak = useCallback(async () => {
        const text = sentence.trim()
        if (!text || speaking) return
        setSpeaking(true)
        try {
            const res = await fetch('/speak', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text, lang: config.speakLang }) })
            const data = await res.json()
            if (data.audio) {
                const audio = new Audio('data:audio/mp3;base64,' + data.audio)
                audio.onended = () => setSpeaking(false)
                audio.play()
            } else { throw new Error() }
        } catch {
            const u = new SpeechSynthesisUtterance(text); u.lang = config.speakLang === 'ml' ? 'ml-IN' : 'en-US'; window.speechSynthesis.speak(u);
            setTimeout(() => setSpeaking(false), 2500)
        }
    }, [sentence, speaking, config.speakLang])

    const handleClear = useCallback(() => {
        setSentence(''); wsRef.current?.send(JSON.stringify({ action: 'clear' }))
    }, [])

    // ── Sentence display ──────────────────────────────────
    const displaySentence = () => {
        if (mode === 'malayalam' && config.charMap) {
            return sentence.split(' ').map(w => config.charMap[w] || w).join(' ')
        }
        return sentence
    }

    return (
        <div className="page-bg" style={{ minHeight: '100vh', paddingTop: 80 }}>
            <div style={{ maxWidth: 1200, margin: '0 auto', padding: '32px 24px 40px' }}>

                {/* ── Header ── */}
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 28 }}>
                    <div>
                        <h1 style={{ fontSize: 26, fontWeight: 800, color: '#0f172a' }}>{config.label}</h1>
                        <p style={{ fontSize: 14, color: '#64748b', marginTop: 2 }}>{config.subtitle}</p>
                    </div>
                    <div style={{
                        display: 'flex', alignItems: 'center', gap: 8, padding: '8px 16px',
                        borderRadius: 999, fontSize: 13, fontWeight: 600,
                        background: connected ? '#f0fdf4' : '#fff1f2',
                        border: `1.5px solid ${connected ? '#86efac' : '#fecaca'}`,
                        color: connected ? '#16a34a' : '#dc2626'
                    }}>
                        <span style={{ width: 8, height: 8, borderRadius: '50%', background: 'currentColor', display: 'inline-block' }} />
                        {connected ? 'AI Connected' : 'Server Offline'}
                    </div>
                </div>

                {/* ── Error ── */}
                <AnimatePresence>
                    {error && (
                        <motion.div initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
                            style={{
                                background: '#fff1f2', border: '1.5px solid #fecaca', borderRadius: 12,
                                padding: '14px 18px', fontSize: 14, color: '#dc2626', marginBottom: 20
                            }}>
                            ⚠️  {error}
                        </motion.div>
                    )}
                </AnimatePresence>

                {/* ── Main grid ── */}
                <div style={{ display: 'grid', gridTemplateColumns: '3fr 2fr', gap: 24, alignItems: 'start' }}>

                    {/* ─ Video panel ─ */}
                    <div style={{
                        background: '#fff', borderRadius: 20, border: '1.5px solid #e2e8f0',
                        overflow: 'hidden', position: 'relative', aspectRatio: '4/3',
                        display: 'flex', alignItems: 'center', justifyContent: 'center',
                        boxShadow: '0 4px 24px rgba(0,0,0,0.06)'
                    }}>
                        <video ref={videoRef} style={{ display: 'none' }} playsInline muted />
                        <canvas ref={canvasRef} style={{ display: 'none' }} />
                        {serverFrame
                            ? <img src={serverFrame} alt="Live feed" style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
                            : <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 12, color: '#94a3b8' }}>
                                <div style={{ width: 48, height: 48, borderRadius: '50%' }} className="shimmer" />
                                <p style={{ fontSize: 14 }}>{camReady ? 'Connecting to AI...' : 'Starting camera...'}</p>
                            </div>
                        }

                        {/* Letter badge overlay */}
                        {connected && (
                            <AnimatePresence mode="wait">
                                <motion.div key={flashKey}
                                    initial={{ scale: 1.3, opacity: 0 }} animate={{ scale: 1, opacity: 1 }}
                                    exit={{ opacity: 0 }} transition={{ duration: 0.18 }}
                                    style={{
                                        position: 'absolute', top: 14, left: 14, padding: '8px 16px',
                                        borderRadius: 12, background: 'rgba(255,255,255,0.92)',
                                        backdropFilter: 'blur(8px)', border: `2px solid ${accent}`,
                                        fontSize: 24, fontWeight: 900, color: accent,
                                        boxShadow: `0 4px 16px ${accent}30`
                                    }}>
                                    {predicted}
                                </motion.div>
                            </AnimatePresence>
                        )}

                        {/* Confidence bar */}
                        {connected && confidence > 0 && (
                            <div style={{
                                position: 'absolute', bottom: 0, left: 0, right: 0, padding: '12px 16px',
                                background: 'rgba(255,255,255,0.9)', backdropFilter: 'blur(4px)',
                                display: 'flex', alignItems: 'center', gap: 10
                            }}>
                                <div style={{ flex: 1, height: 6, borderRadius: 999, background: '#f1f5f9', overflow: 'hidden' }}>
                                    <motion.div animate={{ width: `${confidence}%` }} transition={{ duration: 0.15 }}
                                        style={{ height: '100%', borderRadius: 999, background: accent }} />
                                </div>
                                <span style={{ fontSize: 12, fontWeight: 700, color: accent, minWidth: 38, textAlign: 'right' }}>
                                    {confidence.toFixed(0)}%
                                </span>
                            </div>
                        )}
                    </div>

                    {/* ─ Right panel ─ */}
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>

                        {/* Hint */}
                        <div style={{
                            background: accentLight, borderRadius: 14, padding: '14px 16px',
                            border: `1.5px solid ${accent}30`
                        }}>
                            <p style={{ fontSize: 13, color: '#475569', lineHeight: 1.6 }}>💡 {config.hint}</p>
                        </div>

                        {/* Currently signing */}
                        <div style={{
                            background: '#fff', borderRadius: 20, border: '1.5px solid #e2e8f0',
                            padding: '24px', textAlign: 'center',
                            boxShadow: '0 2px 12px rgba(0,0,0,0.04)'
                        }}>
                            <p style={{
                                fontSize: 11, fontWeight: 700, color: '#94a3b8', letterSpacing: '0.08em',
                                textTransform: 'uppercase', marginBottom: 14
                            }}>Currently Signing</p>
                            <AnimatePresence mode="wait">
                                <motion.div key={predicted}
                                    initial={{ opacity: 0, y: 8, scale: 0.9 }} animate={{ opacity: 1, y: 0, scale: 1 }}
                                    exit={{ opacity: 0, y: -8 }} transition={{ duration: 0.18 }}
                                    style={{
                                        fontSize: 72, fontWeight: 900, lineHeight: 1,
                                        color: predicted === '...' ? '#cbd5e1' : accent
                                    }}>
                                    {predicted}
                                </motion.div>
                            </AnimatePresence>
                            <div style={{
                                marginTop: 16, height: 4, borderRadius: 999, background: '#f1f5f9',
                                overflow: 'hidden'
                            }}>
                                <motion.div animate={{ width: `${confidence}%` }} transition={{ duration: 0.2 }}
                                    style={{ height: '100%', background: accent, borderRadius: 999 }} />
                            </div>
                        </div>

                        {/* Sentence */}
                        <div style={{
                            background: '#fff', borderRadius: 20, border: '1.5px solid #e2e8f0',
                            padding: '24px', minHeight: 130,
                            boxShadow: '0 2px 12px rgba(0,0,0,0.04)'
                        }}>
                            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 14 }}>
                                <p style={{
                                    fontSize: 11, fontWeight: 700, color: '#94a3b8',
                                    letterSpacing: '0.08em', textTransform: 'uppercase'
                                }}>Sentence</p>
                                {sentence && (
                                    <span style={{
                                        fontSize: 11, fontWeight: 600, padding: '3px 8px', borderRadius: 999,
                                        background: accentLight, color: accent
                                    }}>
                                        {sentence.trim().length} chars
                                    </span>
                                )}
                            </div>
                            <AnimatePresence mode="wait">
                                {sentence ? (
                                    <motion.p key="s" initial={{ opacity: 0 }} animate={{ opacity: 1 }}
                                        style={{
                                            fontSize: 22, fontWeight: 700, color: '#0f172a', lineHeight: 1.5,
                                            wordBreak: 'break-word',
                                            fontFamily: mode === 'malayalam' ? "'Noto Sans Malayalam', sans-serif" : 'inherit'
                                        }}>
                                        {displaySentence()}
                                    </motion.p>
                                ) : (
                                    <p style={{ fontSize: 14, color: '#cbd5e1', fontStyle: 'italic' }}>
                                        Start signing to build your sentence…
                                    </p>
                                )}
                            </AnimatePresence>
                        </div>

                        {/* Buttons */}
                        <div style={{ display: 'flex', gap: 12 }}>
                            <button onClick={handleSpeak} disabled={!sentence.trim() || speaking}
                                style={{
                                    flex: 1, display: 'flex', alignItems: 'center', justifyContent: 'center',
                                    gap: 8, padding: '14px 20px', borderRadius: 14,
                                    background: accent, color: '#fff', border: 'none',
                                    fontSize: 15, fontWeight: 700, cursor: sentence && !speaking ? 'pointer' : 'not-allowed',
                                    opacity: (!sentence.trim() || speaking) ? 0.45 : 1,
                                    boxShadow: `0 4px 16px ${accent}35`, transition: 'transform 0.15s, opacity 0.2s'
                                }}
                                onMouseEnter={e => { if (sentence && !speaking) e.target.style.transform = 'scale(1.03)' }}
                                onMouseLeave={e => e.target.style.transform = 'scale(1)'}>
                                {speaking ? '🔊 Speaking…' : '🔊 Speak'}
                            </button>
                            <button onClick={handleClear} disabled={!sentence}
                                style={{
                                    padding: '14px 20px', borderRadius: 14, background: '#f8fafc',
                                    border: '1.5px solid #e2e8f0', color: '#475569',
                                    fontSize: 15, fontWeight: 600, cursor: sentence ? 'pointer' : 'not-allowed',
                                    opacity: sentence ? 1 : 0.4, transition: 'background 0.15s'
                                }}
                                onMouseEnter={e => e.target.style.background = '#f1f5f9'}
                                onMouseLeave={e => e.target.style.background = '#f8fafc'}>
                                Clear
                            </button>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    )
}
