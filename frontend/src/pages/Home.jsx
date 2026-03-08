import { useNavigate } from 'react-router-dom'
import { motion } from 'framer-motion'

const MODES = [
    {
        id: 'asl',
        name: 'ASL Letters',
        subtitle: 'American Sign Language',
        description: 'Fingerspell any word letter-by-letter using American Sign Language. Supports the full A–Z alphabet, space, and delete.',
        tag: '26 Letters · Space · Del',
        accent: '#0ea5e9',
        accentLight: '#e0f2fe',
        emoji: '🤟',
        icon: (
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                <path d="M7 8h10M7 12h6m-6 4h4" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
                <rect x="3" y="4" width="18" height="16" rx="3" stroke="currentColor" strokeWidth="2" />
            </svg>
        ),
    },
    {
        id: 'malayalam',
        name: 'Malayalam Signs',
        subtitle: 'മലയാളം ഭാഷ',
        description: 'Recognise Malayalam script characters through hand gestures — covering the full set of vowels and consonants.',
        tag: '55+ Characters',
        accent: '#8b5cf6',
        accentLight: '#ede9fe',
        emoji: '🌿',
        icon: (
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                <circle cx="12" cy="12" r="9" stroke="currentColor" strokeWidth="2" />
                <path d="M12 7l1.5 5H16l-2.5 2 1 3.5L12 15l-2.5 2.5 1-3.5L8 12h2.5L12 7z" fill="currentColor" opacity="0.5" />
            </svg>
        ),
    },
    {
        id: 'word',
        name: 'Word Signs',
        subtitle: 'Common Phrases',
        description: 'Instantly recognise 6 conversational words: Hello, Thank You, I Love You, Yes, and No.',
        tag: '6 Words · Instant Speech',
        accent: '#f59e0b',
        accentLight: '#fef3c7',
        emoji: '💬',
        icon: (
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"
                    stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
        ),
    },
]

const card = {
    hidden: { opacity: 0, y: 24 },
    visible: { opacity: 1, y: 0, transition: { duration: 0.5, ease: [0.22, 1, 0.36, 1] } },
}

export default function Home() {
    const navigate = useNavigate()

    return (
        <main className="page-bg" style={{ minHeight: '100vh', paddingTop: 96 }}>
            <div style={{ maxWidth: 1100, margin: '0 auto', padding: '48px 32px 80px' }}>

                {/* ── Hero ── */}
                <motion.div
                    style={{ textAlign: 'center', marginBottom: 72 }}
                    initial={{ opacity: 0, y: 18 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.6, ease: [0.22, 1, 0.36, 1] }}
                >
                    {/* Badge */}
                    <div style={{
                        display: 'inline-flex', alignItems: 'center', gap: 8,
                        padding: '6px 16px', borderRadius: 999, marginBottom: 28,
                        background: '#e0f2fe', border: '1.5px solid #7dd3fc',
                        fontSize: 12, fontWeight: 700, color: '#0369a1',
                        letterSpacing: '0.08em', textTransform: 'uppercase'
                    }}>
                        <span style={{ width: 6, height: 6, borderRadius: '50%', background: '#22c55e' }} />
                        AI-Powered · Real-Time · MediaPipe + TensorFlow
                    </div>

                    {/* Main heading */}
                    <h1 style={{
                        fontSize: 'clamp(48px, 8vw, 88px)', fontWeight: 900,
                        lineHeight: 1.05, letterSpacing: '-0.03em', marginBottom: 20
                    }}>
                        <span style={{ color: '#0f172a' }}>Sign</span>
                        <span style={{ color: '#0ea5e9' }}>Bridge</span>
                    </h1>

                    <p style={{
                        fontSize: 18, color: '#64748b', maxWidth: 520, margin: '0 auto',
                        lineHeight: 1.7
                    }}>
                        A real-time sign language recognition system — bridging the gap
                        between sign and speech with the power of AI.
                    </p>
                </motion.div>

                {/* ── Mode Cards ── */}
                <motion.div
                    style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))', gap: 24 }}
                    initial="hidden"
                    animate="visible"
                    variants={{ visible: { transition: { staggerChildren: 0.1 } } }}
                >
                    {MODES.map((m) => (
                        <motion.div
                            key={m.id}
                            variants={card}
                            className="card"
                            style={{ padding: 32, cursor: 'pointer', position: 'relative', overflow: 'hidden' }}
                            onClick={() => navigate(`/recognize/${m.id}`)}
                        >
                            {/* Soft colour blob top-right */}
                            <div style={{
                                position: 'absolute', top: -30, right: -30, width: 120, height: 120,
                                borderRadius: '50%', background: m.accentLight, opacity: 0.7,
                                filter: 'blur(30px)', pointerEvents: 'none'
                            }} />

                            {/* Icon row */}
                            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 20 }}>
                                <div style={{
                                    width: 52, height: 52, borderRadius: 14, display: 'flex',
                                    alignItems: 'center', justifyContent: 'center',
                                    background: m.accentLight, color: m.accent
                                }}>
                                    {m.icon}
                                </div>
                                <span style={{ fontSize: 28 }}>{m.emoji}</span>
                            </div>

                            {/* Tag */}
                            <div style={{
                                display: 'inline-block', padding: '4px 10px', borderRadius: 999, marginBottom: 12,
                                background: m.accentLight, color: m.accent,
                                fontSize: 11, fontWeight: 700, letterSpacing: '0.04em'
                            }}>
                                {m.tag}
                            </div>

                            {/* Title */}
                            <h2 style={{ fontSize: 22, fontWeight: 800, color: '#0f172a', marginBottom: 4 }}>
                                {m.name}
                            </h2>
                            <p style={{ fontSize: 13, fontWeight: 600, color: m.accent, marginBottom: 12 }}>
                                {m.subtitle}
                            </p>
                            <p style={{ fontSize: 14, color: '#64748b', lineHeight: 1.65, marginBottom: 28 }}>
                                {m.description}
                            </p>

                            {/* CTA */}
                            <div style={{
                                display: 'flex', alignItems: 'center', gap: 8,
                                padding: '12px 20px', borderRadius: 12, width: '100%',
                                background: m.accent, color: '#fff',
                                fontSize: 14, fontWeight: 700, justifyContent: 'center',
                                boxShadow: `0 4px 14px ${m.accent}40`
                            }}>
                                Start Recognition →
                            </div>
                        </motion.div>
                    ))}
                </motion.div>

                {/* ── Footer ── */}
                <p style={{ textAlign: 'center', marginTop: 64, fontSize: 13, color: '#94a3b8' }}>
                    Developed by Project Team · LBSCEK · Powered by MediaPipe + TensorFlow
                </p>
            </div>
        </main>
    )
}
