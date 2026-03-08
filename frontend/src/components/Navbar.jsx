import { Link, useLocation } from 'react-router-dom'

export default function Navbar() {
    const location = useLocation()
    const isHome = location.pathname === '/'

    return (
        <nav style={{
            background: 'rgba(255,255,255,0.85)', backdropFilter: 'blur(12px)',
            borderBottom: '1.5px solid #e2e8f0', position: 'fixed',
            top: 0, left: 0, right: 0, zIndex: 50
        }}>
            <div style={{
                maxWidth: 1200, margin: '0 auto', padding: '0 32px',
                height: 64, display: 'flex', alignItems: 'center', justifyContent: 'space-between'
            }}>
                {/* Logo */}
                <Link to="/" style={{ display: 'flex', alignItems: 'center', gap: 10, textDecoration: 'none' }}>
                    <div style={{
                        width: 36, height: 36, borderRadius: 10, background: '#0ea5e9',
                        display: 'flex', alignItems: 'center', justifyContent: 'center',
                        boxShadow: '0 4px 12px rgba(14,165,233,0.3)'
                    }}>
                        <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
                            <path d="M18 11V6.5a2.5 2.5 0 0 0-5 0V12" stroke="#fff" strokeWidth="2.5" strokeLinecap="round" />
                            <path d="M13 6.5a2.5 2.5 0 0 0-5 0V12" stroke="#fff" strokeWidth="2.5" strokeLinecap="round" />
                            <path d="M8 6.5a2.5 2.5 0 0 0-5 0V15a7 7 0 0 0 14 0v-4" stroke="#fff" strokeWidth="2.5" strokeLinecap="round" />
                            <path d="M18 11a2.5 2.5 0 0 1 5 0v4" stroke="#fff" strokeWidth="2.5" strokeLinecap="round" />
                        </svg>
                    </div>
                    <span style={{ fontSize: 18, fontWeight: 700, color: '#0f172a' }}>
                        Sign<span style={{ color: '#0ea5e9' }}>Bridge</span>
                    </span>
                </Link>

                {/* Right */}
                <div style={{ display: 'flex', alignItems: 'center', gap: 20 }}>
                    {!isHome && (
                        <Link to="/" style={{
                            fontSize: 14, fontWeight: 500, color: '#64748b',
                            textDecoration: 'none', display: 'flex', alignItems: 'center', gap: 4
                        }}>
                            ← All Modes
                        </Link>
                    )}
                    <div style={{
                        display: 'flex', alignItems: 'center', gap: 6, padding: '6px 14px',
                        borderRadius: 999, background: '#f0fdf4', border: '1.5px solid #bbf7d0',
                        fontSize: 12, fontWeight: 600, color: '#16a34a'
                    }}>
                        <span style={{
                            width: 7, height: 7, borderRadius: '50%', background: '#22c55e',
                            display: 'inline-block'
                        }} />
                        LBSCEK
                    </div>
                </div>
            </div>
        </nav>
    )
}
