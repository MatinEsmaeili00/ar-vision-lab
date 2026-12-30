import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { CameraPage } from './camera/CameraPage'
import { Dashboard } from './dashboard/Dashboard'
import './styles.css'

// A phone that opens the plain address wants the camera. `/#live` still opens the dashboard on it.
const handheld = matchMedia('(pointer: coarse)').matches && Math.min(screen.width, screen.height) < 600
if (location.pathname === '/' && handheld && (!location.hash || location.hash.startsWith('#key='))) history.replaceState(null, '', '/camera' + location.hash)
const phone = location.pathname.startsWith('/camera')
document.body.className = phone ? 'is-phone' : ''
createRoot(document.getElementById('root')!).render(<StrictMode>{phone ? <CameraPage /> : <Dashboard />}</StrictMode>)
