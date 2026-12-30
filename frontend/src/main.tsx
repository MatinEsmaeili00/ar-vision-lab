import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { CameraPage } from './camera/CameraPage'
import { Dashboard } from './dashboard/Dashboard'
import './styles.css'

const phone = location.pathname.startsWith('/camera')
document.body.className = phone ? 'is-phone' : ''
createRoot(document.getElementById('root')!).render(<StrictMode>{phone ? <CameraPage /> : <Dashboard />}</StrictMode>)
