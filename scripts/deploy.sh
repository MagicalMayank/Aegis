#!/usr/bin/env bash
set -euo pipefail

echo "=== AEGIS Preflight & Deployment Helper (Vercel + Render) ==="

echo "[1/3] Running backend unit + integration test suite..."
pytest --cov=src --cov-fail-under=70

echo "[2/3] Building SvelteKit frontend..."
pushd frontend > /dev/null
npm run check
npm run build
popd > /dev/null

echo "[3/3] Deployment commands:"
echo "  - Backend (Render): Push repo to GitHub and apply render.yaml Blueprint (or deploy Dockerfile)."
echo "  - Frontend (Vercel): cd frontend && vercel --prod (set VITE_API_URL=https://<your-render-service>.onrender.com)"
