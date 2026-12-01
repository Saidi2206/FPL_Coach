"""API FPL. Lancer depuis le dossier backend/ :  uvicorn app.main:app --reload"""
import logging
import os
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .team import TeamNotFound, UpstreamError, analyze, chips_plan, to_py
from .tips import build_tips

BACKEND = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv('FPL_DATA', BACKEND / 'data' / 'latest.pkl'))
ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        'CORS_ORIGINS',
        'http://localhost:4200'
    ).split(',')
]
AUTO_UPDATE = os.getenv('AUTO_UPDATE', '1') == '1'
MAX_AGE_H = float(os.getenv('FPL_MAX_AGE_H', '24'))    # relance l'entraînement si les données sont plus vieilles
CHECK_EVERY_S = 3600                                   # vérification (et nouvel essai après échec) toutes les heures

log = logging.getLogger('uvicorn.error')


def data_age_hours():
    if not DATA.exists():
        return float('inf')
    return (time.time() - DATA.stat().st_mtime) / 3600


def update_if_stale():
    """Lance train_job.py dans un processus séparé si les prédictions sont trop vieilles."""
    if data_age_hours() < MAX_AGE_H:
        return
    log.info('Mise à jour FPL : lancement de train_job.py (10 à 20 min)...')
    r = subprocess.run([sys.executable, 'train_job.py'], cwd=BACKEND,
                       env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    if r.returncode == 0:
        log.info('Mise à jour FPL terminée.')
    else:
        log.error('train_job.py a échoué (code %s), nouvel essai plus tard.', r.returncode)


def auto_update_loop():
    while True:
        try:
            update_if_stale()
        except Exception:
            log.exception('Erreur pendant la mise à jour automatique')
        time.sleep(CHECK_EVERY_S)


@asynccontextmanager
async def lifespan(_app):
    if AUTO_UPDATE:
        threading.Thread(target=auto_update_loop, daemon=True).start()
    yield


app = FastAPI(title='FPL Coach API', lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ORIGINS,
    allow_methods=['GET'],
    allow_headers=['*']
)

_state = {'mtime': 0.0, 'art': None}
_cache = {}
_lock = threading.Lock()


def get_art():
    """Recharge automatiquement data/latest.pkl dès que train_job.py l'a mis à jour (nouvelle GW)."""
    if not DATA.exists():
        raise HTTPException(503, 'Aucune prédiction disponible : entraînement en cours ou à lancer.')
    m = DATA.stat().st_mtime
    if m != _state['mtime']:
        with _lock:
            if m != _state['mtime']:
                _state['art'] = joblib.load(DATA)
                _state['mtime'] = m
                _cache.clear()
    return _state['art']


def cached(key, fn):
    if key not in _cache:
        if len(_cache) > 2000:
            _cache.clear()
        _cache[key] = fn()
    return _cache[key]


def guarded(fn):
    try:
        return fn()
    except TeamNotFound:
        raise HTTPException(404, 'Équipe introuvable')
    except UpstreamError as e:
        raise HTTPException(502, str(e))
    except RuntimeError as e:        # solveur sans solution, etc.
        raise HTTPException(500, str(e))


@app.get('/api/health')
def health():
    return {'ok': True}


@app.get('/api/meta')
def meta():
    art = get_art()
    gw = art['next_gw']
    return to_py({'gw': gw, 'deadline': art['events'].set_index('id')['deadline_time'][gw],
                  'updated_at': datetime.fromtimestamp(_state['mtime'], timezone.utc).isoformat(),
                  'calendar': art['calendar'].reset_index().rename(columns={'index': 'gw'}).to_dict('records')})


@app.get('/api/tips')
def tips():
    art = get_art()
    return to_py(cached(('tips', art['next_gw']), lambda: build_tips(art)))


@app.get('/api/team/{team_id}')
def team(team_id: int):
    art = get_art()
    return guarded(lambda: cached((team_id, art['next_gw']), lambda: analyze(team_id, art)))


@app.get('/api/team/{team_id}/chips')
def team_chips(team_id: int):
    art = get_art()
    return guarded(lambda: cached((team_id, art['next_gw'], 'chips'), lambda: chips_plan(team_id, art)))