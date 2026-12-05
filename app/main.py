"""API FPL. Lancer depuis le dossier backend/ :  uvicorn app.main:app --reload

L'entraînement ne se fait plus ici : GitHub Actions lance train_job.py et publie
latest.pkl dans la release « data ». L'API le télécharge au démarrage puis toutes les heures.
"""
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .team import TeamNotFound, UpstreamError, analyze, chips_plan, to_py
from .tips import build_tips

BACKEND = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv('FPL_DATA', BACKEND / 'data' / 'latest.pkl'))
ORIGINS = [
    origin.strip()
    for origin in os.getenv('CORS_ORIGINS', 'http://localhost:4200').split(',')
]
DATA_REPO = os.getenv('DATA_REPO')          # ex. "Saidi2206/nom-du-repo" (vide en local)
GITHUB_TOKEN = os.getenv('GITHUB_TOKEN')    # seulement si le repo est privé
CHECK_EVERY_S = 3600

log = logging.getLogger('uvicorn.error')
_status = {'last_check': 'jamais'}      # résultat du dernier téléchargement, visible sur /api/health


def download_bytes():
    if not GITHUB_TOKEN:                    # repo public : lien direct
        url = f'https://github.com/{DATA_REPO}/releases/download/data/latest.pkl'
        headers = {}
    else:                                   # repo privé : passage par l'API GitHub
        auth = {'Authorization': f'Bearer {GITHUB_TOKEN}'}
        r = requests.get(f'https://api.github.com/repos/{DATA_REPO}/releases/tags/data',
                         headers=auth, timeout=30)
        r.raise_for_status()
        url = next(a['url'] for a in r.json()['assets'] if a['name'] == 'latest.pkl')
        headers = {**auth, 'Accept': 'application/octet-stream'}
    r = requests.get(url, headers=headers, timeout=60)
    r.raise_for_status()
    return r.content


def refresh_data():
    """Remplace data/latest.pkl si la version publiée est différente."""
    if not DATA_REPO:
        _status['last_check'] = 'DATA_REPO absent'
        log.warning('DATA_REPO absent : aucun téléchargement.')
        return
    try:
        content = download_bytes()
        if DATA.exists() and DATA.read_bytes() == content:
            _status['last_check'] = 'ok, deja a jour'
            return
        DATA.parent.mkdir(parents=True, exist_ok=True)
        tmp = DATA.with_suffix('.tmp')
        tmp.write_bytes(content)
        os.replace(tmp, DATA)
        _status['last_check'] = 'ok, telecharge'
        log.info('Nouvelles prédictions FPL téléchargées.')
    except Exception as e:
        _status['last_check'] = f'erreur : {type(e).__name__} {e}'
        log.exception('Téléchargement des prédictions impossible, nouvel essai plus tard.')


def refresh_loop():
    while True:
        time.sleep(CHECK_EVERY_S)
        refresh_data()


@asynccontextmanager
async def lifespan(_app):
    refresh_data()      # avant de servir : après un réveil Render, on a tout de suite la bonne GW
    threading.Thread(target=refresh_loop, daemon=True).start()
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
    """Recharge automatiquement data/latest.pkl dès qu'il change."""
    if not DATA.exists():
        raise HTTPException(503, 'Aucune prédiction disponible pour le moment.')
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
    return {'ok': True, 'data_repo': DATA_REPO, **_status}


@app.get('/api/meta')
def meta():
    art = get_art()
    gw = art['next_gw']
    updated = art.get('trained_at') or datetime.fromtimestamp(_state['mtime'], timezone.utc).isoformat()
    return to_py({'gw': gw, 'deadline': art['events'].set_index('id')['deadline_time'][gw],
                  'updated_at': updated,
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